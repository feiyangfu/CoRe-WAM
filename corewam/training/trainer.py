from __future__ import annotations

import gc
import json
import os
from pathlib import Path

import torch
import torch.distributed as dist
from einops import rearrange
from safetensors.torch import save_file
from torch.distributed.checkpoint.state_dict import (
    StateDictOptions,
    get_model_state_dict,
)
from torch.utils.data import DataLoader
from tqdm import tqdm

from ..distributed.fsdp import apply_ac, shard_model
from ..distributed.util import _configure_model
from ..modules.utils import load_transformer
from ..utils import FlowMatchScheduler, data_seq_to_patch, warmup_constant_lambda
from .data import DataMixin, LatentLengthBucketBatchSampler
from .dataset import LatentDataset
from .losses import (
    calibrate_action_vjp,
    critic_timestep_weight,
    dmd_gradient,
    gradient_injection_loss,
    masked_flow_matching_loss,
    predicted_clean,
    renoise,
    surrogate_loss,
)

LAMBDA_V = 1.0
LAMBDA_A = 0.1
LAMBDA_FM = 1.0
LAMBDA_G = 0.01


class Trainer(DataMixin):
    def __init__(self, config):
        self.config = config
        self.outer_step = 0
        self.student_updates = 0
        self.device = torch.device(f"cuda:{config.local_rank}")
        self.dtype = config.param_dtype
        self.patch_size = config.patch_size

        self.gradient_accumulation_steps = config.gradient_accumulation_steps
        self.train_scheduler_latent = FlowMatchScheduler(shift=config.snr_shift)
        self.train_scheduler_latent.set_timesteps(config.num_train_timesteps)
        self.train_scheduler_action = FlowMatchScheduler(shift=config.action_snr_shift)
        self.train_scheduler_action.set_timesteps(config.num_train_timesteps)
        self.empty_emb = torch.load(config.empty_emb_path, map_location="cpu").to(
            self.device
        )

        teacher_path = os.path.join(config.teacher_model_path, "transformer")
        self.teacher = self._load_model(teacher_path, trainable=False)
        self.student = self._load_model(teacher_path, trainable=True)
        self.critic = self._load_model(teacher_path, trainable=True)

        def optimizer_for(model, lr):
            optimizer = torch.optim.AdamW(
                model.parameters(),
                lr=lr,
                betas=(config.beta1, config.beta2),
                eps=1e-8,
                weight_decay=config.weight_decay,
                fused=True,
                foreach=False,
            )
            scheduler = torch.optim.lr_scheduler.LambdaLR(
                optimizer,
                lr_lambda=lambda step: warmup_constant_lambda(
                    step, warmup_steps=config.warmup_steps
                ),
            )
            return optimizer, scheduler

        self.student_optimizer, self.student_scheduler = optimizer_for(
            self.student, config.learning_rate
        )
        self.critic_optimizer, self.critic_scheduler = optimizer_for(
            self.critic, config.critic_learning_rate
        )

        dataset = LatentDataset(config)
        sampler = LatentLengthBucketBatchSampler(
            dataset,
            batch_size=config.batch_size,
            seed=config.seed + 1_000_003 * config.rank,
            drop_last=True,
            source_frames_per_latent=config.source_frames_per_latent,
        )
        self.train_loader = DataLoader(
            dataset, batch_sampler=sampler, num_workers=config.load_worker
        )
        self.train_loader_iter = None
        self.save_dir = Path(config.output_dir) / "checkpoints"
        self.save_dir.mkdir(parents=True, exist_ok=True)

    def _load_model(self, path, *, trainable):
        model = load_transformer(
            path,
            torch_dtype=torch.float32 if trainable else self.dtype,
            torch_device="cpu",
            runtime_attn_mode="flex",
        )
        model.requires_grad_(trainable)
        if trainable:
            apply_ac(model)
        model = model.to(self.dtype)
        model = _configure_model(
            model=model,
            shard_fn=shard_model,
            param_dtype=self.dtype,
            device=self.device,
            eval_mode=not trainable,
        )
        return model.train(trainable).requires_grad_(trainable)

    def _extract_video(self, prediction, reference, batch_size):

        return data_seq_to_patch(
            self.patch_size,
            prediction,
            reference.shape[-3],
            reference.shape[-2],
            reference.shape[-1],
            batch_size=batch_size,
        )

    @staticmethod
    def _extract_action(prediction, num_frames):
        return rearrange(prediction, "b (f n) c -> b c f n 1", f=num_frames)

    def _model_input(
        self,
        base,
        video,
        action,
        sigma_video,
        sigma_action,
        *,
        text_emb=None,
    ):
        batch_size = video.shape[0]
        video_frames = video.shape[2]
        action_frames = action.shape[2]
        sigma_video = torch.as_tensor(
            sigma_video, device=self.device, dtype=torch.float32
        )
        sigma_action = torch.as_tensor(
            sigma_action, device=self.device, dtype=torch.float32
        )
        if sigma_video.ndim == 0:
            sigma_video = sigma_video.repeat(batch_size)
        if sigma_action.ndim == 0:
            sigma_action = sigma_action.repeat(batch_size)

        video_timesteps = (
            sigma_video[:, None].repeat(1, video_frames)
            * self.config.num_train_timesteps
        )
        action_timesteps = (
            sigma_action[:, None].repeat(1, action_frames)
            * self.config.num_train_timesteps
        )
        embedding = base["latent_dict"]["text_emb"] if text_emb is None else text_emb
        return {
            "latent_dict": {
                **base["latent_dict"],
                "noisy_latents": video,
                "timesteps": video_timesteps,
                "text_emb": embedding,
            },
            "action_dict": {
                **base["action_dict"],
                "noisy_latents": action,
                "timesteps": action_timesteps,
                "text_emb": embedding,
            },
            "chunk_size": base["chunk_size"],
            "window_size": base["window_size"],
        }

    @staticmethod
    def _with_video_context(base, video_context):
        """Replace the clean video tokens read by the downstream action block."""
        return {
            **base,
            "latent_dict": {
                **base["latent_dict"],
                "latent": video_context,
            },
        }

    def _student_rollout(
        self, base, *, retain_final_grad, video_noise=None, action_noise=None
    ):
        video = base["latent_dict"]["latent"]
        action = base["action_dict"]["latent"]
        mask = base["action_dict"]["actions_mask"].to(action)
        sigma = torch.ones((), device=self.device, dtype=torch.float32)
        z_v = torch.randn_like(video) if video_noise is None else video_noise.to(video)
        z_a = (
            torch.randn_like(action)
            if action_noise is None
            else action_noise.to(action)
        ) * mask
        noisy_action = renoise(action, sigma, z_a) * mask
        inputs = self._model_input(base, z_v, noisy_action, sigma, sigma)
        with torch.set_grad_enabled(retain_final_grad):
            v, a = self.student(inputs, train_mode=True)
            velocity = self._extract_video(v, video, video.shape[0])
            action_velocity = self._extract_action(a, video.shape[2])
            future = predicted_clean(z_v, velocity, sigma)
        return {
            "video": future,
            "action_velocity": action_velocity,
            "action_input": noisy_action,
            "action_sigma": sigma,
            "action_mask": mask,
            "video_noise": z_v.detach(),
            "action_noise": z_a.detach(),
        }

    def _conditional_action_sample(self, base, video_context):
        action = base["action_dict"]["latent"]
        mask = base["action_dict"]["actions_mask"].to(action)
        noise = torch.randn_like(action) * mask
        sigma = torch.ones(action.shape[0], device=self.device)
        inputs = self._model_input(
            self._with_video_context(base, video_context),
            video_context,
            noise,
            torch.zeros_like(sigma),
            sigma,
        )
        _, sequence = self.student(inputs, train_mode=True)
        velocity = self._extract_action(sequence, video_context.shape[2])
        return {
            "video": video_context,
            "action": predicted_clean(noise, velocity, sigma) * mask,
            "action_mask": mask,
        }

    def _sample_score_sigma(self, batch_size):
        lower = 0.02
        upper = 0.98
        return lower + (upper - lower) * torch.rand(batch_size, device=self.device)

    @torch.no_grad()
    def _score_video(self, base, generated):
        batch_size = generated["video"].shape[0]
        sigma_video = self._sample_score_sigma(batch_size)
        sigma_action = self._sample_score_sigma(batch_size)
        video_scoring = renoise(
            generated["video"], sigma_video, torch.randn_like(generated["video"])
        )

        action_source = base["action_dict"]["latent"]
        action_scoring = (
            renoise(action_source, sigma_action, torch.randn_like(action_source))
            * generated["action_mask"]
        )
        model_input = self._model_input(
            base,
            video_scoring,
            action_scoring,
            sigma_video,
            sigma_action,
        )

        critic_video_seq, _ = self.critic(model_input, train_mode=True)
        teacher_video_cond_seq, _ = self.teacher(model_input, train_mode=True)
        unconditioned = self._model_input(
            base,
            video_scoring,
            action_scoring,
            sigma_video,
            sigma_action,
            text_emb=self.empty_emb.expand(batch_size, -1, -1),
        )
        teacher_video_uncond_seq, _ = self.teacher(unconditioned, train_mode=True)

        critic_video = self._extract_video(critic_video_seq, video_scoring, batch_size)
        teacher_video_cond = self._extract_video(
            teacher_video_cond_seq, video_scoring, batch_size
        )
        teacher_video_uncond = self._extract_video(
            teacher_video_uncond_seq, video_scoring, batch_size
        )
        teacher_video = teacher_video_uncond + 3.0 * (
            teacher_video_cond - teacher_video_uncond
        )
        return {
            "video_fake": predicted_clean(video_scoring, critic_video, sigma_video),
            "video_real": predicted_clean(video_scoring, teacher_video, sigma_video),
        }

    @torch.no_grad()
    def _score_conditional_action(self, base, generated):
        video_context = generated["video"].detach()
        action_clean = generated["action"].detach()
        action_mask = generated["action_mask"]
        batch_size = action_clean.shape[0]
        num_frames = video_context.shape[2]
        sigma_action = self._sample_score_sigma(batch_size)
        action_scoring = (
            renoise(action_clean, sigma_action, torch.randn_like(action_clean))
            * action_mask
        )
        conditioned = self._with_video_context(base, video_context)
        model_input = self._model_input(
            conditioned,
            video_context,
            action_scoring,
            torch.zeros_like(sigma_action),
            sigma_action,
        )
        _, critic_action_seq = self.critic(model_input, train_mode=True)
        _, teacher_action_seq = self.teacher(model_input, train_mode=True)
        critic_action = self._extract_action(critic_action_seq, num_frames)
        teacher_action = self._extract_action(teacher_action_seq, num_frames)
        return {
            "action_fake": predicted_clean(action_scoring, critic_action, sigma_action),
            "action_real": predicted_clean(
                action_scoring, teacher_action, sigma_action
            ),
        }

    def _critic_action_loss(self, base, video_context):
        """Track generated conditional actions with the existing fake critic."""
        with torch.no_grad():
            generated = self._conditional_action_sample(
                base,
                video_context.detach(),
            )
        action_clean = generated["action"].detach()
        action_mask = generated["action_mask"]
        video_context = generated["video"].detach()
        batch_size = action_clean.shape[0]
        num_frames = video_context.shape[2]
        sigma_action = self._sample_score_sigma(batch_size)
        action_noise = torch.randn_like(action_clean)
        action_scoring = renoise(action_clean, sigma_action, action_noise) * action_mask
        conditioned = self._with_video_context(base, video_context)
        model_input = self._model_input(
            conditioned,
            video_context,
            action_scoring,
            torch.zeros_like(sigma_action),
            sigma_action,
        )
        _, action_seq = self.critic(model_input, train_mode=True)
        action_velocity = self._extract_action(action_seq, num_frames)
        action_target = (action_noise - action_clean) * action_mask
        action_error = (
            action_velocity.float() - action_target.float()
        ) * action_mask.float()
        valid = action_mask.float().flatten(1).sum(dim=1).clamp_min(1.0)
        per_sample = action_error.square().flatten(1).sum(dim=1) / valid
        weight = critic_timestep_weight(sigma_action, 1.0)
        return (weight * per_sample).mean()

    def _action_guided_video_gradient(self, base, video_context, video_dmd_gradient):
        context = video_context.detach().requires_grad_(True)
        loss = self._action_dmd_loss(base, context)
        (action_vjp,) = torch.autograd.grad(loss, context)
        return calibrate_action_vjp(action_vjp, video_dmd_gradient)

    def _action_dmd_loss(self, base, video_context):
        sample = self._conditional_action_sample(base, video_context)
        scores = self._score_conditional_action(base, sample)
        gradient = dmd_gradient(
            scores["action_fake"],
            scores["action_real"],
            sample["action"].detach(),
            mask=sample["action_mask"],
        )
        return surrogate_loss(sample["action"], gradient, mask=sample["action_mask"])

    def _critic_video_loss(self, base, generated):
        video_clean = generated["video"].detach()

        action_clean = base["action_dict"]["latent"].detach()
        action_mask = generated["action_mask"]
        batch_size = video_clean.shape[0]
        sigma_video = self._sample_score_sigma(batch_size)
        sigma_action = self._sample_score_sigma(batch_size)
        video_noise = torch.randn_like(video_clean)
        action_noise = torch.randn_like(action_clean)
        video_scoring = renoise(video_clean, sigma_video, video_noise)
        action_scoring = renoise(action_clean, sigma_action, action_noise) * action_mask
        model_input = self._model_input(
            base,
            video_scoring,
            action_scoring,
            sigma_video,
            sigma_action,
        )
        video_seq, _ = self.critic(model_input, train_mode=True)
        video_velocity = self._extract_video(video_seq, video_clean, batch_size)
        video_target = video_noise - video_clean
        video_per_sample = (
            (video_velocity.float() - video_target.float())
            .square()
            .flatten(1)
            .mean(dim=1)
        )
        video_weight = critic_timestep_weight(sigma_video, 1.0)

        return (video_weight * video_per_sample).mean()

    def _video_dmd_gradient(self, base, generated):
        scores = self._score_video(base, generated)
        video_gradient = dmd_gradient(
            scores["video_fake"],
            scores["video_real"],
            generated["video"].detach(),
        )
        return video_gradient

    def _critic_step(self, base, scale):
        generated = self._student_rollout(base, retain_final_grad=False)
        video_loss = self._critic_video_loss(base, generated)
        (scale * video_loss).backward()
        action_loss = self._critic_action_loss(base, generated["video"])
        (scale * action_loss).backward()
        return video_loss.detach() + action_loss.detach()

    def _student_step(self, base, scale):
        # Replay the same noises after releasing the VJP graph to limit peak memory.
        probe = self._student_rollout(base, retain_final_grad=False)
        future = probe["video"].detach()
        reference = self._video_dmd_gradient(base, probe)
        feedback = self._action_guided_video_gradient(base, future, reference)
        del reference
        generated = self._student_rollout(
            base,
            retain_final_grad=True,
            video_noise=probe["video_noise"],
            action_noise=probe["action_noise"],
        )
        del probe
        if (generated["video"].detach().float() - future.float()).abs().max() > 1e-4:
            raise RuntimeError("Student video replay diverged")
        gradient = self._video_dmd_gradient(base, generated)
        video_loss = surrogate_loss(generated["video"], gradient)
        fm_loss = masked_flow_matching_loss(
            generated["action_velocity"],
            generated["action_input"],
            base["action_dict"]["latent"],
            generated["action_sigma"],
            generated["action_mask"],
        )
        video_total = LAMBDA_V * video_loss + LAMBDA_FM * fm_loss
        video_total = video_total + LAMBDA_G * gradient_injection_loss(
            generated["video"], feedback
        )
        (scale * video_total).backward()
        del generated, feedback, gradient
        # A fresh action draw trains the direct path with the same video held fixed.
        direct = self._action_dmd_loss(base, future.detach())
        (scale * LAMBDA_A * direct).backward()
        return video_total.detach() + LAMBDA_A * direct.detach()

    def _update(self, model, optimizer, scheduler, step):
        optimizer.zero_grad(set_to_none=True)
        scale = 1.0 / self.gradient_accumulation_steps
        loss = torch.zeros((), device=self.device)
        for _ in range(self.gradient_accumulation_steps):
            data = self.convert_input_format(self._get_next_batch())
            loss += scale * step(self._prepare_input_dict(data), scale)
        norm = torch.nn.utils.clip_grad_norm_(
            model.parameters(), self.config.max_grad_norm
        )
        if not torch.isfinite(loss) or not torch.isfinite(norm):
            raise FloatingPointError(
                f"Non-finite {step.__name__} at step {self.outer_step}"
            )
        optimizer.step()
        scheduler.step()
        optimizer.zero_grad(set_to_none=True)
        return loss

    def _save_student(self):
        state = get_model_state_dict(
            self.student,
            options=StateDictOptions(full_state_dict=True, cpu_offload=True),
        )
        state = {name: value.to(torch.bfloat16) for name, value in state.items()}
        if self.config.rank == 0:
            step_dir = self.save_dir / f"step_{self.outer_step}"
            online = step_dir / "online_student" / "transformer"
            target = step_dir / "target_student" / "transformer"
            step_dir.mkdir()
            online.mkdir(parents=True)
            target.mkdir(parents=True)
            online_weights = online / "diffusion_pytorch_model.safetensors"
            target_weights = target / "diffusion_pytorch_model.safetensors"
            save_file(state, online_weights)
            os.link(online_weights, target_weights)
            model_config = dict(self.student.config)
            model_config.pop("_name_or_path", None)
            for directory in (online, target):
                with open(directory / "config.json", "w") as handle:
                    json.dump(model_config, handle, indent=2)

        if dist.is_initialized():
            dist.barrier()

    def train(self):
        cfg = self.config
        with tqdm(
            total=cfg.max_train_steps, disable=cfg.rank != 0, desc="corewam"
        ) as progress:
            for step in range(1, cfg.max_train_steps + 1):
                critic = self._update(
                    self.critic,
                    self.critic_optimizer,
                    self.critic_scheduler,
                    self._critic_step,
                )
                if step % 5 == 0:
                    gc.collect()
                    torch.cuda.empty_cache()
                    student = self._update(
                        self.student,
                        self.student_optimizer,
                        self.student_scheduler,
                        self._student_step,
                    )
                    self.student_updates += 1
                    if cfg.rank == 0:
                        progress.set_postfix(
                            critic=f"{critic.item():.3g}",
                            student=f"{student.item():.3g}",
                        )
                self.outer_step = step
                progress.update()
                if step % 25 == 0:
                    torch.cuda.empty_cache()
                    gc.collect()
                if step % cfg.save_interval == 0 or step == cfg.max_train_steps:
                    self._save_student()
