# Copyright 2024-2025 The Robbyant Team Authors. All rights reserved.
import numpy as np
import torch
import torch.nn.functional as F
from diffusers.pipelines.wan.pipeline_wan import prompt_clean
from einops import rearrange

from .checkpoint import components
from .distributed.fsdp import shard_model
from .distributed.util import _configure_model
from .modules.utils import (
    WanVAEStreamingWrapper,
    load_text_encoder,
    load_tokenizer,
    load_transformer,
    load_vae,
)
from .utils import FlowMatchScheduler, data_seq_to_patch, get_mesh_id

ACTION_STEPS = {"1v1a": 1, "1v2a": 2}


class Policy:
    def __init__(self, job_config, checkpoint, base_model=None, *, nfe="1v1a"):
        if nfe not in ACTION_STEPS:
            raise ValueError(f"Unknown NFE: {nfe}. Choose 1v1a or 1v2a.")
        self.action_steps = ACTION_STEPS[nfe]
        weights, assets = components(checkpoint, base_model)
        self.cache_name = "pos"
        self.job_config = job_config
        self.dtype = job_config.param_dtype
        self.device = torch.device("cuda", job_config.local_rank)
        self.env_type = job_config.env_type
        self.scheduler = FlowMatchScheduler(shift=job_config.snr_shift)
        self.action_scheduler = FlowMatchScheduler(shift=job_config.action_snr_shift)
        self.vae = load_vae(assets / "vae", self.dtype, self.device)
        self.streaming_vae = WanVAEStreamingWrapper(self.vae)
        self.tokenizer = load_tokenizer(assets / "tokenizer")
        self.text_encoder = load_text_encoder(
            assets / "text_encoder", self.dtype, self.device
        )
        transformer = load_transformer(
            weights, self.dtype, self.device, runtime_attn_mode="torch"
        )
        self.transformer = _configure_model(
            transformer, shard_model, self.dtype, self.device
        )
        if self.env_type == "robotwin_tshape":
            self.streaming_vae_half = WanVAEStreamingWrapper(
                load_vae(assets / "vae", self.dtype, self.device)
            )

    def _encode_prompt(self, prompt):
        device, dtype, max_sequence_length = self.device, self.dtype, 512
        prompt = [prompt] if isinstance(prompt, str) else prompt
        prompt = [prompt_clean(u) for u in prompt]
        text_inputs = self.tokenizer(
            prompt,
            padding="max_length",
            max_length=max_sequence_length,
            truncation=True,
            add_special_tokens=True,
            return_attention_mask=True,
            return_tensors="pt",
        )
        text_input_ids, mask = text_inputs.input_ids, text_inputs.attention_mask
        seq_lens = mask.gt(0).sum(dim=1).long()

        text_encoder_device = next(self.text_encoder.parameters()).device
        prompt_embeds = self.text_encoder(
            text_input_ids.to(text_encoder_device), mask.to(text_encoder_device)
        ).last_hidden_state
        prompt_embeds = prompt_embeds.to(dtype=dtype, device=device)
        prompt_embeds = [u[:v] for u, v in zip(prompt_embeds, seq_lens)]
        prompt_embeds = torch.stack(
            [
                torch.cat([u, u.new_zeros(max_sequence_length - u.size(0), u.size(1))])
                for u in prompt_embeds
            ],
            dim=0,
        )

        return prompt_embeds

    def normalize_latents(
        self,
        latents: torch.Tensor,
        latents_mean: torch.Tensor,
        latents_std: torch.Tensor,
    ) -> torch.Tensor:
        latents_mean = latents_mean.view(1, -1, 1, 1, 1).to(device=latents.device)
        latents_std = latents_std.view(1, -1, 1, 1, 1).to(device=latents.device)
        latents = ((latents.float() - latents_mean) * latents_std).to(latents)
        return latents

    def preprocess_action(self, action):
        action_model_input = torch.tensor(action)

        padded = F.pad(action_model_input, [0, 0, 0, 0, 0, 1], mode="constant", value=0)

        action_model_input = padded[self.job_config.inverse_used_action_channel_ids]

        action_model_input = (action_model_input - self.actions_q01) / (
            self.actions_q99 - self.actions_q01 + 1e-6
        ) * 2.0 - 1.0
        return action_model_input.unsqueeze(0).unsqueeze(-1)

    def postprocess_action(self, action):
        action = action.cpu()

        action = action[0, ..., 0]
        action = (action + 1) / 2 * (
            self.actions_q99 - self.actions_q01 + 1e-6
        ) + self.actions_q01
        action = action.squeeze(0).detach().cpu().numpy()
        return action[self.job_config.used_action_channel_ids]

    @staticmethod
    def _batch(input_dict):
        input_dict["grid_id"] = input_dict["grid_id"][None]
        input_dict["timesteps"] = input_dict["timesteps"][None]
        return input_dict

    def _prepare_latent_input(
        self,
        latent_model_input,
        action_model_input,
        latent_t=0,
        action_t=0,
        latent_cond=None,
        action_cond=None,
        frame_st_id=0,
        patch_size=(1, 2, 2),
    ):

        input_dict = {}
        if latent_model_input is not None:
            input_dict["latent_res_lst"] = {
                "noisy_latents": latent_model_input,
                "timesteps": torch.ones(
                    [latent_model_input.shape[2]],
                    dtype=torch.float32,
                    device=self.device,
                )
                * latent_t,
                "grid_id": get_mesh_id(
                    latent_model_input.shape[-3] // patch_size[0],
                    latent_model_input.shape[-2] // patch_size[1],
                    latent_model_input.shape[-1] // patch_size[2],
                    0,
                    1,
                    frame_st_id,
                ).to(self.device),
                "text_emb": self.prompt_embeds.to(self.dtype).clone(),
            }
            if latent_cond is not None:
                input_dict["latent_res_lst"]["noisy_latents"][:, :, 0:1] = latent_cond[
                    :, :, 0:1
                ]
                input_dict["latent_res_lst"]["timesteps"][0:1] *= 0

        if action_model_input is not None:
            input_dict["action_res_lst"] = {
                "noisy_latents": action_model_input,
                "timesteps": torch.ones(
                    [action_model_input.shape[2]],
                    dtype=torch.float32,
                    device=self.device,
                )
                * action_t,
                "grid_id": get_mesh_id(
                    action_model_input.shape[-3],
                    action_model_input.shape[-2],
                    action_model_input.shape[-1],
                    1,
                    1,
                    frame_st_id,
                    action=True,
                ).to(self.device),
                "text_emb": self.prompt_embeds.to(self.dtype).clone(),
            }

            if action_cond is not None:
                input_dict["action_res_lst"]["noisy_latents"][:, :, 0:1] = action_cond[
                    :, :, 0:1
                ]
                input_dict["action_res_lst"]["timesteps"][0:1] *= 0
            input_dict["action_res_lst"]["noisy_latents"][:, ~self.action_mask] *= 0
        return input_dict

    def _encode_obs(self, obs):
        images = obs["obs"]
        if not isinstance(images, list):
            images = [images]
        if len(images) < 1:
            return None
        videos = []
        for k_i, k in enumerate(self.job_config.obs_cam_keys):
            if self.env_type == "robotwin_tshape":
                if k_i == 0:
                    height_i, width_i = self.height, self.width
                else:
                    height_i, width_i = self.height // 2, self.width // 2
            else:
                height_i, width_i = self.height, self.width

            history_video_k = (
                torch.from_numpy(np.stack([each[k] for each in images]))
                .float()
                .permute(3, 0, 1, 2)
            )
            history_video_k = F.interpolate(
                history_video_k,
                size=(height_i, width_i),
                mode="bilinear",
                align_corners=False,
            ).unsqueeze(0)
            videos.append(history_video_k)

        if self.env_type == "robotwin_tshape":
            videos_high = videos[0] / 255.0 * 2.0 - 1.0
            videos_left_and_right = torch.cat(videos[1:], dim=0) / 255.0 * 2.0 - 1.0
            vae_device = next(self.streaming_vae.vae.parameters()).device
            enc_out_high = self.streaming_vae.encode_chunk(
                videos_high.to(vae_device).to(self.dtype)
            )
            enc_out_left_and_right = self.streaming_vae_half.encode_chunk(
                videos_left_and_right.to(vae_device).to(self.dtype)
            )
            enc_out = torch.cat(
                [
                    torch.cat(enc_out_left_and_right.split(1, dim=0), dim=-1),
                    enc_out_high,
                ],
                dim=-2,
            )
        else:
            videos = torch.cat(videos, dim=0) / 255.0 * 2.0 - 1.0
            vae_device = next(self.streaming_vae.vae.parameters()).device
            videos_chunk = videos.to(vae_device).to(self.dtype)
            enc_out = self.streaming_vae.encode_chunk(videos_chunk)

        mu, _logvar = torch.chunk(enc_out, 2, dim=1)
        latents_mean = torch.tensor(self.vae.config.latents_mean).to(mu.device)
        latents_std = torch.tensor(self.vae.config.latents_std).to(mu.device)
        mu_norm = self.normalize_latents(mu, latents_mean, 1.0 / latents_std)
        video_latent = torch.cat(mu_norm.split(1, dim=0), dim=-1)
        return video_latent.to(self.device)

    def _reset(self, prompt=None):

        self.frame_st_id = 0
        self.init_latent = None
        self.previous_action_latent = None

        self.transformer.clear_cache(self.cache_name)
        self.streaming_vae.clear_cache()

        self.action_per_frame = self.job_config.action_per_frame
        self.height, self.width = self.job_config.height, self.job_config.width

        if self.env_type == "robotwin_tshape":
            self.latent_height, self.latent_width = (
                ((self.height // 16) * 3) // 2,
                self.width // 16,
            )
            self.streaming_vae_half.clear_cache()
        else:
            self.latent_height, self.latent_width = (
                self.height // 16,
                self.width // 16 * len(self.job_config.obs_cam_keys),
            )

        patch_size = self.job_config.patch_size
        latent_token_per_chunk = (
            self.job_config.frame_chunk_size * self.latent_height * self.latent_width
        ) // (patch_size[0] * patch_size[1] * patch_size[2])
        action_token_per_chunk = (
            self.job_config.frame_chunk_size * self.action_per_frame
        )
        self.transformer.create_empty_cache(
            self.cache_name,
            self.job_config.attn_window,
            latent_token_per_chunk,
            action_token_per_chunk,
            dtype=self.dtype,
            device=self.device,
            batch_size=1,
        )

        self.action_mask = torch.zeros([self.job_config.action_dim]).bool()
        self.action_mask[self.job_config.used_action_channel_ids] = True

        self.actions_q01 = torch.tensor(
            self.job_config.norm_stat["q01"], dtype=torch.float32
        ).reshape(-1, 1, 1)
        self.actions_q99 = torch.tensor(
            self.job_config.norm_stat["q99"], dtype=torch.float32
        ).reshape(-1, 1, 1)

        self.prompt_embeds = self._encode_prompt(prompt) if prompt is not None else None
        torch.cuda.empty_cache()

    def _initialize_actions(self, noise):
        shift = self.job_config.action_snr_shift
        if self.previous_action_latent is None:
            self.action_scheduler.set_timesteps(2)
            return noise
        sigma = 0.5 if self.job_config.suite in ("robotwin", "long") else 0.9
        # Invert the scheduler shift so refinement and corruption use the same physical noise.
        strength = sigma / (shift + sigma * (1.0 - shift))
        self.action_scheduler.set_timesteps(
            self.action_steps, denoising_strength=strength
        )
        proposal = self.previous_action_latent[:, :, -1:].expand_as(noise).clone()
        return torch.lerp(proposal.to(noise), noise, sigma)

    @torch.no_grad()
    def _infer(self, obs, frame_st_id=0):
        frame_chunk_size = self.job_config.frame_chunk_size
        if frame_st_id == 0:
            init_latent = self._encode_obs(obs)
            self.init_latent = init_latent

        latents = torch.randn(
            1,
            48,
            frame_chunk_size,
            self.latent_height,
            self.latent_width,
            device=self.device,
            dtype=self.dtype,
        )
        action_noise = torch.randn(
            1,
            self.job_config.action_dim,
            frame_chunk_size,
            self.action_per_frame,
            1,
            device=self.device,
            dtype=self.dtype,
        )

        actions = self._initialize_actions(action_noise)
        self.scheduler.set_timesteps(1)
        # The endpoint pass commits the denoised prediction to the KV cache.
        timesteps = F.pad(self.scheduler.timesteps, (0, 1))
        action_timesteps = F.pad(self.action_scheduler.timesteps, (0, 1))
        for i, t in enumerate(timesteps):
            last_step = i == len(timesteps) - 1
            latent_cond = (
                init_latent[:, :, 0:1].to(self.dtype) if frame_st_id == 0 else None
            )
            input_dict = self._prepare_latent_input(
                latents, None, t, t, latent_cond, None, frame_st_id=frame_st_id
            )

            video_noise_pred = self.transformer(
                self._batch(input_dict["latent_res_lst"]),
                update_cache=1 if last_step else 0,
                cache_name=self.cache_name,
                action_mode=False,
            )

            if not last_step:
                video_noise_pred = data_seq_to_patch(
                    self.job_config.patch_size,
                    video_noise_pred,
                    frame_chunk_size,
                    self.latent_height,
                    self.latent_width,
                    batch_size=1,
                )
                latents = self.scheduler.step(video_noise_pred, t, latents)

            if frame_st_id == 0:
                latents[:, :, 0:1] = latent_cond

        for i, t in enumerate(action_timesteps):
            last_step = i == len(action_timesteps) - 1
            action_cond = (
                torch.zeros(
                    [1, self.job_config.action_dim, 1, self.action_per_frame, 1],
                    device=self.device,
                    dtype=self.dtype,
                )
                if frame_st_id == 0
                else None
            )

            input_dict = self._prepare_latent_input(
                None, actions, t, t, None, action_cond, frame_st_id=frame_st_id
            )
            action_noise_pred = self.transformer(
                self._batch(input_dict["action_res_lst"]),
                update_cache=1 if last_step else 0,
                cache_name=self.cache_name,
                action_mode=True,
            )

            if not last_step:
                action_noise_pred = rearrange(
                    action_noise_pred, "b (f n) c -> b c f n 1", f=frame_chunk_size
                )

                actions = self.action_scheduler.step(action_noise_pred, t, actions)
            if frame_st_id == 0:
                actions[:, :, 0:1] = action_cond

        actions[:, ~self.action_mask] *= 0

        self.previous_action_latent = actions.detach().clone()
        actions = self.postprocess_action(actions)
        torch.cuda.empty_cache()
        return actions, latents

    def _compute_kv_cache(self, obs):

        self.transformer.clear_pred_cache(self.cache_name)
        latent_model_input = self._encode_obs(obs)
        if self.frame_st_id == 0:
            latent_model_input = (
                torch.cat([self.init_latent, latent_model_input], dim=2)
                if latent_model_input is not None
                else self.init_latent
            )

        action_model_input = self.preprocess_action(obs["state"])
        action_model_input = action_model_input.to(latent_model_input)
        input_dict = self._prepare_latent_input(
            latent_model_input, action_model_input, frame_st_id=self.frame_st_id
        )

        with torch.no_grad():
            self.transformer(
                self._batch(input_dict["latent_res_lst"]),
                update_cache=2,
                cache_name=self.cache_name,
                action_mode=False,
            )

            self.transformer(
                self._batch(input_dict["action_res_lst"]),
                update_cache=2,
                cache_name=self.cache_name,
                action_mode=True,
            )
        torch.cuda.empty_cache()
        self.frame_st_id += latent_model_input.shape[2]

    @torch.no_grad()
    def infer(self, obs):
        if obs.get("reset"):
            self._reset(obs.get("prompt"))
            return {}
        if obs.get("compute_kv_cache"):
            self._compute_kv_cache(obs)
            return {}
        action, _ = self._infer(obs, frame_st_id=self.frame_st_id)
        return {"action": action}
