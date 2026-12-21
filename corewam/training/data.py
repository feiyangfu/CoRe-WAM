from collections import defaultdict

import torch

from ..utils import get_mesh_id, sample_timestep_id


class LatentLengthBucketBatchSampler:
    def __init__(
        self, dataset, batch_size, seed=0, drop_last=True, source_frames_per_latent=16
    ):
        self.batch_size = int(batch_size)
        self.seed = int(seed)
        self.drop_last = bool(drop_last)
        self.source_frames_per_latent = int(source_frames_per_latent)
        if self.source_frames_per_latent < 1:
            raise ValueError("source_frames_per_latent must be positive")
        self.epoch = 0
        self.buckets = defaultdict(list)

        for dataset_id, subdataset in enumerate(dataset.datasets):
            offset = dataset.cumulative_sizes[dataset_id - 1] if dataset_id else 0
            for local_index, meta in enumerate(subdataset.new_metas):
                source_frames = int(meta["end_frame"]) - int(meta["start_frame"])
                latent_frames = (
                    source_frames + self.source_frames_per_latent - 1
                ) // self.source_frames_per_latent
                self.buckets[latent_frames].append(offset + local_index)

        if not self.buckets:
            raise ValueError("No samples available for latent-length bucketing")

    def __iter__(self):
        generator = torch.Generator().manual_seed(self.seed + self.epoch)
        batches = []
        for indices in self.buckets.values():
            order = torch.randperm(len(indices), generator=generator).tolist()
            shuffled = [indices[index] for index in order]
            stop = len(shuffled)
            if self.drop_last:
                stop -= stop % self.batch_size
            for start in range(0, stop, self.batch_size):
                batch = shuffled[start : start + self.batch_size]
                if len(batch) == self.batch_size or not self.drop_last:
                    batches.append(batch)

        order = torch.randperm(len(batches), generator=generator).tolist()
        self.epoch += 1
        for index in order:
            yield batches[index]

    def __len__(self):
        if self.drop_last:
            return sum(
                len(indices) // self.batch_size for indices in self.buckets.values()
            )
        return sum(
            (len(indices) + self.batch_size - 1) // self.batch_size
            for indices in self.buckets.values()
        )


class DataMixin:
    def _get_next_batch(self):
        if self.train_loader_iter is None:
            self.train_loader_iter = iter(self.train_loader)
        try:
            batch = next(self.train_loader_iter)
        except StopIteration:
            self.train_loader_iter = iter(self.train_loader)
            batch = next(self.train_loader_iter)
        return batch

    @torch.no_grad()
    def _add_noise(
        self,
        latent,
        train_scheduler,
        action_mask=None,
        action_mode=False,
        noisy_cond_prob=0.0,
    ):
        B, _C, F, _H, _W = latent.shape

        timestep_ids = sample_timestep_id(
            batch_size=F,
            num_train_timesteps=train_scheduler.num_train_timesteps,
        )
        noise = torch.zeros_like(latent).normal_()
        timesteps = train_scheduler.timesteps[timestep_ids].to(device=self.device)
        noisy_latents = train_scheduler.add_noise(latent, noise, timesteps, t_dim=2)
        targets = noise - latent

        patch_f, patch_h, patch_w = self.patch_size
        if action_mode:
            patch_f = patch_h = patch_w = 1

        latent_grid_id = get_mesh_id(
            latent.shape[-3] // patch_f,
            latent.shape[-2] // patch_h,
            latent.shape[-1] // patch_w,
            t=1 if action_mode else 0,
            f_w=1,
            f_shift=0,
            action=action_mode,
        ).to(self.device)
        latent_grid_id = latent_grid_id[None].repeat(B, 1, 1)

        if torch.rand(1).item() < noisy_cond_prob:
            cond_timestep_ids = sample_timestep_id(
                batch_size=F,
                min_timestep_bd=0.5,
                max_timestep_bd=1.0,
                num_train_timesteps=train_scheduler.num_train_timesteps,
            )
            noise = torch.zeros_like(latent).normal_()
            cond_timesteps = train_scheduler.timesteps[cond_timestep_ids].to(
                device=self.device
            )
            latent = train_scheduler.add_noise(latent, noise, cond_timesteps, t_dim=2)
        else:
            cond_timesteps = torch.zeros_like(timesteps)

        if action_mask is not None:
            noisy_latents *= action_mask.float()
            targets *= action_mask.float()
            latent *= action_mask.float()

        return {
            "timesteps": timesteps[None].repeat(B, 1),
            "noisy_latents": noisy_latents,
            "targets": targets,
            "latent": latent,
            "cond_timesteps": cond_timesteps[None].repeat(B, 1),
            "grid_id": latent_grid_id,
        }

    @torch.no_grad()
    def _prepare_input_dict(self, batch_dict):
        latent_dict = self._add_noise(
            latent=batch_dict["latents"],
            train_scheduler=self.train_scheduler_latent,
            action_mask=None,
            action_mode=False,
            noisy_cond_prob=self.config.noisy_cond_prob,
        )

        action_dict = self._add_noise(
            latent=batch_dict["actions"],
            train_scheduler=self.train_scheduler_action,
            action_mask=batch_dict["actions_mask"],
            action_mode=True,
            noisy_cond_prob=0.0,
        )

        latent_dict["text_emb"] = batch_dict["text_emb"]
        action_dict["text_emb"] = batch_dict["text_emb"]
        action_dict["actions_mask"] = batch_dict["actions_mask"]

        input_dict = {
            "latent_dict": latent_dict,
            "action_dict": action_dict,
            "chunk_size": self.config.frame_chunk_size,
            "window_size": self.config.attn_window,
        }
        return input_dict

    def convert_input_format(self, input_dict):
        for key, value in input_dict.items():
            input_dict[key] = value.to(self.device)
        return input_dict
