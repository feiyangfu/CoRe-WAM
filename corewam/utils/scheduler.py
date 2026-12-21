# Copyright 2024-2025 The Robbyant Team Authors. All rights reserved.
import torch


class FlowMatchScheduler:
    def __init__(self, shift):
        self.num_train_timesteps = 1000
        self.shift = shift

    def set_timesteps(self, num_inference_steps, denoising_strength=1.0):
        grid = torch.linspace(denoising_strength, 0.0, num_inference_steps + 1)[:-1]
        self.sigmas = self.shift * grid / (1 + (self.shift - 1) * grid)
        self.timesteps = self.sigmas * self.num_train_timesteps

    def step(self, model_output, timestep, sample):
        index = torch.argmin((self.timesteps - timestep.cpu()).abs())
        following = self.sigmas[index + 1] if index + 1 < len(self.sigmas) else 0
        return sample + model_output * (following - self.sigmas[index])

    def add_noise(self, original_samples, noise, timestep, t_dim=2):
        indices = torch.argmin(
            (self.timesteps[:, None] - timestep.cpu()[None]).abs(), dim=0
        )
        shape = [1] * noise.ndim
        shape[t_dim] = indices.shape[0]
        sigma = self.sigmas[indices].to(original_samples).view(shape)
        return (1 - sigma) * original_samples + sigma * noise
