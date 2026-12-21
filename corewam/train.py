import argparse
import os
import random
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist

from .config import SUITES, make_config
from .distributed.util import init_distributed
from .training.trainer import Trainer


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--suite", choices=SUITES, required=True)
    parser.add_argument("--teacher-model-path", type=Path, required=True)
    parser.add_argument("--dataset-path", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=2000)
    parser.add_argument("--accum", type=int, default=8)
    parser.add_argument("--save-interval", type=int, default=1000)
    args = parser.parse_args()
    if min(args.steps, args.accum, args.save_interval) < 1:
        parser.error("Steps, accumulation and save interval must be positive.")
    if int(os.getenv("WORLD_SIZE", "1")) != 1 or "LOCAL_RANK" not in os.environ:
        parser.error("Use torchrun --standalone --nproc-per-node=1 -m corewam.train.")
    cfg = make_config(args.suite)
    cfg.teacher_model_path = args.teacher_model_path.resolve()
    cfg.dataset_path = args.dataset_path.resolve()
    cfg.empty_emb_path = cfg.dataset_path / "empty_emb.pt"
    cfg.output_dir = args.output_dir
    cfg.max_train_steps = args.steps
    cfg.gradient_accumulation_steps = args.accum
    cfg.save_interval = args.save_interval
    cfg.rank = 0
    cfg.seed = 42
    cfg.batch_size = 1
    cfg.load_worker = 0
    cfg.num_train_timesteps = 1000
    cfg.cfg_prob = cfg.noisy_cond_prob = 0.0
    cfg.beta1, cfg.beta2 = 0.9, 0.999
    cfg.learning_rate = 5e-7
    cfg.critic_learning_rate = 1e-6
    cfg.max_grad_norm = 2.0
    cfg.weight_decay = 0.0
    cfg.warmup_steps = 100
    random.seed(cfg.seed)
    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    init_distributed(1, 0, 0)
    try:
        Trainer(cfg).train()
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
