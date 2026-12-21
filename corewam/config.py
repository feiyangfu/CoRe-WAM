import json
from pathlib import Path
from types import SimpleNamespace

import torch

SUITES = ("robotwin", "spatial", "object", "goal", "long")


def make_config(suite):
    if suite not in SUITES:
        raise ValueError(f"Unknown suite: {suite}")
    robot = suite == "robotwin"
    stats = json.loads(Path(__file__).with_name("quantiles.json").read_text())[suite]
    if robot:
        channels = [*range(7), 28, *range(7, 14), 29]
        cameras = ["cam_high", "cam_left_wrist", "cam_right_wrist"]
    else:
        channels = list(range(7))
        stats = {key: values + [0.0] * 23 for key, values in stats.items()}
        cameras = ["agentview_rgb", "eye_in_hand_rgb"]
    inverse = [len(channels)] * 30
    for i, ch in enumerate(channels):
        inverse[ch] = i
    return SimpleNamespace(
        suite=suite,
        local_rank=0,
        param_dtype=torch.bfloat16,
        patch_size=(1, 2, 2),
        env_type="robotwin_tshape" if robot else "none",
        height=256 if robot else 128,
        width=320 if robot else 128,
        action_dim=30,
        action_per_frame=16 if robot else 4,
        frame_chunk_size=2 if robot else 4,
        attn_window=72 if robot else 30,
        obs_cam_keys=["observation.images." + k for k in cameras],
        used_action_channel_ids=channels,
        inverse_used_action_channel_ids=inverse,
        norm_stat=stats,
        snr_shift=5.0,
        action_snr_shift=1.0 if robot else 0.05,
        source_frames_per_latent=16 if robot else 4,
        action_clip_value=None if robot else 1.5,
    )
