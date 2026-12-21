import sys
from pathlib import Path

from torch.utils.data import ConcatDataset


def install_lerobot_v21_compat():
    from itertools import accumulate

    import torch
    from lerobot.datasets import utils as lerobot_utils

    if "lerobot.constants" not in sys.modules:
        try:
            __import__("lerobot.constants")
        except ImportError:
            from lerobot.utils import constants as lerobot_constants

            sys.modules["lerobot.constants"] = lerobot_constants

    if hasattr(lerobot_utils, "get_episode_data_index"):
        return

    def get_episode_data_index(episode_dicts, episodes=None):
        episode_lengths = {
            episode_index: episode["length"]
            for episode_index, episode in episode_dicts.items()
        }
        if episodes is not None:
            episode_lengths = {
                episode_index: episode_lengths[episode_index]
                for episode_index in episodes
            }
        cumulative_lengths = list(accumulate(episode_lengths.values()))
        return {
            "from": torch.LongTensor([0] + cumulative_lengths[:-1]),
            "to": torch.LongTensor(cumulative_lengths),
        }

    lerobot_utils.get_episode_data_index = get_episode_data_index


def _discover_shallow_lerobot_repos(dataset_root):
    dataset_root = Path(dataset_root)
    info_files = set()
    direct_info = dataset_root / "meta" / "info.json"
    if direct_info.is_file():
        info_files.add(direct_info)
    info_files.update(dataset_root.glob("*/meta/info.json"))
    info_files.update(dataset_root.glob("*/*/meta/info.json"))
    return sorted(str(path.parent.parent) for path in info_files)


class LatentDataset(ConcatDataset):
    def __init__(self, config):
        install_lerobot_v21_compat()
        from .latents import LatentLeRobotDataset

        repos = _discover_shallow_lerobot_repos(config.dataset_path)
        if not repos:
            raise FileNotFoundError(f"No LeRobot metadata under {config.dataset_path}")
        super().__init__(
            [LatentLeRobotDataset(repo_id=repo, config=config) for repo in repos]
        )
