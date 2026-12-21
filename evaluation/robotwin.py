import argparse
import importlib
import os
import sys
from pathlib import Path

import numpy as np
import yaml
from scipy.spatial.transform import Rotation

from .common import connect, options, record


def config(task, split, root, output):
    def read(path):
        return yaml.safe_load(path.read_text(encoding="utf-8"))

    name = f"demo_{split}"
    cfg = read(Path("task_config") / f"{name}.yml")
    camera = read(root / "_camera_config.yml")[cfg["camera"]["head_camera_type"]]
    cfg.update(
        task_name=task,
        task_config=name,
        policy_name="corewam",
        ckpt_setting="corewam",
        save_root=str(output),
        eval_mode=True,
        eval_video_log=False,
        head_camera_h=camera["h"],
        head_camera_w=camera["w"],
    )
    robots = read(root / "_embodiment_config.yml")
    arms = cfg["embodiment"]
    if len(arms) not in (1, 3):
        raise ValueError(f"Unknown embodiment {arms}")
    cfg["dual_arm_embodied"] = len(arms) == 1
    if len(arms) == 3:
        cfg["embodiment_dis"] = arms[2]
    for side, arm in zip(
        ("left", "right"), (arms[0], arms[0] if len(arms) == 1 else arms[1])
    ):
        robot = robots[arm]["file_path"]
        cfg[f"{side}_robot_file"] = robot
        cfg[f"{side}_embodiment_config"] = read(Path(robot) / "config.yml")
    return cfg


def images(obs):
    return {
        f"observation.images.{key}": obs["observation"][camera]["rgb"]
        for key, camera in (
            ("cam_high", "head_camera"),
            ("cam_left_wrist", "left_camera"),
            ("cam_right_wrist", "right_camera"),
        )
    }


def absolute_pose(delta, initial):
    rotation = Rotation.from_quat(initial[3:7]) * Rotation.from_quat(delta[3:7])
    quat = rotation.as_quat()
    return np.concatenate(
        [delta[:3] + initial[:3], quat / np.linalg.norm(quat), delta[7:8]]
    )


def rollout(model, env):
    prompt = env.get_instruction()
    model.infer({"reset": True, "prompt": prompt})
    pose = env.get_obs()["endpose"]
    initial = [
        np.asarray(pose[f"{side}_endpose"], dtype=np.float64)
        for side in ("left", "right")
    ]
    first_obs = images(env.get_obs())
    first = True
    while env.take_action_cnt < env.step_lim:
        action = model.infer({"obs": first_obs, "prompt": prompt})["action"]
        if action.shape != (16, 2, 16):
            raise ValueError(f"Expected a RoboTwin action chunk, got {action.shape}")
        frames = []
        for i in range(int(first), action.shape[1]):
            for j in range(action.shape[2]):
                delta = action[:, i, j]
                command = np.concatenate(
                    [
                        absolute_pose(delta[:8], initial[0]),
                        absolute_pose(delta[8:], initial[1]),
                    ]
                )
                env.take_action(command, action_type="ee")
                if (j + 1) % 4 == 0:
                    frames.append(images(env.get_obs()))
        first = False
        model.infer({"obs": frames, "compute_kv_cache": True, "state": action})
        if env.eval_success:
            return True
    return False


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--task", required=True)
    parser.add_argument("--split", choices=("clean", "randomized"), default="clean")
    parser.add_argument("--seed", type=int, default=0)
    args = options(parser, "robotwin")
    output = args.out_dir.resolve() / args.split
    root = args.root.resolve()
    sys.path.insert(0, str(root))
    os.chdir(root)
    from description.utils.generate_episode_instructions import (
        generate_episode_descriptions,
    )
    from envs import CONFIGS_PATH
    from envs.utils.create_actor import UnStableError

    cfg = config(args.task, args.split, Path(CONFIGS_PATH), output)
    task_class = getattr(importlib.import_module(f"envs.{args.task}"), args.task)
    env = task_class()
    model = connect(args)
    start = 10000 * (1 + args.seed)
    path = output / f"stseed-{start}" / "metrics" / args.task / "res.json"
    env.suc = env.test_num = 0
    seed = start
    while env.test_num < args.episodes:
        current = seed
        seed += 1
        try:
            env.setup_demo(
                now_ep_num=env.test_num,
                seed=current,
                is_test=True,
                **{**cfg, "render_freq": 0},
            )
            episode = env.play_once()
        except UnStableError:
            continue
        finally:
            env.close_env()
        if not (env.plan_success and env.check_success()):
            continue
        env.setup_demo(now_ep_num=env.test_num, seed=current, is_test=True, **cfg)
        try:
            descriptions = generate_episode_descriptions(
                args.task, [episode["info"]], args.episodes
            )
            env.set_instruction(instruction=np.random.choice(descriptions[0]["seen"]))
            env.suc += int(rollout(model, env))
        finally:
            env.close_env(clear_cache=(env.test_num + 2) % cfg["clear_cache_freq"] == 0)
            if env.render_freq:
                env.viewer.close()
        env.test_num += 1
        record(path, env.suc, env.test_num)


if __name__ == "__main__":
    main()
