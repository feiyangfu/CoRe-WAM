import argparse

import numpy as np

from .common import connect, options, record


def images(obs):
    return {
        "observation.images.agentview_rgb": np.ascontiguousarray(
            obs["agentview_image"][::-1]
        ),
        "observation.images.eye_in_hand_rgb": np.ascontiguousarray(
            obs["robot0_eye_in_hand_image"][::-1]
        ),
    }


def rollout(model, env, state, prompt):
    env.reset()
    env.set_init_state(state)
    for _ in range(5):
        obs, *_ = env.step([0.0] * 7)
    first_obs = images(obs)
    model.infer({"reset": True, "prompt": prompt})
    first = True
    while env.env.timestep < 800:
        action = model.infer({"obs": first_obs, "prompt": prompt})["action"]
        if action.shape != (7, 4, 4):
            raise ValueError(f"Expected a LIBERO action chunk, got {action.shape}")
        frames = []
        for i in range(int(first), action.shape[1]):
            for j in range(action.shape[2]):
                obs, _, done, _ = env.step(action[:, i, j])
                if done:
                    return True
                frames.append(images(obs))
        model.infer({"obs": frames, "compute_kv_cache": True, "state": action})
        first = False
    return False


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--suite", required=True, choices=("spatial", "object", "goal", "long")
    )
    parser.add_argument(
        "--task-range", type=int, nargs=2, default=(0, 10), metavar=("START", "STOP")
    )
    args = options(parser, "libero")
    from libero.libero import benchmark
    from libero.libero.envs import OffScreenRenderEnv

    name = "libero_10" if args.suite == "long" else f"libero_{args.suite}"
    suite = benchmark.get_benchmark_dict()[name]()
    start, stop = args.task_range
    if not 0 <= start < stop <= suite.get_num_tasks():
        parser.error("Invalid task range")
    model = connect(args)
    for task in range(start, stop):
        states = suite.get_task_init_states(task)
        prompt = suite.get_task(task).language
        successes = 0
        for i in range(args.episodes):
            env = OffScreenRenderEnv(
                bddl_file_name=suite.get_task_bddl_file_path(task),
                camera_heights=128,
                camera_widths=128,
            )
            try:
                successes += int(rollout(model, env, states[i % len(states)], prompt))
            finally:
                env.close()
            record(args.out_dir / f"{name}_{task}.json", successes, i + 1)


if __name__ == "__main__":
    main()
