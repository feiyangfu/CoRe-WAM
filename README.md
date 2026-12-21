# CoRe-WAM

CoRe-WAM accelerates sequential world-action models that predict future video before generating actions. It distills LingBot-VA to **one video step and one action step** per recurrent chunk. This repository includes training, inference, and evaluation code for RoboTwin 2.0 and LIBERO.

## TODO

- [x]Release code on Lingbot-VA.
- []Release checkpoints.
- []Release code on FastWAM-IDM and Motus.

## Setup

Run all commands from the repository root. The model code is included here.

- **Training and serving** use the [LingBot-VA environment](https://github.com/Robbyant/lingbot-va#installation) with Python 3.10, PyTorch 2.9, and one BF16-capable CUDA GPU. Training also requires [LeRobot 0.3.3](https://github.com/Robbyant/lingbot-va#additional-dependencies), its dataset dependencies, and SciPy.
- **Evaluation** uses a separate client environment with [RoboTwin 2.0](https://github.com/Robbyant/lingbot-va#evaluation-on-robotwin-20) or [LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO) and the corresponding simulation assets.
- Install `websockets==15.0.1` and `msgpack` in both environments.

## Dataset

Choose one suite per training run. Set `TEACHER` to the model directory containing `transformer/` and `DATA` to the corresponding prepared dataset directory.

| Suite | LingBot-VA teacher | Training data |
| --- | --- | --- |
| `robotwin` | [RoboTwin](https://huggingface.co/robbyant/lingbot-va-posttrain-robotwin) | [RoboTwin Clean + Augmented](https://huggingface.co/datasets/robbyant/robotwin-clean-and-aug-lerobot) |
| `spatial` | [Spatial](https://huggingface.co/JunhaoWu7/lingbot-va-libero-spatial) | [LIBERO](https://huggingface.co/datasets/JunhaoWu7/libero_lingbot_va) / `libero_spatial/` |
| `object` | [Object](https://huggingface.co/JunhaoWu7/lingbot-va-libero-object) | [LIBERO](https://huggingface.co/datasets/JunhaoWu7/libero_lingbot_va) / `libero_object/` |
| `goal` | [Goal](https://huggingface.co/JunhaoWu7/lingbot-va-libero-goal) | [LIBERO](https://huggingface.co/datasets/JunhaoWu7/libero_lingbot_va) / `libero_goal/` |
| `long` | [Long](https://huggingface.co/robbyant/lingbot-va-posttrain-libero-long) | [LIBERO-Long](https://huggingface.co/datasets/robbyant/libero-long-lerobot) |

The loader expects [LingBot-VA's LeRobot v2.1 format](https://github.com/Robbyant/lingbot-va#custom-dataset-preparation) with actions in `data/`, segment boundaries in `meta/episodes.jsonl` (`action_config`), and precomputed video latents and text embeddings in `latents/`. If `$DATA/empty_emb.pt` is missing, place the [empty prompt embedding](https://huggingface.co/datasets/robbyant/robotwin-clean-and-aug-lerobot/blob/main/empty_emb.pt) there.

## Train

Use a fresh output directory. This example runs 2,000 critic updates and 400 student updates, with eight microbatches per update.

```sh
SUITE=robotwin
TEACHER=/path/to/lingbot-va-posttrain-robotwin
DATA=/path/to/robotwin-clean-and-aug-lerobot

torchrun --standalone --nproc-per-node=1 -m corewam.train \
  --suite "$SUITE" --teacher-model-path "$TEACHER" --dataset-path "$DATA" \
  --output-dir "runs/$SUITE" --steps 2000 --accum 8 --save-interval 1000
```

## Serve

Use the same suite as in training. Set `BASE` to a directory containing `tokenizer/`, `text_encoder/`, and `vae/`. The RoboTwin and Long teachers include these components. For the community Spatial, Object, and Goal teachers, use [LingBot-VA Base](https://huggingface.co/robbyant/lingbot-va-base).

```sh
BASE="$TEACHER"  # RoboTwin or Long
torchrun --standalone --nproc-per-node=1 -m corewam.serve \
  --suite "$SUITE" --checkpoint "runs/$SUITE/checkpoints/step_2000" --base-model "$BASE"
```

The server accepts a step directory, `online_student/`, `transformer/`, or a model export. Omit `--base-model` for a self-contained export. When moving an export, copy the targets of any symlinks.

Both modes start with one video step and two action steps. Subsequent chunks use `1v1a` by default. Add `--nfe 1v2a` to the server command to keep two action steps throughout the rollout.

## Evaluate

In a second terminal, run one client matching the server's suite. The default address is `127.0.0.1:29536`. Both clients write per-task success counts and rates as JSON. Use `--out-dir` to keep runs separate.

**RoboTwin 2.0** — Set `ROBOTWIN_ROOT` to the simulator checkout. Use `--split randomized` for the Randomized split.

```sh
ROBOTWIN_ROOT=/path/to/RoboTwin
python -m evaluation.robotwin --root "$ROBOTWIN_ROOT" \
  --task blocks_ranking_rgb --split clean --episodes 100
```

**LIBERO** — With a `spatial` server, this evaluates tasks 0–9 with 50 episodes per task.

```sh
python -m evaluation.libero --suite spatial --task-range 0 10 --episodes 50
```

## Acknowledgments

We adapted code from [LingBot-VA](https://github.com/Robbyant/lingbot-va) and [Flash-WAM](https://github.com/NU-World-Model-Embodied-AI/Flash-WAM). We thank both teams for releasing their implementations.
