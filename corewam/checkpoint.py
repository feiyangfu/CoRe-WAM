from pathlib import Path

WEIGHTS = "diffusion_pytorch_model.safetensors"


def transformer_dir(checkpoint):
    root = Path(checkpoint).absolute()
    if root.name == WEIGHTS:
        root = root.parent
    for relative in (
        "online_student/transformer",
        "transformer",
        ".",
        "target_student/transformer",
    ):
        candidate = root / relative
        if candidate.is_symlink() and not candidate.exists():
            # Older exports may point at the container mount of this same runs directory.
            dest = candidate.readlink()
            if "runs" in dest.parts and ".." not in dest.parts:
                index = dest.parts.index("runs")
                for parent in root.parents:
                    if index and parent.name == dest.parts[index - 1]:
                        candidate = parent.joinpath(*dest.parts[index:])
                        break
        if (candidate / "config.json").is_file() and (
            (candidate / WEIGHTS).is_file()
            or (candidate / (WEIGHTS + ".index.json")).is_file()
        ):
            return candidate
    raise FileNotFoundError(f"Missing transformer weights or config.json under {root}")


def components(checkpoint, base_model=None):
    root = Path(base_model or checkpoint)
    for name in ("vae", "text_encoder", "tokenizer"):
        if not (root / name).is_dir():
            raise FileNotFoundError(
                f"Missing {root / name}. Supply a complete LingBot model via --base-model."
            )
    return transformer_dir(checkpoint), root
