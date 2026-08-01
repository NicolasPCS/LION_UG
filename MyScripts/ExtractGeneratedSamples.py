import argparse
from pathlib import Path

import numpy as np
import torch


DEFAULT_INPUT = (
    "/home/isipiran/exp/0703/geometric_petal/607553h_train_lion_B10/eval/"
    "samples_1097999s1Hdc191diet20.pt"
)
DEFAULT_OUTPUT_DIR = (
    "/home/isipiran/exp/0703/geometric_petal/607553h_train_lion_B10/eval/samples"
)


def load_torch(path: Path):
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(path, map_location="cpu")


def get_samples(data: object) -> torch.Tensor:
    if isinstance(data, torch.Tensor):
        samples = data
    elif isinstance(data, dict):
        candidate_keys = ("samples", "generated", "gen", "gen_pcs", "ref")
        for key in candidate_keys:
            if key in data and isinstance(data[key], torch.Tensor):
                samples = data[key]
                break
        else:
            keys = ", ".join(str(key) for key in data.keys())
            raise ValueError(f"No tensor samples found in dict. Available keys: {keys}")
    else:
        raise TypeError(f"Expected a tensor or dict, got {type(data)}")

    samples = samples.detach().cpu()
    if samples.ndim != 3:
        raise ValueError(f"Expected samples with shape [B, N, C], got {tuple(samples.shape)}")

    # LION eval outputs are [B, N, 3]. Accept [B, 3, N] too for reuse.
    if samples.shape[-1] < 3 and samples.shape[1] >= 3:
        samples = samples.transpose(1, 2).contiguous()

    if samples.shape[-1] < 3:
        raise ValueError(f"Expected at least xyz coordinates, got {tuple(samples.shape)}")

    return samples


def write_ascii_ply(path: Path, points: torch.Tensor) -> None:
    xyz = points[:, :3].numpy()
    with path.open("w", encoding="ascii") as f:
        f.write("ply\n")
        f.write("format ascii 1.0\n")
        f.write(f"element vertex {xyz.shape[0]}\n")
        f.write("property float x\n")
        f.write("property float y\n")
        f.write("property float z\n")
        f.write("end_header\n")
        np.savetxt(f, xyz, fmt="%.8f %.8f %.8f")


def sample_filename(index: int, digits: int, prefix: str, fmt: str) -> str:
    stem = f"{index:0{digits}d}"
    if prefix:
        stem = f"{prefix}{stem}"
    return f"{stem}.{fmt}"


def export_samples(args: argparse.Namespace) -> None:
    input_path = Path(args.input)
    output_dir = Path(args.output_dir)

    if not input_path.is_file():
        raise FileNotFoundError(f"Input file does not exist: {input_path}")

    output_dir.mkdir(parents=True, exist_ok=True)

    data = load_torch(input_path)
    samples = get_samples(data)
    total = samples.shape[0]

    start = args.start_index
    end = total if args.limit is None else min(total, start + args.limit)
    if start < 0 or start >= total:
        raise ValueError(f"start_index must be in [0, {total - 1}], got {start}")
    if end <= start:
        raise ValueError(f"No samples selected: start={start}, end={end}")

    print(f"Loaded {total} samples from {input_path}")
    print(f"Tensor shape: {tuple(samples.shape)}")
    print(f"Exporting samples [{start}, {end}) to {output_dir}")

    for sample_index in range(start, end):
        local_index = sample_index - start if args.renumber else sample_index
        output_name = sample_filename(local_index, args.digits, args.prefix, args.format)
        output_path = output_dir / output_name
        if output_path.exists() and not args.overwrite:
            raise FileExistsError(
                f"Output already exists: {output_path}. Use --overwrite to replace files."
            )

        points = samples[sample_index]
        if args.format == "pt":
            torch.save(points, output_path)
        elif args.format == "npy":
            np.save(output_path, points.numpy())
        elif args.format == "ply":
            write_ascii_ply(output_path, points)
        else:
            raise ValueError(f"Unsupported format: {args.format}")

    print(f"Done. Wrote {end - start} files.")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Extract a LION generated-samples .pt tensor into per-shape files."
    )
    parser.add_argument("--input", default=DEFAULT_INPUT, help="Path to the generated .pt file.")
    parser.add_argument("--output-dir", default=DEFAULT_OUTPUT_DIR, help="Directory for samples.")
    parser.add_argument(
        "--format",
        default="npy",
        choices=("pt", "npy", "ply"),
        help="Output format for each generated shape.",
    )
    parser.add_argument("--limit", type=int, default=None, help="Export at most this many samples.")
    parser.add_argument("--start-index", type=int, default=0, help="First sample index to export.")
    parser.add_argument(
        "--renumber",
        action="store_true",
        help="Start output filenames at 0000 even when --start-index is not zero.",
    )
    parser.add_argument("--digits", type=int, default=4, help="Zero-padding digits for filenames.")
    parser.add_argument("--prefix", default="", help="Optional filename prefix.")
    parser.add_argument("--overwrite", action="store_true", help="Replace existing output files.")
    return parser.parse_args()


if __name__ == "__main__":
    export_samples(parse_args())
