"""Plot episode-wide π₀.₅ inference latency against SigLIP patch size.

Run from the repository root:
    uv run --project . --no-sync python time/plot_pi05_patch_size.py
"""

import argparse
import json
import os
from pathlib import Path
import tempfile

DEFAULT_JSON = Path(__file__).resolve().parent / "results" / "pi05_patch_size_episode_0_stages_timing.json"
STAGE_LABELS = {
    "image_encoder": "Image encoder",
    "text_embedding": "Text embedding",
    "prefix_transformer": "Prefix transformer + KV cache",
    "action_time_embedding": "Action/time embedding (all steps)",
    "action_expert": "Action expert (all steps)",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Plot π₀.₅ latency against image patch size.")
    parser.add_argument("--input-json", type=Path, default=DEFAULT_JSON)
    parser.add_argument("--output", type=Path, help="PNG path; defaults to the JSON stem with a .png extension.")
    parser.add_argument("--overwrite", action="store_true", help="Replace an existing PNG.")
    args = parser.parse_args()
    if not args.input_json.is_file():
        parser.error(f"JSON file not found: {args.input_json}")
    args.output = args.output or args.input_json.with_suffix(".png")
    if args.output.exists() and not args.overwrite:
        parser.error(f"output already exists: {args.output}; pass --overwrite to replace it")
    return args


def main() -> None:
    args = parse_args()
    data = json.loads(args.input_json.read_text(encoding="utf-8"))
    if data.get("schema_version") not in (2, 3) or not data.get("results"):
        raise ValueError("Expected a nonempty episode-wide patch-size timing JSON (schema version 2 or 3)")
    frame_indices = data["measured_frame_indices"]
    results = sorted(data["results"], key=lambda item: item["patch_size"])
    patch_sizes = [item["patch_size"] for item in results]
    if len(set(patch_sizes)) != len(patch_sizes):
        raise ValueError("Duplicate patch sizes in timing JSON")
    for item in results:
        if any(len(item[key]) != len(frame_indices) for key in ("policy_infer_ms", "image_encoder_ms")):
            raise ValueError(f"Patch size {item['patch_size']} does not cover every selected episode frame")
        if data["schema_version"] == 3:
            if len(item["staged_total_ms"]) != len(frame_indices):
                raise ValueError(f"Patch size {item['patch_size']} has incomplete staged totals")
            if any(len(item["stages_ms"][name]) != len(frame_indices) for name in STAGE_LABELS):
                raise ValueError(f"Patch size {item['patch_size']} has incomplete stage timings")

    config_dir = Path(tempfile.gettempdir()) / "openpi_matplotlib"
    config_dir.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("MPLCONFIGDIR", str(config_dir))
    import matplotlib as mpl

    mpl.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    staged = data["schema_version"] == 3
    figure, axes = plt.subplots(2 if staged else 1, 1, figsize=(12, 10 if staged else 6), constrained_layout=True)
    if not staged:
        axes = [axes]

    main_series = (
        [
            ("policy_infer_ms", "from input to output", "tab:blue"),
            ("staged_total_ms", "network forward", "tab:orange"),
        ]
        if staged
        else [
            ("policy_infer_ms", "from input to output", "tab:blue"),
            ("image_encoder_ms", "Image encoder", "tab:orange"),
        ]
    )
    for key, label, color in main_series:
        samples = np.asarray([item[key] for item in results], dtype=float)
        medians = np.median(samples, axis=1)
        lower, upper = np.percentile(samples, [25, 75], axis=1)
        axes[0].plot(patch_sizes, medians, marker="o", markersize=4, linewidth=2, color=color, label=label)
        axes[0].fill_between(patch_sizes, lower, upper, color=color, alpha=0.15)
    axes[0].set_title("Whole policy and sum of synchronized stages" if staged else "Whole policy and image encoder")

    if staged:
        for name, label in STAGE_LABELS.items():
            medians = [np.median(item["stages_ms"][name]) for item in results]
            axes[1].plot(patch_sizes, medians, marker="o", markersize=4, linewidth=2, label=label)
        axes[1].set_title("Stage latency per frame")

    for axis in axes:
        if 14 in patch_sizes:
            axis.axvline(14, color="0.4", linestyle="--", linewidth=1, label="Original 14-pixel patch")
        axis.set_yscale("log")
        axis.set_xlabel("SigLIP patch size (pixels)")
        axis.set_ylabel("Latency per frame (ms, log scale)")
        axis.set_xticks(patch_sizes)
        axis.tick_params(axis="x", labelrotation=45)
        axis.grid(alpha=0.25, which="both")
        axis.legend()
    figure.suptitle(
        f"pi05 inference latency vs image patch size | {len(frame_indices)} episode frames | "
        f"{data['num_steps']} denoising steps\n"
        "Lines: median; shaded bands: 25th-75th percentile"
    )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(args.output, dpi=180)
    plt.close(figure)
    print(f"Saved figure: {args.output}")


if __name__ == "__main__":
    main()
