"""Plot π₀.₅ inference timings saved by profile_pi05_inference.py.

Run from the repository root:
    uv run --project . --no-sync python time/plot_pi05_inference.py
"""

import argparse
import json
import os
from pathlib import Path
import statistics
import tempfile

DEFAULT_JSON = Path(__file__).resolve().parent / "results" / "pi05_episode_0_timing.json"
STAGE_LABELS = {
    "image_encoder": "Image encoder",
    "text_embedding": "Text embedding",
    "prefix_transformer": "Prefix transformer + KV cache",
    "action_time_embedding": "Action/time embedding (all steps)",
    "action_expert": "Action expert (all steps)",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Plot π₀.₅ inference timing lines from JSON.")
    parser.add_argument("--input-json", type=Path, default=DEFAULT_JSON)
    parser.add_argument("--output", type=Path, help="Figure path; defaults to the JSON stem with a .png extension.")
    parser.add_argument("--overwrite", action="store_true", help="Replace an existing figure.")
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
    if data.get("schema_version") not in (1, 2) or not data.get("measurements"):
        raise ValueError("Expected a pi05 timing JSON with measurements")
    measurements = data["measurements"]
    num_steps = data["num_steps"]
    if any(len(measurement["steps_ms"]) != num_steps for measurement in measurements):
        raise ValueError("The step count in measurements does not match num_steps")

    config_dir = Path(tempfile.gettempdir()) / "openpi_matplotlib"
    config_dir.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("MPLCONFIGDIR", str(config_dir))
    import matplotlib as mpl

    mpl.use("Agg")
    import matplotlib.pyplot as plt

    episode_run = data["schema_version"] == 2
    x_key = "frame_index" if episode_run else "repeat"
    x_values = [measurement[x_key] for measurement in measurements]
    x_label = "Episode frame index" if episode_run else "Inference repeat"
    figure, axes = plt.subplots(3, 1, figsize=(11, 11), constrained_layout=True)
    episode_title = f" | episode {data['episode_index']}" if episode_run else ""
    figure.suptitle(f"pi05 inference timing | {data['backend']}{episode_title} | {num_steps} denoising steps")

    axes[0].plot(
        x_values,
        [measurement["standard_policy_infer_ms"] for measurement in measurements],
        marker="o",
        label="from input to output",
    )
    axes[0].plot(
        x_values,
        [measurement["staged_total_ms"] for measurement in measurements],
        marker="o",
        label="network forward",
    )
    axes[0].set_title("End-to-end latency per frame" if episode_run else "End-to-end latency per inference")

    for stage, label in STAGE_LABELS.items():
        axes[1].plot(
            x_values,
            [measurement["stages_ms"][stage] for measurement in measurements],
            marker="o",
            label=label,
        )
    axes[1].set_title("Stage latency per frame" if episode_run else "Stage latency per inference")

    steps = list(range(1, num_steps + 1))
    for key, label in (
        ("action_time_embedding_ms", "Action/time embedding"),
        ("action_expert_ms", "Action expert"),
    ):
        for measurement in measurements:
            axes[2].plot(
                steps,
                [step[key] for step in measurement["steps_ms"]],
                color="tab:blue" if key == "action_time_embedding_ms" else "tab:orange",
                alpha=0.15,
                linewidth=1,
            )
        axes[2].plot(
            steps,
            [
                statistics.median(measurement["steps_ms"][index][key] for measurement in measurements)
                for index in range(num_steps)
            ],
            marker="o",
            label=f"{label} median",
        )
    axes[2].set_title("Latency by denoising step (faint lines are individual inferences)")
    axes[2].set_xlabel("Denoising step")

    for axis in axes:
        axis.set_ylabel("Time (ms)")
        axis.grid(alpha=0.3)
    axes[0].legend()
    axes[1].legend(loc="center left", bbox_to_anchor=(1.01, 0.5))
    axes[2].legend()
    if len(x_values) <= 12:
        axes[0].set_xticks(x_values)
        axes[1].set_xticks(x_values)
    axes[0].set_xlabel(x_label)
    axes[1].set_xlabel(x_label)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(args.output, dpi=180)
    plt.close(figure)
    print(f"Saved figure: {args.output}")


if __name__ == "__main__":
    main()
