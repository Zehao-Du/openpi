"""Benchmark π₀.₅ inference after changing the SigLIP image patch size.

Run from the repository root on a GPU machine:
    uv run --project . --no-sync python time/benchmark_pi05_patch_size.py \
        --episode-index 0 --num-steps 10

Every patch size runs on every selected frame of the same episode. The default
sweep is 4, 6, ..., 56; patch size 2 exhausted GPU memory in the initial probe.
The 14-pixel encoder is the unmodified checkpoint. Other sizes resize its patch
projection and learned position embeddings, so this measures speed only.
The synchronized stage timings include per-stage dispatch overhead, so their
sum is not expected to equal the full policy.infer timing.
"""

import argparse
import copy
import dataclasses
from datetime import UTC
from datetime import datetime
import gc
import json
from pathlib import Path
import statistics
import time

from profile_pi05_inference import DEFAULT_CHECKPOINT
from profile_pi05_inference import DEFAULT_DATASET_DIR
from profile_pi05_inference import RESULTS_DIR
from profile_pi05_inference import STAGE_NAMES
from profile_pi05_inference import build_stages
from profile_pi05_inference import load_episode_frame
from profile_pi05_inference import prepare_observation
from profile_pi05_inference import run_staged


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Benchmark π₀.₅ with different SigLIP image patch sizes.")
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--dataset-dir", type=Path, default=DEFAULT_DATASET_DIR)
    parser.add_argument("--episode-index", type=int, default=0)
    parser.add_argument("--start-frame", type=int, default=0)
    parser.add_argument("--frame-stride", type=int, default=1)
    parser.add_argument("--max-frames", type=int, help="Limit frames for a quick check; default is the full episode.")
    parser.add_argument("--prompt", default="perform the task")
    parser.add_argument("--patch-sizes", type=int, nargs="+", default=list(range(4, 57, 2)))
    parser.add_argument("--num-steps", type=int, default=10)
    parser.add_argument("--warmup", type=int, default=2, help="Untimed calls per patch size after compilation.")
    parser.add_argument("--output-json", type=Path, help="JSON output path; defaults to the selected episode name.")
    parser.add_argument("--overwrite", action="store_true", help="Replace an existing output JSON.")
    parser.add_argument("--allow-cpu", action="store_true", help="Allow a slow CPU run for debugging.")
    args = parser.parse_args()
    if args.episode_index < 0 or args.start_frame < 0 or args.frame_stride < 1:
        parser.error("episode and start-frame must be nonnegative; frame-stride must be positive")
    if args.num_steps < 1 or args.warmup < 0:
        parser.error("--num-steps must be positive; --warmup must be nonnegative")
    if args.max_frames is not None and args.max_frames < 1:
        parser.error("--max-frames must be positive")
    if len(args.patch_sizes) != len(set(args.patch_sizes)):
        parser.error("--patch-sizes must not contain duplicates")
    if any(size < 1 or size > 224 for size in args.patch_sizes):
        parser.error("each patch size must be between 1 and the 224-pixel input resolution")
    if not (args.checkpoint / "params").is_dir():
        parser.error(f"checkpoint not found: {args.checkpoint}")
    args.episode_path = args.dataset_dir / f"episode_{args.episode_index}.hdf5"
    if not args.episode_path.is_file():
        parser.error(f"episode not found: {args.episode_path}")
    args.output_json = (
        args.output_json or RESULTS_DIR / f"pi05_patch_size_episode_{args.episode_index}_stages_timing.json"
    )
    if args.output_json.exists() and not args.overwrite:
        parser.error(f"output exists: {args.output_json}; pass --overwrite to replace it")
    return args


def resized_image_encoder(base_encoder, patch_size: int):
    """Reuse all pretrained weights except for resized patch and position parameters."""
    import flax.nnx as nnx
    import flax.nnx.bridge as nnx_bridge
    import jax
    import jax.numpy as jnp

    if patch_size == 14:
        return base_encoder

    old_kernel = base_encoder.embedding["kernel"].value
    old_position = base_encoder.pos_embedding.value
    if old_kernel.shape[:3] != (14, 14, 3):
        raise ValueError(f"expected a 14x14 RGB patch kernel, got {old_kernel.shape}")
    if old_position.ndim != 3 or old_position.shape[1] != 16 * 16:
        raise ValueError(f"expected 256 learned position tokens, got {old_position.shape}")

    patch_grid = 224 // patch_size
    kernel = jax.image.resize(
        old_kernel.astype(jnp.float32),
        (patch_size, patch_size, *old_kernel.shape[2:]),
        method="bicubic",
    ).astype(old_kernel.dtype)
    # Keep the approximate sum of patch-projection weights at each output channel.
    kernel *= (14 / patch_size) ** 2
    position = (
        jax.image.resize(
            old_position.reshape(1, 16, 16, -1).astype(jnp.float32),
            (1, patch_grid, patch_grid, old_position.shape[-1]),
            method="bicubic",
        )
        .reshape(1, patch_grid * patch_grid, -1)
        .astype(old_position.dtype)
    )

    encoder = nnx_bridge.ToNNX(dataclasses.replace(base_encoder.module, patch_size=(patch_size, patch_size)))
    for name in base_encoder.linen_attributes:
        setattr(encoder, name, getattr(base_encoder, name))
    encoder.embedding = {**base_encoder.embedding, "kernel": nnx.Param(kernel)}
    encoder.pos_embedding = nnx.Param(position)
    encoder.linen_attributes = base_encoder.linen_attributes
    return encoder


def timed_call(function, *args, **kwargs) -> tuple[object, float]:
    import jax

    start = time.perf_counter()
    result = function(*args, **kwargs)
    jax.block_until_ready(result)
    return result, (time.perf_counter() - start) * 1000


def main() -> None:
    args = parse_args()

    import h5py
    import jax
    import numpy as np

    from openpi.policies import policy_config
    import openpi.shared.nnx_utils as nnx_utils
    from openpi.training import config as config_lib

    backend = jax.default_backend()
    if backend == "cpu" and not args.allow_cpu:
        raise SystemExit("JAX only sees a CPU; run on GPU or pass --allow-cpu for debugging")

    with h5py.File(args.episode_path, "r") as episode:
        frame_count = len(episode["observations/qpos"])
        frame_indices = list(range(args.start_frame, frame_count, args.frame_stride))
        if args.max_frames is not None:
            frame_indices = frame_indices[: args.max_frames]
        if not frame_indices:
            raise ValueError(f"no selected frames in the {frame_count}-frame episode")
        first_example = load_episode_frame(episode, frame_indices[0], args.prompt)

    print(f"Backend: {backend}; checkpoint: {args.checkpoint}", flush=True)
    policy = policy_config.create_trained_policy(
        config_lib.get_config("pi05_aloha"), args.checkpoint, sample_kwargs={"num_steps": args.num_steps}
    )
    model = policy._model  # noqa: SLF001
    base_encoder = model.PaliGemma.img
    first_observation = prepare_observation(policy, first_example)
    noise = np.asarray(jax.random.normal(jax.random.key(0), (model.action_horizon, model.action_dim)))
    staged_noise = jax.numpy.asarray(noise)[None, ...]
    results = []

    output = {
        "schema_version": 3,
        "created_at_utc": datetime.now(UTC).isoformat(),
        "backend": backend,
        "devices": [str(device) for device in jax.devices()],
        "checkpoint": str(args.checkpoint.resolve()),
        "episode_file": str(args.episode_path.resolve()),
        "episode_frame_count": frame_count,
        "measured_frame_indices": frame_indices,
        "prompt": args.prompt,
        "image_resolution": [224, 224],
        "original_patch_size": 14,
        "num_steps": args.num_steps,
        "warmup": args.warmup,
        "requested_patch_sizes": args.patch_sizes,
        "stage_names": STAGE_NAMES,
        "note": (
            "Non-14 variants use interpolated patch/position weights; speed only, task success unverified. "
            "Synchronized stage timings include dispatch overhead and need not sum to policy.infer latency."
        ),
        "results": results,
    }

    def save_results() -> None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        with args.output_json.open("w", encoding="utf-8") as file:
            json.dump(output, file, indent=2, ensure_ascii=False, allow_nan=False)
            file.write("\n")

    save_results()

    # Run large patches first so completed results remain in JSON if a small patch runs out of memory.
    for patch_size in sorted(args.patch_sizes, reverse=True):
        model.PaliGemma.img = resized_image_encoder(base_encoder, patch_size)
        policy._sample_actions = nnx_utils.module_jit(model.sample_actions)  # noqa: SLF001

        stages = build_stages(model)

        # Compilation and parameter transfer happen outside the measured runs.
        print(f"Compiling patch size {patch_size}; {len(frame_indices)} episode frames...", flush=True)
        timed_call(policy.infer, copy.deepcopy(first_example), noise=noise)
        run_staged(stages, first_observation, staged_noise, args.num_steps)
        for _ in range(args.warmup):
            timed_call(policy.infer, copy.deepcopy(first_example), noise=noise)
            run_staged(stages, first_observation, staged_noise, args.num_steps)

        policy_ms = []
        stage_samples = {name: [] for name in STAGE_NAMES}
        staged_total_ms = []
        steps_ms = []
        action_output_max_abs_diff = []
        with h5py.File(args.episode_path, "r") as episode:
            for count, frame_index in enumerate(frame_indices, 1):
                example = load_episode_frame(episode, frame_index, args.prompt)
                observation = prepare_observation(policy, example)
                staged_actions, stage_times, step_times = run_staged(stages, observation, staged_noise, args.num_steps)
                for name in STAGE_NAMES:
                    stage_samples[name].append(stage_times[name])
                staged_total_ms.append(sum(stage_times.values()))
                steps_ms.append(step_times)
                baseline_result, duration = timed_call(policy.infer, copy.deepcopy(example), noise=noise)
                policy_ms.append(duration)
                staged_result = policy._output_transform(  # noqa: SLF001
                    {"state": np.asarray(observation.state[0]), "actions": np.asarray(staged_actions[0])}
                )
                action_output_max_abs_diff.append(
                    float(np.max(np.abs(staged_result["actions"] - baseline_result["actions"])))
                )
                if count == 1 or count % 10 == 0 or count == len(frame_indices):
                    print(f"patch={patch_size:>2} frame={frame_index} ({count}/{len(frame_indices)})", flush=True)

        result = {
            "patch_size": patch_size,
            "image_tokens_per_camera": (224 // patch_size) ** 2,
            "frames_measured": len(frame_indices),
            "policy_infer_ms": policy_ms,
            "policy_infer_median_ms": statistics.median(policy_ms),
            "stages_ms": stage_samples,
            "stage_median_ms": {name: statistics.median(values) for name, values in stage_samples.items()},
            "staged_total_ms": staged_total_ms,
            "staged_total_median_ms": statistics.median(staged_total_ms),
            "steps_ms": steps_ms,
            "action_output_max_abs_diff": action_output_max_abs_diff,
            "image_encoder_ms": stage_samples["image_encoder"],
            "image_encoder_median_ms": statistics.median(stage_samples["image_encoder"]),
            "parameters_resized": patch_size != 14,
        }
        results.append(result)
        print(
            f"patch={patch_size:>2} tokens/camera={result['image_tokens_per_camera']:>3} "
            f"policy={result['policy_infer_median_ms']:.2f} ms "
            f"staged={result['staged_total_median_ms']:.2f} ms "
            f"encoder={result['image_encoder_median_ms']:.2f} ms",
            flush=True,
        )
        baseline = next((item for item in results if item["patch_size"] == 14), None)
        if baseline is not None:
            for item in results:
                item["policy_speedup_vs_patch14"] = baseline["policy_infer_median_ms"] / item["policy_infer_median_ms"]
        results.sort(key=lambda item: item["patch_size"])
        save_results()
        del stages
        jax.clear_caches()
        gc.collect()

    print(f"Saved: {args.output_json}", flush=True)


if __name__ == "__main__":
    main()
