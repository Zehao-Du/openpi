"""Measure π₀.₅ inference stages across one HDF5 episode.

Run on a GPU machine from the repository root:
    uv run --project . --no-sync python time/profile_pi05_inference.py --episode-index 5 --num-steps 10

The first call to each stage compiles it and is excluded from the reported times.
Each stage is synchronized before timing ends. Stage times therefore include dispatch
and synchronization overhead and need not sum to the normal policy inference time.
"""

import argparse
from collections import defaultdict
import copy
from datetime import UTC
from datetime import datetime
from io import BytesIO
import json
from pathlib import Path
import statistics
import time

DEFAULT_CHECKPOINT = Path(__file__).resolve().parents[1] / "model" / "pi05_base"
DEFAULT_DATASET_DIR = Path("/inspire/hdd/project/robot-dna/czxs26220295/zehao/dataset/1104")
RESULTS_DIR = Path(__file__).resolve().parent / "results"
CAMERAS = ("cam_high", "cam_left_wrist", "cam_right_wrist")
STAGE_NAMES = (
    "image_encoder",
    "text_embedding",
    "prefix_transformer",
    "action_time_embedding",
    "action_expert",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Profile the main stages of π₀.₅ inference.")
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--dataset-dir", type=Path, default=DEFAULT_DATASET_DIR)
    parser.add_argument("--episode-index", type=int, default=0)
    parser.add_argument("--start-frame", type=int, default=0)
    parser.add_argument("--frame-stride", type=int, default=1)
    parser.add_argument(
        "--max-frames", type=int, help="Maximum number of selected frames; defaults to the full episode."
    )
    parser.add_argument("--prompt", default="perform the task", help="Language prompt used for every frame.")
    parser.add_argument("--warmup", type=int, default=1, help="Extra untimed inferences after compilation.")
    parser.add_argument("--num-steps", type=int, default=10, help="Flow matching steps per inference.")
    parser.add_argument("--allow-cpu", action="store_true", help="Allow a slow CPU run for debugging.")
    parser.add_argument("--output-json", type=Path, help="Timing JSON output path.")
    parser.add_argument("--overwrite", action="store_true", help="Replace an existing JSON output file.")
    args = parser.parse_args()
    if args.episode_index < 0 or args.start_frame < 0 or args.frame_stride < 1:
        parser.error("--episode-index and --start-frame must be nonnegative; --frame-stride must be positive")
    if args.max_frames is not None and args.max_frames < 1:
        parser.error("--max-frames must be positive")
    if args.warmup < 0 or args.num_steps < 1:
        parser.error("--num-steps must be positive; --warmup must be nonnegative")
    if not (args.checkpoint / "params").is_dir():
        parser.error(f"checkpoint not found: {args.checkpoint}")
    args.episode_path = args.dataset_dir / f"episode_{args.episode_index}.hdf5"
    if not args.episode_path.is_file():
        parser.error(f"episode not found: {args.episode_path}")
    args.output_json = args.output_json or RESULTS_DIR / f"pi05_episode_{args.episode_index}_timing.json"
    if args.output_json.exists() and not args.overwrite:
        parser.error(f"output already exists: {args.output_json}; pass --overwrite to replace it")
    return args


def load_episode_frame(episode, frame_index: int, prompt: str) -> dict:
    """Decode the HDF5 JPEG images into the CHW format expected by AlohaInputs."""
    import numpy as np
    from PIL import Image

    images = {}
    for camera in CAMERAS:
        jpeg = bytes(episode["observations/images"][camera][frame_index])
        with Image.open(BytesIO(jpeg)) as image:
            rgb = np.asarray(image.convert("RGB"))
        images[camera] = np.transpose(rgb, (2, 0, 1)).copy()
    return {
        "images": images,
        "state": np.asarray(episode["observations/qpos"][frame_index], dtype=np.float32),
        "prompt": prompt,
    }


def build_stages(model):
    """Freeze model state and compile each stage, following Pi0.sample_actions."""
    import flax.nnx as nnx
    import jax
    import jax.numpy as jnp

    from openpi.models.pi0 import make_attn_mask

    graphdef, state = nnx.split(model)

    def compile_stage(fn):
        @jax.jit
        def run(frozen_state, *args):
            return fn(nnx.merge(graphdef, frozen_state), *args)

        return lambda *args: run(state, *args)

    def image_encoder(net, images):
        return {name: net.PaliGemma.img(image, train=False)[0] for name, image in images.items()}

    def text_embedding(net, token_ids):
        return net.PaliGemma.llm(token_ids, method="embed")

    def prefix_transformer(net, image_tokens, image_masks, text_tokens, text_mask):
        tokens = [*image_tokens.values(), text_tokens]
        masks = [jnp.broadcast_to(image_masks[name][:, None], image_tokens[name].shape[:2]) for name in image_tokens]
        prefix_tokens = jnp.concatenate(tokens, axis=1)
        prefix_mask = jnp.concatenate([*masks, text_mask], axis=1)
        prefix_ar_mask = jnp.zeros((prefix_tokens.shape[1],), dtype=jnp.bool_)
        attn_mask = make_attn_mask(prefix_mask, prefix_ar_mask)
        positions = jnp.cumsum(prefix_mask, axis=1) - 1
        _, kv_cache = net.PaliGemma.llm([prefix_tokens, None], mask=attn_mask, positions=positions)
        return prefix_mask, kv_cache

    def action_time_embedding(net, observation, actions, timestep):
        batch_size = actions.shape[0]
        return net.embed_suffix(observation, actions, jnp.broadcast_to(timestep, (batch_size,)))

    def action_expert(net, suffix, prefix_mask, kv_cache, actions, dt):
        suffix_tokens, suffix_mask, suffix_ar_mask, adarms_cond = suffix
        suffix_attn_mask = make_attn_mask(suffix_mask, suffix_ar_mask)
        prefix_attn_mask = jnp.broadcast_to(
            prefix_mask[:, None, :], (prefix_mask.shape[0], suffix_tokens.shape[1], prefix_mask.shape[1])
        )
        full_attn_mask = jnp.concatenate([prefix_attn_mask, suffix_attn_mask], axis=-1)
        positions = jnp.sum(prefix_mask, axis=-1)[:, None] + jnp.cumsum(suffix_mask, axis=-1) - 1
        (_, suffix_out), _ = net.PaliGemma.llm(
            [None, suffix_tokens],
            mask=full_attn_mask,
            positions=positions,
            kv_cache=kv_cache,
            adarms_cond=[None, adarms_cond],
        )
        velocity = net.action_out_proj(suffix_out[:, -net.action_horizon :])
        return actions + dt * velocity

    return {
        "image_encoder": compile_stage(image_encoder),
        "text_embedding": compile_stage(text_embedding),
        "prefix_transformer": compile_stage(prefix_transformer),
        "action_time_embedding": compile_stage(action_time_embedding),
        "action_expert": compile_stage(action_expert),
    }


def measure(call, *args, **kwargs):
    import jax

    start = time.perf_counter()
    result = call(*args, **kwargs)
    jax.block_until_ready(result)
    return result, (time.perf_counter() - start) * 1000


def run_staged(stages, observation, noise, num_steps):
    import jax.numpy as jnp

    timings = defaultdict(float)
    step_timings = []

    def stage(name, *args):
        result, duration_ms = measure(stages[name], *args)
        timings[name] += duration_ms
        return result

    image_tokens = stage("image_encoder", observation.images)
    text_tokens = stage("text_embedding", observation.tokenized_prompt)
    prefix_mask, kv_cache = stage(
        "prefix_transformer", image_tokens, observation.image_masks, text_tokens, observation.tokenized_prompt_mask
    )
    actions = noise
    dt = jnp.asarray(-1.0 / num_steps)
    for step in range(num_steps):
        timestep = jnp.asarray(1.0 - step / num_steps)
        suffix, embedding_ms = measure(stages["action_time_embedding"], observation, actions, timestep)
        actions, expert_ms = measure(stages["action_expert"], suffix, prefix_mask, kv_cache, actions, dt)
        timings["action_time_embedding"] += embedding_ms
        timings["action_expert"] += expert_ms
        step_timings.append(
            {
                "step": step + 1,
                "timestep": 1.0 - step / num_steps,
                "action_time_embedding_ms": embedding_ms,
                "action_expert_ms": expert_ms,
            }
        )
    return actions, dict(timings), step_timings


def report(name: str, values: list[float]) -> None:
    median = statistics.median(values)
    low = min(values)
    high = max(values)
    print(f"{name:<32} median {median:9.2f} ms   range {low:9.2f}-{high:.2f} ms", flush=True)


def summary(values: list[float]) -> dict[str, float]:
    return {"median": statistics.median(values), "min": min(values), "max": max(values)}


def prepare_observation(policy, example):
    import jax
    import jax.numpy as jnp

    from openpi.models import model as model_lib

    # AlohaInputs changes the input dict in place, so preserve the HDF5 frame for Policy.infer.
    transformed = policy._input_transform(copy.deepcopy(example))  # noqa: SLF001
    batched = jax.tree.map(lambda value: jnp.asarray(value)[None, ...], transformed)
    observation = model_lib.Observation.from_dict(batched)
    return model_lib.preprocess_observation(None, observation, train=False)


def main() -> None:
    args = parse_args()

    import h5py
    import jax
    import numpy as np

    from openpi.policies import policy_config
    from openpi.training import config as config_lib

    with h5py.File(args.episode_path, "r") as episode:
        qpos = episode["observations/qpos"]
        frame_count = len(qpos)
        if qpos.shape[1] != 14:
            raise ValueError(f"Expected a 14-dimensional ALOHA state, found shape {qpos.shape}")
        for camera in CAMERAS:
            if len(episode["observations/images"][camera]) != frame_count:
                raise ValueError(f"Image length does not match qpos for {camera}")
        frame_indices = list(range(args.start_frame, frame_count, args.frame_stride))
        if args.max_frames is not None:
            frame_indices = frame_indices[: args.max_frames]
        if not frame_indices:
            raise ValueError(f"No frames selected from {args.episode_path}; episode has {frame_count} frames")

    backend = jax.default_backend()
    if backend == "cpu" and not args.allow_cpu:
        raise SystemExit("JAX only sees a CPU. Run on a GPU machine or pass --allow-cpu for debugging.")
    print(f"Backend: {backend}; checkpoint: {args.checkpoint}", flush=True)
    print(f"Episode: {args.episode_path}; selected frames: {len(frame_indices)}/{frame_count}", flush=True)

    load_start = time.perf_counter()
    policy = policy_config.create_trained_policy(
        config_lib.get_config("pi05_aloha"), args.checkpoint, sample_kwargs={"num_steps": args.num_steps}
    )
    model_load_ms = (time.perf_counter() - load_start) * 1000
    print(f"Model load: {model_load_ms / 1000:.2f} s", flush=True)

    loaded_model = policy._model  # noqa: SLF001
    noise = jax.random.normal(jax.random.key(0), (1, loaded_model.action_horizon, loaded_model.action_dim))
    fixed_noise = np.asarray(noise[0])
    stages = build_stages(loaded_model)

    with h5py.File(args.episode_path, "r") as episode:
        warmup_load_start = time.perf_counter()
        warmup_example = load_episode_frame(episode, frame_indices[0], args.prompt)
        warmup_frame_load_ms = (time.perf_counter() - warmup_load_start) * 1000
        warmup_observation, warmup_input_prepare_ms = measure(prepare_observation, policy, warmup_example)

        print("Compiling stages and warming up...", flush=True)
        warmup_runs = []
        for warmup_index in range(args.warmup + 1):
            _, stage_times, step_times = run_staged(stages, warmup_observation, noise, args.num_steps)
            warmup_runs.append(
                {
                    "warmup_index": warmup_index + 1,
                    "frame_index": frame_indices[0],
                    "stages_ms": stage_times,
                    "steps_ms": step_times,
                    "staged_total_ms": sum(stage_times.values()),
                }
            )
        _, policy_warmup_ms = measure(policy.infer, copy.deepcopy(warmup_example), noise=fixed_noise)

        samples = defaultdict(list)
        measurements = []
        for count, frame_index in enumerate(frame_indices, 1):
            load_start = time.perf_counter()
            example = load_episode_frame(episode, frame_index, args.prompt)
            frame_load_ms = (time.perf_counter() - load_start) * 1000
            observation, input_prepare_ms = measure(prepare_observation, policy, example)
            baseline_example = copy.deepcopy(example)

            staged_actions, stage_times, step_times = run_staged(stages, observation, noise, args.num_steps)
            for name, duration_ms in stage_times.items():
                samples[name].append(duration_ms)
            staged_total_ms = sum(stage_times.values())
            samples["staged_total"].append(staged_total_ms)
            baseline_result, duration_ms = measure(policy.infer, baseline_example, noise=fixed_noise)
            samples["standard_policy_infer"].append(duration_ms)
            samples["frame_load"].append(frame_load_ms)
            samples["input_prepare"].append(input_prepare_ms)
            staged_result = policy._output_transform(  # noqa: SLF001
                {"state": np.asarray(observation.state[0]), "actions": np.asarray(staged_actions[0])}
            )
            max_difference = float(np.max(np.abs(staged_result["actions"] - baseline_result["actions"])))
            measurements.append(
                {
                    "frame_index": frame_index,
                    "frame_load_ms": frame_load_ms,
                    "input_prepare_ms": input_prepare_ms,
                    "stages_ms": stage_times,
                    "steps_ms": step_times,
                    "staged_total_ms": staged_total_ms,
                    "standard_policy_infer_ms": duration_ms,
                    "action_output_max_abs_diff": max_difference,
                }
            )
            if count == 1 or count % 10 == 0 or count == len(frame_indices):
                print(f"Completed frame {frame_index} ({count}/{len(frame_indices)})", flush=True)

    print("\nPer frame, including all denoising steps:")
    for name in ("frame_load", "input_prepare", *STAGE_NAMES, "staged_total", "standard_policy_infer"):
        report(name, samples[name])
    print(f"Denoising steps: {args.num_steps}")
    report("action_expert_per_step", [value / args.num_steps for value in samples["action_expert"]])

    result = {
        "schema_version": 2,
        "created_at_utc": datetime.now(UTC).isoformat(),
        "backend": backend,
        "devices": [str(device) for device in jax.devices()],
        "checkpoint": str(args.checkpoint.resolve()),
        "config": "pi05_aloha",
        "episode_file": str(args.episode_path.resolve()),
        "episode_index": args.episode_index,
        "episode_frame_count": frame_count,
        "measured_frame_indices": frame_indices,
        "prompt": args.prompt,
        "frame_stride": args.frame_stride,
        "start_frame": args.start_frame,
        "num_steps": args.num_steps,
        "frames_measured": len(frame_indices),
        "extra_warmup_runs": args.warmup,
        "model_load_ms": model_load_ms,
        "warmup_frame_load_ms": warmup_frame_load_ms,
        "warmup_input_prepare_ms": warmup_input_prepare_ms,
        "staged_warmup_runs": warmup_runs,
        "standard_policy_warmup_ms": policy_warmup_ms,
        "measurements": measurements,
        "summary_ms": {
            name: summary(samples[name])
            for name in ("frame_load", "input_prepare", *STAGE_NAMES, "staged_total", "standard_policy_infer")
        },
    }
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    with args.output_json.open("w" if args.overwrite else "x", encoding="utf-8") as output:
        json.dump(result, output, indent=2, ensure_ascii=False, allow_nan=False)
        output.write("\n")
    print(f"Saved JSON: {args.output_json}", flush=True)


if __name__ == "__main__":
    main()
