"""Convert a LeRobot v3 image staging dataset to the real v2.1 layout."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

CHUNKS_SIZE = 1000


def _read_parquet_directory(path: Path) -> pa.Table:
    files = sorted(path.glob("chunk-*/file-*.parquet"))
    if not files:
        raise FileNotFoundError(f"No Parquet files under {path}")
    return pa.concat_tables([pq.read_table(file) for file in files], promote_options="default")


def _write_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as file:
        for record in records:
            file.write(json.dumps(record, separators=(",", ":")) + "\n")


def _v21_schema(table: pa.Table) -> pa.Table:
    metadata = dict(table.schema.metadata or {})
    encoded = metadata.get(b"huggingface")
    if encoded is None:
        raise ValueError("Staging Parquet has no Hugging Face feature metadata")
    features = json.loads(encoded)

    def replace_lists(value: Any) -> None:
        if isinstance(value, dict):
            if value.get("_type") == "List":
                value["_type"] = "Sequence"
            for child in value.values():
                replace_lists(child)
        elif isinstance(value, list):
            for child in value:
                replace_lists(child)

    replace_lists(features)
    features.pop("fingerprint", None)
    metadata[b"huggingface"] = json.dumps(features, separators=(",", ":")).encode()
    return table.replace_schema_metadata(metadata)


def convert_v3_images_to_v21(source: Path, destination: Path) -> None:
    """Write v2.1 metadata and per-episode Parquet without re-encoding images."""
    info = json.loads((source / "meta/info.json").read_text(encoding="utf-8"))
    if info.get("codebase_version") != "v3.0":
        raise ValueError(f"Expected v3.0 staging data, got {info.get('codebase_version')!r}")
    if any(feature["dtype"] == "video" for feature in info["features"].values()):
        raise ValueError("Only image staging datasets are supported")

    tasks = sorted(pq.read_table(source / "meta/tasks.parquet").to_pylist(), key=lambda x: x["task_index"])
    episodes = sorted(_read_parquet_directory(source / "meta/episodes").to_pylist(), key=lambda x: x["episode_index"])
    if [record["episode_index"] for record in episodes] != list(range(len(episodes))):
        raise ValueError("Staging episode indices are not contiguous")
    (destination / "meta").mkdir(parents=True)
    (destination / "data").mkdir()
    by_file: dict[tuple[int, int], list[dict[str, Any]]] = {}
    for record in episodes:
        by_file.setdefault((record["data/chunk_index"], record["data/file_index"]), []).append(record)
    for (chunk, file_index), records in sorted(by_file.items()):
        table = pq.read_table(source / f"data/chunk-{chunk:03d}/file-{file_index:03d}.parquet")
        for record in records:
            episode = record["episode_index"]
            subset = table.filter(pc.equal(table["episode_index"], episode))
            if len(subset) != record["length"]:
                raise ValueError(f"Episode {episode} frame count mismatch")
            output_dir = destination / f"data/chunk-{episode // CHUNKS_SIZE:03d}"
            output_dir.mkdir(exist_ok=True)
            pq.write_table(_v21_schema(subset), output_dir / f"episode_{episode:06d}.parquet")

    total_episodes = len(episodes)
    output_info = {
        "codebase_version": "v2.1",
        "robot_type": info.get("robot_type"),
        "total_episodes": total_episodes,
        "total_frames": sum(record["length"] for record in episodes),
        "total_tasks": len(tasks),
        "total_videos": 0,
        "total_chunks": (total_episodes + CHUNKS_SIZE - 1) // CHUNKS_SIZE,
        "chunks_size": CHUNKS_SIZE,
        "fps": info["fps"],
        "splits": {"train": f"0:{total_episodes}"},
        "data_path": "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet",
        "video_path": "videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4",
        "features": info["features"],
    }
    (destination / "meta/info.json").write_text(json.dumps(output_info, indent=4) + "\n", encoding="utf-8")
    _write_jsonl(destination / "meta/tasks.jsonl", tasks)
    _write_jsonl(
        destination / "meta/episodes.jsonl",
        [
            {"episode_index": record["episode_index"], "tasks": record["tasks"], "length": record["length"]}
            for record in episodes
        ],
    )
    stats = []
    for record in episodes:
        feature_stats = {}
        for feature in info["features"]:
            values = {
                key: record[f"stats/{feature}/{key}"]
                for key in ("min", "max", "mean", "std", "count")
                if f"stats/{feature}/{key}" in record
            }
            if values:
                feature_stats[feature] = values
        stats.append({"episode_index": record["episode_index"], "stats": feature_stats})
    _write_jsonl(destination / "meta/episodes_stats.jsonl", stats)
