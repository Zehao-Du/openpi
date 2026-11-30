"""SAM3 text-to-mask localization; model loading is optional until constructed."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from visual_prompt.core.types import Target


def target_from_mask(mask: np.ndarray, *, min_area: int = 16) -> Target | None:
    """Estimate a marker center and major axis from a binary target mask."""
    binary = np.asarray(mask, dtype=bool)
    if binary.ndim != 2:
        raise ValueError("Target mask must have shape (height, width)")
    y, x = np.nonzero(binary)
    if len(x) < min_area:
        return None
    xy = np.stack((x, y), axis=1).astype(np.float64)
    center = xy.mean(axis=0)
    covariance = np.cov(xy, rowvar=False)
    eigenvalues, eigenvectors = np.linalg.eigh(covariance)
    axis = eigenvectors[:, -1]
    if axis[0] < 0:
        axis = -axis
    tangent = np.array((-axis[1], axis[0]))
    major = xy @ axis
    minor = xy @ tangent
    return Target(
        center_xy=tuple(center),
        axis_xy=tuple(axis),
        length_px=max(1.0, float(np.ptp(major) + 1)),
        width_px=max(1.0, float(np.ptp(minor) + 1)),
        mask=binary.copy(),
    )


class Sam3TargetLocator:
    """Locate an object named by language using a local SAM3 checkpoint.

    Pass an already loaded model and processor for long-running jobs or tests.
    """

    def __init__(
        self,
        checkpoint: str | Path | None = None,
        *,
        model: Any | None = None,
        processor: Any | None = None,
        device: str | None = None,
        score_threshold: float = 0.5,
        mask_threshold: float = 0.5,
        model_input_size: int = 224,
        min_area: int = 16,
    ) -> None:
        if (model is None) != (processor is None):
            raise ValueError("model and processor must be supplied together")
        if not 0 <= score_threshold <= 1 or not 0 <= mask_threshold <= 1:
            raise ValueError("SAM3 thresholds must be in [0, 1]")
        if model_input_size < 1 or model_input_size % 14:
            raise ValueError("model_input_size must be a positive multiple of 14")
        if min_area < 1:
            raise ValueError("min_area must be positive")
        import torch

        self._torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        if model is None:
            if checkpoint is None or not Path(checkpoint).is_dir():
                raise FileNotFoundError("A local SAM3 checkpoint directory is required")
            from transformers import AutoConfig
            from transformers import Sam3Model
            from transformers import Sam3Processor

            config = AutoConfig.from_pretrained(checkpoint, local_files_only=True).detector_config
            config.image_size = model_input_size
            model = Sam3Model.from_pretrained(checkpoint, config=config, local_files_only=True)
            processor = Sam3Processor.from_pretrained(checkpoint, local_files_only=True)
        self.model = model.to(self.device).eval()
        self.checkpoint = Path(checkpoint) if checkpoint is not None else None
        self.processor = processor
        self.score_threshold = score_threshold
        self.mask_threshold = mask_threshold
        self.model_input_size = model_input_size
        self.min_area = min_area

    def _predict_masks(self, image_rgb: np.ndarray, instruction: str) -> np.ndarray:
        if not instruction.strip():
            raise ValueError("A nonempty target description is required")
        inputs = self.processor(
            images=[image_rgb],
            text=[instruction],
            return_tensors="pt",
            size={"height": self.model_input_size, "width": self.model_input_size},
        ).to(self.device)
        target_sizes = inputs["original_sizes"].detach().cpu().tolist()
        with self._torch.inference_mode():
            outputs = self.model(**inputs)
        results = self.processor.post_process_instance_segmentation(
            outputs,
            threshold=self.score_threshold,
            mask_threshold=self.mask_threshold,
            target_sizes=target_sizes,
        )
        if len(results) != 1:
            raise ValueError(f"SAM3 returned {len(results)} results for one image")
        masks = results[0].get("masks")
        if masks is None:
            return np.zeros((0, *image_rgb.shape[:2]), dtype=bool)
        if hasattr(masks, "detach"):
            masks = masks.detach().cpu().numpy()
        masks = np.asarray(masks, dtype=bool)
        if masks.size == 0:
            return np.zeros((0, *image_rgb.shape[:2]), dtype=bool)
        if masks.ndim == 2:
            masks = masks[None]
        if masks.ndim != 3 or masks.shape[1:] != image_rgb.shape[:2]:
            raise ValueError(f"SAM3 mask shape {masks.shape} does not match image {image_rgb.shape[:2]}")
        return masks

    def locate_instances(self, image_rgb: np.ndarray, instruction: str) -> tuple[Target, ...]:
        """Return separate SAM3 instances for spatial selection and tracking."""
        return tuple(
            target
            for mask in self._predict_masks(image_rgb, instruction)
            if (target := target_from_mask(mask, min_area=self.min_area)) is not None
        )

    def locate(self, image_rgb: np.ndarray, instruction: str) -> Target | None:
        """Return the union of SAM3 masks matching the instruction, or None."""
        masks = self._predict_masks(image_rgb, instruction)
        if not len(masks):
            return None
        return target_from_mask(np.any(masks, axis=0), min_area=self.min_area)

    def track_targets(
        self, frames: list[np.ndarray], seeds: tuple[Target, ...], *, description: str = "SAM3 tracking"
    ) -> list[tuple[Target | None, ...]]:
        """Propagate first-frame SAM3 masks through a video with SAM3 Tracker."""
        from transformers import Sam3TrackerVideoModel
        from transformers import Sam3TrackerVideoProcessor

        if not frames or not seeds or any(seed.mask is None for seed in seeds):
            raise ValueError("Tracking requires frames and first-frame masks")
        if self.checkpoint is None:
            raise ValueError("A local SAM3 checkpoint is required for video tracking")
        tracker_dtype = (
            self._torch.bfloat16
            if self._torch.device(self.device).type == "cuda" and self._torch.cuda.is_bf16_supported()
            else self._torch.float32
        )
        tracker = Sam3TrackerVideoModel.from_pretrained(self.checkpoint, local_files_only=True)
        tracker = tracker.to(self.device, dtype=tracker_dtype).eval()
        processor = Sam3TrackerVideoProcessor.from_pretrained(self.checkpoint, local_files_only=True)
        session = processor.init_video_session(
            video=frames,
            inference_device=self.device,
            processing_device="cpu",
            video_storage_device="cpu",
            dtype=tracker_dtype,
        )
        processor.add_inputs_to_inference_session(
            inference_session=session,
            frame_idx=0,
            obj_ids=list(range(1, len(seeds) + 1)),
            input_masks=[seed.mask for seed in seeds],
        )
        tracks: list[tuple[Target | None, ...]] = [tuple(seeds)]
        from tqdm.auto import tqdm

        with self._torch.inference_mode():
            for output in tqdm(
                tracker.propagate_in_video_iterator(session, start_frame_idx=0),
                total=len(frames),
                desc=description,
                unit="frame",
            ):
                if output.frame_idx == 0:
                    continue
                masks = processor.post_process_masks(
                    [output.pred_masks], original_sizes=[[session.video_height, session.video_width]]
                )[0]
                masks = masks.detach().cpu().numpy()
                tracks.append(tuple(target_from_mask(mask[0], min_area=self.min_area) for mask in masks))
        if len(tracks) != len(frames):
            raise ValueError(f"SAM3 tracker returned {len(tracks)} frames for {len(frames)} input frames")
        return tracks
