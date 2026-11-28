# Image visual prompts

`VisualPromptGenerator` renders the visual markers used by `vp_rss` onto RGB camera frames. Its prompt configs cover:

- Articulated handles: adaptive sphere/bar, explicit box/sphere/ring, three segment sizes, colors, scale, position and view variants. `render_style="overlay"` reproduces the direct RGB point/line/ring alternative.
- Articulated motion: full point guide, next waypoint, pulling-only points, and pulling arrow.
- Pick and place: object cube, object plus target, and transfer trajectory.
- Appearance ablations: white model, black model, and featureless black box. An empty prompt tuple gives clean RGB.

The renderers work in image coordinates. A `Target` may come from `Sam3TargetLocator` or an external detector/calibrated tracker. Trajectory prompts need camera-projected robot/path points in `FrameContext`; metric offsets need `pixels_per_meter`. These inputs cannot be recovered reliably from one RGB image and a task sentence alone. The image-space result approximates the projected markers of `vp_rss`; its 3D depth and occlusion behavior require a calibrated renderer in the robot-specific inference layer.

```python
from visual_prompt.core import HandlePromptConfig, VisualPromptGenerator
from visual_prompt.core.perception import Sam3TargetLocator

locator = Sam3TargetLocator("/path/to/local/sam3/checkpoint")
generator = VisualPromptGenerator((HandlePromptConfig(shape="auto"),), locator=locator)
result = generator.generate(image_rgb, "open the drawer", target_query="drawer handle")
prompted_rgb = result.image_rgb
```

The generator does not modify its input image. It returns an unchanged copy when a configured locator finds no target. For deterministic episode-level jitter/random positioning, pass the same `FrameContext(episode_seed=...)` across frames. Use `generate_views` with named camera images for `static_only`, `wrist_only`, or `static_copy` view modes. `static_copy` replaces the wrist image with a copy of the prompted static image, as in `vp_rss`.
