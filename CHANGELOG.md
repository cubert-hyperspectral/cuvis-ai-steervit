# Changelog

## [Unreleased]

## 0.5.1 - 2026-12-18

### Changed
- Changed the product names in the README, the package description, a docstring and two comments to capitals (CUVIS.NEXT, CUVIS.AI).

### Fixed
- Fixed the license statement of the vendored `NOTICE`, which still called the original `steervit_dinov2_base.pth` Apache-2.0. Its upstream model card marks it for research use since 9 Oct 2026. The `NOTICE` now names the commercial default `steervit_dinov2_commercial_base.pth` (Apache-2.0) and says that a saved pipeline stores the checkpoint it names, so it carries that checkpoint's license.

## 0.5.0 - 2026-12-18

### Changed
- Changed the default checkpoint of `SteerViTExtractor` to the commercial base checkpoint, `steervit_dinov2_commercial_base.pth` from `cubert-gmbh/steervit-commercial` at 8c2a0918 (Apache-2.0). The original `steervit_dinov2_base.pth` from `JonaRuthardt/SteerViT` is marked for research use by its upstream model card since 9 Oct 2026. The registry's default row moves with it, so CUVIS.NEXT and `download-model` provision the commercial checkpoint. The features differ: a pipeline that names no checkpoint now gets the commercial features and refits its memory banks. Saved pipelines record their checkpoint and keep loading the original. A yaml written for 0.4.0 that names the original file but no repository keeps the original at whatever revision it names, and the node records the upstream repository. A yaml that names a commit from before 0.5.0 but no file now asks for the commercial file at that commit and fails to load; name `checkpoint: steervit_dinov2_base.pth` and `hf_repo: JonaRuthardt/SteerViT` in it. A yaml that names `JonaRuthardt/SteerViT` without a file or revision gets the default checkpoint.
- Changed the two examples to the commercial base checkpoint.

## 0.4.0 - 2026-11-30

### Removed
- Removed `JointPercentileStretch`, `ImageTiler` and `GridStitcher`, which are cuvis-ai built-ins
  since cuvis-ai 0.19.1: `cuvis_ai.node.normalization.PercentileNormalizer` (`norm_mode: per_frame`,
  `per_frame_quantiles: true`, `joint_channels: true`) gives the stretch bit for bit, and
  `cuvis_ai.node.tiling.ImageTiler` / `GridStitcher` the tiling. cuvis-ai's `migrate-plugin-nodes`
  rewrites a pipeline and its `.pt`; a pipeline that still names the old classes needs a 0.3.x
  release. There was no deprecation release.

### Changed
- The examples run the stretch and the bank normalisers on the cuvis-ai built-ins.

### Fixed
- Fixed `backend: tensorrt` running out of GPU memory when a node loads its engine at its first
  frame on a nearly full GPU: TensorRT allocates outside PyTorch's caching allocator, so the blocks
  PyTorch had freed but still held were out of its reach. Loading an engine now hands those blocks
  back first (`torch.cuda.empty_cache()`), and so does a build after the ONNX export. On an 8 GB
  RTX 2070 Max-Q a pipeline with four TensorRT nodes failed at its fourth engine, with about 2.4 GB
  freed but held by PyTorch (reserved 4644 MiB, allocated 2191 MiB).
- Fixed the error of a failed engine load sending users off to rebuild the engine when the GPU had
  run out of memory: it now gives the free GPU memory and names both causes, out of memory first.
  A failed execution context, which TensorRT also returns as `None` on a nearly full GPU, now
  reports the same free memory and cause instead of raising an `AttributeError` on the next line.

## 0.3.1 - 2026-10-16

### Added
- Added `cuvis_ai_steervit.weights`: the files `SteerViTExtractor` builds its model from, pinned by
  revision, sha256 and size: the original checkpoint `steervit_dinov2_base` (from
  `JonaRuthardt/SteerViT` at `4468b691`), the DINOv2 trunk `vit_base_patch14_dinov2_lvd142m` and the
  text encoder `roberta_large` (byte-identical `cubert-gmbh` mirrors). The package registers them
  with cuvis-ai-core's `ModelWeights` at import and the manifest lists them in its `weights:` block
  (`emit_metadata`), so `download-model` and CuvisNEXT provision them for an offline runtime.
- Added the commercial SteerViT checkpoints as options: `steervit_dinov2_commercial_small` (ViT-S/14
  trunk, 384-d features) and `steervit_dinov2_commercial_base` (ViT-B/14, 768-d), which the authors
  publish under Apache-2.0, from the unchanged mirror `cubert-gmbh/steervit-commercial` at
  `8c2a0918`. A pipeline selects one with `checkpoint: steervit_dinov2_commercial_small.pth` (or
  `_base.pth`), `hf_repo: cubert-gmbh/steervit-commercial` and that `hf_revision`; they are fetched
  only when selected. Their features differ from the original checkpoint's, so a pipeline that
  switches refits its memory banks and re-validates. The small checkpoint's ViT-S/14 trunk is not
  mirrored; timm fetches it from `timm/vit_small_patch14_dinov2.lvd142m`.

### Changed
- `SteerViTExtractor` reads its checkpoint, the DINOv2 trunk and RoBERTa-large through the
  model-weight registry (the shared cache, sha256-verified, fetched anonymously when online; an
  offline runtime without them gets an error naming `download-model`) instead of downloading them
  from three upstream repositories at construction. `hf_repo` keeps its default,
  `JonaRuthardt/SteerViT` at `4468b691`, now resolved through the registry; the former mirror
  `cubert-gmbh/steervit` at `1a999b31` (no longer public) resolves to the same entry, and any other
  repository or revision is still downloaded from the hub. The upstream model card marks the
  original checkpoint for research use since 9 Oct 2026; the registry row says so (`license: Research use only`).
  The vendored files are unchanged: during construction the vendored backbone's `timm` is a stand-in
  that loads the trunk from the registry file (`pretrained_cfg_overlay`), and the text encoder loads
  from the mirror's snapshot folder. The bytes are the same, so the outputs are too.

## 0.3.0 - 2026-09-28

### Added
- Added a TensorRT backend to `SteerViTExtractor` (`backend="tensorrt"`, `engine_dir`): the
  text-conditioned backbone pass and the head run as a TensorRT engine with the node's cached
  prompt encodings baked in, one engine per batch size; the preprocessing, prompt averaging,
  upsampling and score stay in torch. The engine precision follows the node's options (float16
  autocast -> fp16, `tf32` -> TF32, neither -> IEEE float32). Engine file names carry a fingerprint
  of the weights and prompts, the precision, batch, resolution, GPU and TensorRT version; loading
  new weights drops the loaded engines. Not offered for bfloat16, nor with a `feature_prompt`
  outside `prompts`.
- Added `python -m cuvis_ai_steervit.trt_engine build-pipeline <yaml>`, which builds the engines of
  a pipeline's `backend: tensorrt` nodes, each for the batch it sees (an `ImageTiler` with `tiles=k`
  feeds `k*k` tiles).
- Added the `tensorrt` extra: TensorRT 10.15.1.29 for torch's CUDA (`tensorrt-cu12` / `-cu13`) and
  onnx.
- On Jetson Thor the fp16 engine runs one 336 px frame in 3.1 ms (7.7 ms under autocast) and four
  tiles in 8.4 ms (19.7 ms); the TF32 engine is slower than PyTorch's TF32 path there. TensorRT's
  fp16 moves the features more than autocast (median per-token error ~0.5 % vs ~0.1 %); in the
  walnut pipelines the stand-rule decisions on 287 validation frames were unchanged.
- Deployed pipelines should set `engine_dir`: cuvis.next runs each session with its own empty home
  directory, so the default engine folder (`~/.cache/cuvis-ai/tensorrt/<plugin>`) has no engines.
- A `backend: tensorrt` node reloads its engine when its input arrives on another device than
  the engine was built for; `build-pipeline` stops with a message when no CUDA GPU is available.

## 0.2.0 - 2026-09-28

### Added
- Added `autocast_dtype` (`float16` / `bfloat16`) to `SteerViTExtractor`: the ViT backbone and the
  segmentation head run under CUDA autocast on tensor cores; CUDA inputs only, outputs stay
  float32. On the walnut multi-scale gate (laptop RTX 4070) float16 halves the SteerViT time
  (72.8 -> 32.6 ms for t1 + t2, 84 -> 44 ms per frame) with the gate frame scores within 0.06 %
  and identical decisions on the probe frames; re-validate a pipeline before switching it.
- Added `tf32` to `SteerViTExtractor`: TF32 tensor-core matmuls in the float32 forward (float32
  storage and accumulation), set around the node's forward and restored afterwards; ignored under
  `autocast_dtype`. On the walnut multi-scale gate on Jetson Thor, TF32 for SteerViT and PatchCore
  cuts the frame from 190 to 59-60 ms with the gate frame scores within 0.02 %.

### Changed
- `JointPercentileStretch` sorts each frame once for both percentiles instead of once per
  percentile (6.8 -> 4 ms per frame on Jetson Thor); the outputs are bit-identical.

### Fixed
- Fixed the release workflow uploading uv's `dist/.gitignore` as a release asset
  (`default.gitignore` on v0.1.1): it now uploads the wheel and the sdist only.

## 0.1.1 - 2026-09-28

### Fixed
- Fixed every dependency resolution that reads the `cuda` group's index pins (`uv sync`,
  `uv run`, the release workflow), which failed with "conflicting indexes for package torch": the
  base torch requirement is declared once per index fork, as in cuvis-ai. The v0.1.0 release
  workflow failed on this; installing the v0.1.0 tag as a git or path dependency is not affected.

### Added
- Added a CI step that resolves the project with its index sources (`uv lock --dry-run`) and a
  guard test that the base requirements follow the fork markers.

## 0.1.0 - 2026-09-28

### Added
- Added `ImageTiler` and `GridStitcher`: split every image of a batch into T x T equal tiles
  stacked along the batch, and reassemble per-tile grids into one grid per image (image-major,
  row-major order). Stateless, differentiable reshapes: `ImageTiler -> SteerViTExtractor ->
  GridStitcher` yields a T times finer feature grid (48 x 48 for T = 2) for a multi-scale PatchCore
  feature bank. Generic nodes, planned to move to cuvis-ai core.
- Added `SteerViTExtractor`: frozen SteerViT (DINOv2 ViT-B/14 with gated text cross-attention)
  emitting the prompt-steered patch tokens `features [B, G, G, D]`, the zero-shot prompted anomaly
  map `scores [B, H, W, 1]` (activation of the segmentation logits averaged over a prompt ensemble,
  one batched backbone pass per prompt) and the top-k `anomaly_score [B]`. The checkpoint is fetched
  from the Hugging Face hub at construction, pinned to the validated commit (`hf_revision`), unless
  `checkpoint` is a local path; `feature_prompt` selects the prompt steering the features.
  The prompt encodings (text tower + connector) are computed once at construction and cached as
  buffers, and the text tower is dropped: inference runs the vision backbone only and the pipeline
  weights carry ~0.4 GB instead of ~1.8 GB, with the numerics of the original forward.
- Added `JointPercentileStretch`: per-frame percentile stretch to `[0, 1]` with the bounds taken
  jointly over all channels (or per channel), optional 8-bit truncation.
- Vendored the five SteerViT inference files (MIT) under `cuvis_ai_steervit/_vendor/steervit/` with
  a provenance header, package-relative imports and `NOTICE`; pinned in `.upstream-sync.yml`,
  re-synced by `tools/sync_vendor.py`.
- Added the local-path plugin manifest (`plugins.yaml`), tests with a fake backbone (golden outputs,
  prompt batching, port contract, frozen state-dict round-trip, manifest loading, pipeline reload
  smoke) and a slow real-weights parity test against a golden reference produced in the reference
  environment (`tests/data/steervit_golden.pt`).
- Added example pipelines under `examples/`: the zero-shot prompted map on a cu3s stream, and the
  two-bank fusion (a raw 61-band bank and a SteerViT feature bank, both cuvis-ai-patchcore
  `PatchCoreDetector`s, calibrated by `ScoreRangeNormalizer` on their `scores` port and averaged by
  `ScoreMapFusion`) with its Phase-1 trainrun.
- Added the `cuda` dependency group for local GPU development: torch and torchvision come from the
  cu128 index (cu130 on aarch64 Linux / Jetson). The pins are scoped to the group, so an
  environment that installs the plugin as a path or git dependency inherits none; a guard test
  checks this and that the committed lock (the CI lock) resolves torch from PyPI.
- Targets cuvis-ai-core >= 0.17.4 and cuvis-ai-schemas >= 0.12.0 on Python 3.11 – 3.13.
- Added CI on Python 3.11 and 3.13 for every pull request (stacked PRs included) and the weekly
  dependency compatibility audit against cuvis-ai-core v0.17.4.
