# Changelog

## 0.6.3 - 2026-12-22

- **AdaCLIP runs on torch 2.16.** That release removed `torch.jit.load`, and its `torch.load` refuses TorchScript archives, the format of OpenAI's CLIP weights. `method/torchscript_archive.py` now reads the tensors out of the archive itself, on every torch version. The weights file stays the same. The reader builds tensors only and refuses an archive that holds anything else.
- Removed: the `jit` parameter of `create_model`, `create_model_and_transforms` and `load_openai_model` in `method/custom_clip.py`, and `trace_model` in `method/clip_model.py`. No node, trainer or example used them.
- CI runs the test suite on torch 2.16.0 too, next to the locked 2.12.
- Security: the locked environment moves docutils to 0.23.2 and filelock to 4.7.0 for the advisories published in December. The CI audit ignores CVE-2026-137940 (pillow, ImageMath), which has no fixed release yet; the package uses no ImageMath. It also ignores CVE-2026-145808 (`transformers serve`), a command the package never starts.
- The README and the docstring of `cuvis_ai_adaclip/weights.py` say that cuvis-ai's plugin catalog leaves the AdaCLIP and CLIP weights out from cuvis-ai 0.23.2 on (was 0.22.12, which was tagged but never published to PyPI).
- The README, the docstrings and the package description write the product names as CUVIS.AI and CUVIS.NEXT.

## 0.6.2 - 2026-12-04

- The three AdaCLIP heads and the CLIP ViT-L/14 at 336 px backbone are labelled for experiments only: their licence field reads `unspecified (code: MIT); experiments only` (was `unspecified (code: MIT)`), and each description says why. No licence statement covers the weights, and the training data of `adaclip_all` and `adaclip_mvtec_colondb` includes MVTec AD, which is licensed CC BY-NC-SA 4.0 (no commercial use).
- The `cubert-gmbh/adaclip` and `cubert-gmbh/clip` mirrors are gated on Hugging Face (manual approval). The registry downloads anonymously, so `download-model download adaclip_all` fails with an access error; the README and the module docstring of `cuvis_ai_adaclip/weights.py` give the logged-in `download-model download --repo-id` commands that provision the files once access is granted.
- An AdaCLIP node whose head or CLIP backbone is neither cached nor downloadable (offline runtime, or a gated mirror) raises the access steps instead of core's generic message: why the mirrors are gated, and the `download-model download --repo-id ... --cache-dir` commands for the missing head and the backbone (for a missing backbone, the backbone alone), with the cache folder the runtime reads (`explain_gated_weights`). The commands call the `download-model` and `hf` of the environment that raised the error by full path, so they run without activating it; the cache folder is quoted for PowerShell on Windows and for sh elsewhere; the missing weight's command carries `--force`, so a cached file of the wrong size is replaced (in a cache of plain copies, which Windows uses without Developer Mode, delete the damaged file first). A forced download's extra `ValueError` in the cause chain does not hide the gate. Other download errors pass through unchanged. The README and the module docstring drop the old `download-model download adaclip_all` provisioning block.

## 0.6.1 - 2026-11-05

- Python 3.12 and 3.13 are supported: `requires-python` is `>=3.11,<3.14` (was `<3.12`), so pip installs the plugin on Colab, which runs 3.13. CI tests 3.11 and 3.13.
- The `dev` extra relocks onto cuvis-ai-dataloader 0.9.1 (was 0.5.0), the first dataloader release that installs on 3.13; no other package in the lock changed version. CI syncs with `uv sync --locked`, so a stale `uv.lock` fails the run instead of being re-resolved.

## 0.6.0 - 2026-11-04

- `gradio` is no longer a dependency: the plugin never imports it, only the upstream demo `app.py` does (install it by hand to run that), and with cuvis-ai-core 0.19.2 raising pillow to 13 no gradio release resolves except 3.36.1 from 2023, which the lock had fallen back to. The locked environment is refreshed for the open pip-audit advisories (certifi 2026.10.23, fsspec 2026.9.0, msgpack 1.2.4, multidict 7.2.1, werkzeug 3.1.9); setuptools GHSA-xmj3-9gf7-h52w is ignored in CI with a comment, behind the same torch wheel cap as PYSEC-2026-3447.
- `AdaCLIPDetector` exports its CLIP graph (preprocessing, backbone, prompted text encoder, similarity) to ONNX. A new `semantic_fusion` hparam (default `true`, bit-identical to today's behavior) switches between the in-node k-means hybrid semantic fusion (HSF) and a plain image score plus three new output ports the fusion needs outside the graph: `patch_tokens` `[B, num_layers, N, D]`, `image_feature` `[B, D]` and `text_feature` `[1, D, 2]`. With `semantic_fusion: false` the detector carries the `onnx` node tag and `export_module()` returns a traceable adapter (tensor-only preprocessing, token ids baked as buffers instead of per-call BPE tokenization) that cuvis-ai-core's span exporter runs with the dynamo exporter at opset 18; calling `export_module()` with `semantic_fusion: true` raises, naming the fix. Floors `cuvis-ai-core>=0.19.2` (the `export_module()` contract) and adds `cuvis-ai-core[onnx]` to the `dev` extra for the export tests.
- New node `cuvis_ai_adaclip.node.semantic_fusion.AdaCLIPSemanticFusion`: runs the same `HybridSemanticFusion` k-means code the detector uses internally, over the three feature ports above, to reproduce the fused image score after an export. Registered in the package `__init__` alongside `AdaCLIPDetector`; the plugin manifest in cuvis-ai (`cuvis_ai/configs/plugins/adaclip.yaml`) needs the matching capability entry as a follow-up in that repo.
- `examples/adaclip/adaclip_export_two_node.yaml`: the two-node deployment form (`AdaCLIPDetector` with `semantic_fusion: false` wired into `AdaCLIPSemanticFusion`) as a full pipeline, alongside the existing single-node baseline.
- New `integer_preprocess` hparam on `AdaCLIPDetector` (default `true`, bit-identical to today's behavior: preprocessing resizes a uint8 tensor, matching PIL's byte-level behavior). With `integer_preprocess: false` the node keeps the image in float32 through the resize and crop on every preprocessing path. `export_module()` now requires both `semantic_fusion: false` and `integer_preprocess: false`, naming whichever is still set to `true`: torchvision's antialiased bicubic resize on an integer dtype is a different internal implementation than on a float dtype, so an exported graph built from the uint8 default disagreed with the node's own output by a few parts in a thousand on `scores` on real recorded frames, past the exporter's parity tolerance; with the resize kept in float32 on both sides, the exported graph's matrix-based resize (`AntialiasResizeMatrix`) reconstructs it exactly. `AntialiasResizeMatrix` drops the `quantize_range` option added to narrow that gap, since it is no longer needed once the preprocessing it matches stays in float.

## 0.5.1 - 2026-09-28

- The eight shipped pipelines (`configs/pipeline/*.yaml`) and the seventeen example scripts name the decider nodes by their real module path (`cuvis_ai.node.deciders.binary_decider.QuantileBinaryDecider`, `cuvis_ai.node.deciders.two_stage_decider.TwoStageBinaryDecider`) instead of the deprecated top-level re-exports cuvis-ai has carried since 0.8 and is removing; `tests/test_no_shim_module_paths.py` scans the repository so a re-export path cannot come back. The `examples` extra floors `cuvis-ai>=0.17.2`, the release the rewrite was verified against; `cuvis-ai-core>=0.17.0` is unchanged. Every earlier tag imports the re-exports and stops working against a cuvis-ai without them, so upgrade to this release rather than pinning an older one.
- Security: the pip-audit step now fails the build (it ran behind `|| true`) and the locked environment is refreshed for the open advisories: aiohttp 3.14.3, anyio 4.14.2, cryptography 50.0.1, gitpython 3.1.62, gradio 6.28.0 (the upstream demo `app.py` is its only user; fastapi and starlette move with it), hydra-core 1.3.7, lxml 6.1.3, msgpack 1.2.2, orjson 3.12.0, pip 26.2.1, pygments 2.21.0, pytest 9.1.1, python-dotenv 1.2.3, python-multipart 0.0.32, pytorch-lightning 2.6.6, werkzeug 3.1.8. Ignored with a comment in CI: torch CVE-2025-3000 (fixed in 2.13.0, the pinned line stays) and setuptools PYSEC-2026-3447 (fixed in 83.0.0, but the pinned torch 2.12.0 wheel requires setuptools<82; macOS sdist builds only).

## 0.5.0 - 2026-09-07

- `cuvis_ai_adaclip/weights.py` declares the three AdaCLIP heads (picked by `weight_name`, `adaclip_all` the default, `checkpoint_path` bypasses the cache) and the CLIP ViT-L/14 at 336 px backbone as `WEIGHTS`, registered with `ModelWeights.register` at import and projected by cuvis-ai's `emit_metadata` into the manifest's `weights:` block; `ADACLIP_WEIGHTS` and the mirrored-backbone table are derived from the declarations instead of being written twice. Floors `cuvis-ai-core>=0.17.0` (upgrade the plugins together with core) and `cuvis-ai-schemas>=0.12.0`.

## 0.4.0 - 2026-09-04

- **Weights come from the `cubert-gmbh` Hugging Face mirrors through cuvis-ai-core's weight registry.** `download_weights` resolves the AdaCLIP heads with `ModelWeights.resolve` (`cubert-gmbh/adaclip`, the upstream Drive files unchanged) and the CLIP ViT-L/14@336px backbone is materialized from `cubert-gmbh/clip` into the directory the vendored OpenCLIP loader reads (`$CUVIS_MODEL_CACHE_DIR/clip`, else `~/.cache/clip`), so no Google Drive, `gdown` or OpenAI CDN access is needed and the offline child loads from the provisioned cache (`download-model download adaclip_all` and `download-model download clip_vit_l_14_336`). `gdown` is no longer a dependency, `get_local_weight_path` reports the cached mirror file, and the weight keys are unchanged (`pretrained_all`, `pretrained_mvtec_colondb`, `pretrained_visa_clinicdb`; the upstream README table labels the two dataset heads the other way round, while the file names and the README's Train section agree with the keys). Requires cuvis-ai-core 0.16.0. CLIP backbones other than ViT-L-14-336 still download from OpenAI.

## 0.3.2 - 2026-09-04

- `LossNode` declares its execution stages on the class (`EXECUTION_STAGES = {TRAIN, VAL, TEST}`, cuvis-ai-core 0.14.1) instead of passing `execution_stages=` to the constructor; the `execution_stages` guard assert is gone. Floors `cuvis-ai-core>=0.14.1`, which moves the locked `cuvis-ai-schemas` to 0.10.0.
- Dropped `leakage_check="off"` from the CLI split config (`parse_data_config`): `cuvis-ai-schemas` 0.9 replaced the field with a `constraints` list whose empty default declares no checks, so the intentional split overlap of the examples is unchanged and the config loads again. Floors `cuvis-ai-schemas>=0.10.0` to match.
- Resurrected the `examples/adaclip/` scripts against the current stack and added an import smoke test so they cannot rot silently again. They imported several removed symbols: `cuvis_ai.data.MultiFileCu3sDataModule` (now `cuvis_ai_dataloader.data.MultiCu3sDataModule`), `cuvis_ai_core.data.datasets.SingleCu3sDataModule` (now `cuvis_ai_dataloader.data.Cu3sDataModule`), and `cuvis_ai.training.MultiFileTrainRunConfig` (removed; the scripts already persist the pipeline via `save_to_file`, so the extra trainrun-config save was dropped). The multi-file cu3s scripts now pass `universe_csv` (was `splits_csv`) and no longer pass `pin_memory` / `persistent_workers` / `worker_multiprocessing_context`, which `MultiCu3sDataModule` rejects.
- Renamed the `splits_csv` trainrun key to `universe_csv` in the lentils cu3s configs (`finetune_adaclip`, `lentils_concrete_adaclip`, `lentils_drcnn_adaclip`), matching the dataloader's unified `universe.csv` vocabulary.
- Added `tests/test_examples_importable.py`, which imports every `examples/adaclip/*.py` module in the existing test job so a dead import fails CI. Added `cuvis-ai-dataloader>=0.4.0` to the `dev` extra for it; runtime still provisions the plugin via `configs/plugins/cuvis_ai_dataloader.yaml` rather than a package dependency. Bump the floor to `>=0.5.0` once the universe.csv unification releases, since the cu3s examples pass `universe_csv`.

## 0.3.1 - 2026-08-20

- Removed the dead `[tool.uv.sources]` / `[[tool.uv.index]]` torch cu128 configuration: torch is not a direct dependency of this package and the committed lock resolves it from PyPI, so the tables had no effect anywhere (uv honours them only at the resolution root). Composed child environments receive the host-mirrored torch build from `cuvis-ai-core>=0.12.1`.

## 0.3.0 - 2026-07-22

- Declared node-catalog metadata on the loss base: `LossNode` (and thus `AdaCLIPFocalDiceLoss`) now sets `category = loss` and tags `[differentiable, torch, training]`, so the loss node self-describes in the cuvis-ai node catalog instead of relying on hand-written manifest metadata.

## 0.2.0 - 2026-07-17

- Raised the framework floors to `cuvis-ai-core>=0.11.2` / `cuvis-ai-schemas>=0.8.0`, which fold `TrainerConfig` into a flat `TrainingConfig`. The `examples_cuvis/` scripts construct `TrainingConfig()` with defaults and never reached into the old nested `trainer`, so no example code changed.
- Added a `no-local-sources` CI workflow that fails if `pyproject.toml` declares a local `[tool.uv.sources]` path entry (a machine-specific path must not ship in a release).
- Added training-path support in `AdaCLIPDetector` for non-aggregated outputs (`per_layer_scores`, `image_score_2ch`) while preserving aggregated inference behavior.
- Added a `training_aggregation` constructor parameter (default `True`) to control train-time per-layer vs aggregated behavior.
- Added selective adapter-layer freeze/unfreeze so `pipeline.unfreeze_nodes_by_name(["adaclip"])` updates adapter module groups while keeping the CLIP backbone frozen.
- Added prompt template coverage for `clean / foreign object / contamination` patterns and fixed abnormal prompt duplication (`clean {}` -> `dirty {}`) to preserve normal/anomaly contrast.
- Fixed upstream `predict()` smoothing to skip Gaussian smoothing when per-layer list outputs are returned (`aggregation=False`).
- Added a `predict(**_kwargs)` forward-compatibility path in the upstream wrapper.
- CI: mark the workspace as `git safe.directory` for editable installs.
- **Honor a shared model cache and add a `checkpoint_path` override.** When `CUVIS_MODEL_CACHE_DIR` is set (injected by the cuvis-ai-core run spawner), the fine-tuned weights (`get_weights_dir()`) and the OpenCLIP backbone (`create_model_and_transforms(cache_dir=…)`) resolve under that shared cache instead of `~/.cache`, so a sandboxed child loads them offline after the first download. The AdaCLIP node also accepts an explicit `checkpoint_path` to load fine-tuned weights from a local file.

## 0.1.5 - 2026-06-23

- Require `cuvis-ai-core>=0.10.0` and `cuvis-ai-schemas>=0.7.0`, adopting the released framework versions.
- Dropped the direct `cuvis` SDK dependency (`cuvis==3.5.0`); the plugin node code never used it. cu3s loading for the examples now comes from the `cuvis-ai-dataloader` plugin.
- Migrated the `examples_cuvis/` scripts from the removed `cuvis_ai_core.data.datasets.SingleCu3sDataModule` to `cuvis_ai_dataloader.data.Cu3sDataModule`, building train/val/test as `file_indices` selectors in `DataSplitConfig`.
- Declared `cuvis-ai-dataloader` as a provisioned plugin in `configs/plugins/cuvis_ai_dataloader.yaml` (repo + tag, `[cu3s, coco]` extras) instead of a package dependency, so this plugin's pyproject no longer hard-depends on a sibling plugin. Provision it before running a cu3s example. The `examples` extra keeps only `cuvis-ai>=0.9.0` (which dropped the cuvis SDK) and `loguru`, so neither the plugin nor its examples pull the cuvis SDK.

## 0.1.4 - 2026-06-10

- Require `cuvis-ai-core>=0.7.1` and `cuvis-ai-schemas>=0.5.2` (inherits the upstream security floors transitively).
- Declared the bare-name `plugins:` block (`adaclip`, `cuvis_ai_builtin`) in all eight pipeline configs.
- Added the `cuvis_ai_compat.yml` dependency-compatibility workflow (audits the plugin's deps against the cuvis-ai-core lock).
- Removed the redundant `tests/test_adaclip.py` (covered by `test_cuvis_ai_adaclip.py` and the unit-test files); the integration tests now skip cleanly when the cuvis-ai node catalog is absent.
- Stripped `torch` / `torchvision` wheel hashes from `uv.lock`.

## 0.1.3 - 2026-04-29

- Annotated `AdaCLIPDetector` with `_category = NodeCategory.MODEL` and `_tags = {RGB, IMAGE, ANOMALY, MASK, INFERENCE, LEARNABLE, TORCH}` ClassVars so the node surfaces under the correct category and tag filters in the cuvis-ai palette.
- Pinned `cuvis-ai-schemas>=0.4.0` directly in dependencies (`NodeCategory` / `NodeTag` enums were added there in v0.4.0).
- Dropped `cuvis-ai` and `cuvis-ai-core` git branch overrides from `[tool.uv.sources]`; the whole cuvis stack now resolves from PyPI.
- Stripped `hash` fields from `torch` / `torchvision` wheel entries in `uv.lock`.

## 0.1.2 - 2026-02-25

- Updated cuvis-ai node module paths: `band_selection` → `channel_selector`, `selector` → `channel_selector`, `visualizations` → `anomaly_visualization` (ALL-5300 Steps 1-9)
- Renamed 7 selector classes: `BaselineFalseRGBSelector` → `FixedWavelengthSelector`, `CIRFalseColorSelector` → `CIRSelector`, `HighContrastBandSelector` → `HighContrastSelector`, `SupervisedCIRBandSelector` → `SupervisedCIRSelector`, `SupervisedWindowedFalseRGBSelector` → `SupervisedWindowedSelector`, `SupervisedFullSpectrumBandSelector` → `SupervisedFullSpectrumSelector`, `BandSelectorBase` → `ChannelSelectorBase`
- Updated cuvis-ai-core imports: `CuvisCanvas` → `CuvisPipeline`, `auto_register_package` → `NodeRegistry.auto_register_package`
- Updated cuvis-ai-schemas imports: `PortSpec`, `Context`, `ExecutionStage` moved from `cuvis_ai_core` to `cuvis_ai_schemas`
- Updated 8 pipeline YAML configs with new `class` paths and node names
- Updated 2 test files with new import paths and class names
- Updated README.md code examples with new import paths
- Pinned cuvis-ai and cuvis-ai-core dependencies to `nima/features/consolidation` branch
- Removed duplicate file `statistical_cir_false_color copy.py`
- Removed `statistical_adaclip_channel_selector.py` example (used legacy CuvisCanvas API)

## 0.1.0 - 2026-01-23

- Initial plugin release for cuvis-ai framework with standalone package structure
- `AdaCLIPDetector` node implementing zero-shot anomaly detection (ECCV 2024 AdaCLIP)
- Lazy model initialization with automatic weight download and caching
- Performance optimizations: FP16 inference, CUDA kernel warmup, tensor-based preprocessing
- Gradient flow support for training upstream nodes (channel selectors, preprocessors) while AdaCLIP weights remain frozen
- Dual preprocessing modes: fast tensor-based (default) and exact PIL match for reproducibility
- Input/output ports: `rgb_image` [B,H,W,3] → `scores` [B,H,W,1], `anomaly_score` [B]
- Dependencies: `cuvis-ai-core` v0.1.0, `cuvis-ai` v0.2.3, PyTorch with CUDA 12.8 support
