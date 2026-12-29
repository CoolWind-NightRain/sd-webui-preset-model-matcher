# sd-webui-preset-model-matcher

**v1.2.1** · For Forge Neo (`sd-webui-forge-classic`)

> 中文文档: [README_zh.md](README_zh.md) · **English UI supported** (see [Interface Language](#interface-language))

Filters four kinds of model lists by Forge Neo's current **UI Preset**, so dropdowns only show assets compatible with the active architecture:

| Asset | Filtered UI | Hook |
| --- | --- | --- |
| Checkpoint | `setting_sd_model_checkpoint` dropdown | `modules_forge.main_entry.refresh_models` / `on_preset_change` |
| Textual Inversion (embeddings) | `Textual_Inversion` Extra Networks cards | `modules.ui_extra_networks.create_ui` (wraps each page's `list_items`) |
| Hypernetwork | Any Extra Networks page using `models/hypernetworks` as a preview directory | Same as above |
| ControlNet | `*_controlnet_model_dropdown` dropdowns (including Forge's built-in `sd_forge_controlnet`) | `lib_controlnet.global_state.get_all_controlnet_names` / `get_filtered_controlnet_names` |

- No WebUI source files are modified: everything runs through `script_callbacks` and runtime hooks, restored on unload.
- Reads only safetensors headers (`__metadata__` + tensor shapes), Civitai sidecar JSON, readable pickle keys of legacy `.ckpt` files, and embedding vector widths; **weights are never loaded**.
- Disk cache makes preset switching nearly instantaneous.
- Honors the manual **Model Arch** override from Forge's built-in Checkpoint metadata editor.
- SD2 / SD3 are explicitly excluded (`unsupported`) because Forge Neo no longer provides those presets.
- **Bilingual interface**: English / Chinese notices via the `preset_model_matcher_language` setting (`auto` follows the WebUI startup language).

## Installation

Place the whole directory in:

```text
sd-webui-forge-classic/extensions/sd-webui-preset-model-matcher/
```

Directory layout:

```text
sd-webui-preset-model-matcher/
├─ README.md                 # English documentation
├─ README_zh.md              # 中文文档
├─ .gitignore
├─ scripts/
│  ├─ preset_model_matcher.py   # Core: architecture detection, cache, filtering, i18n (importable without WebUI)
│  └─ ui_binding.py             # Forge hooks: refresh, preset change, component narrowing
└─ storage/                     # arch_cache.json generated at runtime (gitignored)
```

No extra dependencies. If `safetensors` is installed it is used to read metadata; otherwise the standard library parses the 8-byte length prefix + JSON header. Neither path maps tensor data.

## Detection priority

The first layer is always **manual override**: the `sd_arch` field in `<model name>.json` written by Forge's Checkpoint editor (e.g. `"sd_arch": "xl"`). This always wins, which is useful when both file name and metadata are unreliable.

### Checkpoint

1. **Manual** `<model name>.json` → `sd_arch`.
2. **safetensors header metadata**: `modelspec.architecture` (most reliable), `ss_base_model_version`, then `modelspec.title` / `ss_sd_model_name` (weaker, supplemental).
3. **Civitai sidecar** `baseModel`: distinguishes models with identical tensor shapes (FLUX.1 vs FLUX.2 Klein, Qwen-Image 2.0 vs 2.1), so it outranks tensor signatures.
4. **Tensor signature**: first exclude video/audio DiTs (`audio_scale_shift_table`, `scale_shift_table_a2v_ca_*`, `patchify_proj` + `adaln_single`, bare `scale_shift_table` without `t_embedder`) → `unsupported`; otherwise LTX-2's DiT (cross-attention width 2048) would be mistaken for SDXL. Then `joint_blocks.*` → SD3 (`unsupported`); `double_blocks.*` / `single_blocks.*` → `flux`; `conditioner.embedders.1` / `label_emb.*` → `xl`; otherwise the input width of `attn2.to_k.weight` (768 → `sd`, 1024 → SD2.x `unsupported`, 2048 → `xl`).
5. **Legacy `.ckpt` pickle keys**: `conditioner.embedders.1` → `xl`, `cond_stage_model.model.transformer` → SD2.x, `cond_stage_model.transformer.text_model` → `sd`. Pure byte scan (`data.pkl` inside a zip or the first 16 MB), no torch import, no object deserialization.
6. **Filename regex**.
7. Still undetermined: `unknown`, hidden by default.

### Textual Inversion / embeddings

1. **Manual** `sd_arch`.
2. **safetensors header shapes**: keys containing `clip_g*` → `xl` (SDXL dual encoders); `clip_l*` → `sd`.
3. **Vector width**: `.safetensors` header shapes; `.pt` / `.pth` / `.ckpt` / `.bin` via a restricted unpickler that only extracts `size` (whitelist-only, no object execution). 768 → `sd`, 1280 / 2048 → `xl`, 1024 → SD2.x `unsupported`, 4096 → SD3.x `unsupported`.
4. **Training checkpoint name** (already available in Forge's `embedding_db`).
5. **Civitai sidecar**, then **filename**.

### Hypernetwork

Manual → safetensors metadata → filename → Civitai.

> Forge Neo core has no Hypernetwork Extra Networks page and no Hypernetwork dropdown, so this kind normally has "nothing to filter" in the stock UI. The filter is implemented at the `list_items` layer and takes effect as soon as an extension provides such a page or you browse `models/hypernetworks` via the API.

### ControlNet

1. **Manual** `sd_arch`.
2. **safetensors metadata**.
3. **Civitai sidecar** (again to distinguish same-shape models like FLUX.2 Klein / Qwen-Image 2.1).
4. **Tensor signature**: SD3 `joint_blocks.*`, FLUX `double_blocks.*`, SDXL `conditioner.embedders.1`, and `attn2.to_k.weight` input width (768 → `sd`, 2048 → `xl`).
5. **Containing folder name**: `Stable Diffusion 1.5` / `Stable Diffusion XL` / `FLUX` / `Qwen-Image` / `Z-image` / `Anima` / `Noob AI`, etc.
6. **Filename**.

Subdirectories `preprocessor` / `preprocessors` / `annotator` / `annotators` / `downloads` / `clip_vision` inside the ControlNet directory hold preprocessor weights, not ControlNet models, and are ignored (42 such files in the author's library).

### Civitai sidecars (`*.civitai.info`)

Civitai Helper or browser downloaders usually write a JSON next to the model. All four naming styles are supported:

```text
model.civitai.info
model.safetensors.civitai.info
model.civitai.json
model.safetensors.civitai.json
```

Only `baseModel` is read; empty files, `{}` and sidecars without `baseModel` are ignored. Only sidecars whose `model.type` is empty or `Checkpoint` are accepted (ControlNet sidecars are checked against `ControlNet`); LoRA / VAE sidecars cannot pollute classification.

| Civitai `baseModel` | Detected as |
| --- | --- |
| `SD 1.4`, `SD 1.5`, `SD 1.5 Hyper`, `SD 1.5 LCM` | `sd` |
| `SDXL 1.0`, `Illustrious`, `Pony`, `NoobAI` | `xl` |
| `Flux.1 D`, `Flux.1 S`, `Flux.1 Krea` | `flux` |
| `Flux.2 Klein` | `klein` |
| `Qwen Image` / `Qwen Image Edit` | `qwen` |
| `Qwen Image 2.1` | `qwen21` |
| `Lumina` / `Lumina 2` | `lumina` |
| `ZImageTurbo` / `ZImageBase` | `zit` |
| `Wan 2.2` / `Wan Video 2.2` | `wan` |
| `Anima` | `anima` |
| `Ernie Image` | `ernie` |
| `PiD` / `PiD 1.5` | `pid` |
| `Krea 2` | `krea` |
| `MOSS` / `MOSS Image` | `moss` |

`SD 2.x`, `SD 3.x`, `Wan 2.1`, `Flux.2 D/Dev` → `unsupported`. Values with no Forge preset such as `Other` or `Boogu` stay `unknown`.

## Cache

`storage/arch_cache.json`:

- Key: absolute file path + asset kind (same filename in different directories never collides).
- Invalidated when the file `mtime_ns`, size, or the `mtime_ns` of its `.json` / `.civitai.info` / `.civitai.json` sidecar changes.
- Atomic writes via temp file + `os.replace`.
- To force a full rescan, delete the file and restart/refresh. `CACHE_VERSION` automatically invalidates old cache formats when detection rules change.

## Forge hooks (no source edits)

### Checkpoint

Forge creates the preset and checkpoint dropdowns in `modules_forge/main_entry.py` and binds `ui_forge_preset.change` to `main_entry.on_preset_change`. This extension replaces both module-level functions in `on_before_ui` (before `create_ui`, so Forge's binding captures the wrapped versions):

- `refresh_models`: gets Forge's full list, then filters by `shared.opts.forge_preset` → covers startup refresh, the refresh button, and `root_block.load`.
- `on_preset_change`: calls the original to preserve all 22 UI updates, replaces only the first (checkpoint dropdown) `choices`, and fixes `value` to a model still present in the list (preferring the preset's remembered `forge_checkpoint_<preset>`).

### Extra Networks (embeddings / hypernetworks)

`ui_extra_networks.create_ui` is wrapped before pages are built: for every page whose preview directories fall into a filtered model directory, `page.list_items` is wrapped. The first paint, the `Refresh` button, and the preset-change event below all share this single method. `_cards_html` components are captured in `on_after_component` and used to push new HTML when the preset changes.

### ControlNet

Wraps `lib_controlnet.global_state.get_all_controlnet_names` and `get_filtered_controlnet_names`, covering the initial dropdown, the refresh button, control-type filtering (`filter_selected`), and third-party UIs that reuse those helpers.

Two details:

- `from lib_controlnet.global_state import get_all_controlnet_names` copies the function reference (e.g. in `lib_controlnet.api`), so already-imported references are rebound to the wrapper at install time and restored on unload.
- If ControlNet builds its dropdown after this hook, `on_after_component` narrows that component's `choices` in place so the first paint is filtered too.

`on_script_unloaded` restores every function and page method so Reload UI never double-wraps.

### Wait feedback (toasts)

Switching presets, refreshing model lists, first opening a large model page, and genuinely loading a model (`forge_model_reload` in `modules/sd_models.py`) are synchronous blocking calls with no browser feedback. This extension pushes a Gradio toast before and after each:

- Start: "Filtering…, please wait…", with an estimated "last time ~N s" when history exists.
- End: replaced by "…ready (X.X s)" and dismissed shortly after.
- Extra Networks pages only announce when previously slow (> 0.8 s) or with > 200 cards; small pages stay silent.
- Model load only announces when a real reload happens (unchanged `forge_hash` passes straight through).

Cost estimates are a rolling in-process average and are never written to the cache file. **All toast messages are localized** via the language setting below.

## Preset reference

| Preset | Detected architectures / common keywords |
| --- | --- |
| `sd` | SD1.x; `stable-diffusion-v1`, `sd_v1`, Anything v3/v4/v5, AWPainting v1x |
| `xl` | SDXL; `stable-diffusion-xl`, `sdxl`, Pony, Illustrious, NoobAI, AnythingXL, WAI |
| `flux` | Flux.1; `flux-1`, `flux.1`, Flux Dev/Schnell, Chroma |
| `klein` | Flux.2 / Klein; `flux-2`, `klein` |
| `qwen` | Qwen-Image; `qwen-image` |
| `qwen21` | Qwen-Image-2.1; `qwen-image-2`, `qwen21` |
| `lumina` | Lumina-Image-2.0; `lumina-image-2`, `lumina_2` |
| `zit` | Z-Image-Turbo; `z-image`, `zimage` |
| `wan` | Wan2.2; `wan-2.2`, `wan2.2` |
| `anima` | Anima 2B/2.9B/3.8B; `anima` |
| `ernie` | Ernie-Image; `ernie-image` |
| `pid` | PiD 1.5; `pid` |
| `krea` | Krea2; `krea-2`, `krea2` |
| `moss` | MOSS-Image; `moss-image` |
| `ph3` / `h3i` / `h3` | Presets from the MiniMax H3 extension; common filename rules included |

Mappings live in `PRESET_MAPPING` and `_FILENAME_RULES` in `scripts/preset_model_matcher.py`. When a third-party preset is not in `PRESET_MAPPING`, the extension **does not filter**, avoiding empty dropdowns on a guess.

### SD2 / SD3 and non-image models

Forge Neo's `PresetArch` only covers SD1, SDXL, Flux.1, Flux.2, Qwen, Lumina, Z-Image, Wan, Anima, Ernie, PiD, Krea2, Qwen-Image-2.1 and MOSS-Image. Therefore:

- `stable-diffusion-v2*`, `stable-diffusion-v3*`, `sd2*`, `sd3*` → `unsupported` (intentional, not a missed rule);
- `acestep*` / `ace-step*` / `minimax_music*` (audio), `wan2.1*` (Forge's `wan` is Wan2.2), `ltx*` (LTX-Video / LTX-2, including audio/video DiTs with `audio_scale_shift_table`) → `unsupported`.

`unsupported` is always hidden; `unknown` is controlled by `show_unknown`.

## Settings

A **Preset Model Matcher** section appears in the WebUI settings page:

| Setting | Default | Description |
| --- | --- | --- |
| `preset_model_matcher_enabled` | On | Master switch for Checkpoints; off restores Forge's native dropdown |
| `preset_model_matcher_filter_extra_networks` | On | Filter Extra Networks cards (Textual Inversion / Hypernetwork) |
| `preset_model_matcher_filter_controlnet` | On | Filter ControlNet model dropdowns |
| `preset_model_matcher_show_unknown` | Off | Also show models whose architecture cannot be detected |
| `preset_model_matcher_language` | `auto` | Interface language for notices: `auto` (follow WebUI startup language), `zh-CN`, `en-US` |

### Interface Language

The `Interface language` dropdown in the **Preset Model Matcher** settings section offers:

| Value | Behavior |
| --- | --- |
| `auto` | Default. Resolves from the language the WebUI was started with (WebUI language setting when available, then OS locale / Windows UI language): Chinese environment → Chinese notices, English environment → English notices. |
| `zh-CN` | Force Chinese notices. |
| `en-US` | Force English notices. |

Every wait/completion toast (preset switch, model refresh, Extra Networks buffering, model loading) is localized. Switching the setting takes effect on the next action without restarting WebUI. Setting labels stay in English to match Forge Neo's settings page.

**When the current preset has no matching models, the list stays empty** rather than falling back to every architecture — an empty list is the correct answer, and a fallback would only make filtering look broken. The console prints `no checkpoint matched preset 'xxx'; leaving the dropdown empty.` to explain.

Known side effect: after switching presets Forge immediately loads the checkpoint remembered for that preset; if the dropdown is empty with value `None`, `checkpoint_change` may clear `sd_model_checkpoint`. This is the "prefer an empty list over a misleading one" trade-off — install a model for that architecture, or point the preset's checkpoint to an existing model.

## Measured coverage

On the author's Forge Neo library (`models/` copied from ComfyUI, including many unconventional names):

| Asset | Files | Result | Notes |
| --- | --- | --- | --- |
| Checkpoint | 285 | `sd` 179, `xl` 76, `flux` 3, `krea` 3, `moss` 4, `qwen` 4, `anima` 4, `qwen21` 1, `lumina` 1, `zit` 1 | 4 `unknown` (Boogu / Ideogram int8 convrot), 5 SD3 `unsupported` |
| Textual Inversion | 75 | `sd` 48, `xl` 26 | The single unresolved `charturnerv21.pt` has width 1024 → correctly SD2.x |
| ControlNet | 314 | `xl` 125, `sd` 85, `flux` 39, `anima` 9, `zit` 7, `qwen` 1 | 6 SD3 `unsupported`, 42 preprocessor weights ignored |
| Hypernetwork | 1 | `sd` 1 | Via Civitai sidecar |

## Known limitations

- **`.ckpt` / `.gguf`**: `.ckpt` pickle scanning is plain text (recognizes common old SD1/SD2/SDXL layouts), not full pickle parsing; GGUF has no unified architecture field and relies on filename and sidecars.
- **ControlNet dropdown keys are basenames**: Forge uses `os.path.splitext(os.path.basename(file))[0]`, so same-named models collide — Forge's own behavior, which the filter cannot disambiguate.
- **No Hypernetwork UI in Forge Neo core**: filtering works at `list_items` / API level once an extension provides the page.
- **Directories in `extra_model_paths.yaml`**: if a directory name is not one of `embeddings` / `hypernetworks` / `ControlNet` / `Stable-diffusion` (or `checkpoints`), asset kind cannot be determined → kept as is (no false hiding, but no filtering either). Recognized names are classified by name.
- Filename regex cannot cover every naming scheme. When misclassified, use **Model Arch** in the Checkpoint editor (writes `<model name>.json` and hits the manual override next time).
- Extensions that replace the model pickers wholesale bypass this filter.

## Troubleshooting

**Nothing changes after switching presets**

1. Check the console for:
   ```text
   [Preset Model Matcher] installed checkpoint filter hook
   [Preset Model Matcher] installed ControlNet filter hook
   [Preset Model Matcher] installed model load feedback hook
   [Preset Model Matcher] filtering Extra Networks page 'Textual Inversion' (kind=embedding)
   [Preset Model Matcher] ready: preset='sd', checkpoints=285, model dirs=9, language=en-US (setting='auto')
   ```
2. Verify the relevant switches are on (Checkpoint / Extra Networks / ControlNet are independent).
3. Verify the current preset is in `PRESET_MAPPING`; third-party presets are not filtered by default.
4. Delete `storage/arch_cache.json` and try again.

**Dropdown is empty**

There are genuinely no matching models in your library for that preset (e.g. `Flux.2-Klein` selected without any Klein models). Install a model for that architecture, or set the correct **Model Arch**; the console prints `no checkpoint matched preset 'xxx'`.

**Embedding is assigned to the wrong preset**

When an embedding has no metadata/manual override, classification relies entirely on vector width (768 / 1280 / 2048). Width 1024 or 4096 is classified as SD2.x / SD3.x and hidden — intentional, because these cannot run under any Forge Neo preset.

**Conflict with another extension**

Only `main_entry.refresh_models` / `main_entry.on_preset_change`, `ui_extra_networks.create_ui`, and two `lib_controlnet.global_state` helpers are wrapped, and all are restored on unload. If another extension wraps the same function, the last loaded one wins; disable the other temporarily to confirm.

These hooks do not start Forge, nor do they replace a real WebUI restart for verification.

## Changelog

### v1.2.1

- Fixed a ControlNet dropdown race during preset switching: `_cn_choices()` now reads the unwrapped `get_all_controlnet_names()` before applying the target preset filter, preventing double-filtering against a stale current preset (which could leave the dropdown empty or showing the old preset's models).

### v1.2.0

**Internationalization**

- Added `preset_model_matcher_language` setting (`auto` / `zh-CN` / `en-US`). `auto` follows the WebUI startup language: Chinese environments keep Chinese notices, English environments get English notices automatically.
- Moved all 11 hardcoded Chinese Gradio toast notices into a built-in i18n dictionary with complete Chinese and English wording (model filtering, preset application, Extra Networks buffering, model loading, duration hints).
- No new dependencies; filtering logic and Chinese defaults are unchanged; language changes take effect immediately.
- Split documentation into English [README.md](README.md) and Chinese [README_zh.md](README_zh.md).

### v1.1.0

**Detection**

- Added a video/audio DiT exclusion layer before cross-attention width detection: `audio_scale_shift_table`, `scale_shift_table_a2v_ca_*`, `patchify_proj` + `adaln_single`, and bare `scale_shift_table` without `t_embedder` → `unsupported`. Fixes LTX-2 DiTs (cross-attention width 2048) being misclassified as SDXL and leaking into the SDXL dropdown.
- Completed the detection chain with Civitai sidecars, ControlNet folder classification, legacy `.ckpt` pickle key scanning, and embedding vector-width fallback; covers Krea2, MOSS-Image, Qwen-Image 2.1, Z-Image, Anima, Lumina, Ernie, PiD, MiniMax H3 and other new presets.
- Manual **Model Arch** overrides always take priority.

**Filtering**

- When the current preset has no matching models, lists stay empty instead of falling back to all models (removed `preset_model_matcher_fallback_all`). An empty list is the correct answer; a fallback only makes filtering look broken.

**Interaction**

- Gradio toasts before/after preset switches, model refreshes, first opening a large model page, and genuine model loads (`forge_model_reload`), with a "last time ~N s" estimate when history exists.
- Extra Networks pages only announce when previously slow (> 0.8 s) or with > 200 cards; small pages stay silent.

**Other**

- `CACHE_VERSION` bumped to 8; old cache is automatically invalidated and rescanned.
- README rewritten with detection priority, Forge hooks, settings table, measured coverage and troubleshooting.
