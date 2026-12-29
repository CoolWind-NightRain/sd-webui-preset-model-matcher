# sd-webui-preset-model-matcher

**v1.2.1** · 适用于 Forge Neo（`sd-webui-forge-classic`）

>  English documentation: [README.md](README.md) · 支持 **中文 / English** 双语界面（见[界面语言](#界面语言)）

按 Forge Neo 当前 **UI Preset** 过滤四类模型列表，让下拉框里只剩下和当前架构兼容的资产：

| 资产 | 过滤对象 | Hook 位置 |
| --- | --- | --- |
| Checkpoint | `setting_sd_model_checkpoint` 下拉框 | `modules_forge.main_entry.refresh_models` / `on_preset_change` |
| Textual Inversion (embeddings) | Extra Networks 的 `Textual_Inversion` 页面卡片 | `modules.ui_extra_networks.create_ui`（包裹每页的 `list_items`） |
| Hypernetwork | 任何把 `models/hypernetworks` 作为预览目录的 Extra Networks 页面 | 同上 |
| ControlNet | `*_controlnet_model_dropdown` 下拉框（含 Forge 内置 `sd_forge_controlnet`） | `lib_controlnet.global_state.get_all_controlnet_names` / `get_filtered_controlnet_names` |

- 不修改 WebUI 源码，全部通过 `script_callbacks` + 运行时 Hook 实现，卸载时原样还原。
- 只读取 safetensors 头部（`__metadata__` + 张量形状）、Civitai 侧车 JSON、旧 `.ckpt` 的可读 pickle 键名，以及 embedding 的向量宽度；**不加载权重**。
- 带磁盘缓存，切换 Preset 基本无感。
- 支持 Forge 自带 Checkpoint 元数据编辑器里的 **Model Arch** 手动覆盖。
- SD2 / SD3 被明确排除（`unsupported`），因为 Forge Neo 已移除这两个 Preset。

## 安装

把整个目录放到：

```text
sd-webui-forge-classic/extensions/sd-webui-preset-model-matcher/
```

目录结构：

```text
sd-webui-preset-model-matcher/
├─ README.md
├─ .gitignore
├─ scripts/
│  ├─ preset_model_matcher.py   # 核心：架构识别、缓存、过滤、i18n（可脱离 WebUI 导入）
│  └─ ui_binding.py             # Forge Hook：刷新、Preset 切换、组件收窄
└─ storage/                     # 运行时自动生成 arch_cache.json（已 gitignore）
```

无需额外依赖。`safetensors` 库可用时用它读 metadata，不可用时回退到标准库解析 8 字节长度 + JSON 头；两条路径都不加载张量。

## 识别优先级

公共的第一层永远是**手动覆盖**：Forge 的 Checkpoint 编辑页写入的同名 `<模型名>.json` 里的 `sd_arch`（例如 `"sd_arch": "xl"`）。这一层优先级最高，适合文件名和元数据都不可信的模型。

### Checkpoint

1. **手动** `<模型名>.json` 的 `sd_arch`。
2. **safetensors 头元数据**：`modelspec.architecture`（最可靠）、`ss_base_model_version`、`modelspec.title` / `ss_sd_model_name`（较弱，仅补充）。
3. **Civitai 侧车** `baseModel`：能区分张量形状区分不了的东西（FLUX.1 与 FLUX.2 Klein、Qwen-Image 2.0 与 2.1），所以排在形状之前。
4. **张量签名**：先排除视频 / 音频 DiT（`audio_scale_shift_table`、`scale_shift_table_a2v_ca_*`、`patchify_proj` + `adaln_single`、以及没有 `t_embedder` 的裸 `scale_shift_table`）→ unsupported，否则 LTX-2 这类模型的交叉注意力宽度同样是 2048，会被误判成 `xl`；然后 `joint_blocks.*` → SD3（unsupported）；`double_blocks.*` / `single_blocks.*` → `flux`；`conditioner.embedders.1` / `label_emb.*` → `xl`；否则看 `attn2.to_k.weight` 的输入维（768 → `sd`、1024 → SD2.x unsupported、2048 → `xl`）。
5. **旧 `.ckpt` 的 pickle 键名**：`conditioner.embedders.1` → `xl`、`cond_stage_model.model.transformer` → SD2.x、`cond_stage_model.transformer.text_model` → `sd`。这一层只是纯字节扫描（`zip` 里的 `data.pkl` 或文件前 16 MB），不导入 torch、不反序列化对象。
6. **文件名正则**。
7. 仍然无法判断：`unknown`，默认隐藏。

### Textual Inversion / embeddings

1. **手动** `sd_arch`。
2. **safetensors 头形状**：键名含 `clip_g*` → `xl`（SDXL 双编码器）；含 `clip_l*` → `sd`。
3. **向量宽度**：`.safetensors` 读头里的 shape；`.pt` / `.pth` / `.ckpt` / `.bin` 用受限 Unpickler 只取 `size` 字段（白名单类，不执行任何对象）。768 → `sd`、1280 / 2048 → `xl`、1024 → SD2.x unsupported、4096 → SD3.x unsupported。
4. **训练时记录的 Checkpoint 名**（Forge 已加载的 `embedding_db` 里现成的字段）。
5. **Civitai 侧车**，最后是**文件名**。

### Hypernetwork

手动 → safetensors 元数据 → 文件名 → Civitai。

> Forge Neo 核心没有 Hypernetwork 的 Extra Networks 页面，也没有 Hypernetwork 下拉框，所以这一类在官方 UI 上通常“没有可过滤的东西”；插件把能力做在 `list_items` 层，一旦你装了提供该页面的扩展、或通过 API 浏览 `models/hypernetworks`，过滤就会生效。

### ControlNet

1. **手动** `sd_arch`。
2. **safetensors 元数据**。
3. **Civitai 侧车**（同样为了区分 FLUX.2 Klein / Qwen-Image 2.1 这类同形状模型）。
4. **张量签名**：SD3 的 `joint_blocks.*`、FLUX 的 `double_blocks.*`、SDXL 的 `conditioner.embedders.1`、以及 `attn2.to_k.weight` 输入维（768 → `sd`、2048 → `xl`）。
5. **所在文件夹名**：`Stable Diffusion 1.5` / `Stable Diffusion XL` / `FLUX` / `Qwen-Image` / `Z-image` / `Anima` / `Noob AI` 等，按目录归类。
6. **文件名**。

ControlNet 目录里的 `preprocessor` / `preprocessors` / `annotator` / `annotators` / `downloads` / `clip_vision` 子目录存放的是预处理器权重，不是 ControlNet 模型，会被直接忽略（实测该库 42 个这类权重）。

### Civitai 侧车（`*.civitai.info`）

Civitai Helper 或浏览器下载器通常会在模型旁生成一个 JSON，下列四种命名都支持：

```text
model.civitai.info
model.safetensors.civitai.info
model.civitai.json
model.safetensors.civitai.json
```

只读 `baseModel`；空文件、`{}`、没有 `baseModel` 的侧车会被忽略。只接受 `model.type` 为空或 `Checkpoint` 的侧车（ControlNet 侧车另按 `ControlNet` 类型校验），LORA / VAE 等侧车不会污染判定。

| Civitai `baseModel` | 识别为 |
| --- | --- |
| `SD 1.4`、`SD 1.5`、`SD 1.5 Hyper`、`SD 1.5 LCM` | `sd` |
| `SDXL 1.0`、`Illustrious`、`Pony`、`NoobAI` | `xl` |
| `Flux.1 D`、`Flux.1 S`、`Flux.1 Krea` | `flux` |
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

`SD 2.x`、`SD 3.x`、`Wan 2.1`、`Flux.2 D/Dev` → `unsupported`。`Other`、`Boogu` 等 Forge 没有对应 Preset 的值保持 `unknown`。

## 缓存

`storage/arch_cache.json`：

- 键：文件绝对路径 + 资产类型（同名文件在不同目录不会互相污染）。
- 失效条件：文件 `mtime_ns`、大小，或同名 `.json` / `.civitai.info` / `.civitai.json` 的 `mtime_ns` 变化。
- 写入方式：临时文件 + `os.replace`，原子替换。
- 改了识别规则后想强制重扫：删除该文件再重启/刷新。缓存格式升级时 `CACHE_VERSION` 会自动让旧缓存失效。

## Forge Hook（不修改源码）

### Checkpoint

Forge 在 `modules_forge/main_entry.py` 里创建 Preset 与 Checkpoint 下拉框，并把 Preset 的 `change` 绑到 `main_entry.on_preset_change`。本扩展在 `on_before_ui` 阶段（早于 `create_ui`，因此 Forge 的绑定会捕获到包裹后的函数）替换两个模块级函数：

- `refresh_models`：先拿 Forge 完整列表，再按 `shared.opts.forge_preset` 过滤 → 覆盖启动刷新、刷新按钮、`root_block.load`。
- `on_preset_change`：先调用原函数保留它返回的 22 个 UI 更新，只替换第 1 个（Checkpoint 下拉框）的 `choices`，并把 `value` 修正为列表内仍然存在的模型（优先该 Preset 上次使用的 `forge_checkpoint_<preset>`）。

### Extra Networks（embeddings / hypernetwork）

`ui_extra_networks.create_ui` 在构建页面之前被包裹：对每个预览目录落在被过滤目录里的页面，把 `page.list_items` 包一层过滤。首次渲染、`Refresh` 按钮、以及下面的 Preset 切换共用同一个方法，所以只有一处需要维护。`_cards_html` 组件在 `on_after_component` 里记录，Preset 变化时用它把新 HTML 推回页面。

### ControlNet

包裹 `lib_controlnet.global_state.get_all_controlnet_names` 与 `get_filtered_controlnet_names`，覆盖首次下拉、Refresh 按钮、控制类型过滤（`filter_selected`），以及复用这两个 helper 的第三方 UI。

两点细节：

- `from lib_controlnet.global_state import get_all_controlnet_names` 会复制函数引用（例如 `lib_controlnet.api`），所以安装时会把已导入模块里的同名引用一并重绑到包裹版本，卸载时再换回。
- 如果 ControlNet 扩展在本 Hook 之后才构建下拉框，`on_after_component` 会就地收窄该组件的 `choices`，避免首次渲染漏过过滤。

`on_script_unloaded` 会还原全部函数与页面方法，避免 Reload UI 后重复包裹。

### 等待提示（toast）

切 Preset、刷新模型列表、首次打开一个模型页、真正加载模型（`modules/sd_models.py` 的 `forge_model_reload`）都是同步阻塞调用，浏览器在这段时间里完全没有反馈。本扩展在阻塞前后各推一条 Gradio toast：

- 开始时「正在…，请稍候…」，若之前跑过同类操作还会带上「上次约 N 秒」的估算；
- 结束时替换为「…已就绪（X.X 秒）」并很快消失；
- Extra Networks 页面只在“之前慢过（> 0.8 秒）”或“卡片数 > 200”时才提示，小页面保持安静；
- 模型加载只在真的要重新加载时提示（`forge_hash` 未变时直接透传，生成前的例行检查不会刷屏）。

耗时估算是进程内滚动平均，不写进缓存文件。

## Preset 对照表

| Preset | 识别的架构 / 常见关键词 |
| --- | --- |
| `sd` | SD1.x；`stable-diffusion-v1`、`sd_v1`、Anything v3/v4/v5、AWPainting v1x |
| `xl` | SDXL；`stable-diffusion-xl`、`sdxl`、Pony、Illustrious、NoobAI、AnythingXL、WAI |
| `flux` | Flux.1；`flux-1`、`flux.1`、Flux Dev/Schnell、Chroma |
| `klein` | Flux.2 / Klein；`flux-2`、`klein` |
| `qwen` | Qwen-Image；`qwen-image` |
| `qwen21` | Qwen-Image-2.1；`qwen-image-2`、`qwen21` |
| `lumina` | Lumina-Image-2.0；`lumina-image-2`、`lumina_2` |
| `zit` | Z-Image-Turbo；`z-image`、`zimage` |
| `wan` | Wan2.2；`wan-2.2`、`wan2.2` |
| `anima` | Anima 2B/2.9B/3.8B；`anima` |
| `ernie` | Ernie-Image；`ernie-image` |
| `pid` | PiD 1.5；`pid` |
| `krea` | Krea2；`krea-2`、`krea2` |
| `moss` | MOSS-Image；`moss-image` |
| `ph3` / `h3i` / `h3` | MiniMax H3 扩展的 Preset；已内置常见文件名规则，可继续补充 |

映射表在 `scripts/preset_model_matcher.py` 的 `PRESET_MAPPING` 与 `_FILENAME_RULES`。第三方 Preset 不在 `PRESET_MAPPING` 中时，扩展**不过滤**，避免把下拉框清空。

### SD2 / SD3 与非图像模型

Forge Neo 的 `PresetArch` 只有 SD1、SDXL、Flux.1、Flux.2、Qwen、Lumina、Z-Image、Wan、Anima、Ernie、PiD、Krea2、Qwen-Image-2.1、MOSS-Image。因此：

- `stable-diffusion-v2*`、`stable-diffusion-v3*`、`sd2*`、`sd3*` → `unsupported`（刻意行为，不是漏识别）；
- `acestep*` / `ace-step*` / `minimax_music*`（音频）、`wan2.1*`（Forge 的 `wan` 是 Wan2.2）、`ltx*`（LTX-Video / LTX-2，含 `audio_scale_shift_table` 的音视频 DiT）→ `unsupported`。

`unsupported` 始终隐藏；`unknown` 由 `show_unknown` 决定。

## 设置

WebUI 设置页会出现 **Preset Model Matcher** 分组：

| 设置 | 默认 | 说明 |
| --- | --- | --- |
| `preset_model_matcher_enabled` | 开 | Checkpoint 总开关；关闭后恢复 Forge 原生下拉框 |
| `preset_model_matcher_filter_extra_networks` | 开 | 过滤 Extra Networks 卡片（Textual Inversion / Hypernetwork） |
| `preset_model_matcher_filter_controlnet` | 开 | 过滤 ControlNet 下拉框 |
| `preset_model_matcher_show_unknown` | 关 | 是否显示无法识别架构的模型 |
| `preset_model_matcher_language` | `auto` | 界面语言：`auto`（跟随 WebUI 启动语言）、`zh-CN`、`en-US` |

## 界面语言

设置页 **Preset Model Matcher** 分组里的 `Interface language` 下拉框提供三个选项：

| 值 | 行为 |
| --- | --- |
| `auto` | 默认。按 WebUI 启动时的语言选择（依次检查 WebUI 的语言设置、系统区域设置与 Windows 界面语言）：中文环境显示中文，英文环境显示英文。 |
| `zh-CN` | 强制中文提示（toast）。 |
| `en-US` | 强制英文提示（toast）。 |

所有等待 / 完成通知（切换 Preset、刷新模型列表、缓冲 Extra Networks 页面、加载模型）都已国际化；切换语言后下一次操作立即生效，无需重启 WebUI。设置项本身保持英文标签，与 Forge Neo 设置页一致。

**当前 Preset 没有任何对应模型时，列表就是空的**，不会退回去显示其它架构的模型——空列表本身是正确答案，回落成全量只会让人以为过滤失效。控制台会打印一行 `no checkpoint matched preset 'xxx'; leaving the dropdown empty.` 说明原因。

已知副作用：Forge 切换 Preset 后会立刻按该 Preset 记住的 Checkpoint 加载模型；如果下拉框为空、值为 `None`，`checkpoint_change` 可能把 `sd_model_checkpoint` 置空。这是“宁可空着也不误导”的取舍——装上对应架构的模型，或把该 Preset 的 Checkpoint 指向一个存在的模型即可。

## 实测覆盖率

在作者这套 Forge Neo 模型库（`models/` 直接从 ComfyUI 目录拷来，包含大量非常规命名）上的结果：

| 资产 | 文件数 | 识别结果 | 备注 |
| --- | --- | --- | --- |
| Checkpoint | 285 | `sd` 179、`xl` 76、`flux` 3、`krea` 3、`moss` 4、`qwen` 4、`anima` 4、`qwen21` 1、`lumina` 1、`zit` 1 | 仅 4 个 `unknown`（Boogu / Ideogram 的 int8 convrot）、5 个 SD3 `unsupported` |
| Textual Inversion | 75 | `sd` 48、`xl` 26 | 唯一未解析的 `charturnerv21.pt` 宽度 1024 → 正确判为 SD2.x |
| ControlNet | 314 | `xl` 125、`sd` 85、`flux` 39、`anima` 9、`zit` 7、`qwen` 1 | 6 个 SD3 `unsupported`，42 个预处理器权重被忽略 |
| Hypernetwork | 1 | `sd` 1 | 靠 Civitai 侧车 |

## 已知限制

- **`.ckpt` / `.gguf`**：`.ckpt` 的 pickle 只做纯文本扫描（能认出常见的老式 SD1/SD2/SDXL 布局），不是完整的 pickle 解析；GGUF 没有统一的架构字段，只能靠文件名与侧车。
- **ControlNet 的下拉项是 basename**：Forge 用 `os.path.splitext(os.path.basename(file))[0]` 作 key，同名模型会互相覆盖——这是 Forge 自身的行为，过滤层无法区分。
- **Hypernetwork 在 Forge Neo 核心没有 UI**：能力做在 `list_items` / API 层，装了提供该页面的扩展才会看到界面效果。
- **`extra_model_paths.yaml` 里的目录**：目录名不是 `embeddings` / `hypernetworks` / `ControlNet` / `Stable-diffusion`（或 `checkpoints`）时会退化为“无法判断资产类型 → 保留”，此时不会误隐藏，但也不会过滤。目录名符合上述任一名字时按名字归类。
- 文件名正则不可能覆盖所有命名。误判时的正解是 Checkpoint 编辑页的 **Model Arch**（生成 `<模型名>.json`，下次直接命中）。
- 其他扩展若整体替换了模型选择器，过滤不会生效。

## 排障

**切换 Preset 后没有变化**

1. 看控制台是否有：
   ```text
   [Preset Model Matcher] installed checkpoint filter hook
   [Preset Model Matcher] installed ControlNet filter hook
   [Preset Model Matcher] installed model load feedback hook
   [Preset Model Matcher] filtering Extra Networks page 'Textual Inversion' (kind=embedding)
   [Preset Model Matcher] ready: preset='sd', checkpoints=285, model dirs=9
   ```
2. 确认对应开关是开的（Checkpoint / Extra Networks / ControlNet 三个独立开关）。
3. 确认当前 Preset 在 `PRESET_MAPPING` 中；第三方 Preset 默认不过滤。
4. 删 `storage/arch_cache.json` 再试。

**下拉框变空**

说明这个 Preset 在你的模型库里确实一个匹配的都没有（例如选了 `Flux.2-Klein` 但没装 Klein 模型）。装上对应架构的模型，或给模型设置正确的 **Model Arch**；控制台会打印 `no checkpoint matched preset 'xxx'`。

**Embedding 被分到错误的 Preset**

embedding 没有元数据可手动覆盖时，判定完全依赖向量宽度（768 / 1280 / 2048）。宽度是 1024 或 4096 的会被判为 SD2.x / SD3.x 并隐藏——这是刻意的，因为它们无法在任何 Forge Neo Preset 下工作。

**与其他扩展冲突**

本扩展只包裹 `main_entry.refresh_models` / `main_entry.on_preset_change`、`ui_extra_networks.create_ui`、`lib_controlnet.global_state` 的两个 helper，并在卸载时还原。若另一个扩展也包裹同一函数，最后加载的那个生效；可临时停用另一个确认。

这两个脚本不启动 Forge，也不替代一次真实的 WebUI 重启验证。

## 更新记录

### v1.2.1

- 修复切换预设时 ControlNet 下拉框的竞态：`_cn_choices()` 改为先从未包装的 `get_all_controlnet_names()` 取全量名称，再按目标预设过滤一次，避免与尚未更新的当前预设二次取交集导致下拉变空或残留旧预设模型。

### v1.2.0

**国际化**

- 新增 `preset_model_matcher_language` 设置（`auto` / `zh-CN` / `en-US`），默认 `auto` 跟随 WebUI 启动语言：中文环境保持中文，英文环境自动显示英文。
- 将全部 11 条硬编码中文 Gradio toast 通知迁移到内置 i18n 字典，提供完整中英文文案（筛选模型、应用预设、缓冲 Extra Networks 页面、加载模型、耗时估算等）。
- 不引入新依赖，不改变任何过滤逻辑或中文默认显示；切换语言即时生效。
- 文档拆分为英文 [README.md](README.md) 与中文 [README_zh.md](README_zh.md)。

### v1.1.0

**识别**

- 新增视频 / 音频 DiT 排除层，在交叉注意力宽度判定之前生效：`audio_scale_shift_table`、`scale_shift_table_a2v_ca_*`、`patchify_proj` + `adaln_single`、以及没有 `t_embedder` 的裸 `scale_shift_table` 都判为 `unsupported`。修复 LTX-2 的 DiT（交叉注意力宽度同样是 2048）被当成 SDXL，混进 SDXL 下拉框的问题。
- 识别链补齐 Civitai 侧车、ControlNet 文件夹归类、旧 `.ckpt` 的 pickle 键名扫描、embedding 向量宽度回退，覆盖 Krea2、MOSS-Image、Qwen-Image 2.1、Z-Image、Anima、Lumina、Ernie、PiD、MiniMax H3 等新 Preset。
- 手动 **Model Arch** 覆盖始终优先。

**过滤**

- 当前 Preset 没有任何对应模型时，列表保持为空，不再回退成全部模型（移除 `preset_model_matcher_fallback_all` 设置）。空列表是正确答案，回落只会让人误以为过滤失效。

**交互**

- 切换 Preset、刷新模型列表、首次打开一个大模型页、以及真正加载模型（`forge_model_reload`）时，显示 Gradio toast，并在已知历史耗时的情况下给出「上次约 N 秒」估算。
- Extra Networks 页面只在之前慢过（> 0.8 秒）或卡片数 > 200 时提示，小页面保持安静。

**其它**

- `CACHE_VERSION` 升到 8，旧缓存自动失效并重扫。
- README 重写：识别优先级、Forge Hook、设置表、实测覆盖率与排障全部更新。
