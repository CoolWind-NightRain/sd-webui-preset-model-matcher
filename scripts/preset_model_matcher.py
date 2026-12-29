"""Architecture detection and preset filtering for Forge Neo's UI Preset.

The plugin answers one question for every model file Forge can show:

    which Forge Neo UI preset does this file belong to?

Four asset kinds are classified (:data:`KIND_CHECKPOINT`,
:data:`KIND_EMBEDDING`, :data:`KIND_HYPERNETWORK`, :data:`KIND_CONTROLNET`).
The same preset table is used for all of them, so switching the UI preset
narrows the Checkpoint dropdown, the Textual Inversion / Hypernetwork /
ControlNet cards of Extra Networks and the ControlNet model dropdowns at once.

Sources, highest priority first:

  1. ``<file>.json`` written by Forge's metadata editors (``sd_arch`` field).
     This is the manual override and always wins.
  2. File content, without mapping tensors into memory where possible:
     - safetensors ``__metadata__`` (``modelspec.architecture``,
       ``ss_base_model_version``, ``modelspec.title``, ``ss_sd_model_name``);
     - embedding vector width (768 -> SD1.5, 2048 -> SDXL, 1024 -> SD2.x);
     - the ``sd_checkpoint_name`` recorded inside an embedding file.
  3. Civitai sidecars written by Civitai Helper / browser downloaders
     (``<file>.civitai.info`` / ``.civitai.json``), filtered by the resource
     type the sidecar describes, so a LoRA sidecar never reclassifies a
     checkpoint and a Hypernetwork sidecar is still usable.
  4. The folder the file lives in, for ControlNet models, whose library layout
     (``ControlNet/FLUX``, ``ControlNet/Stable Diffusion XL``, ...) is curated
     by hand.
  5. The file name.

Only the JSON header of a safetensors file is read.  Tensor data is never
mapped, so classification stays fast and memory-friendly.  Results are cached
in ``storage/arch_cache.json`` keyed by the file's mtime/size and every sidecar
mtime, so editing the manual ``sd_arch`` value, replacing a Civitai sidecar or
replacing the model invalidates the entry automatically.

This module is deliberately free of WebUI imports at import time so it can be
tested (and inspected) without starting Forge.
"""

from __future__ import annotations

import collections
import io
import json
import os
import pickle
import re
import struct
import threading
import time
import sys
import types
import zipfile

# Forge Neo's script loader (modules/script_loading.py) does not register
# the module in sys.modules before exec_module(). Python 3.13's dataclasses
# implementation requires sys.modules[cls.__module__] to exist, otherwise
# @dataclass raises AttributeError. Register a placeholder so the decorator
# can find a namespace.
if __name__ not in sys.modules:
    sys.modules[__name__] = types.ModuleType(__name__)
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence

# Bump when detection rules change; old cache entries are discarded.
CACHE_VERSION = 8
CACHE_FILENAME = "arch_cache.json"
MAX_HEADER_BYTES = 100 * 1024 * 1024
MAX_CIVITAI_BYTES = 4 * 1024 * 1024

# Asset kinds.  The value doubles as the cache namespace and the setting name
# suffix, so keep them stable.
KIND_CHECKPOINT = "checkpoint"
KIND_EMBEDDING = "embedding"
KIND_HYPERNETWORK = "hypernetwork"
KIND_CONTROLNET = "controlnet"

ASSET_KINDS = (KIND_CHECKPOINT, KIND_EMBEDDING, KIND_HYPERNETWORK, KIND_CONTROLNET)
"""Every kind this module can classify."""

FILTERABLE_KINDS = frozenset({KIND_EMBEDDING, KIND_HYPERNETWORK, KIND_CONTROLNET})
"""Kinds filtered in Extra Networks.

Checkpoints are deliberately absent: the Checkpoint dropdown already follows
the preset, while the Checkpoints card page is also used as a full library
browser.  Add ``KIND_CHECKPOINT`` here to filter that page as well.
"""

# Forge Neo removed SD2 and SD3, so these must never be offered under a preset.
UNSUPPORTED_MARKERS = (
    "stable-diffusion-v2",
    "stable-diffusion-v3",
    "stable-diffusion-2",
    "stable-diffusion-3",
    "sd_v2",
    "sd-v2",
    "sd-v3",
    "sd_v3",
    "sd2",
    "sd3",
    # Forge Neo has no SVD / AnimateDiff / IC-Light checkpoint presets.
    "stable-video-diffusion",
    "animatediff",
    "iclight",
    "wan2.1",
    "wan-2.1",
    "wan_2.1",
    "wan21",
)

# Metadata values (lower-cased substring match, first match wins).
# The order matters: qwen21 before qwen, klein before flux, ph3/h3i before h3.
PRESET_MAPPING: dict[str, tuple[str, ...]] = {
    "qwen21": ("qwen-image-2.1", "qwen_image_2.1", "qwen2.1", "qwen-2.1", "qwen21"),
    "qwen": ("qwen-image", "qwen_image", "qwen"),
    "klein": ("flux-2", "flux2", "flux.2", "klein"),
    "flux": ("flux-1", "flux1", "flux.1", "flux-dev", "flux-schnell", "chroma", "flux"),
    "krea": ("krea-2", "krea2", "krea_2"),
    "moss": ("moss-image", "moss_image", "moss"),
    "lumina": ("lumina-image", "lumina2", "lumina_2", "lumina"),
    "zit": ("z-image", "z_image", "zimage", "z-anime", "z_anime", "zanime"),
    "wan": ("wan-2.2", "wan2.2", "wan_2.2", "wan22", "wan"),
    "anima": ("anima", "wai-anima", "wai_anima", "waianima"),
    "ernie": ("ernie-image", "ernie_image", "ernie"),
    "pid": ("pid-1.5", "pid_1.5", "pid"),
    "xl": ("stable-diffusion-xl", "sdxl", "pony", "illustrious", "noobai", "animagine-xl", "animagine_xl"),
    "sd": ("stable-diffusion-v1", "stable-diffusion-v1-5", "sd_v1", "sd-v1", "sd1", "anything-v"),
    "ph3": ("p-h3-image", "p_h3_image", "ph3"),
    "h3i": ("minimax-h3-image", "minimax_h3_image"),
    "h3": ("minimax-h3", "minimax_h3", "minimax h3"),
}

KNOWN_PRESETS = frozenset(PRESET_MAPPING)

# Forge Neo keeps the preset *name* in ``shared.opts.forge_preset`` (``"SDXL"``),
# while every classifier in this module works in architecture ids (``"xl"``).
# The two are not interchangeable, so the setting has to be resolved before any
# comparison.  The running Forge's own ``ALL_PRESETS`` mapping is the authority
# (it also covers renamed user presets and presets other extensions register);
# this table is the fallback for when ``modules_forge`` cannot be imported.
PRESET_NAME_ALIASES: dict[str, str] = {
    "sd1": "sd",
    "sd15": "sd",
    "sd1.5": "sd",
    "sd": "sd",
    "sdxl": "xl",
    "xl": "xl",
    "flux1dev": "flux",
    "flux1schnell": "flux",
    "flux1": "flux",
    "fluxdev": "flux",
    "flux": "flux",
    "flux2klein": "klein",
    "klein": "klein",
    "qwenimageturbo": "qwen",
    "qwenimage": "qwen",
    "qwen": "qwen",
    "qwenimage2.1": "qwen21",
    "qwenimage21": "qwen21",
    "qwen21": "qwen21",
    "luminaimage2.0": "lumina",
    "luminaimage20": "lumina",
    "lumina": "lumina",
    "zimageturbo": "zit",
    "zimage": "zit",
    "zit": "zit",
    "wan2.2distill": "wan",
    "wan22distill": "wan",
    "wan": "wan",
    "anima": "anima",
    "pid": "pid",
    "krea2turbo": "krea",
    "krea2": "krea",
    "krea": "krea",
    "mossimage": "moss",
    "moss": "moss",
    "ph3image": "ph3",
    "ph3": "ph3",
    "minimaxh3image": "h3i",
    "h3i": "h3i",
    "minimaxh3": "h3",
    "h3": "h3",
    "ernieimage": "ernie",
    "ernie": "ernie",
}

_PRESET_NAME_CACHE: tuple[tuple[int, int], dict[str, str]] | None = None


def _alias_key(text: str) -> str:
    """Loose comparison key: lowercase, letters and digits only."""
    return re.sub(r"[^a-z0-9]+", "", str(text).lower())


def forge_preset_names() -> dict[str, str]:
    """``{preset name: architecture id}`` as the running Forge defines it."""
    global _PRESET_NAME_CACHE
    try:
        from modules_forge import main_entry  # type: ignore
    except Exception:
        return {}
    presets = getattr(main_entry, "ALL_PRESETS", None)
    if not isinstance(presets, Mapping) or not presets:
        return {}
    cache_key = (id(presets), len(presets))
    cached = _PRESET_NAME_CACHE
    if cached is not None and cached[0] == cache_key:
        return cached[1]
    mapping: dict[str, str] = {}
    for name, preset in list(presets.items()):
        if isinstance(preset, Mapping):
            arch = preset.get("arch")
        else:
            arch = getattr(preset, "arch", None)
        if arch:
            mapping[str(name)] = str(arch)
    _PRESET_NAME_CACHE = (cache_key, mapping)
    return mapping


def resolve_preset_arch(preset: str | None) -> str | None:
    """Architecture id for a preset id (``"xl"``) or a Forge preset name (``"SDXL"``)."""
    if preset is None:
        return None
    text = str(preset).strip()
    if not text:
        return None
    # An architecture id is unambiguous; prefer it over any name lookup.
    if text in KNOWN_PRESETS:
        return text

    names = forge_preset_names()
    arch = names.get(text)
    if arch:
        return arch

    key = _alias_key(text)
    for name, arch in names.items():
        if _alias_key(name) == key:
            return arch
    return PRESET_NAME_ALIASES.get(key)

# File-name fallback.  Basename only: folder names are handled separately by
# :func:`detect_from_folder`, and only for kinds whose folder layout is
# meaningful (ControlNet), so a folder called "Stable Diffusion" cannot
# classify a whole checkpoint library.
_FILENAME_RULES_RAW: tuple[tuple[str, str], ...] = (
    ("ph3", r"(?:p[-_ ]?h3[-_ ]?image|ph3)"),
    ("h3i", r"(?:minimax[-_ ]?h3[-_ ]?image|(?<![a-z0-9])h3i(?![a-z0-9]))"),
    ("h3", r"(?:minimax[-_ ]?h3|(?<![a-z0-9])h3(?![a-z0-9]))"),
    ("qwen21", r"(?:qwen[-_ ]?image[-_ ]?2[._-]?1|qwen[-_ ]?2[._-]?1|qwen21)"),
    ("qwen", r"qwen"),
    ("klein", r"klein|flux[-_ ]?2(?:[^0-9]|$)"),
    ("flux", r"flux|chroma"),
    ("krea", r"krea[-_ ]?2|krea2"),
    ("moss", r"moss"),
    ("lumina", r"lumina"),
    ("zit", r"z[-_ ]?image|zimage|z[-_ ]?anime"),
    ("wan", r"wan[-_ ]?2[._-]?2|wan2[._-]?2|(?<![a-z0-9])wan(?![a-z0-9])"),
    ("anima", r"(?<![a-z0-9])anima(?![a-z0-9])|wai[-_ ]?anima"),
    ("ernie", r"ernie"),
    ("pid", r"(?<![a-z])pid(?![a-z])"),
    # Explicit SD1.5 must win over the weak "pony" / "xl" hints below.
    ("sd", r"sd[-_ ]?v?1[-_ ]?5"),
    (
        "xl",
        r"sdxl|sd[_-]?xl|(?<![a-z0-9])xl|[a-z]xl(?=$|[^a-z]|lcm|animated)"
        r"|illustrious|pony|noobai|awpainting_cgillu|anything[-_ ]?xl|wai[-_ ]?illustrious|wai.*noob",
    ),
    ("sd", r"sd[-_ ]?v?1[-_ ]?5|sd[-_ ]?v1(?:[^0-9]|$)|sd1|v1[-_ ]?5|anything|awpainting_v"),
)

_FILENAME_RULES = tuple((preset, re.compile(pattern, re.IGNORECASE)) for preset, pattern in _FILENAME_RULES_RAW)
_UNSUPPORTED_FILENAME_RE = re.compile(
    r"(?:^|[^a-z0-9])(?:"
    r"sd[-_ ]?[23](?:[^0-9]|$)|stable[-_ ]?diffusion[-_ ]?[23](?:[^0-9]|$)|"
    # Audio / video / auxiliary architectures that Forge Neo cannot load as
    # a Checkpoint, even when their names contain "sd15".
    r"acestep|ace[-_ ]?step|minimax[-_ ]?music|"
    r"stable[-_ ]?video[-_ ]?diffusion|(?<![a-z0-9])svd(?![a-z0-9])|"
    r"iclight|(?:^|[^a-z0-9])mm[-_ ]?sd|(?:^|[^a-z0-9])v3[-_ ]?sd15|"
    r"wan[-_ ]?2[-_ .]?1(?:[^0-9]|$)|wan[-_ ]?21(?![0-9])|wan[-_ ]?21[-_ ]?14b"
    r")",
    re.IGNORECASE,
)

# Civitai's ``baseModel`` values, normalized (case-folded, whitespace-collapsed,
# ``-``/``_`` replaced by spaces).  Kept explicit rather than reusing
# PRESET_MAPPING because Civitai says "SD 1.5", not "stable-diffusion-v1".
_CIVITAI_BASE_MODELS: dict[str, str] = {
    "sd1.5": "sd",
    "sd 1.5": "sd",
    "sd 1.4": "sd",
    "sd 1.5 lcm": "sd",
    "sd 1.5 hyper": "sd",
    "sd 1.5 ays": "sd",
    "sd 1.5 amd": "sd",
    "sdxl": "xl",
    "sdxl1.0": "xl",
    "sdxl 0.9": "xl",
    "sdxl 1.0": "xl",
    "sdxl 1.0 lcm": "xl",
    "sdxl hyper": "xl",
    "sdxl lightning": "xl",
    "sdxl turbo": "xl",
    "sdxl distilled": "xl",
    "illustrious": "xl",
    "illustrious xl": "xl",
    "pony": "xl",
    "pony xl": "xl",
    "noobai": "xl",
    "noobai xl": "xl",
    "animagine xl": "xl",
    "flux1 d": "flux",
    "flux1 s": "flux",
    "flux1 dev": "flux",
    "flux1 schnell": "flux",
    "flux.1 d": "flux",
    "flux.1 s": "flux",
    "flux.1 dev": "flux",
    "flux.1 schnell": "flux",
    "flux.1 krea": "flux",
    "flux.2 klein": "klein",
    "qwen image": "qwen",
    "qwen image edit": "qwen",
    "qwen2.1": "qwen21",
    "qwen 2.1": "qwen21",
    "qwen image 2.1": "qwen21",
    "lumina": "lumina",
    "lumina 2": "lumina",
    "lumina image 2.0": "lumina",
    "zimage": "zit",
    "zimageturbo": "zit",
    "zimagebase": "zit",
    "zimage turbo": "zit",
    "zimage base": "zit",
    "z image": "zit",
    "z image turbo": "zit",
    "wan 2.2": "wan",
    "wan2.2": "wan",
    "wan video 2.2": "wan",
    "wan video 2.2 t2v": "wan",
    "wan video 2.2 i2v": "wan",
    "anima": "anima",
    "ernie": "ernie",
    "ernie image": "ernie",
    "pid": "pid",
    "pid 1.5": "pid",
    "krea2": "krea",
    "krea 2": "krea",
    "moss": "moss",
    "moss image": "moss",
    "minimax h3": "h3",
    "minimax h3 image": "h3i",
    "p h3 image": "ph3",
    "ph3": "ph3",
}

# Civitai values that exist but Forge Neo cannot load.  Checked before the
# positive table so "SD 2.1" never falls through to "sd".
_CIVITAI_UNSUPPORTED_PREFIXES = (
    "sd 2",
    "sd 3",
    "stable diffusion 2",
    "stable diffusion 3",
    "wan 2.1",
    "wan video 2.1",
    "flux.2 d",
    "flux.2 dev",
)

# Civitai resource types accepted per kind.  A sidecar describing a different
# resource is ignored (a LoRA's sidecar sitting next to a checkpoint because of
# a sloppy download must not reclassify the checkpoint).
_CIVITAI_TYPES_BY_KIND: dict[str, frozenset[str]] = {
    KIND_CHECKPOINT: frozenset({"checkpoint", "checkpoints"}),
    KIND_EMBEDDING: frozenset({"textualinversion", "textual inversion", "embedding", "ti", "textualinversions"}),
    KIND_HYPERNETWORK: frozenset({"hypernetwork", "hypernetworks", "hypernet"}),
    KIND_CONTROLNET: frozenset({"controlnet", "control net", "controlnetmodel", "controlnets"}),
}

# Folder-name hints, used for ControlNet (and other libraries laid out per
# architecture).  Keys are normalized: case-folded, ``-``/``_``/``.`` collapsed
# to single spaces.  Longer keys are matched first by the caller.
_FOLDER_HINT_RAW: tuple[tuple[str, str], ...] = (
    ("qwen image 2.1", "qwen21"),
    ("qwen image edit", "qwen"),
    ("qwen image", "qwen"),
    ("qwen2.1", "qwen21"),
    ("stable diffusion xl", "xl"),
    ("stable diffusion 1.5", "sd"),
    ("stable diffusion v1", "sd"),
    ("noob ai", "xl"),
    ("flux 2", "klein"),
    ("z image", "zit"),
    ("wan 2.2", "wan"),
    ("sd1.5", "sd"),
    ("sd 1.5", "sd"),
    ("sd15", "sd"),
    ("noobai", "xl"),
    ("illustrious", "xl"),
    ("sdxl", "xl"),
    ("flux", "flux"),
    ("klein", "klein"),
    ("qwen", "qwen"),
    ("anima", "anima"),
    ("zimage", "zit"),
    ("lumina", "lumina"),
    ("ernie", "ernie"),
    ("krea", "krea"),
    ("moss", "moss"),
    ("pony", "xl"),
)

# Folders that only ever hold models Forge Neo cannot run.
_FOLDER_UNSUPPORTED_RAW: tuple[str, ...] = (
    "stable diffusion 3",
    "stable diffusion 2",
    "wan 2.1",
    "sd3",
    "sd 3",
    "sd2",
    "sd 2",
    "sd3.5",
    "sd 3.5",
)

# Normalized (longest first) lookup tables.
_FOLDER_HINTS: tuple[tuple[str, str], ...] = tuple(
    sorted(
        ((re.sub(r"[\s._-]+", " ", key).strip(), preset) for key, preset in _FOLDER_HINT_RAW),
        key=lambda item: len(item[0]),
        reverse=True,
    )
)
_FOLDER_UNSUPPORTED: tuple[str, ...] = tuple(
    sorted(
        {re.sub(r"[\s._-]+", " ", key).strip() for key in _FOLDER_UNSUPPORTED_RAW},
        key=len,
        reverse=True,
    )
)

# Embedding vector widths.  768 is CLIP ViT-L/14 (SD1.x), 2048 is
# clip_g(1280) + clip_l(768) (SDXL), 1024 is CLIP ViT-H (SD2.x, which Forge Neo
# dropped).  Anything else says nothing conclusive and falls through to the
# other detectors.
_EMBEDDING_DIM_PRESETS: dict[int, str] = {768: "sd", 1280: "xl", 2048: "xl"}
_EMBEDDING_DIM_UNSUPPORTED: dict[int, str] = {
    1024: "SD2.x (CLIP ViT-H)",
    4096: "SD3.x (T5-XXL)",
}

# Folder names that identify the kind directory itself rather than a family.
_KIND_FOLDER_NAMES: dict[str, frozenset[str]] = {
    KIND_CHECKPOINT: frozenset({"stable-diffusion", "stable diffusion", "checkpoints"}),
    KIND_EMBEDDING: frozenset({"embeddings", "textual inversion", "textual_inversion", "textualinversion"}),
    KIND_HYPERNETWORK: frozenset({"hypernetworks", "hypernetwork"}),
    KIND_CONTROLNET: frozenset({"controlnet", "controlnets", "controlnet-models"}),
}

# Settings names, also used by ui_binding and the README.
SETTING_ENABLED = "preset_model_matcher_enabled"
SETTING_SHOW_UNKNOWN = "preset_model_matcher_show_unknown"
SETTING_FILTER_EXTRA = "preset_model_matcher_filter_extra_networks"
SETTING_FILTER_CONTROLNET = "preset_model_matcher_filter_controlnet"
SETTING_LANGUAGE = "preset_model_matcher_language"

_DEFAULT_SETTINGS = {
    SETTING_ENABLED: True,
    SETTING_SHOW_UNKNOWN: False,
    SETTING_FILTER_EXTRA: True,
    SETTING_FILTER_CONTROLNET: True,
    SETTING_LANGUAGE: "auto",
}

# ---------------------------------------------------------------------------
# Interface language (auto / zh-CN / en-US)
#
# ``auto`` resolves to the language the WebUI was started with: the WebUI's own
# language option when available, then the OS locale.  The result is cached for
# the process so a mid-session locale change does not flip notices unexpectedly.
# Every notice is looked up through ``t()`` on each call, so selecting zh-CN or
# en-US in Settings takes effect immediately without a restart.
# ---------------------------------------------------------------------------
LANGUAGE_CHOICES = ("auto", "zh-CN", "en-US")

_MESSAGES: dict[str, dict[str, str]] = {
    "cost_hint": {
        "zh-CN": "（上次约 {seconds:.1f} 秒）",
        "en-US": " (last time ~{seconds:.1f}s)",
    },
    "refreshing_checkpoints": {
        "zh-CN": "正在按界面预设 {preset} 筛选模型列表，请稍候…{hint}",
        "en-US": "Filtering model list for UI preset {preset}, please wait…{hint}",
    },
    "checkpoints_ready": {
        "zh-CN": "模型列表已就绪（{elapsed:.1f} 秒，{count} 个）",
        "en-US": "Model list ready ({elapsed:.1f}s, {count} models)",
    },
    "applying_preset": {
        "zh-CN": "正在应用界面预设 {preset}，模型列表与模型加载需要时间，请稍候…",
        "en-US": "Applying UI preset {preset}; loading the model list and model may take a moment, please wait…",
    },
    "preset_applied": {
        "zh-CN": "预设 {preset} 已应用（{elapsed:.1f} 秒）",
        "en-US": "Preset {preset} applied ({elapsed:.1f}s)",
    },
    "buffering_page": {
        "zh-CN": "正在按界面预设 {preset} 缓冲「{page}」，请稍候…{hint}",
        "en-US": 'Loading "{page}" for UI preset {preset}, please wait…{hint}',
    },
    "page_failed": {
        "zh-CN": "「{page}」筛选失败，已保留原列表",
        "en-US": 'Failed to filter "{page}"; keeping the original list',
    },
    "page_ready": {
        "zh-CN": "「{page}」已就绪（{elapsed:.1f} 秒，{count} 项）",
        "en-US": '"{page}" ready ({elapsed:.1f}s, {count} items)',
    },
    "loading_model": {
        "zh-CN": "正在加载模型 {name}，请稍候…{hint}",
        "en-US": "Loading model {name}, please wait…{hint}",
    },
    "model_ready": {
        "zh-CN": "模型已就绪：{name}（{elapsed:.1f} 秒）",
        "en-US": "Model ready: {name} ({elapsed:.1f}s)",
    },
    "current_selection": {
        "zh-CN": "(当前选择)",
        "en-US": "(current selection)",
    },
}

_STARTUP_LANGUAGE: str | None = None


def _detect_startup_language() -> str:
    """Best-effort WebUI startup language, without any external dependency."""
    shared = _shared_module()
    opts = getattr(shared, "opts", None) if shared else None
    raw = str(getattr(opts, "language", "") or "").strip().lower()
    if raw:
        if "zh" in raw or "中文" in raw or "chinese" in raw:
            return "zh-CN"
        if "en" in raw or "english" in raw:
            return "en-US"

    env = " ".join(
        str(os.environ.get(key) or "")
        for key in ("LANG", "LC_ALL", "LC_MESSAGES", "LANGUAGE")
    ).lower()
    if "zh" in env or "chinese" in env:
        return "zh-CN"

    if os.name == "nt":
        try:
            import ctypes

            lid = ctypes.windll.kernel32.GetUserDefaultUILanguage()
            if (lid & 0x3FF) in (0x804, 0x404):  # zh-CN / zh-TW
                return "zh-CN"
        except Exception:
            pass

    try:
        import locale

        if "zh" in str(locale.getlocale()[0] or "").lower():
            return "zh-CN"
    except Exception:
        pass
    return "en-US"


def startup_language() -> str:
    """Language detected at startup (cached for the lifetime of the process)."""
    global _STARTUP_LANGUAGE
    if _STARTUP_LANGUAGE is None:
        _STARTUP_LANGUAGE = _detect_startup_language()
    return _STARTUP_LANGUAGE


def current_language() -> str:
    """Resolved interface language: ``zh-CN`` or ``en-US``."""
    value = str(_setting(SETTING_LANGUAGE, "auto") or "auto").strip()
    if value in ("zh-CN", "en-US"):
        return value
    return startup_language()


def t(key: str, **kwargs: Any) -> str:
    """Return a localized notice; falls back to English for unknown keys."""
    entry = _MESSAGES.get(key) or {}
    text = entry.get(current_language()) or entry.get("en-US") or key
    return text.format(**kwargs) if kwargs else text


@dataclass(frozen=True)
class ArchRecord:
    """One model file's classification.

    ``arch`` is a Forge preset name (``sd``, ``xl``, ...), or None when the
    file could not be classified.  ``source`` is one of ``manual``,
    ``metadata``, ``embedding-dim``, ``embedding-ckpt``, ``folder``,
    ``filename``, ``civitai``, ``unsupported``, ``unknown`` or ``missing``.
    """

    arch: str | None
    source: str
    evidence: str = ""

    @property
    def is_known(self) -> bool:
        return self.arch is not None


def extension_root() -> Path:
    """Return .../extensions/sd-webui-preset-model-matcher."""
    return Path(__file__).resolve().parents[1]


def default_cache_path() -> Path:
    return extension_root() / "storage" / CACHE_FILENAME


def _sidecar_path(path: Path) -> Path:
    return path.with_suffix(".json")


def _civitai_sidecar_paths(path: Path) -> list[Path]:
    """Return existing Civitai metadata files for ``path``.

    Supports both layouts used in the wild::

        model.civitai.info
        model.safetensors.civitai.info

    and the ``.civitai.json`` variants.  The case-insensitive fallback keeps
    this working on Linux/NAS mounts where the downloader's casing may differ.
    """
    candidates = [
        path.with_suffix(".civitai.info"),
        path.with_name(path.name + ".civitai.info"),
        path.with_suffix(".civitai.json"),
        path.with_name(path.name + ".civitai.json"),
    ]
    found: list[Path] = []
    seen: set[str] = set()
    for candidate in candidates:
        key = os.path.normcase(os.path.abspath(str(candidate)))
        if key in seen:
            continue
        seen.add(key)
        if candidate.is_file():
            found.append(candidate)

    if found:
        return found
    if os.name == "nt":
        # Windows filesystems are case-insensitive, so the exact candidates
        # above already cover differently-cased sidecar names.
        return found

    wanted = {candidate.name.casefold() for candidate in candidates}
    try:
        for child in path.parent.iterdir():
            if child.is_file() and child.name.casefold() in wanted:
                found.append(child)
    except OSError:
        pass
    return found


def _sidecar_mtime(path: Path) -> int:
    try:
        return path.stat().st_mtime_ns
    except OSError:
        return 0


def _fingerprint(path: Path) -> list[int]:
    """Model identity for the cache: model plus every metadata sidecar mtime."""
    stat = path.stat()
    civitai_mtimes = [_sidecar_mtime(sidecar) for sidecar in _civitai_sidecar_paths(path)]
    return [
        stat.st_mtime_ns,
        stat.st_size,
        _sidecar_mtime(_sidecar_path(path)),
        *civitai_mtimes,
    ]


def _norm(path: str | os.PathLike[str]) -> str:
    return os.path.normcase(os.path.abspath(str(path)))


def _cache_key(path: Path) -> str:
    return _norm(path)


def read_safetensors_header(path: str | os.PathLike[str]) -> dict[str, Any]:
    """Parse the JSON header of a safetensors file without mapping tensors.

    Only the 8-byte length prefix and the JSON header are read, so this costs a
    few hundred kilobytes for a multi-gigabyte checkpoint.

    Raises ``ValueError``/``OSError``/``json.JSONDecodeError`` on a malformed
    file; callers treat that as "this file says nothing".
    """
    file_path = Path(path)
    with file_path.open("rb") as handle:
        raw = handle.read(8)
        if len(raw) != 8:
            raise ValueError("file shorter than 8 bytes")
        (length,) = struct.unpack("<Q", raw)
        if length <= 0:
            return {}
        if length > MAX_HEADER_BYTES:
            raise ValueError(f"header length {length} exceeds {MAX_HEADER_BYTES}")
        payload = handle.read(length)
        if len(payload) != length:
            raise ValueError("truncated safetensors header")
    header = json.loads(payload)
    return header if isinstance(header, dict) else {}


def read_safetensors_info(
    path: str | os.PathLike[str],
) -> tuple[dict[str, Any], dict[str, tuple[int, ...]]]:
    """Return ``(__metadata__, {tensor name: shape})`` from one header read."""
    header = read_safetensors_header(path)
    metadata = header.get("__metadata__")
    shapes: dict[str, tuple[int, ...]] = {}
    for key, value in header.items():
        if key == "__metadata__" or not isinstance(value, dict):
            continue
        shape = value.get("shape")
        if isinstance(shape, list) and all(isinstance(dim, int) for dim in shape):
            shapes[key] = tuple(shape)
    return (metadata if isinstance(metadata, dict) else {}), shapes


def read_safetensors_metadata(path: str | os.PathLike[str]) -> dict[str, Any]:
    """Read only the ``__metadata__`` object from a safetensors header."""
    metadata, _shapes = read_safetensors_info(path)
    return metadata


def read_safetensors_shapes(path: str | os.PathLike[str]) -> dict[str, tuple[int, ...]]:
    """Read ``{tensor name: shape}`` without loading any tensor data."""
    _metadata, shapes = read_safetensors_info(path)
    return shapes



def _manual_arch(path: Path) -> ArchRecord | None:
    """Read Forge's per-model ``<name>.json`` user metadata (``sd_arch``)."""
    sidecar = _sidecar_path(path)
    if not sidecar.is_file():
        return None
    try:
        with sidecar.open("r", encoding="utf-8") as handle:
            data = json.load(handle)
    except (OSError, UnicodeError, json.JSONDecodeError):
        return None
    if not isinstance(data, dict):
        return None
    raw = data.get("sd_arch")
    if raw is None:
        return None
    value = str(raw).strip()
    aliases = {"sd1": "sd", "sdxl": "xl", "sdxl1.0": "xl", "sd 1.5": "sd", "sd 1.x": "sd"}
    value = aliases.get(value.casefold(), value)
    if not value or value.casefold() in {"unknown", "none", "auto"}:
        return None
    if value in PRESET_MAPPING:
        return ArchRecord(value, "manual", f"{sidecar.name}:sd_arch={raw}")
    return None


# ---------------------------------------------------------------------------
# Model directories -> asset kind
# ---------------------------------------------------------------------------

_DIR_INDEX: dict[str, str] | None = None
_DIR_INDEX_LOCK = threading.Lock()


def _shared_module():
    try:
        from modules import shared  # type: ignore

        return shared
    except Exception:
        return None


def _installed_models_root() -> str:
    """Best-effort ``models/`` root of the Forge install this extension lives in.

    Used as a fallback when ``modules.shared`` is unavailable (unit tests, an
    early ``on_after_component`` callback) so that directory resolution never
    silently degrades into "unknown kind -> keep everything".
    """
    try:
        root = extension_root().parents[1]
    except Exception:
        return ""
    try:
        return str(root / "models") if (root / "models").is_dir() else ""
    except Exception:
        return ""


def _model_dir_candidates() -> list[tuple[str, str]]:
    """Collect ``(kind, directory)`` pairs from Forge's configuration."""
    shared = _shared_module()
    cmd = getattr(shared, "cmd_opts", None) if shared else None
    opts = getattr(shared, "opts", None) if shared else None
    models_path = getattr(shared, "models_path", "") if shared else ""
    if not models_path:
        models_path = _installed_models_root()

    def option(name: str) -> list[str]:
        value = getattr(cmd, name, None) if cmd is not None else None
        if isinstance(value, (list, tuple)):
            return [str(item) for item in value if item]
        return [str(value)] if value else []

    def setting(name: str) -> list[str]:
        value = getattr(opts, name, None) if opts is not None else None
        if isinstance(value, (list, tuple)):
            return [str(item) for item in value if item]
        return [str(value)] if value else []

    def join(*parts: str) -> str:
        return os.path.join(models_path, *parts) if models_path else ""

    pairs: list[tuple[str, str]] = []
    pairs += [(KIND_EMBEDDING, path) for path in (*option("embeddings_dir"), join("embeddings"))]
    pairs += [(KIND_HYPERNETWORK, path) for path in (*option("hypernetwork_dir"), join("hypernetworks"))]
    pairs += [(KIND_CHECKPOINT, path) for path in (*option("ckpt_dir"), join("Stable-diffusion"))]
    pairs += [
        (KIND_CONTROLNET, path)
        for path in (
            *option("controlnet_dir"),
            *option("controlnet_dirs"),
            *setting("control_net_models_path"),
            join("ControlNet"),
        )
    ]
    return [(kind, path) for kind, path in pairs if path]


def model_directory_index(refresh: bool = False) -> dict[str, str]:
    """Return ``{normalized directory: kind}`` for the current Forge install."""
    global _DIR_INDEX
    with _DIR_INDEX_LOCK:
        if _DIR_INDEX is not None and not refresh:
            return _DIR_INDEX
        index: dict[str, str] = {}
        for kind, directory in _model_dir_candidates():
            try:
                index.setdefault(_norm(directory), kind)
            except Exception:
                continue
        _DIR_INDEX = index
        return index


def kind_for_path(path: str | os.PathLike[str] | None) -> str | None:
    """Return the asset kind a file belongs to, by its directory."""
    if not path:
        return None
    try:
        normalized = _norm(path)
    except Exception:
        return None
    best: tuple[int, str] | None = None
    for prefix, kind in model_directory_index().items():
        if normalized == prefix or normalized.startswith(prefix + os.sep):
            if best is None or len(prefix) > best[0]:
                best = (len(prefix), kind)
    if best is not None:
        return best[1]

    # Second chance: extra model directories declared in ``extra_model_paths.yaml``
    # (or any custom path) are not part of Forge's own settings, so match the
    # well-known folder names anywhere in the path instead.
    for segment in reversed(normalized.split(os.sep)):
        kind = _SEGMENT_KINDS.get(segment)
        if kind is not None:
            return kind
    return None


_SEGMENT_KINDS: dict[str, str] = {
    "stable-diffusion": KIND_CHECKPOINT,
    "stable diffusion": KIND_CHECKPOINT,
    "checkpoints": KIND_CHECKPOINT,
    "embeddings": KIND_EMBEDDING,
    "hypernetworks": KIND_HYPERNETWORK,
    "controlnet": KIND_CONTROLNET,
}

_IGNORED_SEGMENTS: dict[str, frozenset[str]] = {
    # ControlNet ships its preprocessor / annotator weights inside its own model
    # directory; they are not ControlNet models and Forge never lists them.
    KIND_CONTROLNET: frozenset(
        {"preprocessor", "preprocessors", "annotator", "annotators", "downloads", "clip_vision"}
    ),
}


def is_ignored_path(path: str | os.PathLike[str] | None, kind: str | None) -> bool:
    """Return True for files that live in a model tree but are not assets."""
    if not path or not kind:
        return False
    ignored = _IGNORED_SEGMENTS.get(kind)
    if not ignored:
        return False
    try:
        parents = Path(path).parents
    except Exception:
        return False
    for parent in parents:
        if _normalize_folder(parent.name) in ignored or parent.name.casefold() in ignored:
            return True
    return False



# ---------------------------------------------------------------------------
# Detectors
# ---------------------------------------------------------------------------


def _match_text(value: str, source: str) -> ArchRecord | None:
    normalized = value.strip().casefold()
    if not normalized:
        return None
    for marker in UNSUPPORTED_MARKERS:
        if marker in normalized:
            return ArchRecord(None, "unsupported", f"{source}={value}")
    for preset, markers in PRESET_MAPPING.items():
        for marker in markers:
            if marker in normalized:
                return ArchRecord(preset, source, f"{source}={value}")
    return None


def detect_from_metadata(metadata: Mapping[str, Any] | None) -> ArchRecord | None:
    """Map safetensors metadata to a preset, or None when it says nothing."""
    if not metadata:
        return None
    for key in ("modelspec.architecture", "ss_base_model_version", "modelspec.model_type"):
        value = metadata.get(key)
        if value:
            record = _match_text(str(value), f"metadata:{key}")
            if record is not None:
                return record
    for key in ("modelspec.title", "ss_sd_model_name"):
        value = metadata.get(key)
        if value:
            record = _match_text(str(value), f"metadata:{key}")
            if record is not None:
                return record
    return None


def detect_from_embedding_shape(dim: Any) -> ArchRecord | None:
    """Map a textual-inversion vector width to a preset."""
    try:
        width = int(dim)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None
    if width <= 0:
        return None
    preset = _EMBEDDING_DIM_PRESETS.get(width)
    if preset is not None:
        return ArchRecord(preset, "embedding-dim", f"vector-width={width}")
    unsupported = _EMBEDDING_DIM_UNSUPPORTED.get(width)
    if unsupported is not None:
        return ArchRecord(None, "unsupported", f"vector-width={width} ({unsupported})")
    return None


def detect_from_checkpoint_name(name: Any) -> ArchRecord | None:
    """Use the ``sd_checkpoint_name`` embedded in an embedding file."""
    if not name:
        return None
    text = str(name)
    if not text.strip():
        return None
    return _match_text(text, "embedding:sd_checkpoint_name")


# ---------------------------------------------------------------------------
# Tensor signatures
#
# Old checkpoints often carry neither safetensors metadata nor a Civitai
# sidecar, so the header's tensor names and shapes are the last cheap signal.
# Only the JSON header is read: no tensor is mapped and torch is not imported.
# ---------------------------------------------------------------------------

_ATTN2_KEY_SUFFIX = "attn2.to_k.weight"
"""Cross-attention key projection.  Its *input* width (``shape[-1]``) is the
text-encoder width, which is what separates SD1.x from SD2.x and SDXL; the
output width is the UNet channel count and stays 320/640 in every SD family."""

_CROSS_ATTN_PRESETS: dict[int, str | None] = {
    768: "sd",  # CLIP ViT-L/14
    1024: None,  # CLIP ViT-H/14 -> SD2.x, which Forge Neo does not have
    2048: "xl",  # SDXL: 768 (CLIP-L) + 1280 (OpenCLIP bigG)
}


def detect_from_signature(
    shapes: Mapping[str, Sequence[int]] | None,
) -> ArchRecord | None:
    """Classify a checkpoint by its tensor names and shapes.

    Ordered from the most specific layout to the least: MMDiT (SD3) and the
    FLUX double/single stream blocks are unmistakable, SDXL adds a second text
    encoder, and SD1.x/SD2.x differ only in their cross-attention width.
    """
    if not shapes:
        return None

    keys = list(shapes)
    lowered = [key.lower() for key in keys]

    # Video / audio diffusion transformers carry cross-attention layers whose
    # text width (2048) is identical to SDXL's, so they must be named before
    # any image heuristic: LTX-2 (``audio_scale_shift_table``), LTX-Video and
    # ACE-Step (``scale_shift_table`` without an image-DiT ``t_embedder``).
    if any("audio_scale_shift_table" in key or "scale_shift_table_a2v_ca" in key for key in lowered):
        return ArchRecord(None, "unsupported", "tensors=audio_scale_shift_table (LTX-2 audio/video DiT)")

    if any("patchify_proj" in key for key in lowered) and any("adaln_single" in key for key in lowered):
        return ArchRecord(None, "unsupported", "tensors=patchify_proj/adaln_single (LTX-Video)")

    if any("scale_shift_table" in key for key in lowered) and not any(
        "t_embedder" in key or key.startswith(("double_blocks.", "single_blocks.")) for key in lowered
    ):
        return ArchRecord(None, "unsupported", "tensors=scale_shift_table (video/audio DiT)")

    if any(key.startswith("joint_blocks.") for key in keys):
        return ArchRecord(None, "unsupported", "tensors=joint_blocks (SD3.x MMDiT)")

    if any(key.startswith(("double_blocks.", "single_blocks.")) for key in keys):
        return ArchRecord("flux", "signature", "tensors=double_blocks/single_blocks (FLUX)")

    if any(key.startswith("conditioner.embedders.1") for key in keys) or any(
        key.startswith("label_emb.") for key in keys
    ):
        return ArchRecord("xl", "signature", "tensors=conditioner.embedders.1 (SDXL)")

    for key in keys:
        if not key.endswith(_ATTN2_KEY_SUFFIX):
            continue
        shape = shapes.get(key) or ()
        if len(shape) < 2:
            continue
        width = int(shape[-1])
        preset = _CROSS_ATTN_PRESETS.get(width, "missing")
        if preset == "missing":
            continue
        if preset is None:
            return ArchRecord(None, "unsupported", f"cross-attn-width={width} (SD2.x)")
        return ArchRecord(preset, "signature", f"cross-attn-width={width}")

    return None


def detect_from_embedding_shapes(
    shapes: Mapping[str, Sequence[int]] | None,
) -> ArchRecord | None:
    """Classify a Textual Inversion by its stored tensor names.

    SDXL embeddings are often saved as two named encoders (``clip_l`` 768 +
    ``clip_g`` 1280) instead of one concatenated 2048 vector, so the name is a
    stronger signal than the width.
    """
    if not shapes:
        return None
    names = {str(key).casefold() for key in shapes}
    if any(name == "clip_g" or name.startswith("clip_g") for name in names):
        return ArchRecord("xl", "embedding-dim", "tensors=clip_g+clip_l (SDXL encoders)")
    if any(name == "clip_l" or name.startswith("clip_l") for name in names):
        return ArchRecord("sd", "embedding-dim", "tensors=clip_l (SD1.x)")
    widths = [shape[-1] for shape in shapes.values() if shape and shape[-1] > 0]
    return detect_from_embedding_shape(max(widths)) if widths else None


# ---------------------------------------------------------------------------
# Textual inversion vector width (embeddings)
# ---------------------------------------------------------------------------

_VECTOR_WIDTH_SUFFIXES = (".pt", ".pth", ".ckpt", ".bin")

_ALLOWED_PICKLE_BUILTINS = {
    "dict": dict,
    "list": list,
    "set": set,
    "frozenset": frozenset,
    "tuple": tuple,
    "int": int,
    "float": float,
    "str": str,
    "bytes": bytes,
    "bytearray": bytearray,
    "complex": complex,
    "slice": slice,
    "object": object,
}

_ALLOWED_PICKLE_MODULES = frozenset(
    {
        "collections",
        "torch",
        "torch._utils",
        "torch.storage",
        "torch.nn",
        "torch.nn.parameter",
        "numpy",
        "numpy.core.multiarray",
        "numpy._core.multiarray",
    }
)


def _torch_pickle_vector_width(file_path: Path) -> int | None:
    """Recover tensor widths from a ``torch.save`` file without importing torch.

    ``data.pkl`` is unpickled with a whitelist-only unpickler: every global is
    replaced by a stub, so no class is ever imported or called, and the only
    thing that survives is the ``size`` argument of ``_rebuild_tensor_v2``.
    Both the zip container (torch >= 1.6) and the legacy stream are supported.
    """
    sizes: list[tuple[int, ...]] = []

    class _Stub:
        __slots__ = ("__weakref__",)

        def __init__(self, *args, **kwargs) -> None:
            pass

        def __call__(self, *args, **kwargs) -> "_Stub":
            return _Stub()

        def __setstate__(self, state) -> None:
            pass

        def __reduce__(self):
            return (_Stub, ())

    opaque = _Stub()

    def record_tensor(storage=None, storage_offset=0, size=None, *args, **kwargs) -> _Stub:
        if isinstance(size, (tuple, list)) and size:
            try:
                sizes.append(tuple(int(dim) for dim in size))
            except (TypeError, ValueError):
                pass
        return opaque

    def pass_through(data=None, *args, **kwargs):
        return opaque if data is None else data

    allowed = {
        ("collections", "OrderedDict"): collections.OrderedDict,
        ("collections", "defaultdict"): collections.defaultdict,
        ("torch._utils", "_rebuild_tensor_v2"): record_tensor,
        ("torch._utils", "_rebuild_tensor"): record_tensor,
        ("torch._utils", "_rebuild_parameter"): pass_through,
        ("torch._utils", "_rebuild_parameter_with_state"): pass_through,
        ("torch", "Size"): tuple,
    }

    class _Unpickler(pickle.Unpickler):
        def find_class(self, module: str, name: str):  # noqa: D401 - pickle hook
            if (module, name) in allowed:
                return allowed[(module, name)]
            if module == "builtins" and name in _ALLOWED_PICKLE_BUILTINS:
                return _ALLOWED_PICKLE_BUILTINS[name]
            if module in _ALLOWED_PICKLE_MODULES:
                return _Stub
            raise pickle.UnpicklingError(f"blocked global {module}.{name}")

        def persistent_load(self, pid):  # noqa: D401 - pickle hook
            return opaque

    def load(payload: bytes) -> None:
        try:
            _Unpickler(io.BytesIO(payload)).load()
        except Exception:
            pass

    try:
        with zipfile.ZipFile(file_path) as archive:
            for name in archive.namelist():
                if name.endswith("data.pkl"):
                    load(archive.read(name))
                    break
    except (zipfile.BadZipFile, OSError, KeyError, RuntimeError):
        try:
            with file_path.open("rb") as handle:
                load(handle.read(16 * 1024 * 1024))
        except OSError:
            return None

    widths = [size[-1] for size in sizes if size and size[-1] > 0]
    return max(widths) if widths else None


_PICKLE_TEXT_LIMIT = 16 * 1024 * 1024
"""Bytes read from a torch pickle before giving up on keyword hints."""

_PICKLE_TEXT_RULES: tuple[tuple[str, str | None, str], ...] = (
    ("conditioner.embedders.1", "xl", "pickle-keys=conditioner.embedders.1 (SDXL)"),
    ("cond_stage_model.model.transformer", None, "pickle-keys=OpenCLIP ViT-H (SD2.x)"),
    ("cond_stage_model.transformer.text_model", "sd", "pickle-keys=CLIP ViT-L (SD1.x)"),
)


def read_torch_pickle_text(path: str | os.PathLike[str]) -> str:
    """Return the readable byte range of a ``torch.save`` file.

    Older ``.ckpt`` pickles store their state-dict keys as plain ASCII before
    the tensor payload, so the encoder layout can be recognised without
    importing torch or materialising a tensor.
    """
    file_path = Path(path)
    payload = b""
    try:
        with zipfile.ZipFile(file_path) as archive:
            for name in archive.namelist():
                if name.endswith("data.pkl"):
                    with archive.open(name) as handle:
                        payload = handle.read(_PICKLE_TEXT_LIMIT)
                    break
    except (zipfile.BadZipFile, OSError, KeyError, RuntimeError):
        try:
            with file_path.open("rb") as handle:
                payload = handle.read(_PICKLE_TEXT_LIMIT)
        except OSError:
            return ""
    return payload.decode("latin-1", "ignore")


def detect_from_pickle_text(text: str) -> ArchRecord | None:
    """Classify a legacy checkpoint by the keys visible in its pickle."""
    if not text:
        return None
    for marker, preset, evidence in _PICKLE_TEXT_RULES:
        if marker in text:
            return ArchRecord(preset, "signature", evidence)
    return None


def read_embedding_vector_width(path: str | os.PathLike[str]) -> int | None:
    """Width of the embedding vectors stored in a Textual Inversion file.

    safetensors: the last dimension from the header (also for the few
    embeddings stored as UNet/LoRA-style state dicts, hence ``max``).
    torch pickle: recovered by :func:`_torch_pickle_vector_width`.
    """
    file_path = Path(path)
    suffix = file_path.suffix.casefold()
    if suffix in {".safetensors", ".sft"}:
        try:
            shapes = read_safetensors_shapes(file_path)
        except (OSError, ValueError, json.JSONDecodeError):
            return None
        widths = [shape[-1] for shape in shapes.values() if shape and shape[-1] > 0]
        return max(widths) if widths else None
    if suffix in _VECTOR_WIDTH_SUFFIXES:
        return _torch_pickle_vector_width(file_path)
    return None



def _normalize_civitai_base_model(value: Any) -> str:
    text = str(value or "").strip().casefold()
    return re.sub(r"[\s_-]+", " ", text).strip()


def _civitai_base_model_record(value: str, sidecar_name: str) -> ArchRecord | None:
    normalized = _normalize_civitai_base_model(value)
    if not normalized:
        return None
    for prefix in _CIVITAI_UNSUPPORTED_PREFIXES:
        if normalized.startswith(prefix):
            return ArchRecord(
                None,
                "unsupported",
                f"{sidecar_name}:baseModel={value} (unsupported architecture)",
            )
    for label, preset in sorted(
        _CIVITAI_BASE_MODELS.items(), key=lambda item: len(item[0]), reverse=True
    ):
        if normalized == label or normalized.startswith(f"{label} ") or normalized.startswith(
            f"{label}("
        ):
            return ArchRecord(preset, "civitai", f"{sidecar_name}:baseModel={value}")
    return None


def read_civitai_metadata(path: str | os.PathLike[str]) -> dict[str, Any] | None:
    """Read the first usable ``.civitai.info`` / ``.civitai.json`` sidecar."""
    for sidecar in _civitai_sidecar_paths(Path(path)):
        try:
            if sidecar.stat().st_size > MAX_CIVITAI_BYTES:
                continue
            with sidecar.open("r", encoding="utf-8-sig") as handle:
                data = json.load(handle)
        except (OSError, UnicodeError, json.JSONDecodeError):
            continue
        if isinstance(data, dict) and data:
            return data
    return None


def detect_from_civitai(
    path: str | os.PathLike[str],
    kind: str = KIND_CHECKPOINT,
) -> ArchRecord | None:
    """Map a Civitai sidecar's ``baseModel`` to a preset.

    The sidecar must describe the requested kind of resource; a sidecar for a
    different resource type is skipped, so unrelated downloads sitting in the
    same folder cannot reclassify a model.
    """
    allowed = _CIVITAI_TYPES_BY_KIND.get(kind)
    for sidecar in _civitai_sidecar_paths(Path(path)):
        try:
            if sidecar.stat().st_size > MAX_CIVITAI_BYTES:
                continue
            with sidecar.open("r", encoding="utf-8-sig") as handle:
                data = json.load(handle)
        except (OSError, UnicodeError, json.JSONDecodeError):
            continue
        if not isinstance(data, dict) or not data:
            continue

        model = data.get("model")
        model = model if isinstance(model, dict) else {}
        model_type = str(model.get("type") or "").strip().casefold()
        if allowed is not None and model_type:
            normalized_type = re.sub(r"[\s_-]+", " ", model_type).strip()
            if model_type not in allowed and normalized_type not in allowed:
                continue

        base_model = data.get("baseModel") or model.get("baseModel")
        if not base_model:
            continue
        record = _civitai_base_model_record(str(base_model), sidecar.name)
        if record is not None:
            return record
    return None


def detect_from_filename(path: str | os.PathLike[str]) -> ArchRecord:
    """Classify by basename; never raises."""
    name = Path(path).stem
    if _UNSUPPORTED_FILENAME_RE.search(name):
        return ArchRecord(None, "unsupported", f"filename={name} (unsupported architecture)")
    for preset, pattern in _FILENAME_RULES:
        if pattern.search(name):
            return ArchRecord(preset, "filename", f"filename={name}")
    return ArchRecord(None, "unknown", f"filename={name}")


def _normalize_folder(name: str) -> str:
    return re.sub(r"[\s._-]+", " ", name.casefold()).strip()


def detect_from_folder(
    path: str | os.PathLike[str],
    kind: str,
    *,
    max_depth: int = 3,
) -> ArchRecord | None:
    """Classify by the containing folders, for hand-curated libraries.

    ``models/ControlNet/FLUX/x.safetensors`` -> ``flux``.  Only the immediate
    ``max_depth`` parent folders are inspected, and the kind directory itself
    (``ControlNet``, ``embeddings``, ...) is skipped, so the layout above a
    model never decides for it.
    """
    skip = _KIND_FOLDER_NAMES.get(kind, frozenset())
    try:
        parents = list(Path(path).parents)
    except Exception:
        return None

    for depth, parent in enumerate(parents):
        if depth >= max_depth:
            break
        name = _normalize_folder(parent.name)
        if not name:
            continue
        raw_name = parent.name.casefold().strip()
        if raw_name in skip or name in skip:
            break
        for marker in _FOLDER_UNSUPPORTED:
            if marker == name or name.startswith(f"{marker} "):
                return ArchRecord(
                    None,
                    "unsupported",
                    f"folder={parent.name} (unsupported architecture)",
                )
        for marker, preset in _FOLDER_HINTS:
            if marker == name or name.startswith(f"{marker} ") or f" {marker} " in f" {name} ":
                return ArchRecord(preset, "folder", f"folder={parent.name}")
    return None


# ---------------------------------------------------------------------------
# Classification
# ---------------------------------------------------------------------------


def _classify_uncached(
    path: Path,
    kind: str,
    *,
    shape: Any = None,
    checkpoint_name: Any = None,
) -> ArchRecord:
    if is_ignored_path(path, kind):
        return ArchRecord(None, "ignored", "inside a preprocessor/annotator folder")

    manual = _manual_arch(path)
    if manual is not None:
        return manual

    metadata: dict[str, Any] | None = None
    shapes: dict[str, tuple[int, ...]] = {}
    if path.suffix.casefold() in {".safetensors", ".sft"}:
        try:
            metadata, shapes = read_safetensors_info(path)
        except (OSError, ValueError, json.JSONDecodeError):
            metadata, shapes = None, {}

    if kind == KIND_EMBEDDING:
        from_shape = detect_from_embedding_shape(shape)
        if from_shape is None and shapes:
            from_shape = detect_from_embedding_shapes(shapes)
        if from_shape is None:
            try:
                from_shape = detect_from_embedding_shape(read_embedding_vector_width(path))
            except Exception:
                from_shape = None
        if from_shape is not None:
            return from_shape
        from_ckpt = detect_from_checkpoint_name(checkpoint_name)
        if from_ckpt is not None and from_ckpt.arch:
            return from_ckpt
        from_filename = detect_from_filename(path)
        if from_filename.source != "unknown":
            return from_filename
        from_civitai = detect_from_civitai(path, kind)
        return from_civitai or from_filename

    if kind == KIND_HYPERNETWORK:
        from_metadata = detect_from_metadata(metadata)
        if from_metadata is not None:
            return from_metadata
        from_filename = detect_from_filename(path)
        if from_filename.source != "unknown":
            return from_filename
        from_civitai = detect_from_civitai(path, kind)
        return from_civitai or from_filename

    if kind == KIND_CONTROLNET:
        from_metadata = detect_from_metadata(metadata)
        if from_metadata is not None:
            return from_metadata
        # A per-file sidecar names the exact base model (FLUX.2 Klein vs
        # FLUX.1, Qwen-Image 2.1 vs 2.0), which tensor shapes cannot tell
        # apart, so it outranks the signature.
        from_civitai = detect_from_civitai(path, kind)
        if from_civitai is not None:
            return from_civitai
        from_signature = detect_from_signature(shapes)
        if from_signature is not None:
            return from_signature
        from_folder = detect_from_folder(path, kind)
        if from_folder is not None:
            return from_folder
        return detect_from_filename(path)

    # Checkpoints (and any future kind).  A per-file sidecar beats the file
    # name, because names like ``anything-v3`` say nothing about the base arch.
    from_metadata = detect_from_metadata(metadata)
    if from_metadata is not None:
        return from_metadata
    from_civitai = detect_from_civitai(path, kind)
    if from_civitai is not None:
        return from_civitai
    from_signature = detect_from_signature(shapes)
    if from_signature is not None:
        return from_signature
    if not shapes and path.suffix.casefold() in _VECTOR_WIDTH_SUFFIXES:
        # Legacy pickle checkpoints (.ckpt): the state-dict keys are readable
        # even though the tensor shapes are not.
        try:
            from_pickle = detect_from_pickle_text(read_torch_pickle_text(path))
        except Exception:
            from_pickle = None
        if from_pickle is not None:
            return from_pickle
    return detect_from_filename(path)


class ArchCache:
    """Small JSON cache with atomic writes and a process-wide lock."""

    def __init__(self, path: str | os.PathLike[str] | None = None):
        self.path = Path(path) if path is not None else default_cache_path()
        self._lock = threading.RLock()
        self._entries: dict[str, dict[str, Any]] = {}
        self._dirty = False
        self._load()

    @property
    def lock(self) -> threading.RLock:
        return self._lock

    def _load(self) -> None:
        try:
            with self.path.open("r", encoding="utf-8") as handle:
                data = json.load(handle)
        except (OSError, UnicodeError, json.JSONDecodeError):
            return
        if not isinstance(data, dict) or data.get("version") != CACHE_VERSION:
            return
        entries = data.get("entries")
        if isinstance(entries, dict):
            self._entries = {str(k): v for k, v in entries.items() if isinstance(v, dict)}

    def get(self, path: Path, fingerprint: Sequence[int]) -> ArchRecord | None:
        key = _cache_key(path)
        with self._lock:
            entry = self._entries.get(key)
            if not entry or entry.get("fingerprint") != list(fingerprint):
                return None
            arch = entry.get("arch")
            source = entry.get("source", "unknown")
            evidence = entry.get("evidence", "")
        if arch is not None and not isinstance(arch, str):
            return None
        return ArchRecord(arch, str(source), str(evidence))

    def put(self, path: Path, fingerprint: Sequence[int], record: ArchRecord) -> None:
        key = _cache_key(path)
        with self._lock:
            self._entries[key] = {
                "fingerprint": list(fingerprint),
                "arch": record.arch,
                "source": record.source,
                "evidence": record.evidence,
                "scanned_at": int(time.time()),
            }
            self._dirty = True

    def flush(self) -> None:
        with self._lock:
            if not self._dirty:
                return
            payload = {"version": CACHE_VERSION, "entries": self._entries}
            try:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                temp = self.path.with_name(self.path.name + ".tmp")
                with temp.open("w", encoding="utf-8", newline="\n") as handle:
                    json.dump(payload, handle, ensure_ascii=False, indent=2, sort_keys=True)
                    handle.write("\n")
                os.replace(temp, self.path)
                self._dirty = False
            except OSError:
                # A read-only extension folder must not break model loading.
                pass

    def clear(self) -> None:
        with self._lock:
            self._entries.clear()
            self._dirty = True


_DEFAULT_CACHE: ArchCache | None = None
_DEFAULT_CACHE_LOCK = threading.Lock()


def get_default_cache() -> ArchCache:
    global _DEFAULT_CACHE
    with _DEFAULT_CACHE_LOCK:
        if _DEFAULT_CACHE is None:
            _DEFAULT_CACHE = ArchCache()
        return _DEFAULT_CACHE


def clear_cache() -> None:
    """Drop every cached classification and rewrite the cache file."""
    cache = get_default_cache()
    cache.clear()
    cache.flush()


def classify(
    path: str | os.PathLike[str],
    kind: str | None = None,
    cache: ArchCache | None = None,
    *,
    refresh: bool = False,
    shape: Any = None,
    checkpoint_name: Any = None,
) -> ArchRecord:
    """Classify one model file, using (and filling) the on-disk cache.

    ``kind`` defaults to the kind implied by the file's directory.  ``shape``
    and ``checkpoint_name`` are free hints that avoid opening the file at all:
    Forge already knows them for every Textual Inversion it has loaded.
    """
    resolved_kind = kind or kind_for_path(path) or KIND_CHECKPOINT
    file_path = Path(path)
    cache = cache or get_default_cache()
    try:
        fingerprint = _fingerprint(file_path)
    except OSError as exc:
        return ArchRecord(None, "missing", str(exc))

    if not refresh:
        cached = cache.get(file_path, fingerprint)
        if cached is not None:
            return cached

    record = _classify_uncached(
        file_path,
        resolved_kind,
        shape=shape,
        checkpoint_name=checkpoint_name,
    )
    cache.put(file_path, fingerprint, record)
    return record


def classify_checkpoint(
    path: str | os.PathLike[str],
    cache: ArchCache | None = None,
    *,
    refresh: bool = False,
) -> ArchRecord:
    """Classify one checkpoint (kept for backwards compatibility)."""
    return classify(path, KIND_CHECKPOINT, cache, refresh=refresh)


def classify_checkpoints(
    paths: Iterable[str | os.PathLike[str]],
    cache: ArchCache | None = None,
    *,
    refresh: bool = False,
) -> dict[str, ArchRecord]:
    """Classify many files and persist the cache once."""
    cache = cache or get_default_cache()
    result: dict[str, ArchRecord] = {}
    try:
        for path in paths:
            result[str(path)] = classify_checkpoint(path, cache, refresh=refresh)
    finally:
        cache.flush()
    return result


# ---------------------------------------------------------------------------
# Settings helpers
# ---------------------------------------------------------------------------


def _setting(name: str, default: Any) -> Any:
    shared = _shared_module()
    if shared is None:
        return default
    return getattr(getattr(shared, "opts", None), name, default)


def current_preset() -> str | None:
    value = _setting("forge_preset", None)
    return str(value) if value else None


def is_enabled() -> bool:
    return bool(_setting(SETTING_ENABLED, _DEFAULT_SETTINGS[SETTING_ENABLED]))


def _resolve_policy(
    preset: str | None,
    show_unknown: bool | None,
    fallback_all: bool | None,
    *,
    enabled_setting: str = SETTING_ENABLED,
) -> tuple[str, bool, bool] | None:
    """Normalize filtering options; returns None when nothing should be filtered."""
    if not preset:
        return None
    # ``shared.opts.forge_preset`` holds the preset name ("SDXL") on current
    # Forge Neo builds, so resolve it to the architecture id the classifiers use.
    preset = resolve_preset_arch(preset)
    # A preset added by another extension and not in our table must keep all
    # models: filtering it would hide everything on a guess.
    if preset is None or preset not in KNOWN_PRESETS:
        return None
    if not bool(_setting(enabled_setting, _DEFAULT_SETTINGS.get(enabled_setting, True))):
        return None
    if show_unknown is None:
        show_unknown = bool(_setting(SETTING_SHOW_UNKNOWN, _DEFAULT_SETTINGS[SETTING_SHOW_UNKNOWN]))
    # An empty result stays empty: the dropdown is supposed to say "this preset
    # has no models here", never to fall back to every architecture.
    if fallback_all is None:
        fallback_all = False
    return preset, show_unknown, fallback_all


def _keep(record: ArchRecord | None, preset: str, show_unknown: bool) -> bool:
    if record is None:
        return True
    if record.arch == preset:
        return True
    return record.arch is None and show_unknown and record.source == "unknown"


# ---------------------------------------------------------------------------
# Checkpoint dropdown
# ---------------------------------------------------------------------------


def _info_value(info: Any, key: str) -> Any:
    if isinstance(info, Mapping):
        return info.get(key)
    return getattr(info, key, None)


def _index_infos(infos: Iterable[Any] | None) -> dict[str, Any]:
    index: dict[str, Any] = {}
    for info in infos or ():
        filename = _info_value(info, "filename")
        for key in ("title", "name", "short_title"):
            value = _info_value(info, key)
            if value:
                index.setdefault(str(value), info)
        if filename:
            index.setdefault(os.path.basename(str(filename)), info)
    return index


def filter_checkpoint_choices(
    choices: Sequence[str],
    preset: str | None,
    infos: Iterable[Any] | None = None,
    *,
    show_unknown: bool | None = None,
    fallback_all: bool | None = None,
    cache: ArchCache | None = None,
) -> list[str]:
    """Return the subset of ``choices`` compatible with ``preset``.

    ``infos`` is any iterable of objects/dicts with ``filename`` plus at least
    one of ``name``/``title``/``short_title`` (normally
    ``modules.sd_models.checkpoints_list.values()``).  Choices that cannot be
    resolved to a known checkpoint are left alone rather than hidden.
    """
    choices = [str(choice) for choice in (choices or ())]
    if not choices:
        return choices

    policy = _resolve_policy(preset, show_unknown, fallback_all)
    if policy is None:
        return choices
    preset, show_unknown, fallback_all = policy

    index = _index_infos(infos)
    cache = cache or get_default_cache()
    filtered: list[str] = []
    try:
        for choice in choices:
            info = index.get(choice) or index.get(os.path.normpath(choice)) or index.get(
                os.path.basename(choice)
            )
            if info is None:
                filtered.append(choice)
                continue
            filename = _info_value(info, "filename")
            if not filename:
                filtered.append(choice)
                continue
            record = classify_checkpoint(str(filename), cache)
            if _keep(record, preset, show_unknown):
                filtered.append(choice)
    finally:
        cache.flush()

    if not filtered:
        print(
            f"[Preset Model Matcher] no checkpoint matched preset {preset!r}; "
            "leaving the dropdown empty."
        )
        if fallback_all:
            print(
                f"[Preset Model Matcher] fallback_all=True: showing the unfiltered "
                f"checkpoint list for {preset!r} instead."
            )
            return choices
        return filtered
    return filtered


def preset_checkpoint_setting(preset: str | None) -> str | None:
    """The checkpoint Forge remembers for ``preset``, in either storage layout.

    Current Forge Neo keeps it in ``forge_preset_models[<preset name>]["checkpoint"]``;
    older builds used a per-preset ``forge_checkpoint_<preset>`` option.
    """
    if not preset:
        return None
    models = _setting("forge_preset_models", None)
    if isinstance(models, Mapping):
        entry = models.get(str(preset))
        if isinstance(entry, Mapping):
            value = entry.get("checkpoint")
            if value:
                return str(value)
    value = _setting(f"forge_checkpoint_{preset}", None)
    return str(value) if value else None


def choose_checkpoint_value(update_value: Any, choices: Sequence[str], preset: str | None) -> str | None:
    """Pick a dropdown value that is guaranteed to be one of ``choices``."""
    candidates = [update_value, preset_checkpoint_setting(preset), _setting("sd_model_checkpoint", None)]
    choice_set = set(choices)
    for candidate in candidates:
        if candidate is None:
            continue
        text = str(candidate)
        if text and text in choice_set:
            return text
    return choices[0] if choices else None


def choose_value(update_value: Any, choices: Sequence[str]) -> str | None:
    """Like :func:`choose_checkpoint_value` without the checkpoint settings."""
    choice_set = set(choices)
    if update_value is not None:
        text = str(update_value)
        if text in choice_set:
            return text
    return choices[0] if choices else None


def make_checkpoint_update(update: Any, choices: Sequence[str], preset: str | None) -> Any:
    """Rebuild Forge's first preset update with filtered choices and a valid value."""
    if isinstance(update, Mapping) and update.get("__type__") == "skip":
        return update
    value = update.get("value") if isinstance(update, Mapping) else None

    if isinstance(choices, (list, tuple)) and choices:
        value = choose_checkpoint_value(value, choices, preset)
    else:
        value = None
    try:  # local: the core stays importable (and testable) without gradio
        import gradio as gr

        return gr.update(choices=list(choices), value=value)
    except Exception:
        # ``gr.update()`` is exactly this dict; build it by hand so filtering
        # still returns a usable update outside a running Forge.
        return {"__type__": "update", "choices": list(choices), "value": value}


# ---------------------------------------------------------------------------
# Generic asset filtering (Extra Networks pages, ControlNet dropdowns)
# ---------------------------------------------------------------------------


def filter_asset_paths(
    paths: Sequence[str],
    preset: str | None,
    kind: str,
    *,
    show_unknown: bool | None = None,
    fallback_all: bool | None = None,
    cache: ArchCache | None = None,
    enabled_setting: str = SETTING_ENABLED,
) -> list[str]:
    """Filter a list of model paths of one kind by the preset."""
    paths = [str(path) for path in (paths or ())]
    policy = _resolve_policy(preset, show_unknown, fallback_all, enabled_setting=enabled_setting)
    if policy is None or not paths:
        return paths
    preset, show_unknown, fallback_all = policy

    cache = cache or get_default_cache()
    kept: list[str] = []
    try:
        for path in paths:
            record = classify(path, kind, cache)
            if _keep(record, preset, show_unknown):
                kept.append(path)
    finally:
        cache.flush()
    if not kept:
        print(f"[Preset Model Matcher] no {kind} matched preset {preset!r}; keeping the list empty.")
        if fallback_all:
            return paths
    return kept


def filter_extra_network_items(
    items: Sequence[Mapping[str, Any]],
    preset: str | None,
    *,
    hint_resolver: Callable[[Mapping[str, Any]], Mapping[str, Any]] | None = None,
    kinds: Iterable[str] = FILTERABLE_KINDS,
    show_unknown: bool | None = None,
    fallback_all: bool | None = None,
    cache: ArchCache | None = None,
) -> list[Mapping[str, Any]]:
    """Filter Extra Networks card data by the preset.

    Items whose file cannot be tied to one of ``kinds`` (LoRAs, styles, ...)
    always survive; only the requested kinds are narrowed.
    """
    items = list(items or ())
    allowed = frozenset(kinds)
    policy = _resolve_policy(
        preset,
        show_unknown,
        fallback_all,
        enabled_setting=SETTING_FILTER_EXTRA,
    )
    if policy is None or not items:
        return items
    preset, show_unknown, fallback_all = policy

    cache = cache or get_default_cache()
    kept: list[Mapping[str, Any]] = []
    try:
        for item in items:
            filename = item.get("filename") if isinstance(item, Mapping) else None
            kind = kind_for_path(filename)
            if kind is None or kind not in allowed:
                kept.append(item)
                continue
            hints = hint_resolver(item) if hint_resolver is not None else {}
            record = classify(
                str(filename),
                kind,
                cache,
                shape=hints.get("shape"),
                checkpoint_name=hints.get("checkpoint_name"),
            )
            if _keep(record, preset, show_unknown):
                kept.append(item)
    finally:
        cache.flush()
    if not kept:
        print(
            f"[Preset Model Matcher] no extra-network item matched preset {preset!r}; "
            "keeping the page empty."
        )
        if fallback_all:
            return items
    return kept


def filter_controlnet_names(
    names: Sequence[str],
    preset: str | None,
    filename_lookup: Callable[[str], str | None],
    *,
    show_unknown: bool | None = None,
    fallback_all: bool | None = None,
    cache: ArchCache | None = None,
) -> list[str]:
    """Filter ControlNet model names by the preset, keeping ``"None"``."""
    names = list(names or ())
    policy = _resolve_policy(
        preset,
        show_unknown,
        fallback_all,
        enabled_setting=SETTING_FILTER_CONTROLNET,
    )
    if policy is None or not names:
        return names
    preset, show_unknown, fallback_all = policy

    cache = cache or get_default_cache()
    kept: list[str] = []
    try:
        for name in names:
            if name == "None":
                kept.append(name)
                continue
            try:
                filename = filename_lookup(name)
            except Exception:
                filename = None
            if not filename:
                kept.append(name)
                continue
            record = classify(filename, KIND_CONTROLNET, cache)
            if _keep(record, preset, show_unknown):
                kept.append(name)
    finally:
        cache.flush()

    if len(kept) <= 1:
        # Only "None" survived: the preset simply has no ControlNet models.
        print(f"[Preset Model Matcher] no ControlNet matched preset {preset!r}; keeping the list empty.")
        if fallback_all and kept != ["None"]:
            return names
    return kept


# ---------------------------------------------------------------------------
# Diagnostics
# ---------------------------------------------------------------------------


def describe(path: str | os.PathLike[str], kind: str | None = None, cache: ArchCache | None = None) -> dict[str, Any]:
    """Diagnostic helper used by the self-tests and bug reports."""
    record = classify(path, kind, cache)
    return {
        "path": str(path),
        "kind": kind or kind_for_path(path) or KIND_CHECKPOINT,
        "arch": record.arch,
        "source": record.source,
        "evidence": record.evidence,
    }


def describe_checkpoint(path: str | os.PathLike[str], cache: ArchCache | None = None) -> dict[str, Any]:
    """Backwards-compatible checkpoint-only diagnostic."""
    record = classify_checkpoint(path, cache)
    return {
        "path": str(path),
        "arch": record.arch,
        "source": record.source,
        "evidence": record.evidence,
    }
