"""Forge Neo hooks that apply the UI Preset to every model picker.

No WebUI source file is modified.  Three independent integrations share one
preset change event:

  * **Checkpoints** -- Forge creates the preset and checkpoint dropdowns and
    wires ``ui_forge_preset.change`` to ``main_entry.on_preset_change``; this
    module replaces ``main_entry.refresh_models`` and
    ``main_entry.on_preset_change`` before the UI is built, so startup, the
    refresh button and the root ``load`` event all see the filtered list.

  * **Extra Networks** (Textual Inversion / Hypernetwork / any page whose items
    live in a filtered model directory) -- ``ui_extra_networks.create_ui`` is
    wrapped so every page's ``list_items`` runs through the filter.  The
    ``Refresh`` button repopulates the cards from that same method, so one hook
    covers the first paint, refreshes and the preset change event below.

  * **ControlNet** -- ``lib_controlnet.global_state.get_all_controlnet_names``
    and ``get_filtered_controlnet_names`` are wrapped, which covers the initial
    dropdown, the refresh button, the control-type filter and the dropdowns of
    extensions that reuse those helpers (ADetailer, Replacer, ...).

Play nicely with Gradio: an Extra Networks page cannot filter itself after the
UI was built, so the cards and the ControlNet dropdowns are pushed a fresh
value by a ``ui_forge_preset.change`` handler that is registered once all
components exist (``on_ui_settings`` runs last during ``create_ui``).

The originals are restored on ``on_script_unloaded``.
"""

from __future__ import annotations

import importlib.util
import os
import sys
import time
from pathlib import Path
from typing import Any, Callable, Iterable


def _load_core():
    """Use the script-loader's instance when possible, else load it by path."""
    try:
        from modules import script_loading  # type: ignore

        for path, module in script_loading.loaded_scripts.items():
            if Path(path).name == "preset_model_matcher.py":
                return module
    except Exception:
        pass

    try:
        import preset_model_matcher as core  # type: ignore

        return core
    except Exception:
        pass

    path = Path(__file__).with_name("preset_model_matcher.py")
    spec = importlib.util.spec_from_file_location("sd_webui_preset_model_matcher_core", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


core = _load_core()

_INSTALLED = False

# Components captured while Forge builds the UI.
_CN_MODELS: list[Any] = []
"""ControlNet model dropdowns (``*_controlnet_model_dropdown``)."""

_EXTRA_HTML: list[tuple[str, Any, Any]] = []
"""``(tabname, page, gradio component)`` for filterable Extra Networks pages."""

_WRAPPED_PAGES: set[int] = set()


def _report(message: str, exc: BaseException | None = None) -> None:
    prefix = "[Preset Model Matcher]"
    try:
        from modules import errors  # type: ignore

        if exc is None:
            print(f"{prefix} {message}")
        else:
            errors.report(f"{prefix} {message}: {exc}", exc_info=True)
    except Exception:
        print(f"{prefix} {message}" + (f": {exc}" if exc is not None else ""))


# ---------------------------------------------------------------------------
# Wait feedback
#
# Preset switches and the first paint of a model page block the browser with no
# hint of how long they take.  Gradio toasts run on the same request that blocks,
# so they are pushed before the slow call and replaced when it returns.
# ---------------------------------------------------------------------------

_COST_HISTORY: dict[str, float] = {}


def _toast(message: str, duration: float | None = 6.0) -> None:
    """Best-effort Gradio toast; ``duration=None`` keeps it until replaced.

    Outside a request (UI build time) Gradio raises, which is ignored on
    purpose: a missing toast must never break the UI.
    """
    if not message:
        return
    try:
        import gradio as gr  # type: ignore

        try:
            gr.Info(message, duration=duration)
        except TypeError:
            gr.Info(message)
    except Exception:
        pass


def _remember_cost(key: str, seconds: float) -> None:
    previous = _COST_HISTORY.get(key)
    _COST_HISTORY[key] = seconds if previous is None else previous * 0.6 + seconds * 0.4


def _cost_hint(key: str) -> str:
    """Human readable estimate from earlier runs, empty when too fast to mention."""
    seconds = _COST_HISTORY.get(key)
    if not seconds or seconds < 0.8:
        return ""
    return core.t("cost_hint", seconds=seconds)


# ---------------------------------------------------------------------------
# Checkpoint dropdown
# ---------------------------------------------------------------------------


def _checkpoint_infos() -> list[Any]:
    try:
        from modules import sd_models  # type: ignore

        return list(sd_models.checkpoints_list.values())
    except Exception:
        return []


def _checkpoint_choices() -> list[str]:
    try:
        from modules import shared, shared_items  # type: ignore

        return list(shared_items.list_checkpoint_tiles(shared.opts.sd_checkpoint_dropdown_use_short))
    except Exception:
        return []


def _filter(choices: list[str], preset: str | None) -> list[str]:
    return core.filter_checkpoint_choices(choices, preset, _checkpoint_infos())


def _install_checkpoints() -> None:
    try:
        from modules_forge import main_entry  # type: ignore
    except Exception as exc:
        _report("cannot import modules_forge.main_entry", exc)
        return

    current_refresh = main_entry.refresh_models
    current_preset_change = main_entry.on_preset_change

    if getattr(current_refresh, "_pmm_wrapped", False) or getattr(current_preset_change, "_pmm_wrapped", False):
        # A previous import of this module installed the hooks; keep them.
        return

    def refresh_models():
        _toast(
            core.t(
                "refreshing_checkpoints",
                preset=core.current_preset() or "",
                hint=_cost_hint("checkpoints"),
            ),
            duration=None,
        )
        started = time.perf_counter()
        checkpoints, vaes = current_refresh()
        total = len(checkpoints)
        try:
            checkpoints = _filter(checkpoints, core.current_preset())
        except Exception as exc:
            _report("checkpoint filtering failed during refresh", exc)
        elapsed = time.perf_counter() - started
        _remember_cost("checkpoints", elapsed)
        leaks = [name for name in checkpoints if "ltx" in str(name).lower()]
        _report(
            f"refresh_models: preset={core.current_preset()!r}, kept={len(checkpoints)}/{total}, "
            f"video-leaks={len(leaks)}, {elapsed * 1000:.0f} ms"
        )
        _toast(core.t("checkpoints_ready", elapsed=elapsed, count=len(checkpoints)), duration=3.0)
        return checkpoints, vaes

    def on_preset_change(preset):
        _toast(core.t("applying_preset", preset=preset), duration=None)
        started = time.perf_counter()
        updates = current_preset_change(preset)
        try:
            if isinstance(updates, (list, tuple)) and updates:
                choices = _filter(_checkpoint_choices(), preset)
                updates[0] = core.make_checkpoint_update(updates[0], choices, preset)
        except Exception as exc:
            _report(f"checkpoint filtering failed for preset {preset!r}", exc)
        elapsed = time.perf_counter() - started
        _remember_cost("preset", elapsed)
        _toast(core.t("preset_applied", preset=preset, elapsed=elapsed), duration=3.0)
        return updates

    refresh_models._pmm_wrapped = True  # type: ignore[attr-defined]
    refresh_models._pmm_original = current_refresh  # type: ignore[attr-defined]
    on_preset_change._pmm_wrapped = True  # type: ignore[attr-defined]
    on_preset_change._pmm_original = current_preset_change  # type: ignore[attr-defined]

    main_entry.refresh_models = refresh_models
    main_entry.on_preset_change = on_preset_change
    _report("installed checkpoint filter hook")


# ---------------------------------------------------------------------------
# Extra Networks (embeddings, hypernetworks, any page in a filtered directory)
# ---------------------------------------------------------------------------


def _page_kind(page: Any) -> str | None:
    """Kind of the first preview directory a page serves."""
    try:
        directories = page.allowed_directories_for_previews() or []
    except Exception:
        return None
    for directory in directories:
        kind = core.kind_for_path(os.path.join(str(directory), "probe.safetensors"))
        if kind is not None:
            return kind
    return None


def _embedding_hints(item: Any) -> dict[str, Any]:
    """Vector width and training checkpoint for one Textual Inversion card.

    Forge already loaded every embedding at startup, so this costs a dict
    lookup instead of opening the file again.
    """
    filename = item.get("filename") if hasattr(item, "get") else None
    if not filename:
        return {}
    try:
        from modules.ui_extra_networks_textual_inversion import embedding_db  # type: ignore

        key = os.path.normcase(os.path.abspath(str(filename)))
        for embedding in list(embedding_db.word_embeddings.values()):
            name = getattr(embedding, "filename", None)
            if name and os.path.normcase(os.path.abspath(str(name))) == key:
                return {
                    "shape": getattr(embedding, "shape", None),
                    "checkpoint_name": getattr(embedding, "sd_checkpoint_name", None),
                }
    except Exception:
        return {}
    return {}


def _hint_resolver(kind: str | None) -> Callable[[Any], dict[str, Any]] | None:
    if kind == core.KIND_EMBEDDING:
        return _embedding_hints
    return None


def _wrap_page(page: Any) -> None:
    if id(page) in _WRAPPED_PAGES or getattr(page.list_items, "_pmm_wrapped", False):
        _WRAPPED_PAGES.add(id(page))
        return

    kind = _page_kind(page)
    original = page.list_items
    resolver = _hint_resolver(kind)
    page_name = str(getattr(page, "name", "Extra Networks"))
    cost_key = f"page:{page_name}"

    def list_items(*args, **kwargs):
        started = time.perf_counter()
        items = list(original(*args, **kwargs))
        if kind not in core.FILTERABLE_KINDS:
            return items
        # Only announce pages that were slow before or that carry enough cards to
        # make the first filtered paint noticeable; small pages stay silent.
        wait_hint = _COST_HISTORY.get(cost_key, 0.0) > 0.8 or len(items) > 200
        if wait_hint:
            _toast(
                core.t(
                    "buffering_page",
                    preset=core.current_preset() or "",
                    page=page_name,
                    hint=_cost_hint(cost_key),
                ),
                duration=None,
            )
        try:
            filtered = core.filter_extra_network_items(
                items,
                core.current_preset(),
                hint_resolver=resolver,
            )
        except Exception as exc:
            _report(f"extra networks filtering failed for {page_name!r}", exc)
            if wait_hint:
                _toast(core.t("page_failed", page=page_name), duration=5.0)
            return items
        elapsed = time.perf_counter() - started
        _remember_cost(cost_key, elapsed)
        if wait_hint:
            _toast(core.t("page_ready", page=page_name, elapsed=elapsed, count=len(filtered)), duration=3.0)
        return filtered

    list_items._pmm_wrapped = True  # type: ignore[attr-defined]
    list_items._pmm_original = original  # type: ignore[attr-defined]
    page.list_items = list_items
    _WRAPPED_PAGES.add(id(page))
    _report(f"filtering Extra Networks page {getattr(page, 'name', page)!r} (kind={kind})")


def _install_extra_networks() -> None:
    try:
        from modules import ui_extra_networks  # type: ignore
    except Exception as exc:
        _report("cannot import modules.ui_extra_networks", exc)
        return

    current = ui_extra_networks.create_ui
    if getattr(current, "_pmm_wrapped", False):
        return

    def create_ui(interface, unrelated_tabs, tabname):
        try:
            for page in list(getattr(ui_extra_networks, "extra_pages", [])):
                _wrap_page(page)
        except Exception as exc:
            _report("cannot wrap Extra Networks pages", exc)
        return current(interface, unrelated_tabs, tabname)

    create_ui._pmm_wrapped = True  # type: ignore[attr-defined]
    create_ui._pmm_original = current  # type: ignore[attr-defined]
    ui_extra_networks.create_ui = create_ui


# ---------------------------------------------------------------------------
# Model load feedback
#
# Switching the preset, the checkpoint or the low-bits dtype makes Forge load a
# whole diffusion model before the page answers again.  ``forge_model_reload``
# is that blocking call; the wrapper only speaks when it will really reload.
# ---------------------------------------------------------------------------


def _install_model_load_toasts() -> None:
    try:
        from modules import sd_models  # type: ignore
    except Exception as exc:
        _report("cannot import modules.sd_models for load feedback", exc)
        return

    current = getattr(sd_models, "forge_model_reload", None)
    if current is None or getattr(current, "_pmm_wrapped", False):
        return

    def forge_model_reload(*args, **kwargs):
        name = ""
        try:
            parameters = sd_models.model_data.forge_loading_parameters or {}
            info = parameters.get("checkpoint_info")
            name = str(getattr(info, "name", "") or getattr(info, "filename", "") or "")
            unchanged = sd_models.model_data.forge_hash == str(parameters)
        except Exception:
            unchanged = False
        if unchanged:
            return current(*args, **kwargs)

        _toast(
            core.t(
                "loading_model",
                name=name or core.t("current_selection"),
                hint=_cost_hint("model-load"),
            ),
            duration=None,
        )
        started = time.perf_counter()
        try:
            return current(*args, **kwargs)
        finally:
            elapsed = time.perf_counter() - started
            _remember_cost("model-load", elapsed)
            _toast(
                core.t("model_ready", name=name or core.t("current_selection"), elapsed=elapsed),
                duration=4.0,
            )

    forge_model_reload._pmm_wrapped = True  # type: ignore[attr-defined]
    forge_model_reload._pmm_original = current  # type: ignore[attr-defined]
    sd_models.forge_model_reload = forge_model_reload
    _rebind_references({current: forge_model_reload})
    _report("installed model load feedback hook")


# ---------------------------------------------------------------------------
# ControlNet
# ---------------------------------------------------------------------------

def _controlnet_state() -> Any:
    for name, module in list(sys.modules.items()):
        if name == "lib_controlnet.global_state" or name.endswith(".lib_controlnet.global_state"):
            return module
    try:
        from lib_controlnet import global_state  # type: ignore

        return global_state
    except Exception:
        return None


def _rebind_references(replacements: dict[Any, Any]) -> int:
    """Swap already-imported references to the Hooked functions in place.

    ``from module import fn`` copies the reference into the importer's globals,
    so patching only the defining module leaves those call sites unfiltered.
    """
    if not replacements:
        return 0
    # ``id()`` keys keep the lookup total: module globals include unhashable
    # values (``__spec__``, specs, dicts), which ``dict.get(value)`` rejects.
    by_id = {id(original): (original, wrapper) for original, wrapper in replacements.items()}
    changed = 0
    for module in list(sys.modules.values()):
        namespace = getattr(module, "__dict__", None)
        if not isinstance(namespace, dict):
            continue
        for name, value in list(namespace.items()):
            entry = by_id.get(id(value))
            if entry is None or entry[0] is not value:
                continue
            try:
                namespace[name] = entry[1]
                changed += 1
            except Exception:
                continue
    return changed


def _install_controlnet() -> None:
    state = _controlnet_state()
    if state is None:
        return  # ControlNet is not installed / not imported yet

    current_all = getattr(state, "get_all_controlnet_names", None)
    current_filtered = getattr(state, "get_filtered_controlnet_names", None)
    if current_all is None or current_filtered is None:
        return
    if getattr(current_all, "_pmm_wrapped", False):
        return

    def lookup(name: str) -> str | None:
        try:
            return state.controlnet_filename_dict.get(name)
        except Exception:
            return None

    def get_all_controlnet_names():
        names = list(current_all())
        try:
            return core.filter_controlnet_names(names, core.current_preset(), lookup)
        except Exception as exc:
            _report("controlnet filtering failed", exc)
            return names

    def get_filtered_controlnet_names(tag):
        names = list(current_filtered(tag))
        try:
            return core.filter_controlnet_names(names, core.current_preset(), lookup)
        except Exception as exc:
            _report("controlnet filtering failed", exc)
            return names

    get_all_controlnet_names._pmm_wrapped = True  # type: ignore[attr-defined]
    get_all_controlnet_names._pmm_original = current_all  # type: ignore[attr-defined]
    get_filtered_controlnet_names._pmm_wrapped = True  # type: ignore[attr-defined]
    get_filtered_controlnet_names._pmm_original = current_filtered  # type: ignore[attr-defined]

    state.get_all_controlnet_names = get_all_controlnet_names
    state.get_filtered_controlnet_names = get_filtered_controlnet_names
    # ``lib_controlnet.api`` (and any extension) may have imported the helper by
    # name, which would bypass the module attribute patched above.
    _rebind_references(
        {
            current_all: get_all_controlnet_names,
            current_filtered: get_filtered_controlnet_names,
        }
    )
    _report("installed ControlNet filter hook")


# ---------------------------------------------------------------------------
# Component capture and the preset change event
# ---------------------------------------------------------------------------


def _find_extra_page(elem_id: str) -> tuple[str, Any] | None:
    """Resolve ``<tabname>_<page tabname>_cards_html`` to its page."""
    if not elem_id.endswith("_cards_html"):
        return None
    try:
        from modules import ui_extra_networks  # type: ignore
    except Exception:
        return None
    for page in list(getattr(ui_extra_networks, "extra_pages", [])):
        tabname_part = getattr(page, "extra_networks_tabname", None)
        if not tabname_part:
            continue
        suffix = f"_{tabname_part}_cards_html"
        if elem_id.endswith(suffix):
            tabname = elem_id[: -len(suffix)]
            if tabname:
                return tabname, page
    return None


def _sync_controlnet_component(component: Any) -> None:
    """Filter the choices of a ControlNet dropdown that already exists.

    ``on_after_component`` can fire after ControlNet built its dropdown (the
    extension is imported lazily), so the list is narrowed in place as well as
    through the wrapped helpers.
    """
    try:
        raw = list(getattr(component, "choices", None) or [])
    except Exception:
        return
    if not raw:
        return
    pairs = [item if isinstance(item, tuple) and len(item) == 2 else (item, item) for item in raw]
    values = [str(value) for _label, value in pairs]
    try:
        filtered = set(_cn_choices(core.current_preset()))
    except Exception:
        return
    kept = [pair for pair in pairs if str(pair[1]) in filtered]
    if not kept or len(kept) == len(pairs):
        return
    try:
        component.choices = kept
        if str(getattr(component, "value", None)) not in {str(value) for _l, value in kept}:
            component.value = kept[0][1]
    except Exception as exc:
        _report("cannot narrow an existing ControlNet dropdown", exc)


def _on_after_component(component=None, **kwargs) -> None:
    elem_id = kwargs.get("elem_id") or getattr(component, "elem_id", None)
    if not isinstance(elem_id, str) or not elem_id:
        return

    if elem_id.endswith("_controlnet_model_dropdown"):
        if all(existing is not component for existing in _CN_MODELS):
            _CN_MODELS.append(component)
            _sync_controlnet_component(component)
        return

    if elem_id.endswith("_cards_html"):
        resolved = _find_extra_page(elem_id)
        if resolved is None:
            return
        tabname, page = resolved
        if _page_kind(page) not in core.FILTERABLE_KINDS:
            return
        if all(entry[2] is not component for entry in _EXTRA_HTML):
            _EXTRA_HTML.append((tabname, page, component))


def _cn_choices(preset: str | None) -> list[str]:
    state = _controlnet_state()
    if state is None:
        return []
    try:
        current_all = getattr(state, "get_all_controlnet_names", None)
        # Use the unwrapped function: the installed hook filters by the *current*
        # preset, which may still be stale while a preset change is in progress.
        # Filtering that already-narrowed list again for ``preset`` can empty it.
        original_all = getattr(current_all, "_pmm_original", current_all)
        names = list(original_all())
        return core.filter_controlnet_names(
            names,
            preset,
            lambda name: state.controlnet_filename_dict.get(name),
        )
    except Exception as exc:
        _report("cannot build controlnet choices", exc)
        return []


def _apply_preset_to_assets(preset, *current_values):
    """Push the filtered model lists for ``preset`` to the captured components."""
    import gradio as gr  # imported lazily: only reachable from a Gradio event

    updates: list[Any] = []
    choices_cache: dict[str, list[str]] = {}

    for index, _component in enumerate(_CN_MODELS):
        # ``current_values[0]`` is the preset itself; the dropdowns follow it.
        position = index + 1
        current = current_values[position] if position < len(current_values) else None
        key = str(preset)
        if key not in choices_cache:
            choices_cache[key] = _cn_choices(preset)
        choices = choices_cache[key]
        if not choices:
            updates.append(gr.update())
            continue
        if current in choices:
            value = current
        elif "None" in choices:
            value = "None"
        else:
            value = choices[0]
        updates.append(gr.update(choices=choices, value=value))

    for tabname, page, _component in _EXTRA_HTML:
        try:
            updates.append(page.create_html(tabname))
        except Exception as exc:
            _report(f"cannot rebuild Extra Networks page for preset {preset!r}", exc)
            updates.append(gr.update())

    return updates


_PRESET_EVENT_REGISTERED = False


def _register_preset_event() -> None:
    global _PRESET_EVENT_REGISTERED
    if _PRESET_EVENT_REGISTERED:
        return
    if not _CN_MODELS and not _EXTRA_HTML:
        return

    try:
        from modules_forge import main_entry  # type: ignore

        preset_component = getattr(main_entry, "ui_forge_preset", None)
        if preset_component is None:
            return

        inputs = [preset_component, *_CN_MODELS]
        outputs = [*_CN_MODELS, *(component for _tab, _page, component in _EXTRA_HTML)]
        preset_component.change(
            fn=_apply_preset_to_assets,
            inputs=inputs,
            outputs=outputs,
            queue=False,
            show_progress=False,
        )
        _PRESET_EVENT_REGISTERED = True
        _report(
            "preset change event registered "
            f"(controlnet dropdowns={len(_CN_MODELS)}, extra pages={len(_EXTRA_HTML)})"
        )
    except Exception as exc:
        _report("cannot register the preset change event", exc)


# ---------------------------------------------------------------------------
# Lifecycle
# ---------------------------------------------------------------------------


def _install() -> None:
    global _INSTALLED
    if _INSTALLED:
        return

    _install_checkpoints()
    _install_extra_networks()
    _install_controlnet()
    _install_model_load_toasts()

    _INSTALLED = True


def _restore() -> None:
    global _INSTALLED, _PRESET_EVENT_REGISTERED
    try:
        from modules_forge import main_entry  # type: ignore

        for name in ("refresh_models", "on_preset_change"):
            current = getattr(main_entry, name, None)
            original = getattr(current, "_pmm_original", None)
            if getattr(current, "_pmm_wrapped", False) and original is not None:
                setattr(main_entry, name, original)
    except Exception:
        pass

    try:
        from modules import ui_extra_networks  # type: ignore

        current = getattr(ui_extra_networks, "create_ui", None)
        original = getattr(current, "_pmm_original", None)
        if getattr(current, "_pmm_wrapped", False) and original is not None:
            ui_extra_networks.create_ui = original
    except Exception:
        pass

    try:
        from modules import sd_models  # type: ignore

        current = getattr(sd_models, "forge_model_reload", None)
        original = getattr(current, "_pmm_original", None)
        if getattr(current, "_pmm_wrapped", False) and original is not None:
            sd_models.forge_model_reload = original
            _rebind_references({current: original})
    except Exception:
        pass

    state = _controlnet_state()
    if state is not None:
        for name in ("get_all_controlnet_names", "get_filtered_controlnet_names"):
            current = getattr(state, name, None)
            original = getattr(current, "_pmm_original", None)
            if getattr(current, "_pmm_wrapped", False) and original is not None:
                setattr(state, name, original)
                # Undo the ``from x import name`` rebinding done at install time.
                _rebind_references({current: original})

    try:
        from modules import ui_extra_networks  # type: ignore

        for page in list(getattr(ui_extra_networks, "extra_pages", [])):
            current = getattr(page, "list_items", None)
            original = getattr(current, "_pmm_original", None)
            if getattr(current, "_pmm_wrapped", False) and original is not None:
                page.list_items = original
    except Exception:
        pass

    _CN_MODELS.clear()
    _EXTRA_HTML.clear()
    _WRAPPED_PAGES.clear()
    _INSTALLED = False
    _PRESET_EVENT_REGISTERED = False


def _settings() -> None:
    try:
        from modules import shared  # type: ignore

        section = ("preset_model_matcher", "Preset Model Matcher")
        options = (
            (
                core.SETTING_ENABLED,
                True,
                "Filter Checkpoints by the current UI Preset",
            ),
            (
                core.SETTING_FILTER_EXTRA,
                True,
                "Filter Extra Networks cards (Textual Inversion, Hypernetwork) by the current UI Preset",
            ),
            (
                core.SETTING_FILTER_CONTROLNET,
                True,
                "Filter the ControlNet model dropdowns by the current UI Preset",
            ),
            (
                core.SETTING_SHOW_UNKNOWN,
                False,
                "Also show models whose architecture cannot be detected",
            ),
        )
        for key, default, label in options:
            if key not in shared.opts.data_labels:
                shared.opts.add_option(key, shared.OptionInfo(default, label, section=section))
        if core.SETTING_LANGUAGE not in shared.opts.data_labels:
            try:
                import gradio as gr  # type: ignore

                shared.opts.add_option(
                    core.SETTING_LANGUAGE,
                    shared.OptionInfo(
                        "auto",
                        "Interface language (auto follows the WebUI startup language)",
                        gr.Dropdown,
                        {"choices": list(core.LANGUAGE_CHOICES)},
                        section=section,
                    ),
                )
            except Exception:
                # Plain text fallback if gradio is unavailable at registration time.
                shared.opts.add_option(
                    core.SETTING_LANGUAGE,
                    shared.OptionInfo(
                        "auto",
                        "Interface language (auto / zh-CN / en-US)",
                        section=section,
                    ),
                )
    except Exception as exc:
        _report("cannot register settings", exc)


def _on_ui_settings() -> None:
    _settings()
    # Late in create_ui: every component we care about exists by now.
    try:
        _install_extra_networks()
        _install_controlnet()
    except Exception as exc:
        _report("late hook installation failed", exc)
    _register_preset_event()


def _on_app_started(*_args) -> None:
    try:
        preset = core.current_preset()
        arch = core.resolve_preset_arch(preset)
        count = len(_checkpoint_infos())
        print(
            "[Preset Model Matcher] ready: "
            f"preset={preset!r}, arch={arch!r}, checkpoints={count}, "
            f"model dirs={len(core.model_directory_index())}, "
            f"language={core.current_language()} (setting={core._setting(core.SETTING_LANGUAGE, 'auto')!r})"
        )
    except Exception:
        pass


try:
    from modules import script_callbacks  # type: ignore
except Exception:
    script_callbacks = None

if script_callbacks is not None:
    script_callbacks.on_before_ui(_install)
    script_callbacks.on_after_component(_on_after_component)
    script_callbacks.on_ui_settings(_on_ui_settings)
    script_callbacks.on_script_unloaded(_restore)
    script_callbacks.on_app_started(_on_app_started)
