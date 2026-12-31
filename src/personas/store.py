# src/personas/store.py
"""Persona + model-catalog persistence (formerly src/utils/save_utils.py).

Owns the persona save file: user-persona load/save, system-persona loading
(with DP-128 quarantine-on-load validation), and the model-catalog cache that
lives under the same JSON file's `models` key.

NOTE on the tools imports below: per the DP-204 inversion, src.persona is a
domain leaf that never imports tools/; the persona STORE is the layer that
runs DP-128 load-time composition validation (via
``src.tools.composition.validate_policy_composition``) and constructs
quarantined personas on errors — see the module-boundary contract in
tests/test_module_boundaries.py.
"""

import json
import logging
import os
import shutil
from pathlib import Path
from typing import Dict, Any, Iterable, Optional, List, Tuple

from config import global_config
from src.personas.policy_migration import resolve_stored_policy
from src.tool_policy import ToolPolicy
from src.tools.composition import validate_policy_composition
from src.tools.definitions import get_all_tool_definitions
from src.utils.atomic_json import write_json_atomic

logger = logging.getLogger(__name__)


def _get_persona_save_file_path() -> Path:
    """Returns the persona save file path from global config."""
    return global_config.PERSONA_SAVE_FILE


def load_models_from_file(file_path_override: Optional[str] = None) -> Optional[Dict[str, Any]]:
    file_path = file_path_override or _get_persona_save_file_path()
    if not os.path.exists(file_path):
        logger.warning(f"File '{file_path}' does not exist.")
        return None
    with open(file_path, "r") as file:
        data: Dict[str, Any] = json.load(file)
        models: Optional[Dict[str, Any]] = data.get('models', {})
        return models


def save_models_to_file(models_dict: Dict[str, Any], file_path_override: Optional[str] = None) -> None:
    """Save the models dictionary to the JSON file."""
    save_file = file_path_override or _get_persona_save_file_path()
    save_data: Dict[str, Any]
    try:
        with open(save_file, 'r') as file:
            save_data = json.load(file)
    except (FileNotFoundError, json.JSONDecodeError):
        # If file doesn't exist or is empty/corrupt, start with a default structure
        save_data = {"personas": [], "models": {}}

    save_data['models'] = models_dict
    write_json_atomic(save_file, save_data)
    logger.debug(f"Updated model save to {save_file}.")


def save_personas_to_file(
    personas: Dict[str, Any],
    exclude_names: Iterable[str],
    file_path_override: Optional[str] = None,
) -> None:
    """Save user personas to the JSON file.

    `exclude_names` MUST be the set of system-persona names (see
    `ChatSystem.system_persona_names`). System personas live in the same
    in-memory dict as user personas but are sourced from `system_personas.json`
    — writing them into the user file corrupts it: the next load injects them
    twice (once from each file) and any persona dropped by load-time validation
    gets permanently erased when this function next runs. Filtering here is the
    single chokepoint that prevents both.
    """
    save_file = file_path_override or _get_persona_save_file_path()

    # Ensure the directory exists
    save_dir = os.path.dirname(save_file)
    if save_dir:
        os.makedirs(save_dir, exist_ok=True)

    save_data: Dict[str, Any]
    try:
        with open(save_file, 'r') as file:
            # Handle empty file case
            content: str = file.read()
            if not content:
                save_data = {"personas": [], "models": {}}
            else:
                save_data = json.loads(content)
    except (FileNotFoundError, json.JSONDecodeError):
        # If file doesn't exist or is corrupt, start with a default structure
        save_data = {"personas": [], "models": {}}

    excluded = set(exclude_names)
    user_personas = {name: p for name, p in personas.items() if name not in excluded}
    persona_dict: List[Dict[str, Any]] = to_dict(user_personas)
    save_data['personas'] = persona_dict

    write_json_atomic(save_file, save_data)
    logger.debug(f"Updated persona save to {save_file}.")


def _overridden_keys(persona: Any) -> Dict[str, Any]:
    """Optional keys written only when set, so an unset persona keeps
    following the global default rather than freezing today's value, and old
    save files round-trip to the same on-disk shape. DP-428 max_tool_calls ·
    DP-491 LTM recall knobs · DP-255 Hindsight retain-tuning knobs · DP-567
    skills."""
    candidates = {
        "max_tool_calls": persona.get_max_tool_calls(),
        "ltm_max_items": persona.get_ltm_max_items(),
        "ltm_max_tokens": persona.get_ltm_max_tokens(),
        "ltm_budget": persona.get_ltm_budget(),
        "retain_mission": persona.get_retain_mission(),
        "reflect_mission": persona.get_reflect_mission(),
        "observations_mission": persona.get_observations_mission(),
        "enable_observations": persona.get_enable_observations(),
        "disposition": persona.get_disposition(),
        "skills": persona.get_skills() or None,
    }
    return {k: v for k, v in candidates.items() if v is not None}


def to_dict(personas: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Convert a dictionary of Persona objects to a list of dictionaries for JSON serialization.

    Generation params live under a nested `params` block — see
    src/generation_params.py. The flat temperature/top_p/top_k/token_limit keys
    are neither written nor read (DP-221 retired the flat-key load fallback).
    """
    persona_list: List[Dict[str, Any]] = []
    for persona_name, persona in personas.items():
        persona_json: Dict[str, Any] = {
            "name": persona.get_name(),
            "prompt": persona.get_prompt(),
            "model_name": persona.get_raw_model_name(),  # keep the "default" sentinel intact, not the resolved id
            "history_messages": persona.get_base_history_messages(),  # Save the base value, not the dynamic one
            "params": persona.get_generation_params().to_dict(),
            "display_name_in_chat": persona.should_display_name_in_chat(),
            "execution_mode": persona.get_execution_mode().name,
            "enabled_tools": persona.get_enabled_tools(),
            "memory_mode": persona.get_memory_mode().name,
            "service_bindings": persona.get_service_bindings(),
            "include_ambient_memory": persona.get_include_ambient_memory(),
            "thinking_level": persona.get_thinking_level(),
            "long_term_memory": persona.get_long_term_memory(),
            "max_context_tokens": persona.get_max_context_tokens(),
            "tool_policy": persona.get_tool_policy().to_dict(),
            "meta_visible": persona.get_meta_visible(),
            "inject_timestamp": persona.get_inject_timestamp(),
        }
        # DP-277: explicit_overrides persists as a TOP-LEVEL persona key, not
        # inside tool_policy (ToolPolicy.to_dict omits it so the generic dict
        # callers can PATCH never carries the kill switch). Written only when
        # non-empty so untouched personas keep their on-disk shape.
        if persona.get_explicit_overrides():
            persona_json["explicit_overrides"] = persona.get_explicit_overrides()
        persona_json.update(_overridden_keys(persona))
        # DP-330: written whenever the field was DECLARED, including as an
        # explicit `[]`. Keying off truthiness instead erased the shipped
        # `"origin_allowlist": []` from a persona the operator had not filled
        # in yet — the one in-file hint that the knob exists — on the first
        # mutating dev command. A persona that never carried the key still
        # round-trips to the exact shape it loaded with.
        # The value comes from `get_origin_allowlist_for_persist`, not
        # `get_origin_allowlist`: a fail-closed persona must reload fail-closed.
        # The normalized list omits entries that could not be stringified, so
        # writing it turned `[null]` / `{"guild": "x"}` into `[]` — and `[]`
        # means UNRESTRICTED. The persona was unreachable in memory and wide
        # open after the next restart, with one `set temp 0.8` enough to
        # trigger the rewrite.
        if persona.origin_allowlist_is_declared():
            persona_json["origin_allowlist"] = persona.get_origin_allowlist_for_persist()
        persona_list.append(persona_json)
    return persona_list


def _resolve_explicit_overrides(entry: Dict[str, Any]) -> List[str]:
    """DP-277: the top-level `explicit_overrides` persona key is canonical.

    Legacy save files carried the overrides INSIDE the tool_policy dict;
    ToolPolicy.from_dict now ignores that location (it is the caller-supplied
    kill switch), so this migrates the saved value into the gated field
    instead of dropping it — a persona relying on a grandfathered override
    must not quarantine on the next restart. Returns [] when absent."""
    overrides = entry.get("explicit_overrides")
    if overrides is None:
        policy_data = entry.get("tool_policy")
        if isinstance(policy_data, dict):
            overrides = policy_data.get("explicit_overrides")
    return list(overrides) if overrides else []


def _load_tool_policy(entry: Dict[str, Any], label: str) -> Tuple[ToolPolicy, bool]:
    """The entry's tool policy in DP-497 terms (`policy_migration`), with
    each migrated tool logged against the persona. Returns `(policy,
    needs_save)`; the caller persists the entries that need it."""
    policy, changes, needs_save = resolve_stored_policy(entry, get_all_tool_definitions())
    for change in changes:
        logger.warning(f"{label} tool policy migrated (DP-497): {change}")
    return policy, needs_save


def _persist_migrated_policies(
    file_path: Any, persona_data: Dict[str, Any],
    migrated: List[Tuple[Dict[str, Any], ToolPolicy, List[str]]],
) -> None:
    """Write each migrated persona's policy back into the save file, in
    place: only `tool_policy` / `enabled_tools` (and an `explicit_overrides`
    the old file kept inside `tool_policy`) change, so an entry the loader
    skipped, or a key it does not know, survives. A failed write is logged
    and the migration simply runs again on the next load -- it is
    idempotent over the same stored data (DP-497).

    A file under `CONFIG_DIR` is a shipped template (it seeds the save file,
    and tests load it directly), never a save file: it is migrated in memory
    only, so loading it can never rewrite the repo's own config."""
    try:
        Path(file_path).resolve().relative_to(Path(global_config.CONFIG_DIR).resolve())
        logger.info(f"Not saving migrated tool policies to shipped template '{file_path}'.")
        return
    except ValueError:
        pass
    for entry, policy, overrides in migrated:
        entry["tool_policy"] = policy.to_dict()
        entry["enabled_tools"] = sorted(set(policy.allow + policy.ask))
        if overrides and "explicit_overrides" not in entry:
            entry["explicit_overrides"] = overrides
    try:
        write_json_atomic(file_path, persona_data)
        logger.warning(
            f"Saved {len(migrated)} migrated tool policy(ies) to '{file_path}' (DP-497)."
        )
    except Exception as e:
        logger.error(f"Could not save migrated tool policies to '{file_path}': {e}")


def _resolve_params_kwargs(entry: Dict[str, Any]) -> Dict[str, Any]:
    """Map a persona JSON entry's nested `params` block to Persona() kwargs.

    `max_tokens` inside the block carries the response token limit. A file with
    no `params` block loads with default generation params.
    """
    params = entry.get("params")
    return {"params": params if isinstance(params, dict) else None}


def load_personas_from_file(file_path_override: Optional[str] = None) -> Optional[Dict[str, Any]]:
    """
    Load personas from a JSON-formatted file into a dictionary of Persona objects.

    Auto-Seeding Logic:
    If the target persistent file (in /data) does not exist, this function will
    attempt to seed it by copying the default configuration from the application
    code (in /config). This ensures the bot starts with 'Factory Defaults' on
    a fresh deployment.
    """
    from src.persona import Persona

    file_path = file_path_override or _get_persona_save_file_path()

    # --- AUTO-SEEDING LOGIC ---
    # Only seed from defaults when using the standard path, not an explicit override.
    if not os.path.exists(file_path):
        if file_path_override:
            logger.warning(f"File '{file_path}' does not exist.")
            return None
        default_file = os.path.join(global_config.CONFIG_DIR, 'default_personas.json')
        if os.path.exists(default_file):
            logger.info(f"Auto-seeding personas from {default_file} to {file_path}")
            os.makedirs(os.path.dirname(file_path), exist_ok=True)
            shutil.copy(default_file, file_path)
        else:
            logger.warning(f"File '{file_path}' does not exist and no default_personas.json found to seed.")
            return None

    try:
        with open(file_path, "r") as file:
            content = file.read()
            if not content:
                logger.warning(f"File '{file_path}' is empty.")
                return {}  # Return an empty dict if file is empty
            persona_data: Dict[str, Any] = json.loads(content)

        personas: Dict[str, Persona] = {}
        migrated: List[Tuple[Dict[str, Any], ToolPolicy, List[str]]] = []
        for new_persona in persona_data.get('personas', []):
            name: Optional[str] = new_persona.get("name")
            if not name:
                logger.warning(f"Skipping malformed persona entry (missing name) in '{file_path}'.")
                continue

            # --- Composition Validation ---
            temp_policy, needs_save = _load_tool_policy(new_persona, f"Persona '{name}'")
            explicit_overrides = _resolve_explicit_overrides(new_persona)
            temp_policy.explicit_overrides = explicit_overrides
            if needs_save:
                migrated.append((new_persona, temp_policy, explicit_overrides))

            # DP-128: a persona that fails composition validation is no longer
            # dropped — it loads *quarantined* (security_block_reasons set) so it
            # stays selectable/editable and the operator can fix its tools live
            # (`set tools` / web tools modal). Generation is refused downstream
            # until a live edit re-validates clean.
            validation_errors = validate_policy_composition(temp_policy)
            if validation_errors:
                for err in validation_errors:
                    logger.critical(f"Persona '{name}' security violation: {err}")
                logger.warning(f"Quarantining persona '{name}' (loaded but generation blocked until fixed).")

            personas[name] = Persona(
                persona_name=name,
                # DP-555: a hand-added entry with no model gets the new-persona default
                model_name=new_persona.get("model_name") or global_config.DEFAULT_NEW_PERSONA_MODEL,
                prompt=new_persona.get("prompt"),
                history_messages=new_persona.get("history_messages"),
                display_name_in_chat=new_persona.get("display_name_in_chat", False),
                execution_mode=new_persona.get("execution_mode"),
                enabled_tools=new_persona.get("enabled_tools", []),
                memory_mode=new_persona.get("memory_mode"),
                service_bindings=new_persona.get("service_bindings"),
                include_ambient_memory=new_persona.get("include_ambient_memory", True),
                thinking_level=new_persona.get("thinking_level"),
                long_term_memory=new_persona.get("long_term_memory", True),
                max_context_tokens=new_persona.get("max_context_tokens"),
                max_tool_calls=new_persona.get("max_tool_calls"),
                ltm_max_items=new_persona.get("ltm_max_items"),
                ltm_max_tokens=new_persona.get("ltm_max_tokens"),
                ltm_budget=new_persona.get("ltm_budget"),
                skills=new_persona.get("skills"),
                tool_policy=temp_policy,
                explicit_overrides=explicit_overrides,
                meta_visible=new_persona.get("meta_visible", False),
                ingest_bank=new_persona.get("ingest_bank"),
                security_block_reasons=validation_errors,
                inject_timestamp=new_persona.get("inject_timestamp", True),
                retain_mission=new_persona.get("retain_mission"),
                reflect_mission=new_persona.get("reflect_mission"),
                observations_mission=new_persona.get("observations_mission"),
                enable_observations=new_persona.get("enable_observations"),
                disposition=new_persona.get("disposition"),
                origin_allowlist=new_persona.get("origin_allowlist"),
                **_resolve_params_kwargs(new_persona),
            )

        if migrated:
            _persist_migrated_policies(file_path, persona_data, migrated)
        return personas

    except json.JSONDecodeError as e:
        logger.error(f"Corrupt JSON in file '{file_path}': {str(e)}")
        return None
    except Exception as e:
        logger.error(f"Critical error loading personas from '{file_path}': {e}", exc_info=True)
        return None


def load_system_personas_from_file() -> Dict[str, Any]:
    """
    Load system personas from the dedicated system configuration file.
    These are infrastructure agents required for bot functionality.
    """
    from src.persona import Persona

    file_path = global_config.SYSTEM_PERSONA_FILE
    if not os.path.exists(file_path):
        logger.error(f"System persona file not found at '{file_path}'. Bot functionality may be degraded.")
        return {}

    try:
        with open(file_path, "r") as file:
            content = file.read()
            if not content:
                return {}
            data = json.loads(content)

        persona_list = data if isinstance(data, list) else data.get('personas', [])

        personas: Dict[str, Persona] = {}

        for new_persona in persona_list:
            name: Optional[str] = new_persona.get("name")
            if not name:
                continue

            # --- Composition Validation ---
            # System personas ship in the image and are never saved, so a
            # migration here (DP-497) is in memory only; the shipped file
            # carries current policies, so it is a no-op there.
            temp_policy, _ = _load_tool_policy(new_persona, f"System persona '{name}'")
            explicit_overrides = _resolve_explicit_overrides(new_persona)
            temp_policy.explicit_overrides = explicit_overrides

            # DP-128: quarantine instead of drop (see the user-persona path above).
            validation_errors = validate_policy_composition(temp_policy)
            if validation_errors:
                for err in validation_errors:
                    logger.critical(f"System Persona '{name}' security violation: {err}")
                logger.warning(f"Quarantining system persona '{name}' (loaded but generation blocked until fixed).")

            params_kwargs = _resolve_params_kwargs(new_persona)
            personas[name] = Persona(
                persona_name=name,
                model_name=new_persona.get("model_name", "local"),
                prompt=new_persona.get("prompt", ""),
                history_messages=new_persona.get("history_messages", 0),
                display_name_in_chat=new_persona.get("display_name_in_chat", False),
                execution_mode=new_persona.get("execution_mode"),
                enabled_tools=new_persona.get("enabled_tools", []),
                memory_mode=new_persona.get("memory_mode", "TICKET_ISOLATED"),
                service_bindings=new_persona.get("service_bindings"),
                include_ambient_memory=new_persona.get("include_ambient_memory", True),
                thinking_level=new_persona.get("thinking_level"),
                long_term_memory=new_persona.get("long_term_memory", True),
                max_context_tokens=new_persona.get("max_context_tokens"),
                max_tool_calls=new_persona.get("max_tool_calls"),
                ltm_max_items=new_persona.get("ltm_max_items"),
                ltm_max_tokens=new_persona.get("ltm_max_tokens"),
                ltm_budget=new_persona.get("ltm_budget"),
                skills=new_persona.get("skills"),
                tool_policy=temp_policy,
                explicit_overrides=explicit_overrides,
                meta_visible=new_persona.get("meta_visible", False),
                ingest_bank=new_persona.get("ingest_bank"),
                security_block_reasons=validation_errors,
                inject_timestamp=new_persona.get("inject_timestamp", False),
                retain_mission=new_persona.get("retain_mission"),
                reflect_mission=new_persona.get("reflect_mission"),
                observations_mission=new_persona.get("observations_mission"),
                enable_observations=new_persona.get("enable_observations"),
                disposition=new_persona.get("disposition"),
                origin_allowlist=new_persona.get("origin_allowlist"),
                **params_kwargs,
            )

        return personas

    except json.JSONDecodeError as e:
        logger.error(f"Corrupt JSON in system persona file '{file_path}': {str(e)}")
        return {}
    except Exception as e:
        logger.error(f"Critical error loading system personas: {e}", exc_info=True)
        return {}
