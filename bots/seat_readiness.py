"""Can this seat answer a turn at all? Asked BEFORE a DM is admitted, not after it fails.

A seat with no ``model`` block — or one naming a provider it holds no key for — still accepts a
dispatched DM today: the message is admitted, the turn starts, the provider refuses, and the failure
copy (``"Your request was not processed. Send it again"``, ``agent/turn_failure_copy.py``) is written
into the TARGET seat's store as an assistant row. The sender is then reading an instruction where a
failure should be, and the store contains a row claiming that seat answered. ``producer`` sat in that
state for days and swallowed a real request twice before anyone noticed.

So readiness is configuration, not history: two assistant rows from last week prove a seat answered
once, not that it can answer the message in flight. This module answers from ``config.yaml`` + ``.env``
and never from message rows.

Three deliberate choices, each of which is the difference between a preflight and a nuisance:

* **The key map is the platform's, not a copy.** ``hermes_cli.provider_catalog`` already knows every
  provider's ``auth_type`` and ``api_key_env_vars``; a second hand-maintained table is a second thing
  to drift, and it drifts silently in the direction that refuses good mail.
* **The ``model:`` block is scanned at exactly two spaces.** An alias entry
  (``model.aliases.NAME.provider: custom``) nests deeper and describes a *different* provider than
  ``model.provider``; letting it answer here is a trap that already produced a false "ready" once.
* **A provider that authenticates by sign-in is not refused.** ``oauth_*`` / ``external_process``
  providers hold a grant in the credential pool rather than an env var, and this module does not
  re-implement the pool. Refusing because an env var is absent would block a seat that works, and a
  preflight that blocks good mail is worse than the bug it guards. Those seats pass here; the turn
  itself is still the authority on their credentials.

Reading fails open on an unexpected error, for the same reason: a readiness check that cannot run must
not silently become "refuse everything".
"""

from __future__ import annotations

import logging
import os
import re
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)

#: The provider names this box's operator monitor (``seat-provider-readiness.py``) also uses, kept
#: only as a fallback for when the catalog cannot be imported. The catalog is the authority; this
#: table exists so an import failure degrades to the operator's known-good vocabulary instead of
#: silently passing every seat.
_FALLBACK_KEYS = {
    "ollama-cloud": "OLLAMA_API_KEY",
    "anthropic": "ANTHROPIC_API_KEY",
    "openai": "OPENAI_API_KEY",
    "openai-api": "OPENAI_API_KEY",
    "deepseek": "DEEPSEEK_API_KEY",
    "openrouter": "OPENROUTER_API_KEY",
    "groq": "GROQ_API_KEY",
    "mistral": "MISTRAL_API_KEY",
    "xai": "XAI_API_KEY",
    "google": "GOOGLE_API_KEY",
    "gemini": "GEMINI_API_KEY",
}

#: Auth types whose credential is a sign-in grant, not an env var (mirrors
#: ``hermes_cli/provider_catalog._ACCOUNTS_AUTH_TYPES``).
_SIGN_IN_AUTH = frozenset({"oauth_device_code", "oauth_external", "oauth_minimax", "external_process"})


def shared_root(home: os.PathLike | str) -> Optional[Path]:
    """The shared profile root above ``home``, when ``home`` is a named profile.

    ``<root>/profiles/<name>`` is the only layout that inherits the root ``.env``; the root profile
    itself has no parent to inherit from and returns None.
    """
    p = Path(home)
    if p.parent.name == "profiles":
        return p.parent.parent
    return None


def model_block(config_text: str) -> tuple[Optional[str], Optional[str]]:
    """``(model.default, model.provider)`` from a config.yaml body, or ``(None, None)``.

    A line scan, not YAML: this runs in the delivery runner, which must stay importable before the
    Hermes dependency layer is activated, and PyYAML is not part of that layer. Scoped to the
    top-level ``model:`` block so no other block can answer for it.
    """
    default = provider = None
    in_model = False
    for line in config_text.splitlines():
        if re.match(r"^model:\s*$", line):
            in_model = True
            continue
        if in_model and re.match(r"^\S", line):
            break  # next top-level key
        if in_model:
            # exactly two spaces: an alias entry nests deeper and names a different provider
            m = re.match(r"^  default:\s*(\S+)", line)
            if m:
                default = _unquote(m.group(1))
            m = re.match(r"^  provider:\s*(\S+)", line)
            if m:
                provider = _unquote(m.group(1))
    return default, provider


def _unquote(value: str) -> str:
    return value.strip().strip("'\"")


def _read(path: os.PathLike | str) -> Optional[str]:
    """File text, or None when it cannot be read (absent, unreadable, or not a file)."""
    try:
        with open(path, encoding="utf-8", errors="replace") as fh:
            return fh.read()
    except OSError:
        return None


def env_has(env_path: os.PathLike | str, names: tuple[str, ...]) -> bool:
    """True iff any of ``names`` is set to a non-empty value in this ``.env``."""
    text = _read(env_path)
    if text is None:
        return False
    wanted = set(names)
    for line in text.splitlines():
        s = line.strip()
        if not s or s.startswith("#") or "=" not in s:
            continue
        key, _, value = s.partition("=")
        if key.strip() in wanted and value.strip().strip("'\""):
            return True
    return False


def provider_credentials(provider: str) -> tuple[tuple[str, ...], str, bool]:
    """``(key env vars, auth type, known)`` for ``provider``, from the platform catalog.

    ``known`` is False when the catalog does not carry the provider at all, which is a real finding:
    a ``model.provider`` naming something that does not exist can never answer.
    """
    try:
        from hermes_cli.provider_catalog import provider_catalog_by_slug

        descriptor = provider_catalog_by_slug().get(provider.strip().lower())
        if descriptor is not None:
            return tuple(descriptor.api_key_env_vars or ()), descriptor.auth_type, True
        return (), "unknown", False
    except Exception:  # pragma: no cover - degraded path, exercised by monkeypatching the import
        logger.debug("provider catalog unavailable; falling back to the operator key table", exc_info=True)
        key = _FALLBACK_KEYS.get(provider.strip().lower())
        return ((key,) if key else ()), "api_key", key is not None


def unready_reason(home: os.PathLike | str, *, root: os.PathLike | str | None = None) -> Optional[str]:
    """Why this seat cannot answer right now, or None when it can (or when it cannot be decided).

    ``root`` defaults to the layout's own parent (``<root>/profiles/<seat>``), never to
    ``$HERMES_HOME`` — a runner started by a seat has that seat's home in its environment, so reading
    the root from the environment would check the sender's config against the target's key set.
    """
    home_path = Path(home)
    cfg = home_path / "config.yaml"
    text = _read(cfg)
    if text is None:
        return f"no readable config.yaml at {cfg}"
    default, provider = model_block(text)
    if not default:
        return "config.yaml sets no model.default"
    if not provider:
        return f"config.yaml sets model.default={default} but no model.provider"
    env_names, auth_type, known = provider_credentials(provider)
    if not known:
        return f"model.provider={provider!r} is not a known provider"
    if auth_type in _SIGN_IN_AUTH:
        # A sign-in provider's grant lives in the credential pool; absence of an env var proves
        # nothing, and refusing here would block a seat that works.
        return None
    if not env_names:
        return f"model.provider={provider!r} has no key variable the platform knows"
    seat_env = home_path / ".env"
    if env_has(seat_env, env_names):
        return None
    shared = Path(root) if root is not None else shared_root(home_path)
    if shared is not None and Path(home_path).resolve() != Path(shared).resolve():
        # A named seat may legitimately inherit the root env; the root profile has nothing above it.
        if env_has(Path(shared) / ".env", env_names):
            return None
    inherited = f" or {Path(shared) / '.env'}" if shared is not None else ""
    return (f"model.provider={provider!r} needs {' or '.join(env_names)} in {seat_env}"
            f"{inherited}, and neither sets it")


def seat_label(home: os.PathLike | str) -> str:
    """The seat's name as a sender would say it (``<root>`` itself is the default seat)."""
    p = Path(home)
    return p.name if p.parent.name == "profiles" else "default"


def refusal(home: os.PathLike | str, reason: str, *, evidence_file: str | None = None) -> dict:
    """The payload a refused sender reads: which seat, why, and that nothing was consumed.

    ``status: failed`` and ``reason: seat_unready`` are the codes a caller branches on; ``error`` is
    the one sentence a human reads. ``evidence_file`` names the retained payload so a retry after the
    seat is fixed re-sends the same bytes instead of asking the sender to retype them.
    """
    seat = seat_label(home)
    payload = {
        "status": "failed",
        "reason": "seat_unready",
        "seat": seat,
        "error": f"{seat}: {reason}",
        "detail": ("Nothing was sent and nothing was written to that seat's store. The payload is "
                   "retained; resend it once the seat can answer."),
    }
    if evidence_file:
        payload["evidence_file"] = evidence_file
    return payload
