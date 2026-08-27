"""Optional `config.json` loader.

Every backend in `sampler.py` reads its key from the environment. This module is
the one place that puts keys *into* the environment from a file, so the backends
stay unchanged and a run works either way:

    export OPENAI_API_KEY=sk-...        # environment
    {"openai_api_key": "sk-..."}        # config.json

`config.json` wins when both are set, because it is the file you edited on
purpose. Which source supplied each key is printed, so that precedence is never
a silent surprise.

**`config.json` holds live credentials and must never be committed.** It is in
`.gitignore`; `config.example.json` is the committed template.
"""

from __future__ import annotations

import json
import os
from typing import Dict, Optional

DEFAULT_PATH = "config.json"

# config.json field -> environment variable the backend actually reads.
KEY_FIELDS = {
    "anthropic_api_key": "ANTHROPIC_API_KEY",
    "openai_api_key": "OPENAI_API_KEY",
    "gemini_api_key": "GEMINI_API_KEY",
}


def _is_real(value: object) -> bool:
    """A field counts as set only if it looks like a key rather than a
    placeholder left over from the template."""
    if not isinstance(value, str):
        return False
    text = value.strip()
    if not text:
        return False
    # Template markers: "<paste ...>", "PASTE_YOUR_KEY_HERE", "sk-..."
    return not (text.startswith("<") or text.upper().startswith("PASTE") or text == "sk-...")


def mask(key: str) -> str:
    """Last four characters only -- enough to confirm *which* key loaded,
    never enough to leak it into notebook output or a shared log."""
    text = key.strip()
    return "*" * 6 + text[-4:] if len(text) > 4 else "*" * 6


def load_config(path: str = DEFAULT_PATH, verbose: bool = True) -> Dict:
    """Read `path`, export any keys it holds into `os.environ`, return the
    parsed config (empty dict if the file does not exist).

    Missing file is not an error: the mock backend needs no key, and the
    environment-variable path stays valid.
    """
    if not os.path.exists(path):
        if verbose:
            print(
                "no {} found -- falling back to environment variables.".format(path)
            )
        return {}

    try:
        with open(path) as handle:
            config = json.load(handle)
    except json.JSONDecodeError as exc:
        raise SystemExit(
            "{} is not valid JSON: {}\n"
            "A trailing comma or an unquoted key is the usual cause.".format(path, exc)
        )

    if not isinstance(config, dict):
        raise SystemExit("{} must contain a JSON object.".format(path))

    for field, env_var in KEY_FIELDS.items():
        value = config.get(field)
        if not _is_real(value):
            continue
        already = os.environ.get(env_var)
        os.environ[env_var] = value.strip()
        if verbose:
            note = " (overriding the environment)" if already else ""
            print("{}: loaded from {} [{}]{}".format(env_var, path, mask(value), note))

    return config


def model_for(config: Dict, backend: str) -> Optional[str]:
    """Default model name for `backend` from the config's `models` block, if any.

    Precedence is --model > config.json > the built-in default in run.py.
    """
    models = config.get("models")
    if not isinstance(models, dict):
        return None
    name = models.get(backend)
    return name.strip() if isinstance(name, str) and name.strip() else None
