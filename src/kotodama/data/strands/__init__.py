"""Data builders for strands training (``kotodama.training.strands_train``).

- ``plain_mix``: a plain token stream with a training stream's source mix, minus some sources.
- ``dealt``: ordinary documents dealt across K strands, plus the same documents as one stream.
- ``permute``: a copy of a shared-text episode source with each episode's strand rows in a random order.
- ``diets``: per-strand diets with planted facts, and the aware / front episodes that read them.

Each runs as ``python -m kotodama.data.strands.<name>``. Episode shards are the format of
``kotodama.training.strands_episodes``. Machine-specific inputs come from a flag or, failing that, from an
environment variable that ``site.env`` sets (``tools/run_py.sh`` loads it).
"""

from __future__ import annotations

import os
from typing import Optional


def path_from_env(value: Optional[str], env: str, flag: str) -> str:
    """``value`` when given, else the environment variable ``env``. Raises SystemExit naming both when neither is
    set."""
    if value:
        return value
    v = os.environ.get(env, "")
    if not v:
        raise SystemExit(f"{flag} is not given and {env} is not set (set it in site.env, or pass {flag})")
    return v
