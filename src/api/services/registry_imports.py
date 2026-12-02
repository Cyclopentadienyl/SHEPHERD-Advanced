"""
Imports into the results registry: an Apply of the registry waits while one writes
==================================================================================
The review of `88bbccd` (JS-1, 2026-12-01). An import that writes a version into
the results registry (Datasets › Evaluation data's **Import**,
`src.webui.components.evaluation_import`) is registered here while it prepares
and commits (`importing`), under the registry as it reads now: inside the
import's one reading of the saved settings, the registry it writes into. An
Apply of the registry then waits while it writes (`import_reason`, the
``"imports"`` gate of `settings_store.APPLY_GATES`, answered by
`src.api.services.data_locations`), saying "a version is being imported into the
results registry", so it is never answered applied while the version lands in
the registry it replaced. Once registered, the import asks the job runner, under
the lock every Apply writes under, whether its reading is still in effect
(`TrainingManager.reading_refusal`): an Apply that came first has it bound again,
and one that comes after waits for it.

**The gate is the registry's only** (2026-12-02): an Apply of any other folder
never waits for an import. Until then this hold lived in the browser receiver
(`src.api.services.uploads`), under its ``"uploads"`` gate, which named no
folder, so an Apply of the source files folder waited for an import into the
registry too. The owner's rule of 2026-12-01 retired that receiver (the
client sees only the web interface, and every dataset and model exists only on
the server); this hold, which a server-side import needs, moved here.

**What the process keeps** is the registry each open import writes into, in
memory, under a key of its own: an import ends with its process, and so does
what it holds off.

Module: src/api/services/registry_imports.py
"""
from __future__ import annotations

import threading
import uuid
from contextlib import contextmanager
from pathlib import Path
from typing import Dict, Iterator, Mapping, Optional

from src.config import server_settings
from src.config.deployment_settings import KEY_REGISTRY

__all__ = ["import_reason", "importing"]

#: The imports writing now, each under a key of its own, with the registry it
#: writes into; guarded by `_lock`.
_lock = threading.Lock()
_open: Dict[str, Path] = {}


def import_reason(root: Path) -> Optional[str]:
    """**Why an Apply of the registry `root` waits now**: a version is being
    imported into it (`importing`; a clause, in Apply's words), or None. The
    ``"imports"`` gate's answer (`data_locations`, `settings_store.APPLY_GATES`)."""
    root = Path(root)
    with _lock:
        writing = any(where == root for where in _open.values())
    if not writing:
        return None
    return f"a version is being imported into {server_settings.FIELD_NAMES[KEY_REGISTRY]}"


@contextmanager
def importing(environ: Optional[Mapping[str, str]] = None) -> Iterator[None]:
    """**An import writing a version into the results registry**, registered
    while the block runs (module docstring): an Apply of that registry waits,
    saying so (`import_reason`). The registry is the one in effect as read now,
    inside the import's one reading of the saved settings: the one it writes
    into. No registry set: nothing is registered (the import is refused for it
    anyway)."""
    registry = server_settings.cohort_registry(environ)
    if not registry.available:
        yield
        return
    key = uuid.uuid4().hex
    with _lock:
        _open[key] = Path(registry.value)
    try:
        yield
    finally:
        with _lock:
            _open.pop(key, None)
