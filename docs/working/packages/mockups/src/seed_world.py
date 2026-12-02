#!/usr/bin/env python3
"""
The mockups' world: a workspace built from four kept source files, and three models in it
==========================================================================================
Under ``<data>`` (the folders `run_service.sh` sets): the four test source files
(`tests/fixtures/sources`) acquired into ``sources/`` by the real acquisition, the
workspace ``workspaces/demo`` built from them by the real build (as the Datasets states'
world builds one, `tests/fixtures/datasets_states.build_world`), so the Workspaces view
lists a workspace whose export can carry its source files; then three runs in it, written
as the family graph's test world writes them (`tests/fixtures/family_world.py`):
checkpoint files whose model records the record writer builds, filed where the server's
list finds them, so the Models page lists them through its own listing and family view.
Nothing is trained. The chain: a base, a disease fine-tune of its ``model-03.pt``, and a
disease fine-tune of that one's ``last.pt``.

Usage (the repository's Python):
    python seed_world.py <data>
"""
from __future__ import annotations

import os
import shutil
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[5]  # docs/working/packages/mockups/src/
sys.path.insert(0, str(REPO))

from src.utils.checkpoint_io import write_checkpoint  # noqa: E402
from src.utils.fingerprint import file_sha256  # noqa: E402
from tests.unit import test_task_first_selection as bundles  # noqa: E402

BASE = "20261128-101500_base_ab12cd"
FT1 = "20261129-091000_disease_cd34ef"
FT2 = "20261130-142000_disease-tuned_ef56ab"


def _put(ws: Path, run: str, name: str, payload: dict, stamp: float) -> str:
    path = ws / "runs" / "gatv2" / run / "checkpoints" / name
    path.parent.mkdir(parents=True, exist_ok=True)
    sha = write_checkpoint(payload, path)
    os.utime(path, (stamp, stamp))
    return sha


def build_demo(data: Path) -> Path:
    """The four source files acquired, and the workspace ``demo`` built from them."""
    from src.evaluation.workspace_check import verify_workspace
    from src.kg import source_store
    from src.kg.acquire import AcquireItem, acquire
    from src.kg.workspace import SampleBudget
    from src.kg.workspace_build import SourceInput, WorkspaceBuildRequest, build_workspace
    from src.ontology.download import DestinationPolicy
    from tests.fixtures.datasets_states import SOURCE_FILES, SOURCE_FIXTURE

    store, picked = data / "sources", data / "picked"
    for folder in (store, picked, data / "workspaces"):
        folder.mkdir(parents=True, exist_ok=True)
    for name in SOURCE_FILES.values():
        shutil.copyfile(SOURCE_FIXTURE / name, picked / name)
    acquire(store, [AcquireItem(role=role, method="server_file", path=picked / name)
                    for role, name in SOURCE_FILES.items()],
            job_id="sources-20261127-081500-abcdef", policy=DestinationPolicy())
    shutil.rmtree(picked)
    digests = {entry.role: entry.sha256 for entry in source_store.list_store(store)}
    paths = {role: source_store.resolve(store, role, sha) for role, sha in digests.items()}
    target = data / "workspaces" / "demo"
    build_workspace(WorkspaceBuildRequest(
        target=target, sources={role: SourceInput(paths[role], digests[role]) for role in SOURCE_FILES},
        feature_dim=64, samples=SampleBudget(num_train=200, num_val=50, val_disease_fraction=0.2,
                                             seed=42)), verify=verify_workspace)
    return target


def main() -> None:
    ws = build_demo(Path(sys.argv[1]))
    meta = {"checkpoint_kind": "weights",
            "training_input_digests": {"split_manifest": file_sha256(ws / "split_manifest.json")}}
    t0 = time.mktime((2026, 11, 28, 10, 40, 0, 0, 0, -1))
    shas = {}
    for index, name in enumerate(("model-03.pt", "model-05.pt", "last.pt")):
        payload = bundles._record_payload(logs={"val_lp_accuracy": 0.71 + index / 50}, family_id=BASE)
        payload["operation"] = "new"
        shas[(BASE, name)] = _put(ws, BASE, name, {**payload, **meta, "epoch": 3 + 2 * index},
                                  t0 + index * 600)
    chain = ((FT1, BASE, "model-03.pt", ("model-04.pt", "last.pt"), 86400),
             (FT2, FT1, "last.pt", ("model-02.pt", "last.pt"), 2 * 86400 + 4 * 3600))
    for run, parent, parent_file, files, later in chain:
        for index, name in enumerate(files):
            named = {"sha256": shas[(parent, parent_file)], "run": parent}
            payload = bundles._record_payload("disease", logs={"val_pooled_mrr": 0.38 + index / 40},
                                              parent=named, family_id=BASE)
            payload["operation"] = "finetune"
            payload["weight_transfer"] = {"parts": {"input": "trainable", "encoder": "trainable",
                                                    "lp_head": "trainable", "task_head": "trainable"}}
            shas[(run, name)] = _put(ws, run, name, {**payload, **meta, "epoch": 4 + 2 * index},
                                     t0 + later + index * 600)
    for (run, name), sha in shas.items():
        print(run, name, sha[:12])


if __name__ == "__main__":
    main()
