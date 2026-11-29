"""
The whole check of a workspace, as its consumers make it
========================================================
`verify_workspace` reads each file of a sampled workspace once, through the
shared readers, and checks every binding a graph consumer checks: the
manifest, `kg.json` as serving checks it, the graph tensors, both generated
cohorts as training and measurement check them, and the dataset record
(contract M2.1, M3b).

**Moved, unchanged, from the deployment probe** (the Datasets round,
2026-11-29; INTERFACE_SPEC §2.8, C15). It was the only full workspace check,
and it sat in `scripts/probe_deployment.py`, where `src` may not import it.
A build (`src.kg.workspace_build.build_workspace`) runs it on its staging
directory before it publishes anything, so a published workspace is one its
consumers accept; the probe imports it from here. It lives in
`src.evaluation` because it needs `src.evaluation.cohort`, which sits above
`src.kg`: the build is handed it as its `verify` callable.

Module: src/evaluation/workspace_check.py
"""
from __future__ import annotations

from pathlib import Path

__all__ = ["verify_workspace"]


def verify_workspace(directory: Path):
    """The workspace checks a graph consumer makes, from one read of each file.

    Contract M2.1: the manifest, `kg.json`, the graph tensors and both generated
    cohorts are each read once through the shared readers, and the read-form
    verifiers compare those reads with that one manifest reading — `kg.json` as
    serving checks it (`verify_graph_source_read`, on the identity of the bytes
    the graph was parsed from) and the cohorts as training and measurement check
    them (`verify_cohort_reads`). The dataset record is read once and checked
    against the same manifest reading and graph (`verify_dataset_record`,
    contract M3b). Nothing is hashed by path. Returns the manifest-bound digests
    of the four graph roles, the verified cohorts, the digest of each file as
    these reads returned it, by file name, and the verified dataset record.
    """
    from src.evaluation.cohort import GENERATED_SPLITS, resolve_cohort, verify_cohort_reads
    from src.kg.artifacts import (
        GRAPH_ARTIFACTS,
        read_split_manifest,
        verify_dataset_record,
        verify_graph_source_read,
    )
    from src.kg.graph import KnowledgeGraph
    from src.kg.storage.file_storage import read_graph_artifacts, read_samples

    for split in GENERATED_SPLITS:
        resolve_cohort(directory, split)
    manifest = read_split_manifest(directory)
    kg_path = directory / GRAPH_ARTIFACTS["kg"]
    if not kg_path.is_file():
        raise ValueError(
            f"{kg_path} does not exist, and {manifest.identity.path} records a kg artifact "
            "for this workspace"
        )
    _, graph = KnowledgeGraph.read_json(kg_path)
    tensors = read_graph_artifacts(directory, map_location="cpu")
    samples = {split: read_samples(directory, split) for split in GENERATED_SPLITS}
    bound = verify_graph_source_read(manifest, graph, tensors.reads)
    record = verify_dataset_record(manifest, bound["kg"])
    cohorts = verify_cohort_reads(manifest, samples)
    reads = [manifest.identity, graph, *tensors.reads.values(),
             *(read.identity for read in samples.values()), record.identity]
    return bound, cohorts, {Path(read.path).name: read.sha256 for read in reads}, record
