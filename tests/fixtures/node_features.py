"""
Node features as the build's rule draws them, recomputed in this process.
==========================================================================
`KnowledgeGraph.export_graph_data` (`src/kg/graph.py`) draws each node type's
features, in the graph's node-type order, as ``torch.randn(n, width)`` from one
CPU generator seeded with the build's ``feature_seed``, and `write_graph_data`
writes them with ``torch.save``. A test that pins what a build writes pins
this file by this rule, never by a digest taken on one machine.

**Why not a digest** (the Codex review of 88bbccd, DS-T1). The generator's
stream of integers (mt19937) is the same on every host, but torch turns it
into normal floats in a CPU kernel it picks when it starts: on an x86 CPU with
AVX2 or AVX-512 a vectorised Box-Muller (SLEEF's log, sin and cos), elsewhere
(an aarch64 host, or an x86 one started with ``ATEN_CPU_CAPABILITY=default``)
a scalar one (the C library's). The two agree to about 2e-6 and differ in the
last bits of about a third of the values, so the same build writes the same
``node_features.pt`` on one host and other bytes on another: the reviewer's
aarch64 digests are exactly the ones this x86 host writes with the scalar
kernel. The rule drawn here, in the process that ran the build, goes through
the same kernel, so the file is compared byte for byte, with no tolerance, on
any host, and the comparison still fails when the build changes its rule, its
seed, the width, a type's count or the order of the types.

Module: tests/fixtures/node_features.py
"""
from __future__ import annotations

import io
from collections.abc import Mapping
from typing import Any

#: The build's feature seed at `f5f7f28` (`src.kg.graph.DEFAULT_FEATURE_SEED`
#: then), stated here rather than imported, so a change of the build's default
#: is caught rather than followed.
FEATURE_SEED_AT_F5F7F28 = 20260909


def features_by_rule(counts: Mapping[str, int], width: int,
                     seed: int = FEATURE_SEED_AT_F5F7F28) -> dict[str, Any]:
    """The features the rule draws for node types of `counts` (name to node
    count, in the graph's type order): one generator seeded with `seed`, each
    type's ``(count, width)`` standard normals in turn."""
    import torch

    generator = torch.Generator().manual_seed(seed)
    return {name: torch.randn(count, width, generator=generator) for name, count in counts.items()}


def saved(features: Mapping[str, Any]) -> bytes:
    """`features` as ``torch.save`` writes them (the build's writer,
    `src.kg.graph.write_graph_data`): the bytes of a ``node_features.pt``."""
    import torch

    sink = io.BytesIO()
    torch.save(dict(features), sink)
    return sink.getvalue()


def features_file_by_rule(counts: Mapping[str, int], width: int,
                          seed: int = FEATURE_SEED_AT_F5F7F28) -> bytes:
    """The bytes of the ``node_features.pt`` the rule writes for `counts` at
    `width` from `seed`, drawn in this process (`features_by_rule`, `saved`)."""
    return saved(features_by_rule(counts, width, seed))
