"""
# ==============================================================================
# Module: src/core/evidence_words.py
# ==============================================================================
# Purpose: The words that describe a disease row's evidence (BACKLOG 118, D2a),
#          one vocabulary for the evidence package, the API, the page and its
#          CSV and Markdown exports.
#
# **What replaced the distance label.** Up to 2026-12-17 a row's
# `evidence_label` grouped it by the length of the shortest path found
# ("Strong path support" for 2 steps or fewer, "Weak path support" for 3 to the
# limit, "Insufficient evidence" for none). It judged neither how specific a
# term is, nor the kind of relation, nor how much was searched, and once every
# exact annotation was checked (D1) it called almost every row strong. Codex's
# handoff of 2026-12-17 (Diagnosis, `02_DESIGN_zh.md` §D2) asked for words a
# reader can check instead, in this order: not requested; could not be fully
# checked; direct annotation x/y; via a gene or the hierarchy with direct 0/y;
# an extended relation with its shortest length; search limited with nothing
# found yet; nothing found within the checked scope. No weighted score and no
# high, medium or low grade (a later step, D2b): a broad term, a parent and
# child term, a shared gene or a hierarchy step never reads as strong.
#
# A package written by this rule names it (`EVIDENCE_RULE`, its
# `evidence_rule`). One without it is a record of the earlier rule, read by that
# rule and shown with `LEGACY_NOTE`; no record is rewritten.
#
# Kept in the lowest layer, as the result kinds are (`types.py`): the
# reasoning that writes the package and the WebUI that reads it both name
# these words.
# ==============================================================================
"""
from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import Any

#: The rule a package's words were written by (the package's `evidence_rule`).
EVIDENCE_RULE = "evidence-description/v1"

# The states, in the order they are decided (the package's `status`).
#: Explanations were not asked for: no package, the matches still carried.
NOT_REQUESTED = "not_requested"
#: A committed check (the two-step relations) could not be read.
INCOMPLETE = "incomplete"
#: At least one phenotype used is annotated directly to the disease.
DIRECT = "direct"
#: None is, and a two-step relation via a gene or the hierarchy was found.
INDIRECT = "indirect"
#: Only longer (or other) relations were found.
EXTENDED = "extended"
#: Nothing was found, and the longer search was cut short.
LIMITED = "limited"
#: Nothing was found within the checked scope, and nothing was cut short.
NONE_IN_SCOPE = "none_in_scope"
EVIDENCE_STATUSES = (NOT_REQUESTED, INCOMPLETE, DIRECT, INDIRECT, EXTENDED, LIMITED,
                     NONE_IN_SCOPE)

#: A path's kind (the listed path's `kind`), in the order paths are listed.
EXACT_PATH, GENE_PATH, HIERARCHY_PATH, EXTENDED_PATH = "exact", "gene", "hierarchy", "extended"
PATH_KINDS = (EXACT_PATH, GENE_PATH, HIERARCHY_PATH, EXTENDED_PATH)
#: Each kind's words where paths are listed.
PATH_KIND_WORDS = {EXACT_PATH: "Direct annotation", GENE_PATH: "Via a gene",
                   HIERARCHY_PATH: "Via the hierarchy", EXTENDED_PATH: "Extended relation"}

#: The notes a row's evidence can carry with its state (the package's `notes`).
#: A conflict between sources is not among them: no graph this build reads
#: records one (an edge carries no negation or source qualifier), so none is
#: ever said; it is never inferred.
SEARCH_LIMITED, MORE_NOT_SHOWN = "search_limited", "more_not_shown"

#: The labels of the earlier rule, a shortest-distance grouping.
LEGACY_LABELS = ("Strong path support", "Weak path support", "Insufficient evidence")
#: What a reader is told beside a label of the earlier rule.
LEGACY_NOTE = ("Earlier rule: this label grouped the row by the length of the shortest path "
               "found. It is not a confidence.")

#: How a step's relation reads, walked the way its edge points.
RELATION_WORDS = {
    "phenotype_of_disease": "phenotype of",
    "gene_has_phenotype": "has phenotype",
    "gene_associated_with_disease": "associated with",
    "gene_causes_disease": "causes",
    "is_a": "is a",
}

#: The longer search's limits (`coverage.limits`), in words; each budget is
#: said with its count ("1 path", "100 paths").
LIMIT_WORDS = {
    "paths_per_input": "the limit of {paths_per_input} per phenotype was reached",
    "total_paths": "the limit of {total_paths} in all was reached",
    "search_failed": "the search stopped on an error",
}
#: What the complete checks cover.
CHECKED_SCOPE = "direct annotations and two-step relations via a gene or the hierarchy"


def relation_words(relation: str) -> str:
    """A relation's words: its own, or its name with spaces."""
    return RELATION_WORDS.get(relation, str(relation).replace("_", " "))


def _via(kinds: Sequence[str]) -> str:
    named = [k for k in (GENE_PATH, HIERARCHY_PATH) if k in kinds]
    return " and ".join({GENE_PATH: "gene", HIERARCHY_PATH: "hierarchy"}[k] for k in named)


def evidence_label(status: str, *, matched: int, used: int, kinds: Sequence[str] = (),
                   shortest: int | None = None) -> str:
    """A row's evidence in a few words, its counts with it: "Direct annotation
    2/3", "Via gene, direct 0/2", "Extended relation, shortest 3 steps"."""
    if status == NOT_REQUESTED:
        return "Not requested"
    if status == INCOMPLETE:
        return f"Could not be fully checked, direct {matched}/{used}"
    if status == DIRECT:
        return f"Direct annotation {matched}/{used}"
    if status == INDIRECT:
        return f"Via {_via(kinds)}, direct 0/{used}"
    if status == EXTENDED:
        return f"Extended relation, shortest {shortest} steps"
    if status == LIMITED:
        return "Search limited, nothing found yet"
    if status == NONE_IN_SCOPE:
        return "Nothing found within the checked scope"
    raise ValueError(f"unknown evidence status {status!r}")


def is_described(package: Any) -> bool:
    """Whether a package was written by this rule (else it is a record of the
    earlier one, or no package)."""
    return isinstance(package, Mapping) and package.get("evidence_rule") == EVIDENCE_RULE \
        and package.get("status") in EVIDENCE_STATUSES


def short_label(package: Mapping[str, Any]) -> str:
    """A described package's label without its numbers, where they are said
    beside it (the table's Phenotypes k/N, the row's details): "Direct
    annotation", "Via gene", "Extended relation", "Could not be fully
    checked"; the states that found nothing keep their whole words."""
    status = package["status"]
    if status == INCOMPLETE:
        return "Could not be fully checked"
    if status == DIRECT:
        return "Direct annotation"
    if status == INDIRECT:
        return f"Via {_via(package.get('support') or ())}"
    if status == EXTENDED:
        return "Extended relation"
    return evidence_label(status, matched=0, used=0)


def _paths_of(count: Any) -> str:
    """A budget's count with its noun: "1 path", "100 paths"."""
    return f"{count} path" if count == 1 else f"{count} paths"


def limit_words(coverage: Mapping[str, Any]) -> str:
    """The limits the longer search reached, in words ("" for none)."""
    return " and ".join(LIMIT_WORDS.get(limit, "a limit was reached").format(
        paths_per_input=_paths_of(coverage.get("paths_per_input")),
        total_paths=_paths_of(coverage.get("total_paths")))
        for limit in coverage.get("limits") or [])


def checked_sentence(coverage: Mapping[str, Any]) -> str:
    """What was checked completely."""
    if (coverage.get("complete_depth") or 0) >= 2:
        return f"Checked completely: {CHECKED_SCOPE}."
    return "Checked: direct annotations only; the two-step relations could not be read."


def longer_sentence(coverage: Mapping[str, Any]) -> str:
    """How far the longer search looked and whether it was cut short ("" when
    it looked no further than the complete checks)."""
    depth = coverage.get("search_depth") or 0
    if depth <= 2:
        return ""
    limits = limit_words(coverage)
    if limits:
        return f"Longer paths, up to {depth} steps, were searched until {limits}."
    return f"Longer paths, up to {depth} steps, were searched without reaching a limit."


def listed(paths: Sequence[Any], room: int, kind_of: Callable[[Any], Any], *,
           every_exact: bool = False) -> list[Any]:
    """The paths (in their stable order, `kind_of` naming each one's kind) a
    list of `room` shows, kept in that order: the direct annotations first
    (every one when `every_exact`, with `room` others beside them), then the
    first path of each other kind found, so a cut never drops a kind while
    there is room for one, then the rest in order. Every list of paths cut to
    a size is cut by this rule (the evidence package's, the five-path lists,
    the paths the page shows before "More paths"), so a shorter list is part
    of a longer one (fix round 1 of BACKLOG 118)."""
    kinds = [kind_of(path) for path in paths]
    exact = [i for i, kind in enumerate(kinds) if kind == EXACT_PATH]
    others = [i for i, kind in enumerate(kinds) if kind != EXACT_PATH]
    if not every_exact:
        exact = exact[:max(room, 0)]
        room -= len(exact)
    found = list(dict.fromkeys(kinds[i] for i in others))
    ranked = [kind for kind in PATH_KINDS if kind in found] + [
        kind for kind in found if kind not in PATH_KINDS]
    firsts = [next(i for i in others if kinds[i] == kind) for kind in ranked][:max(room, 0)]
    rest = [i for i in others if i not in firsts][:max(room - len(firsts), 0)]
    keep = set(exact) | set(firsts) | set(rest)
    return [path for i, path in enumerate(paths) if i in keep]


def paths_count(found: int, complete: bool) -> str:
    """How many paths were found: "at least N" unless the total is proven."""
    return f"{found}" if complete else f"at least {found}"
