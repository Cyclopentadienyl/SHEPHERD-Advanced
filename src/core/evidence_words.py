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
#: A committed check (the two-step relations, or the direct annotations
#: themselves: the package's `coverage.failed`) could not be read.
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

# **What an old graph recorded for a direct annotation** (BACKLOG 118, K00
# items 2 and 12; Codex's R9 review, 2026-12-20). A graph keeps one number per
# `phenotype_of_disease` pair, the edge's weight, from the annotation's
# frequency (`HPOAnnotationParser.parse_frequency`), and no source row: 0/n
# and 0% are recorded as 0.0, and Excluded (HP:0040285), 0.5% and 1/200 alike
# as 0.005. Such an edge is still a direct annotation (it matches and is
# counted in x/y, and no edge is hidden by its weight), but it is never said
# as unqualified support: wherever the row's evidence is said, the value
# recorded and what the graph cannot tell are said with it; with explanations
# off, where no package is built and the match is still listed, its label
# alone says it ("Not requested · 1 not observed"). Any other weight
# (a low positive such as 0.02, a missing or a true 100% frequency, both 1.0)
# reads as before. Which source rows a value came from, NOT records and
# conflicts are K03's (a raw evidence file), not this rule's.
#: The weight 0/n and 0% are recorded as.
NOT_OBSERVED_WEIGHT = 0.0
#: The weight Excluded (HP:0040285) is recorded as, shared with 0.5% and 1/200.
EXCLUDED_WEIGHT = 0.005
#: What a match's recorded weight says (a qualified match's `recorded`).
NOT_OBSERVED, EXCLUDED_OR_RARE = "not_observed", "excluded_or_rare"
RECORDED_KINDS = (NOT_OBSERVED, EXCLUDED_OR_RARE)
#: Each in a few words, after its count in the row's words ("1 not observed").
RECORDED_WORDS = {NOT_OBSERVED: "not observed", EXCLUDED_OR_RARE: "Excluded or 0.5%"}
#: What the graph recorded, then what it cannot tell.
RECORDED_SAID = {
    NOT_OBSERVED: ("frequency 0 recorded (0 of n, or 0%)",
                   "this graph keeps no count, so a small series is not told apart"),
    EXCLUDED_OR_RARE: ("0.005 recorded, shared by Excluded, 0.5% and 1/200",
                       "this graph cannot tell which"),
}
#: Between a row's words and what qualifies them (plain text: the API's, the
#: CSV's and the report's; the page draws its own separator).
QUALIFIER_SEP = " · "

#: A package's `coverage.failed` when the row's direct annotations could not be
#: read (R08, Codex's R8 review, CHECKS 2): nothing of the row was checked, its
#: `exact_matches` is None (unknown, never 0) and nothing is listed for it.
EXACT_UNREAD = "exact_unread"
#: What was not read, in the words every view says it with.
UNREAD_SAID = "the graph's direct annotations of this disease could not be read"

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


def recorded_kind(weights: Sequence[float]) -> str | None:
    """What the weights of a match's `phenotype_of_disease` edges say: not
    observed where one records 0.0, Excluded or 0.5% where one records
    0.005, else None (support as recorded). A pair the graph holds twice is
    qualified by its lowest such record: one record of 0 is never hidden
    behind another (graphs this build writes hold one edge per pair)."""
    if NOT_OBSERVED_WEIGHT in weights:
        return NOT_OBSERVED
    if EXCLUDED_WEIGHT in weights:
        return EXCLUDED_OR_RARE
    return None


def recorded_counts(qualified: Sequence[Mapping[str, Any]] | None) -> dict[str, int]:
    """How many qualified matches (the package's `qualified_matches`) say
    each recorded kind, in `RECORDED_KINDS` order, the kinds with none left out."""
    said = [entry.get("recorded") for entry in qualified or [] if isinstance(entry, Mapping)]
    return {kind: said.count(kind) for kind in RECORDED_KINDS if kind in said}


def recorded_words(counts: Mapping[str, int]) -> str:
    """The qualifier of a row's words: "1 not observed", "1 not observed, 1
    Excluded or 0.5%" ("" for none)."""
    return ", ".join(f"{n} {RECORDED_WORDS[kind]}" for kind, n in counts.items())


def recorded_said(kind: str) -> str:
    """What the graph recorded for a kind and what it cannot tell, as one
    clause with no semicolon (the page's own sentences hold none): "frequency
    0 recorded (0 of n, or 0%), and this graph keeps no count, so a small
    series is not told apart"."""
    what, limit = RECORDED_SAID[kind]
    return f"{what}, and {limit}"


def recorded_sentences(counts: Mapping[str, int]) -> str:
    """What was recorded for the qualified matches and its limit, a
    sentence a kind: "1 of them has frequency 0 recorded (0 of n, or 0%),
    and this graph keeps no count, so a small series is not told apart."."""
    return " ".join(f"{n} of them {'has' if n == 1 else 'have'} {recorded_said(kind)}."
                    for kind, n in counts.items())


def recorded_line(kind: str) -> str:
    """A kind's words and what it says, as a line of its own: "Not
    observed: frequency 0 recorded (0 of n, or 0%), and this graph …"."""
    words = RECORDED_WORDS[kind]
    return f"{words[0].upper()}{words[1:]}: {recorded_said(kind)}."


def _qualified(words: str, recorded: Mapping[str, int] | None) -> str:
    said = recorded_words(recorded or {})
    return f"{words}{QUALIFIER_SEP}{said}" if said else words


def evidence_label(status: str, *, matched: int | None, used: int, kinds: Sequence[str] = (),
                   shortest: int | None = None,
                   recorded: Mapping[str, int] | None = None) -> str:
    """A row's evidence in a few words, its counts with it: "Direct annotation
    2/3", "Via gene, direct 0/2", "Extended relation, shortest 3 steps".
    `recorded` (`recorded_counts`) qualifies the direct annotations counted:
    "Direct annotation 2/3 · 1 not observed". `matched` None is a row whose
    direct annotations could not be read (R08): "Could not be fully checked,
    direct not read", never a count. With explanations off, `recorded`
    qualifies the matches the row still lists: "Not requested · 1 not
    observed" (`not_requested_label`)."""
    if status == NOT_REQUESTED:
        return _qualified("Not requested", recorded)
    if status == INCOMPLETE:
        if matched is None:
            return "Could not be fully checked, direct not read"
        return _qualified(f"Could not be fully checked, direct {matched}/{used}", recorded)
    if status == DIRECT:
        return _qualified(f"Direct annotation {matched}/{used}", recorded)
    if status == INDIRECT:
        return f"Via {_via(kinds)}, direct 0/{used}"
    if status == EXTENDED:
        return f"Extended relation, shortest {shortest} steps"
    if status == LIMITED:
        return "Search limited, nothing found yet"
    if status == NONE_IN_SCOPE:
        return "Nothing found within the checked scope"
    raise ValueError(f"unknown evidence status {status!r}")


def not_requested_label(recorded: Mapping[str, int] | None) -> str | None:
    """A row's words with explanations off (F1, fix round 1): None, as
    before, unless a direct match it lists (`matching_phenotypes`, filled
    either way) records no observed frequency; that match is never listed
    unqualified, so the words name what was recorded: "Not requested · 1
    not observed". With no package, they are all the row carries of it."""
    if not recorded:
        return None
    return evidence_label(NOT_REQUESTED, matched=0, used=0, recorded=recorded)


def not_requested_recorded(label: Any) -> dict[str, int]:
    """`not_requested_label`'s counts read back from its words, in
    `RECORDED_KINDS` order ({} for any other words): what a row with no
    package says its listed matches recorded, without saying which."""
    head = evidence_label(NOT_REQUESTED, matched=0, used=0) + QUALIFIER_SEP
    if not isinstance(label, str) or not label.startswith(head):
        return {}
    by_words = {words: kind for kind, words in RECORDED_WORDS.items()}
    counts: dict[str, int] = {}
    for part in label[len(head):].split(", "):
        n, _, words = part.partition(" ")
        if not n.isdigit() or words not in by_words:
            return {}
        counts[by_words[words]] = int(n)
    return {kind: counts[kind] for kind in RECORDED_KINDS if kind in counts}


def is_described(package: Any) -> bool:
    """Whether a package was written by this rule (else it is a record of the
    earlier one, or no package)."""
    return isinstance(package, Mapping) and package.get("evidence_rule") == EVIDENCE_RULE \
        and package.get("status") in EVIDENCE_STATUSES


def direct_unread(package: Any) -> bool:
    """Whether a described package's row could not be checked at all: its
    direct annotations could not be read (`EXACT_UNREAD`)."""
    return is_described(package) and (package.get("coverage") or {}).get(
        "failed") == EXACT_UNREAD


def short_label(package: Mapping[str, Any]) -> str:
    """A described package's label without its numbers, where they are said
    beside it (the table's Phenotypes k/N, the row's details): "Direct
    annotation", "Via gene", "Extended relation", "Could not be fully
    checked"; the states that found nothing keep their whole words. What
    qualifies a direct annotation is kept, never said beside it: "Direct
    annotation · 1 not observed"."""
    status = package["status"]
    recorded = recorded_counts(package.get("qualified_matches"))
    if status == INCOMPLETE:
        return _qualified("Could not be fully checked", recorded)
    if status == DIRECT:
        return _qualified("Direct annotation", recorded)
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
    """What was checked completely ("" when nothing was: the direct
    annotations could not be read, which the summary's lead says)."""
    depth = coverage.get("complete_depth") or 0
    if depth >= 2:
        return f"Checked completely: {CHECKED_SCOPE}."
    if depth == 1:
        return "Checked: direct annotations only; the two-step relations could not be read."
    return ""


def longer_sentence(coverage: Mapping[str, Any]) -> str:
    """How far the longer search looked and whether it was cut short ("" when
    it looked no further than the complete checks)."""
    depth = coverage.get("search_depth") or 0
    if depth <= 2 or not coverage.get("complete_depth"):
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
