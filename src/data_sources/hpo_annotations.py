"""
HPO Annotation File Parser
===========================
Parses HPO annotation TSV files into the dict format expected by
KnowledgeGraphBuilder.add_*() methods.

Supports:
  - phenotype.hpoa: phenotype-disease annotations
  - genes_to_phenotype.txt: gene-phenotype and gene-disease links

Where the files come from is configured in one place, the source list of
`src.ontology.settings` (`DEFAULT_ONTOLOGY_SOURCES`, the ``phenotype_hpoa``
and ``genes_to_phenotype`` roles), which a build's download and Datasets ›
Sources both read; this module names no address of its own.

**One read, then the parse of those bytes** (the Datasets round, 2026-11-29;
BACKLOG 19.13). Each `parse_*` and `scan` reads its file once through
`src.utils.fingerprint.read_once` and parses the bytes of that read, so the
digest a build records (`last_reads[role].sha256`) is of the bytes it parsed,
whatever replaces the file afterwards. The rows come from one structural row
generator (`_structural_rows`) with today's row rule kept exactly, and the
bytes are read as text with the semantics ``open(path, "r",
encoding="utf-8")`` gave (`io.TextIOWrapper`, universal newlines), so the same
file gives the same rows, the same graph and the same fingerprint as before.

**A file that is not an annotation file is refused, not parsed to nothing.**
An HTML page, a header recognised as the other annotation role's, or a file
with no annotation row raises `AnnotationFormatError` in a build too (it used
to parse to zero rows and build an empty graph silently). **An annotation row
is one row rule for the parse and the scan** (`_refuse_no_row`; review SRC-R3,
2026-11-29): a row of the structural form with an HPO term in the role's
column. A header line has four or more tab fields, so it is a structural row,
and a file holding only its header, or the other role's file, has none with
an HPO term there. `scan` is the per-file check a Datasets download makes
before it keeps a file (`src.kg.acquire.verify_source`): it also refuses bytes
that are not UTF-8 text, and it needs no MONDO, since rows that do not map to
MONDO are counted by the build (`last_hpoa_counts`), never refused.
"""
from __future__ import annotations

import io
import math
import csv
import logging
import re
from pathlib import Path
from typing import Any, Dict, Iterator, List, NamedTuple, Optional, Set, Tuple

from src.config.kg_sources import ANNOTATION_ROLES, hpo_version_line, version_line
from src.utils.fingerprint import FileRead, read_once

logger = logging.getLogger(__name__)

#: The two annotation roles, as a build and its record name them: the one
#: definition (`src.config.kg_sources.ANNOTATION_ROLES`), not a copy.
PHENOTYPE_HPOA, GENES_TO_PHENOTYPE = ANNOTATION_ROLES

#: How a refusal names each role's file.
_ROLE_WORDS = {
    PHENOTYPE_HPOA: "a disease annotation file (phenotype.hpoa)",
    GENES_TO_PHENOTYPE: "a gene annotation file (genes_to_phenotype.txt)",
}

#: The column a row's HPO term is in, by role (`parse_*` below).
_HPO_COLUMN = {PHENOTYPE_HPOA: 3, GENES_TO_PHENOTYPE: 2}

#: The lines a role's parse skips before the row rule: comments, and in
#: genes_to_phenotype.txt the old ``gene_id`` header (the current file's
#: ``ncbi_gene_id`` header is left to the row rule, whose HPO column it fails).
_SKIPPED = {PHENOTYPE_HPOA: ("#",), GENES_TO_PHENOTYPE: ("#", "gene_id")}

#: The first header field that names each role, in the current files and the
#: older ones (``#DatabaseID``, ``#Format: entrez-gene-id``), compared without
#: a leading ``#`` and in lower case.
_HEADER_FIELDS = {
    PHENOTYPE_HPOA: ("database_id", "databaseid"),
    GENES_TO_PHENOTYPE: ("ncbi_gene_id", "gene_id", "entrez-gene-id", "format: entrez-gene-id"),
}

#: A declared version as a record may carry it: a date or a release label.
_VERSION = re.compile(r"[0-9A-Za-z][0-9A-Za-z._:/+-]{0,63}")
#: The comment keys that declare phenotype.hpoa's version, in order.
_VERSION_KEYS = ("#version:", "#date:")


class AnnotationFormatError(ValueError):
    """The file is not the annotation file it is being read as. Names the file,
    the role and why; `why` is the reason alone (no path), for a progress line,
    and `level` the verification level it failed to reach (``"format_ok"``:
    not annotation text, or the other role's file; ``"buildable"``: no
    annotation row; the levels of `src.kg.source_store.LEVELS`)."""

    def __init__(self, path: Any, role: str, why: str, *, level: str):
        self.path = Path(path)
        self.role = role
        self.why = why
        self.level = level
        super().__init__(f"{self.path} is not {_ROLE_WORDS.get(role, role)}: {why}")


class AnnotationRead(NamedTuple):
    """What one read of an annotation file was: the SHA-256 and size of the
    bytes read, and the version the file declares (phenotype.hpoa's
    ``#version:`` or ``#date:``; None where it declares none, as
    genes_to_phenotype.txt never does), and phenotype.hpoa's ``#hpo-version:``
    as written (`hpo_version`, the HPO release it was made with, read by the
    one head reader; None where the file has no such line. KG K01, BACKLOG
    123, 2026-12-20: `src.config.kg_sources.release_of` reads its release).
    `version_as_written` is phenotype.hpoa's ``#version:`` (else ``#date:``)
    value as written (`src.config.kg_sources.version_line`), which the release
    rule reads: a file that has one declares a version even where
    `declared_version` is None (not a plain date or label). K01 fix round 1,
    K01-P1-2, 2026-12-20."""

    sha256: str
    size_bytes: int
    declared_version: Optional[str]
    hpo_version: str | None = None
    version_as_written: str | None = None


class AnnotationScan(NamedTuple):
    """`HPOAnnotationParser.scan`'s answer: how many rows have the parser's
    structural form (`_structural_rows`), the role's header line not counted,
    how many of them carry an HPO term in the role's column, and the declared
    version. *T08 (2026-11-30, A20): the header was counted, so a source
    receipt said "Rows 25" of phenotype.hpoa's 24 rows.*"""

    rows: int
    rows_with_hp_id: int
    declared_version: Optional[str]
    #: phenotype.hpoa's ``#hpo-version:`` as written (`AnnotationRead.hpo_version`).
    hpo_version: str | None = None
    #: phenotype.hpoa's ``#version:`` value as written (`AnnotationRead.version_as_written`).
    version_as_written: str | None = None


def _markup(data: bytes) -> Optional[str]:
    """What a file that starts as markup is, in words, or None: an annotation
    file is tab-separated text and never starts with ``<``."""
    head = data[:512].lstrip(b"\xef\xbb\xbf \t\r\n").lower()
    if head.startswith((b"<!doctype html", b"<html", b"<head", b"<body")):
        return "this is an HTML page, not an annotation file"
    if head.startswith(b"<"):
        return "this is an XML or HTML document, not an annotation file"
    return None


def _head_lines(data: bytes, limit: int = 64) -> List[str]:
    """The file's first lines, decoded leniently: the header and the comment
    block above it, for the version and the header checks only."""
    text = data[:HEAD_BYTES].decode("utf-8", errors="replace")
    return text.splitlines()[:limit]


#: The most bytes the head reader reads its lines from (`_head_lines`, `head_lines_of`).
HEAD_BYTES = 65536


def head_lines_of(path: Path | str) -> list[str]:
    """**A stored annotation file's first lines, read now** (KG K01 commit 6, BACKLOG 123,
    2026-12-21; the K01-K03 design, D1.12): one bounded read of the file's first
    `HEAD_BYTES` (64 KiB), its first 64 lines as the one head reader gives them
    (`_head_lines`), never the whole file: phenotype.hpoa's ``#hpo-version:`` for a release
    read now (`src.config.kg_sources.release_now`) where the HPO trio is shown.

    Raises:
        OSError: the file cannot be opened or read (its caller says it by its class).
    """
    with open(path, "rb") as handle:
        data = handle.read(HEAD_BYTES)
    return _head_lines(data)


def _declared_version(data: bytes) -> Optional[str]:
    """phenotype.hpoa's ``#version:`` line, else its ``#date:`` line, from the
    comment block at the top; None when it has neither or the value is not a
    plain date or label."""
    found: Dict[str, str] = {}
    for line in _head_lines(data):
        if not line.startswith("#"):
            break
        lowered = line.lower()
        for key in _VERSION_KEYS:
            if lowered.startswith(key) and key not in found:
                found[key] = line[len(key):].strip()
    for key in _VERSION_KEYS:
        value = found.get(key)
        if value is not None:
            return value if _VERSION.fullmatch(value) else None
    return None


def _header_role(data: bytes) -> Optional[str]:
    """The annotation role whose header the file's header line is, or None
    when no line before the first row is a header either role's file has."""
    for line in _head_lines(data):
        first = line.lstrip("#").split("\t", 1)[0].strip().lower()
        for role, fields in _HEADER_FIELDS.items():
            if first in fields:
                return role
        if not line.startswith("#") and line.strip():
            return None
    return None


def _refuse_markup(path: Path, role: str, data: bytes) -> None:
    """An annotation file is tab-separated text, never markup (an HTML page
    answered for a file URL)."""
    markup = _markup(data)
    if markup is not None:
        raise AnnotationFormatError(path, role, markup, level="format_ok")


def _refuse_other_role(path: Path, role: str, data: bytes) -> None:
    """A header recognised as the other annotation role's is refused by that
    role's name."""
    header = _header_role(data)
    if header is not None and header != role:
        raise AnnotationFormatError(
            path, role, f"its header is the header of {_ROLE_WORDS[header]}", level="format_ok")


def _refuse_no_row(path: Path, role: str, rows: int, with_hp_id: int) -> None:
    """**What an annotation row is, for the parse and the scan alike**: a row
    of the structural form (`_structural_rows`) with an HPO term in the
    role's column (`_HPO_COLUMN`). A file with none is not an annotation file
    of this role, however many structural rows it has.
    Rows that do not map to MONDO are annotation rows: the build counts them."""
    if not with_hp_id:
        raise AnnotationFormatError(
            path, role,
            f"it has no annotation row ({rows:,} tab-separated rows, none with an HPO term "
            f"in column {_HPO_COLUMN[role] + 1})",
            level="buildable")


def _structural_rows(data: bytes, role: str) -> Iterator[List[str]]:
    """The rows a parse of `role` reads from `data`, by **today's row rule
    exactly**: a line starting with a skipped prefix (`_SKIPPED`) is skipped;
    then ``line.strip()``; an empty line is skipped; the line is split on
    tabs; fewer than 4 fields is skipped. Read as text the way
    ``open(path, "r", encoding="utf-8")`` read it (universal newlines; a
    byte that is not UTF-8 raises `UnicodeDecodeError` as it did)."""
    skipped = _SKIPPED[role]
    with io.TextIOWrapper(io.BytesIO(data), encoding="utf-8") as text:
        for line in text:
            if line.startswith(skipped):
                continue
            line = line.strip()
            if not line:
                continue
            parts = line.split("\t")
            if len(parts) < 4:
                continue
            yield parts


def _valid_frequency(value: float) -> float:
    """A parsed frequency, or the malformed-token fallback if it is not one.

    **`float()` parses more than a frequency.** `"200%"` becomes `2.0`, `"-5%"`
    becomes `-0.05`, `"3/2"` becomes `1.5`, and `"nan%"` and `"inf%"` become
    non-finite — all of which `parse_frequency` used to return while documenting
    a `[0, 1]` range. Two things depended on that range and neither checked it:
    `KnowledgeGraphBuilder.add_phenotype_disease_annotations` writes the value
    straight onto the edge as `weight`, and the generator audit reads any value
    other than `1.0` as a *certainly usable* frequency, so an out-of-range token
    inflated the lower bound of the measurement rather than its ambiguous middle.

    An invalid computed value is a malformed token, so it takes the same `1.0`
    fallback an unparseable one does. That lands it in the audit's ambiguous
    bucket, which is where "this token told us nothing" belongs.
    """
    if math.isfinite(value) and 0.0 <= value <= 1.0:
        return value
    raise ValueError(f"frequency {value!r} is outside [0, 1] or not finite")


class HPOAnnotationParser:
    """Parses HPO annotation files into KnowledgeGraphBuilder-compatible dicts."""

    def __init__(self, mondo_ontology=None):
        """
        Args:
            mondo_ontology: Optional Ontology instance for OMIM/ORPHA -> MONDO ID
                           mapping. If provided, OMIM and ORPHA disease IDs are
                           translated to MONDO (via MONDO's OMIM / Orphanet xrefs).
        """
        self._omim_to_mondo: Dict[str, str] = {}
        self._orpha_to_mondo: Dict[str, str] = {}
        #: What the latest `parse_*` or `scan` of each role read: the digest
        #: and size of the bytes parsed, and the declared version. A build
        #: records this digest, never a hash of the path taken later.
        self.last_reads: Dict[str, AnnotationRead] = {}
        if mondo_ontology is not None:
            self._omim_to_mondo = self.build_omim_to_mondo_map(mondo_ontology)
            self._orpha_to_mondo = self.build_orpha_to_mondo_map(mondo_ontology)
            logger.info(
                f"Built OMIM->MONDO map: {len(self._omim_to_mondo)} mappings; "
                f"ORPHA->MONDO map: {len(self._orpha_to_mondo)} mappings"
            )

    @staticmethod
    def build_omim_to_mondo_map(mondo_ontology) -> Dict[str, str]:
        """
        Build OMIM -> MONDO ID mapping from MONDO ontology xrefs.

        Args:
            mondo_ontology: Ontology instance with MONDO loaded via pronto.

        Returns:
            Dict mapping "OMIM:123456" -> "MONDO:0001234"
        """
        omim_to_mondo: Dict[str, str] = {}

        for term_id in mondo_ontology.get_all_terms(include_obsolete=False):
            if not term_id.startswith("MONDO:"):
                continue
            term_info = mondo_ontology.get_term(term_id)
            if term_info is None:
                continue

            for xref in term_info.get("xrefs", []):
                xref_str = str(xref)
                if xref_str.startswith("OMIM:"):
                    omim_to_mondo[xref_str] = term_id

        return omim_to_mondo

    @staticmethod
    def build_orpha_to_mondo_map(mondo_ontology) -> Dict[str, str]:
        """
        Build ORPHA -> MONDO ID mapping from MONDO ontology xrefs.

        Note the prefix mismatch: phenotype.hpoa (and genes_to_phenotype.txt)
        use "ORPHA:<n>", while MONDO xrefs use "Orphanet:<n>". The returned
        dict is keyed by the annotation-file form ("ORPHA:<n>") so that
        _resolve_disease_id can look it up directly.

        Returns:
            Dict mapping "ORPHA:558" -> "MONDO:0001234"
        """
        orpha_to_mondo: Dict[str, str] = {}

        for term_id in mondo_ontology.get_all_terms(include_obsolete=False):
            if not term_id.startswith("MONDO:"):
                continue
            term_info = mondo_ontology.get_term(term_id)
            if term_info is None:
                continue

            for xref in term_info.get("xrefs", []):
                xref_str = str(xref)
                if xref_str.startswith("Orphanet:"):
                    orpha_id = "ORPHA:" + xref_str.split(":", 1)[1]
                    orpha_to_mondo[orpha_id] = term_id

        return orpha_to_mondo

    def _resolve_disease_id(self, raw_id: str) -> Optional[str]:
        """
        Resolve a disease ID to a MONDO ID if possible.

        Handles: MONDO:*, OMIM:*, ORPHA:*, DECIPHER:*
        Returns None for IDs that can't be resolved.
        """
        if raw_id.startswith("MONDO:"):
            return raw_id
        if raw_id.startswith("OMIM:"):
            return self._omim_to_mondo.get(raw_id)
        if raw_id.startswith("ORPHA:"):
            return self._orpha_to_mondo.get(raw_id)
        # DECIPHER is not mapped for now (only 296 annotations / 47 diseases)
        return None

    def _read(self, role: str, path: Path | str) -> FileRead:
        """Read `path` once as `role`'s file and note what was read
        (`last_reads`); the caller parses these bytes and no others."""
        read = read_once(path)
        self.last_reads[role] = AnnotationRead(
            sha256=read.sha256, size_bytes=len(read.data),
            declared_version=_declared_version(read.data) if role == PHENOTYPE_HPOA else None,
            hpo_version=hpo_version_line(_head_lines(read.data)) if role == PHENOTYPE_HPOA else None,
            version_as_written=version_line(_head_lines(read.data)) if role == PHENOTYPE_HPOA else None,
        )
        return read

    def scan(self, role: str, path: Path | str) -> AnnotationScan:
        """Check that `path` reads as `role`'s annotation file, without MONDO:
        the per-file check a Datasets download makes before it keeps a file.

        In order: the file is not markup (an HTML page answered for a file
        URL), its bytes are UTF-8 text, its header is not the other
        annotation role's (``level="format_ok"`` for these three), and at
        least one row of the parser's structural form carries an HPO term in
        the role's column (``level="buildable"``). Rows that would not map to
        MONDO are not looked at: the build counts those.

        Raises:
            AnnotationFormatError: naming the file, the role and why.
            ValueError: `role` is not an annotation role.
        """
        if role not in ANNOTATION_ROLES:
            raise ValueError(f"{role!r} is not an annotation role ({', '.join(ANNOTATION_ROLES)})")
        path = Path(path)
        read = self._read(role, path)
        data = read.data
        _refuse_markup(path, role, data)
        try:
            data.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise AnnotationFormatError(
                path, role, f"its bytes are not UTF-8 text (the first bad byte is at {exc.start:,})",
                level="format_ok") from None
        _refuse_other_role(path, role, data)
        column = _HPO_COLUMN[role]
        rows = with_hp_id = 0
        for parts in _structural_rows(data, role):
            if not rows and parts[0].lstrip("#").strip().lower() in _HEADER_FIELDS[role]:
                continue  # the header line names the columns; it is not a row
            rows += 1
            if parts[column].startswith("HP:"):
                with_hp_id += 1
        _refuse_no_row(path, role, rows, with_hp_id)
        last = self.last_reads[role]
        return AnnotationScan(rows, with_hp_id, last.declared_version, last.hpo_version,
                              last.version_as_written)

    def parse_phenotype_hpoa(
        self, path: Path | str
    ) -> List[Dict[str, Any]]:
        """
        Parse phenotype.hpoa into phenotype-disease annotations.

        The file uses '#' comment lines and a tab-separated format.
        Columns (as of 2024 format):
          database_id, disease_name, qualifier, hpo_id, reference,
          evidence, onset, frequency, sex, modifier, aspect, biocuration

        Returns:
            List of {"phenotype_id": "HP:...", "disease_id": "MONDO:...", "frequency": float}

        Raises:
            AnnotationFormatError: the file is markup, has the gene
                annotation file's header, or has no annotation row
                (`_refuse_no_row`).
        """
        path = Path(path)
        logger.info(f"Parsing phenotype.hpoa from {path}")

        annotations: List[Dict[str, Any]] = []
        skipped_not = 0
        skipped_unmapped = 0
        seen: Set[Tuple[str, str]] = set()

        read = self._read(PHENOTYPE_HPOA, path)
        _refuse_markup(path, PHENOTYPE_HPOA, read.data)
        _refuse_other_role(path, PHENOTYPE_HPOA, read.data)
        rows = with_hp_id = 0
        for parts in _structural_rows(read.data, PHENOTYPE_HPOA):
            rows += 1
            database_id = parts[0]     # e.g. OMIM:101200 or MONDO:0007037
            qualifier = parts[2] if len(parts) > 2 else ""
            hpo_id = parts[3]          # e.g. HP:0001250
            if hpo_id.startswith("HP:"):
                with_hp_id += 1

            # Skip negated annotations
            if qualifier == "NOT":
                skipped_not += 1
                continue

            if not hpo_id.startswith("HP:"):
                continue

            # Resolve disease ID to MONDO
            disease_id = self._resolve_disease_id(database_id)
            if disease_id is None:
                skipped_unmapped += 1
                continue

            # Deduplicate (same phenotype-disease pair)
            pair = (hpo_id, disease_id)
            if pair in seen:
                continue
            seen.add(pair)

            # Parse frequency if available (column 7)
            frequency = self.parse_frequency(parts[7] if len(parts) > 7 else "")

            annotations.append({
                "phenotype_id": hpo_id,
                "disease_id": disease_id,
                "frequency": frequency,
            })
        _refuse_no_row(path, PHENOTYPE_HPOA, rows, with_hp_id)

        logger.info(
            f"Parsed {len(annotations)} phenotype-disease annotations "
            f"(skipped {skipped_not} NOT, {skipped_unmapped} unmapped disease IDs)"
        )
        # **Kept, because a log line reaches no artifact.** How many annotation
        # rows this parse could not place is evidence about the pairing of an
        # annotation file with an ontology, and it is exactly the number that
        # moves when the two come from different vintages. Recorded as an
        # attribute rather than added to the return value: twelve call sites
        # unpack this result today, and none of them needs the counters.
        #
        # Named for what it counts. These are **rows of `phenotype.hpoa`**, at
        # this parsing stage, and `unmapped` includes identifier types that are
        # deliberately unsupported — DECIPHER among them — not only vintage
        # mismatches. The builder drops further edges elsewhere when a node is
        # absent, and those are not in this number.
        self.last_hpoa_counts = {
            "rows_parsed": len(annotations),
            "rows_skipped_negated": skipped_not,
            "rows_skipped_unresolved_disease_id": skipped_unmapped,
        }
        return annotations

    def parse_genes_to_phenotype(
        self, path: Path | str
    ) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
        """
        Parse genes_to_phenotype.txt into gene-phenotype and gene-disease links.

        Tab-separated columns:
          gene_id (entrez), gene_symbol, hpo_id, hpo_name,
          frequency, disease_id

        Returns:
            (gene_phenotype_list, gene_disease_list) where:
            - gene_phenotype_list: [{"gene_id": "CLN3", "phenotype_id": "HP:..."}]
            - gene_disease_list: [{"gene_id": "CLN3", "disease_id": "MONDO:...", "score": 1.0}]

        Raises:
            AnnotationFormatError: the file is markup, has the disease
                annotation file's header, or has no annotation row
                (`_refuse_no_row`).
        """
        path = Path(path)
        logger.info(f"Parsing genes_to_phenotype.txt from {path}")

        gene_pheno: List[Dict[str, Any]] = []
        gene_disease: List[Dict[str, Any]] = []
        seen_gp: Set[Tuple[str, str]] = set()
        seen_gd: Set[Tuple[str, str]] = set()

        read = self._read(GENES_TO_PHENOTYPE, path)
        _refuse_markup(path, GENES_TO_PHENOTYPE, read.data)
        _refuse_other_role(path, GENES_TO_PHENOTYPE, read.data)
        rows = with_hp_id = 0
        for parts in _structural_rows(read.data, GENES_TO_PHENOTYPE):
            rows += 1
            gene_symbol = parts[1]     # HGNC symbol
            hpo_id = parts[2]          # HP:XXXXXXX
            if hpo_id.startswith("HP:"):
                with_hp_id += 1

            if not gene_symbol or not hpo_id.startswith("HP:"):
                continue

            # Gene-phenotype link
            gp_key = (gene_symbol, hpo_id)
            if gp_key not in seen_gp:
                seen_gp.add(gp_key)
                gene_pheno.append({
                    "gene_id": gene_symbol,
                    "phenotype_id": hpo_id,
                })

            # Gene-disease link (from disease_id column, index 5)
            if len(parts) > 5:
                raw_disease_id = parts[5]
                disease_id = self._resolve_disease_id(raw_disease_id)
                if disease_id:
                    gd_key = (gene_symbol, disease_id)
                    if gd_key not in seen_gd:
                        seen_gd.add(gd_key)
                        gene_disease.append({
                            "gene_id": gene_symbol,
                            "gene_symbol": gene_symbol,
                            "disease_id": disease_id,
                            "score": 1.0,
                        })
        _refuse_no_row(path, GENES_TO_PHENOTYPE, rows, with_hp_id)

        logger.info(
            f"Parsed {len(gene_pheno)} gene-phenotype and "
            f"{len(gene_disease)} gene-disease links"
        )
        return gene_pheno, gene_disease

    @staticmethod
    def parse_frequency(freq_str: str) -> float:
        """Parse HPO frequency annotation to a float in [0, 1].

        Public because a second consumer exists: `scripts/audit_generator_fidelity.py`
        prices whether the frequency-weighted initialisation the upstream simulator
        opens with could be adopted, and asking that question through a private
        copy of these rules would report the coverage of a parser nobody runs.

        **`1.0` is ambiguous by construction and callers must treat it so.** It is
        returned for an absent or unparseable annotation *and* for a real one --
        `HP:0040280` (Obligate), `"100%"`, `"12/12"`. Any measurement of frequency
        coverage that reads `1.0` as "annotated" or as "missing" is wrong in one
        direction or the other.
        """
        freq_str = freq_str.strip()
        if not freq_str:
            return 1.0

        # HPO frequency terms
        hpo_frequencies = {
            "HP:0040280": 1.0,    # Obligate (100%)
            "HP:0040281": 0.90,   # Very frequent (80-99%)
            "HP:0040282": 0.55,   # Frequent (30-79%)
            "HP:0040283": 0.10,   # Occasional (5-29%)
            "HP:0040284": 0.02,   # Very rare (1-4%)
            "HP:0040285": 0.005,  # Excluded (0%)
        }

        if freq_str in hpo_frequencies:
            return hpo_frequencies[freq_str]

        # Percentage: "45%"
        if freq_str.endswith("%"):
            try:
                return _valid_frequency(float(freq_str[:-1]) / 100.0)
            except ValueError:
                pass

        # Fraction: "3/12"
        if "/" in freq_str:
            try:
                num, den = freq_str.split("/")
                return _valid_frequency(float(num) / float(den))
            except (ValueError, ZeroDivisionError):
                pass

        return 1.0
