"""
The annotation parser reads each file once, and refuses what is not one.
=========================================================================
`src/data_sources/hpo_annotations.py` (the Datasets round, INTERFACE_SPEC
§2.5; BACKLOG 19.13). What these pin:

- **the digest is of the bytes parsed** (`last_reads`): a file replaced right
  after the parser's read is parsed and recorded as the bytes that were read,
  never as the replacement (19.13; at `f5f7f28` the parser opened the file in
  text mode and the build hashed the path afterwards);
- **today's row rule is kept exactly**: on files with comments, both headers,
  CRLF and lone CR line ends, blank and whitespace-only lines, short rows, a
  BOM and trailing tabs, the parse gives what the `f5f7f28` loop gave (a
  reference copy of that loop is below), so the same files give the same
  graph;
- **an HTML page, the other role's file or a file with no annotation row
  (none with an HPO term in the role's column: a header alone is no row) is
  refused** in the build too (`AnnotationFormatError`), where it used to
  parse to nothing;
- **`scan`**, the per-file check a download makes before it keeps a file:
  each fixture file reads as its role, and markup, bytes that are not UTF-8,
  the other role's header and a file with no annotation row are each refused
  at their level, naming the role.

Module: tests/unit/test_annotation_format.py
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import pytest

from src.data_sources import hpo_annotations as module
from src.data_sources.hpo_annotations import (
    AnnotationFormatError,
    AnnotationRead,
    HPOAnnotationParser,
)

FIXTURE = Path(__file__).resolve().parents[1] / "fixtures" / "sources"

HPOA = (
    "#description: test\n#version: 2026-09-02\n"
    "database_id\tdisease_name\tqualifier\thpo_id\treference\tevidence\tonset\tfrequency\n"
    "MONDO:0011073\tDravet\t\tHP:0001250\tPMID:1\tPCS\t\tHP:0040281\n"
    "MONDO:0011073\tDravet\tNOT\tHP:0000256\tPMID:1\tPCS\t\t\n"
    "MONDO:0010582\tRett\t\tHP:0001263\tPMID:1\tPCS\t\t40%\n"
)
G2P = (
    "ncbi_gene_id\tgene_symbol\thpo_id\thpo_name\tfrequency\tdisease_id\n"
    "6323\tSCN1A\tHP:0001250\tSeizure\t-\tMONDO:0011073\n"
    "4204\tMECP2\tHP:0001263\tDelay\t-\tMONDO:0010582\n"
)


def _write(path: Path, text: str) -> Path:
    path.write_bytes(text.encode("utf-8"))
    return path


# ---------------------------------------------------------------------------
# The row rule of f5f7f28, copied: the reference the same-read parse is held to.
# ---------------------------------------------------------------------------
def _reference_rows(path: Path, skipped: tuple) -> list:
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if line.startswith(skipped):
                continue
            line = line.strip()
            if not line:
                continue
            parts = line.split("\t")
            if len(parts) < 4:
                continue
            rows.append(parts)
    return rows


TRICKY_HPOA = (
    "﻿#description: a BOM before the first comment\r\n"
    "#version: 2026-09-02\r\n"
    "database_id\tdisease_name\tqualifier\thpo_id\treference\tevidence\tonset\tfrequency\r\n"
    "MONDO:0011073\tDravet\t\tHP:0001250\tPMID:1\tPCS\t\tHP:0040281\r\n"
    "   \r\n"
    "\tMONDO:0010582\tRett\t\tHP:0001263\tPMID:1\tPCS\t\t40%\t\t\n"
    "MONDO:0007037\tAchondroplasia\t\tHP:0000256\n"
    "MONDO:0007037\tshort\trow\n"
    "MONDO:0012091\tCDKL5\t\tHP:0001250\tPMID:2\tPCS\t\t3/4\rMONDO:0012091\tCDKL5\t\tHP:0000486\n"
    "# a comment between rows\n"
    "MONDO:0011073\tDravet\t\tHP:0001250\tPMID:9\tPCS\t\t\n"
    "\n"
)
TRICKY_G2P = (
    "gene_id\tgene_symbol\thpo_id\thpo_name\tfrequency\tdisease_id\n"
    "ncbi_gene_id\tgene_symbol\thpo_id\thpo_name\tfrequency\tdisease_id\r\n"
    "6323\tSCN1A\tHP:0001250\tSeizure\t-\tMONDO:0011073\r\n"
    "6323\t\tHP:0001263\tno symbol\t-\tMONDO:0011073\n"
    "  6326\tSCN2A\tHP:0001250\tSeizure  \n"
    "6326\tSCN2A\n"
    "4204\tMECP2\tHP:0001263\tDelay\t-\tOMIM:312750\t\n"
)


class TestTheRowRuleIsUnchanged:
    """G8 at the parser: the same bytes give the same rows, so the same graph."""

    @pytest.mark.parametrize("role,text,skipped", [
        ("phenotype_hpoa", TRICKY_HPOA, ("#",)),
        ("genes_to_phenotype", TRICKY_G2P, ("#", "gene_id")),
        ("phenotype_hpoa", (FIXTURE / "phenotype.hpoa").read_text(encoding="utf-8"), ("#",)),
        ("genes_to_phenotype", (FIXTURE / "genes_to_phenotype.txt").read_text(encoding="utf-8"),
         ("#", "gene_id")),
    ], ids=["tricky-hpoa", "tricky-g2p", "fixture-hpoa", "fixture-g2p"])
    def test_the_structural_rows_are_the_old_loops_rows(self, tmp_path, role, text, skipped):
        path = tmp_path / "file"
        path.write_bytes(text.encode("utf-8"))
        assert list(module._structural_rows(path.read_bytes(), role)) == \
            _reference_rows(path, skipped)

    def test_the_parses_give_what_they_gave(self, tmp_path):
        """Output of the parse itself on the tricky files: pinned literally."""
        parser = HPOAnnotationParser()
        hpoa = parser.parse_phenotype_hpoa(_write(tmp_path / "phenotype.hpoa", TRICKY_HPOA))
        assert hpoa == [
            {"phenotype_id": "HP:0001250", "disease_id": "MONDO:0011073", "frequency": 0.9},
            {"phenotype_id": "HP:0001263", "disease_id": "MONDO:0010582", "frequency": 0.4},
            {"phenotype_id": "HP:0000256", "disease_id": "MONDO:0007037", "frequency": 1.0},
            {"phenotype_id": "HP:0001250", "disease_id": "MONDO:0012091", "frequency": 0.75},
            {"phenotype_id": "HP:0000486", "disease_id": "MONDO:0012091", "frequency": 1.0},
        ]
        gene_pheno, gene_disease = parser.parse_genes_to_phenotype(
            _write(tmp_path / "genes_to_phenotype.txt", TRICKY_G2P))
        assert gene_pheno == [{"gene_id": "SCN1A", "phenotype_id": "HP:0001250"},
                              {"gene_id": "SCN2A", "phenotype_id": "HP:0001250"},
                              {"gene_id": "MECP2", "phenotype_id": "HP:0001263"}]
        assert gene_disease == [{"gene_id": "SCN1A", "gene_symbol": "SCN1A",
                                 "disease_id": "MONDO:0011073", "score": 1.0}]

    def test_a_byte_that_is_not_utf8_still_fails_the_parse_as_it_did(self, tmp_path):
        path = tmp_path / "phenotype.hpoa"
        path.write_bytes(HPOA.encode() + b"MONDO:1\tx\t\tHP:\xff\n")
        with pytest.raises(UnicodeDecodeError):
            HPOAnnotationParser().parse_phenotype_hpoa(path)


class TestTheDigestIsOfTheBytesParsed:
    """BACKLOG 19.13 at its root: one read, and the parse of those bytes."""

    @pytest.fixture
    def replaced_after_read(self, monkeypatch):
        """`read_once` as it is, and then the file replaced at once, as a
        concurrent writer would right after the parser's read."""
        genuine = module.read_once

        def read_then_replace(path, **kwargs):
            read = genuine(path, **kwargs)
            Path(path).write_bytes(b"#version: 2099-01-01\nREPLACED\tx\t\tHP:9999999\n")
            return read

        monkeypatch.setattr(module, "read_once", read_then_replace)

    def test_phenotype_hpoa(self, tmp_path, replaced_after_read):
        path = _write(tmp_path / "phenotype.hpoa", HPOA)
        parser = HPOAnnotationParser()
        annotations = parser.parse_phenotype_hpoa(path)

        assert parser.last_reads["phenotype_hpoa"] == AnnotationRead(
            hashlib.sha256(HPOA.encode()).hexdigest(), len(HPOA.encode()), "2026-09-02")
        assert {a["phenotype_id"] for a in annotations} == {"HP:0001250", "HP:0001263"}
        assert hashlib.sha256(path.read_bytes()).hexdigest() != \
            parser.last_reads["phenotype_hpoa"].sha256, "the file was not replaced"

    def test_genes_to_phenotype(self, tmp_path, replaced_after_read):
        path = _write(tmp_path / "genes_to_phenotype.txt", G2P)
        parser = HPOAnnotationParser()
        gene_pheno, _ = parser.parse_genes_to_phenotype(path)

        assert parser.last_reads["genes_to_phenotype"] == AnnotationRead(
            hashlib.sha256(G2P.encode()).hexdigest(), len(G2P.encode()), None)
        assert {g["gene_id"] for g in gene_pheno} == {"SCN1A", "MECP2"}

    def test_the_file_is_opened_once(self, tmp_path, monkeypatch):
        """No second open stands between what was read and what was parsed."""
        import builtins
        import io

        opened = []
        real_open, real_io_open = builtins.open, io.open

        def counting(file, *args, **kwargs):
            opened.append(str(file))
            return real_open(file, *args, **kwargs)

        path = _write(tmp_path / "phenotype.hpoa", HPOA)
        monkeypatch.setattr(builtins, "open", counting)
        monkeypatch.setattr(io, "open", counting)
        HPOAnnotationParser().parse_phenotype_hpoa(path)
        monkeypatch.setattr(builtins, "open", real_open)
        monkeypatch.setattr(io, "open", real_io_open)

        assert opened.count(str(path)) == 1


class TestTheBuildRefusesWhatItCannotParse:
    """No more silent empty graphs: an HTML page or a file with no row."""

    @pytest.mark.parametrize("method", ["parse_phenotype_hpoa", "parse_genes_to_phenotype"])
    def test_an_html_page(self, tmp_path, method):
        path = _write(tmp_path / "file", "<!DOCTYPE html>\n<html><body>Not Found</body></html>\n")
        with pytest.raises(AnnotationFormatError, match="HTML page") as caught:
            getattr(HPOAnnotationParser(), method)(path)
        assert caught.value.level == "format_ok" and str(path) in str(caught.value)

    @pytest.mark.parametrize("method", ["parse_phenotype_hpoa", "parse_genes_to_phenotype"])
    def test_a_file_with_no_row(self, tmp_path, method):
        path = _write(tmp_path / "file", "#only comments\n\n  \nshort\trow\n")
        with pytest.raises(AnnotationFormatError, match="no annotation row") as caught:
            getattr(HPOAnnotationParser(), method)(path)
        assert caught.value.level == "buildable"

    @pytest.mark.parametrize("method,text,words,level", [
        ("parse_phenotype_hpoa", HPOA.split("MONDO:", 1)[0], "no annotation row", "buildable"),
        ("parse_genes_to_phenotype", G2P.split("\n", 1)[0] + "\n", "no annotation row",
         "buildable"),
        ("parse_phenotype_hpoa", G2P, "gene annotation file", "format_ok"),
        ("parse_genes_to_phenotype", HPOA, "disease annotation file", "format_ok"),
        ("parse_phenotype_hpoa", G2P.split("\n", 1)[1], "no annotation row", "buildable"),
    ], ids=["hpoa-header-only", "g2p-header-only", "gene-file-as-diseases",
            "disease-file-as-genes", "headerless-gene-file-as-diseases"])
    def test_a_header_alone_or_the_other_roles_file(self, tmp_path, method, text, words, level):
        """SRC-R3: the build's parse refuses what `scan` refuses. A header
        line has four or more tab fields, so it is a row of the structural
        form: the parse counted it and built nothing from a file holding only
        its header, or from the other role's file (whose role column holds no
        HPO term). An annotation row is one with an HPO term in the role's
        column, for the parse as for the scan, and the other role's header is
        refused by name."""
        role = method.replace("parse_", "")
        parser = HPOAnnotationParser()
        with pytest.raises(AnnotationFormatError, match=words) as caught:
            getattr(parser, method)(_write(tmp_path / "f", text))
        assert caught.value.level == level and caught.value.role == role
        with pytest.raises(AnnotationFormatError, match=words):
            parser.scan(role, tmp_path / "f")

    def test_unmapped_rows_are_counted_not_refused(self, tmp_path):
        """Rows that do not map to MONDO stay a count, as today."""
        path = _write(tmp_path / "phenotype.hpoa",
                      "OMIM:1\tx\t\tHP:0000001\nORPHA:2\ty\t\tHP:0000002\n")
        parser = HPOAnnotationParser()
        assert parser.parse_phenotype_hpoa(path) == []
        assert parser.last_hpoa_counts["rows_skipped_unresolved_disease_id"] == 2


class TestTheScan:

    @pytest.mark.parametrize("role,name,rows,with_hp,version", [
        # Rows without the header line (A20, T08 2026-11-30).
        ("phenotype_hpoa", "phenotype.hpoa", 24, 24, "2026-09-02"),
        ("genes_to_phenotype", "genes_to_phenotype.txt", 21, 21, None),
    ])
    def test_each_fixture_file_reads_as_its_role(self, role, name, rows, with_hp, version):
        parser = HPOAnnotationParser()
        scan = parser.scan(role, FIXTURE / name)
        data = (FIXTURE / name).read_bytes()

        assert (scan.rows, scan.rows_with_hp_id, scan.declared_version) == (rows, with_hp, version)
        assert parser.last_reads[role].sha256 == hashlib.sha256(data).hexdigest()

    @pytest.mark.parametrize("role", ["phenotype_hpoa", "genes_to_phenotype"])
    @pytest.mark.parametrize("body,words", [
        ("\n  <!doctype html><html><head><title>404</title></head></html>", "HTML page"),
        ('<?xml version="1.0"?><Error><Code>AccessDenied</Code></Error>', "XML or HTML"),
    ], ids=["html", "xml-error"])
    def test_markup_is_refused_at_the_format(self, tmp_path, role, body, words):
        with pytest.raises(AnnotationFormatError, match=words) as caught:
            HPOAnnotationParser().scan(role, _write(tmp_path / "f", body))
        assert caught.value.level == "format_ok"

    def test_bytes_that_are_not_utf8_are_refused_at_the_format(self, tmp_path):
        path = tmp_path / "phenotype.hpoa"
        path.write_bytes(HPOA.encode() + b"OMIM:1\t\xe9t\xe9\t\tHP:0000001\n")
        with pytest.raises(AnnotationFormatError, match="not UTF-8") as caught:
            HPOAnnotationParser().scan("phenotype_hpoa", path)
        assert caught.value.level == "format_ok"

    @pytest.mark.parametrize("role,text,other", [
        ("phenotype_hpoa", G2P, "gene annotation file"),
        ("genes_to_phenotype", HPOA, "disease annotation file"),
        ("phenotype_hpoa", "#Format: entrez-gene-id\tentrez-gene-symbol\tHPO-Term-ID\n"
                           "1\tA\tB\tHP:0000001\n", "gene annotation file"),
    ], ids=["gene-as-disease", "disease-as-gene", "old-gene-header"])
    def test_the_other_roles_file_is_refused_by_name(self, tmp_path, role, text, other):
        with pytest.raises(AnnotationFormatError, match=other) as caught:
            HPOAnnotationParser().scan(role, _write(tmp_path / "f", text))
        assert caught.value.level == "format_ok" and caught.value.role == role

    def test_a_file_with_rows_but_no_hpo_term_is_not_buildable(self, tmp_path):
        """A headerless gene file read as disease annotations: rows, but none
        with an HPO term in the disease file's column."""
        path = _write(tmp_path / "f", "6323\tSCN1A\tHP:0001250\tSeizure\t-\tMONDO:1\n")
        with pytest.raises(AnnotationFormatError, match="no annotation row") as caught:
            HPOAnnotationParser().scan("phenotype_hpoa", path)
        assert caught.value.level == "buildable"

    @pytest.mark.parametrize("head,version", [
        ("#version: 2026-09-02\n#date: 2026-01-01\n", "2026-09-02"),
        ("#date: 2026-01-01\n", "2026-01-01"),
        ("#description: none\n", None),
        ("#version: <script>alert(1)</script>\n", None),
    ])
    def test_the_declared_version(self, tmp_path, head, version):
        body = HPOA.split("\n", 2)[2]  # without its own #description and #version
        path = _write(tmp_path / "phenotype.hpoa", head + body)
        assert HPOAnnotationParser().scan("phenotype_hpoa", path).declared_version == version

    def test_another_role_is_not_scanned(self, tmp_path):
        with pytest.raises(ValueError, match="not an annotation role"):
            HPOAnnotationParser().scan("hpo", FIXTURE / "hp.obo")
