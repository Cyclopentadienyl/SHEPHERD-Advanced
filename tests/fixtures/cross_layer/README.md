# The cross-layer case: one hand-written dataset, followed through every exit

*2026-12-20, KG K01 commit 1* (BACKLOG 123; the K01–K03 design, revision 3, `CROSS_LAYER_CASE.md` and §2.5–§2.7,
which answer Codex's System Blindspots supplement of 2026-12-20). Synthetic, written by hand. Not a MONDO or HPO
release. It is the common acceptance of K01, K02 and K03 (BACKLOG 121's line of that day; rows 123–125): the same
files go through the receipts, the mapping, the evidence, the edges the model sees, the synthesis pool, the ranking
(a target at K+1), the export and an older version's reads. At each exit the expected answer was written by hand
from the rows, and so was what today's code does instead: that difference is the counterexample each step keeps or
removes.

| File | Role | What it holds |
|---|---|---|
| `mondo.obo` | `mondo` | 6 terms (`data-version: releases/2026-11-03`): the root D0 (`MONDO:0000001`) and D1–D5 (`MONDO:9000001`–`9000005`). `OMIM:600003` is an xref of D3 (`equivalentTo`) and of D4 (`relatedTo`): the ambiguous external ID |
| `phenotype.hpoa` | `phenotype_hpoa` | A 5-line header (`#version: 2026-12-20`, `#hpo-version: …/hp/releases/2026-09-01/hp.json`) and 17 rows, lines 6–22: an explicit positive, an only-0/n pair, a NOT and a positive row of one pair, a NOT-only pair, a pair whose two rows come from two raw IDs of one disease (0/4 then very frequent), an Excluded row, the ambiguous ID's two rows, and a control disease |
| `genes_to_phenotype.txt` | `genes_to_phenotype` | 8 rows: GENE1 repeats the non-NOT rows of D1 and D2 (so D1's NOT phenotype comes back through D2's gene row), and GENE2 the ambiguous ID's |
| `../sources/hp.obo` | `hpo` | The sources fixture's 12 terms, read by path as `annotation_cases` reads it |
| `expected.json` | — | The expected answers, one column per step (below) |
| `run_case.py` | — | The case's helpers and, as a script, the exits a test cannot run (below) |

The letters (A = `HP:0001250` … Y = `HP:0001252`), the rows and the answers are `CROSS_LAYER_CASE.md`'s. The digests
of the base files and of the two variants are in `expected.json` (`files`).

## The variants (made from the base files, never kept)

`run_case.source_bytes` makes them: **swapped**, the data rows of `phenotype.hpoa` (lines 6–22) in reverse order;
**qualifiers removed**, column 3 of lines 8 and 10 (the two `NOT`s) emptied and nothing else. A third, **a read
broken once**, refuses the first open of one stored file (`EACCES`, a patched open): the data file or its receipt.

## The expected answers (`expected.json`)

Written by hand from `CROSS_LAYER_CASE.md` §4–§5 before any product code ran. **Never regenerated from product
output**: a change is a recorded change, with a dated line here. Each exit (E1–E8, and the variants) has one column
per step: `today` (`wt/k` before K01, its `src` `768e217f`'s) and `k01`. K02 and K03 add theirs in their own
tests-first commits. A column `{"same_as": "today"}` keeps every answer of today's.

Two readings of the case's words, recorded here (2026-12-20, K01 commit 1):

- **E6, the target at K+1.** The case says it is absent "from the K rows shown, the CSV and the Markdown". The
  cross-layer step's run and its check (finding X1) showed that the target's ID appears inside other rows' paths in
  the Markdown (explanations on) and in the API body, though in no row. So the answer is written as "in no row shown
  (the API's candidates, the CSV's rows, the Markdown's result rows), and not in the CSV at all".
- **E1, the HPO trio's verdict** for an ontology and a phenotype.hpoa of release 2026-09-01 and a gene file that
  declares none: `same` (the design's D1.9, "One HPO release: 2026-09-01"), with "Gene annotations: release not
  known" said beside it.

## Who reads it

`tests/integration/test_cross_layer_case.py`: today's column at every exit the head side reaches (E1–E5, E6's
matching phenotypes, E7b, the variants, the broken read), as plain tests; K01's column as `xfail(strict=True,
raises=AssertionError)` until the commit that makes it pass, which removes that mark. The words a build prints when
its read of `phenotype.hpoa` is refused (an `OSError` there is not one of the build's refusals today) are observed
and pinned there, by hand and as a service job; any raw exception text they carry is a finding for N3 and BACKLOG
116, not fixed in K01.

## The exits a test cannot run: `run_case.py`

E6 (the ranking, which needs a tiny CPU training run), E7a (the CSV and the Markdown of a cut ranking) and E8 (the
reads of an older version's code) run as a script, on a local combined copy of the step's head (the design's §1 and
§2.3), from an empty scratch folder `<S>` outside both trees, with the project's interpreter, `HOME`,
`SHEPHERD_SETTINGS_FILE` and `SHEPHERD_WORKSPACES_ROOT` in `<S>`, `<R>` this checkout and `<T>` a `git archive` copy
of the code that runs:

```
python -I <R>/tests/fixtures/cross_layer/run_case.py files --out <S>/files
python -I <R>/tests/fixtures/cross_layer/run_case.py build --code <T> --files <S>/files/base --workspace <S>/ws/xcase-base
python -I <R>/tests/fixtures/cross_layer/run_case.py trace --code <T> --workspace <S>/ws/xcase-base
python -I <R>/tests/fixtures/cross_layer/run_case.py train --code <T> --workspace <S>/ws/xcase-base
python -I <R>/tests/fixtures/cross_layer/run_case.py rank --code <T> --workspace <S>/ws/xcase-base \
    --checkpoint <the child's last.pt, as train printed it> --out <S>/rank
python -I <R>/tests/fixtures/cross_layer/run_case.py read --code <older T> --workspace <S>/ws/xcase-base \
    --store <S>/sources --settings <S>/settings.json
```

`rank` exits 1 when no case's target ranks 2nd or lower ("not exercised", never a quiet pass). `read` exits 1 when
an older version sees another relation set than today's ten, refuses the workspace, lists another fingerprint,
cannot build from a stored file or cannot read the settings file. Each prints JSON with the file its code was loaded
from. The rest of the old-reader and rollback check (the package import, the generated import's preview, a Retry of
a `release` item) is the step's acceptance, recorded in its `KG_K0x_*.md`.
