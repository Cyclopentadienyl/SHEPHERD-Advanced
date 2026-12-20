# A source store 4f634d2 wrote by download

*2026-12-20, KG K01 commit 1 (BACKLOG 123; the K01–K03 design, revision 3, §3.6).* Synthetic. Every file here was
written by the code of commit `4f634d2` (2026-12-09), the revision the GB10 knowledge graph and Base model were built
at, from the four files of [`../../sources/`](../../sources/README.md), **downloaded** over a loopback HTTP server.
Nothing here was edited by hand. It closes the gap `KG_K00_INVENTORY.md` §5.3 names ("A `download` receipt an older
version wrote"): [`../4f634d2/`](../4f634d2/README.md) holds receipts of the method `server_file` only.

| Folder | What 4f634d2 wrote | Read by |
|---|---|---|
| `sources/` | The source store after one Get of the four files by download: each file under `<role>/<sha256>/` with its receipt (`shepherd-source-receipt/1`, method `download`, its `locator` the loopback URL it was fetched from, `resolved` empty: no redirect) | `tests/unit/test_source_store.py` (`TestOlderSlotsStillRead`) |

**How they were made.** On a `git archive 4f634d2` copy, with `HOME` and `SHEPHERD_SETTINGS_FILE` in an empty scratch
folder and no other `SHEPHERD_*` variable set, from a scratch folder outside the copy (`python -IB`). A small server
on `127.0.0.1:18741` served copies of `tests/fixtures/sources` at `/sources/<name>` (one `200` per request, no
redirect), and its log shows one request per file:

```
python -IB <A>/scripts/acquire_sources.py --sources-dir <S> --allowed-host 127.0.0.1 \
    mondo=http://127.0.0.1:18741/sources/mondo.obo hpo=http://127.0.0.1:18741/sources/hp.obo \
    phenotype_hpoa=http://127.0.0.1:18741/sources/phenotype.hpoa \
    genes_to_phenotype=http://127.0.0.1:18741/sources/genes_to_phenotype.txt
```

`<A>` was the archive copy and `<S>` an empty folder. The command printed "kept" for the four files (exit 0). The
store was then copied here unchanged, without its empty `.incoming`. The digests are the sources fixture's
(`15e5afbb…`, `620f4c4f…`, `41ae33b9…`, `64a4eda1…`), the same as `../4f634d2/sources/`'s.

**Never regenerated.** These are an older version's output: a later change that moves them is a change of what an
older version wrote, which never happens. A new format gets fixtures of its own beside these.
