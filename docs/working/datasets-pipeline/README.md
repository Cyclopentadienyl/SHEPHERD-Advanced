# The datasets pipeline round (2026-11-29)

**Status (2026-11-29): T00 and CP0 done (self-checked); lanes T01–T05 next.** Built on `claude/datasets-pipeline`,
stacked on `claude/ops-wiring-and-ui-ux` at `f5f7f28`. Nothing of this round is reviewed externally, accepted by the
owner, merged into `main` or deployed.

## What the round is

The owner's plan package, *SHEPHERD Datasets: download, import and build integration* (rev 1, 2026-11-29, checked
against `f5f7f28`; zip SHA-256 `9c9494f4ce1dbfdec71793ab015e6423f829f1e77477eb2ac27273bfd63c6674`, kept outside the
repository), asks for one pass through the whole data path in the GUI:

> start the launcher → set the locations in Settings → obtain the four graph sources on Datasets (download or
> import) → build a new workspace → base training and disease fine-tuning → register evaluation data → test and
> compare → load for inference.

Its goals G1–G9, tasks T00–T08 and checkpoints CP0–CP4 are the package's. The four sources are the ones the formal
build reads today: HPO, MONDO, `phenotype.hpoa` and `genes_to_phenotype.txt`.

## The owner's authorisation (2026-11-29)

The owner authorised the whole package in one message, without approvals in between:

1. The package's scope and default decisions are accepted. T00–T08 run in order; CP0–CP4 are self-checks, and a
   passed one goes on. Existing capabilities are wired in, not rebuilt from an outdated blueprint.
2. Ordinary implementation and interface details are Claude's (names, words, form layout, the suggested storage
   place, upload limits, timeouts and retries), reusing the existing components. Mockups are self-checked before
   building, not approved one by one; the owner's hands-on acceptance comes after delivery. The design stays to the
   standard of the best UI/UX designers.
3. Shared mechanisms may be extended, extracted, moved or renamed, and replaced duplicates removed. No parallel
   pipeline is kept; a CLI or route with real users keeps a thin adapter, not a second copy of the logic.
4. The round's new records (source receipts, data job state, new settings fields) may be designed and wired. That
   does not change the content contract of existing models, evaluation data or training rules: an old record
   without the new facts shows them as unknown.
5. Isolated implementation and tests are allowed: the named public sources, synthetic data, test tools, and
   cleaning up the round's own scratch. Not allowed: real data, models, the GB10, the A/B slots, the user's global
   settings, or updating the core frameworks, CUDA or accelerator packages.
6. Commits and normal pushes on the working branch are allowed. No PR, no merge into `main`, no force push, no
   deploy. The delivery is a fixed head, test results, screenshots, limits and a review package under 30 MB.
7. Questions only for what goes beyond this: a change of research meaning or of an existing content contract, a
   private credential or paid service, or a wider scope. Network, hardware or dependency limits are recorded with
   their evidence and marked unverified.

Within this round, this authorisation and the package replace earlier scope limits they contradict (the ops-wiring
round's "no source or build GUI" among them; INTERFACE_SPEC B09). Dated history is kept, and no manual or GB10
acceptance that has not run is written as passed.

## The branch

- `claude/datasets-pipeline` is stacked on `claude/ops-wiring-and-ui-ux` (the owner's choice, 2026-11-29), so that
  the externally reviewed `f5f7f28` stays a rollback point if this round goes wrong. Ops-wiring is not merged into
  `main`; INTERFACE_SPEC §5.0 says how diffs, words and later ops-wiring commits are handled.
- Each lane works in its own worktree and branch from this branch and merges back in the order of INTERFACE_SPEC
  §5: jobs, settings, sources, build, intake-eval, gui; integration then works on the branch itself.

## Documents

| Document | What it is |
|---|---|
| [`INTERFACE_SPEC.md`](INTERFACE_SPEC.md) | The builders' contract (T00, CP0): the baseline and what is already done, the package's corrections (C1–C23), the one pipeline as code with its signatures, entry → service → artifact → reader, the defaults chosen, the lanes with their files, tests and retirements, and the risks |
| [`mockups/README.md`](mockups/README.md) | The Datasets page's three views as 26 static states in the real shell, their states table and self-check; **self-checked, not owner-approved** |

## Checkpoints

| Checkpoint | Requires (package) | State |
|---|---|---|
| CP0 | T00: the implementation map, the ownership map and the mockups; why the new source folder is not a second registry | **done, self-checked** (2026-11-29): INTERFACE_SPEC's CP0 status |
| CP1 | T01–T03: settings, download and local intake, and job state wired through the common services | not started |
| CP2 | T04–T05: four sources → build → the existing readers → three kinds of version import, every identity traceable | not started |
| CP3 | T06: the GUI walkable from the real launcher; the states matrix and real screenshots | not started |
| CP4 | T07–T08: the final tested head, the retirement check, docs, reproduction material and the manual acceptance sheet | not started |

## Record

| Date | What |
|---|---|
| 2026-11-29 | The owner hands over the package and the authorisation above; the stacked branch is created at `f5f7f28`. |
| 2026-11-29 | T00 done: four code maps, INTERFACE_SPEC, the 26 mockups and their self-check; one completeness review of the spec, its findings settled. CP0 self-checked. This folder is committed; no product code changed. |

## Not done here, and whose

- The owner's hands-on acceptance of the round (the package's H01–H11) and any GB10 run: after delivery, by the
  owner's instruction.
- Ops-wiring's own H01 (the look and feel, Firefox 1550 × 830) and H02 (GB10 and CUDA) stay open; this round does
  not close them.
