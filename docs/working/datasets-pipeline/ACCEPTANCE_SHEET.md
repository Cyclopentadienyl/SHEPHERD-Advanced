# The Datasets round: the manual acceptance sheet (H01–H11)

**Status (2026-11-30): prepared, not run.** Written at the round's integrated head `3175bff` (T08), with the page,
view, button and field names read from `src/webui/**` there. Nothing below has run on the GB10 or in the owner's
hands, and nothing here says it did. It is the owner's package's part C (`ACCEPTANCE.txt`, H01–H11) in the product's
own words, its part B (the environment, before the owner starts) and an evidence template. It runs after the
external review, by the owner's instruction ([`README.md`](README.md), "Not done here").

**2026-11-30.** Revised at `5802103` (the T08 code fixes and the T07 documents merged) for the probe and sheet
review's T08-R1 to R8, and the names read again from `src/webui/**` there: part B step 6 records the shared
workspaces root's filesystem type itself, since the probe's K3 records only the filesystem of its `--work-dir`
(R1); the probe's K1–K4 run as their jobs run, with the runner's progress file, and K4 checks each refusal's own
words and a third case, a budget too small (R2, R3); part B step 7's copy keeps its role's suffix (R8); H02's quoted
line is the Get footer's (R7); H04's 200 / 50 attempt is a failed build, in the words 2605b12 gave it, and its
screenshot is `H04-build-refused.png` (R5); H10 waits for H09's data job before Stop service and builds again under
another name after the restart (R6); and the names the T08 fixes changed: Workspaces details' **Fine-tune tasks**
row (H04), the receipt's **Rows** count (H02: the header line no longer counted since `eae9f29`), a refused address's
words (H02) and the build's refusal words (H04).

**2026-12-02.** Revised for the browser upload's retirement (the owner's rule of 2026-12-01: the client sees only the
web interface, and every dataset and model exists only on the server): H03 adds its files from the import folder
only (it was "a file from this computer and the import folder"), H07's case file comes from the import folder only
(no **Case file from**), and part B step 7 puts nothing on the owner's desktop. The names are read again from
`src/webui/**` on `wt/pk-retire`: **Add a file** is the import folder's pick, **File in the import folder**, and
**Add**; there is no **From**, **Choose a file…** or **Cancel sending** any more. (2026-12-02, later: the pick draws no
label of its own; **Add a file** is its only visible title, and "File in the import folder" is its screen-reader name.)

**2026-12-02, the package round.** Steps **H12–H15** are added (section 2, after H11) for package export and import
([`../packages/SPEC.md`](../packages/SPEC.md), BACKLOG 91), with the names read from `src/webui/**` on `wt/pk-q` at
`825296d` (`package_panel`'s words). They are not in the owner's package's `ACCEPTANCE.txt`: they are the manual
check the package spec asks for (SPEC H, risk 1), since FAT and exFAT are unverified for the package's no-replace
rename, a folder's fsync and the claim-then-replace of a new file, which no container test shows. They need the GB10,
a second server and a real USB drive. **Prepared, not run**; they run after Codex's review of the round, as H01–H11 do.

**What it does not close.** The ops-wiring round's H01 (the look and feel, Firefox 1550 × 830 included) and H02 (the
GB10 flow) stay pending ([`../ops-wiring-and-ui-ux/README.md`](../ops-wiring-and-ui-ux/README.md)): the steps below are
new data-flow steps, not their sign-off. Firefox was not available in the round's container (the browser checks ran
in Chromium only), so H11 in the owner's Firefox is the first Firefox look at these pages. A screenshot shows a
screen; it does not show that the work was done, and an exit status of 0 is not an artifact check: each step says
what Codex checks on disk beside what the owner looks at.

**Who does what.** The owner uses the GUI only, from the slot's normal launcher, and judges whether it is clear and
comfortable; the owner types no command. Codex prepares the slot, the folders and the test files (part B), collects
the automatic evidence (the probe, digests, logs, the GPU lock) and keeps the record (section 3).

## How the screens are named

- The top tabs: **Diagnosis (clinical)**, **Research (pre-clinical)** and **⚙ Settings**. The research pages, by
  stage: Prepare (**Datasets**, **Training**, **Fine-tune**) and Evaluate (**Test**, **Models**). A path is written
  "Research (pre-clinical) › Datasets", shortened to "Datasets" below.
- **Datasets** has three views, chosen by the switch above its panels: **Workspaces** (the default), **Sources** and
  **Evaluation data**. Each view is a list on the left and the selected item's details on the right, the primary
  action in the panel's footer.
- **⚙ Settings** holds **Data locations** (five rows: Workspaces folder, Results registry, Import folder, Source files
  folder, Training evidence folders) and **Runtime settings** (with **Restart Backend** and **Stop service**).
  *(2026-12-02, on `wt/pk-q`: a sixth row, **Transfer folder**, optional, for H12–H15.)*
- *(2026-12-02, on `wt/pk-q`.)* Packages: **Datasets › Workspaces** has **Import package…** in the list's footer and
  **Export…** in the selected workspace's details; **Models** has **Export with its workspace…** for the selected model,
  which opens an aside; **Models › Order: By family** draws a model's family graph.

## 1. Part B: the environment, before the owner starts (Codex)

Run once, on the day, in this order. Record each answer in `environment.md` (section 3).

1. **Read the slots as they are that day** (B01): each A/B slot's checked-out head, its working tree state, the
   processes running from it (service, jobs; by PID and command line), its saved settings file and where each data
   location comes from (saved, set at start), and which slot was used last. The package recorded A = `ba6e85e` and
   B = `8113620` on 2026-11-29; that is not assumed for the day. Nothing is stopped or changed while reading.
2. **Keep the last used slot for rollback; update the other one** to the tested head. No new clone and no new `.venv`
   unless the installer or the dependencies changed. Checked at `3175bff`: from `8113620` (and from `f5f7f28`) none of
   `pyproject.toml`, `uv.lock`, `deploy.sh`/`deploy.cmd`, `launch_shepherd.sh`/`.cmd` or `scripts/launch/` changed,
   so a slot on that line reuses its accepted environment. From `ba6e85e`, `pyproject.toml` and `uv.lock` did not
   change, but `deploy.sh`/`.cmd` and the launcher did (the completion round's launcher): the environment is reused
   and the launcher's own steps are those of [`../ops-wiring-and-ui-ux/GB10_ACCEPTANCE.md`](../ops-wiring-and-ui-ux/GB10_ACCEPTANCE.md)
   §5 step 1. Recheck these two diffs against the heads actually read in step 1.
3. **The shared workspaces root** (INTERFACE_SPEC §2.8, §6 item 12). Until both slots carry this code, do **not** run
   the other slot's `scripts/build_knowledge_graph.py --workspace …` or `scripts/setup_demo.py` on the shared
   workspaces root: the older code rebuilds a checkpoint-free workspace in place, outside this round's no-overwrite
   rule. Nothing else of the older slot is affected (it ignores and keeps the new settings keys).
4. **A data root and a settings file of the acceptance's own**, never the formal slot's folders: for example
   `~/shepherd-acceptance-<date>/` holding four empty folders (`workspaces`, `registry`, `import`, `sources`), and
   `~/shepherd-acceptance-<date>/settings.json`, which does not exist yet. Hash the account's own settings file
   (and the other slot's, if it has one) now; H10 hashes them again.
   - **The suggested folders.** Settings › Data locations offers **Create suggested folder** for an unset row, which
     names `~/SHEPHERD-data/<workspaces|registry|import|sources>`. If `~/SHEPHERD-data` already exists on this account,
     or any slot's settings name a folder in it, tell the owner not to press it in H01 and to use the prepared
     folders through the path box instead; otherwise the owner may press it, and those folders belong to the
     acceptance from then on.
5. **The owner's entry**: install the candidate slot's desktop entry with the acceptance's settings file,
   `launch_shepherd.sh --install-desktop-entry --settings-file ~/shepherd-acceptance-<date>/settings.json`, so the
   owner starts it by double click with no argument to type (B02). This changes only the acceptance's own entry, not
   how the product starts. Two starts are recorded (B02): **zero setup** (the settings file absent, H01's first start)
   and **kept settings** (H10's restart).
6. **The probe on the candidate slot**, while no managed GPU job runs, as
   [`../ops-wiring-and-ui-ux/GB10_ACCEPTANCE.md`](../ops-wiring-and-ui-ux/GB10_ACCEPTANCE.md) §4 step 1 gives it (its
   dated line of 2026-11-29: the required demo list now has 73 entries, `K1`–`K4` the data-flow checks; real data
   15). Keep `probe-report.json`. K1–K4 run on the synthetic source set over loopback HTTP and say nothing about the
   official sources or the network. K3's `publish` records the type of the filesystem that holds the probe's
   `--work-dir` (K3 publishes in `<work>/k/workspaces`) and whether it answers the kernel's no-replace rename, never
   judged: it is the GB10's workspaces filesystem only if the work directory is on it. **Record the filesystem types**
   too, read-only, in `environment.md`, with `findmnt -no FSTYPE -T <folder>` for (1) the shared workspaces root,
   (2) the acceptance's own workspaces folder (part B step 4's `workspaces`, where H04 and H10 publish; if H01
   creates the suggested folder instead, read that one after H01, since `findmnt -T` prints nothing for a folder
   that does not exist yet) and (3) the probe's work directory, so the three can be compared. Real builds publish
   in their workspaces root, beside their target (`<root>/.build-<job>`, then a rename), so the shared root's type
   is the one INTERFACE_SPEC §6 risk 4 asks for (2026-11-30, review R1), and the acceptance's folder's type says
   whether H04 and H10 took the same publish route (2026-11-30, review CR-1).
7. **The test files** (synthetic only; never patient data), placed by Codex and listed with their SHA-256 in
   `inputs.md`:
   - for H03: one source file already obtained in H02 (or the synthetic one, `tests/fixtures/sources/phenotype.hpoa`)
     copied into the acceptance's import folder under another name **that keeps its role's suffix** (for example
     `phenotype-copy.hpoa`: the import folder offers a role only files with its suffixes, `.obo`/`.owl` for MONDO
     and HPO, `.hpoa` for disease annotations, `.txt`/`.tsv` for gene annotations), and a wrong file in the import
     folder (for example the synthetic `genes_to_phenotype.txt` saved as `disease-annotations.hpoa`, or a saved HTML
     page named `mondo.obo`). Nothing goes on the owner's desktop: the server takes no file from a browser
     (2026-12-02; until then the same bytes went there too, for This computer);
   - for H07: a synthetic supplied case file for the workspace H04 builds, in the import folder only (its cases
     written from that workspace's own ids, as the probe's M4 source is; 2026-12-02: no copy on the owner's
     desktop);
   - for H09: two synthetic HPO queries (HP ids that are nodes of the H04 graph).
8. **The network.** Ask the four official addresses (Sources' configured defaults) for their headers from the slot.
   If they are refused, H02 records **blocked** with the actual error and the rest continues from the import folder;
   the official-source check is then not run, never counted as passed.

## 2. Part C: the owner's steps (H01–H11)

Each step: what to do, what to look for, and what goes into the record (section 3). "Pass" means the step did what
it says and the owner found it understandable; a step that shows something else is recorded with what it showed and
is not rewritten as passed. The step's Codex evidence is collected while the owner works.

### H01. Start, and choose where the data goes

- **Do.** Double-click the acceptance's entry (part B step 5) and wait for the page in the browser. Do not edit any
  file first. Open **⚙ Settings › Data locations**. For **Workspaces folder**, **Results registry**, **Import folder**
  and **Source files folder**: either **Create suggested folder** (only if part B step 4 allowed it), or type the
  prepared folder in the row's path box, **Check**, then **Save**. If a notice says a saved change is pending, press
  **Apply**. Then open **Research (pre-clinical) › Datasets**.
- **Look for.** The page opens with operator controls on (a local start). Each row says *In effect* with its source
  ("Saved in Settings"); Check says what the folder holds before Save. Nothing asks for a command or a variable.
  Back on Datasets, **Workspaces** and **Sources** use the new folders without a restart and say what to do next
  (an empty folder says so and offers **New workspace…**; Sources lists the four roles with none ready). At the
  owner's window the Data locations panel may scroll, with the shared scroll cue (known since the settings lane).
- **Codex.** The account's and the other slot's settings files unchanged (hashes); the acceptance's settings file
  written; the formal folders unchanged (listing before and after); the start's log.
- **Record.** `H01-data-locations.png` (after Save), `H01-datasets-empty.png`, `environment.md` (the zero-setup start).

### H02. Download the four sources

- **Do.** **Datasets › Sources**. Select each of the four roles (**HPO** `hp.obo`, **MONDO** `mondo.obo`, **Disease
  annotations** `phenotype.hpoa`, **Gene annotations** `genes_to_phenotype.txt`) and read its details: what it is, its
  **Configured source** (the address, then its fallbacks and where the address comes from), **Change source…** (open
  it, read, **Close** without saving). Tick the four roles in the **Get** column: the footer's line beside **Get 4
  files** says where they come from, "From each configured source, one after another." (with one role ticked, "From
  its configured source."). Press **Get 4 files**. While it runs, open another page and come back, and refresh the
  browser once.
- **Look for.** Progress in each role's row as real bytes ("23.4 of 53.4 MB" with a bar when the server declared the
  total), "Waiting" for a role not reached yet, one job line in the footer ("Downloading 1 of 4: MONDO", then
  "Downloaded 4 files at hh:mm UTC."), **Cancel download** while it runs. After the page change and the refresh, the
  same job is drawn again. Afterwards each role says **Ready to build** and its **Version** (phenotype.hpoa's
  declared date; "Not declared" for genes_to_phenotype.txt, which declares none, never "—"); **Files (1)** shows the
  12-hex digest with Copy, the declared version, the check state and "Downloaded", the receipt behind "Details ›"
  (**From**, **Size**, **Job**, and for the two annotation files **Rows**: their rows, the header line not counted
  since `eae9f29`). **Workspaces** has no new workspace: a download is not a build.
- **If the network fails.** The role says "✕ Not kept." with why and the addresses tried behind "Details ›", and
  **Retry** is offered; the failure is recorded as it is, and H03 continues from the import folder. It is never
  recorded as passed. The why is the server's, per address: for example "its host name has no answer from this
  machine", or, for an address the server's rule refuses (a host that is not public and not one the deployment
  allows), "the address or a redirect is refused: only public addresses and hosts an administrator allowed are
  fetched" (those words since `13df589`).
- **Codex.** In the source files folder, one `<role>/<sha256>/` per file, each with its receipt
  (`receipt-<time>-<job id>.json`: method `download`, the URL asked for without a query, the hops); the four
  digests; each annotation file's `counts.rows` against the file (tab-separated rows of four fields or more, the
  `#` lines and the header line not counted); the job's record and log tail (no credential or signed query in
  either); the time taken.
- **Record.** `H02-sources-running.png`, `H02-sources-ready.png`, the digests and declared versions in `identity.md`.

### H03. A file from the import folder, a wrong file, a cancel

- **Do.** **Datasets › Sources**, the role of the copied file (part B step 7). In **Add a file**, choose the copy
  in the pick under its title, **Add**, then **Get** (2026-12-02: the pick shows no label of its own). Then the wrong file the same way. (2026-12-02: no file
  comes from this computer any more; this step sent the same bytes from the desktop until then.)
  Last, start a **Get** of MONDO and press **Cancel download** while it runs (Codex may cancel a large download for
  the owner by the same button's job id; the owner need not race the progress bar).
- **Look for.** The same bytes become the same stored file: **Files** still counts one file for the role, with one
  more receipt ("From the import folder"), no second copy. **Add a file** is the import folder's pick and **Add**
  alone: no **From**, no **Choose a file…**. The wrong file is "✕ Not
  kept." with a reason that names what it is (for example a gene annotation file offered as disease annotations, or
  an HTML page) and the next step ("Retry, change the source, or add the file from the import folder."); the file
  kept before for that role stays ready. The cancelled job says "Cancelled at hh:mm UTC. Nothing was kept." and no
  new file is ready to build.
- **Codex.** No new digest directory for the same bytes; one more receipt (`server_file`); nothing left under
  `<sources>/.incoming/` but a running job's own staging; the wrong file absent from the store; the cancelled job's record and its exit.
- **Record.** `H03-same-file.png`, `H03-wrong-file.png`, `H03-cancelled.png`.

### H04. Build a new workspace

- **Do.** **Datasets › Workspaces › New workspace…**. In the form: **Name** (a new name, for example
  `acceptance-<date>`), each of **MONDO**, **HPO**, **Disease annotations**, **Gene annotations** (each option is the
  file's declared version and 12-hex digest; with two ready files the form makes you choose), and **Samples**:
  **Train samples**, **Val samples**, **Val fraction**, **Sample seed**, **Feature size**. First try the demo's
  200 / 50 with Val fraction 0.2 on the official files and press **Build workspace**. The form finds no problem in
  these numbers: how many diseases training gets is known only once the build has read the files and allocated
  them. So the build starts, runs Load MONDO, Load HPO, Read the annotations and Build the graph, and is refused at
  Write the files, with nothing published (A21 met the same refusal with these files: 8,442 diseases allocated to
  training). Then change the numbers to ones that cover the graph (A21 built with 10,000 / 2,500, fraction 0.2, seed
  42: 58 s and about 3.1 GB on the round's container) and press **Build again**. While it runs, open another page and
  come back, and refresh once.
- **Look for.** A problem stands under its field once you changed it, named by the field's label, the first one
  beside the dimmed Build workspace; a refusal keeps the form's values. The running build is drawn as its stages
  (Check the form, Load MONDO, Load HPO, Read the annotations, Build the graph, Write the files, Check the workspace,
  Publish), with what it was started from and **Cancel build**; the refresh draws the same build again. **The 200 /
  50 attempt** ends as a failed build: "✕ Not built: Train samples is 200, which cannot cover the 8,442 diseases
  allocated to training." (the count is the day's files'; 8,442 is A21's), then "Nothing was published. The form
  keeps its values: change what the reason names, then build again.", and behind "Details ›" **Stage** Write the
  files, **Why** (the whole reason, "… Every allocated disease must receive at least one sample. Nothing was
  written.") and **Job**; **Build again** is offered, and no half-built workspace is listed. The field is named by
  its label since `2605b12` (BACKLOG 80, UI ledger DS-9: before it, "num_train=200 cannot cover …"). Done: the new
  workspace is selected with "● New: your build published it.", its details give the sources by digest, the dataset
  fingerprint, the disease split and the samples, **Fine-tune tasks** (since `eae9f29`; for a build with no gene
  fixture: "Disease is ready. Gene and Patients-like-me are not ready: no functional fixture."), and its version
  count. There is no "Suggest counts" yet (INTERFACE_SPEC §6 item 10).
- **Codex.** For the 200 / 50 attempt, the build job's record (failed, its exit) and nothing new under the
  workspaces folder (no workspace and no `.build-*`). One new directory under the workspaces folder after the second
  build, none beside it (no `.build-*`); the workspace check passes (`verify_workspace`, as the probe's K3 runs
  it); its `kg.provenance.json` names the store's four digests from H02; the build job's record and time; peak
  memory if available.
- **Record.** `H04-build-refused.png` (the 200 / 50 attempt's failed build), `H04-build-running.png`,
  `H04-published.png`, the workspace fingerprint in `identity.md`.

### H05. A base training on the new workspace

- **Do.** On the new workspace's details press **Use for training ›**. On **Training**, check that the run bar's
  **Dataset** is that workspace, choose a short run (a few epochs: a function check, not a model), **▸ Start**.
- **Look for.** Training opens with the workspace chosen and nothing else changed (the served model included). The
  start, the progress, the curves and the run's state are readable; the run ends with its checkpoint listed.
- **Codex.** The submitted settings, the device in effect (CUDA), the GPU lock's holder during the run and free
  after, the checkpoint's digest and its record naming the workspace's fingerprint.
- **Record.** `H05-training.png`, the checkpoint digest in `identity.md`.

### H06. Continue or branch, and a disease fine-tune with a frozen control

- **Do.** On **Training**, **Continue…** from the base: choose **Continue** or **Branch** in the drawer, **Check
  checkpoint**, then start it, short. On **Fine-tune**, from the base, the disease task: one run with **Graph
  backbone** Trained and one with **Graph backbone** Frozen, each **▸ Start**, short.
- **Look for.** Each run is listed in the base's family with what it changed or froze ("Frozen graph backbone: only
  the patient encoder and the task head train." for the frozen one). A task the workspace has no real data for is
  shown as such and is not enabled for the step's sake. The demo's gene and patients-like-me fixtures show the
  function, never that the real build produced that training data.
- **Codex.** Each child's record (parent digest, operation, frozen parts), the GPU lock per run.
- **Record.** `H06-family.png`, the children's digests in `identity.md`.

### H07. Evaluation data: the three kinds

- **Do.** **Datasets › Evaluation data**, the new workspace in **Workspace**. **Import version…**: **Kind** Supplied
  cohort version, the prepared case file under **Case file** (the import folder's; 2026-12-02: no **Case file
  from** and no This computer), a **Role**, **Lost terms**, a new **Version label**, **Preview**, then **Import**. Again with **Kind** Generated split, **Role** val.
  Again with **Kind** KG edge set: **Run** and **Checkpoint** the base from H05, **Role** test. Select each version
  and press **Open in Test ›** once.
- **Look for.** **Data versions** lists each with its kind, role, size and import date; **Selected version** gives its
  kind, role, counts, version fingerprint and the measurements its data admits. A form changed after its preview
  says so and dims Import with "Preview again first."; a label already used is refused. No other registry appears:
  Test lists the same versions. A kind the workspace cannot supply says why instead of offering something else.
- **Codex.** Each version under the acceptance's registry (`versions/<label>/`), its manifest digest, its kind and
  role; the KG edge set naming the base's digest.
- **Record.** `H07-versions.png`, `H07-preview.png`, the three manifest digests in `identity.md`.

### H08. Test, register, compare

- **Do.** **Test**: **Workspace**, **Data version**, **Run** → **Checkpoint**, **Measurement** (Disease for the
  supplied version with a disease child; KG link prediction for the KG edge set with the base), **▶ Start test**,
  then **Register this report**. On **Models**, the **Results** segment: pick results of one protocol in **Chosen
  results (Compare shows 5)** and read the comparison under it (**Differences only** on and off); then **Export**
  with **Format** CSV, **⬇ Download**, and again with JSON.
- **Look for.** Each result names its model, version and protocol; the comparison puts only results of the same
  protocol side by side; the export has the identities and data roles as columns.
- **Codex.** The kept reports, the ledger records, the exports' rows against the ledger; no cross-protocol row.
- **Record.** `H08-test.png`, `H08-compare.png`, `H08-export.csv`, `H08-export.json`, the report and ledger digests in
  `identity.md`.

### H09. Load, infer, switch, stop

- **Do.** **Diagnosis (clinical)**: **Load a model…** (or **Change model…**) opens **Load for inference**; choose the
  disease child, **Load this model**. Enter a prepared query in **HPO terms**, **▶ Run Diagnosis**. Change the terms
  and look at the old result. **Change model…** to the other disease child, run again. **■ Stop inference**, then
  **■ Stop inference now**. Meanwhile, from Datasets, start a Get or a build.
- **Look for.** The card names the model and its workspace; a result names the model that produced it, and a result
  of changed terms or another model is marked as not the current one. A new download or build never changes what
  Diagnosis serves. After the stop, no new diagnosis runs on the old model.
- **Codex.** The served identity (digests) before and after each step; the GPU lock held while serving on CUDA and
  free after the stop; the Datasets job running beside inference.
- **Record.** `H09-loaded.png`, `H09-result.png`, `H09-stopped.png`.

### H10. Stop the service and start again

- **Do.** First wait until H09's Get or build has ended (Datasets shows it done or failed): while a data job runs,
  Stop service is off, and beside it "Restart and Stop service are off while a source download runs." (or "… a
  workspace build runs."). Then **⚙ Settings › Runtime settings**, **Stop service**, then **Stop service now**.
  Double-click the same entry again. After the restart: **Datasets › Workspaces › New workspace…** with another
  name (the files and numbers of H04's build), **Build workspace**, and wait for it to end.
- **Look for.** Data locations show the same folders, "Saved in Settings"; Sources lists the kept files and the last
  job as it ended; Workspaces, Evaluation data and Models › Results read as before. Nothing downloads or builds by
  itself. The second build, under another name, is published as its own workspace and leaves the first workspace as
  it was.
- **Codex.** The kept-settings start (B02's second start), the hashes of part B step 4 again (only the acceptance's
  settings file differs), no new job record at the start, the first workspace's files unchanged after the second
  build.
- **Record.** `H10-after-restart.png`, `environment.md` (the kept-settings start).

### H11. Feel and layout, in the owner's Firefox

- **Do.** In the owner's own Firefox, at the usual window, then zoomed or with larger text, then narrower and
  shorter: walk the three Datasets views, the build form, Settings › Data locations, and one running and one failed
  state.
- **Look for.** Toolbar, search, field and help levels, sections, error and empty states, scrolling, focus and the
  next step. The judgement is whether the work can be done and read, not an exact height in pixels. The owner may
  find it uncomfortable even with every test green; that verdict stands as given.
- **Record.** `H11-<view>-<size>.png` as the owner chooses, and the owner's words in `README.md`.

### Packages (H12–H15, 2026-12-02): before them (Codex)

1. **A second server**, "the other server" below: another machine that runs the tested head from its own normal
   launcher, with its own data folders, settings file and results registry, none shared with the GB10 (not the
   GB10's other A/B slot). Record its head, platform and folders in `environment.md`. Its results registry is set
   and usable, so H15 can add test results.
2. **A real USB drive**, formatted **exFAT** for one round trip and **FAT32** for another if both can be had (one at
   least; record which). On each server, the Transfer folder is set to a folder on that drive as the service's
   account mounts it (a desktop automount `/media/<account>/<label>/shepherd`, or a folder on the drive below a fixed
   mount point), saved while the drive is mounted. Record `findmnt -no FSTYPE,SOURCE,OPTIONS -T <transfer folder>` on
   each server in `environment.md`.
3. **What travels**: on the GB10, the H06 disease fine-tune (its base run is its parent) and a kept test result of it
   from H08 on a synthetic version (never patient data). Nothing real or institutional goes on the drive.

### H12. Export a model with its workspace onto the USB drive, and eject (GB10)

- **Do.** **Models**: choose the H06 disease fine-tune, **Export with its workspace…**. Read the aside: the
  **Transfer folder** row ("Drive <label>, folder <name> · … free", never a path), **Include the runs it was trained
  from** ticked, **Include its test results and test data** unticked ("They stay on this server."). Tick the results
  box and read its lines; **Export package**. Watch the stages to the end ("Exported at …"), then follow its steps:
  **Eject the drive on the server's desktop before unplugging it.**, and unplug it.
- **Look for.** The folder named by drive and folder, never a path; the ticked results box says what goes ("N test
  results, measured on M data versions: …") and the duty line, ▲ "Its processed test data may hold case-level
  information. Keeping it safe is the hospital's and your responsibility." (*2026-12-06, the owner's D4: never called
  anonymised*); the job's progress and end are understandable; leaving the page
  and coming back does not stop it; the drive ejects cleanly (no "device busy").
- **Codex.** Before the eject: the package folder on the drive, its `shepherd-package.json` and every member's
  SHA-256 against it (`sha256sum`), no `.incoming/` left on the drive, the filesystem type; the job record and
  progress file (`package_export`, `published`); the export did not take the GPU lock.
- **Record.** `H12-export-form.png`, `H12-export-done.png`, the drive's listing and the package record's digest in
  `identity.md`.

### H13. Import on the other server

- **Do.** On the other server, plug the drive in. **⚙ Settings › Data locations**: the **Transfer folder** row reads
  as usable (not "Not there now"). **Datasets › Workspaces › Import package…**: choose the package, read the preview
  (what it adds here) and leave **Add its test results and test data** as it opens; **Import package**; at the end,
  **Show it in Models ›**. Then eject and unplug the drive.
- **Look for.** The package's state **Complete**; the preview says what it adds before anything is copied; the import
  ends with the workspace and its models added; nothing is half added if it fails (say what it says, and which file).
- **Codex.** On the other server: the workspace's fingerprint (`split_manifest.json`'s digest) and each checkpoint's
  SHA-256 equal the GB10's (H12's `identity.md`); `package-import-<job_id>.json` in the workspace; no
  `.incoming/<job_id>` left under the workspaces folder or the registry; the job record (`package_import`,
  `published`).
- **Record.** `H13-preview.png`, `H13-imported.png`, the digests in `identity.md`.

### H14. The grey lineage

- **Do.** On the GB10, export the same model once more with **Include the runs it was trained from** unticked (read
  its line, "Left out: the other server cannot fine-tune, continue or branch from them."), and import it on the other
  server with its **Workspaces folder** set, for this step only, to a second empty folder Codex prepares (Settings ›
  Data locations, then Apply; H13's import holds the base in the first one), set back afterwards. On the other
  server, **Models › Order: By family**.
- **Look for.** The model lit and selectable; its base drawn grey, "Not on this server", not selectable and offered
  by no list, select or job; the Parent and Family rows say the same; the preview before the import said how many
  earlier runs are not in it.
- **Codex.** The import record's `lineage` (every generation, carried or not); Training, Fine-tune and Test offer no
  grey run.
- **Record.** `H14-by-family.png`, `H14-preview.png`.

### H15. The test results: both boxes, their duty line, the measured mark

- **Do.** On the other server, with H12's package: H13 imported it with the box unticked (its default), so its test
  results were left out ("○ Left out: the model is imported without them."). **Import package…** again with the same
  package and **Add its test results and test data** ticked, and read its duty line: its runs are here already, and
  only its test results are added. (*2026-12-06, the owner's D1: beside the box, before ticking it, the form names
  which test results, each under its model with its data version and when it was measured, and which data versions
  it would add.*) Then **Models › Results**, **Compare**, the **Test** page's result, and the
  model's **Recorded results**.
- **Look for.** The names beside the box match the results and versions the import then adds; ticked, ▲ "Its
  processed test data may hold case-level information. Keeping it safe here is the hospital's and your
  responsibility."; unticked, nothing is added to the results registry. Every carried result reads
  **"Measured on another server · package <name>"** wherever it is shown, never as measured here; a result
  measured on this server never reads so; the counts in the model list and the Diagnosis card count them apart.
- **Codex.** The registry before and after (the versions and reports added only with the box ticked; each added
  report's `imported.json`); the loaded-model route's `where_measured`; nothing under the registry opened with the
  box unticked.
- **Record.** `H15-boxes.png`, `H15-results.png`, `H15-compare.png`, the registry's listing in `identity.md`.

## 3. The evidence template

One directory per run, outside the product code: `docs/working/datasets-pipeline-acceptance-<date>/`, as the earlier
rounds' acceptance records are kept. It holds summaries and digests only: no public source files, no workspace, no
model, no `.venv`, no real or institutional data; the package stays under 30 MB.

| File | What it holds |
|---|---|
| `README.md` | The record table below, the four verdicts (automatic checks, official sources, the owner's feel, GB10 CUDA), each with its own conclusion, and what stays pending |
| `environment.md` | Part B: each slot's head, processes and settings sources that day, the slot updated and the one kept for rollback, the installer diff, the two starts (zero setup, kept settings), the settings-file hashes before and after, and the filesystem types of part B step 6 |
| `inputs.md` | The test files of part B step 7, each with its SHA-256 and where it was placed |
| `identity.md` | The chain of part D: source digests (H02) → workspace fingerprint (H04) → checkpoint digests (H05, H06) → version manifests (H07) → report and ledger digests (H08) → what was displayed and exported → the model loaded for H09's diagnosis |
| `probe-report.json` | Part B step 6's report (K1–K4 among its probes) |
| `H01-…png` … `H11-…png`, `H08-export.csv`, `H08-export.json` | The screenshots and exports each step names |
| `H12-…png` … `H15-…png` | *(2026-12-02.)* The package steps' screenshots; the drive's listing, the package record's digest and both servers' digests go in `identity.md`, and the drive's filesystem type and the other server in `environment.md` |
| `SHA256SUMS` | Every file above |

**The record table**, one row per step (the package's evidence rule, `ACCEPTANCE.txt` part 0):

| ID | Commit | Slot / platform / browser | Data type | Entry | Inputs → outputs (identity) | Result | Where | Limits |
|---|---|---|---|---|---|---|---|---|
| H01 | the tested head | GB10, slot, browser and version | synthetic / public source (never real institutional here) | the desktop entry, Settings › Data locations | folders chosen → settings file | pass / fail / not run / blocked | file names | what it did not cover |

*(2026-12-02.)* H12–H15 take a row each the same way; the Slot / platform column names both servers and the drive's
filesystem (exFAT or FAT32), and a round trip run on both filesystems takes a row per filesystem.

A step that fails keeps its evidence as it was; after a fix, only the affected steps run again, and the row says
which commit each ran on. A step not run, or the owner's feel not given, stays **pending**; neither is written as
accepted to meet a date.
