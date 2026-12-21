# Medical Knowledge Graph Diagnostic Engine — Cross-Platform Deployment Guide

**Version**: v2.0
**Last updated**: 2025-10-07
**Target environments**: Windows x86 + Blackwell | ARM + Blackwell (DGX Spark)

> **English edition.** The Traditional Chinese original is
> [`deployment-guide.md`](deployment-guide.md), and it is the one `deploy.cmd`
> points operators at. The two are kept in step; where they disagree, the code
> settles it.

---

> **⚠️ Phase C update notice (2026-05)**
>
> Deployment has moved to [uv](https://docs.astral.sh/uv/) as the core package
> manager. **Use `deploy.sh` (Linux) / `deploy.cmd` (Windows) as the primary
> deployment entry point.**
>
> - PyTorch (torch/torchvision/torchaudio) is now managed by uv through
>   `[tool.uv.sources]` in `pyproject.toml` and pinned in `uv.lock`, so versions
>   are identical across platforms.
> - The PyG native extensions (pyg-lib, torch-scatter/sparse/cluster) are still
>   installed by the deploy scripts post-sync, with a graceful skip when no wheel
>   exists and a fallback to `torch.scatter_reduce`.
> - The `pip install` / `python -m venv` examples embedded below (for instance
>   the "DGX Spark setup script" section) are original v2.0 content and are
>   **kept for understanding the mechanics only**. Run `deploy.{sh,cmd}` for an
>   actual deployment.
>
> See also: the `[tool.uv]` section of `pyproject.toml`, `uv.lock`, and the
> "Currently Supported Data Sources" table in `data/external/README.md`.

---

## What this guide is for 🎯

1. **Step-by-step deployment for both environments**
2. **Per-package compatibility analysis and fallbacks**
3. **A complete verification procedure**
4. **A troubleshooting handbook**

---

# Part One: Environment Comparison

## Hardware comparison

| Item | Windows development | DGX Spark edge | Impact |
|------|---------------------|----------------|--------|
| **Processor** |
| Architecture | x86-64 (Intel/AMD) | ARM v9.2 (Cortex-X925 + A725) | ⚠️ Different ISA; some packages need rebuilding |
| Cores | Varies (assume 8-16) | 20 (10+10 hybrid) | ✅ ARM advantage: more cores |
| Clock | ~3-5 GHz | ~3.0 GHz (X925) | ≈ Comparable |
| **GPU** |
| Model | NVIDIA Blackwell (discrete) | Blackwell (GB10 SoC integrated) | ⚠️ Integrated vs discrete changes the API surface |
| CUDA cores | Varies | 6144 | ✅ Sufficient |
| Tensor cores | 5th Gen | 5th Gen | ✅ Same |
| VRAM | 16GB GDDR6 | — | ⚠️ **Windows constraint** |
| **Memory** |
| System RAM | 32GB+ | 128GB LPDDR5X-9400 | ✅ **Large ARM advantage** |
| Architecture | Split (CPU/GPU) | **Unified memory** | ✅ ARM advantage: zero-copy |
| Bandwidth | RAM ~50 GB/s, VRAM ~448 GB/s | **Unified ~301 GB/s** | ≈ Trade-off |
| **Interconnect** |
| CPU-GPU | PCIe Gen4/5 (~32 GB/s) | **NVLink-C2C (~600 GB/s)** | ✅ **Substantial ARM advantage** |
| **Power** |
| TDP | 200-400W (CPU+GPU) | **140W (whole system)** | ✅ ARM efficiency advantage |

### Key observations

#### ✅ **Where ARM (DGX Spark) wins**
1. **128GB unified memory**: larger knowledge graphs load without subgraph sampling
2. **Very high CPU-GPU bandwidth**: NVLink-C2C is ~18× PCIe, zero-copy transfers
3. **More CPU cores**: 20 vs the usual 8-16
4. **Low power**: 140W vs 200-400W

#### ⚠️ **Where ARM (DGX Spark) is harder**
1. **Package ecosystem**: some Python packages ship no ARM wheel
2. **No VRAM isolation**: no discrete VRAM; GPU and CPU share the 128GB
3. **Driver maturity**: ARM + Blackwell is a relatively new combination

#### ⚠️ **Windows x86 limits**
1. **VRAM capacity**: consumer GPU VRAM (typically 8-24 GB) is smaller than DGX
   Spark's 96 GB unified memory. A larger KG (full PrimeKG at 130K nodes / 4M
   edges, say) needs subgraph sampling or batched training; GNN inference still
   runs.
2. **Copy overhead**: CPU ↔ GPU transfers go over PCIe, slower than DGX Spark's
   NVLink-C2C.

---

# Part Two: Package Compatibility

## 2.1 Core dependency matrix

| Package | Version | Win x86 | ARM | Difficulty | Notes |
|---------|---------|---------|-----|------------|-------|
| **Python** | 3.12 | ✅ | ✅ | Easy | Both supported |
| **PyTorch** | 2.10.0 | ✅ | ✅ | Easy | Official ARM+CUDA wheel |
| **CUDA Toolkit** | 13.0 | ✅ | ✅ | Easy | Required by Blackwell |
| **cuDNN** | 9.x | ✅ | ✅ | Easy | Bundled with PyTorch |
| **PyTorch Geometric** | 2.6+ | ✅ | ⚠️ | Moderate | ARM may need a source build |
| **pyg-lib** | latest | ✅ | ⚠️ | Moderate | As above |
| **torch-scatter** | latest | ✅ | ⚠️ | Moderate | As above |
| **torch-sparse** | latest | ✅ | ⚠️ | Moderate | As above |
| **FlashAttention-2** | 2.8+ | ✅ | ❌ | Hard | **No ARM support** |
| **xformers** | 0.0.27+ | ✅ | ⚠️ | Hard | ARM needs a source build |
| **FAISS (GPU)** | 1.8+ | ✅ | ❌ | Moderate | **Deprecated — use cuVS** |
| **hnswlib** | 0.8+ | ✅ | ✅ | Easy | **Deprecated — use Voyager** |
| **Voyager** | 2.0+ | ✅ | ✅ | Easy | Spotify HNSW, cross-platform |
| **cuVS** | 24.12+ | ✅ | ✅ | Moderate | NVIDIA RAPIDS, Linux GPU |
| **transformers** | 4.40+ | ✅ | ✅ | Easy | Fully supported |
| **owlready2** | 0.46+ | ✅ | ✅ | Easy | Pure Python |
| **neo4j** | 5.0+ | ✅ | ✅ | Easy | Pure Python driver |
| **fastapi** | 0.110+ | ✅ | ✅ | Easy | Pure Python |
| **pandas/numpy** | latest | ✅ | ✅ | Easy | Fully supported |

### Legend
- ✅ **Green**: prebuilt wheel, plain `pip install`
- ⚠️ **Yellow**: may need a source build, but workable
- ❌ **Red**: unsupported; needs a fallback

---

## 2.2 Key packages in detail

### 🔴 **PyTorch Geometric on ARM**

> **The formal deployment** installs `torch_geometric` from `uv.lock` at the verified version and
> its native extensions per platform (§4.15). The strategies below are manual fallbacks from the
> planning phase: keep `torch_geometric` at the version `pyproject.toml` pins (`uv sync --inexact`
> restores it) and take the extensions from the index for the installed torch.

**Where things stand**:
- PyG 2.6+ supports ARM in principle, but prebuilt wheels may be missing
- Its extension libraries (pyg-lib, torch-scatter, …) have uneven ARM support

**Installation strategies, in order of preference**:

```bash
# Strategy 1: official wheel (success rate ~60%)
pip install torch-geometric==2.6.0

# Strategy 2: the PyG wheel index (success rate ~80%)
pip install torch-geometric -f https://data.pyg.org/whl/torch-2.10.0+cu130.html

# Strategy 3: build from source (success rate ~95%, takes 1-2h)
git clone https://github.com/pyg-team/pytorch_geometric.git
cd pytorch_geometric
pip install -e .

# Strategy 4: conda (success rate ~70%, not recommended on ARM)
conda install pyg -c pyg

# Strategy 5: install the extensions by hand (most reliable, 2-3h)
pip install torch-geometric

git clone https://github.com/pyg-team/pyg-lib.git
cd pyg-lib && pip install -e . && cd ..

git clone https://github.com/rusty1s/pytorch_scatter.git
cd pytorch_scatter && pip install -e . && cd ..
# and so on
```

**Verification script**:
```python
# test_pyg_arm.py
import torch
import torch_geometric as pyg
from torch_geometric.data import Data

print(f"PyG version: {pyg.__version__}")
print(f"CUDA available: {torch.cuda.is_available()}")

edge_index = torch.tensor([[0, 1, 1, 2], [1, 0, 2, 1]], dtype=torch.long)
x = torch.randn(3, 16)
data = Data(x=x, edge_index=edge_index)

if torch.cuda.is_available():
    data = data.cuda()
    print("✅ PyG on ARM + CUDA: OK")
else:
    print("❌ CUDA not available")
```

**Fallback: DGL**
```bash
# If PyG cannot be installed at all
pip install dgl -f https://data.dgl.ai/wheels/torch-2.10/cu130/repo.html
# DGL's ARM support is better
```

### 🔴 **FlashAttention-2 on ARM**

**Where things stand**:
- ❌ **ARM is not supported**
- The upstream repository states x86-64 only
- Building from source on ARM fails or hangs

**Solution: a three-tier downgrade**

The implementation lives in `src/models/attention/adaptive_backend.py`. It
detects the machine and picks, in order: FlashAttention-2 (x86 only), xformers
memory-efficient attention (the ARM alternative), PyTorch SDPA (the final
fallback), and a manual implementation that should never be reached. All four
present one `compute(query, key, value, attn_mask, dropout_p)` interface, so
callers do not branch on the platform; the backends differ only in the tensor
layout each wants, which the wrapper handles.

**Expected performance (relative to FlashAttention-2 on x86)**:
- FlashAttention-2 (x86): **1.00×** (baseline)
- xformers (ARM): **0.65-0.75×**
- PyTorch SDPA (ARM): **0.45-0.55×**
- Manual (ARM): **0.25-0.35×** (not recommended)

### 🟢 **Vector index: Voyager + cuVS (v3.2)** — detached from diagnosis

> **Note**: FAISS and hnswlib are deprecated. The current architecture uses
> Voyager (cross-platform) + cuVS (Linux GPU).
>
> **Status**: this subsystem is **not on the diagnosis path**. It was detached
> from the inference pipeline by decision; the implementation and its tests are
> retained for the planned natural-language input / vector mapping work. No index
> needs to be built at deployment time, and building one does not change any
> diagnosis result. Background: `docs/RETRIEVAL_AND_CANDIDATE_DISCOVERY_FINDINGS.md`.

**Backend selection**:
- Linux (x86/ARM): cuVS (GPU) → Voyager (CPU fallback)
- Windows: Voyager only (cuVS does not support Windows)

```python
# src/retrieval/vector_index.py (v3.2)
from src.retrieval import create_index, resolve_backend

index = create_index(backend="auto", dim=768, metric="ip")

voyager_index = create_index(backend="voyager", dim=768)
cuvs_index = create_index(backend="cuvs", dim=768)  # Linux only

embeddings = {"entity_1": vec1, "entity_2": vec2}
index.build_index(embeddings)
results = index.search(query_vector, top_k=10)
# Returns: [("entity_id", score), ...]
```

**Installation**:
```bash
# Voyager (required, cross-platform)
pip install voyager>=2.0

# cuVS (optional, Linux GPU; use the cu13 build to match the project's torch cu130)
pip install --extra-index-url https://pypi.nvidia.com cuvs-cu13
```

**Comparison**:
| Operation | cuVS GPU (Linux) | Voyager CPU | Notes |
|-----------|------------------|-------------|-------|
| Build index (1M vectors) | 3s | 30s | cuVS uses IVF-PQ |
| Query (batch=100, k=10) | 1ms | 8ms | Voyager uses HNSW |
| Memory | Low (GPU VRAM) | Moderate (CPU RAM) | — |
| Platforms | Linux only | Cross-platform | Windows is Voyager only |

---

# Part Three: Deployment Scripts

> Both scripts below are original v2.0 content, kept to show the mechanics. For
> an actual deployment run `deploy.sh` / `deploy.cmd`, which drive uv and the
> lock file.

## 3.1 Windows x86 + Blackwell

The `setup_windows.ps1` flow, in order: check CUDA (expects 12.8 for Blackwell),
check Python 3.12, create and activate `.venv`, upgrade pip/setuptools/wheel,
install PyTorch 2.10.0 + CUDA 13.0 from the PyTorch index, verify CUDA is
actually available, install PyTorch Geometric with its extensions from the PyG
wheel index, install FlashAttention-2 with `--no-build-isolation`, then the
remaining pure-Python packages. It finishes by printing the resolved versions and
the CUDA device.

```powershell
pip install torch==2.10.0 torchvision==0.25.0 torchaudio==2.10.0 `
    --index-url https://download.pytorch.org/whl/cu130

pip install torch-geometric pyg-lib torch-scatter torch-sparse torch-cluster `
    -f https://data.pyg.org/whl/torch-2.10.0+cu130.html

pip install flash-attn --no-build-isolation
```

### Manual steps if the script fails

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1

pip install torch==2.10.0 --index-url https://download.pytorch.org/whl/cu130

# PyG option A: the wheel index
pip install torch-geometric -f https://data.pyg.org/whl/torch-2.10.0+cu130.html
# PyG option B: from source
git clone https://github.com/pyg-team/pytorch_geometric.git
cd pytorch_geometric && pip install -e .

# FlashAttention-2 — if this fails, check for Visual Studio Build Tools
pip install flash-attn --no-build-isolation

pip install -r requirements.txt
```

---

## 3.2 DGX Spark (ARM + Blackwell)

The `setup_dgx_spark.sh` flow checks the architecture is `aarch64`, checks CUDA
and Python, creates the venv, installs the ARM PyTorch build, installs PyG
(wheel first, source build as fallback), skips FlashAttention-2 deliberately and
falls through to xformers or SDPA, installs the remaining packages, and attempts
cuVS with a graceful skip:

```bash
pip install --extra-index-url https://pypi.nvidia.com cuvs-cu13 || \
    echo "cuVS install failed; Voyager (CPU) will be used"
```

Platform configuration is centralised in `configs/deployment.yaml`. Hardware
detection (GPU / arch / CUDA) happens automatically at startup in `deploy.sh`
and `scripts/launch/shep_launch.py` — there is no platform config file to write
by hand.

**After setup** (the steps `deploy.sh` and `deploy.cmd` print; 2026-12-09):
1. Name the Workspaces and Source files folders for this shell (a variable set here wins), and
   choose the same folders in ⚙ Settings › Data locations once the system runs (step 5), so the
   service and every shell of this account read them (§4.12, "One set of data locations for
   every entry point"):
   `mkdir -p ~/SHEPHERD-data/workspaces ~/SHEPHERD-data/sources`, then
   `export SHEPHERD_WORKSPACES_ROOT=~/SHEPHERD-data/workspaces SHEPHERD_SOURCES_DIR=~/SHEPHERD-data/sources`
2. Get the four source files into the Source files folder:
   `python scripts/acquire_sources.py mondo=default hpo=default phenotype_hpoa=default genes_to_phenotype=default`
   (the configured URLs; or Datasets › Sources once the system runs). Each is kept by its role
   and SHA-256, the digest Datasets › Sources lists and the folder name under
   `<Source files folder>/<role>/`.
3. Build the knowledge graph from each by its role and digest, into a new workspace `main` in
   the Workspaces folder (`--generate-samples` is not optional: without it training and serving
   refuse the workspace):
   ```bash
   python scripts/build_knowledge_graph.py --workspace main \
       --source mondo=<sha256> --source hpo=<sha256> \
       --source phenotype_hpoa=<sha256> --source genes_to_phenotype=<sha256> \
       --generate-samples --num-train 200000 --num-val 40000
   ```
4. Train a base: `python scripts/train_model.py --workspace main --stage base` (optionally
   `--config <settings.yaml>`), in a shell where the GPU lock is configured, which step 1's
   Workspaces folder does: it refuses without one (§4.11). Then its task models on the
   dashboard's Research › Prepare › Fine-tune, or
   `--stage finetune --task <task> --finetune-from <base run>/checkpoints/last.pt`
5. Launch: `./launch_shepherd.sh` (from any directory; `--install-desktop-entry` adds a desktop
   entry that starts it by double click), then choose the data folders in ⚙ Settings › Data
   locations (§4.12)

*Until 2026-12-09 step 1 here gave the build command with no argument at all, which is refused
(`--workspace` is required, and no source file is assumed).*

There is no shortest-path step: a task model never reads `shortest_paths.pt`, and neither does
the GB10 acceptance probe.

**Things to know**:
- FlashAttention-2 is unavailable on ARM; the downgrade is automatic
- The vector index is detached from the diagnosis pipeline and does not affect
  results; it is retained for future vector mapping work
- The configuration is tuned for 128GB of unified memory

### Manual troubleshooting steps

```bash
uname -m           # expect aarch64
nvidia-smi         # expect a GPU
python3 --version  # expect 3.12.x

python3 -c "import torch; print(torch.__version__, torch.cuda.is_available())"

python3 -c "
from src.models.attention.adaptive_backend import get_attention_backend
print('Using:', get_attention_backend().backend)"
```

---

# Part Four: Troubleshooting

## 4.1 Common Windows problems

### Problem 1: FlashAttention-2 fails to install

```
error: Microsoft Visual C++ 14.0 or greater is required
```

1. Install Visual Studio 2022 Build Tools — <https://visualstudio.microsoft.com/downloads/>,
   selecting "Desktop development with C++"
2. Or use a prebuilt wheel if one exists
3. Last resort: skip FlashAttention and let the backend fall through to PyTorch SDPA

### Problem 2: CUDA out of memory (the 16GB VRAM limit)

```
RuntimeError: CUDA out of memory. Tried to allocate X GB
```

```python
# 1. Smaller batches
batch_size = 8  # down from 32

# 2. Gradient accumulation
accumulation_steps = 4
for i, batch in enumerate(dataloader):
    loss = model(batch) / accumulation_steps
    loss.backward()
    if (i + 1) % accumulation_steps == 0:
        optimizer.step()
        optimizer.zero_grad()

# 3. Subgraph sampling
subgraph = sample_subgraph(full_graph, num_nodes=50000)

# 4. Gradient checkpointing
from torch.utils.checkpoint import checkpoint
output = checkpoint(model_layer, input)
```

### Problem 3: PyG version mismatch

```
undefined symbol: _ZN...
```

```bash
# torch and torch_geometric back to the lock's versions (§4.15)
uv sync --inexact --reinstall-package torch --reinstall-package torch-geometric
# the native extensions from the index for the installed torch
TVER="$(.venv/bin/python -c 'import torch;print(torch.__version__)')"
uv pip install --reinstall pyg-lib torch-scatter torch-sparse \
    -f "https://data.pyg.org/whl/torch-${TVER}.html"
```

---

## 4.2 Common ARM (DGX Spark) problems

### Problem 1: PyG fails to build on ARM

```
error: command 'gcc' failed with exit status 1
```

```bash
sudo apt-get update
sudo apt-get install -y build-essential python3-dev

export MAX_JOBS=10                  # use 10 cores
export TORCH_CUDA_ARCH_LIST="9.0"   # Blackwell

git clone https://github.com/rusty1s/pytorch_scatter.git
cd pytorch_scatter && python setup.py install
```

### Problem 2: unified memory not used correctly

Check that the reported device memory matches the machine's unified pool rather
than a discrete VRAM figure, and that transfers are not being staged through a
host copy.

### Problem 3: attention is unexpectedly slow

Confirm which backend was selected. On ARM, SDPA is roughly half the speed of
FlashAttention-2 on x86, and the manual fallback is far slower again — if
`get_attention_backend().backend` reports `manual_fallback`, neither xformers nor
SDPA was found and that is the problem to fix.

---

## 4.3 The shortest-path table and its hop bound

A workspace built by an earlier version may still hold `shortest_paths.pt`, a precomputed
distance table, and `shortest_paths.meta.json`, its sidecar. **This build neither writes,
reads, refuses nor deletes them.** Serving, training, task measurement and the inventory
(`scripts/audit_checkpoint_family.py --inventory`) are the same with or without them; the
inventory does not list the table as a checkpoint. The GB10 acceptance
(`scripts/probe_deployment.py --m2-acceptance`) reads neither file either: a pair in the
workspace is covered by its check that the workspace is left unchanged (R8). Keep the two
files or archive them, as you like.

No task model needs the table. A disease model ranks every disease of its graph view, and a
gene model computes the exact hop distances it uses from the view in process
(`src/kg/graph_view.py`, `exact_distances`), so building a workspace has no shortest-path
step.

The table's producer, `scripts/compute_shortest_paths.py`, and the reachability audit behind
evidence M5 (BACKLOG item 10), `scripts/audit_sp_reachability.py`, were removed in K8-5. The
last commit that has them is `e02c0f7` (`e02c0f7562b166bf6e69677e51b8bc8ee2f0cb1a`), where
their tests passed before the removal; to rebuild or audit an old table, run them from a
checkout of that commit. `SHEPHERD_SP_HOP_BOUND` is not read; if the service environment
still sets it, it has no effect.

### Checking the result

`GET /api/v1/pipeline/status` reports nothing about the table since K8-4: its
`sp_ready`, `sp_max_hops`, `sp_hop_bound_source`, `sp_kg_binding` and
`eta_configured` fields are removed with the mixture. What it reports is the served
model's own:

| Field | Expected |
|---|---|
| `scoring_mode` | the served model's task: `disease_task`, `gene_task` or `patients_like_me`; a table never changes it |
| `served_identity` | What the loaded pipeline serves (§4.7): `shortest_paths.state` `computed` for a gene model (exact hop distances from its graph view, no table), `absent` for the other two; `settings.eta` the gene model's η, null for the other two |

---

## 4.4 The build provenance record (`kg.provenance.json`)

Every build writes `kg.provenance.json` beside `kg.json`, recording **which
files** the graph was built from.

### Why it exists

`kg.json` has always carried a digest, but a digest only says *which bytes*. Two
machines whose ontologies differ by a deployment date produce different
`kg_digest` values — **the divergence is detected and cannot be explained**.

### What it holds

| Field | Meaning |
|---|---|
| `kg_digest` | SHA-256 of the `kg.json` written in the same build. **This is what binds the record to its graph** |
| `origin` | `files` for a real build, `synthetic` for an in-memory demo or test graph |
| `sources` | Per input: role, filename, content digest, declared version |
| `missing_roles` | For `files`, the roles its sources leave out — always none in a record the pipeline accepts; for `synthetic`, every role, by construction |
| `counters` | Parsing statistics, e.g. `rows_skipped_unresolved_disease_id` |
| `incomplete_by_design` | **What this record deliberately does not cover** |

The four roles are `mondo`, `hpo`, `phenotype_hpoa`, `genes_to_phenotype`, and
**a real build requires all four**: the builder stops without either annotation
file, always loads both ontologies, and stops rather than record an input it
parsed and cannot identify. **The filename is a hint; the digest is the
identity** — a file under the same directory name can be replaced in place.

`declared_version` is the raw `data-version` from an ontology header, and
**absent means `null`**. It is never filled in from the OBO format version.

Read `counters` literally: `rows_skipped_unresolved_disease_id` counts **rows of
`phenotype.hpoa` at one parsing stage**, including deliberately unsupported
identifier types such as DECIPHER. It is **not a count of lost diseases** and not
a total of version mismatches. The builder drops further edges elsewhere when a
node is absent, and those are not in this number.

### What it does not claim

`incomplete_by_design` is written into the file itself: ontology imports resolved
at parse time, parser and builder versions, and graph construction parameters are
all outside it. It is a **list of source files, not a rebuild recipe**.

### Required: training, serving and measurement refuse without it

**Since contract M3b the record is required.** The manifest binds its digest
(`artifacts.provenance` in `split_manifest.json`), and training, serving (with
a model over a workspace) and measurement each check it after their graph
check, reading the file once: its bytes must be the ones the manifest binds,
and its `kg_digest` must name the graph that check verified. Anything else
refuses, before a run directory exists, a checkpoint is read or a model is
built. A refusal names the **binding state**:

| Binding state | Meaning |
|---|---|
| `verified` | The record the manifest binds, naming this workspace's graph. The only state accepted |
| `mismatch` | The file is not the bytes the manifest binds, or it describes another graph — for example two workspaces whose records were swapped in a copy, every file well-formed and only the pairing wrong |
| `unrecorded` | The manifest binds no record |
| `unverifiable` | The manifest binds one and it is not here, cannot be read, or is not a record this revision reads |

A bound record from `files` that leaves one of the four roles unidentified is
refused too, with its binding `verified`: a required input went unidentified.

**The origin is a separate fact, shown beside the binding state, never in
place of it.** `files` means the graph was built from real inputs; `synthetic`
means a demo, a test or the deployment probe built it in memory. A synthetic
workspace is fully bound and passes every check, and is shown as synthetic
wherever its record is shown:

- the training log (`Dataset record kg.provenance.json: binding verified,
  origin synthetic`);
- serving's pipeline configuration and the API's pipeline status
  (`dataset_record`: binding, origin, the record's digest, its sources and
  `incomplete_by_design`);
- the measurement report's manifest (`dataset_record`) and its console summary;
- the inventory (`scripts/audit_checkpoint_family.py --inventory`), which lists
  the record's verdict with its binding state and origin as separate fields;
- since contract M3c, the served identity (§4.7): `dataset_record` `verified`
  with origin `synthetic`, in every diagnosis response and in the API's
  pipeline status;
- the Diagnosis page: a `Synthetic workspace: not a clinical result.` banner
  above the results, the amber `synthetic data` chip on the "Model in use" card
  (the banner again in its Details), and `verified · synthetic` on the dataset
  record's row of the result's identity ("This result"; since M5-2, §4.14);
- the downloadable report: the same banner in its "What produced this result"
  section, and its file name, `diagnosis_SYNTHETIC_<patient>_<session>_report.md`;
- the CSV export: `served_dataset_origin` `synthetic` on every row, and its file
  name, `diagnosis_SYNTHETIC_<patient>_<session>.csv`.

What the record says it does not establish (`incomplete_by_design`) is
displayed, never refused. Nothing is served without a model (since K7): every
served pipeline reads its workspace, and with it this record (§4.7, "No model,
no answer"). The pipeline reload lists `kg.provenance.json` among the required
files.

### Older workspaces

**Not supported.** A workspace whose manifest binds no record is refused as
`unrecorded`, and one whose record is gone as `unverifiable`; there is no
compatibility mode. Rebuild it with
`scripts/build_knowledge_graph.py --generate-samples`. The read-only inventory
lists which of your workspaces are affected before you deploy. *(2026-11-29, on
`claude/datasets-pipeline`, not merged into `main`: a rebuild is a new
`--workspace`; an existing one is refused, §4.5, "Source files and a build from
them".)*

> **History.** Until contract M3b the record was reported and never enforced:
> a status reader (`workspace_provenance_status()`, removed) returned a state
> and nothing refused on it. An earlier version still had the graph verifier
> raise on a broken record before a tensor was loaded, which was withdrawn
> then. The owner's decision reverses that policy for the formal pipeline; the
> graph check and the record check stay separate checks with separate states.

### Relationship to ontology versions

`latest` is a **cache default, not a freshness guarantee** — it means "use the
cached file; download only if absent", and does not check the remote for a newer
release on each call.

## 4.5 Choosing which ontology a build uses

**Name the file.** `--mondo-path` and `--hpo-path` take a path and win over
everything else. A path that does not exist **refuses** rather than quietly
opening something in the cache, so a build cannot succeed with a file you did
not ask for.

With no path, the build searches `paths.ontology_roots` in
`configs/deployment.yaml` and then `--ontology-cache-dir`:

| What is found | What happens |
|---|---|
| Exactly one candidate | It is used, and logged with its `data-version` and digest |
| **More than one** | **Refused**, listing each one's path, `data-version`, digest and any declared imports |
| None, a source configured | Downloaded, checked, then placed in the cache (below) |
| None, no source | Refused, naming the roots searched and saying nothing was attempted |

A **release product** is the ontology it is a product of: `mondo-simple.obo`,
`mondo-base.obo`, `hp-base.obo`, `hp-international.obo` and
`hp-simple-non-classified.obo` are MONDO and HPO candidates like `mondo.obo` and
`hp.obo`. So a root holding `mondo.obo` and `mondo-simple.obo` holds two MONDO
candidates and refuses until one is named.

Files whose names start with `.` are never candidates. A file named like one
ontology that declares another is passed over **with a warning** naming both.

**Nothing is ranked.** Not the order of the roots, not the file's modification
time, and not "the newest `data-version`". Keeping several releases side by side
is supported — that is what naming a path is for — but a build will not pick one
for you.

**This changes an existing behaviour.** A cache directory holding both
`mondo.obo` and `mondo.owl` used to take the `.obo` silently; it now refuses and
asks for `--mondo-path`. A cache ends up holding both when a download fell back
from OBO to OWL, so this is not a rare state. The fix is to add the path
argument; nothing has to be deleted.

**`--force-download` and a path together are refused** — naming a file and
demanding a fresh copy are two different instructions.

### How a download lands

- **Nothing on disk is overwritten that is not this ontology.** If the cache
  path the download would write to (`<cache>/hpo.obo`, say) already holds a file
  that is not an HPO candidate, the build refuses before fetching anything and
  names the file. Move it, or name it with the path argument of the slot it
  belongs to.
- **Checked before it is kept.** The download lands in a hidden file of its
  own next to its destination (`.hpo.obo.<random>.staged`) and is opened with
  the same import and slot checks as any other input. Only a file that passes replaces
  the cached one; one that fails is deleted and the previous file is untouched.
  This holds for `--force-download` too, and for two builds fetching into
  the same cache at once: each checks and publishes only its own download,
  and each records the digest of exactly the file it read.
- **A failed download is reported, never substituted.** If no source delivers,
  the build stops with the manual download route; it does not fall back to
  whatever file happens to be on disk.

Every refusal in this section is printed as a message, not a traceback, and
the build exits with status **2**. *(2026-11-29: these are the ontology
selection refusals; the build's own refusals in "Source files and a build from
them" below exit 1, as its exit table says.)*

### Two refusals a build can now hit

| Refusal | What it means |
|---|---|
| "declares N import(s) and this project requires a self-contained ontology file" | The file names other ontologies to pull in. They are **not** fetched: resolving them would add content this file's digest does not cover, and ignoring them would build a graph missing what they carry while looking complete. Supply a file that declares no imports |
| "declares itself to be X, and it is being used as the Y input" / "carries no `HP:` terms" | The file is not the ontology that slot asked for. Left alone it builds **zero** nodes of that type, with a provenance record that looks complete |

### Where the download URLs live

`configs/deployment.yaml`, under `ontology.sources`. They used to be a constant
in `src/ontology/loader.py`, so a PURL that stopped resolving meant editing
code; now it is a configuration change. Leave the key unset to use the project's
defaults: the OBO Foundry PURL of each of the four ontologies, with the OWL PURL
as a second attempt. A source listed as `hp` is the HPO source.

*Since the Datasets round (2026-11-29; on `claude/datasets-pipeline`, not merged
into `main`):* a role's URLs are read in four layers, role by role
(`src/ontology/settings.py`, `load_ontology_settings`; `docs/CONFIG_AUTHORITY.md`):
a URL given for one run (`acquire_sources.py ROLE=URL`), the URLs saved for the
role in the deployment's settings file (`source_urls`, beside the data locations;
nothing on that branch writes it yet, since the dashboard's page for it is still
being built; *2026-11-29, at `3175bff` on that branch: Datasets › Sources' **Change
source…** writes it, §4.14, "Datasets: Workspaces, Sources and Evaluation data"*),
the `ontology.sources` block above (read for a deployment that set it, written by
nothing), and the built-in list, `DEFAULT_ONTOLOGY_SOURCES`. The built-in list now
names the two annotation files too (`phenotype_hpoa`, `genes_to_phenotype`), and
every entry is `https`: a plaintext first hop lets anyone on the path redirect it
anywhere public, and the `https` form gives the same chain. A URL saved or given
for a run carries no user name, password, query or fragment
(`src/config/kg_sources.py`, `check_source_url`), so no command line, job record
or log can hold a credential. `ontology.allowed_hosts` is still read from this
file only.

Two rules apply to **every request**, including each redirect — and every source
here is a PURL, which *is* a redirect:

- **Scheme:** `http` and `https` only.
- **Destination:** every address the host resolves to must be globally
  routable. A host inside your own network is refused unless it is listed under
  `ontology.allowed_hosts` — which is how you enable an in-house mirror, on
  purpose rather than by accident. List the **bare host name**
  (`mirror.hospital.example`); an entry with a scheme, path, port or `@` can
  never match and is refused when the file is read.
- **Behind a proxy:** if this machine cannot resolve a name itself and the
  request goes to the proxy set in `http_proxy` / `https_proxy` (and the host
  is not in `no_proxy` — an entry may carry a port, `mirror.example:8080`, and
  is matched exactly as Python's own `urllib` matches it), the name is left to
  the proxy, because on a
  proxy-only network external names have no local answer. What the proxy then
  reaches is the proxy's policy. A name that *does* resolve here to an internal
  address is still refused, proxy or not. Without a proxy, an unresolvable name
  is reported as a failed download, not as a policy refusal.

**Not yet delivered:** editing these URLs from the interface. The requirement is
recorded and the backend is built for it — one configuration model, one
download-and-verify entry point that a UI and the CLI would share — but the
interface itself is outside this programme's scope. Until it exists, editing the
file is the way. *(2026-11-29: the Datasets round builds that interface; its back
end, the `source_urls` layer above, is on `claude/datasets-pipeline`, and its page
is not on that branch yet.)* *(2026-11-29, at `3175bff`, on that branch, not merged
into `main`: it is, as Datasets › Sources' **Change source…**, which saves a role's
addresses through the one settings writer; §4.14, "Datasets: Workspaces, Sources and
Evaluation data".)*

**Changing a source does not change what is being served.** Editing a URL,
downloading a file and building a workspace are three separate things, and only
a new build produces a new workspace; putting one into service is the existing
load-and-publish step, unchanged.

### Checking the download on this machine

The tests cover the download rules with controlled responses; only the machine
itself can show that its network, proxy and certificates let a real download
through. The deployment probe has an opt-in phase for that:

```bash
python scripts/probe_deployment.py --work-dir /tmp/shepherd_probe \
    --report probe_report.json --download-only
```

A relative path given to the probe (`probe_report.json` here, or an acceptance's
`--real-workspace <Workspaces folder>/<workspace>`) is taken from the directory you start it in and
made absolute once, before anything runs; one that does not exist from there is refused at once,
not after the training (since Batch 1, BACKLOG 49).

It downloads MONDO and HPO **in full** (tens of megabytes) from the sources in
`configs/deployment.yaml`, through the same path a build uses, into the work
directory — never into your cache or configured roots, and it checks that
afterwards. `--download` adds the phase to a full probe run instead. No GPU is
needed, and a `--download-only` run launches nothing on one: it describes the
software stack and checks nothing about the device, so a GPU problem cannot fail
a download check.

In the report, probes `G1` (MONDO) and `G2` (HPO) each carry an `outcome`:

| `outcome` | Meaning |
|---|---|
| `published` | Downloaded, passed the import and slot checks, and published as the verified bytes. `source_digest` is the exact identity of what arrived; `data_version` is its declared release when that has the standard form (`releases/2026-09-01`, `hp/releases/…`); anything else the file declares is withheld (`data_version_withheld: true`) and only its date kept |
| `refused_by_policy` | Every source was refused by the scheme or destination rule — a configuration decision (`ontology.sources` / `ontology.allowed_hosts`) |
| `transfer_failed` | No source delivered. `attempts` says how each one failed: `host_unresolved` (no DNS answer and no proxy to hand it to), `truncated`, or `transfer_failed` |
| `wrong_ontology` / `imports_declared` | A file arrived and was refused by the slot or imports check |
| `no_source` / `configuration_invalid` | Nothing is configured to fetch, or the configuration could not be read |

`network_at_probe_time` records, per source, whether its name resolves on this
machine, whether the request goes through a proxy, and whether its host is
allow-listed — for the configured URL itself, not for the redirects it leads to
(an `http://` PURL that redirects to `https://` is judged, and proxied, again at
each hop). Sources are identified by their position in the list; the report
names no host, no proxy and no directory. If `G9` finds a change in your cache
or roots it reports which location and how many files, not their names.

### Source files and a build from them (since the Datasets round, 2026-11-29)

**Where this stands.** Checked on `claude/datasets-pipeline`, which is stacked on
`claude/ops-wiring-and-ui-ux`; neither is merged into `main`, and nothing of it is
reviewed externally, accepted on the GB10 or deployed. This section describes the
command line, which stays for automation. The dashboard's Datasets views that run
the same code are still being built and are not described here. *(2026-11-29, at
`3175bff` on that branch, checked there and still not merged into `main`, reviewed
externally, accepted or deployed: those views are built and are described in §4.14,
"Datasets: Workspaces, Sources and Evaluation data"; this section still describes the
command line.)*

**The source files folder** (`SHEPHERD_SOURCES_DIR`, `sources_dir`; Settings › Data
locations, "Source files folder"; §4.12) keeps each of the four files a build reads
once, by its content, with a receipt of how it was obtained. It is an existing
directory outside the repository, and neither the workspaces folder or the results
registry, nor inside or around either.

**Getting the files: `scripts/acquire_sources.py`.**

```bash
python scripts/acquire_sources.py --sources-dir /srv/shepherd/sources \
    mondo=default hpo=default phenotype_hpoa=default genes_to_phenotype=default
```

- `--sources-dir DIR` (required): the source files folder, an absolute path to an
  existing folder.
- `ROLE=SOURCE`, one or more; the roles are `mondo`, `hpo`, `phenotype_hpoa` and
  `genes_to_phenotype`. SOURCE is `default` (the role's URLs as configured, read
  once at the start: see "Where the download URLs live" above), an `http` or
  `https` URL with no user name, password, query or fragment (repeat the role to
  give fallbacks, tried in order, at most four), or the absolute path of a file,
  which is copied, read once while hashed, and never moved or linked.
- `--allowed-host HOST` (repeatable) admits an in-house mirror that the
  destination rule would otherwise refuse; with `default`, the hosts listed under
  `ontology.allowed_hosts` are admitted too.
- `--job-id` and `--progress-file` are what the service's job runner passes; run
  by hand, the command takes a job id of the runner's form
  (`sources-<YYYYmmdd>-<HHMMSS>-<6 hex>`, UTC) and writes no progress file.

Files are taken one after another, in role order. Each arrives whole into the
job's own staging (`<sources-dir>/.incoming/<job id>/`), within its role's size
limit (250 MB; 1 GB for MONDO; MB = 10^6 bytes) and 30 minutes per URL, and is
checked by the build's own reader: an ontology by the loader, with its role and
imports checks; an annotation file by the parser's scan, which refuses an HTML
page, the other annotation role's file, and a file with no row holding an `HP:`
term. A refused or failed URL moves on to the next one; a file that arrived whole
and then fails its check does not. Only a file a build can read is kept:

```
<sources-dir>/<role>/<sha256>/<mondo.obo | hp.obo | phenotype.hpoa | genes_to_phenotype.txt>
<sources-dir>/<role>/<sha256>/receipt-<YYYYmmddTHHMMSSZ>-<job id>.json
```

Its folder is named by its SHA-256, so the same bytes obtained twice are one file
with two receipts, and different bytes are a new folder; nothing is replaced. A
receipt (mode 0644, never rewritten) says how the file was obtained (`method`:
`download`, `upload`, `server_file` or `adopted`), from where (`locator`, and the
redirect hops in `resolved`, without any signed query), when (`acquired_at`), the
version it declares (`declared_version`; none for `genes_to_phenotype.txt`), what
the check counted and the job. The receipt is not part of a workspace: a build's
`kg.provenance.json` records each file's digest (§4.4), and the receipt is found
again by that digest. The command prints one line per role, for example
`MONDO: kept b5a3d8485786 (download, 53,442,278 bytes)`, or the level it reached
and why it was not kept.

| Exit | Meaning |
|---|---|
| 0 | every file was kept |
| 1 | a file was not kept; the others were, and each line says why |
| 2 | an argument or a settings error; nothing was done |
| 130 | cancelled (Ctrl-C), or the service that started it is gone: nothing more is kept, the job's staging is removed, and what was kept before stays |

**The official sources on 2026-11-29.** All four `default` URLs (`DEFAULT_ONTOLOGY_SOURCES`)
were fetched and kept on a CPU container in 15 s; each PURL redirects through
github.com to the release's asset in three hops:

| Role | Release | Size |
|---|---|---|
| `mondo` | `releases/2026-11-03` (58,714 terms) | 53,442,278 bytes |
| `hpo` | `hp/releases/2026-09-01` (19,894 terms) | 10,863,613 bytes |
| `phenotype_hpoa` | `#version: 2026-09-02` | 35,816,037 bytes |
| `genes_to_phenotype` | declares none | 20,821,704 bytes |

These are that day's releases; the sizes change with each one. HPO `2026-09-01`
has 22 non-ASCII bytes, and loading it prints pronto's warning "unsound encoding,
assuming ISO-8859-1 (73% confidence)". The names are still read as UTF-8 and come
out right (that run's graph holds `HP:5200418` as "Folie à deux"), so the warning
needs nothing done (BACKLOG 75).

**Building a workspace: `scripts/build_knowledge_graph.py`, what changed.**

- **An existing `--workspace` is refused before anything is read**, even an
  empty folder, with "… is already there, and a build never replaces anything: a
  workspace is published whole under a name nothing holds, or not at all. Choose
  another name, or move it away if it is not wanted." **Nothing is rebuilt in
  place any more**: automation that rebuilt into one folder now fails, loudly;
  give each build a new name. The build writes into a hidden staging folder beside
  the target (`.build-<pid>-<8 hex>`, never listed as a workspace), checks the
  workspace whole, and renames it to its name in one step that replaces nothing;
  a failure, a refusal or a cancel removes the staging folder.
- **`--workspace NAME` or `--workspace PATH`** (2026-12-09, round 2), one meaning
  with `train_model.py --workspace`: a bare name (no path separator, not
  absolute) is a new workspace of that name in the Workspaces folder in effect
  (§4.12), where Datasets › Workspaces' Build workspace puts one and by the same
  name rule; with no Workspaces folder in effect it is refused. A value with a
  path separator, or an absolute one, is a path as before; `./NAME` builds under
  the current directory. *Until then a bare name was a path under the current
  directory: run in the checkout, it published the workspace in the checkout's
  root.*
- **New flags.** `--phenotype-hpoa-path` and `--genes-to-phenotype-path` name the
  annotation files (each falls back to its fixed name in `--external-dir`).
  `--expect-sha256 ROLE=HEX` (repeatable) gives the SHA-256 a role's file must
  have, whether a path names it or the build chooses it (an ontology from the
  roots, the cache or a download): a file whose bytes are another's is refused and
  nothing is published. `--job-id` and `--progress-file` are the job runner's.
- **The checks before anything is read say every problem at once**: a taken name,
  the feature width, both budgets, the validation fraction and the seed, in the
  words of the service's own check (`workspace_builds.check_build_form`).
- **The sample budgets must cover every allocated disease.** How many diseases are
  allocated is known only once the graph is built, so a budget that is too small
  is refused then, before the publish, with nothing written. On the official
  sources above, at `--val-disease-fraction 0.2`, 8,442 diseases went to training
  and 2,111 to validation, and the demo's `--num-train 200 --num-val 50` was refused
  after about 30 s. A run by hand says it as "--num-train is 200, which cannot cover
  the 8,442 diseases allocated to training. Every allocated disease must receive at
  least one sample. Nothing was written."; a Datasets build names the field by its
  label ("✕ Not built: Train samples is 200, which cannot cover the 8,442 diseases
  allocated to training."). *(2026-11-30: that run, at `d73926d`, printed the words
  from before the T08 fixes, "--num-train=200 cannot cover 8442 allocated diseases;
  …"; the rule and what it refuses are unchanged.)* With
  `--num-train 10000 --num-val 2500` the build took 58 s on that container (peak
  memory about 3.1 GB) and wrote a 262 MB workspace: 57,279 nodes and 619,826
  edges.
- **The publish is the commit point.** From the last check before it, a Ctrl-C is
  held: the build ends as published (exit 0, its summary printed), never half
  done.

| Exit | Meaning |
|---|---|
| 0 | published |
| 1 | refused or failed, this section's refusals among them (an existing `--workspace`, a file whose digest is not the one given, budgets that cannot cover the allocated diseases); nothing was published |
| 2 | an ontology selection or settings refusal (§4.5's subsections before this one), or a command line the argument parser rejects; nothing was published |
| 130 | cancelled (Ctrl-C) before the commit point; nothing was published and the staging was removed |

A build from the source files folder names every file and its digest:

```bash
S=/srv/shepherd/sources
python scripts/build_knowledge_graph.py --workspace /srv/shepherd/workspaces/hpo_2026_09 \
    --mondo-path $S/mondo/<sha256>/mondo.obo --hpo-path $S/hpo/<sha256>/hp.obo \
    --phenotype-hpoa-path $S/phenotype_hpoa/<sha256>/phenotype.hpoa \
    --genes-to-phenotype-path $S/genes_to_phenotype/<sha256>/genes_to_phenotype.txt \
    --expect-sha256 mondo=<sha256> --expect-sha256 hpo=<sha256> \
    --expect-sha256 phenotype_hpoa=<sha256> --expect-sha256 genes_to_phenotype=<sha256> \
    --generate-samples --num-train 10000 --num-val 2500 --val-disease-fraction 0.2
```

Its `kg.provenance.json` then holds the same four digests as the source files
folder. Without the path flags the build keeps its own ways in: the annotation
files from `--external-dir`, the ontologies from the roots and the cache or a
download into the cache (above), which writes no receipt.

**Releases in receipts, the release Get and one resolution (KG K01 part 1, 2026-12-20; BACKLOG 123;
on `wt/k`, not merged into `main`, not reviewed externally, accepted on the GB10 or deployed).**

- **Each new receipt records which release its file belongs to**, in five optional fields after the
  13 an older version reads (the receipt format `shepherd-source-receipt/1`, its methods, levels and
  roles are unchanged, so every older version still reads it): `release` (`YYYY-MM-DD`, or null),
  `release_basis` (`declared`: the file says it; `requested`: the file declares nothing at all and a
  release Get asked for it; `unreadable`: the file declares a version the rule does not read as a
  release; `none`: nothing declared, nothing asked), `release_request` (what a release Get asked
  for; null otherwise), `product` (a download's: the last part of the address asked, such as
  `hp.obo` or `mondo-base.obo`, never a redirect's; an import-folder or Check file's: its own name)
  and `release_rule` (`release-of/1`). Under `release-of/1` HPO and MONDO belong to the date of a
  `releases/YYYY-MM-DD` part of their `data-version`, and `phenotype.hpoa` to that of its
  `#hpo-version:` line (the HPO release it was made with; its `#version:` stays its declared
  version). A declaration without that part (`v2026-09-01`, a bare date, `#version:` with no
  `#hpo-version:`) is never guessed. A receipt written before K01 has none of the five and is
  never rewritten; a release can be read for it at read time, labelled "read now" (the build form
  will show it with part 2). A fact a receipt holds that this version cannot read is said "not
  readable" and never makes the file unusable.
- **A release Get** (`--release ROLE=RELEASE`, repeatable): that role takes exactly one SOURCE, a
  URL or `default`, which is the configured source's release address (`RELEASE_ADDRESSES` in
  `src/ontology/settings.py`, one template per built-in URL; a configured URL the table does not
  know is refused, so give the release's address). One address, never a fallback: a second SOURCE
  is refused (exit 2, "a release is fetched from one address, never a fallback"), and so is a
  release that is not `YYYY-MM-DD`, before it names anything. The file is kept only when it
  declares the release asked, or declares nothing at all (its receipt then says `requested`);
  another release ("it is HPO release 2026-09-01, not 2026-06-01, so it is not kept") or a
  declaration the rule does not read is refused at `format_ok`, and nothing is kept. **The
  addresses in `RELEASE_ADDRESSES` are upstream's convention and were not checked against a real
  release here (no network, 2026-12-20)**: a wrong one only refuses (a 404, or another declared
  release), never keeps another release; check one real release per role on a networked machine
  before relying on it.

  ```bash
  python scripts/acquire_sources.py --release hpo=2026-09-01 hpo=default
  ```

  The service's Retry of a release Get fetches from the address its job recorded, never from the
  source configured now, and says which; Datasets › Sources' "Get a release…", which starts one,
  comes with part 2.
- **`build_knowledge_graph.py --sources-dir DIR`** (with `--source`): each `--source ROLE=SHA256`
  is found in that folder, checked and kept apart as `acquire_sources.py --sources-dir` is; without
  it, in the source files folder in effect, as before. `--sources-dir` without any `--source`, or a
  folder its rule refuses, exits 2 with nothing read or written. Datasets › Workspaces' Build
  workspace and the deployment probe now start the build with exactly these flags (never a path
  flag), so the service, the probe and a command line build from the same resolution of a stored
  file.
- **A build from files named by path** (`--mondo-path`, `--external-dir`, the roots and the cache)
  still works and ends with "Built from files named by path (mondo, hpo): no receipt says where
  they came from. Name stored files with --source ROLE=SHA256." Exit codes are unchanged. Prefer the
  stored files by digest:

  ```bash
  python scripts/build_knowledge_graph.py --workspace hpo_2026_09 --sources-dir /srv/shepherd/sources \
      --source mondo=<sha256> --source hpo=<sha256> \
      --source phenotype_hpoa=<sha256> --source genes_to_phenotype=<sha256> \
      --generate-samples --num-train 10000 --num-val 2500 --val-disease-fraction 0.2
  ```

  How each file was named and its receipts' facts go into `workspace_build.json` (§4.12, "The build
  time: `workspace_build.json`"); `kg.provenance.json`, the bound files and the dataset fingerprint
  are those of the same files built before K01.

*2026-12-21 (KG K01 part 2, BACKLOG 123; on `wt/k`, on the N3 merge, not merged into `main`, reviewed externally,
accepted on the GB10 or deployed):* the dashboard now starts and shows these. Datasets › Sources' **Get a release…**
(operator only) makes a release Get a role's part of the next Get, from the configured source's release address or,
where that source names none, from an address given, and the line beside Get says where from before anything is
fetched. New workspace… names each file by its release, says "(read now)" for a release read for an older receipt,
and shows the HPO trio before the build. A workspace's details offer **Build from these sources…**, which opens New
workspace… with the four files its dataset record names, built by digest as above. See §4.14, "Datasets:
Workspaces, Sources and Evaluation data".

*2026-12-21 (KG K01 part 2, fix round 1, BACKLOG 123; as above):* a build whose stored `hp.obo` or `mondo.obo` the
system refuses to read says so by its class and the administrator's step, in its last words, its job and the build
form's "Not built" line, for a read-only browser and an operator alike: "<the file> cannot be read (permission to read
it is denied). Ask the administrator to check the file's permissions, then try again." (the page names a server path
by its folder, as before). It had
said the system's text ("could not be read (PermissionError: [Errno 13] …: '<path>')"). The service log has the
file and the exception.

*2026-12-21 (KG K01 part 2, fix round 2, BACKLOG 123; as above):* so does a build whose read of any of its four input
files the system refuses where the build itself reads it (an ontology where it is loaded, after the check that
identifies it, the open-file limit included; an annotation file where it is parsed), whether its files are named by
`--source` or by path flags or it runs as Datasets' build: "The HPO ontology (hp.obo) cannot be read (permission to
read it is denied). Ask the administrator to check the file's permissions, then try again. Nothing was written."
(exit 1; "The disease annotation file (phenotype.hpoa) cannot be read (…)" for an annotation file). It had ended
with Python's traceback, which carried the system's text and the file's path, and the job and the build form had
said "An unexpected error, written to the service log with this job's whole output (job …)" with "Ref:
PermissionError". A job's output no longer holds that line for a refusal the build says by its class; the service
log keeps the whole output, the exception once.

*2026-12-21 (KG K01 part 2, fix round 3, BACKLOG 123; as above):* so does a build whose ontology file the system
refuses to read at the check that identifies it, as a permission change made before the build does: "The HPO
ontology (hp.obo) cannot be read (…)" (exit 1), where it had ended "Ontology selection stopped the build:" with the
file's server path and the words of fix round 1 above (exit 2). A build that finds its ontologies under the roots or
in the ontology cache never passes over a file there that the system refuses to read and whose name names that
ontology: it stops with the same words and fetches nothing, where it had skipped the file and downloaded from the
configured source in its place (a workspace of another release, published) or, offline, ended with the download's
error. A job whose locale's encoding is not UTF-8 (an ASCII locale, Windows' cp950) keeps Python's text out of its
record, status and "Not built" line too; the service log draws such a refusal's traceback after "|: ".

*2026-12-21 (KG K01 part 2, fix round 4, BACKLOG 123; as above), correcting the paragraph before:* "never passes over"
held there only for a file whose name names the ontology. Now a build never passes over anything the system refuses
on its way to an input file, and stops with the refusal's class and step, exit 1, nothing fetched or published: a
folder it searches (a configured root, the ontology cache) that cannot be listed or checked ("The folder cache,
searched for the HPO ontology, cannot be listed (permission to list it is denied). …"; it had been passed over, and
another release downloaded and published, or the command ended with Python's text); any file there with an ontology
suffix that is not hidden and that the system refuses to check or read, whatever its name ("The file
hp_2026-09-01.obo, in a folder searched for the HPO ontology, cannot be read (…)"); a file there that is a symlink
loop ("The HPO ontology (hp.obo) cannot be checked (the system could not check it). …"); a file named by a path flag
or `--external-dir` in a folder the account may not search ("The gene annotation file (genes_to_phenotype.txt)
cannot be checked (permission to check it is denied). …"; Python's text before); and `--force-download` or the
fallback download, whose check of the cache is the same, before anything is fetched. A named file that is itself a
symlink loop still reads as not there ("does not exist", "was not found"). A download into a cache the account can
read but not write still ends with the system's text (a write, not covered here). A build job's record and status no
longer add "An unexpected error … Ref: PermissionError" beside a refusal of the source files folder or of a stored
file that began after the build started.

*2026-12-21 (KG K01 part 2, fix round 5, BACKLOG 123; as above), correcting the paragraph before:* a download into a
cache the account can read but not write no longer ends with the system's text: the build stops before anything is
fetched, "The folder cache, searched for the MONDO ontology, cannot be written (permission to write it is denied).
Ask the administrator to check the file's permissions, then try again. Nothing was written." ("cannot be created"
for a cache that is not there under a folder it may not write). A folder searched that is a symlink loop (a
configured root, the cache) stops the build too ("cannot be checked (the system could not check it)"), where it was
passed over and another release downloaded and published. Both ontologies are chosen, and each annotation file
opened once, before anything is downloaded, so a refusal of any of them is said with nothing fetched. A
`--sources-dir`, or a source files folder in effect, that is a symlink loop says "cannot be resolved (the system
could not resolve it). Ask the administrator to check the service log for the cause, then try again." where it said
Python's text. A store folder refused is named by its file, "--source hpo: the directory for the hpo file
620f4c4f08ec cannot be listed (…)", never by its server path (Datasets › Sources and an export's plan say it so too).
A build job's record, status and "Last output" no longer hold the refusal's log line, which named the file's server
path; the service log keeps it, after "|: ". The build's own progress lines still name its files.

**`scripts/setup_demo.py`** publishes the demo the same way and **refuses an
existing demo** (exit 1, nothing written: "setup_demo: refused: … is already
there, …"): move it away, or name another folder with `--output-dir`. It used to
rewrite a demo with no trained runs in place.

**Until both A/B slots carry this code**, do not run the other slot's
`build_knowledge_graph.py --workspace` or `setup_demo.py` on a workspaces folder
the two slots share: that older code still rebuilds a workspace with no
checkpoints in place, outside this guarantee.

## 4.6 File permissions of the files a build and the service write

The split manifest, `kg.provenance.json`, the evaluation ledger, the UI config and
the ontology cache are all written to a temporary file and renamed into place, so
a reader never sees a half-written one.
They are published with the mode a plain `open()` would give them:

- **a new file** gets the directory's policy — the umask (commonly `022`, which
  gives `0644`), or the directory's default ACL where it has one;
- **a rewritten file keeps its mode** — an operator's `chmod 600` stays `600`,
  and a group-shared `640` stays `640`.

From September 2026 until this was fixed, these files were published `0600`,
readable only by the account that wrote them. Files written in that window keep
that mode; if the service reads them as another account, `chmod 644` (or `640`
with a shared group) them once.

**What renaming cannot reproduce.** The rewritten file is a new file: it is
owned by the account that wrote it, in that account's group — or the
directory's group, if the directory is setgid — and extended ACL entries on the
old file are not copied. For a service that runs as a different account from
the one that builds, give both a shared group and make the workspace directory
setgid, or set a default ACL on it. The reading account also needs search
(`x`) permission on every directory above the file.

**While it is being written**, the temporary file already has the mode the
published file will have, so anyone who may read the file may read the partial
copy too. And **the directories must not be writable by accounts you do not
trust**: an account that can rename files in them can substitute a file
between its write and its rename, as it could before this change.

## 4.7 What produced a diagnosis: the served identity (since contract M3c)

Since contract M3c (2026-10-16) every diagnosis carries a **served identity**:
the checkpoint, the graph, the workspace manifest, the shortest-path term and
the dataset record that produced it, by digest or identifier, the scoring mode
and the serving settings in effect — **each part stating its state in words**.
The pipeline builds it from the reads it took when it was built; nothing is
hashed again when a result is produced, and nothing is filled in with
"unknown".

### The diagnose response changed

`POST /api/v1/diagnose`:

- **`model_version` is removed**, with no replacement string. It always read
  `1.0.0`, whatever was served. A client that read it must stop.
- **`served_identity` is added** and is always present. It is copied from the
  result the response answers with, never from the service's shared state, so
  a reload that lands while a request runs cannot relabel its answer.
- **It is never `null`** (since K7): every answer comes from a model. With no
  pipeline served — nothing configured, a graph named without a model, or a
  build that failed — `/api/v1/diagnose` answers 503 with the reason, and so
  does `/ready`; `/health` stays 200 so the service starts and a model can be
  loaded. The illustrative "demo answer" the service used to give when nothing
  was configured (`demo/v1`, `Pipeline not fully initialized - using mock
  data`) is removed.

The service's own version (`1.0.0` in `/health`, `/` and the Swagger title) is
the API's version, not the identity of what is served.

### The diagnose response is one kind of the result union (Batch 4; tasks since K3–K4)

`POST /api/v1/diagnose` answers one kind of result, named by `result_kind`, with
`result_schema_version` 3 (`docs/working/results-review/SPEC_1_RESULTS_REVIEW.md`
§2.1). The kind follows the model served; each kind carries its own values and
refuses another kind's. The format version changes with the response's shape: 3
since K8-4r marks K8-4's change, in which the served identity's `shortest_paths`
kept only its `state` (`build_id` and `max_hops` are gone). A strict client of
version 2 refuses a version-3 body at that field, beside the keys that differ;
the Diagnosis page's Markdown report names the version of the response it keeps.

| `result_kind` | Answered when | Each candidate's values | On the result |
|---|---|---|---|
| `disease_task/v1` | a model finetuned for the disease task is served | `score`, the disease head's score (in [−4, 0], uncalibrated) over every disease of the model's graph view; the evidence fields explain a row and change neither the score nor the order | `tie_policy` |
| `gene_task/v1` | a gene task model is served; it ranks the request's `candidate_genes` | `score` = η × `embsim` + (1 − η) × `sp_similarity`; `embsim`; `sp_similarity`; `mean_distance`, the exact mean hop distance computed from the model's graph view | `sp_bounds`, `tie_policy` (η is the served identity's `settings.eta`) |
| `patients_like_me/v1` | a patients-like-me model is served, with a reference cohort version | `similarity` (in [−4, 0], uncalibrated); `case_id`, the recorded `phenotypes`, diagnosis and `causal_genes` | `reference_cohort`, `tie_policy` |

The path-reasoning answer (`path_reasoning/v1`, a graph served with no model) and the demo
answer (`demo/v1`) are removed since K7: with no model there is no answer (503, above). The
mixture's answer (`served_mixture/v1`: `served_score`, `model_term`, `sp_term`, `eta`,
`candidates_reached`), which a checkpoint without a model spec was served with, is removed since
K8-4: such a file is refused at load (below, "No model, no answer").

- **Removed, with no alias:** `confidence_score`, `gnn_score`, `sp_score`,
  `reasoning_score` and `confidence_label` (now `evidence_label`, inside
  `evidence_package` too). A client that read them reads the kind's own fields
  instead.
- **Refusals.** A model term the service cannot compute (a phenotype the graph
  knows with no row in its node mapping) or a score that is not finite refuses
  the result: HTTP 500,
  its `error` starting with the code (`MODEL_TERM_UNAVAILABLE: …`,
  `NON_FINITE_SCORE: …`). On a verified workspace these states are not
  expected. An input with no phenotype in the graph is refused as before
  (`No valid phenotypes after validation`). An unknown id is always listed in
  `phenotype_input.unknown`, and stated as a warning (`Unknown phenotype: …`)
  when the request is answered; when no id is known, the warning is the
  refusal.
- **`phenotype_input`** (received, unknown, repeats removed, used) is in the
  response; null when a request was refused before its phenotypes were mapped.

### Its parts and states

```json
"served_identity": {
  "scoring_mode": "disease_task",
  "checkpoint": {"state": "verified", "sha256": "<SHA-256 of the checkpoint read>"},
  "graph": {"state": "verified", "kg_sha256": "<SHA-256 of kg.json>",
            "split_manifest_sha256": "<SHA-256 of split_manifest.json>"},
  "shortest_paths": {"state": "absent"},
  "dataset_record": {"state": "verified", "origin": "files",
                     "sha256": "<SHA-256 of kg.provenance.json>"},
  "settings": {"device": "cuda:0", "device_requested": "auto", "eta": null,
               "max_path_length": 4, "path_length_penalty": 0.9,
               "max_paths_per_candidate": 10,
               "use_direct_path_optimization": true,
               "phenotype_normalisation_version": 1}
}
```

**A served model is always read from a checkpoint over a workspace verified with its dataset
record** (since K7), so those three parts have one state each; only the shortest-path part
varies, and it follows the scoring mode.

| Part | State | Meaning | Values |
|---|---|---|---|
| `checkpoint` | `verified` | The model was built from one read of a checkpoint whose record matched the served graph (contract M2.4) | `sha256`: that read's digest |
| `graph` | `verified` | `kg.json` and `split_manifest.json` were each read once, and the graph's digest matched the manifest | `kg_sha256`, `split_manifest_sha256` |
| `shortest_paths` | `computed` | The gene task's exact hop distances, computed in process from the model's graph view (no table) | none |
| | `absent` | No shortest-path term contributes to the score (the disease and patients-like-me tasks) | none |
| `dataset_record` | `verified` | The record the manifest binds, naming the served graph (§4.4) | `origin` (`files` or `synthetic`); `sha256` of `kg.provenance.json` |
| `scoring_mode` | — | `disease_task`, `gene_task` or `patients_like_me`: the served model's task | |
| `settings` | — | The serving settings that change scores, as in effect | below |

The checkpoint states `supplied_in_memory` and `absent`, the graph states `unverified` and
`in_memory`, and an `absent` dataset record are removed since K7, with the in-memory seams and
the path-reasoning answer that produced them. The shortest-path state `verified` with its
`build_id` and `max_hops`, and the scoring modes `gnn_plus_shortest_path` and `gnn_only`, are
removed since K8-4 with the mixture that produced them.

`settings`:

- `device`: where the model ran — torch's name for the device its parameters
  are on (`cuda:0`, `cpu`).
- `device_requested`: what was asked for — `auto` when nothing was named,
  `cuda`, `cuda:N` or `cpu` (§4.8).
- `eta`: the mixing weight in effect — the gene task's η (from its model spec);
  null for the disease and patients-like-me tasks, which mix nothing.
- `max_path_length`, `path_length_penalty`, `max_paths_per_candidate`,
  `use_direct_path_optimization`: path discovery and path scoring — the
  evidence paths shown for a disease row. The path aggregation setting (`aggregation_method`) is gone since
  K7: nothing ranks by an aggregate of path scores.
- `phenotype_normalisation_version`: the rule applied to the phenotype list
  before scoring (currently `1`).

The parts cannot contradict each other: each scoring mode has exactly one
shortest-path state (`computed` for `gene_task`, `absent` otherwise), and an
identity that says otherwise is refused when it is built.

### The same field in the pipeline status

`GET /api/v1/pipeline/status` carries `served_identity` for the pipeline loaded
now, beside its other fields (`scoring_mode` and `eta_effective`, equal to the
identity's scoring mode and `settings.eta`; `dataset_record`; `checkpoint_meta`
with its `device`, …). It is null when nothing is loaded. **The status says where
serving stands** (since the ops-wiring round, 2026-11-12): `serving` (`not_loaded`,
`serving`, or `stopping` while a stop lets the accepted diagnoses finish), `loading`,
`in_flight` (accepted diagnoses still running), `holds_gpu_lock` (this service's CUDA
inference holds the GPU lock; no lock path, the route is open), `not_serving_reason`
(the reason `/diagnose` and `/ready` refuse with, null while a model is served; it names no
path) and, since the B4 stage of that round (2026-11-14), `not_serving`, the same reason in
parts (`state`: `stopping`, `loading`, `not_loaded`, `stopped`, `load_refused` or
`startup_refused`; `lead`, its first words; `at`; `model_sha12`; null while a model is
served), from which the Diagnosis card shows its state and lead. `weight_transfer` (also since
B4) is the served checkpoint record's weight transfer as the model lists show it, each part
trainable or frozen, read once at load; null when nothing is served or the record names none.
The table and mixture
fields (`sp_ready`, `eta_configured`, `sp_max_hops`, `sp_hop_bound_source`,
`sp_kg_binding`) and `fingerprint_warnings` are removed since K8-4. **The status
describes what is loaded now, and a reload replaces it.** To know what produced a
given result, read that result's own `served_identity`, or its report or CSV, not
the status.

### How to read it

- **A normal deployment** reads: checkpoint `verified`, graph `verified`,
  dataset record `verified` with origin `files`, the task's scoring mode
  (`disease_task`, `gene_task` or `patients_like_me`) with its shortest-path
  state, device `cuda:0`, requested `auto` or `cuda`.
- **Compare the digests with the files you deployed**: the SHA-256 of the
  checkpoint, `kg.json`, `split_manifest.json` and `kg.provenance.json` equal
  the identity's digests.
- **Anything else is stated, not hidden**: origin `synthetic` is a generated
  workspace, not clinical data (§4.4); device `cpu` was asked for explicitly
  (§4.8).
- **What it does not establish** is displayed under the identity, as the
  contract's claim boundary: "Checked: these files are the ones their records
  name, and the records agree on the relations marked ✓. Not checked: who
  changed them, or anything a person able to edit both files and records could
  alter." The dashboard's identity drawer marks a verified part "● verified",
  and its boundary names that mark in place of ✓.

### No model, no answer

Since K7 a graph is never served without a model (the path-reasoning fallback
is removed, closing the open policy question B-2), and nothing is served from
a model or graph handed over in memory. A service started with
`SHEPHERD_KG_PATH` and no `SHEPHERD_CHECKPOINT_PATH`, or with nothing
configured, publishes no pipeline: `/api/v1/diagnose` and `/ready` answer 503
with the reason, `/health` answers 200, and the Diagnosis page offers "Load a
model…". A reload that fails keeps the model in use and its ready state. **A diagnosis
never loads a model** (since the ops-wiring round): loading is the start-up's (a model
configured in its environment) or an operator's (a reload). The reason says which state the
service is in: nothing loaded, a load in progress, a stop letting the accepted diagnoses
finish ("Inference is stopping …"), inference stopped by an operator or a restart, a load
that was refused, or a start-up whose configured pipeline could not be initialized (naming
the GPU lock's holder when that refused it); the details of a refused build are in the
service log and the operator's reload response, not in this open reason.

**A checkpoint without a model spec (a ShepherdGNN history file) is refused at
load** (since K8-4), at startup and on a reload with or without a task, before
any model is built: "written before the model spec: not readable by this build;
start a new run" (since K8-7b, 2026-11-08, the one phrase every refusal of such a file gives). A
file from before the provenance contract, which records no training inputs either, is refused
first for that ("records no training_input_digests"). A refused startup publishes nothing (503,
above); a refused reload leaves the model in use serving. Such files stay on disk and listed,
with their SHA-256, records and usage history, as a record this build cannot read ("Record not
readable", with that phrase; no longer "History · never run" since K8-7b); the mixture that used
to serve them is removed.

**A checkpoint whose record names one input two ways is refused the same way**
(since K8-4r), for example a `data_roles.kg` that differs from its
`training_input_digests.kg`: "the record contradicts itself: data_roles.kg …
differs from training_input_digests.kg …". Serving, measurement and training
(finetune, resume, extend, branch) read the record through one reader, so none
of them uses such a file, whichever of its two claims is wrong. Two models of
one graph trained on different cases are not affected: each agrees with itself.

### In the Diagnosis tab and its exports

The WebUI shows **the result's own identity**, never the status's:

- **Banners above the results**, one per state that must not be missed:
  `Synthetic workspace: not a clinical result.` and `What produced this result
  was not reported.` for a response without the field (a server from before
  M3c), in sentence case since T06 (their mark and tone make them stand out).
  The no-trained-model and demo banners are gone since K7, and the
  no-shortest-path-table banner since K8-4, with the answers they described.
- **A badge above the results** (since M5-2) compares the result's whole
  identity, part by part, with the model in use as the "Model in use" card last
  read it: "Produced by the model in use", "Produced by an earlier model or
  pipeline — N parts differ ›", or "Cannot check against the model in use yet"
  with its one reason. Its › opens the identity drawer on "This result": each
  part beside what is in use now, the full digests with Copy and the claim
  boundary; "Not a certified medical device; decision support for a qualified
  clinician." is the results footer's, in view beside the drawer, said once
  (§4.14, "Diagnosis (clinical)").
- **The query as used** (since T02, names since T06): under the warnings,
  "Used (n)" lists the phenotypes the result scored, each name first and its id
  muted, and "Not used (n)" each entry it did not, with why (not an HPO id, not
  in the model's graph, a repeat). Names come from the served graph, read when
  the result arrives and only while the graph served is the result's own (by its
  `kg_sha256`); otherwise the page shows ids. The report says the same
  ("Phenotypes used", "Phenotypes not used"), and so does the CSV (below).
- **What is served now** is on the page's "Model in use" card (§4.14). Since
  M5-2 the Model Configuration accordion (its path fields, Load / Reload, Save
  Config and Reset) and the header's "Serving now" line are gone: an operator
  changes the model with "Change model…" on the card, which lists the
  server's workspaces and their checkpoints and reloads only what the server
  lists. Save Config's route, `/api/v1/pipeline/config`, is retired (since the
  ops-wiring round, 2026-11-12): the file it wrote was read by nothing, at start-up
  or on a page. A `.shepherd_ui_config.json` you have is left as it is, and
  nothing remembers "the last model" (§4.11, "CUDA inference holds the lock").
- **The Markdown report** has a "What produced this result" section before the
  candidates: the same banners, a Part | State | Value table with digests in
  full (`sha256:<64 hex>`), the claim boundary and the fixed statement. An
  absent part is written as its state and the reason, never left blank. It
  keeps the inference time ("Inference time (ms)"), which the page no longer
  shows (since T06), and a disease's "Phenotypes" k/N and named direct paths.
- **The kind's label above the table** says what the Score column holds: "Disease
  task model: every disease of the model's graph ranked by its Score
  (uncalibrated); paths only explain the rows shown", "Gene task model: your
  candidate genes ranked by their Score (uncalibrated), the model's similarity
  mixed with shortest-path proximity", "Patients-like-me model: the reference
  cohort's patients ranked by Similarity (uncalibrated); a shared causal gene is
  not implied". The columns follow the kind: Score for the disease task; Score,
  model similarity and SP similarity for the gene task; Similarity for
  patients-like-me.
- **A refused result** (`MODEL_TERM_UNAVAILABLE`, `NON_FINITE_SCORE`) is shown as
  one sentence naming the code and the node; nothing is ranked.
- **The CSV** carries the identity in columns (below).
- **File names** carry the state a copied file must not lose:
  `diagnosis_SYNTHETIC_<patient>_<session>.csv` / `_report.md` for a synthetic
  workspace; otherwise unchanged (the `diagnosis_DEMO_…` name went with the demo
  answer, K7).

### The CSV's candidate columns (Batch 4)

The candidate columns are the result kind's, and every row names the kind:

| Kind | Candidate columns, in order |
|---|---|
| `disease_task/v1` | `result_kind`, `rank`, `disease_id`, `disease_name`, `score`, then the evidence columns |
| `gene_task/v1` | `result_kind`, `rank`, `gene_id`, `gene_name`, `score`, `embsim`, `sp_similarity`, `mean_distance`, `sp_bounds_lower`, `sp_bounds_upper` |
| `patients_like_me/v1` | `result_kind`, `rank`, `case_id`, `similarity`, `disease_id`, `disease_name`, `causal_genes`, `phenotypes`, `reference_cohort_label`, `reference_cohort_version_sha256`, `reference_cohort_samples_sha256`, `reference_cohort_patients` |

The `path_reasoning/v1` (`path_score`) and `demo/v1` rows are gone since K7, and the
`served_mixture/v1` rows (`served_score`, `model_term`, the `sp_term_` columns) since K8-4.

The evidence columns are `evidence_label`, `evidence_mode`, `evidence_summary`,
`min_path_length`, `num_direct_paths`, `supporting_genes` and `matching_phenotypes`
(`num_analogies` is gone since K8-4, with the analogy evidence). After every kind's
candidate columns come, since T06, the query's two: `phenotypes_used` (the ids the
result scored, `; `-joined) and `phenotypes_not_used` (each entry not used with its
reason, empty when every entry was), the same on every row; `not_reported` in both
for a response that gave no account of its phenotypes. A path count is
empty when no evidence package was built (explanations off). `score` and
`similarity` are candidate columns, not part of the identity block below. A gene result's SP
bounds and a patients-like-me result's reference cohort version are the same on
every row.

### The CSV's identity columns

The CSV keeps **one header row** and no preamble. The result kind's candidate
columns come first (above); 18 columns follow, each holding one part of the
identity, **the same on every row**:

| Column | Holds | When the identity holds null |
|---|---|---|
| `served_scoring_mode` | `disease_task`, `gene_task` or `patients_like_me` | — |
| `served_checkpoint_state` | `verified` | — |
| `served_checkpoint_sha256` | `sha256:<hex>` of the checkpoint read | — |
| `served_kg_state` | `verified` | — |
| `served_kg_sha256` | `sha256:<hex>` of the `kg.json` read | — |
| `served_split_manifest_sha256` | `sha256:<hex>` of the `split_manifest.json` read | — |
| `served_sp_state` | `computed` or `absent` | — |
| `served_dataset_record_state` | `verified` | — |
| `served_dataset_origin` | `files` or `synthetic` | — |
| `served_dataset_record_sha256` | `sha256:<hex>` of the `kg.provenance.json` read | — |
| `served_device` | the device in effect (`cuda:0`, `cpu`) | — |
| `served_device_requested` | `auto`, `cuda`, `cuda:N` or `cpu`, as asked | — |
| `served_eta` | the mixing weight in effect | `none` (a disease or patients-like-me model, which mixes nothing) |
| `served_max_path_length` | integer | — |
| `served_path_length_penalty` | number | — |
| `served_max_paths_per_candidate` | integer | — |
| `served_direct_path_optimization` | `true` or `false` (`use_direct_path_optimization`) | — |
| `served_phenotype_normalisation_version` | integer (currently `1`) | — |

- **Digests are written in full with a `sha256:` prefix** (`sha256:<64 hex>`).
  The prefix names the algorithm and stops a spreadsheet reading an all-digit
  digest as a number.
- Booleans are `true` / `false`; numbers are written as the API sends them
  (`0.7`, `1.0`).
- **No identity cell is empty.** A value the identity holds as null is written
  as a word (the candidate columns keep their earlier convention, where an empty
  cell means no value):

| Word | Written when |
|---|---|
| `none` | nothing applies: no η for a model that mixes nothing |
| `not_reported` | every `served_` column of a response that carried no `served_identity`, or a value one left out |

The words for a model or graph supplied in memory (`none` digests, `not_stated`), for no model
and for the demo answer (`demo`), and the `served_aggregation_method` column, are gone since K7.
The `served_sp_build_id` and `served_sp_max_hops` columns, and the word `absent` they were
written with, are gone since K8-4 (the table's build id and hop bound left the identity), so the
columns after `served_sp_state` sit two places earlier than in a file written before.

- A text cell that a spreadsheet would run as a formula — one starting with
  `=`, `+`, `-`, `@`, a tab or a carriage return — is written with a leading
  `'`. This covers the free-text candidate columns too; numeric columns are
  unaffected.

## 4.8 The serving device (`SHEPHERD_DEVICE`)

**CUDA is a requirement of this project, and serving does not substitute the
CPU for it** (since contract M3c, 2026-10-16; training refuses the same way
since M3a).

| Value | Meaning |
|---|---|
| unset, empty or `auto` | CUDA. **Refused** on a host without CUDA |
| `cuda`, `cuda:N` | That CUDA device. Refused without CUDA |
| `cpu` | The CPU, asked for explicitly: **for development only** |
| anything else | Handed to torch as given, as training does |

Where it is set:

- **At startup**: `SHEPHERD_DEVICE` in the service's environment.
- **On a reload**: the request's `device` (`POST /api/v1/pipeline/reload`). Null
  or blank falls back to `SHEPHERD_DEVICE`, and then to `auto`; a blank variable
  counts as unset too. The request's five fields, and the 422 for any other, are in
  §4.14 ("The reload request").

**When it is checked**: whenever a checkpoint is to be served, before anything
is read — the service settles the device before it parses `kg.json` (a reload,
right after its file check, before automatic selection reads any candidate
checkpoint), and the pipeline again before it reads the workspace or the
checkpoint. A refused
startup publishes nothing and `/api/v1/diagnose` answers 503; a refused reload
leaves the served pipeline serving. The refusal reads:

> Serving device 'auto' requires CUDA, which is not available here. Hardware
> acceleration is a hard requirement for deployment and CUDA is currently the
> only supported backend, so serving does not substitute the CPU for it. On a
> development host, start the service with the CPU device (Settings › Stop
> service). Ref: SHEPHERD_DEVICE=cpu, or device 'cpu' in a reload request
> (deployment guide §4.8)

It names no path, so while nothing is served it is also the reason the Diagnosis
card, its Details and `GET /api/v1/pipeline/status` give for the refused load,
as the GPU lock's refusal is; a refusal whose words can name a server path is
said only in the operator's reload response and the service log.

**Hardware acceleration is required for deployment, and CUDA (NVIDIA) is currently the only
supported backend.** That is the present scope, not a permanent limit. torch's ROCm builds also
name their device `cuda`, but they have not been verified here. Another accelerator would be
adapted and accepted on its actual hardware, with its own selection rule; until then no other
backend is offered, and none is substituted silently (`docs/working/BACKLOG.md`, item 24).

**The served identity records both** (§4.7): `settings.device_requested` as
asked (`auto` when nothing was named) and `settings.device` as in effect, the
device the model's parameters are on (`cuda:0`, not just `cuda`). The status's
`checkpoint_meta.device` stays.

> **Behaviour change (M3c).** A host without CUDA that served with no device
> named used to fall back to the CPU without refusing or warning, after
> reading the checkpoint and building the model; only the log and the status's
> `checkpoint_meta.device` said so. **It is now refused.** A CPU development host must set `SHEPHERD_DEVICE=cpu` (and send
> `"device": "cpu"` with a reload, or leave it null so that variable applies).
> A literal `auto`, which used to reach torch and fail there, is the same
> request as unset. The WebUI has no device selector.
> `scripts/setup_demo.py --train-model` ends with how to open the demo in the
> dashboard and load the disease child it trained (a base, then one disease child,
> since K7) in Diagnosis › Load a model…; a demo trained with `--device cpu` says the
> dashboard must then be started with `SHEPHERD_DEVICE=cpu`, after the one already running is
> stopped (Settings › Stop service): a running dashboard keeps the device it was started with,
> and a second start of the same configuration only opens it (since the T08 review; it used to
> say only to start it so, which changed nothing while the dashboard that saved the folder ran).
> The command serving it
> from the API alone follows as a "Ref:", with the device they were trained on (since T08;
> it used to print only that command).

### What the acceptance checks of the inference lifecycle: W12 (since the ops-wiring round)

The GB10 acceptance's demo part requires **W12**, after the research comparison's L8 and
before S1: the inference lifecycle of §4.11 across processes, on the probe's device. It starts
a service of its own as the launcher does, in mode M1, with a workspaces root of its own (so a
GPU lock of its own), the device set and no model configured for start-up, over a copy of the
demo workspace holding a copy of the demo's disease child, and goes through the service's own
routes and `train_model.py` with that root:

- with no start-up model the service serves none (`/ready` 503);
- the child loaded: **on CUDA** the status says it holds the GPU lock and the lock names the
  service's inference, and both a job runner start (`POST /api/v1/training/start`) and a
  `train_model.py` are refused naming inference, nothing started or written; **on the CPU**
  nothing is held, and a job runner start and a `train_model.py` each run a short training to its
  end beside the served model (pure CPU inference excludes nothing);
- a corrupt checkpoint named for a reload is refused, and the model (and on CUDA the lock) is
  kept;
- diagnoses sent by eight clients across `POST /api/v1/pipeline/stop`: each is answered by the
  model or refused (503) with the stopping or stopped reason, every client's diagnosis sent after
  the stop answered is refused, and the stop says released only with nothing in flight and the
  lock free. Diagnoses run one at a time (in worker threads, under one run lock; a diagnosis
  waiting for it is already accepted, and a stop waits for it too). W12 loads the child again and
  stops again (twelve stops at most) until a stop counts at least one accepted diagnosis that
  finished first, so the stop's wait for it is observed, not assumed. The resources reading then is recorded, not judged;
- a short training then runs to its end, and the child loads again;
- on CUDA, a reload on the CPU gives the lock back and one on CUDA takes it again.

A failed W12 leaves the acceptance incomplete. Its fields are listed for this round's GB10
field contract at its close.

### What the acceptance reads of serving: S1 (since research comparison Stage 10b)

The GB10 acceptance (`scripts/probe_deployment.py --m2-acceptance`) ends its demo part with
**S1**, a minimal reading of what serving a task model takes (BACKLOG 64). It starts the
service as the launcher does, with the demo's disease child configured at startup and a
workspaces root of its own (so a CUDA start-up load holds a GPU lock of its own, never the
deployment's), checks that the service is ready and serves that child, and then reads:

- the **cold start**: from the launch to the first `/health` answer, which includes building
  the pipeline;
- the **warm-up** (the first 5 diagnose requests) and the **steady state** (the next 50), sent
  one at a time: each request's time to its whole answer, and the service's own
  `inference_time_ms`, with their median, smallest and largest;
- the **service process's memory**: its resident size (VmRSS) at readiness and after each phase,
  and its peak since it started (VmHWM), from `/proc/<pid>/status`; and the allocator variables
  it was started with.

On CUDA a request's time already includes the device's work: the service copies the scores to
the host before it answers. torch's own allocator counters (`max_memory_allocated`) live inside
the service's process, and no route exposes them, so S1 records them as not obtainable, with
why. Any reading S1 cannot take is recorded as a state with its reason, never as a number.

**S1 is informational.** It is in neither of the acceptance's required lists, has no threshold
and judges nothing, so a slow or large reading never leaves the acceptance incomplete. It fails
only when it could not read the child at all: the service did not start, was not ready, or did
not serve that child. It then sends no request, and its report entry keeps what it read before
(the cold start, `/ready`'s answer) and says of every later reading that it was not taken. Even
then it does not fail the run: the probe's exit status never counts S1, and the console prints
its failure as an INFO line. Its readings are the demo child's, for one query and one cold
start. They are not the real workspace's model, not concurrent load and not a capacity
decision. What they do not cover is listed beside them in the report (`not_covered`), and their
fields are in `docs/working/research-comparison/GB10_ACCEPTANCE.md` §2.1.

---

## 4.9 Test cohorts: import, measure, record (since contract M4)

Since contract M4 (2026-10-16) a checkpoint is tested from the command line on a **registered
test cohort version** — MyGene2, the institution's offline cohort, or a synthetic cohort for an
acceptance — and its result is recorded beside the checkpoint. The flow is:

1. `scripts/import_cohort.py` previews, then commits, a cohort version mapped to one workspace's
   graph;
2. `scripts/measure_scorer.py --mode PROTOCOL --cohort LABEL --registry DIR` measures the
   checkpoint on it by a protocol this build implements that the model's capabilities admit,
   and keeps the full report;
3. `--record`, or later `scripts/record_evaluation.py --report`, registers the report in
   `evaluations.json` beside the checkpoint;
4. the Diagnosis page's "Model in use" card shows the loaded checkpoint's recorded tests as a
   state (since M5-2; the records themselves are listed under Research › Evaluate › Models).

The commands run on the machine, by the operator. Since M5-2 the dashboard's Research ›
Evaluate › Test page runs the same import, measurement and registration from a browser, each an
operator control D8 checks (§4.13, §4.14); no API request imports, measures or records
anything. *(2026-11-29, the Datasets round, on `claude/datasets-pipeline`, not merged into `main`:
the import moved to Datasets › Evaluation data, for every kind below, with a supplied cohort's
case file from the Import folder or sent from this computer; Test keeps the measurement and the
registration, and its **Import a version…** opens that view; §4.14, "Datasets: Workspaces,
Sources and Evaluation data". 2026-12-02: the case file comes from the Import folder only, the
browser upload retired.)*

### The registry

The registry is a directory **you create**, given to every command as an **absolute path outside
the repository**. A relative path, a path that does not exist, and a path that resolves inside
the repository (through a symlink too) are refused. Nothing creates it for you, and no request
names it. The commands take it as `--registry`; the service reads the Results registry chosen in
⚙ Settings › Data locations, or `SHEPHERD_REGISTRY` when it is set at start, which wins (§4.12),
checked by the same rule.

**The commands need the deployment's registry too** (since the M5 review, BACKLOG 37): a report is
registered (`--record`, `record_evaluation.py --report`, the Test page), and `measure_scorer.py
--cohort` measures, only in the deployment's registry, the one the service reads (§4.12). The
two are compared as resolved paths, so `--registry` through a link to that directory is
accepted, while a copy of the registry, or the same directory reached through a bind mount or
another mount, is another registry and is refused before anything in it is read. A
`measure_scorer.py --cohort` run resolves `--registry` once, when it is allowed to start, and
reads and writes through that directory: a link retargeted while the run takes the GPU lock or
starts the device does not move it. With no
registry set for that command (no `SHEPHERD_REGISTRY` in its environment and none saved in
Settings › Data locations), every such command is refused. A command run by the account that runs
the service reads the registry saved in Settings, as the service does (since 2026-11-16, §4.12);
otherwise set `SHEPHERD_REGISTRY` for it to the service's value (§4.11):

```
measure_scorer: refused: --cohort measures a version of the deployment's registry only, and no results registry is set here, so which registry is the deployment's cannot be told. Choose it in Settings › Data locations, which the service and the commands of the same account read, or set SHEPHERD_REGISTRY for this command to the service's value. [...] Nothing was read or written.
```

The directories below it are checked too. Each one (`sources/`, `versions/`, a version's
directory, its `reports/` and each run directory) is resolved again just before anything is
written into it or a version is read from it. It is refused when a link takes it into the
repository, or outside the directory it belongs under: the registry, or for `reports/` and a
run directory, the version's own directory. A link that stays inside the registry is
followed. The refusal says what had already been written, for example only the source copy.
These checks run just before each write, not atomically with it, so a link swapped in at that
moment is not caught. The registry is yours, on this machine, with one writer at a time.

It holds patient-level data — the source file kept verbatim, the mapped samples and the per-case
ranks — so create it where only the accounts that run these commands can read it (for example
`mkdir -m 700 /srv/shepherd/cohorts`). Its files are published as §4.6 describes: staged, then
renamed into place, with the directory's permission policy.

```
<registry>/
  sources/<sha256>.json                  the source file's bytes, verbatim, named by their digest
  versions/<label>/cohort.json           the version manifest, written last: it makes the version exist
  versions/<label>/samples.json          the mapped samples (a generated split's: the workspace's file), bound by cohort.json's digest
  versions/<label>/pairs.bin             a KG edge set's pairs instead of samples (below), bound the same way
  versions/<label>/split_manifest.json   a generated split's copy of the workspace's split manifest (below), bound the same way
  versions/<label>/task_fixture.json     a generated split's copy of the workspace's gene fixture record, when it keeps one (below), bound the same way
  versions/<label>/task_fixture_samples.json   that fixture's rows of the split, bound the same way
  versions/<label>/reports/<run id>/     one directory per measurement: ranks.json (a KG edge set's run: scores.bin), then report.json
```

**A version never changes.** A label is used once. A `versions/<label>/` without `cohort.json`
is an interrupted import: every command refuses it, and the importer names it so you can remove
it before reusing the label. No command deletes anything in the registry.

### The source file: `shepherd-cases/1`

The importer reads one format, the project's shared import format. Its name says how a file is
laid out, not where its cases come from: a synthetic cohort and a converted real one are written
the same way (a real source gets an adapter that writes this format):

```json
{
  "format": "shepherd-cases/1",
  "cases": [
    {"case_id": "c001", "phenotypes": ["HP:0001250", "HP:0001263"], "disease": "MONDO:0011073"}
  ]
}
```

- Exactly these keys, at both levels. `case_id` is a non-empty string of printable text (no
  control or format character, no separator other than the space, no lone surrogate), unique
  in the file; `phenotypes` a non-empty list of `HP:` + seven digits; `disease` `MONDO:` +
  seven digits.
- **Anything that does not fit refuses the import as a whole**, with every problem listed by case
  index and case id; nothing is written. A problem says where a value is wrong (the case, the
  field, the position) and what type it was or which rule it broke, **never the value**, so a
  refusal never prints a phenotype or a diagnosis. A case id that is not printable text is
  shown escaped.
- **A disease given as `OMIM:`, `ORPHA:` or `Orphanet:`** also refuses the import as a whole,
  naming the namespace and the number of cases: the graph's diseases are MONDO terms, and this
  revision does not translate. Real formats (MyGene2's, the institution's) are converted to this
  format by an adapter, written once samples exist (`docs/working/PLAN_TEST_RESULTS.md` §4.9).

### Import: preview, then commit

```bash
python scripts/import_cohort.py --registry /srv/shepherd/cohorts \
    --workspace <ws> --source /srv/intake/cases.json \
    --label mygene2-2026-10 --role mygene2 [--partial-phenotypes keep|exclude]
```

`--workspace <ws>` is the workspace listed under that name in the Workspaces folder in effect
(`--data-dir PATH` names one by its path instead), and `--registry` left out is the Results
registry in effect (2026-12-09; §4.12, "One set of data locations for every entry point").

Labels and roles are lowercase identifiers (letters, digits, `_`, `-`, `.`; at most 64
characters); a supplied cohort's role may not be `train` or `val` (a KG edge set's role is its
part of the split, and a generated split's the split it is, below).

**The preview writes nothing.** It maps every case against the graph the workspace manifest
binds, through the same readers and checks as training and serving, and prints:

- the source cases, the cases eligible for ranking, and the excluded cases **by category, each
  with its case id and reasons** (on this machine only: case ids appear, phenotypes and diseases
  do not; a case id that is not printable ASCII is printed escaped):
  - `ground_truth_absent` — the case's disease is not a disease node of this graph;
  - `phenotype_unmappable` — no term maps, or, with `--partial-phenotypes exclude`, some term does
    not;
- the HPO terms that did not map (an obsolete or alternative id is not a node, so it is one of
  them), the cases ranked on fewer terms than they listed, and the repeats removed (a term listed
  twice counts once, phenotype normalisation rule 1);
- the graph's four digests, the dataset record's origin and digest, and its HPO and MONDO
  entries;
- a **preview id** and the exact commit command.

`--partial-phenotypes keep` (the default) ranks a case on the terms that mapped;
`exclude` excludes it. A case with no term that maps is always excluded. The policy is recorded in
the version.

**Commit** by running the printed command: the same arguments plus `--commit <preview id>`. The
importer reads every input again and publishes only if they still give that id; otherwise it
refuses ("inputs changed since the preview"). It prints the version's directory and the manifest's
SHA-256. A source in which no case can be ranked is refused at commit, since there would be nothing
to measure.

### A KG edge set: `--kind kg_edges` (since research comparison Stage 4)

A **KG edge set** is a version of another kind: one part of the edge split a model was trained
on, kept as fixed link-prediction pairs, for the KG link-prediction measurement (`--mode
kg_link_prediction`, research comparison Stage 5; "The KG link-prediction measurement" below).
The same preview and commit import it:

```bash
python scripts/import_cohort.py --kind kg_edges --registry /srv/shepherd/cohorts \
    --workspace <ws> \
    --from-checkpoint "<Workspaces folder>/<ws>/runs/gatv2/<run>/checkpoints/best.pt" \
    --label kg-test-2026-11 --role test
```

- **The role is the part, recorded as given:** `train`, `val` or `test`. None is refused for not
  being test. Measuring the train part is a fitting diagnostic and the val part a development
  measurement; neither is ever relabelled as test.
- **Where the split comes from.** The checkpoint's model record names its graph view rule and
  edge split (`data_roles`); a finetune's are its base's. The importer reads the workspace's
  graph through the same readers as measurement and checks that the checkpoint was trained on
  it. It rebuilds the view by the recorded rule, refusing a digest that differs, and rebuilds the
  split, checking it field by field (rule, seed, view digest, digest, edges per part) and naming
  the first that differs. A checkpoint without a model record, of another graph, or whose record
  contradicts itself is refused. Every check runs before anything is written, and nothing of the
  checkpoint is copied. The version names the checkpoint by its SHA-256 only, never by its file
  name or path, so a copy or a link of the same checkpoint makes the same version.
- **The pairs** follow base validation's rule on the role's part (`fixed_lp_pairs`, `BASE_FIXED`):
  every edge once, permuted and given one negative tail by a generator seeded from the split's
  seed, in batches of 512. An edge whose relation has no other tail in its batch has no negative:
  it is left out and counted, never given an invented one. The version records the pairs each
  batch kept (`pairs.batch_pairs`, counts only), so the batch boundaries can be found in the stored
  rows, and each batch's left-out edges are its edges less that count. So a `val` set's pairs are
  exactly the pairs base validation scores. Another rule, seed or batch size is another version.
- **The message-passing graph** is the split's train part (scorer-retraining README A4). For role
  `train` the measured edges are in it, and the version says so; nothing is removed.
- **The preview** prints the view, the split's parts, the positive edges, the pairs and the edges
  without a negative, each with its denominator. Counts are in directed graph-view edges: an edge
  and its reverse twin are one fact and two edges, always in the same part. It also prints the
  pair rule, the pairs file's digest, the message-passing graph and the graph and dataset record
  it binds, but never an edge. A part with no pair cannot be committed.

The version is `cohort.json` (schema 2, kind `kg_edges`, written last) and `pairs.bin`: the pairs
as little-endian int64 rows (head, relation, tail, negative tail) in the order made. The manifest
binds `pairs.bin` by the digest of its bytes; a reader compares that digest before it parses the
bytes, so a changed, truncated or missing file is refused. The pairs are kept, never rebuilt,
because torch's random stream is not promised across releases. No source file is kept: the graph
is the workspace's, bound by its four digests and the dataset record, which a measurement
compares as it does a supplied version's.

The server's lists (`GET /cohorts`) give a KG edge set with its kind, role and counts, never an
edge; the Test page lists it by label, kind and role ("kg-test · KG edge set (test)", after the
supplied cohorts), with its counts in their own units, never with a supplied cohort's counts
(since research comparison Stage 7). With no KG edge set in the registry, the Test page names the
command that imports one (this section). *(2026-11-29, on `claude/datasets-pipeline`: that line is
retired with Test's import; Datasets › Evaluation data imports a KG edge set from a checkpoint the
workspace lists, §4.14.)* The KG link-prediction protocol measures it (below); a task protocol
naming one, from `measure_scorer.py --cohort` or the Test page's Start, is refused with that
protocol's reason ("the disease measurement does not measure a KG edge set; ..."), and nothing is
written.
Each reader of a supplied cohort's cases refuses one with one shared reason, "a KG edge set
(test), not a supplied cohort version": the Diagnosis route, as a reference cohort, and
`audit_split_overlap.py --cohort` (exit 1, one message, nothing written). The Diagnosis page's
Reference cohort select lists it marked "KG edge set" and never chooses it by default; when the
registry holds no readable supplied cohort, Run Diagnosis is off with that reason.

**Schema 1 and 2.** A supplied import still writes schema 1, byte for byte as before, and schema 1
is read as a supplied cohort. A KG edge set and a generated split (below) are schema 2, which
states its kind. Schema 2 is read only for the kinds written in it: a schema-2 manifest of kind
`supplied`, which no revision writes, is refused ("which no revision writes: a supplied version is
schema 1"), never read by the schema-1 rules. A revision from before schema 2 lists a KG edge set
or a generated split as unreadable with its reason ("is schema 2; this revision reads schema 1
only"), so an older revision never reads one as a supplied cohort; one that reads KG edge sets
but not generated splits (research comparison Stage 4a) lists a generated split as "of kind
'generated'; this revision reads kinds supplied and kg_edges only".

### A generated split: `--kind generated` (since research comparison Stage 4b)

A **generated split** is one of the workspace's own generated patient splits, the
`<role>_samples.json` the generator wrote and `measure_scorer.py --split` measures in place, kept
as a registry version with a limited data identity of its own:

```bash
python scripts/import_cohort.py --kind generated --registry /srv/shepherd/cohorts \
    --workspace <ws> --label gen-val-2026-11 --role val
```

- **The role is the split, recorded as given:** `train`, `val` or `test`; none is refused for
  what it is, and none is relabelled. The generator writes `train` and `val` only, so `--role
  test` is refused where the workspace's split manifest binds no generated test split, naming
  the splits it binds, with nothing written.
- **What is checked.** The importer reads the workspace as `--split` measurement does: the graph
  against the split manifest, the dataset record, and both generated splits against that one
  manifest reading (their digests, disease sets and disjointness). A split that is not the file
  the manifest binds is refused, and so is a workspace re-sampled between the preview and the
  commit (its preview id changes). Every check runs before anything is written. `--source`,
  `--partial-phenotypes` and `--from-checkpoint` do not apply (exit 2).
- **Its data identity** is the samples' digest, the split manifest's digest and the digest of each
  samples file it binds, the generation definition (the generator's algorithm, version and
  recorded settings, and the disease allocation it cut, copied from the split manifest as they
  are), and the role. The counts are the split's generated patients and its distinct diseases,
  counted from the samples verified, each with its unit; a split manifest whose own count of
  them differs is refused. Each split file is named by its split's name, never a path. The
  version records no path.
- **The samples and the split manifest are copied, not bound in place.** The version keeps the
  workspace's file byte for byte as `samples.json`, bound by the digest the split manifest
  records, and the split manifest itself as `split_manifest.json` (digests and counts only, no
  sample), bound by its own digest, so it stays readable and verifiable after the workspace is
  rebuilt or re-sampled, its generation definition included; whether the workspace still holds
  that split is then a reference's state, not a condition of reading the version.
- **The functional gene fixture travels with it** (since research comparison Stage 5b). When the
  workspace holds the gene task's functional fixture of its build (`derived/gene_fixture/`,
  `scripts/derive_task_fixture.py`) and its record describes the split kept (the same split
  manifest, graph and samples), the version keeps the record as `task_fixture.json` and the
  role's rows as `task_fixture_samples.json`, each byte for byte and bound by digest, under a
  `task_fixture` block (its rule, seed, distractors and what the derivation did to the split)
  and a counted `task_fixture_samples`. A fixture that is absent, of another build or unreadable
  is not kept and refuses nothing: the preview says why, and the version holds the split for the
  disease measurement only. To keep the fixture, derive it, then import the split again under a
  new label.
- **The preview** prints the counts, the generation definition and allocation, the split manifest
  and the split's files by digest, the samples kept, what was verified, the functional gene
  fixture kept (or why none is), and the graph and dataset record it binds, never a sample or a
  patient id. A split with no sample cannot be committed.

The server's lists (`GET /cohorts`) give a generated split with its kind, role and counts, never a
sample; the Test page lists it by label, kind and role ("gen-val · Generated split (val)"), with
its counts in their own units, never with a supplied cohort's counts. It is never presented as a supplied cohort, or
as test unless its role is test: the Diagnosis route and `audit_split_overlap.py --cohort` refuse
it with the registry's shared reason ("a generated split (val), not a supplied cohort version"),
and the Diagnosis page's Reference cohort select lists it marked "generated split" and never
chooses it by default.

**Measuring it** (since research comparison Stage 5b): `measure_scorer.py --mode <protocol>
--cohort <label> --registry <registry>` measures a registered generated split by each task
protocol the model's capabilities admit (disease, gene, patients_like_me), through the same
evaluator `--split` uses, so the same model on the same split gives the same figures either way.
Disease reads the version's `samples.json`; gene and patients-like-me read the fixture the version
keeps; each file is read once and refused before it is parsed unless it is the bytes the version
binds. A version that keeps no fixture, or whose fixture holds no row of its split, is refused
for gene and patients-like-me with that stated data gap before anything is read, never for its
role; the job runner and the Test page's Start say the same. The run is refused, with nothing
written, where it cannot be valid: a version file that is not the bytes the version binds, or a
`cohort.json` that contradicts them; a version of another graph than the workspace and the
model; a protocol the model's capabilities or the data kind do not take; and
`--training-evidence` (R10 is a supplied cohort's; a generated split's relation to training is
its disease allocation's). Its report is kept in the version's report store like any version's,
each run in a new run directory (`ranks.json`, then `report.json`), never overwriting one. The
manifest records `cohort_kind` `generated`, the version's block (its role as recorded, train or
val today, its generation identity and the fixture it keeps) and the role as `split`; there is no
R10, and the role is never presented as test. Its report is registered like any kept report
(`--record`, or the register-later command the run prints; research comparison Stage 6): its
ledger record keeps the role and the generation identity. A generated test role cannot be
imported today, so none is measured. The job
runner chooses R10's evidence once, by the version's kind (since research comparison Stage 7): a
supplied cohort's run is given the training evidence folders (§4.12), and a refused
setting refuses its start; a generated split's or a KG edge set's run is given none, whether the
setting is set or refused, so a Test-page run on one starts and is measured. Reports measured with
`--split` are untouched: they stay where they were written, no identity is made up for them, and
`record_evaluation.py` still refuses to register them.

**Moving a registry.** No version records a path: each names what it depends on by content (the
graph's four digests, the dataset record and each source it names by role, and by kind the view,
split, pairs and checkpoint of a KG edge set, or the split manifest, split files, samples and
any functional gene fixture of a generated split). A registry copied or moved to another directory that `--registry` or
the deployment's Results registry (§4.12) then names reads the same versions under the same
digests; which directory is allowed is that setting's rule, apart from the content check. No command or page shows whether
a version's dependencies are present yet: the registry's library check (`check_references`)
gives each as a state (verified, differs, missing, unreadable or not checked), never a reason a
version cannot be read, and the results service is to show those states (research comparison
Stage 8). The source roles a version names are the dataset record's, with no list of allowed
roles; today's KG builder records four (MONDO, HPO, the phenotype annotations and
genes-to-phenotype), and a new source needs the builder's own extension first.

### Measure

```bash
python scripts/measure_scorer.py --mode disease \
    --checkpoint "<Workspaces folder>/<ws>/runs/<arch>/<run>/checkpoints/<file>.pt" \
    --workspace <ws> \
    --cohort mygene2-2026-10 --registry /srv/shepherd/cohorts \
    [--training-evidence DIR ...] [--record] [--device auto|cuda|cpu] [--batch-size 32]
```

`--mode` is required and names the **protocol**: a measurement this build implements, judged by
what the model offers (its capability description, read from its model spec;
`src/evaluation/protocols.py`), today `disease`, `gene` and `patients_like_me`, each taking a
finetuned model that carries its task head, and `kg_link_prediction`, taking a base or any
finetune by its LP head and measuring a KG edge set (below). The report's mode is the
protocol's name. The run judges the protocol on the bytes it reads, and a refusal says why and
ends "Nothing was written.": a registered version must list the genes the protocol needs (`gene`
causal and candidate genes, `patients_like_me` causal genes), checked right after its
`cohort.json` is read, before the workspace or the checkpoint; the checkpoint's model must offer
what the protocol needs (for the three task protocols, its task head), checked right after the
checkpoint is read. A base asked for a task protocol is refused with that protocol's reason, which
names the one that takes it ("the disease measurement takes a finetune model with the disease
head; this checkpoint is a base model with no task head. It can be measured by
KG link prediction. Ref: kg_link_prediction."), and a
checkpoint without a model spec (a ShepherdGNN history file) with the record reader's phrase,
"written before the model spec: not readable by this build; start a new run" (since K8-7b,
2026-11-08; it used to be refused "as history"). The Test page passes the
protocol the operator chose (§4.14). Since K8-6a no command runs Mode C, the model's own disease
ranking from before the tasks: a run without `--mode` is refused by the argument parser (exit 2),
and so is `--mode C`, which is not a protocol. Kept Mode C reports and records are read by the
shared readers (policy rev 15).

Run it in a shell where the GPU lock is configured, the same lock as the service's (§4.11);
without one it refuses, exit 1, with nothing written.

Before anything is written the run checks, on the bytes it read: the version's `cohort.json` and
its `samples.json` against the digest it binds; **the version's counts**, which become the
report's and the ledger's denominators — they must be present and agree with each other and with
the version (`ranked_eligible` = `samples.n`; `source_cases` = `ranked_eligible` + `n_excluded`
= the source's case count; `n_excluded` = the sum of the categories = the exclusions listed),
and the samples read must number `samples.n`; the workspace's graph files against its manifest
and the dataset record (§4.4); **the version against this workspace** — its four graph digests and
its dataset record must be this workspace's, or the run is refused before the checkpoint is read;
then the checkpoint (read with `weights_only=True`) against the graph it was trained on. The
device follows §4.8: `auto` and `cuda` need CUDA and are refused without it before anything is
read, and `cpu` is a development run, recorded as such and a different measurement from a CUDA
one.

**R10 — overlap with what the model was trained and validated on.** The run looks for the
training and validation sample files whose digests the checkpoint records: first the workspace's
own `train_samples.json` and `val_samples.json`, then every `*_samples.json` directly inside each
`--training-evidence` directory (give the directory where the training run's workspace is, if it
was trained elsewhere or the workspace has been rebuilt since). Only a file whose bytes have the
recorded digest counts. Four labels: training and validation × disease overlap and phenotype-set
overlap, each `overlap` (with its count and denominator), `none`, `unverifiable` (**never shown
as zero**), or, for validation, `no validation inputs recorded` (the checkpoint records its
training inputs and has no validation entry at all: training ran no validation pass).
`unverifiable` gives its scope's reason:

- **not found**: no file looked at holds the recorded bytes. Measure again with
  `--training-evidence` naming the directory that holds them;
- **found, not readable**: the file that holds them was found and does not parse (for example
  a non-integer id, or a case that lists a phenotype twice);
- **not recorded by the checkpoint**: it names no file to look for in this scope, and its
  record is not one the pipeline wrote: every training run records its training inputs as a
  digest, so a record without one, or with an entry that is there and is not a digest, cannot
  come from it. `--training-evidence` cannot help;
- **search incomplete**: no file that was read holds the recorded bytes, and a place that may
  hold them could not be read: a candidate (permission, an I/O error), or a `--training-evidence`
  directory that cannot be listed or cannot be checked. The console names each place and its
  error. Make it readable to the process that measures, and measure again.

`none` is not proof of no leakage: it speaks only about the inputs the checkpoint records.

**A place that cannot be read is recorded, not refused** (since K8-6r.3, R10 definition version
2). A candidate that cannot be read, or a `--training-evidence` directory that cannot be listed
or cannot itself be checked (under a directory this account cannot enter, for one; since the
K8-6 completion review, same version), leaves its scope `unverifiable` with that reason, never
"not found" and never a count. The search goes on
through the remaining candidates, so bytes held by another file are still found, and the
measurement still runs and its report can be registered. **What still refuses the run:** a
`--training-evidence` path known not to be a directory (it does not exist, is a file, is a link
loop, or has a name too long to exist), an argument error before anything is read; and the
required inputs: a checkpoint, graph file or cohort samples file that is missing, cannot be read,
or is not the bytes recorded for it. Running out of memory while reading a candidate ends the run
as a resource failure that names the file: it says nothing about overlap, and no kept report or
ledger record is changed. Candidates are read only until every recorded
digest has been found, so an unreadable file after the match is never reached. A report written
before K8-6r.3 (R10 definition version 1) is read as written: there, "not found" means every
candidate was read and compared.

**Where the report is kept.** In the registry, under the version:
`<registry>/versions/<label>/reports/<UTC time>-<first 12 hex of the checkpoint digest>-<8 random
hex>/`, a new directory for every run: `ranks.json` (per case, patient-level) and then
`report.json`, which names the ranks file by its digest. Reports are never overwritten, and every
report is kept whether or not it is registered. `--output` is refused with `--cohort`.

The console prints the run's metrics (its protocol's), the coverage (`N ranked of M source cases; K excluded`, with
each category), the four R10 labels in the shared words of `src/evaluation/caveats.py` (an
`unverifiable` label with its reason), the label definitions once, the report's path and the run
id. The report itself keeps the states and holds no prose.

### The KG link-prediction measurement: `--mode kg_link_prediction` (since research comparison Stage 5)

One protocol measures a KG edge set, for a base and each of its finetunes alike (the owner's O3):
the formal KG test and a family's common read-out use this one evaluator, and differ in the data
role, the exposure and the research question, not in how they are scored.

```bash
python scripts/measure_scorer.py --mode kg_link_prediction \
    --checkpoint "<Workspaces folder>/<ws>/runs/<arch>/<run>/checkpoints/<file>.pt" \
    --workspace <ws> \
    --cohort kg-test-2026-11 --registry /srv/shepherd/cohorts [--batch-size 512] [--device cpu]
```

- **What is scored.** Each stored pair, a positive edge against its one rule-generated negative,
  by the model's LP head (the DistMult raw score), over the full-view vectors of the version's
  message-passing graph (its split's train part, with the view's node types) for every model. No
  patient samples are read. `--batch-size` is the pairs scored at once.
- **Metric schema 3.** LP accuracy (a positive's raw score above 0, a negative's at or below 0,
  over both), ROC-AUC (average ranks), AP and lp_loss, over the whole set, each with its unit and
  denominator; a metric that cannot be computed is a status with its reason, never a number. The
  counts carry their units: `n_samples` is the version's positive edges, `n_ranked` the pairs.
  There is no R10: `--training-evidence` is refused for a KG edge set.
- **Checked as for a supplied version,** before anything is written: the version's `cohort.json`
  and `pairs.bin` against the digest it binds (a changed file is refused before it is parsed, and
  pairs that parse to other rows or another pairs digest than the version records are refused),
  the workspace's graph and dataset record, the version against the workspace, the checkpoint
  against the graph, and `--expect-*` digests. Also refused: a version of another graph view than
  the model's (there is no node mapping between views in this build: a capability gap, not a
  research rule), a file without a model spec, a version with no pair, a recorded split that does
  not rebuild from the view, pairs that are not the role's edges, pairs that are not what their
  record declares though their digests match (a node or relation id outside the view, or, for
  `fixed-lp-pairs/v1`, a negative tail equal to its own pair's tail or not a tail of its relation
  in its batch), and `--split` with this protocol. **Not refused:** a model of another split of
  the same view, another family, another environment, or another result.
- **The exposure** is a top-level block of the report (definition `kg-lp-exposure/v1`, with its
  sources: the checkpoint and the version). It says how the measured edges stand to what the
  model's record says it used of the graph: "held out relative to the recorded training and
  validation graph use" (a base on its own test set), "k of n" (its val or train set, or a model
  of another split), "after full-view exposure" (a finetune, whose validation passed messages over
  the full view), or "exposure not recorded" (a record this build cannot read). It is never a
  gate, and the negatives are never claimed as proven non-relations.
- **What is kept.** In the version's report store, a new run directory holds `scores.bin` (each
  pair's actual raw scores and state, keyed to the pairs file's rows, streamed in chunks and
  placed whole) and then `report.json`, which names it by digest and row count. A run cancelled
  or failed before the report leaves no report, and what it left is listed as an interrupted
  write.
- **Registering it** (research comparison Stage 6) works as for any kept report: `--record`, or
  the register-later command the run prints. Its ledger record is a KG edge set's: the version's
  view, split, message-passing graph, pairs and counts with their units, no R10, the run's counts
  and each metric's status, and its exposure block as the report wrote it, so the ledger alone
  still says how the measured edges stand to the model's recorded graph use. Models and
  `record_evaluation.py --show` show it by its kind, with that exposure.

### Mode D (removed in K7)

Mode D (`--mode D`, Batch 3's measurement of what the Diagnosis page served in October 2026, the
input to the scorer policy's gate 1 comparison) was removed in K7 with its executor and its probe:
`--mode D` is refused at the command line (exit 2), and no page or job starts it. Its GB10 run of
2026-10-27 is kept as evidence in `docs/working/batch3-acceptance-2026-10-27/`, and its design
in `docs/working/scorer-measurement/PLAN_B05.md`.

**Kept Mode D reports and records stay readable**, shown as recorded by the one display every
mode this version does not describe gets (since K8-6e.2, 2026-11-07; before it, under a Mode D
label of their own): on the Test page's Result and the Models page they read "Mode D (a
measurement mode this version does not describe)", every metric by its recorded name and value,
unrounded (`post_import_mrr 0.35`), and the score semantics exactly as recorded
(`served:gnn_only:eta=1.0:sp=none`), never split into a scoring mode and η. The Models page lists
each mode's records in a table of its own, in the order first shown, and ranks no record by its
test score. What Batch 3's names meant: `post_import_*` and `coverage` were over the version's
import-eligible cases, a case not reached counting 0; `reached_*` over the reached cases only; the
cases excluded at import were counted beside them, never in them. Each report also set Mode C
beside it on the same embeddings. A Mode D number is not the model's approved ranking and does not
describe the current diagnosis model.

**A kept Mode D report registers by the general rules, under its own mode** (since K8-6c, policy
rev 15): `scripts/record_evaluation.py` and the Test page's Register check it as they check every
report (the report store, its version block, its run directory, the checkpoint's bytes and the
ledger), and its record keeps mode D. The same run's report again answers `already_registered`,
with nothing written. The records a ledger already holds stay, and do not stop the next
registration of another report.

### Record

- **`--record`** registers the report right after the run. **Without it**, and when `--record`
  is refused (exit 3), the run prints the command that registers it later, on one line, naming
  the file it measured:

  ```bash
  python scripts/record_evaluation.py --report "<registry>/versions/<label>/reports/<run id>/report.json" --checkpoint "<Workspaces folder>/<ws>/runs/<arch>/<run>/checkpoints/<file>.pt"
  ```

  The checkpoint is the file the run read, at its resolved path, so the command works whatever
  the file is named. Each path is double-quoted, so a path with a space stays one argument in a
  POSIX shell, cmd or PowerShell. A path holding `"`, `$`, a backtick, `%` or `!` is expanded by
  one shell or another and has to be quoted by hand. A run on a version of any kind prints it (a
  KG edge set's and a generated split's included, since research comparison Stage 6).
- **`record_evaluation.py` names the checkpoint with exactly one of two arguments** (neither or
  both is a rejected command line):
  - `--checkpoint FILE`: that one file, under any name, must hold the bytes the report measured;
  - `--checkpoint-dir DIR`: a `*.pt` file directly in DIR must hold them.

  Otherwise nothing is written. `--record` and `record_evaluation.py` go through the same
  function, so the record is the same.
- **The ledger** is `evaluations.json` in the directory of the checkpoint's **resolved** path,
  whichever way the report arrives: `--record`, `--checkpoint FILE`, or `--checkpoint-dir DIR`
  (beside the matching file's resolved path, which is not DIR when that file is a link). Under the
  run layout it is `<Workspaces folder>/<ws>/runs/<arch>/<run>/checkpoints/evaluations.json`. A
  symlinked checkpoint files its ledger beside the link's target, which is where the service
  looks, so one set of weights never gets a second ledger beside a link. The measurement and the
  service both read the checkpoint at its resolved path, so the directory is settled when the file
  is read. A link retargeted during a run, or after a load without a reload, does not move where
  that run's record is filed or where the loaded model's records are looked up. No directory is
  created for a ledger.
- **Registered by the run** (policy rev 16, since K8-6r.2). A run is its run directory in the
  version's report store. Each record names it (`run_id`), and the ledger looks for this run
  first. The outcomes:
  - **registered** (with its sequence number): every verified run gets a record of its own,
    with its own values, environment and R10, whatever its bytes or times. Two runs with
    byte-identical reports are two records, and so are two runs whose values differ.
  - **already held** (`already_registered`): the same run with the same report bytes again;
    nothing is written.
  - **refused** when the same run comes back with other bytes: a run's report is sealed when it
    is published, so the file was replaced after it was registered. The message names the
    record and both digests.
  - **refused, nothing written,** when the write itself cannot be made safely, naming the
    record: a record that is not an object or has lost its registration sequence (the next
    sequence cannot be allocated), or this run's own identity record damaged (a record from the
    run-identity boundary on that should name its run and does not, a record naming this run
    whose cohort, checkpoint or report digest cannot be read, or two records naming this run).
    Restore the record from a trusted backup, then register again. Nothing is guessed, skipped
    or renumbered. A run whose intact record is found still answers as above.

  After the outcome, two notes may follow. They are information only and never refuse
  anything. **The group note** names each other record of the same conditions (same checkpoint,
  cohort version and measurement settings) whose results differ, with its run and what differs:
  "Runs under these conditions differ: … Each run is kept as recorded." When both runs had
  deterministic algorithms on, it adds that they were expected to agree: investigate. **The
  historical note** names a record written before each run had its own record that holds this
  report's bytes: "possible overlap with record N, … not recorded whether this run is one of
  them". Such an older record never answers `already_registered` for another run.
  There is no override flag; a wrong record is corrected by editing the readable JSON file,
  which leaves a diff.
- **What is shown later:** `python scripts/record_evaluation.py --checkpoint <file> --show
  <checkpoint sha256>` reads the ledger the service reads for that file, beside its resolved
  path. It prints the records as written (JSON), then one line each with its run ("not
  recorded" for a record written before each run had its own record) and any possible
  overlap between such a record and a named run. A record the shared check cannot read as a
  result is said instead as "record N (the ledger's record I) cannot be read as a result:
  <reason>" (since K8-6e.1), with the reason the API and Models give; the JSON still prints it as
  written. With `--checkpoint-dir <dir>` instead, `--show` reads the `evaluations.json` inside that
  directory, which for a directory of links is not the one the service reads. An empty answer
  means this ledger holds no result for those weights, not that they were never evaluated.
- **Registrations into one ledger take turns.** A registration holds the ledger's lock
  (`evaluations.json.lock` beside it, kept after use) from reading the ledger to writing it and
  its usage-history entry, across processes. One that waits more than 10 s is refused as busy:
  nothing was written this time, the report stays kept, and you register it again (exit 3 for
  `--record`, 1 for `record_evaluation.py`). If the ledger was written but the usage history
  was not, it says "the usage history was not written" with the reason, and the record stands.
  A ledger changed by something that takes no lock, such as a hand edit, is still refused
  rather than overwritten.
- A report of a **registered version** of any kind is recorded: a supplied cohort's, a KG edge
  set's, or a generated split's kept with `import_cohort.py --kind generated` (research
  comparison Stage 6). A report from `--split` is not, because it has no registered version, so
  no data identity the ledger records results by, not because such a result counts for less
  (policy rev 16). Its report and ranks stay at `--output`; the same split kept as a version is
  measured with `--cohort` and registered.

### Export every result: `scripts/export_results.py` (since research comparison Stage 8)

One read-only results service (`src/api/services/results.py`) reads every kept report and every
readable ledger record, and this command exports them as CSV or JSON. **It runs as the operator on
this machine**: it reads the directories you name with this account's rights, never through the
server, so nothing is offered over the network, and it writes nothing but the export.

```bash
python scripts/export_results.py --workspaces-root /srv/shepherd/workspaces \
    --registry /srv/shepherd/cohorts --format csv --output results.csv

# several sources, each named; filters keep the rows that match
python scripts/export_results.py --workspaces-root lab=/data/lab/workspaces \
    --workspaces-root archive=/mnt/archive/workspaces --registry /srv/shepherd/cohorts \
    --protocol kg_link_prediction --role test --format json --output kg.json
```

- **Sources are named explicitly**, as many as needed: `--workspaces-root [NAME=]DIR` (a directory
  whose subdirectories are workspaces, as `SHEPHERD_WORKSPACES_ROOT` names one) and
  `--registry [NAME=]DIR`. Each is read with the rule the service reads its own setting by
  (absolute, existing; a registry outside the repository), as a source of its own; this shell's
  data locations (its `SHEPHERD_*` variables and the values saved in Settings) are neither read nor
  changed for them. `NAME` is what rows show for the
  source, never its path or the directory's own name (which may say more than an export should); by
  default `workspaces-root-1`, `workspaces-root-2`, ... and `registry-1`, ... in the order given,
  and two sources may not share one.
- **One row per result.** A kept report and a ledger record are one row only when the record names
  that report's run and holds its bytes; copies of one run in several sources are one row with each
  place. A ledger record whose report no named store keeps reads "report not available"; a kept
  report no named ledger registered reads "not registered in a listed ledger"; a record merged
  before each run had its own record is its own row with no run, never counted as a run, and the
  reports it holds say they may overlap it. Two runs of one condition group, with equal or
  different numbers, are two rows of one `condition_group`, with the fields they differ on.
- **What a row lists**, where its records hold it: the checkpoint's SHA-256 and where the
  server's lists find it (source, workspace, run and file), lineage, spec summary and structure
  (`spec`: every value of the model's spec as its record holds it), the training settings the
  checkpoint records (rules, learning settings, what took effect; a weights-only file records
  none), its weight transfer and loss identity as its record holds them (`weight_transfer`: how
  its stage's weights began, each part trainable or frozen and the SHA-256 of the downstream
  weights training started from, where the record names them; `loss_identity`: the loss's terms
  and coefficients and the terms without a trainable parameter), the data's kind, label, role
  and digests, the measurement's protocol, settings and
  environment (class, regime, GPU, native build identity, and `components`: every fact each named
  component's record holds, its requested, installed, available, selected and in-effect states,
  fallback reason, version, native identity and source facts, a fact the record does not hold left
  out and an absolute path that starts its own word in a text replaced; a path joined to other
  text, such as a compiler flag's `-I/…` or a `file:` URL, is not caught, so a component's reader
  records no path), a KG edge set's run counts
  (`run_counts`: pairs scored, pairs whose score was not finite), the data's relation to the
  model's training (a supplied cohort's R10 states and counts in `r10`; a KG edge set's exposure;
  a generated split's is its allocation's and is not compared), the kept / registered / group
  states and the version's content references. Every ledger of every listed workspace is read,
  whatever became of the weights it names: a record whose checkpoint file was removed or is
  listed with a problem is still a row, its model unknown with why. `unknown` names each field
  without a source, with why; nothing is filled from today's recipe.
- **The long form**: one row per result and metric, with `protocol`, `metric_name`, `value` (the
  number as recorded, an integer as an integer, or a status such as `not_computable`), `unit`, `role` and `semantics`, so two
  protocols never share a metric column. CSV cells follow the Diagnosis CSV's rules (a digest as
  `sha256:<hex>`, a text a spreadsheet would run defused, numbers unrounded); JSON keeps the same
  rows typed. No case id, rank or server path; a report's `checkpoint_path` and `data_dir` are never
  opened. Nothing is capped or ordered by a metric (newest first).
- **An item that cannot be read** (a refused root, a workspace entry outside its root, a version,
  a store, a damaged report, a checkpoint file, a ledger, a hand-edited record, one naming no
  weights among them) is a row with its reason, and hides nothing; a kept report whose run a
  listed ledger names in a record that cannot be read says so rather than "not registered";
  stderr counts them. Filters (`--family`, `--workspace` (where a row was found: a listed
  checkpoint of its model or a ledger holding its record; since Stage 8b; it matches the
  workspace's name in every named `--workspaces-root`, and each row's locations name the root),
  `--protocol`, `--data-kind`, `--role`, `--environment-class`, `--device`, `--torch-version`,
  `--cuda-version`, `--software-revision`) always keep such rows; a row whose field has no value
  matches no filter on it.
- `--output` must name a new file; an existing one is never overwritten. Without it the export goes
  to standard output.

### Exit codes

| Command | 0 | 1 | 2 | 3 |
|---|---|---|---|---|
| `import_cohort.py` | preview printed, or version committed | refused, with one message ending "Nothing was written." (also a preview with nothing to commit: no case can be ranked, no edge of the part has a negative tail, or the generated split holds no sample) | the command line was rejected | — |
| `measure_scorer.py` | measured (with `--record`: registered or already held) | a check refused the run: one message, nothing written (so does `--device auto` or `cuda` on a host without CUDA, before anything is read); or **measured, but the report was not written** (a full or read-only disk, for example): one message saying what may be left, which is never a report that can be registered -- this run's ranks beside `--output` with no report, or an empty file it claimed at `--output` or at the ranks (since K8-6r.4 each refuses the next run on that path), or a run directory without `report.json` in the report store (a run that fails after writing its report, its console closed for example, says where the report is) | the command line was rejected, including an argument of the other kind of cohort | **measured, but the registration refused**: the message names the report and the `record_evaluation.py` command to register it later; or, when the report file no longer holds the bytes the run published, says so and asks for a re-measurement instead (that report may be gone) |
| `record_evaluation.py` | registered, already held, or shown | refused, with one message; nothing written | the command line was rejected, including neither or both of `--checkpoint` and `--checkpoint-dir` | — |
| `export_results.py` | export written (an item that could not be read is a row of it, counted on stderr) | — | the command line was rejected (no source, a source name given twice), or `--output` already exists: nothing written | — |
| `audit_split_overlap.py` | report written | refused, with one message; nothing written | the command line was rejected (for example the removed `--evaluation-cohort-kind`, `--registry` without `--cohort` or the reverse, or `--splits` beside `--cohort`), with the usage line | — |

A measurement whose checkpoint directory is read-only to you ends with exit 3: the report is kept,
and whoever may write that directory registers it with the `record_evaluation.py` command the run
printed.

**`--record` registers only the report this run published, of the checkpoint this run read.** The
run keeps the digest of the report bytes it wrote and the identity of its checkpoint read, and the
registration reads the report back and compares the digest of that read before anything in it is
decoded, then the checkpoint it names. If the file was replaced, changed, damaged, removed or
cannot be read in between -- even when it now holds another valid report, of another checkpoint or
of another cohort version, or is now a link to a file outside the report store -- nothing is
registered, the run exits 3, and it says the report at that path is not the one it published (or
is gone), so the run's own report may not exist any more: measure again to register this
measurement. The command for a later registration is printed only when the report read back is
the one published and something else refused it, such as the ledger. Without `--record` the
command is always printed: no other run's report or result can refuse a registration, whatever
the kind of data the run measured. A later registration with `record_evaluation.py` checks the
checkpoint file it is given against the report, as before.

### What the Diagnosis page shows

**Since M5-2 (2026-10-21) the Diagnosis page shows the loaded checkpoint's recorded tests as a
state only**, on its "Model in use" card: "Recorded results: 3 · runs differ for 1", "3 ·
comparison incomplete" (no registry is set, or no record's cohort version or report store can be
read; never shown as agreeing), "3 · runs differ for 1; comparison incomplete for 1" (counted
apart), "3 · 1 not readable" (since K8-6e.1: 3 results and 1 record the shared check cannot read
as a result, counted apart and never as a result; "0 · 1 not readable" when it is the only one),
"none in ledger" (neither), "no ledger", "ledger not
readable" or "not read", the same words as the checkpoint's row in
"Change model…", found by the checkpoint's digest, not its file name (after another model is
loaded the previous model's state is never shown). Its › opens Details at Evidence, where the same
state stands beside the Trainer's validation figure ("Validation pooled MRR (Trainer) … —
selection metric on val, not an independent test" for a task model); no test number is shown on
the page. The
records themselves are listed under Research › Evaluate › Models.

Until M5-2 the model status (Model Configuration) listed them in full under its "Serving" line,
as **"Recorded test results (Mode C)"** for the loaded checkpoint (`sha256:<first 12>…`), read
through `GET /api/v1/evaluations/loaded-model`, in the words below. The route still answers API
clients with those records, and since the M5 review (BACKLOG 36) each record carries how its
condition group compares in the store (`contest`), from the dashboard's own implementation over
the service's registry (§4.12), without the reasons' own words, which may name a server path.
**Since K8-6r.2 these values only describe** (policy rev 16): `uncontested` (the runs agree),
`contested` (runs under these conditions differ, with the fields and every run that carries a
differing report) and `cannot_be_checked` (the comparison is incomplete, never to be read as
agreeing) stay as the same strings for API clients, but none of them hides, orders out or
refuses a record any more. Each record also carries `run_id` (the run it was registered from, or
`null` for a record written before each run had its own record, shown as "not recorded") and
`historical_overlap` (the sequences of the records it may be one execution with, never
confirmed). **Since K8-6e.1 a record for these weights that the shared check cannot read as a
result** (its run identity cannot be read, or it does not have the shape registration writes) is
listed in `unreadable_records`, in ledger order: its `index` in the ledger's records list
(counted from 0, as the writer's refusals name it), its registration `sequence`, its
`source_artifact_digest` and its `run_id` where it still carries them readably (`null`
otherwise), and its `reason`, one line of at most 300 characters that names each refused field
by its path in the ledger record, the key a hand edit corrects, and never its value (for example
"n_ranked: missing", "environment.facts.gpu: missing" or "the regime's device is neither CUDA nor
CPU"); a key the record itself carries inside an object, such as a metric's name or an exclusion
reason, is named as written, as a readable record's metric names are shown. It is never a
result, and the ledger keeps it as written. `records_not_shown` keeps
its meaning and always equals the list's length. A record that is not an object, or names no
checkpoint digest, belongs to no model and is not listed; a ledger unreadable as a whole is
still `ledger_not_read`, with none of its records listed.
Investigation notes are not shown (BACKLOG 40):

- The records are introduced once, above the first, by **"Disease ranking by the model,
  approved scorer policy (Mode C)."** and the note **"This is the model's own Mode C disease
  ranking. Until B-1 ships, the Diagnosis tab ranks by the legacy GNN+SP mixture behind the path
  gate, so this number does not describe the tab's current ranking."** The R10 label definitions
  and the line on what was and was not checked follow the last record, once.
- Per record: role · label with the version's manifest digest (`version sha256:<first 12>…`),
  so two imports of one label, in a recreated or a second registry, read as two versions; Mode
  C's metrics over the cases ranked (its MRR is labelled apart from the trainer's "Val MRR" on
  the Checkpoint line); coverage (`ranked/source` with each exclusion count); the relations
  checked (✓ or not applicable); the four R10 labels — `unverifiable` (with its scope's reason,
  as the console gives it) and `no validation inputs recorded` are shown as words, **never as
  zero or a number**; the environment class (CUDA with deterministic algorithms on or off, or
  CPU) and the GPU; the dataset origin (a synthetic workspace is called out); the registration's
  sequence and time, its run, and the number of reports merged into it before each run had its
  own record.
- Instead of records, its cause in a titled state with the next step (since the ops-wiring and
  UI round, naming no file and never "ledger"): "No recorded result yet" (none is registered
  beside the loaded checkpoint) or "No recorded result for these weights" (the results beside it
  are of other weights), each saying that this does not mean the weights were never evaluated and
  that recording a result is an operator control; "▲ The recorded results beside the model in use
  cannot be read, so none is shown: <reason>" (the reason names the file and never its
  directory, for example a schema 2 file, below); or "The loaded model changed while its recorded
  results were read; refresh the page." Each record's group shows its investigation notes, as the
  route answers them (`contest.notes`; `contest.notes_readable` false when they cannot all be
  read, said so).
- **Records the shared check cannot read as results** (they do not have the shape registration
  writes, or their run identity cannot be read; since K8-6e.1) are listed under the results, or
  alone when there are none: one amber sentence with ▲ ("1 record for these weights cannot be
  read as a result; it is kept as written.") and a table, Index · Registration · Report
  · Reason, each with the route's `unreadable_records` values (a sequence or report digest the
  record does not carry readably reads "not readable"). They are never counted as results.
- **The route** takes no parameters, reads the ledger beside the loaded checkpoint on every
  request, writes nothing, and returns no path, case id or rank. "Beside" is the directory of the
  checkpoint's resolved path as the pipeline read it at load, so a link retargeted since, without
  a reload, does not move the lookup away from the served bytes' ledger. It is mounted on its
  own router, not the pipeline router, so a deployment that unmounts or protects the pipeline routes
  (`docs/working/results-review/SPEC_4_DEPLOYMENT_SECURITY.md`, B2) keeps it.

### Behaviour changes (M4)

- **`measure_scorer.py --cohort-kind` is removed**, and so is the loose `<split>_samples.json` a
  workspace used to carry as a supplied cohort. `--split` takes the generator's `train` or `val`
  only and needs `--output`; `--registry`, `--training-evidence` and `--record` are refused with
  it. An institutional or external cohort is imported and measured with `--cohort LABEL
  --registry DIR`.
- **A generated split's report is not registered**: `record_evaluation.py` refuses it ("a
  generated split's report is not registered"). *Reworded in K8-6r.4 (2026-11-07), behaviour
  unchanged:* the reason is that the ledger does not yet support a generated split's data
  identity (it has no registered cohort version), not that such a result counts for less; its
  report and ranks stay at `--output`, and extending the ledger to them is later work. Since M5
  a report at `--output` is refused before that, because no registry's report store holds it
  ("… is not a report the registry's report store holds", below); the message quoted here is
  for one placed in a store. Behind both is the same reason: a generated split has no registered
  cohort version, and so no report store. `--split val` is the checkpoint-selection split, not
  held-out data.
- **A generated split's report and ranks are staged and renamed into place** (ranks first); an
  existing `--output` is still replaced. *Superseded by K8-6r.4 (2026-11-07):* neither file ever
  replaces one. A run whose `--output` or `<output stem>_ranks.json` already exists (a link
  included) is refused before anything is read, saying what it found, and a file that appears
  after that check is not overwritten either: the run then fails, saying what it left. An empty
  file at `--output` is a claimed place whose publication failed, not a report, and ranks with no
  report beside them are an interrupted publication, not a result: each refuses the next run on
  that path and stays where it is, since no earlier file is deleted or renamed to make room.
  The refusal looks at those two names only, so it also says what else such a file may be:
  another run's publication not yet finished, or, at the ranks name, a file another `--output`
  wrote. Measure to a new `--output`. Each file is placed by a hard link, which fails when
  anything is already there; where the filesystem has no hard links (FAT or exFAT, say), the
  target is first claimed as a new empty file and the written file then renamed onto it. That
  rename is itself an overwriting call: it overwrites no other run's file only while the target is
  still the empty file this run has just claimed, so it relies on nothing else replacing or
  removing that claim in between, which this program never does and cannot stop another writer or
  a person from doing. Neither Windows nor a real FAT or exFAT mount has been tested.
- **Ledger schema 3 (M4), schema 4 since K8-6r.2.** An existing `evaluations.json` of schema
  1 or 2 is refused — by `--record`, by `record_evaluation.py` (`--report` and `--show`) and by
  the recorded-results readers, which report the ledger as not read (on the Diagnosis card:
  "Recorded results: ledger not readable"). Nothing migrates it and its results are not carried
  over: **archive it by hand**, for example `mv evaluations.json evaluations.v2.json`, read it
  with the revision that wrote it, and re-measure what you need with this revision, then
  register the new reports (the refusal says the same). A report written before M4 is refused
  too, with an instruction to re-measure. **Schema 3 and 4 are both read** as written, and
  reading never rewrites a file. The first registration into a schema 3 file writes schema 4
  and records from which sequence every record names its run (`run_identity_from_sequence`);
  earlier records stay as written, their run "not recorded", and no run is invented for them. A
  new ledger starts at schema 4. A build that knows only schema 3 refuses a schema 4 file
  ("ledger not readable") until it is upgraded again; nothing in the file is lost. A schema 4
  file whose `run_identity_from_sequence` was lost or made unreadable (missing while the file
  holds records, not an integer, below 1, or above the next sequence) is still read, but no run
  that a record does not name can be registered into it: restore that field from a trusted
  backup. A hand edit that leaves it readable is taken as written, as any other hand edit is.
- **`record_evaluation.py`** takes `--checkpoint FILE` or `--checkpoint-dir DIR`, exactly one.
  With either, the ledger is written beside the checkpoint's resolved path. For a directory whose
  checkpoint is a link, that is beside the link's target, no longer in the directory named.
- **`scripts/audit_split_overlap.py`**: `--evaluation-cohort-kind` is removed; a test cohort is
  audited with `--registry DIR --cohort LABEL`. `--registry` without `--cohort` (or the reverse),
  and `--splits` beside `--cohort`, are rejected command lines (exit 2, with the usage line). The
  version's graph and dataset record digests are compared with those this workspace's manifest
  records, without loading tensors; only `train` is read. The report's `schema_version` is 6.

### Since M5-1: registration from the report store, runs that differ, history, determinism

These apply to `measure_scorer.py --record` and `record_evaluation.py --report` alike, since
both go through the one registration function. The exit codes above are unchanged.

**A report is registered only from the registry's report store.** `--report` must name
`<registry>/versions/<label>/reports/<run id>/report.json`: the path the measurement printed as
`Report:`. Before anything is written, the registration checks four things:

- it finds the registry and the version from that path, and reads the version;
- the report must name that version exactly (label, role, manifest digest, sources, graph,
  mapping and counts);
- its run directory must carry the first 12 hex digits of the checkpoint it measured;
- the checkpoint and ledger checks above still apply.

A copy anywhere else is refused before it is read: "… is not a report the registry's report
store holds … Register the store's original instead". You can still read and share a copy, but
you cannot register it. A link to a stored report counts as the stored original. A `report.json`
in the store that is a link to a file elsewhere does not count. **The registry must be the
deployment's** (since the M5 review, BACKLOG 37): a copy of the whole registry holds the same
bytes in the same structure, but it would keep its own report store and usage history, which
Research › Models and the job runner never read, so its reports are refused ("…
is not registered: the registry … is not the deployment's: the results registry saved in Settings
is …, which resolves to …"). A registry moved as a whole works again once the Results registry in
⚙ Settings › Data locations names its new place (or `SHEPHERD_REGISTRY`, where it is set, for the
service and in your shell); no absolute path is stored as an identity. If `--record` finds its
registry is no longer the deployment's (a link retargeted during the run), the run exits 3,
keeps its report and offers no register-later command, since that command would be refused the
same way. The check catches a registry reached by mistake; a command run with the variable set to
a copy on purpose uses that copy. A generated split's report,
written to `--output`, is never in a store, so this is now why it is refused.

**Runs that differ are kept and described, never refused** (policy rev 16, since K8-6r.2;
until then they blocked their key). Every valid run is its own record, so runs under one set of
conditions (same checkpoint, cohort version and measurement settings) whose results differ are
all kept as recorded. The registration reads only the run it registers, and prints the group
note after its outcome (above). The store, the Test page, Models and the API describe such a
group as "runs under these conditions differ", naming what differs and every run that carries a
differing report. Without deterministic algorithms, runs can differ: the description is
neutral, and every result is valid as recorded. Only when the group records deterministic
algorithms on were its runs expected to agree, so the pages mark the difference in amber with
"— investigate". The API keeps the value `contested` for it, with this new meaning. Without
`--record` the run always prints the register-later command. To investigate:

- compare the reports' environment facts (each `report.json`'s `manifest.environment`);
- re-run with `--deterministic`, which is its own set of conditions. Deterministic runs are
  expected to agree, so the note and the pages flag a difference between them for
  investigation.

An investigation note records who looked, when and what they found. Notes go to
`<registry>/versions/<label>/reports/notes.jsonl`, kept with the group's reports and never in
the ledger. They change nothing. Research › Test adds one from the dashboard, as an operator
control (§4.14). The tools never delete anything.

**Another run's report never blocks a registration.** A report in the store that cannot be read
or parsed, a run directory or `report.json` that is a link out of the store, and a report whose
conditions cannot be told are each listed by their own run with their own reason. They mark no
other run and no group. A report of the same conditions that this revision cannot compare makes
that group's comparison incomplete (`cannot_be_checked`, "comparison incomplete"), which is a
description only. The report you register is still checked in full: its place in the store, its
bytes, its version block, its run directory, its checkpoint and the ledger. A store that cannot
be listed at all leaves the Test page unable to confirm a report, so its Register stays off and
says why; register the run with `record_evaluation.py --report …`, which reads only that
report.

**The usage history** is `<registry>/versions/<label>/reports/usage.jsonl`, one JSON object
per line, appended and never rewritten. It records:

- every measurement of the version (`test_run`: when, run id, checkpoint and report digests,
  the run's mode and metrics, `n_ranked`, whether it was deterministic, the device, whether `--record`
  was asked);
- every registration that wrote a ledger (`registered`: its run id, outcome and the run's own
  sequence). Entries written before K8-6r.2 with the retired outcome `corroborated` stay in the
  file and are shown as recorded;
- until K8-6d, every model loaded from a list ordered by the version's score (`model_load`: the
  metric and scoring group that ordered the list, and whether the load took effect, with why).
  Ordering by test score has retired and nothing writes these entries now; entries already
  written stay in the file, and Research › Models shows them as recorded (§4.14).

It holds aggregates only, no case id. The measurement appends its entry right after the report
is published, before it writes its `--outcome` file. If that append fails, the run stops with
exit 1 ("measured, but the run did not finish"), says the report was written and that the run is
not in the history, and does not register; its outcome file is still written, with
`"complete": false`. If the outcome file cannot be written, the run stops the same way and says
it is in the history. If a registration's own entry cannot be appended, the registration stands
and says so on a `NOTE:` line. Every entry starts a line of its own: an append that was cut short
(a crash, a power loss) leaves a broken last line, which the next entry closes rather than
continues, and which a reader names as a line that is not an entry. An append whose write fails
is taken back, so it leaves no part of its entry; if even that fails, the error says the end of
the file may hold part of it. Each append to `usage.jsonl` or `notes.jsonl` holds a lock file beside
it (`usage.jsonl.lock`, `notes.jsonl.lock`), kept after use: do not remove it. Another writer waits
up to 10 s for it. Past that, nothing is written to that file: a note asks you to add it again, a
registration stands and says the usage history was not written, and a measurement stops as above
(exit 1) with the command that registers it later.

**New `measure_scorer.py` options.** They are there for M5's job runner, and you can use them
by hand too, in a shell where the GPU lock is configured (§4.11). `--expect-version-sha256` and `--outcome` apply to `--cohort` runs only (exit 2
with `--split`); the other two apply to both:

```bash
python scripts/measure_scorer.py --mode <protocol> \
    --checkpoint <file>.pt --workspace <ws> \
    --cohort <label> --registry /srv/shepherd/cohorts [--record] \
    [--deterministic] [--expect-checkpoint-sha256 HEX] [--expect-version-sha256 HEX] \
    [--outcome FILE]
```

- `--deterministic` turns on several settings before CUDA starts: PyTorch's deterministic
  algorithms (never warn-only), deterministic cuDNN with its benchmark off, and
  `CUBLAS_WORKSPACE_CONFIG=:4096:8` when that variable is unset. It never falls back to
  non-deterministic execution or to another device. An operation with no deterministic
  implementation refuses the run with nothing written, and so does a `CUBLAS_WORKSPACE_CONFIG`
  that PyTorch does not document as deterministic. The manifest records the settings, so
  deterministic runs are their own set of conditions. PyTorch promises reproducibility only on the same
  platform, device and versions; deterministic mode guards against known non-deterministic
  operations and does not certify a number.
- `--expect-checkpoint-sha256` and `--expect-version-sha256` refuse the run before anything is
  measured or written when the checkpoint read, or the version's `cohort.json`, has another
  SHA-256: the file changed after it was chosen.
- `--outcome FILE` writes a small JSON file. FILE must be new and its directory must exist; the
  run refuses before reading anything otherwise, so a file an earlier run left at that path is
  never read as this run's outcome, and a file named by mistake is never overwritten. Name a new
  file for each run (a job's own directory, say). The file is written once the report is published
  (`"complete": false`) and again at the end (`"complete": true`). It gives the report's path,
  run id and digest, the checkpoint and version digests, the measurement mode (`mode`: `C` or
  `D`, since Batch 3), whether the run was deterministic, and under `registration` whether the
  report was registered and why. A run refused before its
  report writes no outcome file. The file says what the run did. The report store and the ledger
  remain the record, and "kept" and "registered" are read from them. The job runner gives every
  test run it starts a new outcome file in a directory of its own (§4.11).

---

## 4.10 The dashboard on Gradio 6.30.0 (since M5, 2026-10-20)

The dashboard at `/ui` runs on **Gradio 6.30.0** (it was 5.29.1). `pyproject.toml` pins it
exactly, and `uv.lock` changed only in what that forces: gradio-client 2.7.2, starlette 1.9.0
and huggingface-hub 1.16.1, with brotli 1.2.0 and hf-gradio 0.4.1 added and aiofiles and ffmpy
no longer needed. No other package changed version.

**Run `uv sync --inexact` after pulling** (or rerun `deploy.sh` / `deploy.cmd`, which do the
same; `--inexact` keeps the PyG extensions the deploy scripts install outside the lock, see
`requirements.txt`). There is no fallback to Gradio 5: with 5.29.1 still installed the service
starts and the REST API works, but the log says
`Failed to mount Gradio dashboard: mount_gradio_app() got an unexpected keyword argument 'theme'`
and there is no `/ui`.

### What is switched off, and why

The dashboard is mounted with these settings, whatever the `GRADIO_*` environment variables say
(`src/webui/app.py`, `mount_options`):

| Setting | Why |
|---|---|
| `run_history=False` | Gradio 6 otherwise records each call's inputs and outputs in the browser and offers to save them to a Hugging Face bucket. Diagnosis inputs are a patient's phenotypes. The run-history page answers 404 |
| `enable_monitoring=False` | Left unset, `/ui/monitoring/summary` serves the queue's event analytics. It answers 403 |
| `mcp_server=False` | It would publish every dashboard event as an MCP tool. Its routes are absent |
| `ssr_mode=False` | Server-side rendering starts a Node.js process |
| `analytics_enabled=False` | On the dashboard itself, since 2026-10-12: no usage analytics and no version check |
| `max_file_size="1mb"` | Gradio's per-file upload limit, a second line of defence behind the guard's refusal of the upload route (below; §4.13) |
| `footer_links=[]` | Since M5-2: Gradio's footer (its API page, "Built with Gradio" and its own Settings, with a dark mode the dashboard's colours lack and the screen recorder) is not shown |

**CORS** is tightened since M5-1, together with D8 (§4.13): **by default no cross-origin
browser access is granted; administrative operations are still checked by D8 in the backend.**
The parent app keeps its `CORSMiddleware`, now with an empty allow list (`src/api/main.py`), and
since Gradio 6.25 a mounted app adds no CORS headers of its own when the parent app has exactly
that class, so `/ui` follows the same policy. Until M5-1 the configuration was
`allow_origins=["*"]` with `allow_credentials=True`, which under Starlette 1.9 echoed every
request's `Origin` with `Access-Control-Allow-Credentials: true`: a page on any site, opened in a
browser holding HTTP credentials or a client certificate for the service, could read the
responses of `/api/*` and `/ui/gradio_api/*`. It no longer can.

**Framing** is refused since M5-3: every response, the dashboard's and the API's, carries
`X-Frame-Options: DENY` and `Content-Security-Policy: frame-ancestors 'none'`
(`src/api/middleware/frame_guard.py`). D8 (§4.13) checks where a request arrives from, not the
page it was made from: a dashboard loaded inside another site's frame makes same-origin requests
that D8 allows, so without this an invisible frame laid over a hostile page could turn the
operator's click into Restart Backend or a Load. No page frames the dashboard, its own included.

### The route guard

Gradio 6.30 adds two routes to every mounted app that cannot be switched off upstream, and keeps
an upload route the dashboard does not use. The service refuses them before Gradio sees the
request (`src/api/middleware/gradio_routes.py`):

- **`/ui/gradio_api/file=<URL>`** (and the older `file/<URL>`). Since Gradio 6.20 (issue
  #13593, PR #13596) the server fetches an `http(s)://` target itself, ignoring `HTTPS_PROXY`,
  and streams it back on the dashboard's own address; for some URLs it serves a remote HTML page
  inline, as if it were the dashboard's own page. Every spelling of a URL scheme is refused:
  upper or mixed case, percent-encoded, `//host`.
- **`/ui/gradio_api/process_recording`**, which turns an uploaded screen recording into
  temporary files and may run ffmpeg. Gradio's Settings panel, whose
  screen recorder posts there, is hidden since M5-2 with the rest of Gradio's footer; a recording
  posted by any other means is refused like the rest.
- **`/ui/gradio_api/upload`** and its progress stream `upload_progress` (since M5-1). The
  dashboard has no upload control, and another site's page can post files there with no
  preflight: Gradio writes up to 1000 files a request into its temporary directory and never
  removes them. *(2026-11-29, the Datasets round, on `claude/datasets-pipeline`, not merged into
  `main`: the dashboard now sends a file from "This computer" in Datasets, to the service's own
  receiver, `POST /api/v1/uploads/{kind}` (an operator route that checks the kind, the name, the
  length and the folder before it reads a byte; §4.14), never through this route. This route stays
  refused, and its refusal now names the receiver: "Refused: files are sent to this server through
  POST /api/v1/uploads/{kind} only; nothing was written.")* *(2026-12-02: the browser upload is
  retired by the owner's rule of 2026-12-01 (the client sees only the web interface, every
  dataset and model exists only on the server, and the client only has the server download and
  manage datasets, build training sets and serve models), and its receiver with it. The
  dashboard again has no upload control; this route stays refused, in words that name no route:
  "Refused: this server takes no file from a browser. Its datasets come from its import folder or
  its own downloads. Nothing was written.")*

A refusal is `403` with a one-line reason and `connection: close`. The request body is not
read, and the request log shows the refusal like any other response. The dashboard's own
downloads do not use Gradio's `file=` route (since the external review of 6a2d52e, OPS-C-R4):
each export (the Diagnosis tab's CSV and Markdown report, Models › Results' Export) downloads
from `/ui/download/<id>`, a link that names an opaque id, never a server path. The id serves its
file, `HEAD` and `Range` requests included, while the file lives (a day after it was written) and
only in the service process that offered it (a link from before a restart is gone); any other id
answers `404`. The page follows each such link as a download, so clicking an export whose link is
gone ends as the browser's failed download and the dashboard stays on screen with its result and
inputs. (Since M5-2 the Training page's Export CSV comes as text through the page's own
server function and the browser saves it; no file is served for it.)

### What else changed in the dashboard

- **Training Console charts** look as before (the y axis starts at 0, each series keeps its
  colour). The Epoch Window now only filters rows; the x axis follows them. (Replaced in M5-2 by
  one zoomable figure without an Epoch Window: §4.14, Research › Prepare › Training.)
- **Runtime Settings** refreshes the restart lock when its tab is opened: Gradio 6 does not run
  a timer in a tab that has not been opened yet. Since M5-3 it then reads it again on the
  dashboard's shared slow timer while the page is shown, and has no timer of its own. The backend
  refuses a restart while any GPU job runs, training or a test run (§4.11), either way.

### Platforms

Tested backends: Linux x86_64 (the development environment) and Linux ARM64 (the homelab,
checked by the reviewer). **A Windows backend has not been tested with Gradio 6.30.0** and stays
marked untested until one is available; Windows browsers are part of the browser checks.

## 4.11 One GPU job at a time: the GPU lock and the job runner (since M5, 2026-10-20)

Managed training and evaluation jobs exclude each other: the jobs the WebUI and the API start,
and `scripts/train_model.py` and `scripts/measure_scorer.py` run from a shell. **So does the
service's inference on CUDA** (since the ops-wiring round, 2026-11-12; below, "CUDA inference
holds the lock"). A job that cannot have the GPU is refused, naming who has it; nothing is
queued.

### The GPU lock

One lock file per deployment, whatever the workspace, named by the workspaces root alone:

| Settings | Lock file |
|---|---|
| a workspaces root in effect: `SHEPHERD_WORKSPACES_ROOT=/absolute/root`, else the workspaces folder saved in Settings › Data locations (since 2026-11-16, §4.12) | `<root>/.shepherd-gpu.lock`: **the root is the lock's one name** (since the root-cause round of 2026-10-22); no other setting names a lock |
| none | **not configured**: every managed job is refused (since the review of 8242b47): the CLIs exit 1 before anything is read, the service refuses every start, each saying how to configure the lock |

**`SHEPHERD_GPU_LOCK_FILE` is no longer read** (since the root-cause round of 2026-10-22). It
named a lock file of its own, beside the root or instead of it, so a service configured with it
and a shell given only the root each counted as configured, locked two files and ran side by
side (a service with no root lists no workspace, but `POST /api/v1/training/start` takes a
workspace path). Remove it from the service's environment and from your shell; where it was the
only setting, every job is now refused as not configured until the root is set.

**Upgrade only while no training or test run is running** (since round 3 of the review fixes,
2026-10-22), from a shell or from the service: a job started by an earlier build is not seen by
this build's lock. A build without M5's GPU lock mechanism takes no lock at all, and an M5 build
from before the root-cause round may hold the file `SHEPHERD_GPU_LOCK_FILE` named, the old lock
name, which this build does not check. Stopping the service for the upgrade stops the jobs it started; for a CLI started from a
shell, check first with `pgrep -af 'train_model.py|measure_scorer.py|setup_demo.py'` (or
`nvidia-smi`). After the upgrade, remove `SHEPHERD_GPU_LOCK_FILE` from the service's environment
and from your shells.

A root that is set but unusable (a relative path, a directory that does not exist, a path under a
directory the service account may not search) refuses every job rather than running it unlocked,
and the status shows why (`gpu.lock.problem`). *2026-12-19 (BACKLOG 120):* so does a root saved
in Settings › Data locations while the saved settings file cannot be read: the status says the
cause, never the system's text, and the next step for the administrator, "The saved settings
file … cannot be read (the server has too many open files): the workspaces folder is not known.
Ask the administrator to check the open-file limit, then try again. The GPU lock under it cannot
be checked either, so every managed GPU job is refused until the file can be read." ("permission
to read it is denied" with the file's permissions as the step, "the system could not read it"
with the service log). A training or Fine-tune start refused for it says "The server has too
many open files, so training did not start. Ask the administrator …" ("The server could not check
the GPU lock, …" for another cause; for a permission refusal, "The GPU lock cannot be checked: "
and the status's words). A test start checks its report's place first (since fix round 1) and
says that refusal, in the same class's words and step, for example "The test report … cannot be
checked against the results registry, so it is not written: The saved settings file … cannot be
read (the server has too many open files): the results registry is not known. Ask the
administrator to check the open-file limit, then try again. Nothing was started."
The system's text is in the service log, and the next start reads the file again: once the cause
is gone it goes ahead, with no change to the file and no restart. It said "(OSError: Too many
open files) … Fix it in Settings › Data locations." and, read from a cache, kept refusing until
the file changed or the service restarted. *2026-12-19 (BACKLOG 120, fix round 2):* the job's own
process reads the file too (its write rule and its GPU lock), and when the system refuses that
read there only, the job ends with its refusal in the class's words and step, as its last error;
its output says "The saved settings file … cannot be read (…)." and, for the exception, the one
line "An unexpected error, written to the service log with this job's whole output (job …); Ref:
OSError" (PermissionError for a permission refusal: the exception's type, never its text). The
system's text is in the service log only: until then it was in the job's status and the error
banner's Details for every viewer. A permission refusal of the file is a lock not checked, as the
other causes are: the start leads "The GPU lock cannot be checked: " (it said "cannot be used",
above words that said the lock cannot be checked).

`train_model.py` and `measure_scorer.py` take the lock right after reading their command line,
before the device or any input is read, and hold it until they end. When it is busy they keep
trying for about a second (so a job that is just ending does not refuse the next one), then
refuse with exit 1 and write nothing:

```
measure_scorer: refused: the GPU lock /srv/shepherd/workspaces/.shepherd-gpu.lock is held by a training job (train_model.py, pid 41234 on gb10, since 2026-10-20T09:12:03+00:00, as it described itself). One managed GPU job runs at a time: wait for it to end, or stop it where it was started. Nothing was written.
```

`train_model.py` logs the same sentence after `train_model: refused:`. The WebUI and the API
check the lock before starting a job and refuse the start with the same holder
("Nothing was started."); the job's own process then takes the lock itself.

**Every refusal of `train_model.py` is one line** (since K8-7b, 2026-11-08): whatever it refuses
before it claims its run directory is said as `train_model: refused: <why> Nothing was
written.`, exit 1, with no traceback (it is logged at `--debug` only). Among them: a run without
`--stage` (every run names its stage, a continued one included: `--resume <checkpoint>` with the
`--stage` of the run it continues), a run directory that already holds files, and a
`--config` file naming a setting this version does not have ("The configuration … names
settings this version does not have: num_workers."; since K8-7, `num_workers` and the old model
settings such as `conv_type` and `hidden_dim` are such settings, and `--conv-type`,
`--hidden-dim` and `--num-layers` are gone). An error after the claim is a failed run, logged as
"Training failed:" with its traceback, and so is an unexpected error before it, one that is no
refusal.

**The service and the shell where you run the CLIs read the same root.** Since 2026-11-16 the
simplest way is to choose it once in ⚙ Settings › Data locations (§4.12): the service, a shell
of the same account and the jobs the service starts read the saved file, with nothing set in any
environment. A start-time variable still wins in the process that has it: for a service
configured with `Environment=` lines in the systemd unit (§4.12; its template has a commented
line for the root and one for the registry), give your shell the same value (one file that both
the unit's `EnvironmentFile=` and your shell read). A CLI that sees no root is refused, exit 1,
with nothing written (`train_model: refused: No workspaces folder is set, so the GPU lock is not
configured ... Choose the folder in Settings › Data locations ... Ref: SHEPHERD_WORKSPACES_ROOT`);
so is `setup_demo.py --train-model`, which trains through the same trainer. setup_demo.py writes
the demo into that root, as `<root>/demo` (unless `--output-dir` names another folder), so the
dashboard lists it and its data sit beside the lock its training took; with no root in effect it
is refused with or without `--train-model`, nothing written (since T08: it used to write the
repository's `data/workspaces/demo` whatever folder was chosen; since 2026-11-29, on `claude/datasets-pipeline`, an
existing demo there is refused too, §4.5). Every process that
reads the same root takes `<root>/.shepherd-gpu.lock`, the service, your shell and its CLIs
alike, and nothing else names a lock. What one setting cannot settle, since each process reads
its own: a process whose environment names another root takes another lock. A saved root is
changed only while nothing holds the old lock (Apply, §4.12), and a taker checks after taking it
that the location still holds. `python scripts/deployment_settings.py show` prints what a shell
reads, to compare with Settings.

**`SHEPHERD_REGISTRY` (or the registry saved in Settings) is required in that shell as well** (since the M5 review, BACKLOG 37):
`measure_scorer.py --cohort`, `--record` and `record_evaluation.py --report` work only in the
registry it names and refuse while it is unset (§4.9). An `EnvironmentFile=` is not read the way
a shell reads it: systemd keeps interior whitespace and keeps quotes that do not open the value
(systemd.exec(5)), so a line such as `SHEPHERD_REGISTRY=/srv/my cohorts` gives the service and a
shell that sources the file two different values. Use a path without spaces or quotes. A
difference is refused, never guessed: the refusal shows the value as set and the path it
resolves to.

The holder describes itself in `<lock file>.json` (job type, command, pid, host, start time)
while it holds the lock, for the message above. That file is descriptive only: the lock is the
`flock` on the lock file. One left behind by a killed job is harmless: the next holder removes
it as soon as it holds the lock, and a description whose process has exited is never named as the
holder (the refusal says instead that the lock is held by a process that inherited its descriptor,
or by a new holder that has not described itself). **Never delete the lock file while a job
runs**: a new file would be a second lock. Git ignores it and its description wherever a root in
the checkout puts them (since round 3 of the review fixes), so `git clean -fd` and `git stash -u`
leave them alone; `git clean -x` and `git stash -a`, which remove ignored files too, still delete
it, so do not run them in the deploy checkout while a job runs.

What the lock does and does not guarantee:

- **It is released however the holder ends**: a normal exit or an error releases it, and after
  SIGTERM or SIGKILL the kernel does, so there is no stale lock to clean up after a crash.
- **It is cooperative.** A GPU program that does not take it is not stopped by it. The service
  takes it for CUDA inference only (below); serving on the CPU takes none. A test run that cannot
  get memory fails as a run, is reported, and registers nothing.
- **Inherited descriptors.** A program a job starts does not keep the lock (the descriptor is
  close-on-exec). A process the job forks without starting a new program — a worker pool under
  the `fork` start method, for example — shares it: a job that ends normally releases it
  for that process too, but when the job is killed (or exits without releasing), that process
  keeps the lock until it exits; the refusal then says the recorded holder has exited. **A job
  the service starts leads its own process group** (since the review of 8242b47), and a stop and
  the runner end the whole group, those processes included (below). A training CLI
  (`train_model.py`, `setup_demo.py --train-model`) forks no workers (since K8-7, 2026-11-08: its
  stage samplers draw batches in the main process, and the DataLoader workers it used to fork
  went with the ShepherdGNN loader), so ending its main process, by any signal, releases the
  lock; `kill -TERM -- -<pid>` ends the whole group when the CLI leads one (a CLI started in an
  interactive shell does, through job control). `measure_scorer.py` forks no workers either.
- **Keep the workspaces root, where the lock file is, on a local filesystem.**
- **Windows** uses `msvcrt.locking` on the file's first byte; a Windows backend is untested.
  There a child process is spawned, not forked, and does not inherit the lock's handle; the
  system's release of a dead process's file lock can be delayed; a stop sends CTRL_BREAK_EVENT
  to the job's console process group, and a backend with no console, which cannot send it, goes
  on to TerminateProcess, which ends the main process only. A Job Object, the true equivalent of
  a process group, is not added while the Windows backend is untested.

### CUDA inference holds the lock (since the ops-wiring round, 2026-11-12)

A model the service serves on CUDA holds the deployment's GPU lock, the same file the jobs and
the CLIs take, from before any candidate checkpoint is read until an operator stops inference;
the device that decides is the one the serving device rule resolves (§4.8), never the words of
a request. While it holds it, a training or test start is refused ("The GPU is in use by this
service's inference … stop inference first with POST /api/v1/pipeline/stop"), and so is a CLI
from a shell (`... is held by an inference job (the SHEPHERD service's CUDA inference: stop
inference first with POST /api/v1/pipeline/stop, pid … ) ...`). Starting a job never unloads a
model. **Serving on the CPU takes no lock** and excludes nothing.

- **A load**, at start-up or by a reload (Change model…, Models' Load, `POST
  /api/v1/pipeline/reload`), takes the lock for a CUDA device first, then checks the job runner
  (a job it has just started holds the slot before its process takes the lock), then builds and
  checks the candidate. Refused, nothing is read: the GPU in use, naming the holder; a job in the
  runner; or **no lock configured**: with no workspaces folder set (or one refused) CUDA
  serving is refused in the jobs' words, while CPU serving still loads. Changing models on CUDA
  keeps the one lock; a CPU model replacing a CUDA one gives it back once the diagnoses the CUDA
  model accepted have ended. A refused candidate, out of memory included ("The model in use
  keeps serving; stop inference first …"), leaves the model in use and its lock as they were;
  nothing is unloaded to make room.
- **One load or stop at a time.** A second load, or a stop during a load, is refused at once
  ("A model is being loaded in this service; … never queued"), never queued.
- **The stop** is `POST /api/v1/pipeline/stop`, an operator control (§4.13), with a JSON body:
  `{}` stops whatever is served, `{"expected_checkpoint_sha256": "<64 hex>"}` only that model
  (another one keeps serving). An empty or ill-shaped body is refused with 422. New diagnoses are
  refused at once (503, "Inference is stopping …"); the accepted ones finish, with no timeout and
  nothing killed; then the model, its graph and the lock are released, and only then does the
  answer say `"released": true`. With nothing loaded it says "Nothing to stop". The GPU memory
  the allocator returns is measured, not promised (`GET /api/v1/system/resources`).
  **Diagnosis's Stop inference** (§4.14) is the same stop, called in the service, bound to the
  model the card showed.
- **Start-up**: with no model configured in its environment the service starts with none, and no
  other model is chosen. One configured there goes through the same lock and checks; busy or
  refused, the service reports not ready with the reason (`/ready` 503).
- **Restart Backend and a stop of the service stop serving** first (the job runner's section
  below). A model loaded from the page is not loaded again after a restart; one configured for
  start-up is. A killed service's lock is released by the kernel, and no file pretends a holding.

### The job runner

The service behind the Training Console and the training API now runs two kinds of job, each its
own script: training (`train_model.py`) and test runs (`measure_scorer.py` on a registered
cohort version, the same CLI an operator runs). One job at a time:

- **A job that is running or still stopping holds the GPU**, whatever its type. A training start
  while a stop is still waiting for its process is now refused (it used to be accepted, and could
  start a second process beside the one being stopped).
- **A stop reaches only its own job type**: a training stop never stops a test run, nor the
  reverse. It sends SIGINT to the job's main process (its graceful stop), then SIGTERM to the
  job's whole process group after 30 s, then SIGKILL to the group after 10 s more, and answers
  once no process of the job is left: each job leads its own process group, so any process it
  forked without exec, which shares the GPU lock, ends with it, and once the main process has ended
  the runner ends what is left of the group before it says how the job ended and frees the slot
  (since the review of 8242b47: a worker used to outlive a stop that said "stopped" and keep the
  lock). A worker left as a zombie (a container whose PID 1 never reaps) holds nothing and does
  not keep the slot. `POST /api/v1/training/stop` no longer holds up the rest of the API
  and the dashboard while it waits. **A stop that arrives after the process has ended on its own**
  (while its result is still being read) is refused (`409`, "had already ended on its own ...;
  nothing was stopped") and changes nothing: a failure stays `failed`, with its message.
- **How a job ended:** training `completed`, `failed` or `stopped` (as before); a test run
  `completed`, `failed` or `cancelled`, `cancelled` only when the cancel is what ended it (a run
  that ended on its own as the cancel arrived keeps that ending). A failure caused by a signal
  says which (`Process ended by SIGKILL`, for the out-of-memory killer). **A cancel that lands
  while a test run's interpreter is still starting is a cancel too** (since K8-13, 2026-11-08): on
  POSIX the runner starts a test run with SIGINT held, and `measure_scorer.py` takes it as soon as
  its own handler is in place, so the run says "measure_scorer: cancelled" and ends by SIGINT. It
  used to end the start with exit 1 or 2 ("Fatal Python error" while Python imported `site`) and
  be recorded `failed`. Training runs are not started this way.
- **A test run's report is read from the disk once it ends.** Each test run writes its outcome
  file (`measure_scorer.py --outcome`, §4.9) into a directory made for that job alone, naming the
  report it published and the digest of those bytes; whether that report is kept and registered
  is then read from the report store and the ledger by the registration's own helper, with that
  digest, never inferred from the exit status (the status's `outcome` gives `kept`, `registered`,
  a `summary` with the reasons, and the run's own `run_outcome`). **No outcome file means no
  report was published**, unless a run directory for its checkpoint appeared in the store during
  the run (a run stopped between publishing its report and writing its outcome), which is then
  read the same way and said so. The job's directory is removed once the run has been read.
  After a cancel the status says what was left; after SIGTERM or SIGKILL it also names where
  staged files (`*.tmp`) may be left: the run directory and, for a run that was registering its
  report, the checkpoint's directory, where its ledger is.
- **Runtime Settings' Restart Backend** is refused while any job runs, training or a test run
  (the note beside it now says "Restart is off while a GPU job (training or a test run)
  runs.", since the ops-wiring round's B5), and while a model
  load or a stop of inference runs. After its short delay it closes the job runner's GPU slot,
  only if no job holds it and in the same step as that check, and keeps it closed until the
  process is replaced; **then it stops serving** (since the ops-wiring round): the accepted
  diagnoses finish and the model and the GPU lock are given back before the process is
  replaced, and a failed restart loads nothing. A job started during the delay aborts the restart, and a start asked for after that is refused, never orphaned by the restart
  (since the root-cause round of 2026-10-22). A stop of the backend begun before the process is
  replaced (Ctrl-C, `systemctl stop`) aborts the restart too: its signal is recorded before
  anything else, and the restart's last check and its exec are one step (since round 3 of the
  review fixes). One case this self-exec restart cannot close: a stop signal that arrives as the
  exec is made, before its handler has recorded it, is lost with the old process, and the new one
  serves on; under systemd the unit then SIGKILLs the whole service, a job started meanwhile
  included, after `TimeoutStopSec`, and in a terminal a second Ctrl-C stops the new backend. It is
  a limit of the restart replacing its own process image: a restart made by a supervisor could
  close it, and none is built (BACKLOG 47).
- **Stopping the backend stops its job** (the owner's decision of 2026-10-22). Because a job
  leads its own process group, a Ctrl-C, a Ctrl-\ or a hangup of the terminal the backend runs
  in, or a SIGTERM sent to the backend alone, no longer reaches the job itself; the backend stops
  it instead, as a stop above does, starting when the signal arrives (a Ctrl-\ is routed there
  too since the root-cause round of 2026-10-22: it used to leave the job training with the lock;
  the backend still ends by it, after the job's stop). **The process that was started is the
  server on every POSIX start path** (since round 3 of the review fixes): `launch_shepherd.sh`
  execs the launcher, and the launcher execs into uvicorn, in its browser mode too (the browser is
  opened by a helper of its own), so a SIGTERM sent to the PID you or a supervisor started is the
  server's; a launcher waiting beside the server used to end alone, and the server served on with
  its job. On Windows the launcher waits beside the server, and the stop goes through the
  console's Ctrl-C or Ctrl-Break. Under systemd the unit's
  `KillMode=mixed` sends the stop's SIGTERM to the server alone (the launcher execs into it),
  which stops its job the same way, and systemd SIGKILLs what is left only once the server has
  exited, within `TimeoutStopSec=150`, which covers the backend's longest stop of its job; the
  unit used to SIGTERM the job's processes directly, ahead of the backend's graceful stop. When
  the server crashes, systemd SIGKILLs the job's processes. **From the signal on, the job
  runner's GPU slot is closed**: a start still under way (a request in flight, a dashboard event
  already queued) is refused ("The backend is stopping; nothing was started."), so no job can be
  running while the backend waits. Open dashboard tabs do not hold this up: uvicorn waits for
  every open connection before it finishes shutting down, and each tab keeps one open (its
  session heartbeat), so the backend ends those streams at the same signal. Another connection
  that does not close (a client that never finishes its request) keeps the backend waiting
  ("Waiting for connections to close") with the job already stopped; a second Ctrl-C ends that
  wait, and the backend still waits for the job's stop before it exits. A backend that is killed (SIGKILL, the
  out-of-memory killer) leaves the job running and holding the lock; the GPU chip names it; stop
  it with `kill -INT <pid>` or `kill -TERM -- -<pid>`. **Do not run the backend with
  `--reload`**: uvicorn's reloader restarts the server on every saved source file, and each
  restart's shutdown would stop a running training. The commands `setup_demo.py` prints have no
  `--reload`, and `python -m src.api.main` no longer reloads.
- `GET /api/v1/training/status` adds `job_id`, `end_time`, `exit_code` and `gpu`: the job holding
  the GPU, of either type, and the lock (`configured`, `path`, `held_by` with the holder's own
  record `holder` and `holder_alive`, `problem`, and `unset` when no workspaces root is set), the
  same reading the GPU chip shows (the `source` field went with `SHEPHERD_GPU_LOCK_FILE`: the
  root is the only one).
  A test run holding the GPU shows there, never as training.

Since M5-2, Research › Test starts and cancels test runs from the dashboard through this runner
(§4.14); no API route starts one. The exit codes of both CLIs are unchanged: a busy lock is a refusal before anything was written.

**A second slot, for data jobs** (since the Datasets round, 2026-11-29; on `claude/datasets-pipeline`, not merged into
`main`). The runner has two slots: the GPU slot above (training and test runs) and a data slot for one data job at a
time, a source download batch (`acquire_sources.py`, §4.5) or a workspace build (`build_knowledge_graph.py`). A data
job never reads or takes the GPU lock, needs no CUDA and never keeps a model from being served; a second data job is
refused, naming the one that runs. It is stopped by the same escalation, sent to its exact job id. Each data job has a
record, written before it starts, with its progress file beside it: `<state directory>/jobs/<instance key>/<job
id>.json` (mode 0600; the newest 50 of each kind are kept), in the launcher's state directory (on Linux
`~/.local/state/shepherd-advanced`, unless `XDG_STATE_HOME` or `SHEPHERD_STATE_DIR` names another). At the next start a
record that a stopped or killed service left running reads `interrupted` ("Interrupted when the service stopped.";
after a publish, "Interrupted when the service stopped, after its result was published; it is complete.") and the
staging it owned is removed; nothing is relaunched. A data job's process whose service is gone stops at its next check,
or at the one just before it publishes, and publishes nothing. A stop of the backend ends the jobs of both slots in
parallel, within the same bound as before (`TimeoutStopSec=150`), and Restart Backend and Stop service are refused
while either slot holds a job, naming it ("A workspace build is running"). The dashboard's views that start data jobs
are still being built; the scripts run by hand outside the runner, as before. *(2026-11-29, at `3175bff` on that branch:
the dashboard starts data jobs from Datasets: Sources' **Get N files** and **Retry** a sources job, Workspaces' **Build
workspace** a build, each stopped by **Cancel download** or **Cancel build** sent to the exact job id drawn; §4.14,
"Datasets: Workspaces, Sources and Evaluation data". The scripts still run by hand outside the runner.)*

---

## 4.12 Server settings and the server's lists (since M5-1, 2026-10-20; chosen in Settings since 2026-11-16)

M5's controls act on what the server lists, never on a path a request names (`docs/working/PLAN_TEST_RESULTS.md` D7 and D8; D8 decides who may trigger an operator control, §4.13). What the
server lists comes from its **data locations**: the workspaces folder, the results registry, the
import folder and the training evidence folders. **Choose them in the dashboard's ⚙ Settings ›
Data locations** (below): they are saved in one small file outside the repository and read again
at the next start. Each is read when it is used, in this order:

1. **an environment variable of the service** that is set and not empty (the table below): a
   start-time setting, which always wins. Set it where the service starts (the shell that runs
   `launch_shepherd.sh`, or `Environment=` lines in the systemd unit) and restart it. A deployment
   configured this way works as before;
2. else **the value saved in Settings › Data locations** (its applied value, below);
3. else nothing: what needs it is off and says why. **Nothing falls back to a default
   directory**, the repository's `data/workspaces/` included.

The deployment mode is never saved: an explicit `SHEPHERD_DEPLOYMENT_MODE`, else the local
start's default (§4.13). *History: from M5-1 until 2026-11-16 these settings came only from the
environment ("no request, form or saved UI file can set one"). The owner withdrew that rule on
2026-11-16: it made a start by double click unusable. An explicit variable still wins.*

Each variable below is a start-time setting of the location saved in Settings under the name in
brackets; the rules for a value are the same either way, and a saved value is checked again at
each read, as a variable is.

| Variable | Value | Unset or refused |
|---|---|---|
| `SHEPHERD_DEPLOYMENT_MODE` | `M1`, exactly (`m1`, ` M1` or `M2` are other values); not saved | the local start's default (`M1` from the desktop entry or `launch_shepherd.sh` with a loopback bind, §4.13), else read-only: every operator control is refused (D8, §4.13) |
| `SHEPHERD_WORKSPACES_ROOT` (`workspaces_root`, the Workspaces folder) | absolute path of an existing directory; its subdirectories are the workspaces, and `.shepherd-gpu.lock` directly under it is the GPU lock (§4.11) | no workspace is listed, and no GPU lock: every training and test run is refused |
| `SHEPHERD_REGISTRY` (`registry`, the Results registry) | the cohort registry (§4.9), the directory the commands take as `--registry`: absolute, existing, outside the repository; the only registry reports are registered from and `--cohort` runs measure in, for the service and the commands alike | no cohort version is listed; every registration and `--cohort` measurement is refused |
| `SHEPHERD_INTAKE_DIR` (`intake_dir`, the Import folder) | an existing directory outside the repository where you place `shepherd-cases/1` files to import; absolute | no import source is offered |
| `SHEPHERD_SOURCES_DIR` (`sources_dir`, the Source files folder; since 2026-11-29) | the ontology and annotation files Datasets downloads or adds, kept once by their content with a receipt of how each was obtained; an existing directory outside the repository, absolute, and neither inside nor around the Workspaces folder or the Results registry | nothing can be downloaded, added or built in Datasets |
| `SHEPHERD_TRANSFER_DIR` (`transfer_dir`, the Transfer folder; since 2026-12-01) | optional: where Datasets writes a package of a workspace and its models for another server and reads one brought from one, usually the folder a USB drive is mounted at (a fixed mount point the service account owns; eject the drive on the desktop before pulling it); an existing directory outside the repository, absolute, and neither inside nor around the Workspaces, Source files or Import folder or the Results registry. It is saved while the drive is mounted. A folder that is not there now stays set and reads "Not there now", never refused for good: that is a folder that goes with the drive, a desktop automount (`/media/<account>/<label>`) or a folder on the drive below a fixed mount point (`<mount point>/shepherd`, made on the drive before it is saved). A fixed mount point itself stays when the drive is out, empty: it passes every check and is this server's own disk, so a package exported then is written there, and Check says so under its Holds line ("On this server's own disk: no drive is mounted there."; since the review of 2026-12-01) | no package can be exported or imported |
| `SHEPHERD_TRAINING_EVIDENCE_DIRS` (`training_evidence_dirs`, a list: the Training evidence folders) | optional: R10 evidence directories, as `--training-evidence` takes them, separated by `:` (`;` on Windows); each absolute and existing | none; an entry known not to be a directory refuses the whole setting; one that cannot be checked is kept and noted |

For a service started from a shell or a unit that sets them (each one wins over the value saved
in Settings):

```bash
export SHEPHERD_DEPLOYMENT_MODE=M1
export SHEPHERD_WORKSPACES_ROOT=/home/you/SHEPHERD-data/workspaces
export SHEPHERD_REGISTRY=/srv/shepherd/cohorts
export SHEPHERD_INTAKE_DIR=/srv/shepherd/intake
```

- **`M1`** is SPEC_4's single-workspace deployment, reached on the machine or through SSH
  forwarding, operated by the owner or a designated technician (`docs/working/PLAN_TEST_RESULTS.md` §4.9 question 3). It is one of the
  conditions an operator control checks, not an authorisation. D8 checks each request it handles
  for the others. Do not set it behind a reverse proxy or on a machine other people can log in to.
- **The deployment mode is applied by D8** (§4.13), on every operator control at the moment it
  handles a request: unset (outside a local start) or any other value, each one is refused and
  the deployment is read-only for them. Diagnosis, the status pages and the read-only lists work
  either way.
- **The workspaces root may be inside the repository** (the repository's `data/workspaces/`, for
  example), but only when you name it; the suggested folder is `~/SHEPHERD-data/workspaces`. A
  relative path, a missing directory and a file are refused.
- **The GPU lock follows the workspaces root** (§4.11): the lock is `<root>/.shepherd-gpu.lock`,
  the lock's one name; `SHEPHERD_GPU_LOCK_FILE` is no longer read. A shell where you run the
  formal CLIs needs the same root, and with no root set every training and test run is refused.
- **The registry and the intake directory hold patient-level data.** They follow the
  registry's rule (§4.9): a relative path, a missing directory, and a path that resolves inside
  the repository (through a symlink too) are refused. `--registry` on the command line and
  `SHEPHERD_REGISTRY` are checked by the same function. Create both where only the accounts that
  run the service and the commands can read them, for example `mkdir -m 700`.
- **A directory the service account cannot reach** (a parent it may not enter) is refused as
  "cannot be checked", with the error, and its feature is off; an evidence directory is the
  exception (next item). Inside the registry, a `versions/` the service cannot read refuses the
  cohort list with that reason; a version, a `reports/` or a run directory it cannot read is
  listed with the reason, and the rest of the list stands.
- **Evidence directories**: an empty entry (a doubled or trailing separator) is skipped, never
  read as the working directory. A repeated one is kept once. One the service account cannot
  check (a parent it may not enter, an I/O error) is optional evidence, so it is kept: the Test
  page names it in amber, and Start stays enabled. R10 cannot look in it: a scope found
  elsewhere stays found, and one found nowhere else reads `unverifiable`, naming it. A relative
  path, a missing directory and a file still refuse the setting.

### One set of data locations for every entry point (2026-12-09)

The dashboard, the HTTP API, the command lines and the jobs the service starts all take their
data locations from this one setting, in this order: the variable set for that process
(`SHEPHERD_*`, the table above), else the folder saved in Settings › Data locations, else
nothing. **Nothing reads the repository's `data/` unless you name it**: a missing setting or
file is refused in plain words and never read from another place. A folder of the repository
named on purpose is used as named (the Workspaces folder may be inside it; the four below that
hold patient-level, source or transfer data may not). The ignore rules keep whatever is under
`data/` off GitHub.

| Folder (suggested) | Holds |
|---|---|
| Workspaces (`~/SHEPHERD-data/workspaces`) | one directory per workspace, and the GPU lock `.shepherd-gpu.lock` |
| Results registry (`~/SHEPHERD-data/registry`) | cohort versions and the reports registered against them |
| Import (`~/SHEPHERD-data/import`) | `shepherd-cases/1` files you place to import |
| Source files (`~/SHEPHERD-data/sources`) | the four source files, each once by role and SHA-256 with its receipts: `<role>/<sha256>/<file>` |
| Transfer (optional; a USB drive's folder) | packages written for, or brought from, another server |
| Training evidence (optional) | R10 evidence directories |

A **workspace** is one directory in the Workspaces folder: its graph export (`kg.json`,
`node_features.pt`, `edge_indices.pt`, `num_nodes.json`), its samples (`train_samples.json`,
`val_samples.json`), `split_manifest.json`, `kg.provenance.json` (the four source digests) and
`workspace_build.json`, and `runs/<encoder>/<date>_<run name>_<run id>/` for each model run
(`checkpoints/`, `logs/`). This round changes none of it.

**Command lines name what they use; nothing is assumed:**

- `train_model.py --workspace NAME` trains the workspace listed under that name in the Workspaces
  folder in effect (the server's own lookup), or `--data-dir PATH` a workspace directory, an old
  one under the repository's `data/workspaces/` included, with the same checks as before. With
  neither the run is refused. *Until 2026-12-09 a run given only `--stage` read
  `data/workspaces/default` under its current directory: a workspace there was trained on and
  written into whatever folder Settings named, and with none there it was refused; it never
  created one.*
- `build_knowledge_graph.py --source ROLE=SHA256` builds from the file kept in the Source files
  folder in effect, found and checked as the Datasets build finds it and read against that
  digest; a role's path flag (`--mondo-path` ...) and `--external-dir DIR` (a folder holding the
  two annotation files under their names) stay. An annotation file named by none is refused.
  *Until 2026-12-09 `--external-dir` defaulted to the repository's `data/external/`.*
- `build_knowledge_graph.py --workspace NAME` builds a new workspace of that name in the
  Workspaces folder in effect, as `train_model.py --workspace NAME` then trains it; a value with a
  path separator, or an absolute one, is a path (`./NAME` for the current directory). A bare name
  with no Workspaces folder in effect is refused (2026-12-09, round 2; until then a bare name
  was a path under the current directory).
- **A folder flag left out is the folder this setting gives** (2026-12-09, round 2): the
  command reads it as the server does (the variable set for the command, else the folder saved
  in Settings › Data locations, with the server's own checks). This holds for
  `acquire_sources.py --sources-dir`, `import_cohort.py --registry`, `measure_scorer.py
  --registry` (with `--cohort`), `export_package.py --transfer-dir`, `--sources-dir` (with
  `--source`) and `--registry` (with `--results`), `import_package.py --workspaces-root`, and
  `export_results.py` given neither `--workspaces-root` nor `--registry` (the deployment's own,
  as the Results segment reads them). With nothing set and no flag the command is refused,
  naming the setting and the flag; no folder is assumed. A folder named by its flag is used as
  named, and the registry, import, source files and transfer folders are held to the server's
  rule (outside the repository). The service passes every folder to the jobs it starts, so a
  job reads none of its own. `import_package.py --sources-dir` and `--registry` keep their
  meaning: left out, nothing of that kind is added. *Until 2026-12-09 (round 2) each of these
  flags was required, and a command line user copied the folder from
  `scripts/deployment_settings.py show`.*
- `measure_scorer.py` and `import_cohort.py` name their workspace as `train_model.py` does:
  `--workspace NAME` (listed in the Workspaces folder in effect) or `--data-dir PATH`; neither or
  both is refused (2026-12-09, round 2; until then `--data-dir` was required).
- The job runner and `POST /pipeline/reload` refuse a request whose `data_dir` is empty (until
  2026-12-09 it was read as the repository's `data/workspaces/default`, or its current
  directory).
- **An empty name or path names nothing** (2026-12-15; Codex's review of 4b0e5b83, B2):
  `--workspace` or `--data-dir` given as empty text or spaces only (an unset variable expanded
  by the shell, say), and the `data_dir` of `train_model.py --config` so, are refused before
  anything is read. Until then `import_cohort.py` and `measure_scorer.py` read `--data-dir ""`
  as the current folder. An explicit `.` is a path like any other, and a path with spaces is
  kept as given. Over HTTP an empty `data_dir` is an invalid request on `POST /training/start`
  and `POST /training/finetune` alike (422; the second answered 409 until then); 409 stays for
  a conflict with a job's state.
- **Every write into a data folder keeps the folders apart as Settings keeps them** (2026-12-16;
  Codex's rule, which the owner forwarded for this round and confirms at its review;
  `docs/CONFIG_AUTHORITY.md`, the note of that date). A new workspace, a run, the GPU lock, an
  evaluation record or a gene fixture in the Workspaces folder, a cohort version, a report, a usage
  or note entry in the Results registry, a source file in the Source files folder and a package in
  the Transfer folder are each refused before anything is written when that place is, holds or lies
  in a folder Settings keeps it apart from: one in effect, one named by a flag, or one set but not
  in effect (a variable set at start, or a hand-written settings file); a link to the folder, or
  another path to it (a bind mount of the folder, a drive mounted twice), counts as the folder. The
  same settings and the same place give the same answer from every entry: `build_knowledge_graph.py --workspace` by name
  or by path, `setup_demo.py`, `train_model.py`, `measure_scorer.py`, `record_evaluation.py`,
  `import_cohort.py`, `acquire_sources.py`, `export_package.py`, `import_package.py`,
  `derive_task_fixture.py`, the service's jobs and the pages that write. A package is also kept
  apart from the workspace it exports, and `import_package.py --registry` is held to the registry's
  own rule (an existing folder outside the repository). A job the service starts keeps the folders
  the service checked when it started it and reads no setting; a command given `--progress-file` by
  hand is compared with the settings as without it. *2026-12-16, fix round 1:* a folder
  bind-mounted whole inside another data folder counts as itself there too; a workspace named by
  its path is judged by its own directory for its runs, its gene fixture and the evaluation
  records beside its checkpoints alike; Create suggested folder never makes a folder the Save after
  it would refuse; and Settings' Apply never makes a GPU lock file where the rule refuses it.
  *2026-12-16, fix round 2:* a path is judged where it lands (`X/lnk/..` is the parent of the
  folder `lnk` links to, as Settings reads it); each write is judged at its own place, not only at
  its folder, so a folder mounted whole at `sources/` of the registry, at a role's folder of the
  Source files folder, at `.incoming` or at a workspace's `runs/` is seen there, by a command and
  by a job the service starts; a folder above a run's layout is taken for a workspace only when it
  holds its `split_manifest.json`; and an export the rule refuses removes no staging an earlier
  export left. *2026-12-16, probe 3:* a run directory written as `<workspace>/../run2` is the place
  beside the workspace, as written plainly; an import run by hand compares its source files' places
  before it stages the workspace. *2026-12-16, after Codex's review of `1301de18`:* the owner adopted
  this rule, the GPU lock's refusal below and, for a trusted local host, the check that the service
  started a job.
- **What a refusal says** (2026-12-16): both places, where each came from ("in effect", "set, not
  in effect", or the flag), why the two are kept apart, and the fix: name another folder or a place
  outside it, or correct the folders in Settings › Data locations, with the variables to look at (a
  variable set at start wins over Settings). Nothing is moved, overwritten or removed. A command
  exits with the code it uses for its other folder refusals (2 from `acquire_sources.py`,
  `export_package.py` and `import_package.py`, 1 from the others; the known issue below), a start
  from the service says "Nothing was started.", and CUDA inference is refused naming the two folders.
  While the Workspaces folder overlaps a Source files or Transfer folder set, the GPU lock cannot be
  taken there, so every GPU job and CUDA serving are refused until the folders are corrected.
- *Known limits (2026-12-16):* a second path to a subfolder of a kept-apart folder (a bind mount of
  a folder inside the Transfer folder, say) is not seen (BACKLOG 112), so keep one mount per data
  folder; a report file the operator
  names (`--output` of the audits, `export_results.py`, `build_index.py`,
  `measure_scorer.py --split --output`, `measure_scorer.py --outcome`) is not a data-folder write
  and is not checked; a folder set but refused for another reason (a relative path, a drive not
  there, a folder inside the repository) protects nothing until it is corrected. The check that
  the service started a job guards against mistakes and is not a security boundary: a command run
  by hand with the job owner variable set to its parent's pid and an open job record planted for it
  skips the comparison. A training refused once it holds the GPU lock leaves the empty lock file in
  its own Workspaces folder (BACKLOG 103). A folder mounted whole deeper inside a job's folders than
  the service can name when it starts the job (a stored file's digest folder already there, the
  test results' versions an import adds) is seen by the command run by hand, not by that job
  (2026-12-16). The check that the service started a job does not tell apart operators of the same
  system account: operators who must be kept apart and share an account that can write the job
  records need a permission separation of their own, not built. A path through a folder not there
  yet, then `..` (`Sources/new/../../elsewhere/x`), leaves that empty folder where it passes
  (BACKLOG 114); a build refused with a hand-given `--progress-file` has written that file
  (BACKLOG 115) (2026-12-16, Codex's review of `1301de18`).
- *Known issue (2026-12-15):* a command refused because nothing is set and no flag names the
  folder exits with status 2 from `acquire_sources.py`, `export_package.py`,
  `import_package.py` and `export_results.py`, and with status 1 from
  `build_knowledge_graph.py`, `train_model.py`, `measure_scorer.py` and `import_cohort.py`. The
  intended rule is 2 for a problem with the arguments and 1 for a run that failed; the codes are
  to be unified once the scripts and pages that read them have been checked for compatibility.

**A package imported on another server** goes into that server's own Workspaces, Source files
and Results registry folders, as its settings name them (the service resolves them and hands
them to the import job). Every location can be changed in Settings; `~/SHEPHERD-data` is only the suggestion.

### Choosing them in Settings › Data locations (since 2026-11-16)

Start the dashboard from its desktop entry or with `launch_shepherd.sh` and open ⚙ Settings (a
second start of the same configuration starts no second service: it opens the running one, or,
when no browser can be opened on that computer, prints the address to open; its "Operator
controls" line is the running one's. A second start whose environment sets a deployment mode or
a data location the running one does not have in effect now opens nothing: it says what runs,
its address and what it sets, and exits with status 1; stop the running one first (Settings ›
Stop service), then start again. A Save and Apply in the running one never makes a start that
sets nothing refuse. Since the review of 6a2d52e; before, such a start opened the running one
and reported success). The
**Data locations** panel has one row per location (Workspaces folder, Results registry, Import
folder, Training evidence folders; on `claude/datasets-pipeline` since 2026-11-29 also the Source
files folder, "Ontology and annotation files that Datasets downloads or adds, kept once by
content. Needed to download, add or build."; since 2026-12-01 also the Transfer folder, "Where
Datasets writes and reads packages, usually a USB drive's folder. Optional.", whose folder not
there now, its drive unplugged, reads "○ Not there now" with the next step "If it is on a USB
drive, plug the drive in on the server.", never "Not usable"; an empty fixed mount point is a
folder that is there, on this server's own disk, which its Check says under the Holds line,
"▲ On this server's own disk: no drive is mounted there.", since 2026-12-01): what needs it, what is in effect and where it came from
("Saved in Settings", "Set when the service started"), and a path box. A row with nothing in
effect keeps its box open ("Set to"): that is the next step. A set row shows its value with
**Change…** in the box's place (since 2026-11-24), which opens the box there ("Change to"), the
focus in it, with **Cancel** beside Check and Save; Cancel or Escape closes it and clears what
was typed, and a Save that changes the row closes it. Where a set row's facts stand beside its
name, Change… sits on the line they end on, level with their "Advanced: source ›", and takes no
line of its own (since 2026-11-25). With the box:

- **Check**: the value by the same rule a job's read applies (absolute, an existing directory,
  outside the repository for the two patient-level ones), "● Usable" with the resolved path,
  then on a line of its own what the server's own lists find in it ("Holds 1 workspace."); a
  folder that holds none yet says so, then where its contents will appear ("Holds no workspace
  yet. Each workspace built in it appears in Datasets.", or for the registry "Holds no cohort
  version yet. Each one imported into it appears in Datasets › Evaluation data."; *2026-11-29, on
  `claude/datasets-pipeline`: the registry's and the Import folder's next step names Datasets ›
  Evaluation data, where the import moved (before, "… appears in Research › Test."), and the
  Source files folder's "Each file got or added appears in Datasets › Sources."*);
  *2026-12-20 (BACKLOG 122, N3 fix round 2):* in a source files folder, a role's folder the
  system refuses to list or check is named, never counted as empty: "Holds at least 2 source
  files: <folder>/hpo cannot be listed (permission to list it is denied). Ask the administrator to
  check the file's permissions, then try again.", or with no file listed "Its contents cannot be
  listed: …", each class's step once. It had said "Holds no source file yet. Each file got or
  added appears in Datasets › Sources." (with no free descriptor too), or counted the other
  roles' files only;
- **Save**: saves it and applies it at once (below); a refused value saves nothing and says why;
- **Create suggested folder**, for a required folder that is not set: `~/SHEPHERD-data/workspaces`,
  `~/SHEPHERD-data/registry` or `~/SHEPHERD-data/import` (on `claude/datasets-pipeline` also
  `~/SHEPHERD-data/sources`, since 2026-11-29) under the service account's home,
  created only by that click (the registry and the import folder `0700`), then saved. Nothing
  is guessed: no old folder or slot is offered as data. A page that needs a folder not set names
  the same one ("its Create suggested folder makes SHEPHERD-data/workspaces in the service
  account's home folder"), from one statement in `src/config/deployment_settings.py`.

These are folders on the server machine (this computer when started from its desktop). Nothing
here blocks another page: with no workspaces folder only the lists and jobs that need one are
off; with no registry only cohort versions, cohort measurements and registration; with no model
only diagnosis. Every act is an operator control (§4.13), Check included.

**Where the saved values are kept**: `SHEPHERD_SETTINGS_FILE` when it is set (an absolute path: an
A/B slot, a test, the deployment probe; the launcher's `--settings-file PATH` sets it), else the
account's user configuration file:

| Platform | File |
|---|---|
| Linux | `${XDG_CONFIG_HOME:-~/.config}/shepherd-advanced/deployment.json` |
| macOS | `~/Library/Application Support/shepherd-advanced/deployment.json` |
| Windows | `%LOCALAPPDATA%\shepherd-advanced\deployment.json` |

It is written whole (a temporary file, flushed, renamed over it; `0600`, its folder `0700`) under a
lock beside it, so two pages saving at once cannot interleave. It holds an `applied` part, which
the service, a command run by hand by the same account and a job the service starts all read,
and a `saved` part, the latest choice; they differ only while a change waits.

**Apply** is the one step that changes what is in use. Save tries it at once, and so does each
start of the service. It goes ahead only while nothing could be using the old locations: no job
in the job runner and no holder of the GPU lock the old workspaces folder names (a command run by
hand, this service's CUDA inference). Otherwise the change stays pending: the panel says why
("▲ Saved, not in effect yet …") with **Apply**, and it also applies at the next start. So a
job's view of the locations never changes under it, and the GPU lock is never split.
*(2026-11-29, the Datasets round, on `claude/datasets-pipeline`: an Apply goes key by key, each
location when nothing could be using its old value, the others staying pending with their own
reason (`settings_store.APPLY_GATES`): the workspaces folder waits for a job of either slot and
the GPU locks; the registry, the Import folder and the training evidence folders for a GPU job
and the GPU locks; the Source files folder for a data job. The Source files folder and the
registry also wait while a file is being sent from a browser into either of them ("a file is
being sent from a browser into …"): the gate names no folder, so a send into one holds both, and
a send ends in minutes. A source URL saved in Datasets › Sources waits for nothing: a job takes
the addresses in effect when it starts.)* *(2026-12-02: with the browser upload retired, the
Results registry waits while an import writes a version into it ("a version is being imported
into the results registry"), the hold an Import takes in Datasets › Evaluation data, and nothing
else waits for an import: the Source files folder waits for a data job only.)*
*(2026-12-01, the package round: the Transfer folder
waits for a data job, since a package export writes into it and an import reads from it.)*
*(2026-12-02, the package round: the Results registry also waits for a data job, since a package
import whose test results are added writes into it; it reads "▲ Saved, not in effect yet" with the
job's reason until the import ends.)*

**A start-time setting wins**: a row set by an environment variable reads "Set when the service
started"; its box and Save change only the saved value, which reads "Saved, applies when the
start-up setting is removed". It is not applied while that setting is in place, by Save, Apply
or a start with the setting, so a command run by hand by the same account keeps reading the
value applied before, and a workspaces folder saved so never gives it another GPU lock than the
service's. The panel offers no Apply for it; the next start without the setting applies it.
Nothing writes an environment value into the file.

**A saved file that cannot be read** (not JSON, the wrong shape, another format) is never read as
empty: every location that would come from it is off, naming the file, and the panel shows one ✕
notice with **Replace the unreadable file (a copy is kept)**, which renames it to
`deployment.json.unreadable-<UTC time>` beside it; Save is off until then. A file that cannot be
opened (permissions, the disk) is fixed where it is and never renamed. *2026-12-19 (BACKLOG 120):*
a read the system refuses is said by its cause, never the system's text: "The saved settings
file … cannot be read (the server has too many open files)", "(permission to read it is
denied)" or "(the system could not read it)". The ✕ notice reads "Settings file cannot be read:
the folders saved in it are unknown and not used. Save is off until the server can read it.
Folders set when the service started still apply.", then the next step for the administrator
(check the open-file limit, the file's permissions or the service log, then try again), with no
Replace; every location that would come from the file says the same step, never "Fix it in
Settings › Data locations", and Save, Apply and Replace refuse with it. The next read tries
again: once the cause is gone the file is read, with no change to it and no restart (until then
one such read was kept, from a cache, until the file changed or the service restarted). The
file's path is shown to an operator only, as before. *2026-12-19 (BACKLOG 120, fix round 1):* a
folder saved in that file is not known, never taken for none saved: a command's folder, a write
(a workspace, a run, the GPU lock, a source file, a package) and Create suggested folder that must
be kept apart from it are refused, for example "The workspace … cannot be checked against the
source files folder, so it is not written: The saved settings file … cannot be read (…): the
source files folder is not known. …", and Check says "Cannot be checked" with the same words (it
said "Usable"). CUDA inference refused for such a read says its cause and step, "CUDA inference is
refused: the GPU lock cannot be checked, because the saved settings file cannot be read (the
server has too many open files). Ask the administrator to check the open-file limit, then try
again.", and the GPU chip's ⓘ leads with "The GPU lock cannot be checked: managed jobs are refused
until the server can check it." for every viewer. One page (Data locations, Datasets › Sources)
reads the file once, so it never says the file cannot be read beside folders read from it.
*2026-12-19 (BACKLOG 120, fix round 2):* that lead holds for a permission refusal of the file
too (it led "The GPU lock cannot be used: …"). The page's view of the GPU lock (`GET
/api/v1/settings/deployment`, `scripts/deployment_settings.py show`) checks the lock's place as
every GPU start and the chip do: a lock under a workspaces folder that overlaps the source files
or transfer folder, or that cannot be checked against one saved in a file that cannot be read,
is "not configured", with the lock's problem for an operator and the chip's lead for anyone else;
it said configured, with no problem. Apply takes the GPU lock under the old workspaces folder; when
a read of the file after Apply's own is refused, so that lock's place cannot be checked, it applies
nothing and says "Nothing was applied: The GPU lock … cannot be checked against the workspaces
folder, so it is not written: The saved settings file … cannot be read (…): the workspaces folder
is not known. Ask the administrator to …, then try again." (it applied without taking that lock).
*2026-12-20 (BACKLOG 122, N3):* Save, Apply and Replace open the file's lock before they read it;
a lock the system refuses to open is said as that step, "Nothing was saved: the settings file's
lock …/deployment.json.lock cannot be opened (the server has too many open files). Ask the
administrator to check the open-file limit, then try again." ("Saved, not applied yet: …",
"Nothing was replaced: …"), and a write or a rename the system refuses as "… cannot be written
(…)" or "… cannot be renamed (…)" with the class's step. They said "… cannot be written ([Errno
24] Too many open files: '….lock')", a write that was never tried. Nothing is changed, and the
next Save or Apply, the cause gone, goes ahead. Operator only, as before.

**For a read-only browser** every path reads "Set (path hidden)", the sources stay, and every box
and button is locked. One notice above the rows says what that means, "🔒 Folder paths are hidden
in this read-only view." (since 2026-11-24; D8's whole reason is the header chip's), and each row
says the phrase "🔒 Operator controls only" once: on a set row beside its locked "🔒 Change…", the
two always on one line (that of "Advanced: source ›" where the name's column holds both, otherwise
the line under the row's facts); on any other row beside its Check and Save. The phrase opens D8's reason, and each control of its row it dims
reads it as its description.
A value that is set and refused
reads "<Folder> set when the service started (or saved in Settings) is refused: an operator sees
why in Settings › Data locations", never the refusal's own words, which repeat the value as it
was typed (a relative or `~` path is not hidden by the path redaction).

**The same view from a shell and over HTTP**: `python scripts/deployment_settings.py show`
(`--json` for the fields) prints what that shell reads, by the same resolution, so a shell, the
service and a job can be compared; `GET /api/v1/settings/deployment` answers the service's view
(open and read-only; for a request D8 does not allow, every path is hidden). A command whose
settings are given explicitly (the variables above, set for that command) is never refused
because Settings was not set up; a command of the same account with none set reads the saved
values (§4.11).

### What the server lists

Each item is named by a name and a digest, never by a path: a request names a workspace, a run
and a file, or a label, and the server finds that name in its own list again.

- **Workspaces** (`GET /api/v1/workspaces`): each subdirectory of the root, by name. A name
  starting with `.` is skipped. A subdirectory that is a symlink out of the root is listed but
  not offered. Each workspace shows:
  - its **dataset fingerprint**, the full SHA-256 of its `split_manifest.json`. The manifest
    binds the graph files, both sample files and the dataset record, so two different dataset
    builds always differ. A display may shorten it to 12 hex digits; comparisons use all 64;
  - its dataset record's binding state and origin, kept apart (§4.4);
  - its **build time** from `workspace_build.json` (below), or "not recorded" with the reason;
  - its sources' declared releases, from the dataset record (none for a synthetic workspace);
  - its train and val sample counts;
  - whether it is **trainable**, and why not: no readable `split_manifest.json`, a dataset record
    that is not verified, or a file the manifest binds is missing or cannot be checked. The list
    hashes no graph file. A training run checks every file on the bytes it reads, and may still
    refuse.
- **A workspace's checkpoints**: the run checkpoints of one listed workspace, latest run first,
  from every directory under its `runs/` whatever the directory's name (since K8-7b, 2026-11-08;
  before, only the layout's architecture directories were read, so a model under another name
  was listed nowhere), or from one directory's. What a file is comes from its own record, never
  from its directory. Each file is read once, weights only, and shows:
  - the SHA-256 of the bytes read;
  - the Trainer's validation figure: the stage's selection metric the Trainer logged (a base's
    LP accuracy, a task model's pooled MRR), read from the file's logs whatever its record says,
    never a test result; none when the file was not read or its logs hold neither (a file
    without a model spec logs `val_mrr`, which is not read);
  - since the ops-wiring round's B0b (2026-11-12), `selection`: what the run's saves were ranked
    by, as the file records it (`callbacks.model_checkpoint`'s `{"monitor", "mode"}`, a base's
    `val_lp_accuracy` and a task model's `val_pooled_mrr`, both `max`), or null where it records
    none or none of its kind (a weights-only or older file); and `in_best_k`: whether a record of
    its own run names this file among the trainer's best-k saves, by its name and the SHA-256 it
    was written with (never from the file's name), or null where no file of its run records a
    best-k list. A selection state not of its kind hides nothing else of the file. The pages name
    a run's best save from these and the validation figure;
  - its model record's summary: `record` is `model`, or `refused` with the reason (a file
    without a model spec: "written before the model spec: not readable by this build; start a
    new run"), or null when the file's record was not read (its `problem` says why); since
    K8-7b there is no `history` record value, History group or `history` filter (`?task=` and
    `?learning_stage=` still keep the files whose record names them);
  - the dataset fingerprint the checkpoint records, and whether it is this workspace's now;
  - for a file that cannot be read, why (a link whose target is gone included). No file is
    dropped;
  - for a file that resolves outside the workspace (a run or a checkpoint that is a symlink out of
    it), that reason only: it is never opened, so it shows no digest, size or record.

  A directory under `runs/` that cannot be listed is one item with its reason, and every other
  run is still listed; only `runs/` itself failing fails the list. A directory whose name is not
  valid text is such an item, its name written with backslash escapes (`runs/bad\xff`; since
  the fix after K8-7b). So is a run directory or a checkpoint file whose own name is not valid
  text (since research comparison Stage 7, BACKLOG 66): one item with its reason ("… is not
  listed (its name is not valid text, …), so it is not read"), never opened, chosen or found by
  name; every other file is listed, and this list and the one below answer. Each item carries
  `key`, its identity apart from the names shown, made of its own names under `runs/`:
  `architecture/run/file` for a file whose names are text, two names for a run directory and one
  for a directory directly under `runs/`, and for a name that is not text a form no text name
  gives (its bytes in hexadecimal), so a name shown with backslash escapes never takes the place
  of a file whose name really reads so, and no two items share a key. `run_key` is its run's
  identity the same way (`architecture/run`), by which a list groups its items, so two runs
  shown alike are two groups. Rename such a file to use it.
  Each item names the workspace as the list does: for
  `current -> builds/2026-10-20`, it says `current`. Listing opens every checkpoint, which SPEC_4
  classes as checkpoint inspection (C3), and D8 offers that only where the operator controls
  are: it is served as `GET /api/v1/workspaces/{name}/checkpoints` (`?architecture=<directory>`
  for the runs of one directory under `runs/`, matched by its exact name; a name no directory
  has lists nothing) behind D8's check (§4.13), and a refused request opens nothing.
- **The existing checkpoint list** (`GET /api/v1/training/checkpoints`; since M5-2 the
  Training page's parent list is the per-workspace list above) reads each file the same way,
  inside the workspace: since K8-7b a file reached through a link out of it is listed with "resolves
  outside the workspace, so it is not read", as the server list has said since K8-1r (it used to
  be read and hashed). Each entry gains `sha256`, `validation`, `dataset_fingerprint` and
  `metadata_problem`, all from the one read. Before, it loaded each
  file without keeping its digest, and dropped a load error without a word. A file that is gone
  by the time it is read (a link whose target was removed) has no size or time to show and is
  left out of this list; it no longer fails the whole list. A directory under `runs/` that
  cannot be listed is kept, with its reason; its size and time are the directory's own, whatever
  its name. Since M5-1 D8 checks it like the controls (§4.13).
- **Cohort versions** (`GET /api/v1/cohorts`): each version in the registry, by label and the
  SHA-256 of its `cohort.json`, with its role. It also shows
  its counts (a KG edge set's and a generated split's with the units its manifest records,
  `count_units`, since research comparison Stage 7), the graph and dataset record it is bound
  to, and when it was imported. The list
  never shows a case identifier or the exclusion list: D7 keeps those in the registry, on the
  machine. An interrupted import is listed with its reason. Each version's report store is
  listed by run id, and each run says whether its report is kept and whether it is registered
  (`kept`, `registered`, each with its reason, the report's digest and the record's sequence),
  from the registration's own reading of the store and of the ledger beside the checkpoint the
  report records it measured. `registered` is `registered` when that ledger names the report;
  `not_registered` only when it names this run with other bytes (`replaced_after_registration`
  true: the report was replaced after it was registered, and the reason names the record and
  both digests); and otherwise `cannot_be_checked`: a registration filed beside
  another copy of the same weights (`record_evaluation --checkpoint` takes any file with the
  measured bytes) is not looked for, and the reason names the ledger that was. A report that
  names its checkpoint by a relative path, or that cannot be read, has no ledger to look in:
  `registered` is then `cannot_be_checked` too, saying why. A checkpoint moved since the run is
  looked for where the run read it. `registered` means a record names **this run** with these
  bytes (since K8-6r.2): another run's byte-identical report is not this run's registration. A
  run whose bytes only a record written before each run had its own record holds is not
  registered, and its reason says so ("its bytes equal a report merged into record N …"). Each
  run with a `report.json` also carries how its report's conditions compare in the store
  (`contest`), the same description Research › Test shows for that run, without the reasons'
  own words, which may name a server path. Since K8-6r.2 these values only describe, and the
  strings stayed for API clients: `uncontested`; `contested` (runs under these conditions
  differ, with the fields and every run that carries a differing report, byte-identical runs
  each named); `cannot_be_checked` (the comparison is incomplete, never to be read as agreeing).
  `contest` is `null` for a run directory with no `report.json` (an interrupted, cancelled or
  refused run) and for a run whose state was not read (its `problem` says why). A run whose
  report cannot be read, or whose conditions cannot be told, is `cannot_be_checked` with its own
  reason only, and marks no other run. A report that can be read but not compared makes its
  group's comparison incomplete unless the group's runs already differ (then `contested`). So
  is every run of a store that cannot be scanned, and a run whose report was replaced between
  the store's scan and the read of its state: a run's state and its `contest` always describe
  the same bytes. Each request scans every listed version's report store once.

### The build time: `workspace_build.json`

Since M5-1, every build through the workspace writer (`scripts/build_knowledge_graph.py
--generate-samples`, `scripts/setup_demo.py`, the probe) writes `workspace_build.json` beside
`split_manifest.json`, after it:

```json
{
  "built_at": "2026-10-20T08:15:00Z",
  "code_revision": {"state": "recorded", "revision": "84371dd...", "dirty": false, "modified_tracked": 0, "untracked": 0},
  "schema_version": 1,
  "split_manifest_sha256": "...",
  "what_this_is": "when this workspace was built and from which code revision; descriptive, not bound by split_manifest.json"
}
```

- `built_at` is UTC. `code_revision` is the record training stores as a checkpoint's producer: the
  commit and whether the checkout was dirty, with no path.
- **Descriptive, not bound by the manifest.** The manifest does not name it, so two
  byte-identical builds keep one dataset fingerprint, whatever their build times.
- **It names the manifest it describes.** A record beside another manifest reads "not recorded",
  never another build's time. That happens after a rebuild that stopped after writing its
  manifest, or a rebuild by a revision older than M5-1, which does not write this file.
- **A workspace built before M5-1 has none.** Its build time reads "not recorded", shown with its
  sources' declared releases; never a file modification time. It does not need rebuilding for
  that. The reason says "built by a revision before M5-1, or its build stopped before writing
  one": a first build stopped between the manifest and this file looks the same.
- **A graph-only build** (no `--generate-samples`) writes neither a manifest nor this file. Its
  build time reads "not recorded" because there is no `split_manifest.json` to describe.
- **How each source file was named** (KG K01 part 1, 2026-12-20; BACKLOG 123; on `wt/k`, not
  merged into `main`). A build from the four source files now adds a top-level `sources` section,
  beside the fields above, which keep their meaning:

  ```json
  "sources": {"rule": "build-sources/1",
              "roles": {"hpo": {"sha256": "620f…", "filename": "hp.obo", "named_by": "store",
                                "receipts": [{"name": "receipt-…json", "method": "download",
                                              "acquired_at": "…", "declared_version": "hp/releases/2026-09-01",
                                              "release": "2026-09-01", "release_basis": "declared",
                                              "release_request": "2026-09-01", "product": "hp.obo",
                                              "release_rule": "release-of/1"}]},
                        "genes_to_phenotype": {"sha256": "64a4…", "filename": "genes_to_phenotype.txt",
                                               "named_by": "path", "receipts": null}},
              "hpo_trio": {"release_rule": "release-of/1",
                           "ontology": {"release": "2026-09-01", "basis": "declared"},
                           "phenotype_hpoa": {"release": "2026-09-01", "basis": "declared"},
                           "genes_to_phenotype": {"release": null, "basis": "none"},
                           "verdict": "same"}}
  ```

  `named_by` is `store` (`--source`), `path`, `external_dir` or `found` (an ontology the build chose
  from the roots or the cache, or downloaded); `receipts` holds a stored file's receipts' facts
  (null: none consulted, a file named by path). `hpo_trio` is the HPO release of the ontology, of
  `phenotype.hpoa` (its `#hpo-version:`) and of the gene file as the build parsed them, and whether
  they agree (`same`, `differs` or `not_known`); a mixed trio is recorded, never refused. No path,
  locator or job id is in it: the workspaces list answers anyone. A section this version cannot
  read (another rule, a malformed entry) is said as such and the record still reads "recorded". The
  demo, the probe's synthetic build and a graph-only build write none. An older version ignores the
  section, and a package export carries the file byte for byte, so the importing server keeps the
  facts as recorded where the workspace was built.
- *2026-12-21 (KG K01 part 2, BACKLOG 123; on `wt/k`):* **Datasets › Workspaces' details read this section** where
  the store no longer keeps a Disease or Gene annotations file. Its Version cell then says the version its newest
  recorded receipt declared, "2026-09-02, recorded at build" ("○ Not declared, recorded at build" for a file that
  declares none), and "…, recorded where it was built" for a workspace a package brought (the receipts' names are
  the origin's and are never looked up in this store). A role the build named by path, or found itself, reads "○
  Built from files named by path: no receipt". A workspace built before K01, or a section this version does not
  read, keeps "○ Unknown". §4.14, "Datasets: Workspaces, Sources and Evaluation data".
- *2026-12-21 (KG K01 part 2, fix round 1, BACKLOG 123; on `wt/k`):* `hpo_trio` gives a part whose bytes declare
  no release (the gene file always) the release a release Get asked for, which its receipts record (basis
  `requested`), so the recorded verdict is the build form's (it read "not known" there, and `same` where the form
  said the gene annotations were made with another release). **Workspaces' details read this section for every file
  it describes, kept here or not,** and show the release it had at build (§4.14).

---

## 4.13 Operator controls, the bind and CORS (since M5-1, 2026-10-20)

M5 runs under SPEC_4's deployment mode **M1**: the owner or a designated technician operates the
service on the machine, or from elsewhere through SSH forwarding (`docs/working/PLAN_TEST_RESULTS.md` §4.9 question 3). Three things
changed together, and a deployment may need to act on each:

- the operator controls are refused unless D8 allows the request;
- the service binds `127.0.0.1` by default, not `0.0.0.0`;
- no other website's page can read the service's responses (CORS).

### What an operator sets

Nothing, for a start on this computer (since 2026-11-16): the desktop entry and
`launch_shepherd.sh` (`launch_shepherd.cmd` on Windows) start the launcher with `--local-entry`,
and with a loopback bind it gives the service the deployment mode `M1` as **the local start's
default**. An explicit `SHEPHERD_DEPLOYMENT_MODE` where the service starts (§4.12; in the systemd
unit, the commented `Environment=` line) still decides: exactly `M1` enables, and any other value
(`read-only`, say) is read-only and never upgraded by a local start. A service started otherwise
(the systemd unit, `uvicorn` or `python -m src.api.main` by hand) with no mode set is read-only.
For a read-only deployment every operator control is refused. Diagnosis, the lookups, the status
pages and the read-only lists keep working. The local default changes nothing in D8's checks
below: each request is still checked, and no route skips them.

### Which controls are checked

| Where | Controls |
|---|---|
| API | `POST /api/v1/pipeline/reload`, `POST /api/v1/pipeline/stop`, `POST /api/v1/training/start`, `POST /api/v1/training/finetune`, `POST /api/v1/training/branch`, `POST /api/v1/training/stop`, `GET /api/v1/training/checkpoints`, `GET /api/v1/workspaces/{name}/checkpoints`, `GET /api/v1/workspaces/{name}/family`. *(2026-12-02: `POST /api/v1/uploads/{kind}`, gated here on `claude/datasets-pipeline` from 2026-11-29, is retired with the browser upload and answers 404; §4.14, "Datasets: Workspaces, Sources and Evaluation data".)* |
| Dashboard | Diagnosis: Change model… (its list of checkpoints and its Load; since M5-2) and Stop inference (its question and its confirmation; since the ops-wiring round). ⚙ Settings: Restart Backend, Apply Settings and Stop service (its question and its confirmation; since 2026-11-16); Data locations' Check, Save, Create suggested folder, Apply and Replace the unreadable file (since 2026-11-16; §4.12). Research › Training: Start, Stop (its confirmation reads the run's last checkpoint), Continue… (it lists the parents), the parent list's Refresh, Check checkpoint, and Continue Training or Start branch. *On `claude/datasets-pipeline` since 2026-11-29,* Datasets: in Sources a tick, Get, Retry, Cancel download, Check, Add, Change source… and Save; in Workspaces New workspace…, a field's check, Build workspace and Cancel build; in Evaluation data Import version…, its fields and their checkpoint list, Preview, Import and Close (§4.14). *(2026-12-02: a file sent from this computer, in Sources, and a case file sent, in Evaluation data, are retired with the browser upload: no dashboard control sends a file.)* |

The three checkpoint lists (the family view among them), and Check checkpoint, open checkpoint files, which SPEC_4 classes as
checkpoint inspection (C3), so they are checked like the controls. So are the reads that open a
checkpoint for display: the Diagnosis card's "trained on" line (the served checkpoint) and the
Training page's run header (the run's checkpoint). A read-only browser is told "not shown ·
reading the checkpoint is an operator control" on the card, and "dataset not shown · operator
control" in the run header. Research › Test (§4.14)
uses the same check for its import (the intake list, Preview and Commit; *on `claude/datasets-pipeline`
since 2026-11-29 the import is Datasets › Evaluation data's, checked the same way, and Test's Import a
version… only opens that view*), Start test, Cancel,
Register this report, Add note and its model list, and Research › Models for its checkpoint
list, its Load and its Results segment (reading, showing, comparing and exporting the results,
since research comparison Stage 8b; §4.14). Everything else stays open:
diagnosis, the HPO and disease lookups, the pipeline status and the saved UI paths, the training
status and metrics, the workspace and cohort lists, the recorded results and the system pages,
and `GET /api/v1/settings/deployment` (§4.12), which hides every path from a request D8 does not
allow.

### When a request is allowed

Each control checks the request it is handling, at the moment it handles it, and allows it only
when all of these hold:

1. the deployment mode is `M1`: `SHEPHERD_DEPLOYMENT_MODE` set to exactly `M1` at start, or, with
   none set, the local start's default (above);
2. the request arrived on a loopback address of this machine: the server's own socket decides,
   never an address the client states;
3. it carries no header a proxy adds (`Forwarded`, `X-Forwarded-For`, `X-Forwarded-Host`,
   `X-Forwarded-Proto`, `X-Real-IP`, `X-Original-Forwarded-For`, `CF-Connecting-IP`,
   `True-Client-IP`): M1 has no reverse proxy;
4. it was addressed to `localhost`, `127.0.0.1` or `[::1]`, with any port (its `Host` header),
   which guards against DNS rebinding;
5. if it carries an `Origin`, that is the dashboard's own address (`http://` or `https://`, the
   same host and port). A browser sends the page's origin with every `POST` and with every
   cross-origin request a script makes;
6. if it carries `Sec-Fetch-Site`, that says `same-origin` (the dashboard's own page) or `none`
   (a request you started outside any web page: the address bar, a bookmark, a link opened from
   another program). A browser sends **no** `Origin` on a `GET` that
   another site's page makes with an image, a script or a link, and current browsers (Chrome and
   Edge 76, Firefox 90, Safari 16.4 and later) say here where it came from: `cross-site`, or
   `same-site` for another port of the same host. So a page on another website cannot trigger a
   control from a current browser, the two checkpoint lists included.

A request whose arrival cannot be read is refused. The checks are in the backend: a greyed-out
button is only a display, and a direct call, to the API or to a dashboard event through Gradio's
HTTP API (`/ui/gradio_api/...`, as `gradio_client` makes one), meets the same check. The
dashboard's controls call the services in process; they never call the API over HTTP. The
dashboard's Load (Change model… and Research › Models) runs the API's reload function in
process, in a worker thread as the API's reload does, so the server keeps answering while it
builds, and a diagnosis accepted on the served model meanwhile finishes on that model. A
reload still running after 180 s is no longer shown as failed: the page says "The page stopped
waiting after 180 s; the server may still finish the reload." with Read again, and "The reload
finished after the page stopped waiting." if its answer arrives later.

**A refusal** is `403` from the API, with an `error` that says in plain words which condition
failed and what to do, then "Nothing was done.", then one trailing "Ref:" with the codes and the
exact check; it never repeats a header's value. The dashboard shows the same text where the
control shows its result (the run list, which cannot hold a sentence, is emptied and the text
appears as a notice). For example:

```
Refused: This request did not arrive on this machine. Open the dashboard on the machine itself, or through an SSH forward to localhost. Nothing was done. Ref: ssh -L 8264:localhost:8264 <server>, then http://localhost:8264/ui
```

**Is it enabled for this browser?** `GET /api/v1/system/operator-access` answers for the request
that asks: `enabled`, the `condition` that decided it and its `reason`. It is read-only and open;
showing it is not the control.

**A reload that D8 refuses changes nothing.** Before, any caller's reload request, refused or
not, turned every later diagnosis from the demo answer (removed since K7) into "configured but
not served" (503).

**Not claimed.** Loopback is not authorisation: whoever reaches the machine's loopback, through
an SSH forward of their own too, passes. M1 therefore means one verified workspace deployment
operated by its owner or a designated technician. A reverse proxy on the same host that adds no
forwarding header is excluded by this guide, not detected: do not put one in front of an M1
service. An old browser that sends neither `Origin` nor `Sec-Fetch-Site` on such a `GET` is not
caught by condition 6: operate the dashboard from a current browser.

### Operating from another machine: SSH forwarding

Forward a local port to the service's **localhost**, not to its network address:

```bash
ssh -N -L 8264:localhost:8264 you@gb10
# then open http://localhost:8264/ui on your own machine
```

The forwarded connection arrives on the server's loopback addressed to `localhost:8264`, so the
controls work. `ssh -L 8264:<server LAN address>:8264` would arrive on the LAN address and be
refused, and with the new bind it finds nothing listening. Another local port works too
(`-L 9000:localhost:8264`, then `http://localhost:9000/ui`).

### The bind: `127.0.0.1` by default

The launcher (`launch_shepherd.sh`, `shep_launch.py`), the systemd unit and `python -m
src.api.main` bind `127.0.0.1` unless told otherwise, and the launcher prints what it binds:

```
[SHEPHERD] Listening on          : 127.0.0.1:8264 (loopback: this machine only)
```

**A bind to any other address is refused and nothing is started** (the launcher exits 2, before
it installs anything) unless `SHEPHERD_ACCEPT_UNAUTHENTICATED_NETWORK_BIND=1` is set, because the
service has no authentication. That flag is **risk acceptance, not a control**: it authenticates
nobody, and it never lifts D8, so on a network bind the operator controls stay refused for every
request that does not arrive on loopback, while diagnosis and the read-only pages are open to
whoever reaches the address. The launcher prints a `WARNING:` line that says so. The launcher
always starts uvicorn with `--no-proxy-headers`, last on its command line, so the client address
uvicorn reports is the connection's.

The launcher reads what uvicorn will listen on as uvicorn does: a socket it is handed (`--fd`,
as a systemd socket unit passes one) before a unix socket (`--uds`) before the last `--host`,
each from the command line or else from `UVICORN_FD` / `UVICORN_UDS`. An inherited socket's
address is not read, so it counts as a network bind and needs the flag. A unix socket reaches
this machine only and needs none; the operator controls are refused through it (D8 sees no
loopback address there). For either, the launcher prints the socket instead of a URL and opens
no browser.

The launcher and `python -m src.api.main` pass the host they bind to the application as
`SHEPHERD_BIND_HOST`, and application startup applies the same rule to it before serving (a
refused one ends startup, and uvicorn exits). They set it every time; it is not yours to set.

Not covered: a uvicorn started by hand (`uvicorn src.api.main:app --host 0.0.0.0`), which the
application cannot see and which passes no host to startup. Use the launcher.

**Migrating a deployment that relied on `0.0.0.0`.** Until M5-1 the launcher and the unit bound
every interface. After this update:

- whoever opened `http://<server LAN address>:8264/ui` gets no connection. Give them an SSH
  forward (above): that is the M1 way;
- if the LAN must keep reaching diagnosis, set `--host 0.0.0.0` (in the unit's `ExecStart`, or
  after `--` on the launcher's command line) **and** `SHEPHERD_ACCEPT_UNAUTHENTICATED_NETWORK_BIND=1`
  in the same environment. Without the flag the launcher refuses to start (exit status 2), and under
  systemd the unit stops without restarting (`RestartPreventExitStatus=2`;
  `journalctl --user -u shepherd` shows the reason). The
  operator controls then work only on the machine itself or through an SSH forward;
- a script that reloads the pipeline over HTTP needs the service in mode M1 and must call
  `http://127.0.0.1:<port>`; a script that starts its own service for that sets
  `SHEPHERD_DEPLOYMENT_MODE=M1` in its environment.

### CORS: no cross-origin browser access

**By default no cross-origin browser access is granted; administrative operations are still
checked by D8 in the backend.** No response carries `Access-Control-Allow-Origin` for another
origin, on `/api` or on the dashboard, whatever address the browser used, and every cross-origin
preflight is answered 400. Same-origin use (the dashboard itself, `curl`, scripts,
`gradio_client`) is unaffected.

CORS only decides what a page may read. A cross-origin request that needs no preflight still
reaches the server: that is why the operator controls are checked by D8, not by CORS. For the
same reason Gradio's upload route is refused in front of the dashboard, before the request body
is read (§4.10, the route guard): the dashboard has no upload control (import sources come from
the Import folder, §4.12), and another site's page could otherwise write up to 1000 files a request
into Gradio's temporary directory. *(2026-11-29, on `claude/datasets-pipeline`: the dashboard's
"This computer" sends a file to `POST /api/v1/uploads/{kind}` instead, an operator route D8
checks before the body is read, which refuses a request D8 does not allow with 403 and closes its
connection; Gradio's route stays refused. 2026-12-02: that receiver is retired with the browser
upload; the dashboard sends the server no file, and Gradio's route stays refused.)* Gradio's limit
of 1 MB per file stays as a second line of
defence; it bounds each file, not their number.

## 4.14 Finding your way in the dashboard (since M5-2, 2026-10-20)

The dashboard at `/ui` is laid out in two levels, with two status chips in its header and one
help control for every field. Nothing an operator sets changed; what moved is where things are.

### Navigation

| Where | What is there |
|---|---|
| **Diagnosis (clinical)** | Patient phenotypes, the results and the selected candidate's details, with the model in use on a card (below). It is the first screen |
| **Research (pre-clinical)** › Prepare › **Datasets** | The server's workspaces, and the chosen one's registered data versions with what each admits (below); nothing on it changes the server. *On `claude/datasets-pipeline` since 2026-11-29:* three views, Workspaces (and New workspace…, which builds one), Sources (the four source files: Get, Add a file, Change source…) and Evaluation data (the registry's versions, and Import version…); its acts are operator controls (below, "Datasets: Workspaces, Sources and Evaluation data") |
| **Research (pre-clinical)** › Prepare › **Training** | The run bar, the parameters for the next run, Continue… and the run view with its charts (below). It is the research page shown first |
| **Research (pre-clinical)** › Prepare › **Fine-tune** | A base's task models (since K6): one listed base, one to three tasks (Disease, Gene, Patients-like-me), each trained as its own run in order, with Epochs, Seed and Graph backbone (Trained, or Frozen for the frozen-backbone control) for every child, the rest of what every chosen task reads under More settings and the task's own settings for one task (below), and a job card with the start's graph backbone, each task's status, Stop and products |
| **Research (pre-clinical)** › Evaluate › **Test** | Import a cohort version from the server's intake directory, run a test, keep and register its report (below). *On `claude/datasets-pipeline` since 2026-11-29 the import is Datasets › Evaluation data's; Test's Import a version… opens it* |
| **Research (pre-clinical)** › Evaluate › **Models** | The server's checkpoints of a workspace, their recorded test results, newest first or by family, and Load (below); the results of a model's family or the workspace, compared and exported (Results, since research comparison Stage 8b) |
| **⚙ Settings**, at the right of the header | Runtime Settings: the memory allocator running against the one saved, the allocator and torch.compile, then Apply Settings and Restart Backend (below). For a read-only browser the two fields cannot be changed and the buttons (with Stop service) are dimmed with the lock, with the phrase "Operator controls only" once, beside them in their row; it names the two fields too and opens D8's reason (since 2026-11-24). Display: this browser's own choice of how Training's Parameters start where Training stacks its panels, open to every viewer (since 2026-11-25) |

- The selected area (Diagnosis or Research) is filled and bold, and so is Settings when it is
  selected; the selected research page is underlined and bold, and a research page under the
  pointer is only shaded, never underlined, so one page at a time reads as selected. A field's
  name is plain text over the field, never a tinted chip.
- At the right of the research pages' row, "Stage: Prepare" (Datasets, Training, Fine-tune) or
  "Stage: Evaluate" (Test, Models) says which stage of the research work the page shown belongs
  to (since 2026-11-21; it replaces the Prepare and Evaluate labels that stood above the tabs).
  It is plain text, not a button; it follows the page shown however it was opened, never a job
  running in the background (the GPU chip says that), and allows or refuses nothing. Diagnosis
  and Settings show none.
- No tab is ever hidden in a menu. In a narrow window, or at a large zoom, the chips and
  Settings move onto a line of their own under Diagnosis and Research (however many lines
  those two take), the chips from the brand's left edge and Settings at the line's right end
  (since 2026-11-24), so no chip covers a tab; the stage goes onto a line of its own under the
  research pages, still at the right, and the research pages wrap when they alone do not fit.
- The browser tab's title says where you are, for example `Training · Research —
  SHEPHERD-Advanced`. Reloading the page comes back on the page shown, with its stage: this
  browser tab keeps which page it showed (the address does not keep the location).
- The arrangement is chosen by width (since 2026-11-24). A window wider than tall shows a page
  side by side when it is at least 1280 CSS pixels wide and the page's panels fit beside one
  another at their own minimum widths (every page fits at 1280 px): the page itself does not
  scroll, and a region too long for its space scrolls inside its own panel. Any other window, one
  no wider than tall or a landscape window too narrow for side by side (1100 × 1050, or 1233 × 640,
  a 1850 × 960 window at 150 % zoom), stacks the regions and the page scrolls. Height never
  changes the arrangement, and no fixed window size decides it. No minimum size draws the page
  larger than the window (since 2026-12-08): side by side, a window shorter than 720 CSS pixels is
  drawn at its own height, the page still does not scroll and each region has less room; stacked,
  the regions flow in one column down to 320 CSS pixels wide (a 1280-pixel window at 400 % zoom),
  the header and the footer reflow with them, and the page scrolls down. Until each page's own
  layout is reworked for narrow windows, a page whose content still needs more width than the
  window (Training's run bar, for one, at 640 CSS pixels and narrower) is drawn wider than the
  window, and the page scrolls sideways to it. The
  theme's smallest text is 14 px.
- The dashboard is always drawn in its light colours, whatever dark mode the system or the
  browser asks for (its colours have no dark version, and Gradio's dark mode left its text
  unreadable on the page); the address gains `?__theme=light`. Gradio's own footer (its API
  page, "Built with Gradio" and its own "Settings") is not shown.
- A research page is read again each time it is shown: when you select it, and when you return
  to Research while it is the page shown. The other research pages are not read then.

### The two chips in the header

Both are read again for your own browser when the page loads, every 5 seconds, and after each
operator control you use. They are displays: every control still checks its own request in the
backend (§4.13).

**Operator controls** says what D8 answers for this browser's requests:

| Chip | Meaning |
|---|---|
| `Operator controls: on (this machine)` | D8 allows this browser's requests |
| `Read-only: deployment mode not set to M1` | The service was not started from its desktop entry or `launch_shepherd.sh` on this computer, and `SHEPHERD_DEPLOYMENT_MODE` is not `M1`; or it was set at start to another value, which a local start never overrides (§4.13) |
| `Read-only: request not local` | The request did not arrive on this machine's loopback: use an SSH forward to `localhost` |
| `Read-only: forwarded by a proxy` | The request carries a header a proxy adds |
| `Read-only: not addressed to localhost` | The browser used another host name than `localhost`, `127.0.0.1` or `[::1]` |
| `Read-only: sent from another origin` / `sent from another site` | The request came from another page |
| `Read-only: request not readable` | The server could not read how the request arrived |

Its ⓘ lists every operator control, how to reach them (the SSH forward of §4.13) and, when
read-only, the full reason D8 gives. It never repeats a header's value.

**A lock means refused.** The lock leads only a read-only chip. A control behind D8 shows no
lock while D8 allows this browser's requests; while D8 refuses them it is dimmed, shows the lock
before its words, and has the short phrase "Operator controls only" beside it (since
2026-11-24). D8's whole reason is said once, by the chip. The phrase is a link-styled button:
it opens, in a bubble beside it, the chip's answer for this request (the state, D8's reason
and its Ref line), and a screen reader reads it as the control's description. A control dimmed
for another cause has that cause's phrase the same way: a missing setting's "Needs a workspaces
folder", "Needs a results registry" or "Needs an import folder" (for one set and not usable,
"Workspaces folder not usable" and the like) brings the notice that says it into view and puts
the focus on its link; "GPU in use" and "GPU lock not usable" open the GPU chip's reason. A
cause of the page's own is one line in the page's words, led by what it needs ("Choose a
dataset to start."). None of them says "disabled".

**GPU jobs** says which managed job holds the one GPU slot (§4.11):

| Chip | Meaning |
|---|---|
| `GPU jobs: none` | No managed training or evaluation job is running, and no model is served on CUDA. It never says "free": the lock is cooperative (a GPU process that does not take it is not stopped by it), and inference on the CPU takes no lock |
| `GPU job: training (job runner)`, `GPU job: test run (job runner)` | A job this service started; `· stopping` while it stops |
| `GPU: inference (this service)` | This service serves a model on CUDA, which holds the GPU lock until an operator stops inference (§4.11). The ⓘ says where: Stop inference on Diagnosis, or `POST /api/v1/pipeline/stop`. Research's Start controls show the phrase "GPU in use" beside them, which opens this ⓘ |
| `GPU: inference (pid 41822, since 09:58 UTC)` | Another service's CUDA inference holds the lock (another server on the same workspaces root) |
| `GPU job: train_model.py (pid 41822, since 09:58 UTC)` | A process this service did not start holds the GPU lock (a formal CLI, or another server's job runner on the same lock); the chip says what its holder record says: the command, the pid and the start |
| `GPU job: lock held, holder not described` | The lock is held, but no running process is described as its holder |
| `GPU jobs: not set up` (grey ○) | No workspaces folder is set, so the GPU lock is not configured and every training and test run is refused until one is chosen in ⚙ Settings › Data locations (§4.11, §4.12); the ⓘ gives that step. *Until 2026-11-22 it read "refused, no workspaces folder", and until 2026-11-16 "refused, lock not configured", naming `SHEPHERD_WORKSPACES_ROOT`* |
| `GPU jobs: not read yet` (grey, no mark) | The page has not read the state yet (just after it loads; the operator chip then says "Operator controls: not read yet") |
| `GPU jobs: could not be read` (grey ○) | The read failed, so the state cannot be verified |
| `GPU jobs: lock not usable` (red ✕) | The lock setting is set and cannot be used, so every managed GPU job is refused. The ⓘ says why, naming the path only to a browser D8 allows. *2026-12-18 (BACKLOG 117):* a lock the system will not let the service check (too many open files, a permission) is said by the cause's class and the next step, "… cannot be checked because the server has too many open files. Ask the administrator to check the open-file limit, then try again.", the system's own text only in the service log (it said "([Errno 24] Too many open files: '…')") |

Since 2026-11-24 each of these four states has its own words and look; before, "not read" stood
for more than one of them.

### Help: the ⓘ buttons

The explanations that were printed under each field of Diagnosis, the Training Console and
Runtime Settings are now behind a ⓘ after the field's name. Point at it (the bubble opens after a
short pause, so a pointer passing over opens nothing), reach it with Tab, or click it: the help
appears in a bubble you can move the pointer into. A click (or Enter or Space) pins it open as a
dialog, whose head shows the framed Esc key beside its ×, the two one close button (since
2026-11-25, in place of an "Esc to close" row under the text); Esc, that button or a click
elsewhere closes it. A click on the field's name still puts the cursor in
the field. The bubble opens beside the field it explains, above it or below it, sliding along a
side where that helps, and never covers that field (a reason's phrase: the controls it
explains). Of the places that fit, it takes one that covers no other control; where none holds
the whole bubble, it opens shorter in the tallest place that covers none and still shows its
lead and two lines, its text scrolling inside it under the scroll cue; only where no such place
exists does it take the place over the fewest controls (since 2026-11-24). That least height is kept, never
compressed further, so that the text stays readable (the owner's decision of 2026-11-25): one bubble is open
at a time, and the scroll cue says there is more to read. It is never taller
than the window: a long text scrolls inside it. What must
stay visible is still printed: a refusal's reason, a job's state, the synthetic marker, an
unverified source, and the Training Console's AMP refusal for HGT ("Disabled: HGT requires full
float32 …"). A screen reader reads a field's printed line under it, then its help (since the
ops-wiring round's B5).

### Diagnosis (clinical)

The first screen, in three panels: the patient's phenotypes, the ranked candidates, and the
selected candidate's details (Evidence · Explanation · Matching phenotypes · Paths). Selecting a
row (a click, or Enter on a focused row) shows that candidate in the details panel. Side by side
(the layout rule under Navigation above) each panel scrolls inside itself; stacked (a window no
wider than tall, or too narrow for side by side) the three panels stack and the page scrolls.

**Patient ID** left blank is sent as no id: the server gives the result its own (`patient_…`), so
results from different browsers never share one (before M5-2 a blank field was sent as
`webui_patient`).

**Each task asks only its inputs**: HPO terms and Patient ID for every model; "Candidate genes"
for a gene task model; "Reference cohort" for a patients-like-me model; "Explanations" only for a
disease task model, the one whose rows are explained (a gene or patients-like-me model's rows
carry their own values, so the option is neither shown nor sent for them).

**The "Model in use" card** is the last item of the input panel, with Run Diagnosis right below
it: both follow Options, and stay pinned at the panel's bottom when the inputs need to scroll (at
1536 × 760, for example). The inputs above them keep the HPO terms field whole (its label,
its format line and its box, 166 px) where the panel has the room; in a short window where the whole card would leave
them less (since OPS-FIX-N1: measured, the card's own height against the panel, not a window
size; at 1280 × 600 and 1366 × 620 with a model loaded), the card folds: its model fingerprint,
its trained-on line and its recorded results go into "Details ›" (the identity drawer, which
holds them whole), and it keeps the serving state with its chip, the task's model name with its
run on one line, "Details ›", "Change model…" and "■ Stop inference". Where even the folded card
leaves the inputs less (no model loaded, a read-only viewer's reason line, or the Stop inference
question open, in a short window with warning lines), the inputs take what is left and scroll;
Run Diagnosis stays in view. It shows:

- the title row "Model in use ⓘ · current ↻": what is served is read for this browser
  when the page opens, every 5 seconds while Diagnosis is shown, after each diagnosis, after a
  model change and with ↻; a read that takes more than 5 seconds is "timed out (5 s)". While the
  card is current it says "current", the read's time in its tooltip, so its words do not change
  every 5 seconds (since T06; "checked HH:MM:SS" before); not current, its body says when it was
  last read;
- the model, "2026-10-17 09:15 · GATv2, 6 epochs completed" (its run in the one run words, a
  named run's name first, "smoke-ft · GATv2 2026-10-17 09:15, 6 epochs completed"; how far the
  file trained, from its progress record, in the words every page uses; an older file without one
  says the epoch it records, "recorded epoch 5"), under its task, "Disease task model" (a task
  model whose graph backbone kept its base's weights is "Disease task model · frozen graph
  backbone", from the weight transfer the status carries, read once when the model was loaded),
  and "model fingerprint <12 hex> ● verified" (the SHA-256 of the checkpoint file served);
- "trained on <workspace> · dataset fingerprint <12 hex>": the dataset the checkpoint records it
  was trained on (`training_input_digests.split_manifest`), named by the listed workspaces with
  that full fingerprint, or "matches no listed workspace"; never the served workspace's own
  manifest. Reading it opens the checkpoint file, an operator control (§4.13): a read-only
  browser sees "not shown · reading the checkpoint is an operator control". When another browser
  has changed the model, this card says "not read yet · read it" until the page is opened again
  or "read it" is clicked (the 5-second read never opens a checkpoint);
- a chip, only when true, beside the serving state: `synthetic data` (amber), left out while the
  results show the synthetic banner of a result from this same served identity (said once, since
  T06). The `no
  trained model` and `unverified` chips went with the path-reasoning state (K7), and `no SP
  table` and `GNN not loaded` with the mixture (K8-4);
- "Recorded results: <state>" (§4.9), whose › opens Details at Evidence; "Details ›"; "Change
  model…". The recorded tests, and the workspace names, are read again each time Diagnosis is
  shown, after each diagnosis, after a model change and with ↻ (the 5-second read reads only what
  is served): a test recorded in Research › Test shows when you come back to Diagnosis;
- **the serving state** (since the ops-wiring round), the server's in its own words: "● Serving"
  (with "Loading" beside it while a load runs), "Loading", "▲ Stopping · N in flight" (the
  diagnoses already accepted, still running), "○ Stopped", "✕ Load refused" or "○ Not loaded"
  (nothing loaded since the service started), with when a stop or a refusal happened beside it
  ("○ Stopped at 10:15:00 UTC"). When no diagnosis is admitted, the server's lead is under it
  ("By an operator", or why a load was refused, naming the GPU lock's holder) and its whole
  reason one click away under "Details ›" (how to load a model, the
  start-up settings); at first use, with no workspaces folder set, both are under the state's one
  line's "Details ›" (the table below). A load is said by this state alone, whichever page or client started it;
- **■ Stop inference**, while a model serves (an operator control, §4.13; locked for a read-only
  browser). It asks first: "Stop inference of model <12 hex>? Diagnoses already accepted finish;
  new ones are refused until a model is loaded. Nothing reloads one by itself." with
  **■ Stop inference now** and **Keep serving**, in a band across the card that takes the place of
  its actions ("Details ›", "Change model…" and "■ Stop inference" are drawn again once the
  question closes; since OPS-RECHECK-N1S, so a short window keeps its inputs, one scroll region,
  while the question is open). The stop is bound to the model the question
  named: another model loaded meanwhile keeps serving, and the answer says so. After a stop it
  says what the stop did ("Inference stopped: 2 accepted request(s) finished first, then model …
  and its graph were released and the GPU lock given back. …") and the resources reading taken
  then (`/api/v1/system/resources`), which is a reading and not a promise that memory was
  returned (the GB10's memory is shared). The card's reads own what it shows: the question
  closes once the card no longer shows the model it named (stopped elsewhere, or another model
  loaded), and what a stop said lasts while the card shows what that stop left: "Inference
  stopped: …" goes once a model serves again (this browser's Load, another browser's, or a
  restart that loads one), so the page never keeps saying "stopped" over a model that serves.
  After a stop the card reads "○ Stopped", who stopped it and when, and "Back to research ›",
  which opens Research › Training.

| The card shows | Meaning |
|---|---|
| "Model changed at HH:MM — was <old>, now <new>" with × | A read found another model, or another part of what is served, than this browser's previous read (another browser's Change model, for example), and something is served now. × dismisses it. A stop raises none: the state says it, once, and a notice raised earlier goes |
| grey: "cannot check · <reason> · Retry", "last known HH:MM:SS · not current" | What is served could not be read: "status not read" (the full reason is in the badge's line and in Details) or "timed out (5 s)". The lines shown are the last known state, without ✓, with grey dashed chips |
| grey: "read HH:MM:SS · older than this result" | The last good read is older than the result shown |
| "○ Not loaded", "Nothing has been loaded since the service started", "Details ›" and "Load a model…" | No model is served and none has been since the start (none configured; since K7 a graph is never served on its own). Nothing served is said here once, with this one action: Run Diagnosis is greyed out and cannot be clicked, "Load a model first." under it (pointing at it, or reaching it with Tab, shows why). An API client asking now gets 503 with the whole reason (§4.7). With no workspaces folder set (first use) the state, its cause and the next step are one line, "○ Not loaded: no workspaces folder is set. Choose one in Settings › Data locations", closed by "Details ›", which holds "Nothing has been loaded since the service started", the whole reason and the folder's rows (since 2026-11-25; before, a grey "Not loaded" tag stood over the folder's own notice) |
| "○ Stopped at HH:MM:SS UTC", "By an operator", "Back to research ›" | Inference was stopped (by an operator, for Restart Backend, or as the service shut down); "Details ›" has the server's whole reason. Run Diagnosis says "Load a model first." |
| "✕ Load refused at HH:MM:SS UTC" and why | A load (or the start-up's) was refused while nothing was served, for example "CUDA inference is refused: the GPU is in use by <holder>…" |
| "▲ Stopping · N in flight" | An operator stopped inference: the N diagnoses already accepted finish, and new ones are refused ("Load a model first." under Run Diagnosis; 503 for an API client). Then the card reads "Stopped" |
| "🔒 Change model…" greyed, "Operator controls only" beside it | A read-only browser (§4.13); the phrase opens D8's reason. It never sees the list of checkpoints |

**The badge** above the results (§4.7) compares the result's whole served identity with the card's
last read, and the card is read again after each diagnosis; a read that failed, or one older than
the result, never shows "Produced by the model in use". With nothing served now (after a stop,
say) it names the result by its own model, "Produced by model <12 hex> · not compared". The
result, its table, CSV and report keep their own identity whatever the badge says: a model
change or a stop never relabels them. "Not a certified medical device; decision support for a
qualified clinician." is at the foot of the results, the one place the page says it (an
explanation carries no note of its own since T06, and the identity drawer leaves it there).

**The results and the details** (since T06): the disease table is Rank, Disease, Score,
Phenotypes and Evidence; Phenotypes is "k / N", k of the N phenotypes used that the graph
annotates directly to the disease. The header says how many candidates and when they were
produced. The details panel's header is the candidate's rank, name and id, its score being its
row's. Evidence answers with its label, then its facts (shortest path, direct paths with a link
to Paths, supporting genes) with the server's narrative under "Written summary ›". Matching
phenotypes splits the phenotypes used into "Annotated to this disease (k)" and "Not annotated",
and Paths shows the three shortest paths as named steps, the rest under "More paths (n) ›": a
term's name first, its id muted, when the served graph is the result's own.

**The identity drawer** opens over the details panel, with two views. "Model in use" is the
served model's facts, every section open (since T06: Warnings first when there are any, then
Identity, with the full digests and Copy; Data; Evidence; the Uses section is the results
footer's line here) and a link to the full records in Research › Models (the
structural-fingerprint line is gone since K8-4: the checkpoint's record binds its graph by
digest, checked at load); its Task row says what the model is ("Disease · frozen graph backbone"
for a frozen-backbone child). "This result" shows only what the result carries: the answer first,
then the result's own identity as one list, a part a row, each value once (a part that differs
from what is in use now says "In use now: …" under its own value), and its full digests with
Copy. "Details ›" and "Recorded
results ›" open the first ("Recorded results ›" scrolls it to Evidence), the badge the second; while
a model change is open (its confirmation, or a reload running) they leave the Change model drawer
in place.

**Change model…** (or "Load a model…" while nothing is served; an operator control) opens the
drawer "Load for inference" over the results and the details: the workspace select (the
server's list; the serving workspace is chosen first) with the chosen workspace said once under
it (when it was built, its dataset fingerprint with Copy, its origin and its record's state, the
line Research › Models shows), a search (names, or a model fingerprint by its first hex digits)
and the task filter, then the list Research › Models draws: each run one row ("smoke-ft · GATv2
2026-10-17 09:15", its task, its operation such as "Fine-tune, frozen", epochs completed, saved
files) that folds and unfolds its checkpoints, each by what it is ("Latest save", "Best pooled
MRR") with its model fingerprint; the latest four runs and the run of the model in use, open with
that checkpoint marked "In use" ("Show older runs" for the rest; until it is clicked, the search
and the task filter look in those runs only and say so: "No run matches “…” in the latest runs").
Beside the list, the selected
checkpoint's facts, a checkpoint trained on the workspace's current dataset said so by that
relation; the list and the facts each scroll on their own (in a narrow window the facts come under
the list, a chosen row brings them into view, "↑ Back to the list" returns to it). Then "Compare
in Research › Models ›", and "Load this model" / Cancel. Load asks once ("Reload the pipeline
with <12 hex> for every session?", from → to, with the changed rows marked) and reloads the
pipeline with the workspace and checkpoint the server lists. **The reload serves only the model
the question named**: it compares its own read of the checkpoint with that fingerprint before
anything is published, so a file rewritten in the meantime (a running training job rewrites its
`last.pt` every epoch, and the reload reads the graph first) changes nothing, and the outcome is
"Not reloaded; the model in use is unchanged." with the reason (a server path in it reads as its
place under the workspaces root, as the list's own problems do). The API takes the same check as
an optional field of the reload request, `expected_checkpoint_sha256` (64 lowercase hex digits,
else 422): other bytes are refused and the running pipeline goes on serving; without it nothing
is checked, as before. It replaces what every browser is served once the new model is checked
and published; until then nothing changes (the model in use keeps answering every browser), and
results already produced keep their own identity. While the confirmation is
open the list's own footer is hidden, so the from → to rows and that sentence stay in view;
"Keep <old>" drops the confirmation. While the confirmation is open, Run Diagnosis is dimmed:
"Finish or cancel the model change first." Once "Reload with <new>" is clicked, the
confirmation shows only this page's wait ("Reload sent; waiting for the server's answer… 00:00:42") and
Close (closing does not stop it; after 180 s, Read again and Close), so a second reload cannot
be asked for. The card says the load by the server's own state, "Loading", as it says a load
any other page or client started, and Run Diagnosis says "The model load started here has not
answered yet." Cancel or × closes the drawer without reloading. While the reload runs, Close or
× closes the drawer at once and the reload goes on (it cannot be stopped): the card goes on
reading the server's state, and when the reload answers, the card shows the model then in use
and its outcome is not shown again; "Change model…" meanwhile opens the drawer again on the
reload's status. In Research › Models, Close closes the
confirmation the same way. A Load from Research › Models refreshes this card too. Only one
drawer is open at a time.

**The reload request** (`POST /api/v1/pipeline/reload`, the API under the dashboard's Load)
declares five fields: `data_dir`, `checkpoint_path`, `task`, `device` and
`expected_checkpoint_sha256`. It names a task or a `checkpoint_path`, or both: a task alone
serves the latest run holding a model finetuned for it, a path serves that file (with a task,
only if the model is that task's), and a request with neither is refused, naming the missing
task or path, before any checkpoint is read (since K8-4). **Any other field is refused with
422** (`extra_forbidden`, naming the field) before anything is read or selected, so a field the
service does not declare is never dropped and the rest served. *Old scripts* (since K8-4):
`conv_type` is gone, because the architecture is read from the checkpoint's model spec. Drop
it, whatever its value, from a request that names a path, a task or both. A task with
`conv_type` `"hgt"` asked for an architecture no field names now, and this build serves no HGT
model; if a later build serves one, name a spec-confirmed HGT checkpoint by `checkpoint_path` (and
`expected_checkpoint_sha256`). And spell
`expected_checkpoint_sha256` exactly: a misspelt `expected_checkpoint_sha` used to be dropped,
leaving the reload unbound, and is now refused. **Automatic selection reads only files inside
the workspace**, judged on the file each of its reads actually opens (the server asks the open
file where it lies, not its name), so a selected file replaced by one outside the workspace
before it is read is refused, nothing is read from it or published and the model in use stays;
where the server cannot tell where an opened file lies, automatic selection refuses it; an
explicit `checkpoint_path` is read wherever it is (since K8-4r). Since K8-7b (2026-11-08) it
reads the runs of every directory under `runs/`, whatever the directory's name, so a model filed
under another name is found and served; a directory under `runs/` it cannot list is named first
in its reason and among what it did not read, never passed over in silence. The response's
`architecture` is the loaded model spec's encoder kind, for a task or a path alike; a run
directory's name only locates the file, and the reason names the run as `<directory>/<run>`, the
directory under `runs/` that holds it (since K8-4r; any directory's name since K8-7b).

### Research › Prepare › Datasets

The workspaces the server lists under its workspaces folder (§4.12), which the page only reads:
the same list Training, Fine-tune, Test and Models choose from. The first panel is titled with the
count ("Workspaces (2)"). Each row is one line: the name; when it was built ("Built (UTC)", from
`workspace_build.json`), or "not recorded"; the **dataset fingerprint**, the first 12 hex digits of
the SHA-256 of its `split_manifest.json` (Copy gives all 64, and more digits are shown when two
workspaces share the first 12; its ⓘ says what it is); the sources, each declared release, or "none
(synthetic)" for a synthetic build; the train and validation sample counts ("200 / 50"). The
**In use** column's markers (its ⓘ says what each means):

- **serving reads this workspace**: the pipeline is serving from it;
- **same dataset as served**: another workspace with the same full fingerprint;
- **● in your Training run bar**: this browser tab's choice for Training;
- **not trainable: <why>**: listed, but training would refuse it, with the reason: `no split
  manifest` when the workspace has no `split_manifest.json`, `no readable split manifest` when
  it has one that cannot be read, or the list's own reason (for example a workspace that is a
  link to a directory outside the root: "… resolves outside the workspaces root").

A long name or source list wraps in its cell, so the "In use" column stays in view. Selecting a
row shows its details under "Selected workspace": its origin (`synthetic` in amber) and whether
its dataset record is verified, as Training's run bar shows them; the fingerprint (12 hex digits
with Copy), the disease split and the seeds, one fact a row; the manifest's files with their
digests under **Manifest contents (7 files) ›**; its data versions (below); and how it compares
with the other listed workspaces: "Same dataset as …" (the same full fingerprint) or "Same graph
build as … (graph, tensors and record identical), another cut: the allocation seed differs …". No absolute server path is shown, to any browser:
a path under the root is shown relative to it, any other one reads "a path outside the
workspaces root", and a refused workspaces folder is said without its path. The page
reads the manifests and the registry when it is opened, not on each selection.

**Data versions** (since the ops-wiring round's B5): the versions in the server's registry
(the Results registry, §4.12) that were mapped against the chosen workspace's graph, as the Test page
lists them and by the same comparison, in a table: the version's label, its kind (Supplied
cohort version, KG edge set, Generated split), its role, and the measurements its data admits
(for example "Disease" for a supplied cohort that lists no genes, "KG link prediction" for a KG
edge set). A measurement of the version's kind that its data does not admit is named under
**Not admitted: … ›**, its reason one click away ("this cohort version lists no causal genes,
…"). What a model can be measured by is the Test page's choice; this says the data's side. Under
the table, the versions mapped against other graphs and those that cannot be read are counted.
With no registry the page says why; a workspace whose manifest cannot be read says it was not
checked; with none mapped yet it says where a version is imported: Test's **Import a new
version…** or `scripts/import_cohort.py` on the server (this page imports nothing). *(2026-11-29,
on `claude/datasets-pipeline`: this table moved to Evaluation data, which imports a version of any
kind; next section.)*

**Use for training ›** opens Research › Training with that workspace chosen in its run bar, for
this browser tab only (the line beside it says so). Nothing changes on the server; Start is still
the control D8 checks. A
workspace that is not trainable cannot be used, and the line beside the button says why ("Not
available: scratch_ws is not trainable — no split manifest."). Choosing another dataset in the run
bar moves the "in your Training run bar" marker to it.

Nothing on this page is an operator control: it reads the workspaces' and the registry's small
JSON files, never a checkpoint, so a read-only browser sees the same page. With no workspaces folder set,
the page says so. Datasets are still built on the server with the CLI
(`scripts/build_knowledge_graph.py --generate-samples`; the demo with `scripts/setup_demo.py`). *(2026-11-29, on
`claude/datasets-pipeline`: each build is a new `--workspace`, and its source files come from the source files folder,
§4.5, "Source files and a build from them".)* *(Since `3175bff`, on that branch: builds start from
the page too, and the page imports evaluation data: next section.)*

### Datasets: Workspaces, Sources and Evaluation data (the Datasets round, 2026-11-29)

**Where this stands.** Checked on `claude/datasets-pipeline` at `3175bff`, which is stacked on
`claude/ops-wiring-and-ui-ux`; neither is merged into `main`. Nothing of it is reviewed
externally, accepted by the owner, run on the GB10 or deployed, and every browser check ran in
Chromium only (Firefox is not installed where it was built). On that branch the Datasets page is
no longer read-only: it gets the four source files, builds a workspace and imports evaluation
data, each an operator control D8 checks (§4.13), through the same code as the command line
(§4.5, §4.9), which stays for automation. The section above still describes its Workspaces view,
but for three things: the data versions are listed in Evaluation data (a workspace's details say
how many are mapped against its graph); the command-line build words under the list are gone (an
empty folder says "No workspace in this folder yet. Next, build one from the four source files
with New workspace."); and "Nothing on this page is an operator control" no longer holds.

**One page, three views.** A switch over both panels: **Workspaces** (shown first) · **Sources**
· **Evaluation data**. Each view is a list on the left and the selected item's details on the
right, and the three share the workspace selected. A running data job never makes the page
read-only: only what waits for the job runner's data slot (§4.11) is dimmed, its reason beside it
("A source download is running.", "A workspace build is running."). The page reads the job again
at each opening, change of view and tick of the shell's fast timer, so a reload, another page and
back, or another browser tab shows the same job (the browser holds none), and its Cancel names
that job's exact id.

**The path, from nothing to a model in use:**

1. **Settings › Data locations** (§4.12): set the **Source files folder** (its Create suggested
   folder makes `SHEPHERD-data/sources` in the service account's home), the Workspaces folder and
   the Results registry; the Import folder only to take files from the server.
2. **Datasets › Sources**: tick the roles, then **Get N files**; or add a file from the import
   folder, then Get.
3. **Datasets › Workspaces**: **New workspace…**, a ready file of each role and the samples, then
   **Build workspace**; once it is published, **Use for training ›**.
4. Research › Prepare › Training and Fine-tune, as before.
5. **Datasets › Evaluation data**: **Import version…**, Preview, then Import; **Open in Test ›**.
6. Research › Evaluate › Test and Models, then Load, as before. Nothing on the Datasets page
   changes the model being served.

**Sources.** The list, "Source files · kept once by their content", has a row for each of the
four roles, in the order a Get runs them: **MONDO** (mondo.obo), **HPO** (hp.obo), **Disease
annotations** (phenotype.hpoa) and **Gene annotations** (genes_to_phenotype.txt). Its columns:
**Get**, a tick for the next batch (by default the roles with no ready file); the role; **Ready to
build**, how many kept files a build may use ("+1 not checked" for a file placed under its digest
with no receipt); **Version**, what the newest ready file declares, or "Not declared".

- **Get N files** ("Get 1 file", "Get 4 files"), the view's one primary, gets the ticked roles in
  one batch as the runner's sources data job, each file as `acquire_sources.py` gets it (§4.5:
  received whole, checked by the build's own readers, kept with a receipt only when a build can
  read it). The line beside it says where from ("From each configured source, one after
  another.", "1 downloaded, 1 copied from the import folder."). While the batch runs, each row it fills
  shows the bytes received ("23.4 of 53.4 MB", with a bar only when the server declared the size;
  "12.1 MB received" otherwise; never a percentage or a time left), a role not reached yet reads
  "Waiting", and the job line beside Get reads "◌ Downloading 1 of 2: MONDO", with **Cancel
  download**. It ends as "● Downloaded 2 files at 07:44 UTC.", "✕ Download ended: 1 of 2 files
  not kept.", "○ Cancelled at 07:45 UTC. Nothing was kept." (or how many were kept), or "○
  Interrupted when the service stopped. …" (§4.11).
- **Retry MONDO**, or **Retry N files**, stands in Get's place after a failed batch while nothing
  was changed: a new job for the files not kept, from the failed job's record. A file an older
  job had from the browser (before 2026-12-02) is not retried, and never silently skipped: its
  details say "The browser upload no longer exists. Add the file from the import folder.". Retry
  counts only the other files; when such files are all the job left unkept, no Retry is offered
  and Get stands in its place. *(Corrected 2026-12-02, the lane's review PD-3: this said a Retry
  of that job alone is refused in those words, a Retry the page never offers; the service
  refuses one asked for otherwise in the same words.)*
- **A role selected** shows its details: what it is; its configured addresses in order and where
  they come from ("Set in Datasets.", "From the deployment configuration.", "Built-in.": §4.5's
  layers); and **Change source…**, which opens the form "Change source" in the details' place:
  **Addresses**, "One address a line, tried in order. At most 4.", each checked as it is typed by
  the rule the save applies (`http` or `https`, a host, no user name, password, query or
  fragment), then **Save**, which saves them and applies them at once (a job takes the addresses
  in effect when it starts; one running keeps its own), and **Close**. *2026-12-01 (BACKLOG 83):*
  Save also stores an address the server will not fetch, and says so in its note and on the role's
  row: "Will not be fetched: 127.0.0.1 is not a public address, and the server's configuration
  does not allow it.", the setting only in a trailing Ref (`ontology.allowed_hosts`, deployment
  configuration, §4.5); no page control admits such a host. Save judges a written address by the
  download's own destination rule and looks no name up, so its note says the next Get "checks a
  name's address when it fetches it". The note stands beside Save and Close while it is one line,
  else on a line of its own under them. Each role keeps its draft while another is chosen. Then **Files (n)**: each kept file's digest (12 hex, with Copy), the
  version it declares, how far it was checked and how it was acquired, its receipt behind
  "Details ›". A file with no receipt has **Check**, which makes checking it that role's part of
  the next Get. A file the latest job did not keep reads "✕ Not kept. …", why and the addresses
  tried behind "Details ›". *2026-12-20 (BACKLOG 122, N3):* a read of the source files folder the
  system refuses (a file's receipt, its folder's listing, the file's check, the roles' folders)
  is said at its step with its cause in our words and the next step for the administrator, for a
  read-only browser and an operator alike, never the system's text: the file reads "✕ Not usable",
  and its "Details ›" "The receipt … cannot be read (the system could not read it). Ask the
  administrator to check the service log for the cause, then try again." The other roles' files
  stay usable. So does a read of `configs/deployment.yaml` the system refuses, in every role's
  address: "<repository>/configs/deployment.yaml is present and could not be read (the server
  has too many open files). Ask the administrator to check the open-file limit, then try again."
  (every server path there hidden, as before); a Get says it after "The source settings cannot
  be read: ". Both said the system's text ("(<its message>)", "(OSError: [Errno 24] Too many open
  files: …)"). The service log has the file and the exception, and the next drawing, the cause
  gone, reads the file again; a receipt or a YAML file whose content is invalid keeps its own words.
  *2026-12-20 (BACKLOG 122, N3 fix round 1):* a role's folder the system refuses to list or check
  no longer empties the list: that role reads "✕ Cannot be read", its Files say
  "<sources>/hpo cannot be listed (the system could not list it). Ask the administrator to check
  the service log for the cause, then try again.", Get leaves it unticked, and the other roles
  stay listed and usable (it had said "The source files folder cannot be listed (…)" with no file
  of any role). A Get of a file kept beside a receipt the system refuses to read reads "✕ Not
  kept. The copy kept as … is not usable while its folder cannot be read (the server has too many
  open files)." with that cause's step for the administrator as its one way forward; it had said
  "Remove that receipt from the source files folder, then retry.", which loses a valid receipt's
  provenance (the `acquire_sources` command says the same). The check that
  `configs/deployment.yaml` is there, refused by the system (a folder the service's account
  cannot search, an I/O error), is said in every role's address, "<repository>/configs/
  deployment.yaml could not be checked (permission to check it is denied). Ask the administrator
  to check the file's permissions, then try again", and in a Get's refusal; it had raised, and
  the page said a bare "Error".
- **Releases** *(2026-12-21, KG K01 part 2, BACKLOG 123; on `wt/k`, on the N3 merge, not merged into `main`,
  reviewed externally, accepted on the GB10 or deployed)*. The **Version** column and each kept file's Version now
  show the release the file belongs to (§4.5, `release-of/1`), never "latest": "2026-09-01" as its receipt records
  it; "2026-09-01 (asked)" when the file declares nothing and a release Get asked for it; "2026-09-01 (read now)"
  when its receipts are from before K01 and the release is read now from the version they recorded (HPO and MONDO;
  never written); "▲ Receipts disagree" when two receipts of one file record different releases; otherwise the
  version it declares, as before ("○ Not declared" for none). A role's row adds "+1 more" ("+2 more", …) while ready
  files of other releases are kept. A Disease annotations file whose receipts are from before K01 still shows its
  own `#version:` here, since the list reads no file; New workspace… reads its HPO release (below). A file's
  "Details ›" adds **Release** ("2026-09-01 (declared)", "2026-09-01 (asked; the file declares nothing)", "Declares
  v2026-09-01; not read as a release", "2026-09-01 (read now)", "○ Not known", "○ Not recorded", "○ Not readable",
  or "▲ Receipts disagree: release 2026-09-01 and release 2026-06-01"), **Product** (the file the address named,
  such as `hp.obo`, with "(named by its file)" for a file from the import folder, a package or Check) and
  **Declared** (the declaration as written), and, with two receipts or more, **Acquired**, "2 times, the same
  bytes", each acquisition with what it says of the release ("release not recorded" for one from before K01).
  **Two marks**, lines under a file's row before its "Details ›", compare the kept files of a role by product and
  release: "▲ Another hp.obo file says release 2026-09-01 too: 620f4c4f08ec" (other bytes claim the same product
  and release: compare where each came from in their "Details ›" before building from either; New workspace…
  never picks between them) and "○ Also kept as mondo.owl of this release: 8a1f0c2d3e4f" (the same release in
  another product). Only files whose receipts record a product take part, so files kept before K01 show no mark
  until they are got again.
- **Get a release…** *(2026-12-21, KG K01 part 2; as above; operator only)*, under a role's files: **Release**,
  with "A release is written YYYY-MM-DD, as 2026-09-01. It is fetched from one address, never a fallback." under
  it, and **Release address** only where the configured source names no release address. The line under them says
  what is missing ("○ Write the release to get first.", "○ Give the release's address: the configured source names
  no release address."), what is refused ("✕ This is not a release: write it as YYYY-MM-DD.", "✕ The address is
  refused: …") or what the Get will do, read from no network: "HPO release 2026-09-01 from purl.obolibrary.org;
  kept already as 620f4c4f08ec." **Choose** makes it the role's part of the next Get and ticks the role, and starts
  nothing: the details say "Chosen for the next Get: release 2026-09-01." (", from the address given" after a
  given address), with **Use the configured source** to take it back. **Close** folds the fields. The line beside
  Get says the same where-from; where the configured source names no release address, Get is dimmed beside "○
  Give the address of HPO release 2026-09-01: the configured source names no release address." A release item
  that is not kept says its own next step (§4.5), and the page adds none. A read-only browser sees "🔒 Get a
  release…" dimmed, with "Operator controls only".
- *2026-12-21 (KG K01 part 2, fix round 1; as above), correcting "A release item that is not kept says its own
  next step (§4.5), and the page adds none":* that holds where its one address answered (an HTTP status, another
  release, a declaration not read as a release); a release item not kept for any other cause (nothing answered, the
  address refused, a file that is not its role) says "Retry, change the source, or add the file from the import
  folder.", as any other item does. **Get a release…** now judges its one address as Change source…'s Save does
  (BACKLOG 83): "✕ Will not
  be fetched: 127.0.0.1 is not a public address, and the server's configuration does not allow it.", Choose dimmed,
  and Get dimmed for such a release chosen earlier (it was previewed as fetched, and the Get then failed). The
  release address it takes from the configured source is the one the service takes, from the settings as they are
  held: a configured address that is refused (one with a user name and a password) names no release address, so
  the address field is drawn and Get waits for an address, as the service does (the line had previewed a fetch
  the service then refused). Get is dimmed for a release while the source settings cannot be read.
- *2026-12-21 (KG K01 part 2, fix round 2; as above), correcting the words quoted above for a release item:* a
  release item not kept for such a cause says "Retry asks the same address again. Get a release… with another
  address, or add the file from the import folder.": its Retry fetches the address its Get recorded, never the
  source in effect, so changing the source does not move it. After **Retry**, the line beside Get says so: "MONDO
  is fetched again from the address its Get recorded, on mirror.example, whatever its source is now." While the
  deployment configuration cannot be read, Get is dimmed beside "○ The deployment configuration cannot be read, and
  a Get reads it first." and the administrator's step for that read ("Ask the administrator to check the file's
  permissions, then try again."), where it said "○ Change the source of MONDO first.", which cannot make the file
  readable. A refused address in Get a release… or Change source… is drawn as one unit that wraps inside the panel
  (a long one ran past it). A role's "+1 more" counts a ready file whose receipts disagree too.
- **Add a file**: the title over a pick among the import folder's files of that role (`.obo` or
  `.owl` for an ontology, `.hpoa`, `.txt` or `.tsv` for the annotations; the pick draws no label
  of its own, and a screen reader names it "File in the import folder"), then **Add**; "The
  import folder is on the server, set in Settings › Data locations. Up to 1 GB. Copied, never
  moved, and checked as MONDO before it is kept." under them, the first sentence as Evaluation
  data's case file says it (1 GB for MONDO, 250 MB for the other roles; MB = 10^6 bytes).
  *(2026-12-02, the retirement's recheck: the pick's label "File in the import folder" stood
  under the title as a second bold title; it is the pick's name for a screen reader only now,
  and the line under the pick says where the import folder is.)* It makes that file the role's part
  of the next Get and starts nothing: its row reads "Picked, not checked yet", and Get checks it
  with the others. The import folder is a folder on the server (§4.12): a file reaches it by the
  server's own means, never from the browser. *(2026-12-02: **From** · This computer, **Choose a
  file…**, the sending line and **Cancel sending** are retired with the browser upload, by the
  owner's rule of 2026-12-01: the client sees only the web interface, every dataset and model
  exists only on the server, and the client only has the server download and manage datasets,
  build training sets and serve models. A file an older upload kept still reads "From this
  computer" in its receipt. What the receiver left in the source files folder's `.incoming/` is removed at the
  service's start once a day old.)*
- **With no source files folder** the list's place shows the folder's notice, which links to
  Settings › Data locations, and Get is dimmed beside "Needs a source files folder".

**Workspaces.** The list and the details above, with the **Sources** cell naming the two ontology
releases a build from the four files read ("MONDO 2026-11-03 · HPO 2026-09-01"), and in a
selected workspace's details **Sources (4)**: each file by role, declared version, digest and how
it was acquired, found again in the source files folder by its digest ("Unknown" for a file the
folder does not keep; a synthetic build has none).

- **New workspace…**, in the list's footer, opens the form "New workspace · from four source
  files" in the details' place: **Name** ("Lowercase letters, digits, "-", "_" and ".". Nothing is
  replaced."); one select for each role's ready files, each option its release and 12-hex digest
  ("2026-11-03 · 4f1c2e9a07bd"), with a role's one ready file chosen and none of several ("2 files
  are ready: choose one. A build never picks for you."); and the samples: **Train samples** and
  **Val samples** (no default), **Val fraction** (0.15), **Sample seed** (42) and **Feature size**
  (128), "Checked by the same rules as the command line. How many the graph can hold is known
  once it is built." A field's problem stands under it once you change it; until then the form's
  first need stands beside the dimmed **Build workspace** ("○ Name the workspace first.").
  *2026-12-20 (BACKLOG 122, N3 fix round 2):* a role whose folder the system refuses to list or
  check says so under its select, as Sources says it ("✕ <sources>/hpo cannot be listed
  (permission to list it is denied). Ask the administrator to check the file's permissions, then
  try again."), and beside Build workspace "○ The HPO files cannot be read now."; in a
  workspace's Sources (4) its file reads "✕ Cannot be read", with the same words after the
  table. They had said "○ No HPO file is ready. Get one in Sources." and "○ Not kept here" (for a
  workspace a package brought, "Import its workspace package with the source files to keep them
  here."), though the file is kept and a build can read it; the next drawing, the cause gone,
  offers it again. *2026-12-20 (BACKLOG 122, N3 fix round 3):* so is a role whose only kept files
  have their own read refused (a receipt's read, the file's folder's listing or check, the file's
  check), in the store's words for that file ("✕ The receipt … cannot be read (the system could
  not read it). Ask the administrator to check the service log for the cause, then try again."),
  with the file chosen too, and that file's row in a workspace's Sources (4) reads "✕ Cannot be
  read" with its words after the table; they had said "○ No HPO file is ready. Get one in
  Sources.", "Get a HPO file in Sources first." and "○ Unknown". A refused check of the file's
  folder no longer raises out of the form's check.
- **Releases in New workspace…** *(2026-12-21, KG K01 part 2, BACKLOG 123; on `wt/k`, on the N3 merge, not merged
  into `main`, reviewed externally, accepted on the GB10 or deployed)*. Each option is the file's release when it
  is known, as Sources shows it (recorded, or read now), "Receipts disagree" for two recorded releases, else as
  before, then its digest ("2026-09-01 · 620f4c4f08ec"). Under a chosen file's select, one line of its facts: its
  product, how its release is known and how it was got ("hp.obo · release declared · Downloaded",
  "genes_to_phenotype.txt · release asked · Downloaded"; "Release read now · From the import folder" for a receipt
  from before K01, which records no product). For a Disease annotations file whose receipts record no release, the
  form reads its `#hpo-version:` now, once per reading of the store, from the file's first 64 KiB (64 lines), and
  never writes it. **The HPO trio line**, under the selects once the HPO file and an annotation file are chosen: "●
  One HPO release: 2026-09-01" (" (read now)" after it when a value was read now), "▲ The disease annotations were
  made with HPO 2026-08-01 (read now); the ontology is 2026-09-01" (and so for the gene annotations, "(asked)"), "○
  Gene annotations: release not known", "○ HPO: release not known"; a read the system refuses is said by its class
  and step ("○ Disease annotations: release not known (permission to read it is denied). Ask the administrator to
  check the file's permissions, then try again."). A mixed trio is said, never refused: Build workspace stays
  usable, and the build records the verdict (§4.12). **Match the HPO release** (operator only), a link under the
  trio: each annotation select takes the one ready file of the HPO file's release (a release read now counts);
  where there is none or several, the select is left as it was and the line under it says so ("○ No Gene
  annotations file of HPO 2026-06-01 is ready.", "○ 2 Disease annotations files of HPO 2026-09-01 are ready: choose
  one."). It is dimmed beside "○ Choose an HPO file first.", or, while the HPO file's release is not known, beside
  the trio's "○ HPO: release not known" ("○ The HPO file's release is not known." with no annotation file chosen).
  A read-only browser sees "🔒 Match the HPO release" with "Operator controls only".
- *2026-12-21 (KG K01 part 2, fix round 1; as above):* a file whose release is read now and whose read the system
  refuses reads "Not known · <12-hex>" in its select (it read the version it declares), and **Match the HPO
  release** picks no file of that role, since that file may be of the release, and says why: "○ No Disease
  annotations file is picked: the release of f2bf58b7d587 is not known (permission to read it is denied). Ask the
  administrator to check the file's permissions, then try again." (it had picked the other file without a word).
- *2026-12-21 (KG K01 part 2, fix round 2; as above):* a chosen file whose receipts disagree is a warning in the
  trio too, as under its select: "▲ Gene annotations: receipts disagree, release 2026-06-01 and release
  2026-08-01" (it read "○ Gene annotations: release not known"); "▲ HPO: receipts disagree, …" for the HPO file,
  beside which Match the HPO release is dimmed.
- **Build workspace** starts the runner's build data job with exactly the files chosen, by their
  digests (§4.5: checked again, staged, checked whole, published under a name nothing holds). The
  details' place then shows its stages (Check the form, Load MONDO, Load HPO, Read the
  annotations, Build the graph, Write the files, Check the workspace, Publish), "It runs on the
  server: leaving or refreshing this page does not stop it. Nothing is listed until it is checked
  and published.", what it was built from (its name, its start in UTC, each role's release and
  digest, the samples) and **Cancel build** ("Removes its unfinished files. Nothing is
  published."). A workspace chosen in the list meanwhile shows its details, and "○ A workspace
  build is running. Show it ›" brings the build back.
- **Published**: a build this tab started or watched selects its new workspace, whose details open
  with "● New: your build published it."; **Use for training ›** then selects it in this tab's
  Training run bar, and nothing on the server changes. **Not built**: "✕ Not built: <the reason's
  first sentence>.", then "Nothing was published. The form keeps its values: change what the
  reason names, then build again.", the stage it reached, the whole reason and the job behind
  "Details ›", and **Build again**. The sample counts must cover every allocated disease, known
  only once the graph is built (§4.5): the demo's counts cannot cover a graph built from the
  official sources. A cancelled or interrupted build reads grey, with "Nothing was published."
- New workspace… and Build workspace need the workspaces folder and the source files folder
  ("Needs a workspaces folder", "Needs a source files folder"), and wait while a source download
  runs.
- **Build from these sources…** *(2026-12-21, KG K01 part 2, BACKLOG 123; as above; operator only)* closes a
  workspace's **Sources (4)**. It opens New workspace… with the four files the workspace's dataset record names, by
  digest (no name, the samples at their defaults), and puts the focus on Name; Build workspace then builds them as
  any build (§4.5: `--sources-dir` and `--source`), and waits for the data slot as before. It is usable while all
  four are ready files here; otherwise it is dimmed, and its line says which and why, each file by role and digest:
  "Not kept here: Gene annotations 64a4eda1bc53. Get it again, or import its package." ("Get them again" for
  several), "Not ready to build here: HPO 620f4c4f08ec. Sources says why.", "Cannot be read: Gene annotations
  64a4eda1bc53." (the line marked ✕ then, ○ otherwise; the class and the administrator's step are the table's line
  above it), or, with no source files folder, "Needs a source files folder". A workspace whose record names no four
  files (a synthetic build) has none. A read-only browser sees "🔒 Build from these sources…" with "Operator
  controls only". **The version recorded at build:** in Sources (4), a Disease or Gene annotations file this store
  no longer keeps reads the version its build recorded (§4.12): "2026-09-02, recorded at build", "…, recorded
  where it was built" for a workspace a package brought, or "○ Built from files named by path: no receipt"; a
  workspace built before K01 keeps "○ Unknown". A kept file's Version in Sources (4) is still the version it
  declares, not its release (Sources and New workspace… show the release).
- *2026-12-21 (KG K01 part 2, fix round 1, BACKLOG 123; as above), correcting the two sentences before:* a
  workspace's **Sources (4)** Version is the release each file had when the workspace was built, as its build record
  says it, whether this store keeps the file or not, in Sources' words: "2026-09-01", "2026-09-01 (asked)",
  "2026-11-03 (read now)"; ", recorded at build" after it for a file this store no longer keeps ("2026-09-01,
  recorded at build", where it read the version the file declares, "2026-09-02"), and ", recorded where it was
  built" for a workspace a package brought, kept here or not (so the release a Get asked for where the workspace was
  built shows on the importing server). A workspace built before K01 reads as before (the version each kept file
  declares, "○ Unknown" for an annotation file not kept). The
  column's ⓘ is its own: "The release each file had at build, else the version it declares." (it had Sources'
  text).
- *2026-12-21 (KG K01 part 2, fix round 2, BACKLOG 123; as above), correcting the sentence before:* that reading
  is every workspace built at K01, whatever named its files and whatever their receipts hold: HPO and the two
  annotation files read the HPO trio the build recorded (§4.12: the release it parsed, or the one asked), so a
  workspace built by path flags reads "2026-09-01" for its disease annotations, kept here or not, and one built from
  receipts written before K01 reads the release the build parsed ("2026-08-01" for annotations made with HPO
  2026-08-01), where both read the version the file declares ("2026-09-02"). A file named by path and not kept here
  reads its release, then "○ Built from files named by path: no receipt"; MONDO named by path reads the version it
  declares, as before.
- *2026-12-21 (KG K01 part 2, fix round 3, BACKLOG 123; as above), correcting the last sentence before:* a file of a
  workspace built at K01 whose build record holds no release of it (MONDO, and a gene annotations file, named by path
  or found by the build) and that this store keeps reads as Sources reads it ("2026-11-03 (read now)", "2026-09-01
  (asked)"), where it read the version it declares ("2026-11-03", "○ Not declared"). A disease annotations file kept
  before K01 still reads in Sources the version it declares ("2026-09-02", its `#version:`; the Sources listing reads
  no file), while the build form, the build record and Workspaces read the HPO release it was made with
  ("2026-08-01").
- *2026-12-21 (KG K01 part 2, fix round 4, BACKLOG 123; as above), correcting the item before:* Workspaces' Version
  reads the build record alone. A file of a workspace built at K01 whose record holds no release of it and that this
  store keeps says that first, then this server's receipt now: "○ Not recorded at build · kept here as 2026-09-01
  (asked)" (a gene annotations file named by path or found; "kept here, not declared" when the store knows no release
  either), never the store's value alone. MONDO named by path or found reads the release its dataset record's
  declared version gives ("2026-11-03"; ", recorded at build" when this store no longer keeps it). In Sources, a
  version a file declares that the release rule does not read as a release reads "Declares 2026-09-02" (the disease
  annotations file kept before K01; its details say "…; not read as a release"), never as a release; the build form
  still offers that file by the HPO release it was made with ("2026-08-01"). A workspace built before K01 reads as
  before.

**Evaluation data.** "Data versions (N) · in the results registry": the **Workspace** select (the
page's workspace) with its dataset fingerprint, "The versions mapped against its graph: Test
measures a model on one of them.", and a table of the registry's versions mapped against that
graph: Version, Kind (Supplied cohort version, Generated split, KG edge set), Role, Size and
Imported (UTC). A selected version's details give its counts in their own units, its version
fingerprint with Copy, the graph it is mapped against, when it was imported and the measurements
its data admits; its primary, **Open in Test ›**, opens Test with that workspace and version
chosen.

- **Import version…** opens the form "Import a version · into the results registry" in the
  details' place: the import of `scripts/import_cohort.py` (§4.9), for all three kinds. **Kind**;
  for a supplied cohort, the **Case file** select (the import folder's `*.json` files; until
  2026-12-02 also This computer, retired with the browser upload); for a KG edge
  set, the checkpoint as **Run** → **Checkpoint** (an operator's list; with no checkpoint in the
  workspace it is dimmed, "Train a base on Research › Training first", and Preview with it);
  **Role** (a supplied cohort's declared purpose, typed or chosen; a KG edge set's part of the
  split; a generated split's split, from the workspace, never `test`); **Lost terms** (keep case,
  the default, or exclude case; a supplied cohort's); **Version label** ("A new label. The
  registry never replaces one."; filled for a generated split or a KG edge set, for example
  `demo-val`). **Preview** runs in the service, on the CPU, and writes nothing: the counts, the
  exclusion reasons and their counts, the unmappable terms and what the version binds; no case id
  reaches the browser (a refused source is listed by case index, at most 10 problems; the
  command-line preview lists case ids). **Import** reads every input again and commits under the
  preview id shown; it refuses, writing nothing, when the kind, the results registry, the
  workspace, the case file, the checkpoint, the role, the policy or the label changed since the
  preview, or the content did. A form changed after its preview says so with ▲ above the
  preview, and Import is dimmed beside "Preview again first.". One Preview or Import runs at a
  time, on the whole server. After an Import the list is read again, the new version chosen.
  *(2026-12-02: no case file comes from the browser. A case file the retired receiver left in the
  results registry's `.incoming/` is removed at the service's start once a day old, BACKLOG 79 (e).)*
- Import version… is dimmed beside "Needs a results registry" or "Needs a workspaces folder". A
  KG edge set's import runs inside the request, as the command line's does: measured on the demo
  workspace (a preview in 0.54 s, its import in 0.05 s), not yet on a graph built from the official sources
  (BACKLOG 81).
- **From Test**: Research › Evaluate › Test's **Import a version…** opens this view on Test's
  workspace; **Back to Test ›** then takes the version back to Test, which keeps the checkpoint
  it had.

**A read-only browser** sees every list, detail and job; every control above is dimmed with the
lock and "Operator controls only" beside it, which opens D8's reason. The import folder is not
listed (it is patient-level), Check is not drawn, and the import form does not open.

**No file comes from a browser** (2026-12-02; the owner's rule of 2026-12-01: the client sees only
the web interface, every dataset and model exists only on the server, and the client only has the
server download and manage datasets, build training sets and serve models). The service has no
route that takes a file: the browser receiver, `POST /api/v1/uploads/{kind}` (2026-11-29 to
2026-12-02), is retired and answers 404, and Gradio's own upload route stays refused (§4.10).
A dataset's files come from the import folder (a folder on the server, §4.12) or the server's own
downloads; a model is trained, imported and served on the server. A receipt an older upload wrote
(method `upload`) reads as before, "From this computer", and its file stays usable. At the
service's start, what the receiver left (its own `.incoming/up-*` entries a day and more old, in
the source files folder and the results registry in effect, and in the ones in effect before the
start applied a pending change of either) is removed, and nothing else: a job's
staging, any other name and a link's target are left. `scripts/acquire_sources.py` refuses a path
in the source files folder's own `.incoming/` ("… is not a source: place it in the import
folder"), and its `--name` is gone. An Apply of the results registry waits while an import writes
a version into it (§4.12).

### Packages: a workspace or a model to another server (the package round, 2026-12-02)

*Built on `wt/pk-q`, not reviewed externally, accepted or merged; no run on the GB10 or on a real
FAT or exFAT drive yet. The design and its deviations as built: `docs/working/packages/SPEC.md`.*
*2026-12-06: reviewed by Codex at `aadf4a8`; its findings fixed and the owner's open points settled (D1 to D5, SPEC
I.13), as below. Not reviewed again, accepted or merged.*

A package is a folder the server writes into, or reads from, the **Transfer folder** (§4.12's
`SHEPHERD_TRANSFER_DIR`, set in Settings › Data locations, usually a USB drive's folder). It never
passes through the browser. The forms name the folder by its drive's and its own names and its free
space ("Drive STICK, folder shepherd · 31.2 GB free"), never by a path; an operator reads its full path in
Settings › Data locations, the folder's one setting, as the package's ⓘ says (a read-only viewer sees "Set (path
hidden)" there; the owner's D2 of 2026-12-06). Every export and import is
a data job (on the runner's data slot, one data job at a time, as a Get or a build, beside the GPU
jobs): leaving or refreshing the page does not stop it, **Cancel export** or **Cancel import**
removes its unfinished files, and an export's end says the next steps ("Eject the drive on the
server's desktop before unplugging it.", then "On the other server: Datasets › Import package…").

- **Datasets › Workspaces › Export…** (the selected workspace's details): the workspace, with its
  source files when **Include the source files** is ticked. No evaluation data or patient data goes
  in. *2026-12-20 (BACKLOG 122, N3 fix round 3):* a kept source file whose own read the system
  refuses (its receipt's read, its folder's listing or check, the file's check) dims the box with
  that refusal, as Datasets › Sources says it ("✕ HPO: the receipt … cannot be read (the system
  could not read it). Ask the administrator to check the service log for the cause, then try
  again.", the folder as "<sources>"), here and in Models' export, and an export with them is
  refused in the same words; it had said "○ Not all 4 are kept here: HPO.", which sends you to a
  Get that is refused too. A refused check of that file's folder no longer keeps Export… from
  opening (the system's error had come out of the export's plan): an export without the source
  files goes ahead. *2026-12-20 (BACKLOG 122, N3 fix round 4):* so does a read of the workspace's
  dataset record or its split_manifest.json that the system refuses, in that read's words
  ("✕ <workspaces>/…/kg.provenance.json could not be read (the server has too many open files), so
  whether it is the record … binds cannot be established (unverifiable). Ask the administrator to
  check the open-file limit, then try again."), here and in Models' export; it had said "○ It names
  no source files.", though the record names them. *2026-12-20 (BACKLOG 122, N3 fix round 5):* the export job says a file of this server
  it cannot copy because the system refuses its open or read (a kept source file, a workspace's file, a
  run's checkpoint) at the copy, by its class, with the administrator's step alone ("✕ Not exported:
  sources/hp.obo could not be read on this server (permission to read it is denied). No package was
  written. Ask the administrator to check the file's permissions, then try again."), here and in
  Models' export; it had said the system's text ("✕ Not exported: Permission denied.") and logged
  nothing. A kept source file whose read is refused when the job checks it says that step alone too,
  no longer followed by "Get that source again in Datasets › Sources, then export again.".
  *2026-12-20 (BACKLOG 122, N3 fix round 6):* so does the job's own check of the workspace when the
  system refuses a read of its split_manifest.json or its dataset record ("✕ Not exported:
  split_manifest.json in this workspace could not be read on this server (permission to read it is
  denied). No package was written. Ask the administrator to check the file's permissions, then try
  again."); it had said "this workspace does not pass its own checks" with "Rebuild the workspace,
  then export again.", which mends no refused read.
- **Models › Export with its workspace…** (the selected model): the model's run with its workspace,
  always, and two boxes:
  - **Include the runs it was trained from**, ticked by default. Unticked, those runs stay here and
    travel only as lineage: "Left out: the other server cannot fine-tune, continue or branch from
    them.", and when the model's best weights are in one of them, "Continuing this model will be
    refused there: its best weights, <file> in <run>, stay here." (allowed, the owner's D3 of 2026-12-06:
    Continue there is refused by the file's name and digest, and nothing falls back to other weights).
    Its "Details ›" names each continuation on the other server: Continue refused, never run from other
    weights; Branch not affected, and Fine-tune not affected for a base model (a fine-tuned model is
    never a Fine-tune's parent, on any server). The import's preview names the same file and run:
    "Continuing this model will be refused here: its best weights, <file> in <run>, are not here."
  - **Include its test results and test data**, unticked by default ("They stay on this server.").
    Ticked, the kept test results of every checkpoint the package carries go, with the data
    versions they were measured on, and **its duty line** stands under the box: "▲ Its processed test
    data may hold case-level information. Keeping it safe is the hospital's and your responsibility."
    A supplied data version's case source never goes, but that does not make the test data anonymised
    or de-identified (the owner's D4 of 2026-12-06). The box is dimmed, unticked, with no usable results
    registry here. Evaluation data enters a package in no other way.
- **Datasets › Workspaces › Import package…** (the list's footer) lists the packages in the
  Transfer folder with their state (Complete, Incomplete, Not readable, Newer format), judged
  without opening their files; choosing one previews what it adds here, and nothing is copied until
  **Import package**. When the package carries test results, the box **Add its test results and test
  data** is unticked by default (the owner's D1 of 2026-12-06: receiving a model is not receiving its test
  data). The first line under the box says what it does as it stands. Unticked: "○ Left out: the model is
  imported without them."; ticked, they are added to the results registry here, under the same duty
  line ("… Keeping it safe here is the hospital's and your responsibility."); with no usable
  registry here, or too little room in it, they are ▲ not added and the rest is imported. Under that
  line the form says how many, and names what ticking it would add: **Data versions**, the names of those
  to add, and **Test results**, each under its model (its run and file) with its data version and when it
  was measured, the first four named and the rest behind "Details ›". *(2026-12-07, Codex's recheck of
  `36c4f4d`: the box's line now comes first and the counts and names after it, so the box and what it does
  are read together where the footer's environment warnings leave the form less room; the form scrolls
  to the rest. Unticked, the count has no verb (never "to add" under "Left out"); where none of them can be added
  here, each for its own cause, the first line under the ticked box is the ▲ line saying so, with the
  causes behind "Details ›".)* The import hashes every file the package lists against its record before
  anything is copied, and checks what it adds with the readers the server already has (the
  workspace's fingerprint, each checkpoint, each source against the workspace's dataset record, each
  test result by the registry's own readers). **One file that does not match fails the whole
  import**, names the file and the check ("… was damaged on the way."), and adds nothing; only an
  intact source file this server cannot keep is ▲ and left out. A run of the same name that is not
  the same run stops the import; nothing is renamed or replaced. *2026-12-20 (BACKLOG 122, N3 fix
  round 3):* a package's source file this server keeps, whose read the system refuses, is not
  counted "to add" in **Source files** (the import cannot add it beside that copy): after the
  counts, "✕ HPO: <sources>/hpo/… cannot be listed (…). Ask the administrator …", in the store's
  words. *2026-12-20 (BACKLOG 122, N3 fix round 4):* the import itself says such a file the same
  way: it does not try to add it, its end says "✕ HPO: <the store's words>" where it said "▲ 1
  source file was not kept.", and its job's line is "HPO: not added. …". For a role's folder the
  server may not search, the import had tried to add the file and said "HPO: not kept. The file
  could not be kept (Permission denied).". *2026-12-20 (BACKLOG 122, N3 fix round 5):* a failure of the system that
  the import's words do not name is said by its class with the administrator's step ("✕ Not imported:
  a file of this import could not be read or written (the server has too many open files). … Ask the
  administrator to check the open-file limit, then try again."), never the system's text, which it
  had printed ("Not imported: <the system's text>."); so are a run it could not place, a results
  registry whose step the system refuses ("the results registry cannot be used: this job's folder in it
  could not be made (permission to create it is denied). Ask the administrator …" under the ▲ line's
  Details) and the package's gene fixture when its read is refused. *2026-12-20 (BACKLOG 122, N3 fix
  round 6):* a package whose dataset may be here already is not offered as a new dataset while the
  server cannot tell: when the system refuses the listing of the workspaces folder, or the read of a
  workspace's split_manifest.json, the form says so under the list ("Whether this package's dataset
  is here already cannot be known: <the refused read, its class>. Ask the administrator …"), beside a
  dimmed Import package "The package cannot be previewed now.", and an import is refused in the same
  words. It had offered a new workspace ("A workspace named … holds another dataset here. Choose a new
  name."), and an import under another name made a second copy of the dataset. An import into a
  workspace here whose split_manifest.json or dataset record the system refuses to read says that read
  by its class with the administrator's step, where it said "does not pass its own checks" with no
  step.
- **After an import**, Models › By family draws the whole lineage of the model: runs on this server
  lit and selectable, runs the package did not carry grey, "Not on this server", which no list,
  select or job offers. Every test result the import added reads **"Measured on another server ·
  package <name>"** on Models › Results and Compare, the Test page and each record's block, and is
  counted apart in the model list and the Diagnosis card; the loaded-model route says it in
  `where_measured`. Such a result is the exporting server's claim, checked for consistency, never
  measured again here.
- **The Results registry's Apply** waits for a data job (§4.12's dated line): an import whose test
  results are added writes into the registry.

**Rolling back to an older slot** (a build without the package code, the R12 head or before): a
server without package code reads no package, and its Datasets and Models offer none of the above.
Data versions and reports an import published are ordinary registry files and read as any other,
but **a result imported on the newer slot reads as measured here on the older one** (its report
store scan reads only `report.json`; the mark lives in `imported.json` beside it, which the older
scan ignores). A ledger record the import registered reads as any other registration, and a usage
entry of kind `imported` is drawn as "imported". Rolling forward shows "Measured on another server"
again: nothing was rewritten.

### Research › Prepare › Training

The Training Console is now one page in three parts: the run bar across the top, the parameters
for the next run on the left (or the Continue… drawer in their place), and the run view on the
right. How training runs did not change; what changed is how the page picks the dataset and shows
a run.

**The run bar** never scrolls:

- **Dataset**: the server's workspace list, the same as Datasets'; each option is the workspace's
  name (one that cannot be trained also says why), its identity said once, by the facts line
  under Dataset and Run name (beside the select only while the whole bar stands on one line,
  below). Choosing one reads its manifest and record, and that line shows when it was built, the
  dataset fingerprint
  (Copy gives all 64), `synthetic`, whether the record is verified and **Details ›** (the
  fingerprint, the build time, the sources, the counts and seeds, one a row, the manifest's files
  with their digests, **All datasets ›**). The page opens on the workspace Datasets' **Use for training ›** chose,
  else this tab's earlier choice, else the running job's, else the one serving reads (when it is
  trainable), else the first trainable one. While a training job runs, the select is disabled and
  shows that job's dataset: "in use by the running job".
- **The status pill**: `Idle`, `Starting`, `RUNNING · epoch 12/100`, `Stopping`, `Completed`,
  `Stopped` (grey) or `FAILED` (red), with at most one " · ": the state and how far it got; after
  it, in lighter type, the batch while an epoch runs and how long the job has run ("batch 340/812,
  00:14:32 elapsed"). Its mark is the dashboard's one status mark, the shape and the word with the
  colour: a grey ○ while idle or stopped, the blue spinner only while a job runs, ■ while it starts
  or stops, a green ● when it completed, the red ✕ only when it failed. A failed or stopped run is
  never green. Idle is the normal state, so its pill is plain muted text, not a lozenge. The pill
  is always the training job's, whatever run the run view shows. *2026-12-17 (BACKLOG 117, the
  GB10 report):* while a job runs, its epoch is the one in progress, from the job's progress file
  (it read the last epoch completed, "RUNNING · epoch 2/100" during the third); a progress file
  missing or read half-written keeps the job's last reading, so the pill never falls back to
  Starting. Once a run ended stopped or failed, the pill says the epochs it completed, never the
  epoch it ended in: "Stopped · 2 of 100 epochs completed", "FAILED · 2 of 100 epochs completed"
  (it read "FAILED · epoch 2 of 100" for a run that failed during its third), and "FAILED" alone
  when the run recorded none. The thin progress bar beside the pill counts completed work: the
  epochs before the one in progress and that epoch's batches done, so a one-epoch job starts at
  0 %, never full; its width and the value a screen reader reads are the same number.
  *2026-12-17 (BACKLOG 117, fix round 1):* an epoch counts whole only once it is done: its last
  batch counts with the epoch's end (validation follows it), so the bar reads 100 only once the
  run's last epoch is recorded, never by rounding (it read 100 during the last epoch's validation,
  and from 99.95 % up).
  *2026-12-18 (BACKLOG 117, Codex's review, R1):* an ended run's count is its history's, else its
  own `last.pt`'s; a run whose history is gone and that kept only an earlier file (a `best.pt`
  saved at epoch 2, say) has no count, "FAILED" alone, never that file's epoch (it read "FAILED · 2
  of 100 epochs completed" for a run that completed 4).
- **Run name**, beside Dataset. Since 2026-11-24 the bar is two groups: what you set (Dataset and
  Run name, the facts line under them) and what you do (Start, Continue… and Stop, the job's
  state under them). It stands on one line only while the facts line is the dataset's identity
  and nothing is said beside the actions, where the row holds it (1850 × 960 with a dataset
  chosen, for example); narrower, the groups move whole. **With no dataset chosen** the facts
  line says why, once on the screen, in the shared notice's form with its next step and
  **Details ›**: at first use "○ No workspaces folder is set. Training needs one. Choose one in
  Settings › Data locations" (the GPU lock's rows in its Details), with a folder that lists no
  dataset "The server lists no dataset yet." with "Build one on the server with a command in
  Datasets ›", with datasets listed and none chosen "Choose a dataset to start."; Start and
  Continue… are dimmed with nothing of their own beside them (that line names them, and a
  screen reader reads it as their description). **A cause of the actions' own** is a short
  phrase beside them: "Operator controls only" for a read-only browser (it opens D8's reason),
  "GPU in use" while another job or this service's CUDA inference holds the GPU (it opens the
  GPU chip's reason; **Open Test ›** after it for a test run), or "GPU lock not usable"; the job
  runner refuses a start itself either way. While a training job runs or stops, its state under
  the actions is why Start and Continue… are dimmed. With nothing dimmed there is no phrase.
- **Start, Continue…, Stop.** Stop is drawn only while a training job runs or stops. It asks first: "Stop training now? The job stops. The
  checkpoints it has saved are kept and progress not yet saved is lost; if it has saved none yet,
  this run cannot be continued. Once it has stopped, the page says where it can be continued
  from." with **■ Stop training** and **Keep training**. The question names no epoch: the job
  trains on while it is open, so an epoch read when it was asked would be out of date by the
  answer; once stopped, the notice names the checkpoint the stop left. The question belongs to the job it was
  asked for: if that job ends before you answer, it closes, and a job started later never shows
  it; **■ Stop training** answered for a job that is no longer the one running stops nothing
  ("Not stopped: …; click Stop again"). The run bar's notice, like Fine-tune's, says a refusal
  with the red ✕ ("Not started: …", "Not stopped: …") and a plain state in plain text ("Stopped.
  …", "Nothing to stop: …", a job that had already ended).
- **Start sends the dataset fingerprint the chip showed**, and the job runner reads the manifest
  again before anything else: if the workspace was rebuilt in the meantime, nothing is written or
  started, and the page says "Not started: The dataset changed since it was shown; select it
  again. Its split_manifest.json holds … now (shown: …). Nothing was started." The API takes the
  same check as an optional query parameter,
  `POST /api/v1/training/start?expected_dataset_fingerprint=<64 hex digits>`: another manifest is
  refused with 409, a value that is not 64 lowercase hex digits with 422 before the service is
  reached; without it nothing is checked, as before. **The training process checks it again on
  its own manifest read** (`train_model.py --expect-dataset-sha256`, since the review of
  8242b47), so a workspace republished after the runner's check is refused there too, before the
  graph and the samples are read: the run fails with `train_model: refused: The dataset changed
  since it was shown; select it again. …` in its output, exit 1, and no run directory. Both
  checks are the manifest reader's own, made before the file is decoded (implemented in the
  root-cause round), and the process checks nothing about the workspace before it, so a
  manifest that no longer parses, or is gone (its whole workspace included), is refused in the
  same words; a manifest that is the one shown but cannot be read now is refused as such.
- **Over HTTP, `POST /api/v1/training/start` is this form's start**, and takes what the command
  line takes for a base: a strict start. It takes the run (`data_dir`, `run_name`, `device`,
  `compile`, `resume_from`, `extend_epochs`, `extend_lr`, `learning_stage`) and every setting a
  new base reads: the reference recipe's base settings and `split_seed`, `min_lr_ratio`,
  `amp_dtype`, `gradient_accumulation_steps`, `eval_every_n_epochs`, `save_top_k` and
  `model_spec` (the spec as plain data), each unset by default so the recipe, then this build's
  default, fills it, and the checkpoint records which (`operator_set`, `reference_filled`,
  `build_defaults`). Each value is checked by the field spec's one check, as the command line
  and the job runner check it and in their words: its kind strictly (`"5"` is not a number, `1`
  is not `true`), its bounds the field spec's, so a `-1` hop ("every neighbour") is legal here
  as on the command line. A new run needs `learning_stage` `base`; with `resume_from` the stage
  may be left out, and is compared with the parent's when given, so a finetune child is resumed
  or extended here too (`extend_lr` for a parent whose rate ended at 0). Only the fields sent
  reach the service, an explicit `null` included, which is judged by the field spec: refused
  wherever the field gives a null no meaning, in its sentence (`"task_loss_weight must be
  set."`: a task's loss weights and sample sizes take none, so leave them out for the
  task's reference), on a new run and a continuation alike; a null that is one of the field's
  values (`early_stopping_patience`: off) is taken, and on a continuation compared with the
  parent's like any value; a `null` `resume_from`, `extend_epochs` or `extend_lr` means not
  given. The same rule judges POST /training/finetune's and /training/branch's `settings`, with
  422 before any child or run directory. A setting a new run
  would not read is refused, never ignored: `warmup_steps` unless the scheduler is `cosine`
  (with cosine, `0` warms up over a tenth of the steps), `min_lr_ratio` with the scheduler
  `none`, `amp_dtype` with `use_amp` off; and `onecycle` needs a `min_lr_ratio` above 0. A
  resume or an extension changes no setting, so these rules never refuse it: a setting stated
  at its parent's value is kept, as an inherited one is. Mixed precision asked on a device
  without CUDA stays accepted: the checkpoint records the precision requested and the one in
  effect apart. A finetune stage for a new run, a ShepherdGNN setting (`conv_type`,
  `hidden_dim`, …), a finetune setting, any field it does not define, or a value its field spec
  does not take is refused with 422 before the service is reached, a value or a rule the runner
  refuses with 422, and a continuation its parent does not allow with 409, before a GPU slot or
  a run directory is taken. Task models are started with
  `POST /api/v1/training/finetune`, as the Fine-tune page starts them; its `settings` take every
  setting each chosen task reads, `frozen_parts` among them since research comparison Stage 9b
  (`graph_side`: the frozen-backbone control, below; the Fine-tune page's Graph backbone: Frozen),
  and a `model_spec` for one task only, its graph side the base's. What each child's
  process checks against its base is checked before any child starts: the spec, each child's
  hop list against the base's encoder, a stated `split_seed` against the base's. Invalid
  settings (any of these, a value or a rule across settings) answer 422, as a base start's do;
  a parent it cannot start from, one changed since it was shown, a dataset changed or a busy
  slot answer 409 (since the ops-wiring round, A2). The command
  line's `--frozen-parts graph_side` is the same setting. A checkpoint is branched with
  `POST /api/v1/training/branch`: `data_dir`, `branch_from`, `device`, `run_name` and `settings`,
  the settings to change, each on the branch list of the parent's stage and task; `{}` branches
  with every setting of the parent, a new run from its weights with a new optimizer (the command
  line's `--branch-from`). The runner's preview judges it as the training process does: a name in
  `settings` that is not a training setting, a setting the parent's stage does not read or a branch
  keeps (the freeze, the split seed, the model spec), a value or a rule across settings is refused
  with 422; a parent it cannot branch (weights only or no weights, a record or rules this build
  does not read, mixed precision that would not take effect as it did for the parent), one
  changed since it was shown (`expected_parent_sha256`) or a busy slot with 409. The process is
  bound to the parent the preview read, and the lists show what each branch changed. The Training
  page branches through the same preview and start (the Continue drawer's Branch, below).
- A failed run's **error banner** spans the page, the training job's whatever run the run view
  shows. Its headline leads with the condition by the dashboard's status mark ("✕ Training failed:
  Process exited with code 1"; PyG's slow-fallback advisory is amber, "▲ PyG native extensions
  missing: …"). Under it is the last error line the run printed ("Last error printed:
  TrainingDeviceUnavailable: --device auto requires CUDA, …"), redacted for every browser as
  the output is (no absolute server path; a path in the workspaces root by its place there, the
  run's own log keeping the whole text). Beside the run it says where the run's log is only when there is one (its
  `logs/train_….json`), else that there is none ("no run directory, so no log" for a run refused
  before it made its run directory). The last lines of its output follow
  under "Last output (N lines)": open in a window at least 1000 px tall, closed to that one line
  in a shorter one so the charts keep their room (opening or closing it holds while the banner
  shows that failed run; the next failed run's starts by the window again);
  four lines show at a time, the rest scroll in the box (in a narrow window all of them show).
  Dismiss hides the banner for this browser tab. Every notice in the run bar shows names and
  paths as text, whatever characters a workspace or run name holds. *2026-12-17 (BACKLOG 117):*
  the headline says how many epochs the run completed when its record holds a count, "✕ Training
  failed (2 of 100 epochs completed): Process exited with code 1"; it read "Training failed at
  epoch 2 of 100" for a run that failed during its third epoch. *2026-12-18 (BACKLOG 117, Codex's
  review, R1 and R2):* the count follows the pill's rule (no count from an earlier `best.pt`). A
  job whose process the server could not start says why in plain words and what to do, the
  system's own text only in the service log: "✕ Training failed: The server has too many open
  files, so training did not start. Ask the administrator to check the open-file limit, then try
  again.", and for any other cause "✕ Training failed: The server could not start the process
  for training. Ask the administrator to check the service log for the cause, then try again."
  (the start's answer says the same after "Not started: "). It said "The training process could
  not be started: " and the system's text ("[Errno 24] Too many open files"). Such a notice has no
  Details ›: the process printed nothing.

**Parameters, "for the next base run"**: every setting a new base takes, each starting at the
value the run takes without it (the reference recipe's, `src/config/recipe.py` BASE, or this
build's default where the recipe sets none). Epochs, Learning rate, Batch size, Seed, Split seed
and Device show; the rest sit under "More training settings", closed. A setting the run reads
only under another one shows only while it applies: Warmup steps with the cosine scheduler,
Final learning-rate ratio with any scheduler, Mixed precision dtype with Mixed precision on.
Early stopping patience reads "off" when it is off (the reference); a whole number turns it on. A
field's format or unit is written under it (the hop list's commas and "-1 takes all", warmup in
optimizer steps, the final learning-rate ratio's "more than 0 with onecycle"). Beside them,
"Model", closed: the architecture (GATv2, the one this build implements; a choice once there are
more), the reference spec's text fields as facts, and its input, encoder and LP head numbers and
switches to change. **Stacked** (a portrait window, or a landscape one too narrow for the two
panels side by side), **Hide** and **Show** beside the Parameters' title fold and open them, and
how they start is your choice in ⚙ Settings › Display (since 2026-11-25): **Shown**, the
default, the page scrolling; **Folded**; or **Automatic**, shown unless folding them brings more
of the run's charts into the first screen, decided once the page's first answers are drawn and
again only when the window changes (its size or the arrangement), never by what the page shows (a
run picked in "Viewing", a run starting). Until the first decision the charts' area waits
invisible in its place, a few seconds at most; past that it is shown with the Parameters as they
stand, and answers that come later change nothing, so it never jumps. Your own Hide or Show holds
until the page is loaded again. Side by side they are always shown. **Start sends what you touched**: a
field you edited is sent, even at its reference value, and recorded as yours; a field you emptied
counts as edited (select all and Backspace or Delete, a cut, a paste: every edit, even with Start
clicked straight after it), so an empty value the run needs is refused ("Neighbours per hop needs
at least 1 item(s).", "Epochs must be set.") and nothing starts, while an empty Early
stopping patience means off (the one setting here whose empty value the field spec gives a
meaning); one you did not touch is not sent, and the run fills and records it. A changed model field sends the whole spec,
checked first (its own rules, and Neighbours per hop against its layers). A line under the form
says "Set by you: Epochs 5 (reference 200)", or that nothing is set; past three settings it names
the first three, counts the rest and lists every one under its "Details ›". It names a value
Start would refuse ("Not valid: …"): a single field's value, or a combination the rules across
settings refuse (onecycle with a final learning-rate ratio of 0); when nothing you touched can
be sent it says "Set by you: nothing valid.", never what the run would take. **Reset to
reference** puts every field back and clears what you set. Task models are trained from a base
on Research › Prepare › Fine-tune, whose settings are sent the same way: when you touched them,
an emptied field included, so an emptied task setting (a loss weight or a sample size) is
refused beside Start ("Task loss weight must be set.") and nothing starts; untouched,
or after Reset to reference, the task's reference fills it. It offers what
every chosen task's run reads (since the ops-wiring round, B2): **Epochs**, **Seed** and **Graph
backbone** shown, the rest under "More settings", and under "Disease settings" (the task's
name) a task's own settings (its learning rate, sample sizes, loss weights and candidate
size), each starting at that task's reference, only while exactly one task is chosen; with
several, a line says each child takes its own task's reference. **Neighbours per hop** is
offered for any set of tasks, in a row of its own under Epochs, Seed and Graph backbone:
untouched, each child takes its task's reference; when that reference does not fit the chosen
base's encoder (the demo's two-layer base, for example), the start's own sentence is beside
the field and a pointer to it beside Start, so you can set a hop list that fits. The same
line as the Training form's says what you set, and **Reset to reference** puts every field
back where it starts for the chosen tasks and clears what you set (with several tasks, each
child then takes its own task's reference again). The base's split seed and its configuration
are facts of its summary, not fields (the whole spec under its "Details ›", each field that
differs from the reference with the reference's value): a finetune trains on its base's split
and keeps its graph side. A refusal of the start (a value, or the runner's check against the
base) is shown beside Start in the runner's words, each setting by its field's name; a value
Start would refuse (an emptied task setting) is said beside Start as you edit it too, "▲ Start
would refuse: Task loss weight must be set." (NEW-training-finetune-6); a click on Start then
turns that same line into its refusal, "✕ Not started: Task loss weight must be set.", with no
second notice beside it. Where the form is wide
enough (the deployment window) it is two columns, the base on the left and its children's
settings, Device and Run name on the right, so it fits with nothing expanded (B27-1); the job
panel's **Stop** is drawn only while a child of this page's start runs or stops (NEW-training-
finetune-7), as the Training run bar's. *2026-12-17 (BACKLOG 117, fix round 2):* a start whose
first child's process cannot start (the system refused it) is the job card's start: its first task
"✕ Failed" with why, the tasks after it "○ Cancelled"; it showed the previous start's children,
"● Completed", beside the new failed job until the next start. *2026-12-18 (Codex's review, R2):*
the why of a child whose process could not start is the failure banner's words ("The server has
too many open files, so training did not start. Ask the administrator …"), for a read-only browser
and an operator alike, never the system's text. *2026-12-18 (BACKLOG 117, R2, fix round 1):* so is
the why of a child the server refused just before its process, when its configuration file could
not be opened or its run directory could not be named, in the card and after Start's "Not
started: " alike; it said "Its configuration could not be written ([Errno 24] Too many open files:
'/tmp/…')". The system's text is in the service log. *2026-12-18 (BACKLOG 117, R2, fix round 2):*
so is the why of a child whose configuration file could not be written (it said "Its configuration
could not be written (an unexpected error, written to the service log)."), and of a start the
server refuses at the GPU lock's own check, which is the first step to fail when no file can be
opened at all: a training or Fine-tune start says the same words after "Not started: " (a test
run in its start's notice), and the children after one that ended "✕ Refused" with them; it
said "The GPU lock cannot be used: the GPU lock … cannot be checked ([Errno 24] …)". *2026-12-18
(BACKLOG 117, R2, fix round 3):* for a cause other than open files that check says "The server
could not check the GPU lock, so training did not start. Ask the administrator …", since no
process was tried. Until 2026-12-19 this was not so with the workspaces folder saved in Settings ›
Data locations: a saved settings file read again while no file could be opened failed first, and
the start was refused with "The saved settings file … cannot be read (OSError: Too many open
files)" until the file changed or the service restarted. *2026-12-19 (BACKLOG 120):* such a start
says the same words now, the children after it "✕ Refused" with them, and the next start reads
the file again (a test run, which checks its report's place first, says that this place cannot
be checked, in the same class's words and step; fix round 1). *2026-12-20 (BACKLOG 122, N3):* the
other steps before a job that the system can refuse say the same classes, each at its own stage,
for every viewer, never the system's text: a Fine-tune start's read of the dataset's
split_manifest.json ("The dataset's split_manifest.json cannot be read now (the server has too
many open files). Ask the administrator to check the open-file limit, then try again. Nothing
was started."; it said "([Errno 24] Too many open files: '<path>')", or "(OSError)" with the
dataset's fingerprint shown), a test run's start loading the code that checks it ("The server
could not load the code that checks a test run (…). …"; the start failed with the page's
unexpected error), listing its report store ("The report store … cannot be listed (…), so …")
and making its outcome's folder, and a data job's record ("A package export could not be
recorded (…), so a restart could not recover it. …") or its progress folder. A workspace whose
link cannot be resolved and a cohort version whose cohort.json cannot be read are said the same
way in every list and in a start's refusal. *2026-12-20 (BACKLOG 122, N3 fix round 3):* so are the
workspaces root's listing ("the workspaces root … cannot be listed (the server has too many open
files). Ask the administrator to check the open-file limit, then try again."; it said "(OSError:
[Errno 24] Too many open files: …)", on Datasets under real descriptor exhaustion too) and a
workspace's dataset record read ("… could not be read (…), so whether it is the record … binds
cannot be established (unverifiable). Ask the administrator …"; it said "(OSError: …)" in the
workspace list and in a test run's and an evaluation's refusal). The words are "(the server has too many open
files)", "(permission to <read, write, …> it is denied)" or "(the system could not <read, write,
…> it)", then the step: check the open-file limit, the file's permissions or the service log,
then try again. The service log has the place and the exception; once the cause is gone the next
start goes ahead, with no change to any file and no restart. A file whose content cannot be read
(a manifest that is not JSON) keeps its own words.
**Data Paths and its Save Path are gone**: the workspace
is the run bar's choice, and the dashboard no longer reads or writes
`.shepherd_training_config.json` in the server's working directory (a file left there is
ignored; whether to offer "Save as the default dataset" is an owner question). When the
parameters do not fit the window (with both accordions closed they fit at about 1850 × 960), they
scroll inside their column; the run bar never scrolls, and it is as tall as its rows. The run
view is three rows: its header (the Viewing select, the run's relation to the job and its state),
the charts, and the resources line. The charts take what the other two leave, and each of the
four plots keeps a plot area of at least 170 px: when the window is too short for that
(1536 × 760, for example), only the plots scroll, under the chart toolbar's own row; the
resources line is a row of its own under them, so nothing is ever drawn over an axis (at
1920 × 1080 and at about 1850 × 960 the four charts, their axes and labels and the resources line
all show at once). A
plot's box is sized by the layout alone, never by the canvas drawn in it, so the same window size
gives the same plots whether the page was opened there, reloaded, or came back from a narrow
window.

**Continue…** opens a drawer in place of the parameters, "Continue or branch a run", in
numbered steps. Its **Operation** comes first: **Continue** (resume a paused run, or extend a
finished one; every setting stays the checkpoint's) or **Branch** (a new run from the
checkpoint's weights with a new optimizer and schedule, below; since the ops-wiring round's B1c).
The checkpoint is one of the model records of the run bar's
workspace, bases and task models (since K6 a file without a model spec is never continued or
branched from the dashboard; the server's list: an operator control, since listing opens every
checkpoint), chosen in two steps, or the path of one of those checkpoints typed by hand, behind
the link "Type a path instead ›" beside the list's count ("Choose from the list instead ›" goes
back; the UI ledger's R-49). **1.
Run**: the runs, latest
first, from every directory under `runs/` (since K8-7b, 2026-11-08), each in at most 40
characters with one " · ", led by what tells it apart: its name, then its directory and start
time ("base-a · GATv2 2026-10-28 13:57": the directory's name, upper-cased but `gatv2`, which
reads "GATv2", a long one shortened in its middle; a location, not the model's architecture,
which its record names); an unnamed run is its start time, then its directory ("2026-10-24 16:38
· GATv2"); runs alike to the minute add the second, then their own id. **2. Checkpoint**: that run's
files, newest first, each in at most 40 characters with one " · ", saying what it is and how far
it trained: "Latest save · 195 epochs completed"; "Best LP accuracy · 21 epochs completed" for the
run's best save by the selection its files record (`callbacks.model_checkpoint`'s metric and
direction: a base's validation LP accuracy, a task model's validation pooled MRR, "Best pooled
MRR", both higher is better; files that tie all read so; never a test result, never from a file's
name); or "Top-k save · 20 epochs completed" for a file a record of its run names among the
trainer's best-k saves (by its name and the SHA-256 it was written with, never by the
`model-<epoch>-<value>.pt` pattern of its name); the epochs are the file's progress record (a file
without one says the epoch it records, "recorded epoch 194", never a count made from it), and a
file that holds weights only or cannot be read says so ("weights only", "cannot be read"). The
option's value is the file's listing key whatever its words. Choosing another run offers its
files with its latest save chosen. Under the two, a table says what the option does not: the
file, its kind in the words every page describes a model by ("Base", "Disease", or "Disease ·
frozen graph backbone" for the frozen-backbone control), what it holds, what continuing does
when its stage ended, with Continue ("not possible: it stopped early" for an early-stopped one;
a branch is a new run whatever its parent's end), the Trainer's validation figure ("LP accuracy (Trainer)
0.5000" for a base; the Trainer's, not a test result), the **Selection** its files record ("by
validation LP accuracy (Trainer), higher is better", or "not recorded" for an older file, which no
option then calls best), its model fingerprint (Copy gives all 64) and its run's directory. The
Fine-tune page's base select is this same pair, and its job card names each child's best save by
the selection its files record. Since M5-3
a typed path only finds a checkpoint that list holds, and any other file is refused without being
opened (`PLAN_TEST_RESULTS.md` D8). Under the table one line says the dataset fingerprint the
parent recorded against the workspace's current one: "● Same dataset as the run bar", or the red
✕ of a refusal when it differs, since the start refuses another dataset (with
the listed workspace it matches, or "matches no listed workspace"). **3. Check** (Check
checkpoint, a normal button, with the drawer's **Device** above it) shows what the operation
would do; beside it, with Continue, "Optional: it shows the plan. The start checks first
anyway.", since the start checks first (R-48); with Branch, "Needed to change a setting: it shows
them and the plan. Without it, the branch keeps the parent’s settings.", since the settings to
change appear only after a check. At 1850 x 960 the drawer opens with step 3 in view (NEW-training-
finetune-2). A refused check leads with
the same ✕ ("Cannot continue.", "Cannot branch."). Each setting and value is said in words, never
as the code's own form. **With Continue** the check gives the plan's sentence, naming the
drawer's fields by their labels ("… extend it at a fixed rate with Extra epochs"), and lists the
settings taken from the checkpoint, which cannot be changed when continuing (its note points to
Branch). A finished checkpoint shows **Extra epochs**; one whose rate ended at 0 in a parameter
group (a schedule that decayed to 0: the preview's `zero_rate_groups`) also shows **Extra-epoch
rate**, sent as `extend_lr` for those groups (no rate is guessed; any other checkpoint's
extension keeps the rates its plan names). **With Branch** the check is the job runner's branch
preview: "no setting changed: a new run from these weights with a new optimizer" when none
changed, else "2 settings changed: …" and each change as its parent's value → its own
("Learning rate 0.0001 → 0.0005"); under it, **Settings to change**, the settings the
parent's stage and task may change (the preview's list: never the freeze, the split seed or the
model spec), each at the parent's value, a setting read only under another one shown while it
applies, as on the parameters; the settings a branch keeps are listed in the check. Only a field
you edit is sent (emptying one is an edit), recorded as yours, so editing none starts a
same-settings branch, and the check's own fill of the fields is no edit; a value a
field does not take, a setting the parent's stage does not read and a rule across settings are
refused in the check's words, each setting named by its label as on the parameters ("Final
learning-rate ratio must be more than 0 when …"), and an edit after a check asks for the check
again (Start branch checks first). An edit never dismisses a refusal of the checkpoint itself:
the fields hide with it. Since
K8-7 (2026-11-08) a continued run inherits only the settings this version has: a setting the
parent recorded that this version no longer has (`num_workers`, the old model settings such as
`conv_type`) is neither inherited nor a reason to refuse, a parent missing a current setting is
refused, and Check checkpoint and the training process decide alike, in the same words. Since
research comparison Stage 9a (2026-11-10) new checkpoints record training rules 2, which add one
setting, `frozen_parts` (which parts of a finetune do not train: `none`, the recipe's, or
`graph_side`). A parent of rules 1 continues: one settings decode, shared by Check checkpoint and
the training process, reads it with `frozen_parts` none from what its record shows (rules 1 had
no freeze; a finetune's weight transfer records every part trainable), lists it once under
"Settings taken from this checkpoint" with that source ("none, decoded from rules 1: rules 1 had
no freeze and trained every part"), as the training log says it on a line of its own, and
records that source on the continued run's checkpoints; the parent's file is not changed. A
parent that records no rules (K4's) or rules this version does not know is refused, and so is
any other missing, contradictory or unknown setting. A continued run never changes the freeze; a
branch keeps it too. Since Stage 9b (2026-11-10) `graph_side` trains: a finetune with it keeps its
base's input module, encoder and LP head as they are (no gradient, no optimizer group, evaluation
mode for the whole run, so BatchNorm's statistics are used and never updated and dropout is off)
and trains only its patient encoder and task head, at the recipe's loss coefficients; its record
says the LP term has no trainable parameter, each part trainable or frozen, the frozen parts'
forward mode and the SHA-256 of the downstream weights it started from (two children of one base
and seed start alike). Resumed or extended it stays frozen, with the same optimizer groups
restored, and its new checkpoints record their stage's weight transfer, their parent's
unchanged, so an arm paused and resumed still names the downstream weights it started from (Models
› Results shows it in Compare and the export). The Fine-tune page offers it as Graph backbone:
Frozen, and the model lists, the Models details and the Results table name such a model "Disease ·
frozen graph backbone", a task model, never the base's score. The acceptance probe checks it in
fp32, paused and resumed (`L7.disease_frozen`); mixed precision and `torch.compile` with a freeze
are not verified by that check, and stay available. While
the drawer is open the run bar draws none of its actions (Start, Continue…, Stop) and says no
reason (R-49), and its **Run name** stays, naming the new run the drawer starts, continued or
branched (as `--run-name` and `POST /api/v1/training/branch` name one); the drawer's one closer
is **Close** in its header. **4.
Start**, the drawer's footer under its fields, holds **Continue Training** (or **Start branch**),
with the start's reason beside it, which says what stops it and what to do in the page's words,
led by what it needs (since 2026-11-24): "The parent’s dataset is not this workspace’s current
one.", "The check refuses a setting you edited. Change it, then check again.", "The checkpoint
changed since it was chosen. Refresh the list, then check it again.", "The typed path is not a
checkpoint the run list holds. …" or "The check says this checkpoint cannot be branched." (the
check says why); "A training job is running." or "The training job is stopping." while one does;
a cause with a phrase of its own is that phrase ("Needs a workspaces folder", which moves to the
run bar's notice, "GPU in use", "Operator controls only"). It is said once: a start the check refuses, a path the list does not hold included, adds
no notice of its own, and one the job runner refuses after the check (a parent changed since) says so there,
led by the red ✕ of a refusal. In a wide window the footer stays in view while the drawer's body scrolls, and after a check the body scrolls to show its answer.
A listed checkpoint is found again in the server's list. **The model fingerprint shown is the one
continued or branched from** (implemented in the root-cause round). For a listed checkpoint,
Check checkpoint and the start send the list's fingerprint; for a typed path, Check checkpoint
reads the file and shows its fingerprint, and the start sends the one shown. The job runner's
preview compares it on its read of the file, before loading it: another file is refused with
"The checkpoint changed since it was chosen. It holds … now (chosen: …)." and what to do for
where it was shown: "Refresh the list, then check it again." for a listed checkpoint (the same
option sends the list's fingerprint again until the list is read again; a Refresh that finds
another file under the chosen option shows its details and fingerprint and clears the check, so
the start sends the fingerprint shown), "Click Check checkpoint to read the file there now." for
a typed path. The job runner then gives the
training process the digest of the parent it decided on (`train_model.py
--expect-resume-sha256`, always, for every continued run; `--expect-parent-sha256` for a
branch): the run's placement under the
parent's architecture and its settings come from that read, and a file replaced after the start
is refused by the process before it is loaded (`train_model: refused: The checkpoint changed
since it was chosen; choose it again. …`, exit 1, no run directory; Continue… lists the
checkpoints again when it opens). The API takes the parent's digest as an
optional query parameter too, `expected_parent_sha256=<64 hex digits>` beside `resume_from`
(409 when it is not the file's, 422 when malformed); without it the process is still bound to
the parent the runner read. The job runner and the training process still check everything
else at start. Check checkpoint names the listed file it read ("Checked gatv2/<run>/<file> from
the run list"; a typed path's check gives its path and fingerprint), and a matching dataset is said
once, as "● Same dataset as the run bar" (the fingerprint is the run bar's). Either operation
trains in a run directory of its own. The drawer has
its own **Device** (auto, cuda or cpu), which starts from the
parameters' Device each time it opens and is what Check checkpoint and the start use. On a host
with no CUDA device every Device field (the parameters', the drawer's, Fine-tune's) says so under
its label, "No CUDA device here: auto and cuda are refused. Choose cpu.", and the refusal itself,
from Check checkpoint or any start, is said in the page's words: "Device auto needs CUDA, which
is not available here; choose cpu for development. Nothing was started." (the training process's
own sentence names its `--device` flag; R-32).
When the run bar's dataset changes while the drawer is open (by hand, with Datasets'
"Use for training ›", or to follow a training job started on another dataset), the list
becomes that workspace's runs, read again the same way.

**The run view** is three rows: its header, the charts and the resources line. Its **Viewing**
select lists the run bar's workspace's runs, latest first (listed again every 10 seconds while the
page is open, so a run started from the CLI appears once it writes its first checkpoint), each
named as the Run select names a run ("ui-live-stop-02 · GATv2 2026-10-24 17:39"); the option's
value is the run's full id, so the words never change which run is read. Choosing one shows that
run's curves and Export CSV, and nothing else changes: the run bar, its status pill, its phrase,
its actions and a failed job's banner always show the training job. Without a choice, the
view follows the run the job runner started last or, before one since the server started, the
workspace's latest run; a choice holds while the run bar shows the workspace it was made for and
no job has started since (a new job is shown as it starts; another workspace shown in between does
not end it, and back on its workspace the choice is shown again). Beside the select, the header
says how the run viewed stands to
the job ("the running job", "the last job", "a past run, while another runs", "the latest run",
"a past run"); how the dataset the run used, read from its checkpoint, stands to the run bar's
("● same dataset as the run bar", amber "▲ not the selected dataset", "dataset recorded at the
first checkpoint" while it runs without one yet, or "dataset not recorded (no checkpoint)" once
it has ended without one); while Continue… is open with a listed checkpoint chosen, whether this
is "the run continued from" or "not the run continued from" ("branched from" with Branch; the
curves are the run viewed's,
whatever the drawer chose); and the run's state in a few words, with at most one " · ": "195 of
1000 epochs completed · can be continued", "Finished · 5000 of 5000 epochs completed. To train
further, use Continue…" (without its last sentence while the Continue drawer is open), "Stopped
early (…) · 40 of 60 epochs completed. It cannot be continued.", "Running · epoch 12 of 100"
(said only of the job's own run), or "No checkpoint saved, so nothing can be continued" (a run
that kept only another file, a `best.pt` say, is read from that file, and the line names it
first, since it is that file's state, not the run's end: "best.pt: 2 of 4 epochs completed · can
be continued"); a run that has no run
directory (refused before it made its run directory) says so, with no checkpoint, no log and
nothing to chart. *2026-12-17 (BACKLOG 117):* "Running · epoch 12 of 100" is the epoch in
progress (it read the last one completed); for a read-only browser the job's own run, once ended
stopped or failed, reads "Stopped · 2 of 100 epochs completed" or "Failed · 2 of 100 epochs
completed" (it read "epoch 2 of 100"), a completed one "Completed · epoch 60 of 60" as before.
*2026-12-17 (BACKLOG 117, fix round 2):* one that completed no epoch reads "Stopped." or
"Failed." before "Checkpoint details are an operator control" (it lost the word).
*2026-12-18 (BACKLOG 117, Codex's review, R1):* so does one whose history is gone and that kept
only an earlier file (it read "Failed · 2 of 100 epochs completed" from a `best.pt` saved at
epoch 2 of a run that completed 4); the operator's line names that file with its own epoch, as
above.
**Details ›** holds what is read less often: the run's folder (relative to the
workspaces root), its checkpoint and its log by their place in that folder (the newest
checkpoint while it runs), the checkpoint's model fingerprint (12 hex digits; Copy gives all 64),
and the dataset it used: "same as the run bar" when it is, else its fingerprint with Copy; its
workspace when it is not the run bar's.
Below the header, one figure of four charts sharing the epoch axis, labelled once under them
("Epoch (shared axis)"): 2 × 2 side by side, and stacked 2 × 2
from 960 px of the figure's own width, one column below: Loss (train, and validation dashed: a logged `val_loss` or
`val_lp_loss`, whatever the run), the run's validation figure and its companions, and the
learning rate on a log axis ("Learning rate (log scale)"; a 0 or a missing value is a gap). A
chart of one series has no legend key, and its title names the series: a run that logs only its
training loss draws "Loss (train)". The middle two follow what the run
logged: a base charts LP accuracy, then ROC-AUC and AP; a task model pooled MRR, then pooled
top-k. A log whose validation holds only its loss says so under the first of them ("This run
logs only its loss: the Loss chart draws it."). A log whose validation entries hold neither
figure nor its loss alone (a file without a model spec, say) draws no series there, under the titles "No other figure charted: Export CSV has every logged
figure" and "No further figure charted" (since K8-7b, 2026-11-08; its MRR and Hits@K charts are
gone), and its Loss and learning-rate charts are drawn as for any run. Each plot keeps a plot
area of at least 170 px: at 1850 × 960 the four fit with their axes; a smaller window scrolls
the plots under the chart toolbar, which is a row of its own and never covers a plot. When the
run drawn cannot get its newer epochs (the series request still failing after the page's
retries, about a minute), its curves stay and the toolbar says "▲ Newer epochs could not be
loaded: reload the page to try again.". An empty chart says its own line in place of its plot ("Drawn once the run logs its first
validation." while the running job has not validated yet; "This run logged no validation." for a
run that ended without one; "Not recorded in this run's log." for a figure the log does not
hold), and a figure with nothing to draw says what will appear and what to do: "No run in this
workspace yet: its curves appear here after its first epoch. Start one with ▸ Start." (to a
read-only browser, "… An operator starts one with ▸ Start."),
"No epoch logged yet: the curves appear here when the run's first epoch ends.", "This run logged
no epoch, so it has no curves: choose another run in Viewing.", or that the run has no run
directory, or is no longer listed. Under it, the resources line (GPU and memory).

- **Zoom and pan**: the wheel over a chart zooms around the pointer; over the epoch axis it zooms
  only the epochs (the four charts follow), over a value axis only that chart's values. Drag pans;
  a double-click or **Reset view** fits the data again; + and − zoom. With a chart focused: + − x
  X y Y, the arrows, 0 and End. The view stays while new epochs arrive, across page switches and a
  reload in the same browser tab (for the last 20 runs shown); a run not shown before fits its
  data, its epochs and every chart's values. The epoch axis counts whole epochs. While zoomed,
  "N new epochs →" jumps to the latest at the same width. The epoch axis never starts below
  epoch 0: a view that would (a zoom out, a pan, a view kept from before) is moved right with its
  width kept; a value axis has no such bound. The wheel zooms in a narrow window too; over
  anything but a chart's plot or axes it scrolls the page, and in a narrow window a touch on a
  chart scrolls the page. The gestures are listed in the ⓘ beside Reset view, not kept on the
  toolbar.
- **Export CSV** saves the metrics log of the run viewed (epoch, split and each logged value) from
  the browser as `training_metrics_<architecture>_<run>.csv`.
- The charts read the run's metrics log through the page's own server function, for a run the
  server lists (never a path), and only when it has new rows. The page is read again every 1.5 s
  while it is shown, and not at all on another page. The chart library is uPlot 1.6.32, served by
  the dashboard itself (`src/webui/static/vendor/uplot-1.6.32/`, MIT); nothing comes from a CDN.
- While another run's charts load, the figure says "Charts loading…" instead of showing the
  previous run's charts under the new run's name, and an answer that arrives after the selection
  changed is never drawn. If the charts of the run asked for cannot be read (the server
  unreachable, or an error), the figure says "The charts could not be loaded. Trying again…" and
  asks again every 3 s, up to 20 times; a run already drawn keeps its charts while its newer
  epochs are asked for again.

**A read-only browser** sees the same page with every action dimmed and the phrase "Operator
controls only" beside them, which opens D8's reason, and no checkpoint is opened for it: the run header's tag says "dataset not shown · operator control",
its state gives only the run's state, and the parent list is not shown. The Viewing select, the
metrics, the charts and the dataset records are read for it as for an operator.

### Research › Evaluate › Test

The page for the flow of §4.9: import a cohort version, measure a model on a data version of
any kind (a supplied cohort, a KG edge set or a generated split), keep its report and register
it. Three panels:

- **Data** (since research comparison Stage 7; "Cohort" before). The workspace (the server's
  list, by name; the chosen one's dataset fingerprint shown under it, as on Datasets) and the
  **Data version** (the list of the Results registry, §4.12), by kind and role, each option its
  label first with one " · ": supplied cohorts first ("label · role R"; its ranked-eligible count
  is the chosen version's details), then KG edge sets ("kg-test · KG edge set (test)"), then
  generated splits ("gen-val · Generated split (val)"); a long label is shortened in its middle,
  the option's value its full label. The chosen version shows its counts (a supplied
  cohort's cases; a KG edge set's pairs and edges; a generated split's patients,
  diseases and fixture rows, each with the unit its manifest records under **Counts and units**;
  a version's kind and role are its option's, not repeated, a supplied cohort's role in a row of
  its own only where a long role had to be shortened in its option), its
  version digest and whether it was mapped against this workspace's graph ("● Bound to this
  graph", or "▲ Mapped against another graph" with its refusal beside the version, "✕ Not
  measured on this workspace: …", which Start's reason points to; never in the option; since
  the ops-wiring round's B3). With no KG
  edge set in the registry, a line under it names the command that imports one on the machine (the
  importer's `--kind kg_edges` with `--from-checkpoint`, §4.9); the page's Import makes supplied
  cohorts only. *(2026-11-29, on `claude/datasets-pipeline`: that line and Test's own Import are
  gone; **Import a version…**, under the Data version, opens Datasets › Evaluation data on this
  workspace, where every kind is imported, and its **Back to Test ›** brings the version back.)*
- **Run.** The model, chosen as **Run → Checkpoint** (since the ops-wiring round's B3; one select
  of every checkpoint before, each option up to 91 characters): the two cascading selects
  Training's Continue… and Fine-tune use, the runs latest first by their name or start time, the
  chosen run's checkpoints by what the file is and how far it trained ("Latest save · 6 epochs
  completed", "Best pooled MRR · 4 epochs completed"), each option at most 40 characters, its
  value the listing's key. Choosing a run chooses its latest save; nothing is chosen until you
  pick a run, unless the workspace lists one checkpoint only and it can be tested, which is
  chosen already (as the model list chooses a lone candidate). Under them, the chosen model's
  details: what its record says it is (Base,
  Disease, "Disease · frozen graph backbone" for the frozen-backbone control, "Record not
  readable"), its file, the Trainer's validation figure, its model fingerprint (12 hex digits,
  Copy) and its dataset by its relation to the workspace ("the selected workspace's current
  dataset", or which one it is). Listing them opens every checkpoint, so it is an operator
  control: a read-only browser is not shown it (the line above Run says why, with ↻ locked),
  and the page lists them once per workspace (↻ reads the list again). Then **Measurement** (since K8-6a), the protocol the run passes as
  `--mode <protocol>` (§4.9): the options are the protocols this build implements whose needs
  the chosen model's listed capabilities meet and that measure the chosen version's kind (since
  research comparison Stage 7): a task head's measurement of a finetuned model (Disease, Gene or
  Patients-like-me) on a supplied cohort or a generated split, and KG link prediction for a base
  and every finetune on a KG edge set. So a finetune on a supplied cohort is offered its task's
  measurement alone, chosen already, and on a KG edge set KG link prediction alone; a base on a
  supplied cohort is offered none, and Start says which measurements take it and what they
  measure. With no version chosen, every measurement the model's capabilities meet is listed. A
  single option is chosen already; of several, none is until you choose one; with none, Start
  says why. One Start runs one measurement: measure the model by another protocol with another
  Start, one GPU job at a time. A file whose record cannot be read offers none either, and Start is off
  with the record's own reason ("Record not readable (written before the model spec: not
  readable by this build; start a new run): not measured here. Choose a model with a readable
  record" for a file without a model spec; since K8-7b, 2026-11-08). Like the model, it is an
  operator control. Mode C and Mode D are not
  protocols, so no page or command runs them. Then the **R10 evidence**, chosen by the runner once
  by the chosen version's kind (since research comparison Stage 7): for a supplied cohort, the
  directories the run will look in (the selected workspace, and
  the training evidence folders, §4.12), and a refused setting in red with ✕ and "Refused:" and
  its reason, which turns Start off; for a KG edge set or a generated split, "Not applicable"
  in grey with ○ and why (R10 is a supplied cohort's), and the run is given no evidence
  directory whatever the setting says. Then **Register when the run ends** (the act is one,
  Register: Result's **Register this report** registers a kept report afterwards),
  **Deterministic execution**, and the batch size and device the server fixes (the measurement's
  default; `SHEPHERD_DEVICE`), each with its own ⓘ.
  **Start test** starts the real `measure_scorer.py` through the job runner (§4.11), with the
  workspace, version and checkpoint the server finds again in its lists, and **the full model
  fingerprint and version digest the page showed as the expected ones**: the run refuses before
  measuring when the file or the version it reads holds other bytes. Start says why it is off,
  beside it: first a server with no usable GPU, by the phrase "No usable GPU here" (its bubble:
  "This server has no usable GPU, so tests and model loads cannot run here.", the development
  route only in its Ref line; *2026-12-01, BACKLOG 84*), then what holds the GPU, by the phrase
  "GPU in use" as Training's and Fine-tune's starts say it (it opens the GPU chip's reason: the
  holder, and where to stop this service's inference when a model served on CUDA holds it; since
  2026-11-24), since no choice enables it while either lasts, then a choice missing or another graph, in the page's words led by what it
  needs; with the workspace's checkpoints listed and none chosen, "Choose the run, then the
  checkpoint to test.", the one place the page asks for that choice. A measurement's refusal
  names it by its words, its protocol name only in a trailing "Ref:" ("…which the
  patients-like-me measurement needs. Import a source that lists causal_genes. Ref:
  patients_like_me."). The job's title row shows its state (Running, Completed, Failed in red,
  Cancelled in grey: never green for a failed or cancelled run) and the elapsed time or its end
  time; with no test run since the server started it is one muted line, "No test run since the
  server started.", and there is no job card. **Cancel**, beside the state while a run is busy
  and not drawn otherwise, stops the test run only, never a training job. *(2026-11-29, on
`claude/datasets-pipeline`: it carries the job id of the run its card shows, so a Cancel that
arrives after that run ended never reaches a run started since, and with no run shown nothing is
cancelled.)* The job card, headed
  "Latest test run", says first what an ended run left ("Its report was kept: Result shows it
  and its registration.", or "No report kept"; a failed run's first error line), then what the
  run was given as one list, a row each (its version and its model by their own fingerprints,
  whatever is chosen now; its measurement in its report's words; its start in UTC, as the report
  rows name runs), and one **Details ›** with the rest: its workspace, Register, Deterministic
  algorithms, Device and R10 evidence, what the runner read from disk as the run ended (its
  sentence, paths redacted; "No report was published …" when the run wrote no outcome file;
  after a cancel, what was left), its exit status and the last 12 lines of its output (a
  patient id a measurement refusal names is left out, D7). The card never says a registration:
  it is Result's alone, read from the ledger now, so a report registered afterwards with
  Register this report reads so there and nowhere reads "Not registered". On a wide screen Start, its reason
  and the job's title row stay at the panel's foot, under its one scroll region, whatever the
  job; the card follows the choices in that region. Narrow, the choices, the card, Start and the
  title row follow one another. While the page is shown it reads the job every 5 seconds; the report of a run that has
  just ended is selected, once for that run. A choice made while the page reads the version's
  store again (after the job changed, an act or an import) applies once that read has ended;
  the read never undoes it, and of several choices made meanwhile the last one stays.
- **Result.** At its top (since the ops-wiring round's B3; in Data before), the version's report
  store as a compact table, **Reports**, newest first, one row per run directory, selected by a
  click or Enter: **Report** (when it ran; the time to the second, then the run id's last part,
  where two would read alike), **Model** ("the selected model" for the checkpoint chosen in Run,
  another listed file by what it is, "Disease · frozen graph backbone" for the frozen control,
  then its run and its file in the words of its Run and Checkpoint options, so two files of one
  run never read alike; weights not listed by their 12 hex digits), **Measurement** (its
  record's mode in words, "Disease task", the running row's in the same words) and **State**
  (registered #N, not registered, no report kept, runs differ, comparison incomplete; amber
  with ▲ only when the group records deterministic algorithms on). A test running now is the
  top row, and the last test run on
  this server that ended with nothing in the store (cancelled before its run directory, or
  failed) stays a row until the next start or a restart. The newest 8 reports are listed, and
  the selected one; **Show all N reports** lists the rest (this browser tab keeps the choice).
  For an operator, each row's registration is checked in the ledger beside the listed
  checkpoint, in the workspace shown, that holds the weights it measured, so a report left to
  register reads "not registered" whichever row is selected; one whose checkpoint is listed
  only in another workspace says "registration not checked" until it is selected. Under the
  table, in the panel's one scroll region, the selected report as the record the ledger would
  hold. What it is of is said by its relation to what is chosen now: its dataset as "the
  selected workspace's dataset record" (a report records the dataset record it measured, never
  the workspace it read, so any other listed workspace holding that record is named under it,
  "demo-copy holds the same record; the report does not record which workspace was read"),
  "the selected model", "the selected version", and in full when it is not (what its model is,
  its run, its file and its fingerprint, its version's label, role and fingerprint, the listed
  workspaces holding the dataset record it measured and its origin), so a past result keeps its
  own identity after another checkpoint or version is chosen; its run id, which names the
  model's fingerprint again, is one click away. Then, by one display for every
  mode (since K8-6e.2): a task's tiles (each named without the task, which the label above them
  says once, their values on one line however a name wraps) and figures in words; a report of a
  mode this version does not describe, a kept
  Mode C or Mode D report included, under "Mode <mode> (a measurement mode this version does not
  describe)", with one "Recorded metrics" row listing every metric by its recorded name and
  value; coverage (its source cases and exclusions said once on the screen: by Data for the
  selected version, here for another), each relation a
  row of its own by its full name, R10 in words (*unverifiable* is never a 0), the environment,
  and whether it is registered, said there once (no "Report kept" chip above it); one
  **Details ›** holds its run id, the score semantics exactly as recorded, the device,
  deterministic algorithms, the native build and, for a described measurement, every metric as
  recorded ("Recorded metrics (N)"). For an operator, its registration is checked in the
  ledger beside the listed checkpoint holding the weights it measured. Since research comparison Stage 8b the report is read by the one reader the results
  service and Models read with (its data kind's result view, registered or not): a KG edge set's
  exposure and a generated split's generation are said in the same lines as on Models, and a
  record the reader cannot read is shown with its reason (the field named, never its value),
  not as a result. When a record names this run with other bytes (the report was replaced after it
  was registered), or that ledger cannot tell, the Result gives the registration's reason.
  **Register this report** registers a kept report of any kind (a supplied cohort's, a KG
  edge set's or a generated split's) through the one registration function (§4.9): the server finds the report in the version's store, checks that its bytes
  are the ones shown, finds where its ledger goes from its own checkpoint list (the listed file
  holding the weights, by full digest, never the path the report records: the file the run read
  when it is listed with those weights, which is where the list looks, else another listed copy
  in the workspace the run measured, else one in the workspace shown) and registers it. A
  checkpoint moved since the run is not found that way; the page says so, and
  `scripts/record_evaluation.py` on the machine remains. A kept Mode D report registers the
  same way, under its own mode; the same run again says it is already registered, with nothing
  written (§4.9). **Register is on for any kept report of this run the page can confirm**
  (policy rev 16, since K8-6r.2). It is off only for a read-only request, a run that kept no
  report, this run already registered, or this run's own report not built (its own reason) or
  not read by the listing. When the store cannot be listed, it says so and points to
  `record_evaluation.py --report …`. Another run, a group whose runs differ and an unreadable
  report elsewhere never turn it off. When the runs of the report's group differ, or their
  comparison is incomplete, the page describes it and lists **investigation notes** (who, when,
  what; Add note), kept with the group's reports. A note records what was found and changes
  nothing. The registration's message carries the group note and the historical note.
  On a wide screen the note form (Who, What was found, Add note) stays at the panel's foot,
  above Register, so it is in view however long the report or the note (What was found grows
  to four lines, then scrolls inside itself).
  When the notes file cannot be read, the page says so (a note may be missing), never "no
  note is kept".

*2026-11-29, the Datasets round, on `claude/datasets-pipeline`, not merged into `main`: the drawer
this paragraph describes is retired there (N01). Test's **Import a version…** opens Datasets ›
Evaluation data on Test's workspace, where the same preview and import run for every kind, and a
supplied cohort's case file comes from the Import folder or from this computer (§4.14, "Datasets:
Workspaces, Sources and Evaluation data"). The paragraph stays as the record of `main`. 2026-12-02:
the case file comes from the Import folder only, the browser upload retired.*
**Import a new version…** opens a drawer over Run and Result: the file in the intake directory
(the Import folder, §4.12: its `*.json` files by name, size and modification time; one that
is a link leaving the directory is listed and not offered; nothing is uploaded from the
browser), the version label, the role (the version's declared purpose, for example mygene2,
research_selection or institutional_acceptance) and the lost-terms
policy. **Preview** runs the importer in the service, on the CPU (it reads the workspace's
graph), and writes nothing. The preview shows the counts, the exclusion reasons and their
counts, the unmappable terms with how many cases list each, and what the version binds; **case
ids are not sent to the browser** (the command-line preview on the machine lists them, and the
committed version records them). A file that does not fit `shepherd-cases/1` is refused with its
problems listed by case index (at most 10), never by case id; the command-line preview
(`scripts/import_cohort.py`) lists each one with its case id. **Commit as version …**
prepares again from the same inputs and commits under the preview id shown: a form changed
since the preview, or a source or graph changed since, is refused. One preview or commit runs
at a time; after a commit the drawer closes and the new version is chosen. Side by side the
drawer lies over Run and Result inside the page; stacked (a window no wider than tall, or too
narrow for side by side: the layout rule under Navigation), it is an overlay at the window's right edge. Either way it
scrolls inside, and when it opens the keyboard focus moves to its title.

A **read-only browser** sees the versions, their reports and states, the job and the results:
every control (the note's Who and What fields too) is dimmed with the phrase "Operator controls
only" beside it, which opens D8's reason, and the checkpoint list is not shown. Every control checks its own request in the
backend (§4.13). No absolute server path is shown: a path under the registry, the workspaces
root, the intake directory, an evidence directory or the repository is written under its name
(`<registry>/versions/…`), any other as "a server path".

### Research › Evaluate › Models

The research view of the same model list the Diagnosis tab's "Change model…" uses, over the
checkpoints the server lists for one workspace (choose the **Workspace**; since K6 **Task**
narrows the list: All, Base, Disease, Gene or Patients-like-me; History, and the "history" record
it chose, went in K8-7b, 2026-11-08, so a file whose record cannot be read is listed under All
only). The workspace select's options are the names; under it, the chosen workspace's dataset
identity is said once (build time, dataset fingerprint, `synthetic`, the record's state), so a
long workspace name that the select cuts never hides it.
Every run is shown, newest first, from every directory under the workspace's `runs/` whatever
its name (since K8-7b), as **the run tree** the Diagnosis tab's drawer draws too (since the
ops-wiring and UI round's T05):

- **each run is a row of its own**, named first in the words every page names a run by (its
  name, then its directory's layout, "GATv2" for `gatv2`, a location, not the architecture, which
  the record names, and its start time: "smoke-ft · GATv2 2026-10-17 09:15"; an unnamed run its
  start time first), then what its files are (Base, Disease, Gene, Patients-like-me, "Record not
  readable" or "Record unknown"; a file without a model spec is "Record not readable", with
  "written before the model spec: not readable by this build; start a new run"), its operation
  in words (New run, Branch, Extend, "Fine-tune, full", "Fine-tune, frozen" or "Fine-tune, partly
  frozen"), epochs completed and how many files it saved. Its ▸ button, or a click on its row,
  folds and unfolds its files; the latest runs are open and older ones come after "Show older
  runs (n)";
- **each file is a row under its run**, by what it is ("Latest save", "Best pooled MRR", a top-k
  save) and how far it trained ("6 epochs completed", or "recorded epoch 5" for an older file),
  with its model fingerprint (12 hex digits of the checkpoint's SHA-256). The dataset is said once,
  under the workspace select: a file trained on another dataset than the workspace's current one
  says "▲ Another dataset" in its row (`synthetic` in amber where a listed synthetic workspace
  holds it), one that records none "○ Dataset not recorded". **In use (Diagnosis)** marks the file
  being served (matched by its full model fingerprint);
- **Search** finds a run by its name or a file by its model fingerprint's first hex digits; a
  selection the search leaves out is said outside the list, with Clear search;
- a file that cannot be read stays a greyed row with its state and why ("Metadata not readable:
  the file cannot be read as a checkpoint; cannot be loaded", or "Not read" for an entry never
  opened). It is chosen like any other row (since the ops-wiring and UI round): its details say
  the reason whole, with the loader's reference, and Load stays off, its state beside it.

The Trainer's validation figure (the metric training selects by, on the val samples) and the
recorded results are the selected file's details (below), never a column of the list, and the
Trainer's figure never shares a place with a test result.

**Listing opens every checkpoint of the workspace**, so the list is an operator control (§4.13).
Since M5-3 the server reads each checkpoint file once and again only when it changes (its
device, inode, size, modification and change times), so opening the list again, or the re-read
after a Load, opens no unchanged file; a load, a start or a measurement still checks the bytes it
uses against the digest shown.
A read-only browser gets no list: the page says why, naming the three conditions (deployment
mode M1, a request on this machine's loopback, here or through an SSH forward, and no forwarding
header), and shows instead **Recorded results of the model in use**, read from the ledger
beside the served checkpoint by its model fingerprint, opening no checkpoint. Each record's
regime (device, deterministic on or off) is the one the record holds, as an operator sees it
(`GET /api/v1/evaluations/loaded-model` carries each record's `deterministic_algorithms` for
this; a CPU record's environment class alone does not say it). There are no Trainer validation
figures and no Load there.

**Order: Newest first | By family.** By family (since K6; a family graph since the
stage-lineage round of 2026-11-21, the table it drew before is gone) draws each family's runs as
nodes joined by lines: each run under the run of the exact parent file its files record (matched
by SHA-256, never guessed from names or times), however deep, left to right where the list's
region holds the graph and top to bottom where it does not (decided again when the window or the
text size changes, never by a fold or a pick: a branch unfolded past the region is scrolled to
sideways in the region). A node says the run's name, its task
and operation in words, its saved files and how far it trained, and, where its parent run holds
several files, which one it came from ("from Best LP accuracy"); a task's base kept for a task
filter says "Parent of a shown run". A node with child runs shows its arrow while the pointer is
over it or the keyboard focus is in it (always on a touch screen): the arrow folds or unfolds the
runs under it (folding hides every run under it; unfolding shows its direct children) and
selects or loads nothing. Each family shows its root and its direct children at first, and the
branch holding the selection or the model in use; a search unfolds what it finds while it is
shown, and clearing it brings your own folds back. Clicking a node's body (or Enter or Space on
it) selects that run, as choosing it in a Run select does: the file already selected stays when it
is one of the run's, else its latest save; the details beside the graph (below it when the page
stacks) show it, nothing is loaded (Load still asks), and the graph does not move under the
pointer (since the stage-lineage
round's second pass, 2026-11-21; its first pass showed the run in a panel under the graph). The
run holding the selected model is the one highlighted. A parent in another workspace or not
listed hangs above its run as a boundary ("Parent in workspace …", "▲ Parent unavailable", the
reason in the selected file's details, a long one whole under its Details ›), and files with no
readable model record are listed under
"Not in a family". A selected model in a folded branch
is said on the folded node ("Selected model in this folded branch") and above the graph, with
"Show it". The detail names the exact parent file ("Parent: Best
LP accuracy · 86 epochs completed, of run demo-base · GATv2 2026-11-16 20:43", then its 12 hex
digits with the whole fingerprint one Copy away, "listed here"). Two files of one run are one
run, never two operations. No order ranks a model by a test score: ordering by test score
retired in K8-6d, with its role setting, its Mode C rule and its one record per checkpoint. Every
record stays readable in the detail below, and no model is ever chosen automatically by its test
score.

**Selecting a row** shows its details as one list (since the ops-wiring round's B3): its model
fingerprint (12 hex digits, Copy), its file (the title names its run, which two files of one run
share; By family, where the list shows several saved files of its run, those it shows (a Task
filter or a search may show fewer) are listed under "Saved files", each as the Checkpoint select
names it, the one shown saying "(selected)", another one in use for diagnosis marked "In use
(Diagnosis)", and a click on another selecting it, since Newest first names them in its rows and
the graph does not), its dataset by its
relation to the workspace ("the selected workspace's current dataset", or which one it is), what
it is, its operation, parent, family, encoder and relation to the reference recipe, the Trainer's
validation figure as a row (never a box of its own), and under **Details ›** its run directory,
its whole fingerprint and its parent's whole fingerprint (and why the parent is unavailable, where
the Parent row shortens it); any warning, with ▲; and three segments:

- **Recorded results** ("Recorded test results" until research comparison Stage 6): every
  record the ledger holds for these weights, of any data kind and role, grouped by measurement
  mode in the order first shown, each mode's label (and a task's note) once above its records
  (one display for every mode since K8-6e.2). **Each record is drawn as the Test page draws a kept
  report, by the one record rendering** (since the ops-wiring and UI round; before it, Models
  drew a table row whose detail chained about 24 metrics and "Environment: … · Dataset: … ·
  Registered …" with " · "): a heading with its data version (label, then its role, or a KG edge
  set's or a generated split's kind and role, and the version fingerprint) and `registered #N`,
  or `runs differ #N` with "runs under these conditions differ" and what differs (neutral; amber
  with ▲ and "— investigate" only when the group records deterministic algorithms on, so its
  runs were expected to agree), or "comparison incomplete" (never shown as agreeing), with the
  group's investigation notes as the Test page lists them (who, when and what; "The
  investigation notes cannot all be read …" when they cannot, never "no note is kept"; since the
  same round). Then a task's answer as four figures (pooled MRR, two cut-offs and coverage, each
  named without the task, which the group's label says once, to four decimals, with what it is
  over, their values on one line), and its rows, one fact each, never a chain: its
  coverage (what it counted, then the source cases and import exclusions under it); a task's
  other figures (the conservative pooled MRR with what it counts, each cut-off family as one row
  by k, the macro and best-positive MRR); a KG link prediction's metrics under their plain names
  ("Accuracy (raw > 0)", "ROC-AUC", "Average precision", "Loss (the LP head's hinge)"), each to
  four decimals with its unit and denominator said once under it, or "Not computable"; any other
  mode's every metric as recorded in one row (a kept Mode C or Mode D record included); the relations, each a row by its full name ("Model trained on
  this graph (R3) ● Verified"); a supplied cohort's R10 as its table (*unverifiable* is a reason,
  never 0), or a KG edge set's exposure and its source, or a generated split's generation; a KG
  edge set's or a generated split's counts with their units one click away; the environment;
  and the registration (when, from which run, its report; "not recorded" for a record written
  before each run had its own record, the reports merged into it and a possible overlap with a
  named run). One **Details ›** under them holds how it was computed and ran: the score
  semantics exactly as recorded, the device, deterministic algorithms on or off, the native
  build and, for a task or a KG link prediction, every metric as recorded ("Recorded metrics
  (N)"), unrounded, as every export keeps it. **The dataset is said once, by its relation**: "Every
  record below measured the selected workspace's dataset." where it is the workspace's (whose
  origin the line under the workspace select says), once above the records where they share
  another origin, and per record only where their origins differ. Every record is shown; none is
  hidden or ordered out by these descriptions. A record for these weights that cannot be read as
  a result (since K8-6e.1) is never shown or counted as one: under the records, "▲ 1 record for
  these weights cannot be read as a result; it is kept as written." and a small table, Index ·
  Registration · Report · Reason (a sequence or report digest it does not carry readably reads
  "not readable"); the segment then reads "Recorded results · 3 (1 not readable)". With no record
  the segment says its state on one line with **Details ›** and gives one action, naming no file
  (since 2026-11-24): "○ No recorded result yet" (or "No recorded result for these weights" when
  the results beside this checkpoint are of other weights), then "Test this model ›", which opens
  the Test page with this workspace and checkpoint chosen. Its Details holds the why (none is
  registered beside this checkpoint, which does not mean these weights were never evaluated: a
  result registered beside another copy of them is not shown here) and the next step ("Start a
  test of it with Register when the run ends checked. Its result then appears here."). The
  read-only view says in view that recording a result is an operator control, with no action. A
  segment with nothing to count shows no "· 0". The read-only view lists the same items, from the route, the
  group's notes included (`contest.notes`, `contest.notes_readable` in its answer);
- **Usage history**: the entries that name this checkpoint in every listed cohort version's
  usage history, newest first: test runs and registrations, and any model load kept from before
  K8-6d, shown as recorded ("ordered by" its metric's name, and its scoring semantics). A test
  run reads a task's first figure over its ranked cases, or another mode's label and case count,
  then how it ran, then every metric it records behind "Recorded metrics (N)" ("no metric
  recorded" when it records none). An entry written before the usage history recorded a mode
  reads "Measurement mode not recorded" (since K8-6e.2; before it, Mode C);
- **Results** (since research comparison Stage 8b): every result of **This family** (the
  selected model's family, in this workspace) or **This workspace** (each result found in it: a
  listed checkpoint of its model, or a ledger holding its record), read by the one results
  service (the rows `scripts/export_results.py` exports) when the segment is opened, and again
  with **↻ Read again**. A result found in no listed workspace (a kept report no listed ledger
  registered, whose weights are not listed now: moved, or a `last.pt` saved over) is listed
  under This workspace too, its model "Unknown" with why, and the line over the tables counts
  such results in either scope, so none is hidden. **Protocol**, **Data kind**, **Role** and
  **Environment** filter them, each offering the values the scope holds (a field without a
  value offers none). One table per protocol, newest first by run time
  (the service's listing order, so nothing is ranked; nothing is ordered by a metric, and a
  default order for task records stays the owner's open item, BACKLOG 63). Each row: the
  result's name (its run's time and its report's 12 hex digits; where two would read alike, as
  two runs of one model in a minute with byte-equal reports do, the time to the second and then
  the run id's own last part; its Compare option and column head say the same name), the
  model (fingerprint and kind; its family under This workspace), the data
  (label, kind and role), the metrics as a record of that protocol shows them (a task's two
  figures; a KG link prediction's every metric in a column under its plain name, such as
  "ROC-AUC", to four decimals, each metric's unit said once under the table; unrounded where its
  condition group's runs differ on them; any other protocol's every metric as recorded), the state (report kept, or "Report not available (ledger record
  only)"; registered, not registered or merged; ▲ report bytes that differ elsewhere; how its
  condition group compares), the exposure where its record holds one (a KG edge set's reading,
  a supplied cohort's R10 one click away; a generated split's is its allocation's, not
  compared) and the environment. Every item that could not be read is listed under the tables
  with its reason, whatever the scope and filters. **Compare** puts the first five of the
  **Chosen results** side by side, one column each headed by its name and protocol,
  **Differences only** on by default, the key groups first: the result, the model (stage, task, operation, parent,
  family, encoder, relation to the reference recipe, capabilities and every spec value; the
  stage, the encoder's kind and the task once, in the model's own rows, not again under the spec,
  the capabilities or the training settings), the recorded and effective training settings with
  the weight transfer and the loss identity (so two arms of one base are checked to start from
  the same downstream weights here), the data's identity and role, the measurement, the
  environment, the exposure and every metric, as recorded, each group once, in the order the
  result, the model, the data and the metrics, then the training settings, the measurement, the
  environment, the exposure and the content references (since the ops-wiring and UI round).
  **The key rows first, the rest folded** (since the review of 6a2d52e): each group shows its key
  rows (the result's, the model's and the data's own fields, and the metrics its protocol's table
  shows in columns) and folds the rest under its header, which says how many rows it holds
  ("Metrics · 15 more rows ›"); the training settings, the measurement, the environment, the
  exposure and the content references are folded whole ("Training settings · 30 rows ›"). A fold
  opens with a click and stays as you left it; every folded value is in the table, unrounded, and
  in the export. **Differences only compares the cells a row applies to**: another protocol's metric and another
  data kind's field are no difference, so such a row is hidden too and counted apart ("… that
  apply to one result only"). **Each fact once** (since the same round): a fact two fields record
  alike in every column (a digest such as the samples' in the data's identity and in its content
  reference, a count such as a KG edge set's pairs in its identity and its counts, a loss weight
  as a learning setting and in the loss identity) is shown in the first, the later row reading
  "same as <the first row>"; the parent's and the family's training runs read in run words
  ("probe-base · 2026-11-10 11:05"), the run id their tooltip. A long value (a recipe source, a
  spec's or a capability's JSON) is one line until opened, its summary starting after what the
  row's values share ("…disease run_*.sh script…"), and a value breaks only at a space or after
  its own separators (/, _, @), never inside a token. Each row is named in
  words (a metric as the tables name it, a learning setting as the Training page does; its
  record key in the row's title), and a nested setting is one row per entry, so a difference
  inside it is a row of its own. No difference is computed, and each metric row is one
  protocol's (a result of another protocol reads "another protocol" there). Each missing value
  keeps its words: a field without a source reads "Unknown" with why (the why once per field:
  its other rows read "Unknown", the why in their tooltip, and **Differences only** hides such a
  row unless the other columns differ there), a value recorded as null "none", a
  field the result's records do not hold "not recorded", and a field that does not apply to the
  result's data kind "not applicable" (a KG edge set's exposure definition and counts, R10, and
  an entry of the data's identity, counts or content references that only another data kind
  records). Five columns wider than the panel scroll sideways inside the table, the Field column
  pinned, with a cue and a bar that scrolls it at the table's top as well as its scrollbar at
  the foot (since the ops-wiring round's B3); each group of rows is its own row group. Five is
  this view's cap only: the choice is not capped. **Export** writes every chosen result or every shown row
  (the unreadable items among them), uncapped, as CSV or JSON through the export's one
  serializer (the columns and bytes of `scripts/export_results.py`), as a new file to
  download. Reading the results opens every
  workspace's checkpoints, so each of these is an operator control (§4.13): a refused request
  reads and lists nothing and says why. Comparing results across workspaces is not built in
  this page yet; on the machine, `scripts/export_results.py` joins workspaces.

**Load this model** is the shared Load (the same confirmation as Diagnosis' "Change model…";
it covers the detail while it is open, its buttons stay in view under its table however short
the window, and Close returns to the detail with the same checkpoint still selected). Beside it,
once a row it can serve is selected, a note says what it does in plain words ("Serves this model
for diagnosis once you confirm."; the confirmation says that results already produced keep
their own identity); nothing before a selection. It is off,
with the reason beside it, for a base and for a file whose record cannot be read, before anything
is read ("Record not readable: written before the model spec: not readable by this build; start
a new run." for a file without a model spec). A Load
writes nothing to a usage history. The page is read when it is shown, when the workspace changes
and after every Load, including one that changed nothing served (a refused reload, the model in
use loaded again), so what changed meanwhile is shown; nothing on it runs on a timer.

**Stacked** (a window no wider than tall, or too narrow for side by side, where the regions stack
under one another: the layout rule under Navigation), choosing a row scrolls to its detail and moves the keyboard focus
there; **↑ Back to the list** in the detail's header
returns to the row.

### ⚙ Settings and the runtime line

**Settings** has two panels since 2026-11-16: **Data locations** on the left (above at a narrow
width), where the workspaces folder, the results registry, the import folder and the training
evidence folders are chosen, checked, saved and applied (§4.12), and **Runtime settings** on the
right. Since 2026-11-25 a third, **Display** ("this browser only · any viewer can change it";
beside Runtime settings where their column has the room, as in a 1850 x 960 window, else under it,
where it gives way first, down to its title and its choice, so that Runtime settings keeps its
room; the last one stacked), holds this browser's own choices: **Training's Parameters**, how
Training's Parameters start where Training stacks its two panels (Shown, the default; Folded;
Automatic; see the Training page). The choice
is saved in this browser only (its local storage; where the browser refuses it, it holds until
the page is loaded again) and applies at once: to the Training page already open, unless you used
Hide or Show there, and to every later page in this browser. Nothing of it reaches the server, so
it has no Apply and no lock, and a read-only viewer can change it too. A first start says "○ Nothing is set yet. Each folder is needed only by what its row names."
with **Details ›** and offers a suggested folder for each required row; every other page opens as usual, and a page that needs a folder says so in its own
place, pointing to Settings › Data locations.

**Runtime settings** (one panel since the ops-wiring round's B5) says first what runs and what is
saved: **Allocator now**, the CUDA memory allocator this backend started with, read from its
own environment (the saved preset at its start, an allocator set in the launch environment,
named with its variable, or none: PyTorch's default); **Allocator saved**, the preset the next
start applies, with "▲ Not running yet: Restart Backend applies it" while the two differ, or
"▲ The launch environment's setting overrides it …" when an allocator set there wins (an
allocator variable set empty there is such a setting); **torch.compile saved**, which the
Training page reads when it starts, continues or branches a run (Fine-tune does not read it);
and **Acceleration**, "○ Not implemented yet" (new acceleration work is deferred, with no
switch, and each run's record keeps what it ran with). Under them the two fields, showing the
saved values each time the page is opened: **Memory allocator** (each preset in words, its name
beside: Driver memory pool (`cuda_async`, the default), Expandable segments, Native rounded,
Native with no tuning; read once when the backend starts) and **Compile the model
(torch.compile)** (experimental; not yet measured with GATv2, the one architecture built today).
Then **Apply Settings** (saves both; a change not yet saved is said under them), **Restart
Backend** (off while a GPU job runs, said beside it; a restart stops serving first, as in
§4.11) and **Stop service** (since 2026-11-16: a service started from its desktop entry has no
terminal to stop it from). Stop service asks once ("Stop the service? …", Stop service now or
Cancel), is off while a GPU job runs, and then stops the backend through its orderly stop, the
one a SIGTERM starts; the log names it ("Stopping the service (pid N): asked for by Stop service in
Settings."). Start it again from its desktop entry or `launch_shepherd.sh`. For a read-only
browser the fields cannot be changed and every button shows the lock, with the phrase "Operator
controls only" beside them, which opens D8's reason.

**The runtime line** at the foot of every page leads with what a problem costs: each problem that
limits what you can do here keeps a line of its own, such as "▲ No CUDA device visible: GPU training
is unavailable. Check the driver and CUDA libraries." (a ✕ in red when a capability is gone, such as
"GNN scoring cannot run: torch is not importable."); the others are named in one summary line, such
as "▲ Also: slower PyG kernels, the CPU vector index unavailable."; with no problem it reads
"Runtime: every checked module imports.". **Details ›** at the end of the last line holds each
problem's cause and the versions (torch, CUDA, PyG, the native extensions, Voyager). An import's
error is never shown on the page: it is written to the service log, and its row under Details says so.
`GET /api/v1/system/runtime` returns these sentences in its `issues` list and their parts in
`issue_parts`.

## 4.15 PyTorch Geometric's version (since Batch 1, 2026-10-26)

**`torch_geometric`, PyG's pure-Python core, is in the lock** (BACKLOG 50). `pyproject.toml`
declares `torch-geometric==2.8.1`, and `uv.lock` holds it with what it requires (aiohttp 3.14.5
and its family, pyparsing 3.3.3, xxhash 4.0.2: the versions M5's GB10 acceptance ran). `uv sync
--inexact`, and so `deploy.sh` and `deploy.cmd`, install it; the deploy scripts no longer install
it separately, and only check that it imports. A plain `uv sync` no longer removes it (it still
removes the native extensions and cuVS, so keep `--inexact`).

**Its native extensions stay per platform, as before**: pyg-lib, torch-scatter, torch-sparse and
torch-cluster come from the data.pyg.org index for the installed torch (the scripts now derive
`https://data.pyg.org/whl/torch-<torch.__version__>.html` from the installed torch instead of
writing the version a second time), or on ARM from the prebuilt release or a local build
(`PYG_ARM_STRATEGY`). Their versions differ by platform (the GB10's prebuilt pyg-lib is 0.6.0, the
x86 index's 0.8.0) and are recorded by the probe's A1 and A5, not pinned.

**The ARM + CUDA route** (`deploy.sh` Stage 3; since research-comparison Stage 2a, BACKLOG 70 and
71). data.pyg.org has no aarch64 wheels, so the menu, or `PYG_ARM_STRATEGY`, chooses the prebuilt
release (`pull`), a source build (`compile`), `skip` or `abort`; with no terminal and no setting it
is `skip`, as before.

- **A failed pull stops by default.** The pull downloads the release asset pinned in `deploy.sh`
  (`PYG_RELEASE_TAG`, one SHA-256 per CPython tag), verifies its SHA-256, installs exactly its four
  wheels by file path (`--reinstall --no-deps`) and checks what was installed. When a step fails,
  the deployment stops and names it: the release is not usable on this host (exit 11: the host's
  torch or CUDA is not the release's, "Case B", or the release has no asset for its Python), the
  download failed (12), the checksum failed or could not be taken (13; such a download is never
  reported as verified), the install failed (14), or the check failed: the installed extensions are
  not shown to be the release's wheels (15). When the wheels are installed and checked but the source
  receipt (below) cannot be written, it stops with 17 and builds nothing in their place: a build
  would keep its receipt in the same place.
- **`PYG_ARM_ON_PULL_FAILURE=build`** lets a failed pull build from source instead, non-interactively
  too; `stop` is the default. On a terminal, choosing the pull in the menu asks this once, right
  then; nothing waits for a person after the pull has started. An unknown value is refused before
  anything runs (exit 4). Before Stage 2a a failed pull, and `PYG_ARM_STRATEGY=pull` on a Case B
  host, built from source without being asked; both now need this setting.
- **The source build** (`compile`, or a failed pull where allowed: `scripts/build_pyg_arm.sh`)
  builds all four packages with `--no-cache-dir` into a fresh directory per run under
  `PYG_WHEEL_OUT` (default `~/pyg-wheels-arm`; earlier runs' directories are left as they are). Only
  when all four built does it install them, exactly those four wheels by file path (`--reinstall
  --no-deps`); it then checks that each imports and that what is installed is exactly those wheels,
  and only then writes the receipt. It exits non-zero when a build (2, nothing installed), the
  install (3), an import or the check (4) fails, or when the receipt cannot be written (5).
  `SCATTER_SPEC`, `SPARSE_SPEC`, `CLUSTER_SPEC` and `PYGLIB_SPEC` choose each package's source: a
  registry requirement (`torch-scatter==2.1.2`), a VCS URL
  (`git+https://github.com/pyg-team/pyg-lib.git@0.6.0`) or a local sdist or tree; `deploy.sh` passes
  them through. Without them the builder takes the newest pyg-lib tag the data.pyg.org index lists
  for the installed torch and the unversioned names of the other three, so a build can resolve other
  versions than the release's; the receipt says which. Under `compile`, a build that stopped before
  its install (nothing installed) is said and the deployment continues, as before. Once the build
  has installed its wheels, a failed install, import or check stops the deployment (exit 16: what is
  installed is not verified), and so does a receipt that cannot be written (17). The build a failed
  pull is allowed to run behaves the same; and when that pull had already installed the release's
  wheels (its install or its check failed), a build that does not complete stops the deployment too
  (16), since those wheels stay installed, unverified.
- **The check** (`scripts/validate_pyg_ext.py --check-wheels`, over `src/utils/pyg_native_check.py`):
  each installed distribution's version, and each installed native library's SHA-256, equal its
  wheel's. Only the two routes above run it: the Linux index route (x86, or no CUDA) and Windows'
  `deploy.cmd` install from the data.pyg.org index by name, as before, and are **not covered** by it.
- **The source receipt.** After a passing check (for a build, once each extension has imported),
  either route writes `.venv/share/shepherd-advanced/pyg-native-receipt.json`, outside every
  distribution, so `uv sync --inexact` leaves it (a test runs uv to show it). It is kept in a
  virtual environment only: the builder run for an interpreter that is not one keeps none, and says
  so. Per wheel: the requested source (a registry name and specifier, a VCS URL with the commit it
  resolved to, or a local source's SHA-256; for the pull, the release tag, the asset and its
  SHA-256), the resolved and installed version, the wheel's SHA-256 and the installed native
  libraries' count, digests and aggregate digest. Both routes record the torch and CUDA build
  compiled against, in one notation (torch `2.10.0+cu130`, CUDA `13.0`): a build its target
  environment's, the pull the release's declared target. A build adds the version numbers of nvcc,
  gcc and g++ (never their banners, which can carry a path or a name) and `TORCH_CUDA_ARCH_LIST`,
  `FORCE_CUDA` and `MAX_JOBS`; the release carries no compiler facts, and they read unknown. No
  path, user name or URL credential is recorded. The receipt is keyed by the installed native
  digests: `scripts/validate_pyg_ext.py` (or `--receipt`) shows per distribution whether what is
  installed now is what it records, and a later install from elsewhere reads as differing, never as
  the receipt's. A record, never a gate: no version is judged anywhere.
- **What every run records** (since research-comparison Stage 2b, BACKLOG 71). The run environment
  that training writes into each checkpoint and a measurement into each manifest (and so each ledger
  record), and the probe's A1, name each extension as a component: whether it is installed and
  imports, its distribution version, its native libraries' count and aggregate SHA-256 (so two builds
  of one version read apart), and, only where the receipt above matches what is installed, the
  receipt's route, requested and resolved source, wheel SHA-256, torch and CUDA build, compiler
  versions and flags; otherwise "not recorded", with why. Whether PyG used an extension for a given
  operation is not observed and reads unknown. No path on the machine and no wheel, library or
  release asset file name is recorded (their SHA-256 names them); a requested source's URL is kept
  without user name, password, query or fragment. The Models and Test pages show the identity as
  "Native build", a lead and a component per line, alike on both (one record rendering since the
  ops-wiring and UI round); a record written before
  reads "not recorded". Every recorded fact of each component (its states, fallback reason and
  source facts as well) reaches the API's record views (`components`), the results query, Models ›
  Results' Compare (one row per fact) and the export (since review fix RC-P2-1). This holds for every
  route, the Linux index route and `deploy.cmd` included; only the receipt is the two ARM routes'.
- **What is verified**: these routes run in tests with stand-ins for the ARM host, GitHub, pip and
  the compilers (`tests/unit/test_deploy_pyg_route.py`), which is software simulation. Each route
  counts as verified on a GB10 only by its own GB10 run. Since Stage 2a, both ARM routes have run on
  the GB10 once, at `e60f23e` on `claude/research-comparison` (merged as #133): the prebuilt pull on
  2026-11-11 and a local build of all four extensions on 2026-11-12, each in its own new environment,
  with its receipt matched (`docs/working/research-comparison-acceptance-2026-11-12/`). A failed
  pull's stop, the build fallback, a wrong wheel and a mismatched receipt are still software
  simulation only.

**The verified set**: `torch_geometric` 2.8.1 with torch 2.10.0+cu130 and the prebuilt ARM
release's extensions (pyg-lib 0.6.0, torch-scatter 2.1.2, torch-sparse 0.6.18, torch-cluster
1.6.3), in M5's GB10 acceptance at `b14c4de`, and again at `e60f23e` (merged as #133), where a local
build (pyg-lib 0.8.0, the other three at the release's versions) passed beside it. Since Batch 1,
`deploy.sh` installs that set from the lock, as checked on the GB10 at `0bc5178` (2026-10-26: A1–A5
passed, A5 equal to the committed lock,
the PyG native check 5 of 5; `docs/working/batch1-acceptance-2026-10-26/`). Windows' `deploy.cmd`
has not been run. M4's acceptance ran 2.8.0.post1; its evidence stays with that environment. After pulling, `uv sync --inexact` moves an installed
2.8.0.post1 to 2.8.1: that is a change of environment, and an acceptance made before it does not
carry over.

**What A5 says**: an installed `torch_geometric` at another version is named with both versions;
one the project declares but that is not installed is named with the lock's version; in either
case A5 no longer reads "the installed versions are the lock's". Since K8-7 (2026-11-08) A5 no
longer records whether a DataLoader worker's socket fits under the temporary directory, nor
prints a TMPDIR hint: nothing in this build starts DataLoader workers. Its other facts (the
comparison with the lock, the environment) are unchanged, and earlier reports keep the fact as
they recorded it.

**This pins today's formal deployment set, not a permanent limit** on PyG, torch or CUDA. The
versions live in the dependency and deployment layer only: no training, inference or UI code
checks a package version (the runtime check asks only whether torch and PyG import), and no
model is refused because a version differs: loading and resume follow the model contract.

**Upgrading** PyTorch, CUDA or PyG, for instance when today's combination is no longer
maintained, goes through the same entry points:

1. In `pyproject.toml`: the versions of torch, torchvision, torchaudio and torch-geometric, and,
   for another CUDA, the PyTorch wheel index (`pytorch-cu130`, its name and URL).
2. `uv lock`; then redeploy with `deploy.sh` / `deploy.cmd`. The PyG extension index follows the
   installed torch by itself.
3. On ARM, the prebuilt extension release (`PYG_PREBUILT_*` in `deploy.sh`) matches one torch and
   CUDA only. Another torch takes the source build (`scripts/build_pyg_arm.sh`, which builds
   against whatever torch is installed; `compile`, or `pull` with `PYG_ARM_ON_PULL_FAILURE=build`)
   or the fallback, so the release never blocks an upgrade; publishing a new release and updating
   those four values is optional.
4. Run the deployment probe and keep its record; checks follow what the upgrade changed, not a
   rerun of every past acceptance. The new set becomes the baseline once verified, and an older
   acceptance stays with the environment it ran in.

There is no second pipeline for old environments and no matrix of historical combinations.

**The launcher's optional accelerators** (`--flash-attn`, `--xformers`, `--sage-attn`) are optional
third-party plugins, outside the project's native support, and stay out of `uv.lock`. **A start
installs one only when its own flag asks for it** (since 2026-11-19): the platform's preferred order
in `configs/deployment.yaml` (FlashAttention first on x86) and `--attention-order` choose among the
accelerators that are installed and never install one, with CUDA or without. A missing one is left
out with one line saying how to install it (start once with its flag), and the start goes on with
the next in the order; `--no-auto-install` turns the flags' install off too, so a flag then only uses
an installed accelerator. They install with `python -m pip`, which a deploy-created `.venv` lacks
until the ARM source build (`scripts/build_pyg_arm.sh`) puts it there. Every such install now goes
through constraints that `uv export` makes from `uv.lock` (`pip_install` in
`scripts/launch/shep_launch.py`): an accelerator that would need another torch, or another version
of any locked package, is refused by pip and not installed, and the launcher goes on without it;
when the constraints cannot be made (no `uv` on `PATH`, no `uv.lock`), nothing is installed. What
an accelerator brings that the lock does not hold installs as before. No model path uses these
packages (ARCHITECTURE §9).

---

## Summary: deployment checklist ✅

### Windows x86 + Blackwell

- [ ] ✅ Python 3.12 installed
- [ ] ✅ CUDA 13.0 installed
- [ ] ✅ PyTorch + CUDA working
- [ ] ✅ PyTorch Geometric working (`torch_geometric` from `uv.lock`, §4.15)
- [ ] ✅ FlashAttention-2 installed
- [ ] ✅ Voyager available (CPU vector search)
- [ ] ✅ All unit tests pass
- [ ] ✅ Model trains (watch VRAM)
- [ ] ⚠️ Dashboard on Gradio 6.30.0 (`uv sync --inexact` after pulling): a Windows backend is not tested yet (§4.10)

### ARM + Blackwell (DGX Spark)

- [ ] ✅ Architecture confirmed as aarch64
- [ ] ✅ CUDA 13.0 available
- [ ] ✅ PyTorch ARM build working
- [ ] ✅ PyTorch Geometric available (`torch_geometric` from `uv.lock`; extensions prebuilt or built, §4.15)
- [ ] ⚠️ Attention backend downgraded (xformers or SDPA)
- [ ] ✅ Vector index: cuVS (GPU) or Voyager (CPU fallback)
- [ ] ✅ Unified memory correctly identified
- [ ] ✅ Model trains (check the 128GB advantage)
- [ ] ✅ Dashboard on Gradio 6.30.0 (`uv sync --inexact` after pulling; `/ui` loads, §4.10)

---

**Version**: v3.2
**Maintenance**: kept in step with `deployment-guide.md`; update both together.
