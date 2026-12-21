# 醫療知識圖譜診斷引擎 - 跨平台部署完整指南

**版本**: v2.0  
**最後更新**: 2025-10-07  
**適用環境**: Windows x86 + Blackwell | ARM + Blackwell (DGX Spark)

---

> **⚠️ Phase C 更新通知 (2026-05)**
>
> 部署流程已遷移至 [uv](https://docs.astral.sh/uv/) 作為核心套件管理工具。
> **使用者應以 `deploy.sh` (Linux) / `deploy.cmd` (Windows) 為主要部署入口**。
>
> - PyTorch (torch/torchvision/torchaudio) 現由 uv 透過 `pyproject.toml`
>   中的 `[tool.uv.sources]` 管理，並鎖定於 `uv.lock`，跨平台版本完全一致。
> - PyG native ext (pyg-lib, torch-scatter/sparse/cluster) 仍由 deploy
>   腳本 post-sync 安裝，缺 wheel 時 graceful skip，fallback 到
>   `torch.scatter_reduce`。
> - 本文檔中內嵌的 `pip install` / `python -m venv` 範例（例如
>   下方「DGX Spark 設置腳本」段落）為原 v2.0 內容，**僅供原理理解參考**，
>   實際部署請執行 `deploy.{sh,cmd}`。
>
> 詳見：`pyproject.toml` 的 `[tool.uv]` 段、`uv.lock`、以及
> `data/external/README.md` 的「Currently Supported Data Sources」表格。

---

## 文檔目的 🎯

本指南提供：
1. **兩個環境的逐步部署指令**
2. **每個套件的兼容性分析與備用方案**
3. **完整的測試驗證流程**
4. **常見問題排查手冊**

---

# 第一部分：環境對比分析

## 硬體規格對比表

| 項目 | Windows 開發環境 | DGX Spark 邊緣環境 | 影響分析 |
|------|------------------|-------------------|----------|
| **處理器** |
| 架構 | x86-64 (Intel/AMD) | ARM v9.2 (Cortex-X925 + A725) | ⚠️ 指令集不同，部分套件需重編譯 |
| 核心數 | 變動（假設8-16核） | 20核 (10+10混合) | ✅ ARM優勢：更多核心 |
| 頻率 | ~3-5 GHz | ~3.0 GHz (X925) | ≈ 相當 |
| **GPU** |
| 型號 | NVIDIA Blackwell (獨立) | Blackwell (GB10 SoC集成) | ⚠️ 集成vs獨立影響API |
| CUDA核心 | 變動 | 6144 | ✅ 充足 |
| Tensor核心 | 5th Gen | 5th Gen | ✅ 相同 |
| VRAM | 16GB GDDR6 | - | ⚠️ **Windows限制** |
| **記憶體** |
| 系統RAM | 32GB+ | 128GB LPDDR5X-9400 | ✅ **ARM巨大優勢** |
| 架構 | 分離（CPU/GPU） | **統一記憶體** | ✅ ARM優勢：零拷貝 |
| 頻寬 | RAM: ~50 GB/s, VRAM: ~448 GB/s | **統一: ~301 GB/s** | ≈ 權衡 |
| **互聯** |
| CPU-GPU | PCIe Gen4/5 (~32 GB/s) | **NVLink-C2C (~600 GB/s)** | ✅ **ARM顯著優勢** |
| **功耗** |
| TDP | 200-400W (CPU+GPU) | **140W (整體)** | ✅ ARM效能優勢 |

### 關鍵洞察

#### ✅ **ARM (DGX Spark) 的優勢**
1. **128GB統一記憶體**: 可載入更大的知識圖譜，無需子圖採樣
2. **超高CPU-GPU頻寬**: NVLink-C2C比PCIe快18倍，零拷貝傳輸
3. **更多CPU核心**: 20核 vs 常見的8-16核
4. **低功耗**: 140W vs 200-400W

#### ⚠️ **ARM (DGX Spark) 的挑戰**
1. **套件生態**: 部分Python套件沒有ARM wheel
2. **VRAM隔離**: 沒有獨立VRAM，GPU與CPU共享128GB
3. **驅動成熟度**: ARM + Blackwell組合較新

#### ⚠️ **Windows x86 的限制**
1. **VRAM 容量限制**: 消費級 GPU 的 VRAM（通常 8-24 GB）小於 DGX Spark 的 96 GB 統一記憶體，較大的 KG（如完整 PrimeKG 130K 節點 / 4M 邊）需要子圖採樣或分批訓練；GNN 推理仍可運行。
2. **記憶體拷貝開銷**: CPU ↔ GPU 數據傳輸經 PCIe，比 DGX Spark 的 NVLink-C2C 慢。

---

# 第二部分：套件兼容性詳細分析

## 2.1 核心依賴矩陣

| 套件 | 版本 | Win x86 | ARM | 安裝難度 | 備註 |
|------|------|---------|-----|----------|------|
| **Python** | 3.12 | ✅ | ✅ | 簡單 | 兩者都支持 |
| **PyTorch** | 2.10.0 | ✅ | ✅ | 簡單 | 官方ARM+CUDA wheel |
| **CUDA Toolkit** | 13.0 | ✅ | ✅ | 簡單 | Blackwell要求 |
| **cuDNN** | 9.x | ✅ | ✅ | 簡單 | PyTorch包含 |
| **PyTorch Geometric** | 2.6+ | ✅ | ⚠️ | 中等 | ARM可能需從源碼編譯 |
| **pyg-lib** | 最新 | ✅ | ⚠️ | 中等 | 同上 |
| **torch-scatter** | 最新 | ✅ | ⚠️ | 中等 | 同上 |
| **torch-sparse** | 最新 | ✅ | ⚠️ | 中等 | 同上 |
| **FlashAttention-2** | 2.8+ | ✅ | ❌ | 困難 | **ARM不支持** |
| **xformers** | 0.0.27+ | ✅ | ⚠️ | 困難 | ARM需從源碼編譯 |
| **FAISS (GPU)** | 1.8+ | ✅ | ❌ | 中等 | **已棄用，改用cuVS** |
| **hnswlib** | 0.8+ | ✅ | ✅ | 簡單 | **已棄用，改用Voyager** |
| **Voyager** | 2.0+ | ✅ | ✅ | 簡單 | Spotify HNSW，跨平台 |
| **cuVS** | 24.12+ | ✅ | ✅ | 中等 | NVIDIA RAPIDS，Linux GPU |
| **transformers** | 4.40+ | ✅ | ✅ | 簡單 | 完全支持 |
| **owlready2** | 0.46+ | ✅ | ✅ | 簡單 | 純Python |
| **neo4j** | 5.0+ | ✅ | ✅ | 簡單 | 純Python驅動 |
| **fastapi** | 0.110+ | ✅ | ✅ | 簡單 | 純Python |
| **pandas/numpy** | 最新 | ✅ | ✅ | 簡單 | 完全支持 |

### 圖例
- ✅ **綠色**: 有預編譯wheel，直接pip安裝
- ⚠️ **黃色**: 可能需要從源碼編譯，但可行
- ❌ **紅色**: 不支持，需要備用方案

---

## 2.2 關鍵套件詳細分析

### 🔴 **PyTorch Geometric on ARM**

> **正式部署**從 `uv.lock` 以已驗證的版本安裝 `torch_geometric`，原生擴充則依平台各自取得
> （§4.15）。以下策略是規劃階段的手動備案：請讓 `torch_geometric` 維持 `pyproject.toml` 固定的版本
> （`uv sync --inexact` 可恢復），擴充則取自與已安裝 torch 對應的索引。

**現狀**:
- PyG 2.6+ 理論上支持 ARM，但預編譯wheel可能缺失
- 依賴的擴展庫（pyg-lib, torch-scatter等）在ARM上支持參差不齊

**安裝策略（優先級排序）**:

```bash
# 策略 1: 嘗試官方wheel (成功率: 60%)
pip install torch-geometric==2.6.0

# 策略 2: 嘗試從PyG倉庫安裝 (成功率: 80%)
pip install torch-geometric -f https://data.pyg.org/whl/torch-2.10.0+cu130.html

# 策略 3: 從源碼編譯 (成功率: 95%, 耗時: 1-2h)
git clone https://github.com/pyg-team/pytorch_geometric.git
cd pytorch_geometric
pip install -e .

# 策略 4: 使用conda (成功率: 70%, 但不推薦ARM)
conda install pyg -c pyg

# 策略 5: 手動安裝依賴 (最可靠，耗時: 2-3h)
# 先安裝核心PyG
pip install torch-geometric

# 逐個編譯擴展
git clone https://github.com/pyg-team/pyg-lib.git
cd pyg-lib && pip install -e . && cd ..

git clone https://github.com/rusty1s/pytorch_scatter.git
cd pytorch_scatter && pip install -e . && cd ..
# 依此類推...
```

**驗證腳本**:
```python
# test_pyg_arm.py
import torch
import torch_geometric as pyg
from torch_geometric.data import Data

print(f"PyG version: {pyg.__version__}")
print(f"CUDA available: {torch.cuda.is_available()}")

# 創建測試圖
edge_index = torch.tensor([[0, 1, 1, 2], [1, 0, 2, 1]], dtype=torch.long)
x = torch.randn(3, 16)
data = Data(x=x, edge_index=edge_index)

if torch.cuda.is_available():
    data = data.cuda()
    print("✅ PyG on ARM + CUDA: OK")
else:
    print("❌ CUDA not available")
```

**備用方案: 使用DGL**
```bash
# 如果PyG完全無法安裝
pip install dgl -f https://data.dgl.ai/wheels/torch-2.10/cu130/repo.html

# DGL on ARM 支持較好
```

### 🔴 **FlashAttention-2 on ARM**

**現狀**:
- ❌ **不支持 ARM 架構**
- 官方倉庫明確說明：僅支持 x86-64
- 從源碼編譯在 ARM 上會失敗或hang住

**解決方案: 三層降級**

```python
# src/models/attention/adaptive_backend.py

import platform
import torch
import torch.nn.functional as F
from typing import Optional

class AdaptiveAttentionBackend:
    """
    三層降級策略:
    1. FlashAttention-2 (僅x86)
    2. xformers Memory-Efficient Attention (ARM備選)
    3. PyTorch SDPA (最終備案)
    """
    
    def __init__(self):
        self.backend = self._detect_backend()
        print(f"[AttentionBackend] Using: {self.backend}")
    
    def _detect_backend(self) -> str:
        arch = platform.machine()
        is_arm = arch in ['aarch64', 'arm64', 'armv8l']
        
        # 第1層: FlashAttention-2 (僅x86)
        if not is_arm:
            try:
                import flash_attn
                if hasattr(torch.backends.cuda, 'flash_sdp_enabled'):
                    if torch.backends.cuda.flash_sdp_enabled():
                        return 'flash_attention_2'
            except ImportError:
                pass
        
        # 第2層: xformers (ARM備選)
        try:
            import xformers.ops
            return 'xformers_memory_efficient'
        except ImportError:
            pass
        
        # 第3層: PyTorch原生SDPA
        if hasattr(F, 'scaled_dot_product_attention'):
            return 'pytorch_sdpa'
        
        # 第4層: 手動實現（不應該到這）
        return 'manual_fallback'
    
    def compute(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        attn_mask: Optional[torch.Tensor] = None,
        dropout_p: float = 0.0
    ) -> torch.Tensor:
        """
        統一的注意力計算接口
        
        Args:
            query: (B, H, L, D)
            key: (B, H, S, D)
            value: (B, H, S, D)
        """
        
        if self.backend == 'flash_attention_2':
            from flash_attn import flash_attn_func
            # FlashAttention-2需要 (B, L, H, D) 格式
            q = query.transpose(1, 2)  # (B, L, H, D)
            k = key.transpose(1, 2)
            v = value.transpose(1, 2)
            out = flash_attn_func(q, k, v, dropout_p=dropout_p, causal=False)
            return out.transpose(1, 2)  # 轉回 (B, H, L, D)
        
        elif self.backend == 'xformers_memory_efficient':
            from xformers.ops import memory_efficient_attention
            # xformers需要 (B, L, H, D) 格式
            q = query.transpose(1, 2)
            k = key.transpose(1, 2)
            v = value.transpose(1, 2)
            out = memory_efficient_attention(
                q, k, v,
                attn_bias=attn_mask,
                p=dropout_p
            )
            return out.transpose(1, 2)
        
        elif self.backend == 'pytorch_sdpa':
            # PyTorch SDPA 接受 (B, H, L, D)
            return F.scaled_dot_product_attention(
                query, key, value,
                attn_mask=attn_mask,
                dropout_p=dropout_p,
                is_causal=False,
                enable_gqa=True  # Grouped Query Attention
            )
        
        else:  # manual_fallback
            return self._manual_attention(query, key, value, attn_mask, dropout_p)
    
    def _manual_attention(self, q, k, v, mask, dropout_p):
        """手動實現（最慢，但最穩定）"""
        scale = q.size(-1) ** -0.5
        attn = torch.matmul(q, k.transpose(-2, -1)) * scale
        
        if mask is not None:
            attn = attn + mask
        
        attn = F.softmax(attn, dim=-1)
        
        if dropout_p > 0 and self.training:
            attn = F.dropout(attn, p=dropout_p)
        
        return torch.matmul(attn, v)

# 全局單例
_attention_backend = None

def get_attention_backend():
    global _attention_backend
    if _attention_backend is None:
        _attention_backend = AdaptiveAttentionBackend()
    return _attention_backend
```

**效能基準測試**:
```python
# benchmark_attention.py
import torch
import time
from src.models.attention.adaptive_backend import get_attention_backend

backend = get_attention_backend()

B, H, L, D = 32, 8, 512, 64  # Batch, Heads, Length, Dim
device = 'cuda' if torch.cuda.is_available() else 'cpu'

q = torch.randn(B, H, L, D, device=device)
k = torch.randn(B, H, L, D, device=device)
v = torch.randn(B, H, L, D, device=device)

# 預熱
for _ in range(10):
    _ = backend.compute(q, k, v)

# 測試
torch.cuda.synchronize()
start = time.time()
for _ in range(100):
    out = backend.compute(q, k, v)
    torch.cuda.synchronize()
end = time.time()

print(f"Backend: {backend.backend}")
print(f"Avg time: {(end - start) / 100 * 1000:.2f} ms")
```

**預期效能（相對FlashAttention-2 @ x86）**:
- FlashAttention-2 (x86): **1.00x** (基準)
- xformers (ARM): **0.65-0.75x**
- PyTorch SDPA (ARM): **0.45-0.55x**
- Manual (ARM): **0.25-0.35x** (不推薦)

### 🟢 **Vector Index: Voyager + cuVS (v3.2)** — 已自診斷剝離

> **Note**: FAISS 和 hnswlib 已棄用。新架構使用 Voyager (跨平台) + cuVS (Linux GPU)。
>
> **狀態**: 此子系統**不在診斷路徑上**。它已依決策自推理管線剝離，實作與測試保留，
> 供規劃中的自然語言輸入／向量映射使用。部署時無需建立索引，建立了也不影響診斷結果。
> 背景見 `docs/RETRIEVAL_AND_CANDIDATE_DISCOVERY_FINDINGS.md`。

**後端選擇策略**:
- Linux (x86/ARM): cuVS (GPU) → Voyager (CPU fallback)
- Windows: Voyager only (cuVS 不支持 Windows)

**解決方案: Voyager + cuVS**

```python
# src/retrieval/vector_index.py (v3.2)
from src.retrieval import create_index, resolve_backend

# 自動選擇最佳後端
index = create_index(backend="auto", dim=768, metric="ip")

# 或明確指定後端
voyager_index = create_index(backend="voyager", dim=768)
cuvs_index = create_index(backend="cuvs", dim=768)  # Linux only

# 使用範例
embeddings = {"entity_1": vec1, "entity_2": vec2, ...}
index.build_index(embeddings)

results = index.search(query_vector, top_k=10)
# Returns: [("entity_id", score), ...]
```

**安裝方式**:
```bash
# Voyager (必裝，跨平台)
pip install voyager>=2.0

# cuVS (選裝，Linux GPU；須用 cu13 build 與專案 torch cu130 對齊)
pip install --extra-index-url https://pypi.nvidia.com cuvs-cu13
```

**效能對比**:
| 操作 | cuVS GPU (Linux) | Voyager CPU | 備註 |
|------|------------------|-------------|------|
| 構建索引 (100萬向量) | 3s | 30s | cuVS 使用 IVF-PQ |
| 查詢 (batch=100, k=10) | 1ms | 8ms | Voyager 使用 HNSW |
| 記憶體使用 | 低（GPU VRAM） | 中（CPU RAM） | - |
| 平台支持 | Linux only | 跨平台 | Windows 僅 Voyager |

---

# 第三部分：完整部署腳本

## 3.1 Windows x86 + Blackwell 環境

### 自動化安裝腳本

```powershell
# setup_windows.ps1
# Windows x86 + Blackwell GPU 環境設置腳本

param(
    [switch]$SkipCudaCheck,
    [switch]$Verbose
)

$ErrorActionPreference = "Stop"

Write-Host "========================================" -ForegroundColor Cyan
Write-Host "  醫療知識圖譜引擎 - Windows 環境設置  " -ForegroundColor Cyan
Write-Host "========================================" -ForegroundColor Cyan
Write-Host ""

# 1. 檢查CUDA
if (-not $SkipCudaCheck) {
    Write-Host "[1/8] 檢查 CUDA 環境..." -ForegroundColor Yellow
    try {
        $nvidiaSmi = nvidia-smi
        Write-Host "✅ NVIDIA GPU 檢測成功" -ForegroundColor Green
        
        # 檢查CUDA版本
        $cudaVersion = nvcc --version 2>&1 | Select-String -Pattern "release (\d+\.\d+)"
        if ($cudaVersion -match "12\.8") {
            Write-Host "✅ CUDA 12.8 已安裝" -ForegroundColor Green
        } else {
            Write-Warning "CUDA版本不是12.8，可能影響Blackwell支持"
        }
    }
    catch {
        Write-Error "❌ CUDA未檢測到，請先安裝CUDA 12.8"
        exit 1
    }
}

# 2. 檢查Python
Write-Host "[2/8] 檢查 Python 版本..." -ForegroundColor Yellow
$pythonVersion = python --version 2>&1
if ($pythonVersion -match "3\.12") {
    Write-Host "✅ Python 3.12 已安裝" -ForegroundColor Green
} else {
    Write-Error "❌ 需要 Python 3.12，當前版本: $pythonVersion"
    exit 1
}

# 3. 創建虛擬環境
Write-Host "[3/8] 創建虛擬環境..." -ForegroundColor Yellow
if (Test-Path ".venv") {
    Write-Host "⚠️  虛擬環境已存在，跳過創建" -ForegroundColor Yellow
} else {
    python -m venv .venv
    Write-Host "✅ 虛擬環境創建成功" -ForegroundColor Green
}

# 4. 啟動虛擬環境
Write-Host "[4/8] 啟動虛擬環境..." -ForegroundColor Yellow
.\.venv\Scripts\Activate.ps1

# 5. 升級pip
Write-Host "[5/8] 升級 pip..." -ForegroundColor Yellow
python -m pip install --upgrade pip setuptools wheel

# 6. 安裝PyTorch
Write-Host "[6/8] 安裝 PyTorch 2.10.0 + CUDA 13.0..." -ForegroundColor Yellow
pip install torch==2.10.0 torchvision==0.25.0 torchaudio==2.10.0 `
    --index-url https://download.pytorch.org/whl/cu130

# 驗證PyTorch
python -c "import torch; assert torch.cuda.is_available(), 'CUDA不可用'; print(f'✅ PyTorch {torch.__version__} + CUDA {torch.version.cuda}')"

# 7. 安裝PyTorch Geometric
Write-Host "[7/8] 安裝 PyTorch Geometric..." -ForegroundColor Yellow
pip install torch-geometric pyg-lib torch-scatter torch-sparse torch-cluster `
    -f https://data.pyg.org/whl/torch-2.10.0+cu130.html

# 8. 安裝其他依賴
Write-Host "[8/8] 安裝其他依賴..." -ForegroundColor Yellow

# FlashAttention-2
Write-Host "  - 安裝 FlashAttention-2 (可能需要幾分鐘)..." -ForegroundColor Cyan
pip install flash-attn --no-build-isolation

# 其他套件
pip install `
    transformers>=4.40.0 `
    owlready2>=0.46 `
    voyager>=2.0 `
    fastapi>=0.110.0 `
    uvicorn>=0.29.0 `
    pandas>=2.2.0 `
    numpy>=2.0 `
    tqdm>=4.66.0 `
    pyyaml>=6.0 `
    tensorboard>=2.16.0

# 9. 最終驗證
Write-Host ""
Write-Host "========================================" -ForegroundColor Cyan
Write-Host "  環境驗證" -ForegroundColor Cyan
Write-Host "========================================" -ForegroundColor Cyan

python -c @"
import torch
import torch_geometric as pyg
import flash_attn
import voyager

print(f'✅ PyTorch: {torch.__version__}')
print(f'✅ PyG: {pyg.__version__}')
print(f'✅ CUDA可用: {torch.cuda.is_available()}')
print(f'✅ CUDA設備: {torch.cuda.get_device_name(0)}')
print(f'✅ CUDA記憶體: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB')
print(f'✅ FlashAttention: 已安裝')
print(f'✅ Voyager: 已安裝 (v{voyager.__version__})')
"@

Write-Host ""
Write-Host "========================================" -ForegroundColor Green
Write-Host "  ✅ Windows 環境設置完成！" -ForegroundColor Green
Write-Host "========================================" -ForegroundColor Green
Write-Host ""
Write-Host "下一步（與 deploy.cmd 印出的步驟相同；2026-12-09）："
Write-Host '  1. 指定資料夾: New-Item -ItemType Directory -Force -Path "$env:USERPROFILE\SHEPHERD-data\workspaces", "$env:USERPROFILE\SHEPHERD-data\sources"; $env:SHEPHERD_WORKSPACES_ROOT = "$env:USERPROFILE\SHEPHERD-data\workspaces"; $env:SHEPHERD_SOURCES_DIR = "$env:USERPROFILE\SHEPHERD-data\sources"'
Write-Host "     （系統啟動後在 Settings › Data locations 選同樣的資料夾，§4.12）"
Write-Host "  2. 取得來源檔: python scripts\acquire_sources.py mondo=default hpo=default phenotype_hpoa=default genes_to_phenotype=default"
Write-Host "  3. 構建知識圖譜: python scripts\build_knowledge_graph.py --workspace main --source mondo=SHA256 --source hpo=SHA256 --source phenotype_hpoa=SHA256 --source genes_to_phenotype=SHA256 --generate-samples --num-train 200000 --num-val 40000"
Write-Host "  4. 訓練 base: python scripts\train_model.py --workspace main --stage base（須在已設定 GPU 鎖的視窗中執行，§4.11）"
Write-Host "  5. 訓練任務模型: 儀表板的 Research › Prepare › Fine-tune，或 --stage finetune --task <task> --finetune-from <base run>\checkpoints\last.pt"
```

第 1 步先建立兩個資料夾，再設定它們：系統從不替你建立資料夾（§4.12），新帳號上它們還不存在，否則第 2、3 步會被拒絕。*2026-12-11 以前第 1 步只設定變數、沒有建立資料夾。*

### 手動安裝步驟（如果腳本失敗）

```powershell
# 步驟1: 創建環境
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 步驟2: PyTorch
pip install torch==2.10.0 --index-url https://download.pytorch.org/whl/cu130

# 步驟3: PyG (如果上面的安裝失敗)
# 方案A: 使用PyG倉庫
pip install torch-geometric -f https://data.pyg.org/whl/torch-2.10.0+cu130.html

# 方案B: 從源碼
git clone https://github.com/pyg-team/pytorch_geometric.git
cd pytorch_geometric
pip install -e .

# 步驟4: FlashAttention-2
# 如果失敗，檢查是否安裝了Visual Studio Build Tools
pip install flash-attn --no-build-isolation

# 步驟5: 其他依賴
pip install -r requirements.txt
```

---

## 3.2 DGX Spark (ARM + Blackwell) 環境

### 自動化安裝腳本

```bash
#!/bin/bash
# setup_dgx_spark.sh
# ARM + Blackwell (DGX Spark) 環境設置腳本

set -e  # 遇到錯誤立即退出

# 顏色輸出
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
CYAN='\033[0;36m'
NC='\033[0m' # No Color

echo -e "${CYAN}========================================"
echo -e "  醫療知識圖譜引擎 - DGX Spark 環境設置"
echo -e "========================================${NC}"
echo ""

# 1. 檢查架構
echo -e "${YELLOW}[1/10] 檢查系統架構...${NC}"
ARCH=$(uname -m)
if [ "$ARCH" == "aarch64" ]; then
    echo -e "${GREEN}✅ 確認 ARM64 架構${NC}"
else
    echo -e "${RED}❌ 錯誤: 不是ARM64架構 (檢測到: $ARCH)${NC}"
    exit 1
fi

# 2. 檢查GPU
echo -e "${YELLOW}[2/10] 檢查 GPU 環境...${NC}"
if command -v nvidia-smi &> /dev/null; then
    nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
    echo -e "${GREEN}✅ NVIDIA GPU 檢測成功${NC}"
else
    echo -e "${RED}❌ 錯誤: nvidia-smi 未找到${NC}"
    exit 1
fi

# 3. 檢查CUDA
echo -e "${YELLOW}[3/10] 檢查 CUDA 版本...${NC}"
if command -v nvcc &> /dev/null; then
    CUDA_VERSION=$(nvcc --version | grep "release" | awk '{print $6}' | cut -c2-)
    echo -e "${GREEN}✅ CUDA 版本: $CUDA_VERSION${NC}"
    
    if [[ ! "$CUDA_VERSION" == 12.8* ]]; then
        echo -e "${YELLOW}⚠️  警告: CUDA版本不是12.8，可能影響Blackwell支持${NC}"
    fi
else
    echo -e "${RED}❌ 錯誤: CUDA未安裝${NC}"
    exit 1
fi

# 4. 檢查Python
echo -e "${YELLOW}[4/10] 檢查 Python 版本...${NC}"
PYTHON_VERSION=$(python3 --version | awk '{print $2}')
if [[ "$PYTHON_VERSION" == 3.12* ]]; then
    echo -e "${GREEN}✅ Python 版本: $PYTHON_VERSION${NC}"
else
    echo -e "${RED}❌ 錯誤: 需要 Python 3.12，當前: $PYTHON_VERSION${NC}"
    exit 1
fi

# 5. 創建虛擬環境
echo -e "${YELLOW}[5/10] 創建虛擬環境...${NC}"
if [ -d ".venv" ]; then
    echo -e "${YELLOW}⚠️  虛擬環境已存在，跳過創建${NC}"
else
    python3 -m venv .venv
    echo -e "${GREEN}✅ 虛擬環境創建成功${NC}"
fi

# 6. 啟動虛擬環境
echo -e "${YELLOW}[6/10] 啟動虛擬環境...${NC}"
source .venv/bin/activate

# 7. 升級pip
echo -e "${YELLOW}[7/10] 升級 pip...${NC}"
pip install --upgrade pip setuptools wheel

# 8. 安裝PyTorch (ARM + CUDA)
echo -e "${YELLOW}[8/10] 安裝 PyTorch 2.10.0 (ARM + CUDA 13.0)...${NC}"
pip install torch==2.10.0 torchvision==0.25.0 torchaudio==2.10.0 \
    --index-url https://download.pytorch.org/whl/cu130

# 驗證PyTorch
python -c "import torch; assert torch.cuda.is_available(), 'CUDA不可用'; print(f'✅ PyTorch {torch.__version__} + CUDA OK')"

# 9. 安裝PyTorch Geometric (ARM)
echo -e "${YELLOW}[9/10] 安裝 PyTorch Geometric (可能需要從源碼編譯)...${NC}"

# 嘗試方案A: 直接安裝
echo -e "${CYAN}  嘗試方案A: pip安裝...${NC}"
if pip install torch-geometric pyg-lib torch-scatter torch-sparse 2>/dev/null; then
    echo -e "${GREEN}✅ PyG安裝成功 (使用wheel)${NC}"
else
    echo -e "${YELLOW}⚠️  方案A失敗，嘗試方案B: 從源碼編譯${NC}"
    
    # 方案B: 從源碼
    git clone https://github.com/pyg-team/pytorch_geometric.git /tmp/pyg
    cd /tmp/pyg
    pip install -e .
    cd -
    
    echo -e "${GREEN}✅ PyG安裝成功 (從源碼)${NC}"
fi

# 10. 安裝其他依賴
echo -e "${YELLOW}[10/10] 安裝其他依賴...${NC}"

# 嘗試FlashAttention-2 (預期失敗)
echo -e "${CYAN}  嘗試安裝 FlashAttention-2 (可能失敗，這是正常的)...${NC}"
if pip install flash-attn --no-build-isolation 2>/dev/null; then
    echo -e "${GREEN}✅ FlashAttention-2 安裝成功 (意外！)${NC}"
else
    echo -e "${YELLOW}⚠️  FlashAttention-2 不可用 (預期中)，將使用降級方案${NC}"
fi

# 嘗試xformers (備用)
echo -e "${CYAN}  嘗試安裝 xformers (備用注意力)...${NC}"
if pip install xformers 2>/dev/null; then
    echo -e "${GREEN}✅ xformers 安裝成功${NC}"
else
    echo -e "${YELLOW}⚠️  xformers 也不可用，將使用 PyTorch SDPA${NC}"
fi

# 其他純Python套件
echo -e "${CYAN}  安裝其他依賴...${NC}"
pip install \
    transformers>=4.40.0 \
    owlready2>=0.46 \
    voyager>=2.0 \
    fastapi>=0.110.0 \
    uvicorn>=0.29.0 \
    pandas>=2.2.0 \
    numpy>=2.0 \
    tqdm>=4.66.0 \
    pyyaml>=6.0 \
    tensorboard>=2.16.0

# cuVS for GPU acceleration (optional)
echo -e "${CYAN}  嘗試安裝 cuVS (GPU 加速)...${NC}"
pip install --extra-index-url https://pypi.nvidia.com cuvs-cu13 || \
    echo -e "${YELLOW}  cuVS 安裝失敗，將使用 Voyager (CPU)${NC}"

# 11. 環境驗證
echo ""
echo -e "${CYAN}========================================"
echo -e "  環境驗證"
echo -e "========================================${NC}"

python -c """
import platform
import torch
import torch_geometric as pyg

print(f'✅ 架構: {platform.machine()}')
print(f'✅ PyTorch: {torch.__version__}')
print(f'✅ PyG: {pyg.__version__}')
print(f'✅ CUDA可用: {torch.cuda.is_available()}')
print(f'✅ CUDA設備: {torch.cuda.get_device_name(0)}')
print(f'✅ 記憶體: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB')

# 檢測注意力後端
try:
    import flash_attn
    print('✅ FlashAttention-2: 可用')
except ImportError:
    try:
        import xformers
        print('⚠️  FlashAttention-2: 不可用，使用 xformers')
    except ImportError:
        print('⚠️  FlashAttention-2: 不可用，使用 PyTorch SDPA')
"""

# 12. 平台配置
echo ""
echo -e "${CYAN}平台配置由 configs/deployment.yaml 集中管理；${NC}"
echo -e "${CYAN}硬體偵測（GPU / arch / CUDA）由 deploy.sh 與 scripts/launch/shep_launch.py 啟動時自動完成，無需手動寫入 platform 配置檔。${NC}"

echo ""
echo -e "${GREEN}========================================"
echo -e "  ✅ DGX Spark 環境設置完成！"
echo -e "========================================${NC}"
echo ""
echo -e "下一步（與 deploy.sh 印出的步驟相同；2026-12-09）："
echo -e "  1. 指定資料夾:   mkdir -p ~/SHEPHERD-data/workspaces ~/SHEPHERD-data/sources && export SHEPHERD_WORKSPACES_ROOT=~/SHEPHERD-data/workspaces SHEPHERD_SOURCES_DIR=~/SHEPHERD-data/sources  (系統啟動後在 Settings › Data locations 選同樣的資料夾，§4.12)"
echo -e "  2. 取得來源檔:   python scripts/acquire_sources.py mondo=default hpo=default phenotype_hpoa=default genes_to_phenotype=default"
echo -e "  3. 構建知識圖譜: python scripts/build_knowledge_graph.py --workspace main --source mondo=<sha256> --source hpo=<sha256> --source phenotype_hpoa=<sha256> --source genes_to_phenotype=<sha256> --generate-samples --num-train 200000 --num-val 40000"
echo -e "  4. 訓練 base:     python scripts/train_model.py --workspace main --stage base  (可選 --config <settings.yaml>；須在已設定 GPU 鎖的 shell 中執行，§4.11)"
echo -e "  5. 訓練任務模型: 儀表板的 Research › Prepare › Fine-tune，或 --stage finetune --task <task> --finetune-from <base run>/checkpoints/last.pt"
echo -e "  6. 啟動系統:     ./launch_shepherd.sh"
echo ""
echo -e "${YELLOW}注意事項：${NC}"
echo -e "  - FlashAttention-2 在 ARM 上不可用，已自動降級"
echo -e "  - Vector Index 已自診斷管線剝離，不影響診斷；保留供未來向量映射使用"
echo -e "  - 已針對128GB記憶體優化配置"
```

第 1 步先建立兩個資料夾，再設定它們：系統從不替你建立資料夾（§4.12），新帳號上它們還不存在，否則第 2、3 步會被拒絕。*2026-12-11 以前第 1 步只設定變數、沒有建立資料夾。*

沒有最短路徑步驟：任務模型從不讀 `shortest_paths.pt`，GB10 驗收 probe 也不讀。

### 手動排查步驟（如果腳本失敗）

```bash
# 步驟1: 基礎檢查
uname -m  # 應該是 aarch64
nvidia-smi  # 應該顯示GPU
python3 --version  # 應該是 3.12.x

# 步驟2: 測試PyTorch
python3 << 'EOF'
import torch
print(f"PyTorch: {torch.__version__}")
print(f"CUDA: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    # 測試張量運算
    x = torch.randn(100, 100).cuda()
    y = torch.matmul(x, x)
    print("✅ GPU計算正常")
EOF

# 步驟3: 測試PyG
python3 << 'EOF'
import torch
from torch_geometric.data import Data

edge_index = torch.tensor([[0, 1], [1, 0]], dtype=torch.long)
x = torch.randn(2, 16)
data = Data(x=x, edge_index=edge_index)

if torch.cuda.is_available():
    data = data.cuda()
    print("✅ PyG on ARM + CUDA: OK")
EOF

# 步驟4: 測試注意力後端
python3 << 'EOF'
from src.models.attention.adaptive_backend import get_attention_backend
backend = get_attention_backend()
print(f"Using: {backend.backend}")
EOF
```

---

# 第四部分：故障排查手冊

## 4.1 Windows 常見問題

### 問題 1: FlashAttention-2 安裝失敗

**錯誤信息**:
```
error: Microsoft Visual C++ 14.0 or greater is required
```

**解決方案**:
1. 安裝 Visual Studio 2022 Build Tools
   - 下載: https://visualstudio.microsoft.com/downloads/
   - 選擇「使用C++的桌面開發」

2. 或者使用預編譯wheel（如果可用）

3. 最終方案：跳過FlashAttention，使用PyTorch SDPA

### 問題 2: CUDA Out of Memory (16GB VRAM限制)

**錯誤信息**:
```
RuntimeError: CUDA out of memory. Tried to allocate X GB
```

**解決方案**:
```python
# 1. 減小batch size
batch_size = 8  # 從32降到8

# 2. 使用梯度累積
accumulation_steps = 4
for i, batch in enumerate(dataloader):
    loss = model(batch) / accumulation_steps
    loss.backward()
    if (i + 1) % accumulation_steps == 0:
        optimizer.step()
        optimizer.zero_grad()

# 3. 使用子圖採樣
subgraph = sample_subgraph(full_graph, num_nodes=50000)

# 4. 啟用梯度檢查點
from torch.utils.checkpoint import checkpoint
output = checkpoint(model_layer, input)
```

### 問題 3: PyG 安裝版本不匹配

**錯誤信息**:
```
undefined symbol: _ZN...
```

**解決方案**:
```bash
# torch 與 torch_geometric 恢復為 lock 中的版本（§4.15）
uv sync --inexact --reinstall-package torch --reinstall-package torch-geometric
# 原生擴充從已安裝 torch 對應的索引重新安裝
TVER="$(.venv/bin/python -c 'import torch;print(torch.__version__)')"
uv pip install --reinstall pyg-lib torch-scatter torch-sparse \
    -f "https://data.pyg.org/whl/torch-${TVER}.html"
```

---

## 4.2 ARM (DGX Spark) 常見問題

### 問題 1: PyG 在 ARM 上編譯失敗

**錯誤信息**:
```
error: command 'gcc' failed with exit status 1
```

**解決方案**:
```bash
# 1. 安裝編譯工具
sudo apt-get update
sudo apt-get install -y build-essential python3-dev

# 2. 設置編譯選項
export MAX_JOBS=10  # 使用10個核心
export TORCH_CUDA_ARCH_LIST="9.0"  # Blackwell架構

# 3. 逐個編譯
git clone https://github.com/rusty1s/pytorch_scatter.git
cd pytorch_scatter
python setup.py install
cd ..

# 重複其他擴展...
```

### 問題 2: 統一記憶體未正確使用

**症狀**: GPU和CPU似乎在複製數據

**驗證**:
```python
import torch

# 檢查是否真的是統一記憶體
x = torch.randn(1000, 1000)
x_gpu = x.cuda()

# 在統一記憶體架構下，這應該幾乎是瞬間的
import time
start = time.time()
y = x_gpu.cpu()
print(f"Transfer time: {time.time() - start:.4f}s")
# 應該 < 0.001s

# 如果很慢，可能CUDA沒有正確識別統一記憶體
```

**解決方案**:
```python
# 在代碼中明確使用統一記憶體
torch.cuda.set_device(0)

# 檢查設備屬性
props = torch.cuda.get_device_properties(0)
print(f"Unified memory: {props.unified_addressing}")  # 應該是True
```

### 問題 3: 注意力計算異常慢

**排查**:
```bash
# 運行benchmark
python benchmark_attention.py

# 預期輸出（相對時間）:
# FlashAttention-2: 不可用
# xformers: ~15ms (如果安裝成功)
# PyTorch SDPA: ~25ms
# Manual: ~80ms (不應該用到這個)

# 如果實際時間遠高於此，檢查：
nvidia-smi  # GPU利用率應該>80%
```

---

## 4.3 最短路徑表與 hop bound 設定

舊版本建出的工作區裡可能還留著 `shortest_paths.pt`（預先計算好的距離表）與它的 sidecar
`shortest_paths.meta.json`。**這個版本不寫入、不讀取、不拒絕，也不刪除這兩個檔案。**
服務、訓練、任務測量與盤點（`scripts/audit_checkpoint_family.py --inventory`）有沒有這兩個
檔案都一樣；盤點不會把這張表列為 checkpoint。
GB10 驗收（`scripts/probe_deployment.py --m2-acceptance`）同樣兩個檔案都不讀：工作區裡的這
一對在「工作區未被改動」的檢查（R8）涵蓋之內。這兩個檔案要保留或封存，由你決定。

任務模型不需要這張表。疾病模型對其圖視圖中的每個疾病排序，基因模型則在程序內從視圖算出
它所用的精確跳數距離（`src/kg/graph_view.py` 的 `exact_distances`），所以建工作區時沒有
最短路徑步驟。

產生這張表的 `scripts/compute_shortest_paths.py`，以及證據 M5（BACKLOG 第 10 項）所用的
可達性稽核 `scripts/audit_sp_reachability.py`，已在 K8-5 移除。仍包含它們的最後一個提交是
`e02c0f7`（`e02c0f7562b166bf6e69677e51b8bc8ee2f0cb1a`），移除前它們的測試在該提交上通過；
若要重建或稽核舊的表，請在該提交的 checkout 中執行它們。`SHEPHERD_SP_HOP_BOUND` 不會被讀取；
服務環境若仍設定它，也不會有任何作用。

### 狀態檢查

自 K8-4 起 `GET /api/v1/pipeline/status` 不再回報任何關於距離表的事：它的 `sp_ready`、
`sp_max_hops`、`sp_hop_bound_source`、`sp_kg_binding` 與 `eta_configured` 欄位已隨 mixture
移除。它回報的是所服務模型自己的事實：

| 欄位 | 預期 |
|---|---|
| `scoring_mode` | 所服務模型的任務：`disease_task`、`gene_task` 或 `patients_like_me`；距離表從不改變它 |
| `served_identity` | 目前載入的 pipeline 服務的是什麼（§4.7）：基因模型的 `shortest_paths.state` 為 `computed`（從其圖視圖算出的精確跳數距離，沒有距離表），另外兩種為 `absent`；`settings.eta` 為基因模型的 η，另外兩種為 null |

---

## 4.4 建圖來源紀錄（kg.provenance.json）

每次建圖都會在 `kg.json` 旁產生 `kg.provenance.json`，記錄這個圖是**從哪些檔案**
建出來的。

### 為什麼需要它

`kg.json` 一直有 digest，但 digest 只說「是哪些位元組」。兩台機器的本體版本若因部署
日期而不同，它們的 `kg_digest` 會不一樣——**偵測得到，卻說不出差在哪**。

### 紀錄內容

| 欄位 | 意義 |
|---|---|
| `kg_digest` | 同一次建圖寫出的 `kg.json` 的 SHA-256。**這是紀錄與圖的綁定** |
| `origin` | `files`（真實建圖）或 `synthetic`（demo／測試用的記憶體圖） |
| `sources` | 每個輸入的角色、檔名、內容 digest、宣告版本 |
| `missing_roles` | `files` 時為來源清單缺少的角色——在管線接受的紀錄裡永遠為空；`synthetic` 時依定義列出全部角色 |
| `counters` | 解析統計，例如 `rows_skipped_unresolved_disease_id` |
| `incomplete_by_design` | **這份紀錄刻意不涵蓋的東西** |

`sources` 的四個角色是 `mondo`、`hpo`、`phenotype_hpoa`、`genes_to_phenotype`，
**真實建圖四者缺一不可**：缺任一註解檔 builder 就停止，兩個本體一定會載入，而對已解析
卻無法識別的輸入，builder 會停止而不是把它記成缺少。**檔名只是線索，digest 才是身分**
——同一個目錄名下的檔案可以被原地替換。

`declared_version` 是本體檔頭的原始 `data-version`，**沒有就是 `null`**，不會用
OBO 的 format version 冒充 release。

`counters` 的命名要照字面讀：`rows_skipped_unresolved_disease_id` 是
**`phenotype.hpoa` 在那一個解析階段跳過的列數**，其中包含刻意不支援的 ID 類型
（如 DECIPHER），**不是「遺失的疾病數」，也不是版本不符的總量**。builder 另外還會
因節點不存在而丟邊，那些不在這個數字裡。

### 這份紀錄不宣稱什麼

`incomplete_by_design` 直接寫在檔案裡：本體解析時解析的 imports、parser 與 builder
的版本、建圖參數，**都不在紀錄範圍內**。它是**來源檔清單，不是重建配方**。

### 必要條件：沒有它，訓練、serving 與量測一律拒絕

**自 contract M3b 起，這份紀錄是必要的。** manifest 綁定它的 digest（`split_manifest.json`
裡的 `artifacts.provenance`），訓練、serving（以 workspace 上的模型服務時）與量測都在各自
的圖檢查之後檢查它，且只讀一次：檔案位元組必須正是 manifest 綁定的那份，`kg_digest` 必須
指向剛驗證過的那個圖。其他情況一律拒絕，而且發生在建立 run 目錄、讀取 checkpoint 或建
模型之前。拒絕訊息會指明**綁定狀態**：

| 綁定狀態 | 意義 |
|---|---|
| `verified` | 正是 manifest 綁定、且指向本 workspace 圖的紀錄。唯一被接受的狀態 |
| `mismatch` | 檔案不是 manifest 綁定的位元組，或描述的是另一個圖——例如兩個 workspace 在搬移時互換了紀錄，每個檔案都合法，只有配對錯了 |
| `unrecorded` | manifest 沒有綁定任何紀錄 |
| `unverifiable` | manifest 綁定了紀錄，但檔案不在、讀不到，或不是本版本能讀的紀錄 |

已綁定、來源為 `files`、卻缺少四個角色之一的紀錄同樣拒絕，此時綁定狀態為 `verified`：
這表示有必要輸入未被識別。

**來源（origin）是另一項事實，與綁定狀態並列顯示，絕不取代它。** `files` 表示圖由真實
輸入建成；`synthetic` 表示由 demo、測試或部署探針在記憶體中建成。合成 workspace 同樣
完整綁定、通過所有檢查，且在顯示紀錄的每個地方都標明為合成：

- 訓練日誌（`Dataset record kg.provenance.json: binding verified, origin synthetic`）；
- serving 的 pipeline 設定與 API 的 pipeline 狀態（`dataset_record`：綁定狀態、來源、紀錄
  的 digest、來源檔清單與 `incomplete_by_design`）；
- 量測報告的 manifest（`dataset_record`）與主控台摘要；
- 盤點工具（`scripts/audit_checkpoint_family.py --inventory`），以兩個欄位分別列出紀錄的
  判定、綁定狀態與來源；
- 自 contract M3c 起，served identity（§4.7）：`dataset_record` 為 `verified`、來源
  `synthetic`，出現在每一個診斷回應與 API 的 pipeline 狀態裡；
- Diagnosis 頁面：結果上方的 `Synthetic workspace: not a clinical result.` 橫幅、
  「Model in use」卡片上琥珀色的 `synthetic data` 標籤（其 Details 裡也有同一個橫幅），以及
  結果身分（「This result」）中 dataset record 那一列的 `verified · synthetic`（自 M5-2 起，
  §4.14）；
- 可下載的報告：「What produced this result」段落裡的同一個橫幅，以及檔名
  `diagnosis_SYNTHETIC_<patient>_<session>_report.md`；
- CSV 匯出：每一列的 `served_dataset_origin` 都是 `synthetic`，檔名為
  `diagnosis_SYNTHETIC_<patient>_<session>.csv`。

紀錄自述不涵蓋的部分（`incomplete_by_design`）只顯示、不拒絕。沒有模型就不服務任何東西
（自 K7 起）：每一個服務中的 pipeline 都讀它的 workspace，也就讀了這份紀錄（見 §4.7「沒有
模型就沒有回答」）。pipeline reload 把 `kg.provenance.json` 列為必要檔案。

### 舊 workspace

**不支援。** manifest 未綁定紀錄的 workspace 會以 `unrecorded` 拒絕，紀錄遺失的會以
`unverifiable` 拒絕，沒有相容模式。請用 `scripts/build_knowledge_graph.py --generate-samples`
重建。部署前可先跑唯讀的盤點工具，列出哪些 workspace 受影響。*（2026-11-29，在
`claude/datasets-pipeline` 上，未合併進 `main`：重建要用新的 `--workspace`；已存在的會被拒絕，見 §4.5
「來源檔與由它們建置」。）*

> **沿革**：contract M3b 之前，這份紀錄只回報、不強制：狀態讀取函數
> （`workspace_provenance_status()`，已移除）只回傳狀態，沒有任何程式據此拒絕。更早的版本
> 曾讓圖驗證在載入張量前因紀錄損壞而拋例外，當時已撤回。擁有者的決定為正式管線推翻了
> 這個政策；圖檢查與紀錄檢查仍是兩個獨立的檢查，各有各的狀態。

### 與本體版本的關係

目前 `latest` 是**快取預設值，不是新鮮度保證**——它的意思是「用快取裡那份；沒有才
下載」，不會每次去確認遠端是否有更新版本。

## 4.5 指定建圖要用哪一份本體

**直接指名檔案。** `--mondo-path` 與 `--hpo-path` 接受路徑，優先於其他所有來源。
路徑不存在時**拒絕**，不會安靜地改開快取裡的檔案——所以建置不可能在你沒指定的檔案
上成功。

沒有給路徑時，會依序搜尋 `configs/deployment.yaml` 的 `paths.ontology_roots`，
以及 `--ontology-cache-dir`：

| 找到的情況 | 行為 |
|---|---|
| 剛好一個候選 | 使用它，並記錄其 `data-version` 與 digest |
| **超過一個** | **拒絕**，列出每一個的路徑、`data-version`、digest 與宣告的 imports |
| 沒有候選、有設定來源 | 下載、檢查，再放進快取（見下方） |
| 沒有候選、也沒有來源 | 拒絕，列出搜尋過的目錄，並說明沒有嘗試任何下載 |

**發行產品就是它所屬的本體**：`mondo-simple.obo`、`mondo-base.obo`、`hp-base.obo`、
`hp-international.obo` 與 `hp-simple-non-classified.obo`，和 `mondo.obo`、`hp.obo`
一樣是 MONDO／HPO 的候選。所以同一個 root 裡有 `mondo.obo` 與 `mondo-simple.obo`
時就是兩個 MONDO 候選，會拒絕直到指名其一。

檔名以 `.` 開頭的檔案永遠不是候選。檔名像某個本體、內容卻宣告另一個本體的檔案會被
略過，並**發出警告**指出兩者。

**不做任何排序。** 不依 root 順序、不依檔案修改時間，也不依「`data-version` 最新
者」。同時保留多個版本是支援的——指名路徑正是為此而設——但建置不會替你挑一個。

**這改變了一項既有行為。** 快取目錄同時有 `mondo.obo` 與 `mondo.owl` 時，以往會
安靜地採用 `.obo`；現在會拒絕並要求 `--mondo-path`。下載從 OBO 退回 OWL 時就會
造成兩個檔案並存，所以這不是罕見狀態。解法是加上路徑參數，不需要刪除任何檔案。

**`--force-download` 與路徑參數同時給出會被拒絕**——指名檔案和要求重新下載是兩個
不同的指令。

### 下載如何落地

- **不是這個本體的檔案，絕不會被覆寫。** 下載要寫入的快取路徑（例如
  `<cache>/hpo.obo`）若已有一個不是 HPO 候選的檔案，建置會在抓取任何東西之前拒絕，
  並指出該檔案。請把它移走，或用它所屬插槽的路徑參數指名它。
- **先檢查，再保留。** 下載先落在目的地旁、這次下載專屬的隱藏檔
  （`.hpo.obo.<隨機>.staged`），用和其他輸入相同的 imports 與插槽檢查開啟。只有通過
  的檔案會取代快取中的舊檔；未通過的會被刪除，舊檔不受影響。`--force-download` 也
  一樣；兩個建置同時下載到同一個快取時，各自只檢查並發布自己的下載，也各自記錄自己
  實際讀到的那個檔案的 digest。
- **下載失敗會回報，絕不替換。** 沒有任何來源成功時，建置會停下並給出手動下載的
  方式，不會退回去使用剛好在磁碟上的檔案。

本節所有拒絕都以訊息（而非 traceback）輸出，建置以狀態碼 **2** 結束。*（2026-11-29：這裡指的是本體選擇的拒絕；
下方「來源檔與由它們建置」中建置自己的拒絕以結束碼 1 結束，見那裡的結束碼表。）*

### 兩種新的拒絕

| 拒絕訊息 | 意義 |
|---|---|
| declares N import(s) and this project requires a self-contained ontology file | 檔案宣告要引入其他本體。這些**不會**被抓取：解析它們會帶進這個檔案 digest 涵蓋不到的內容，而忽略它們會建出缺少那些內容、外表卻完整的圖。請改用未宣告 imports 的檔案 |
| declares itself to be X, and it is being used as the Y input／carries no `HP:` terms | 檔案不是該插槽要的本體。放著不管會建出**零個**該類型節點，而 provenance 記錄看起來完整 |

### 下載 URL 放在哪裡

`configs/deployment.yaml` 的 `ontology.sources`。它們以往是 `src/ontology/
loader.py` 裡的常數，PURL 失效就得改程式碼；現在改設定即可。不設這個鍵就使用專案
內建的預設：四個本體各自的 OBO Foundry PURL，並以 OWL PURL 作為第二次嘗試。列在
`hp` 下的來源就是 HPO 的來源。

*自 Datasets 這一輪起（2026-11-29；在 `claude/datasets-pipeline` 上，未合併進 `main`）：*每個角色的 URL
依四層、逐一角色讀取（`src/ontology/settings.py` 的 `load_ontology_settings`；`docs/CONFIG_AUTHORITY.md`）：
為單次執行給的 URL（`acquire_sources.py ROLE=URL`）、部署設定檔中為該角色儲存的 URL（`source_urls`，與各
資料位置放在一起；這個分支上目前沒有任何東西寫入它，因為儀表板中編輯它的頁面仍在建置中；*2026-11-29，在該分支的
`3175bff`：由 Datasets › Sources 的 **Change source…** 寫入，見 §4.14「Datasets：Workspaces、Sources 與 Evaluation
data」*）、上面的
`ontology.sources` 區塊（只為曾設定它的部署而讀，沒有任何東西寫入它），以及內建清單
`DEFAULT_ONTOLOGY_SOURCES`。內建清單現在也列出兩個註解檔（`phenotype_hpoa`、`genes_to_phenotype`），而且
每一項都是 `https`：明文的第一跳會讓路徑上的任何人把它轉址到任何公開位址，而 `https` 形式的轉址鏈相同。
儲存的或為單次執行給的 URL 不帶使用者名稱、密碼、query 或 fragment（`src/config/kg_sources.py` 的
`check_source_url`），因此任何命令列、工作紀錄或 log 都不會含有憑證。`ontology.allowed_hosts` 仍只從
這個檔案讀取。

有兩條規則套用在**每一次請求**上，包含每一次轉址——而這裡的每個來源都是 PURL，
PURL **就是**轉址：

- **協定：** 只允許 `http` 與 `https`。
- **目的地：** 主機解析出的每一個位址都必須是全球可路由的。院內網路的主機會被拒絕，
  除非列在 `ontology.allowed_hosts` 裡——這就是啟用院內鏡像的方式，出於明確設定而
  非意外。請填**純主機名稱**（`mirror.hospital.example`）；帶有協定、路徑、連接埠或
  `@` 的項目永遠不會匹配，讀取設定時就會被拒絕。
- **透過 proxy 時：** 若本機無法自行解析某個名稱，且該請求會送往
  `http_proxy`／`https_proxy` 設定的 proxy（主機不在 `no_proxy` 內；項目可以帶
  連接埠，例如 `mirror.example:8080`，比對方式與 Python 的 `urllib` 完全相同），名稱就交給
  proxy 解析——在只能經由 proxy 對外的網路裡，外部名稱在本機本來就沒有答案。proxy
  之後連到哪裡，屬於 proxy 的政策。在本機**能**解析且落在院內位址的名稱，不論有無
  proxy 都會被拒絕。沒有 proxy 時，無法解析的名稱會回報為下載失敗，而不是政策拒絕。

**尚未交付：** 從介面上編輯這些 URL。需求已記錄，後端也是為它而建——單一設定模型、
單一下載與驗證入口，供 UI 與 CLI 共用——但介面本身不在本專案範圍內。在它出現之前，
編輯設定檔就是做法。*（2026-11-29：Datasets 這一輪建置這個介面；它的後端，也就是上面的 `source_urls`
這一層，已在 `claude/datasets-pipeline` 上，它的頁面還不在這個分支上。）* *（2026-11-29，在 `3175bff`，
該分支上，未合併進 `main`：頁面已在，即 Datasets › Sources 的 **Change source…**，經由唯一的設定寫入者儲存
一個角色的位址；見 §4.14「Datasets：Workspaces、Sources 與 Evaluation data」。）*

**更改來源不等於切換正在服務的圖。** 編輯 URL、下載檔案、建置 workspace 是三件不同
的事，只有新的建置會產出新的 workspace；把它投入服務是既有的載入／發布步驟，未變。

### 在這台機器上確認下載

測試以受控的回應涵蓋下載規則；這台機器的網路、proxy 與憑證能否讓真實下載通過，只有
機器本身能證明。部署探測腳本為此提供一個需明確開啟的階段：

```bash
python scripts/probe_deployment.py --work-dir /tmp/shepherd_probe \
    --report probe_report.json --download-only
```

給探針的相對路徑（這裡的 `probe_report.json`，或驗收時的
`--real-workspace <Workspaces folder>/<workspace>`）以你啟動探針時所在的目錄為基準，在任何工作開始前
一次轉成絕對路徑；從該目錄看不存在的路徑會立即被拒絕，而不是等到訓練結束後才失敗（自 Batch 1 起，
BACKLOG 49）。

它會從 `configs/deployment.yaml` 的來源**完整**下載 MONDO 與 HPO（數十 MB），走的是
和建置相同的路徑，下載到工作目錄——絕不寫入你的快取或設定的 root，並在結束後檢查這
一點。改用 `--download` 則是把這個階段加進完整的探測。不需要 GPU；`--download-only`
也完全不在 GPU 上執行任何東西：它只描述軟體環境、不檢查裝置，所以 GPU 的問題不會讓
下載檢查失敗。

報告中，`G1`（MONDO）與 `G2`（HPO）各有一個 `outcome`：

| `outcome` | 意義 |
|---|---|
| `published` | 已下載、通過 imports 與插槽檢查，並以驗證過的 bytes 發布。`source_digest` 是收到檔案的精確身分；`data_version` 在符合標準格式（`releases/2026-09-01`、`hp/releases/…`）時才列出宣告的版本，其他任何宣告內容都會被保留不列（`data_version_withheld: true`），只留下其中的日期 |
| `refused_by_policy` | 每個來源都被協定或目的地規則拒絕——屬於設定決定（`ontology.sources`／`ontology.allowed_hosts`） |
| `transfer_failed` | 沒有任何來源成功。`attempts` 說明每個來源如何失敗：`host_unresolved`（本機無 DNS 答案、也沒有可交付的 proxy）、`truncated` 或 `transfer_failed` |
| `wrong_ontology`／`imports_declared` | 檔案已送達，但被插槽或 imports 檢查拒絕 |
| `no_source`／`configuration_invalid` | 沒有設定可下載的來源，或設定無法讀取 |

`network_at_probe_time` 逐一記錄每個來源：名稱能否在本機解析、請求是否經由 proxy、
主機是否在 allow list 中——針對設定的 URL 本身，不含它導向的轉址（`http://` 的 PURL
轉址到 `https://` 時，每一跳都會重新判斷、也各自決定是否經由 proxy）。來源以其在清單中的位置表示；報告不含任何主機、proxy 或目錄
名稱。`G9` 若發現你的快取或 root 有變動，只回報是哪個位置、幾個檔案，不列出檔名。

### 來源檔與由它們建置（自 Datasets 這一輪起，2026-11-29）

**目前狀態。** 已在 `claude/datasets-pipeline` 上檢查，這個分支疊在 `claude/ops-wiring-and-ui-ux` 之上；兩者
都未合併進 `main`，這一輪的任何部分都未經外部審查、未在 GB10 上驗收、也未部署。本節說明命令列，它保留給自動化
使用。儀表板中執行同一套程式碼的 Datasets 頁面仍在建置中，這裡不描述。*（2026-11-29，在該分支的 `3175bff`，已在
那裡檢查，仍未合併進 `main`、未經外部審查、未驗收也未部署：這些頁面已建置，見 §4.14「Datasets：Workspaces、Sources
與 Evaluation data」；本節仍說明命令列。）*

**來源檔資料夾**（`SHEPHERD_SOURCES_DIR`，`sources_dir`；Settings › Data locations 的「Source files folder」；
§4.12）把建圖所讀的四個檔案依內容各存一份，並附上每份如何取得的收據。它必須是位於 repository 之外的已存在
目錄，既不是 workspaces 資料夾或 results registry，也不在它們之內或包住它們。

**取得檔案：`scripts/acquire_sources.py`。**

```bash
python scripts/acquire_sources.py --sources-dir /srv/shepherd/sources \
    mondo=default hpo=default phenotype_hpoa=default genes_to_phenotype=default
```

- `--sources-dir DIR`（必填）：來源檔資料夾，一個已存在資料夾的絕對路徑。
- `ROLE=SOURCE`，一個或多個；角色有 `mondo`、`hpo`、`phenotype_hpoa` 與 `genes_to_phenotype`。SOURCE 是
  `default`（該角色目前設定的 URL，在開始時讀一次：見上面的「下載 URL 放在哪裡」）、一個不帶使用者名稱、密碼、
  query 或 fragment 的 `http` 或 `https` URL（重複同一個角色即可給出備援，依序嘗試，最多四個），或一個檔案的
  絕對路徑，它會被複製、在雜湊的同時只讀一次，從不移動或連結。
- `--allowed-host HOST`（可重複）放行一個目的地規則原本會拒絕的院內鏡像；使用 `default` 時，
  `ontology.allowed_hosts` 列出的主機也會一併放行。
- `--job-id` 與 `--progress-file` 是服務的 job runner 傳入的；手動執行時，命令會取一個 runner 格式的 job id
  （`sources-<YYYYmmdd>-<HHMMSS>-<6 hex>`，UTC），不寫進度檔。

檔案依角色順序逐一處理。每一個都完整地落到這個工作自己的暫存（`<sources-dir>/.incoming/<job id>/`），受該角色
的大小上限（250 MB；MONDO 為 1 GB；MB = 10^6 bytes）與每個 URL 30 分鐘的限制，並由建圖本身的讀取器檢查：本體由
loader 檢查（含角色與 imports 檢查）；註解檔由 parser 的 scan 檢查，它會拒絕 HTML 頁面、另一個註解角色的檔案，
以及沒有任何一列含 `HP:` term 的檔案。被拒絕或失敗的 URL 會換下一個；已完整送達但檢查失敗的檔案則不會。只有
建圖能讀的檔案才會保留：

```
<sources-dir>/<role>/<sha256>/<mondo.obo | hp.obo | phenotype.hpoa | genes_to_phenotype.txt>
<sources-dir>/<role>/<sha256>/receipt-<YYYYmmddTHHMMSSZ>-<job id>.json
```

它所在的資料夾以 SHA-256 命名，因此同樣的 bytes 取得兩次是一個檔案、兩份收據，不同的 bytes 則是新資料夾；
不會取代任何東西。收據（權限 0644，從不改寫）說明檔案如何取得（`method`：`download`、`upload`、
`server_file` 或 `adopted`）、從哪裡取得（`locator`，以及 `resolved` 中的轉址各跳，不含任何簽章 query）、
何時取得（`acquired_at`）、它宣告的版本（`declared_version`；`genes_to_phenotype.txt` 沒有）、檢查所計的數目，
以及所屬工作。收據不屬於 workspace：建置的 `kg.provenance.json` 記錄每個檔案的 digest（§4.4），收據可依該
digest 找回。命令每個角色印一行，例如 `MONDO: kept b5a3d8485786 (download, 53,442,278 bytes)`，或它到達的
層級以及沒有保留的原因。

| 結束碼 | 意義 |
|---|---|
| 0 | 每個檔案都保留了 |
| 1 | 有檔案沒有保留；其他的保留了，每一行說明原因 |
| 2 | 參數或設定錯誤；什麼都沒做 |
| 130 | 被取消（Ctrl-C），或啟動它的服務已不在：不再保留任何東西，這個工作的暫存被移除，之前已保留的仍在 |

**2026-11-29 的官方來源。** 四個 `default` URL（`DEFAULT_ONTOLOGY_SOURCES`）在一台 CPU 容器上 15 秒內全部
取得並保留；每個 PURL 經 github.com 轉址三跳到該版本的 asset：

| 角色 | 版本 | 大小 |
|---|---|---|
| `mondo` | `releases/2026-11-03`（58,714 個 term） | 53,442,278 bytes |
| `hpo` | `hp/releases/2026-09-01`（19,894 個 term） | 10,863,613 bytes |
| `phenotype_hpoa` | `#version: 2026-09-02` | 35,816,037 bytes |
| `genes_to_phenotype` | 沒有宣告 | 20,821,704 bytes |

這些是當天的版本，大小隨每次發布而變。HPO `2026-09-01` 有 22 個非 ASCII 位元組，載入時會印出 pronto 的警告
「unsound encoding, assuming ISO-8859-1 (73% confidence)」。名稱仍以 UTF-8 讀出，結果正確（那次建出的圖中
`HP:5200418` 是「Folie à deux」），所以這個警告不需要處理（BACKLOG 75）。

**建置 workspace：`scripts/build_knowledge_graph.py` 的改變。**

- **已存在的 `--workspace` 在讀取任何東西之前就被拒絕**，即使是空資料夾也一樣，訊息為「… is already there,
  and a build never replaces anything: a workspace is published whole under a name nothing holds, or not at all.
  Choose another name, or move it away if it is not wanted.」**不再就地重建任何東西**：原本重建到同一個資料夾的
  自動化現在會明確失敗；每次建置請給新的名稱。建置寫入目標旁邊一個隱藏的暫存資料夾（`.build-<pid>-<8 hex>`，
  從不被列為 workspace），完整檢查 workspace，再以一個不取代任何東西的步驟改名為它的名稱；失敗、拒絕或取消
  都會移除暫存資料夾。
- **`--workspace NAME` 或 `--workspace PATH`**（2026-12-09，第二輪），與 `train_model.py --workspace` 同一
  意義：不含路徑分隔符且非絕對路徑的名稱，是目前生效的 Workspaces 資料夾（§4.12）中以該名稱建立的新
  workspace，位置與名稱規則都與 Datasets › Workspaces 的 Build workspace 相同；沒有生效的 Workspaces 資料夾
  時拒絕。含路徑分隔符或絕對路徑的值照舊是路徑；`./NAME` 建在目前目錄下。*之前單純的名稱會被當成目前目錄
  下的路徑：在 checkout 中執行時，workspace 會發布在 checkout 的根目錄。*
- **新旗標。** `--phenotype-hpoa-path` 與 `--genes-to-phenotype-path` 指名註解檔（各自退回 `--external-dir`
  中的固定檔名）。`--expect-sha256 ROLE=HEX`（可重複）給出一個角色的檔案必須具有的 SHA-256，不論檔案是由路徑
  指名，還是由建置選出（從 roots、快取或下載取得的本體）：bytes 不符的檔案會被拒絕，什麼都不發布。
  `--job-id` 與 `--progress-file` 是 job runner 用的。
- **讀取任何東西之前的檢查一次說出所有問題**：名稱已被占用、特徵寬度、兩個樣本數、驗證比例與 seed，用的是
  服務本身檢查（`workspace_builds.check_build_form`）的措辭。
- **樣本數必須涵蓋每一個被分配的疾病。** 分配多少疾病要等圖建好才知道，所以太小的樣本數會在那時、發布之前
  被拒絕，什麼都不寫出。在上面的官方來源上，以 `--val-disease-fraction 0.2`，8,442 個疾病分到訓練、2,111 個
  分到驗證，示範資料的 `--num-train 200 --num-val 50` 約 30 秒後被拒絕。手動執行時的措辭是「--num-train is 200,
  which cannot cover the 8,442 diseases allocated to training. Every allocated disease must receive at least one
  sample. Nothing was written.」；Datasets 的建置則以欄位的標籤指名它（「✕ Not built: Train samples is 200, which
  cannot cover the 8,442 diseases allocated to training.」）。*（2026-11-30：那次執行在 `d73926d`，印出的是 T08
  修正之前的措辭「--num-train=200 cannot cover 8442 allocated diseases; …」；規則與它拒絕的內容不變。）*以
  `--num-train 10000 --num-val 2500` 建置在那台容器上花了 58 秒（記憶體峰值約 3.1 GB），寫出 262 MB 的
  workspace：57,279 個節點、619,826 條邊。
- **發布就是提交點。** 從發布前的最後一次檢查起，Ctrl-C 會被暫緩：建置以「已發布」結束（結束碼 0，印出摘要），
  絕不會只做一半。

| 結束碼 | 意義 |
|---|---|
| 0 | 已發布 |
| 1 | 被拒絕或失敗，包括本節的拒絕（已存在的 `--workspace`、digest 不是所給的那個的檔案、無法涵蓋被分配疾病的樣本數）；什麼都沒發布 |
| 2 | 本體選擇或設定的拒絕（§4.5 中本節之前的各小節），或被參數解析器拒絕的命令列；什麼都沒發布 |
| 130 | 在提交點之前被取消（Ctrl-C）；什麼都沒發布，暫存已移除 |

從來源檔資料夾建置時，指名每個檔案及其 digest：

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

它的 `kg.provenance.json` 會含有與來源檔資料夾相同的四個 digest。不給路徑旗標時，建置照舊用自己的方式取得：
註解檔來自 `--external-dir`，本體來自 roots 與快取，或下載到快取（上面所述），這不會寫出收據。

**收據中的版本、指定版本的取得與單一解析（KG K01 第一部分，2026-12-20；BACKLOG 123；在 `wt/k` 上，未合併進
`main`，未經外部審查、未在 GB10 上驗收、也未部署）。**

- **每份新收據都記錄它的檔案屬於哪一個版本**，以五個選填欄位放在較舊版本所讀的 13 個欄位之後（收據格式
  `shepherd-source-receipt/1`、它的取得方式、層級與角色都不變，因此每個較舊版本仍讀得懂）：`release`
  （`YYYY-MM-DD`，或 null）、`release_basis`（`declared`：檔案自己宣告；`requested`：檔案什麼都沒宣告，而
  指定版本的取得要求了它；`unreadable`：檔案宣告了一個規則不認為是版本的值；`none`：沒有宣告，也沒有要求）、
  `release_request`（指定版本的取得所要求的版本；其他情況為 null）、`product`（下載的：所要求位址的最後一段，
  例如 `hp.obo` 或 `mondo-base.obo`，絕不取轉址的；匯入資料夾或 Check 的檔案：它自己的名稱）與
  `release_rule`（`release-of/1`）。依 `release-of/1`，HPO 與 MONDO 屬於其 `data-version` 中
  `releases/YYYY-MM-DD` 那一段的日期，`phenotype.hpoa` 則屬於其 `#hpo-version:` 行的那一段（它所依據的 HPO
  版本；它的 `#version:` 仍是它宣告的版本）。沒有那一段的宣告（`v2026-09-01`、只有日期、只有 `#version:` 而沒有
  `#hpo-version:`）絕不猜測。K01 之前寫的收據沒有這五個欄位，也絕不改寫；讀取時可依規則讀出它的版本，標示為
  「read now」（建置表單會在第二部分顯示）。收據中這個版本讀不懂的欄位會顯示為「not readable」，絕不使檔案
  變得不可用。
- **指定版本的取得**（`--release ROLE=RELEASE`，可重複）：該角色恰好只取一個 SOURCE，一個 URL 或
  `default`，也就是目前設定之來源的版本位址（`src/ontology/settings.py` 的 `RELEASE_ADDRESSES`，每個內建 URL
  一個範本；表中沒有的設定 URL 會被拒絕，此時請給出該版本的位址）。只有一個位址，絕不備援：第二個 SOURCE 會被
  拒絕（結束碼 2，「a release is fetched from one address, never a fallback」），不是 `YYYY-MM-DD` 的版本也會
  在它被用於任何位址之前就被拒絕。只有當檔案宣告了所要求的版本，或完全沒有宣告時（此時收據寫
  `requested`），檔案才會保留；另一個版本（「it is HPO release 2026-09-01, not 2026-06-01, so it is not
  kept」）或規則讀不懂的宣告會在 `format_ok` 被拒絕，什麼都不保留。**`RELEASE_ADDRESSES` 中的位址是上游的慣例，
  這裡沒有對照真實版本檢查過（沒有網路，2026-12-20）**：錯誤的位址只會造成拒絕（404，或宣告了另一個版本），
  絕不會保留另一個版本；依賴它之前，請在有網路的機器上為每個角色檢查一個真實版本。

  ```bash
  python scripts/acquire_sources.py --release hpo=2026-09-01 hpo=default
  ```

  服務對指定版本取得的 Retry 會從其工作所記錄的位址取得，絕不使用目前設定的來源，並說明是哪一個位址；
  啟動這種取得的 Datasets › Sources「Get a release…」在第二部分提供。
- **`build_knowledge_graph.py --sources-dir DIR`**（與 `--source` 一起使用）：每個 `--source ROLE=SHA256`
  都在該資料夾中尋找，並像 `acquire_sources.py --sources-dir` 一樣檢查並與其他資料夾分開；不給它時，照舊在
  目前生效的來源檔資料夾中尋找。只給 `--sources-dir` 而沒有任何 `--source`，或給了其規則拒絕的資料夾，會以
  結束碼 2 結束，什麼都不讀也不寫。Datasets › Workspaces 的 Build workspace 與部署 probe 現在都恰好用這些
  旗標啟動建置（絕不用路徑旗標），因此服務、probe 與命令列都由同一個已存檔案的解析來建置。
- **由路徑指名之檔案的建置**（`--mondo-path`、`--external-dir`、roots 與快取）仍可使用，並在結尾印出
  「Built from files named by path (mondo, hpo): no receipt says where they came from. Name stored files with
  --source ROLE=SHA256.」結束碼不變。建議依 digest 指名已存的檔案：

  ```bash
  python scripts/build_knowledge_graph.py --workspace hpo_2026_09 --sources-dir /srv/shepherd/sources \
      --source mondo=<sha256> --source hpo=<sha256> \
      --source phenotype_hpoa=<sha256> --source genes_to_phenotype=<sha256> \
      --generate-samples --num-train 10000 --num-val 2500 --val-disease-fraction 0.2
  ```

  每個檔案如何被指名，以及其收據的事實，會寫進 `workspace_build.json`（§4.12「建置時間：
  `workspace_build.json`」）；`kg.provenance.json`、綁定的檔案與資料集指紋，都與 K01 之前以相同檔案建置的相同。

*2026-12-21（KG K01 第二部分，BACKLOG 123；在 `wt/k` 上，位於 N3 的合併之上，未合併進 `main`，未經外部審查、未在
GB10 上驗收、也未部署）：*儀表板現在會啟動並顯示上述內容。Datasets › Sources 的 **Get a release…**（僅限操作者）
把指定版本的取得設為某個角色在下一次 Get 中的部分，從目前設定之來源的版本位址取得；該來源沒有版本位址時，從所給的
位址取得；Get 旁的那一行會在擷取任何東西之前說明從哪裡取得。New workspace… 以版本指名每個檔案，對較舊收據讀出的
版本標示「(read now)」，並在建置之前顯示 HPO 三者。workspace 的細節提供 **Build from these sources…**，它以該
workspace 資料集紀錄所指名的四個檔案打開 New workspace…，並如上所述依 digest 建置。見 §4.14「Datasets：
Workspaces、Sources 與 Evaluation data」。

*2026-12-21（KG K01 第二部分修正第 1 輪，BACKLOG 123；同上）：* 系統拒絕讀取所保存之 `hp.obo` 或 `mondo.obo` 的
建置，在它的最後一行、它的工作與建置表單的「Not built」那一行，以類別與管理員的步驟說明，唯讀的瀏覽器與操作者
相同：「<該檔案> cannot be read (permission to read it is denied). Ask the administrator to check the file's
permissions, then try again.」（頁面照舊以資料夾名稱稱呼伺服器路徑）。原本顯示系統的文字（「could not be read
(PermissionError: [Errno 13] …: '<路徑>')」）。服務日誌中有該檔案與例外。

*2026-12-21（KG K01 第二部分修正第 2 輪，BACKLOG 123；同上）：* 建置在它自己讀取四個輸入檔之處（本體在載入時，即
辨識它的檢查之後，含開啟檔案數上限；註解檔在解析時）被系統拒絕讀取時亦同，不論檔案是以 `--source` 或路徑旗標指名，
或是 Datasets 的建置：「The HPO ontology (hp.obo) cannot be read (permission to read it is denied). Ask the
administrator to check the file's permissions, then try again. Nothing was written.」（結束碼 1；註解檔為「The
disease annotation file (phenotype.hpoa) cannot be read (…)」）。原本以 Python 的 traceback 結束，其中帶有系統的
文字與檔案路徑，工作與建置表單則顯示「An unexpected error, written to the service log with this job's whole output
(job …)」與「Ref: PermissionError」。對建置以類別說明的拒絕，工作的輸出不再有那一行；服務日誌保有完整輸出，例外
記錄一次。

*2026-12-21（KG K01 第二部分修正第 3 輪，BACKLOG 123；同上）：* 系統在辨識本體檔的檢查時就拒絕讀取它（例如建置前
已改變權限）的建置亦同：「The HPO ontology (hp.obo) cannot be read (…)」（結束碼 1），原本以「Ontology selection
stopped the build:」加上檔案的伺服器路徑與上面修正第 1 輪的文字結束（結束碼 2）。在根目錄或本體快取中尋找本體的
建置，不會略過那裡系統拒絕讀取、且檔名指出該本體的檔案：它以同樣的文字停止，什麼都不下載；原本會略過該檔案，改從
設定的來源下載（發布另一個版本的 workspace），離線時則以下載的錯誤結束。地區設定的編碼不是 UTF-8 的工作（ASCII
地區設定、Windows 的 cp950）也不會在紀錄、狀態與「Not built」那一行顯示 Python 的文字；服務日誌以「|: 」標示這類
拒絕的 traceback。

*2026-12-21（KG K01 第二部分修正第 4 輪，BACKLOG 123；同上），更正前一段：* 前一段的「不會略過」只對檔名指出該本體的檔案
成立。現在建置不會略過通往輸入檔途中系統拒絕的任何東西，而是以拒絕的類別與下一步停止，結束碼 1，什麼都不下載、
不發布：它搜尋的資料夾（設定的根目錄、本體快取）無法列出或檢查時（「The folder cache, searched for the HPO ontology,
cannot be listed (permission to list it is denied). …」；原本會略過它，下載並發布另一個版本，或以 Python 的文字
結束）；那裡任何副檔名為本體、不是隱藏檔、而系統拒絕檢查或讀取的檔案，不論檔名為何（「The file hp_2026-09-01.obo,
in a folder searched for the HPO ontology, cannot be read (…)」）；那裡的檔案是循環的符號連結時（「The HPO ontology
(hp.obo) cannot be checked (the system could not check it). …」）；以路徑旗標或 `--external-dir` 指名、而所在資料夾
此帳號無法搜尋的檔案（「The gene annotation file (genes_to_phenotype.txt) cannot be checked (permission to check it
is denied). …」；原本是 Python 的文字）；以及 `--force-download` 或備援下載，它對快取的檢查相同，在下載任何東西之前。
本身就是循環符號連結的指名檔案，仍顯示為不存在（「does not exist」、「was not found」）。下載到此帳號可讀但不可寫
的快取，仍以系統的文字結束（這是寫入，不在此列）。建置開始後才發生的 source files folder 或已保存檔案的拒絕，建置
工作的紀錄與狀態不再多出「An unexpected error … Ref: PermissionError」。

*2026-12-21（KG K01 第二部分修正第 5 輪，BACKLOG 123；同上），更正前一段：* 下載到此帳號可讀但不可寫的快取，不再以
系統的文字結束：建置在下載任何東西之前停止，「The folder cache, searched for the MONDO ontology, cannot be written
(permission to write it is denied). Ask the administrator to check the file's permissions, then try again. Nothing
was written.」（快取不存在、而其所在資料夾此帳號不可寫時為「cannot be created」）。它搜尋的資料夾（設定的根目錄、
快取）是循環的符號連結時，建置也會停止（「cannot be checked (the system could not check it)」），原本會略過它，
下載並發布另一個版本。兩個本體都先選定、每個註解檔都先開啟一次，才下載任何東西，所以其中任何一個被拒絕時，什麼都
還沒下載。`--sources-dir` 或目前生效的 source files folder 是循環的符號連結時，顯示「cannot be resolved (the system
could not resolve it). Ask the administrator to check the service log for the cause, then try again.」，原本是 Python
的文字。被拒絕的保存處資料夾以它保存的檔案指稱，「--source hpo: the directory for the hpo file 620f4c4f08ec cannot be
listed (…)」，不再顯示伺服器路徑（Datasets › Sources 與匯出的規劃也這樣說）。建置工作的紀錄、狀態與「Last output」
不再包含拒絕的日誌行（它寫出檔案的伺服器路徑）；服務日誌在「|: 」之後保有它。建置自己的進度行仍寫出檔案的路徑。

**`scripts/setup_demo.py`** 以同樣方式發布示範資料，並**拒絕已存在的示範資料**（結束碼 1，什麼都不寫出：
「setup_demo: refused: … is already there, …」）：把它移走，或用 `--output-dir` 指名另一個資料夾。以前它會
就地改寫沒有訓練紀錄的示範資料。

**在兩個 A/B 槽位都帶有這份程式碼之前**，不要在兩個槽位共用的 workspaces 資料夾上執行另一個槽位的
`build_knowledge_graph.py --workspace` 或 `setup_demo.py`：那份較舊的程式碼仍會就地重建沒有 checkpoint 的
workspace，不在這項保證之內。

## 4.6 建圖與服務寫出的檔案權限

split manifest、`kg.provenance.json`、evaluation ledger、UI 設定檔以及本體快取，
都是先寫進暫存檔再換名到位，讀取的一方不會看到寫到一半的檔案。
它們發布時的權限，與一般 `open()` 寫出時相同：

- **新建的檔案**：依目錄的規則，也就是 umask（常見是 `022`，產生 `0644`）；目錄
  設有 default ACL 時則依 ACL。
- **覆寫的檔案保留原本的權限**：操作者設成 `600` 的仍是 `600`，群組共享的 `640`
  仍是 `640`。

2026 年 9 月起到這次修正之前，這些檔案發布時是 `0600`，只有寫入的帳號能讀。那段期間
寫出的檔案會維持原本的權限；如果服務用另一個帳號讀取，請對它們執行一次 `chmod 644`
（或在共享群組下用 `640`）。

**換名無法重現的部分。** 覆寫後的檔案其實是一個新檔：擁有者是寫入的帳號，群組是該帳號
的群組（目錄設有 setgid 時則是目錄的群組），舊檔上的延伸 ACL 項目不會被複製。如果服務
和建圖用的是不同帳號，請讓兩者共用一個群組並把 workspace 目錄設為 setgid，或在目錄上
設定 default ACL。讀取的帳號也需要檔案上層每一層目錄的搜尋（`x`）權限。

**寫入期間**，暫存檔就已經具有發布後的權限，所以能讀這個檔案的人，也能讀到寫到一半的
內容。另外，**這些目錄不可讓不信任的帳號寫入**：能在目錄裡改名的帳號，可以在檔案寫完
到換名之間把它換掉，這一點在這次修改之前就是如此。

## 4.7 診斷結果是由什麼產生的：served identity（自 contract M3c 起）

自 contract M3c 起（2026-10-16），每一個診斷結果都帶有 **served identity**：產生它的
checkpoint、圖、workspace manifest、最短路徑項與 dataset record，以 digest 或識別碼標明，
再加上評分模式與實際生效的 serving 設定——**每個部分都用文字寫出自己的狀態**。pipeline
是從建置時實際讀取的內容組出這份身分，產生結果時不會重新雜湊任何檔案，也不會用
「unknown」填空。

### 診斷回應的變更

`POST /api/v1/diagnose`：

- **移除 `model_version`**，沒有任何替代字串。不論服務的是什麼，它永遠是 `1.0.0`。
  有讀取它的用戶端必須停止讀取。
- **新增 `served_identity`**，而且一定存在。它複製自這個回應所依據的那個結果，絕不取自
  服務的共享狀態，因此請求進行中剛好發生的 reload 不會改掉它的標示。
- **它永遠不是 `null`**（自 K7 起）：每一個回答都來自模型。沒有服務任何 pipeline 時——什麼都
  沒設定、只指定了圖而沒有模型、或建置失敗——`/api/v1/diagnose` 回 503 並附上原因，`/ready`
  也一樣；`/health` 維持 200，讓服務能啟動、能載入模型。過去在什麼都沒設定時回傳的示意用
  「demo 回答」（`demo/v1`、`Pipeline not fully initialized - using mock data`）已移除。

服務本身的版本（`/health`、`/` 與 Swagger 標題中的 `1.0.0`）是 API 的版本，不是所服務
內容的身分。

### 診斷回應是結果聯集中的一種類型（Batch 4；任務類型自 K3–K4 起）

`POST /api/v1/diagnose` 回傳一種結果，由 `result_kind` 標明，`result_schema_version` 為 3
（`docs/working/results-review/SPEC_1_RESULTS_REVIEW.md` §2.1）。類型取決於所服務的模型；
每種類型只帶自己的值，並拒絕其他類型的欄位。格式版本隨回應外形改變：自 K8-4r 起為 3，標明
K8-4 的變更，即 served identity 的 `shortest_paths` 只留下 `state`（`build_id` 與 `max_hops`
已移除）。版本 2 的嚴格用戶端會在這個欄位拒絕版本 3 的回應，並列出不同的鍵；診斷頁的
Markdown 報告會寫明所保存回應的版本。

| `result_kind` | 何時回傳 | 每個候選的值 | 結果層級欄位 |
|---|---|---|---|
| `disease_task/v1` | 服務的是為疾病任務 finetune 的模型 | `score`，疾病 head 的分數（在 [−4, 0]，未校準），涵蓋模型圖視圖中的每個疾病；證據欄位只解釋該列，不改變分數或順序 | `tie_policy` |
| `gene_task/v1` | 服務的是基因任務模型；它排序請求的 `candidate_genes` | `score` = η × `embsim` + (1 − η) × `sp_similarity`；`embsim`；`sp_similarity`；`mean_distance`，從模型圖視圖算出的精確平均跳數距離 | `sp_bounds`、`tie_policy`（η 為 served identity 的 `settings.eta`） |
| `patients_like_me/v1` | 服務的是 patients-like-me 模型，並指定參考 cohort 版本 | `similarity`（在 [−4, 0]，未校準）；`case_id`、紀錄的 `phenotypes`、診斷與 `causal_genes` | `reference_cohort`、`tie_policy` |

路徑推理的回答（`path_reasoning/v1`，沒有模型而只服務圖）與 demo 回答（`demo/v1`）自 K7 起
已移除：沒有模型就沒有回答（503，見上）。沒有 model spec 的 checkpoint 過去所用的 mixture
回答（`served_mixture/v1`：`served_score`、`model_term`、`sp_term`、`eta`、
`candidates_reached`）自 K8-4 起已移除：這類檔案在載入時就被拒絕（見下「沒有模型就沒有回答」）。

- **已移除，沒有別名：** `confidence_score`、`gnn_score`、`sp_score`、`reasoning_score` 與
  `confidence_label`（改為 `evidence_label`，`evidence_package` 內也一樣）。原本讀取這些欄位
  的用戶端，改讀該類型自己的欄位。
- **拒絕條件。** 服務無法計算的模型分數（圖中有、但節點對應中沒有對應列的表型）或不是有限值的
  分數，會拒絕整個結果：HTTP 500，
  `error` 以代碼開頭（`MODEL_TERM_UNAVAILABLE: …`、`NON_FINITE_SCORE: …`）。在已驗證的
  workspace 上不應出現這些狀態。圖中沒有任何表型的輸入照舊被拒絕（`No valid phenotypes after
  validation`）。未知的 id 一律列在 `phenotype_input.unknown`；請求有回答時也會以警告
  寫明（`Unknown phenotype: …`），沒有任何已知 id 時，警告就是那則拒絕。
- **`phenotype_input`**（收到的、未知的、移除的重複項、實際使用的）會出現在回應中；在表型
  對應之前就被拒絕的請求，該欄為 null。

### 組成部分與狀態

```json
"served_identity": {
  "scoring_mode": "disease_task",
  "checkpoint": {"state": "verified", "sha256": "<所讀 checkpoint 的 SHA-256>"},
  "graph": {"state": "verified", "kg_sha256": "<kg.json 的 SHA-256>",
            "split_manifest_sha256": "<split_manifest.json 的 SHA-256>"},
  "shortest_paths": {"state": "absent"},
  "dataset_record": {"state": "verified", "origin": "files",
                     "sha256": "<kg.provenance.json 的 SHA-256>"},
  "settings": {"device": "cuda:0", "device_requested": "auto", "eta": null,
               "max_path_length": 4, "path_length_penalty": 0.9,
               "max_paths_per_candidate": 10,
               "use_direct_path_optimization": true,
               "phenotype_normalisation_version": 1}
}
```

**服務中的模型一律從 checkpoint 讀入，建立在連同 dataset record 一起驗證過的 workspace 之上**
（自 K7 起），所以這三個部分各只有一種狀態；只有最短路徑部分會變，而且跟著評分模式走。

| 部分 | 狀態 | 意義 | 值 |
|---|---|---|---|
| `checkpoint` | `verified` | 模型由一次讀取的 checkpoint 建成，且其紀錄與正在服務的圖相符（contract M2.4） | `sha256`：那次讀取的 digest |
| `graph` | `verified` | `kg.json` 與 `split_manifest.json` 各讀一次，且圖的 digest 與 manifest 相符 | `kg_sha256`、`split_manifest_sha256` |
| `shortest_paths` | `computed` | 基因任務的精確跳數距離，在程序內從模型的圖視圖算出（沒有距離表） | 無 |
| | `absent` | 沒有最短路徑項參與評分（疾病與 patients-like-me 任務） | 無 |
| `dataset_record` | `verified` | manifest 綁定、且指向正在服務之圖的紀錄（§4.4） | `origin`（`files` 或 `synthetic`）；`kg.provenance.json` 的 `sha256` |
| `scoring_mode` | — | `disease_task`、`gene_task` 或 `patients_like_me`：所服務模型的任務 | |
| `settings` | — | 會改變分數的 serving 設定，以實際生效者為準 | 見下 |

checkpoint 的 `supplied_in_memory` 與 `absent` 狀態、圖的 `unverified` 與 `in_memory` 狀態，
以及 `absent` 的 dataset record，自 K7 起已隨記憶體交入的介面與產生它們的路徑推理回答一起
移除。最短路徑的 `verified` 狀態及其 `build_id` 與 `max_hops`，以及評分模式
`gnn_plus_shortest_path` 與 `gnn_only`，自 K8-4 起已隨產生它們的 mixture 一起移除。

`settings`：

- `device`：模型實際在哪裡執行——torch 對其參數所在裝置的名稱（`cuda:0`、`cpu`）。
- `device_requested`：要求的是什麼——沒有指定時為 `auto`，或 `cuda`、`cuda:N`、`cpu`
  （§4.8）。
- `eta`：實際生效的混合權重——基因任務的 η（取自其 model spec）；疾病與 patients-like-me
  任務不做混合，為 null。
- `max_path_length`、`path_length_penalty`、`max_paths_per_candidate`、
  `use_direct_path_optimization`：路徑探索與路徑評分——疾病列所顯示的證據路徑。路徑彙總設定（`aggregation_method`）自 K7 起已移除：不再有任何
  東西依路徑分數的彙總排序。
- `phenotype_normalisation_version`：評分前套用於表型清單的規則版本（目前為 `1`）。

各部分不能互相矛盾：每種評分模式恰有一種最短路徑狀態（`gene_task` 為 `computed`，其餘為
`absent`），與此不符的身分在建立時就被拒絕。

### pipeline 狀態裡的同一個欄位

`GET /api/v1/pipeline/status` 會針對目前載入的 pipeline 帶出 `served_identity`，與其他
欄位並列（`scoring_mode` 與 `eta_effective`，分別等於身分的評分模式與 `settings.eta`；
`dataset_record`；含 `device` 的 `checkpoint_meta` 等）。沒有載入任何東西時為 null。**狀態也說明
服務進行到哪裡**（自 2026-11-12 的 ops-wiring 輪起）：`serving`（`not_loaded`、`serving`，或停止
正讓已接受的診斷跑完時的 `stopping`）、`loading`、`in_flight`（仍在執行的已接受診斷）、
`holds_gpu_lock`（本服務的 CUDA 推論持有 GPU 鎖；不含鎖的路徑，這條路由是開放的）與
`not_serving_reason`（`/diagnose` 與 `/ready` 拒絕時用的原因，有模型在服務時為 null；不含任何
路徑），以及自該輪的 B4 階段（2026-11-14）起的 `not_serving`：同一個原因的各部分（`state`：
`stopping`、`loading`、`not_loaded`、`stopped`、`load_refused` 或 `startup_refused`；`lead`，它的
開頭用語；`at`；`model_sha12`；有模型在服務時為 null），Diagnosis 卡片據此顯示狀態與開頭說明。
`weight_transfer`（同樣自 B4 起）是所服務 checkpoint 紀錄的 weight transfer，與模型清單顯示的
相同，每個部分為可訓練或凍結，在載入時讀取一次；沒有服務任何模型或紀錄沒有記載時為 null。距離表與
mixture 的欄位（`sp_ready`、`eta_configured`、`sp_max_hops`、`sp_hop_bound_source`、
`sp_kg_binding`）以及 `fingerprint_warnings` 自 K8-4 起已移除。**狀態描述的是現在載入的
東西，reload 會換掉它。** 要知道某個結果是由什麼產生的，請讀那個結果自己的
`served_identity`，或它的報告與 CSV，而不是狀態。

### 怎麼讀

- **正常的部署**應該是：checkpoint `verified`、圖 `verified`、dataset record `verified` 且
  來源為 `files`、任務的評分模式（`disease_task`、`gene_task` 或 `patients_like_me`）及其
  最短路徑狀態、裝置 `cuda:0`，要求的是 `auto` 或 `cuda`。
- **把 digest 與你部署的檔案比對**：checkpoint、`kg.json`、`split_manifest.json` 與
  `kg.provenance.json` 的 SHA-256 應與身分中的 digest 相同。
- **其他情況都會明寫，不會隱藏**：來源 `synthetic` 表示這是產生出來的 workspace，不是臨床
  資料（§4.4）；裝置 `cpu` 是明確要求的（§4.8）。
- **它不證明什麼**，以 contract 的宣稱界線顯示在身分下方（原文照錄）："Checked: these
  files are the ones their records name, and the records agree on the relations marked ✓.
  Not checked: who changed them, or anything a person able to edit both files and records
  could alter." 儀表板的身分抽屜以 "● verified" 標示已驗證的部分，它的宣稱界線也以這個標記
  取代 ✓。

### 沒有模型就沒有回答

自 K7 起，沒有模型就不會只服務圖（路徑推理的退路已移除，未決的政策問題 B-2 隨之結案），
也不再服務以記憶體交入的模型或圖。只設定 `SHEPHERD_KG_PATH` 而沒有
`SHEPHERD_CHECKPOINT_PATH`、或什麼都沒設定就啟動的服務，不會發布任何 pipeline：
`/api/v1/diagnose` 與 `/ready` 回 503 並附上原因，`/health` 回 200，Diagnosis 頁面提供
「Load a model…」。reload 失敗時，使用中的模型與其就緒狀態維持不變。**診斷從不載入模型**（自
ops-wiring 輪起）：載入是啟動的事（環境裡設定的模型）或操作者的事（reload）。原因會說明服務處於
哪種狀態：沒有載入、正在載入、停止正讓已接受的診斷跑完（"Inference is stopping …"）、推論已被操作者
或重啟停止、某次載入被拒絕，或啟動時設定的 pipeline 無法初始化（被 GPU 鎖擋下時指出持有者）；建置被
拒絕的細節在服務日誌與操作者的 reload 回應中，不在這個開放的原因裡。

**沒有 model spec 的 checkpoint（ShepherdGNN 歷史檔）在載入時就被拒絕**（自 K8-4 起）：啟動時，
以及帶或不帶任務的 reload，都在建出任何模型之前拒絕，原因為 "written before the model spec:
not readable by this build; start a new run"（自 K8-7b，2026-11-08 起，拒絕這類檔案時一律用這一句）。
provenance contract 之前的檔案連訓練輸入也沒有紀錄，會先因此被拒絕（"records no
training_input_digests"）。被拒絕的啟動不發布任何東西（503，見上）；被拒絕的 reload 讓使用中的
模型繼續服務。這些檔案仍留在磁碟上，連同其 SHA-256、紀錄與使用紀錄一起列出，作為本版無法讀取的紀錄
（「Record not readable」，附上那一句；自 K8-7b 起不再是「History · never run」）；過去服務它們的
mixture 已移除。

**紀錄以兩種方式指稱同一份輸入的 checkpoint 也同樣被拒絕**（自 K8-4r 起），例如
`data_roles.kg` 與其 `training_input_digests.kg` 不同："the record contradicts itself:
data_roles.kg … differs from training_input_digests.kg …"。服務、量測與訓練（finetune、resume、
extend、branch）都經由同一個讀取器讀取紀錄，所以不論兩項聲明中哪一項有誤，都不會使用這種檔案。
同一張圖上以不同病例訓練的兩個模型不受影響：各自的紀錄都前後一致。

### Diagnosis 分頁與其匯出

WebUI 顯示的是**結果自己的身分**，絕不是狀態的：

- **結果上方的橫幅**，每個不可漏看的狀態一條：`Synthetic workspace: not a clinical
  result.`，以及回應沒有這個欄位時（M3c 之前的伺服器）的 `What produced this result was not
  reported.`；自 T06 起為句首大寫（以標記與色調凸顯，不靠全大寫）。沒有訓練模型與 demo 的橫幅
  自 K7 起、沒有最短路徑表的橫幅自 K8-4 起，已隨它們描述的回答一起移除。
- **結果上方的標記（badge）**（自 M5-2 起）把結果的整個身分逐項與「Model in use」卡片最近一次
  讀到的使用中模型比對："Produced by the model in use"、"Produced by an earlier model or
  pipeline — N parts differ ›"，或附一個原因的 "Cannot check against the model in use yet"。
  它的 › 會在「This result」上打開身分抽屜：每一項與目前使用中的對照、可 Copy 的完整 digest
  與宣稱界線；"Not a certified medical device; decision support for a qualified clinician."
  由結果底部說一次，抽屜打開時它就在旁邊（§4.14「Diagnosis (clinical)」）。
- **查詢實際使用的表型**（自 T02 起；名稱自 T06 起）：警告之下，"Used (n)" 列出結果計分的表型，
  名稱在前、id 淡色在後；"Not used (n)" 列出每個沒有使用的項目與原因（不是 HPO id、不在模型的圖中、
  重複）。名稱取自所服務的圖，在結果到達時讀取，且只在所服務的圖就是結果自己的圖時（以其
  `kg_sha256` 判斷）；否則頁面只顯示 id。報告（"Phenotypes used"、"Phenotypes not used"）與 CSV
  （下文）說同樣的事。
- **目前服務的是什麼**顯示在頁面的「Model in use」卡片上（§4.14）。自 M5-2 起，Model
  Configuration 折疊區（其路徑欄位、Load / Reload、Save Config 與 Reset）以及頁首的
  「Serving now」一行都已移除：操作者以卡片上的「Change model…」更換模型，它列出伺服器的
  workspace 與其 checkpoint，只重新載入伺服器列出的項目。Save Config 的路由
  `/api/v1/pipeline/config` 已退役（自 2026-11-12 的 ops-wiring 輪起）：它寫的檔案在啟動時與
  任何頁面上都沒有人讀。你手上的 `.shepherd_ui_config.json` 維持原樣，也沒有任何東西記住「上次的
  模型」（§4.11「CUDA 推論持有這把鎖」）。
- **Markdown 報告**在候選之前有「What produced this result」段落：同樣的橫幅、一個
  Part | State | Value 表格（digest 完整寫出，`sha256:<64 hex>`）、宣稱界線與固定聲明。
  缺少的部分寫成它的狀態與原因，絕不留白。它保留推論時間（"Inference time (ms)"，頁面自 T06
  起不再顯示），以及疾病的 "Phenotypes" k/N 與具名的直接路徑。
- **表格上方的類型標籤**說明 Score 欄是什麼："Disease task model: every disease of the
  model's graph ranked by its Score (uncalibrated); paths only explain the rows shown"、
  "Gene task model: your candidate genes ranked by their Score (uncalibrated), the model's
  similarity mixed with shortest-path proximity"、"Patients-like-me model: the reference
  cohort's patients ranked by Similarity (uncalibrated); a shared causal gene is not
  implied"。欄位依類型而定：疾病任務有 Score；基因任務有 Score、模型相似度與 SP 相似度；
  patients-like-me 有 Similarity。
- **被拒絕的結果**（`MODEL_TERM_UNAVAILABLE`、`NON_FINITE_SCORE`）以一句話顯示代碼與節點，
  不會排出任何結果。
- **CSV** 以欄位帶出身分（見下）。
- **檔名**帶有複製出去後也不能遺失的狀態：合成 workspace 為
  `diagnosis_SYNTHETIC_<patient>_<session>.csv` / `_report.md`；其他情況不變（`diagnosis_DEMO_…`
  檔名已隨 demo 回答移除，K7）。

### CSV 的候選欄位（Batch 4）

候選欄位依結果類型而定，每一列都寫明類型：

| 類型 | 候選欄位，依序 |
|---|---|
| `disease_task/v1` | `result_kind`、`rank`、`disease_id`、`disease_name`、`score`，接著是證據欄位 |
| `gene_task/v1` | `result_kind`、`rank`、`gene_id`、`gene_name`、`score`、`embsim`、`sp_similarity`、`mean_distance`、`sp_bounds_lower`、`sp_bounds_upper` |
| `patients_like_me/v1` | `result_kind`、`rank`、`case_id`、`similarity`、`disease_id`、`disease_name`、`causal_genes`、`phenotypes`、`reference_cohort_label`、`reference_cohort_version_sha256`、`reference_cohort_samples_sha256`、`reference_cohort_patients` |

`path_reasoning/v1`（`path_score`）與 `demo/v1` 兩列自 K7 起已移除，`served_mixture/v1` 列
（`served_score`、`model_term`、`sp_term_` 各欄）自 K8-4 起已移除。

證據欄位為 `evidence_label`、`evidence_mode`、`evidence_summary`、`min_path_length`、
`num_direct_paths`、`supporting_genes` 與 `matching_phenotypes`（`num_analogies` 自 K8-4 起已隨
類比證據移除）。自 T06 起，每種類型的候選欄位之後接著查詢的兩欄：`phenotypes_used`（結果計分的
id，以 `; ` 連接）與 `phenotypes_not_used`（每個未使用的項目與原因，全部都使用時留空），每一列
都相同；回應沒有說明其表型時，兩欄皆為 `not_reported`。沒有建立證據包時（說明關閉），路徑數留空。`score` 與 `similarity` 是候選欄位，
不屬於下方的身分欄位。基因結果的 SP 上下界與 patients-like-me
結果的參考 cohort 版本，每一列都相同。

### CSV 的身分欄位

CSV 仍然**只有一列標題**、沒有前言。結果類型的候選欄位在前（見上）；其後接 18 個
欄位，每欄存放身分的一個部分，**每一列都相同**：

| 欄位 | 內容 | 身分中為 null 時 |
|---|---|---|
| `served_scoring_mode` | `disease_task`、`gene_task` 或 `patients_like_me` | — |
| `served_checkpoint_state` | `verified` | — |
| `served_checkpoint_sha256` | 所讀 checkpoint 的 `sha256:<hex>` | — |
| `served_kg_state` | `verified` | — |
| `served_kg_sha256` | 所讀 `kg.json` 的 `sha256:<hex>` | — |
| `served_split_manifest_sha256` | 所讀 `split_manifest.json` 的 `sha256:<hex>` | — |
| `served_sp_state` | `computed` 或 `absent` | — |
| `served_dataset_record_state` | `verified` | — |
| `served_dataset_origin` | `files` 或 `synthetic` | — |
| `served_dataset_record_sha256` | 所讀 `kg.provenance.json` 的 `sha256:<hex>` | — |
| `served_device` | 實際生效的裝置（`cuda:0`、`cpu`） | — |
| `served_device_requested` | 所要求的 `auto`、`cuda`、`cuda:N` 或 `cpu` | — |
| `served_eta` | 實際生效的混合權重 | `none`（疾病或 patients-like-me 模型，不做混合） |
| `served_max_path_length` | 整數 | — |
| `served_path_length_penalty` | 數字 | — |
| `served_max_paths_per_candidate` | 整數 | — |
| `served_direct_path_optimization` | `true` 或 `false`（`use_direct_path_optimization`） | — |
| `served_phenotype_normalisation_version` | 整數（目前為 `1`） | — |

- **digest 完整寫出並加上 `sha256:` 前綴**（`sha256:<64 hex>`）。前綴標明演算法，也避免
  試算表把全為數字的 digest 當成數值。
- 布林值寫成 `true` / `false`；數字照 API 傳來的樣子寫（`0.7`、`1.0`）。
- **身分欄位沒有空白儲存格。** 身分中為 null 的值一律寫成一個字（候選欄位沿用原本的慣例，空白
  表示沒有值）：

| 字 | 何時寫出 |
|---|---|
| `none` | 不適用：不做混合的模型沒有 η |
| `not_reported` | 回應沒有帶 `served_identity` 時的每一個 `served_` 欄位，或回應漏掉的某個值 |

記憶體中提供的模型或圖所用的字（`none` digest、`not_stated`）、沒有模型與 demo 回答所用的字
（`demo`），以及 `served_aggregation_method` 欄位，自 K7 起已移除。`served_sp_build_id` 與
`served_sp_max_hops` 欄位，以及寫入它們時所用的字 `absent`，自 K8-4 起已移除（距離表的 build id
與 hop bound 已離開身分），所以 `served_sp_state` 之後的欄位比之前寫出的檔案提前兩欄。

- 試算表會當成公式執行的文字儲存格——以 `=`、`+`、`-`、`@`、tab 或 carriage return
  開頭者——會在前面加上 `'`。這也適用於自由文字的候選欄位；數值欄位不受影響。

## 4.8 serving 的裝置（`SHEPHERD_DEVICE`）

**CUDA 是本專案的必要條件，serving 不會用 CPU 代替它**（自 contract M3c 起，2026-10-16；
訓練自 M3a 起已用同樣方式拒絕）。

| 值 | 意義 |
|---|---|
| 未設定、空白或 `auto` | CUDA。沒有 CUDA 的主機上**拒絕** |
| `cuda`、`cuda:N` | 該 CUDA 裝置。沒有 CUDA 時拒絕 |
| `cpu` | 明確要求 CPU：**僅供開發使用** |
| 其他任何值 | 原樣交給 torch，與訓練的做法相同 |

在哪裡設定：

- **啟動時**：服務環境中的 `SHEPHERD_DEVICE`。
- **reload 時**：請求的 `device`（`POST /api/v1/pipeline/reload`）。null 或空白時先退回
  `SHEPHERD_DEVICE`，再退回 `auto`；空白的環境變數也視為未設定。請求的五個欄位，以及任何其他
  欄位回 422 的規則，見 §4.14（「重新載入請求」）。

**何時檢查**：只要要服務 checkpoint，就在讀取任何東西之前檢查——服務在解析 `kg.json`
之前先確定裝置（reload 則在檔案檢查之後、自動選擇讀取任何候選 checkpoint 之前），pipeline
在讀 workspace 或 checkpoint 之前再確定一次。啟動被拒絕時不發布
任何 pipeline，`/api/v1/diagnose` 回 503；reload 被拒絕時，原本的 pipeline 繼續服務。
拒絕訊息為：

> Serving device 'auto' requires CUDA, which is not available here. Hardware
> acceleration is a hard requirement for deployment and CUDA is currently the
> only supported backend, so serving does not substitute the CPU for it. On a
> development host, start the service with the CPU device (Settings › Stop
> service). Ref: SHEPHERD_DEVICE=cpu, or device 'cpu' in a reload request
> (deployment guide §4.8)

這段訊息不含任何路徑，所以在沒有模型服務時，它也是 Diagnosis 卡片、其 Details 與
`GET /api/v1/pipeline/status` 對被拒絕的載入所說的原因，與 GPU 鎖的拒絕相同；可能含伺服器
路徑的拒絕只出現在操作者的 reload 回應與服務日誌中。

**部署必須有硬體加速，目前唯一支援的後端是 CUDA（NVIDIA）。** 這是目前的範圍，不是永久的
架構限制。torch 的 ROCm 版本也把裝置稱為 `cuda`，但這裡沒有驗證過。其他加速硬體會在實際目標
硬體到位時再適配並驗收，並有自己明確的選擇規則；在此之前不提供其他後端，也不會悄悄改用其他
裝置（`docs/working/BACKLOG.md` 第 24 項）。

**served identity 兩者都記錄**（§4.7）：`settings.device_requested` 是所要求的（沒有指定
時為 `auto`），`settings.device` 是實際生效的、模型參數所在的裝置（`cuda:0`，而不只是
`cuda`）。狀態裡的 `checkpoint_meta.device` 保留。

> **行為變更（M3c）**：沒有 CUDA 的主機若未指定裝置就服務，以前會在讀完 checkpoint、
> 建好模型之後改用 CPU，既不拒絕也不警告，只有日誌與狀態裡的 `checkpoint_meta.device`
> 看得出來。**現在會被拒絕。** CPU 開發機必須設定
> `SHEPHERD_DEVICE=cpu`（reload 時送 `"device": "cpu"`，或留 null 讓這個變數生效）。
> 字面上的 `auto` 以前會傳到 torch 才失敗，現在與未設定是同一個要求。WebUI 沒有裝置
> 選擇器。`scripts/setup_demo.py --train-model` 結束時說明如何在儀表板中開啟示範資料，並在
> Diagnosis › Load a model… 載入它訓練的疾病子模型（自 K7 起先訓練一個 base，再訓練一個疾病子
> 模型）；以 `--device cpu` 訓練的示範會說明儀表板此時必須以 `SHEPHERD_DEVICE=cpu` 啟動，並先停止
> 已在執行的那一個（Settings › Stop service）：執行中的儀表板保留它啟動時的裝置，同一組設定的第二次
> 啟動只會開啟它（自 T08 審查起；以前只說要這樣啟動，而儲存資料夾的那個儀表板仍在執行時，這樣做什麼
> 也不會改變）。只啟動 API
> 來服務它的指令放在後面的「Ref:」，帶上訓練時用的裝置（自 T08 起；以前只印出這個指令）。

### 驗收檢查的推論生命週期：W12（自 ops-wiring 這一輪起）

GB10 驗收的示範部分要求 **W12**，排在 research comparison 的 L8 之後、S1 之前：在 probe 的裝置上，
跨行程檢查 §4.11 的推論生命週期。它照 launcher 的方式另外啟動一個服務，模式 M1，有自己的
workspaces root（因此有自己的 GPU 鎖），設定裝置，啟動時不設定模型；服務的是一份示範 workspace 的
複本，其中放著示範疾病子模型的複本；每一步都經由該服務自己的路由，或以該 root 執行的
`train_model.py`：

- 啟動時沒有設定模型，服務就不服務任何模型（`/ready` 503）；
- 載入子模型後：**在 CUDA 上**，狀態說它持有 GPU 鎖，鎖指名該服務的推論，而 job runner 的啟動
  （`POST /api/v1/training/start`）與 `train_model.py` 都會被拒絕並指名推論，什麼都沒有啟動或寫入；
  **在 CPU 上**什麼都不持有，job runner 的啟動與 `train_model.py` 各自在服務中的模型旁邊跑完一個短的
  訓練（純 CPU 推論不排除任何工作）；
- reload 指名一個損壞的 checkpoint 會被拒絕，使用中的模型（以及在 CUDA 上的鎖）維持不變；
- 八個用戶端在 `POST /api/v1/pipeline/stop` 前後送出診斷：每個診斷不是由該模型回答，就是以
  stopping 或 stopped 的原因被拒絕（503）；每個用戶端在停止回應之後送出的診斷都被拒絕；停止只在沒有
  請求仍在執行、鎖已釋放時才說 released。診斷一次執行一個（在工作執行緒中，由同一把執行鎖排序；
  等待執行鎖的診斷已被接受，停止也會等待它）。W12 會再次載入子模型並再次停止（最多十二次），直到某次停止算到至少
  一個先完成的已接受診斷，因此停止等待它這件事是觀察到的，而不是假設的。當時的資源讀數只記錄、
  不判定；
- 接著一個短的訓練跑到結束，子模型可以再次載入；
- 在 CUDA 上，改在 CPU 上 reload 會交還鎖，再改回 CUDA 會重新取得鎖。

W12 失敗會讓驗收不完整。它的欄位會列入這一輪結束時的 GB10 欄位約定。

### 驗收讀取的 serving 數據：S1（自 research comparison Stage 10b 起）

GB10 驗收（`scripts/probe_deployment.py --m2-acceptance`）在示範部分的最後執行 **S1**，最低限度
地讀取 serving 一個任務模型所需的時間與記憶體（BACKLOG 第 64 項）。它照 launcher 的方式啟動服務，
啟動時即設定示範的疾病子模型，並給它自己的 workspaces root（因此 CUDA 上的啟動載入持有它自己的
GPU 鎖，絕不是部署的那一把），先確認服務已就緒且服務的正是該子模型，然後讀取：

- **冷啟動**：從啟動到 `/health` 第一次回應，包含建立 pipeline；
- **暖機**（前 5 個 diagnose 請求）與**穩態**（接下來 50 個），逐一送出：每個請求到收到完整回應的
  時間，以及服務本身回報的 `inference_time_ms`，並列出中位數、最小值與最大值；
- **服務行程的記憶體**：就緒時與每個階段之後的常駐大小（VmRSS），以及行程啟動以來的峰值
  （VmHWM），讀自 `/proc/<pid>/status`；另記錄該行程啟動時帶的 allocator 變數。

在 CUDA 上，請求的時間已包含裝置的運算：服務在回應之前會把分數複製到主機。torch 自己的
allocator 計數（`max_memory_allocated`）在服務的行程裡，沒有任何路由提供，所以 S1 記為無法取得，
並說明原因。S1 讀不到的數值一律記為狀態與原因，絕不寫成數字。

**S1 只供參考。** 它不在驗收的任何一份必要清單裡，沒有門檻，也不判定任何事，所以讀數再慢、
再大都不會讓驗收不完整。只有完全讀不到該子模型時它才會失敗：服務沒有啟動、沒有就緒，或服務的
不是該子模型。此時它不送出任何請求，報告中保留失敗前已讀到的部分（冷啟動、`/ready` 的回應），
其後的每項讀數都標明未讀取。即使如此，它也不會讓整次執行失敗：probe 的結束碼從不計入 S1，
主控台會以一行 INFO 印出它的失敗。它的讀數是示範子模型、單一查詢、單次冷啟動的結果，
不是真實工作區的模型，不是並行負載，也不是容量決策。讀數沒有涵蓋的範圍列在報告裡讀數旁邊
（`not_covered`），欄位說明見 `docs/working/research-comparison/GB10_ACCEPTANCE.md` §2.1。

---

## 4.9 測試 cohort：匯入、量測、登錄（自 contract M4 起）

自 contract M4 起（2026-10-16），checkpoint 的測試是在命令列上、以一個**已登錄的測試 cohort
版本**進行——MyGene2、院內離線 cohort，或驗收用的合成 cohort——結果登錄在 checkpoint 旁邊。
流程如下：

1. `scripts/import_cohort.py` 先預覽、再提交一個對應到某個 workspace 圖的 cohort 版本；
2. `scripts/measure_scorer.py --mode PROTOCOL --cohort LABEL --registry DIR` 以這個 build
   所實作、依模型所提供的能力判斷可用的一種協定，在這個版本上量測 checkpoint，並保留完整報告；
3. `--record`，或之後用 `scripts/record_evaluation.py --report`，把報告登錄到 checkpoint 旁的
   `evaluations.json`；
4. Diagnosis 頁面的「Model in use」卡片以狀態顯示目前載入之 checkpoint 已登錄的測試（自 M5-2
   起；紀錄本身列在 Research › Evaluate › Models）。

這些指令由操作者在機器上執行。自 M5-2 起，儀表板的 Research › Evaluate › Test 頁面也能從瀏覽器執行同樣的匯入、量測與登錄，每一項都是由 D8 檢查的操作者控制項（§4.13、§4.14）；沒有任何 API 請求會匯入、量測或登錄任何東西。*（2026-11-29，Datasets 這一輪，在 `claude/datasets-pipeline` 上，未合併進 `main`：匯入移到 Datasets › Evaluation data，涵蓋下文的每一種版本，supplied cohort 的案例檔來自匯入資料夾或從這台電腦送出；Test 保留量測與登錄，它的 **Import a version…** 會打開那個檢視；見 §4.14「Datasets：Workspaces、Sources 與 Evaluation data」。2026-12-02：案例檔只來自匯入資料夾，瀏覽器上傳已退役。）*

### registry

registry 是**由你建立**的目錄，每個指令都以**位於 repository 之外的絕對路徑**傳入。相對路徑、
不存在的路徑，以及解析後落在 repository 內的路徑（包括經由 symlink）一律拒絕。不會有任何東西
替你建立它，也沒有任何請求指定它。各指令以 `--registry` 接收它；服務則讀取在
⚙ Settings › Data locations 中選擇的結果 registry，啟動時設定了 `SHEPHERD_REGISTRY` 時則以它優先
（§4.12），以同一個規則檢查。

**各指令也需要部署的 registry**（自 M5 審查起，BACKLOG 37）：報告只從部署的 registry 登錄
（`--record`、`record_evaluation.py --report`、Test 頁面），`measure_scorer.py --cohort` 也只在
部署的 registry 中量測，也就是服務讀取的那一個（§4.12）。兩者以解析後的路徑比較，所以
經由指向該目錄的連結給出的 `--registry` 會被接受；registry 的副本，或經由 bind mount 或另一個
掛載點到達的同一個目錄，則是另一個 registry，在讀取其中任何東西之前就會被拒絕。
`measure_scorer.py --cohort` 只在獲准開始時解析一次 `--registry`，之後都經由那個目錄讀寫：在它取得
GPU 鎖或啟動裝置期間被改指向別處的連結，不會讓這次執行搬到別的目錄。該指令沒有任何 registry
時（其環境中沒有 `SHEPHERD_REGISTRY`，Settings › Data locations 中也沒有儲存），每個這類指令都會
被拒絕。由執行服務的帳號執行的指令會像服務一樣讀取 Settings 中儲存的 registry（自 2026-11-16 起，
§4.12）；否則請為它把 `SHEPHERD_REGISTRY` 設為服務的值（§4.11）：

```
measure_scorer: refused: --cohort measures a version of the deployment's registry only, and no results registry is set here, so which registry is the deployment's cannot be told. Choose it in Settings › Data locations, which the service and the commands of the same account read, or set SHEPHERD_REGISTRY for this command to the service's value. [...] Nothing was read or written.
```

registry 之下的目錄也會檢查。每一個目錄（`sources/`、`versions/`、版本目錄、其 `reports/` 與每個
run 目錄）在寫入任何東西、或從中讀取版本之前，都會再解析一次；若某個連結把它帶進 repository，
或帶到它所屬目錄之外——registry，或對 `reports/` 與 run 目錄而言是該版本自己的目錄——就拒絕。
停留在 registry 內的連結會被跟隨。拒絕訊息會說明已經寫入了什麼，例如只有來源檔的副本。這些
檢查在每次寫入之前進行，而不是與寫入同為一個不可分割的操作，因此恰在那一刻被換掉的連結不會被
抓到。registry 是你的，在這台機器上，一次只有一個寫入者。

它存放病人層級的資料——原樣保存的來源檔、對應後的樣本與逐案的排名——所以請建在只有執行這些
指令的帳號讀得到的地方（例如 `mkdir -m 700 /srv/shepherd/cohorts`）。其中的檔案依 §4.6 的方式
發布：先寫入暫存檔，再改名就位，權限依目錄的政策。

```
<registry>/
  sources/<sha256>.json                  來源檔的位元組，原樣保存，以其 digest 命名
  versions/<label>/cohort.json           版本 manifest；最後寫入，它存在才代表版本存在
  versions/<label>/samples.json          對應後的樣本（generated split 則為 workspace 的檔案），由 cohort.json 的 digest 綁定
  versions/<label>/pairs.bin             KG 邊集合以此取代樣本（見下文），以同樣方式綁定
  versions/<label>/split_manifest.json   generated split 保存的 workspace split manifest 副本（見下文），以同樣方式綁定
  versions/<label>/task_fixture.json     generated split 保存的 workspace gene fixture record 副本（若有保存，見下文），以同樣方式綁定
  versions/<label>/task_fixture_samples.json   該 fixture 在此 split 上的列，以同樣方式綁定
  versions/<label>/reports/<run id>/     每次量測一個目錄：先 ranks.json（KG 邊集合的執行為 scores.bin），再 report.json
```

**版本永不改變。** 一個 label 只能用一次。沒有 `cohort.json` 的 `versions/<label>/` 是中斷的
匯入：每個指令都拒絕它，匯入工具會指出它，讓你在重用該 label 之前移除。沒有任何指令會刪除
registry 中的東西。

### 來源檔：`shepherd-cases/1`

匯入工具只讀一種格式：本專案共用的匯入格式。格式名稱只說明檔案的排列方式，不說明病例的來源：
合成 cohort 與轉換後的真實資料都以同一種格式寫成（真實來源會有一個轉接器，輸出這種格式）：

```json
{
  "format": "shepherd-cases/1",
  "cases": [
    {"case_id": "c001", "phenotypes": ["HP:0001250", "HP:0001263"], "disease": "MONDO:0011073"}
  ]
}
```

- 兩層都必須恰好是這些鍵。`case_id` 為可列印文字的非空字串（不含控制或格式字元、空白以外的
  分隔字元，或孤立的 surrogate），在檔案中唯一；`phenotypes` 為非空串列，每項是 `HP:` 加七位
  數字；`disease` 是 `MONDO:` 加七位數字。
- **任何不符的地方都會讓整個匯入被拒絕**，並依案例索引與 case id 列出每一個問題；不寫入任何
  東西。每個問題指出值錯在哪裡（案例、欄位、位置），以及該值是什麼型別或違反了哪條規則，
  **絕不印出值本身**，所以拒絕訊息絕不會印出表型或診斷。不是可列印文字的 case id 會以跳脫形式
  顯示。
- **以 `OMIM:`、`ORPHA:` 或 `Orphanet:` 給出的疾病**同樣讓整個匯入被拒絕，並指出命名空間與
  案例數：圖中的疾病是 MONDO 詞彙，這個版本不做轉換。真實格式（MyGene2 的、院方的）在有樣本
  之後以轉接器轉成這個格式（`docs/working/PLAN_TEST_RESULTS.md` §4.9）。

### 匯入：先預覽，再提交

```bash
python scripts/import_cohort.py --registry /srv/shepherd/cohorts \
    --workspace <ws> --source /srv/intake/cases.json \
    --label mygene2-2026-10 --role mygene2 [--partial-phenotypes keep|exclude]
```

`--workspace <ws>` 是目前生效的 Workspaces 資料夾中以該名稱列出的 workspace（改用 `--data-dir PATH`
則以路徑指定），省略 `--registry` 時使用目前生效的 Results registry（2026-12-09；§4.12「所有入口共用
一套資料位置」）。

label 與 role 是小寫識別字（字母、數字、`_`、`-`、`.`；最多 64 字元）；supplied cohort 的 role
不可為 `train` 或 `val`（KG 邊集合的 role 是它在切分中的部分，generated split 的 role 是它本身
那個 split，見下文）。

**預覽不寫入任何東西。** 它以與訓練、serving 相同的讀取器與檢查，把每個案例對應到 workspace
manifest 所綁定的圖，並印出：

- 來源案例數、可排名的案例數，以及**依類別列出的排除案例，各附 case id 與原因**（只在本機
  顯示：會出現 case id，不會出現表型與疾病；不是可列印 ASCII 的 case id 以跳脫形式印出）：
  - `ground_truth_absent`——案例的疾病不是這張圖的疾病節點；
  - `phenotype_unmappable`——沒有任何詞彙對應得上，或在 `--partial-phenotypes exclude` 下有
    詞彙對應不上；
- 對應不上的 HPO 詞彙（過時或替代 id 不是節點，因此屬於此類）、以少於所列詞彙排名的案例數，
  以及移除的重複（列兩次的詞彙只算一次，表型正規化規則 1）；
- 圖的四個 digest、dataset record 的來源與 digest，以及其 HPO 與 MONDO 條目；
- 一個 **preview id** 與完整的提交指令。

`--partial-phenotypes keep`（預設）以對應得上的詞彙為案例排名；`exclude` 則排除它。沒有任何
詞彙對應得上的案例一律排除。所採政策記錄在版本中。

**提交**：執行印出的指令，也就是相同參數加上 `--commit <preview id>`。匯入工具會重新讀取所有
輸入，只有結果仍是同一個 id 時才發布；否則拒絕（"inputs changed since the preview"）。它會印出
版本目錄與 manifest 的 SHA-256。沒有任何案例可排名的來源在提交時會被拒絕，因為沒有東西可量測。

### KG 邊集合：`--kind kg_edges`（自 research comparison Stage 4 起）

**KG 邊集合**（KG edge set）是另一種類的版本：模型訓練時所用邊切分中的一個部分，以固定的
link-prediction 配對保存，供 KG link-prediction 量測使用（`--mode kg_link_prediction`，research
comparison Stage 5；見下文「KG link-prediction 量測」）。它以同樣的預覽與提交匯入：

```bash
python scripts/import_cohort.py --kind kg_edges --registry /srv/shepherd/cohorts \
    --workspace <ws> \
    --from-checkpoint "<Workspaces folder>/<ws>/runs/gatv2/<run>/checkpoints/best.pt" \
    --label kg-test-2026-11 --role test
```

- **role 就是該部分，照實記錄：**`train`、`val` 或 `test`。不會因為不是 test 而被拒絕。量測 train
  部分是擬合診斷，量測 val 部分是開發量測；兩者都不會被改標為 test。
- **切分從哪裡來。**checkpoint 的 model record 記錄了它的圖 view 規則與邊切分（`data_roles`）；
  finetune 的即其 base 的。匯入工具以與量測相同的讀取器讀取 workspace 的圖，並檢查 checkpoint
  是在這張圖上訓練的。它依記錄的規則重建 view，digest 不同即拒絕；再重建切分，逐欄檢查（規則、
  seed、view digest、digest、各部分的邊數），並指出第一個不同的欄位。沒有 model record、屬於
  另一張圖，或紀錄自相矛盾的 checkpoint 會被拒絕。所有檢查都在寫入任何東西之前進行，也不複製
  checkpoint 的任何內容。版本只以 SHA-256 指明 checkpoint，絕不記錄其檔名或路徑，因此同一個
  checkpoint 的複本或連結會得到同一個版本。
- **配對**依 base validation 的規則作用在該 role 的部分上（`fixed_lp_pairs`、`BASE_FIXED`）：每條
  邊一次，以切分 seed 推得種子的產生器打亂順序並配上一個負樣本 tail，每批 512。若某條邊的
  relation 在其批次中沒有其他 tail，它就沒有負樣本：會被排除並計數，絕不替它捏造一個。版本會
  記錄每一批保留的配對數（`pairs.batch_pairs`，只有計數），因此能在保存的列中找出批次邊界，而每
  一批被排除的邊數就是該批的邊數減去這個計數。因此 `val` 集合的配對恰好就是 base validation 所
  評分的配對。不同的規則、seed 或批次大小即是另一個版本。
- **訊息傳遞圖**是切分的 train 部分（scorer-retraining README A4）。role 為 `train` 時，被量測的
  邊就在其中，版本會如此註明；不移除任何東西。
- **預覽**會印出 view、切分的各部分、正樣本邊數、配對數與沒有負樣本的邊數，各附分母。計數以
  有向的 graph-view 邊為單位：一條邊與其反向邊是一個事實、兩條邊，永遠在同一部分。它也印出配對
  規則、配對檔的 digest、訊息傳遞圖，以及所綁定的圖與 dataset record，但絕不印出任何一條邊。
  沒有任何配對的部分無法提交。

版本由 `cohort.json`（schema 2、kind `kg_edges`，最後寫入）與 `pairs.bin` 組成：配對以小端序
int64 列（head、relation、tail、negative tail）依產生順序存放。manifest 以其位元組的 digest
綁定 `pairs.bin`；讀取者在解析位元組之前先比對該 digest，因此被改動、截斷或遺失的檔案都會被
拒絕。配對是保存的、從不重建，因為 torch 的亂數序列不保證跨版本一致。不保存來源檔：圖就是
workspace 的圖，由其四個 digest 與 dataset record 綁定，量測時與 supplied 版本一樣比對。

伺服器的清單（`GET /cohorts`）會列出 KG 邊集合，附其 kind、role 與計數，絕不列出邊；Test 頁以
label、kind 與 role 列出它（"kg-test · KG edge set (test)"，排在 supplied cohort 之後），附上以其自身單位
表示的計數，絕不使用 supplied cohort 的計數（自 research comparison Stage 7 起）。registry 中沒有 KG 邊集合時，
Test 頁會指出匯入它的命令（本節）。*（2026-11-29，在 `claude/datasets-pipeline` 上：這一行隨 Test 的匯入一起退役；
Datasets › Evaluation data 從 workspace 列出的 checkpoint 匯入 KG 邊集合，§4.14。）*這個
KG link-prediction 協定會量測它（見下文）；指名它的任務協定，不論來自 `measure_scorer.py
--cohort` 或 Test 頁的 Start，都會以該協定的理由被拒絕（"the disease measurement does not
measure a KG edge set; ..."），不寫出任何東西。讀取 supplied cohort 案例的每個讀取者都以同一個共用理由拒絕它（"a KG edge set (test), not a
supplied cohort version"）：Diagnosis 路由（作為參考 cohort）與 `audit_split_overlap.py --cohort`
（結束碼 1，一則訊息，不寫入任何東西）。Diagnosis 頁的 Reference cohort 選單會列出它並標上
"KG edge set"，但絕不預設選它；registry 中沒有可讀的 supplied cohort 時，Run Diagnosis 會停用並
附上理由。

**Schema 1 與 2。**supplied 匯入仍寫出 schema 1，位元組與過去完全相同；schema 1 讀作 supplied
cohort。KG 邊集合與 generated split（見下文）是 schema 2，會註明其 kind。schema 2 只讀取以它寫出
的 kind：kind 為 `supplied` 的 schema-2 manifest 沒有任何版本會寫出，因此會被拒絕（"which no
revision writes: a supplied version is schema 1"），絕不以 schema 1 的規則讀取。schema 2 之前的
版本會把 KG 邊集合或 generated split 列為無法讀取並附上原因（"is schema 2; this revision reads
schema 1 only"），因此舊版本絕不會把它誤讀成 supplied cohort；能讀 KG 邊集合但不能讀 generated
split 的版本（research comparison Stage 4a）會把 generated split 列為 "of kind 'generated'; this
revision reads kinds supplied and kg_edges only"。

### Generated split：`--kind generated`（自 research comparison Stage 4b 起）

**Generated split** 是 workspace 自己產生的病人切分之一，也就是產生器寫出、`measure_scorer.py
--split` 就地量測的 `<role>_samples.json`，以 registry 版本保存，並有其有限的資料身分：

```bash
python scripts/import_cohort.py --kind generated --registry /srv/shepherd/cohorts \
    --workspace <ws> --label gen-val-2026-11 --role val
```

- **role 就是那個 split，依給定值記錄：**`train`、`val` 或 `test`；沒有任何 role 因其為何而被拒絕，
  也從不改標。產生器只寫出 `train` 與 `val`，因此當 workspace 的 split manifest 沒有綁定任何
  generated test split 時，`--role test` 會被拒絕，並列出它所綁定的 split，不寫入任何東西。
- **檢查的內容。**匯入工具以 `--split` 量測相同的方式讀取 workspace：依 split manifest 檢查圖、
  dataset record，以及兩個 generated split 對同一次 manifest 讀取的比對（digest、疾病集合與互斥
  性）。不是 manifest 所綁定檔案的 split 會被拒絕；在預覽與提交之間被重新抽樣的 workspace 也會
  被拒絕（其預覽 id 會改變）。每項檢查都在寫入任何東西之前執行。`--source`、
  `--partial-phenotypes` 與 `--from-checkpoint` 不適用（結束碼 2）。
- **它的資料身分**是樣本的 digest、split manifest 的 digest 與它所綁定每個樣本檔的 digest、產生
  定義（產生器的演算法、版本與記錄的設定，以及它切出的疾病分配，原樣自 split manifest 複製），
  以及 role。計數是該 split 產生的病人數與相異疾病數，從已驗證的樣本計算，各附單位；split
  manifest 自己記錄的疾病數若與之不同，就會被拒絕。每個 split 檔都以其 split 的名稱指名，絕不
  是路徑。版本不記錄任何路徑。
- **樣本與 split manifest 是複製的，而不是就地綁定。**版本把 workspace 的檔案逐位元組保存為
  `samples.json`，由 split manifest 記錄的 digest 綁定，並把 split manifest 本身保存為
  `split_manifest.json`（只有 digest 與計數，沒有樣本），由它自己的 digest 綁定，因此
  workspace 重建或重新抽樣之後它仍可讀取、可驗證，產生定義也包括在內；workspace 是否仍持有該
  split，則成為一個參照的狀態，而不是讀取版本的條件。
- **功能性 gene fixture 隨版本一起保存**（自 research comparison Stage 5b 起）。當 workspace 持有
  其 build 的 gene 任務功能性 fixture（`derived/gene_fixture/`，`scripts/derive_task_fixture.py`），
  且其 record 描述的正是所保存的 split（相同的 split manifest、圖與樣本）時，版本會把 record 保存為
  `task_fixture.json`、把該 role 的列保存為 `task_fixture_samples.json`，兩者都逐位元組保存並以
  digest 綁定，附一個 `task_fixture` 區塊（其規則、seed、distractors，以及推導對該 split 做了什麼）
  與一個計數出的 `task_fixture_samples`。缺少、屬於另一個 build 或無法讀取的 fixture 不會被保存，
  也不會拒絕匯入：預覽會說明原因，該版本只供 disease 量測使用。要保存 fixture，請先推導它，再以新的
  label 重新匯入該 split。
- **預覽**會印出計數、產生定義與分配、split manifest 與各 split 檔的 digest、保存的樣本、驗證
  了什麼、所保存的功能性 gene fixture（或未保存的原因），以及所綁定的圖與 dataset record，絕不
  印出任何樣本或病人 id。沒有樣本的 split 無法提交。

伺服器的清單（`GET /cohorts`）會列出 generated split，附其 kind、role 與計數，絕不列出樣本；
Test 頁以 label、kind 與 role 列出它（"gen-val · Generated split (val)"），附上以其自身單位表示的
計數，絕不使用 supplied cohort 的計數。它絕不會被呈現為 supplied cohort，除非 role 是 test 也不會被呈現為 test：Diagnosis 路由
與 `audit_split_overlap.py --cohort` 以 registry 的共用理由拒絕它
（"a generated split (val), not a supplied cohort version"），Diagnosis 頁的 Reference cohort
選單會列出它並標上 "generated split"，但絕不預設選它。

**量測它**（自 research comparison Stage 5b 起）：`measure_scorer.py --mode <protocol> --cohort
<label> --registry <registry>` 以模型能力所允許的每個任務 protocol（disease、gene、
patients_like_me）量測已登錄的 generated split，使用的是 `--split` 所用的同一個 evaluator，因此
同一個模型在同一個 split 上，兩種方式得到相同的數字。disease 讀取版本的 `samples.json`；gene 與
patients-like-me 讀取版本保存的 fixture；每個檔案只讀取一次，且除非它正是版本所綁定的位元組，否則
在解析之前就被拒絕。沒有保存 fixture、或其 fixture 在該 split 上沒有任何列的版本，在讀取任何東西
之前就以這個已說明的資料缺口拒絕 gene 與 patients-like-me，絕不是因為它的 role；job runner 與 Test
頁的 Start 也說同一句話。只在執行不可能有效時拒絕，且不寫入任何東西：版本檔案不是版本所綁定的
位元組，或 `cohort.json` 與其矛盾；版本屬於與 workspace 及模型不同的圖；模型能力或資料種類不接受
的 protocol；以及 `--training-evidence`（R10 屬於 supplied cohort；generated split 與訓練的關係是其
疾病分配）。它的報告與任何版本一樣保存在該版本的 report store，每次執行一個新的 run 目錄
（`ranks.json`，然後 `report.json`），絕不覆寫。manifest 記錄 `cohort_kind` `generated`、版本的
區塊（其記錄的 role，目前為 train 或 val、其產生身分，以及它保存的 fixture），並以 role 作為
`split`；沒有 R10，role 也絕不被呈現為 test。它的報告與任何保存的報告一樣可以登錄（`--record`，
或執行印出的之後登錄指令；research comparison Stage 6）：其 ledger 紀錄保留 role 與產生身分。目前
無法匯入 generated test role，因此不會量測任何 test role。job runner 依版本的種類只做一次 R10 證據的
選擇（自 research comparison Stage 7 起）：supplied cohort 的執行會取得訓練證據資料夾
（§4.12），該設定被拒絕時其啟動也被拒絕；generated split 或 KG 邊集合的執行不取得任何證據目錄，不論該設定
已設定或被拒絕，因此 Test 頁在它們上的執行會啟動並完成量測。以 `--split` 量測的報告維持原狀：
它們留在寫出的位置，不會為它們捏造任何身分，`record_evaluation.py` 也仍然拒絕登錄它們。

**搬移 registry。**沒有任何版本記錄路徑：每個版本都以內容指名它所依賴的東西（圖的四個
digest、dataset record 與它依角色列出的每個來源，以及依 kind 而定的：KG 邊集合的 view、
split、配對與 checkpoint，或 generated split 的 split manifest、split 檔、樣本與其保存的功能性
gene fixture）。複製或搬移到
另一個目錄、並由 `--registry` 或部署的結果 registry（§4.12）指名的 registry，會以相同的 digest 讀到
相同的版本；哪個目錄被允許是該設定的規則，與內容檢查分開。目前還沒有任何指令或頁面顯示版本的
依賴是否存在：registry 的函式庫檢查（`check_references`）把每個依賴給成一個狀態（verified、
differs、missing、unreadable 或 not checked），從不是版本無法讀取的理由，這些狀態將由結果服務
顯示（research comparison Stage 8）。版本所列的來源角色就是 dataset record 的角色，沒有允許
清單；目前的 KG builder 記錄四個（MONDO、HPO、表型註解與 genes-to-phenotype），新的來源需要
先擴充 builder 本身。

### 量測

```bash
python scripts/measure_scorer.py --mode disease \
    --checkpoint "<Workspaces folder>/<ws>/runs/<arch>/<run>/checkpoints/<file>.pt" \
    --workspace <ws> \
    --cohort mygene2-2026-10 --registry /srv/shepherd/cohorts \
    [--training-evidence DIR ...] [--record] [--device auto|cuda|cpu] [--batch-size 32]
```

`--mode` 為必填，指明**協定**（protocol）：這個 build 所實作的量測，依模型所提供的能力判斷
（由其 model spec 讀出的能力描述；`src/evaluation/protocols.py`），目前是 `disease`、`gene` 與
`patients_like_me`，各自接受帶有其 task head 的 finetune 模型；以及 `kg_link_prediction`，依 LP
head 接受 base 或任何 finetune，量測 KG 邊集合（見下文）。報告的 mode 就是協定的名稱。執行時依它讀到的位元組判斷
協定，拒絕時會說明原因，並以「Nothing was written.」結尾：已登錄的版本必須列出協定所需的基因
（`gene` 需要致病基因與候選基因，`patients_like_me` 需要致病基因），在讀入其 `cohort.json` 後
立即檢查，早於 workspace 與 checkpoint；checkpoint 的模型必須提供協定所需的能力（三種任務協定
即其 task head），在讀入 checkpoint 後立即檢查。以任務協定量測 base 時，會以該協定的理由被拒絕，
並指出接受它的協定（"the disease measurement takes a finetune model with the disease head; this
checkpoint is a base model with no task head. It can be measured by KG link prediction. Ref:
kg_link_prediction."），沒有
model spec 的 checkpoint（ShepherdGNN 歷史檔）則以紀錄讀取器的
那一句 "written before the model spec: not readable by this build; start a new run" 被拒絕（自
K8-7b，2026-11-08 起；過去是「作為歷史檔」被拒絕）。Test 頁傳入操作者選擇的協定（§4.14）。
自 K8-6a 起沒有任何命令執行 Mode C，即任務出現
之前模型自己的疾病排名：沒有 `--mode` 的執行會被參數解析器拒絕（結束碼 2），`--mode C` 也
一樣，因為它不是協定。已保存的 Mode C 報告與紀錄由共用的讀取器讀取（policy rev 15）。

請在已設定 GPU 鎖、且與服務使用同一把鎖的 shell 中執行（§4.11）；沒有鎖時它會拒絕，結束碼 1，
不寫出任何東西。

在寫入任何東西之前，這次執行會以它實際讀到的位元組檢查：版本的 `cohort.json`，以及其
`samples.json` 是否符合它所綁定的 digest；**版本的計數**——它們會成為報告與 ledger 的分母——必須
存在，且彼此一致、也與版本一致（`ranked_eligible` = `samples.n`；`source_cases` =
`ranked_eligible` + `n_excluded` = 來源的案例數；`n_excluded` = 各類別之和 = 所列的排除案例數），
而且讀到的樣本數必須等於 `samples.n`；workspace 的圖檔是否符合其 manifest 與 dataset
record（§4.4）；**版本是否屬於這個 workspace**——它的四個圖 digest 與 dataset record 必須是這個
workspace 的，否則在讀取 checkpoint 之前就拒絕；接著是 checkpoint（以 `weights_only=True` 讀取）
是否與它訓練所用的圖相符。裝置依 §4.8：`auto` 與 `cuda` 需要 CUDA，沒有時在讀取任何東西之前
就會被拒絕；`cpu` 是開發用的執行，會如實記錄，而且與 CUDA 的量測是不同的量測。

**R10——與模型訓練及驗證資料的重疊。** 這次執行會尋找 checkpoint 所記錄 digest 的訓練與驗證
樣本檔：先找 workspace 自己的 `train_samples.json` 與 `val_samples.json`，再找每個
`--training-evidence` 目錄中（不遞迴）的每一個 `*_samples.json`（若模型在別處訓練，或
workspace 之後重建過，請給出訓練當時 workspace 所在的目錄）。只有位元組具有所記錄 digest 的
檔案才算數。共四個標籤：訓練與驗證 × 疾病重疊與表型集合重疊，每個標籤為 `overlap`（附計數與
分母）、`none`、`unverifiable`（**絕不顯示為零**），或驗證範圍的 `no validation inputs
recorded`（checkpoint 記錄了訓練輸入，而且完全沒有驗證的條目：訓練沒有跑驗證）。`unverifiable`
會附上該範圍的原因：

- **找不到**：看過的檔案中沒有一個具有所記錄的位元組。請以 `--training-evidence` 指出存放它們的
  目錄，再量測一次；
- **找到、但讀不了**：存放它們的檔案找到了，但無法解析（例如 id 不是整數，或某個病例重複列出
  同一個表型）；
- **checkpoint 沒有記錄**：它在這個範圍沒有指出任何可找的檔案，而且它的紀錄不是 pipeline 寫出
  的：每次訓練都會以 digest 記錄其訓練輸入，所以沒有這個 digest 的紀錄，或條目在、卻不是 digest
  的紀錄，都不可能出自 pipeline。`--training-evidence` 也幫不上忙；
- **搜尋未完成**：讀到的檔案中沒有一個具有所記錄的位元組，而某個可能存放它們的地方讀不了：
  某個候選檔（權限、I/O 錯誤），或某個無法列出內容、或本身無法檢查的 `--training-evidence`
  目錄。主控台會列出每個這樣的地方與其錯誤。請讓執行量測的程序能讀取它，再量測一次。

`none` 不代表證明沒有洩漏：它只就 checkpoint 所記錄的輸入而言。

**讀不了的地方會被記錄，而不是拒絕這次執行**（自 K8-6r.3 起，R10 定義版本 2）。讀不了的候選
檔，或無法列出內容、或本身無法檢查（例如位在這個帳號無法進入的目錄之下；自 K8-6 完成審查起，
同一版本）的 `--training-evidence` 目錄，會讓它的範圍成為 `unverifiable` 並附上這個原因，絕不是「找不到」，
也絕不給計數。搜尋會繼續讀其餘的候選檔，所以存放在另一個檔案中的位元組仍然找得到，量測照常
執行，其報告也可以登錄。**仍會拒絕這次執行的情況：** 已知不是目錄的 `--training-evidence` 路徑
（不存在、是檔案、是連結迴圈，或名稱長到不可能存在；引數錯誤，在讀取任何東西之前），以及必要
的輸入：checkpoint、圖檔或 cohort 樣本檔遺失、讀不了，或不是為它記錄的位元組。讀取候選檔時
記憶體不足，會以資源失敗結束這次執行，並指出該檔案：它對重疊不做任何陳述，也不會更動任何已
保存的報告或 ledger 紀錄。候選檔只讀到每個所記錄的 digest 都找到為止，
所以排在符合之後的讀不了的檔案根本不會被讀到。K8-6r.3 之前寫出的報告（R10 定義版本 1）照原樣
讀取：在那裡，「找不到」表示每個候選檔都已讀取並比對過。

**報告保存在哪裡。** 在 registry 中、該版本之下：
`<registry>/versions/<label>/reports/<UTC 時間>-<checkpoint digest 前 12 個十六進位字元>-<8 個
隨機十六進位字元>/`，每次執行一個新目錄：先 `ranks.json`（逐案、病人層級），再 `report.json`，
後者以 digest 指明排名檔。報告絕不覆寫，不論是否登錄，每份報告都會保留。`--cohort` 搭配
`--output` 會被拒絕。

主控台會印出這次執行的指標（其協定的）、覆蓋率（`N ranked of M source cases; K excluded`，附各類別）、
以 `src/evaluation/caveats.py` 共用字句表示的四個 R10 標籤（`unverifiable` 附其原因）、一次標籤定義、報告路徑
與 run id。報告本身只保存狀態，不含任何說明文字。

### KG link-prediction 量測：`--mode kg_link_prediction`（自 research comparison Stage 5 起）

一個協定量測 KG 邊集合，base 與其每個 finetune 一視同仁（擁有者的 O3）：正式的 KG 測試與家族的
共同讀數使用同一個 evaluator，差別在於資料角色、暴露與研究問題，而不在於計分方式。

```bash
python scripts/measure_scorer.py --mode kg_link_prediction \
    --checkpoint "<Workspaces folder>/<ws>/runs/<arch>/<run>/checkpoints/<file>.pt" \
    --workspace <ws> \
    --cohort kg-test-2026-11 --registry /srv/shepherd/cohorts [--batch-size 512] [--device cpu]
```

- **計分的對象。** 每個保存的配對，即一條正邊對上它的一個依規則產生的負例，由模型的 LP head
  （DistMult 原始分數）計分，所用的是版本的 message-passing 圖（其切分的 train 部分，附 view 的
  節點型別）之 full-view 向量，每個模型都一樣。不讀任何病患樣本。`--batch-size` 是一次計分的配對數。
- **Metric schema 3。** LP accuracy（正例原始分數大於 0、負例小於或等於 0，兩者合計）、ROC-AUC
  （平均名次）、AP 與 lp_loss，都對整個集合計算，各附其單位與分母；無法計算的指標是附理由的狀態，
  絕不是數字。計數附單位：`n_samples` 是版本的正邊數，`n_ranked` 是配對數。沒有 R10：KG 邊集合
  會拒絕 `--training-evidence`。
- **與 supplied 版本相同的檢查**，都在寫出任何東西之前：版本的 `cohort.json` 與 `pairs.bin` 對照其
  綁定的 digest（變更過的檔案在解析前就被拒絕；解析出的列數或 pairs digest 與版本記錄不同的配對也
  被拒絕）、workspace 的圖與 dataset record、版本對照 workspace、checkpoint 對照圖，以及
  `--expect-*` digest。另外會被拒絕的有：graph view 與模型不同的版本（這個 build 沒有 view 之間的
  節點對應：這是能力上的缺口，不是研究規則）、沒有 model spec 的檔案、沒有任何配對的版本、無法從
  view 重建的已記錄切分、不是該角色之邊的配對、digest 相符但內容不符合其紀錄宣告的配對（節點或
  relation 編號超出 view 的範圍；或對 `fixed-lp-pairs/v1` 而言，負例 tail 等於本列的 tail，或不是同一
  批次中同一 relation 的 tail），以及這個協定搭配 `--split`。**不會被拒絕：** 同一
  view 上另一個切分的模型、另一個家族、另一個環境，或另一個結果。
- **暴露（exposure）** 是報告最上層的一個區塊（定義 `kg-lp-exposure/v1`，附其來源：checkpoint 與
  版本）。它說明被量測的邊與模型紀錄所述的圖使用之間的關係：「held out relative to the recorded
  training and validation graph use」（base 在自己的 test 集合上）、「k of n」（它的 val 或 train
  集合，或另一個切分的模型）、「after full-view exposure」（finetune，其驗證在完整 view 上傳遞訊息），
  或「exposure not recorded」（這個 build 讀不懂的紀錄）。它絕不是關卡，負例也絕不被宣稱為已證實的
  非關係。
- **保存的內容。** 在版本的報告庫中，新的執行目錄先保存 `scores.bin`（每個配對實際的原始分數與狀態，
  對應配對檔的列，分塊串流寫入並整個放置），再保存 `report.json`，以 digest 與列數指名它。在報告
  之前被取消或失敗的執行不會留下報告，它留下的東西會被列為中斷的寫入。
- **登錄**（research comparison Stage 6）與任何保存的報告相同：`--record`，或執行印出的之後登錄
  指令。它的 ledger 紀錄是 KG 邊集合的紀錄：版本的 view、切分、訊息傳遞圖、配對與附單位的計數，
  沒有 R10，這次執行的計數與每個指標的狀態，以及報告寫下的 exposure 區塊，所以只有 ledger 也仍能
  說明量測的邊與模型記錄的圖使用之間的關係。Models 與 `record_evaluation.py --show` 依其種類顯示它，
  並附上該 exposure。

### Mode D（已於 K7 移除）

Mode D（`--mode D`，Batch 3 對 Diagnosis 頁 2026 年 10 月所提供排名的量測，評分政策 gate 1 比較
的輸入）已在 K7 隨其執行器與 probe 一起移除：`--mode D` 在命令列就被拒絕（結束碼 2），沒有任何
頁面或工作會啟動它。它 2026-10-27 的 GB10 執行保留為證據，在
`docs/working/batch3-acceptance-2026-10-27/`；設計在 `docs/working/scorer-measurement/PLAN_B05.md`。

**已保存的 Mode D 報告與紀錄仍可閱讀**，由這個版本未描述的每種模式共用的同一種顯示，依記錄內容顯示
（自 K8-6e.2 起，2026-11-07；在此之前以 Mode D 自己的標籤顯示）：在 Test 頁的 Result 與 Models 頁上，
它們讀作「Mode D (a measurement mode this version does not describe)」，每個指標以記錄中的名稱與數值
顯示、不四捨五入（`post_import_mrr 0.35`），score semantics 依記錄原文顯示
（`served:gnn_only:eta=1.0:sp=none`），絕不拆成評分模式與 η。Models 頁每種模式的紀錄各列一張表，
依首次出現的順序排列，不依測試分數為任何紀錄排名。Batch 3 這些名稱的意義：`post_import_*` 與
`coverage` 以版本的匯入後合格病例為分母，未觸及的病例計 0；`reached_*` 只計觸及的病例；匯入時排除
的病例另列在旁，絕不計入。每份報告也在同一組 embedding 上並列了 Mode C。Mode D 的數字不是模型的
核准排名，也不描述目前的診斷模型。

**已保存的 Mode D 報告依一般規則、以它自己的模式登錄**（自 K8-6c 起，政策 rev 15）：
`scripts/record_evaluation.py` 與 Test 頁的 Register 會像檢查每一份報告一樣檢查它（report store、
它的版本區塊、執行目錄、checkpoint 的位元組與 ledger），其紀錄保留 mode D。
同一次執行的同一份報告再登錄一次會回答 `already_registered`，不寫入任何東西。ledger 中既有的紀錄保留，也不會
擋下其他報告的下一次登錄。

### 登錄

- **`--record`** 在執行結束後立即登錄報告。**沒有加它時**，以及 `--record` 被拒絕時（結束碼
  3），執行會在一行中印出之後登錄用的指令，指名它量測的檔案：

  ```bash
  python scripts/record_evaluation.py --report "<registry>/versions/<label>/reports/<run id>/report.json" --checkpoint "<Workspaces folder>/<ws>/runs/<arch>/<run>/checkpoints/<file>.pt"
  ```

  checkpoint 是這次執行讀取的檔案，取其解析後路徑，所以不論檔名為何，這個指令都能用。每個路徑
  都加上雙引號，因此含空白的路徑在 POSIX shell、cmd 或 PowerShell 中都維持為一個參數。含有
  `"`、`$`、反引號、`%` 或 `!` 的路徑會被某個 shell 展開，必須自行加引號。任何種類版本上的執行都會
  印出它（自 research comparison Stage 6 起，包含 KG 邊集合與 generated split 的執行）。
- **`record_evaluation.py` 以兩個參數之一、且恰好一個，指明 checkpoint**（兩個都沒給或都給，
  命令列會被拒絕）：
  - `--checkpoint FILE`：這一個檔案，不論名稱為何，必須具有報告所量測的位元組；
  - `--checkpoint-dir DIR`：DIR 中直接存放的某個 `*.pt` 檔必須具有這些位元組。

  否則不寫入任何東西。`--record` 與 `record_evaluation.py` 走同一個函式，所以登錄的紀錄相同。
- **ledger** 是 checkpoint **解析後路徑**所在目錄中的 `evaluations.json`，不論報告經由哪條路徑
  而來：`--record`、`--checkpoint FILE`，或 `--checkpoint-dir DIR`（放在符合之檔案的解析後路徑
  旁；該檔案是連結時，那就不是 DIR）。在 run layout 下為
  `<Workspaces folder>/<ws>/runs/<arch>/<run>/checkpoints/evaluations.json`。以 symlink 指向的
  checkpoint，其 ledger 放在連結目標旁邊，服務也是在那裡找，所以同一組權重絕不會在連結旁多出
  第二個 ledger。量測與服務都以解析後路徑讀取 checkpoint，所以目錄在讀取檔案時就已確定。執行
  期間、或載入後未重新載入時被改指向的連結，不會改變該次執行的紀錄登錄在哪裡，也不會改變到哪裡
  找已載入模型的紀錄。不會為 ledger 建立任何目錄。
- **依執行登錄**（政策 rev 16，自 K8-6r.2 起）。一次執行就是版本報告存放處中的一個執行目錄。
  每筆紀錄都寫明它（`run_id`），ledger 會先找這次執行。結果：
  - **已登錄**（附序號）：每一次經過驗證的執行都有自己的紀錄，保留自己的數值、環境與 R10，
    不論位元組或時間為何。報告位元組完全相同的兩次執行是兩筆紀錄，數值不同的兩次執行也是。
  - **已存在**（`already_registered`）：同一次執行、同一份報告位元組再次登錄；不寫入任何東西。
  - **拒絕**：同一次執行帶著其他位元組回來。一次執行的報告在發佈時即封存，所以這個檔案是在
    登錄之後被替換的。訊息會指出該紀錄與兩個 digest。
  - **拒絕，不寫入任何東西**：這次寫入本身無法安全完成時，訊息會指出該紀錄：某筆紀錄不是物件
    或遺失了登錄序號（無法配置下一個序號），或這次執行自己的身分紀錄損壞（從執行身分邊界起
    應寫明執行卻沒有寫明的紀錄、寫明這次執行但 cohort、checkpoint 或報告 digest 讀不了的紀錄，
    或兩筆紀錄寫明同一次執行）。請從可信的備份還原該紀錄，再重新登錄。系統不猜測、不略過、
    不重新編號。找到完好紀錄的執行仍照上述回答。

  結果之後可能附上兩則說明，只供參考，從不拒絕任何東西。**群組說明**列出同一組條件（同一個
  checkpoint、cohort 版本與量測設定）下結果不同的其他紀錄、其執行與不同之處："Runs under these
  conditions differ: … Each run is kept as recorded."。兩次執行都開啟 deterministic algorithms
  時，會補充它們本應一致，需要調查。**歷史說明**指出在每次執行各有自己的紀錄之前寫入、且持有這份
  報告位元組的紀錄："possible overlap with record N, … not recorded whether this run is one of
  them"。這種舊紀錄從不替另一次執行回答 `already_registered`。沒有覆寫旗標；錯誤的紀錄以編輯
  這個可讀的 JSON 檔來更正，會留下 diff。
- **之後查看**：`python scripts/record_evaluation.py --checkpoint <file> --show
  <checkpoint sha256>` 讀取服務為該檔案所讀的 ledger，也就是其解析後路徑旁的那一個。它照原樣
  印出紀錄（JSON），再為每筆紀錄印一行：它的執行（在每次執行各有自己的紀錄之前寫入的紀錄為「not
  recorded」），以及這種紀錄與具名執行之間可能的重疊。共用檢查無法當作結果讀取的紀錄，則改印
  "record N (the ledger's record I) cannot be read as a result: <原因>"（自 K8-6e.1 起），原因與 API
  及 Models 所給的相同；JSON 仍照原樣印出它。若改用
  `--checkpoint-dir <dir>`，`--show` 讀的是該目錄內的 `evaluations.json`；對一個放連結的目錄
  而言，那不是服務所讀的 ledger。空的回答代表這個 ledger 沒有這組權重的結果，不代表它們從未被
  評估過。
- **登錄同一個 ledger 會輪流進行。** 登錄從讀取 ledger 到寫入 ledger 及其使用紀錄，全程持有
  ledger 的鎖（旁邊的 `evaluations.json.lock`，用後保留），跨 process 有效。等待超過 10 秒的登錄
  會以「忙碌」拒絕：這次沒有寫入任何東西，報告仍保留，請再登錄一次（`--record` 結束碼 3，
  `record_evaluation.py` 結束碼 1）。若 ledger 已寫入但使用紀錄沒有，會說「the usage history
  was not written」並附原因，紀錄照樣成立。不取鎖的修改（例如手動編輯）改過 ledger 時，仍會
  拒絕而不是覆蓋。
- 任何種類的**已登錄版本**的報告都會被登錄：supplied cohort、KG 邊集合，或以
  `import_cohort.py --kind generated` 保存的 generated split（research comparison Stage 6）。
  `--split` 的報告不會，原因是它沒有已登錄的版本，因此沒有 ledger 據以登錄結果的資料身分，
  而不是這樣的結果比較不重要（政策 rev 16）。它的報告與排名檔留在 `--output`；同一個 split 保存
  為版本後，以 `--cohort` 量測並登錄。

### 匯出所有結果：`scripts/export_results.py`（自 research comparison Stage 8 起）

一個唯讀的結果查詢服務（`src/api/services/results.py`）讀取所有保存的報告與所有可讀的 ledger
紀錄，這個指令把它們匯出為 CSV 或 JSON。**它以 operator 身分在這台機器上執行**：用這個帳號的權限讀取
你指定的目錄，不經過伺服器，所以沒有任何東西經網路提供，除了匯出檔之外不寫入任何東西。

```bash
python scripts/export_results.py --workspaces-root /srv/shepherd/workspaces \
    --registry /srv/shepherd/cohorts --format csv --output results.csv

# 多個來源，各自命名；篩選條件只保留相符的列
python scripts/export_results.py --workspaces-root lab=/data/lab/workspaces \
    --workspaces-root archive=/mnt/archive/workspaces --registry /srv/shepherd/cohorts \
    --protocol kg_link_prediction --role test --format json --output kg.json
```

- **來源一律明確指定**，數量不限：`--workspaces-root [NAME=]DIR`（子目錄為 workspace 的目錄，如
  `SHEPHERD_WORKSPACES_ROOT` 所指）與 `--registry [NAME=]DIR`。每個來源都以服務讀取自身設定的同一
  規則讀取（絕對路徑、必須存在；registry 須在 repository 之外），各自是獨立的來源；不會為它們讀取或
  修改這個 shell 的資料位置（它的 `SHEPHERD_*` 變數與 Settings 中儲存的值）。`NAME` 是各列顯示的
  來源名稱，絕不是路徑，也不是目錄本身的名稱
  （它可能透露超過匯出檔應有的資訊）；預設依給定順序為 `workspaces-root-1`、`workspaces-root-2`……
  與 `registry-1`……，兩個來源不得同名。
- **每個結果一列。** 保存的報告與 ledger 紀錄只有在紀錄指名該報告的 run 並持有其位元組時才合為一列；
  同一個 run 在數個來源中的副本是一列，列出每個位置。報告不在任何指定報告存放處的 ledger 紀錄顯示
  「report not available」；沒有任何指定 ledger 登錄的保存報告顯示「not registered in a listed
  ledger」；在每次執行有自己的紀錄之前合併的紀錄自成一列、沒有 run，絕不被算作一次執行，它持有的
  報告會說明可能與它重疊。同一實驗條件組的兩次執行，不論數值相同或不同，都是同一個 `condition_group`
  的兩列，並列出相異的欄位。
- **每列列出的內容**（以紀錄中有的為限）：checkpoint 的 SHA-256 與伺服器清單找到它的位置（來源、
  workspace、run 與檔案）、譜系、spec 摘要與結構（`spec`：紀錄中模型 spec 的每個值）、checkpoint
  記錄的訓練設定（規則、學習設定、實際生效的設定；只有權重的檔案沒有記錄）、紀錄中原樣的 weight
  transfer 與 loss identity（`weight_transfer`：該階段權重如何開始，紀錄有寫明時包括每個部分可訓練
  或凍結，以及開始訓練時下游權重的 SHA-256；`loss_identity`：損失的各項與係數，以及沒有可訓練參數
  的項）、資料的種類、標籤、角色
  與 digest、量測的 protocol、設定與環境（類別、regime、GPU、原生建置身分，以及 `components`：
  每個具名元件的紀錄中所有的事實，包括 requested、installed、available、selected 與 in effect 狀態、
  fallback 原因、版本、原生身分與來源事實；紀錄中沒有的事實不列出，文字中自成一個詞的絕對路徑會被取代；
  與其他文字相連的路徑，例如編譯旗標的 `-I/…` 或 `file:` URL，不會被攔下，因此元件的讀取器不記錄任何
  路徑）、KG 邊集合那次執行
  自己的計數（`run_counts`：評分的 pair 數、分數不是有限值的 pair 數）、資料與模型訓練的關係
  （supplied cohort 的 R10 狀態與計數在 `r10`；KG 邊集合的 exposure；generated split 的關係屬於它的
  分配方式，不做比較）、保存／登錄／條件組狀態，以及版本的內容參照。每個列出的 workspace 的每個
  ledger 都會被讀取，不論其所指的權重後來如何：checkpoint 檔已被移除或列出時帶有問題的紀錄仍是一列，
  其模型欄位為 unknown 並附原因。`unknown` 列出每個沒有來源的欄位與原因；不會用今天的 recipe 回填
  任何東西。
- **長格式**：每個結果的每個指標一列，含 `protocol`、`metric_name`、`value`（照紀錄的數值，整數仍是
  整數，或 `not_computable` 之類的狀態）、`unit`、`role` 與 `semantics`，因此不同 protocol 絕不共用同一個
  指標欄位。CSV 儲存格沿用 Diagnosis CSV 的規則（digest 寫成 `sha256:<hex>`、試算表會當公式執行的
  文字會被化解、數字不四捨五入）；JSON 以相同的列保留原本的型別。沒有案例 id、排名或伺服器路徑；
  報告中的 `checkpoint_path` 與 `data_dir` 絕不會被開啟。不設上限，也不依指標排序（由新到舊）。
- **無法讀取的項目**（被拒絕的根目錄、解析到根目錄之外的 workspace 項目、版本、報告存放處、損壞的
  報告、checkpoint 檔、ledger、被手動編輯的紀錄，包括沒有指名任何權重的紀錄）自成一列並附原因，
  不會遮蔽其他任何列；若列出的 ledger 中有指名某保存報告之 run 但無法讀取的紀錄，該報告會如實說明，
  而不是顯示「not registered」；stderr 會計數。篩選條件（`--family`、`--workspace`（找到該列的
  workspace：列出其模型的 checkpoint，或持有其紀錄的 ledger；自 Stage 8b 起；它比對 workspace 的
  名稱，在每個指定的 `--workspaces-root` 中都會比對，每一列的位置會寫出所在的根目錄）、
  `--protocol`、`--data-kind`、`--role`、`--environment-class`、`--device`、`--torch-version`、
  `--cuda-version`、`--software-revision`）一律保留這些列；欄位沒有值的列不符合針對該欄位的任何篩選。
- `--output` 必須是新檔案；既有檔案絕不會被覆寫。不給 `--output` 時匯出到標準輸出。

### 結束碼

| 指令 | 0 | 1 | 2 | 3 |
|---|---|---|---|---|
| `import_cohort.py` | 已印出預覽，或已提交版本 | 拒絕，一則以 "Nothing was written." 結尾的訊息（沒有東西可提交的預覽也是：沒有任何案例可排名、該部分沒有任何邊有負樣本 tail，或該 generated split 沒有任何樣本） | 命令列被拒絕 | — |
| `measure_scorer.py` | 已量測（加 `--record` 時：已登錄或已存在） | 某項檢查拒絕了這次執行：一則訊息，不寫入任何東西（在沒有 CUDA 的主機上給 `--device auto` 或 `cuda` 也是，在讀取任何東西之前）；或**已量測，但報告沒有寫出**（例如磁碟已滿或唯讀）：一則訊息說明可能留下了什麼，而那絕不會是可登錄的報告——`--output` 旁這次執行沒有報告的排名檔，或它在 `--output` 或排名檔位置佔用的空檔案（自 K8-6r.4 起，兩者都會讓同一路徑上的下一次執行被拒絕），或報告存放處中沒有 `report.json` 的執行目錄（寫出報告之後才失敗的執行，例如主控台被關閉，會說明報告在哪裡） | 命令列被拒絕，包括屬於另一種 cohort 的參數 | **已量測，但登錄被拒絕**：訊息會指出報告與之後登錄用的 `record_evaluation.py` 指令；若報告檔已不是這次執行發佈的位元組，則如實說明，並要求重新量測（那份報告可能已不存在） |
| `record_evaluation.py` | 已登錄、已存在，或已顯示 | 拒絕，一則訊息；不寫入任何東西 | 命令列被拒絕，包括 `--checkpoint` 與 `--checkpoint-dir` 都沒給或都給 | — |
| `export_results.py` | 已寫出匯出檔（無法讀取的項目是其中的列，並在 stderr 計數） | — | 命令列被拒絕（沒有來源、來源名稱重複），或 `--output` 已存在：不寫入任何東西 | — |
| `audit_split_overlap.py` | 已寫出報告 | 拒絕，一則訊息；不寫入任何東西 | 命令列被拒絕（例如已移除的 `--evaluation-cohort-kind`、只給 `--registry` 不給 `--cohort` 或反之，或與 `--cohort` 一起給出 `--splits`），並印出 usage 行 | — |

若 checkpoint 目錄對你而言是唯讀的，量測會以結束碼 3 結束：報告會保留，由可以寫入該目錄的人
用這次執行印出的 `record_evaluation.py` 指令登錄。

**`--record` 只登錄這次執行發佈的報告，且必須是這次執行讀取的 checkpoint。** 執行會保留它寫入的
報告位元組的 digest，以及這次 checkpoint 讀取的 identity；登錄時重新讀取報告，在解碼任何內容之前先
核對這次讀取的 digest，再核對它記錄的 checkpoint。若報告檔在這之間被替換、修改、損壞、刪除或無法讀取
——即使換成另一份合法報告（另一個 checkpoint 的，或另一個 cohort 版本的），或已變成指向報告存放處之外
檔案的連結——就不登錄任何東西，以結束碼 3 結束，並說明該路徑上的檔案不是它發佈的報告（或已不存在），
因此這次執行自己的報告可能已不存在：請重新量測以登錄這次量測。只有在讀回的報告確實是發佈的那份、而是
其他環節（例如 ledger）拒絕時，才會印出之後登錄用的指令。不加 `--record` 時一律印出這行指令：其他
執行的報告或結果都不能拒絕一次登錄，不論這次執行量測的是哪種資料。之後用
`record_evaluation.py` 登錄時，仍照舊以指定的 checkpoint 檔核對報告。

### Diagnosis 頁面顯示什麼

**自 M5-2 起（2026-10-21），Diagnosis 頁面只以狀態顯示目前載入之 checkpoint 已登錄的測試**，
位於「Model in use」卡片上："Recorded results: 3 · runs differ for 1"、"3 · comparison incomplete"（未設定
registry，或沒有任何一筆紀錄的 cohort 版本或其報告存放處能讀取；絕不顯示為一致）、"3 · runs differ
for 1; comparison incomplete for 1"（分開計數）、"3 · 1 not readable"（自 K8-6e.1 起：3 筆結果，以及 1 筆
共用檢查無法當作結果讀取的紀錄，分開計數，絕不算作結果；只有這一筆時為 "0 · 1 not readable"）、
"none in ledger"（兩者皆無）、
"no ledger"、"ledger not readable" 或 "not read"，與該 checkpoint 在「Change model…」中那一列的用語相同，並以
checkpoint 的 digest 而不是檔名來找（換成另一個模型之後，絕不會顯示前一個模型的狀態）。它的 ›
會打開 Details 的 Evidence，同一個狀態在那裡與訓練器的驗證數值並列（任務模型為 "Validation pooled MRR
(Trainer) … — selection metric on val, not an independent test"）；頁面上不顯示任何測試數字。
紀錄本身列在 Research › Evaluate › Models。

在 M5-2 之前，模型狀態（Model Configuration）在「Serving」那一行下方，為目前載入的 checkpoint
（`sha256:<前 12 字元>…`）完整列出 **「Recorded test results (Mode C)」**，透過
`GET /api/v1/evaluations/loaded-model` 讀取，用語如下。這個 route 仍以這些紀錄回應 API 用戶端，
且自 M5 審查起（BACKLOG 36）每筆紀錄都附上它的條件群組在存放處中的比較情形（`contest`），由儀表板
本身的實作依服務的 registry（§4.12）算出，但不附原因本身的文字，因為那些文字可能指名伺服器上的
路徑。**自 K8-6r.2 起這些值只做描述**（政策 rev 16）：`uncontested`（各次執行一致）、`contested`
（同樣條件下的執行結果不同，附上不同的欄位與每一個帶有不同報告的執行）與 `cannot_be_checked`
（比較不完整，絕不視為一致）對 API 用戶端保留同樣的字串，但都不再隱藏、排除或拒絕任何紀錄。每筆
紀錄也附上 `run_id`（登錄它的那次執行；在每次執行各有自己的紀錄之前寫入的紀錄為 `null`，顯示為
「not recorded」）與 `historical_overlap`（它可能與之為同一次執行的紀錄序號，從未確認）。**自
K8-6e.1 起，這組權重中共用檢查無法當作結果讀取的紀錄**（無法讀取執行身分，或不符登錄寫出的形狀）
依 ledger 中的順序列在 `unreadable_records`：它在 ledger 紀錄清單中的 `index`（從 0 起算，與寫入端
拒絕時所稱的編號相同）、仍可讀取時的登錄 `sequence`、`source_artifact_digest` 與 `run_id`（否則為
`null`），以及 `reason`：一行、至多 300 字元，以 ledger 紀錄中的路徑（也就是手動修正時要改的鍵）
指名每個被拒絕的欄位，絕不寫出其值（例如 "n_ranked: missing"、"environment.facts.gpu: missing" 或
"the regime's device is neither CUDA nor CPU"）；紀錄本身在某個物件內帶有的鍵（例如指標名稱或排除
原因）照原樣寫出，與可讀紀錄的指標名稱照原樣顯示相同。它絕不是結果，ledger 也照原樣保留它。`records_not_shown` 的意義不變，且一律等於這份清單的長度。不是物件、或未指名 checkpoint
digest 的紀錄不屬於任何模型，不會列出；整份無法讀取的 ledger 仍是 `ledger_not_read`，其中任何紀錄都
不列出。調查備註（investigation notes）不會顯示（BACKLOG 40）：

- 紀錄區塊開頭（第一筆紀錄之前）出現一次 **"Disease ranking by the model, approved scorer
  policy (Mode C)."** 與說明 **"This is the model's own Mode C disease ranking. Until B-1 ships,
  the Diagnosis tab ranks by the legacy GNN+SP mixture behind the path gate, so this number does
  not describe the tab's current ranking."**（原文照錄）；R10 標籤定義與已檢查／未檢查的說明在
  最後一筆紀錄之後出現一次。
- 每筆紀錄：role · label，附版本 manifest 的 digest（`version sha256:<前 12 字元>…`），因此同一個
  label 的兩次匯入（在重建的或另一個 registry 中）會顯示為兩個版本；以已排名案例計算的 Mode C
  指標（其 MRR 與 Checkpoint 那一行訓練器的 "Val MRR" 分開標示）；覆蓋率（`ranked/source`，附各
  排除數）；已檢查的關係（✓ 或不適用）；四個 R10 標籤——`unverifiable`（附該範圍的原因，與主控台
  相同）與 `no validation inputs recorded` 以文字顯示，**絕不顯示為零或數字**；環境類別（CUDA
  且開或關 deterministic algorithms，或 CPU）與 GPU；dataset 來源（合成 workspace 會特別標出）；
  登錄序號與時間、它的執行，以及在每次執行各有自己的紀錄之前併入它的報告數。
- 沒有紀錄時改為依原因的狀態，附標題與下一步（自 ops-wiring 與 UI 回合起，不指出檔案，也絕不說
  「ledger」）："No recorded result yet"（載入的 checkpoint 旁沒有登錄任何結果）或 "No recorded
  result for these weights"（旁邊的結果屬於其他權重），兩者都說明這不代表這組權重從未評估過，
  並說明記錄結果是操作者控制項；"▲ The recorded results beside the model in use cannot be read, so
  none is shown: <原因>"（原因會指出檔案、絕不指出其目錄，例如下述的 schema 2 檔案）；或 "The
  loaded model changed while its recorded results were read; refresh the page."。每筆紀錄的群組都
  顯示其調查註記，取自 route 的回答（`contest.notes`；無法全部讀取時 `contest.notes_readable` 為
  false，並如此說明）。
- **共用檢查無法當作結果讀取的紀錄**（不符登錄寫出的形狀，或無法讀取執行身分；自 K8-6e.1 起）
  列在結果之下，沒有結果時則單獨列出：一句附 ▲ 的琥珀色句子（"1 record for these weights cannot
  be read as a result; it is kept as written."）與一張表格 Index · Registration · Report ·
  Reason，各欄取自 route 的 `unreadable_records`（紀錄未以可讀形式帶有的序號或報告 digest 顯示為
  "not readable"）。它們絕不計為結果。
- **這個 route** 不接受任何參數，每次請求都讀取載入之 checkpoint 旁的 ledger，不寫入任何東西，
  也不回傳任何路徑、case id 或排名。「旁」指的是 pipeline 載入時所讀 checkpoint 之解析後路徑的
  目錄，所以之後未重新載入而被改指向的連結，不會讓查找離開服務中位元組的 ledger。它掛在自己的
  router 上，不在 pipeline router 中，因此卸載或保護 pipeline routes 的部署
  （`docs/working/results-review/SPEC_4_DEPLOYMENT_SECURITY.md`，B2）仍保有它。

### 行為變更（M4）

- **`measure_scorer.py --cohort-kind` 已移除**，以前 workspace 中當作 supplied cohort 的鬆散
  `<split>_samples.json` 也一併移除。`--split` 只接受產生器的 `train` 或 `val`，且需要
  `--output`；與它一起給出 `--registry`、`--training-evidence` 或 `--record` 會被拒絕。院方或外部
  cohort 以 `--cohort LABEL --registry DIR` 匯入並量測。
- **產生的 split 的報告不會被登錄**：`record_evaluation.py` 拒絕它（"a generated split's report
  is not registered"）。*K8-6r.4（2026-11-07）改寫說法，行為不變：* 原因是 ledger 尚未支援產生的
  split 這種資料身分（它沒有已登錄的 cohort 版本），而不是這樣的結果比較不重要；它的報告與排名檔
  留在 `--output`，把 ledger 擴充到它們是之後的工作。自 M5 起，`--output` 上的報告會更早被拒絕，
  因為沒有任何 registry 的報告存放處持有它（"… is not a report the registry's report store
  holds"，見下文）；上面引用的訊息是給被放進存放處的報告。兩者背後是同一個原因：產生的 split
  沒有已登錄的 cohort 版本，因此也沒有報告存放處。
  `--split val` 是挑選 checkpoint 用的 split，不是保留的測試資料。
- **產生的 split 的報告與排名檔改為先寫入暫存檔再改名就位**（排名檔先）；已存在的 `--output`
  仍會被取代。*已由 K8-6r.4（2026-11-07）取代：* 兩個檔案都絕不取代既有檔案。`--output` 或
  `<output stem>_ranks.json` 已存在（連結也算）的執行，會在讀取任何東西之前被拒絕，並說明它找到
  什麼；在檢查之後才出現的檔案同樣不會被覆寫：這次執行會失敗，並說明它留下了什麼。`--output`
  上的空檔案是一個發佈失敗的已佔用位置，不是報告；旁邊沒有報告的排名檔是一次中斷的發佈，不是
  結果：兩者都會讓同一路徑上的下一次執行被拒絕，並留在原處，因為不會為了騰出位置而刪除或改名
  任何既有檔案。拒絕訊息只檢查這兩個名稱，所以也會說明這樣的檔案還可能是什麼：另一次尚未完成的
  發佈，或在排名檔名稱上，另一個 `--output` 寫下的檔案。請改用新的 `--output` 重新量測。每個檔案以硬連結放到位，只要那裡已有任何東西，
  硬連結就會失敗；在沒有硬連結的檔案系統上（例如 FAT 或 exFAT），會先以新的空檔案佔用目標，再把
  寫好的檔案改名到它上面。這次改名本身就是會覆寫的呼叫：只有在目標仍是這次執行剛佔用的那個空檔案
  時，它才不會覆寫其他執行的檔案，因此它依賴期間沒有其他東西取代或移除這個佔用：本程式從不這麼
  做，但無法阻止其他寫入者或人這麼做。Windows 與真正的 FAT 或
  exFAT 掛載都未測試。
- **ledger schema 3（M4），自 K8-6r.2 起為 schema 4。** 既有的 schema 1 或 2 的 `evaluations.json`
  會被拒絕——`--record`、`record_evaluation.py`（`--report` 與 `--show`）以及讀取已登錄結果的程式
  都會拒絕，後者會回報 ledger 未讀取（Diagnosis 卡片上為 "Recorded results: ledger not readable"）。
  沒有任何東西會遷移它，其結果也不會被帶過來：**請手動封存**，例如
  `mv evaluations.json evaluations.v2.json`，以寫出它的版本讀取，並以這個版本重新量測需要的
  結果，再登錄新的報告（拒絕訊息也這麼說）。M4 之前寫出的報告同樣會被拒絕，並指示重新量測。
  **schema 3 與 4 都照原樣讀取**，讀取從不改寫檔案。第一次登錄進 schema 3 檔案時會寫成 schema 4，
  並記錄從哪個序號起每筆紀錄都寫明它的執行（`run_identity_from_sequence`）；較早的紀錄照原樣保留，
  其執行為「not recorded」，不會替它們編造執行。新的 ledger 從 schema 4 開始。只認得 schema 3 的
  版本會拒絕 schema 4 檔案（「ledger not readable」），直到再次升級為止；檔案中的內容不會遺失。
  `run_identity_from_sequence` 遺失或變得讀不了（檔案有紀錄卻沒有這個欄位、不是整數、小於 1，
  或大於下一個序號）的 schema 4 檔案仍可讀取，但沒有紀錄寫明的執行都不能登錄進去：請從可信的
  備份還原這個欄位。手動修改後仍可讀取的值會照寫入的樣子採用，與其他手動修改一樣。
- **`record_evaluation.py`** 接受 `--checkpoint FILE` 或 `--checkpoint-dir DIR`，恰好一個。不論
  哪一個，ledger 都寫在 checkpoint 解析後路徑的旁邊。對於 checkpoint 是連結的目錄，那是在連結
  目標旁邊，不再是所指名的目錄中。
- **`scripts/audit_split_overlap.py`**：`--evaluation-cohort-kind` 已移除；測試 cohort 以
  `--registry DIR --cohort LABEL` 稽核。只給 `--registry` 不給 `--cohort`（或反之），以及與
  `--cohort` 一起給出 `--splits`，都是被拒絕的命令列（結束碼 2，並印出 usage 行）。版本的圖與
  dataset record digest 會與這個 workspace 的 manifest 所記錄的比對，不載入 tensor；只讀
  `train`。報告的 `schema_version` 為 6。

### 自 M5-1 起：只從報告存放處登錄、結果不同的執行、使用紀錄、確定性執行

以下同時適用於 `measure_scorer.py --record` 與 `record_evaluation.py --report`，因為兩者走同一個
登錄函式。上面的結束碼不變。

**只有 registry 報告存放處中的報告才能登錄。** `--report` 必須指向
`<registry>/versions/<label>/reports/<run id>/report.json`，也就是量測印出的 `Report:` 路徑。
寫入任何東西之前，登錄會檢查四件事：

- 從這個路徑找出 registry 與版本，並讀取該版本；
- 報告必須完全指名這個版本（label、role、manifest digest、來源、圖、mapping 與計數）；
- 它的執行目錄名稱必須含有它量測的 checkpoint 的前 12 個十六進位字元；
- 上述 checkpoint 與 ledger 的檢查照舊適用。

放在其他任何地方的副本，在讀取之前就會被拒絕：「… is not a report the registry's report store
holds … Register the store's original instead」。副本仍可閱讀與分享，但不能登錄。指向存放處中
報告的連結，視為存放處中的原件；存放處中那個本身是連結、指向別處檔案的 `report.json` 則不算。
**registry 必須是部署的 registry**（自 M5 審查起，BACKLOG 37）：整個 registry 的副本以相同的結構
持有相同的位元組，但它會有自己的報告存放處與使用紀錄，而 Research › Models 與 job runner
從不讀取它們，所以副本中的報告會被拒絕（「… is not registered: the registry … is not the
deployment's: the results registry saved in Settings is …, which resolves to …」）。整個搬移的
registry，在 ⚙ Settings › Data locations 中的結果 registry 指名它的新位置之後（或在設定了
`SHEPHERD_REGISTRY` 的地方，服務與你的 shell 中的它都指名新位置之後），便可再次使用；沒有任何絕對
路徑被存成身分。如果
`--record` 發現它的 registry 已不再是部署的 registry（執行期間連結被改指向別處），執行會以 exit 3
結束、保留報告，且不提供稍後登錄的命令，因為那個命令也會以同樣的原因被拒絕。這項檢查攔下的是
誤用的 registry；刻意把這個變數設成副本後執行的指令，就會使用那個副本。產生的 split 的報告寫在
`--output`，從不在存放處中，所以現在它是因為這個原因被拒絕。

**結果不同的執行都會保留並加以描述，從不拒絕**（政策 rev 16，自 K8-6r.2 起；在此之前它們會封鎖其鍵）。
每一次有效的執行都是自己的紀錄，所以同一組條件（同一個 checkpoint、cohort 版本與量測設定）下結果
不同的執行都照記錄保留。登錄只讀取它要登錄的那次執行，並在結果之後印出群組說明（見上文）。存放處、
Test 頁、Models 與 API 把這樣的群組描述為「runs under these conditions differ」，指出不同之處與每一個
帶有不同報告的執行。未開啟 deterministic algorithms 時，執行結果本來就可能不同：這段描述是中性的，
每一個結果照記錄都是有效的。只有當該群組記錄 deterministic algorithms 開啟時，它的執行才本應一致，
頁面才以琥珀色加上「— investigate」標出差異。API 對它保留 `contested` 這個值，但意義已改為上述描述。
不加 `--record` 時，執行一律印出之後登錄用的指令。
調查的方式：

- 比較各報告的環境資訊（每份 `report.json` 的 `manifest.environment`）；
- 以 `--deterministic` 重跑，這是自己的一組條件。確定性執行本應一致，所以說明與頁面會把它們之間的
  差異標出、要求調查。

調查備註記錄誰看過、何時看過、發現了什麼。備註存在
`<registry>/versions/<label>/reports/notes.jsonl`，與該群組的報告放在一起，絕不寫進 ledger，也不
改變任何東西。Research › Test 可從儀表板新增備註，這是操作者控制項（§4.14）。這些工具從不刪除任何
東西。

**其他執行的報告從不擋下一次登錄。** 存放處中無法讀取或解析的報告、是連結且指向存放處之外的執行目錄
或 `report.json`，以及無法判斷其條件的報告，都各自以自己的執行、附自己的原因列出，不會標記其他執行
或任何群組。同一組條件下本版本無法比較的報告，會讓該群組的比較不完整（`cannot_be_checked`，
「comparison incomplete」），這只是描述。你要登錄的報告仍會完整檢查：它在存放處中的位置、位元組、
版本區塊、執行目錄、checkpoint 與 ledger。完全無法列出的存放處會讓 Test 頁無法確認任何報告，因此
Register 保持不可用並說明原因；請以 `record_evaluation.py --report …` 登錄該次執行，它只讀取那份
報告。

**使用紀錄**是 `<registry>/versions/<label>/reports/usage.jsonl`，每行一個 JSON 物件，只追加、
從不改寫。它記錄：

- 這個版本的每一次量測（`test_run`：時間、run id、checkpoint 與報告的 digest、該次的 mode 與指標、
  `n_ranked`、是否為確定性執行、裝置、是否要求 `--record`）；
- 每一次寫入 ledger 的登錄（`registered`：它的 run id、結果與該次執行自己的序號）。K8-6r.2 之前
  以已退役的結果 `corroborated` 寫入的項目保留在檔案中，並依其記錄內容顯示；
- 在 K8-6d 之前，每一次從依該版本分數排序的清單載入的模型（`model_load`：排序清單所用的指標與
  scoring 分組，以及載入是否生效並附原因）。依測試分數排序已退役，現在沒有任何程式寫入這類條目；
  已寫入的條目留在檔案中，Research › Models 依其記錄內容顯示（§4.14）。

它只保存彙總資料，不含任何 case id。量測會在報告發佈後、寫出 `--outcome` 檔之前，立即追加它的
條目。若追加失敗，執行會以結束碼 1 停止（"measured, but the run did not finish"），說明報告已寫出、
這次執行不在紀錄中，並且不會登錄；它的 outcome 檔仍會寫出，內容為 `"complete": false`。若 outcome 檔
無法寫出，執行也同樣停止，並說明它已在紀錄中。若登錄自己的條目無法追加，登錄仍然成立，並以一行
`NOTE:` 說明。每個條目都從新的一行開始：被中斷的追加（當機、斷電）會留下一行不完整的最後一行，下一個
條目會先把它結束，而不是接在它後面，讀取時則把它指出為不是條目的一行。寫入失敗的追加會被收回，不留下
條目的任何部分；若連收回也失敗，錯誤訊息會說明檔案末端可能留有它的一部分。每次追加 `usage.jsonl` 或
`notes.jsonl` 時，都會持有它旁邊的鎖檔（`usage.jsonl.lock`、`notes.jsonl.lock`），用後保留：請不要
刪除。另一個寫入者最多等待 10 秒。超過時，這個檔案不會寫入任何東西：備註會請你再新增一次，登錄仍然
成立並說明使用紀錄沒有寫入，量測則如上停止（結束碼 1），並印出之後登錄用的指令。

**`measure_scorer.py` 的新選項。** 它們是為 M5 的工作執行器準備的，也可以在已設定 GPU 鎖的
shell 中手動使用（§4.11）。
`--expect-version-sha256` 與 `--outcome` 只適用於 `--cohort` 的執行（與 `--split` 一起給出時
結束碼為 2）；另外兩個兩者皆適用：

```bash
python scripts/measure_scorer.py --mode <protocol> \
    --checkpoint <file>.pt --workspace <ws> \
    --cohort <label> --registry /srv/shepherd/cohorts [--record] \
    [--deterministic] [--expect-checkpoint-sha256 HEX] [--expect-version-sha256 HEX] \
    [--outcome FILE]
```

- `--deterministic` 會在 CUDA 啟動之前開啟幾項設定：PyTorch 的 deterministic algorithms（絕不是
  warn-only）、確定性的 cuDNN 並關閉其 benchmark，以及在該變數未設定時設定
  `CUBLAS_WORKSPACE_CONFIG=:4096:8`。它絕不退回非確定性執行或改用其他裝置。沒有確定性實作的運算會
  讓這次執行被拒絕、不寫入任何東西；PyTorch 未記載為確定性的 `CUBLAS_WORKSPACE_CONFIG` 也是。
  manifest 會記錄這些設定，所以確定性執行是自己的一組條件。PyTorch 只在相同平台、裝置與版本上承諾可重現；
  確定性模式防範已知的非確定性運算，並不為某個數字背書。
- `--expect-checkpoint-sha256` 與 `--expect-version-sha256`：當讀到的 checkpoint，或版本的
  `cohort.json`，具有其他 SHA-256 時（檔案在被選定之後改變了），在量測或寫入任何東西之前就拒絕這次
  執行。
- `--outcome FILE` 寫出一個小 JSON 檔。FILE 必須是新檔案，且所在目錄必須存在，否則在讀取任何東西
  之前就會被拒絕；因此先前執行留在該路徑的檔案絕不會被當成這次執行的 outcome，誤指的檔案也絕不會被
  覆寫。每次執行請指定一個新檔案（例如該工作自己的目錄中）。
  它在報告發佈後寫一次（`"complete": false`），結束時再寫一次（`"complete": true`）。內容包括報告的
  路徑、run id 與 digest、checkpoint 與版本的 digest、量測模式（`mode`：`C` 或 `D`，自 Batch 3
  起）、是否為確定性執行，以及在 `registration` 之下報告是否已登錄與原因。在報告之前就被拒絕的執行不會寫出 outcome 檔。這個檔說明的是這次執行做了什麼；
  紀錄仍是報告存放處與 ledger，「已保留」與「已登錄」從它們讀取。job runner 為它啟動的每次測試執行，
  在一個只屬於該執行的目錄中指定一個新的 outcome 檔（§4.11）。

---

## 4.10 Gradio 6.30.0 上的儀表板（自 M5 起，2026-10-20）

`/ui` 的儀表板現在執行於 **Gradio 6.30.0**（原為 5.29.1）。`pyproject.toml` 精確鎖定此版本，
`uv.lock` 只改了它強制帶來的部分：gradio-client 2.7.2、starlette 1.9.0 與 huggingface-hub
1.16.1，新增 brotli 1.2.0 與 hf-gradio 0.4.1，不再需要 aiofiles 與 ffmpy。其他套件的版本都沒有
改變。

**拉取這個版本後請執行 `uv sync --inexact`**（或重新執行 `deploy.sh` / `deploy.cmd`，兩者做的
是同一件事；`--inexact` 會保留 deploy 腳本在 lock 之外安裝的 PyG 擴充，見 `requirements.txt`）。
沒有退回 Gradio 5 的路徑：若仍裝著 5.29.1，服務會啟動、REST API 可用，但日誌會出現
`Failed to mount Gradio dashboard: mount_gradio_app() got an unexpected keyword argument 'theme'`，
而且沒有 `/ui`。

### 關閉了什麼，以及原因

儀表板以下列設定掛載，不論 `GRADIO_*` 環境變數怎麼設（`src/webui/app.py` 的 `mount_options`）：

| 設定 | 原因 |
|---|---|
| `run_history=False` | 否則 Gradio 6 會在瀏覽器中記錄每次呼叫的輸入與輸出，並提供存到 Hugging Face bucket 的選項。診斷的輸入是病人的表型。run history 頁面回 404 |
| `enable_monitoring=False` | 未設定時，`/ui/monitoring/summary` 會提供佇列的事件分析資料。現在回 403 |
| `mcp_server=False` | 否則會把儀表板的每個事件公開為 MCP 工具。相關 routes 不存在 |
| `ssr_mode=False` | 伺服器端渲染會啟動一個 Node.js 行程 |
| `analytics_enabled=False` | 設在儀表板本身，自 2026-10-12 起：不送使用分析，也不檢查版本 |
| `max_file_size="1mb"` | Gradio 每個上傳檔案的上限，作為 route guard 拒絕上傳路由之外的第二道防線（見下文；§4.13） |
| `footer_links=[]` | 自 M5-2 起：不顯示 Gradio 的頁尾（它的 API 頁面、「Built with Gradio」與它自己的 Settings——含儀表板配色沒有的深色模式與螢幕錄影） |

**CORS** 自 M5-1 起與 D8 一起收緊（§4.13）：**預設不允許任何跨來源的瀏覽器存取；管理操作仍由
後端的 D8 檢查。** 上層 app 保留它的 `CORSMiddleware`，但允許清單現在是空的（`src/api/main.py`）；
自 Gradio 6.25 起，上層 app 恰好使用這個類別時，掛載的 app 不再加上自己的 CORS 標頭，因此 `/ui`
也遵循同一政策。在 M5-1 之前，設定是 `allow_origins=["*"]` 與 `allow_credentials=True`，在
Starlette 1.9 下會回送每個請求的 `Origin` 並附上 `Access-Control-Allow-Credentials: true`：任何
網站的頁面，只要在持有服務的 HTTP 憑證或用戶端憑證的瀏覽器中打開，都能讀取 `/api/*` 與
`/ui/gradio_api/*` 的回應。現在不能了。

**被嵌入框架（framing）** 自 M5-3 起一律拒絕：每個回應——儀表板的與 API 的——都附上
`X-Frame-Options: DENY` 與 `Content-Security-Policy: frame-ancestors 'none'`
（`src/api/middleware/frame_guard.py`）。D8（§4.13）檢查的是請求從哪裡抵達，而不是它是從哪個頁面
發出的：在其他網站的 frame 中載入的儀表板，發出的是 D8 會允許的同源請求；沒有這項設定時，蓋在
惡意頁面上的隱形 frame 可能把操作者的點擊變成 Restart Backend 或 Load。沒有任何頁面嵌入儀表板，
包括它自己的頁面。

### route guard

Gradio 6.30 在每個掛載的 app 上加入兩個無法從上游關閉的 routes，並保留一個儀表板用不到的上傳
route。服務會在 Gradio 看到請求之前拒絕它們（`src/api/middleware/gradio_routes.py`）：

- **`/ui/gradio_api/file=<URL>`**（以及舊的 `file/<URL>`）。自 Gradio 6.20 起（issue #13593，
  PR #13596），伺服器會自己抓取 `http(s)://` 目標——不經過 `HTTPS_PROXY`——再以儀表板自己的位址
  回傳；對某些 URL，它會把遠端的 HTML 頁面以 inline 方式提供，就像儀表板自己的頁面一樣。任何
  URL scheme 的寫法都會被拒絕：大寫或大小寫混用、percent-encoded、`//host`。
- **`/ui/gradio_api/process_recording`**：把上傳的螢幕錄影轉成暫存檔，並可能執行 ffmpeg。Gradio 的
  設定面板（其螢幕錄影功能會送到這裡）自 M5-2 起已隨 Gradio 的頁尾一起隱藏；以其他方式送來的錄影
  同樣會被拒絕。
- **`/ui/gradio_api/upload`** 及其進度串流 `upload_progress`（自 M5-1 起）。儀表板沒有上傳
  控制項，而其他網站的頁面不需預檢就能把檔案 POST 到這裡：Gradio 每個請求最多會把 1000 個檔案
  寫進它的暫存目錄，而且從不刪除。*（2026-11-29，Datasets 這一輪，在 `claude/datasets-pipeline` 上，
  未合併進 `main`：儀表板現在會從 Datasets 的「This computer」送出檔案，送到服務自己的接收端
  `POST /api/v1/uploads/{kind}`（一個操作者路由，在讀取任何位元組之前檢查種類、名稱、長度與資料夾；§4.14），
  從不經過這個路由。這個路由仍被拒絕，它的拒絕訊息現在指名該接收端："Refused: files are sent to this
  server through POST /api/v1/uploads/{kind} only; nothing was written."）*
  *（2026-12-02：依擁有者 2026-12-01 的規則（客戶端能看到的只是 WebUI 介面，所有資料與模型都只存在於伺服器上，
  客戶僅可以操控伺服器下載、管理資料集並建立訓練集、推理模型），瀏覽器上傳連同其接收端一起退役。儀表板再次沒有上傳控制項；這個路由仍被拒絕，拒絕訊息不再指名任何路由：
  "Refused: this server takes no file from a browser. Its datasets come from its import folder or its own
  downloads. Nothing was written."）*

拒絕的回應是 `403`，附一行原因與 `connection: close`。請求本體不會被讀取，請求日誌會像其他
回應一樣記下這次拒絕。儀表板自己的下載不經過 Gradio 的 `file=` route（自 6a2d52e 的外部審查
OPS-C-R4 起）：每個匯出（Diagnosis 分頁的 CSV 與 Markdown 報告、Models › Results 的 Export）
都從 `/ui/download/<id>` 下載，連結只帶一個不透明的 id，不含任何伺服器路徑。這個 id 在檔案的
存活期間（寫入後一天）、且只在發出它的服務程序內提供該檔案，`HEAD` 與 `Range` 請求也一樣
（重新啟動前的連結即失效）；其他任何 id 都回應 `404`。頁面一律把這類連結當作下載處理，所以
點擊一個連結已失效的匯出，只會在瀏覽器中顯示下載失敗，儀表板與其中的結果和輸入仍留在畫面上。
（自 M5-2 起，Training 頁面的 Export CSV
以文字經由頁面自己的 server function 傳來，由瀏覽器存檔；伺服器不為它提供檔案。）

### 儀表板的其他變更

- **Training Console 的圖表**外觀與以前相同（y 軸從 0 開始，每條數列維持自己的顏色）。Epoch
  Window 現在只篩選資料列，x 軸隨之調整。（M5-2 以一張可縮放、沒有 Epoch Window 的圖取代：
  §4.14，Research › Prepare › Training。）
- **Runtime Settings** 在打開分頁時會重新整理重啟鎖定狀態：Gradio 6 不會在尚未打開過的分頁中
  執行 timer。自 M5-3 起，頁面顯示期間它改由儀表板共用的慢速 timer 再次讀取，自己不再有 timer。
  不論如何，只要有 GPU 工作（訓練或測試執行）正在執行，後端都會拒絕重啟（§4.11）。

### 平台

已測試的後端：Linux x86_64（開發環境）與 Linux ARM64（homelab，由 reviewer 檢查）。
**Windows 後端尚未以 Gradio 6.30.0 測試**，在有 Windows 後端可測之前一律標為未測試；Windows
瀏覽器則包含在瀏覽器檢查中。

## 4.11 一次只跑一個 GPU 工作：GPU 鎖與 job runner（自 M5 起，2026-10-20）

受管理的訓練與評估工作彼此互斥：WebUI 與 API 啟動的工作，以及從 shell 執行的
`scripts/train_model.py` 與 `scripts/measure_scorer.py`。**服務在 CUDA 上的推論也一樣**（自
2026-11-12 的 ops-wiring 輪起；見下方「CUDA 推論持有這把鎖」）。拿不到 GPU 的工作會被拒絕，並指出
是誰占用；不會排隊等候。

### GPU 鎖

每個部署一個鎖檔，不論使用哪個 workspace，只由 workspace 根目錄指名：

| 設定 | 鎖檔 |
|---|---|
| 生效中的 workspace 根目錄：`SHEPHERD_WORKSPACES_ROOT=/絕對路徑的根目錄`，否則是 Settings › Data locations 中儲存的 workspaces 資料夾（自 2026-11-16 起，§4.12） | `<根目錄>/.shepherd-gpu.lock`：**根目錄是這把鎖唯一的名稱**（自 2026-10-22 的根因修正輪起）；沒有其他設定能指名一把鎖 |
| 沒有 | **未設定鎖**：所有受管理的工作都會被拒絕（自 8242b47 的審查起）：CLI 在讀取任何東西之前以結束碼 1 結束，服務拒絕每一次啟動，並各自說明如何設定這把鎖 |

**`SHEPHERD_GPU_LOCK_FILE` 不再被讀取**（自 2026-10-22 的根因修正輪起）。它會在根目錄旁或取代
根目錄指名一個自己的鎖檔，所以設定了它的服務與只設定根目錄的 shell 都算已設定，卻鎖住兩個檔案、
並排執行（沒有根目錄的服務不會列出任何 workspace，但 `POST /api/v1/training/start` 接受
workspace 路徑）。請從服務的環境與你的 shell 中移除它；原本只設定它的地方，在設定根目錄之前，
每個工作都會以「未設定鎖」被拒絕。

**請只在沒有任何訓練或測試執行進行中時升級**（自審查修正第三輪起，2026-10-22），不論工作是從
shell 或從服務啟動：這個版本的鎖看不到較早版本所啟動的工作。未包含 M5 GPU 鎖機制的舊版完全不取鎖，
而根因修正輪之前的 M5 版本可能持有 `SHEPHERD_GPU_LOCK_FILE` 所指名的檔案（舊鎖名稱），這個版本不會檢查它。
為升級而停止服務會停止它所啟動的工作；從 shell 啟動的 CLI，請先用
`pgrep -af 'train_model.py|measure_scorer.py|setup_demo.py'`（或 `nvidia-smi`）確認。升級之後，
請從服務的環境與你的 shell 中移除 `SHEPHERD_GPU_LOCK_FILE`。

設定了卻無法使用的根目錄（相對路徑、不存在的目錄、服務帳號無權進入的目錄底下的路徑）會拒絕
所有工作，而不是在沒有鎖的情況下執行，狀態也會說明原因（`gpu.lock.problem`）。*2026-12-19（BACKLOG 120）：*
根目錄儲存在 Settings › Data locations、而已儲存的設定檔當下讀不出來時也一樣：狀態說明原因（絕不顯示系統
的原文）以及管理員該做的下一步，"The saved settings file … cannot be read (the server has too many open
files): the workspaces folder is not known. Ask the administrator to check the open-file limit, then try
again. The GPU lock under it cannot be checked either, so every managed GPU job is refused until the file
can be read."（權限不足是 "permission to read it is denied"，下一步是檔案的權限；其他原因是 "the system could
not read it"，下一步是服務日誌）。因此被拒絕的 training 或 Fine-tune 啟動會說 "The server has too many
open files, so training did not start. Ask the administrator …"（其他原因是 "The server could not check the
GPU lock, …"；權限不足則以 "The GPU lock cannot be checked: " 開頭，接著是狀態的那段文字）。測試執行的啟動
會先檢查報告的位置（修正第 1 輪起），並以同一原因的文字與下一步說明那項拒絕，例如 "The test report …
cannot be checked against the results registry, so it is not written: The saved settings file … cannot be
read (the server has too many open files): the results registry is not known. Ask the administrator to check
the open-file limit, then try again. Nothing was started."。系統的原文只寫進服務日誌，而下一次啟動會重新
讀取檔案：原因消除後就會啟動，不必修改檔案，也不必重新啟動服務。之前顯示 "(OSError: Too many open files) …
Fix it in Settings › Data locations."，而且因為讀取結果被快取，會一直拒絕，直到檔案變更或服務重新啟動為止。
*2026-12-19（BACKLOG 120，修正第 2 輪）：* 工作本身的程序也會讀取這個檔案（它的寫入規則與 GPU 鎖）；系統只在
那個程序裡拒絕這次讀取時，工作以原因的文字與下一步拒絕並結束，這就是它最後的錯誤；它的輸出說 "The saved
settings file … cannot be read (…)."，例外則只以一行說明："An unexpected error, written to the service log
with this job's whole output (job …); Ref: OSError"（權限不足時是 PermissionError：只有例外的類型，絕不是它的
文字）。系統的原文只寫進服務日誌：在此之前，每位檢視者都會在
工作的狀態與錯誤橫幅的 Details 中看到它。權限不足與其他原因一樣，視為鎖無法檢查：啟動以 "The GPU lock
cannot be checked: " 開頭（之前是 "cannot be used"，後面的文字卻說鎖無法檢查）。

`train_model.py` 與 `measure_scorer.py` 在讀完命令列後立刻取鎖——在解析裝置或讀取任何輸入
之前——並持有到結束。鎖被占用時，它們會再嘗試約一秒（讓剛要結束的工作不會擋下下一個），
然後以結束碼 1 拒絕，且不寫出任何東西：

```
measure_scorer: refused: the GPU lock /srv/shepherd/workspaces/.shepherd-gpu.lock is held by a training job (train_model.py, pid 41234 on gb10, since 2026-10-20T09:12:03+00:00, as it described itself). One managed GPU job runs at a time: wait for it to end, or stop it where it was started. Nothing was written.
```

`train_model.py` 會在 `train_model: refused:` 之後記錄同樣的句子。WebUI 與 API 在啟動工作前會
先檢查鎖，並以同樣的占用者拒絕這次啟動（"Nothing was started."）；工作自己的行程隨後再自行
取鎖。

**`train_model.py` 的每一個拒絕都只有一行**（自 K8-7b，2026-11-08 起）：它在佔用自己的 run 目錄
之前拒絕的任何事，都以 `train_model: refused: <原因> Nothing was written.` 說明，結束碼 1，不附
traceback（traceback 只在 `--debug` 下記錄）。其中包括：沒有 `--stage` 的執行（每次執行都要指明
stage，續接的執行也一樣：`--resume <checkpoint>` 加上它所續接之執行的 `--stage`）、已有檔案的
run 目錄，以及寫了本版沒有之設定的 `--config` 檔（"The configuration … names settings this
version does not have: num_workers."；自 K8-7 起，`num_workers` 與舊的模型設定如 `conv_type`、
`hidden_dim` 都屬此類，`--conv-type`、`--hidden-dim` 與 `--num-layers` 也已移除）。佔用 run 目錄
之後發生的錯誤則是一次失敗的執行，以 "Training failed:" 連同 traceback 記錄；在那之前發生、並非
拒絕的意外錯誤也是如此。

**服務與執行 CLI 的 shell 讀取同一個根目錄。** 自 2026-11-16 起，最簡單的方式是在 ⚙ Settings ›
Data locations 中選擇一次（§4.12）：服務、同一帳號的 shell 與服務啟動的工作都讀取那個儲存檔，任何
環境都不必設定。啟動時的變數在設定了它的行程中仍然優先：對於以 systemd unit 的 `Environment=`
行設定的服務（§4.12；unit 的範本為根目錄與 registry 各留有一行註解掉的設定），請給你的 shell 相同的
值（一個同時由 unit 的 `EnvironmentFile=` 與你的 shell 讀取的檔案）。看不到根目錄的 CLI 會被拒絕，
結束碼 1，不寫出任何東西（`train_model: refused: No workspaces folder is set, so the GPU lock is not
configured ... Choose the folder in Settings › Data locations ... Ref: SHEPHERD_WORKSPACES_ROOT`）；
`setup_demo.py --train-model` 透過同一個訓練器訓練，同樣如此。setup_demo.py 把示範資料寫進這個
根目錄，成為 `<根目錄>/demo`（除非 `--output-dir` 指名另一個資料夾），因此儀表板會列出它，資料也與
訓練所取的鎖在同一處；沒有生效中的根目錄時，不論有沒有 `--train-model` 都會被拒絕，不寫出任何東西
（自 T08 起：以前不論選了哪個資料夾，都寫到 repository 的 `data/workspaces/demo`；自 2026-11-29 起，在
`claude/datasets-pipeline` 上，那裡已有的示範資料也會被拒絕，見 §4.5）。每個讀到同一個根目錄的行程——服務、
你的 shell 與其中的 CLI——都取 `<根目錄>/.shepherd-gpu.lock`，沒有其他東西能指名一把鎖。單一設定
無法解決的情況（每個行程讀的是自己的設定）：環境中指定了另一個根目錄的行程，取的是另一把鎖。儲存的
根目錄只在沒有人持有舊鎖時才會改變（Apply，§4.12），取鎖者取得鎖之後也會確認位置沒有改變。
`python scripts/deployment_settings.py show` 印出 shell 讀到的內容，可與 Settings 比對。

**那個 shell 中也必須有 `SHEPHERD_REGISTRY`（或 Settings 中儲存的 registry）**（自 M5 審查起，BACKLOG 37）：
`measure_scorer.py --cohort`、`--record` 與 `record_evaluation.py --report` 只在它所指名的
registry 中運作，它未設定時一律拒絕（§4.9）。`EnvironmentFile=` 的讀法和 shell 不同：systemd
會保留值中間的空白，也會保留不是出現在值開頭的引號（systemd.exec(5)），所以像
`SHEPHERD_REGISTRY=/srv/my cohorts` 這樣的一行，服務與 source 這個檔案的 shell 會得到兩個不同的
值。請使用不含空白與引號的路徑。兩者不同時會被拒絕，絕不會猜測：拒絕訊息會列出設定的值，以及它
解析成的路徑。

持有者在持有鎖期間會把自己的描述寫在 `<鎖檔>.json`（工作類型、命令、pid、主機、開始時間），
供上面的訊息使用。這個檔案只是描述：鎖是鎖檔上的 `flock`。被強制結束的工作留下的描述檔無害：
下一個持有者一取得鎖就會移除它；而所描述的行程已經結束的描述檔，絕不會被當成持有者說出來
（拒絕訊息會改為說明：鎖由繼承了其描述子的行程持有，或由尚未描述自己的新持有者持有）。**工作執行中絕不要刪除鎖檔**：新建的檔案會成為第二把鎖。
不論根目錄位於檢出目錄中的何處，git 都會忽略鎖檔及其描述檔（自審查修正第三輪起），所以
`git clean -fd` 與 `git stash -u` 不會動到它們；但 `git clean -x` 與 `git stash -a` 連被忽略的檔案
也會移除，仍會刪掉它，所以工作執行中請勿在部署的檢出目錄執行它們。

這把鎖保證什麼、不保證什麼：

- **不論持有者如何結束都會釋放**：正常結束或發生錯誤時由持有者自己釋放；遭 SIGTERM 或
  SIGKILL 結束時由核心釋放，因此當機後沒有殘留的鎖需要清理。
- **它是合作式的。** 不取鎖的 GPU 程式不會被它擋住。服務只在 CUDA 推論時取這把鎖（見下方）；
  在 CPU 上服務不取鎖。拿不到記憶體的測試執行會以執行失敗回報，不登錄任何東西。
- **繼承的檔案描述子。** 工作啟動的程式不會保有這把鎖（描述子設為 close-on-exec）。工作以 fork
  產生、卻沒有啟動新程式的行程——例如 `fork` 啟動方式下的 worker pool——與工作共用這把鎖：
  工作正常結束時，鎖也會一併對該行程釋放；但工作被強制結束（或未釋放就結束）時，該行程會保有
  鎖直到它自己結束；這時拒絕訊息會說明所記錄的持有者已經結束。**服務啟動的工作各自是自己行程群組
  的 leader**（自 8242b47 的審查起），停止與 job runner 會結束整個群組，包括這些行程（見下）。
  訓練 CLI（`train_model.py`、`setup_demo.py --train-model`）不會 fork 任何 worker（自 K8-7，
  2026-11-08 起：它的各階段 sampler 在主行程中取出 batch，過去 fork 出的 DataLoader worker 已隨
  ShepherdGNN 的 loader 一併移除），所以不論以哪個訊號結束它的主行程，都會釋放鎖；當 CLI 是自己
  群組的 leader 時（在互動式 shell 中啟動的 CLI 透過 job control 就是），`kill -TERM -- -<pid>`
  會結束整個群組。`measure_scorer.py` 也不會 fork 任何 worker。
- **工作區根目錄（鎖檔所在之處）請放在本機檔案系統上。**
- **Windows** 使用 `msvcrt.locking` 鎖住檔案的第一個位元組；Windows 後端尚未測試。在那裡
  子行程是以 spawn 而非 fork 產生，不會繼承鎖的 handle；系統釋放已結束行程的檔案鎖可能
  有延遲；停止時對工作的主控台行程群組送出 CTRL_BREAK_EVENT，沒有主控台、無法送出的後端會改用
  TerminateProcess，它只結束主行程。在 Windows 後端未經測試之前，不加入行程群組真正的對應物 Job
  Object。

### CUDA 推論持有這把鎖（自 2026-11-12 的 ops-wiring 輪起）

服務在 CUDA 上提供的模型持有部署的 GPU 鎖，也就是工作與 CLI 取用的同一個檔案；從讀取任何候選
checkpoint 之前開始，直到操作者停止推論為止。決定的依據是服務裝置規則解析出的裝置（§4.8），而不是
請求裡的字。持有期間，訓練或測試的啟動會被拒絕（"The GPU is in use by this service's inference …
stop inference first with POST /api/v1/pipeline/stop"），從 shell 執行的 CLI 也一樣（`... is held
by an inference job (the SHEPHERD service's CUDA inference: stop inference first with POST
/api/v1/pipeline/stop, pid … ) ...`）。啟動工作絕不會卸載模型。**在 CPU 上服務不取鎖**，也不排除
任何東西。

- **載入**：不論是啟動時或 reload（Change model…、Models 的 Load、`POST /api/v1/pipeline/reload`），
  對 CUDA 裝置都先取鎖，再檢查 job runner（它剛啟動的工作在其行程取鎖之前就已占住槽位），然後才建置
  並檢查候選。被拒絕時什麼都不讀：GPU 使用中（指出持有者）、runner 裡有工作，或**沒有設定鎖**：
  沒有設定 workspaces 資料夾（或它被拒絕）時，CUDA 服務以工作同樣的說法被拒絕，CPU 服務仍可
  載入。在 CUDA 上換模型會保持同一把鎖；CPU 模型取代 CUDA 模型時，等 CUDA 模型已接受的診斷都結束後
  才交還鎖。被拒絕的候選（包括記憶體不足："The model in use keeps serving; stop inference first …"）
  讓使用中的模型與它的鎖維持原狀；不會為了騰出空間而先卸載。
- **一次只進行一個載入或停止。** 第二個載入，或載入中的停止，會立即被拒絕（"A model is being loaded
  in this service; … never queued"），不會排隊。
- **停止**是 `POST /api/v1/pipeline/stop`，操作者控制項（§4.13），帶 JSON 本文：`{}` 停止目前服務的
  任何模型，`{"expected_checkpoint_sha256": "<64 hex>"}` 只停止那個模型（其他模型繼續服務）。空的或
  形狀不對的本文以 422 拒絕。新的診斷立即被拒絕（503，"Inference is stopping …"）；已接受的診斷會跑完，
  沒有逾時、不強制結束；接著釋放模型、它的圖與鎖，然後回應才說 `"released": true`。沒有載入任何東西
  時回答 "Nothing to stop"。配置器交還的 GPU 記憶體是量出來的，不是保證的
  （`GET /api/v1/system/resources`）。**Diagnosis 的 Stop inference**（§4.14）是同一個停止，在服務
  行程內呼叫，並綁定卡片上顯示的那個模型。
- **啟動**：環境裡沒有設定模型時，服務啟動時不載入任何模型，也不會選用其他模型。環境裡設定的模型
  經過同樣的鎖與檢查；忙碌或被拒絕時，服務回報未就緒並附上原因（`/ready` 503）。
- **Restart Backend 與停止服務都會先停止服務推論**（見下方 job runner 一節）。重啟後不會再載入從頁面
  載入的模型；啟動時設定的模型會再載入。被強制結束的服務的鎖由核心釋放，沒有任何檔案假裝仍持有。

### job runner

Training Console 與訓練 API 背後的服務現在執行兩種工作，各自使用自己的腳本：訓練
（`train_model.py`）與測試執行（在已登錄的 cohort 版本上執行 `measure_scorer.py`，與操作者
執行的是同一個 CLI）。一次一個工作：

- **正在執行或仍在停止中的工作占用 GPU**，不論類型。停止仍在等待其行程結束時的訓練啟動，現在
  會被拒絕（以前會被接受，可能在正被停止的行程旁再啟動第二個行程）。
- **停止只作用於自己的工作類型**：訓練的停止永遠不會停止測試執行，反之亦然。它先對工作的主行程送
  SIGINT（它的正常停止），30 秒後對工作的整個行程群組送 SIGTERM，再過 10 秒對群組送 SIGKILL，並在
  工作沒有任何行程留下之後才回應：每個工作是自己行程群組的 leader，所以它未經 exec 而 fork 出、
  與它共用 GPU 鎖的任何行程會跟著結束；主行程結束後，runner 先結束群組中剩下的行程，才說明工作如何結束並
  釋出 GPU（自 8242b47 的審查起：以前 worker 可能在停止回答 "stopped" 之後仍存活並保有鎖）。成為
  zombie 的 worker（PID 1 從不回收的容器中）不持有任何東西，不會占住 GPU。
  `POST /api/v1/training/stop` 等待期間不再卡住 API 的其他部分與儀表板。**行程已經自行結束後
  才送達的停止**（其結果仍在讀取中）會被拒絕（`409`，"had already ended on its own ...;
  nothing was stopped"），且不改變任何東西：失敗仍是 `failed`，並保留其訊息。
- **工作如何結束：** 訓練為 `completed`、`failed` 或 `stopped`（與以前相同）；測試執行為
  `completed`、`failed` 或 `cancelled`，只有在取消確實結束了它時才是 `cancelled`（取消送達時
  正好自行結束的執行，保留它自己的結束狀態）。因訊號而失敗時會說明是哪個訊號（例如記憶體不足被系統
  結束時為 `Process ended by SIGKILL`）。**在測試執行的直譯器仍在啟動時送達的取消，也是取消**（自
  K8-13，2026-11-08 起）：在 POSIX 上，runner 啟動測試執行時暫擋 SIGINT，`measure_scorer.py` 一裝好
  自己的 handler 就接手，所以這次執行會印出 "measure_scorer: cancelled" 並因 SIGINT 結束。以前它會
  讓啟動以結束碼 1 或 2 結束（Python 匯入 `site` 時的 "Fatal Python error"），並被記錄為 `failed`。
  訓練執行不以這種方式啟動。
- **測試執行結束後，它的報告從磁碟讀取。** 每次測試執行都把它的 outcome 檔
  （`measure_scorer.py --outcome`，§4.9）寫進一個只屬於這個工作的目錄，其中寫明它發布的報告與那些
  位元組的 digest；這份報告是否保留、是否登錄，接著由登錄流程本身的 helper 以這個 digest 從
  report store 與 ledger 讀取，絕不從結束碼推斷（狀態的 `outcome` 提供 `kept`、`registered`、
  附原因的 `summary`，以及執行本身的 `run_outcome`）。**沒有 outcome 檔就表示沒有發布任何報告**，
  除非執行期間 store 中出現了它的 checkpoint 的執行目錄（在發布報告與寫出 outcome 之間被停止的
  執行），這時會以同樣的方式讀取，並說明這一點。執行讀取完畢後，工作目錄會被移除。取消後，狀態會
  說明留下了什麼；遭 SIGTERM 或 SIGKILL 結束時，還會指出暫存檔（`*.tmp`）可能留在哪裡：執行目錄，
  以及正在登錄報告的執行所屬 checkpoint 的目錄（其 ledger 所在處）。
- **Runtime Settings 的 Restart Backend** 在任何工作執行中時都會被拒絕，不論是訓練或測試執行
  （自 ops-wiring 這一輪的 B5 起，按鈕旁的提示文字是 "Restart is off while a GPU job (training or a
  test run) runs."），模型載入或推論停止進行中
  時也會被拒絕。在短暫延遲之後，它只在沒有工作占用時、並在與這個檢查同一步中關閉 job runner 的 GPU
  槽位，並保持關閉直到行程被替換；**接著停止服務推論**（自 ops-wiring 輪起）：已接受的診斷跑完，模型
  與 GPU 鎖在行程被替換之前交還，重啟失敗時也不會載入任何模型。延遲期間啟動的工作會讓重啟中止，之後才要求的啟動會被拒絕，絕不會因重啟而成為孤兒（自
  2026-10-22 的根因修正輪起）。在行程被替換之前開始的後端停止（Ctrl-C、`systemctl stop`）也會讓
  重啟中止：它的訊號會先被記錄下來，而重啟的最後檢查與 exec 是同一步（自審查修正第三輪起）。只有
  一種情況是這種自我 exec 的重啟無法避免的：在 exec 進行的那一刻到達、其處理函式還來不及記錄的停止
  訊號，會隨舊行程一起遺失，新行程則繼續服務；在 systemd 下，unit 會在 `TimeoutStopSec` 之後對整個
  服務送 SIGKILL（包括這期間啟動的工作），在終端機中則再按一次 Ctrl-C 即可停止新的後端。這是重啟以
  新映像取代自己行程的設計限制：由 supervisor 進行的重啟可以消除它，目前沒有建置（BACKLOG 47）。
- **停止後端就會停止它的工作**（owner 的決定，2026-10-22）。因為工作是自己行程群組的 leader，在
  執行後端的終端機按 Ctrl-C、Ctrl-\、終端機掛斷，或只對後端送 SIGTERM，都不再直接到達工作本身；改由
  後端在訊號到達時就開始像上面的停止一樣停止它（自 2026-10-22 的根因修正輪起，Ctrl-\ 也會導向這裡：
  以前它會讓工作帶著鎖繼續訓練；後端在工作停止之後仍以這個訊號結束）。**在每一種 POSIX 啟動方式下，
  被啟動的行程就是伺服器**（自審查修正第三輪起）：`launch_shepherd.sh` 以 exec 執行 launcher，
  launcher 再 exec 成 uvicorn，瀏覽器模式也是如此（瀏覽器由另一個獨立的輔助行程開啟），所以送給你或
  監管程式所啟動之 PID 的 SIGTERM 就是送給伺服器；以前在伺服器旁等待的 launcher 會獨自結束，伺服器則
  帶著它的工作繼續服務。在 Windows 上，launcher 在伺服器旁等待，停止要透過主控台的 Ctrl-C 或
  Ctrl-Break。在 systemd 下，unit 的
  `KillMode=mixed` 只把停止的 SIGTERM 送給伺服器（launcher 會 exec 成伺服器），伺服器以同樣方式停止
  它的工作，systemd 要等伺服器結束後才對剩下的行程送 SIGKILL，且在 `TimeoutStopSec=150` 之內——
  這涵蓋後端停止工作的最長時間；以前 unit 會在後端的正常停止之前，直接對工作的行程送 SIGTERM。伺服器
  當掉時，systemd 會對工作的行程送 SIGKILL。**從訊號起，job runner 的 GPU 槽位就關閉**：仍在進行中的
  啟動（傳送中的請求、已排入佇列的儀表板事件）會被拒絕（"The backend is stopping; nothing was
  started."），所以後端等待期間不可能有工作在執行。開著的儀表板分頁不會拖延它：uvicorn 結束前會等待每個開著的連線，
  而每個分頁都保有一個（它的 session heartbeat），所以後端在同一個訊號就結束這些串流。其他不會關閉的
  連線（例如一個永遠沒送完請求的客戶端）會讓後端繼續等待（"Waiting for connections to close"），
  但工作已經停止；第二次 Ctrl-C 會結束這個等待，而後端仍會等工作的停止完成才退出。後端被直接結束
  （SIGKILL、記憶體不足被系統結束）會讓工作繼續執行並保有鎖；GPU chip 會指出它；請用
  `kill -INT <pid>` 或 `kill -TERM -- -<pid>` 停止它。**不要以 `--reload` 執行後端**：uvicorn 的
  reloader 每次儲存原始碼都會重啟伺服器，每次重啟的關閉程序都會停止正在進行的訓練。
  `setup_demo.py` 印出的命令不再含 `--reload`，`python -m src.api.main` 也不再自動重新載入。
- `GET /api/v1/training/status` 新增 `job_id`、`end_time`、`exit_code` 與 `gpu`：占用 GPU 的
  工作（任一類型），以及鎖的狀態（`configured`、`path`、`held_by` 及持有者自己的紀錄 `holder`
  與 `holder_alive`、`problem`，以及沒有設定 workspace 根目錄時的 `unset`），與 GPU chip 顯示的是
  同一份讀取結果（`source` 欄位隨 `SHEPHERD_GPU_LOCK_FILE` 一起移除：根目錄是唯一的來源）。占用
  GPU 的測試執行會顯示在這裡，絕不會顯示成訓練。

自 M5-2 起，Research › Test 透過這個 job runner 從儀表板啟動與取消測試執行（§4.14）；沒有任何 API
route 會啟動測試執行。兩個 CLI 的
結束碼都沒有改變：鎖被占用屬於「寫出任何東西之前的拒絕」。

**第二個槽位，給資料工作**（自 Datasets 這一輪起，2026-11-29；在 `claude/datasets-pipeline` 上，未合併進
`main`）。runner 有兩個槽位：上面的 GPU 槽位（訓練與測試執行），以及一次只跑一個資料工作的資料槽位——一批
來源下載（`acquire_sources.py`，§4.5）或一次 workspace 建置（`build_knowledge_graph.py`）。資料工作從不讀取
也不取得 GPU 鎖，不需要 CUDA，也從不妨礙模型提供服務；第二個資料工作會被拒絕，並指名正在跑的那一個。它用
同樣的逐步升級方式停止，並送到它確切的 job id。每個資料工作都有一份紀錄，在它啟動之前寫出，進度檔放在旁邊：
`<state directory>/jobs/<instance key>/<job id>.json`（權限 0600；每種保留最新的 50 份），位於 launcher 的
state 目錄（Linux 上是 `~/.local/state/shepherd-advanced`，除非 `XDG_STATE_HOME` 或 `SHEPHERD_STATE_DIR`
指定了別處）。下次啟動時，被停止或被殺掉的服務留下的「執行中」紀錄會讀成 `interrupted`（「Interrupted when
the service stopped.」；發布之後則是「Interrupted when the service stopped, after its result was published; it
is complete.」），它擁有的暫存會被移除；不會重新啟動任何東西。服務已不在的資料工作行程，會在下一次檢查、或
在發布前的那一次檢查時停止，什麼都不發布。停止後端時，兩個槽位的工作會平行結束，仍在原本的時限內
（`TimeoutStopSec=150`）；任一槽位有工作時，Restart Backend 與 Stop service 都會被拒絕，並指名該工作
（「A workspace build is running」）。儀表板中啟動資料工作的頁面仍在建置中；手動執行的腳本照舊在 runner
之外執行。*（2026-11-29，在該分支的 `3175bff`：儀表板從 Datasets 啟動資料工作：Sources 的 **Get N files** 與
**Retry** 啟動來源工作，Workspaces 的 **Build workspace** 啟動建置，各自以 **Cancel download** 或 **Cancel build**
停止，送往畫面所畫工作的確切 id；見 §4.14「Datasets：Workspaces、Sources 與 Evaluation data」。手動執行的腳本仍在
runner 之外執行。）*

---

## 4.12 伺服器設定與伺服器的清單（自 M5-1 起，2026-10-20；自 2026-11-16 起在 Settings 中選擇）

M5 的控制項只作用於伺服器列出的項目，從不作用於請求指定的路徑（`docs/working/PLAN_TEST_RESULTS.md` 的 D7 與 D8；D8 決定誰可以觸發操作者控制項，§4.13）。伺服器列出什麼，來自它的
**資料位置**：workspaces 資料夾、結果 registry、匯入資料夾與訓練證據資料夾。**請在儀表板的
⚙ Settings › Data locations 中選擇它們**（見下文）：它們儲存在 repository 之外的一個小檔案中，
下次啟動時會再讀取。每個設定都在使用時讀取，順序如下：

1. **服務的環境變數**，已設定且不為空時（見下表）：這是啟動時的設定，永遠優先。請在啟動服務的
   地方設定它（執行 `launch_shepherd.sh` 的 shell，或 systemd unit 中的 `Environment=` 行），
   然後重啟服務。以這種方式設定的部署照舊運作；
2. 否則是 **Settings › Data locations 中儲存的值**（它已套用的值，見下文）；
3. 否則什麼都沒有：需要它的功能關閉並說明原因。**沒有任何東西會退回預設目錄**，repository 的
   `data/workspaces/` 也一樣。

部署模式從不儲存：明確設定的 `SHEPHERD_DEPLOYMENT_MODE`，否則是本機啟動的預設（§4.13）。*歷史：
從 M5-1 到 2026-11-16，這些設定只來自環境變數（「沒有任何請求、表單或儲存的 UI 檔案能設定它們」）。
owner 在 2026-11-16 撤回了這條規則：它讓雙擊啟動無法使用。明確設定的變數仍然優先。*

下表每個變數都是 Settings 中所儲存位置（括號內的名稱）的啟動時設定；值的規則兩者相同，儲存的值
在每次讀取時都會像變數一樣再檢查一次。

| 變數 | 值 | 未設定或被拒絕時 |
|---|---|---|
| `SHEPHERD_DEPLOYMENT_MODE` | 恰好是 `M1`（`m1`、` M1` 或 `M2` 都算其他值）；不儲存 | 本機啟動的預設（從桌面項目或 `launch_shepherd.sh` 以 loopback 綁定啟動時為 `M1`，§4.13），否則唯讀：每個操作者控制項都被拒絕（D8，§4.13） |
| `SHEPHERD_WORKSPACES_ROOT`（`workspaces_root`，Workspaces folder） | 一個已存在目錄的絕對路徑；其子目錄就是各個 workspace，其正下方的 `.shepherd-gpu.lock` 就是 GPU 鎖（§4.11） | 不列出任何 workspace，也沒有 GPU 鎖：每個訓練與測試執行都會被拒絕 |
| `SHEPHERD_REGISTRY`（`registry`，Results registry） | cohort registry（§4.9），即各指令以 `--registry` 接收的目錄：絕對路徑、已存在、位於 repository 之外；服務與各指令唯一從中登錄報告、在其中進行 `--cohort` 量測的 registry | 不列出任何 cohort 版本；每次登錄與 `--cohort` 量測都被拒絕 |
| `SHEPHERD_INTAKE_DIR`（`intake_dir`，Import folder） | 位於 repository 之外的已存在目錄，你把要匯入的 `shepherd-cases/1` 檔案放在這裡；絕對路徑 | 不提供任何匯入來源 |
| `SHEPHERD_SOURCES_DIR`（`sources_dir`，Source files folder；2026-11-29 起） | Datasets 下載或加入的本體與註解檔，依內容只存一份，並附上每份取得方式的收據；位於 repository 之外的已存在目錄，絕對路徑，且不在 Workspaces folder 或 Results registry 之內，也不包住它們 | 無法在 Datasets 下載、加入或建置任何東西 |
| `SHEPHERD_TRANSFER_DIR`（`transfer_dir`，Transfer folder；2026-12-01 起） | 選填：Datasets 寫出要交給另一台伺服器的 workspace 及其模型的套件、並讀取從另一台帶來的套件之處，通常是 USB 隨身碟掛載的資料夾（一個由服務帳號擁有的固定掛載點；拔出前先在桌面上退出）；位於 repository 之外的已存在目錄，絕對路徑，且不在 Workspaces folder、Source files folder、Import folder 或 Results registry 之內，也不包住它們。要在隨身碟掛載時儲存。資料夾目前不在時設定保留，顯示「Not there now」，不會被永久拒絕：那是隨隨身碟一起消失的資料夾，例如桌面自動掛載的 `/media/<account>/<label>`，或固定掛載點底下、位於隨身碟上的資料夾（`<mount point>/shepherd`，儲存前先在隨身碟上建立）。固定掛載點本身在隨身碟拔出後仍然存在、是空的：它通過所有檢查，且是這台伺服器自己的磁碟，此時匯出的套件會寫在那裡；Check 會在 Holds 一行之下說明（「On this server's own disk: no drive is mounted there.」；自 2026-12-01 的審查起） | 無法匯出或匯入任何套件 |
| `SHEPHERD_TRAINING_EVIDENCE_DIRS`（`training_evidence_dirs`，一個清單：Training evidence folders） | 選填：R10 證據目錄，與 `--training-evidence` 接收的相同，以 `:` 分隔（Windows 為 `;`）；每一個都必須是已存在的絕對路徑 | 無；已知不是目錄的項目會讓整個設定被拒絕；無法檢查的項目會保留並附註 |

若服務是從會設定它們的 shell 或 unit 啟動（每一個都優先於 Settings 中儲存的值）：

```bash
export SHEPHERD_DEPLOYMENT_MODE=M1
export SHEPHERD_WORKSPACES_ROOT=/home/you/SHEPHERD-data/workspaces
export SHEPHERD_REGISTRY=/srv/shepherd/cohorts
export SHEPHERD_INTAKE_DIR=/srv/shepherd/intake
```

- **`M1`** 是 SPEC_4 的單一 workspace 部署：在本機上，或經由 SSH forwarding 存取，由 owner 或
  指定的技術人員操作（`docs/working/PLAN_TEST_RESULTS.md` §4.9 問題 3）。它是操作者控制項檢查的條件之一，而不是授權。其餘條件由
  D8 在處理每個請求時檢查。不要在 reverse proxy 後面、或在其他人也能登入的機器上設定它。
- **部署模式由 D8 套用**（§4.13）：每個操作者控制項在處理請求的當下都會讀取它；未設定（本機
  啟動以外）或任何其他值時，每個控制項都被拒絕，部署對它們而言是唯讀的。診斷、狀態頁面與唯讀
  清單不受影響。
- **workspace 根目錄可以位於 repository 內**（例如 repository 的 `data/workspaces/`），但必須
  由你明確指定；建議的資料夾是 `~/SHEPHERD-data/workspaces`。相對路徑、不存在的目錄與檔案都會被拒絕。
- **GPU 鎖跟著 workspace 根目錄走**（§4.11）：鎖是 `<根目錄>/.shepherd-gpu.lock`，這是這把鎖
  唯一的名稱；`SHEPHERD_GPU_LOCK_FILE` 不再被讀取。執行正式 CLI 的 shell 需要相同的根目錄；沒有
  設定根目錄時，每個訓練與測試執行都會被拒絕。
- **registry 與 intake 目錄存放病人層級的資料。** 兩者都遵循 registry 的規則（§4.9）：相對
  路徑、不存在的目錄，以及解析後落在 repository 內的路徑（包括經由 symlink）一律拒絕。命令列的
  `--registry` 與 `SHEPHERD_REGISTRY` 由同一個函式檢查。請把兩者建在只有執行服務與指令的帳號
  讀得到的地方，例如 `mkdir -m 700`。
- **服務帳號無法到達的目錄**（它無權進入的上層目錄）會以「無法檢查」（cannot be checked）
  拒絕並附上錯誤，其功能關閉；證據目錄是例外（見下一項）。在 registry 內，服務讀不到的
  `versions/` 會讓 cohort 清單附上這個原因、不列出任何項目；讀不到的版本、`reports/` 或 run
  目錄會附原因列出，清單的其餘部分照常列出。
- **證據目錄**：空的項目（重複或結尾的分隔符）會被略過，絕不會被當成工作目錄讀取。重複的項目
  只保留一次。服務帳號無法檢查的項目（無權進入的上層目錄、I/O 錯誤）是選用的證據，因此會保留：
  Test 頁面以琥珀色標出它，Start 仍可使用。R10 無法查看它：在別處找到的範圍仍是找到；在別處都
  找不到的範圍為 `unverifiable`，並指出它。相對路徑、不存在的目錄與檔案仍會讓整個設定被拒絕。

### 所有入口共用一套資料位置（2026-12-09）

儀表板、HTTP API、命令列與服務啟動的背景工作，都從同一個設定取得資料位置，順序為：該程序設定的
變數（`SHEPHERD_*`，見上表），否則 Settings › Data locations 中儲存的資料夾，否則沒有。**沒有指定時，
任何程式都不會讀取 repository 的 `data/`**：缺少設定或檔案時會明確說明並拒絕，絕不改讀其他位置。
你刻意指定的 repository 內資料夾會照指定使用（Workspaces 資料夾可以在 repository 內；下表中存放病人
層級、來源或傳輸資料的四個資料夾不行）。忽略規則保證 `data/` 下的任何內容不會進入 GitHub。

| 資料夾（建議位置） | 存放內容 |
|---|---|
| Workspaces（`~/SHEPHERD-data/workspaces`） | 每個 workspace 一個目錄，以及 GPU 鎖 `.shepherd-gpu.lock` |
| Results registry（`~/SHEPHERD-data/registry`） | cohort 版本及登記於其下的報告 |
| Import（`~/SHEPHERD-data/import`） | 你放入待匯入的 `shepherd-cases/1` 檔案 |
| Source files（`~/SHEPHERD-data/sources`） | 四個來源檔案，每個依角色與 SHA-256 只存一份，附取得收據：`<role>/<sha256>/<file>` |
| Transfer（選用；USB 隨身碟的資料夾） | 匯出給另一台伺服器、或從另一台帶來的套件 |
| Training evidence（選用） | R10 證據目錄 |

**workspace** 是 Workspaces 資料夾中的一個目錄：圖匯出（`kg.json`、`node_features.pt`、
`edge_indices.pt`、`num_nodes.json`）、樣本（`train_samples.json`、`val_samples.json`）、
`split_manifest.json`、`kg.provenance.json`（四個來源的 digest）與 `workspace_build.json`，以及每次
模型執行的 `runs/<encoder>/<日期>_<run 名稱>_<run id>/`（`checkpoints/`、`logs/`）。本次不更改這些結構。

**命令列必須指明所用的資料，不做任何假設：**

- `train_model.py --workspace NAME` 訓練目前生效的 Workspaces 資料夾中以該名稱列出的 workspace（使用
  伺服器本身的查找），或以 `--data-dir PATH` 指定 workspace 目錄（包括 repository `data/workspaces/`
  下的舊 workspace），檢查規則與之前相同。兩者皆無時拒絕執行。*2026-12-09 之前，只給 `--stage` 的執行
  會讀取目前目錄下的 `data/workspaces/default`：若該處有 workspace，就不論 Settings 指定哪個資料夾都在
  其上訓練並寫入；若沒有則被拒絕；它從不建立 workspace。*
- `build_knowledge_graph.py --source ROLE=SHA256` 使用目前生效的 Source files 資料夾中保存的檔案，以
  Datasets 建圖相同的方式找到並檢查，並依該 digest 讀取；各角色的路徑參數（`--mondo-path` 等）與
  `--external-dir DIR`（以固定檔名存放兩個註解檔的資料夾）都保留。沒有任何方式指定的註解檔會被拒絕。
  *2026-12-09 之前，`--external-dir` 預設為 repository 的 `data/external/`。*
- `build_knowledge_graph.py --workspace NAME` 在目前生效的 Workspaces 資料夾中建立該名稱的新 workspace，
  之後 `train_model.py --workspace NAME` 即可訓練它；含路徑分隔符或絕對路徑的值是路徑（`./NAME` 表示目前
  目錄）。沒有生效的 Workspaces 資料夾時，單純的名稱會被拒絕（2026-12-09，第二輪；之前單純的名稱被當成
  目前目錄下的路徑）。
- **省略資料夾參數時，使用這個設定給出的資料夾**（2026-12-09，第二輪）：命令列以伺服器相同的方式讀取
  （該命令設定的變數，否則 Settings › Data locations 中儲存的資料夾，並套用伺服器本身的檢查）。適用於
  `acquire_sources.py --sources-dir`、`import_cohort.py --registry`、`measure_scorer.py --registry`
  （搭配 `--cohort`）、`export_package.py --transfer-dir`、`--sources-dir`（搭配 `--source`）與
  `--registry`（搭配 `--results`）、`import_package.py --workspaces-root`，以及未給 `--workspaces-root`
  也未給 `--registry` 的 `export_results.py`（讀部署自己的資料夾，與 Results 區段相同）。沒有設定也沒有
  參數時拒絕執行，並同時說明該設定與該參數；不假設任何資料夾。以參數指定的資料夾照指定使用，其中
  registry、import、source files 與 transfer 四個資料夾套用與伺服器相同的規則（必須在 repository 之外）。
  服務啟動的工作一律由服務傳入每個資料夾，工作本身不另讀設定。`import_package.py` 的 `--sources-dir` 與
  `--registry` 維持原意：省略時不加入該類內容。*2026-12-09（第二輪）之前這些參數都是必填，命令列使用者
  須自行從 `scripts/deployment_settings.py show` 複製資料夾路徑。*
- `measure_scorer.py` 與 `import_cohort.py` 指定 workspace 的方式與 `train_model.py` 相同：
  `--workspace NAME`（目前生效的 Workspaces 資料夾中列出的名稱）或 `--data-dir PATH`；兩者皆無或同時
  給出時拒絕（2026-12-09，第二輪；之前 `--data-dir` 為必填）。
- 背景工作執行器與 `POST /pipeline/reload` 會拒絕 `data_dir` 為空的請求（2026-12-09 之前分別被當成
  repository 的 `data/workspaces/default` 或目前目錄）。
- **空白的名稱或路徑不代表任何資料夾**（2026-12-15；Codex 對 4b0e5b83 的審查，B2）：`--workspace` 或
  `--data-dir` 給的是空字串或只有空白（例如 shell 展開了未設定的變數），以及 `train_model.py --config`
  中這樣的 `data_dir`，都會在讀取任何內容前被拒絕。在此之前 `import_cohort.py` 與 `measure_scorer.py`
  會把 `--data-dir ""` 當成目前目錄。明確給出的 `.` 照一般路徑處理，含空格的路徑照原樣保留。透過 HTTP，
  空的 `data_dir` 在 `POST /training/start` 與 `POST /training/finetune` 都是無效請求（422；後者之前回
  409）；409 保留給與工作狀態衝突的情況。
- **每一筆寫入資料夾的動作，都依 Settings 的規則讓資料夾彼此分開**（2026-12-16；Codex 提出、owner
  轉交本輪採用並將在本輪審查時確認的規則；見 `docs/CONFIG_AUTHORITY.md` 同日的說明）。寫進 Workspaces
  資料夾的新 workspace、訓練 run、GPU 鎖、評估紀錄或基因 fixture，寫進 Results registry 的 cohort
  版本、報告、使用紀錄或備註，寫進 Source files 資料夾的來源檔，以及寫進 Transfer 資料夾的套件，只要
  寫入位置與 Settings 要求分開的資料夾相同、包含它或位於它之內，都會在寫入任何內容前被拒絕；那個資料夾
  可以是目前生效的、以參數指定的，或已設定但未生效的（啟動時設定的變數，或手動編輯的設定檔）；連結到
  該資料夾，或以另一條路徑到達它（該資料夾本身的 bind mount、掛載兩次的磁碟），都視為該資料夾。同樣的
  設定與同樣的位置，從每個入口得到同樣的結果：`build_knowledge_graph.py --workspace`（名稱或路徑）、
  `setup_demo.py`、`train_model.py`、`measure_scorer.py`、`record_evaluation.py`、`import_cohort.py`、
  `acquire_sources.py`、`export_package.py`、`import_package.py`、`derive_task_fixture.py`、服務啟動的
  工作，以及會寫入的頁面。套件也要與它所匯出的 workspace 分開，`import_package.py --registry` 則套用
  registry 本身的規則（必須是 repository 之外已存在的資料夾）。服務啟動的工作沿用服務啟動時檢查過的
  資料夾，不另讀設定；手動加上 `--progress-file` 的命令，與不加時一樣會和設定比對。*2026-12-16，修正第 1
  輪：* 整個 bind mount 到另一個資料夾之內的資料夾，在那裡同樣視為它本身；以路徑指定的 workspace，其訓練
  run、基因 fixture 與 checkpoint 旁的評估紀錄，都以 workspace 本身的目錄判斷；「Create suggested folder」
  不會建立隨後 Save 會拒絕的資料夾；Settings 的 Apply 不會在規則拒絕的位置建立 GPU 鎖檔。*2026-12-16，
  修正第 2 輪：* 路徑依實際寫入的位置判斷（`X/lnk/..` 是 `lnk` 所連到資料夾的上一層，與 Settings 的讀法
  相同）；每次寫入都在它自己的位置判斷，而不只判斷它所屬的資料夾，所以整個掛載在 registry 的
  `sources/`、Source files 資料夾某個 role 的資料夾、`.incoming` 或 workspace 的 `runs/` 的資料夾，命令與
  服務啟動的工作都會在那裡發現；run 版面上方的資料夾，只有含 `split_manifest.json` 時才視為 workspace；
  規則拒絕的匯出不會刪除先前匯出留下的暫存。*2026-12-16，第 3 輪驗證：* 寫成 `<workspace>/../run2` 的
  訓練紀錄資料夾，與直接寫出的位置一樣，指的是 workspace 旁邊的位置；手動執行的匯入，會在暫存 workspace
  之前先比對來源檔的位置。*2026-12-16，Codex 審查 `1301de18` 之後：* owner 採用這條規則、下方 GPU 鎖的
  拒絕，以及在可信任的本機環境中確認工作由服務啟動的檢查。
- **拒絕訊息的內容**（2026-12-16）：兩個位置、各自的來源（「in effect」、「set, not in effect」或參數名稱）、
  兩者必須分開的原因，以及修正方式：改用另一個資料夾或其外的位置，或在 Settings › Data locations 修正
  資料夾，並列出要檢查的變數（啟動時設定的變數優先於 Settings）。不會移動、覆寫或刪除任何內容。命令的
  結束碼與它其他資料夾拒絕相同（`acquire_sources.py`、`export_package.py` 與 `import_package.py` 為 2，
  其餘為 1；見下方的已知問題），服務的啟動回覆「Nothing was started.」，CUDA 推論的拒絕會說出是哪兩個
  資料夾。Workspaces 資料夾與已設定的 Source files 或 Transfer 資料夾重疊時，GPU 鎖無法在其中取得，所以
  所有 GPU 工作與 CUDA 推論都會被拒絕，直到資料夾修正為止。
- *已知限制（2026-12-16）：* 以另一條路徑到達被分開資料夾的子資料夾（例如 Transfer 資料夾內某個資料夾
  的 bind mount）不會被發現（BACKLOG 112），所以每個資料夾請只掛載一次；操作者自己命名的報告檔（各 audit 的
  `--output`、`export_results.py`、`build_index.py`、`measure_scorer.py --split --output`、
  `measure_scorer.py --outcome`）不屬於資料資料夾的寫入，不會檢查；已設定但因其他原因被拒絕的資料夾（相對
  路徑、不存在的磁碟、位於 repository 內的資料夾）在修正前不受保護。確認工作由服務啟動的檢查，是為了防止
  誤用，不是安全邊界：手動執行的命令若把工作擁有者變數設為其父程序的 pid，並另外放入一份屬於它的未結束
  工作紀錄，就會略過比對。訓練在取得 GPU 鎖之後才被拒絕時，會在它自己的 Workspaces 資料夾留下空的鎖檔
  （BACKLOG 103）。整個掛載在工作資料夾內、但比服務啟動工作時能指出的位置更深之處的資料夾（已存在的來源
  檔 digest 資料夾、匯入加入的測試結果版本），手動執行命令時會發現，服務啟動的工作則不會（2026-12-16）。
  確認工作由服務啟動的檢查，無法分辨同一個系統帳號下的不同操作者：需要彼此分開的操作者若共用可寫入工作
  紀錄的帳號，必須另外做權限隔離，目前沒有建立。路徑經過尚不存在的資料夾再接 `..`
  （`Sources/new/../../elsewhere/x`）時，會在經過的位置留下那個空資料夾（BACKLOG 114）；建圖在手動指定
  `--progress-file` 時被拒絕，那個進度檔已經寫出（BACKLOG 115）（2026-12-16，Codex 審查 `1301de18`）。
- *已知問題（2026-12-15）：* 因為沒有設定、也沒有參數指定資料夾而被拒絕時，`acquire_sources.py`、
  `export_package.py`、`import_package.py` 與 `export_results.py` 的結束碼為 2，
  `build_knowledge_graph.py`、`train_model.py`、`measure_scorer.py` 與 `import_cohort.py` 則為 1。
  預定的規則是參數問題用 2、執行失敗用 1；待確認讀取這些結束碼的腳本與頁面相容後再統一。

**在另一台伺服器匯入的套件**會進入該伺服器自己設定的 Workspaces、Source files 與 Results registry
資料夾（由服務解析後交給匯入工作）。所有位置都可在 Settings 中更改；`~/SHEPHERD-data` 只是建議。

### 在 Settings › Data locations 中選擇（自 2026-11-16 起）

從桌面項目或 `launch_shepherd.sh` 啟動儀表板，開啟 ⚙ Settings（同一個設定再啟動一次，不會啟動第二個
服務：它會開啟正在執行的那個；那台電腦上開不了瀏覽器時，則印出要開啟的網址；它的「Operator controls」
一行說的是正在執行的那個。第二次啟動的環境變數若設定了正在執行的那個目前沒有生效的部署模式或資料位置，
則什麼也不開啟：它說明正在執行的是什麼、其網址與它自己設定了什麼，並以狀態 1 結束；請先停止正在執行的那個
（Settings › Stop service），再重新啟動。在執行中的那個做 Save 與 Apply，絕不會讓一次什麼都沒設定的
啟動被拒絕。自 6a2d52e 的審查起；以前這樣的啟動會開啟正在執行的那個並回報成功）。**Data locations** 面板每個位置
一列（Workspaces folder、Results registry、Import folder、Training evidence folders；自 2026-11-29 起在
`claude/datasets-pipeline` 上還有 Source files folder，「Ontology and annotation files that Datasets downloads
or adds, kept once by content. Needed to download, add or build.」；自 2026-12-01 起還有 Transfer folder，
「Where Datasets writes and reads packages, usually a USB drive's folder. Optional.」，資料夾目前不在（隨身碟
已拔出）時顯示「○ Not there now」與下一步「If it is on a USB drive, plug the drive in on the server.」，
不會顯示「Not usable」；空的固定掛載點則是存在的資料夾，位於這台伺服器自己的磁碟上，其 Check 會在
Holds 一行之下說明「▲ On this server's own disk: no drive is mounted there.」，自 2026-12-01 起）：誰需要它、
目前生效的值與來源（「Saved in Settings」、「Set when the service started」），以及一個路徑框。
沒有生效值的列保持路徑框打開（「Set to」）：那就是下一步。已設定的列在路徑框的位置顯示它的值與
**Change…**（自 2026-11-24 起），按下後在原處打開路徑框（「Change to」），焦點移入框內，並在 Check
與 Save 旁附上 **Cancel**；Cancel 或 Esc 會關閉它並清除輸入的文字，一次改變了該列的 Save 也會關閉它。
已設定的列，其生效的值與來源位於名稱旁時，Change… 就在它們結束的那一行，與「Advanced: source ›」
同一行，不另占一行（自 2026-11-25 起）。路徑框附帶：

- **Check**：以工作讀取時相同的規則檢查這個值（絕對路徑、已存在的目錄、兩個病人層級的位置須在
  repository 之外），顯示「● Usable」與解析後的路徑，再於自己的一行說明伺服器自己的清單在其中找到
  什麼（「Holds 1 workspace.」）；資料夾還是空的時，先說明這一點，再說明其內容會出現在哪裡（「Holds no
  workspace yet. Each workspace built in it appears in Datasets.」，registry 則是「Holds no cohort version
  yet. Each one imported into it appears in Datasets › Evaluation data.」；*2026-11-29，在
  `claude/datasets-pipeline` 上：registry 與匯入資料夾的下一步指名匯入移去的 Datasets › Evaluation data
  （以前是「… appears in Research › Test.」），Source files folder 則是「Each file got or added appears in
  Datasets › Sources.」*）；*2026-12-20（BACKLOG 122，N3 修正第 2 輪）：* 在 source files folder 中，系統拒絕
  列出或檢查某個角色的資料夾時，會指名它，絕不當成空的："Holds at least 2 source files: <資料夾>/hpo cannot be
  listed (permission to list it is denied). Ask the administrator to check the file's permissions, then try
  again."，一個檔案都沒列出時則是 "Its contents cannot be listed: …"，每類原因的下一步只說一次。之前顯示
  「Holds no source file yet. Each file got or added appears in Datasets › Sources.」（沒有空閒的檔案描述符時也
  一樣），或只計算其他角色的檔案；
- **Save**：儲存並立即套用（見下文）；被拒絕的值不會儲存任何東西，並說明原因；
- **Create suggested folder**，用於尚未設定的必要資料夾：服務帳號 home 下的
  `~/SHEPHERD-data/workspaces`、`~/SHEPHERD-data/registry` 或 `~/SHEPHERD-data/import`（自 2026-11-29 起在
  `claude/datasets-pipeline` 上還有 `~/SHEPHERD-data/sources`），只在按下
  時建立（registry 與匯入資料夾為 `0700`），然後儲存。不猜測任何東西：不會把舊資料夾或 slot
  當成資料提供。需要某個尚未設定之資料夾的頁面，指名的是同一個資料夾（「its Create suggested folder
  makes SHEPHERD-data/workspaces in the service account's home folder」），出自
  `src/config/deployment_settings.py` 的同一處陳述。

這些是伺服器機器上的資料夾（從桌面啟動時就是這台電腦）。這裡不會擋住其他頁面：沒有 workspaces
資料夾時，只有需要它的清單與工作關閉；沒有 registry 時，只有 cohort 版本、cohort 量測與登錄關閉；
沒有模型時，只有診斷關閉。每個動作都是操作者控制項（§4.13），Check 也是。

**儲存的值放在哪裡**：設定了 `SHEPHERD_SETTINGS_FILE` 時就是它（絕對路徑：A/B slot、測試、部署
探針；launcher 的 `--settings-file PATH` 會設定它），否則是帳號的使用者設定檔：

| 平台 | 檔案 |
|---|---|
| Linux | `${XDG_CONFIG_HOME:-~/.config}/shepherd-advanced/deployment.json` |
| macOS | `~/Library/Application Support/shepherd-advanced/deployment.json` |
| Windows | `%LOCALAPPDATA%\shepherd-advanced\deployment.json` |

它整檔寫入（暫存檔、flush、改名覆蓋；`0600`，其資料夾 `0700`），並持有旁邊的一把鎖，所以兩個
頁面同時儲存不會交錯。它有 `applied` 部分，服務、同一帳號手動執行的指令與服務啟動的工作都讀它；
以及 `saved` 部分，最新的選擇；兩者只在有變更等待時不同。

**Apply** 是唯一改變使用中位置的步驟。Save 會立即嘗試它，服務每次啟動也會。只有在沒有任何東西
可能使用舊位置時才會進行：job runner 中沒有工作，且沒有人持有舊 workspaces 資料夾所指名的 GPU 鎖
（手動執行的指令、這個服務的 CUDA 推論）。否則變更保持等待：面板說明原因（「▲ Saved, not in effect
yet …」）並提供 **Apply**，下次啟動時也會套用。所以工作看到的位置不會在它執行中改變，GPU 鎖也不會
分裂。*（2026-11-29，Datasets 這一輪，在 `claude/datasets-pipeline` 上：Apply 逐一位置進行，每個位置在沒有任何
東西可能使用它的舊值時才套用，其他的保持等待並各自說明原因（`settings_store.APPLY_GATES`）：workspaces 資料夾
等待任一槽位的工作與 GPU 鎖；registry、匯入資料夾與 training evidence 資料夾等待 GPU 工作與 GPU 鎖；Source files
folder 等待資料工作。Source files folder 與 registry 在有檔案正從瀏覽器送入其中任一個時也會等待（「a file is
being sent from a browser into …」）：這個閘門不指名資料夾，所以送入其中一個會讓兩者都等待，而一次送出在幾分鐘內
結束。在 Datasets › Sources 儲存的來源 URL 不等待任何東西：工作在啟動時取用當時生效的位址。）*
*（2026-12-02：瀏覽器上傳退役後，results registry 在有匯入正把版本寫入其中時等待（「a version is being imported
into the results registry」，即 Datasets › Evaluation data 的 Import 所持有的閘門），其他位置都不等待匯入：Source
files folder 只等待資料工作。）*
*（2026-12-01，套件這一輪：Transfer folder 等待資料工作，因為匯出套件會寫入其中、匯入會從中讀取。）*
*（2026-12-02，套件這一輪：Results registry 也等待資料工作，因為加入測試結果的套件匯入會寫入其中；匯入結束前，它顯示
「▲ Saved, not in effect yet」以及該工作的原因。）*

**啟動時的設定優先**：由環境變數設定的列顯示「Set when the service started」；它的路徑框與 Save 只
改變儲存的值，顯示為「Saved, applies when the start-up setting is removed」。只要那個設定還在，這個值
就不會被套用（Save、Apply 或帶著該設定的啟動都不會），所以同一帳號手動執行的指令仍讀先前已套用的值，
這樣儲存的 workspaces 資料夾也絕不會讓它拿到與服務不同的 GPU 鎖。面板不會為它提供 Apply；下次不帶
該設定啟動時才會套用。沒有任何東西會把環境變數的值寫進檔案。

**讀不出的儲存檔**（不是 JSON、結構錯誤、其他格式）絕不會被當成空的：所有會來自它的位置都關閉並指出
這個檔案，面板顯示一個 ✕ 提示與 **Replace the unreadable file (a copy is kept)**，它會把檔案改名為旁邊的
`deployment.json.unreadable-<UTC 時間>`；在那之前 Save 關閉。無法開啟的檔案（權限、磁碟）要在原處
修正，絕不改名。*2026-12-19（BACKLOG 120）：* 系統拒絕的讀取依原因說明，絕不顯示系統的原文："The saved
settings file … cannot be read (the server has too many open files)"、"(permission to read it is denied)" 或
"(the system could not read it)"。✕ 提示顯示 "Settings file cannot be read: the folders saved in it are unknown
and not used. Save is off until the server can read it. Folders set when the service started still apply."，
接著是管理員該做的下一步（檢查開啟檔案數上限、檔案的權限或服務日誌，然後再試一次），不提供 Replace；所有
會來自這個檔案的位置都說同樣的下一步，絕不說 "Fix it in Settings › Data locations"，Save、Apply 與 Replace
也以它拒絕。下一次讀取會重新嘗試：原因消除後就能讀到檔案，不必修改它，也不必重新啟動服務（在此之前，這樣
的一次讀取結果會被快取，直到檔案變更或服務重新啟動為止）。檔案的路徑和以前一樣只顯示給 operator。
*2026-12-19（BACKLOG 120，修正第 1 輪）：* 這個檔案裡儲存的資料夾視為未知，絕不當成沒有儲存：必須與它
分開的命令資料夾、寫入（工作區、執行、GPU 鎖、來源檔、套件）與 Create suggested folder 都會被拒絕，例如
"The workspace … cannot be checked against the source files folder, so it is not written: The saved settings
file … cannot be read (…): the source files folder is not known. …"，Check 也以同樣的文字顯示 "Cannot be
checked"（之前顯示 "Usable"）。因為這樣的讀取而被拒絕的 CUDA 推論會說明原因與下一步："CUDA inference is
refused: the GPU lock cannot be checked, because the saved settings file cannot be read (the server has too
many open files). Ask the administrator to check the open-file limit, then try again."；GPU chip 的 ⓘ 對每位
檢視者都以 "The GPU lock cannot be checked: managed jobs are refused until the server can check it." 開頭。
同一個頁面（Data locations、Datasets › Sources）只讀取這個檔案一次，因此不會一邊說檔案無法讀取、一邊顯示
從它讀到的資料夾。*2026-12-19（BACKLOG 120，修正第 2 輪）：* 權限不足而無法讀取這個檔案時，也是以這句開頭
（之前是 "The GPU lock cannot be used: …"）。這個頁面的 GPU 鎖檢視（`GET /api/v1/settings/deployment`、
`scripts/deployment_settings.py show`）與每次 GPU 啟動及 chip 一樣檢查鎖的位置：工作區資料夾與來源檔或傳輸
資料夾重疊、或無法與儲存在讀不出的檔案裡的這類資料夾比對時，鎖顯示為「未設定」（not configured），operator
看到鎖的問題，其他人看到 chip 的開頭句；之前顯示已設定且沒有問題。Apply 會取舊工作區資料夾底下的 GPU 鎖；
若在 Apply 自己的讀取之後，再次讀取檔案被拒絕，以致無法檢查那個鎖的位置，Apply 不套用任何東西，並說
"Nothing was applied: The GPU lock … cannot be checked against the workspaces folder, so it is not written:
The saved settings file … cannot be read (…): the workspaces folder is not known. Ask the administrator to …,
then try again."（之前它沒有取那個鎖就套用了）。
*2026-12-20（BACKLOG 122，N3）：* Save、Apply 與 Replace 在讀取檔案之前會先開啟它的鎖；系統拒絕開啟這個
鎖時，會在這個步驟說明："Nothing was saved: the settings file's lock …/deployment.json.lock cannot be opened
(the server has too many open files). Ask the administrator to check the open-file limit, then try again."
（"Saved, not applied yet: …"、"Nothing was replaced: …"）；系統拒絕寫入或改名時則說 "… cannot be written
(…)" 或 "… cannot be renamed (…)"，加上該原因的下一步。之前顯示 "… cannot be written ([Errno 24] Too many
open files: '….lock')"，說的是根本沒有嘗試的寫入。什麼都不會變更；原因消除後，下一次 Save 或 Apply 就能進行。
和以前一樣只顯示給 operator。

**對唯讀的瀏覽器**，每個路徑都顯示「Set (path hidden)」，來源照樣顯示，每個路徑框與按鈕都上鎖。
各列上方的一則通知說明這代表什麼：「🔒 Folder paths are hidden in this read-only view.」（自 2026-11-24
起；D8 的完整原因由頁首 chip 說明），每一列則說一次短語「🔒 Operator controls only」：已設定的列在
上鎖的「🔒 Change…」旁，兩者永遠在同一行（名稱欄放得下兩者時就在「Advanced: source ›」那一行，否則在
生效的值與來源下方的一行），其他列在 Check 與 Save 旁。這個短語會打開 D8 的原因，該列每個因它變暗的控制項
都把它讀作自己的說明。一個已設定但被拒絕的值顯示為「<Folder> set when the service
started（或 saved in Settings）is refused: an operator sees why in Settings › Data locations」，
絕不顯示拒絕原因本身的文字，因為它會照原樣重複輸入的值（相對路徑或 `~` 路徑不會被路徑遮蔽處理隱藏）。

**從 shell 與經由 HTTP 看到相同的檢視**：`python scripts/deployment_settings.py show`（`--json` 輸出
欄位）以相同的解析印出該 shell 讀到的內容，讓 shell、服務與工作可以比對；
`GET /api/v1/settings/deployment` 回答服務的檢視（開放、唯讀；對 D8 不允許的請求，每個路徑都隱藏）。
明確給出設定的指令（為該指令設定上表的變數）絕不會因為 Settings 尚未設定而被拒絕；同一帳號的指令
在沒有設定任何變數時讀取儲存的值（§4.11）。

### 伺服器列出什麼

每個項目都以名稱與 digest 識別，從不以路徑識別：請求指定的是 workspace、run 與檔名，或 label，
伺服器會在自己的清單中重新找到這個名稱。

- **Workspace**（`GET /api/v1/workspaces`）：根目錄下的每個子目錄，依名稱列出。以 `.` 開頭的
  名稱會被略過。指向根目錄之外的 symlink 子目錄會列出，但不提供使用。每個 workspace 顯示：
  - 它的**資料集指紋**：其 `split_manifest.json` 完整的 SHA-256。manifest 綁定了圖檔案、兩個
    樣本檔與資料集紀錄，因此兩次不同的資料集建置一定不同。顯示時可以縮短為前 12 個十六進位
    數字；比較時一律使用完整的 64 個；
  - 它的資料集紀錄的綁定狀態與來源，兩者分開呈現（§4.4）；
  - 它的**建置時間**，來自 `workspace_build.json`（見下文），或附原因的「未記錄」；
  - 它的各來源宣告的版本，取自資料集紀錄（合成 workspace 沒有）；
  - 它的 train 與 val 樣本數；
  - 它是否**可訓練**，以及不可訓練的原因：沒有可讀取的 `split_manifest.json`、資料集紀錄未
    通過驗證，或 manifest 綁定的某個檔案不存在或無法檢查。清單不計算任何圖檔案的雜湊。訓練
    執行時會以實際讀取的位元組檢查每個檔案，仍可能拒絕。
- **某個 workspace 的 checkpoint**：某個已列出 workspace 的 run checkpoint，最新的 run 在前，
  來自它的 `runs/` 之下的每一個目錄，不論目錄名稱為何（自 K8-7b，2026-11-08 起；以前只讀取版面中
  各架構的目錄，所以放在其他名稱之下的模型在哪裡都不會列出），或只來自其中一個目錄。檔案是什麼
  取決於它自己的紀錄，絕不取決於它所在的目錄。每個檔案只讀取一次，且只載入權重，並顯示：
  - 所讀位元組的 SHA-256；
  - Trainer 的驗證數字：Trainer 記錄的、該階段的選擇指標（base 為 LP accuracy，任務模型為
    pooled MRR），不論檔案的紀錄如何，都從檔案的 logs 讀取，絕不是測試結果；檔案未被讀取、或其
    logs 兩者皆無時為無（沒有 model spec 的檔案記錄的是 `val_mrr`，它不會被讀取）；
  - 自 ops-wiring round 的 B0b（2026-11-12）起，`selection`：檔案記錄的、該 run 用來排序存檔的方式
    （`callbacks.model_checkpoint` 的 `{"monitor", "mode"}`：base 為 `val_lp_accuracy`，任務模型為
    `val_pooled_mrr`，兩者都是 `max`），檔案沒有記錄、或記錄的不是這種形式時（只保存權重的檔案或
    舊檔案）為 null；以及 `in_best_k`：它自己 run 的某筆紀錄是否把這個檔案列為訓練器 best-k 存檔
    之一，依其檔名與寫入時的 SHA-256 判斷（絕不取自檔名），該 run 沒有任何檔案記錄 best-k 清單時為
    null。形式不對的選擇紀錄不會遮住檔案的其他資訊。頁面依這兩者與驗證數值指出一個 run 的最佳存檔；
  - 其模型紀錄的摘要：`record` 為 `model`，或為附原因的 `refused`（沒有 model spec 的檔案：
    "written before the model spec: not readable by this build; start a new run"），檔案的紀錄
    未被讀取時（其 `problem` 說明原因）則為 null；自 K8-7b 起不再有 `history` 紀錄值、History 群組或
    `history` 篩選（`?task=` 與 `?learning_stage=` 仍保留紀錄寫明它們的檔案）；
  - checkpoint 記錄的資料集指紋，以及它是否就是這個 workspace 目前的指紋；
  - 無法讀取的檔案會附上原因（包括目標已不存在的連結）。沒有任何檔案被略去；
  - 解析後落在 workspace 之外的檔案（以 symlink 指向 workspace 之外的 run 或 checkpoint）只
    附上這個原因：它絕不會被開啟，因此不顯示 digest、大小或紀錄。

  `runs/` 之下無法列出的目錄會成為一個附原因的項目，其他 run 仍照常列出；只有 `runs/` 本身失敗時
  整份清單才失敗。名稱不是有效文字的目錄也是這樣的項目，其名稱以反斜線跳脫寫出（`runs/bad\xff`；
  自 K8-7b 之後的修正起）。名稱不是有效文字的 run 目錄或 checkpoint 檔案也是如此（自 research
  comparison Stage 7 起，BACKLOG 66）：一個附原因的項目（「… is not listed (its name is not valid
  text, …), so it is not read」），絕不會被開啟、選取或以名稱找到；其他檔案照常列出，這份清單與
  下面那份都會回應。每個項目都帶有 `key`，即與顯示名稱分開的識別，由它自己在 `runs/` 之下的
  名稱構成：名稱都是文字的檔案為 `architecture/run/file`，run 目錄為兩個名稱，`runs/` 正下方的
  目錄為一個名稱；名稱不是文字時則是任何文字名稱都不會產生的形式（其位元組的十六進位），因此以
  反斜線跳脫顯示的名稱絕不會取代名稱真的寫成那樣的檔案，也沒有兩個項目共用同一個 key。
  `run_key` 以同樣的方式識別它所屬的 run（`architecture/run`），清單依它把項目分組，因此兩個
  顯示相同的 run 是兩組。若要使用這樣的檔案，請將它改名。每個項目都以清單中的名稱指稱 workspace：對
  `current -> builds/2026-10-20` 而言，它寫的是 `current`。列出時會開啟每個 checkpoint，SPEC_4
  將此歸類為 checkpoint 檢視（C3），而 D8 只在操作者控制項所在之處提供它：它以
  `GET /api/v1/workspaces/{name}/checkpoints` 提供（`?architecture=<目錄>` 只列 `runs/` 之下某一個
  目錄的 run，以完全相同的名稱比對；沒有任何目錄叫這個名稱時，清單為空），位於 D8 的檢查之後
  （§4.13），被拒絕的請求不會開啟任何檔案。
- **既有的 checkpoint 清單**（`GET /api/v1/training/checkpoints`；自 M5-2 起，Training
  頁面的 parent 清單是上面那份依 workspace 的清單）以同樣的方式、在 workspace 之內讀取每個檔案：
  自 K8-7b 起，經由連結到 workspace 之外才到達的檔案會附上 "resolves outside the workspace, so it
  is not read" 列出，與伺服器清單自 K8-1r 起的做法相同（以前它會被讀取並計算雜湊）。每個項目新增
  `sha256`、`validation`、`dataset_fingerprint` 與 `metadata_problem`，全部來自同一次讀取。以前它載入每個檔案卻不保留
  digest，而且載入錯誤時一聲不響地略過。讀取時已經不存在的檔案（目標已被移除的連結）沒有
  大小或時間可顯示，會從這份清單中略去；它不再讓整份清單失敗。`runs/` 之下無法列出的目錄會保留，
  附上原因；無論其名稱為何，其大小與時間都是該目錄本身的。自 M5-1 起，D8 像檢查控制項一樣檢查它
  （§4.13）。
- **Cohort 版本**（`GET /api/v1/cohorts`）：registry 中的每個版本，以 label 及其 `cohort.json`
  的 SHA-256 識別，附上它的角色。它也顯示版本的計數（KG 邊集合與 generated split 附上其 manifest
  記錄的單位 `count_units`，自 research comparison Stage 7 起）、所綁定的圖與資料集紀錄，以及匯入時間。清單絕不顯示病例識別碼或排除清單：D7 把它們留在這台機器上的
  registry 中。中斷的匯入會附原因列出。每個版本的報告庫以 run id 列出，每個 run 都會說明它的
  報告是否保留、是否已登錄（`kept`、`registered`，各附原因，以及報告的 digest 與紀錄的序號），
  來自登錄流程本身對報告庫的讀取，以及對報告所記錄、它量測的 checkpoint 旁邊那份 ledger 的讀取。
  那份 ledger 載有這份報告時，`registered` 為 `registered`；只有在它以其他位元組寫明這次執行時
  才是 `not_registered`（`replaced_after_registration` 為 true：報告在登錄之後被替換，原因會指出
  該紀錄與兩個 digest）；其他情況為 `cannot_be_checked`：登錄在同一份權重的其他副本旁邊的紀錄（`record_evaluation --checkpoint` 接受
  任何位元組相同的檔案）不會被查找，原因會指出查過的是哪一份 ledger。以相對路徑記錄 checkpoint 的
  報告，或無法讀取的報告，沒有可查的 ledger：這時 `registered` 同樣為 `cannot_be_checked`，並說明
  原因。執行之後被移走的 checkpoint，會在執行讀取它的位置查找。`registered` 表示有一筆紀錄寫明
  **這次執行**與這些位元組（自 K8-6r.2 起）：另一次執行位元組相同的報告不算這次執行的登錄。只有
  在每次執行各有自己的紀錄之前寫入的紀錄持有其位元組的執行，是未登錄，原因會說明（「its bytes equal
  a report merged into record N …」）。有 `report.json` 的每個 run 也帶有它的報告所屬條件在報告庫中
  的比較情形（`contest`），與 Research › Test 對那個 run 顯示的描述相同，但不含原因本身的文字，因為
  它可能指出伺服器路徑。自 K8-6r.2 起這些值只做描述，字串對 API 用戶端保留不變：`uncontested`；
  `contested`（同樣條件下的執行結果不同，附上不同的欄位與每一個帶有不同報告的執行，位元組相同的
  執行各自列名）；`cannot_be_checked`（比較不完整，絕不能當成一致解讀）。沒有 `report.json` 的
  run 目錄（中斷、取消或被拒絕的執行），以及狀態沒有被讀取的 run（它的 `problem` 說明原因），
  `contest` 為 `null`。報告無法讀取、或無法得知其條件的 run 是 `cannot_be_checked`，只附它自己的
  原因，不會標記其他 run。可以讀取但無法比較的報告會讓其群組的比較不完整，除非該群組的執行已經不同
  （這時是 `contested`）。無法掃描的報告庫中的每個 run 也是 `cannot_be_checked`，報告在報告庫的
  掃描與其狀態的讀取之間被替換的 run 也是：一個 run 的狀態與它的 `contest` 永遠描述同一份位元組。
  每個請求會把每個列出版本的報告庫掃描一次。

### 建置時間：`workspace_build.json`

自 M5-1 起，每次經由 workspace writer 的建置（`scripts/build_knowledge_graph.py
--generate-samples`、`scripts/setup_demo.py`、probe）都會在 `split_manifest.json` 旁、於其後
寫入 `workspace_build.json`：

```json
{
  "built_at": "2026-10-20T08:15:00Z",
  "code_revision": {"state": "recorded", "revision": "84371dd...", "dirty": false, "modified_tracked": 0, "untracked": 0},
  "schema_version": 1,
  "split_manifest_sha256": "...",
  "what_this_is": "when this workspace was built and from which code revision; descriptive, not bound by split_manifest.json"
}
```

- `built_at` 為 UTC。`code_revision` 與訓練存為 checkpoint producer 的紀錄相同：commit，以及
  checkout 是否有未提交的變更，不含任何路徑。
- **描述性的，不受 manifest 綁定。** manifest 不會提到它，因此兩次位元組完全相同的建置保有
  同一個資料集指紋，不論建置時間為何。
- **它指明自己描述的是哪一份 manifest。** 放在另一份 manifest 旁的紀錄會顯示「未記錄」，絕不
  顯示另一次建置的時間。這發生在寫完 manifest 後中斷的重建之後，或是由早於 M5-1、不寫這個檔案
  的版本所做的重建之後。
- **M5-1 之前建置的 workspace 沒有這個檔案。** 它的建置時間顯示為「未記錄」，並附上各來源
  宣告的版本；絕不使用檔案修改時間。不需要為此重建。原因寫的是「由 M5-1 之前的版本建置，或
  其建置在寫入這個檔案之前就停止」：在 manifest 與這個檔案之間停止的首次建置看起來也一樣。
- **只建圖的建置**（沒有 `--generate-samples`）既不寫 manifest，也不寫這個檔案。它的建置時間
  顯示為「未記錄」，原因是沒有可描述的 `split_manifest.json`。
- **每個來源檔如何被指名**（KG K01 第一部分，2026-12-20；BACKLOG 123；在 `wt/k` 上，未合併進 `main`）。
  由四個來源檔建置時，現在會在上述欄位旁加上一個頂層的 `sources` 區段，上述欄位的意義不變：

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

  `named_by` 是 `store`（`--source`）、`path`、`external_dir` 或 `found`（建置自己從 roots 或快取選出、或下載的
  本體）；`receipts` 是已存檔案之收據的事實（null：沒有查閱收據，即由路徑指名的檔案）。`hpo_trio` 是建置所
  解析的本體、`phenotype.hpoa`（它的 `#hpo-version:`）與基因檔各自的 HPO 版本，以及它們是否一致（`same`、
  `differs` 或 `not_known`）；不一致的三者只記錄，絕不拒絕。其中沒有路徑、locator 或 job id：workspaces 清單
  回答任何人。這個版本讀不懂的區段（另一個規則、格式錯誤的項目）會如實說明，紀錄仍顯示「recorded」。示範資料、
  probe 的合成建置與只建圖的建置都不寫這個區段。較舊的版本會忽略它，套件匯出會逐位元組帶著這個檔案，因此匯入
  的伺服器保有在建置處所記錄的事實。
- *2026-12-21（KG K01 第二部分，BACKLOG 123；在 `wt/k` 上）：* **Datasets › Workspaces 的細節會讀取這個區段**，
  用於保存處已不再保存的 Disease annotations 或 Gene annotations 檔案。此時它的 Version 欄位顯示其最新一份所記錄
  收據宣告的版本，「2026-09-02, recorded at build」（不宣告版本的檔案為「○ Not declared, recorded at build」）；
  由套件帶來的 workspace 則為「…, recorded where it was built」（收據的名稱屬於來源伺服器，絕不在這個保存處中查找）。
  建置以路徑指名、或由建置自己找到的角色，顯示「○ Built from files named by path: no receipt」。K01 之前建置的
  workspace，或這個版本不讀的區段，維持「○ Unknown」。見 §4.14「Datasets：Workspaces、Sources 與 Evaluation data」。
- *2026-12-21（KG K01 第二部分修正第 1 輪，BACKLOG 123；在 `wt/k` 上）：* `hpo_trio` 對位元組沒有宣告版本的部分
  （gene 檔案一定如此），採用版本 Get 所指定、其收據記錄的版本（依據 `requested`），因此記錄的判定與建置表單相同
  （原本在此記為「未知」，表單說 gene annotations 是以另一個版本製作時，判定仍為 `same`）。**Workspaces 的細節對這個
  區段描述的每個檔案都讀取它，不論是否保存，**並顯示它在建置時所屬的版本（§4.14）。

---

## 4.13 操作者控制項、綁定位址與 CORS（自 M5-1 起，2026-10-20）

M5 在 SPEC_4 的部署模式 **M1** 下執行：由 owner 或指定的技術人員在本機上操作服務，或從其他地方
經由 SSH forwarding 操作（`docs/working/PLAN_TEST_RESULTS.md` §4.9 問題 3）。三件事一起改變，部署可能需要對每一件採取行動：

- 除非 D8 允許該請求，否則操作者控制項會被拒絕；
- 服務預設綁定 `127.0.0.1`，不再是 `0.0.0.0`；
- 其他網站的頁面無法讀取服務的回應（CORS）。

### 操作者要設定什麼

在這台電腦上啟動時什麼都不必設定（自 2026-11-16 起）：桌面項目與 `launch_shepherd.sh`（Windows 為
`launch_shepherd.cmd`）以 `--local-entry` 啟動 launcher，在 loopback 綁定下，它把部署模式 `M1`
作為**本機啟動的預設**交給服務。在啟動服務的地方明確設定的 `SHEPHERD_DEPLOYMENT_MODE`（§4.12；
systemd unit 中是被註解掉的那行 `Environment=`）仍然決定一切：恰好是 `M1` 時啟用，任何其他值（例如
`read-only`）都是唯讀，本機啟動絕不會把它升級。以其他方式啟動（systemd unit、手動執行 `uvicorn` 或
`python -m src.api.main`）且未設定模式的服務是唯讀的。唯讀部署中每個操作者控制項都被拒絕。診斷、查詢、
狀態頁面與唯讀清單照常運作。本機預設不改變下文 D8 的任何檢查：每個請求仍會被檢查，沒有任何路由能略過。

### 哪些控制項會被檢查

| 位置 | 控制項 |
|---|---|
| API | `POST /api/v1/pipeline/reload`、`POST /api/v1/pipeline/stop`、`POST /api/v1/training/start`、`POST /api/v1/training/finetune`、`POST /api/v1/training/branch`、`POST /api/v1/training/stop`、`GET /api/v1/training/checkpoints`、`GET /api/v1/workspaces/{name}/checkpoints`、`GET /api/v1/workspaces/{name}/family`。*（2026-12-02：自 2026-11-29 起在 `claude/datasets-pipeline` 上於此檢查的 `POST /api/v1/uploads/{kind}`，已隨瀏覽器上傳退役，回應 404；§4.14「Datasets：Workspaces、Sources 與 Evaluation data」。）* |
| 儀表板 | Diagnosis：Change model…（其 checkpoint 清單與它的 Load；自 M5-2 起）與 Stop inference（它的詢問與確認；自 ops-wiring 這一輪起）。⚙ Settings：Restart Backend、Apply Settings 與 Stop service（它的詢問與確認；自 2026-11-16 起）；Data locations 的 Check、Save、Create suggested folder、Apply 與 Replace the unreadable file（自 2026-11-16 起；§4.12）。Research › Training：Start、Stop（它的確認會讀取該 run 最後的 checkpoint）、Continue…（它列出 parent）、parent 清單的 Refresh、Check checkpoint，以及 Continue Training 或 Start branch。*自 2026-11-29 起在 `claude/datasets-pipeline` 上，*Datasets：Sources 的勾選、Get、Retry、Cancel download、Check、Add、Change source… 與 Save；Workspaces 的 New workspace…、欄位的檢查、Build workspace 與 Cancel build；Evaluation data 的 Import version…、它的欄位與其 checkpoint 清單、Preview、Import 與 Close（§4.14）。*（2026-12-02：Sources 中從這台電腦送出的檔案，以及 Evaluation data 中送出的案例檔，已隨瀏覽器上傳退役：儀表板沒有任何控制項會送出檔案。）* |

三份 checkpoint 清單（含家族檢視）與 Check checkpoint 會開啟 checkpoint 檔案，SPEC_4 將此歸類為 checkpoint 檢視
（C3），因此它們與控制項一樣受檢查。為了顯示而開啟 checkpoint 的讀取也一樣：Diagnosis 卡片的
「trained on」一行（所服務的 checkpoint）與 Training 頁面的 run 標題（該 run 的 checkpoint）；
唯讀的瀏覽器在卡片上會看到 "not shown · reading the checkpoint is an operator control"，在 run 標題則看到
"dataset not shown · operator control"。Research › Test（§4.14）對它的匯入（intake 清單、Preview 與
Commit；*自 2026-11-29 起在 `claude/datasets-pipeline` 上，匯入屬於 Datasets › Evaluation data，以同樣方式檢查，
Test 的 Import a version… 只打開那個檢視*）、Start test、Cancel、Register this report、Add note 與模型清單使用同一個檢查，Research ›
Models 的 checkpoint 清單、Load 與 Results 分段（讀取、顯示、比較與匯出結果，自 research comparison
Stage 8b 起；§4.14）也一樣。其餘一切保持開放：診斷、HPO 與疾病查詢、pipeline 狀態與儲存的 UI 路徑、訓練狀態與指標、
workspace 與 cohort 清單、已記錄的結果、系統頁面，以及 `GET /api/v1/settings/deployment`（§4.12），
它對 D8 不允許的請求隱藏每個路徑。

### 什麼時候允許一個請求

每個控制項都檢查它正在處理的請求，在處理的當下檢查，只有在下列條件全部成立時才允許：

1. 部署模式是 `M1`：啟動時把 `SHEPHERD_DEPLOYMENT_MODE` 設成恰好 `M1`，或在完全沒有設定時，
   由本機啟動的預設給出（見上文）；
2. 請求抵達這台機器的 loopback 位址：由伺服器自己的 socket 決定，絕不採用用戶端自稱的位址；
3. 請求不帶 proxy 會加上的標頭（`Forwarded`、`X-Forwarded-For`、`X-Forwarded-Host`、
   `X-Forwarded-Proto`、`X-Real-IP`、`X-Original-Forwarded-For`、`CF-Connecting-IP`、
   `True-Client-IP`）：M1 沒有 reverse proxy；
4. 請求的目標是 `localhost`、`127.0.0.1` 或 `[::1]`，任何埠號皆可（它的 `Host` 標頭），以防範
   DNS rebinding；
5. 若帶有 `Origin`，它就是儀表板自己的位址（`http://` 或 `https://`，相同的主機與埠號）。
   瀏覽器在每個 `POST`，以及每個由腳本發出的跨來源請求中，都會送出頁面的來源；
6. 若帶有 `Sec-Fetch-Site`，它的值是 `same-origin`（儀表板自己的頁面）或 `none`（你在任何網頁
   之外發起的請求：網址列、書籤、從其他程式打開的連結）。其他網站的頁面以圖片、腳本或連結發出的 `GET`，瀏覽器**不會**附上 `Origin`，而目前的
   瀏覽器（Chrome 與 Edge 76、Firefox 90、Safari 16.4 及更新版本）會在這個標頭說明請求從哪裡來：
   `cross-site`，或對同一主機的其他埠號是 `same-site`。因此其他網站的頁面無法從目前的瀏覽器觸發
   控制項，兩份 checkpoint 清單也包括在內。

無法讀取抵達資訊的請求一律拒絕。檢查在後端：反灰的按鈕只是顯示，直接呼叫 API，或透過 Gradio 的
HTTP API（`/ui/gradio_api/...`，像 `gradio_client` 那樣）直接呼叫儀表板事件，都會遇到同一個檢查。
儀表板的控制項在行程內呼叫服務，從不透過 HTTP 呼叫 API。儀表板的 Load（Change model… 與
Research › Models）在行程內執行 API 的 reload 函式，與 API 的 reload 一樣在工作執行緒中執行，
因此建置期間伺服器仍會回應，而在此期間已被接受、使用目前模型的診斷會在該模型上完成。180 秒後
仍在執行的重新載入不再被顯示為失敗：頁面顯示 "The page
stopped waiting after 180 s; the server may still finish the reload." 並提供 Read again；若回應
之後才抵達，則顯示 "The reload finished after the page stopped waiting."。

**拒絕時**，API 回應 `403`，其 `error` 先以白話說明哪個條件未通過、該怎麼做，接著是 "Nothing
was done."，最後以一行 "Ref:" 列出代碼與確切的檢查；絕不重複任何標頭的值。儀表板在控制項顯示
結果的地方顯示同一段文字（run 清單無法容納句子，因此會被清空，這段文字以通知的形式出現）。例如：

```
Refused: This request did not arrive on this machine. Open the dashboard on the machine itself, or through an SSH forward to localhost. Nothing was done. Ref: ssh -L 8264:localhost:8264 <server>, then http://localhost:8264/ui
```

**這個瀏覽器是否啟用了？** `GET /api/v1/system/operator-access` 針對發出詢問的請求回答：
`enabled`、決定結果的 `condition`，以及它的 `reason`。它是唯讀且開放的；顯示它並不是控制本身。

**被 D8 拒絕的重新載入不改變任何東西。** 以前，任何人的重新載入請求，不論是否被拒絕，都會讓之後的
每次診斷從 demo 回答（自 K7 起已移除）變成「已設定但未提供服務」（503）。

**不宣稱的事。** loopback 不是授權：任何能到達這台機器 loopback 的人，包括經由他自己的 SSH
forward，都會通過。因此 M1 指的是一個經過驗證、由 owner 或指定技術人員操作的單一 workspace 部署。
同一台主機上、不加任何轉送標頭的 reverse proxy 由本指南排除，而不是被偵測：不要在 M1 服務前面
放置這樣的 proxy。在這類 `GET` 上既不送 `Origin` 也不送 `Sec-Fetch-Site` 的舊瀏覽器，條件 6
攔不住：請用目前的瀏覽器操作儀表板。

### 從其他機器操作：SSH forwarding

把本機的一個埠轉送到服務的 **localhost**，而不是它的網路位址：

```bash
ssh -N -L 8264:localhost:8264 you@gb10
# 然後在你自己的機器上打開 http://localhost:8264/ui
```

轉送的連線會以 `localhost:8264` 為目標抵達伺服器的 loopback，因此控制項可以使用。
`ssh -L 8264:<伺服器的區域網路位址>:8264` 會抵達區域網路位址而被拒絕，而且在新的綁定設定下那裡
根本沒有服務在監聽。使用其他本機埠也可以（`-L 9000:localhost:8264`，然後打開
`http://localhost:9000/ui`）。

### 綁定位址：預設 `127.0.0.1`

launcher（`launch_shepherd.sh`、`shep_launch.py`）、systemd unit 與 `python -m src.api.main`
在沒有另外指定時都綁定 `127.0.0.1`，launcher 會印出它綁定的位址：

```
[SHEPHERD] Listening on          : 127.0.0.1:8264 (loopback: this machine only)
```

**綁定任何其他位址都會被拒絕，什麼都不會啟動**（launcher 在安裝任何東西之前就以 2 結束），除非
設定了 `SHEPHERD_ACCEPT_UNAUTHENTICATED_NETWORK_BIND=1`，因為服務沒有任何認證。這個旗標是**風險承擔，
而不是控制**：它不認證任何人，也從不解除 D8，因此在網路綁定下，操作者控制項對每個不是從 loopback
抵達的請求仍然拒絕，而診斷與唯讀頁面對任何能到達該位址的人開放。launcher 會印出一行說明這點的
`WARNING:`。launcher 一律以 `--no-proxy-headers` 啟動 uvicorn，並放在其命令列的最後，因此 uvicorn
回報的用戶端位址就是連線本身的位址。

launcher 以 uvicorn 自己的方式判讀 uvicorn 會在哪裡監聽：交給它的 socket（`--fd`，systemd 的
socket unit 會這樣傳入）優先於 unix socket（`--uds`），再優先於最後一個 `--host`；每一項都取自
命令列，沒有時取自 `UVICORN_FD` / `UVICORN_UDS`。繼承來的 socket 的位址不會被讀取，因此算作網路
綁定，需要這個旗標。unix socket 只有本機到得了，不需要旗標；經由它的操作者控制項一律被拒絕（D8
在那裡看不到 loopback 位址）。這兩種情況下，launcher 都印出 socket 而不是 URL，也不開啟瀏覽器。

launcher 與 `python -m src.api.main` 會把它們綁定的主機以 `SHEPHERD_BIND_HOST` 傳給應用程式，
應用程式啟動時在提供服務之前對它套用同一個規則（被拒絕時啟動中止，uvicorn 結束）。它們每次都會
設定它；這不是由你設定的。

不涵蓋：手動啟動的 uvicorn（`uvicorn src.api.main:app --host 0.0.0.0`），應用程式看不到它的綁定，
它也不會把任何主機傳給啟動程序。請使用 launcher。

**依賴 `0.0.0.0` 的部署如何遷移。** 在 M5-1 之前，launcher 與 unit 綁定所有介面。這次更新之後：

- 原本打開 `http://<伺服器的區域網路位址>:8264/ui` 的人會連不上。請給他們一個 SSH forward
  （見上文）：這就是 M1 的方式；
- 如果區域網路必須繼續使用診斷，請設定 `--host 0.0.0.0`（在 unit 的 `ExecStart` 中，或放在
  launcher 命令列的 `--` 之後），**並且**在同一個環境中設定
  `SHEPHERD_ACCEPT_UNAUTHENTICATED_NETWORK_BIND=1`。沒有這個旗標時 launcher 會拒絕啟動（結束狀態
  2），在 systemd 下 unit 會停止而不重啟（`RestartPreventExitStatus=2`；`journalctl --user -u
  shepherd` 會顯示原因）。這時操作者
  控制項只能在本機上或經由 SSH forward 使用；
- 透過 HTTP 重新載入 pipeline 的腳本需要服務處於 M1 模式，並且必須呼叫
  `http://127.0.0.1:<port>`；為此自行啟動服務的腳本，要在其環境中設定
  `SHEPHERD_DEPLOYMENT_MODE=M1`。

### CORS：沒有跨來源的瀏覽器存取

**預設不允許任何跨來源的瀏覽器存取；管理操作仍由後端的 D8 檢查。** 不論瀏覽器使用哪個位址，
`/api` 與儀表板的回應都不會對其他來源帶上 `Access-Control-Allow-Origin`，每個跨來源的預檢請求
（preflight）都回應 400。同源的使用（儀表板本身、`curl`、腳本、`gradio_client`）不受影響。

CORS 只決定頁面能讀取什麼。不需要預檢的跨來源請求仍會抵達伺服器：這正是操作者控制項由 D8 而不是
由 CORS 檢查的原因。基於同樣的理由，Gradio 的上傳路由在儀表板前面就被拒絕，請求本體不會被讀取
（§4.10 的 route guard）：儀表板沒有上傳控制項（匯入來源來自匯入資料夾，§4.12），否則其他網站
的頁面每個請求最多能把 1000 個檔案寫進 Gradio 的暫存目錄。*（2026-11-29，在 `claude/datasets-pipeline` 上：
儀表板的「This computer」改把檔案送到 `POST /api/v1/uploads/{kind}`，這是 D8 在讀取請求本體之前就檢查的操作者
路由，對 D8 不允許的請求回 403 並關閉其連線；Gradio 的路由仍被拒絕。2026-12-02：該接收端隨瀏覽器上傳退役；
儀表板不再把任何檔案送給伺服器，Gradio 的路由仍被拒絕。）*Gradio 每個檔案 1 MB 的上限保留作為
第二道防線；它限制的是每個檔案，而不是檔案的數量。

## 4.14 在儀表板中找到方向（自 M5-2 起，2026-10-20）

`/ui` 的儀表板改為兩層導覽，頁首有兩個狀態標籤（chip），每個欄位共用同一個說明控制項。操作者
要設定的東西都沒有改變；改變的是各項功能所在的位置。

### 導覽

| 位置 | 內容 |
|---|---|
| **Diagnosis (clinical)** | 病患表型、結果與選中候選的細節，使用中的模型顯示在一張卡片上（見下文）。它是第一個畫面 |
| **Research (pre-clinical)** › Prepare › **Datasets** | 伺服器的 workspace，以及所選 workspace 已登錄的資料版本與各自接受的量測（見下文）；這個頁面不會改變伺服器上的任何東西。*自 2026-11-29 起在 `claude/datasets-pipeline` 上：*三個檢視，Workspaces（以及建置新 workspace 的 New workspace…）、Sources（四個來源檔：Get、Add a file、Change source…）與 Evaluation data（registry 的版本，以及 Import version…）；它的動作都是操作者控制項（見下文「Datasets：Workspaces、Sources 與 Evaluation data」） |
| **Research (pre-clinical)** › Prepare › **Training** | run bar、下一次 run 的參數、Continue… 與附圖表的 run 檢視（見下文）。它是 Research 下最先顯示的頁面 |
| **Research (pre-clinical)** › Prepare › **Fine-tune** | 一個 base 的任務模型（自 K6 起）：一個已列出的 base、一到三個任務（Disease、Gene、Patients-like-me），每個任務依序各自訓練成一個 run，Epochs、Seed 與 Graph backbone（Trained，或凍結主幹對照的 Frozen）對每個子模型相同；每個所選任務都會讀取的其他設定在 More settings 下，只選一個任務時另有該任務自己的設定（見下文）；一張 job card 顯示這次啟動的 graph backbone、每個任務的狀態、Stop 與產出 |
| **Research (pre-clinical)** › Evaluate › **Test** | 從伺服器的 intake 目錄匯入 cohort 版本、執行測試、保留並登錄其報告（見下文）。*自 2026-11-29 起在 `claude/datasets-pipeline` 上，匯入屬於 Datasets › Evaluation data；Test 的 Import a version… 會打開它* |
| **Research (pre-clinical)** › Evaluate › **Models** | 伺服器為某個 workspace 列出的 checkpoint、它們已記錄的測試結果、最新在前或依 family 排列，以及 Load（見下文）；模型 family 或此 workspace 的結果，可比較與匯出（Results，自 research comparison Stage 8b 起） |
| 頁首右側的 **⚙ Settings** | Runtime Settings：目前執行中與已儲存的記憶體配置器、記憶體配置器與 torch.compile 兩個欄位，接著是 Apply Settings 與 Restart Backend（見下文）。對唯讀的瀏覽器，這兩個欄位不能更改，這些按鈕（連同 Stop service）會變暗並顯示鎖，短語「Operator controls only」只寫一次，在按鈕所在的那一行；它也指名這兩個欄位，並會打開 D8 的原因（自 2026-11-24 起）。Display：這個瀏覽器自己的選擇，決定 Training 把兩個面板上下堆疊時 Parameters 一開始的樣子，每位檢視者都能更改（自 2026-11-25 起） |

- 選中的區域（Diagnosis 或 Research）以填色加粗體顯示，Settings 被選中時也一樣；選中的研究頁面
  以底線加粗體顯示，滑鼠停在其他研究頁面上時只加淺色底，不加底線，因此同一時間只有一個頁面看起來
  是選中的。欄位名稱是欄位上方的一般文字，不是有底色的標籤。
- 研究頁面那一列的右側以 "Stage: Prepare"（Datasets、Training、Fine-tune）或 "Stage: Evaluate"
  （Test、Models）說明目前顯示的頁面屬於研究工作的哪個階段（自 2026-11-21 起；取代原本在分頁上方的
  Prepare 與 Evaluate 分組標籤）。它是一般文字，不是按鈕；它跟著目前顯示的頁面（不論頁面是怎麼打開
  的），不跟著背景執行中的工作（那由 GPU chip 說明），也不允許或拒絕任何操作。Diagnosis 與
  Settings 不顯示。
- 不會有任何分頁被收進選單。視窗較窄或放大倍率較高時，兩個 chip 與 Settings 會移到 Diagnosis 與
  Research 下方自己的一行（不論這兩個分頁佔幾行），chip 從品牌名稱的左緣開始，Settings 在該行的右端
  （自 2026-11-24 起），因此 chip 不會蓋住任何分頁；階段說明會移到研究
  頁面下方自己的一行，仍在右側；研究頁面的分頁只在它們本身放不下時才換行。
- 瀏覽器分頁的標題會說明目前位置，例如 `Training · Research — SHEPHERD-Advanced`。重新載入
  頁面會回到目前顯示的頁面，連同它的階段說明：由這個瀏覽器分頁記住顯示的是哪一頁（網址不保留
  位置）。
- 版面依寬度決定（自 2026-11-24 起）。視窗寬大於高、寬度至少 1280 CSS 像素，而且頁面的各面板能以
  各自的最小寬度並排放下時，就並排顯示（在 1280 px 寬度，每個頁面都放得下）：頁面本身不捲動，某個
  區域的內容超出空間時，在它自己的面板內捲動。其他視窗，包括寬不大於高的視窗，以及寬度不足以並排的
  橫向視窗（1100 × 1050，或 1233 × 640，也就是 1850 × 960 的視窗放大到 150 %），各區域一律上下堆疊，
  由頁面捲動。高度從不改變版面，決定版面的也不是固定的視窗尺寸。任何最小尺寸都不會把頁面撐得比視窗大
  （自 2026-12-08 起）：並排時，矮於 720 CSS 像素的視窗照它自己的高度繪製，頁面仍不捲動，各區域的空間
  較少；上下堆疊時，各區域排成一欄，最窄到 320 CSS 像素寬（1280 像素寬的視窗放大到 400 %），頁首與頁尾
  跟著重排，頁面向下捲動。在各頁面自己的版面針對窄視窗調整完成之前，內容仍需要比視窗更寬的頁面（例如 640 CSS
  像素以下的 Training 執行列）會畫得比視窗寬，頁面可左右捲動到它。佈景主題最小的文字為 14 px。
- 無論系統或瀏覽器要求深色模式，儀表板一律以它的淺色配色顯示（它的配色沒有深色版本，而
  Gradio 的深色模式會讓頁面上的文字無法閱讀）；網址會加上 `?__theme=light`。Gradio 自己的頁尾
  （它的 API 頁面、「Built with Gradio」與它自己的「Settings」）不再顯示。
- 每次顯示某個研究頁面時都會重新讀取它：選取它時，以及在它是目前顯示的頁面時回到 Research
  時。這時其他研究頁面不會被讀取。

### 頁首的兩個 chip

兩者都會針對你自己的瀏覽器重新讀取：頁面載入時、每 5 秒，以及你每次使用操作者控制項之後。
它們只是顯示：每個控制項仍在後端檢查它自己的請求（§4.13）。

**Operator controls** 顯示 D8 對這個瀏覽器的請求的回答：

| Chip | 意義 |
|---|---|
| `Operator controls: on (this machine)` | D8 允許這個瀏覽器的請求 |
| `Read-only: deployment mode not set to M1` | 服務不是從這台電腦上的桌面項目或 `launch_shepherd.sh` 啟動，且 `SHEPHERD_DEPLOYMENT_MODE` 不是 `M1`；或啟動時把它設成了其他值，本機啟動絕不覆蓋它（§4.13） |
| `Read-only: request not local` | 請求不是經由本機的 loopback 抵達：請使用轉發到 `localhost` 的 SSH forward |
| `Read-only: forwarded by a proxy` | 請求帶有 proxy 會加上的標頭 |
| `Read-only: not addressed to localhost` | 瀏覽器使用的主機名稱不是 `localhost`、`127.0.0.1` 或 `[::1]` |
| `Read-only: sent from another origin` / `sent from another site` | 請求來自另一個頁面 |
| `Read-only: request not readable` | 伺服器無法讀取請求是如何抵達的 |

它的 ⓘ 列出每一個操作者控制項、如何使用它們（§4.13 的 SSH forward），在唯讀時並附上 D8 給出
的完整原因。它從不重複任何標頭的值。

**鎖代表被拒絕。** 只有唯讀的 chip 以鎖開頭。D8 之後的控制項在 D8 允許這個瀏覽器的請求時不顯示
鎖；D8 拒絕時它會變暗、在文字前顯示鎖，並在旁邊附上簡短的「Operator controls only」（自 2026-11-24
起）。D8 的完整原因只由 chip 說一次。這個短語是一個連結樣式的按鈕：它在旁邊的泡泡中打開 chip 針對這個
請求的回答（狀態、D8 的原因與它的 Ref 行），螢幕閱讀器也把它讀作該控制項的說明。因其他原因而變暗的
控制項同樣附上該原因的短語：缺少設定時是「Needs a workspaces folder」、「Needs a results registry」或
「Needs an import folder」（已設定但無法使用時是「Workspaces folder not usable」之類），它會把說明該原因的
通知捲入畫面，並把焦點移到通知的連結；「GPU in use」與「GPU lock not usable」打開 GPU chip 的原因。頁面
自己的原因是一行頁面上的文字，從需要什麼說起（「Choose a dataset to start.」）。它們都不說「disabled」。

**GPU jobs** 顯示哪個受管理的工作佔用唯一的 GPU 名額（§4.11）：

| Chip | 意義 |
|---|---|
| `GPU jobs: none` | 沒有受管理的訓練或評估工作在執行，也沒有在 CUDA 上服務的模型。它從不說「free」：這個鎖是協作式的（不取鎖的 GPU 行程不會被它擋下），而在 CPU 上推論不取鎖 |
| `GPU job: training (job runner)`、`GPU job: test run (job runner)` | 本服務啟動的工作；停止中時加上 `· stopping` |
| `GPU: inference (this service)` | 本服務正在 CUDA 上服務模型，它持有 GPU 鎖直到操作者停止推論（§4.11）。ⓘ 說明停止的地方：Diagnosis 上的 Stop inference，或 `POST /api/v1/pipeline/stop`。Research 的 Start 控制項旁顯示短語「GPU in use」，它會打開這個 ⓘ |
| `GPU: inference (pid 41822, since 09:58 UTC)` | 另一個服務的 CUDA 推論持有這把鎖（同一個 workspaces root 上的另一台伺服器） |
| `GPU job: train_model.py (pid 41822, since 09:58 UTC)` | 某個不是本服務啟動的行程持有 GPU 鎖（正式的 CLI，或同一把鎖上另一台伺服器的 job runner）；chip 只顯示其持有者紀錄所寫的內容：指令、pid 與開始時間 |
| `GPU job: lock held, holder not described` | 鎖被持有，但沒有任何仍在執行的行程被描述為持有者 |
| `GPU jobs: not set up`（灰色 ○） | 沒有設定 workspaces 資料夾，所以沒有 GPU 鎖，在 ⚙ Settings › Data locations 中選擇一個之前，每個訓練與測試執行都會被拒絕（§4.11、§4.12）；ⓘ 寫出這一步。*2026-11-22 以前它寫作「refused, no workspaces folder」，2026-11-16 以前寫作「refused, lock not configured」並指名 `SHEPHERD_WORKSPACES_ROOT`* |
| `GPU jobs: not read yet`（灰色，無標記） | 頁面還沒讀取狀態（剛載入時；此時操作者 chip 寫著「Operator controls: not read yet」） |
| `GPU jobs: could not be read`（灰色 ○） | 讀取失敗，因此無法確認狀態 |
| `GPU jobs: lock not usable`（紅色 ✕） | 鎖的設定已設定但無法使用，因此每個受管理的 GPU 工作都會被拒絕。ⓘ 會說明原因，但只對 D8 允許的瀏覽器顯示路徑。*2026-12-18（BACKLOG 117）：* 系統不讓服務檢查鎖時（開啟的檔案過多、權限不足），以原因的類別與下一步說明，例如 "… cannot be checked because the server has too many open files. Ask the administrator to check the open-file limit, then try again."，系統原本的文字只寫入服務日誌（之前顯示 "([Errno 24] Too many open files: '…')"） |

自 2026-11-24 起，這四個狀態各有自己的文字與外觀；在那之前，「not read」代表其中不只一個狀態。

### 說明：ⓘ 按鈕

以前印在 Diagnosis、Training Console 與 Runtime Settings 各欄位下方的說明，現在放在欄位名稱
後面的 ⓘ 裡。把滑鼠指向它（短暫停留後泡泡才打開，滑鼠只是經過不會打開）、用 Tab 移到它，或點擊
它：說明會出現在一個泡泡中，滑鼠可以移進泡泡閱讀。點擊（或 Enter、Space）會把它固定打開，成為一個
對話框，標題列的 × 旁有加框的 Esc 鍵，兩者是同一個關閉按鈕（自 2026-11-25 起，取代內文下方的
「Esc to close」一列）；按 Esc、這個按鈕或點擊其他地方會關閉它。點擊欄位名稱仍會把游標放進欄位。泡泡會在它所說明的欄位
旁邊、上方或下方打開，必要時沿著那一側滑動，永遠不會蓋住該欄位（原因短語的泡泡則不蓋住短語所說明的
控制項）。在放得下的位置中，它選一個不蓋住其他控制項的位置；沒有任何這樣的位置放得下整個泡泡時，它在
不蓋住控制項、仍能顯示開頭一句與其後兩行的最高位置以較矮的高度打開，文字在泡泡內捲動並帶捲動提示；
只有連這樣的位置都沒有時，才選蓋住最少控制項的位置（自 2026-11-24 起）。這個最矮的高度會保留，不再壓縮，
以免文字難以閱讀（擁有者 2026-11-25 的決定）：一次只會打開一個泡泡，捲動提示則表示還有內容。它永遠不會比視窗高：較長
的文字在泡泡內捲動。必須一直可見的內容仍然直接印出：拒絕的原因、工作的狀態、合成資料的標記、
未經驗證的來源，以及 Training Console 對 HGT 的 AMP 拒絕（「Disabled: HGT requires full float32
…」）。螢幕閱讀器會先讀欄位下方印出的那一行，再讀它的說明（自 ops-wiring 這一輪的 B5 起）。

### Diagnosis (clinical)

第一個畫面分為三個面板：病患的表型、排名的候選，以及選中候選的細節（Evidence · Explanation ·
Matching phenotypes · Paths）。選取一列（點擊，或在聚焦的列上按 Enter）就會在細節面板顯示該
候選。並排顯示時（見上文〈導覽〉的版面規則），每個面板在自己內部捲動；上下堆疊時（視窗寬不大於高，
或寬度不足以並排），三個面板上下堆疊，由頁面捲動。

**Patient ID** 留空時以「沒有 id」送出：伺服器為結果給它自己的 id（`patient_…`），因此不同
瀏覽器的結果絕不會共用同一個（M5-2 之前，空白欄位會以 `webui_patient` 送出）。

**每個任務只詢問它自己的輸入**：每個模型都有 HPO terms 與 Patient ID；gene 任務模型有
"Candidate genes"；patients-like-me 模型有 "Reference cohort"；"Explanations" 只屬於 disease
任務模型，也就是其列會被解釋的那一種（gene 或 patients-like-me 模型的列帶有它們自己的值，因此
這個選項對它們既不顯示也不送出）。

**「Model in use」卡片**是輸入面板的最後一項，Run Diagnosis 緊接在它下方：兩者跟在 Options
後面；當輸入欄位需要捲動時（例如 1536 × 760），兩者固定在面板底部。面板有空間時，其上的輸入欄位保留完整的
HPO terms 欄位（標籤、格式說明與輸入框，166 px）；在較矮的視窗中，若完整的卡片會讓輸入欄位少於
這個高度（自 OPS-FIX-N1 起：以量測判定，即卡片自身的高度對照面板，而非視窗尺寸；例如載入模型後的
1280 × 600 與 1366 × 620），卡片會收合：model fingerprint、trained-on 一行與 recorded results 移入
"Details ›"（身分抽屜，其中完整列出），卡片保留服務狀態及其標籤、任務的模型名稱與其 run（同一行）、
"Details ›"、"Change model…" 與 "■ Stop inference"。若卡片收合後仍讓輸入欄位少於這個高度（例如未載入
模型、唯讀檢視者的原因說明行，或 Stop inference 的確認問題開著，加上較矮視窗中的警告行），輸入欄位就用剩下的高度捲動，Run Diagnosis
仍留在畫面內。卡片顯示：

- 標題列 "Model in use ⓘ · current ↻"：目前服務的內容會為這個瀏覽器讀取——頁面打開
  時、Diagnosis 顯示期間每 5 秒、每次診斷之後、更換模型之後，以及按 ↻ 時；超過 5 秒的讀取顯示
  為 "timed out (5 s)"。卡片為最新時顯示 "current"，讀取時間在提示裡，所以文字不會每 5 秒改變
  （自 T06 起；之前是 "checked HH:MM:SS"）；不是最新時，卡片內文說最後一次讀取的時間；
- 模型 "2026-10-17 09:15 · GATv2, 6 epochs completed"（其 run 以唯一的 run 用語表示，有名稱的 run
  名稱在前，"smoke-ft · GATv2 2026-10-17 09:15, 6 epochs completed"；檔案訓練到哪裡，取自它的進度
  紀錄，用語與每個頁面相同；沒有進度紀錄的舊檔案說它記錄的 epoch，"recorded epoch 5"），寫在它的
  任務 "Disease task model" 之下（圖骨幹保留其 base 權重的任務模型是 "Disease task model · frozen
  graph backbone"，取自狀態帶有的 weight transfer，在模型載入時讀取一次），以及
  "model fingerprint <12 hex> ● verified"（所服務之 checkpoint 檔的 SHA-256）；
- "trained on <workspace> · dataset fingerprint <12 hex>"：checkpoint 記錄的訓練所用 dataset
  （`training_input_digests.split_manifest`），以具有相同完整 fingerprint 的已列出 workspace
  命名，或 "matches no listed workspace"；絕不是所服務 workspace 自己的 manifest。讀取它需要打開
  checkpoint 檔，屬於操作者控制項（§4.13）：唯讀的瀏覽器看到 "not shown · reading the checkpoint
  is an operator control"。若另一個瀏覽器更換了模型，這張卡片會顯示 "not read yet · read it"，
  直到頁面再次打開或按下 "read it"（每 5 秒的讀取絕不打開 checkpoint）；
- 只在成立時出現、位於服務狀態旁的標籤：`synthetic data`（琥珀色）；結果顯示同一個服務身分的合成橫幅時不顯示
  （說一次，自 T06 起）。`no trained model` 與 `unverified` 標籤
  已隨路徑推理狀態移除（K7），`no SP table` 與 `GNN not loaded` 已隨 mixture 移除（K8-4）；
- "Recorded results: <狀態>"（§4.9），它的 › 會打開 Details 的 Evidence；"Details ›"；
  "Change model…"。紀錄的測試與 workspace 名稱會在每次顯示 Diagnosis、每次診斷後、更換模型後
  以及按下 ↻ 時重新讀取（每 5 秒的讀取只讀目前服務的內容）：在 Research › Test 記錄的測試，回到
  Diagnosis 時就會出現；
- **服務狀態**（自 ops-wiring 這一輪起），以伺服器自己的用語顯示："● Serving"（載入進行中時旁邊
  附 "Loading"）、"Loading"、"▲ Stopping · N in flight"（已接受、仍在執行的診斷）、"○ Stopped"、
  "✕ Load refused" 或 "○ Not loaded"（服務啟動後從未載入任何模型），停止或拒絕發生的時間寫在狀態
  旁邊（"○ Stopped at 10:15:00 UTC"）。不接受診斷時，下方是伺服器的開頭說明（"By an operator"，
  或載入被拒絕的原因，並指名持有 GPU 鎖者），完整
  原因在 "Details ›" 之下，點一下即可看到（如何載入模型、啟動設定）；第一次使用、沒有設定 workspaces
  資料夾時，兩者都在狀態那一行的 "Details ›" 之下（見下表）。載入只由這個狀態表達，不論是
  哪個頁面或用戶端發起的；
- **■ Stop inference**，在有模型服務時出現（操作者控制項，§4.13；唯讀瀏覽器看到上鎖的按鈕）。它
  會先詢問："Stop inference of model <12 hex>? Diagnoses already accepted finish; new ones are
  refused until a model is loaded. Nothing reloads one by itself."，附 **■ Stop inference now**
  與 **Keep serving**，以橫跨卡片的一條色帶顯示，取代卡片的操作列（詢問關閉後 "Details ›"、
  "Change model…" 與 "■ Stop inference" 重新出現；自 OPS-RECHECK-N1S 起，讓較矮視窗在詢問開著時仍保有
  輸入欄位，且只有一個捲動區）。停止綁定詢問中指名的模型：期間換上的其他模型會繼續
  服務，回應也會這樣說。停止後它顯示停止的結果（"Inference stopped: 2 accepted request(s) finished
  first, then model … and its graph were released and the GPU lock given back. …"），以及當時取得的
  資源讀數（`/api/v1/system/resources`）：那是一個讀數，不保證記憶體已經交還（GB10 的記憶體是共用的）。
  卡片的讀取掌管它顯示的這些內容：卡片不再顯示詢問所指名的模型時（在別處停止，或換上另一個模型），
  詢問就會關閉；停止所說的話只在卡片仍顯示該次停止留下的狀態時保留："Inference stopped: …" 在再有模型
  服務時（本瀏覽器的 Load、另一個瀏覽器的，或載入模型的重新啟動）就會移除，因此頁面不會在有模型服務時
  仍說「已停止」。停止後卡片顯示 "○ Stopped"、由誰停止及時間，以及 "Back to research ›"，它會打開
  Research › Training。

| 卡片顯示 | 意義 |
|---|---|
| "Model changed at HH:MM — was <舊>, now <新>"，附 × | 這次讀取發現的模型（或所服務內容的其他部分）與這個瀏覽器上一次讀取的不同（例如另一個瀏覽器做了 Change model），且目前有服務內容。× 可關閉它。停止不會產生這個通知：由狀態說一次，先前的通知也會消失 |
| 灰色："cannot check · <原因> · Retry"、"last known HH:MM:SS · not current" | 無法讀取目前服務的內容："status not read"（完整原因寫在標記下方那一行與 Details 中）或 "timed out (5 s)"。顯示的是最後已知的狀態，沒有 ✓，標籤為灰色虛線 |
| 灰色："read HH:MM:SS · older than this result" | 最後一次成功的讀取早於畫面上的結果 |
| "○ Not loaded"、"Nothing has been loaded since the service started"、"Details ›" 與 "Load a model…" | 沒有服務任何模型，而且自啟動以來從未服務過（什麼都沒設定；自 K7 起，圖從不單獨服務）。「沒有服務」只在這裡說一次，附這唯一的動作：Run Diagnosis 呈灰色且無法點擊，下方寫著 "Load a model first."（滑鼠指向它，或以 Tab 移到它，會說明原因）。API 用戶端此時提出請求，會得到附完整原因的 503（§4.7）。沒有設定 workspaces 資料夾時（第一次使用），狀態、原因與下一步是同一行："○ Not loaded: no workspaces folder is set. Choose one in Settings › Data locations"，由 "Details ›" 結束這一行，其中有 "Nothing has been loaded since the service started"、完整原因與資料夾的各列（自 2026-11-25 起；之前是一個灰色的 "Not loaded" 標籤疊在資料夾自己的提示之上） |
| "○ Stopped at HH:MM:SS UTC"、"By an operator"、"Back to research ›" | 推論已停止（由操作者、為了 Restart Backend，或在服務關閉時）；"Details ›" 有伺服器的完整原因。Run Diagnosis 顯示 "Load a model first." |
| "✕ Load refused at HH:MM:SS UTC" 與原因 | 在沒有服務任何模型時，一次載入（或啟動時的載入）被拒絕，例如 "CUDA inference is refused: the GPU is in use by <持有者>…" |
| "▲ Stopping · N in flight" | 操作者停止了推論：已接受的 N 個診斷會跑完，新的診斷被拒絕（Run Diagnosis 下方寫著 "Load a model first."；API 用戶端得到 503）。之後卡片顯示 "Stopped" |
| "🔒 Change model…" 呈灰色，旁邊是「Operator controls only」 | 唯讀的瀏覽器（§4.13）；這個短語會打開 D8 的原因。它永遠看不到 checkpoint 清單 |

結果上方的**標記（badge）**（§4.7）把結果的整個 served identity 與卡片最近一次的讀取比對，而
卡片在每次診斷後都會再讀一次；讀取失敗或早於結果的讀取，絕不會顯示 "Produced by the model in
use"。目前沒有服務任何模型時（例如停止之後），它以結果自己的模型稱呼結果："Produced by model
<12 hex> · not compared"。不論標記怎麼說，結果、它的表格、CSV 與報告都保留自己的身分：更換模型或
停止都不會替它們改標籤。"Not a certified medical device; decision support for a qualified
clinician." 位於結果的底部，頁面只在這裡說（自 T06 起，說明文字不再附自己的註記，身分抽屜也
留給它說）。

**結果與細節**（自 T06 起）：疾病表格為 Rank、Disease、Score、Phenotypes 與 Evidence；
Phenotypes 是 "k / N"，即 N 個使用的表型中，圖直接標註到該疾病的 k 個。標頭說明候選數與產生時間。
細節面板的標頭是候選的名次、名稱與 id，分數只在它的表格列。Evidence 以標籤回答，接著是事實
（最短路徑、直接路徑與通往 Paths 的連結、支持基因），伺服器的敘述收在 "Written summary ›" 之下。
Matching phenotypes 把使用的表型分成 "Annotated to this disease (k)" 與 "Not annotated"；Paths
以具名步驟顯示最短的三條路徑，其餘收在 "More paths (n) ›" 之下：所服務的圖是結果自己的圖時，
詞彙名稱在前、id 淡色在後。

**身分抽屜**蓋在細節面板上，有兩個檢視。"Model in use" 是所服務模型的資料，每一節都展開（自 T06
起：有警告時 Warnings 在最前，接著 Identity，附完整 digest 與 Copy；Data；Evidence；Uses 一節在
這裡由結果底部那一行代替），以及通往 Research › Models
完整紀錄的連結（結構 fingerprint 那一行自 K8-4 起已移除：checkpoint 的紀錄以 digest 綁定它的圖，
在載入時檢查）；它的 Task 列說明模型是什麼（frozen-backbone 子模型為 "Disease · frozen graph
backbone"）。"This result" 只顯示結果本身帶有的內容：先給答案，然後是結果自己的身分，以一個清單
呈現、每項一列、每個值只出現一次（與目前使用中不同的部分，在自己的值下方寫 "In use now: …"），
以及可 Copy 的完整 digest。
"Details ›" 與 "Recorded results ›" 打開前者（"Recorded results ›" 捲到 Evidence），標記打開後者；更換模型進行中（確認畫面打開，或正在
重新載入）時，它們不會蓋掉 Change model 抽屜。

**Change model…**（沒有服務任何模型時為 "Load a model…"；操作者控制項）會打開蓋住結果與細節的
抽屜 "Load for inference"：workspace 選單（伺服器的清單；預設選中正在服務的 workspace），其下說一次
所選 workspace 是什麼（建置時間、可 Copy 的 dataset fingerprint、來源與其紀錄的狀態，與 Research ›
Models 顯示的同一行）、搜尋（名稱，或 model fingerprint 的前幾個十六進位字元）與任務篩選，接著是
Research › Models 畫的同一份清單：每個 run 一列（"smoke-ft · GATv2 2026-10-17 09:15"、任務、操作如
"Fine-tune, frozen"、已完成的 epoch、存檔數），可摺疊與展開其 checkpoint，每個依其性質命名（"Latest
save"、"Best pooled MRR"）並附其 model fingerprint；顯示最近四個 run 與目前使用中模型所在的 run，後者
展開並把那個 checkpoint 標為 "In use"（其餘在 "Show older runs"；按下之前，搜尋與任務篩選只看這些 run，
並如此說明："No run matches “…” in the latest runs"）。清單旁是選中 checkpoint 的資料，以
所選 workspace 目前 dataset 訓練的 checkpoint 以這層關係說明；清單與資料各自捲動（窄視窗時資料在清單
下方，選一列會把資料帶入視野，"↑ Back to the list" 回到該列）。然後是 "Compare in Research › Models
›"，以及 "Load this model" / Cancel。Load 只詢問一次（"Reload the pipeline with <12 hex> for every session?"，from → to，
變更的列會標出），並以伺服器列出的 workspace 與 checkpoint 重新載入 pipeline。**重新載入只服務
問句中的那個模型**：它在發布任何東西之前，把自己讀到的 checkpoint 與那個指紋比對，因此期間被改寫
的檔案（執行中的訓練工作每個 epoch 都會改寫它的 `last.pt`，而重新載入會先讀圖譜）不會改變任何
東西，結果是 "Not reloaded; the model in use is unchanged." 加上原因（原因中的伺服器路徑，與清單本身
的問題一樣，只顯示它在工作區根目錄下的位置）。API 以重新載入請求的選用
欄位 `expected_checkpoint_sha256` 提供同樣的檢查（64 個小寫十六進位數字，否則 422）：其他位元組
會被拒絕，正在服務的 pipeline 照常服務；沒有這個欄位時與以前一樣不做檢查。它會取代每個瀏覽器
所服務的內容，但要等新模型通過檢查並發布之後；在那之前什麼都不變（使用中的模型繼續回答每個瀏覽
器），已產生的結果保留自己的身分。確認畫面打開期間，清單本身的
底部列會隱藏，讓 from → to 各列與這句話保持在畫面內；"Keep <舊>" 會放棄這次確認。確認畫面打開
期間，Run Diagnosis 變暗："Finish or cancel the model change first."。按下
"Reload with <新>" 之後，確認畫面只顯示這個頁面的等待（"Reload sent; waiting for the server's
answer… 00:00:42"）與 Close（關閉不會中止重新載入；180 秒後為 Read again 與 Close），因此無法
再要求第二次重新載入。卡片以伺服器自己的狀態 "Loading" 表達這次載入，與其他頁面或用戶端發起的載入
相同；Run Diagnosis 顯示 "The model load started here has not answered yet."。Cancel 或 × 關閉
抽屜而不重新載入。重新載入期間，Close 或 × 會立即關閉抽屜，重新載入照常進行（無法中止）：卡片持續
讀取伺服器的狀態，重新載入回應後，卡片顯示當時使用中的模型，結果不會再顯示；期間按 "Change model…" 會重新打開抽屜，顯示
重新載入的狀態。在 Research › Models 中，Close 也以同樣方式關閉確認畫面。
從 Research › Models 做的 Load 也會更新這張卡片。同一時間只會打開一個抽屜。

**重新載入請求**（`POST /api/v1/pipeline/reload`，儀表板 Load 背後的 API）宣告五個欄位：
`data_dir`、`checkpoint_path`、`task`、`device` 與 `expected_checkpoint_sha256`。它要指定一個
任務或一個 `checkpoint_path`，或兩者都指定：只有任務時，服務最新一個含有為該任務 finetune 之
模型的 run；有路徑時服務那個檔案（同時指定任務時，模型必須屬於該任務）；兩者都沒有的請求會被
拒絕，並指出缺少的任務或路徑，而且在讀取任何 checkpoint 之前（自 K8-4 起）。**任何其他欄位都
回 422**（`extra_forbidden`，指出該欄位），在讀取或選擇任何東西之前，所以服務沒有宣告的欄位
絕不會被丟掉、其餘照常服務。*舊腳本*（自 K8-4 起）：`conv_type` 已移除，因為架構是從
checkpoint 的 model spec 讀出的。不論它的值為何，都要從指定路徑、任務或兩者的請求中拿掉。
帶 `conv_type` `"hgt"` 的任務請求，要求的是現在沒有任何欄位能指定的架構，而本版不服務任何
HGT 模型；若日後的版本可以服務 HGT，請改以 `checkpoint_path`（以及 `expected_checkpoint_sha256`）
指定一個 model spec 確認為 HGT 的 checkpoint。並請正確拼寫 `expected_checkpoint_sha256`：拼錯的 `expected_checkpoint_sha` 過去
會被丟掉、讓重新載入不受綁定，現在會被拒絕。**自動選擇只讀取 workspace 內的檔案**，依每次讀取
實際開啟的檔案判斷（伺服器向已開啟的檔案詢問它位於何處，而不是看它的名稱），所以被選中的檔案若
在讀取前被換成 workspace 外的檔案，會被拒絕，不從中讀取任何內容、也不發布，使用中的模型維持
不變；伺服器無法判斷已開啟檔案位於何處時，自動選擇會拒絕它；明確指定的 `checkpoint_path` 則不論
位於何處都會讀取（自 K8-4r 起）。自 K8-7b（2026-11-08）起，它讀取 `runs/` 之下每一個目錄的
run，不論目錄名稱為何，所以放在其他名稱之下的模型也會被找到並服務；它無法列出的 `runs/` 之下的
目錄，會在原因中最先指名，並列入它沒有讀取的項目，絕不悄悄略過。回應中的 `architecture` 是
已載入 model spec 的 encoder 種類，指定任務或路徑時都一樣；run 目錄的名稱只用來定位檔案，原因則以
`<目錄>/<run>` 指稱該 run，即放置它的 `runs/` 之下的目錄（自 K8-4r 起；自 K8-7b 起可為任何目錄
名稱）。

### Research › Prepare › Datasets

伺服器在它的 workspaces 資料夾下列出的 workspace 清單（§4.12；第一個面板的標題寫出數量，
例如「Workspaces (2)」）：也就是 Training、
Fine-tune、Test 與 Models 選擇時使用的同一份清單。每一列只有一行：名稱；建置時間（「Built
(UTC)」，來自 `workspace_build.json`），或「not recorded」；**資料集指紋**，即其
`split_manifest.json` 的 SHA-256 的前 12 個十六進位數字（Copy 會複製完整的 64 個；兩個 workspace
前 12 個相同時會顯示更多位數；它的 ⓘ 說明這是什麼）；來源，即各來源宣告的版本，合成的建置為
「none (synthetic)」；train 與 validation 的樣本數（「200 / 50」）。**In use** 欄的標記（它的 ⓘ
說明每個標記的意思）：

- **serving reads this workspace**：pipeline 正從它提供服務；
- **same dataset as served**：另一個完整指紋相同的 workspace；
- **● in your Training run bar**：這個瀏覽器分頁為 Training 選擇的 workspace；
- **not trainable: <原因>**：有列出，但訓練會拒絕它，並附上原因：workspace 沒有
  `split_manifest.json` 時為 `no split manifest`，有但無法讀取時為 `no readable split
  manifest`，否則為清單本身給出的原因（例如一個連結到根目錄之外目錄的 workspace：「… resolves
  outside the workspaces root」）。

較長的名稱或來源清單會在儲存格內換行，因此「In use」欄一直保持在視野內。選取一列會在「Selected
workspace」下顯示它的細節：它的來源（`synthetic` 以琥珀色顯示）與資料集紀錄是否通過驗證，與
Training 的 run bar 顯示的方式相同；指紋（12 個十六進位數字與 Copy）、疾病的切分與種子，每列一項；
manifest 的檔案與各自的 digest 在 **Manifest contents (7 files) ›** 之下；它的資料版本（見下文）；
以及它與其他列出的 workspace 的比較：「Same dataset as …」（完整指紋相同）或「Same graph build as
… (graph, tensors and record identical), another cut: the allocation seed differs …」。對任何瀏覽器都不會顯示伺服器的絕對路徑：根目錄之下的路徑以相對於
根目錄的方式顯示，其他路徑寫作「a path outside the workspaces root」，被拒絕的
workspaces 資料夾會說明被拒絕但不顯示它的路徑。頁面在打開時讀取 manifest，而不是每次
選取時讀取；registry 也是如此。

**資料版本**（自 ops-wiring 這一輪的 B5 起）：伺服器 registry（結果 registry，§4.12）中對應到所選
workspace 圖的版本，與 Test 頁面列出的相同、以同一種比較判斷，以表格顯示：版本的 label、種類
（Supplied cohort version、KG edge set、Generated split）、role，以及它的資料接受的量測（例如未列出
基因的 supplied cohort 為「Disease」，KG edge set 為「KG link prediction」）。屬於該版本種類、但資料
不接受的量測列在 **Not admitted: … ›** 下，原因在點一下之後顯示（「this cohort version lists no
causal genes, …」）。模型能以哪些量測測量，由 Test 頁面決定；這裡說的是資料這一側。表格下方會列出
對應到其他圖的版本與無法讀取的版本的數量。沒有 registry 時頁面會說明原因；manifest 無法讀取的
workspace 會說明它未被檢查；還沒有任何版本對應到它時，會說明在哪裡匯入版本：Test 頁面的
**Import a new version…**，或在伺服器上執行 `scripts/import_cohort.py`（這個頁面不匯入任何東西）。*（2026-11-29，
在 `claude/datasets-pipeline` 上：這個表格移到 Evaluation data，它可匯入任何種類的版本；見下一節。）*

**Use for training ›** 會打開 Research › Training，並在它的 run bar 中選好該 workspace，只對
這個瀏覽器分頁有效（按鈕旁的說明會這樣寫）。伺服器上什麼都不會改變；Start 仍是 D8 檢查的控制項。不可訓練的 workspace
無法使用，按鈕旁的說明會寫出原因（「Not available: scratch_ws is not trainable — no split
manifest.」）。在 run bar 中改選另一個資料集，「in your Training run bar」標記會隨之移到那一個。

這個頁面上沒有任何操作者控制項：它只讀取 workspace 與 registry 的小型 JSON 檔案，從不開啟 checkpoint，因此
唯讀的瀏覽器看到的是同樣的頁面。沒有設定 workspaces 資料夾時，頁面會說明這一點。資料集
仍在伺服器上以 CLI 建置（`scripts/build_knowledge_graph.py --generate-samples`；示範資料用 `scripts/setup_demo.py`）。
*（2026-11-29，在 `claude/datasets-pipeline` 上：每次建置都是新的 `--workspace`，來源檔來自來源檔資料夾，見 §4.5
「來源檔與由它們建置」。）* *（自 `3175bff` 起，在該分支上：建置也能從頁面啟動，頁面也匯入評估資料：見下一節。）*

### Datasets：Workspaces、Sources 與 Evaluation data（Datasets 這一輪，2026-11-29）

**目前狀態。** 已在 `claude/datasets-pipeline` 的 `3175bff` 上檢查，這個分支疊在 `claude/ops-wiring-and-ui-ux`
之上；兩者都未合併進 `main`。它的任何部分都未經外部審查、未經擁有者驗收、未在 GB10 上執行、也未部署；所有瀏覽器
檢查都只在 Chromium 上執行（建置它的環境沒有安裝 Firefox）。在該分支上，Datasets 頁面不再是唯讀的：它取得四個
來源檔、建置 workspace、匯入評估資料，每一項都是由 D8 檢查的操作者控制項（§4.13），走的是與命令列相同的程式碼
（§4.5、§4.9），命令列保留給自動化使用。上一節仍描述它的 Workspaces 檢視，只有三點不同：資料版本改列在 Evaluation
data（workspace 的細節只說明有幾個版本對應到它的圖）；清單下方的命令列建置說明已移除（空資料夾會說「No workspace
in this folder yet. Next, build one from the four source files with New workspace.」）；「這個頁面上沒有任何操作者
控制項」不再成立。

**一個頁面，三個檢視。** 橫跨兩個面板的切換：**Workspaces**（預設）· **Sources** · **Evaluation data**。每個
檢視左邊是清單、右邊是所選項目的細節，三者共用所選的 workspace。執行中的資料工作絕不會讓頁面變成唯讀：只有等待
job runner 資料槽位（§4.11）的東西會變暗，原因寫在旁邊（「A source download is running.」、「A workspace build
is running.」）。頁面在每次打開、切換檢視以及 shell 快速計時器的每一跳都會重新讀取工作，所以重新載入、切到別頁
再回來、或另一個瀏覽器分頁都會顯示同一個工作（瀏覽器不持有工作），它的 Cancel 指名該工作的確切 id。

**從無到有、直到模型上線的路徑：**

1. **Settings › Data locations**（§4.12）：設定 **Source files folder**（它的 Create suggested folder 會在服務帳號
   的 home 中建立 `SHEPHERD-data/sources`）、Workspaces folder 與 Results registry；只有要從伺服器取檔時才需要
   Import folder。
2. **Datasets › Sources**：勾選角色，按 **Get N files**；或從匯入資料夾加入檔案，再按 Get。
3. **Datasets › Workspaces**：**New workspace…**，為每個角色選一個就緒的檔案並填寫樣本，按 **Build workspace**；
   發布後按 **Use for training ›**。
4. Research › Prepare › Training 與 Fine-tune，一如以往。
5. **Datasets › Evaluation data**：**Import version…**、Preview，再 Import；**Open in Test ›**。
6. Research › Evaluate › Test 與 Models，再 Load，一如以往。Datasets 頁面上沒有任何東西會改變正在服務的模型。

**Sources。** 清單「Source files · kept once by their content」為四個角色各列一行，依 Get 執行它們的順序：
**MONDO**（mondo.obo）、**HPO**（hp.obo）、**Disease annotations**（phenotype.hpoa）與 **Gene annotations**
（genes_to_phenotype.txt）。欄位：**Get**，下一批的勾選（預設勾選沒有就緒檔案的角色）；角色；**Ready to build**，
建置可用的已保存檔案數（依 digest 命名放入、沒有收據的檔案顯示「+1 not checked」）；**Version**，最新就緒檔案所宣告
的版本，或「Not declared」。

- **Get N files**（「Get 1 file」、「Get 4 files」）是這個檢視唯一的主要動作：把勾選的角色當成一批，作為 runner 的
  來源資料工作取得，每個檔案的取得方式與 `acquire_sources.py` 相同（§4.5：完整接收、以建置自己的讀取器檢查，只有
  建置能讀的檔案才連同收據保存）。旁邊一行說明來源（「From each configured source, one after another.」、「1
  downloaded, 1 copied from the import folder.」）。這一批執行時，它填入的每一行顯示已收到的位元組（「23.4 of 53.4
  MB」，只有伺服器宣告了大小時才有進度條；否則為「12.1 MB received」；從不顯示百分比或剩餘時間），尚未輪到的
  角色顯示「Waiting」，Get 旁的工作行顯示「◌ Downloading 1 of 2: MONDO」，並附 **Cancel download**。結束時顯示
  「● Downloaded 2 files at 07:44 UTC.」、「✕ Download ended: 1 of 2 files not kept.」、「○ Cancelled at 07:45
  UTC. Nothing was kept.」（或保存了幾個），或「○ Interrupted when the service stopped. …」（§4.11）。
- 一批失敗後、只要沒有任何改變，**Retry MONDO** 或 **Retry N files** 會取代 Get 的位置：依失敗工作的紀錄，為未
  保存的檔案啟動一個新工作。較舊的工作從瀏覽器取得的檔案（2026-12-02 之前）不會重試，也從不默默略過：它的細節說
  「The browser upload no longer exists. Add the file from the import folder.」。Retry 只計算其他檔案；當工作未保存的
  檔案全是這種檔案時，不會出現 Retry，由 Get 留在它的位置。*（2026-12-02 更正，本 lane 的審查 PD-3：這裡原本說只重試
  那個工作的 Retry 會以同樣的話被拒絕，但頁面從不提供這個 Retry；以其他方式要求的 Retry，服務會以同樣的話拒絕。）*
- **選取一個角色**會顯示它的細節：它是什麼；設定的位址（依序）與來源（「Set in Datasets.」、「From the deployment
  configuration.」、「Built-in.」：§4.5 的各層）；以及 **Change source…**，它在細節的位置打開「Change source」
  表單：**Addresses**，「One address a line, tried in order. At most 4.」，每一行在輸入時就以儲存所用的規則檢查
  （`http` 或 `https`、有主機名稱、沒有使用者名稱、密碼、query 或 fragment），接著 **Save**（儲存並立即套用：工作
  在啟動時取用當時生效的位址，執行中的工作保留自己的）與 **Close**。*2026-12-01（BACKLOG 83）：*伺服器不會擷取的
  位址，Save 也照樣儲存，並在它的說明與該角色的列上說明：「Will not be fetched: 127.0.0.1 is not a public address,
  and the server's configuration does not allow it.」，設定只出現在結尾的 Ref（`ontology.allowed_hosts`，部署設定，
  §4.5）；頁面上沒有任何控制項能放行這種主機。Save 以下載本身的目的地規則判斷寫出的位址，不查詢任何名稱，所以它的
  說明寫明下一次 Get「checks a name's address when it fetches it」。這段說明只有一行時站在 Save 與 Close 旁邊，
  否則自成一行放在它們下方。選取其他角色時，每個角色保留自己的草稿。然後是
  **Files (n)**：每個已保存檔案的 digest（12 個十六進位數字，附 Copy）、它宣告的版本、檢查到哪一層與取得方式，收據
  在「Details ›」之後。沒有收據的檔案有 **Check**，它讓檢查這個檔案成為該角色在下一次 Get 中的部分。最近一次工作
  未保存的檔案顯示「✕ Not kept. …」，原因與試過的位址在「Details ›」之後。*2026-12-20（BACKLOG 122，N3）：*
  系統拒絕讀取來源檔資料夾時（檔案的收據、它所在資料夾的列出、檔案的檢查、各角色的資料夾），會在實際失敗的
  步驟以我們的文字說明原因與管理員的下一步，唯讀瀏覽器與 operator 都一樣，絕不顯示系統的原文：該檔案顯示
  「✕ Not usable」，它的「Details ›」顯示 "The receipt … cannot be read (the system could not read it). Ask the
  administrator to check the service log for the cause, then try again."，其他角色的檔案照樣可用。系統拒絕讀取
  `configs/deployment.yaml` 時也一樣，顯示在每個角色的位址："<repository>/configs/deployment.yaml is present and
  could not be read (the server has too many open files). Ask the administrator to check the open-file limit,
  then try again."（那裡的伺服器路徑和以前一樣都隱藏）；Get 則在 "The source settings cannot be read: " 之後
  說明。之前兩者都顯示系統的原文（"(<它的訊息>)"、"(OSError: [Errno 24] Too many open files: …)"）。服務日誌記錄
  檔案與例外；原因消除後，下一次畫面會重新讀取檔案；內容無效的收據或 YAML 檔保留它自己的說明。
  *2026-12-20（BACKLOG 122，N3 修正第 1 輪）：* 系統拒絕列出或檢查某個角色的資料夾時，不再清空整個清單：該角色
  顯示「✕ Cannot be read」，它的 Files 顯示 "<sources>/hpo cannot be listed (the system could not list it). Ask
  the administrator to check the service log for the cause, then try again."，Get 預設不勾選它，其他角色照樣列出
  且可用（之前顯示 "The source files folder cannot be listed (…)"，任何角色的檔案都不列出）。已保存的檔案旁有一份
  系統拒絕讀取的收據時，再次 Get 同一個檔案會顯示「✕ Not kept. The copy kept as … is not usable while its folder
  cannot be read (the server has too many open files).」，唯一的下一步是該原因給管理員的步驟；之前顯示 "Remove
  that receipt from the source files folder, then retry."，刪除一份有效的收據會失去它的來源紀錄
  （`acquire_sources` 指令的說法相同）。系統拒絕檢查 `configs/deployment.yaml` 是否存在時（服務帳號無法搜尋
  的資料夾、I/O 錯誤），會顯示在每個角色的位址："<repository>/configs/deployment.yaml could not be checked
  (permission to check it is denied). Ask the administrator to check the file's permissions, then try again"，
  Get 的拒絕訊息也一樣；之前會直接拋出例外，頁面只顯示 "Error"。
- **版本**（*2026-12-21，KG K01 第二部分，BACKLOG 123；在 `wt/k` 上，位於 N3 的合併之上，未合併進 `main`，未經
  外部審查、未在 GB10 上驗收、也未部署*）。**Version** 欄與每個已保存檔案的 Version 現在顯示該檔案所屬的版本
  （§4.5，`release-of/1`），絕不顯示「latest」：收據記錄的版本為「2026-09-01」；檔案什麼都沒宣告、而指定版本的
  取得要求了它時為「2026-09-01 (asked)」；收據來自 K01 之前、版本是現在從其所記錄的版本讀出時為「2026-09-01
  (read now)」（HPO 與 MONDO；絕不寫入）；同一檔案的兩份收據記錄不同版本時為「▲ Receipts disagree」；其他情況
  照舊顯示它宣告的版本（沒有宣告時為「○ Not declared」）。保存著其他版本的就緒檔案時，角色那一行會加上「+1
  more」（「+2 more」…）。收據來自 K01 之前的 Disease annotations 檔案在這裡仍顯示它自己的 `#version:`，因為清單
  不讀取任何檔案；New workspace… 會讀出它的 HPO 版本（見下文）。檔案的「Details ›」新增 **Release**（「2026-09-01
  (declared)」、「2026-09-01 (asked; the file declares nothing)」、「Declares v2026-09-01; not read as a
  release」、「2026-09-01 (read now)」、「○ Not known」、「○ Not recorded」、「○ Not readable」或「▲ Receipts
  disagree: release 2026-09-01 and release 2026-06-01」）、**Product**（位址所指名的檔案，例如 `hp.obo`；來自匯入
  資料夾、套件或 Check 的檔案附「(named by its file)」）與 **Declared**（宣告的原文）；有兩份以上收據時還有
  **Acquired**，「2 times, the same bytes」，每次取得各附它對版本的說法（K01 之前的收據為「release not
  recorded」）。**兩種標記**是檔案那一行下方、「Details ›」之前的行，依產品與版本比較同一角色保存的檔案：「▲
  Another hp.obo file says release 2026-09-01 too: 620f4c4f08ec」（不同的位元組宣稱同一個產品與版本：建置之前請在
  兩者的「Details ›」比較各自的來源；New workspace… 絕不替你在兩者之間挑選）與「○ Also kept as mondo.owl of this
  release: 8a1f0c2d3e4f」（同一個版本的另一個產品）。只有收據記錄了產品的檔案才參與比較，因此 K01 之前保存的
  檔案在重新取得之前不會有標記。
- **Get a release…**（*2026-12-21，KG K01 第二部分；同上；僅限操作者*），在角色的檔案下方：**Release**，下方寫
  「A release is written YYYY-MM-DD, as 2026-09-01. It is fetched from one address, never a fallback.」；只有
  目前設定的來源沒有版本位址時才有 **Release address**。它們下方那一行說明還缺什麼（「○ Write the release to get
  first.」、「○ Give the release's address: the configured source names no release address.」）、什麼被拒絕
  （「✕ This is not a release: write it as YYYY-MM-DD.」、「✕ The address is refused: …」），或 Get 將會做什麼，
  不經任何網路讀取：「HPO release 2026-09-01 from purl.obolibrary.org; kept already as 620f4c4f08ec.」。
  **Choose** 把它設為該角色在下一次 Get 中的部分並勾選該角色，不啟動任何東西：細節顯示「Chosen for the next Get:
  release 2026-09-01.」（給了位址時接著「, from the address given」），並附 **Use the configured source** 可以
  取消。**Close** 收起這些欄位。Get 旁的那一行說明同樣的來源；目前設定的來源沒有版本位址時，Get 變暗，旁邊寫
  「○ Give the address of HPO release 2026-09-01: the configured source names no release address.」。未保存的
  版本項目會說明它自己的下一步（§4.5），頁面不再另加。唯讀的瀏覽器看到變暗的「🔒 Get a release…」，旁邊有
  「Operator controls only」。
- *2026-12-21（KG K01 第二部分修正第 1 輪；同上），更正「未保存的版本項目會說明它自己的下一步（§4.5），頁面不再
  另加」：* 這只在它唯一的位址有回應時成立（HTTP 狀態、另一個版本、無法當作版本讀取的宣告）；因其他原因未保存的
  版本項目（沒有回應、位址被拒絕、檔案不是它的角色）會說「Retry, change the source, or add the file from the
  import folder.」，與其他項目相同。**Get a release…** 現在以 Change source… 的 Save 相同的規則判斷它唯一的位址
  （BACKLOG 83）：「✕ Will not be fetched: 127.0.0.1 is not a public address, and the server's configuration
  does not allow it.」，Choose 變暗，先前選好的這種版本的 Get 也變暗（原本預覽為會擷取，之後 Get 失敗）。它從目前
  設定之來源取用的版本位址，與服務取用的相同，來自設定實際保存的內容：被拒絕的設定位址（含使用者名稱與密碼）沒有
  版本位址，因此會畫出位址欄位，Get 等待位址，與服務相同（原本預覽了服務隨後拒絕的擷取）。來源設定無法讀取時，
  版本的 Get 也變暗。
- *2026-12-21（KG K01 第二部分修正第 2 輪；同上），更正上面為版本項目所引的文字：* 因這類原因未保存的版本項目會說
  「Retry asks the same address again. Get a release… with another address, or add the file from the import
  folder.」：它的 Retry 擷取它的 Get 所記錄的位址，絕不經由目前的來源，所以變更來源不會改變它。按下 **Retry** 之後，
  Get 旁的那一行會這麼說：「MONDO is fetched again from the address its Get recorded, on mirror.example, whatever
  its source is now.」。部署設定無法讀取時，Get 變暗，旁邊是「○ The deployment configuration cannot be read, and a
  Get reads it first.」與那次讀取給管理員的步驟（「Ask the administrator to check the file's permissions, then try
  again.」），原本是「○ Change the source of MONDO first.」，而變更來源無法讓該檔案可讀。Get a release… 或
  Change source… 中被拒絕的位址畫成一個單位，在面板內換行（很長的位址原本超出面板）。角色的「+1 more」也計入收據
  不一致的就緒檔案。
- **Add a file**：標題下方是從匯入資料夾中該角色的檔案挑選（本體為 `.obo` 或 `.owl`，註解檔為 `.hpoa`、`.txt` 或
  `.tsv`；挑選欄位不畫出自己的標籤，螢幕閱讀器讀到的名稱是「File in the import folder」），再按 **Add**；下方寫「The
  import folder is on the server, set in Settings › Data locations. Up to 1 GB. Copied, never moved, and checked as
  MONDO before it is kept.」，第一句與 Evaluation data 的案例檔說法相同（MONDO 為 1 GB，其他角色為 250 MB；MB =
  10^6 位元組）。*（2026-12-02，退役的複查：挑選欄位的標籤「File in the import folder」原本在標題下成為第二個粗體
  標題；現在只是螢幕閱讀器讀到的名稱，挑選欄位下方那一行說明匯入資料夾在哪裡。）*它讓該檔案成為該角色在下一次 Get 中的部分，
  而不啟動任何東西：該行顯示「Picked, not checked yet」，由 Get 與其他檔案一起檢查。匯入資料夾是伺服器上的資料夾
  （§4.12）：檔案以伺服器自己的方式放入，從不來自瀏覽器。*（2026-12-02：**From** · This computer、**Choose a
  file…**、送出那一行與 **Cancel sending** 隨瀏覽器上傳退役，依擁有者 2026-12-01 的規則：客戶端能看到的只是
  WebUI 介面，所有資料與模型都只存在於伺服器上，客戶僅可以操控伺服器下載、管理資料集並建立訓練集、推理模型。
  較舊的上傳保存的檔案，
  其收據仍顯示「From this computer」。接收端留在 source files folder 的 `.incoming/` 中的東西，滿一天後於服務啟動時
  移除。）*
- **沒有 source files folder 時**，清單的位置顯示該資料夾的通知，連到 Settings › Data locations，Get 變暗，旁邊寫
  「Needs a source files folder」。

**Workspaces。** 即上一節的清單與細節，另外 **Sources** 欄寫出以四個檔案建置的兩個本體版本（「MONDO 2026-11-03 ·
HPO 2026-09-01」），所選 workspace 的細節有 **Sources (4)**：每個檔案的角色、宣告的版本、digest 與取得方式，依
digest 在 source files folder 中找回（資料夾已不保存的檔案顯示「Unknown」；合成的建置沒有這一組）。

- 清單頁尾的 **New workspace…** 在細節的位置打開「New workspace · from four source files」表單：**Name**
  （「Lowercase letters, digits, "-", "_" and ".". Nothing is replaced.」）；每個角色一個就緒檔案的選單，每個選項是
  它的版本與 12 個十六進位數字的 digest（「2026-11-03 · 4f1c2e9a07bd」），只有一個就緒檔案的角色會預先選好，有
  多個時都不選（「2 files are ready: choose one. A build never picks for you.」）；以及樣本：**Train samples** 與
  **Val samples**（兩者都沒有預設值）、**Val fraction**（0.15）、**Sample seed**（42）與 **Feature size**（128），「Checked
  by the same rules as the command line. How many the graph can hold is known once it is built.」。欄位一經修改，
  它的問題就寫在它下方；在那之前，表單的第一個需求寫在變暗的 **Build workspace** 旁（「○ Name the workspace
  first.」）。*2026-12-20（BACKLOG 122，N3 修正第 2 輪）：* 系統拒絕列出或檢查某個角色的資料夾時，該角色的選單
  下方以 Sources 的說法說明（"✕ <sources>/hpo cannot be listed (permission to list it is denied). Ask the
  administrator to check the file's permissions, then try again."），Build workspace 旁顯示「○ The HPO files
  cannot be read now.」；workspace 的 Sources (4) 中它的檔案顯示「✕ Cannot be read」，表格之後是同樣的說明。之前
  顯示「○ No HPO file is ready. Get one in Sources.」與「○ Not kept here」（由套件帶來的 workspace 還有「Import its
  workspace package with the source files to keep them here.」），但檔案其實保存著，建置也讀得到；原因消除後，
  下一次畫面會再次提供它。*2026-12-20（BACKLOG 122，N3 修正第 3 輪）：* 某個角色保存的檔案只有那些本身的讀取被
  拒絕的檔案時（收據的讀取、檔案所在資料夾的列出或檢查、檔案的檢查），也以同樣方式、用保存處對那個檔案的說法
  說明（"✕ The receipt … cannot be read (the system could not read it). Ask the administrator to check the
  service log for the cause, then try again."），已選擇該檔案時也一樣；workspace 的 Sources (4) 中那個檔案顯示
  「✕ Cannot be read」，表格之後是它的說明。之前顯示「○ No HPO file is ready. Get one in Sources.」、「Get a HPO
  file in Sources first.」與「○ Unknown」。檔案所在資料夾的檢查被拒絕時，不再從表單的檢查中拋出錯誤。
- **New workspace… 中的版本**（*2026-12-21，KG K01 第二部分，BACKLOG 123；在 `wt/k` 上，位於 N3 的合併之上，
  未合併進 `main`，未經外部審查、未在 GB10 上驗收、也未部署*）。每個選項在版本已知時是該檔案的版本，與 Sources
  的顯示相同（記錄的，或現在讀出的）；兩份收據記錄不同版本時為「Receipts disagree」；其他情況照舊；接著是它的
  digest（「2026-09-01 · 620f4c4f08ec」）。已選擇的檔案在選單下方有一行事實：它的產品、版本如何得知與取得方式
  （「hp.obo · release declared · Downloaded」、「genes_to_phenotype.txt · release asked · Downloaded」；K01 之前的
  收據不記錄產品，為「Release read now · From the import folder」）。收據沒有記錄版本的 Disease annotations
  檔案，表單會現在讀取它的 `#hpo-version:`，每次讀取保存處只讀一次，只讀檔案的前 64 KiB（前 64 行），絕不寫入。
  **HPO 三者那一行**在選好 HPO 檔案與一個註解檔後出現在選單下方：「● One HPO release: 2026-09-01」（有值是現在
  讀出時，後面加上「 (read now)」）、「▲ The disease annotations were made with HPO 2026-08-01 (read now); the
  ontology is 2026-09-01」（gene annotations 亦同，「(asked)」）、「○ Gene annotations: release not known」、
  「○ HPO: release not known」；系統拒絕的讀取以它的類別與步驟說明（「○ Disease annotations: release not known
  (permission to read it is denied). Ask the administrator to check the file's permissions, then try again.」）。
  不一致的三者只說明，絕不拒絕：Build workspace 仍可使用，建置會記錄判定（§4.12）。**Match the HPO release**（僅限
  操作者）是三者下方的連結：每個註解檔選單選取與 HPO 檔案同一版本的唯一就緒檔案（現在讀出的版本也算）；沒有或
  有多個時，選單保持原樣，下方那一行說明（「○ No Gene annotations file of HPO 2026-06-01 is ready.」、「○ 2
  Disease annotations files of HPO 2026-09-01 are ready: choose one.」）。它在「○ Choose an HPO file first.」旁
  變暗；HPO 檔案的版本未知時，在三者的「○ HPO: release not known」旁變暗（還沒選註解檔時為「○ The HPO file's
  release is not known.」）。唯讀的瀏覽器看到「🔒 Match the HPO release」，旁邊有「Operator controls only」。
- *2026-12-21（KG K01 第二部分修正第 1 輪；同上）：* 版本需現在讀取、而系統拒絕該讀取的檔案，在選單中顯示「Not known
  · <12 位十六進位>」（原本顯示它宣告的版本），**Match the HPO release** 不為該角色選任何檔案（該檔案可能就是那個
  版本），並說明原因：「○ No Disease annotations file is picked: the release of f2bf58b7d587 is not known
  (permission to read it is denied). Ask the administrator to check the file's permissions, then try again.」
  （原本不說一句就選了另一個檔案）。
- *2026-12-21（KG K01 第二部分修正第 2 輪；同上）：* 收據不一致的已選檔案，在三者那一行也是警告，與它的選單下方
  相同：「▲ Gene annotations: receipts disagree, release 2026-06-01 and release 2026-08-01」（原本為「○ Gene
  annotations: release not known」）；HPO 檔案則為「▲ HPO: receipts disagree, …」，Match the HPO release 在它旁邊
  變暗。
- **Build workspace** 以所選檔案的確切 digest 啟動 runner 的建置資料工作（§4.5：再次檢查、暫存、整體檢查、以沒有
  任何東西佔用的名稱發布）。細節的位置接著顯示它的階段（Check the form、Load MONDO、Load HPO、Read the
  annotations、Build the graph、Write the files、Check the workspace、Publish）、「It runs on the server: leaving
  or refreshing this page does not stop it. Nothing is listed until it is checked and published.」、它由什麼建置
  （名稱、UTC 開始時間、每個角色的版本與 digest、樣本）以及 **Cancel build**（「Removes its unfinished files.
  Nothing is published.」）。期間在清單中選取的 workspace 會顯示它的細節，「○ A workspace build is running. Show
  it ›」可把建置帶回來。
- **已發布**：這個分頁啟動或正在看的建置會選取它的新 workspace，細節以「● New: your build published it.」開頭；
  接著 **Use for training ›** 在這個分頁的 Training run bar 中選取它，伺服器上什麼都不改變。**未建置**：「✕ Not
  built: <原因的第一句>.」，接著「Nothing was published. The form keeps its values: change what the reason names,
  then build again.」，到達的階段、完整原因與工作在「Details ›」之後，並有 **Build again**。樣本數必須涵蓋每一個
  分配到的疾病，而這要在圖建好後才知道（§4.5）：示範資料的樣本數無法涵蓋由官方來源建置的圖。被取消或中斷的建置
  以灰色顯示，附「Nothing was published.」。
- New workspace… 與 Build workspace 需要 workspaces 資料夾與 source files folder（「Needs a workspaces folder」、
  「Needs a source files folder」），並在來源下載執行時等待。
- **Build from these sources…**（*2026-12-21，KG K01 第二部分，BACKLOG 123；同上；僅限操作者*）位於 workspace
  的 **Sources (4)** 末尾。它以該 workspace 資料集紀錄所指名的四個檔案（依 digest）打開 New workspace…（沒有名稱，
  樣本為預設值），並把焦點放在 Name；接著 Build workspace 與任何建置一樣建置它們（§4.5：`--sources-dir` 與
  `--source`），並照舊等待資料槽位。四個檔案都是這裡的就緒檔案時才可使用；否則它會變暗，那一行逐一以角色與
  digest 說明是哪些檔案以及原因：「Not kept here: Gene annotations 64a4eda1bc53. Get it again, or import its
  package.」（多個時為「Get them again」）、「Not ready to build here: HPO 620f4c4f08ec. Sources says why.」、
  「Cannot be read: Gene annotations 64a4eda1bc53.」（此時那一行標為 ✕，其他情況為 ○；類別與管理員的步驟是表格
  上方那一行），沒有 source files folder 時則為「Needs a source files folder」。紀錄沒有指名四個檔案的 workspace
  （合成的建置）沒有它。唯讀的瀏覽器看到「🔒 Build from these sources…」，旁邊有「Operator controls only」。
  **建置時記錄的版本：**在 Sources (4) 中，這個保存處已不再保存的 Disease 或 Gene annotations 檔案，顯示其建置所
  記錄的版本（§4.12）：「2026-09-02, recorded at build」、由套件帶來的 workspace 為「…, recorded where it was
  built」，或「○ Built from files named by path: no receipt」；K01 之前建置的 workspace 維持「○ Unknown」。已保存
  檔案在 Sources (4) 中的 Version 仍是它宣告的版本，而不是它所屬的版本（release）；Sources 與 New workspace… 顯示的是所屬版本。
- *2026-12-21（KG K01 第二部分修正第 1 輪，BACKLOG 123；同上），更正前兩句：* workspace 的 **Sources (4)** 中的
  Version 是建置該 workspace 時每個檔案所屬的版本，依其建置紀錄所記，不論這個保存處是否仍保存該檔案，用詞與 Sources
  相同：「2026-09-01」、「2026-09-01 (asked)」、「2026-11-03 (read now)」；這個保存處已不再保存的檔案後面加上
  「, recorded at build」（「2026-09-01, recorded at build」，原本顯示檔案宣告的版本「2026-09-02」），由套件帶來的
  workspace 不論是否保存都加上「, recorded where it was built」（因此在建置處由 Get 指定的版本，也會在匯入的伺服器上
  顯示）。K01 之前建置的 workspace 照舊（已保存的檔案為它宣告的版本，未保存的註解檔為「○ Unknown」）。這一欄的 ⓘ
  是它自己的：「The release each file had at
  build, else the version it declares.」（原本是 Sources 的說明）。
- *2026-12-21（KG K01 第二部分修正第 2 輪，BACKLOG 123；同上），更正前一句：* 這個讀法適用於 K01 建置的每個
  workspace，不論它的檔案如何指名、收據記錄了什麼：HPO 與兩個註解檔讀取建置所記錄的 HPO 三者（§4.12：它解析出的
  版本，或所指定的版本），因此以路徑旗標建置的 workspace，其 disease annotations 不論是否保存都顯示「2026-09-01」，
  以 K01 之前的收據建置的則顯示建置解析出的版本（以 HPO 2026-08-01 製作的註解為「2026-08-01」），兩者原本都顯示
  檔案宣告的版本（「2026-09-02」）。以路徑指名而這裡未保存的檔案，先顯示它的版本，再顯示「○ Built from files named
  by path: no receipt」；以路徑指名的 MONDO 照舊顯示它宣告的版本。
- *2026-12-21（KG K01 第二部分修正第 3 輪，BACKLOG 123；同上），更正前面最後一句：* K01 建置的 workspace 中，建置
  紀錄未記錄其版本（MONDO，以及以路徑指名或由建置自行找到的 gene annotations 檔）而這個保存處保存的檔案，顯示方式
  與 Sources 相同（「2026-11-03 (read now)」、「2026-09-01 (asked)」），原本顯示它宣告的版本（「2026-11-03」、
  「○ Not declared」）。K01 之前保存的 disease annotations 檔，在 Sources 仍顯示它宣告的版本（「2026-09-02」，即它的
  `#version:`；Sources 的清單不讀取檔案），而建置表單、建置紀錄與 Workspaces 顯示製作它所用的 HPO 版本
  （「2026-08-01」）。
- *2026-12-21（KG K01 第二部分修正第 4 輪，BACKLOG 123；同上），更正前一項：* Workspaces 的 Version 只讀取建置紀錄。
  K01 建置的 workspace 中，紀錄未記錄其版本而這個保存處保存的檔案，先說明這一點，再顯示本伺服器目前的收據：「○ Not
  recorded at build · kept here as 2026-09-01 (asked)」（以路徑指名或由建置自行找到的 gene annotations 檔；保存處也
  不知道版本時為「kept here, not declared」），不再只顯示保存處的值。以路徑指名或自行找到的 MONDO，顯示其資料集紀錄
  所記錄的宣告版本所對應的版本（「2026-11-03」；這個保存處不再保存時加上「, recorded at build」）。在 Sources 中，
  檔案宣告、但版本規則不視為版本的值顯示為「Declares 2026-09-02」（K01 之前保存的 disease annotations 檔；其細節
  顯示「…; not read as a release」），不再當成版本顯示；建置表單仍以製作它所用的 HPO 版本（「2026-08-01」）列出該
  檔案。K01 之前建置的 workspace 顯示方式不變。

**Evaluation data。** 「Data versions (N) · in the results registry」：**Workspace** 選單（頁面的 workspace）與其
資料集指紋、「The versions mapped against its graph: Test measures a model on one of them.」，以及 registry 中對應
到該圖的版本表格：Version、Kind（Supplied cohort version、Generated split、KG edge set）、Role、Size 與 Imported
(UTC)。所選版本的細節給出以其自身單位表示的計數、版本指紋（附 Copy）、它對應的圖、匯入時間與它的資料接受的量測；
它的主要動作 **Open in Test ›** 會打開 Test，並選好該 workspace 與版本。

- **Import version…** 在細節的位置打開「Import a version · into the results registry」表單：即
  `scripts/import_cohort.py`（§4.9）的匯入，涵蓋三種版本。**Kind**；supplied cohort 有 **Case file**
  選單（匯入資料夾的 `*.json` 檔；2026-12-02 之前還有 This computer，已隨瀏覽器上傳退役）；
  KG 邊集合以 **Run** → **Checkpoint** 選 checkpoint（操作者的清單；workspace 中沒有 checkpoint 時它變暗，
  「Train a base on Research › Training first」，Preview 也隨之變暗）；**Role**（supplied cohort 宣告的用途，可輸入
  或選擇；KG 邊集合是它在切分中的部分；generated split 是 workspace 的切分，絕不是 `test`）；**Lost terms**（keep
  case 為預設，或 exclude case；supplied cohort 才有）；**Version label**（「A new label. The registry never
  replaces one.」；generated split 與 KG 邊集合會預先填入，例如 `demo-val`）。**Preview** 在服務中以 CPU 執行，不寫
  入任何東西：計數、排除原因及其數量、無法對應的術語，以及版本所綁定的內容；案例 id 不會送到瀏覽器（被拒絕的來源
  以案例索引列出，最多 10 個問題；命令列預覽會列出案例 id）。**Import** 重新讀取每一項輸入，並以畫面上的 preview
  id 提交；若種類、results registry、workspace、案例檔、checkpoint、role、規則或 label 自預覽後有變，或內容有變，
  就拒絕且不寫入任何東西。預覽後改過的表單會在預覽上方以 ▲ 說明，Import 變暗，旁邊寫「Preview again first.」。
  整個伺服器一次只執行一個 Preview 或 Import。Import 之後清單會重新讀取，並選好新版本。*（2026-12-02：案例檔
  不再來自瀏覽器。已退役的接收端留在 results registry 的 `.incoming/` 中的案例檔，滿一天後於服務啟動時移除，
  BACKLOG 79 (e)。）*
- Import version… 會變暗，旁邊寫「Needs a results registry」或「Needs a workspaces folder」。KG 邊集合的匯入與命令
  列一樣在請求內執行：在示範 workspace 上量測為預覽 0.54 秒、匯入 0.05 秒，尚未在由官方來源建置的圖上量測（BACKLOG 81）。
- **從 Test 來**：Research › Evaluate › Test 的 **Import a version…** 會在 Test 的 workspace 上打開這個檢視；之後
  **Back to Test ›** 把版本帶回 Test，Test 保留它原本的 checkpoint。

**唯讀的瀏覽器**看得到每個清單、細節與工作；上述每個控制項都以鎖頭變暗，旁邊有「Operator controls only」，它會
打開 D8 的原因。匯入資料夾不會列出（它屬於病患層級），不繪出 Check，匯入表單也不會打開。

**沒有任何檔案來自瀏覽器**（2026-12-02；擁有者 2026-12-01 的規則：客戶端能看到的只是 WebUI 介面，所有資料與
模型都只存在於伺服器上，客戶僅可以操控伺服器下載、管理資料集並建立訓練集、推理模型）。服務沒有任何接收檔案的
路由：瀏覽器接收端 `POST /api/v1/uploads/{kind}`（2026-11-29 至 2026-12-02）已退役，回應 404；Gradio
自己的上傳路由仍被拒絕（§4.10）。資料集的檔案來自匯入資料夾（伺服器上的資料夾，§4.12）或伺服器自己的下載；模型在
伺服器上訓練、匯入與服務。較舊的上傳寫下的收據（method `upload`）照舊讀取，顯示「From this computer」，其檔案仍可
使用。服務啟動時，接收端留下的東西（它自己在生效中的 source files folder 與 results registry 的 `.incoming/up-*`
項目，以及啟動套用其中任一項的待套用變更之前生效的那兩個資料夾中的同樣項目，滿一天以上者）會被移除，其他都不動：工作的暫存、任何其他名稱與連結的目標都保留。`scripts/acquire_sources.py`
拒絕 source files folder 自己 `.incoming/` 中的路徑（「… is not a source: place it in the import folder」），
它的 `--name` 也已移除。有匯入正把版本寫入 results registry 時，對它的 Apply 會等待（§4.12）。

### 套件：把 workspace 或模型帶到另一台伺服器（套件這一輪，2026-12-02）

*建置於 `wt/pk-q`，尚未外部審查、驗收或合併；尚未在 GB10 上、也尚未在真正的 FAT 或 exFAT 隨身碟上執行。設計與其
實作偏差：`docs/working/packages/SPEC.md`。*
*2026-12-06：Codex 已在 `aadf4a8` 審查；其發現已修正，擁有者也已決定未決事項（D1 至 D5，SPEC I.13），如下。尚未
再次審查、驗收或合併。*

套件是伺服器寫入 **Transfer folder**、或從中讀取的一個資料夾（§4.12 的 `SHEPHERD_TRANSFER_DIR`，在 Settings ›
Data locations 設定，通常是 USB 隨身碟的資料夾）。它永遠不經過瀏覽器。表單以隨身碟的名稱、資料夾自己的名稱與可用
空間稱呼這個資料夾（「Drive STICK, folder shepherd · 31.2 GB free」），從不顯示路徑；操作者在 Settings › Data
locations（這個資料夾唯一的設定處）讀到它的完整路徑，套件的 ⓘ 也這樣說明（唯讀檢視者在那裡看到「Set (path
hidden)」；擁有者 2026-12-06 的 D2）。每次匯出與匯入都是一個資料
工作（在 job runner 的資料槽位上，與 Get 或建置相同，一次一個資料工作，與 GPU 工作並行）：離開或重新整理頁面不會
停止它，**Cancel export** 或 **Cancel import** 會移除它未完成的檔案，匯出結束時會說下一步（「Eject the drive on
the server's desktop before unplugging it.」，然後「On the other server: Datasets › Import package…」）。

- **Datasets › Workspaces › Export…**（所選 workspace 的細節）：workspace 本身；勾選 **Include the source
  files** 時連同它的來源檔案。不會放入任何評估資料或病患資料。*2026-12-20（BACKLOG 122，N3 修正第 3 輪）：*
  保存著的來源檔案本身的讀取被系統拒絕時（它的收據讀取、它所在資料夾的列出或檢查、檔案的檢查），勾選框變暗，
  並以 Datasets › Sources 的說法說明這個拒絕（"✕ HPO: the receipt … cannot be read (the system could not read
  it). Ask the administrator to check the service log for the cause, then try again."，資料夾寫成
  "<sources>"），Models 的匯出也一樣；勾選來源檔案的匯出以同樣的說明被拒絕。之前顯示「○ Not all 4 are kept
  here: HPO.」，把人引向同樣會被拒絕的 Get。那個檔案所在資料夾的檢查被拒絕時，Export… 不再無法開啟（之前系統的
  錯誤直接從匯出的規劃中拋出）：不帶來源檔案的匯出照常進行。*2026-12-20（BACKLOG 122，N3 修正第 4 輪）：*
  系統拒絕讀取 workspace 的 dataset record 或它的 split_manifest.json 時也一樣，以那次讀取的說法說明（"✕
  <workspaces>/…/kg.provenance.json could not be read (the server has too many open files), so whether it is
  the record … binds cannot be established (unverifiable). Ask the administrator to check the open-file
  limit, then try again."），Models 的匯出也一樣；之前顯示「○ It names no source files.」，但那份紀錄其實
  有列出來源檔案。*2026-12-20（BACKLOG 122，N3 修正第 5 輪）：* 匯出工作複製這台伺服器上的檔案
  （保存著的來源檔案、workspace 的檔案、run 的 checkpoint）時，若系統拒絕開啟或讀取它，會在複製階段依原因說明，
  並只給管理員的下一步（"✕ Not exported: sources/hp.obo could not be read on this server (permission to read it
  is denied). No package was written. Ask the administrator to check the file's permissions, then try
  again."），Models 的匯出也一樣；之前顯示系統的文字（「✕ Not exported: Permission denied.」），且什麼都沒有記錄。
  工作檢查時讀取被拒絕的保存來源檔案也只給這個下一步，不再接著顯示「Get that source again in Datasets ›
  Sources, then export again.」。*2026-12-20（BACKLOG 122，N3 修正第 6 輪）：* 工作自己檢查 workspace 時，
  若系統拒絕讀取它的 split_manifest.json 或 dataset record，也一樣依原因說明並只給管理員的下一步（"✕ Not
  exported: split_manifest.json in this workspace could not be read on this server (permission to read it is
  denied). No package was written. Ask the administrator to check the file's permissions, then try
  again."）；之前顯示「this workspace does not pass its own checks」並附上「Rebuild the workspace, then export
  again.」，但重建無法解決被拒絕的讀取。
- **Models › Export with its workspace…**（所選模型）：模型的 run 一律連同它的 workspace，以及兩個勾選框：
  - **Include the runs it was trained from**，預設勾選。取消勾選時，那些 run 留在這裡，只以 lineage 的形式隨行：
    「Left out: the other server cannot fine-tune, continue or branch from them.」；模型的 best weights 在其中
    一個 run 時，還有「Continuing this model will be refused there: its best weights, <file> in <run>, stay
    here.」（允許，擁有者 2026-12-06 的 D3：另一台伺服器上的 Continue 依該檔案的名稱與摘要被拒絕，絕不改用其他
    權重）。它的「Details ›」逐一列出另一台伺服器上的接續操作：Continue 被拒絕，絕不改用其他權重；Branch 不受
    影響；模型是 base 時 Fine-tune 也不受影響（fine-tune 過的模型在任何伺服器上都不能當 Fine-tune 的父模型）。
    匯入的預覽也說出同一個檔案與 run：「Continuing this model will be refused here: its best weights, <file>
    in <run>, are not here.」
  - **Include its test results and test data**，預設不勾選（「They stay on this server.」）。勾選時，套件所帶
    每個 checkpoint 保留的測試結果，連同測量它們的資料版本一起帶走，且勾選框下方顯示**責任說明**：「▲ Its
    processed test data may hold case-level information. Keeping it safe is the hospital's and your
    responsibility.」。所提供資料版本的原始病例來源檔永遠不會帶走，但這不表示測試資料已匿名化或去識別化
    （擁有者 2026-12-06 的 D4）。這裡沒有可用的 results registry 時，勾選框變暗且不勾選。評估資料不會以其他
    任何方式進入套件。
- **Datasets › Workspaces › Import package…**（清單的頁尾）列出 Transfer folder 中的套件及其狀態（Complete、
  Incomplete、Not readable、Newer format），判斷時不打開它們的檔案；選擇一個即可預覽它在這裡會加入什麼，按下
  **Import package** 之前不會複製任何東西。套件帶有測試結果時，勾選框 **Add its test results and test data** 預設
  不勾選（擁有者 2026-12-06 的 D1：接收模型不等於接收它的測試資料）。勾選框下方第一行說明它目前的作用。不勾選
  時：「○ Left out: the model is imported without them.」；勾選時，它們會加入這裡的 results registry，並顯示同樣的
  責任說明（「… Keeping it safe here is the hospital's and your responsibility.」）；這裡沒有可用的 registry 或空間
  不足時，它們會 ▲ 不被加入，其餘照常匯入。在這一行之下，表單說明數量，並列出勾選後會加入什麼：**Data
  versions**，要加入的資料版本名稱；**Test results**，每個結果列在它的模型（run 與檔案）之下，附上資料版本與測量
  時間，前四個列出，其餘在「Details ›」後。*（2026-12-07，Codex 對 `36c4f4d` 的複查：勾選框的說明行現在排在最前，
  數量與名稱接在後面；頁尾的環境警告讓表單空間較少時，勾選框與它的作用仍一起被讀到，其餘內容在表單中捲動閱讀。
  不勾選時，數量不帶動詞（「Left out」之下不寫「to add」）；若每個結果都因各自的原因無法在這裡加入，勾選後框下第一行就是說明這件事
  的 ▲ 行，原因在「Details ›」後。）*
  匯入在複製任何
  東西之前，先依套件記錄雜湊它列出的每個檔案，並以伺服器既有的讀取器檢查它要加入的內容（workspace 的指紋、每個
  checkpoint、每個來源檔案對照 workspace 的 dataset record、每個測試結果以 registry 自己的讀取器）。**只要有一個
  檔案不符，整個匯入就失敗**，指出是哪個檔案與哪項檢查（「… was damaged on the way.」），且什麼都不加入；只有這台
  伺服器無法保留、但完好無損的來源檔案會 ▲ 被略過。同名但不是同一個 run 的 run 會讓匯入停止；不會改名或取代任何
  東西。*2026-12-20（BACKLOG 122，N3 修正第 3 輪）：* 套件中的某個來源檔案這台伺服器保存著、但它的讀取被系統
  拒絕時，**Source files** 不再把它算成「to add」（匯入無法在那份副本旁加入它）：數量之後以保存處的說法說明，
  例如 "✕ HPO: <sources>/hpo/… cannot be listed (…). Ask the administrator …"。*2026-12-20（BACKLOG 122，N3
  修正第 4 輪）：* 匯入本身也以同樣方式說明這樣的檔案：不再嘗試加入它，匯入結束時顯示 "✕ HPO: <保存處的說法>"，
  而不是「▲ 1 source file was not kept.」，工作的輸出行是 "HPO: not added. …"。之前若伺服器無法搜尋某個角色
  的資料夾，匯入會嘗試加入那個檔案，並顯示「HPO: not kept. The file could not be kept (Permission
  denied).」。*2026-12-20（BACKLOG 122，N3 修正第 5 輪）：* 匯入的說明沒有涵蓋的系統失敗，會依原因並附上
  管理員的下一步說明（"✕ Not imported: a file of this import could not be read or written (the server has too
  many open files). … Ask the administrator to check the open-file limit, then try again."），不再顯示系統的
  文字（之前輸出「Not imported: <系統的文字>.」）；無法放入的 run、系統拒絕其步驟的結果 registry（▲ 那一行的
  「Details ›」之後是 "the results registry cannot be used: this job's folder in it could not be made
  (permission to create it is denied). Ask the administrator …"），以及讀取被拒絕的套件 gene fixture 也都一樣。
  *2026-12-20（BACKLOG 122，N3 修正第 6 輪）：* 伺服器無法判斷套件的資料集是否已在這裡時，不再把它當成新的資料集
  提供：系統拒絕列出 workspaces 資料夾，或拒絕讀取某個 workspace 的 split_manifest.json 時，表單在清單下方說明
  （"Whether this package's dataset is here already cannot be known: <被拒絕的讀取與其原因>. Ask the
  administrator …"），停用的 Import package 旁顯示「The package cannot be previewed now.」，匯入也以同樣的
  文字被拒絕。之前會提供新的 workspace（「A workspace named … holds another dataset here. Choose a new
  name.」），以另一個名稱匯入時就會產生同一個資料集的第二份副本。匯入到這裡的某個 workspace 時，若系統拒絕讀取
  它的 split_manifest.json 或 dataset record，會依原因並附上管理員的下一步說明那次讀取；之前顯示「does not pass
  its own checks」且沒有任何下一步。
- **匯入之後**，Models › By family 會畫出模型完整的 lineage：在這台伺服器上的 run 亮起且可選；套件沒有帶來的 run
  顯示為灰色「Not on this server」，任何清單、選單或工作都不會提供它們。匯入加入的每個測試結果，在 Models ›
  Results 與 Compare、Test 頁面以及每筆紀錄的區塊中顯示 **「Measured on another server · package <name>」**，並在
  模型清單與 Diagnosis 卡片中分開計數；loaded-model 路由以 `where_measured` 說明。這樣的結果是匯出端伺服器的
  聲明，經過一致性檢查，但不會在這裡重新測量。
- **Results registry 的 Apply** 會等待資料工作（§4.12 的日期註記）：加入測試結果的匯入會寫入 registry。

**回滾到較舊的槽位**（沒有套件程式的建置，即 R12 的 head 或更早）：沒有套件程式的伺服器不讀取任何套件，它的
Datasets 與 Models 也不提供以上任何功能。匯入所發布的資料版本與報告是一般的 registry 檔案，照常讀取，但**在較新槽位
上匯入的結果，在較舊槽位上會被讀成在這裡測量**（它的 report store 掃描只讀 `report.json`；標記存在旁邊的
`imported.json` 中，較舊的掃描會忽略它）。匯入所登記的 ledger 紀錄照一般登記讀取，種類為 `imported` 的使用紀錄
顯示為「imported」。再前滾回來時，「Measured on another server」會再次出現：沒有任何東西被改寫。

### Research › Prepare › Training

Training Console 現在是分成三部分的一個頁面：上方橫跨整頁的 run bar、左側下一次 run 的參數
（或取而代之的 Continue… 抽屜），以及右側的 run 檢視。訓練的執行方式沒有改變；改變的是頁面
選擇資料集與顯示 run 的方式。

**run bar** 永遠不捲動：

- **Dataset**：伺服器的 workspace 清單，與 Datasets 的相同；每個選項就是 workspace 的名稱
  （無法訓練的另附原因），它的身分只由 Dataset 與 Run name 下方的資料行說一次（只有整個 bar 排成
  一行時才在選單旁，見下文）。選擇一個時會讀取它的 manifest 與紀錄，那一行顯示建置時間、資料集指紋（Copy 會複製完整的 64 個）、`synthetic`、紀錄是否通過驗證，以及
  **Details ›**（指紋、建置時間、來源、數量與種子，每列一項，manifest 的檔案與各自的 digest，
  **All datasets ›**）。頁面打開時選的是 Datasets 的 **Use for training ›** 所選的 workspace，
  否則是這個分頁先前的選擇，否則是執行中工作的，否則是 serving 讀取的那一個（它可訓練時），
  否則是第一個可訓練的。訓練工作執行期間，選單會停用並顯示該工作的資料集：「in use by the
  running job」。
- **狀態標籤**：`Idle`、`Starting`、`RUNNING · epoch 12/100`、`Stopping`、`Completed`、
  `Stopped`（灰色）或 `FAILED`（紅色），最多一個 " · "：狀態與進行到哪裡；其後以較淡的字顯示
  epoch 執行中的 batch 與工作已執行的時間（「batch 340/812, 00:14:32 elapsed」）。它的標記是儀表板
  共用的狀態標記，形狀與文字搭配顏色：閒置或停止時是灰色 ○，只有工作執行中才是藍色的轉圈，
  啟動或停止中是 ■，完成是綠色 ●，只有失敗才是紅色 ✕。失敗或停止的 run 永遠不會是綠色。閒置是
  正常狀態，所以它的狀態標籤是一般的淡色文字，不是膠囊。不論 run 檢視顯示哪個 run，狀態標籤永遠
  是訓練工作的。*2026-12-17（BACKLOG 117，GB10 實機驗收報告）：* 工作執行中，epoch 是正在進行的那一輪，
  取自該工作的進度檔（之前顯示的是最後完成的一輪，跑第 3 輪時顯示「RUNNING · epoch 2/100」）；進度檔
  暫時不存在或讀到半份時，沿用該工作上一次的有效讀數，狀態標籤不會退回 Starting。run 以停止或失敗結束後，
  狀態標籤說的是已完成幾輪，不推測在哪一輪結束：「Stopped · 2 of 100 epochs completed」、「FAILED · 2 of
  100 epochs completed」（第 3 輪中途失敗的 run 之前顯示「FAILED · epoch 2 of 100」），沒有完成紀錄時只顯示
  「FAILED」。狀態標籤旁的細進度條計算已完成的工作：進行中那一輪之前的輪數，加上該輪已完成的 batch，
  所以只有一輪的工作從 0 % 開始，不會一開始就滿格；進度條的寬度與螢幕閱讀器讀到的數值是同一個數字。
  *2026-12-17（BACKLOG 117，修正第 1 輪）：* 一輪要做完才算整輪：該輪最後一個 batch 要等該輪結束
  （之後還有驗證）才計入，所以只有最後一輪記錄完成後進度條才顯示 100，不會因四捨五入而顯示 100
  （之前在最後一輪驗證時，以及 99.95 % 以上時，就顯示 100）。
  *2026-12-18（BACKLOG 117，Codex 複審 R1）：* 已結束 run 的完成輪數取自它的訓練歷史，沒有歷史時取自
  它自己的 `last.pt`；歷史已不存在、只留下較早存檔（例如第 2 輪存的 `best.pt`）的 run 沒有完成輪數，
  只顯示「FAILED」，不會把那個存檔的輪數當成整個工作的完成數（之前完成 4 輪的 run 會顯示「FAILED · 2
  of 100 epochs completed」）。
- **Run name**，在 Dataset 旁邊。自 2026-11-24 起，bar 分為兩組：要設定的（Dataset 與 Run name，
  其下是資料行）與要執行的（Start、Continue… 與 Stop，其下是工作的狀態）。只有資料行是資料集的身分、
  動作旁沒有任何說明，而且這一列放得下時（例如選了資料集的 1850 × 960），它才排成一行；較窄時，兩組
  整組移動。**沒有選擇資料集時**，資料行以共用通知的形式說明原因，整個畫面只說一次，附下一步與
  **Details ›**：第一次使用時是「○ No workspaces folder is set. Training needs one. Choose one in
  Settings › Data locations」（GPU 鎖的各列在它的 Details 中），資料夾中沒有列出任何資料集時是「The
  server lists no dataset yet.」與「Build one on the server with a command in Datasets ›」，已列出資料集
  但尚未選擇時是「Choose a dataset to start.」；Start 與 Continue… 會變暗，旁邊不另加說明（那一行指名
  它們，螢幕閱讀器也把它讀作它們的說明）。**動作本身的原因**是動作旁的一個短語：對唯讀瀏覽器是
  「Operator controls only」（它會打開 D8 的原因），另一個工作或本服務的 CUDA 推論占用 GPU 時是「GPU in
  use」（它會打開 GPU chip 的原因；測試執行時其後有 **Open Test ›**），或「GPU lock not usable」；無論
  哪種情況，job runner 都會自己拒絕啟動。訓練工作執行中或停止中時，動作下方的工作狀態就是 Start 與
  Continue… 變暗的原因。沒有任何東西變暗時，沒有短語。
- **Start、Continue…、Stop。** Stop 只在訓練工作執行中或停止中才畫出。它會先詢問：「Stop training now? The job stops. The
  checkpoints it has saved are kept and progress not yet saved is lost; if it has saved none
  yet, this run cannot be continued. Once it has stopped, the page says where it can be
  continued from.」，按鈕為 **■ Stop training** 與 **Keep training**。詢問不提任何 epoch：
  詢問開著時工作仍在訓練，提問當下讀到的 epoch 到回答時已經過時；停止後，通知會說明停止留下的
  checkpoint。這個詢問屬於提出它時正在執行的
  工作：若該工作在你回答前結束，詢問就會關閉，之後啟動的工作不會顯示它；對已不是目前執行中的
  工作按下 **■ Stop training** 不會停止任何東西（「Not stopped: …; click Stop again」）。run bar 的
  通知與 Fine-tune 的一樣，拒絕以紅色 ✕ 開頭（「Not started: …」、「Not stopped: …」），一般狀態則是
  不加標記的文字（「Stopped. …」、「Nothing to stop: …」、已自行結束的工作）。
- **Start 會送出 chip 顯示的資料集指紋**，job runner 在做任何事之前會再讀一次 manifest：若
  workspace 在這段時間內重建過，什麼都不會寫入或啟動，頁面會顯示「Not started: The dataset
  changed since it was shown; select it again. Its split_manifest.json holds … now (shown: …).
  Nothing was started.」。API 以選用的查詢參數
  提供同樣的檢查，`POST /api/v1/training/start?expected_dataset_fingerprint=<64 個十六進位數字>`：
  manifest 不同時以 409 拒絕，不是 64 個小寫十六進位數字的值在到達服務之前就以 422 拒絕；沒有
  這個參數時與以前一樣不做檢查。**訓練行程會在它自己讀取 manifest 時再檢查一次**
  （`train_model.py --expect-dataset-sha256`，自 8242b47 的審查起），所以在 runner 檢查之後才重新
  發布的 workspace 也會在那裡被拒絕，在讀取圖譜與樣本之前：這次執行會失敗，輸出中有
  `train_model: refused: The dataset changed since it was shown; select it again. …`，結束碼 1，
  不建立 run 目錄。這兩處檢查都由 manifest 讀取器自己在解碼檔案之前完成（於根因修正輪實作），
  訓練行程在這之前不檢查 workspace 的任何東西，所以已無法解析或已不存在的 manifest（連整個
  workspace 都不在了也一樣）也以同樣的文字拒絕；正是所顯示的那份、但現在讀不了的 manifest，
  則以讀不了為由拒絕。
- **經由 HTTP，`POST /api/v1/training/start` 就是這個表單的啟動**，接受命令列對 base 所接受
  的一切：嚴格的啟動。它接受這次執行（`data_dir`、`run_name`、`device`、`compile`、
  `resume_from`、`extend_epochs`、`extend_lr`、`learning_stage`）與新 base 會讀取的每一項設定：
  參考配方的 base 設定，以及 `split_seed`、`min_lr_ratio`、`amp_dtype`、
  `gradient_accumulation_steps`、`eval_every_n_epochs`、`save_top_k` 與 `model_spec`（以純資料
  表示的 spec），各項預設不設定，由配方、再由本版本的預設值補上，checkpoint 記錄各自的來源
  （`operator_set`、`reference_filled`、`build_defaults`）。每個值都經 field spec 的同一個檢查，
  與命令列和 job runner 的檢查相同、用同樣的文字：型別嚴格（`"5"` 不是數字，`1` 不是
  `true`），範圍取自 field spec，所以 `-1` 的 hop（「所有鄰居」）在這裡與命令列一樣合法。新的
  run 需要 `learning_stage` 為 `base`；有 `resume_from` 時可以不給 stage，給了就與 parent 的
  比對，所以 finetune 子模型也能在這裡續訓或延長（parent 的學習率降到 0 時用 `extend_lr`）。
  只有送出的欄位會到達服務，包括明確的 `null`，而且依 field spec 判斷：欄位沒有賦予 null
  任何意義時一律拒絕，用它的句子（`"task_loss_weight must be set."`：任務的 loss
  weight 與 sample size 不接受 null，要採用任務的參考值就不要送出），新 run 與續訓皆同；null
  是該欄位的合法值時（`early_stopping_patience`：關閉）會被接受，續訓時再像其他值一樣與
  parent 的比對；`resume_from`、`extend_epochs` 或 `extend_lr` 為 `null` 表示沒有給。POST
  /training/finetune 與 /training/branch 的 `settings` 也依同一規則判斷，在建立任何子模型或
  run 目錄之前回 422。新 run 不會讀取的設定一律拒絕，絕不忽略：scheduler 不是 `cosine` 時的
  `warmup_steps`（cosine 下 `0` 表示以十分之一的步數 warmup）、scheduler 為 `none` 時的
  `min_lr_ratio`、`use_amp` 關閉時的 `amp_dtype`；`onecycle` 需要大於 0 的 `min_lr_ratio`。
  續訓或延長不改變任何設定，所以這些規則從不拒絕它：以 parent 的值明確給出的設定與繼承的設定
  一樣保留。在沒有 CUDA 的裝置上要求混合精度仍會接受：checkpoint 分開記錄要求的精度與實際生效
  的精度。新 run 的 finetune stage、ShepherdGNN 設定（`conv_type`、`hidden_dim` 等）、finetune
  設定、任何它未定義的欄位，或 field spec 不接受的值，在到達服務之前以 422 拒絕；runner 拒絕的
  值或規則以 422 拒絕；parent 不允許的續訓以 409 拒絕，都在佔用 GPU 名額或建立 run 目錄之前。
  任務模型以 `POST /api/v1/training/finetune`
  啟動，與 Fine-tune 頁相同；它的 `settings` 接受每個所選任務都會讀取的設定，自 research
  comparison Stage 9b 起包括 `frozen_parts`（`graph_side`：凍結主幹的對照，見下文；即
  Fine-tune 頁的 Graph backbone：Frozen），以及只限單一任務、graph side 與 base 相同的
  `model_spec`。每個子模型的
  行程會對 base 檢查的項目，在任何子模型啟動之前就先檢查：spec、每個子模型的 hop 清單對 base
  的 encoder、明確給出的 `split_seed` 對 base 的。無效的設定（以上任一項、值或跨設定規則）與
  base 的啟動一樣以 422 回應；無法作為起點的 parent、顯示後已改變的 parent、已改變的資料集或
  忙碌的名額以 409 回應（自 ops-wiring 輪 A2 起）。命令列的 `--frozen-parts graph_side` 是同一個
  設定。分支一個 checkpoint 用 `POST /api/v1/training/branch`：`data_dir`、`branch_from`、
  `device`、`run_name` 與 `settings`（要改的設定，每個都須在 parent 的 stage 與任務的分支清單上）；
  `{}` 以 parent 的全部設定分支，從它的權重開始一個新 run、使用新的 optimizer（即命令列的
  `--branch-from`）。runner 的預覽與訓練行程以同樣的方式判斷：`settings` 中不是訓練設定的名稱、
  parent 的 stage 不讀取或分支保留的設定（freeze、split seed、model spec）、值或跨設定規則，以
  422 拒絕；無法分支的 parent（只有權重或沒有權重、本版本讀不了的紀錄或規則、混合精度無法像在
  parent 上那樣生效）、顯示後已變更的 parent
  （`expected_parent_sha256`）或忙碌的名額，以 409 拒絕。行程綁定預覽讀到的 parent，清單會顯示
  每個分支改了什麼。Training 頁經由同一個預覽與啟動分支（Continue 抽屜的 Branch，見下文）。
- 失敗的 run 的**錯誤橫幅**橫跨整頁，不論 run 檢視顯示哪個 run，它都是訓練工作的。標題以儀表板
  的狀態標記先說狀況（"✕ Training failed: Process exited with code 1"；PyG 退回較慢 kernel 的提醒
  是琥珀色的 "▲ PyG native extensions missing: …"），其下是 run 印出的最後一行錯誤（"Last error printed: TrainingDeviceUnavailable: --device auto
  requires CUDA, …"），對每個瀏覽器都與輸出一樣經過遮蔽（不顯示伺服器的絕對路徑；工作區根目錄內的路徑以它在其中的位置顯示，run 自己的日誌保留全文）。run 旁邊只在有日誌時說明日誌在哪裡（它的
  `logs/train_….json`），否則說明沒有日誌（在建立 run 目錄之前就被拒絕的 run 顯示 "no run
  directory, so no log"）。接著是輸出的最後幾行，放在「Last output (N lines)」之下：視窗高度至少 1000 px 時展開，較矮的視窗則收合成這一行，讓圖表保有空間（你展開或收合
  後，在橫幅顯示這次失敗的 run 時會保持；下一次失敗的 run 重新依視窗決定）；一次顯示四行，其餘在框內捲動（窄視窗中全部顯示）。Dismiss 會在這個
  瀏覽器分頁中隱藏橫幅。run bar 中的每則通知都把名稱與路徑當作文字顯示，不論 workspace 或 run
  名稱含有什麼字元。*2026-12-17（BACKLOG 117）：* 紀錄中有完成輪數時，標題會說明已完成幾輪：
  "✕ Training failed (2 of 100 epochs completed): Process exited with code 1"；第 3 輪中途失敗的
  run 之前顯示 "Training failed at epoch 2 of 100"。*2026-12-18（BACKLOG 117，Codex 複審 R1、R2）：*
  完成輪數依上面狀態標籤的規則（不會取自較早的 `best.pt`）。伺服器無法啟動訓練程序時，以一般文字說明
  原因與下一步，系統原本的錯誤文字只寫入服務日誌："✕ Training failed: The server has too many open
  files, so training did not start. Ask the administrator to check the open-file limit, then try
  again."；其他原因則是 "✕ Training failed: The server could not start the process for training.
  Ask the administrator to check the service log for the cause, then try again."（啟動的回覆在
  "Not started: " 之後說同樣的話）。之前顯示 "The training process could not be started: " 加上系統的
  文字（"[Errno 24] Too many open files"）。這種通知沒有 Details ›，因為程序沒有任何輸出。

**參數，「for the next base run」**：新 base 會讀取的每一項設定，每一欄都從不設定時 run 會採用的
值開始（參考 recipe 的值，`src/config/recipe.py` 的 BASE；recipe 未設定者則為本版本的預設值）。
Epochs、Learning rate、Batch size、Seed、Split seed 與 Device 直接顯示，其餘收在預設收合的
「More training settings」之下。只在另一項設定成立時才會被讀取的設定，只在適用時顯示：Warmup
steps 僅在 cosine scheduler 時、Final learning-rate ratio 僅在有 scheduler 時、Mixed precision
dtype 僅在 Mixed precision 開啟時。Early stopping patience 關閉時（參考值）顯示「off」，填入整數即
開啟。欄位的格式或單位寫在欄位下方（hop 清單以逗號分隔、「-1 takes all」，warmup 以 optimizer
steps 計，final learning-rate ratio 的「more than 0 with onecycle」）。旁邊是預設收合的「Model」：
架構（GATv2，本版本唯一實作的架構；有更多架構時才是選項）、參考 spec 的文字欄位以事實列出，以及可修改的 input、encoder 與 LP head 數值與開關。**上下堆疊時**（直立視窗，或橫向但
太窄、兩個面板無法並排的視窗），Parameters 標題旁的 **Hide** 與 **Show** 會收合與展開它們，一開始
的樣子由你在 ⚙ Settings › Display 選擇（自 2026-11-25 起）：**Shown**，預設，展開，頁面捲動；
**Folded**，收合；或 **Automatic**，除非收合能讓更多 run 的圖表進入第一個畫面，否則展開，在頁面
第一次的回應畫出後決定，之後只在視窗改變（大小或排列）時再決定，頁面顯示的內容改變（在「Viewing」
選另一個 run、開始一個 run）不會再決定。第一次決定前，圖表區在原位隱藏等待，最多幾秒；超過時就以
Parameters 當時的樣子顯示，之後才到的回應不再改變它，所以不會跳動。你自己按的 Hide 或 Show 會保持到頁面重新載入為止。並排時它們一律展開。**Start 送出你
動過的欄位**：你編輯過的欄位一定送出，即使等於參考值，並記錄為你的設定；清空欄位也算編輯（全選後按
Backspace 或 Delete、剪下、貼上：每一種編輯都算，即使清空後立刻按 Start），因此 run 需要值的欄位留空
會被拒絕（「Neighbours per hop needs at least 1 item(s).」、「Epochs must be set.」），什麼都不會啟動，而 Early stopping
patience 留空表示關閉（這裡唯一一個 field spec 賦予空值意義的設定）；沒動過的不送出，由 run 補上並記錄。改動任一 Model 欄位會送出整份 spec，並先檢查（spec 自己的規則，以及 Neighbours per hop 是否
符合其層數）。表單下方一行顯示「Set by you: Epochs 5 (reference 200)」或尚未設定任何值；超過三項時
只列出前三項、其餘計數，全部列在它的「Details ›」之下。這一行也指出 Start 會拒絕的值（「Not valid:
…」）：單一欄位的值，或跨設定規則拒絕的組合（onecycle 搭配 final learning-rate ratio 0）；你動過的
設定都無法送出時，它顯示「Set by you: nothing valid.」，不會說 run 將採用什麼值。
**Reset to reference** 把每一欄還原並清除你設定的內容。任務模型由 base 在 Research › Prepare › Fine-tune 訓練，其設定也以同樣
方式送出：你動過才送出，清空欄位也算，因此清空的任務設定（loss weight 或 sample size）會在 Start
旁被拒絕（「Task loss weight must be set.」），什麼都不會啟動；不動它，或按 Reset to
reference，就由任務的參考值補上。它提供每個所選任務的 run 都會讀取的設定（自 ops-wiring round B2 起）：顯示
**Epochs**、**Seed** 與 **Graph backbone**，其餘在「More settings」下；只選一個任務時，「Disease
settings」（任務名稱）下有該任務自己的設定（learning rate、sample size、loss weight 與 candidate
size），各自從該任務的參考值開始；選多個任務時，一行文字說明每個子模型採用自己任務的參考值。
**Neighbours per hop** 不論選幾個任務都提供，獨立一列，位在 Epochs、Seed 與 Graph backbone 之下：
不動它，每個子模型採用其任務的參考值；當該參考值不符合所選 base 的 encoder（例如 demo 的兩層
base）時，欄位旁顯示 start 自己的句子，Start 旁另有一個指向該欄位的提示，讓你設定符合的 hop list。
與 Training 表單相同的一行說明你設定了什麼；**Reset to reference** 把每一欄還原到所選任務的起始值
並清除你設定的內容（選多個任務時，每個子模型便再次採用自己任務的參考值）。base 的 split seed 與它的
configuration 是 base 摘要中的事實，不是欄位（完整的 spec 在其「Details ›」之下，與參考值不同的欄位
附上參考值）：finetune 在其 base 的 split 上訓練，並保留其 graph side。start 的拒絕（一個值，或 runner
對 base 的檢查）以 runner 的原話顯示在 Start 旁，每個設定以其欄位名稱稱呼；Start 會拒絕的值
（例如清空的任務設定）在編輯時也會顯示在 Start 旁：「▲ Start would refuse: Task loss weight must
be set.」（NEW-training-finetune-6）；按下 Start 後，同一行改為它的拒絕「✕ Not started: Task loss
weight must be set.」，旁邊不再多一則通知。表單夠寬時（部署視窗）分成兩欄：左邊是 base，右邊是子模型的
設定、Device 與 Run name，因此什麼都不展開時能完整顯示（B27-1）；工作面板的 **Stop** 只在本頁啟動的
子模型執行或停止中時才顯示（NEW-training-finetune-7），與 Training 的 run bar 相同。
*2026-12-17（BACKLOG 117，修正第 2 輪）：* 第一個子模型的程序無法啟動（被系統拒絕）時，工作卡顯示的是
這次啟動：第一個任務「✕ Failed」並附原因，其後的任務「○ Cancelled」；之前會把上一次啟動的子模型
（「● Completed」）和新的失敗工作放在一起顯示，直到下一次啟動。*2026-12-18（Codex 複審 R2）：*
程序無法啟動的子模型，其原因與失敗橫幅的文字相同（"The server has too many open files, so training
did not start. Ask the administrator …"），唯讀瀏覽器與操作者看到的都一樣，不會顯示系統的錯誤文字。
*2026-12-18（BACKLOG 117，R2 修正第 1 輪）：* 子模型在程序啟動前就被伺服器拒絕（設定檔無法開啟，或無法為它
命名 run 目錄）時也一樣，工作卡與 Start 的「Not started: 」之後都是這段文字；之前顯示 "Its configuration
could not be written ([Errno 24] Too many open files: '/tmp/…')"。系統的錯誤文字只寫入服務日誌。
*2026-12-18（BACKLOG 117，R2 修正第 2 輪）：* 子模型的設定檔無法寫入時也一樣（之前顯示 "Its configuration
could not be written (an unexpected error, written to the service log)."）；伺服器在 GPU 鎖本身的檢查就
拒絕啟動時（完全無法再開啟檔案時，這是第一個失敗的步驟）也一樣：training 或 Fine-tune 的啟動在
「Not started: 」之後說同樣的話（測試執行則在它啟動的通知中），已結束的子模型之後的子模型則以這段文字
顯示「✕ Refused」；之前顯示 "The GPU lock cannot be used: the GPU lock … cannot be checked ([Errno 24] …)"。
*2026-12-18（BACKLOG 117，R2 修正第 3 輪）：* 若原因不是開啟的檔案過多，這項檢查會說 "The server could not
check the GPU lock, so training did not start. Ask the administrator …"，因為並未嘗試啟動程序。在
2026-12-19 之前，工作區資料夾儲存在 Settings › Data locations 時並非如此：若在無法開啟任何檔案的當下需要
重新讀取已儲存的設定檔，最先失敗的是這次讀取，啟動會以 "The saved settings file … cannot be read (OSError:
Too many open files)" 被拒絕，直到檔案變更或服務重新啟動為止。*2026-12-19（BACKLOG 120）：* 現在這樣的
啟動也說同樣的話，之後的子模型以這段文字顯示「✕ Refused」，而下一次啟動會重新讀取檔案（測試執行會先檢查
報告的位置，以同一原因的文字與下一步說明這個位置無法檢查；修正第 1 輪）。*2026-12-20（BACKLOG 122，N3）：*
工作開始前其他可能被系統拒絕的步驟，也依同樣的原因分類、在各自實際失敗的步驟說明，對每位檢視者都絕不顯示系統的
原文：Fine-tune 啟動時讀取資料集的 split_manifest.json（"The dataset's split_manifest.json cannot be read now
(the server has too many open files). Ask the administrator to check the open-file limit, then try again.
Nothing was started."；之前顯示 "([Errno 24] Too many open files: '<路徑>')"，顯示了資料集指紋時則是
"(OSError)"）、測試執行啟動時載入檢查它的程式碼（"The server could not load the code that checks a test run
(…). …"；之前啟動直接失敗，頁面只顯示非預期錯誤）、列出報告存放處（"The report store … cannot be listed (…),
so …"）與建立結果資料夾，以及資料工作的紀錄（"A package export could not be recorded (…), so a restart could
not recover it. …"）或它的進度資料夾。連結無法解析的工作區、cohort.json 無法讀取的 cohort 版本，在每個清單與
啟動的拒絕訊息中也以同樣方式說明。*2026-12-20（BACKLOG 122，N3 修正第 3 輪）：* workspaces root 的列出（"the
workspaces root … cannot be listed (the server has too many open files). Ask the administrator to check the
open-file limit, then try again."；之前顯示 "(OSError: [Errno 24] Too many open files: …)"，在檔案描述元真的
耗盡時的 Datasets 頁面上也是如此）與工作區 dataset record 的讀取（"… could not be read (…), so whether it is
the record … binds cannot be established (unverifiable). Ask the administrator …"；之前在工作區清單與測試執行、
評估的拒絕訊息中顯示 "(OSError: …)"）也一樣。文字為 "(the server has too many open files)"、"(permission to <read、
write …> it is denied)" 或 "(the system could not <read、write …> it)"，接著是下一步：檢查開啟檔案數上限、
檔案的權限或服務日誌，然後再試一次。服務日誌記錄位置與例外；原因消除後，下一次啟動就能進行，不必修改任何
檔案，也不必重新啟動服務。內容無法讀取的檔案（不是 JSON 的 manifest）保留它自己的說明。
**Data Paths 與它的 Save Path 已移除**：workspace 由 run bar 選擇，儀表板不再
讀取或寫入伺服器工作目錄中的 `.shepherd_training_config.json`（留在那裡的檔案會被忽略；是否
提供「Save as the default dataset」是擁有者要決定的問題）。參數放不進視窗時（兩個收合區都收合時，
約 1850 × 960 放得下），參數在自己的欄內捲動；run bar 永遠不捲動，高度就是它各列的高度。run 檢視
分成三列：標題（Viewing 選單、run 與訓練工作的關係及它的狀態）、圖表、資源列。圖表使用另外兩列
剩下的高度，四張圖各自至少保留 170 px 的繪圖區：視窗太矮放不下時（例如 1536 × 760），只有圖在
圖表工具列那一列之下捲動；資源列是它下方獨立的一列，所以任何座標軸都不會被蓋住（在 1920 × 1080 與約 1850 × 960 下，四張圖、座標軸與標籤以及資源列
會同時完整顯示）。繪圖區的大小
只由版面決定，不受畫在裡面的 canvas 影響，所以同一個視窗大小下，不論是直接開啟、重新載入，
還是從窄視窗恢復，圖表大小都相同。

**Continue…** 會打開一個取代參數欄的抽屜「Continue or branch a run」，依編號的步驟操作。最先是
它的 **Operation**：**Continue**（resume 暫停的 run，或 extend 已完成的 run；每個設定都維持
checkpoint 的）或 **Branch**（從 checkpoint 的權重開始一個新 run，使用新的 optimizer 與
schedule，見下文；自 ops-wiring 輪 B1c 起）。checkpoint 是 run bar 所選 workspace 的模型紀錄之一，
也就是 base 與任務模型（自 K6 起，沒有 model spec 的檔案永遠不會從儀表板繼續訓練或分支；伺服器
的清單：列出時會開啟每個 checkpoint，所以是操作者控制項），分兩步選擇，或手動輸入其中某個
checkpoint 的路徑（在清單計數旁的連結「Type a path instead ›」之後；「Choose from the list
instead ›」回到清單；UI ledger R-49）。**1. Run**：
各個 run，最新的在前，來自 `runs/` 之下的每一個目錄（自 K8-7b，2026-11-08 起），每個最多 40 個
字元、一個 " · "，以區分它的部分開頭：先是名稱，再是目錄與開始時間（「base-a · GATv2 2026-10-28
13:57」：目錄名稱轉成大寫，`gatv2` 則寫成「GATv2」，太長時從中間截短；它是位置，不是模型的架構，
架構由紀錄指明）；沒有命名的 run 是開始時間，再是目錄（「2026-10-24 16:38 · GATv2」）；到分鐘都
相同的 run 加上秒，再加上它自己的 id。**2. Checkpoint**：該 run 的檔案，最新的在前，每個最多 40 個
字元、一個 " · "，說明它是什麼以及訓練到哪裡：「Latest save · 195 epochs completed」；依檔案記錄的
選擇方式（`callbacks.model_checkpoint` 的指標與方向：base 為 validation LP accuracy，任務模型為
validation pooled MRR，即「Best pooled MRR」，兩者都是越高越好）而為該 run 最佳存檔的，寫成「Best
LP accuracy · 21 epochs completed」，數值相同的檔案都這樣寫；絕不是測試結果，也絕不取自檔名；該
run 的某筆紀錄列為訓練器 best-k 存檔之一的檔案（依其檔名與寫入時的 SHA-256，絕不依檔名的
`model-<epoch>-<value>.pt` 模式），寫成「Top-k save · 20 epochs completed」；epoch 數取自檔案的進度
紀錄（沒有進度紀錄的檔案只說它記錄的 epoch，「recorded epoch 194」，從不由此推算完成數），只保存
權重或無法讀取的檔案會直接說明（「weights only」、「cannot be read」）。不論選項的文字為何，它的值
都是檔案在清單中的 key。改選另一個 run 時，會列出它的檔案並選好它的 Latest save。兩個選單下方有
一張表，列出選項沒說的部分：檔案、它的種類（以每個頁面描述模型的用語：「Base」、「Disease」，凍結
主幹的對照則為「Disease · frozen graph backbone」）、保存的內容、選 Continue 時階段已結束時繼續訓練
會做什麼（提前停止的檔案為「not possible: it stopped early」；分支不論 parent 如何結束都是新 run）、
Trainer 的驗證數值（base 為「LP accuracy (Trainer)
0.5000」；是 Trainer 的數字，不是測試結果）、檔案記錄的 **Selection**（「by validation LP accuracy
(Trainer), higher is better」，舊檔案則為「not recorded」，此時沒有選項稱它為最佳）、模型指紋
（Copy 會複製完整的 64 個）與 run 的目錄名稱。Fine-tune 頁面選擇 base 用的就是這同一組選單，它的
工作卡片也依檔案記錄的選擇方式指出每個子 run 的最佳存檔。
自 M5-3 起，手動輸入的路徑只會找到該清單中的 checkpoint，其他任何檔案都會在開啟之前被拒絕（`PLAN_TEST_RESULTS.md` D8）。
**3. Check**（Check checkpoint）顯示所選操作會做什麼，並比較 parent 記錄的資料集指紋與
workspace 目前的指紋：相同時為 ●，不同時為表示拒絕的紅色 ✕，因為啟動會拒絕不同的資料集（附上
相符的已列出 workspace，或「matches no listed workspace」）；被拒絕的檢查同樣以 ✕ 開頭
（「Cannot continue.」、「Cannot branch.」）。每個設定與值都以文字說明，絕不顯示程式碼本身的形式。
**選 Continue** 時，檢查列出計畫的句子，抽屜的欄位以其標籤稱呼（「… extend it at a fixed rate
with Extra epochs」），並列出取自 checkpoint 的設定，繼續訓練時不能更改（說明指向 Branch）。已完成
的 checkpoint 會顯示 **Extra epochs**；某個參數群的學習率已降到 0 的（衰減到 0 的 schedule：預覽的
`zero_rate_groups`）還會顯示 **Extra-epoch rate**，以 `extend_lr` 送給那些參數群（不猜測任何學習率；
其他 checkpoint 的 extend 沿用計畫所說的學習率）。**選 Branch** 時，檢查是 job runner 的分支預覽：
沒有改變時為「no setting changed: a new run from these weights with a new optimizer」，否則為
「2 settings changed: …」，並把每項改變寫成 parent 的值 → 新的值（「Learning rate 0.0001 →
0.0005」）；其下是 **Settings to change**，即 parent 的 stage 與任務可以改的設定（預覽的清單：
絕不包括 freeze、split seed 或 model spec），每個都從 parent 的值開始，只在另一個設定下才讀取的
設定，與參數欄一樣只在適用時顯示；分支保留的設定列在檢查中。只會送出你編輯過的欄位（清空也算編輯），
並記錄為你設定的，所以完全不編輯就是相同設定的分支，而檢查本身填入欄位的值不算編輯；欄位不接受的值、parent 的 stage 不讀取的設定，以及
跨設定規則，都以檢查的用語拒絕，每個設定與參數欄一樣以其標籤稱呼（「Final learning-rate ratio
must be more than 0 when …」）；檢查之後再編輯，會要求重新檢查（Start branch 會先檢查）。編輯
絕不會撤下針對 checkpoint 本身的拒絕：這時欄位會隨之隱藏。自 K8-7（2026-11-08）起，續接的執行只繼承本版仍有的設定：parent 記錄了、但本版
已沒有的設定（`num_workers`、舊的模型設定如 `conv_type`）既不繼承，也不構成拒絕的理由；缺少
目前某個設定的 parent 會被拒絕；Check checkpoint 與訓練行程的判斷相同，用語也相同。自 research
comparison Stage 9a（2026-11-10）起，新的 checkpoint 記錄 training rules 2，新增一個設定
`frozen_parts`（finetune 中不訓練的部分：`none`，即 recipe 的值，或 `graph_side`）。rules 1 的
parent 可以繼續：Check checkpoint 與訓練行程共用的同一個設定解碼，依其紀錄本身所示（rules 1
沒有凍結；finetune 的 weight transfer 記錄每個部分皆可訓練），把它讀成 `frozen_parts` none，
在「Settings taken from this checkpoint」中以這個來源列出一次（「none, decoded from rules 1:
rules 1 had no freeze and trained every part」），訓練記錄也以獨立的一行說明，並把這個來源記錄在
續接執行的 checkpoint 上；parent 的檔案不會被改寫。沒有記錄
rules 的 parent（K4 的）或本版不認得的 rules 會被拒絕，任何其他缺少、矛盾或未知的設定也一樣。
續接的執行絕不改變凍結設定；branch 也保留它。自 Stage 9b（2026-11-10）起 `graph_side` 會實際
生效：使用它的 finetune 讓 base 的 input module、encoder 與 LP head 保持原樣（沒有梯度、不在任何
optimizer 參數群、整個 run 都以 evaluation 模式執行，所以 BatchNorm 只使用、從不更新其統計值，
dropout 關閉），只訓練 patient encoder 與 task head，損失係數沿用 recipe；它的紀錄寫明 LP 項沒有
可訓練參數、每個部分可訓練或凍結、凍結部分的前向模式，以及開始訓練時下游權重的 SHA-256（同一
base、同一 seed 的兩個子模型起點相同）。resume 或 extend 時仍維持凍結，並還原相同的 optimizer
參數群；它新的 checkpoint 記錄所屬階段的 weight transfer（即 parent 的，原樣不變），所以暫停後再
resume 的一組仍寫明它開始時的下游權重（Models › Results 的 Compare 與匯出會顯示）。Fine-tune
頁以 Graph backbone：Frozen 提供它；模型清單、Models 的詳細資料與 Results 表格把這種模型稱為
「Disease · frozen graph backbone」，是任務模型，絕不是 base 的分數。驗收 probe 以 fp32 檢查它，
包括暫停後再 resume（`L7.disease_frozen`）；凍結下的混合精度與 `torch.compile` 不在這個檢查的
範圍內，也仍然可用。抽屜打開
期間，run bar 不顯示它的任何動作（Start、Continue…、Stop），也不說原因（R-49），它的 **Run
name** 仍在，為抽屜啟動的新 run（接續或分支）命名（如同 `--run-name` 與 `POST
/api/v1/training/branch`）；抽屜唯一的關閉鈕是標題列的 **Close**。**4. Start** 是抽屜欄位下方
的頁尾，放著 **Continue Training**（或 **Start branch**），旁邊是啟動的原因，以頁面
自己的文字、從需要什麼說起，說明擋住它的是什麼、該怎麼做（自 2026-11-24 起）：「The parent’s dataset
is not this workspace’s current one.」、「The check refuses a setting you edited. Change it, then check
again.」、「The checkpoint changed since it was chosen. Refresh the list, then check it again.」、「The
typed path is not a checkpoint the run list holds. …」或「The check says this checkpoint cannot be
branched.」（原因寫在檢查中）；工作執行中或停止中時是「A training job is running.」或「The training job
is stopping.」；有自己短語的原因就是那個短語（「Needs a workspaces folder」，它會移到 run bar 的通知、
「GPU in use」、「Operator controls only」）。只說一次：被檢查拒絕的啟動（包括清單中沒有的路徑）不另加自己的
通知，檢查之後被 job runner 拒絕的（之後 parent 已改變）則在那裡說明，以表示拒絕的紅色 ✕
開頭。在寬的
視窗中，抽屜內容捲動時頁尾仍留在畫面上；檢查之後，抽屜內容會捲動到顯示其結果的位置。從清單選的
checkpoint 會在伺服器的清單中重新找到。**繼續訓練或分支所用的就是所顯示的模型指紋**（於根因修正輪
實作）。從清單選的 checkpoint，Check checkpoint 與啟動都送出清單上的指紋；手動輸入的路徑，則由
Check checkpoint 讀取檔案並顯示它的指紋，啟動再送出所顯示的那個。
job runner 的預覽在讀取檔案時、載入之前比對：不是那個檔案就以「The checkpoint changed since it
was chosen. It holds … now (chosen: …).」拒絕，並依指紋顯示的地方說明該怎麼做：從清單選的是
「Refresh the list, then check it again.」（在清單重新讀取之前，同一個選項送出的仍是清單上的
指紋；Refresh 若在所選的選項下找到另一個檔案，會顯示它的詳細資料與指紋並清除檢查，所以啟動送出的
就是所顯示的指紋），手動輸入的路徑是「Click Check checkpoint to read the file there now.」。接著 job runner 把它
所決定的 parent 的 digest 交給訓練行程（`train_model.py --expect-resume-sha256`，每個繼續訓練的
run 都會帶；分支則是 `--expect-parent-sha256`）：run 放在 parent 架構之下的位置與它的設定都來自那次讀取，啟動之後才被替換的檔案
會在載入之前被訓練行程拒絕（`train_model: refused: The checkpoint changed since it was
chosen; choose it again. …`，結束碼 1，不建立 run 目錄；Continue… 打開時會重新列出
checkpoint）。API 也以選用的查詢參數接受 parent 的 digest，
`expected_parent_sha256=<64 個十六進位數字>`，與 `resume_from` 一起使用（不是該檔案時 409，
格式錯誤時 422）；沒有這個參數時，訓練行程仍綁定在 runner 讀到的 parent。job runner 與訓練
行程在啟動時仍會檢查其他一切。Check checkpoint 會說明它讀取的是清單上的哪個檔案（「Checked
gatv2/<run>/<file> from the run list」；手動輸入的路徑則顯示路徑與指紋），資料集相符時只說一次
「● Same dataset as the run bar」（指紋在 run bar；在詳細資料表下方的一行文字）。兩種操作都在
自己的 run 目錄中訓練。抽屜有自己的 **Device**（auto、cuda 或 cpu），每次打開時從參數的 Device
開始，Check checkpoint 與啟動使用的就是它。**3. Check** 的 Check checkpoint 是一般按鈕，旁邊寫著
「Optional: it shows the plan. The start checks first anyway.」（Continue 時；啟動會先檢查；R-48），
Branch 時則是「Needed to change a setting: it shows them and the plan. Without it, the branch keeps
the parent’s settings.」（要修改的設定只在檢查之後出現），在 1850 x 960
下抽屜打開時第 3 步就在畫面中。主機沒有 CUDA 裝置時，每個 Device 欄位（參數、抽屜、Fine-tune）
都在標籤下說明「No CUDA device here: auto and cuda are refused. Choose cpu.」，Check checkpoint 或
任何啟動的拒絕都用頁面的用語：「Device auto needs CUDA, which is not available here; choose cpu
for development. Nothing was started.」（訓練行程自己的句子才寫 `--device`；R-32）。抽屜打開期間若 run
bar 的資料集改變（手動選擇、從 Datasets 的「Use for training ›」，或跟隨在另一個資料集上啟動的
訓練工作），清單會以同樣的方式重新讀取，改為該 workspace 的 run。

**run 檢視**分成三列：標題、圖表與資源列。它的 **Viewing** 選單列出 run bar 所選 workspace 的
run，最新的在前（頁面開著時每 10 秒重新列出一次，所以從 CLI 啟動的 run 在寫下第一個 checkpoint
後就會出現），每個選項與 Run 選單的命名方式相同（「ui-live-stop-02 · GATv2 2026-10-24 17:39」）；
選項的值是 run 的完整 id，所以文字永遠不會改變讀取哪個 run。選擇一個 run 會顯示它的曲線與 Export
CSV，其他一概不變：run bar、它的狀態標籤、原因短語、動作按鈕，以及失敗工作的橫幅，永遠顯示訓練工作。
沒有選擇時，檢視跟隨 job runner 最後啟動的 run；伺服器啟動後還沒有啟動過時，跟隨 workspace 最新的
run。只要 run bar 顯示的是做出選擇時的 workspace，而且之後沒有工作啟動，選擇就會保留（新工作一啟動
就顯示它；中途改看另一個 workspace 不會結束選擇，回到原本的 workspace 時會再次顯示所選的 run）。選單旁的
標題說明所檢視的 run 與訓練工作的關係（「the running job」、「the last job」、「a past run, while
another runs」、「the latest run」、「a past run」）；從 checkpoint 讀到的、這個 run 使用的資料集與
run bar 所選資料集的關係（「● same dataset as the run bar」、琥珀色的「▲ not the selected
dataset」、執行中還沒有 checkpoint 時的「dataset recorded at the first checkpoint」，或已結束而沒有
checkpoint 時的「dataset not recorded (no checkpoint)」）；Continue… 打開且選了清單上的 checkpoint
時，這是「the run continued from」還是「not the run continued from」（選 Branch 時為「branched
from」；曲線屬於所檢視的 run，與抽屜
選了什麼無關）；以及 run 的狀態，最多一個「 · 」：「195 of 1000 epochs completed · can be
continued」、「Finished · 5000 of 5000 epochs completed. To train further, use Continue…」（Continue
抽屜打開時不含最後一句）、「Stopped early (…) · 40 of 60 epochs completed. It cannot be
continued.」、「Running · epoch 12 of 100」（只用於工作自己的 run）或「No checkpoint saved, so
nothing can be continued」（只留下其他檔案的 run，例如 `best.pt`，會從那個檔案讀取，並在前面
寫出檔名，因為那是該檔案的狀態，不是 run 的結尾：「best.pt: 2 of 4 epochs completed · can be
continued」）；沒有 run 目錄的
run（在建立 run 目錄之前就被拒絕）會如實說明：沒有 checkpoint、沒有日誌，也沒有可畫的圖。
*2026-12-17（BACKLOG 117）：*「Running · epoch 12 of 100」是正在進行的那一輪（之前顯示最後完成的一輪）；
唯讀瀏覽器看工作自己的 run 時，以停止或失敗結束的 run 顯示「Stopped · 2 of 100 epochs completed」或
「Failed · 2 of 100 epochs completed」（之前是「epoch 2 of 100」），已完成的 run 照舊顯示
「Completed · epoch 60 of 60」。*2026-12-17（BACKLOG 117，修正第 2 輪）：* 一輪都沒完成的 run，在
「Checkpoint details are an operator control」之前顯示「Stopped.」或「Failed.」（之前少了這個字）。
*2026-12-18（BACKLOG 117，Codex 複審 R1）：* 歷史已不存在、只留下較早存檔的 run 也是如此（之前完成
4 輪的 run 會依第 2 輪存的 `best.pt` 顯示「Failed · 2 of 100 epochs completed」）；操作者看到的那一行
仍寫出該檔名與它自己的輪數，如上。
**Details ›** 收著較少看的資訊：run 的資料夾（相對於 workspace 根目錄）、它的 checkpoint 與日誌在該
資料夾中的位置（執行中為最新的 checkpoint）、checkpoint 的模型指紋（12 個十六進位字元；Copy 會複製
完整的 64 個），以及它使用的資料集：與 run bar 相同時寫「same as the run bar」，否則是它的指紋與
Copy；run 所在的 workspace 不是 run bar 所選的時候也列在這裡。標題下是一張共用 epoch 軸的四格圖，
軸名只在圖下標一次（「Epoch (shared axis)」）：並排顯示時排成 2 × 2；上下堆疊時，圖區本身寬度 960 px 以上排成
2 × 2，較窄時排成一欄：Loss（train，以及以虛線表示的
validation：記錄下來的 `val_loss` 或 `val_lp_loss`，不論是哪種 run）、該 run 的驗證值與其伴隨
指標，以及對數軸的 learning rate（「Learning rate (log scale)」；0 或缺少的值為空隙）。只有一條
序列的圖不顯示圖例，由標題說明那條序列：只記錄訓練 loss 的 run 畫「Loss (train)」。中間兩張依 run 記錄的內容而定：base 畫 LP accuracy，再畫
ROC-AUC 與 AP；任務模型畫 pooled MRR，再畫 pooled top-k。驗證只記錄 loss 的日誌會在第一張說明
（「This run logs only its loss: the Loss chart draws it.」）。驗證項目兩種數值都沒有、也不只有
loss 的日誌（例如沒有 model spec 的檔案）在那裡不畫任何序列，標題為「No other figure charted:
Export CSV has every logged figure」與「No further figure charted」（自 K8-7b，2026-11-08 起；
它的 MRR 與 Hits@K 圖已移除），它的 Loss 與 learning rate 圖則與任何 run 一樣畫出。每張圖的繪圖區
至少 170 px：在 1850 × 960 下四張圖連同座標軸都放得下；較小的視窗則讓圖在圖表工具列下方捲動，
工具列自成一列，從不蓋住任何圖。所檢視的 run 拿不到較新的 epoch 時（頁面重試約一分鐘後序列請求仍
失敗），它的曲線保留，工具列顯示「▲ Newer epochs could not be loaded: reload the page to try
again.」。沒有資料的圖以自己的一行文字取代繪圖區（執行中的工作
還沒驗證時是「Drawn once the run logs its first validation.」；已結束而沒有驗證的 run 是「This run
logged no validation.」；日誌裡沒有的數值是「Not recorded in this run's log.」），整個圖區沒有可畫的
東西時，說明會出現什麼、下一步做什麼：「No run in this workspace yet: its curves appear here after
its first epoch. Start one with ▸ Start.」（唯讀瀏覽器看到的是「… An operator starts one with ▸
Start.」）、「No epoch logged
yet: the curves appear here when the run's first epoch ends.」、「This run logged no epoch, so it
has no curves: choose another run in Viewing.」，或該 run 沒有 run 目錄、已不在清單上。圖下是
資源列（GPU 與記憶體）。

- **縮放與平移**：在圖上滾動滾輪會以指標為中心縮放；在 epoch 軸上只縮放 epoch（四張圖一起），
  在數值軸上只縮放該圖的數值。拖曳可平移；雙擊或 **Reset view** 會重新容納全部資料；+ 與 −
  可縮放。圖表取得焦點時：+ − x X y Y、方向鍵、0 與 End。新的 epoch 到來時、切換頁面時，以及在
  同一個瀏覽器分頁中重新載入時，檢視範圍都會保留（最近顯示的 20 個 run）；之前沒顯示過的 run
  會容納它的資料，包括 epoch 與每張圖的數值。epoch 軸以整數 epoch 計。縮放中時，
  「N new epochs →」會以相同寬度跳到最新的 epoch。epoch 軸的起點永遠不會小於 epoch 0：會落到
  0 以下的檢視（縮小、平移、之前保留的檢視）會保持寬度向右移；數值軸沒有這個下限。窄視窗中滾輪
  同樣會縮放；不在圖表繪圖區或座標軸上時，滾輪捲動頁面；窄視窗中在圖表上觸控是捲動頁面。操作方式
  列在 Reset view 旁的 ⓘ 中，不再常駐於工具列。
- **Export CSV** 由瀏覽器把所檢視 run 的 metrics log（epoch、split 與每個記錄的值）存成
  `training_metrics_<architecture>_<run>.csv`。
- 圖表經由頁面自己的 server function 讀取 run 的 metrics log，只針對伺服器列出的 run（從不
  使用路徑），而且只在有新資料列時讀取。頁面顯示期間每 1.5 秒重新讀取一次，在其他頁面時完全
  不讀。圖表函式庫是 uPlot 1.6.32，由儀表板自己提供（`src/webui/static/vendor/uplot-1.6.32/`，
  MIT）；沒有任何東西來自 CDN。
- 載入另一個 run 的圖表時，圖區顯示「Charts loading…」，不會把前一個 run 的圖表放在新 run 的名稱
  之下；選擇改變之後才到的回應一律不畫。所要求 run 的圖表讀取失敗時（伺服器無法連線或發生錯誤），
  圖區顯示「The charts could not be loaded. Trying again…」，每 3 秒重試一次，最多 20 次；已畫出的
  run 在重新要求較新 epoch 的期間保留它的圖表。

**唯讀的瀏覽器**看到同一個頁面，每個動作都變暗，旁邊是短語「Operator controls only」，它會打開
D8 的原因，而且不會為它開啟任何
checkpoint：run 標題的標籤顯示「dataset not shown · operator control」，狀態只給出 run 的
狀態，也不顯示 parent 清單。Viewing 選單、metrics、圖表與資料集紀錄對它的讀取方式與對操作者
相同。

### Research › Evaluate › Test

§4.9 流程的頁面：匯入 cohort 版本、在任何種類的資料版本（supplied cohort、KG 邊集合或 generated
split）上量測模型、保留報告並登錄它。共有三個面板：

- **Data**（自 research comparison Stage 7 起；之前為「Cohort」）。workspace（伺服器的清單，以
  名稱列出；所選 workspace 的資料集指紋與 Datasets 相同，顯示在選單下方）與 **Data version**
  （結果 registry 的清單，§4.12），依種類與 role 列出，每個選項以標籤開頭、一個 " · "：先是
  supplied cohort（「label · role R」；可排名的案例數是所選版本的細節），接著是 KG 邊集合（「kg-test ·
  KG edge set (test)」），然後是 generated split（「gen-val · Generated split (val)」）；太長的標籤從
  中間截短，選項的值是完整的標籤。所選版本顯示它的計數（supplied cohort 的案例；KG 邊集合
  的 pair 與邊；generated
  split 的病人、疾病與 fixture 列，每一項在 **Counts and units** 之下附上其 manifest 記錄的單位；版本
  的種類與 role 由選項本身說明，不再重複，只有過長的 role 在選項中被截短時，supplied cohort 才另以
  一列寫出其 role）、版本 digest，以及它是否對照這個
  workspace 的圖譜映射（「● Bound to this graph」，或「▲ Mapped against another graph」並在版本旁
  附上它帶來的拒絕「✕ Not measured on this workspace: …」，Start 的原因則指向這裡；不寫在選項中；自
  ops-wiring 回合的 B3 起）。registry 中沒有 KG 邊集合時，其下會有一行指出在機器上匯入它的
  命令（匯入程式的 `--kind kg_edges` 加上 `--from-checkpoint`，§4.9）；本頁的 Import 只建立 supplied
  cohort。*（2026-11-29，在 `claude/datasets-pipeline` 上：這一行與 Test 自己的 Import 都已移除；Data version 下方
  的 **Import a version…** 會在這個 workspace 上打開 Datasets › Evaluation data，每一種版本都在那裡匯入，它的
  **Back to Test ›** 會把版本帶回來。）*
- **Run。** 模型以 **Run → Checkpoint** 選擇（自 ops-wiring 回合的 B3 起；之前是一個列出所有
  checkpoint 的選單，每個選項長達 91 個字元）：與 Training 的 Continue… 及 Fine-tune 相同的兩個連動
  選單，run 依名稱或開始時間列出、最新的在前，所選 run 的 checkpoint 依檔案是什麼與訓練到哪裡列出
  （「Latest save · 6 epochs completed」、「Best pooled MRR · 4 epochs completed」），每個選項最多 40
  個字元，其值是清單的鍵。選擇 run 時會同時選取它的最新存檔；在你選擇 run 之前什麼都不選，除非
  workspace 只列出一個 checkpoint 且它可以測試，這時它已被選取（與模型清單選取唯一候選的規則相同）。選單下方
  是所選模型的細節：其紀錄說明它是什麼（Base、Disease、凍結骨幹對照組為「Disease · frozen graph
  backbone」、「Record not readable」）、檔案、Trainer 的驗證數值、模型指紋（12 個十六進位數字，可
  Copy），以及它的資料集與此 workspace 的關係（「the selected workspace's current dataset」，或說明
  是哪一個）。列出它們會開啟每一個 checkpoint，因此這是操作者控制項：唯讀的瀏覽器不會看到它（Run 上方的一行說明原因，↻ 顯示鎖頭），
  而且頁面對每個 workspace 只列出一次（↻ 會重新讀取清單）。接著是 **Measurement**（自 K8-6a 起），即執行
  以 `--mode <protocol>` 傳入的協定（§4.9）：選項是這個 build 所實作、所選模型列出的能力符合其
  需求、且量測所選版本種類的協定（自 research comparison Stage 7 起）：finetune 模型 task head 的量測
  （Disease、Gene 或 Patients-like-me）用於 supplied cohort 或 generated split，base 與每個 finetune 的
  KG link prediction 用於 KG 邊集合。因此 finetune 在 supplied cohort 上只提供其任務的量測，且已被選取，
  在 KG 邊集合上只提供 KG link prediction；base 在 supplied cohort 上沒有任何選項，Start 會說明哪些
  量測接受它以及它們量測什麼。尚未選擇版本時，列出模型能力符合的每一種量測。只有一個選項時它已被
  選取；有多個時，在你選擇之前都不選取；沒有任何選項時，Start 會說明原因。每次 Start 執行一種量測：
  以另一個協定量測模型時再按一次 Start，一次一個 GPU 工作。紀錄無法讀取的檔案同樣沒有任何選項，
  Start 為停用，並附上紀錄自己的原因（沒有 model spec 的檔案為「Record not readable (written
  before the model spec: not readable by this build; start a new run): not measured here. Choose
  a model with a readable record」；自 K8-7b，2026-11-08 起）。它和模型一樣是操作者控制項。Mode C 與
  Mode D 都不是協定，因此沒有任何頁面或命令會執行它們。接著是 **R10 證據**，由執行器依所選版本的
  種類只選擇一次（自 research comparison Stage 7 起）：supplied cohort 顯示執行時會尋找的目錄（所選的
  workspace，以及訓練證據資料夾，§4.12），設定被拒絕時以紅色 ✕ 與「Refused:」加上原因
  顯示，並停用 Start；KG 邊集合或 generated split 以灰色 ○ 顯示「Not applicable」與原因（R10 屬於
  supplied cohort），不論該設定如何，執行都不會取得任何證據目錄。接著是 **Register when the run
  ends**（登錄這個動作只有一個名稱 Register：Result 的 **Register this report** 之後再登錄已保留的
  報告）、**Deterministic execution**，以及由伺服器固定的 batch size 與裝置（量測程式的預設值；
  `SHEPHERD_DEVICE`），各自有自己的 ⓘ。**Start test** 透過 job runner（§4.11）啟動真正的
  `measure_scorer.py`，使用伺服器在自己的清單中重新找到的 workspace、版本與 checkpoint，並以
  **頁面顯示過的完整模型指紋與版本 digest 作為預期值**：執行時讀到的檔案或版本若是其他位元組，
  會在量測之前拒絕。Start 旁邊會說明它為何不可用：先說伺服器沒有可用的 GPU，以短語「No usable GPU here」
  表示（它的說明泡泡：「This server has no usable GPU, so tests and model loads cannot run here.」，開發用的
  做法只在其 Ref 行；*2026-12-01，BACKLOG 84*），再說持有 GPU 的是什麼，以短語「GPU in use」表示，
  與 Training 及 Fine-tune 的 Start 相同（它會打開 GPU chip 的原因：持有者，以及在 CUDA 上服務的模型持有它時
  在哪裡停止本服務的推論；自 2026-11-24 起），因為兩者持續期間任何選擇都無法讓它可用；然後才是缺少某個選擇或
  另一個圖譜，以頁面自己的文字、從需要什麼說起；workspace 已列出 checkpoint 而尚未選擇時為「Choose the
  run, then the checkpoint to test.」，這是頁面唯一要求這個選擇的地方。量測的拒絕以白話名稱指稱量測，協定名稱只出現在結尾的「Ref:」（「…which the
  patients-like-me measurement needs. Import a source that lists causal_genes. Ref:
  patients_like_me.」）。工作的標題列顯示其狀態（Running、Completed、紅色的
  Failed、灰色的 Cancelled：失敗或取消的執行從不顯示為綠色），以及已經過的時間或以 UTC 表示的結束時間；
  伺服器啟動後尚未有測試執行時，它只是一行淡色文字「No test run since the server started.」，也沒有
  工作卡片。**Cancel** 只在執行進行中時顯示於狀態旁，其他時候不繪出，它只停止測試執行，從不停止訓練
  工作。*（2026-11-29，在 `claude/datasets-pipeline` 上：它帶著卡片所顯示那次執行的工作 id，因此在那次執行結束後
  才到的 Cancel 絕不會影響之後啟動的執行；沒有顯示任何執行時，什麼都不取消。）*標為「Latest test run」的工作卡片先說明結束的執行留下了什麼（「Its report was kept: Result
  shows it and its registration.」或「No report kept」；失敗的執行則是其第一行錯誤），接著是執行收到的
  輸入（一份清單，每項一列：其版本與模型以它們自己的指紋表示，不論目前選擇什麼；其量測以其報告的
  用語表示；其以 UTC 表示的開始時間，與報告列命名執行的方式相同），其餘收在唯一的 **Details ›**
  之中：其 workspace、Register、Deterministic algorithms、Device 與 R10 證據，job runner 在執行結束
  當時從磁碟讀到的結果（其說明，路徑已遮蔽；執行沒有寫出 outcome 檔案時為「No report was published
  …」；取消後說明留下了什麼）、其結束狀態，以及其輸出的最後 12 行（量測拒絕訊息中提到的病患 id 會被
  略去，D7）。卡片從不說明登錄狀態：登錄狀態只由 Result 依帳本的現況顯示，因此之後以 Register this
  report 登錄的報告在那裡讀作已登錄，任何地方都不會再顯示「Not registered」。在寬螢幕上，Start、其原因與工作的標題列固定在面板底部、其唯一的捲動區域之下，不論工作內容為何；
  卡片接在選擇之後，位於該捲動區域內。窄螢幕上，選擇、卡片、Start 與標題列依序排列。頁面顯示時每 5 秒讀取一次工作狀態；剛結束的執行的報告會被選取，
  每次執行只選取一次。頁面重新讀取版本的報告庫期間（工作狀態改變、某個操作或匯入之後）所做的
  選擇，會在那次讀取結束後套用，絕不會被它改回；期間做了多次選擇時，留下的是最後一次。
- **Result。** 最上方（自 ops-wiring 回合的 B3 起；之前位於 Data）是該版本 report store 的精簡表格
  **Reports**，最新的在前，每個執行目錄一列，以點擊或 Enter 選取：**Report**（何時執行；兩列讀來相同
  時加上秒，再加上 run id 的最後一段）、**Model**（Run 中所選的 checkpoint 讀作「the selected
  model」，其他已列出的檔案先說它是什麼，凍結對照為「Disease · frozen graph backbone」，再以其
  Run 與 Checkpoint 選項的用語說其 run 與檔案，因此同一 run 的兩個檔案從不讀來相同；未列出的權重以其
  12 個十六進位數字）、**Measurement**（其紀錄的模式，以文字表示，「Disease task」，執行中那一列也用
  相同用語）與 **State**（registered #N、not registered、no report kept、runs
  differ、comparison incomplete；只有當該群組記錄 deterministic algorithms 開啟時才以琥珀色加 ▲）。
  目前正在執行的測試位於最上方一列，而這台伺服器上最後一次結束時 store 中什麼也沒有的測試執行（在
  建立執行目錄之前就被取消，或失敗）會保留為一列，直到下一次啟動或重新啟動伺服器。表格列出最新的
  8 份報告以及選取的那一份；**Show all N reports** 會列出其餘的（這個瀏覽器分頁會記住這個選擇）。
  對操作者而言，每一列的登錄狀態都是在所顯示的 workspace 中、持有它所量測權重的已列出 checkpoint
  旁的帳本中檢查，因此尚待登錄的報告無論選取哪一列都顯示「not registered」；其 checkpoint 只列在另一
  個 workspace 的報告，在被選取之前顯示「registration not checked」。表格之下、在面板唯一的捲動區域
  內，是選取的報告：它屬於什麼，依它與目前選擇的關係說明：其資料集讀作「the selected workspace's
  dataset record」（報告記錄它所量測的資料集紀錄，從不記錄它讀取的 workspace，因此持有同一份紀錄的
  其他已列出 workspace 會寫在其下：「demo-copy holds the same record; the report does not record which
  workspace was read」）、「the selected model」、「the selected version」，不同時完整寫出（其模型是什麼、其 run、檔案與指紋，其版本的
  標籤、role 與指紋，持有它所量測之資料集紀錄的已列出 workspace 及其來源），因此選擇其他 checkpoint 或版本
  之後，過去的結果仍保有自己的身分；其 run id 又寫出模型指紋，因此收在一次點擊之內。接著以帳本將會保存的紀錄形式、由每種模式
  共用的同一種顯示呈現（自 K8-6e.2 起）：
  任務的方塊（名稱不再帶任務名，任務由方塊上方的標籤說一次；名稱換行時數值仍在同一行）與文字指標；這個版本
  未描述的模式（包括已保存的 Mode C 或 Mode D 報告）的報告讀作「Mode <mode> (a measurement mode this
  version does not describe)」，以一列「Recorded metrics」列出每個指標的記錄名稱與數值；涵蓋率（來源案例
  與排除在畫面上只說一次：所選版本由 Data 說明，其他版本在這裡說明）、每項關係各自一列並寫出全名、以文字表示的 R10（*unverifiable* 從不顯示為 0）、環境，
  以及是否已登錄，只在那裡說一次（上方不再有「Report kept」標籤）；唯一的 **Details ›** 收著其 run id、依記錄原文的
  score semantics、裝置、deterministic algorithms、native build，以及（已描述的量測）每個指標的記錄
  原文（「Recorded metrics (N)」）。對操作者而言，登錄狀態是在清單中持有它所量測權重的 checkpoint 旁的帳本中檢查。
  自 research comparison Stage 8b 起，報告由結果服務與 Models 共用的同一個讀取器讀取（其資料種類的
  結果檢視，不論是否已登錄）：KG 邊集合的 exposure 與 generated split 的生成方式以與 Models 相同的
  幾行說明；讀取器無法讀取的紀錄會附原因顯示（只指名欄位，從不顯示其值），而不當作結果顯示。
  有紀錄以其他位元組寫明這次執行（報告在登錄之後被替換），或那份帳本無法判斷時，Result 會列出
  登錄給的原因。
  **Register this report** 透過唯一的登錄函式（§4.9）登錄一份任何種類（supplied cohort、KG 邊集合
  或 generated split）的已保留報告：伺服器在版本的
  store 中找到報告、確認其位元組就是顯示過的那些、從它自己的 checkpoint 清單找出帳本應在的
  位置（以完整 digest 找到持有該權重的已列出檔案，從不使用報告記錄的路徑：若執行讀取的那個
  檔案以這些權重列出，就用它，這也是清單查看的地方；否則用執行所量測的 workspace 中另一個已
  列出的副本；再否則用所顯示 workspace 中的副本），然後登錄。執行之後
  被移動過的 checkpoint 無法以這種方式找到；頁面會說明，機器上的
  `scripts/record_evaluation.py` 仍然可用。已保存的 Mode D 報告以同樣的方式、以它自己的模式登錄；
  同一次執行再登錄一次會說明已登錄，不寫入任何東西（§4.9）。**對頁面能確認的這次執行的已保留報告，
  Register 一律可用**（政策 rev 16，自 K8-6r.2 起）。它只在下列情形不可用：唯讀請求、這次執行沒有
  保留報告、這次執行已登錄，或這次執行自己的報告無法建立（附它自己的原因）或清單沒有讀到它。存放處
  無法列出時會說明這一點，並指向 `record_evaluation.py --report …`。其他執行、結果不同的群組，以及
  別處無法讀取的報告，從不讓它不可用。當報告所屬群組的執行結果不同、或比較不完整時，頁面加以描述，並
  列出與新增 **investigation notes**（誰、何時、發現了什麼；Add note），與該群組的報告保存在一起。
  筆記記錄發現了什麼，不改變任何東西。登錄的訊息附上群組說明與歷史說明。在寬螢幕上，筆記表單（Who、What was
  found、Add note）固定在面板底部、Register 之上，所以無論報告或筆記多長都保持可見（What
  was found 最多長到四行，之後在框內捲動）。筆記檔案無法讀取時，頁面會說明這一點（可能缺少某
  則筆記），從不顯示「沒有保存筆記」。

*2026-11-29，Datasets 這一輪，在 `claude/datasets-pipeline` 上，未合併進 `main`：本段描述的抽屜在該分支上已退役
（N01）。Test 的 **Import a version…** 會在 Test 的 workspace 上打開 Datasets › Evaluation data，同樣的預覽與匯入
在那裡對每一種版本執行，supplied cohort 的案例檔來自匯入資料夾或這台電腦（§4.14「Datasets：Workspaces、Sources
與 Evaluation data」）。本段保留作為 `main` 的紀錄。2026-12-02：案例檔只來自匯入資料夾，瀏覽器上傳已退役。*
**Import a new version…** 會在 Run 與 Result 上方打開一個抽屜：intake 目錄中的檔案
（匯入資料夾，§4.12：其中的 `*.json` 檔案，依名稱、大小與修改時間列出；連結到目錄
之外的檔案會列出但不提供選擇；不會從瀏覽器上傳任何東西）、版本標籤、role（版本宣告的用途，例如
mygene2、research_selection 或 institutional_acceptance）以及遺失 term 的政策。**Preview** 在服務內以 CPU 執行匯入程式（它會讀取 workspace 的圖譜），
不寫入任何東西。預覽顯示各項數量、排除原因及其數量、無法映射的 term 及列出每個 term 的案例數，
以及版本綁定的內容；**案例 id 不會傳送到瀏覽器**（機器上的命令列預覽會列出它們，提交後的版本
會記錄它們）。不符合 `shepherd-cases/1` 的檔案會被拒絕，其問題依案例索引列出（最多 10 項），
從不依案例 id；機器上的命令列預覽（`scripts/import_cohort.py`）會連同案例 id 列出每一項。
**Commit as version …** 以相同的輸入重新準備，並在顯示過的 preview id 下提交：
預覽之後表單有變更，或之後來源或圖譜有變更，都會被拒絕。一次只執行一個預覽或提交；提交之後
抽屜會關閉，並選取新的版本。並排顯示時，抽屜在頁面內蓋住 Run 與 Result；上下堆疊時（視窗寬不
大於高，或寬度不足以並排，見〈導覽〉的版面規則），它是視窗右緣的覆蓋層。兩種情況下抽屜都在其內部捲動，打開時鍵盤焦點
會移到它的標題。

**唯讀的瀏覽器**可以看到各版本、它們的報告與狀態、工作與結果：每個控制項（筆記的 Who 與 What 欄位
也一樣）都會變暗，旁邊是短語「Operator controls only」，它會打開 D8 的原因；checkpoint 清單也不顯示。每個控制項都在後端檢查它自己的
請求（§4.13）。不會顯示伺服器的絕對路徑：registry、workspace 根目錄、intake 目錄、證據目錄或
repository 之下的路徑以其名稱書寫（`<registry>/versions/…`），其他路徑寫作「a server path」。

### Research › Evaluate › Models

這是 Diagnosis 分頁「Change model…」所用的同一份模型清單的研究檢視，列出伺服器為某一個 workspace
列出的 checkpoint（選擇 **Workspace**；自 K6 起以 **Task** 縮小清單：All、Base、Disease、Gene 或
Patients-like-me；History 以及它所選的「history」紀錄已於 K8-7b，2026-11-08 移除，所以紀錄無法讀取的
檔案只列在 All 之下）。Workspace 選單的選項是名稱；選單下方列出一次所選
workspace 的資料集識別（建置時間、資料集指紋、`synthetic`、紀錄的狀態），因此即使選單截斷了很長的
workspace 名稱，這些資訊也不會被遮住。所有 run 都會顯示，最新的在前，來自 workspace 的 `runs/`
之下的每一個目錄，不論其名稱（自 K8-7b 起），畫成 Diagnosis 分頁的抽屜也使用的同一棵 **run 樹**
（自 ops-wiring 與 UI 回合的 T05 起）：

- **每個 run 自成一列**，先以每個頁面命名 run 所用的同一套字眼命名（其名稱，接著是目錄的版面名稱，
  `gatv2` 寫成「GATv2」，它是位置，不是架構，架構由紀錄指明，以及開始時間：「smoke-ft · GATv2
  2026-10-17 09:15」；未命名的 run 以開始時間開頭），然後是它的檔案是什麼（Base、Disease、Gene、
  Patients-like-me、「Record not readable」或「Record unknown」；沒有 model spec 的檔案為「Record not
  readable」，附上 "written before the model spec: not readable by this build; start a new run"）、
  以字詞寫出的 operation（New run、Branch、Extend、「Fine-tune, full」、「Fine-tune, frozen」或
  「Fine-tune, partly frozen」）、已完成的 epoch 與儲存了幾個檔案。它的 ▸ 按鈕或在該列上點一下，會
  收合或展開它的檔案；最新的幾個 run 是展開的，較舊的在「Show older runs (n)」之後；
- **每個檔案是其 run 之下的一列**，說明它是什麼（「Latest save」、「Best pooled MRR」、top-k 儲存）與
  訓練到哪裡（「6 epochs completed」，舊檔案為「recorded epoch 5」），並附模型指紋（checkpoint 的
  SHA-256 的前 12 個十六進位數字）。資料集只在 workspace 選單下方說明一次：在 workspace 目前資料集
  以外的資料上訓練的檔案，在其列中顯示「▲ Another dataset」（由已列出的 synthetic workspace 持有時
  另有琥珀色的 `synthetic`），沒有記錄資料集的顯示「○ Dataset not recorded」。正在提供服務的檔案標示
  **In use (Diagnosis)**（以完整的模型指紋比對）；
- **Search** 依名稱找 run，或依模型指紋開頭的十六進位數字找檔案；搜尋結果之外的選取會在清單外說明，
  並提供 Clear search；
- 無法讀取的檔案仍是一列灰色的列，寫出其狀態與原因（「Metadata not readable: the file cannot be read
  as a checkpoint; cannot be loaded」，從未開啟的項目則為「Not read」）。它可以像其他列一樣被選取
  （自 ops-wiring 與 UI 回合起）：細節區寫出完整的原因與載入器的參照，Load 保持停用，旁邊寫出其狀態。

Trainer 的驗證數值（訓練用來挑選 checkpoint 的指標，在 val 樣本上）與已記錄的結果屬於所選檔案的
細節（見下），從不是清單的一欄，Trainer 的數值也從不與測試結果放在同一處。

**列出清單會開啟該 workspace 的每一個 checkpoint**，因此清單是操作者控制項（§4.13）。
自 M5-3 起，伺服器對每個 checkpoint 檔案只讀一次，檔案改變時（依其裝置、inode、大小、修改與
變更時間判斷）才再讀，因此再次打開清單或 Load 之後的重新讀取不會開啟未改變的檔案；載入、開始
訓練或量測時，仍會以所顯示的摘要檢查它所使用的位元組。唯讀的瀏覽器
看不到清單：頁面會說明原因，並列出三個條件（部署模式 M1、請求經由本機的 loopback 抵達——在本機上或
經由 SSH forward——且沒有轉發標頭），改為顯示 **Recorded results of the model in use**：依模型指紋
從正在服務的 checkpoint 旁的 ledger 讀取，不開啟任何 checkpoint。每筆紀錄的 regime（裝置，deterministic
開或關）就是紀錄本身所寫的，與操作者看到的相同（為此 `GET /api/v1/evaluations/loaded-model` 會為每筆
紀錄附上 `deterministic_algorithms`；CPU 紀錄單憑 environment class 看不出來）。那裡沒有 Trainer 的
驗證數值，也沒有 Load。

**Order: Newest first | By family。** By family（自 K6 起；自 2026-11-21 的階段與血統回合起改為家族圖，
之前的表格已移除）把每個 family 的 run 畫成以線相連的節點：每個 run 放在其檔案所記錄的確切 parent
檔案所屬的 run 之下（以 SHA-256 比對，從不依名稱或時間猜測），不論多深；清單區域放得下時由左而右，
放不下時由上而下（只在視窗或字級改變時重新決定，收合或挑選不會改變方向：展開超出區域寬度的分支時，
在區域內橫向捲動到它）。節點寫出 run 的名稱、以字詞寫出的任務與 operation、存檔數與訓練到多少 epoch，
parent run 有多個檔案時再寫出來自哪一個（「from Best LP accuracy」）；為任務篩選保留的 base 寫著
「Parent of a shown run」。有子 run 的節點在指標移入或鍵盤焦點進入時才顯示箭頭（觸控螢幕上一直顯示）：
箭頭只收合或展開其下的 run（收合時其下全部隱藏；展開時只顯示直接子代），不選取也不載入任何東西。
每個 family 一開始顯示其根與直接子代，以及含有目前選取或使用中模型的分支；搜尋在顯示期間展開它找到的
項目，清除搜尋即恢復您自己的收合。點選節點本體（或在其上按 Enter 或 Space）即選取該 run，與在 Run
選單中選它相同：目前選取的檔案若屬於這個 run 就維持不變，否則選它最新的存檔；圖旁（頁面堆疊時在圖下方）
的細節區隨即顯示它，
不載入任何東西（Load 仍需確認），圖也不會在指標下移動（自 2026-11-21 階段與血統回合的第二輪起；第一輪
是在圖下方的面板顯示該 run）。含有目前選取模型的 run 是唯一以底色標示的節點。在另一個
workspace 或未列出的 parent 會以邊界框掛在該 run 上方（「Parent in workspace …」、「▲ Parent
unavailable」，原因寫在所選檔案的細節區，較長的原因完整列在其 Details › 之下），沒有可讀模型紀錄的檔案列在
「Not in a family」之下。位於已收合
分支中的選取會在該收合節點上（「Selected model in this folded branch」）與圖上方說明，並附「Show it」。細節區指出確切的 parent 檔案（「Parent: Best LP
accuracy · 86 epochs completed, of run demo-base · GATv2 2026-11-16 20:43」，接著是 12 個十六進位數字，
完整指紋一次 Copy 即得，「listed here」）。同一 run 的兩個檔案是一個 run，從不被當成兩個
operation。沒有任何排列方式依測試分數為模型排名：依測試分數排序已在 K8-6d 退役，連同它的角色設定、
它的 Mode C 規則與每個 checkpoint 只取一筆紀錄的規則。每一筆紀錄都仍可在下方的細節區讀取，系統也從不
依測試分數自動選擇模型。

**選取一列**會以一份清單顯示其細節（自 ops-wiring 回合的 B3 起）：模型指紋（12 個十六進位數字，可
Copy）、它的檔案（標題說的是它的 run，同一 run 的兩個檔案標題相同；By family 時，清單顯示其 run 的
多個存檔時，另在「Saved files」列出清單顯示的那些（Task 篩選或搜尋可能顯示較少），各以 Checkpoint 選單的
字詞命名，顯示中的那個寫著「(selected)」，另一個用於診斷的標示「In use (Diagnosis)」，點選另一個即選取它，
因為 Newest first 在它的列中列出它們而圖不列出）、它的資料集與此 workspace 的關係（「the selected workspace's current dataset」，或說明是哪一
個）、它是什麼、operation、parent、family、encoder 與參考配方的關係、作為一列的 Trainer 驗證數值
（從不自成一個方框），以及 **Details ›** 之下的 run 目錄、完整指紋與其 parent 的完整指紋（Parent 列縮短
parent 無法取得的原因時，也在此完整列出）；任何警告以 ▲ 顯示；以及三個分段：

- **Recorded results**（research comparison Stage 6 之前為 "Recorded test results"）：ledger 為這組
  權重記錄的每一筆紀錄，不論資料種類與 role，依量測模式分組、依首次出現的順序排列，每種模式的標籤
  （任務另有說明）在其紀錄上方只出現一次（自 K8-6e.2 起每種模式共用同一種顯示）。**每一筆紀錄都以
  Test 頁顯示保存報告的方式、由同一個紀錄呈現函式畫出**（自 ops-wiring 與 UI 回合起；在此之前
  Models 畫成表格的一列，其細節以「 · 」串起約 24 個指標，以及「Environment: … · Dataset: … ·
  Registered …」）：標題寫出其資料版本（標籤，接著是 role，KG 邊集合或 generated split 則寫種類與
  role，以及版本指紋）與 `registered #N`，或 `runs differ #N` 附「runs under these conditions
  differ」與不同之處（中性；只有當該群組記錄 deterministic algorithms 開啟、執行本應一致時，才以
  琥珀色加 ▲ 與「— investigate」標出），或「comparison incomplete」（從不顯示為一致），並附上該群組
  的調查註記，與 Test 頁列出的相同（誰、何時、發現什麼；無法讀取時寫「The investigation notes cannot
  all be read …」，從不寫「no note is kept」；自同一回合起）。接著是任務的答案，以四個數值呈現
  （pooled MRR、兩個截斷值與 coverage，名稱不帶任務名，由群組標籤說一次，各取四位小數，並說明其計算範圍，
  數值在同一行），然後是它的各列，每列一個
  事實，從不串連：涵蓋率（先寫它計算了什麼，下方再寫來源案例與匯入時的排除）；任務的其他數值
  （附說明的 conservative pooled MRR、每個截斷值家族依 k 寫成一列、macro 與 best-positive MRR）；
  KG link prediction 的指標以白話名稱呈現（「Accuracy (raw > 0)」、「ROC-AUC」、「Average
  precision」、「Loss (the LP head's hinge)」），各取四位小數，單位與分母在其下方只寫一次，或為
  「Not computable」；其他模式的每個指標依記錄原文寫成一列（包括已保存的 Mode C 或 Mode D 紀錄）；
  各項關係各自一列並寫出全名（「Model trained on this graph (R3)
  ● Verified」）；supplied cohort 的 R10 以表格呈現（*unverifiable* 是一個原因，從不是 0），或
  KG 邊集合的 exposure 與其來源，或 generated split 的產生方式；KG 邊集合或 generated split 的計數
  及其單位收在一次點擊之內；執行環境；以及
  登錄資訊（時間、來自哪個執行、其報告；在每次執行各有自己的紀錄之前寫入的紀錄為「not recorded」，
  併入它的報告與它和具名執行之間可能的重疊）。其下唯一的 **Details ›** 收著它如何計算與執行：依記錄
  原文的 score semantics、裝置、deterministic algorithms 開或關、native build，以及任務與 KG link
  prediction 的每個指標原文（「Recorded metrics (N)」），不四捨五入，與每一份匯出相同。**資料集只說一次，以其關係說明**：
  是 workspace 的資料集時寫「Every record below measured the selected workspace's dataset.」（其來源
  由 workspace 選單下方那一行說明），紀錄共用其他來源時在紀錄上方寫一次，只有來源不同時才逐筆寫出。
  每一筆紀錄都會顯示，這些描述不會隱藏或排除任何紀錄。這組權重中無法當作結果讀取的紀錄（自
  K8-6e.1 起）絕不顯示為結果、也不算作結果：紀錄下方是 "▲ 1 record for these weights cannot be read
  as a result; it is kept as written." 與一張小表 Index · Registration · Report · Reason（它未以可讀
  形式帶有的序號或報告 digest 顯示為 "not readable"）；此時分頁標籤為 "Recorded results · 3 (1 not
  readable)"。沒有紀錄時，分段以一行說明狀態並附 **Details ›**，只給一個動作，不指出任何檔案（自 2026-11-24
  起）：「○ No recorded result yet」（此 checkpoint 旁登錄的結果屬於其他權重時是「No recorded result for
  these weights」），接著是「Test this model ›」，它會開啟 Test 頁並選好此 workspace 與 checkpoint。
  Details 中是原因（此 checkpoint 旁沒有登錄任何結果，這不代表這組權重從未評估過：登錄在同一組權重另一份
  副本旁的結果不會顯示在這裡）與下一步（「Start a test of it with Register when the run ends checked. Its
  result then appears here.」）。唯讀檢視則直接說明記錄結果是操作者控制項，沒有動作。沒有東西可計數的
  分段名稱不顯示「· 0」。唯讀檢視列出同樣的項目，取自該 route，包括群組的註記（其回答中
  的 `contest.notes`、`contest.notes_readable`）；
- **Usage history**：每一個已列出的 cohort version 的使用紀錄中提及此 checkpoint 的項目，最新的在前：
  測試執行與登錄，以及 K8-6d 之前留下的模型載入，依其記錄內容顯示（「ordered by」加上它記錄的指標名稱，
  以及它的 scoring semantics）。測試執行讀作任務在已排名案例上的第一個指標，或其他模式的標籤與案例數，
  接著是執行方式，再來是收在「Recorded metrics (N)」之後、它記錄的每個指標（未記錄任何指標時為
  「no metric recorded」）。使用紀錄尚未記錄模式之前寫入的項目讀作「Measurement mode not recorded」
  （自 K8-6e.2 起；在此之前讀作 Mode C）；
- **Results**（自 research comparison Stage 8b 起）：**This family**（選取模型的 family，在此
  workspace 內）或 **This workspace**（在其中找到的每個結果：列出其模型的 checkpoint，或持有其紀錄的
  ledger）的每個結果，由唯一的結果服務（即 `scripts/export_results.py` 匯出的那些列）在開啟此分段時
  讀取，按 **↻ Read again** 再讀一次。不在任何列出之 workspace 中的結果（沒有任何列出的 ledger 登錄、
  其權重目前也未被列出的保存報告：已搬移，或 `last.pt` 被覆寫）也列在 This workspace 之下，其模型讀作
  「Unknown」並附原因；表格上方那一行在兩種範圍下都會計數這類結果，因此沒有任何結果被隱藏。
  **Protocol**、**Data kind**、**Role** 與 **Environment** 篩選它們，各自提供此範圍內出現的值（沒有值的
  欄位不提供選項）。每個協議一張表，依執行時間最新在前（即服務的列出順序，因此沒有任何
  排名；沒有依任何指標排序，任務紀錄的預設順序仍是擁有者未決的項目，BACKLOG 63）。每一列：結果的名稱
  （執行時間與報告的 12 位十六進位；兩個名稱會讀起來相同時，例如同一模型在同一分鐘內執行兩次且報告位元組
  相同，改用精確到秒的時間，再不足時改用 run id 自己的最後一段；其 Compare 選項與欄首寫的是同一個名稱）、
  模型（指紋與種類；在 This workspace 下另列其 family）、資料（標籤、種類與 role）、依該協議紀錄
  的顯示方式呈現的指標（任務的兩個指標；KG link prediction 的每個指標各占一欄，欄首為其白話名稱，例如
  「ROC-AUC」，數值取到小數點後四位，每個指標的單位在表格下方只說一次；其條件群組的各次執行在某指標上
  不同時，該指標不四捨五入；其他協議則列出每個指標的記錄原文）、狀態（報告已保留，或「Report not available (ledger record
  only)」；已登錄、未登錄或併入的紀錄；▲ 他處的報告位元組不同；其條件群組比較的情形）、紀錄中有的
  exposure（KG 邊集合的讀法，supplied cohort 的 R10 收在一次點擊之內；generated split 的關係是其分配
  方式的，不做比較）以及執行環境。每個無法讀取的項目都附原因列在表格下方，不受範圍與篩選影響。
  **Compare** 將 **Chosen results** 中的前五個並排，每個結果一欄、欄首寫出其名稱與協議，預設開啟
  **Differences only**，關鍵的組別在前：結果、模型（stage、task、operation、parent、family、encoder、與參考配方的關係、
  能力與每個 spec 值；stage、encoder 的種類與 task 只在模型自己的列中出現一次，不再出現在 spec、能力或訓練
  設定之下）、記錄的與實際生效的訓練設定以及 weight transfer 與 loss identity（同一 base 的兩組可在此
  核對是否從相同的下游權重開始）、資料的識別與 role、量測、執行環境、exposure 與每個指標，皆依記錄原文，
  每一組只出現一次，順序為結果、模型、資料與指標，然後是訓練設定、量測、執行環境、exposure 與內容參照
  （自 ops-wiring 與 UI 回合起）。**關鍵的列在前，其餘收合**（自 6a2d52e 的審查起）：每一組只顯示其
  關鍵的列（結果、模型與資料自己的欄位，以及該協議表格以欄顯示的指標），其餘收合在組名之下，組名寫出
  收合了多少列（「Metrics · 15 more rows ›」）；訓練設定、量測、執行環境、exposure 與內容參照整組收合
  （「Training settings · 30 rows ›」）。點一下即可展開，並維持你離開時的狀態；每個收合的值都仍在表格中、
  不經四捨五入，也都在匯出中。**Differences only 只比較一列所適用的格子**：其他協議的指標與其他
  資料種類的欄位不算差異，因此這樣的列也會隱藏，並另外計數（「… that apply to one result only」）。
  **每個事實只出現一次**（自同一回合起）：兩個欄位在每一欄都記錄相同的事實（例如樣本的 digest 同時在
  資料識別與其內容參照中，KG 邊集合的 pairs 數同時在其識別與計數中，loss 權重同時是學習設定與 loss
  identity 的一項）時，只在第一個顯示，後面那一列寫「same as <第一列>」；parent 與 family 的訓練 run
  以 run 的字眼寫出（「probe-base · 2026-11-10 11:05」），run id 放在提示中。很長的值（配方來源、
  spec 或能力的 JSON）在打開之前只佔一行，其摘要從該列各值共同的開頭之後開始（「…disease run_*.sh
  script…」）；值只在空白處或其自身的分隔符號（/、_、@）之後換行，從不在一個 token 中間斷開。每一列以字詞命名（指標依表格的名稱，學習設定依 Training 頁的標籤；紀錄中的鍵放在該列的 title），巢狀設定的每個項目各成一列，
  因此其中的差異自成一列。不計算任何差值，每一列指標只屬於一個協議（其他協議的結果在該列讀作
  「another protocol」）。每種缺值各有其字詞：沒有來源的欄位讀作「Unknown」並附原因（每個欄位只寫一次
  原因：其餘各列讀作「Unknown」，原因放在其提示中；除非其他欄在該列不同，**Differences only** 會隱藏
  這樣的列），記錄為 null 的值讀作「none」，結果的紀錄中完全沒有的
  欄位讀作「not recorded」，不適用於該結果資料種類的欄位讀作「not applicable」（KG 邊集合的 exposure 定義
  與計數、R10，以及只有另一種資料種類才記錄的資料識別、計數或內容參照項目）。比面板寬的五欄在表格
  內橫向捲動，Field 欄固定在左側，除了表格底部的捲軸，表格頂端也有提示與一條隨之捲動的捲軸（自
  ops-wiring 回合的 B3 起）；每一組列各自是一個列群組。五個只是這個檢視的上限，選取本身不設上限。**Export** 把每個選取的結果或所有顯示的列（包括其中無法讀取的項目）不設上限地，以匯出唯一的
  序列化器（即 `scripts/export_results.py` 的欄位與位元組）寫成新的 CSV 或 JSON 檔供下載。讀取結果會開啟每個 workspace 的 checkpoint，因此這些都是操作者控制項（§4.13）：被拒絕的
  請求不讀取也不列出任何東西，並說明原因。在此頁面跨 workspace 比較結果尚未建置；在機器上，
  `scripts/export_results.py` 可合併多個 workspace。

**Load this model** 是共用的 Load（與 Diagnosis 的「Change model…」相同的確認；確認開啟時會蓋住
細節區，不論視窗多矮，它的按鈕都留在表格下方的可見範圍內；按 Close 回到細節區，且仍選取同一個
checkpoint）。選取了它可以提供服務的一列之後，旁邊會以白話說明它的作用（「Serves this model for
diagnosis once you confirm.」；已產生的結果保留自己的身分，由確認畫面說明）；選取之前什麼也不寫。對 base 以及紀錄無法讀取的檔案，它在讀取任何東西之前就是停用的，原因寫在旁邊（沒有
model spec 的檔案為「Record not readable: written before the model spec: not readable by this
build; start a new run.」）。Load 不會寫入任何使用紀錄。頁面在顯示時、更換 workspace 時以及
每一次 Load 之後讀取，
包括沒有改變任何服務內容的 Load（重新載入被拒絕、再次載入正在使用的模型），因此期間發生的變化會顯示
出來；頁面上沒有任何東西依計時器執行。

**上下堆疊時**（視窗寬不大於高，或寬度不足以並排，各區域上下堆疊；見〈導覽〉的版面規則），選取一列會捲動到它的細節區並把鍵盤焦點
移到那裡；細節區標題列的 **↑ Back to the list** 會回到該列。

### ⚙ Settings 與執行環境那一行

**Settings** 自 2026-11-16 起有兩個面板：左邊（窄版時在上方）的 **Data locations**，在這裡選擇、
檢查、儲存並套用 workspaces 資料夾、結果 registry、匯入資料夾與訓練證據資料夾（§4.12）；右邊的
**Runtime settings**。自 2026-11-25 起有第三個面板 **Display**（「this browser only · any viewer can
change it」；它們那一欄夠寬時在 Runtime settings 旁邊，例如 1850 x 960 的視窗，否則在它下方，並先讓出
空間，最少保留標題與選項，讓 Runtime settings 保有它的空間；上下堆疊時在最後），
放這個瀏覽器自己的選擇：**Training's Parameters**，Training 把兩個面板上下堆疊時 Parameters 一開始的
樣子（Shown，預設；Folded；Automatic；見 Training 頁面）。這個選擇只存在這個瀏覽器（它的 local
storage；瀏覽器拒絕儲存時，它保持到頁面重新載入為止），並立即生效：已經開著的 Training 頁面（除非你在
那裡按過 Hide 或 Show）以及這個瀏覽器之後開啟的每個頁面。它完全不經過伺服器，所以沒有 Apply、沒有鎖，
唯讀的檢視者也能更改。第一次啟動時寫「○ Nothing is set yet. Each folder is needed only by what its row names.」並附
**Details ›**，並為每個必要的列提供建議資料夾；其他
頁面照常開啟，需要某個資料夾的頁面會在自己的位置說明，並指向 Settings › Data locations。

**Runtime settings**（自 ops-wiring 這一輪的 B5 起是一個面板）先說明正在執行的與已儲存的：**Allocator
now**，這個後端啟動時使用的 CUDA 記憶體配置器，從它自己的環境讀出（啟動時已儲存的 preset、啟動
環境中設定的配置器（附上變數名稱），或沒有設定：PyTorch 的預設）；**Allocator saved**，下次啟動
會套用的 preset，兩者不同時寫「▲ Not running yet: Restart Backend applies it」，啟動環境中設定的
配置器優先時寫「▲ The launch environment's setting overrides it …」（在那裡設為空值的配置器變數
也算這樣的設定）；**torch.compile saved**，Training 頁面啟動、接續或分支一個 run 時會讀取它
（Fine-tune 不讀取）；以及 **Acceleration**，「○ Not implemented yet」（新的加速工作暫緩，沒有
任何開關，每個 run 的紀錄保留它實際使用的內容）。下方是兩個欄位，每次開啟頁面都顯示已儲存的值：**Memory allocator**（每個 preset
以文字說明、名稱寫在旁邊：Driver memory pool（`cuda_async`，預設）、Expandable segments、Native
rounded、Native no tuning；後端啟動時讀取一次）與 **Compile the model (torch.compile)**（實驗性；
尚未以目前唯一建置的架構 GATv2 量測過）。接著是 **Apply Settings**（儲存兩者；尚未儲存的變更會寫在
它們下方）、**Restart Backend**（GPU 工作執行時停用，原因寫在旁邊；重啟會先停止服務，如 §4.11）與
**Stop service**（自 2026-11-16 起：從桌面項目啟動的服務沒有可以停止它的終端機）。Stop service 先詢問
一次（「Stop the service? …」，Stop service now 或 Cancel），GPU 工作執行時停用，然後經由後端有序的停止
（SIGTERM 啟動的那一個）停止後端；記錄中會寫明（「Stopping the service (pid N): asked for by Stop service
in Settings.」）。再從桌面項目或 `launch_shepherd.sh` 啟動它。對唯讀的瀏覽器，這兩個欄位不能更改，
每個按鈕都會顯示鎖，旁邊是短語「Operator controls only」，它會打開 D8 的原因。

**執行環境那一行**在每個頁面的底部，先寫問題的後果：會限制你在此能做之事的問題各自一行，例如
「▲ No CUDA device visible: GPU training is unavailable. Check the driver and CUDA libraries.」（失去
某項能力時為紅色 ✕，例如「GNN scoring cannot run: torch is not importable.」）；其他問題在同一行摘要中
逐一點名，例如「▲ Also: slower PyG kernels, the CPU vector index unavailable.」；沒有問題時寫
「Runtime: every checked module imports.」。最後一行結尾的 **Details ›** 內有每個問題的原因與版本
（torch、CUDA、PyG、原生擴充、Voyager）。匯入失敗的錯誤文字不會顯示在頁面上，而是寫入服務日誌，
Details 中該問題的那一列會說明這一點。`GET /api/v1/system/runtime` 在其 `issues` 清單中回傳這些句子，並在 `issue_parts`
中回傳它們的各部分。

## 4.15 PyTorch Geometric 的版本（自 Batch 1 起，2026-10-26）

**PyG 的純 Python 本體 `torch_geometric` 已納入 lock**（BACKLOG 50）。`pyproject.toml` 宣告
`torch-geometric==2.8.1`，`uv.lock` 記錄它以及它所需要的套件（aiohttp 3.14.5 及其相關套件、
pyparsing 3.3.3、xxhash 4.0.2：與 M5 GB10 驗收時的版本相同）。`uv sync --inexact`，以及因此
`deploy.sh` 與 `deploy.cmd`，會安裝它；部署腳本不再另外安裝，只確認它能匯入。一般的 `uv sync`
不再移除它（但仍會移除原生擴充與 cuVS，所以請保留 `--inexact`）。

**它的原生擴充維持依平台各自取得**：pyg-lib、torch-scatter、torch-sparse、torch-cluster 來自
與已安裝 torch 對應的 data.pyg.org 索引（腳本現在由已安裝的 torch 推導
`https://data.pyg.org/whl/torch-<torch.__version__>.html`，不再另外寫一次版本），在 ARM 上則來自
預編譯 release 或本機編譯（`PYG_ARM_STRATEGY`）。它們的版本因平台而異（GB10 的預編譯 pyg-lib 為
0.6.0，x86 索引為 0.8.0），由探針的 A1、A5 記錄，不固定。

**ARM + CUDA 的安裝路徑**（`deploy.sh` Stage 3；自 research-comparison Stage 2a 起，BACKLOG 70、71）。
data.pyg.org 沒有 aarch64 wheel，所以由選單或 `PYG_ARM_STRATEGY` 在預編譯 release（`pull`）、原始碼
編譯（`compile`）、`skip` 與 `abort` 之間選擇；沒有終端機也沒有設定時，與以前一樣為 `skip`。

- **pull 失敗時預設停止。** pull 會下載 `deploy.sh` 中固定的 release 檔案（`PYG_RELEASE_TAG`，每個
  CPython 標記一個 SHA-256），核對 SHA-256，以檔案路徑精確安裝其中的四個 wheel（`--reinstall
  --no-deps`），再核對實際安裝的內容。任一步失敗，部署即停止並指出是哪一步：此主機不能用這個
  release（exit 11：主機的 torch 或 CUDA 與 release 不同，即「Case B」，或 release 沒有對應其 Python
  的檔案）、下載失敗（12）、checksum 不符或無法計算（13；這樣的下載絕不會被報告為已核對）、安裝
  失敗（14），或核對失敗：無法證實已安裝的擴充就是 release 的 wheel（15）。若 wheel 已安裝且核對
  通過，但來源收據（見下）無法寫入，則以 17 停止，也不會改為編譯：編譯的收據也會寫在同一個位置。
- **`PYG_ARM_ON_PULL_FAILURE=build`** 允許 pull 失敗時改由原始碼編譯，非互動執行也適用；預設為
  `stop`。在終端機上，於選單選擇 pull 時會當場詢問一次；pull 開始之後不會再等人回應。無法辨識的
  值會在任何動作之前被拒絕（exit 4）。Stage 2a 之前，pull 失敗，以及在 Case B 主機上設定
  `PYG_ARM_STRATEGY=pull`，都會不經詢問直接改為編譯；現在兩者都需要這個設定。
- **原始碼編譯**（`compile`，或在允許時於 pull 失敗後：`scripts/build_pyg_arm.sh`）以
  `--no-cache-dir` 編譯全部四個套件，每次執行都放進 `PYG_WHEEL_OUT`（預設 `~/pyg-wheels-arm`）底下
  一個新的目錄（之前執行留下的目錄保持原狀）。只有四個都編譯成功時才安裝，而且只以檔案路徑安裝
  這次編譯出的四個 wheel（`--reinstall --no-deps`）；接著確認每個都能匯入、已安裝的內容正是這些
  wheel，之後才寫入收據。編譯（2，不安裝任何東西）、安裝（3）、匯入或核對（4）失敗，或收據無法
  寫入（5）時，以非零值結束。`SCATTER_SPEC`、`SPARSE_SPEC`、
  `CLUSTER_SPEC`、`PYGLIB_SPEC` 指定各套件的來源：套件索引的需求（`torch-scatter==2.1.2`）、VCS
  網址（`git+https://github.com/pyg-team/pyg-lib.git@0.6.0`）或本機的 sdist 或原始碼目錄；`deploy.sh`
  會原樣傳遞。未指定時，編譯腳本取 data.pyg.org 索引為已安裝 torch 列出的最新 pyg-lib 標籤，其他
  三個用不帶版本的名稱，因此編譯結果可能與 release 的版本不同；收據會記下實際解析到的版本。在
  `compile` 下，在安裝之前就停止的編譯（沒有安裝任何東西）會被指出，部署照常繼續，與以前相同。
  編譯一旦安裝了它的 wheel，安裝、匯入或核對失敗都會讓部署停止（exit 16：已安裝的內容未經核實），
  收據無法寫入也會停止（17）。pull 失敗後經允許改跑的編譯也是如此；而如果該次 pull 已經安裝了
  release 的 wheel（其安裝或核對失敗），接著的編譯若未完成，部署同樣停止（16），因為那些 wheel
  仍以未經核實的狀態留在環境中。
- **核對**（`scripts/validate_pyg_ext.py --check-wheels`，實作在 `src/utils/pyg_native_check.py`）：
  每個已安裝套件的版本，以及每個已安裝原生函式庫的 SHA-256，都必須等於其 wheel 的。只有上述兩條
  路徑會執行它：Linux 索引路徑（x86，或沒有 CUDA）與 Windows 的 `deploy.cmd` 照舊依名稱從
  data.pyg.org 索引安裝，**不在**這項核對的範圍內。
- **來源收據。** 核對通過後（編譯則還要每個擴充都能匯入），兩條路徑都會寫入
  `.venv/share/shepherd-advanced/pyg-native-receipt.json`；它不屬於任何套件，所以 `uv sync --inexact`
  不會移除它（有測試實際執行 uv 證明）。收據只寫在虛擬環境中：編譯腳本若以非虛擬環境的 Python 為
  目標，就不寫收據，並明白說出來。每個 wheel 記錄：
  所要求的來源（套件索引的名稱與版本條件、VCS 網址及其解析到的 commit，或本機來源的 SHA-256；pull
  則為 release 標籤、檔名與其 SHA-256）、解析到與已安裝的版本、wheel 的 SHA-256，以及已安裝原生
  函式庫的數量、各自的摘要與彙總摘要。兩條路徑都以同一種寫法記錄編譯時所對應的 torch 與 CUDA 版本
  （torch `2.10.0+cu130`、CUDA `13.0`）：編譯記錄其目標環境的版本，pull 記錄 release 宣告的目標。
  編譯另外記錄 nvcc、gcc、g++ 的版本號（絕不記錄它們的版本說明文字，因為其中可能含有路徑或人名），
  以及 `TORCH_CUDA_ARCH_LIST`、`FORCE_CUDA`、`MAX_JOBS`；release 不帶編譯器資訊，這些記為未知。
  不記錄任何路徑、使用者名稱或網址中的認證資訊。收據以已安裝原生函式庫的摘要為鍵：
  `scripts/validate_pyg_ext.py`（或 `--receipt`）會逐一列出目前安裝的內容是否就是收據所記錄的；
  之後從別處安裝的版本會顯示為不符，絕不會被當成收據所記錄的那一份。它只是紀錄，不是關卡：任何
  地方都不判定版本。
- **每次執行記錄的內容**（自 research-comparison Stage 2b 起，BACKLOG 71）。訓練寫入每個 checkpoint、
  量測寫入每份 manifest（因此也進入每筆帳本紀錄）的執行環境，以及探針的 A1，都把每個擴充記為一個
  元件：是否已安裝、能否匯入、套件版本、原生函式庫的數量與彙總 SHA-256（因此同一版本的兩個建置
  可以區分），以及只有在上述收據與目前安裝的內容相符時，才記錄收據的路徑（route）、所要求與解析到的
  來源、wheel 的 SHA-256、torch 與 CUDA 版本、編譯器版本與旗標；否則記為「not recorded」並說明原因。
  PyG 在某個運算是否實際使用了某個擴充並未被觀測，記為未知。不記錄本機上的任何路徑，也不記錄
  wheel、函式庫或發行版資產（release asset）的檔名（由它們的 SHA-256 識別）；所要求來源的 URL
  會去除使用者名稱、密碼、查詢字串與片段後保留。Models 與 Test 頁面以「Native build」顯示這個身分：
  先一行概要，再每個元件一行，兩頁相同（自 ops-wiring 與 UI 回合起由同一個紀錄呈現函式畫出）；在此之前
  寫入的紀錄顯示「not recorded」。每個元件紀錄中的
  所有事實（包括各狀態、fallback 原因與來源事實）也會出現在 API 的紀錄檢視（`components`）、結果查詢、
  Models › Results 的 Compare（每個事實一列）與匯出中（自審查修正 RC-P2-1 起）。這適用於
  每一條安裝路徑，包括 Linux 索引路徑與 `deploy.cmd`；只有收據是兩條 ARM 路徑才有的。
- **已驗證的範圍**：這些路徑在測試中以替身取代 ARM 主機、GitHub、pip 與編譯器執行
  （`tests/unit/test_deploy_pyg_route.py`），屬於軟體模擬。各路徑只有在 GB10 上實際跑過才算在那裡
  驗證過。Stage 2a 之後，兩條 ARM 路徑已在 GB10 上各跑過一次，版本為 `claude/research-comparison` 的 `e60f23e`
  （已於 #133 合併）：預編譯下載於 2026-11-11，四個擴充全部本地編譯於 2026-11-12，各自使用新建的環境，
  收據也都相符（`docs/working/research-comparison-acceptance-2026-11-12/`）。下載失敗時的停止、
  改為編譯的退路、錯誤的 wheel 與不相符的收據，仍只有軟體模擬。

**已驗證的組合**：`torch_geometric` 2.8.1，搭配 torch 2.10.0+cu130 與預編譯 ARM release 的擴充
（pyg-lib 0.6.0、torch-scatter 2.1.2、torch-sparse 0.6.18、torch-cluster 1.6.3），見 M5 於 `b14c4de`
的 GB10 驗收；`e60f23e`（已於 #133 合併）再次驗證這組版本，並另以本地編譯（pyg-lib 0.8.0，其餘三個與
release 同版本）通過驗收。自 Batch 1 起，`deploy.sh` 從 lock 安裝這組版本，已於 GB10 以 `0bc5178` 檢查
（2026-10-26：A1–A5 通過，A5 與提交的 lock 相符，PyG 原生檢查 5/5；
`docs/working/batch1-acceptance-2026-10-26/`）。Windows 的 `deploy.cmd` 尚未實跑。M4 的驗收用的是
2.8.0.post1，其證據只屬於那個環境。拉取後，
`uv sync --inexact` 會把已安裝的 2.8.0.post1 換成 2.8.1：這是環境變更，之前做的驗收不會延續過來。

**A5 的說法**：已安裝的 `torch_geometric` 版本不同時，會列出兩個版本；專案宣告了但沒有安裝時，
會列出 lock 的版本；這兩種情況下 A5 都不再顯示「已安裝版本與 lock 相同」。自 K8-7（2026-11-08）
起，A5 不再記錄 DataLoader worker 的 socket 能否放在暫存目錄之下，也不再印出 TMPDIR 提示：本版
沒有任何東西會啟動 DataLoader worker。它的其他事實（與 lock 的比較、環境）不變，較早的報告則保留
它們當時記錄的這項事實。

**這裡固定的是目前正式部署的組合，不是對 PyG、torch 或 CUDA 版本的永久限制。** 版本只存在於
依賴與部署層：訓練、推理與 UI 的程式都不檢查套件版本（執行時的檢查只問 torch 與 PyG 能否匯入），
也不會因版本不同而拒絕模型：載入與續訓依模型契約判定。

**升級** PyTorch、CUDA 或 PyG（例如目前的組合不再維護時）走同一套入口：

1. 在 `pyproject.toml` 中修改 torch、torchvision、torchaudio 與 torch-geometric 的版本；換 CUDA
   時，一併修改 PyTorch 的 wheel 索引（`pytorch-cu130` 的名稱與網址）。
2. 執行 `uv lock`，再用 `deploy.sh`／`deploy.cmd` 重新部署。PyG 擴充的索引會自動跟隨已安裝的 torch。
3. 在 ARM 上，預編譯擴充 release（`deploy.sh` 中的 `PYG_PREBUILT_*`）只對應一組 torch 與 CUDA。
   其他 torch 會改走原始碼編譯（`scripts/build_pyg_arm.sh`，依已安裝的 torch 編譯；選 `compile`，
   或 `pull` 並設定 `PYG_ARM_ON_PULL_FAILURE=build`）或替代實作，因此這個 release 不會擋住升級；
   發布新的 release 並更新那四個值是可選的。
4. 執行部署探針並保留其記錄；驗證依升級實際改動的範圍進行，不重跑所有歷史驗收。新的組合驗證後
   成為新的基準，較舊的驗收只屬於它當時的環境。

不設舊環境專用的第二條管線，也不維護歷史版本相容矩陣。

**Launcher 的可選加速套件**（`--flash-attn`、`--xformers`、`--sage-attn`）是可選的第三方插件，
不在本專案原生支援範圍內，也不列入 `uv.lock`。**啟動只在該加速套件自己的旗標要求時才安裝它**
（2026-11-19 起）：`configs/deployment.yaml` 中平台的偏好順序（x86 上 FlashAttention 排第一）與
`--attention-order` 只在已安裝的加速套件中選用，不論有沒有 CUDA，都不會因此安裝任何套件。缺少的
加速套件會被略過，並以一行說明如何安裝（用它的旗標啟動一次），啟動接著使用順序中的下一個；
`--no-auto-install` 也會關掉旗標的安裝，此時旗標只會使用已安裝的加速套件。它們用
`python -m pip` 安裝；部署腳本建立的 `.venv` 原本沒有 pip，但 ARM 原始碼編譯流程
（`scripts/build_pyg_arm.sh`）會把 pip 裝進去。現在每次安裝都會帶上由 `uv export` 從 `uv.lock`
匯出的 constraints（`scripts/launch/shep_launch.py` 的 `pip_install`）：需要另一個 torch、或任何
lock 內套件其他版本的加速套件，會被 pip 拒絕而不安裝，launcher 會在沒有它的情況下繼續；無法產生
constraints 時（`PATH` 上沒有 `uv`、沒有 `uv.lock`），一律不安裝。加速套件自身帶來、而 lock 沒有的
套件，照常安裝。沒有任何模型路徑使用這些套件（ARCHITECTURE §9）。

---

## 總結：部署檢查清單 ✅

### Windows x86 + Blackwell

- [ ] ✅ Python 3.12 安裝
- [ ] ✅ CUDA 13.0 安裝
- [ ] ✅ PyTorch 2.9.0 + CUDA 正常
- [ ] ✅ PyTorch Geometric 正常（`torch_geometric` 來自 `uv.lock`，§4.15）
- [ ] ✅ FlashAttention-2 安裝成功
- [ ] ✅ Voyager 可用 (CPU vector search)
- [ ] ✅ 所有單元測試通過
- [ ] ✅ 模型可訓練（檢查VRAM使用）
- [ ] ⚠️ 儀表板使用 Gradio 6.30.0（拉取後執行 `uv sync --inexact`）：Windows 後端尚未測試（§4.10）

### ARM + Blackwell (DGX Spark)

- [ ] ✅ 架構確認為 aarch64
- [ ] ✅ CUDA 13.0 可用
- [ ] ✅ PyTorch 2.9.0 ARM build 正常
- [ ] ✅ PyTorch Geometric 可用（`torch_geometric` 來自 `uv.lock`；擴充為預編譯或本機編譯，§4.15）
- [ ] ⚠️ 注意力後端已降級（xformers或SDPA）
- [ ] ✅ Vector Index: cuVS (GPU) 或 Voyager (CPU fallback)
- [ ] ✅ 統一記憶體正確識別
- [ ] ✅ 模型可訓練（檢查128GB優勢）
- [ ] ✅ 儀表板使用 Gradio 6.30.0（拉取後執行 `uv sync --inexact`；`/ui` 可載入，§4.10）

---

**下一步**: 參考 TODO 清單開始開發！

**版本**: v3.2
**維護**: 隨著套件更新持續更新本指南