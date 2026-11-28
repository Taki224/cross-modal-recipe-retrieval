# Cross-Modal Recipe Retrieval

**Aligning Food Images and Long-Form Recipes via Lightweight Residual Adapters, LongCLIP, and Multi-Modal DAR Alignment**

[![Python 3.12+](https://img.shields.io/badge/python-3.12%2B-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-ee4c2c.svg)](https://pytorch.org/)
[![PyTorch Lightning](https://img.shields.io/badge/Lightning-2.x-792ee5.svg)](https://lightning.ai/)
[![FastAPI](https://img.shields.io/badge/FastAPI-UI-009688.svg)](https://fastapi.tiangolo.com/)

**Authors:** Bálint Takács · Levente Lukács · Olivér Reményi

---

## 1. Introduction & Motivation

Standard food-recognition models map a dish photograph to a static class label (e.g., *"spaghetti carbonara"*). In real culinary applications, users want the **complete recipe** — title, structured ingredients, quantities, and cooking instructions — retrieved directly from a single photo.

Cross-modal retrieval solves this by projecting dish images and recipe text into a shared 768-dimensional embedding space for fast cosine-similarity search over a **2-million-recipe corpus**. However, standard vision-language backbones such as CLIP impose a **77-token text limit**: a dish title and a handful of ingredients exhaust the entire window, forcing truncation of cooking instructions and secondary ingredients.

To overcome this constraint, this project delivers an **end-to-end research and engineering pipeline** that:
1. **Expands text context to 248 tokens** using **LongCLIP (ViT-L/14)** to encode structured full recipes (`Title + Ingredients + Instructions`).
2. **Curates a 74,000-pair multimodal dataset** from Food101, ISIA Food-500, and Food.com 2M via a **three-stage quality filtration pipeline** (LongCLIP text ranking, SigLIP pair scoring, and local VLM verification).
3. **Introduces DAR (Data Augmentation for Recipe retrieval)**: foreground food segmentation via **Meta's Segment Anything Model (SAM ViT-H)** paired with **Llama 3 visual dish descriptions**, optimized with **Multi-Level Circle Loss**.
4. **Trains parameter-efficient residual bottleneck MLP adapters** on top of frozen encoders, recovering **+7.0% absolute Recall@1** over Zero-Shot LongCLIP while keeping training fast and VRAM-efficient.
5. **Serves interactive retrieval** over a pre-computed 2M-recipe vector index through a **FastAPI web application**.

---

## 2. End-to-End System Architecture

```mermaid
flowchart LR
    subgraph Data["1. Data Curation & Filtration"]
        A["Food101 + ISIA-500<br/>(~150k Images)"] --> C["3-Stage Filter<br/>LongCLIP → SigLIP → VLM"]
        B["Food.com Corpus<br/>(2M Recipes)"] --> C
        C --> D["74k Clean Image–Recipe Pairs"]
    end

    subgraph DAR["2. DAR Augmentation"]
        D --> E["SAM ViT-H<br/>Foreground Food Crop"]
        D --> F["Llama 3 (Ollama)<br/>~30-Word Visual Description"]
    end

    subgraph Train["3. PEFT Adapter Training"]
        E & F & D --> G["Frozen LongCLIP ViT-L/14<br/>(248-Token Context)"]
        G --> H["Residual MLP Adapters<br/>x + MLP(x)"]
        H --> I["InfoNCE / Multi-Level<br/>Circle Loss"]
    end

    subgraph Serve["4. Indexing & Web UI"]
        I --> J["2M Recipe Vector Index<br/>(L2-Normalized 768-d)"]
        K["Uploaded Dish Photo"] --> L["FastAPI /retrieve"]
        J --> L
        L --> M["Top-K Full Recipes"]
    end
```

---

## 3. Datasets & Three-Stage Filtration Pipeline

### Raw Data Sources
| Dataset | Scale | Role |
| :--- | :--- | :--- |
| **Food101** | ~101,000 images (101 classes) | Primary visual dish corpus |
| **ISIA Food-500** | ~50,000 filtered images (500 classes) | Expanded visual & categorical diversity |
| **Food.com Recipe Dataset (2M)** | >2,000,000 recipes | Text corpus (titles, ingredients, instructions) & retrieval index |

### Quality Filtration (Removing Keyword Noise)
Naive keyword matching between image categories and a 2M-recipe database introduces severe false positives (e.g., matching *"chocolate cake frosting"* to *"chocolate cake"*). We built a resumable, deterministic three-stage filter:

1. **Stage 1 — LongCLIP Text-to-Text Ranking:** Candidate recipes are ranked against canonical dish descriptions, filtering exclusionary terms (e.g., *frosting*, *glaze*, *sauce*).
2. **Stage 2 — SigLIP Image–Recipe Scoring:** `google/siglip-base-patch16-224` scores every image against the recipe's title and ingredients; pairs below the quality floor or category 75th percentile are rejected.
3. **Stage 3 — Local VLM Verification:** Borderline pairs in the uncertainty band are verified for visual plausibility using a local Vision-Language Model via Ollama; high-confidence pairs are auto-accepted.

**Scaling Yield (8k → 74k):** Strict zero-reuse deduplication and a 500-recipe search cap initially yielded only **8,160 pairs** across 403 categories. Removing the pool cap and allowing controlled reuse (up to 5x per high-quality recipe across distinct images) scaled the training set to **74,000 clean pairs**.

### DAR: Multi-Modal Data Augmentation
To improve fine-grained visual discrimination (e.g., distinguishing *calzones* from *pizzas* or *goulash* from *beef stew*):
* **Visual Augmentation (SAM ViT-H):** Segments the central food item and masks out clutter (plates, tables, backgrounds) with a clean white background.
* **Textual Augmentation (Llama 3 via Ollama):** Translates abstract recipe text into a concise **~30-word visual description** focused on plating, colors, and textures.

---

## 4. Model Architecture & Training Objectives

### Parameter-Efficient Residual MLP Adapters
Rather than fine-tuning all parameters of ViT-L/14 (risking overfitting and high GPU cost), we keep the LongCLIP image and text encoders **frozen** and attach lightweight residual bottleneck adapters to both modalities:

$$\text{Embedding}_{\text{adapted}} = x + W_2\,\text{ReLU}(W_1 x + b_1) + b_2$$

* **Zero-Initialized Output Projection ($W_2 = 0, b_2 = 0$):** Training begins at the exact pretrained CLIP/LongCLIP identity mapping for smooth convergence.
* **Structured Input Template:** `Title: <title>\nIngredients: <up to 20 items>\nInstructions: <binary-search truncated to 248 tokens>`, guaranteeing titles and ingredients are never dropped.

### Loss Formulations
* **Symmetric InfoNCE Loss (Phases 1 & 2):** Optimizes bidirectional image-to-text and text-to-image cosine similarity across the batch with a learnable temperature parameter (initialized at `0.07`).
* **Multi-Level Circle Loss (Phase 3 DAR):** Jointly aligns four cross-modal views per batch (`margin = 0.25`, `gamma = 80`) to weight hard negatives dynamically:
  1. Original Image $\leftrightarrow$ Original Recipe Text
  2. SAM-Cropped Image $\leftrightarrow$ LLM Visual Imagination
  3. Original Image $\leftrightarrow$ LLM Visual Imagination
  4. SAM-Cropped Image $\leftrightarrow$ Original Recipe Text

### Experimental Configurations
| Phase | Backbone | Context | Bottleneck Dim | Train Pairs | Loss Function |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **Phase 1 Baseline** | CLIP / LongCLIP ViT-L/14 | 77 / 248 | 256 | 5,000 | Symmetric InfoNCE |
| **Phase 2 Precision** | LongCLIP ViT-L/14 | 248 | 64 | 8,000 | Symmetric InfoNCE |
| **Phase 2 Scale** | LongCLIP ViT-L/14 | 248 | 64 | 74,000 | Symmetric InfoNCE |
| **Phase 3 DAR** | LongCLIP ViT-L/14 | 248 | 64 | 74,000 (aug) | Multi-Level Circle Loss |

---

## 5. Experimental Results & Analysis

### Quantitative Evaluation
All models were evaluated on a **leakage-free held-out test set of 500 image–recipe pairs** (zero overlapping `image_path` or `recipe_id` with any training split). Alongside **Recall@1 / @5 / @10**, we report a **Custom Weighted Score** awarding 3 points for Rank 1, 2 points for Rank 2, and 1 point for Rank 3 (maximum: `1,500`).

| Model | Context | Bottleneck | Train Pairs | Recall@1 | Recall@5 | Recall@10 | Custom Score (/1500) | Active Train Time |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Zero-Shot CLIP** *(Reference)* | 77 | — | — | 35.6% | 81.2% | 93.6% | 794 | — |
| **Zero-Shot LongCLIP** *(Base)* | 248 | — | — | 25.6% | 70.8% | 86.2% | 619 | — |
| **Phase 1 Baseline** | 77 | 256 | 5k | **33.6%** | **82.0%** | 91.4% | **774** | ~1 min |
| **Phase 2 Precision** | 248 | 64 | 8k | 22.0% | 54.4% | 74.0% | 492 | 5m 56s |
| **Phase 2 Scale** | 248 | 64 | 74k | 32.0% | 80.6% | **92.8%** | 740 | 1h 26m 40s |
| **Phase 3 DAR** | 248 | 64 | 74k (aug) | **32.6%** | 77.8% | 92.6% | 732 | 3h 41m 53s* |

<sub>*Phase 3 DAR wall-clock time reflects 4 forward/backward passes per batch across original + augmented modalities and Multi-Level Circle Loss.</sub>

<p align="center">
  <img src="assets/recall_comparison.png" alt="Recall@1, Recall@5, and Recall@10 Comparison" width="49%" />
  <img src="assets/custom_score_comparison.png" alt="Custom Weighted Ranking Score Comparison" width="49%" />
</p>

### Ablation Studies & Key Technical Insights

1. **Context-Length Trade-off (Attention Dilution):** Expanding CLIP's text context from 77 to 248 tokens enables full-recipe encoding, but spreads positional attention and incurs a **-10.0% zero-shot Recall@1 drop** (35.6% → 25.6%). Fine-tuned adapters recover most of this gap (**+7.0% absolute R@1** over Zero-Shot LongCLIP).
2. **Dataset Scale Ablation (`8k` → `74k`, fixed 64-dim bottleneck):** Scaling training pairs by ~9x produces a **+10.0% absolute Recall@1 gain** (22.0% → 32.0%) and **+18.8% Recall@10 gain** (74.0% → 92.8%), showing that large data volume overcomes narrow adapter bottlenecks.
3. **Adapter Bottleneck Capacity (`64` vs. `256`):** Despite training on 15x fewer pairs, the 256-dim Phase 1 adapter achieves **33.6% Recall@1** (+11.6% over the 64-dim 8k model). Compressing 768-dim multimodal embeddings through a 64-dim bottleneck is an aggressive information filter; future runs should pair 74k/DAR data with a **256–512 dim bottleneck**.
4. **DAR Augmentation & Multi-Level Circle Loss:** Adding SAM background removal, Llama 3 visual imaginations, and 4-level Circle Loss achieves the highest Recall@1 among all 64-dim LongCLIP models (**32.6%** vs. 32.0% InfoNCE).
5. **Training Saturation Dynamics:** Across all phases, training loss plateaus within 15–20 epochs because frozen backbone representations cap intra-category separation. Unfreezing the final 1–2 transformer blocks (`--unfreeze-last-layers 1`) is the logical next step to close the remaining gap to and surpass 77-token CLIP.

### Qualitative Retrieval Example (2M Recipe Pool)

Querying the pre-computed 2-million-recipe index with an unseen pepperoni pizza photograph retrieves semantically aligned pizza and calzone recipes complete with ingredients and cooking directions:

<p align="center">
  <img src="assets/retrieval_example_pizza.png" alt="Pepperoni Pizza Retrieval Example" width="90%" />
</p>

### Training Loss Convergence

<details>
<summary>View training loss curves across all four experimental phases</summary>

| Phase 1 Baseline (5k, InfoNCE) | Phase 2 Precision (8k, InfoNCE) |
| :---: | :---: |
| ![Phase 1 Loss](assets/loss_phase1_5k.png) | ![Phase 2 8k Loss](assets/loss_phase2_8k.png) |

| Phase 2 Scale (74k, InfoNCE) | Phase 3 DAR (74k, Multi-Level Circle Loss, $\gamma=80$) |
| :---: | :---: |
| ![Phase 2 74k Loss](assets/loss_phase2_74k.png) | ![Phase 3 DAR Loss](assets/loss_phase3_dar_74k.png) |

<sub>Note: InfoNCE loss is bounded near $\ln(\text{batch size}) \approx 7.6$, whereas Multi-Level Circle Loss is scaled by $\gamma=80$, converging smoothly from ~80.2 to ~64.7.</sub>

</details>

---

## 6. Quick Start & End-to-End Usage

### Prerequisites
* Python **3.12+**
* [`uv`](https://github.com/astral-sh/uv) (recommended) or `pip`
* NVIDIA GPU recommended for full training & indexing (CPU works for inference and tests)
* Optional: [Ollama](https://ollama.com/) (`llama3` / `qwen2.5vl:7b`) for VLM filtering and DAR text augmentation

### Installation
```bash
git clone https://github.com/Taki224/cross-modal-recipe-retrieval.git
cd cross-modal-recipe-retrieval
uv sync
```
*(Or with standard pip: `pip install -e .`)*

### Option A — Launch the Interactive Web UI
1. *(Optional)* Download the pretrained adapter weights from Hugging Face to run live neural retrieval against the bundled seed corpus (`ui/src/recipes_seed.json`):
   ```bash
   uv run hf download llevi95/dish-to-recipe best_model.pt --local-dir models/checkpoints
   ```
   To search across the **full 2M recipe index** (~3.2 GB fp16 embeddings + IDs + metadata):
   ```bash
   uv run hf download llevi95/dish-to-recipe \
     recipe_index_fp16.npy recipe_index_ids.npy recipe_index_metadata_full.json \
     --local-dir data/indexes
   ```
2. Start the FastAPI server:
   ```bash
   uv run uvicorn ui.src.app:app --reload
   ```
3. Open `http://localhost:8000` in your browser and upload a dish photo (without weights installed, the server gracefully falls back to placeholder output so the UI and API contract can still be inspected).

#### REST API Reference
| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/` | Serves the drag-and-drop recipe retrieval web UI |
| `GET` | `/health` | Health check (`{"status": "ok"}`) |
| `POST` | `/retrieve` | Multipart image upload (`image` field, optional query `?k=3`) → ranked JSON recipes |

```bash
curl -X POST http://localhost:8000/retrieve \
  -F "image=@/path/to/pizza.jpg"
```

### Option B — Reproduce the Full Pipeline End-to-End
1. **Create paired datasets** using the notebooks in `data_creation/phase1/` and `data_creation/phase2/` (expects Food101/ISIA-500 images and `data/datasets/recipe_dataset_2m.csv` from Kaggle `wilmerarltstrmberg/recipe-dataset-over-2m`).
2. **Generate leakage-free train/test splits:**
   ```bash
   uv run python training/split_data.py --test-size 500 --seed 42
   ```
3. **Train adapter phases** (individually or via the orchestrator):
   ```bash
   # Phase 1 Baseline (5k, 256-dim bottleneck)
   uv run python training/train_phase1.py --bottleneck 256

   # Phase 2 Precision (8k) & Scale (74k)
   uv run python training/train_phase2.py --variant precision_8k --bottleneck 64
   uv run python training/train_phase2.py --variant scale_74k --bottleneck 64 --build-index

   # DAR Augmentation (SAM ViT-H + Llama 3) & Phase 3 DAR Training
   uv run python data_augmentation_dar/data_augmentation.py --workers 16
   uv run python training/train_dar.py --bottleneck 64
   ```
   Or run the entire staged pipeline with retries and summary reporting:
   ```bash
   uv run python training/run_pipeline.py --dry-run   # preview stages
   uv run python training/run_pipeline.py             # execute full pipeline
   ```
4. **Evaluate & visualize embeddings:**
   ```bash
   uv run python evaluation/evaluate.py
   uv run python evaluation/visualize.py --subset-size 60
   ```

### Running Tests
```bash
uv run pytest
```
Runs unit tests covering `ResidualAdapter` identity initialization & checkpoint round-trips, symmetric InfoNCE and Multi-Level Circle Loss gradients, token-budget recipe truncation, leakage-free data splitting, retrieval metrics, and FastAPI endpoint contracts.

---

## 7. Repository Structure

```text
cross-modal-recipe-retrieval/
├── recipe_retrieval/              # Reusable core Python package
│   ├── models.py                  # LongCLIP/CLIP loader, ResidualAdapter, checkpoint I/O
│   ├── losses.py                  # Symmetric InfoNCE & DAR Multi-Level Circle Loss
│   ├── text.py                    # Recipe formatting & binary-search token truncation
│   ├── indexing.py                # 2M recipe index builder & headless loss plotting
│   └── paths.py                   # Consistent root & relative image path resolution
├── data_creation/                 # Dataset curation & 3-stage filtration notebooks
│   ├── phase1/data_creator.ipynb
│   └── phase2/
│       ├── data_creator.ipynb
│       └── data_creator_keyword.ipynb
├── data_augmentation_dar/
│   └── data_augmentation.py       # Resumable SAM ViT-H cropping + Ollama Llama 3 descriptions
├── training/
│   ├── split_data.py              # Leakage-free train/test split generator
│   ├── train_phase1.py            # Phase 1 Baseline trainer (5k, InfoNCE)
│   ├── train_phase2.py            # Unified Phase 2 Lightning trainer (precision_8k / scale_74k)
│   ├── train_dar.py               # Phase 3 DAR Lightning trainer (Multi-Level Circle Loss)
│   └── run_pipeline.py            # End-to-end staged pipeline runner
├── evaluation/
│   ├── evaluate.py                # Zero-shot & adapter Recall@K + Custom Score benchmark
│   └── visualize.py               # Joint image–recipe t-SNE alignment visualization
├── ui/
│   ├── src/
│   │   ├── app.py                 # FastAPI backend (/retrieve, /health, /)
│   │   ├── retriever.py           # Lazy-loaded LongCLIP + adapter inference engine
│   │   └── recipes_seed.json      # Bundled 24-recipe fallback corpus
│   └── static/index.html          # Drag-and-drop web frontend
├── tests/
│   ├── test_core.py               # Unit tests for models, losses, text, splits, and metrics
│   └── test_app_contract.py       # FastAPI contract tests
├── assets/                        # Result charts, loss curves, and qualitative retrieval visuals
└── pyproject.toml                 # Project metadata and uv/pip dependencies
```

---

## 8. Future Directions

* **Wider Bottlenecks at Scale:** Combine the 74k DAR dataset with **256–512 dim** residual adapters to eliminate the 64-dim capacity bottleneck identified in our ablations.
* **Partial Backbone Unfreezing:** Unfreeze the final 1–2 vision and text transformer blocks (`--unfreeze-last-layers 1`) so attention maps adapt directly to culinary vocabulary and break past frozen-encoder saturation.
* **LLM-Guided Instruction Compression:** Summarize long cooking steps into visually discriminative cues prior to tokenization so high-signal information stays within the 248-token budget.
* **Multi-Turn Interactive Retrieval:** Combine an uploaded dish image with follow-up text constraints (e.g., *"make this vegan"* or *"gluten-free"*).

---

## References

* Radford et al. — [Learning Transferable Visual Models From Natural Language Supervision (CLIP)](https://arxiv.org/abs/2103.00020)
* Zhang et al. — [Long-CLIP: Unlocking the Long-Text Capability of CLIP](https://arxiv.org/abs/2403.15378)
* Zhai et al. — [Sigmoid Loss for Language Image Pre-Training (SigLIP)](https://arxiv.org/abs/2303.15343)
* Kirillov et al. — [Segment Anything (SAM)](https://arxiv.org/abs/2304.02643)
* Sun et al. — [Circle Loss: A Unified Perspective of Pair Similarity Optimization](https://arxiv.org/abs/2002.10857)
* [Food-101 Dataset](https://huggingface.co/datasets/food101) · [ISIA Food-500](http://123.57.42.89/FoodComputing-Dataset-ISIA-Food500/) · [Recipe Dataset over 2M (Kaggle)](https://www.kaggle.com/datasets/wilmerarltstrmberg/recipe-dataset-over-2m)
