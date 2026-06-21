# Cross-Modal Recipe Retrieval

This project investigates the task of cross-modal dish-to-recipe retrieval: mapping a visual query image of a prepared dish to its corresponding full recipe (comprising the title, structured ingredients list, and detailed cooking instructions).

Standard vision-language models typically suffer from a 77-token text sequence limit, which is insufficient for full recipes. To address this, we leverage **LongCLIP** (expanding the context window to 248 tokens) and design parameter-efficient post-model MLP adapters to map image and text embeddings into a shared space. We further scale our dataset to **74,000 high-quality pairs** using a rigorous filtering pipeline and introduce the **Data Augmentation for Recipe retrieval (DAR)** framework with **Multi-Level Circle Loss** to teach the model to distinguish fine-grained visual details.

## Datasets Used

This project relies on matching visual dish data with a massive text-based recipe corpus:
1. **Food101**: Serves as the primary source of visual queries. It contains ~150,000 images spanning 101 popular food categories.
2. **ISIA Food-500 (ISIA500)**: An expansive food image dataset containing 500 categories. It is integrated alongside Food101 to expand the visual diversity and categorical coverage of the training and evaluation splits.
3. **Food.com Recipe 2M Dataset**: A massive database of over 2 million recipes. This provides the textual modality corpus (titles, ingredients lists, and cooking instructions) from which we search and retrieve the matching culinary data.

## End-to-End Pipeline

1. **Data Creation & Quality Filtering:** We start with raw images (Food101) and recipes (Food.com 2M). Through a multi-stage process (LongCLIP text-to-text filtering, SigLIP pair scoring, and local VLM validation), we construct high-quality training pairs.
2. **Data Augmentation (DAR):** To improve fine-grained discrimination, we utilize Meta's Segment Anything Model (SAM) to crop out background noise and Llama 3 to imagine visual descriptions from abstract recipe text.
3. **Training & Adapter Alignment:** We train lightweight bottleneck MLP adapters on top of the frozen LongCLIP encoders. The training ranges from an initial baseline up to the fully augmented DAR dataset optimized via Multi-Level Circle Loss.
4. **Evaluation:** The trained models are evaluated on a separate test set to measure Recall@K and custom ranking metrics.
5. **Retrieval & UI:** A complete user interface allows end-to-end recipe retrieval from a single uploaded dish photo.

## Directory Structure & Files

The codebase is organized by functionality:

### `data_creation/`
Contains the pipeline for generating and filtering the training dataset.
* `phase1/` and `phase2/`: Jupyter notebooks (`data_creator.ipynb`, `data_creator_keyword.ipynb`) detailing the multi-stage filtering and selection process for different dataset scale phases.
* `helper_scripts/`: Utility scripts used throughout the data creation process (e.g., downloading the dataset, splitting train/val data, merging, and path fixing).

### `training/`
Contains the scripts to train the different post-model MLP adapters over multiple phases.
* `train_phase1.py`, `train_phase2_8k.py`, `train_phase2_74k.py`: Scripts for the initial baseline and scaling phases using standard contrastive InfoNCE loss.
* `train_dar_74k.py`: The training script for the final DAR model using the augmented dataset and Multi-Level Circle Loss.
* `run_all.py`, `longclip_loader.py`, `split_data.py`: Utilities for executing training pipelines, loading the LongCLIP backbone, and dataset splitting.

### `data_augmentation_dar/`
* `data_augmentation.py`: Contains the logic for the DAR framework, including SAM image cropping and LLM visual imaginations to prepare the data for the DAR training phase.

### `evaluation/`
Scripts to evaluate the trained adapter models.
* `evaluate.py` & `evaluate_manual.py`: Evaluate and calculate Recall@K and custom ranking scores.
* `visualize.py`: Generates visualizations of the embedding space and retrieval results.

### `ui/`
A web-based user interface to interact with the trained retrieval model.
* `src/`: The backend API (`app.py`, `retriever.py`) and required index mappings (`recipes_seed.json`, `recipe_index.npy`, `recipe_index_ids.npy`) to perform fast cosine similarity searches.
* `static/`: The frontend HTML interface (`index.html`).

---
