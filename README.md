# Document Layout Analysis & Key Information Extraction (KIE)

A modular, enterprise-grade computer vision and multimodal deep learning pipeline designed to parse scanned form documents, analyze 2D spatial layouts, and extract semantic entities (`QUESTION`, `ANSWER`, `HEADER`, `OTHER`) using **Microsoft LayoutLMv3** on the **FUNSD** dataset.

---

## Key Features

* **Modular Architecture:** Structured into an 8-phase production pipeline separating configuration, data ingestion, multimodal alignment, training, evaluation, and deployment.
* **2D Spatial & Visual Fusion:** Leverages LayoutLMv3 to jointly align text tokens, normalized `[0, 1000]` bounding box coordinates, and visual document image patches.
* **Sub-Word Label Alignment:** Handles BPE sub-word tokenization splits cleanly by assigning ground-truth labels to initial word pieces and masking trailing tokens (`-100`).
* **Strict Entity-Level Evaluation:** Computes class-wise Precision, Recall, and F1-scores across active tokens while filtering out padding sequences.
* **Visual Inference & Deployment Wrapper:** Includes OpenCV bounding box rendering for visual verification and a reusable `DocumentIEPipeline` class for downstream API integration.

---

## Tech Stack

* **Deep Learning:** PyTorch, Hugging Face `transformers`
* **Model Backbone:** `microsoft/layoutlmv3-base` (`LayoutLMv3ForTokenClassification`)
* **Computer Vision:** OpenCV (`cv2`), Pillow (`PIL`), Matplotlib
* **Optimization:** AdamW Optimizer, Linear Learning Rate Scheduler with Warmup, Gradient Clipping

---

## Pipeline Architecture

1. **Phase 1 — Configuration & Environment (`Config`):** Centralizes device management, hyperparameters, class mappings, and dataset directory paths.
2. **Phase 2 — Dataset Ingestion & Normalization (`FUNSDDatasetParser`):** Parses raw FUNSD JSON annotations and normalizes absolute pixel coordinates to a `[0, 1000]` integer scale.
3. **Phase 3 — Multimodal Processing (`LayoutLMv3FUNSDDataset`):** Aligns image tensors, tokenized text IDs, and spatial bounding boxes via `LayoutLMv3Processor`.
4. **Phase 4 — Model Initialization:** Loads `LayoutLMv3ForTokenClassification` configured for 4-class token classification.
5. **Phase 5 — Training Engine:** Executes backpropagation with AdamW, linear warmup scheduling, and gradient norm clipping (`max_norm=1.0`).
6. **Phase 6 — Entity Evaluation:** Evaluates the trained model on the test split and outputs Precision, Recall, and F1 metrics per entity class.
7. **Phase 7 — Visual Inference:** Projects predicted entity classes back onto original document dimensions using OpenCV color-coded bounding boxes.
8. **Phase 8 — Deployment Wrapper (`DocumentIEPipeline`):** Encapsulates inference logic into a standalone class returning structured JSON entities.

---

## Repository Structure

```text
Document-Layout-Analysis-and-KIE-LayoutLMv3/
├── config.py           # Hyperparameters, label mappings, and directory paths
├── dataset.py          # FUNSD JSON parser and [0, 1000] bounding box normalizer
├── transforms.py       # Multimodal processor and PyTorch Dataset/DataLoader setup
├── model.py            # LayoutLMv3 token classification model definition
├── train.py            # Training loop, optimizer, scheduler, and gradient clipping
├── evaluate.py         # Entity-level Precision, Recall, and F1 evaluation
├── infer.py            # OpenCV bounding box visualization on test documents
├── app.py              # Production inference wrapper class (DocumentIEPipeline)
└── README.md           # Project documentation
```

2. Dataset Structure
Ensure the FUNSD dataset is organized as follows:

```Plaintext
dataset/
├── training_data/
│   ├── images/         # Training document scans (.png)
│   └── annotations/    # Ground-truth layout annotations (.json)
└── testing_data/
    ├── images/         # Testing document scans (.png)
    └── annotations/    # Ground-truth test annotations (.json)
```

3. Execution

Run the pipeline sequentially from Phase 1 through Phase 8 in your Python environment or Kaggle Script Editor to train, evaluate, visualize, and initialize the deployment wrapper.

Evaluation Metrics
The evaluation module reports performance across target semantic classes:

Classes Evaluated: QUESTION, ANSWER, HEADER

Metrics Computed: Precision, Recall, F1-Score, and Overall Active Token Accuracy
