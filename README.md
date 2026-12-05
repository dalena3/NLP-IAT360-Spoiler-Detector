# Spoiler Detector: Two-Stage Movie Review Classifier

**IAT360 NLP Final Project, Group 7**

A two-stage NLP system that fine-tunes **RoBERTa (`roberta-base`)** to detect spoilers in movie reviews and rate how serious they are.

> **Warning:** the notebook and datasets contain movie spoilers.

## Overview

| Stage | Task | Labels | Training data |
|-------|------|--------|---------------|
| 1 | Spoiler detection | Non-spoiler (0) / Spoiler (1) | HF + Kaggle IMDb reviews (balanced by undersampling) |
| 2 | Spoiler severity | Mild (0) / Major (1) | HF `leoole/spoiler-detector` (Mild and Major only), then fine-tuned on our own collected reviews |

A review goes through Stage 1 first. If it is a spoiler, Stage 2 predicts whether the spoiler is mild or major.

## Datasets

- **Hugging Face:** [`leoole/spoiler-detector`](https://huggingface.co/datasets/leoole/spoiler-detector) (4,773 reviews with `has_spoiler` and `severity`)
- **Kaggle:** [`rmisra/imdb-spoiler-dataset`](https://www.kaggle.com/datasets/rmisra/imdb-spoiler-dataset) (about 574k IMDb reviews with `is_spoiler`)
- **Our own collected reviews:** reviews we gathered and labelled ourselves as Safe, Mild or Major.
  - Fine-tuning set: 268 Mild/Major reviews
  - Test set: 298 reviews (100 Safe, 98 Mild, 100 Major)

### Preprocessing

- Removed missing and empty reviews and stripped whitespace.
- Removed duplicates within Kaggle, reviews with conflicting labels, and any Kaggle review that also appears in the HF dataset.
- Split 70/15/15 into train, validation and test.
- Stage 1 training data was balanced by random undersampling to 30,000 reviews per class. Stage 2 uses class weights in the loss to handle the Mild/Major imbalance.
- Removed 2 reviews that appeared in both our fine-tuning and test sets, to prevent data leakage.

## Models and Training

- **Base model:** `roberta-base`, tokenized with the RoBERTa fast tokenizer (max length 256).
- **Baseline settings:** 3 epochs, batch size 16, learning rate `2e-5`, fp16, best checkpoint chosen by validation Macro F1.
- **Stage 2** uses a weighted cross-entropy loss (`WeightedTrainer`).

## Results (baseline)

| Model | Test accuracy | Test Macro F1 |
|-------|---------------|---------------|
| Stage 1 (spoiler vs. non-spoiler) | 0.745 | 0.689 |
| Stage 2 (mild vs. major) | 0.838 | 0.828 |

Before fine-tuning, both RoBERTa models predicted a single class for every review (Macro F1 of 0.424 for Stage 1 and 0.392 for Stage 2).

## Results (collected test set)

The best Stage 2 model was retrained with batch_size=8 (the best hyperparameter from tuning) and evaluated on our collected reviews.

| Model | Test accuracy | Test Macro F1 |
|-------|---------------|---------------|
| Stage 1 baseline on collected test (298 reviews) | 0.56 | 0.56 |
| Stage 2 best model on collected test (198 reviews) | 0.63 | 0.63 |

## Hyperparameter Tuning

Tuning was done on **Stage 2**, starting from the saved Stage 2 baseline and trained on our collected fine-tuning data (214 train / 54 validation).

| Hyperparameter | Tested by | Values tested | Result |
|----------------|-----------|---------------|--------|
| Weight decay | Michelle | 0.0, 0.01, 0.05, 0.1, 0.5, 1.0 | All configurations gave the same metrics (Macro F1 0.7375). The baseline value of 0.0 had the lowest validation loss, so it was kept. |
| Batch size | Yumin | 4, 8, 16, 32 | Batch size 8 achieved the highest Macro F1 (0.7957). Smaller batch sizes worked better on this dataset, likely because the fine-tuning set is small (214 training samples) and smaller batches give more weight updates per epoch. |
| Learning rate | Nicole | 1e-5, 2e-5, 5e-5 | Learning rate 5e-5 achieved the highest Macro F1 (0.7198). The differences across values were small compared to the batch size experiments. |
| LR scheduler | Dalena | linear, cosine, polynomial, constant (with and without 4 warmup steps) | The constant_with_warmup scheduler with 4 warmup steps achieved the highest Macro F1 (0.7750). Adding warmup steps improved results for every scheduler type. |

Results are saved as CSV files in the shared Drive folder (`weight_decay_tuning_results.csv`, `lr_scheduler_tuning_results.csv`).

## How to Run

The notebook is written for **Google Colab**.

1. Open the notebook in Colab and choose **Runtime → Change runtime type → T4 GPU**.
2. Mount Google Drive when prompted.
3. Make sure the shared project folder is available at `MyDrive/NLP_Project/` (use **Add shortcut to Drive** if it is in someone else's Drive). The tuning section needs:
   - `NLP_Project/stage2_baseline/` (the saved Stage 2 model and tokenizer)
   - `NLP_Project/spoiler_finetune.csv`
4. Run the cells from the top, or for a tuning experiment only, run the data loading, tokenization and helper cells first, then the experiment cell.

### Requirements

`numpy`, `torch`, `datasets`, `transformers`, `evaluate`, `kagglehub`, `scikit-learn`, `pandas`, `matplotlib`

```bash
pip install numpy torch datasets transformers evaluate kagglehub scikit-learn pandas matplotlib
```

## Repository Structure

```
.
├── spoiler_detector2.ipynb # Full pipeline: data prep, Stage 1, Stage 2, tuning, evaluation
└── README.md
```

## Team

IAT360, Group 7

- add the contributions here

## Acknowledgements

- Base model: [RoBERTa](https://huggingface.co/roberta-base) via Hugging Face Transformers
- Datasets: `leoole/spoiler-detector` (Hugging Face) and `rmisra/imdb-spoiler-dataset` (Kaggle)
- The final section of the notebook (sentiment classifier demo) comes from a tutorial and is not part of our project.
