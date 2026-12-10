# Spoiler Detector: Two-Stage Movie Review Classifier


## Google drive with data ,datasets, results :  https://drive.google.com/drive/folders/11KCCyXVztHlryuD0Pj6SWVDKPhNMxSTI?usp=sharing 
Note: dataset was too large to upload to GitHub. It can be found in the drive. However, we added our collected dataset to the GitHub and it can also be found in the drive.

## Report link : https://docs.google.com/document/d/1rXhwF4fvrLDUIfkOI02FZYz9Av07y8iQuIZccC2A6Cw/edit?usp=sharing

**IAT360 NLP Final Project, Group 7**

A two-stage NLP system that fine-tunes RoBERTa (`roberta-base`) to detect spoilers in movie reviews and rate how serious they are.

> **Warning:** the notebook and datasets contain movie spoilers.

## Overview

| Stage | Task | Labels | Training data |
|---|---|---|---|
| 1 | Spoiler detection | Non-spoiler (0) / Spoiler (1) | HF + Kaggle IMDb reviews (balanced by undersampling) |
| 2 | Spoiler severity | Mild (0) / Major (1) | HF `leoole/spoiler-detector` (Mild and Major only), then fine-tuned on our own collected reviews |

A review goes through Stage 1 first. If it is a spoiler, Stage 2 predicts whether the spoiler is mild or major. Reviews that Stage 1 labels as non-spoilers are labelled Safe.

## Datasets

- **Hugging Face:** [`leoole/spoiler-detector`](https://huggingface.co/datasets/leoole/spoiler-detector) (4,773 reviews with `has_spoiler` and `severity`). No licence is stated on the dataset page.
- **Kaggle:** [`rmisra/imdb-spoiler-dataset`](https://www.kaggle.com/datasets/rmisra/imdb-spoiler-dataset) (about 574k IMDb reviews with `is_spoiler`, CC BY 4.0).
- **Our own collected reviews:** about 600 reviews (about 150 per member) gathered from sites such as Letterboxd, Reddit, MoveSpoiler and IMDb, and labelled by us as Safe, Mild or Major.
  - Fine-tuning set: 268 Mild/Major reviews (214 train / 54 validation)
  - Test set: 298 reviews (100 Safe, 98 Mild, 100 Major)

The collected reviews are shared only through our project Drive folder and are not included in this repository.

### Preprocessing

- Removed missing and empty reviews and stripped whitespace.
- Removed duplicates within Kaggle, reviews with conflicting labels, and any Kaggle review that also appears in the HF dataset.
- Split the HF and Kaggle data 70/15/15 into train, validation and test sets.
- Balanced the Stage 1 training data by random undersampling to 30,000 reviews per class. This was done to keep training time to about one hour. Stage 2 uses class weights in the loss to handle the Mild/Major imbalance.
- Removed 2 reviews that appeared in both our fine-tuning and test sets, to prevent data leakage.

## Models and Training

- **Base model:** `roberta-base`, tokenized with the RoBERTa fast tokenizer (max length 256).
- **Baseline settings:** 3 epochs, batch size 16, learning rate 2e-5, fp16, best checkpoint chosen by validation Macro F1.
- Stage 2 uses a weighted cross-entropy loss (`WeightedTrainer`).
- Stage 1 training takes about 1 hour on a Colab T4 GPU.

## Results

### Baseline (original test sets)

| Model | Test accuracy | Test Macro F1 |
|---|---|---|
| Stage 1 (spoiler vs. non-spoiler), 86,107 reviews | 0.745 | 0.689 |
| Stage 2 (mild vs. major), 376 reviews | 0.838 | 0.828 |

Before fine-tuning, both RoBERTa models predicted a single class for every review (Macro F1 of 0.424 for Stage 1 and 0.392 for Stage 2).

### Our collected test set

The final Stage 2 model was retrained with `batch_size=8`, the best value from the hyperparameter tuning. All other settings stayed at their baseline values, and we did not test combinations of the best values.

| Model | Test accuracy | Test Macro F1 |
|---|---|---|
| Stage 1 baseline (298 reviews) | 0.56 | 0.56 |
| Stage 2 HF-only baseline (198 spoiler reviews) | 0.62 | 0.62 |
| Stage 2 best model, fine-tuned on our data (198 spoiler reviews) | 0.63 | 0.63 |
| **End-to-end pipeline (298 reviews, Safe/Mild/Major)** | **0.47** | **0.41** |

Main findings:

- **Stage 1 is the bottleneck.** It labelled 126 of the 198 spoilers as Safe, so they never reached Stage 2. That accounts for 126 of the pipeline's 158 errors.
- **Fine-tuning on our own reviews did not meaningfully help.** The HF-only Stage 2 model scored 0.62 Macro F1 on our test set, versus 0.63 after fine-tuning (a difference of about two reviews).
- Both stages scored much lower on our reviews than on the original test sets. This is likely due to domain differences between IMDb-style reviews and the reviews we collected from other platforms.

## Hyperparameter Tuning

Tuning was done on Stage 2 only. Each experiment started from the saved Stage 2 baseline and was trained on our collected fine-tuning data (214 train / 54 validation). Each hyperparameter was tuned on its own while the others stayed at baseline.

| Hyperparameter | Tested by | Values tested | Result |
|---|---|---|---|
| Weight decay | Michelle | 0.0, 0.01, 0.05, 0.1, 0.5, 1.0 | All configurations gave the same metrics (Macro F1 0.7375). The baseline value of 0.0 had the lowest validation loss, so it was kept. |
| Batch size | Yumin | 4, 8, 16, 32 | Batch size 8 achieved the highest Macro F1 (0.7957). Smaller batch sizes worked better, likely because the fine-tuning set is small and smaller batches give more weight updates per epoch. |
| Learning rate | Nicole | 1e-6, 5e-6, 1e-5, 2e-5, 5e-5 | 5e-5 achieved the highest Macro F1 (0.7198). The differences across values were small compared to the batch size experiments. |
| LR scheduler | Dalena | linear, cosine, polynomial, constant (with and without 4 warmup steps) | `constant_with_warmup` with 4 warmup steps achieved the highest Macro F1 (0.7750). Adding warmup improved results for every scheduler type. |

**Caveats:** the validation set has only 54 reviews (one review is about 1.9 points of accuracy) and each setting was run once with a single seed, so small differences may be noise. Michelle's experiments were run on Colab and the others locally, and the same baseline configuration scored differently between the two (Macro F1 0.7375 vs 0.7021), so results across members are not directly comparable.

Results are saved as CSV files in the shared Drive folder: `weight_decay_tuning_results.csv`, `batch_size_tuning_results.csv`, `learning_rate_tuning_results.csv` and `lr_scheduler_tuning_results.csv`.

## How to Run

The notebook is written for Google Colab.

1. Open the notebook in Colab and choose **Runtime → Change runtime type → T4 GPU**.
2. Mount Google Drive when prompted.
3. Make sure the shared project folder is available at `MyDrive/NLP_Project/` (use **Add shortcut to Drive** if it is in someone else's Drive). The notebook needs:
   - `NLP_Project/stage1_baseline/` (saved Stage 1 model and tokenizer)
   - `NLP_Project/stage2_baseline/` (saved Stage 2 baseline model and tokenizer)
   - `NLP_Project/stage2_best/` (final Stage 2 model, batch size 8)
   - `NLP_Project/spoiler_finetune.csv` (fine-tuning data)
   - `NLP_Project/spoiler_test.csv` (collected test set)
4. Run the cells from the top. To run only a tuning experiment or the final evaluation, first run the setup, data loading and helper cells, then the experiment or evaluation cell.

**Notes:**

- Training Stage 1 from scratch takes about 1 hour on a T4. If you only want the evaluation, load the saved models from Drive instead of retraining.
- A few cells in the tuning and evaluation sections still contain a local Windows path (`C:/Users/...`). Replace it with your Drive path (`/content/drive/MyDrive/NLP_Project`) before running them.

## Requirements

numpy, torch, datasets, transformers, accelerate, evaluate, kagglehub, scikit-learn, pandas, matplotlib

```bash
pip install numpy torch datasets transformers accelerate evaluate kagglehub scikit-learn pandas matplotlib
```

## Repository Structure

```
.
├── spoiler_detector2.ipynb   # Full pipeline: data prep, Stage 1, Stage 2, tuning, evaluation
└── README.md
```

## Team Contributions

IAT360, Group 7

- **All members:** collected and labelled about 150 reviews each for our own dataset.

- Hyperparameters: 
- **Michelle:** Stage 2 weight decay tuning.
- **Yumin:** Stage 2 batch size tuning.
- **Nicole:** Stage 2 learning rate tuning.
- **Dalena:** Stage 2 learning rate scheduler tuning.

Timeline : 
Nov 20-23
Submit idea post, comment on another group’s idea
Download and explore datasets

Nov 23-28 Dalena and Michelle :
Preprocess dataset, set up training environment and baseline model
Each member collects and labelled about 150 reviews each for our own dataset.

Nov 28- Dec 2 Yumin and Nicole :
Hyperparameter tuning (1 each)
Record and submit 5-min presentation video (all members present)

Dec 2-9
Finalize evaluation, write report, prepare final submission
Report writing and formatting
Final model evaluation and GitHub organization

## Acknowledgements

- Base model: RoBERTa via Hugging Face Transformers.
- Datasets: `leoole/spoiler-detector` (Hugging Face) and `rmisra/imdb-spoiler-dataset` (Kaggle).
- The final section of the notebook (sentiment classifier demo) comes from a tutorial and is not part of our project.
