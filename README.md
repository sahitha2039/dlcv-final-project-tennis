# Does Motion Matter? Tennis Groundstroke Classification from Broadcast Video

**Sahitha Chunduru · Akash Suresh**
Final project for Deep Learning for Computer Vision (Columbia University)

This project asks whether a model that **watches the swing over time** classifies tennis groundstrokes better than one that sees **a single frame**. Using professional broadcast footage from [TenniSet](https://github.com/HaydenFaulkner/Tennis), each groundstroke gets two labels:

| Task | Classes | Hypothesis |
|---|---|---|
| **Stroke side** | forehand vs. backhand | Visible in one frame, so motion shouldn't help |
| **Shot type** | drive (flat + topspin) vs. slice | Defined by swing path (low→high vs. high→low), so motion should help |

We compare four classifiers that all share the same frozen ResNet-18 features:

- **Single frame:** only the stroke midpoint. No motion.
- **Mean pooling:** averages all 16 frames, so it sees every frame but not their order.
- **Shuffled LSTM:** the same LSTM with the frames scrambled. Same capacity, no motion.
- **LSTM:** reads the 16 frames in order.

If the LSTM beats both controls, the gain comes from motion and not just from more frames or more parameters.

## Key results (test match V007)

| Setting | Single | Mean | Shuffled | LSTM |
|---|---|---|---|---|
| Shot-type macro F1, full frame | 0.54–0.56 for every model | | | |
| Shot-type macro F1, hitter crop (frozen) | 0.572 | 0.625 | 0.615 | **0.726** |
| Shot-type AUC **within backhands**, crop | 0.619 | — | — | **0.813** |
| Shot-type macro F1, fine-tuned crop | ≈ 0.69 for every model | | | |

Findings:

1. **Full frames fail.** At 224 px the far-court player is only a few pixels tall, and every model collapses toward predicting "drive".
2. **With hitter crops, frame order matters.** The LSTM beats the single-frame baseline and both order-free controls.
3. **The improvement isn't just the backhand shortcut.** 84% of slices are backhands. A "backhand → slice" rule alone scores F1 0.624. Within backhands only, the LSTM still separates slices from drives far better than the single-frame model.
4. **Fine-tuning closes the gap.** Once the encoder is fine-tuned on crops, the single-frame model catches up, which suggests the frozen features were the bottleneck.

The full write-up is in the paper (`paper/`), which uses the ICML 2027 format.

## Repository structure

```
notebooks/
  01_dataset_inspection.ipynb        Download TenniSet, parse annotations, filter to groundstrokes, build match-level splits
  02_preprocessing_and_features.ipynb Sample 16 frames per stroke, extract full-frame ResNet-18 features
  03_single_frame_baseline.ipynb     Single-frame classifier on full-frame features (first, joint-task version)
  04_temporal_model.ipynb            Mean-pooling, LSTM and shuffled-LSTM on full-frame features
  05_evaluation_and_comparison.ipynb Test metrics, confusion matrices, per-side breakdown for full-frame models
  06_diagnostics.ipynb               Diagnoses why full-frame models predict only "drive"
  07_player_detection.ipynb          Identify the hitter's court side (near/far) for every stroke
  08_cropped_features.ipynb          YOLO11 detection and tracking, hitter crops, ResNet-18 features on crops
  09_improved_training.ipynb         Final experiments: independent per-task classifiers, 4 models × 3 seeds, full vs. crop
  10_optional_finetuning.ipynb       Fine-tune ResNet-18 (layer4 + fc) on crops, re-extract features, retrain the classifiers
  11_final_evaluation.ipynb          Metrics table, within-side analysis, error breakdown, paper figures
  12_demo.ipynb                      Interactive viewer (clip, crop, predictions) and live inference on one stroke
paper/                               LaTeX source, figures and PDF of the final report
README.md
```

## Setup

The notebooks are written for **Google Colab with a GPU runtime** and **Google Drive** for storage.

1. **Create the project folder** in Google Drive:
   ```
   MyDrive/TennisGroundstrokeClassification/
   ```
   If the folder was shared with you, add a shortcut to it in *My Drive*. Notebook 09 includes a helper cell that finds `dataset_manifest.csv` and prints the correct `ROOT` path.

2. **Open each notebook in Colab** (File → Open notebook → GitHub, or upload). Every notebook starts by mounting Drive and setting:
   ```python
   ROOT = Path('/content/drive/MyDrive/TennisGroundstrokeClassification')
   ```
   Change this one line if your folder lives somewhere else.

3. **Dependencies.** Colab already includes PyTorch, torchvision, OpenCV, NumPy, pandas, scikit-learn, matplotlib and ipywidgets. The notebooks install the rest themselves:
   ```bash
   pip install gdown ultralytics
   ```
   If you run locally instead of on Colab, install: `torch torchvision opencv-python numpy pandas scikit-learn matplotlib ipywidgets gdown ultralytics`.

## How to run

Run the notebooks **in order**. Each one reads the previous notebook's outputs from Drive. Use **Runtime → Run all** for each notebook, because later cells depend on imports and variables from earlier cells.

| Step | Notebook | Produces (under `ROOT/`) | Notes |
|---|---|---|---|
| 1 | 01 | `data/raw/`, `data/annotations/`, `data/splits/dataset_manifest.csv` | Downloads the TenniSet annotations (GitHub) and the videos (Google Drive, via `gdown`) |
| 2 | 02 | `data/features/resnet18_full_v1/{train,val,test}.npz` | Full-frame features |
| 3–6 | 03–06 | `checkpoints/`, `results/predictions/`, `results/metrics/` | Initial full-frame experiments. **Optional** for reproducing the final results |
| 7 | 07 | `experiments/player_v2/hitter_sides.csv` | Includes a short interactive step where you confirm which player is on the near side at the start of each match |
| 8 | 08 | `experiments/player_v2/crops/`, `experiments/player_v2/features/` | Slowest step: runs YOLO on every clip |
| 9 | 09 | `experiments/player_v2/predictions/`, checkpoints | Main results: full vs. crop × 4 models × 2 tasks × 3 seeds |
| 10 | 10 | `experiments/player_v2/finetuned_encoder.pt`, fine-tuned predictions | Optional fine-tuning experiment |
| 11 | 11 | `experiments/player_v2/all_metrics.csv`, `within_side_shot.csv`, `error_breakdown.csv` | All numbers and figures reported in the paper |
| 12 | 12 | — | Demo (see below) |

**Data split** (by whole match, so the test players and broadcast never appear in training):

| Split | Matches | Strokes |
|---|---|---|
| Train | V006, V008, V009 | 1,739 |
| Validation | V010 | 282 |
| Test | V007 | 336 |

V007 was chosen as the test match **before training** because it has the highest share of slices (24%), so a model that ignores slices can't score well on accuracy alone.

**Training details:** class-weighted cross-entropy, AdamW (lr 1e-3, weight decay 1e-4), batch size 64, gradient clipping at 5, up to 50 epochs with early stopping (patience 8) on validation macro F1, decision threshold tuned on validation, seeds 42/43/44.

## Demo

Once notebooks 08 and 09 have been run, open `12_demo.ipynb` and **Run all**:

- **Viewer:** choose any test stroke to see the broadcast clip, the 16 hitter crops, the true labels, and each model's predicted probabilities.
- **Live inference:** re-encodes the crops of one stroke with ResNet-18, loads the saved classifier checkpoints (`crop_independent_{model}_{task}_42.pt`), and checks that the predictions match the saved run. On `V007_0171`, a backhand slice, the single-frame model predicts drive (0.465) and the LSTM correctly predicts slice (0.617).

## Limitations

- The hitter's court side comes from annotations (game parity plus hitter identity), including at test time. A deployed system would need to detect it automatically.
- There are only 5 matches, and the test set is a single match.
- The stroke midpoint stands in for the moment of contact.

## Acknowledgments

- **Data:** TenniSet, from H. Faulkner and A. Dick, "TenniSet: A Dataset for Dense Fine-Grained Event Recognition, Localisation and Description," *DICTA 2017*.
- **Models:** ResNet-18 ImageNet weights from torchvision, and YOLO11 from Ultralytics.
