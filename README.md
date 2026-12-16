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
- **Shuffled LSTM:** the same LSTM with the frames scrambled. Same capacity, but no reliable chronological order.
- **LSTM:** reads the 16 frames in order.

If the LSTM beats both controls, this provides evidence that chronological information helps beyond simply seeing more frames or using more parameters.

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

## Repository structure

```text
.
├── README.md
├── data/
│   └── splits/                         # Dataset split manifests
├── experiments/
│   └── player_v2/
│       └── predictions/                # Final experiment predictions
├── notebooks/
│   ├── 01_dataset_inspection.ipynb
│   ├── 02_preprocessing_and_features.ipynb
│   ├── 03_single_frame_baseline.ipynb
│   ├── 04_temporal_model.ipynb
│   ├── 05_evaluation_and_comparison.ipynb
│   ├── 06_diagnostics.ipynb
│   ├── 07_player_detection.ipynb
│   ├── 08_cropped_features.ipynb
│   ├── 09_improved_training.ipynb
│   ├── 10_optional_finetuning.ipynb
│   ├── 11_final_evaluation.ipynb
│   └── 12_demo.ipynb
└── results/
    ├── figures/
    ├── metrics/
    └── predictions/
```

Raw videos, raw annotations, extracted crops, cached features and model checkpoints are not included in GitHub. These assets must be downloaded or generated in Google Drive before running notebooks that depend on them.

## Setup

The notebooks are designed for **Google Colab and Google Drive**. A GPU runtime (such as a T4) is recommended for feature extraction, detection and training. To review existing results, simply browse `results/` and `experiments/player_v2/predictions/` on GitHub; no GPU or dataset download is needed.

### 1. Copy the repository to Google Drive

Open a new Colab notebook and run:

```python
from google.colab import drive
drive.mount('/content/drive')
```

```bash
!git clone https://github.com/sahitha2039/dlcv-final-project-tennis.git /content/drive/MyDrive/TennisGroundstrokeClassification
```

This command assumes the destination does not already exist or is empty. If you already have the shared project folder, use it instead; do not clone over existing data. Add a shortcut to the shared folder in My Drive if necessary.

### 2. Open the notebooks

Open the notebooks from the cloned `notebooks/` directory in Google Drive using Colab. Check that the project root in each notebook points to:

```python
from pathlib import Path
ROOT = Path('/content/drive/MyDrive/TennisGroundstrokeClassification')
```

Adjust the path if needed. Notebook 09 also includes a helper for locating the dataset manifest.

### 3. Install dependencies

Colab normally includes PyTorch, torchvision, OpenCV, NumPy, pandas, scikit-learn, matplotlib and ipywidgets. Install additional dependencies as needed (the relevant notebooks also include installation cells):

```python
!pip install gdown ultralytics
```

### 4. Obtain the dataset

Follow notebook 01 to obtain the TenniSet annotations and five match videos (V006–V010) from the original [TenniSet repository](https://github.com/HaydenFaulkner/Tennis) and its linked downloads. If automated downloads fail, download the files manually and place them in the locations specified in notebook 01. The raw videos require approximately 11 GB of storage; allow additional space for crops, features and checkpoints.

The included split manifests and predictions are not substitutes for the source videos or trained weights. Run the preprocessing and training stages below to regenerate missing assets. If you have access to the original shared Drive folder with these assets, you may reuse them instead.

## How to run

For the complete experimental workflow, run notebooks **01–11 in order**, then 12 for the demo. Run cells sequentially and complete any manual verification steps before proceeding. Notebooks 03–06 reproduce the initial experiments and can be skipped for the final independent-classifier experiments if their outputs are not needed. Notebook 10 is required for the fine-tuned results.

| Step | Notebook | Produces (under `ROOT/`) | Notes |
|---|---|---|---|
| 1 | 01 | `data/raw/`, `data/annotations/`, `data/splits/dataset_manifest.csv` | Downloads the TenniSet annotations (GitHub) and the videos (Google Drive, via `gdown`) |
| 2 | 02 | `data/features/resnet18_full_v1/{train,val,test}.npz` | Full-frame features |
| 3–6 | 03–06 | `checkpoints/`, `results/predictions/`, `results/metrics/` | Initial full-frame experiments. **Optional** for reproducing the final results |
| 7 | 07 | `experiments/player_v2/hitter_sides.csv` | Includes a short interactive step where you confirm which player is on the near side at the start of each match |
| 8 | 08 | `experiments/player_v2/crops/`, `experiments/player_v2/features/` | Slowest step: runs YOLO on every clip |
| 9 | 09 | `experiments/player_v2/predictions/`, checkpoints | Main results: full vs. crop × 4 models × 2 tasks × 3 seeds |
| 10 | 10 | `experiments/player_v2/finetuned_encoder.pt`, fine-tuned predictions | Required for reproducing the fine-tuned results |
| 11 | 11 | `experiments/player_v2/all_metrics.csv`, `within_side_shot.csv`, `error_breakdown.csv` | All numbers and figures reported in the paper |
| 12 | 12 | — | Demo (see below) |

**Data split** (by whole match, so footage from the test match never appears in training; player identities may overlap):

| Split | Matches | Strokes |
|---|---|---|
| Train | V006, V008, V009 | 1,739 |
| Validation | V010 | 282 |
| Test | V007 | 336 |

V007 was chosen as the test match **before training** because it has the highest share of slices (24%), to provide a more substantial slice evaluation set; macro F1 is used because the classes remain imbalanced.

**Training details:** class-weighted cross-entropy, AdamW (lr 1e-3, weight decay 1e-4), batch size 64, gradient clipping at 5, up to 50 epochs with early stopping (patience 8) on validation macro F1, decision threshold tuned on validation, seeds 42/43/44.

## Demo

Once the dataset, hitter crops, saved predictions and classifier checkpoints from notebooks 01, 07–09 are available (and notebook 02 has generated the full-frame features required by 09), open `12_demo.ipynb` and run the cells in order. GitHub alone does not contain the videos, crops or checkpoints needed for live inference:

- **Viewer:** choose any test stroke to see the broadcast clip, the 16 hitter crops, the true labels, and each model's predicted probabilities.
- **Live inference:** re-encodes the crops of one stroke with ResNet-18, loads the saved classifier checkpoints (`crop_independent_{model}_{task}_42.pt`), and checks that the predictions match the saved run. On `V007_0171`, a backhand slice, the single-frame model predicts drive (0.465) and the LSTM correctly predicts slice (0.617).

## Limitations

- The hitter's court side comes from annotations (game parity plus hitter identity), including at test time. A deployed system would need to detect it automatically.
- There are only 5 matches, and the test set is a single match.
- The stroke midpoint stands in for the moment of contact.

## Acknowledgments

- **Data:** TenniSet, from H. Faulkner and A. Dick, "TenniSet: A Dataset for Dense Fine-Grained Event Recognition, Localisation and Description," *DICTA 2017*.
- **Models:** ResNet-18 ImageNet weights from torchvision, and YOLO11 from Ultralytics.
