# Sign Language Translator for Speech and Hearing Impaired Using Landmark Detection

Code, trained models and results for the research paper **"Sign Language Translator for Speech and Hearing Impaired Using Landmark Detection"**.

**Authors:** Jishitha Reddy Kesari, Dr. M Nagaraju, K Naga Harshita, Nehasri Jatoth
**Institution:** Institute of Aeronautical Engineering, Hyderabad, India

## Overview

The system recognises isolated American Sign Language (ASL) signs from landmark sequences, including live from a webcam. MediaPipe tracks the hands, arms and lips in each frame, each sign becomes a fixed sequence of 30 frames, and a deep learning model maps the sequence to a word.

Three architectures are compared under the same data, preprocessing, folds and test recordings:

1. **CNN:** convolution layers on each frame, averaged over the 30 frames. Fast, but weak at modelling motion over time.
2. **RNN-LSTM:** three stacked LSTM layers that model how the landmarks move over time.
3. **CNN-LSTM:** convolution layers on each frame, followed by two LSTM layers.

All three are written from scratch in NumPy (`rerun_common_test/numpy_impl/nn.py`), and `gradcheck.py` checks their gradients numerically.

## Results

The data comes from GISLR (Google Isolated Sign Language Recognition): 19 signs, 7,080 smartphone recordings by 21 signers. Each network is first pre-trained on all 250 GISLR signs using training recordings only, then fine-tuned on the 19 signs. Scores are the mean over 5 stratified folds, each fold tested on recordings the model never saw.

| Model | Test accuracy | Weighted F1 | Parameters | CPU time per sequence |
|---|---|---|---|---|
| **RNN-LSTM** | **91.2% ± 1.2** | **0.91** | 790 K | 1.5 ms |
| CNN-LSTM | 87.6% ± 0.9 | 0.88 | 250 K | 3.8 ms |
| CNN | 81.9% ± 1.6 | 0.82 | 61 K | 3.2 ms |

- Averaging six separately trained RNN-LSTMs raises accuracy to **92.5% ± 0.8**.
- With the test signers kept entirely out of training (signer-independent folds), the RNN-LSTM still reaches **82.3%**. Most of the remaining error comes from differences between signers.
- CPU time is the median for one 30-frame sequence on one thread of an Intel Core i7-14700HX.

The 19 signs are ANOTHER, BETTER, BLUE, BOOK, BOY, CAR, CHAIR, DOLL, DROP, EYE, MANY, OWL, PIZZA, POTTY, SAY, SCISSORS, SHIRT, WAIT and YES (5 shared with WLASL, 14 picked at random with seed 42). The list is in `kaggle_gislr/selected_signs.json`.

## Live webcam demo

`demo/webcam_demo.py` recognises the 19 signs live from a webcam using the trained models in this repository.

```
python -m venv .venv-demo
.venv-demo\Scripts\activate            (Windows; on Linux / macOS: source .venv-demo/bin/activate)
pip install -r demo/requirements.txt
python demo/webcam_demo.py
```

The demo needs its own environment because it uses MediaPipe 0.10.21 (tested with Python 3.11). That version still includes the Holistic tracker used to build GISLR; MediaPipe 1.x no longer does.

**How it works.** MediaPipe Holistic tracks the face, body and hands. While a hand is in view the frames are recorded; when the hands go down, the recording is converted into the same 66 landmarks and 221 features used in training, and the five fold models vote on the sign. The top guess and the next two are shown:

- **Green word** (confidence 60% or more): added to the sentence at the bottom.
- **Orange word with a question mark** (35-60%): shown but not added.
- **"Not one of the 19 signs?"** (under 35%): the sign is probably outside the vocabulary.

These levels were set on WLASL videos. At 60%, 80% of correct answers reach the sentence, while 77% of wrong guesses and 65% of signs outside the 19 are kept out. The model cannot reliably tell when a sign is outside its vocabulary, so some other signs will still be shown as one of the 19.

| Option / key | Effect |
|---|---|
| `--model CNN-LSTM` or `--model CNN` | Use another architecture (default `RNN-LSTM`) |
| `--camera 1` | Use another camera |
| `--flip` | Use if the hand shown at the bottom is the wrong side (some cameras send mirrored frames) |
| `--video clip.mp4` | Classify a video file instead of the webcam |
| SPACE / C / Q | Classify now / clear the sentence / quit |

**Tips.** Sign with your face and upper body in view, start with your hands down, and lower them after each sign. The demo only knows the 19 signs listed above.

**Check on other signers and cameras.** Run end to end on 161 WLASL videos of 16 of the 19 signs (different people and cameras from the training data), the demo with the RNN-LSTM named the right sign first in 69.6% of videos and within its top three in 90.7% (chance: 5.3%).

## Trained models

Each model has one trained network per fold, saved as NumPy archives that hold the weights and the feature scaling (`mu`, `sd`). For some folds the CNN and CNN-LSTM test scores average the predictions over several augmented copies of each recording (test-time augmentation); this was switched on only where it improved validation accuracy, and each fold's `fold_*.json` records it as `use_tta`.

| Folder | Contents |
|---|---|
| `results_gislr_sd/` | **The final models:** `weights_CNN_fold1-5.npz`, `weights_CNN-LSTM_fold1-5.npz`, `weights_RNN-LSTM_fold1-5.npz`, plus the pre-trained networks (`pre_*.npz`), the folds (`folds.json`), per-fold scores and training logs |
| `results_gislr_sd_v4`, `_v4b`, `_v4c`, `_rnnb`, `_rnnc` | The five other RNN-LSTMs in the six-network ensemble (`_v4*` add velocity features, 362 values per frame) |
| `results_gislr_v3/` | RNN-LSTM with signer-independent folds (the 82.3% result) |
| `results_paper_gislr/`, `results_paper_ens8/` | The numbers reported in the paper, with confusion matrices |
| `results_paper_ens/` | Earlier ensemble scores that `ens_all.py` reads when building the six-network ensemble |

All folders are inside `rerun_common_test/`.

## Code

| File | Purpose |
|---|---|
| `kaggle_gislr/kget.py` | Downloads competition files from Kaggle, e.g. `python kget.py train.csv sign_to_prediction_index_map.json` |
| `kaggle_gislr/kds.py` | Lists and downloads files of a Kaggle dataset |
| `kaggle_gislr/prepare_gislr.py` | Picks the 19 signs (`selected_signs.json`) |
| `numpy_impl/nn.py` | The three architectures, layers and Adam optimiser |
| `numpy_impl/features2.py`, `prep_mw.py` | Landmark features (221 values per frame) and signer-independent folds |
| `numpy_impl/train2.py` | Pre-training, fine-tuning and testing for one model on one fold |
| `numpy_impl/run_gislr.py` | Merges the five folds of a run into one result |
| `numpy_impl/ens_all.py` | Builds the six-network RNN-LSTM ensemble |
| `numpy_impl/latency.py` | Measures CPU time per sequence |
| `numpy_impl/gradcheck.py` | Numerical gradient check of all three models |
| `numpy_impl/launch_*.ps1`, `keepawake.py` | Start all five folds in the background on Windows and keep the PC awake while they train |
| `paper/draw_figs.py`, `paper/figs/` | Paper figures |
| `demo/webcam_demo.py` | Live webcam demo (see above) |

## Reproducing the results

### 1. Install

```
pip install -r requirements.txt
```

### 2. Get the data

The data is not included in this repository. You need a Kaggle account with your API key in `~/.kaggle/kaggle.json`, and you must accept the rules of the [ASL Signs competition](https://www.kaggle.com/competitions/asl-signs).

1. From the public dataset [markwijkhuizen/gislr-dataset-public](https://www.kaggle.com/datasets/markwijkhuizen/gislr-dataset-public), download `X.npy` and `NON_EMPTY_FRAME_IDXS.npy` into one folder (from the dataset page, or with `kaggle_gislr/kds.py`). Point the code to that folder:
   ```
   set GISLR_MW=C:\path\to\gislr_mw        (Windows)
   export GISLR_MW=/path/to/gislr_mw       (Linux / macOS)
   ```
2. From the competition, download `train.csv` and `sign_to_prediction_index_map.json` with `kaggle_gislr/kget.py`. Save them in `kaggle_gislr/`, renaming `train.csv` to `train_index.csv`.

### 3. Train

Each model is trained one fold at a time, using the folds saved in `results_gislr_sd/folds.json`:

```
cd rerun_common_test/numpy_impl
mkdir ../my_run
cp ../results_gislr_sd/folds.json ../my_run/
FOLD=1 PRE=1 AUG=1 PRE_EPOCHS=25 python train2.py train ../my_run RNN-LSTM
...repeat for FOLD=2 to 5...
python run_gislr.py merge ../my_run RNN-LSTM
```

Use `CNN`, `RNN-LSTM` or `CNN-LSTM` as the model name. Each fold takes several hours on a CPU. On Windows, the `launch_*.ps1` scripts start all five folds in the background; edit the folder paths at the top of each script first.

To rebuild the six-network ensemble from the trained runs: `ENS8=1 python ens_all.py`.

## License

This project is licensed under the [MIT License](LICENSE). The GISLR data is subject to Kaggle's terms.
