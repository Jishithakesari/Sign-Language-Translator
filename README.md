# Sign Language Translator for Speech and Hearing Impaired Using Landmark Detection

Code, trained models and results for the research paper **"Sign Language Translator for Speech and Hearing Impaired Using Landmark Detection"**.

**Authors:** Jishitha Reddy Kesari, Dr. M Nagaraju, K Naga Harshita, Nehasri Jatoth
**Institution:** Institute of Aeronautical Engineering, Hyderabad, India

## Overview

The system recognises isolated American Sign Language (ASL) signs from a webcam in real time. MediaPipe Holistic tracks the face, body and hands in every frame, giving 1,662 landmark values per frame. A sign is represented as a 30-frame sequence of these landmarks, and a deep learning model maps the sequence to a word.

Three architectures are compared under the same data, preprocessing, folds and test recordings:

1. **CNN:** convolution layers on each frame, averaged over the 30 frames. Fast, but weak at modelling motion over time.
2. **RNN-LSTM:** stacked LSTM layers that model how the landmarks move over time.
3. **CNN-LSTM:** convolution layers for per-frame features, followed by LSTM layers for time.

## Results

The models are evaluated on the [Kaggle GISLR dataset](https://www.kaggle.com/competitions/asl-signs) (Google Isolated Sign Language Recognition): 19 signs, 7,080 smartphone recordings by 21 signers. Each network is first pre-trained on all 250 GISLR signs using training recordings only, then fine-tuned on the 19 signs. Scores are the mean over 5 stratified folds, each fold tested on recordings the model never saw.

| Model | Test accuracy | Weighted F1 | Parameters | CPU time per sequence |
|---|---|---|---|---|
| **RNN-LSTM** | **91.2% ± 1.2** | **0.91** | 790 K | 1.5 ms |
| CNN-LSTM | 87.6% ± 0.9 | 0.88 | 250 K | 3.8 ms |
| CNN | 81.9% ± 1.6 | 0.82 | 61 K | 3.2 ms |

- Averaging six separately trained RNN-LSTMs raises accuracy to **92.5% ± 0.8**.
- With the test signers kept entirely out of training (signer-independent folds), the RNN-LSTM still reaches **82.3%**. Most of the remaining error comes from differences between signers.
- CPU time is the median for one 30-frame sequence on one thread of an Intel Core i7-14700HX.

The 19 signs are ANOTHER, BETTER, BLUE, BOOK, BOY, CAR, CHAIR, DOLL, DROP, EYE, MANY, OWL, PIZZA, POTTY, SAY, SCISSORS, SHIRT, WAIT and YES. Five of them also appear in the WLASL data used for the first version of the project; the other 14 were picked at random (seed 42). The list is in `kaggle_gislr/selected_signs.json`.

## Repository structure

### Live webcam app (TensorFlow, WLASL data)

| File | Purpose |
|---|---|
| `01_extract_landmarks.py` | Extracts and normalises MediaPipe landmarks from the videos |
| `01b_augment_data.py` | Augments the landmark sequences |
| `02a_train_rnn_lstm.py`, `02b_train_cnn_lstm.py` | Train the RNN-LSTM and CNN-LSTM |
| `03a_inference_rnn_lstm.py`, `03b_inference_cnn_lstm.py` | Real-time webcam translation |
| `04a_metrics_rnn_lstm.py`, `04b_metrics_cnn_lstm.py` | Reports, confusion matrices and per-class recall |
| `action_model.h5`, `cnn_lstm_model.h5`, `actions.npy` | Trained models and their sign list |
| `asl_data_v2/` | Extracted landmark sequences |
| `video_downloader.py`, `WLASL_v0.3.json` | Download the WLASL videos |

### Experiments for the paper (`rerun_common_test/`, GISLR data)

| Path | Purpose |
|---|---|
| `numpy_impl/nn.py` | The three architectures and their training, written in NumPy |
| `numpy_impl/features2.py`, `select_features2.py` | Landmark features and feature selection |
| `numpy_impl/prep_mw.py` | Builds the folds (`folds.json`) |
| `numpy_impl/train2.py` | Pre-training, fine-tuning and testing for one model and one fold |
| `numpy_impl/run_gislr.py` | Merges the folds of a run into one result |
| `numpy_impl/ens_all.py`, `ens_rnn.py` | Ensembles of several trained networks |
| `numpy_impl/latency.py` | CPU time per sequence |
| `numpy_impl/launch_*.ps1` | Start all five folds of a run in the background (Windows) |
| `results_paper_gislr/`, `results_paper_ens8/` | The final numbers reported in the paper |
| `results_gislr_*/` | Every training run: trained weights (`weights_*.npz` after fine-tuning, `pre_*.npz` after pre-training), per-fold scores, confusion matrices and logs |
| `paper/draw_figs.py`, `paper/figs/` | Paper figures |
| `colab/ASL_rerun.ipynb` | Notebook for running the experiments on Google Colab |

Training checkpoints (`ckpt_*.pkl`) and cached features (`features.npz`) are not included because of their size. The scripts recreate them.

## Getting started

### 1. Install

```
pip install -r requirements.txt
```

### 2. Live webcam translation

```
python 03a_inference_rnn_lstm.py
```

To retrain on your own recordings, run `01_extract_landmarks.py`, then `02a_train_rnn_lstm.py` or `02b_train_cnn_lstm.py`, then `04a`/`04b` for the metrics.

### 3. Reproduce the paper results

The GISLR data is not included, because Kaggle's competition rules do not allow it to be shared. To get it:

1. Join the competition at https://www.kaggle.com/competitions/asl-signs and accept its rules.
2. Put your Kaggle API key in `~/.kaggle/kaggle.json`.
3. Download the data, then select the 19 signs:
   ```
   python kaggle_gislr/kget.py train.csv <landmark files...>
   python kaggle_gislr/prepare_gislr.py <raw_dir> kaggle_gislr/gislr19_530.npz
   ```

Then train one model on one fold, and merge the folds when all five are done:

```
cd rerun_common_test/numpy_impl
FOLD=1 PRE_EPOCHS=25 python train2.py train ../results_gislr_sd RNN-LSTM
python run_gislr.py merge ../results_gislr_sd RNN-LSTM
```

The model can be `CNN`, `RNN-LSTM` or `CNN-LSTM`. On Windows, `launch_all.ps1` starts every fold in the background. Each fold takes several hours on a CPU.

## License

This project is licensed under the [MIT License](LICENSE). The GISLR data is subject to Kaggle's competition rules.
