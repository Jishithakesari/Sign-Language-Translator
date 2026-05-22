# Sign Language Translator for Speech and Hearing Impaired Using Landmark Detection

This repository contains the official code implementation for the research paper: **"Sign Language Translator for Speech and Hearing Impaired Using Landmark Detection"**. 

**Authors:** Jishitha Reddy Kesari, Dr. M Nagaraju, K Naga Harshita, Nehasri Jatoth  
**Institution:** Institute of Aeronautical Engineering, Hyderabad, India

## 📖 Overview
This project presents a real-time American Sign Language (ASL) recognition framework using deep learning architectures in conjunction with MediaPipe-based skeletal landmark extraction. 

In order to overcome the difficulties of hand motion, body position, lighting conditions, and background complexity, this system records 1,662 skeleton landmark coordinates from the hands, face, and body to create a spatiotemporal representation of motions across 30-frame sequences.

## 🧠 Architectures Compared
Three deep learning pipelines were created, evaluated, and are included in this repository:

1. **CNN:** Standalone Convolutional Neural Network (Limited temporal learning).
2. **RNN-LSTM:** Recurrent Neural Network with Long Short-Term Memory (Excellent temporal learning).
3. **CNN-LSTM:** Hybrid model combining CNN layers for spatial feature extraction and LSTM layers for temporal modeling.

### Key Results
*   **CNN-LSTM** offered the best overall efficiency and performance balance, achieving the highest validation accuracy (**96%**) and highest weighted F1-score (**0.96**).
*   **RNN-LSTM** showed highly effective temporal learning capabilities with a validation accuracy of **95%** and a weighted F1-score of **0.95**.
*   **CNN** struggled to manage temporal relationships, achieving a validation accuracy of **90%**.

## 📂 Repository Structure
Both the RNN-LSTM and CNN-LSTM architectures have been merged into this repository for easy comparison.

*   `01_extract_landmarks.py` - Script using MediaPipe Holistic to extract and normalize data.
*   `02a_train_rnn_lstm.py` - Training script for the RNN-LSTM model.
*   `02b_train_cnn_lstm.py` - Training script for the CNN-LSTM model.
*   `03a_inference_rnn_lstm.py` - Real-time webcam inference using RNN-LSTM.
*   `03b_inference_cnn_lstm.py` - Real-time webcam inference using CNN-LSTM.

## 🚀 Getting Started

1. **Environment Setup:** Ensure you have Python installed and install dependencies (e.g., TensorFlow, OpenCV, MediaPipe, NumPy, Scikit-learn).
2. **Data Processing:** Run `01_extract_landmarks.py` to prepare your dataset.
3. **Training:** Run either `02a_train_rnn_lstm.py` or `02b_train_cnn_lstm.py` to train your desired model.
4. **Real-time Inference:** Run the corresponding `03a` or `03b` script to launch the webcam interface and test real-time sign language translation.

## 📄 License
This project is licensed under the [MIT License](LICENSE) - allowing open use, modification, and distribution for academic and commercial purposes.
