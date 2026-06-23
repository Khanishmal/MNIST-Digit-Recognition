---
title: MNIST Digit Recognition System
emoji: ✍️
colorFrom: purple
colorTo: blue
sdk: streamlit
sdk_version: 1.58.0
app_file: app.py
pinned: false
---

# ✍️ MNIST Handwritten Digit Recognition System

An AI-powered handwritten digit recognition system using **Convolutional Neural Networks (CNN)** with **99.43% test accuracy**. This project demonstrates the practical application of Deep Learning for image classification with a user-friendly web interface.

![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-red)
![Streamlit](https://img.shields.io/badge/Streamlit-1.58.0-brightgreen)
![License](https://img.shields.io/badge/License-MIT-yellow)
![Accuracy](https://img.shields.io/badge/Accuracy-99.43%25-success)

---

## 📋 Table of Contents

- [Overview](#-overview)
- [Features](#-features)
- [Demo](#-demo)
- [Project Structure](#-project-structure)
- [Installation](#-installation)
- [Usage](#-usage)
- [Model Architecture](#-model-architecture)
- [Results](#-results)
- [Technologies Used](#-technologies-used)
- [Contributors](#-contributors)
- [License](#-license)

---

## 📖 Overview

The MNIST Digit Recognition System is an Artificial Intelligence and Deep Learning based project developed to identify and classify handwritten digits (0-9). The system utilizes a **Convolutional Neural Network (CNN)** trained on the MNIST dataset, which contains 70,000 grayscale images of handwritten digits.

### Key Highlights
- ✅ **99.43% Test Accuracy** - State-of-the-art performance
- ✅ **Real-time Recognition** - Draw digits and get instant predictions
- ✅ **Confidence Scoring** - Shows how certain the model is
- ✅ **Input Validation** - Rejects letters and invalid drawings
- ✅ **Prediction History** - Tracks all predictions
- ✅ **Model Comparison** - CNN vs MLP performance analysis

---

## ✨ Features

| Feature | Description |
| :--- | :--- |
| **🎨 Drawing Canvas** | Draw digits directly in the browser |
| **🔍 Real-time Prediction** | Instant digit recognition with confidence score |
| **📊 Confidence Bar** | Visual confidence indicator |
| **📈 Top-3 Predictions** | Shows alternative predictions |
| **⚙️ Confidence Threshold** | Adjustable acceptance threshold |
| **📋 Prediction History** | Track all predictions with timestamps |
| **🔬 Input Validation** | Rejects letters, scribbles, and empty drawings |
| **📊 Model Comparison** | Compare CNN vs MLP performance |
| **📱 Responsive Design** | Works on desktop and mobile devices |

---

## 🎥 Demo

### Live Demo on Hugging Face Spaces
👉 [https://huggingface.co/spaces/ishmaldev99/MNIST-DIGIT-RECOGNITION](https://huggingface.co/spaces/ishmaldev99/MNIST-DIGIT-RECOGNITION)

### How It Works

1. **Draw** a digit (0-9) on the canvas
2. Click **Predict**
3. The AI instantly recognizes your digit
4. View confidence score and alternative predictions

![Demo Screenshot](media/web_app.png)

---

## 📁 Project Structure
MNIST-Digit-Recognition-PyTorch/
│
├── app.py # Main Streamlit web application
├── train.py # Model training script
├── compare_models.py # MLP vs CNN comparison
├── requirements.txt # Python dependencies
├── README.md # Project documentation
│
├── models/
│ └── digit_recognition_0.pth # Trained model file
│
├── data/
│ └── (MNIST dataset auto-downloads here)
│
├── results/
│ ├── confusion_matrix.png
│ ├── training_curves.png
│ ├── model_comparison_curves.png
│ ├── model_comparison_barchart.png
│ └── predictions.png
│

---

## 🚀 Installation

### Prerequisites
- Python 3.10 or higher
- pip (Python package manager)

### Install Dependencies
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu

### Run the Web Application
python -m streamlit run app.py

### Compare Models (MLP vs CNN)
python compare_models.py