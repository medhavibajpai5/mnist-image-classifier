# CNN-Based Image Classification System

A simple, interview-ready Deep Learning project demonstrating an end-to-end image classification pipeline using TensorFlow/Keras and Flask.

## 📌 Project Overview

Dataset: MNIST (Handwritten digits 0-9)

Model: Convolutional Neural Network (CNN)

Backend: Python, TensorFlow, Flask

Frontend: HTML5

## 🧠 Model Architecture

Input: 28x28x1 Grayscale Images

Conv2D: 32 filters, ReLU activation

MaxPooling: 2x2

Conv2D: 64 filters, ReLU activation

MaxPooling: 2x2

Flatten

Dense: 64 units, ReLU

Output: 10 units, Softmax (Classes 0-9)

## 🚀 How to Run

1. Install Dependencies

pip install -r requirements.txt


2. Train the Model

This will download the dataset, train the CNN, generate plots, and save the model to model/cnn_model.h5.

python train.py


3. Run the Web App

Start the Flask server to test predictions via a web interface.

python app.py


** Open your browser at http://127.0.0.1:5000/ **

## 📊 Sample Output

Training Accuracy: ~99%

Test Accuracy: ~98.5%

Plots: Saved as training_results.png

## 🧪 Testing with Images

Since MNIST uses white digits on black backgrounds, ensure your test images are similar, or the preprocessing in app.py handles standard conversion (resizing and grayscale).
