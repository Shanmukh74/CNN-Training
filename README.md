# 🧠 Neural Vision: Live CNN Digit Recognition

A real-time handwritten digit recognition system built using **PyTorch**, **Convolutional Neural Networks (CNNs)**, and **Pygame**. The model is trained on the **MNIST dataset** and allows users to draw digits on a canvas while the CNN predicts the digit in real time along with probability scores for all classes.

---

## 📌 Project Overview

This project demonstrates the complete workflow of a deep learning image classification application:

* Train a CNN using the MNIST handwritten digit dataset
* Evaluate model accuracy on unseen test data
* Save trained model weights
* Load the trained model into a Pygame application
* Draw digits on a canvas and receive live predictions

---

## 🚀 Features

* Real-time handwritten digit recognition
* CNN-based image classification
* Live probability visualization for digits 0-9
* Interactive drawing canvas using Pygame
* Trained on the MNIST dataset
* High validation accuracy (~98%+)

---

## 🏗️ Project Structure

```text
CNN-Training/
│
├── app.py                # Real-time digit recognition application
├── train.py              # CNN training script
├── test-accuracy.py      # Model evaluation script
├── model.py              # CNN architecture definition
├── cnn_weights.pth       # Trained model weights
├── data/                 # MNIST dataset
├── .gitignore
└── README.md
```

---

## 🧠 CNN Architecture

The model consists of:

### Convolution Layer 1

* Input Channels: 1 (Grayscale)
* Output Channels: 32
* Kernel Size: 3×3

### Convolution Layer 2

* Input Channels: 32
* Output Channels: 64
* Kernel Size: 3×3

### Pooling Layer

* Max Pooling (2×2)

### Fully Connected Layers

* FC1: 3136 → 128
* FC2: 128 → 10

### Activation Function

* ReLU

### Output

* 10 classes representing digits 0–9

---

## 📊 Dataset

### MNIST Dataset

The MNIST dataset contains:

* 60,000 training images
* 10,000 testing images
* 28×28 grayscale handwritten digits
* Classes: 0–9

Dataset is automatically downloaded using TorchVision.

---

## ⚙️ Installation

### Clone Repository

```bash
git clone https://github.com/your-username/cnn-training.git
cd cnn-training
```

### Create Virtual Environment

```bash
python -m venv .venv
```

### Activate Virtual Environment

#### Windows

```bash
.\.venv\Scripts\Activate.ps1
```

#### Mac/Linux

```bash
source .venv/bin/activate
```

### Install Dependencies

```bash
pip install torch torchvision pygame numpy
```

---

## 🎯 Training the Model

Run the training script:

```bash
python train.py
```

The script will:

* Download MNIST dataset
* Train the CNN for 5 epochs
* Save learned weights as:

```text
cnn_weights.pth
```

---

## 📈 Evaluating Model Accuracy

Run:

```bash
python test-accuracy.py
```

Sample Output:

```text
========================================
FINAL VALIDATION ACCURACY: 98.45%
Correctly Classified: 9845 / 10000 images
========================================
```

---

## 🎨 Running the Application

Launch the digit recognition interface:

```bash
python app.py
```

### Controls

* Draw a digit using the mouse
* Release mouse button for prediction
* Press **Spacebar** to clear the canvas

The model displays:

* Predicted digit
* Probability distribution for digits 0–9
* Live neural network inference

---

## 🔄 Workflow

```text
MNIST Dataset
      │
      ▼
Data Preprocessing
      │
      ▼
CNN Training
      │
      ▼
Model Evaluation
      │
      ▼
Save Weights (cnn_weights.pth)
      │
      ▼
Load Model in Pygame
      │
      ▼
Live Digit Recognition
```

---

## 🛠️ Technologies Used

* Python
* PyTorch
* TorchVision
* NumPy
* Pygame
* Convolutional Neural Networks (CNN)

---

## 📚 Learning Outcomes

Through this project, the following concepts were implemented and explored:

* Deep Learning Fundamentals
* Convolutional Neural Networks
* Image Classification
* Feature Extraction
* Forward and Backpropagation
* Model Training and Evaluation
* Real-Time AI Applications
* PyTorch Framework
* Computer Vision Basics

---

## 📸 Sample Use Case

1. User draws a digit on the canvas.
2. The image is resized to 28×28 pixels.
3. The trained CNN processes the image.
4. Softmax probabilities are generated.
5. The digit with the highest probability is displayed as the prediction.

---

## 👨‍💻 Author

**Peruri Srinivasa Sai Shanmukh**
B.Tech CSE (Internet of Things)
SRM Institute of Science and Technology (SRMIST)

---

## ⭐ Future Enhancements

* Support for alphabet recognition
* Custom dataset training
* Model visualization dashboard
* GPU acceleration
* Web deployment using Flask/Streamlit
* Multi-digit recognition

---

### If you found this project useful, consider giving it a ⭐ on GitHub! 🚀
