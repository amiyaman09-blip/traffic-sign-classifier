
# 🚦 Traffic Sign Classification Using PyTorch CNN

A deep learning project that classifies traffic signs into 43 different categories using a Convolutional Neural Network (CNN) implemented with **PyTorch**.

The project uses the **German Traffic Sign Recognition Benchmark (GTSRB)** dataset and demonstrates the complete deep learning workflow, including data preprocessing, augmentation, model training, validation, evaluation, and performance visualisation.

## 📌 Project Overview

Traffic sign recognition is an important application of computer vision in intelligent transportation systems and autonomous driving.

This project develops a CNN capable of identifying traffic signs from images and predicting their corresponding categories.

### Key Features

- Classification of 43 traffic sign categories.
- Custom CNN architecture implemented using PyTorch.
- Automatic GTSRB dataset downloading.
- Image resizing and normalization.
- Data augmentation using random rotation and colour jitter.
- Stratified training and validation split.
- Weighted random sampling to address class imbalance.
- Adam optimizer and Cross Entropy Loss.
- Learning rate scheduling and early stopping.
- Training and validation performance visualisation.
- Model evaluation using multiple classification metrics.

---

## 📂 Dataset

**German Traffic Sign Recognition Benchmark (GTSRB)**

The GTSRB dataset contains images of German traffic signs belonging to 43 different classes.

Dataset source: [GTSRB – Benchmark Information](https://benchmark.ini.rub.de/gtsrb_dataset.html)

### Data Preprocessing

The following preprocessing operations are performed:

1. Resize images to 64 × 64 pixels.
2. Convert images into PyTorch tensors.
3. Normalize RGB channels.
4. Apply random rotation and colour augmentation to training images.

### Dataset Split

| Dataset | Percentage |
|---|---:|
| Training | 80% |
| Validation | 20% |
| Testing | Official GTSRB test set |

The training dataset is divided into training and validation subsets using stratified sampling to preserve class distribution.

---

## 🧠 Model Architecture

The project uses a custom Convolutional Neural Network consisting of three convolutional blocks followed by a fully connected classifier.

### Architecture Components

| Component | Purpose |
|---|---|
| Conv2D | Extracts visual features from images |
| Batch Normalization | Stabilizes and improves training |
| ReLU | Introduces non-linearity |
| Max Pooling | Reduces spatial dimensions |
| Dropout | Helps prevent overfitting |
| Adaptive Average Pooling | Reduces feature maps to a fixed size |
| Fully Connected Layers | Performs final classification |

### Network Structure

```text
Input Image (3 × 64 × 64)
        |
        v
Convolution Block 1
  3 → 32 → 32
        |
     MaxPool
        |
        v
Convolution Block 2
 32 → 64 → 64
        |
     MaxPool
        |
        v
Convolution Block 3
64 → 128 → 128
        |
     MaxPool
        |
        v
Adaptive Average Pooling
        |
        v
Fully Connected Layer
     128 → 256
        |
        v
Output Layer
     256 → 43
        |
        v
Predicted Traffic Sign Class
```

The final layer produces 43 output scores, corresponding to the 43 traffic sign categories.

---

## ⚙️ Training Configuration

| Parameter | Value |
|---|---|
| Framework | PyTorch |
| Input size | 64 × 64 |
| Input channels | 3 (RGB) |
| Number of classes | 43 |
| Batch size | 64 |
| Epochs completed | 20 |
| Optimizer | Adam |
| Learning rate | 0.001 |
| Loss function | CrossEntropyLoss |
| Weight decay | 0.0001 |
| Learning rate scheduler | ReduceLROnPlateau |
| Early stopping patience | 5 epochs |
| Random seed | 42 |

The best-performing model is selected based on validation accuracy and saved as `best_model.pth`.

---

## 📊 Results and Visualisations

The model was trained for 20 epochs and evaluated on the official GTSRB test dataset.

### Final Performance

| Metric | Result |
|---|---:|
| Training Accuracy | 99.17% |
| Best Validation Accuracy | 99.85% |
| Test Accuracy | **98.20%** |

### Additional Evaluation Metrics

| Metric | Macro Average | Weighted Average |
|---|---:|---:|
| Precision | 97.18% | 98.31% |
| Recall | 97.94% | 98.20% |
| F1-Score | 97.44% | 98.22% |

The evaluation was performed on 12,630 test images across all 43 traffic sign classes.

### 1. Training and Validation Curves

The training curves show how training and validation loss and accuracy change over the 20 epochs.

![Training and Validation Curves](plots/training_curves.png)

### 2. Confusion Matrix

The confusion matrix evaluates classification performance across all 43 traffic sign categories and helps identify frequently misclassified signs.

![Confusion Matrix](plots/confusion_matrix.png)

### 3. Per-Class Accuracy

This graph compares classification accuracy across individual traffic sign categories.

![Per-Class Accuracy](plots/class_accuracy.png)

### Evaluation Report

The detailed classification report, including precision, recall, F1-score, and the number of test samples per class, is saved in:

`results/classification_report.txt`

---

## 🛠️ Technologies Used

| Technology | Application |
|---|---|
| Python | Programming language |
| PyTorch | Deep learning framework |
| Torchvision | Dataset loading and image transformations |
| NumPy | Numerical computations |
| Matplotlib | Data visualisation |
| Scikit-learn | Data splitting and evaluation metrics |
| Pillow | Image processing |

---

## 🚀 Installation and Execution

### 1. Clone the Repository

```bash
git clone https://github.com/YOUR-USERNAME/traffic-sign-classifier.git

cd traffic-sign-classifier
```

### 2. Create a Virtual Environment

```bash
py -m venv .venv
```

Activate it on Windows:

```bash
.venv\Scripts\activate
```

### 3. Install Dependencies

```bash
py -m pip install -r requirements.txt
```

### 4. Train the Model

```bash
py train.py
```

The training script automatically downloads the GTSRB dataset and begins training.

### 5. Evaluate the Model

```bash
py evaluate.py
```

The evaluation script loads the saved model, evaluates it on the official test dataset, and generates the classification report and performance graphs.

---

## 📁 Project Structure

```text
traffic-sign-classifier/
│
├── model.py
├── train.py
├── evaluate.py
│
├── requirements.txt
├── README.md
├── .gitignore
│
├── models/
│   └── best_model.pth
│
├── plots/
│   ├── training_curves.png
│   ├── confusion_matrix.png
│   └── class_accuracy.png
│
├── results/
│   └── classification_report.txt
│
└── data/
    └── GTSRB dataset (downloaded automatically)
```

---

## 🔍 Future Improvements

Potential extensions to this project include:

- Experimenting with deeper CNN architectures.
- Comparing different optimizers and learning rates.
- Implementing transfer learning using pretrained models.
- Improving generalisation through advanced data augmentation.
- Building a real-time traffic sign detection and classification application.
- Deploying the trained model through a web interface.

---

## 🔎 External Image Prediction

The project also includes a `predict.py` script that allows the trained CNN model to classify external traffic sign images.

To verify this functionality, an external **STOP sign** image was tested using the trained model.

### Prediction Output

The model correctly identified the STOP sign as **class 14**, with a confidence score of **99.97%**.

```text
TRAFFIC SIGN CLASSIFIER
-----------------------
Predicted class: 14
Confidence: 99.97 %
Actual class: 14
Prediction: CORRECT
Accuracy: 100%
```

### 4. External Image Prediction

The following screenshot shows the model's prediction for an external STOP sign image.

![External STOP Sign Prediction](./plots/prediction%20output.jpg)

The model successfully classified the external STOP sign image. The 100% accuracy displayed here refers only to this single labelled image. The official GTSRB test accuracy remains **98.20%**.

### Running External Image Prediction

Place an image named `stop.jpg` in the main project directory and run:

```bash
py predict.py
```

The script loads the saved model, processes the external image, and displays the predicted class and confidence score.
