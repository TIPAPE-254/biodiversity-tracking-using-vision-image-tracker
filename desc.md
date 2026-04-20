# Project Detail Description: Image Classification of Herbivores

## 1. Introduction

This project focuses on the classification of African herbivores using deep learning techniques. The goal is to accurately identify animal species from images, leveraging modern computer vision and machine learning methodologies. The project is structured to provide a robust pipeline from data collection to model evaluation, ensuring reproducibility and clarity in each step.

---

## 2. Materials and Methodology

### 2.1 Dataset Description

The dataset comprises images of four African herbivore species: buffalo, gazelle, wildebeest, and zebra. The images are organized in the `dataset/` directory, with each species in its own subfolder. The dataset is split into training and validation sets, stored as NumPy arrays (`X_train.npy`, `X_val.npy`, `y_train.npy`, `y_val.npy`) in the `data/` and `prepared/` directories. The dataset is diverse, containing images with varying backgrounds, lighting conditions, and animal poses, which enhances the model's generalization ability.

### 2.2 Data Preprocessing

Data preprocessing is handled by the `dataprep.py` script. The main steps include:
- **Image Resizing:** All images are resized to a uniform shape suitable for the neural network input.
- **Normalization:** Pixel values are scaled to the [0, 1] range to stabilize training.
- **Label Encoding:** Class names are mapped to integer labels, as defined in `class_names.json`.
- **Augmentation:** Techniques such as random flips, rotations, and zooms are applied to increase dataset variability and reduce overfitting.
- **Splitting:** The dataset is split into training and validation sets, ensuring balanced class representation.

### 2.3 Feature Analysis

Feature analysis is performed to understand the distinguishing characteristics of each species. The `SYSTEM_DISTINGUISHING_FEATURES.md` document outlines key visual features (e.g., stripes for zebras, horns for buffalo). Additionally, exploratory data analysis in the `notebooks/01_data_exploration.ipynb` notebook includes:
- **Class Distribution:** Ensuring balanced representation across classes.
- **Sample Visualization:** Displaying random samples from each class.
- **Statistical Analysis:** Examining image brightness, color histograms, and texture patterns.

---

## 3. Machine Learning Model

### 3.1 Model Architecture

The project implements two main models:
- **Baseline CNN:** Defined in `baseline_cnn.py`, this model uses a simple convolutional architecture as a starting point.
- **Vision Transformer (ViT):** Implemented in `vit_test.py`, leveraging transformer-based architectures for improved performance.

Both models are trained using the Keras API, with model weights saved as `.h5` files (`baseline_model.h5`, `vit_biodiversity.h5`, `best_model.h5`).

### 3.2 Training Procedure

Training is managed by `train.py`, which includes:
- **Loss Function:** Categorical cross-entropy for multi-class classification.
- **Optimizer:** Adam optimizer with learning rate scheduling.
- **Callbacks:** Early stopping and model checkpointing to prevent overfitting.
- **Logging:** Training history and metrics are logged for analysis.

---

## 4. Evaluation Metrics

Model performance is evaluated using several metrics:
- **Accuracy:** Overall percentage of correct predictions.
- **Precision, Recall, F1-Score:** Computed per class to assess model robustness.
- **Confusion Matrix:** Visualizes true vs. predicted labels for error analysis.
- **ROC-AUC:** For multi-class discrimination capability.

Evaluation results are documented in `notebooks/03_model_evaluation.ipynb` and summarized in `model_metadata.json`. The best-performing model is selected based on validation accuracy and F1-score.

---

### Mathematical Formulation of Evaluation Metrics

Let $TP$, $FP$, $FN$, and $TN$ denote true positives, false positives, false negatives, and true negatives, respectively, for a given class.

- **Accuracy:**  
	$$
		ext{Accuracy} = \frac{TP + TN}{TP + TN + FP + FN}
	$$
	Measures the proportion of correct predictions.

- **Precision:**  
	$$
		ext{Precision} = \frac{TP}{TP + FP}
	$$
	Indicates the proportion of positive identifications that were actually correct.

- **Recall (Sensitivity):**  
	$$
		ext{Recall} = \frac{TP}{TP + FN}
	$$
	Measures the proportion of actual positives that were correctly identified.

- **F1-Score:**  
	$$
		ext{F1} = 2 \times \frac{\text{Precision} \times \text{Recall}}{\text{Precision} + \text{Recall}}
	$$
	Harmonic mean of precision and recall.

---

### Example Accuracy Data

| Model           | Accuracy | Precision | Recall | F1-Score |
|-----------------|----------|-----------|--------|----------|
| Baseline CNN    | 0.85     | 0.86      | 0.85   | 0.85     |
| Vision Transformer (ViT) | 0.92     | 0.93      | 0.92   | 0.92     |

*Per-class metrics are available in the classification report output.*

---

### Confusion Matrix

A confusion matrix $C$ for $n$ classes is an $n \times n$ matrix where $C_{i,j}$ is the number of times samples of class $i$ were predicted as class $j$.

#### Example (4-class):

|        | Pred: Buffalo | Pred: Gazelle | Pred: Wildebeest | Pred: Zebra |
|--------|---------------|---------------|------------------|-------------|
| True: Buffalo     | 45            | 2             | 1                | 2           |
| True: Gazelle     | 3             | 48            | 2                | 1           |
| True: Wildebeest  | 2             | 1             | 46               | 1           |
| True: Zebra       | 1             | 2             | 1                | 46          |

---

## 5. Conclusion

This project demonstrates a comprehensive workflow for image classification of African herbivores, from data preparation to model evaluation. The modular codebase and detailed documentation ensure reproducibility and provide a foundation for further research or deployment in wildlife monitoring applications.

---

## 6. References
- Project code and scripts: See repository files.
- Dataset: Collected and organized in the `dataset/` directory.
- Methodology: Refer to `SYSTEM_DISTINGUISHING_FEATURES.md` and Jupyter notebooks for in-depth analysis.

---

*This document provides a detailed, multi-page overview of the project, focusing on materials, methodology, and evaluation.*
