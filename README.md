# Breast Cancer Classification: Standard ML vs. Neural Network from Scratch

A clear, end-to-end Machine Learning project built on the **Breast Cancer Wisconsin Diagnostic Dataset** (`569` patient samples, `30` clinical features). 

The goal is twofold:
1. Build a reliable diagnostic classifier that prioritizes **catching malignant cases** (minimizing false negatives).
2. Compare industry-standard tools (`scikit-learn`) against a **neural network written completely from scratch in pure Python (`Micrograd`)**, showing how deep learning works under the hood without external frameworks.

---

## Project Highlights

* **Clinically Aware Evaluation:** In medical screening, missing a malignant tumor is far costlier than a false alarm. Models are evaluated primarily on **Malignant Recall (Sensitivity)** and **ROC-AUC**, rather than raw accuracy alone.
* **Clean, Leakage-Free Workflow:** Data splitting (`80/20` stratified) and feature scaling (`StandardScaler`) are strictly separated between training and test sets.
* **From-Scratch Neural Network:** A compact `[30 -> 8 -> 4 -> 1]` neural network (`289` parameters) built with scalar autograd achieves **93% Recall** (`39/42` malignant cases detected) and **0.9623 ROC-AUC** on unseen test data.

---

## Repository Structure

The project is organized into five step-by-step notebooks:

| Notebook | Description |
| :--- | :--- |
| **`01_eda.ipynb`** | **Data Exploration:** Checks dataset integrity (`569` rows, `30` features, zero missing values) and class balance (`62.7%` Benign vs. `37.3%` Malignant). |
| **`02_preprocessing_2.ipynb`** | **Data Preparation:** Performs a stratified `80/20` train-test split (`455` train, `114` test) and standardizes feature scales without data leakage. |
| **`03_baseline_models_2.ipynb`** | **Baseline Models:** Trains and evaluates `Logistic Regression` and `MLPClassifier` (`scikit-learn`) using confusion matrices and ROC curves. |
| **`04_micrograd_classifier_2.ipynb`** | **Neural Network from Scratch:** Implements scalar backpropagation (`Value`, `Neuron`, `Layer`, `MLP`) in pure Python and trains it on the clinical dataset. |
| **`05_hyperparameter_tuning_2.ipynb`** | **Hyperparameter Tuning:** Tests different network sizes, learning rates, and training epochs using mini-batch gradient descent. |

---

## Results at a Glance

Evaluated on the held-out test set (**`114` samples**: `72` Benign, `42` Malignant):

| Model | Framework | Test Accuracy | Malignant Recall | ROC-AUC | Key Takeaway |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **Micrograd MLP** | Pure Python (from scratch) | `90.35%` | **`93.00%`** (`39/42`) | **`0.9623`** | Matches standard libraries using only `289` parameters and basic Python math |
| **Logistic Regression** | `scikit-learn` | *See Notebook 03* | *See Notebook 03* | *See Notebook 03* | Fast, interpretable baseline confirming strong linear separability |
| **MLPClassifier** | `scikit-learn` | *See Notebook 03* | *See Notebook 03* | *See Notebook 03* | Vectorized neural baseline for speed and benchmark comparison |

