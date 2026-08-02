# Breast-Cancer-Classification-with-Machine-Learning-and-Micrograd

# Breast Cancer Classification with Machine Learning and Micrograd

This project explores the Wisconsin Diagnostic Breast Cancer dataset and develops a complete binary classification workflow, from exploratory data analysis and preprocessing to baseline machine-learning models and a neural network implemented from scratch with a Micrograd-style automatic differentiation system.

The goal of the project is not only to obtain good predictive performance, but also to understand how the learning process works internally through forward propagation, loss computation, and backpropagation.

---

## Project overview

The dataset contains 569 samples and 30 numerical input features extracted from digitized images of breast mass cell nuclei. The target variable is binary and represents malignant or benign diagnosis.

The project follows a structured workflow:

1. Exploratory data analysis
2. Data preprocessing
3. Baseline model development
4. Neural network implementation with Micrograd
5. Hyperparameter tuning
6. Final project conclusions

---

## Dataset

This project uses the **Wisconsin Diagnostic Breast Cancer** dataset available through `scikit-learn`.

### Main characteristics
- 569 total samples
- 30 predictive numerical features
- Binary classification target:
  - `0 = malignant`
  - `1 = benign`

---

## Notebooks

### `01_data_exploration.ipynb`
Explores the dataset structure, class balance, descriptive statistics, feature distributions, and correlation heatmaps.

### `02_preprocessing.ipynb`
Prepares the data for modeling using train-test splitting and feature scaling.

### `03_baseline_models.ipynb`
Builds baseline machine-learning classifiers for comparison against the custom neural-network approach.

### `04_micrograd_classifier.ipynb`
Implements a small neural network from scratch using Micrograd-style scalar automatic differentiation. This notebook focuses on understanding how backpropagation works at a low level.

### `05_hyperparameter_tuning.ipynb`
Tests different neural-network configurations, such as architecture, learning rate, and number of epochs, in order to compare performance.

### `06_final_conclusion.ipynb`
Summarizes the complete project, highlights the main findings, and discusses possible future improvements.

---

## Data preparation

The data was split using an 80/20 stratified train-test split:
- Training set: 455 samples
- Test set: 114 samples

Feature scaling was applied with `StandardScaler` so that all input variables could be placed on a comparable numerical scale before training.

---

## Final Micrograd results

The custom Micrograd-based classifier achieved the following results on the test set:

| Metric | Value |
|---|---:|
| Accuracy | 0.9035 |
| ROC-AUC | 0.9623 |
| Malignant precision | 0.83 |
| Malignant recall | 0.93 |
| Malignant F1-score | 0.88 |
| Benign precision | 0.96 |
| Benign recall | 0.89 |
| Benign F1-score | 0.92 |

These results show that a compact neural network built from scratch can perform well on this dataset while remaining useful for educational purposes.

---

## Technologies used

- Python
- Jupyter Notebook
- NumPy
- Pandas
- Matplotlib
- Seaborn
- scikit-learn

---

## Future improvements

Possible next steps for the project include:

- Cross-validation instead of a single train-test split
- Comparison with additional classical machine-learning models
- More systematic hyperparameter search
- Feature importance analysis
- ROC and precision-recall curve analysis
- Migration from notebook-only code to reusable modules in `src/`

---

## License

This project is released under the MIT License.
