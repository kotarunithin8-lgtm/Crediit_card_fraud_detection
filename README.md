# Credit Card Fraud Detection

A machine learning classification project that identifies potentially fraudulent credit card transactions using supervised learning, chronological data splitting, and threshold optimization.

## Overview

Credit card fraud detection is a challenging binary classification problem due to the extremely low frequency of fraudulent transactions.

This project explores multiple machine learning algorithms to distinguish fraudulent transactions from legitimate ones while addressing severe class imbalance.

The objective is not simply to maximize accuracy, but to build a model that effectively identifies fraudulent transactions while maintaining a reasonable balance between precision and recall.

## Dataset

The dataset contains **284,807 transactions** with 30 input features and one binary target variable.

| Property                |   Value |
| ----------------------- | ------: |
| Total transactions      | 284,807 |
| Legitimate transactions | 284,315 |
| Fraudulent transactions |     492 |
| Fraud percentage        | 0.1727% |
| Missing values          |       0 |
| Duplicate rows detected |   1,081 |

### Features

- `Time`: Seconds elapsed between each transaction and the first transaction in the dataset.
- `V1`–`V28`: Numerical features obtained through PCA transformation.
- `Amount`: Transaction amount.
- `Class`: Target variable (0 = Legitimate, 1 = Fraud).

## Tech Stack

- **Language:** Python
- **Data Manipulation:** NumPy, Pandas
- **Visualization:** Matplotlib, Seaborn
- **Machine Learning:** Scikit-learn
- **Gradient Boosting:** XGBoost
- **Environment:** Google Colab / Jupyter Notebook

## Project Workflow

### 1. Exploratory Data Analysis

- Examined dataset structure, descriptive statistics and data quality.
- Analyzed the distribution of legitimate and fraudulent transactions.
- Investigated transaction amount distributions and their skewness.
- Applied logarithmic transformation to transaction amounts for visualization.
- Explored temporal transaction patterns.
- Analyzed feature correlations and their association with fraud.

### 2. Data Preprocessing

- Separated input features and target labels.
- Created chronological training, validation and testing sets using transaction timestamps.
- Used a 70% / 15% / 15% chronological split based on time quantiles.
- Applied StandardScaler, fitting it exclusively on the training set and using it to transform validation and test sets.

| Dataset    | Transactions | Fraudulent |
| ---------- | -----------: | ---------: |
| Training   |      199,368 |        384 |
| Validation |       42,718 |         56 |
| Testing    |       42,721 |         52 |

### 3. Model Development

Trained and compared three classification algorithms:

1. **Logistic Regression** – Used balanced class weights to account for class imbalance.
2. **Random Forest** – Used balanced subsample class weights with 300 estimators.
3. **XGBoost** – Used positive-class weighting and regularization to address class imbalance.

Models were initially compared using Average Precision and ROC-AUC on the validation set.

### 4. Classification Threshold Optimization

Instead of relying on the default classification threshold of 0.5, the project evaluates different probability thresholds using the validation set.

- Generated precision-recall curves.
- Calculated F1-scores across candidate thresholds.
- Selected the threshold maximizing validation F1-score.
- Compared the resulting precision and recall across models.

This allows the classification decision to be adjusted to the requirements of fraud detection.

### 5. Final Model Evaluation

The Random Forest model achieved the highest validation F1-score and was selected for final evaluation on the unseen test set.

## Results

\<details> \<summary>Validation performance comparison\</summary>

| Model               | Average Precision | ROC-AUC | Best F1 |
| ------------------- | ----------------: | ------: | ------: |
| Random Forest       |           0.87097 | 0.98847 | 0.88000 |
| XGBoost             |           0.85419 | 0.99098 | 0.86275 |
| Logistic Regression |           0.83934 | 0.98279 | 0.83495 |

\</details>

### Final Test Performance

\<details> \<summary>Random Forest evaluation\</summary>

| Metric                   |        Score |
| ------------------------ | -----------: |
| Average Precision        | **0.770443** |
| ROC-AUC                  | **0.946574** |
| Precision                | **0.886364** |
| Recall                   | **0.750000** |
| F1-score                 | **0.812500** |
| Classification Threshold |     0.323145 |

\</details>

### Confusion Matrix

|                   | Predicted Legitimate | Predicted Fraud |
| ----------------- | -------------------: | --------------: |
| Actual Legitimate |               42,664 |               5 |
| Actual Fraud      |                   13 |              39 |

The final model correctly identified 39 out of 52 fraudulent transactions while generating only 5 false positives on the test set.

## Key Takeaways

Through this project, I explored:

- Handling highly imbalanced classification datasets.
- Exploratory data analysis and feature correlation.
- Chronological data splitting and leakage-aware preprocessing.
- Training and comparing multiple machine learning algorithms.
- Class weighting for imbalanced classification.
- Precision-recall trade-offs and classification threshold optimization.
- Evaluating classification models using Average Precision, ROC-AUC and F1-score.

## Repository Structure

```text
Credit_card_fraud_detection/
│
├── Credit_card_fraud_detection.ipynb
└── README.md
```

## How to Run

1. Clone this repository:

   ```bash
   git clone https://github.com/YOUR_USERNAME/Crediit_card_fraud_detection.git
   ```

2. Install the required libraries:

   ```bash
   pip install numpy pandas matplotlib seaborn scikit-learn xgboost imbalanced-learn shap
   ```

3. Download the dataset and place `creditcard.csv` in the working directory.

4. Open the notebook in Google Colab or Jupyter Notebook.

5. Execute the notebook cells sequentially.

## Future Improvements

- Explore advanced techniques for handling class imbalance.
- Perform systematic hyperparameter optimization.
- Investigate feature importance and model explainability using SHAP.
- Experiment with cost-sensitive learning and alternative classification strategies.

---

**Project:** Credit Card Fraud Detection
**Language:** Python
**Framework:** Scikit-learn, XGBoost

