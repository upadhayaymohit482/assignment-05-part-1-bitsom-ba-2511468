# Part 1: Neural Network Fundamentals and Training Behavior Analysis

## Project Overview
This repository contains a complete Part 1 neural network analysis for a supervised learning task. The objective is to predict customer churn using a structured dataset and to explain how a neural network learns through preprocessing, forward pass, loss calculation, backpropagation, parameter updates, training, evaluation, and hyperparameter experimentation.

## Dataset Used
The dataset used for this assignment is `customer_churn_nn.csv`.

Original shared dataset location: https://drive.google.com/drive/folders/1akV6po4Nrgkc3yQrJkzA6cJlV-wBvUYs?usp=sharing

A copy of the dataset is also included in this repository under:

```text
data/customer_churn_nn.csv
```

## Target Variable
The target column is `churn`:

- `0` = customer retained
- `1` = customer churned

## Feature Summary
- Identifier column: `customer_id` was removed before training.
- Categorical features: `region`, `plan_type`, `contract_type`, `payment_method`
- Numerical features: tenure, charges, login activity, support tickets, payment delays, data usage, satisfaction score, complaint recency, discounts, autopay, and referral count.

## Work Completed
The notebook covers the following tasks:

1. Dataset understanding and exploration
2. Missing value check and statistical summary
3. Target variable distribution analysis
4. Encoding categorical variables
5. Scaling numerical variables
6. Train-test split using stratification
7. Feed-forward neural network model building
8. Demonstration of forward pass, loss calculation, backpropagation, and parameter update
9. Model training and evaluation
10. Confusion matrix and classification metrics
11. Hyperparameter experimentation with multiple model configurations
12. Final reflection on weights, biases, activation functions, learning rate, underfitting, and overfitting

## Important Note on Class Imbalance
The churn class is highly imbalanced in this dataset. Because of this, only the training set was balanced using random oversampling. The test set was kept unchanged so that evaluation remains realistic.

## Best Model Summary
The best model was selected using test F1-score first, then test accuracy.

See the full comparison table in:

```text
results/model_comparison_table.csv
```

## Repository Structure
```text
part-1-neural-network-analysis/
│
├── README.md
├── notebook.ipynb
├── requirements.txt
├── data/
│   └── customer_churn_nn.csv
├── data_dictionary.md
└── results/
    ├── basic_statistical_summary.csv
    ├── dataset_summary.json
    ├── classification_report.txt
    ├── model_comparison_table.csv
    ├── model_comparison_table.png
    └── evaluation_outputs.png
```

## How to Run
Install the required libraries:

```bash
pip install -r requirements.txt
```

Then open and run:

```text
notebook.ipynb
```

## Final Interpretation
The neural network achieved strong overall accuracy, but because the churn class is much smaller than the retained class, accuracy alone is not enough. Precision, recall, F1-score, and the confusion matrix were used to judge whether the model is actually learning to identify churned customers. Oversampling the minority class helped the model pay more attention to churn cases instead of simply predicting the majority class.
