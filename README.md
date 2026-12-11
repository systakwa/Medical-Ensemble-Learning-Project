# Project 2: Ensemble Learning & Intelligent Classification

## Group Project Overview
This repository contains the work of a 5-member team investigating Ensemble Learning and Artificial Neural Networks (ANN). To fulfill the multi-dataset requirement, each member was assigned a different medical dataset to evaluate. The common protocol includes 5-fold cross-validation, hyperparameter optimization (RandomizedSearchCV), and evaluation using F1-score, ROC-AUC, and MCC. 

*(Note: The individual notebooks for each team member will be uploaded to their respective folders as the project progresses).*

## Individual Contribution: Liver Disease Analysis
The primary focus of this repository is the **Liver Disease** dataset (analyzed by taboui takwa). This individual work includes:
1. **Benchmarking:** Comparing ANN against optimized ensembles (Gradient Boosting, XGBoost, Stacking).
2. **Explainable AI (XAI):** Using SHAP and Permutation Importance to identify alcohol and liver function tests as key predictors.
3. **Robustness Analysis:** Testing model stability against Gaussian noise and 10% missing data.
4. **RL Extension:** Developing a Gymnasium environment with a PPO agent for simulated medical treatment, and a UCB1 Bandit for intelligent model selection.


## How to Run
To reproduce the Liver Disease experiments:
```bash
pip install pandas numpy scikit-learn matplotlib seaborn xgboost shap gymnasium stable-baselines3
*Note: The dataset is provided in Excel format (`liver.xls`). The code has been updated to use `pd.read_excel()`.*
