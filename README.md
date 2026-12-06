# Layoff-prediction
Predicting employee layoffs with machine learning: Logistic Regression, Decision Tree and Random Forest compared on 30,000 employee records.

# Employee Layoff Prediction using Machine Learning

A data mining and machine learning project that predicts whether an employee will be laid off, based on job, performance and team-level attributes. Three classification models are built, tuned and compared.

## Project Overview
Layoffs affect both organisations and employees. This project asks which factors drive layoff decisions and how well a model can predict them. It follows a complete ML workflow: data exploration, preprocessing, model training, cross-validation, hyperparameter tuning and evaluation.

## Dataset
- Size:30,000 employee records, 15 columns
- Target variable:laid_off (0 = retained, 1 = laid off)
- Class balance:about 79.6% retained and 20.4% laid off (imbalanced)
- Features:
  - Employment: `department`, `cost_center_type`, `mgmt_layer`, `level`, `tenure_years`, `is_recent_hire`, `remote`
  - Performance and pay: `performance_rating`, `on_pip`, `salary_k_usd`, `high_salary`
  - Organisational factors: `team_wind_down`, `role_redundant`
- No missing values; 8 duplicate rows were removed.

## Methodology
1. Exploratory Data Analysis:target distribution and layoffs by department, performance rating and tenure
2. Preprocessing:duplicate removal, median imputation and standard scaling for numeric features, most-frequent imputation and one-hot encoding for categorical features, all inside a scikit-learn `Pipeline` and `ColumnTransformer`
3. Train/test split: 80/20, stratified, `random_state=42`
4. Models: Logistic Regression, Decision Tree, Random Forest
5. Validation: 5-fold Stratified Cross-Validation
6. Tuning: `GridSearchCV` on all three models
7. Evaluation: accuracy, precision, recall and confusion matrix
8. Interpretation: Random Forest feature importance

## Results

| Model | CV Accuracy (tuned) | Test Accuracy | Precision | Recall |
| Logistic Regression | 0.8635 | 0.8661 | 0.7546 | 0.5082 |
| Decision Tree | 0.8488 | 0.8570 | 0.7281 | 0.4755 |
| Random Forest | 0.8621 | 0.8645 | 0.7821 | 0.4640 |

- Tuning improved the Decision Tree most, from about 77% to about 86% accuracy.
- Logistic Regression had the best accuracy and recall, while Random Forest had the best precision.
- The models are very good at identifying employees who are retained, but recall for actual layoffs is around 46–51%, so about half of the layoffs are missed. Handling the class imbalance (e.g. class weights, SMOTE, threshold tuning) is a clear next step.

## Key Insights
- `team_wind_down` is by far the strongest predictor (about 58% of Random Forest feature importance). Layoffs here are driven more by team-level restructuring than by individual factors.
- Performance rating, salary, tenure and cost-center type come next, followed by role redundancy and PIP status.

## Tech Stack
Python, Pandas, NumPy, Matplotlib, Seaborn, Scikit-learn, Google Colab

## Future Improvements
- Address class imbalance to improve layoff recall
- Try Gradient Boosting 
- Evaluate with ROC-AUC and precision-recall curves
- Add SHAP for explainability
