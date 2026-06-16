# Loan Default Prediction Model

This repository contains the code and analysis for a loan default prediction model. The goal of this project is to predict whether a loan applicant will default on their loan based on various financial and demographic features.

## Dataset

The project uses the `Loan_default.csv` dataset, which includes the following features:
*   `LoanID`: Unique identifier for each loan.
*   `Age`: Age of the applicant.
*   `Income`: Annual income of the applicant.
*   `LoanAmount`: Amount of the loan requested.
*   `CreditScore`: Credit score of the applicant.
*   `MonthsEmployed`: Number of months the applicant has been employed.
*   `NumCreditLines`: Number of credit lines the applicant has.
*   `InterestRate`: Interest rate of the loan.
*   `LoanTerm`: Term of the loan in months.
*   `DTIRatio`: Debt-to-income ratio.
*   `Education`, `EmploymentType`, `MaritalStatus`, `HasMortgage`, `HasDependents`, `LoanPurpose`, `HasCoSigner`: Categorical features describing the applicant's background and loan details.
*   `Default`: The target variable, indicating whether the loan defaulted (1) or not (0).

## Data Preprocessing

1.  **Missing Values**: The dataset was checked for missing values, and none were found.
2.  **Categorical Feature Encoding**: Categorical features were one-hot encoded using `pd.get_dummies` to convert them into a numerical format suitable for machine learning models.
3.  **Data Splitting**: The data was split into training and testing sets using `train_test_split` with a 80/20 ratio and `stratify=y` to maintain the proportion of default cases in both sets.

## Model Training

A Logistic Regression model was trained on the preprocessed data.

### Logistic Regression Model
*   **Algorithm**: Logistic Regression
*   **Solver**: 'liblinear' (suitable for small datasets and L1/L2 regularization)
*   **Random State**: 42 (for reproducibility)

## Model Performance

After training, the Logistic Regression model's performance was evaluated using accuracy and F1 score on the test set. The dataset is imbalanced, with a default rate of approximately 11.6%.

*   **Accuracy**: 0.8842 (88.42%)
*   **F1 Score**: 0.0117 (1.17%)

### Interpretation of Results

The high accuracy suggests that the model is generally good at predicting non-default cases (the majority class). However, the very low F1 score indicates that the model is performing poorly in identifying actual loan defaults (the positive class). This is a common issue with imbalanced datasets where a model can achieve high accuracy by simply predicting the majority class most of the time, while failing to correctly identify the minority class.

## Next Steps

To improve the model's ability to predict loan defaults, potential next steps include:
*   **Addressing Class Imbalance**: Techniques such as oversampling the minority class (e.g., SMOTE), undersampling the majority class, or using different loss functions.
*   **Feature Engineering**: Creating new features or transforming existing ones to better capture patterns related to loan defaults.
*   **Exploring Other Models**: Evaluating other classification algorithms like Random Forests, Gradient Boosting Machines (XGBoost, LightGBM), or Support Vector Machines, which might handle imbalanced data or complex relationships better.
*   **Hyperparameter Tuning**: Optimizing the hyperparameters of the chosen model.
```