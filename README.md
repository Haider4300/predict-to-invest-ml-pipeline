# Predict to Invest: MLR Pipeline for Startup Profitability

**Author:** Ali Haider (AI Engineer)

---

## Project Overview

This project builds a **Multiple Linear Regression (MLR)** model to predict startup profitability based on spending across R&D, Administration, and Marketing departments. The pipeline follows industry best practices for supervised machine learning regression tasks.

## Business Objective

Help venture capital firms make data-driven investment decisions by identifying which spending categories most strongly correlate with startup profitability.

## Dataset

The **50 Startups** dataset contains:
- **50 samples** of startup companies
- **5 columns**: R&D Spend, Administration, Marketing Spend, State, Profit
- **3 numeric features** (spending categories)
- **1 categorical feature** (State - one-hot encoded)
- **1 target variable** (Profit)

## Pipeline Steps

### 1. Exploratory Data Analysis (EDA)
- Distribution analysis of profits and spending
- Correlation heatmap to identify feature relationships
- Box plots for categorical variable analysis

### 2. Data Preprocessing
- One-hot encoding for the 'State' categorical feature
- Train-test split (80/20 ratio)

### 3. Model Training
- Multiple Linear Regression using scikit-learn
- Fitted on 40 training samples

### 4. Model Evaluation
| Metric | Training | Test Set |
|--------|----------|----------|
| R² Score | 0.9531 | 0.8987 |
| MAE | $4,399.29 | $6,961.48 |
| MSE | $27,208,953.29 | $82,010,363.04 |
| RMSE | $5,216.22 | $9,055.96 |

### 5. Feature Importance Analysis
| Feature | Coefficient | Impact |
|---------|-------------|--------|
| R&D Spend | 0.8056 | **Highest positive** |
| Administration | -0.0688 | Negative (overhead) |
| Marketing Spend | 0.0299 | Moderate positive |
| State | < 1,000 | Minimal |

### 6. Visualizations
- Feature coefficient bar chart
- Actual vs Predicted scatter plot
- Residual analysis plot
- R² performance comparison

## Key Business Insights

1. **R&D Spend is the PRIMARY driver of profitability**
   - For every $1 increase in R&D spending, profit increases by $0.81
   - Recommendation: Prioritize R&D-intensive startups

2. **Administration costs show negative correlation**
   - Higher admin spending associates with lower profits
   - Recommendation: Favor lean administrative structures

3. **Marketing spend has moderate positive impact**
   - Important but secondary to R&D investment
   - Recommendation: Balanced marketing investment is valuable

4. **State/Location has minimal impact**
   - Geographic location is not a major profit determinant
   - Recommendation: Don't over-weight location in decisions

## Files Structure

```
E:\MLR Pipeline for Startup Profitability Project/
├── README.md                          # This file
├── run_pipeline.py                    # Python script runner
├── mlr_pipeline.py                    # Full pipeline script
└── notebooks/
    ├── 50_startups_dataset.csv        # Source data
    ├── mlr_startup_profitability.ipynb    # Jupyter notebook
    ├── mlr_startup_profitability_executed.ipynb  # Executed notebook
    ├── mlr_results.png                # Model visualizations
    ├── eda_visualizations.png         # EDA charts
    ├── correlation_heatmap.png        # Feature correlations
    └── model_summary.txt              # Performance summary
```

## Requirements

- Python 3.11+
- pandas
- numpy
- scikit-learn
- matplotlib
- seaborn

## Usage

### Run the Python Script
```bash
cd "E:\MLR Pipeline for Startup Profitability Project"
.venv/Scripts/python run_pipeline.py
```

### Run the Jupyter Notebook
```bash
# Open in Jupyter
.venv/Scripts/python -m jupyter notebook notebooks/mlr_startup_profitability.ipynb
```

## Model Interpretation

The MLR equation:
```
Profit = 54,028.04 + 0.8056×(R&D) - 0.0688×(Admin) + 0.0299×(Marketing) + State_effect
```

**R² = 0.8987** indicates the model explains **89.9%** of the variance in startup profits, demonstrating excellent predictive accuracy for investment decision support.

## Conclusion

This pipeline provides a robust, interpretable machine learning solution for venture capital investment analysis. The strong R² score and clear coefficient interpretations enable data-driven funding decisions.

---

*Built by Ali Haider (AI-Engineer)*
