# 📈 Predictive Analytics Using Historical Data

## Project Overview
A complete end-to-end predictive analytics pipeline that:
- Generates a realistic 6-year retail sales dataset with trend, seasonality, COVID dip
- Cleans and preprocesses data (missing values, feature engineering, lag features)
- Trains 4 models: Linear Regression, Ridge, Random Forest, SARIMA
- Evaluates with MAE, RMSE, R², MAPE
- Forecasts 12 months ahead with confidence intervals
- Visualizes everything in a Streamlit dashboard

---

## Folder Structure
```
predictive_analytics/
├── run_all.py                          ← ONE-CLICK launcher
├── requirements.txt
├── README.md                           ← This file (includes viva Q&A)
├── data/
│   └── sales_data.csv                  ← Auto-generated (72 months)
├── src/
│   ├── generate_data.py                ← Synthetic dataset generator
│   └── predictive_model.py            ← Full ML + stats pipeline
├── dashboard/
│   └── app.py                          ← Streamlit interactive dashboard
├── notebook/
│   └── Predictive_Analytics.ipynb     ← Step-by-step Jupyter notebook
└── output/
    ├── decomposition.png               ← Trend/Seasonal/Residual decomp
    ├── actual_vs_predicted.png         ← All models vs actuals
    ├── model_comparison.png            ← MAE/RMSE/R²/MAPE bar charts
    ├── feature_importance.png          ← Random Forest importance
    ├── forecast_12months.png           ← SARIMA forecast with CI
    ├── residual_analysis.png           ← Residual plots
    ├── forecast_12months.csv           ← Forecast values + confidence bands
    └── model_metrics.csv               ← All model metrics
```

---

## Quick Start
```bash
# 1. Navigate into the folder
cd predictive_analytics

# 2. Run everything in one command
python run_all.py
```
This installs dependencies, generates data, trains models, saves charts, and launches the Streamlit dashboard at **http://localhost:8501**.

---

## 🎓 Viva Questions & Answers

### Q1: What is Predictive Analytics?
**A:** Predictive analytics is the use of statistical algorithms and machine learning techniques to identify the likelihood of future outcomes based on historical data. It answers the question: *"What is likely to happen next?"* using models trained on past patterns.

---

### Q2: What dataset is used and why?
**A:** We use a **synthetic retail sales dataset** with 72 monthly records (2019–2024). It includes:
- **Sales** — target variable with realistic trend + seasonality + COVID dip
- **Temperature** — external feature affecting buying behavior
- **Ad_Spend** — marketing investment (correlated with sales)
- **Promo** — binary flag for promotional months
- **Customer_Count** — derived from sales volume

Synthetic data is used for reproducibility and learning, but the same pipeline works on real datasets like retail POS data or stock prices.

---

### Q3: What preprocessing was done?
**A:**
| Step | Technique | Why |
|------|-----------|-----|
| Missing values | Linear interpolation + median fill | Preserves time-series continuity |
| Cyclical encoding | `sin/cos(month)` | Month 12 and 1 are adjacent — linear encoding fails |
| Lag features | Lag-1, Lag-12 | Yesterday/same-month-last-year are strong predictors |
| Rolling means | 3-month, 6-month | Smooth short-term noise |
| Scaling | StandardScaler | Required for regression models (not RF/SARIMA) |

---

### Q4: Why use 4 different models?
**A:**
| Model | Type | Best for |
|-------|------|----------|
| **Linear Regression** | Parametric baseline | Fast, interpretable, shows trend clearly |
| **Ridge Regression** | Regularised linear | Prevents overfitting when features are correlated |
| **Random Forest** | Ensemble/non-linear | Captures complex interactions, immune to outliers |
| **SARIMA** | Statistical time-series | Natively handles seasonality and autocorrelation |

Using multiple models lets us compare and pick the best for this specific data.

---

### Q5: What is SARIMA and how does it work?
**A:** SARIMA = **Seasonal AutoRegressive Integrated Moving Average**.
- **AR(p)**: uses past values (autoregression)
- **I(d)**: differencing to make series stationary
- **MA(q)**: uses past forecast errors
- **S(P,D,Q,m)**: seasonal version of above with period m=12 (monthly)

Parameters `(1,1,1)(1,1,1,12)` mean:
- 1 autoregressive term, 1 differencing, 1 MA term
- Same seasonal pattern with period 12 months

SARIMA is the go-to model when data has clear yearly seasonality.

---

### Q6: What evaluation metrics are used and what do they mean?
**A:**
| Metric | Formula | Interpretation |
|--------|---------|----------------|
| **MAE** | Mean(|actual - pred|) | Average absolute error in $ — easy to explain |
| **RMSE** | √Mean((actual - pred)²) | Penalises large errors more — prefer lower |
| **R²** | 1 - SS_res/SS_tot | % variance explained (1.0 = perfect, 0 = baseline) |
| **MAPE** | Mean(|error/actual|)×100 | % error — scale-independent, good for comparisons |

---

### Q7: What is time-series decomposition?
**A:** Decomposition splits a time series into three components:
- **Trend** — long-term direction (upward/downward)
- **Seasonality** — repeating patterns (monthly peaks in December)
- **Residual** — noise/random variation

We use `statsmodels.seasonal_decompose` with `model='additive'` because:
`Observed = Trend + Seasonality + Residual`

---

### Q8: What are lag features and why are they important?
**A:** Lag features use past values as inputs. For example:
- `Lag1` = sales from 1 month ago
- `Lag12` = sales from same month last year

They let ML models (like Random Forest) "see" the temporal dependency without needing a time-series model. This is the bridge between tabular ML and time-series forecasting.

---

### Q9: How does the dashboard connect to the model?
**A:**
```
src/predictive_model.py  →  output/*.csv, output/*.pkl  →  dashboard/app.py
      (Backend)                   (Data bridge)                (Frontend)
```
- **Backend** (predictive_model.py): trains models, generates forecasts, saves results
- **Frontend** (Streamlit dashboard): loads results, provides interactive filters, reruns models with user-selected parameters
- Streamlit's `@st.cache_data` ensures models aren't retrained on every filter change

---

### Q10: What is the difference between Regression and Time-Series models?
**A:**
| Aspect | Regression (RF, Ridge) | Time-Series (SARIMA) |
|--------|----------------------|---------------------|
| Input features | Multiple (age, income, lag) | Only the target series |
| Handles seasonality | Via month_sin/cos features | Natively via S parameters |
| Interpretability | Feature importance | ACF/PACF plots |
| Requires stationarity | No | Yes (achieved by differencing) |
| Extrapolation | Can use future feature values | Extrapolates the process |

---

### Q11: How would you improve this project?
**A:**
1. Use real datasets (M5 competition, airline passengers, stock prices)
2. Add LSTM/GRU deep learning for complex non-linear patterns
3. Use Prophet (Facebook) for robust trend + holiday effects
4. Hyperparameter tuning with cross-validation (`TimeSeriesSplit`)
5. Add anomaly detection for COVID-like shocks
6. Deploy as a REST API (FastAPI) + React frontend

---

### Q12: What is a confidence interval in forecasting?
**A:** A **95% confidence interval** means: *"We are 95% confident the true future value will fall within this band."* In SARIMA, it widens over time because uncertainty compounds — the further we forecast, the less certain we are. Displayed as the shaded region around the forecast line.

---

*Built for Predictive Analytics · Python · scikit-learn · statsmodels · Streamlit*
