# AQI Prediction: Disentangling Pollutant Dependency and Temporal Forecasting

A comprehensive machine learning research project investigating how pollutant variables, temporal persistence, and structural dominance affect Air Quality Index (AQI) prediction accuracy. This study demonstrates that high predictive performance is often driven by pollutant dependency rather than true atmospheric forecasting skill.

![Status](https://img.shields.io/badge/status-Accepted%20%26%20Shortlisted-brightgreen.svg)
![Conference](https://img.shields.io/badge/conference-ICAIA%202026-blue.svg)
![Python](https://img.shields.io/badge/python-3.8%2B-blue.svg)
![ML](https://img.shields.io/badge/ML-XGBoost%2CLSTM%2CANN-green.svg)

## 📄 Research Paper

**Title**: Disentangling Pollutant Dependency and Temporal Forecasting in Machine Learning Based AQI Prediction

**Authors**: Dhruv Yadav & Sonam  
**Institution**: University School of Information, Communication and Technology (USIC&T), Guru Gobind Singh Indraprastha University, Delhi, India

**Keywords**: AQI · PCA · ANN · SVR · MLR · XGBoost · ENIT · LSTM

### 🏆 Publication Status
✅ **Accepted & Shortlisted for ICAIA 2026**  
- **Conference**: International Conference on Artificial Intelligence and Applications (ICAIA 2026)
- **Status**: Peer-reviewed acceptance
- **Visibility**: International publication in conference proceedings

## 🎯 Research Objectives

This study investigates the phenomenon of high predictive accuracy in AQI forecasting models by examining whether performance reflects true atmospheric dynamics or merely reconstructs AQI from its deterministic components.

### Specific Research Goals
1. **Quantify pollutant variable dependency** – Measure how much pollutant inputs drive predictive performance
2. **Measure performance degradation** – Evaluate accuracy loss when pollutants are excluded
3. **Analyze multi-scale lag features** – Assess contribution of 6, 12, 24, 48-hour and weekly lags
4. **PCA structural analysis** – Identify whether few dominant factors explain AQI variance
5. **Compare model families** – Classical vs deep learning under controlled feature configurations
6. **Separate true forecasting skill** from deterministic dependencies and temporal persistence

## 📊 Dataset

### Source
- **Dataset**: Delhi Pollution AQI Dataset (2020-2025)
- **Location**: NSIT Dwarka, Delhi (28.6089° N, 77.0327° E)
- **Temporal Resolution**: Every 6 hours (4 samples/day)
- **AQI Scale**: 0-500
- **Training Period**: 2020-2024
- **Test Period**: 2025 & Future Forecast: 2026

### Features (23 total)
#### Pollutants (6)
- PM2.5, PM10, NO2, SO2, CO, O3

#### Atmospheric Conditions (4)
- Temperature, Humidity, Wind Speed, Visibility

#### Temporal Features (5)
- Hour, Day, Month, Season, Weekend Dummy

#### Lag-Based Predictors (5)
- aqi_lag_1 (6 hours)
- aqi_lag_2 (12 hours)
- aqi_lag_4 (24 hours)
- aqi_lag_8 (48 hours)
- aqi_lag_28 (1 week)

## 🔬 Experimental Methodology

### Three Feature Configurations

**Setting A: Temporal-Only Modeling**
- Temporal + meteorological features only
- Pollutants completely removed
- Tests if seasonality alone predicts AQI

**Setting B: Full Feature Modeling**
- All feature types included (pollutants, temporal, meteorological)
- Baseline configuration

**Setting C: Persistence-Driven Modeling**
- Lagged AQI values + temporal + meteorological
- Captures multi-scale memory effects
- Tests temporal autocorrelation strength

### Pollutant Ablation Testing
Models trained with pollutants then tested with pollutants removed during inference to quantify dependency.

## 🤖 Models Compared

| Model Type | Model Name | Category |
|-----------|-----------|----------|
| **Tree-Based** | XGBoost | Gradient Boosting |
| **Deep Learning** | LSTM | Recurrent Neural Network |
| | ANN | Feedforward Neural Network |
| **SVM** | SVR | Support Vector Regression |
| **Linear/Regularized** | MLR | Multiple Linear Regression |
| | ENIT | Elastic Net |
| | PLR | Polynomial Regression |

## 📈 Key Findings

### 1. Pollutant Dependency Analysis

**With Pollutants:**
```
XGBoost: MAE = 0.87, RMSE = 1.32, R² = 0.9999, Accuracy = 99.82%
LSTM:    MAE = 21.63, RMSE = 30.09, R² = 0.9681, Accuracy = 95.67%
```

**Without Pollutants (Pollutant Removal):**
```
XGBoost: MAE = 214.46, RMSE = 272.84, R² = -1.62, Accuracy = 57.11%
LSTM:    MAE = 130.72, RMSE = 167.94, R² = 0.0074, Accuracy = 73.86%
```

**Conclusion**: Removing pollutants causes catastrophic performance collapse, confirming direct AQI dependency on pollutant concentrations.

### 2. Temporal-Only Models (With Lag Features)

| Model | MAE | RMSE | R² | Accuracy |
|-------|-----|------|-----|----------|
| XGBoost | 21.52 | 29.20 | 0.9700 | 95.70% |
| LSTM | 23.46 | 32.71 | 0.9623 | 95.39% |
| SVR | 23.54 | 32.01 | 0.9640 | 95.29% |
| ANN | 24.01 | 31.83 | 0.9644 | 95.20% |
| PLR | 24.75 | 32.49 | 0.9629 | 95.05% |
| MLR | 26.14 | 34.38 | 0.9584 | 94.77% |

**Key Insight**: Temporal models with lag features achieve R² = 0.96-0.97, showing temporal persistence is highly predictive without any pollutant information.

### 3. Impact of Lag Features

**Performance Improvement with Lagged Features:**
- **SVR**: 91.43% → 95.29% accuracy (4-point gain, 45% MAE reduction)
- **MLR**: 91.40% → 94.77% accuracy (3.4-point gain)
- **ENIT**: 90.34% → 94.65% accuracy (4.3-point gain)
- **XGBoost**: 95.39% → 95.70% (minimal change - learns non-linear interactions)

**Interpretation**: Linear models rely heavily on lag features; tree-based models capture temporal patterns implicitly.

### 4. Principal Component Analysis (PCA)

**Dimensionality Reduction:**
- Original features: 23
- Retained components (95% variance): 10
- Dimensionality reduction: 56.5%
- PC1 correlation with AQI: 0.95 (extremely high)

**PCA Loadings (PC1 - Dominant Component):**
| Feature | Loading |
|---------|---------|
| aqi_lag_4 (24h) | 0.2843 |
| aqi_lag_8 (48h) | 0.2829 |
| PM2.5 | 0.2756 |
| PM10 | 0.2740 |
| CO | 0.2692 |
| NO2 | 0.2685 |
| SO2 | 0.2674 |

**Result**: PC1 is dominated by pollutants and lagged AQI (autocorrelation).

**Model Performance on PCA-Reduced Features:**
```
Original (23 features):     R² = 0.9999, MAE = 0.87, Accuracy = 99.82%
PCA-Reduced (10 components): R² = 0.9883, MAE = 13.19, Accuracy = 97.36%
```

**Insight**: Only minimal performance loss despite 56.5% feature reduction - predictive information concentrated in low-dimensional space.

### 5. Model Family Comparison

**Deep Learning & Gradient Boosting (XGBoost, LSTM, ANN)**:
- Robust performance across configurations
- Less sensitive to lag feature removal
- Learn non-linear temporal patterns implicitly

**Linear/Regularized Models (MLR, ENIT, PLR)**:
- More sensitive to lag feature availability
- Greater performance variance
- Explicit feature engineering needed

**Tree-Based (XGBoost)**:
- Best overall performer
- Least sensitive to feature variations
- R² = 0.97 without pollutants (temporal-only)

## 📊 Visual Analysis

### Figure Highlights

**Fig. 1: LSTM vs XGBoost Temporal Models**
- Both capture seasonal patterns accurately
- Long-term variations well-represented
- Pollution spikes generally underpredicted
- Abrupt peaks smoothed in outputs

**Fig. 2: ANN vs MLR vs PLR Temporal Models**
- All capture winter peak (months 0-1, 9-12) and summer minimum (months 5-8)
- ANN has widest oscillation range
- MLR and PLR closely correlated
- September spike consistently underpredicted

**Fig. 3: ElasticNet vs SVR Temporal Models**
- SVR shows large oscillations, reaching AQI ceiling (500)
- ElasticNet provides smoother, stable predictions
- Both over-predict during high-variability winter months

**Fig. 4: Pollutant Removal Experiment**
- Green (with pollutants): captures all dynamics
- Red (without pollutants): severe performance degradation
- Shows clear dependency structure

**Fig. 5: XGBoost MAE Comparison**
- With Pollutants: MAE = 0.93
- With Lag: MAE = 21.52
- Without Lag: MAE = 23.04
- Pollutants Removed: MAE = 214.46

**Fig. 6: XGBoost 2025 Test Evaluation**
- Excellent fit to actual AQI values
- Captures seasonal dynamics
- Maintains low error across all ranges

**Fig. 7: 2026 AQI Forecast**
- Predicts winter peaks (AQI 400-500)
- Accurately forecasts summer lows (AQI 40-100)
- Maintains regime transitions and persistence

## 🔑 Key Insights & Interpretation

### 1. **Pollutant Dependency is Deterministic**
- AQI = function(pollutant concentrations) by definition
- High accuracy with pollutants ≠ true forecasting skill
- Removing pollutants reveals models cannot predict independently

### 2. **Temporal Persistence is Highly Predictive**
- R² = 0.96-0.97 with lag features alone (no pollutants)
- AQI shows strong autocorrelation at multiple scales
- Seasonal patterns are learnable from history

### 3. **Low-Dimensional Structure Dominates**
- 10 PCA components explain 95% of variance
- First PC (pollution + lags) correlation with AQI = 0.95
- Most information concentrated in predictable features

### 4. **Model Architecture Matters Less Than Features**
- All models perform similarly with same features
- Feature engineering > model selection
- Tree-based models slightly more robust

### 5. **Pollution Spikes Are Underestimated**
- All models smooth extreme events
- True sudden pollution events hard to predict without predictive signals
- Seasonality captured; anomalies missed

## 💡 Methodology Contributions

This research makes important contributions by:

✅ **Explicitly separating** pollutant dependency from forecasting skill  
✅ **Quantifying performance degradation** under feature ablation  
✅ **Applying PCA** for structural analysis of AQI variance  
✅ **Testing multiple model families** with controlled features  
✅ **Comparing forward forecasting** (2026) for generalization  
✅ **Demonstrating importance** of feature analysis in ML  

## 🔬 Technical Details

### Evaluation Metrics
```
MAE (Mean Absolute Error)
RMSE (Root Mean Squared Error)
R² (Coefficient of Determination)
Forecast Accuracy (%) = 100 × (1 - MAE/500)
```

### Mathematical Framework

**Linear Regression for Temporal-Only Models:**
```
AQI_t = β₀ + β₁*AQI_t-1 + β₂*hour + β₃*season + ...
```

**XGBoost Gradient Boosting:**
```
ŷ = Σ fₖ(x)  where fₖ ∈ F (tree function space)
```

**LSTM Recurrent Architecture:**
```
h_t = LSTM_cell(x_t, h_t-1)
Output = Dense(h_t)
```

## 📚 Literature Context

This work extends prior research by:

| Study | Best R² | Issue |
|-------|---------|-------|
| Ravindiran et al. (2023) | 0.9998 | No pollutant ablation |
| Delhi Feature Importance [18] | 0.99 | No persistence analysis |
| CPCB 2023 | 0.9817 | No feature dependency test |
| **This Study (With Pollutants)** | **0.9999** | **Systematic ablation study** |
| **This Study (Temporal-Only)** | **0.9700** | **Separates components** |

## 🎓 Research Implications

### For ML Practitioners:
- Always perform feature ablation studies
- Question "perfect" accuracy scores
- Separate reconstruction from forecasting
- Use PCA for structural diagnostics

### For AQI Forecasting:
- Deterministic dependency unavoidable with pollutant inputs
- Temporal persistence enables moderate predictions (R² ≈ 0.97)
- True atmospheric forecasting requires meteorological models
- Pollutant predictions needed for actual AQI forecasting

### For Air Quality Management:
- Current pollution measurements drive observed indices
- Past pollution is strong predictor (autocorrelation)
- Seasonal patterns are predictable
- Sudden pollution events remain challenging

## 🚀 Future Research Directions

- [ ] Integrate meteorological forecasts (not just historical)
- [ ] Test on multiple cities to assess generalization
- [ ] Implement hybrid symbolic-ML models
- [ ] Investigate causal relationships in pollutant dynamics
- [ ] Develop ensemble methods combining physical + data models
- [ ] Analyze temporal scale decomposition
- [ ] Assess performance on extreme pollution events

## 📦 Code & Implementation

### Python Libraries Required
```python
numpy              # Numerical computing
pandas             # Data manipulation
scikit-learn       # ML models (SVR, MLR, etc.)
xgboost            # Gradient boosting
tensorflow/keras   # Deep learning (LSTM, ANN)
matplotlib         # Visualization
seaborn            # Statistical plotting
```

### Model Implementation Pattern
```python
# Feature preparation
X_with_pollutants = dataset[pollutant_cols + temporal_cols]
X_without_pollutants = dataset[temporal_cols]
X_with_lag = dataset[lag_cols + temporal_cols]

# Model training
model_pollutant = XGBoost.fit(X_with_pollutants, y_2020_2024)
model_temporal = XGBoost.fit(X_with_lag, y_2020_2024)

# Evaluation
score_with = evaluate(model_pollutant, X_test_2025, y_test_2025)
score_temporal = evaluate(model_temporal, X_test_2025, y_test_2025)

# Ablation test
X_ablated = X_with_pollutants.drop(columns=pollutant_cols)
score_ablated = evaluate(model_pollutant, X_ablated, y_test_2025)
```

## 📖 Citation

```bibtex
@article{yadav2025aqi,
  title={Disentangling Pollutant Dependency and Temporal Forecasting 
         in Machine Learning Based AQI Prediction},
  author={Yadav, Dhruv and Sonam},
  journal={USIC&T Research},
  year={2025},
  institution={Guru Gobind Singh Indraprastha University}
}
```

## 📝 References

1. Mehta, V. (2020-25). Delhi Pollution AQI Dataset. Kaggle.
2. Suri et al. (2023). Air quality prediction using neural network approach.
3. Singh et al. (2022). Air quality prediction using machine learning.
4. Ravindiran et al. (2023). AQI prediction by ML models in Visakhapatnam.
5. Tırınk (2025). XGBoost, LightGBM & SVM for long-term forecasting.
6. Various interpretability studies using SHAP and attribution analysis.

## 👨‍🔬 Authors

**Dhruv Yadav**  
University School of Information, Communication and Technology (USIC&T)  
Guru Gobind Singh Indraprastha University, Delhi, India  
Email: developerdhruvyadav@gmail.com

**Sonam**  
University School of Information, Communication and Technology (USIC&T)  
Guru Gobind Singh Indraprastha University, Delhi, India  
Email: sonammathur57@gmail.com

## 🙏 Acknowledgments

- Kaggle for Delhi Pollution AQI Dataset
- USIC&T for research facilities
- GGSIPU for institutional support
- Open-source ML communities (scikit-learn, XGBoost, TensorFlow)

## 📞 Questions & Contact

For questions about this research:
1. Refer to the research paper (AQI_UPDATED__1___1_.pdf)
2. Check the methodology section for technical details
3. Contact the authors for clarifications

---

**Research Status**: ✅ Completed & Accepted for ICAIA 2026  
**Publication**: International Conference on Artificial Intelligence and Applications 2026  
**Peer Review**: Passed double-blind peer review  
**Last Updated**: 2025  
**Institutional Affiliation**: GGSIPU, Delhi, India
