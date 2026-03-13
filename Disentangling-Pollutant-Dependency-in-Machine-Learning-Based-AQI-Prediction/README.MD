Disentangling Pollutant Dependency in Machine Learning-Based AQI Prediction
Machine learning models frequently report extremely high performance when predicting the Air Quality Index (AQI). However, AQI is not an independently measured atmospheric variable—it is a deterministic transformation of pollutant concentrations. Because many machine learning models use these same pollutants as inputs, they may simply learn the AQI computation relationship instead of performing genuine forecasting.
This research investigates whether machine learning models truly forecast AQI dynamics or primarily approximate the AQI calculation mechanism. The study systematically analyzes pollutant dependency, temporal persistence, and structural feature dominance in machine learning–based AQI prediction.
This repository contains the implementation, experiments, and analysis used in an academic research study currently under submission.

Research Objectives
The main objectives of this research are:
•	Examine whether machine learning models perform true temporal forecasting of AQI.
•	Quantify the dependency of models on pollutant concentration features.
•	Evaluate the predictive strength of temporal persistence using lag features.
•	Compare classical machine learning models and deep learning models for AQI prediction.
•	Analyze feature space structure using Principal Component Analysis (PCA).

Dataset
The dataset was collected from the NSIT Dwarka Air Quality Monitoring Station in Delhi and covers the period 2020–2025 with observations recorded at 6-hour intervals.
AQI values follow the standard 0–500 air quality scale.
The dataset includes multiple categories of features:
Pollutant variables
•	PM2.5
•	PM10
•	NO₂
•	SO₂
•	CO
•	O₃
Meteorological variables
•	Temperature
•	Humidity
•	Wind speed
•	Visibility
Temporal variables
•	Year
•	Month
•	Day
•	Hour
•	Weekend indicator
•	Seasonal indicators
Autoregressive lag features
To capture temporal persistence in AQI dynamics:
•	AQI lag 1 (6 hours prior)
•	AQI lag 2 (12 hours prior)
•	AQI lag 4 (24 hours prior)
•	AQI lag 8 (48 hours prior)
•	AQI lag 28 (168 hours prior)
The target variable in the dataset is AQI.

Machine Learning Models
Several machine learning and deep learning models were implemented and compared:
•	XGBoost
•	Long Short-Term Memory (LSTM)
•	Artificial Neural Network (ANN)
•	Support Vector Regression (SVR)
•	Multiple Linear Regression (MLR)
•	Elastic Net
•	Polynomial Regression
The models were trained using historical data from 2020–2024 and evaluated on the 2025 test dataset.

Experimental Design
To isolate structural effects in AQI prediction, three controlled experimental configurations were developed.
Temporal-Only Modeling
Uses only temporal and meteorological variables without pollutant inputs.
Purpose:
To evaluate whether seasonal and temporal patterns alone can predict AQI behavior.

Pollutant-Based Modeling
Uses pollutant concentrations along with meteorological and temporal variables.
Purpose:
To determine whether models simply approximate the deterministic AQI computation mechanism.

Autoregressive Modeling
Uses AQI lag features with temporal and meteorological variables.
Purpose:
To capture multi-scale temporal persistence effects in AQI dynamics.

Pollutant Dependency Analysis
A controlled feature-removal experiment was performed to evaluate model dependency on pollutant variables.
Procedure:
1.	Train models using pollutant concentration features.
2.	Remove pollutant variables during inference.
3.	Evaluate prediction performance after removal.
The results show that models trained with pollutant features achieve extremely high accuracy. However, when pollutant inputs are removed during testing, predictive performance collapses significantly.
This indicates that many models primarily learn the deterministic mapping between pollutant concentrations and AQI rather than performing genuine temporal forecasting.

Model Evaluation
Model performance was evaluated using standard regression metrics:
•	Mean Absolute Error (MAE)
•	Root Mean Squared Error (RMSE)
•	Coefficient of Determination (R²)
Since AQI values range from 0 to 500, prediction error was also interpreted relative to the AQI scale to estimate overall forecast accuracy.

Key Findings
Near-perfect prediction with pollutant inputs
When pollutant features are included, models such as XGBoost achieve extremely high predictive accuracy with minimal error.

Severe performance degradation without pollutants
Removing pollutant inputs during inference causes prediction error to increase dramatically and can result in negative R² values, demonstrating strong feature dependency.

Temporal persistence provides significant predictive power
Models using lag features alone still achieve strong performance (R² ≈ 0.96–0.97), indicating that AQI exhibits strong temporal autocorrelation.

Structural dominance of pollution persistence
Principal Component Analysis shows that most predictive information lies in a low-dimensional feature space dominated by pollutant intensity and temporal persistence.

Technologies Used
•	Python
•	Pandas
•	NumPy
•	Scikit-learn
•	TensorFlow / Keras
•	XGBoost
•	Matplotlib

Conclusion
This research demonstrates that extremely high accuracy reported in many AQI prediction models often results from deterministic pollutant mapping and temporal persistence, rather than independent atmospheric forecasting capability.
The findings highlight the importance of controlled feature-ablation experiments, structural analysis, and careful evaluation methodologies when applying machine learning techniques to environmental forecasting problems.

Author
Dhruv Yadav
Master of Computer Applications (Software Engineering)
University School of Information, Communication & Technology
Research interests include:
•	Machine Learning
•	Time Series Forecasting
•	Environmental Data Science
•	Air Quality Analytics

