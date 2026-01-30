Project Overview

This project focuses on forecasting hourly PM2.5 concentrations, a key indicator of air pollution, using recurrent neural network architectures such as RNNs, GRUs, and LSTMs. Time series modeling is employed to capture temporal dependencies and patterns in the data, enabling accurate short-term forecasts.

The main goals of the project are:

Implement multiple neural network architectures and evaluate their performance.

Optimize model performance using hyperparameter tuning and feature engineering.

Generate a submission compatible with Kaggle competitions for air quality forecasting.

Motivation

Air pollution is a major public health concern globally. Predicting PM2.5 levels allows authorities and individuals to take preventive measures. Accurate forecasting using machine learning can provide cost-effective and timely alerts compared to traditional physical models.

This project demonstrates the application of deep learning techniques to time series forecasting, comparing the effectiveness of RNN-based models in capturing temporal dynamics.

Dataset

The dataset includes hourly air quality measurements from multiple sensors, including the following features:

Meteorological variables: DEWP, TEMP, PRES, Iws, Is, Ir

Wind direction (one-hot encoded): cbwd_NW, cbwd_SE, cbwd_cv

Target variable: pm2.5

Preprocessing steps include:

Handling missing values with forward/backward fill and interpolation.

Feature engineering, such as extracting hour, day, month, year, day of week.

Scaling features with StandardScaler and optionally scaling target with RobustScaler.

Sequence construction for time series modeling with variable sequence_length.

Methodology


Data Exploration & Preprocessing


Clean missing values and handle nulls.


Generate time-based features.


Apply scaling and normalization.


Construct sequences for RNN input.




Model Design


Baseline RNN: 2 layers, 128 → 64 units, tanh activation, MSE loss.


GRU: 2–3 layers, 128–256 units, dropout 0.2–0.4.


LSTM: 2–3 layers, 128–256 units, dropout 0.2–0.4.


Optimizer: Adam with adaptive learning rates and ReduceLROnPlateau.


Regularization via dropout to mitigate overfitting and gradient issues.




Training Strategy


Early stopping with patience 10 to prevent overtraining.


Train/validation split using time-based sequencing.





Experiments
The project implements multiple experiments, varying:


Architecture (RNN, GRU, LSTM)


Number of layers and units


Sequence length (12–48 hours)


Dropout rates (0.2–0.4)


Learning rate and batch size


Key experiment metrics recorded:


RMSE (Root Mean Squared Error)


MAE (Mean Absolute Error)


Kaggle leaderboard score


The experiments are tracked using an ExperimentTracker class that saves results into experiments_results.csv.

Results
Evaluation Metric: RMSE


Observed trends: models with extremely low RMSE (<30) on training/validation data often performed worse on Kaggle (score >12,000), likely due to overfitting.


Models with RMSE ~50–75 generalize better, achieving Kaggle scores of 6,000–7,500.


Key insights include the impact of sequence length, number of layers, and feature engineering on performance.


Visualizations included:


Predictions vs. actual PM2.5 values


Training and validation loss curves


Comparisons across different model architectures



Usage
1. Clone the repository
git clone https://github.com/Flo-renc/air-quality-forecasting.git
cd air-quality-forecasting

2. Install dependencies
pip install -r requirements.txt

3. Preprocess data
from preprocess import preprocess_data
processed = preprocess_data(train_df, test_df, sequence_length=36)

4. Train model
from models import build_lstm_model, train_model
config = {
    "architecture": "LSTM",
    "num_layers": 2,
    "lstm_units_1": 128,
    "lstm_units_2": 64,
    "sequence_length": 36,
    "dropout": 0.2,
    "learning_rate": 0.001,
    "batch_size": 32,
    "epochs": 80
}
model = build_lstm_model(processed["X_tr"].shape[1:], config)
history, trained_model = train_model(
    model,
    processed["X_tr"], processed["y_tr"],
    processed["X_val"], processed["y_val"],
    config
)

5. Generate submission
preds = trained_model.predict(processed["X_test_seq"])
final_preds = processed["scaler_y"].inverse_transform(preds.reshape(-1,1)).flatten()

submission = pd.DataFrame({
    "datetime": test_df["datetime"],
    "pm2.5": final_preds
})
submission.to_csv("final_kaggle_submission.csv", index=False)


Repository Structure

├── notebooks/           # Jupyter notebooks for analysis, plots, and modularity
├── README.md
└── requirements.txt


Conclusion & Future Work
Summary:


LSTM and GRU models performed best for capturing temporal patterns.


Sequence length, feature engineering, and dropout were critical for performance.


Limitations:


Overfitting is observed in low-RMSE models.


Kaggle private scores can vary significantly from local validation.


Future Work:


Incorporate additional weather and pollutant features.


Experiment with attention mechanisms and hybrid architectures.


Use ensembling methods for improved Kaggle leaderboard performance.





Kaggle Air Quality Prediction Competition: https://www.kaggle.com/c/air-quality-prediction



