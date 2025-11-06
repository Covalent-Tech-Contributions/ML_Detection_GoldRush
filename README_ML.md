# 🛡️ Blockchain Security Anomaly Detection - ML System

## Overview

This ML system trains machine learning models to detect security anomalies in blockchain transaction data. It uses features extracted from real-time market data to identify suspicious patterns like volume evaporation, network congestion, and sandwich attacks.

## 📊 Training Results

### Model Performance
- **Best Model**: Random Forest Classifier
- **Test Accuracy**: 88.2%
- **F1 Score**: 0.50
- **ROC AUC**: 0.77
- **Inference Accuracy**: 97.0% on collected data

### Feature Importance (Top 5)
1. **volumeUsd** (25.4%) - Most important predictor
2. **volume** (23.1%) - Trading volume
3. **priceRange** (11.1%) - Price volatility
4. **volumeChange1** (9.7%) - Volume changes
5. **low** (7.6%) - Low price

## 🚀 Quick Start

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

Required packages:
- numpy >= 1.21.0
- pandas >= 1.3.0
- scikit-learn >= 1.0.0
- matplotlib >= 3.4.0
- seaborn >= 0.11.0
- joblib >= 1.1.0

### 2. Collect Training Data

Run the security analytics script to collect data:

```bash
node security_analytics.js
```

This will save data to `security_data/security_data_final_*.jsonl`

### 3. Train the Model

```bash
python train_security_model.py
```

This will:
- Load the most recent data file
- Train multiple ML models (Random Forest, Gradient Boosting, Logistic Regression)
- Select the best model
- Generate visualizations
- Save the trained model

### 4. Make Predictions

```bash
# Predict on the most recent data file
python predict_anomalies.py

# Predict on a specific file
python predict_anomalies.py path/to/data.jsonl
```

## 📁 Generated Files

### Models Directory (`models/`)
- `security_model.pkl` - Trained ML model
- `scaler.pkl` - Feature scaler (StandardScaler)
- `feature_names.json` - List of feature names and metadata
- `model_metadata.json` - Model training metadata

### Visualizations
- `confusion_matrix.png` - Model performance visualization
- `feature_importance.png` - Feature importance chart
- `roc_curve.png` - ROC curve showing model discrimination
- `precision_recall_curve.png` - Precision vs Recall tradeoff

### Predictions
- `predictions_*.json` - Prediction results with probabilities

## 🎯 Features Used

The model uses 13 features extracted from market data:

### Price Features
- `open` - Opening price
- `high` - Highest price
- `low` - Lowest price
- `close` - Closing price
- `priceRange` - High - Low
- `bodySize` - |Close - Open|
- `priceChange1` - Price change from previous period

### Volume Features
- `volume` - Trading volume
- `volumeUsd` - Volume in USD
- `volumeChange1` - Volume change from previous period

### Statistical Features
- `volatility` - Price volatility
- `zScore` - Statistical z-score
- `distanceFromMean` - Distance from mean price

## 🔍 Detected Anomaly Types

The system can detect:

1. **Volume Evaporation** - Sudden drops in trading volume
2. **Network Congestion** - Unusual network activity patterns
3. **Extreme Volatility** - Abnormal price swings
4. **Sandwich Attacks** - Price manipulation patterns

## 📈 Model Comparison

| Model | Accuracy | F1 Score | ROC AUC | CV F1 Mean |
|-------|----------|----------|---------|------------|
| Random Forest | 0.882 | 0.500 | 0.767 | 0.444 |
| Gradient Boosting | 0.882 | 0.500 | 0.717 | 0.889 |
| Logistic Regression | 0.765 | 0.333 | 0.567 | 0.378 |

## 💡 Usage Examples

### Example 1: Train on New Data

```bash
# Collect data for 1 hour
node security_analytics.js

# Train model on collected data
python train_security_model.py
```

### Example 2: Predict Anomalies

```python
from predict_anomalies import AnomalyPredictor

# Load trained model
predictor = AnomalyPredictor()

# Predict on a single feature set
features = {
    'open': 1.0,
    'high': 1.002,
    'low': 0.998,
    'close': 0.999,
    'volume': 50.5,
    'volumeUsd': 8000.0,
    'priceRange': 0.004,
    'bodySize': 0.001,
    'volatility': 0.003,
    'zScore': 0.5,
    'distanceFromMean': 0.0002,
    'priceChange1': -0.001,
    'volumeChange1': 0.5
}

result = predictor.predict_from_features(features)
print(f"Anomaly: {result['is_anomaly']}")
print(f"Probability: {result['anomaly_probability']:.1%}")
```

### Example 3: Batch Predictions

```python
predictor = AnomalyPredictor()
predictions = predictor.predict_from_jsonl('security_data/data.jsonl')
predictor.print_predictions(predictions)
predictor.save_predictions(predictions, 'results.json')
```

## 🔬 Model Training Details

### Data Preprocessing
1. Load features from JSONL file
2. Handle missing/infinite values (replace with 0)
3. Split data (75% train, 25% test)
4. Scale features using StandardScaler
5. Balance classes using class weights

### Model Training
- **Random Forest**: 100 trees, max depth 10, balanced classes
- **Gradient Boosting**: 100 estimators, learning rate 0.1
- **Logistic Regression**: L2 regularization, balanced classes

### Evaluation Metrics
- Accuracy: Overall correctness
- F1 Score: Harmonic mean of precision and recall
- ROC AUC: Area under ROC curve
- Cross-validation: 3-fold CV for robustness

## 📊 Visualization Guide

### Confusion Matrix
Shows true positives, false positives, true negatives, and false negatives
- High true positives: Model correctly identifies anomalies
- Low false positives: Model doesn't over-predict anomalies

### Feature Importance
Displays which features most influence predictions
- Higher bars = more important features
- Focus on collecting high-quality data for top features

### ROC Curve
Shows tradeoff between true positive rate and false positive rate
- Higher AUC = better model discrimination
- Closer to top-left corner = better performance

## 🚨 Alert Thresholds

Recommended probability thresholds for alerts:

- **Critical** (> 90%): Immediate action required
- **High** (70-90%): Investigate within 5 minutes
- **Medium** (50-70%): Monitor closely
- **Low** (< 50%): Normal operation

## 🔄 Retraining Recommendations

Retrain the model when:
1. New anomaly patterns emerge
2. > 1000 new data points collected
3. Model accuracy drops below 80%
4. Market conditions significantly change
5. Every 30 days for best performance

## 📝 Data Format

### Input Format (JSONL)
```json
{
  "timestamp": "2025-11-06T10:46:00Z",
  "features": {
    "open": 0.9996943543964709,
    "high": 1.000287665167493,
    "low": 0.9994459252365004,
    "close": 0.9994459252365004,
    "volume": 411.230461148,
    "volumeUsd": 65479.24742162764,
    "priceRange": 0.0008417399309925688,
    "bodySize": 0.00024842915997047577,
    "volatility": 0.0008419972837605337,
    "zScore": 0,
    "distanceFromMean": 0,
    "priceChange1": 0,
    "volumeChange1": 0
  },
  "labels": {
    "hasAnomaly": false,
    "anomalyCount": 0,
    "maxSeverity": "NONE",
    "anomalyTypes": [],
    "isCritical": false
  }
}
```

### Output Format (JSON)
```json
{
  "is_anomaly": true,
  "anomaly_probability": 0.963,
  "normal_probability": 0.037,
  "confidence": 0.963,
  "prediction_label": "ANOMALY",
  "timestamp": "2025-11-06T10:59:00Z",
  "data_index": 14
}
```

## 🛠️ Troubleshooting

### Issue: Model files not found
**Solution**: Run `python train_security_model.py` first

### Issue: Low accuracy
**Solutions**:
- Collect more training data
- Check for data quality issues
- Retrain with different parameters

### Issue: Too many false positives
**Solutions**:
- Increase probability threshold
- Collect more balanced training data
- Adjust model parameters

### Issue: Missing features error
**Solution**: Ensure all 13 features are present in input data

## 📚 Additional Resources

- [scikit-learn Documentation](https://scikit-learn.org/)
- [Random Forest Guide](https://scikit-learn.org/stable/modules/ensemble.html#forest)
- [Model Selection Best Practices](https://scikit-learn.org/stable/model_selection.html)

## 🤝 Contributing

To improve the model:
1. Collect diverse training data
2. Engineer new features
3. Experiment with different models
4. Tune hyperparameters
5. Validate on unseen data

## 📄 License

This ML system is part of the Blockchain Security Analytics project.

---

**Last Updated**: November 6, 2025
**Model Version**: 1.0
**Best Model**: Random Forest (88.2% accuracy)

