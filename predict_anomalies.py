#!/usr/bin/env python3
"""
Anomaly Prediction Script
Uses the trained ML model to predict anomalies on new data
"""

import json
import pandas as pd
import numpy as np
import joblib
from pathlib import Path
import sys

class AnomalyPredictor:
    """Predict security anomalies using trained ML model"""
    
    def __init__(self, model_dir='models'):
        self.model_dir = Path(model_dir)
        self.model = None
        self.scaler = None
        self.feature_names = None
        self.metadata = None
        self.load_model()
    
    def load_model(self):
        """Load the trained model and associated files"""
        print("📦 Loading trained model...")
        
        # Load model
        model_path = self.model_dir / 'security_model.pkl'
        if not model_path.exists():
            raise FileNotFoundError(f"Model not found at {model_path}")
        self.model = joblib.load(model_path)
        
        # Load scaler
        scaler_path = self.model_dir / 'scaler.pkl'
        if scaler_path.exists():
            self.scaler = joblib.load(scaler_path)
        
        # Load feature names
        feature_path = self.model_dir / 'feature_names.json'
        if feature_path.exists():
            with open(feature_path, 'r') as f:
                feature_config = json.load(f)
                self.feature_names = feature_config['features']
        
        # Load metadata
        metadata_path = self.model_dir / 'model_metadata.json'
        if metadata_path.exists():
            with open(metadata_path, 'r') as f:
                self.metadata = json.load(f)
        
        print(f"✓ Model loaded: {self.metadata.get('model_name', 'Unknown')}")
        print(f"✓ Training date: {self.metadata.get('training_date', 'Unknown')}")
        print(f"✓ Test accuracy: {self.metadata.get('test_accuracy', 0):.3f}")
        print(f"✓ Test F1 score: {self.metadata.get('test_f1', 0):.3f}")
    
    def predict_from_features(self, features_dict):
        """
        Predict anomaly from a features dictionary
        
        Args:
            features_dict: Dictionary containing feature values
            
        Returns:
            dict: Prediction result with probability and label
        """
        # Create DataFrame with correct feature order
        df = pd.DataFrame([features_dict])[self.feature_names]
        
        # Handle missing/infinite values
        df = df.replace([np.inf, -np.inf], np.nan)
        df = df.fillna(0)
        
        # Make prediction
        prediction = self.model.predict(df)[0]
        probability = self.model.predict_proba(df)[0]
        
        return {
            'is_anomaly': bool(prediction),
            'anomaly_probability': float(probability[1]),
            'normal_probability': float(probability[0]),
            'confidence': float(max(probability)),
            'prediction_label': 'ANOMALY' if prediction else 'NORMAL'
        }
    
    def predict_from_jsonl(self, jsonl_path):
        """
        Predict anomalies for all records in a JSONL file
        
        Args:
            jsonl_path: Path to JSONL file
            
        Returns:
            list: List of predictions for each record
        """
        print(f"\n🔍 Analyzing data from {jsonl_path}...")
        
        predictions = []
        with open(jsonl_path, 'r') as f:
            for idx, line in enumerate(f, 1):
                if not line.strip():
                    continue
                
                data = json.loads(line)
                features = data['features']
                
                # Make prediction
                result = self.predict_from_features(features)
                
                # Add metadata
                result['timestamp'] = data.get('timestamp')
                result['data_index'] = idx
                
                # Add actual label if available
                if 'labels' in data:
                    result['actual_anomaly'] = data['labels'].get('hasAnomaly')
                    result['actual_types'] = data['labels'].get('anomalyTypes', [])
                
                predictions.append(result)
        
        return predictions
    
    def print_predictions(self, predictions):
        """Print prediction results in a formatted way"""
        anomalies = [p for p in predictions if p['is_anomaly']]
        normal = [p for p in predictions if not p['is_anomaly']]
        
        print(f"\n📊 Prediction Results:")
        print(f"   Total records: {len(predictions)}")
        print(f"   Predicted anomalies: {len(anomalies)}")
        print(f"   Predicted normal: {len(normal)}")
        
        if anomalies:
            print(f"\n⚠️  Detected Anomalies:")
            for pred in anomalies:
                print(f"\n   📍 Record #{pred['data_index']} - {pred.get('timestamp', 'N/A')}")
                print(f"      Anomaly Probability: {pred['anomaly_probability']:.1%}")
                print(f"      Confidence: {pred['confidence']:.1%}")
                if 'actual_anomaly' in pred:
                    correct = pred['actual_anomaly'] == pred['is_anomaly']
                    status = "✓ CORRECT" if correct else "✗ INCORRECT"
                    print(f"      Actual Label: {pred['actual_anomaly']} {status}")
                    if pred.get('actual_types'):
                        print(f"      Actual Types: {', '.join(pred['actual_types'])}")
        
        # Calculate accuracy if actual labels available
        if 'actual_anomaly' in predictions[0]:
            correct = sum(1 for p in predictions if p['is_anomaly'] == p['actual_anomaly'])
            accuracy = correct / len(predictions)
            print(f"\n📈 Model Performance on this data:")
            print(f"   Accuracy: {accuracy:.1%}")
    
    def save_predictions(self, predictions, output_path):
        """Save predictions to a JSON file"""
        with open(output_path, 'w') as f:
            json.dump(predictions, f, indent=2)
        print(f"\n💾 Predictions saved to {output_path}")

def main():
    """Main prediction pipeline"""
    print("="*70)
    print("🔮 BLOCKCHAIN SECURITY ANOMALY PREDICTION")
    print("="*70)
    
    # Initialize predictor
    try:
        predictor = AnomalyPredictor()
    except FileNotFoundError as e:
        print(f"\n❌ Error: {e}")
        print("   Please train the model first by running: python train_security_model.py")
        return
    
    # Check for data file
    data_dir = Path('security_data')
    if len(sys.argv) > 1:
        # Use file specified in command line
        data_file = Path(sys.argv[1])
    else:
        # Use the most recent JSONL file
        jsonl_files = list(data_dir.glob('*.jsonl'))
        if not jsonl_files:
            print("\n❌ No data files found!")
            print("   Usage: python predict_anomalies.py [path/to/data.jsonl]")
            return
        data_file = max(jsonl_files, key=lambda p: p.stat().st_mtime)
    
    if not data_file.exists():
        print(f"\n❌ File not found: {data_file}")
        return
    
    # Make predictions
    predictions = predictor.predict_from_jsonl(data_file)
    
    # Print results
    predictor.print_predictions(predictions)
    
    # Save predictions
    output_file = f"predictions_{data_file.stem}.json"
    predictor.save_predictions(predictions, output_file)
    
    print("\n" + "="*70)
    print("✅ PREDICTION COMPLETED!")
    print("="*70)

if __name__ == "__main__":
    main()

