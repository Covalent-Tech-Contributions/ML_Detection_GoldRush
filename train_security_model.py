#!/usr/bin/env python3
"""
Security Analytics ML Training Script
Trains machine learning models to detect blockchain security anomalies
"""

import json
import pandas as pd
import numpy as np
from pathlib import Path
from datetime import datetime
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    classification_report, confusion_matrix, 
    roc_auc_score, roc_curve, precision_recall_curve,
    accuracy_score, f1_score
)
import joblib
import warnings
warnings.filterwarnings('ignore')

# Set style for plots
sns.set_style('whitegrid')
plt.rcParams['figure.figsize'] = (12, 8)

class SecurityMLTrainer:
    """Train and evaluate ML models for security anomaly detection"""
    
    def __init__(self, data_path):
        self.data_path = data_path
        self.df = None
        self.X_train = None
        self.X_test = None
        self.y_train = None
        self.y_test = None
        self.scaler = StandardScaler()
        self.models = {}
        self.best_model = None
        self.feature_names = None
        
    def load_data(self):
        """Load data from JSONL file"""
        print("📂 Loading data from", self.data_path)
        data = []
        with open(self.data_path, 'r') as f:
            for line in f:
                if line.strip():
                    data.append(json.loads(line))
        
        print(f"✓ Loaded {len(data)} data points")
        
        # Extract features and labels
        features_list = []
        labels_list = []
        
        for item in data:
            features_list.append(item['features'])
            labels_list.append(item['labels']['hasAnomaly'])
        
        self.df = pd.DataFrame(features_list)
        self.df['hasAnomaly'] = labels_list
        
        print(f"\n📊 Dataset Overview:")
        print(f"   Total samples: {len(self.df)}")
        print(f"   Features: {len(self.df.columns) - 1}")
        print(f"   Anomalies: {self.df['hasAnomaly'].sum()} ({self.df['hasAnomaly'].mean()*100:.1f}%)")
        print(f"   Normal: {(~self.df['hasAnomaly']).sum()} ({(~self.df['hasAnomaly']).mean()*100:.1f}%)")
        
        return self.df
    
    def prepare_features(self, test_size=0.25, random_state=42):
        """Prepare features for training"""
        print("\n🔧 Preparing features...")
        
        # Separate features and target
        X = self.df.drop('hasAnomaly', axis=1)
        y = self.df['hasAnomaly']
        
        # Store feature names
        self.feature_names = X.columns.tolist()
        
        # Handle any infinite or missing values
        X = X.replace([np.inf, -np.inf], np.nan)
        X = X.fillna(0)
        
        # Split data
        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state, stratify=y
        )
        
        # Scale features
        self.X_train_scaled = self.scaler.fit_transform(self.X_train)
        self.X_test_scaled = self.scaler.transform(self.X_test)
        
        print(f"✓ Train set: {len(self.X_train)} samples")
        print(f"✓ Test set: {len(self.X_test)} samples")
        print(f"✓ Features scaled using StandardScaler")
        
    def train_models(self):
        """Train multiple ML models"""
        print("\n🤖 Training models...")
        
        # Define models
        models_config = {
            'Random Forest': RandomForestClassifier(
                n_estimators=100,
                max_depth=10,
                min_samples_split=5,
                random_state=42,
                class_weight='balanced'
            ),
            'Gradient Boosting': GradientBoostingClassifier(
                n_estimators=100,
                learning_rate=0.1,
                max_depth=5,
                random_state=42
            ),
            'Logistic Regression': LogisticRegression(
                max_iter=1000,
                random_state=42,
                class_weight='balanced'
            )
        }
        
        results = []
        
        for name, model in models_config.items():
            print(f"\n  Training {name}...")
            
            # Use scaled features for Logistic Regression, raw for tree-based
            if name == 'Logistic Regression':
                X_train_use = self.X_train_scaled
                X_test_use = self.X_test_scaled
            else:
                X_train_use = self.X_train
                X_test_use = self.X_test
            
            # Train model
            model.fit(X_train_use, self.y_train)
            
            # Predictions
            y_pred = model.predict(X_test_use)
            y_pred_proba = model.predict_proba(X_test_use)[:, 1]
            
            # Calculate metrics
            accuracy = accuracy_score(self.y_test, y_pred)
            f1 = f1_score(self.y_test, y_pred)
            
            # Handle case where only one class is present
            try:
                roc_auc = roc_auc_score(self.y_test, y_pred_proba)
            except:
                roc_auc = 0.0
            
            # Cross-validation score
            cv_scores = cross_val_score(model, X_train_use, self.y_train, cv=3, scoring='f1')
            
            results.append({
                'Model': name,
                'Accuracy': accuracy,
                'F1 Score': f1,
                'ROC AUC': roc_auc,
                'CV F1 Mean': cv_scores.mean(),
                'CV F1 Std': cv_scores.std()
            })
            
            # Store model
            self.models[name] = {
                'model': model,
                'scaled': name == 'Logistic Regression',
                'predictions': y_pred,
                'probabilities': y_pred_proba
            }
            
            print(f"    ✓ Accuracy: {accuracy:.3f}")
            print(f"    ✓ F1 Score: {f1:.3f}")
            print(f"    ✓ ROC AUC: {roc_auc:.3f}")
            print(f"    ✓ CV F1: {cv_scores.mean():.3f} (+/- {cv_scores.std():.3f})")
        
        # Results summary
        results_df = pd.DataFrame(results)
        print("\n📊 Model Comparison:")
        print(results_df.to_string(index=False))
        
        # Select best model based on F1 score
        best_idx = results_df['F1 Score'].idxmax()
        best_model_name = results_df.iloc[best_idx]['Model']
        self.best_model = self.models[best_model_name]
        self.best_model['name'] = best_model_name
        
        print(f"\n🏆 Best Model: {best_model_name}")
        
        return results_df
    
    def evaluate_best_model(self):
        """Detailed evaluation of the best model"""
        print(f"\n📈 Detailed Evaluation - {self.best_model['name']}")
        
        # Classification Report
        print("\n" + "="*60)
        print("CLASSIFICATION REPORT")
        print("="*60)
        print(classification_report(
            self.y_test, 
            self.best_model['predictions'],
            target_names=['Normal', 'Anomaly']
        ))
        
        # Confusion Matrix
        cm = confusion_matrix(self.y_test, self.best_model['predictions'])
        
        plt.figure(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                    xticklabels=['Normal', 'Anomaly'],
                    yticklabels=['Normal', 'Anomaly'])
        plt.title(f'Confusion Matrix - {self.best_model["name"]}')
        plt.ylabel('True Label')
        plt.xlabel('Predicted Label')
        plt.tight_layout()
        plt.savefig('confusion_matrix.png', dpi=300, bbox_inches='tight')
        print("✓ Confusion matrix saved to confusion_matrix.png")
        
    def plot_feature_importance(self):
        """Plot feature importance for tree-based models"""
        model = self.best_model['model']
        
        if hasattr(model, 'feature_importances_'):
            print("\n📊 Feature Importance Analysis")
            
            importance_df = pd.DataFrame({
                'Feature': self.feature_names,
                'Importance': model.feature_importances_
            }).sort_values('Importance', ascending=False)
            
            print("\nTop 10 Most Important Features:")
            print(importance_df.head(10).to_string(index=False))
            
            # Plot
            plt.figure(figsize=(10, 8))
            top_features = importance_df.head(15)
            plt.barh(range(len(top_features)), top_features['Importance'])
            plt.yticks(range(len(top_features)), top_features['Feature'])
            plt.xlabel('Importance')
            plt.title(f'Top 15 Feature Importances - {self.best_model["name"]}')
            plt.gca().invert_yaxis()
            plt.tight_layout()
            plt.savefig('feature_importance.png', dpi=300, bbox_inches='tight')
            print("✓ Feature importance plot saved to feature_importance.png")
    
    def plot_roc_curve(self):
        """Plot ROC curve"""
        try:
            fpr, tpr, _ = roc_curve(self.y_test, self.best_model['probabilities'])
            roc_auc = roc_auc_score(self.y_test, self.best_model['probabilities'])
            
            plt.figure(figsize=(8, 6))
            plt.plot(fpr, tpr, color='darkorange', lw=2, 
                    label=f'ROC curve (AUC = {roc_auc:.3f})')
            plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
            plt.xlim([0.0, 1.0])
            plt.ylim([0.0, 1.05])
            plt.xlabel('False Positive Rate')
            plt.ylabel('True Positive Rate')
            plt.title(f'ROC Curve - {self.best_model["name"]}')
            plt.legend(loc="lower right")
            plt.tight_layout()
            plt.savefig('roc_curve.png', dpi=300, bbox_inches='tight')
            print("✓ ROC curve saved to roc_curve.png")
        except:
            print("⚠ Could not generate ROC curve (insufficient data)")
    
    def plot_precision_recall_curve(self):
        """Plot Precision-Recall curve"""
        try:
            precision, recall, _ = precision_recall_curve(
                self.y_test, 
                self.best_model['probabilities']
            )
            
            plt.figure(figsize=(8, 6))
            plt.plot(recall, precision, color='blue', lw=2)
            plt.xlabel('Recall')
            plt.ylabel('Precision')
            plt.title(f'Precision-Recall Curve - {self.best_model["name"]}')
            plt.tight_layout()
            plt.savefig('precision_recall_curve.png', dpi=300, bbox_inches='tight')
            print("✓ Precision-Recall curve saved to precision_recall_curve.png")
        except:
            print("⚠ Could not generate Precision-Recall curve")
    
    def analyze_predictions(self):
        """Analyze prediction patterns"""
        print("\n🔍 Prediction Analysis")
        
        # Create analysis dataframe
        analysis_df = self.X_test.copy()
        analysis_df['true_label'] = self.y_test.values
        analysis_df['predicted_label'] = self.best_model['predictions']
        analysis_df['prediction_prob'] = self.best_model['probabilities']
        
        # Identify false positives and false negatives
        fp = analysis_df[(analysis_df['true_label'] == False) & 
                         (analysis_df['predicted_label'] == True)]
        fn = analysis_df[(analysis_df['true_label'] == True) & 
                         (analysis_df['predicted_label'] == False)]
        
        print(f"\n  False Positives: {len(fp)}")
        print(f"  False Negatives: {len(fn)}")
        
        if len(fp) > 0:
            print("\n  High-confidence False Positives (top 3):")
            print(fp.nlargest(3, 'prediction_prob')[['prediction_prob']].to_string())
        
        if len(fn) > 0:
            print("\n  High-confidence False Negatives (top 3):")
            print(fn.nsmallest(3, 'prediction_prob')[['prediction_prob']].to_string())
    
    def save_model(self, output_dir='models'):
        """Save the trained model and scaler"""
        print(f"\n💾 Saving model...")
        
        # Create output directory
        Path(output_dir).mkdir(exist_ok=True)
        
        # Save model
        model_path = Path(output_dir) / 'security_model.pkl'
        joblib.dump(self.best_model['model'], model_path)
        print(f"✓ Model saved to {model_path}")
        
        # Save scaler
        scaler_path = Path(output_dir) / 'scaler.pkl'
        joblib.dump(self.scaler, scaler_path)
        print(f"✓ Scaler saved to {scaler_path}")
        
        # Save feature names
        feature_path = Path(output_dir) / 'feature_names.json'
        with open(feature_path, 'w') as f:
            json.dump({
                'features': self.feature_names,
                'model_name': self.best_model['name'],
                'trained_date': datetime.now().isoformat(),
                'use_scaler': self.best_model['scaled']
            }, f, indent=2)
        print(f"✓ Feature names saved to {feature_path}")
        
        # Save model metadata
        metadata = {
            'model_name': self.best_model['name'],
            'training_date': datetime.now().isoformat(),
            'n_samples': len(self.df),
            'n_features': len(self.feature_names),
            'n_anomalies': int(self.df['hasAnomaly'].sum()),
            'test_accuracy': float(accuracy_score(self.y_test, self.best_model['predictions'])),
            'test_f1': float(f1_score(self.y_test, self.best_model['predictions'])),
            'feature_names': self.feature_names
        }
        
        metadata_path = Path(output_dir) / 'model_metadata.json'
        with open(metadata_path, 'w') as f:
            json.dump(metadata, f, indent=2)
        print(f"✓ Metadata saved to {metadata_path}")
        
        print(f"\n✅ Model training complete! All files saved to '{output_dir}/' directory")

def main():
    """Main training pipeline"""
    print("="*70)
    print("🛡️  BLOCKCHAIN SECURITY ANOMALY DETECTION - ML TRAINING")
    print("="*70)
    
    # Find the most recent data file
    data_dir = Path('security_data')
    if not data_dir.exists():
        print("❌ Error: security_data directory not found!")
        return
    
    jsonl_files = list(data_dir.glob('*.jsonl'))
    if not jsonl_files:
        print("❌ Error: No .jsonl files found in security_data directory!")
        return
    
    # Use the most recent file
    data_file = max(jsonl_files, key=lambda p: p.stat().st_mtime)
    print(f"\n📁 Using data file: {data_file}")
    
    # Initialize trainer
    trainer = SecurityMLTrainer(data_file)
    
    # Training pipeline
    try:
        # Load data
        trainer.load_data()
        
        # Prepare features
        trainer.prepare_features()
        
        # Train models
        results = trainer.train_models()
        
        # Evaluate best model
        trainer.evaluate_best_model()
        
        # Generate visualizations
        trainer.plot_feature_importance()
        trainer.plot_roc_curve()
        trainer.plot_precision_recall_curve()
        
        # Analyze predictions
        trainer.analyze_predictions()
        
        # Save model
        trainer.save_model()
        
        print("\n" + "="*70)
        print("✅ TRAINING COMPLETED SUCCESSFULLY!")
        print("="*70)
        print("\n📦 Generated Files:")
        print("   - models/security_model.pkl")
        print("   - models/scaler.pkl")
        print("   - models/feature_names.json")
        print("   - models/model_metadata.json")
        print("   - confusion_matrix.png")
        print("   - feature_importance.png")
        print("   - roc_curve.png")
        print("   - precision_recall_curve.png")
        
    except Exception as e:
        print(f"\n❌ Error during training: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()

