"""
Model Evaluation Module
=======================

Comprehensive model evaluation including:
- Classification metrics
- Confusion matrix analysis
- Threshold optimization
- Calibration analysis
- SHAP explainability

Author: Randy Tran
"""

import logging
import json
from datetime import datetime
from pathlib import Path
from typing import Dict, Any, List, Optional, Tuple

import pandas as pd
import numpy as np
import joblib
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, average_precision_score, roc_curve, precision_recall_curve,
    classification_report, confusion_matrix, brier_score_loss
)
from sklearn.calibration import calibration_curve
import matplotlib.pyplot as plt

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class ModelEvaluator:
    """
    Comprehensive model evaluation class.
    
    Attributes:
        config (Dict[str, Any]): Configuration dictionary
        evaluation_results (Dict): Evaluation results
    """
    
    def __init__(self, config: Dict[str, Any]):
        """Initialize ModelEvaluator with configuration."""
        self.config = config
        self.evaluation_config = config.get('evaluation', {})
        self.report_path = Path(self.evaluation_config.get('evaluation_report_path', 'metadata/evaluation_report.json'))
        self.report_path.parent.mkdir(parents=True, exist_ok=True)
        
        self.evaluation_results = {}
        
        logger.info("ModelEvaluator initialized")
    
    def compute_all_metrics(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        y_prob: np.ndarray
    ) -> Dict[str, float]:
        """
        Compute all classification metrics.
        
        Args:
            y_true: True labels
            y_pred: Predicted labels
            y_prob: Predicted probabilities
            
        Returns:
            Dict with all metrics
        """
        metrics = {
            'accuracy': float(accuracy_score(y_true, y_pred)),
            'precision': float(precision_score(y_true, y_pred, zero_division=0)),
            'recall': float(recall_score(y_true, y_pred, zero_division=0)),
            'f1': float(f1_score(y_true, y_pred, zero_division=0)),
            'roc_auc': float(roc_auc_score(y_true, y_prob)),
            'average_precision': float(average_precision_score(y_true, y_prob)),
            'brier_score': float(brier_score_loss(y_true, y_prob))
        }
        return metrics
    
    def compute_confusion_matrix(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray
    ) -> Dict[str, Any]:
        """Compute and analyze confusion matrix."""
        cm = confusion_matrix(y_true, y_pred)
        
        tn, fp, fn, tp = cm.ravel()
        
        return {
            'matrix': cm.tolist(),
            'true_negatives': int(tn),
            'false_positives': int(fp),
            'false_negatives': int(fn),
            'true_positives': int(tp),
            'specificity': float(tn / (tn + fp)) if (tn + fp) > 0 else 0,
            'false_positive_rate': float(fp / (fp + tn)) if (fp + tn) > 0 else 0,
            'false_negative_rate': float(fn / (fn + tp)) if (fn + tp) > 0 else 0
        }
    
    def optimize_threshold(
        self,
        y_true: np.ndarray,
        y_prob: np.ndarray,
        metric: str = 'f1'
    ) -> Dict[str, Any]:
        """Find optimal classification threshold."""
        precisions, recalls, thresholds = precision_recall_curve(y_true, y_prob)
        
        f1_scores = 2 * (precisions * recalls) / (precisions + recalls + 1e-10)
        
        if metric == 'f1':
            best_idx = np.argmax(f1_scores)
            best_threshold = thresholds[best_idx] if best_idx < len(thresholds) else 0.5
            best_score = f1_scores[best_idx]
        else:
            best_threshold = 0.5
            best_score = f1_scores[len(f1_scores)//2]
        
        return {
            'optimal_threshold': float(best_threshold),
            'best_score': float(best_score),
            'metric_optimized': metric
        }
    
    def compute_calibration(
        self,
        y_true: np.ndarray,
        y_prob: np.ndarray,
        n_bins: int = 10
    ) -> Dict[str, Any]:
        """Compute calibration curve data."""
        prob_true, prob_pred = calibration_curve(y_true, y_prob, n_bins=n_bins)
        
        return {
            'prob_true': prob_true.tolist(),
            'prob_pred': prob_pred.tolist(),
            'n_bins': n_bins,
            'calibration_error': float(np.mean(np.abs(prob_true - prob_pred)))
        }
    
    def generate_shap_explanations(
        self,
        model: Any,
        X: pd.DataFrame,
        n_samples: int = 1000
    ) -> Dict[str, Any]:
        """Generate SHAP explanations for model."""
        try:
            import shap
        except ImportError:
            logger.warning("SHAP not installed, skipping explainability")
            return {'enabled': False, 'reason': 'SHAP not installed', 'n_samples_used': 0}
        
        logger.info("Computing SHAP values...")
        
        # Sample data if too large
        if len(X) > n_samples:
            X_sample = X.sample(n=n_samples, random_state=42)
        else:
            X_sample = X
        
        # Create explainer based on model type
        model_type = type(model).__name__
        
        if 'XGB' in model_type or 'RandomForest' in model_type:
            explainer = shap.TreeExplainer(model)
        else:
            explainer = shap.LinearExplainer(model, X_sample)
        
        shap_values = explainer.shap_values(X_sample)
        
        # Handle different SHAP value formats
        if isinstance(shap_values, list):
            shap_values = shap_values[1]  # For binary classification
        
        # Compute feature importance
        mean_abs_shap = np.abs(shap_values).mean(axis=0)
        feature_importance = dict(zip(X.columns, mean_abs_shap.tolist()))
        
        # Sort by importance
        sorted_importance = dict(sorted(feature_importance.items(), key=lambda x: x[1], reverse=True))
        
        return {
            'enabled': True,
            'feature_importance': sorted_importance,
            'top_10_features': list(sorted_importance.keys())[:10],
            'n_samples_used': len(X_sample),
            'shap_values_shape': list(shap_values.shape)
        }
    
    def evaluate_model(
        self,
        model: Any,
        X_test: pd.DataFrame,
        y_test: pd.Series,
        model_name: str = 'model'
    ) -> Dict[str, Any]:
        """Run complete model evaluation."""
        logger.info(f"Evaluating model: {model_name}")
        
        # Get predictions
        y_pred = model.predict(X_test)
        y_prob = model.predict_proba(X_test)[:, 1]
        
        # Compute all metrics
        metrics = self.compute_all_metrics(y_test, y_pred, y_prob)
        
        # Confusion matrix
        cm_results = self.compute_confusion_matrix(y_test, y_pred)
        
        # Threshold optimization
        threshold_results = self.optimize_threshold(y_test, y_prob)
        
        # Calibration
        calibration_results = self.compute_calibration(y_test, y_prob)
        
        # SHAP explanations
        shap_results = self.generate_shap_explanations(model, X_test)
        
        # Compile results
        evaluation = {
            'model_name': model_name,
            'evaluation_timestamp': datetime.now().isoformat(),
            'n_samples': len(y_test),
            'metrics': metrics,
            'confusion_matrix': cm_results,
            'threshold_optimization': threshold_results,
            'calibration': calibration_results,
            'explainability': shap_results
        }
        
        self.evaluation_results[model_name] = evaluation
        
        return evaluation
    
    def save_report(self, path: Optional[str] = None) -> str:
        """Save evaluation report to JSON."""
        save_path = Path(path) if path else self.report_path
        
        with open(save_path, 'w') as f:
            json.dump(self.evaluation_results, f, indent=2, default=str)
        
        logger.info(f"Evaluation report saved to: {save_path}")
        return str(save_path)
    
    def print_summary(self) -> None:
        """Print evaluation summary."""
        print("\n" + "="*60)
        print("MODEL EVALUATION SUMMARY")
        print("="*60)
        
        for model_name, results in self.evaluation_results.items():
            print(f"\n📊 Model: {model_name}")
            metrics = results['metrics']
            print(f"   Accuracy:  {metrics['accuracy']:.4f}")
            print(f"   Precision: {metrics['precision']:.4f}")
            print(f"   Recall:    {metrics['recall']:.4f}")
            print(f"   F1 Score:  {metrics['f1']:.4f}")
            print(f"   ROC AUC:   {metrics['roc_auc']:.4f}")
            
            if results['explainability']['enabled']:
                top_features = results['explainability']['top_10_features'][:5]
                print(f"   Top Features: {', '.join(top_features)}")
        
        print("="*60)


def main():
    """Main entry point for model evaluation."""
    import yaml
    import sys
    sys.path.insert(0, str(Path(__file__).parent.parent))
    from models.train import ModelTrainer
    
    # Load configuration
    config_path = Path('configs/config.yaml')
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    
    # Train model first
    trainer = ModelTrainer(config)
    trainer.load_data()
    trainer.train_xgboost()
    
    # Evaluate
    evaluator = ModelEvaluator(config)
    model = trainer.models.get('xgboost') or trainer.models.get('random_forest')
    
    if model:
        results = evaluator.evaluate_model(
            model, trainer.X_test, trainer.y_test, 'best_model'
        )
        evaluator.save_report()
        evaluator.print_summary()


if __name__ == '__main__':
    main()