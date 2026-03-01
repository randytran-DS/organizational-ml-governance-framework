"""
Model Training Module
=====================

Handles model training including:
- Baseline model training (Logistic Regression)
- Advanced model training (XGBoost, Random Forest)
- Cross-validation
- Hyperparameter management
- Imbalanced data handling

Author: Randy Tran
"""

import logging
import json
import hashlib
from datetime import datetime
from pathlib import Path
from typing import Dict, Any, List, Optional, Tuple, Union

import pandas as pd
import numpy as np
from sklearn.model_selection import (
    train_test_split, 
    cross_val_score, 
    StratifiedKFold,
    GridSearchCV,
    RandomizedSearchCV
)
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, 
    precision_score, 
    recall_score, 
    f1_score,
    roc_auc_score,
    average_precision_score,
    classification_report,
    confusion_matrix
)
import joblib

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class ModelTrainer:
    """
    Model training class with governance tracking.
    
    Attributes:
        config (Dict[str, Any]): Configuration dictionary
        models (Dict): Dictionary of trained models
        training_metadata (Dict): Training metadata
    """
    
    def __init__(self, config: Dict[str, Any]):
        """
        Initialize ModelTrainer with configuration.
        
        Args:
            config: Configuration dictionary containing training settings
        """
        self.config = config
        self.training_config = config.get('training', {})
        self.data_config = config.get('data', {})
        
        # Paths
        self.artifacts_path = Path(self.training_config.get('model_artifacts_path', 'models/artifacts/'))
        self.registry_path = Path(self.training_config.get('model_registry_path', 'metadata/model_registry.json'))
        self.processed_path = Path(self.data_config.get('processed_path', 'data/processed/processed_data.csv'))
        
        # Ensure directories exist
        self.artifacts_path.mkdir(parents=True, exist_ok=True)
        self.registry_path.parent.mkdir(parents=True, exist_ok=True)
        
        # Initialize attributes
        self.models = {}
        self.training_metadata = {}
        self.X_train = None
        self.X_test = None
        self.y_train = None
        self.y_test = None
        self.feature_names = []
        self.target_column = 'is_fraud'
        
        logger.info("ModelTrainer initialized")
    
    def load_data(
        self, 
        path: Optional[str] = None,
        target_column: str = 'is_fraud'
    ) -> Tuple[pd.DataFrame, pd.Series, pd.DataFrame, pd.Series]:
        """
        Load and split data for training.
        
        Args:
            path: Path to processed data
            target_column: Name of target column
            
        Returns:
            Tuple of (X_train, X_test, y_train, y_test)
        """
        logger.info("Loading data for training...")
        
        data_path = Path(path) if path else self.processed_path
        
        if not data_path.exists():
            raise FileNotFoundError(f"Processed data not found at: {data_path}")
        
        df = pd.read_csv(data_path)
        logger.info(f"Data loaded: {df.shape[0]} rows, {df.shape[1]} columns")
        
        self.target_column = target_column
        
        # Split features and target
        if target_column not in df.columns:
            raise ValueError(f"Target column '{target_column}' not found in data")
        
        X = df.drop(columns=[target_column])
        y = df[target_column]
        
        self.feature_names = X.columns.tolist()
        
        # Train-test split
        test_size = self.data_config.get('test_size', 0.2)
        random_state = self.data_config.get('random_state', 42)
        stratify = self.data_config.get('stratify', True)
        
        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            X, y,
            test_size=test_size,
            random_state=random_state,
            stratify=y if stratify else None
        )
        
        logger.info(f"Training set: {len(self.X_train)} samples")
        logger.info(f"Test set: {len(self.X_test)} samples")
        logger.info(f"Class distribution (train): {self.y_train.value_counts().to_dict()}")
        
        return self.X_train, self.X_test, self.y_train, self.y_test
    
    def check_class_imbalance(self) -> Dict[str, Any]:
        """
        Check for class imbalance in the target variable.
        
        Returns:
            Dict with imbalance analysis
        """
        logger.info("Checking class imbalance...")
        
        class_counts = self.y_train.value_counts()
        minority_pct = class_counts.min() / class_counts.sum()
        
        imbalance_info = {
            'class_counts': class_counts.to_dict(),
            'class_percentages': (class_counts / len(self.y_train) * 100).round(2).to_dict(),
            'minority_class_percentage': float(minority_pct * 100),
            'is_imbalanced': minority_pct < self.training_config.get('imbalance', {}).get('threshold', 0.1),
            'imbalance_ratio': float(class_counts.min() / class_counts.max())
        }
        
        if imbalance_info['is_imbalanced']:
            logger.warning(f"Class imbalance detected: {imbalance_info['minority_class_percentage']:.2f}% minority class")
        
        return imbalance_info
    
    def get_scale_pos_weight(self) -> float:
        """
        Calculate scale_pos_weight for imbalanced data.
        
        Returns:
            float: scale_pos_weight value
        """
        class_counts = self.y_train.value_counts()
        return float(class_counts[0] / class_counts[1]) if len(class_counts) > 1 else 1.0
    
    def train_baseline_model(self) -> Tuple[Any, Dict[str, Any]]:
        """
        Train baseline Logistic Regression model.
        
        Returns:
            Tuple of (trained model, training metadata)
        """
        logger.info("Training baseline model (Logistic Regression)...")
        
        baseline_config = self.training_config.get('baseline', {})
        params = baseline_config.get('params', {})
        
        model = LogisticRegression(**params)
        model.fit(self.X_train, self.y_train)
        
        # Evaluate
        train_preds = model.predict(self.X_train)
        test_preds = model.predict(self.X_test)
        test_probs = model.predict_proba(self.X_test)[:, 1]
        
        metrics = self._compute_metrics(self.y_test, test_preds, test_probs)
        
        metadata = {
            'model_type': 'LogisticRegression',
            'training_timestamp': datetime.now().isoformat(),
            'parameters': params,
            'feature_names': self.feature_names,
            'n_features': len(self.feature_names),
            'n_training_samples': len(self.X_train),
            'n_test_samples': len(self.X_test),
            'metrics': metrics,
            'coefficients': dict(zip(self.feature_names, model.coef_[0].tolist())) if hasattr(model, 'coef_') else None
        }
        
        self.models['baseline'] = model
        self.training_metadata['baseline'] = metadata
        
        logger.info(f"Baseline model - Test AUC: {metrics['roc_auc']:.4f}")
        
        return model, metadata
    
    def train_random_forest(self) -> Tuple[Any, Dict[str, Any]]:
        """
        Train Random Forest model.
        
        Returns:
            Tuple of (trained model, training metadata)
        """
        logger.info("Training Random Forest model...")
        
        rf_config = self.training_config.get('alternative', {})
        params = rf_config.get('params', {})
        
        model = RandomForestClassifier(**params)
        model.fit(self.X_train, self.y_train)
        
        # Evaluate
        test_preds = model.predict(self.X_test)
        test_probs = model.predict_proba(self.X_test)[:, 1]
        
        metrics = self._compute_metrics(self.y_test, test_preds, test_probs)
        
        metadata = {
            'model_type': 'RandomForest',
            'training_timestamp': datetime.now().isoformat(),
            'parameters': params,
            'feature_names': self.feature_names,
            'n_features': len(self.feature_names),
            'n_training_samples': len(self.X_train),
            'n_test_samples': len(self.X_test),
            'metrics': metrics,
            'feature_importance': dict(zip(self.feature_names, model.feature_importances_.tolist()))
        }
        
        self.models['random_forest'] = model
        self.training_metadata['random_forest'] = metadata
        
        logger.info(f"Random Forest - Test AUC: {metrics['roc_auc']:.4f}")
        
        return model, metadata
    
    def train_xgboost(self) -> Tuple[Any, Dict[str, Any]]:
        """
        Train XGBoost model.
        
        Returns:
            Tuple of (trained model, training metadata)
        """
        try:
            import xgboost as xgb
        except ImportError:
            logger.warning("XGBoost not installed, skipping...")
            return None, {}
        
        logger.info("Training XGBoost model...")
        
        primary_config = self.training_config.get('primary', {})
        params = primary_config.get('params', {}).copy()
        
        # Handle imbalanced data
        imbalance_config = self.training_config.get('imbalance', {})
        if imbalance_config.get('detect', True) and imbalance_config.get('strategy') == 'scale_pos_weight':
            params['scale_pos_weight'] = self.get_scale_pos_weight()
            logger.info(f"Using scale_pos_weight: {params['scale_pos_weight']:.2f}")
        
        model = xgb.XGBClassifier(**params)
        model.fit(self.X_train, self.y_train)
        
        # Evaluate
        test_preds = model.predict(self.X_test)
        test_probs = model.predict_proba(self.X_test)[:, 1]
        
        metrics = self._compute_metrics(self.y_test, test_preds, test_probs)
        
        metadata = {
            'model_type': 'XGBoost',
            'training_timestamp': datetime.now().isoformat(),
            'parameters': params,
            'feature_names': self.feature_names,
            'n_features': len(self.feature_names),
            'n_training_samples': len(self.X_train),
            'n_test_samples': len(self.X_test),
            'metrics': metrics,
            'feature_importance': dict(zip(self.feature_names, model.feature_importances_.tolist()))
        }
        
        self.models['xgboost'] = model
        self.training_metadata['xgboost'] = metadata
        
        logger.info(f"XGBoost - Test AUC: {metrics['roc_auc']:.4f}")
        
        return model, metadata
    
    def cross_validate(
        self, 
        model: Any,
        n_folds: int = 5,
        scoring: str = 'roc_auc'
    ) -> Dict[str, Any]:
        """
        Perform cross-validation on a model.
        
        Args:
            model: Model to cross-validate
            n_folds: Number of CV folds
            scoring: Scoring metric
            
        Returns:
            Dict with CV results
        """
        logger.info(f"Running {n_folds}-fold cross-validation...")
        
        cv_config = self.training_config.get('cross_validation', {})
        n_folds = cv_config.get('n_folds', n_folds)
        scoring = cv_config.get('scoring', scoring)
        stratified = cv_config.get('stratified', True)
        
        if stratified:
            cv = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=42)
        else:
            cv = n_folds
        
        scores = cross_val_score(model, self.X_train, self.y_train, cv=cv, scoring=scoring)
        
        cv_results = {
            'n_folds': n_folds,
            'scoring': scoring,
            'scores': scores.tolist(),
            'mean_score': float(scores.mean()),
            'std_score': float(scores.std()),
            'min_score': float(scores.min()),
            'max_score': float(scores.max()),
            'confidence_interval_95': float(1.96 * scores.std() / np.sqrt(n_folds))
        }
        
        logger.info(f"CV {scoring}: {cv_results['mean_score']:.4f} (+/- {cv_results['std_score']:.4f})")
        
        return cv_results
    
    def _compute_metrics(
        self, 
        y_true: np.ndarray, 
        y_pred: np.ndarray,
        y_prob: np.ndarray
    ) -> Dict[str, float]:
        """
        Compute classification metrics.
        
        Args:
            y_true: True labels
            y_pred: Predicted labels
            y_prob: Predicted probabilities
            
        Returns:
            Dict with computed metrics
        """
        metrics = {
            'accuracy': float(accuracy_score(y_true, y_pred)),
            'precision': float(precision_score(y_true, y_pred, zero_division=0)),
            'recall': float(recall_score(y_true, y_pred, zero_division=0)),
            'f1': float(f1_score(y_true, y_pred, zero_division=0)),
            'roc_auc': float(roc_auc_score(y_true, y_prob)),
            'average_precision': float(average_precision_score(y_true, y_prob))
        }
        
        return metrics
    
    def select_best_model(self) -> Tuple[str, Any, Dict[str, Any]]:
        """
        Select the best model based on validation metrics.
        
        Returns:
            Tuple of (model_name, model, metadata)
        """
        logger.info("Selecting best model...")
        
        if not self.training_metadata:
            raise ValueError("No models trained yet")
        
        best_model_name = None
        best_auc = 0
        best_metadata = None
        
        for model_name, metadata in self.training_metadata.items():
            if metadata and 'metrics' in metadata:
                auc = metadata['metrics']['roc_auc']
                if auc > best_auc:
                    best_auc = auc
                    best_model_name = model_name
                    best_metadata = metadata
        
        if best_model_name is None:
            raise ValueError("No valid models found")
        
        logger.info(f"Best model: {best_model_name} (AUC: {best_auc:.4f})")
        
        return best_model_name, self.models[best_model_name], best_metadata
    
    def save_model(
        self, 
        model: Any,
        model_name: str,
        metadata: Dict[str, Any]
    ) -> str:
        """
        Save model to disk.
        
        Args:
            model: Model to save
            model_name: Name for the model
            metadata: Model metadata
            
        Returns:
            str: Path to saved model
        """
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        filename = f"{model_name}_{timestamp}.pkl"
        model_path = self.artifacts_path / filename
        
        joblib.dump(model, model_path)
        logger.info(f"Model saved to: {model_path}")
        
        return str(model_path)
    
    def run_training_pipeline(self) -> Dict[str, Any]:
        """
        Run complete training pipeline.
        
        Returns:
            Dict with training results
        """
        logger.info("="*60)
        logger.info("STARTING MODEL TRAINING PIPELINE")
        logger.info("="*60)
        
        # 1. Load data
        self.load_data()
        
        # 2. Check class imbalance
        imbalance_info = self.check_class_imbalance()
        
        # 3. Train models
        self.train_baseline_model()
        self.train_random_forest()
        self.train_xgboost()
        
        # 4. Cross-validate best models
        cv_results = {}
        for model_name, model in self.models.items():
            if model is not None:
                cv_results[model_name] = self.cross_validate(model)
                self.training_metadata[model_name]['cross_validation'] = cv_results[model_name]
        
        # 5. Select best model
        best_name, best_model, best_metadata = self.select_best_model()
        
        # 6. Save best model
        model_path = self.save_model(best_model, best_name, best_metadata)
        
        # Compile results
        results = {
            'training_timestamp': datetime.now().isoformat(),
            'imbalance_analysis': imbalance_info,
            'models_trained': list(self.models.keys()),
            'model_metadata': self.training_metadata,
            'best_model': {
                'name': best_name,
                'metrics': best_metadata['metrics'],
                'path': model_path
            }
        }
        
        # Print summary
        self._print_summary(results)
        
        logger.info("="*60)
        logger.info("TRAINING COMPLETE")
        logger.info("="*60)
        
        return results
    
    def _print_summary(self, results: Dict) -> None:
        """Print training summary."""
        print("\n" + "="*60)
        print("MODEL TRAINING SUMMARY")
        print("="*60)
        
        print(f"\n📊 Models Trained: {', '.join(results['models_trained'])}")
        
        print("\n📈 Model Performance (Test AUC):")
        for model_name, metadata in results['model_metadata'].items():
            if metadata and 'metrics' in metadata:
                print(f"   - {model_name}: {metadata['metrics']['roc_auc']:.4f}")
        
        print(f"\n🏆 Best Model: {results['best_model']['name']}")
        print(f"   - AUC: {results['best_model']['metrics']['roc_auc']:.4f}")
        print(f"   - F1: {results['best_model']['metrics']['f1']:.4f}")
        print(f"   - Precision: {results['best_model']['metrics']['precision']:.4f}")
        print(f"   - Recall: {results['best_model']['metrics']['recall']:.4f}")
        
        print(f"\n💾 Model saved to: {results['best_model']['path']}")
        print("="*60)


def main():
    """Main entry point for model training."""
    import yaml
    
    # Load configuration
    config_path = Path('configs/config.yaml')
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    
    # Run training
    trainer = ModelTrainer(config)
    results = trainer.run_training_pipeline()


if __name__ == '__main__':
    main()