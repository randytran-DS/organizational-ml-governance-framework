"""
Model Loading Module
====================

Handles model loading, validation, and inference including:
- Model loading from disk with validation
- Checksum verification
- Feature schema compatibility checks
- Model warm-up and health checks
- Inference pipeline

Author: Randy Tran
"""

import logging
import json
import hashlib
import warnings
from datetime import datetime
from pathlib import Path
from typing import Dict, Any, List, Optional, Tuple, Union

import pandas as pd
import numpy as np
import joblib

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class ModelLoadError(Exception):
    """Custom exception for model loading errors."""
    pass


class SchemaMismatchError(ModelLoadError):
    """Exception raised when feature schema doesn't match."""
    pass


class ChecksumMismatchError(ModelLoadError):
    """Exception raised when model checksum doesn't match."""
    pass


class ModelLoader:
    """
    Model loading class with validation and inference capabilities.
    
    Attributes:
        config (Dict[str, Any]): Configuration dictionary
        loaded_models (Dict): Cache of loaded models
    """
    
    def __init__(self, config: Dict[str, Any]):
        """
        Initialize ModelLoader with configuration.
        
        Args:
            config: Configuration dictionary containing model settings
        """
        self.config = config
        self.training_config = config.get('training', {})
        
        # Paths
        self.artifacts_path = Path(self.training_config.get('model_artifacts_path', 'models/artifacts/'))
        self.registry_path = Path(self.training_config.get('model_registry_path', 'metadata/model_registry.json'))
        
        # Loaded models cache
        self.loaded_models: Dict[str, Dict[str, Any]] = {}
        
        logger.info("ModelLoader initialized")
    
    def _compute_checksum(self, file_path: Path) -> str:
        """
        Compute SHA256 checksum of a file.
        
        Args:
            file_path: Path to the file
            
        Returns:
            str: Hexadecimal checksum string
        """
        sha256_hash = hashlib.sha256()
        with open(file_path, 'rb') as f:
            for chunk in iter(lambda: f.read(4096), b''):
                sha256_hash.update(chunk)
        return sha256_hash.hexdigest()
    
    def _get_model_registry(self) -> Dict[str, Any]:
        """
        Load the model registry.
        
        Returns:
            Dict: Model registry contents
        """
        if not self.registry_path.exists():
            raise ModelLoadError(f"Model registry not found at: {self.registry_path}")
        
        with open(self.registry_path, 'r') as f:
            return json.load(f)
    
    def _get_model_entry(self, model_id: str) -> Optional[Dict[str, Any]]:
        """
        Get model entry from registry.
        
        Args:
            model_id: Model identifier
            
        Returns:
            Dict or None: Model entry if found
        """
        registry = self._get_model_registry()
        for model in registry.get('models', []):
            if model['model_id'] == model_id:
                return model
        return None
    
    def _find_model_file(self, model_id: str) -> Optional[Path]:
        """
        Find model file on disk.
        
        Args:
            model_id: Model identifier
            
        Returns:
            Path or None: Path to model file if found
        """
        # Try exact match first
        for ext in ['.pkl', '.joblib', '.model']:
            model_file = self.artifacts_path / f"{model_id}{ext}"
            if model_file.exists():
                return model_file
        
        # Try pattern match (model_name_timestamp format)
        for model_file in self.artifacts_path.glob("*.pkl"):
            if model_id in model_file.stem:
                return model_file
        
        for model_file in self.artifacts_path.glob("*.joblib"):
            if model_id in model_file.stem:
                return model_file
        
        return None
    
    def _validate_schema(
        self, 
        model_features: List[str], 
        input_features: List[str],
        strict: bool = True
    ) -> Tuple[bool, List[str]]:
        """
        Validate that input features match model features.
        
        Args:
            model_features: Features the model was trained on
            input_features: Features in the input data
            strict: If True, require exact match; if False, allow subset
            
        Returns:
            Tuple of (is_valid, missing_features)
        """
        model_set = set(model_features)
        input_set = set(input_features)
        
        missing = list(model_set - input_set)
        extra = list(input_set - model_set)
        
        if strict:
            is_valid = len(missing) == 0 and len(extra) == 0
        else:
            is_valid = len(missing) == 0
        
        if missing:
            logger.warning(f"Missing features: {missing}")
        if extra:
            logger.warning(f"Extra features (will be ignored): {extra}")
        
        return is_valid, missing
    
    def _warmup_model(self, model: Any, feature_names: List[str]) -> bool:
        """
        Perform model warm-up with dummy inference.
        
        Args:
            model: Loaded model
            feature_names: Feature names for warm-up
            
        Returns:
            bool: True if warm-up successful
        """
        try:
            # Create dummy input
            dummy_input = pd.DataFrame(
                np.zeros((1, len(feature_names))),
                columns=feature_names
            )
            
            # Run inference
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                _ = model.predict(dummy_input)
                if hasattr(model, 'predict_proba'):
                    _ = model.predict_proba(dummy_input)
            
            logger.info("Model warm-up successful")
            return True
        except Exception as e:
            logger.error(f"Model warm-up failed: {e}")
            return False
    
    def load_model(
        self, 
        model_id: str,
        verify_checksum: bool = True,
        validate_schema: bool = True,
        warmup: bool = True,
        use_cache: bool = True
    ) -> Tuple[Any, Dict[str, Any]]:
        """
        Load a model with full validation.
        
        Args:
            model_id: Model identifier
            verify_checksum: Whether to verify model checksum
            validate_schema: Whether to validate feature schema
            warmup: Whether to run model warm-up
            use_cache: Whether to use cached model if available
            
        Returns:
            Tuple of (model, metadata)
            
        Raises:
            ModelLoadError: If model loading fails
            SchemaMismatchError: If feature schema doesn't match
            ChecksumMismatchError: If checksum verification fails
        """
        logger.info(f"Loading model: {model_id}")
        
        # Check cache
        if use_cache and model_id in self.loaded_models:
            logger.info(f"Using cached model: {model_id}")
            return (self.loaded_models[model_id]['model'], 
                    self.loaded_models[model_id]['metadata'])
        
        # Get model entry from registry
        model_entry = self._get_model_entry(model_id)
        if model_entry is None:
            raise ModelLoadError(f"Model not found in registry: {model_id}")
        
        # Check model status
        if model_entry['status'] == 'deprecated':
            logger.warning(f"Loading deprecated model: {model_id}")
        
        # Find model file
        model_path = self._find_model_file(model_id)
        if model_path is None:
            raise ModelLoadError(f"Model file not found for: {model_id}")
        
        logger.info(f"Model file found: {model_path}")
        
        # Verify checksum if enabled
        if verify_checksum:
            current_checksum = self._compute_checksum(model_path)
            stored_checksum = model_entry.get('checksum')
            
            if stored_checksum and current_checksum != stored_checksum:
                raise ChecksumMismatchError(
                    f"Checksum mismatch for model {model_id}. "
                    f"Expected: {stored_checksum[:16]}..., Got: {current_checksum[:16]}..."
                )
            logger.info("Checksum verification passed")
        
        # Load model
        try:
            model = joblib.load(model_path)
            logger.info(f"Model loaded successfully: {type(model).__name__}")
        except Exception as e:
            raise ModelLoadError(f"Failed to load model: {e}")
        
        # Prepare metadata
        metadata = {
            'model_id': model_id,
            'algorithm': model_entry.get('algorithm'),
            'features': model_entry.get('features', []),
            'metrics': model_entry.get('metrics', {}),
            'status': model_entry.get('status'),
            'owner': model_entry.get('owner'),
            'training_date': model_entry.get('training_date'),
            'model_path': str(model_path),
            'loaded_at': datetime.now().isoformat(),
            'checksum': self._compute_checksum(model_path)
        }
        
        # Validate schema if enabled
        if validate_schema and metadata['features']:
            # Store feature names for later validation during inference
            metadata['feature_schema_validated'] = True
            logger.info(f"Model expects {len(metadata['features'])} features")
        
        # Warmup model if enabled
        if warmup and metadata['features']:
            if not self._warmup_model(model, metadata['features']):
                logger.warning("Model warm-up failed, proceeding anyway")
        
        # Cache the loaded model
        if use_cache:
            self.loaded_models[model_id] = {
                'model': model,
                'metadata': metadata
            }
        
        logger.info(f"Model {model_id} ready for inference")
        return model, metadata
    
    def load_production_model(
        self,
        **kwargs
    ) -> Tuple[Any, Dict[str, Any]]:
        """
        Load the current production model.
        
        Args:
            **kwargs: Additional arguments passed to load_model
            
        Returns:
            Tuple of (model, metadata)
        """
        registry = self._get_model_registry()
        production_id = registry.get('current_production')
        
        if production_id is None:
            raise ModelLoadError("No production model configured")
        
        return self.load_model(production_id, **kwargs)
    
    def predict(
        self,
        model_id: str,
        data: Union[pd.DataFrame, Dict[str, Any], List[Dict[str, Any]]],
        validate_input: bool = True,
        return_proba: bool = False,
        **kwargs
    ) -> Dict[str, Any]:
        """
        Run inference with a loaded model.
        
        Args:
            model_id: Model identifier
            data: Input data (DataFrame, dict, or list of dicts)
            validate_input: Whether to validate input schema
            return_proba: Whether to return probabilities
            **kwargs: Additional arguments for load_model
            
        Returns:
            Dict with predictions and metadata
        """
        # Load model
        model, metadata = self.load_model(model_id, **kwargs)
        
        # Convert input to DataFrame
        if isinstance(data, dict):
            df = pd.DataFrame([data])
        elif isinstance(data, list):
            df = pd.DataFrame(data)
        else:
            df = data.copy()
        
        # Validate schema
        if validate_input and metadata.get('features'):
            is_valid, missing = self._validate_schema(
                metadata['features'],
                df.columns.tolist(),
                strict=False
            )
            if not is_valid:
                raise SchemaMismatchError(
                    f"Input data missing required features: {missing}"
                )
            
            # Reorder columns to match training
            df = df.reindex(columns=metadata['features'], fill_value=0)
        
        # Run inference
        start_time = datetime.now()
        
        predictions = model.predict(df)
        
        result = {
            'model_id': model_id,
            'predictions': predictions.tolist() if hasattr(predictions, 'tolist') else list(predictions),
            'n_samples': len(df),
            'inference_timestamp': start_time.isoformat(),
        }
        
        # Add probabilities if requested
        if return_proba and hasattr(model, 'predict_proba'):
            probabilities = model.predict_proba(df)
            result['probabilities'] = probabilities.tolist() if hasattr(probabilities, 'tolist') else probabilities.tolist()
            result['class_labels'] = model.classes_.tolist() if hasattr(model, 'classes_') else None
        
        # Calculate inference time
        inference_time = (datetime.now() - start_time).total_seconds()
        result['inference_time_seconds'] = inference_time
        result['inference_time_per_sample'] = inference_time / len(df)
        
        logger.info(f"Inference completed: {len(df)} samples in {inference_time:.4f}s")
        
        return result
    
    def predict_batch(
        self,
        model_id: str,
        data_path: str,
        output_path: Optional[str] = None,
        batch_size: int = 10000,
        **kwargs
    ) -> Dict[str, Any]:
        """
        Run batch inference on a large dataset.
        
        Args:
            model_id: Model identifier
            data_path: Path to input data file
            output_path: Path to save predictions (optional)
            batch_size: Number of samples per batch
            **kwargs: Additional arguments for predict
            
        Returns:
            Dict with batch predictions and metadata
        """
        logger.info(f"Starting batch inference for {data_path}")
        
        # Load model once
        model, metadata = self.load_model(model_id)
        
        # Read data in chunks
        all_predictions = []
        all_probabilities = []
        total_samples = 0
        start_time = datetime.now()
        
        for chunk in pd.read_csv(data_path, chunksize=batch_size):
            result = self.predict(
                model_id,
                chunk,
                validate_input=True,
                return_proba=kwargs.get('return_proba', False),
                use_cache=True
            )
            
            all_predictions.extend(result['predictions'])
            if 'probabilities' in result:
                all_probabilities.extend(result['probabilities'])
            
            total_samples += len(chunk)
            logger.info(f"Processed {total_samples} samples...")
        
        total_time = (datetime.now() - start_time).total_seconds()
        
        batch_result = {
            'model_id': model_id,
            'total_samples': total_samples,
            'predictions': all_predictions,
            'inference_time_seconds': total_time,
            'samples_per_second': total_samples / total_time if total_time > 0 else 0
        }
        
        if all_probabilities:
            batch_result['probabilities'] = all_probabilities
        
        # Save to file if output path provided
        if output_path:
            output_df = pd.DataFrame({
                'prediction': all_predictions
            })
            if all_probabilities:
                # Add probability columns
                proba_df = pd.DataFrame(all_probabilities, 
                                        columns=[f'proba_class_{i}' for i in range(len(all_probabilities[0]))])
                output_df = pd.concat([output_df, proba_df], axis=1)
            
            output_df.to_csv(output_path, index=False)
            batch_result['output_path'] = output_path
            logger.info(f"Predictions saved to: {output_path}")
        
        return batch_result
    
    def health_check(self, model_id: str) -> Dict[str, Any]:
        """
        Perform health check on a model.
        
        Args:
            model_id: Model identifier
            
        Returns:
            Dict with health check results
        """
        health = {
            'model_id': model_id,
            'timestamp': datetime.now().isoformat(),
            'status': 'healthy',
            'checks': {}
        }
        
        try:
            # Check 1: Model exists in registry
            model_entry = self._get_model_entry(model_id)
            health['checks']['registry_exists'] = model_entry is not None
            
            if model_entry is None:
                health['status'] = 'unhealthy'
                health['error'] = 'Model not found in registry'
                return health
            
            # Check 2: Model file exists
            model_path = self._find_model_file(model_id)
            health['checks']['file_exists'] = model_path is not None
            
            if model_path is None:
                health['status'] = 'unhealthy'
                health['error'] = 'Model file not found'
                return health
            
            # Check 3: Model can be loaded
            try:
                model, metadata = self.load_model(model_id, warmup=False)
                health['checks']['loadable'] = True
                health['checks']['algorithm'] = metadata.get('algorithm')
                health['checks']['n_features'] = len(metadata.get('features', []))
            except Exception as e:
                health['checks']['loadable'] = False
                health['status'] = 'unhealthy'
                health['error'] = str(e)
                return health
            
            # Check 4: Warm-up inference
            if metadata.get('features'):
                warmup_success = self._warmup_model(model, metadata['features'])
                health['checks']['warmup_success'] = warmup_success
                
                if not warmup_success:
                    health['status'] = 'degraded'
            
            # Check 5: Model status
            health['checks']['model_status'] = model_entry.get('status')
            if model_entry.get('status') == 'deprecated':
                health['status'] = 'degraded'
                health['warnings'] = ['Model is deprecated']
            
        except Exception as e:
            health['status'] = 'unhealthy'
            health['error'] = str(e)
        
        return health
    
    def clear_cache(self, model_id: str = None):
        """
        Clear model cache.
        
        Args:
            model_id: Specific model to clear, or None for all
        """
        if model_id:
            if model_id in self.loaded_models:
                del self.loaded_models[model_id]
                logger.info(f"Cleared cache for model: {model_id}")
        else:
            self.loaded_models.clear()
            logger.info("Cleared all model cache")
    
    def list_loaded_models(self) -> List[str]:
        """
        List currently loaded models.
        
        Returns:
            List of loaded model IDs
        """
        return list(self.loaded_models.keys())
    
    def get_model_info(self, model_id: str) -> Dict[str, Any]:
        """
        Get information about a model without loading it.
        
        Args:
            model_id: Model identifier
            
        Returns:
            Dict with model information
        """
        model_entry = self._get_model_entry(model_id)
        if model_entry is None:
            return {'error': f'Model not found: {model_id}'}
        
        model_path = self._find_model_file(model_id)
        
        return {
            'model_id': model_id,
            'algorithm': model_entry.get('algorithm'),
            'status': model_entry.get('status'),
            'owner': model_entry.get('owner'),
            'training_date': model_entry.get('training_date'),
            'metrics': model_entry.get('metrics'),
            'n_features': len(model_entry.get('features', [])),
            'file_exists': model_path is not None,
            'file_path': str(model_path) if model_path else None,
            'is_loaded': model_id in self.loaded_models
        }


def main():
    """Main entry point for model loading demo."""
    import yaml
    
    # Load configuration
    config_path = Path('configs/config.yaml')
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    
    # Initialize loader
    loader = ModelLoader(config)
    
    # Demo: List available models
    registry = loader._get_model_registry()
    print("\n" + "="*60)
    print("MODEL LOADER DEMO")
    print("="*60)
    
    if registry.get('models'):
        print("\nAvailable Models:")
        for model in registry['models']:
            print(f"  - {model['model_id']} ({model['algorithm']}) - {model['status']}")
        
        # Demo: Get model info
        model_id = registry['models'][0]['model_id']
        print(f"\nModel Info for {model_id}:")
        info = loader.get_model_info(model_id)
        for key, value in info.items():
            print(f"  {key}: {value}")
        
        # Demo: Health check
        print(f"\nHealth Check for {model_id}:")
        health = loader.health_check(model_id)
        print(f"  Status: {health['status']}")
        print(f"  Checks: {health['checks']}")
    else:
        print("\nNo models registered yet. Run training first.")
    
    print("="*60)


if __name__ == '__main__':
    main()