"""
Model Registry Module
=====================

Model lifecycle management including:
- Model versioning
- Status transitions (development -> staging -> production)
- Approval workflow simulation
- Model metadata tracking

Author: Randy Tran
"""

import logging
import json
from datetime import datetime
from pathlib import Path
from typing import Dict, Any, List, Optional

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


class ModelRegistry:
    """Model registry for lifecycle management."""
    
    STAGES = ['development', 'staging', 'validated', 'production', 'deprecated']
    
    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.registry_config = config.get('registry', {})
        self.registry_path = Path(config['training'].get('model_registry_path', 'metadata/model_registry.json'))
        self.registry_path.parent.mkdir(parents=True, exist_ok=True)
        self.registry = self._load_registry()
        logger.info("ModelRegistry initialized")
    
    def _load_registry(self) -> Dict[str, Any]:
        if self.registry_path.exists():
            with open(self.registry_path, 'r') as f:
                return json.load(f)
        return {'models': [], 'current_production': None, 'last_updated': None}
    
    def _save_registry(self):
        self.registry['last_updated'] = datetime.now().isoformat()
        with open(self.registry_path, 'w') as f:
            json.dump(self.registry, f, indent=2, default=str)
        logger.info(f"Registry saved to: {self.registry_path}")
    
    def register_model(self, model_id: str, algorithm: str, features: List[str],
                       metrics: Dict[str, float], hyperparameters: Dict = None,
                       feature_importance: Dict = None, owner: str = "Randy Tran") -> Dict:
        """Register a new model in the registry."""
        entry = {
            'model_id': model_id,
            'algorithm': algorithm,
            'training_date': datetime.now().isoformat(),
            'features': features,
            'metrics': metrics,
            'hyperparameters': hyperparameters or {},
            'feature_importance': feature_importance or {},
            'status': 'development',
            'owner': owner,
            'approver': None,
            'approval_date': None,
            'status_history': [{'status': 'development', 'timestamp': datetime.now().isoformat(), 'actor': owner}]
        }
        
        self.registry['models'].append(entry)
        self._save_registry()
        logger.info(f"Model registered: {model_id}")
        return entry
    
    def transition_status(self, model_id: str, new_status: str, actor: str = "system") -> bool:
        """Transition model to a new status."""
        if new_status not in self.STAGES:
            raise ValueError(f"Invalid status: {new_status}. Must be one of {self.STAGES}")
        
        for model in self.registry['models']:
            if model['model_id'] == model_id:
                model['status'] = new_status
                model['status_history'].append({
                    'status': new_status, 'timestamp': datetime.now().isoformat(), 'actor': actor
                })
                
                if new_status == 'production':
                    self.registry['current_production'] = model_id
                
                self._save_registry()
                logger.info(f"Model {model_id} transitioned to {new_status}")
                return True
        
        logger.warning(f"Model not found: {model_id}")
        return False
    
    def approve_model(self, model_id: str, approver: str) -> bool:
        """Approve a model for production."""
        for model in self.registry['models']:
            if model['model_id'] == model_id:
                model['approver'] = approver
                model['approval_date'] = datetime.now().isoformat()
                return self.transition_status(model_id, 'validated', approver)
        return False
    
    def get_model(self, model_id: str) -> Optional[Dict]:
        """Get model by ID."""
        for model in self.registry['models']:
            if model['model_id'] == model_id:
                return model
        return None
    
    def get_production_model(self) -> Optional[Dict]:
        """Get current production model."""
        prod_id = self.registry.get('current_production')
        return self.get_model(prod_id) if prod_id else None
    
    def list_models(self, status: str = None) -> List[Dict]:
        """List all models, optionally filtered by status."""
        models = self.registry['models']
        if status:
            models = [m for m in models if m['status'] == status]
        return sorted(models, key=lambda x: x['training_date'], reverse=True)
    
    def compare_models(self, model_ids: List[str]) -> Dict[str, Dict]:
        """Compare multiple models."""
        comparison = {}
        for mid in model_ids:
            model = self.get_model(mid)
            if model:
                comparison[mid] = {
                    'algorithm': model['algorithm'],
                    'metrics': model['metrics'],
                    'status': model['status'],
                    'training_date': model['training_date']
                }
        return comparison
    
    def deprecate_model(self, model_id: str, reason: str = "") -> bool:
        """Deprecate a model."""
        result = self.transition_status(model_id, 'deprecated')
        if result:
            model = self.get_model(model_id)
            if model:
                model['deprecation_reason'] = reason
                self._save_registry()
        return result
    
    def get_registry_summary(self) -> Dict[str, Any]:
        """Get registry summary."""
        models = self.registry['models']
        status_counts = {}
        for s in self.STAGES:
            status_counts[s] = len([m for m in models if m['status'] == s])
        
        return {
            'total_models': len(models),
            'status_counts': status_counts,
            'current_production': self.registry.get('current_production'),
            'last_updated': self.registry.get('last_updated')
        }
    
    def print_summary(self):
        """Print registry summary."""
        summary = self.get_registry_summary()
        print("\n" + "="*60)
        print("MODEL REGISTRY SUMMARY")
        print("="*60)
        print(f"\nTotal Models: {summary['total_models']}")
        print(f"Current Production: {summary['current_production'] or 'None'}")
        print("\nStatus Distribution:")
        for status, count in summary['status_counts'].items():
            print(f"  - {status}: {count}")
        print("="*60)


def main():
    """Main entry point."""
    import yaml
    
    config_path = Path('configs/config.yaml')
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    
    registry = ModelRegistry(config)
    
    # Demo: Register a model
    registry.register_model(
        model_id='v1.0.0',
        algorithm='XGBoost',
        features=['amount', 'hour', 'customer_age', 'account_age_days'],
        metrics={'roc_auc': 0.95, 'f1': 0.87, 'precision': 0.85, 'recall': 0.89},
        owner='Randy Tran'
    )
    
    # Demo: Transition workflow
    registry.transition_status('v1.0.0', 'staging')
    registry.approve_model('v1.0.0', 'Lead Data Scientist')
    registry.transition_status('v1.0.0', 'production')
    
    registry.print_summary()


if __name__ == '__main__':
    main()