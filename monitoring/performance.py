"""
Performance Monitoring Module
=============================

Model performance monitoring including:
- Performance metrics tracking over time
- Baseline comparison
- Degradation alerts
- Performance dashboards

Author: Randy Tran
"""

import logging
import json
from datetime import datetime
from pathlib import Path
from typing import Dict, Any, List, Optional

import pandas as pd
import numpy as np
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


class PerformanceMonitor:
    """Model performance monitoring and alerting."""
    
    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.perf_config = config.get('monitoring', {}).get('performance', {})
        
        # Get history path from config or use default
        history_path_str = self.perf_config.get('history_path', 'metadata/performance_history.json')
        self.history_path = Path(history_path_str)
        self.history_path.parent.mkdir(parents=True, exist_ok=True)
        
        self.degradation_threshold = self.perf_config.get('degradation_threshold', 0.05)
        self.alert_threshold = self.perf_config.get('alert_threshold', 0.10)
        
        # History is now a dict keyed by model_id for easier access
        self.history: Dict[str, Dict] = self._load_history()
        
        logger.info("PerformanceMonitor initialized")
    
    def _load_history(self) -> Dict[str, Dict]:
        """Load history from file, returning dict keyed by model_id."""
        if self.history_path.exists():
            with open(self.history_path, 'r') as f:
                data = json.load(f)
                # Handle both old format (list of records) and new format (dict by model_id)
                if 'records' in data and isinstance(data['records'], list):
                    # Convert old format to new format
                    converted = {}
                    for record in data['records']:
                        model_id = record.get('model_id')
                        if model_id:
                            if model_id not in converted:
                                converted[model_id] = {'measurements': []}
                            if record.get('dataset') == 'baseline':
                                converted[model_id]['baseline'] = record.get('metrics', {})
                                converted[model_id]['baseline_timestamp'] = record.get('timestamp')
                            else:
                                converted[model_id]['measurements'].append(record)
                    return converted
                return data
        return {}
    
    def _save_history(self):
        """Save history to file."""
        with open(self.history_path, 'w') as f:
            json.dump(self.history, f, indent=2, default=str)
    
    def compute_metrics(self, y_true: np.ndarray, y_pred: np.ndarray, y_prob: np.ndarray = None) -> Dict[str, float]:
        """Compute performance metrics."""
        metrics = {
            'accuracy': float(accuracy_score(y_true, y_pred)),
            'precision': float(precision_score(y_true, y_pred, zero_division=0)),
            'recall': float(recall_score(y_true, y_pred, zero_division=0)),
            'f1': float(f1_score(y_true, y_pred, zero_division=0))
        }
        if y_prob is not None:
            metrics['roc_auc'] = float(roc_auc_score(y_true, y_prob))
        return metrics
    
    def set_baseline(self, model_id: str, metrics: Dict[str, float]) -> None:
        """Set baseline metrics for a model."""
        if model_id not in self.history:
            self.history[model_id] = {'measurements': []}
        
        self.history[model_id]['baseline'] = metrics
        self.history[model_id]['baseline_timestamp'] = datetime.now().isoformat()
        self._save_history()
        
        logger.info(f"Baseline set for {model_id}")
    
    def get_baseline(self, model_id: str) -> Optional[Dict[str, float]]:
        """Get baseline metrics for a model."""
        if model_id in self.history:
            return self.history[model_id].get('baseline')
        return None
    
    def log_performance(self, model_id: str, metrics: Dict[str, float], 
                        dataset_name: str = 'production', sample_size: int = None) -> Dict:
        """Log performance metrics."""
        if model_id not in self.history:
            self.history[model_id] = {'measurements': []}
        
        if 'measurements' not in self.history[model_id]:
            self.history[model_id]['measurements'] = []
        
        record = {
            'timestamp': datetime.now().isoformat(),
            'model_id': model_id,
            'dataset': dataset_name,
            'sample_size': sample_size,
            'metrics': metrics
        }
        
        self.history[model_id]['measurements'].append(record)
        self._save_history()
        
        f1_val = metrics.get('f1')
        if f1_val is not None:
            logger.info(f"Performance logged for {model_id}: F1={f1_val:.4f}")
        else:
            logger.info(f"Performance logged for {model_id}")
        return record
    
    def check_degradation(self, model_id: str, current_metrics: Dict[str, float], 
                          primary_metric: str = 'roc_auc') -> Dict[str, Any]:
        """Check for performance degradation."""
        baseline = self.get_baseline(model_id)
        
        if not baseline:
            return {
                'degradation_detected': False,
                'status': 'no_baseline', 
                'message': 'No baseline found for comparison'
            }
        
        baseline_value = baseline.get(primary_metric, 0)
        current_value = current_metrics.get(primary_metric, 0)
        
        if baseline_value == 0:
            degradation_pct = 0
        else:
            degradation_pct = (baseline_value - current_value) / baseline_value
        
        degraded = degradation_pct > self.degradation_threshold
        alert = degradation_pct > self.alert_threshold
        
        # Calculate percent changes for all metrics
        percent_changes = {}
        degraded_metrics = []
        for metric, baseline_val in baseline.items():
            current_val = current_metrics.get(metric, 0)
            if baseline_val != 0:
                change = (baseline_val - current_val) / baseline_val
                percent_changes[metric] = change
                if change > self.degradation_threshold:
                    degraded_metrics.append(metric)
        
        # Only consider degradation detected if the primary metric degraded
        return {
            'degradation_detected': degraded,
            'status': 'alert' if alert else ('degraded' if degraded else 'ok'),
            'primary_metric': primary_metric,
            'baseline_value': baseline_value,
            'current_value': current_value,
            'degradation_pct': float(degradation_pct * 100),
            'degradation_threshold': self.degradation_threshold * 100,
            'alert_threshold': self.alert_threshold * 100,
            'degraded': degraded,
            'alert': alert,
            'degraded_metrics': degraded_metrics,
            'percent_changes': percent_changes,
            'current_metrics': current_metrics,
            'baseline_metrics': baseline,
            'message': f"Performance degraded by {degradation_pct*100:.1f}%" if degraded else "Performance stable"
        }
    
    def get_trend(self, model_id: str, metric: str = 'roc_auc') -> Optional[Dict[str, Any]]:
        """Get performance trend for a specific metric."""
        if model_id not in self.history:
            return None
        
        measurements = self.history[model_id].get('measurements', [])
        if not measurements:
            # If no measurements, check if we have baseline
            baseline = self.history[model_id].get('baseline')
            if baseline and metric in baseline:
                return {
                    'trend': 'stable',
                    'values': [baseline[metric]],
                    'mean': baseline[metric],
                    'n_records': 1
                }
            return None
        
        values = [m['metrics'].get(metric) for m in measurements if m['metrics'].get(metric) is not None]
        
        if not values:
            return None
        
        trend = 'stable'
        if len(values) >= 3:
            recent_avg = np.mean(values[-3:])
            older_avg = np.mean(values[:-3]) if len(values) > 3 else values[0]
            if older_avg > 0:
                if recent_avg > older_avg * 1.02:
                    trend = 'improving'
                elif recent_avg < older_avg * 0.98:
                    trend = 'declining'
        
        return {
            'trend': trend,
            'values': values,
            'mean': float(np.mean(values)),
            'std': float(np.std(values)) if len(values) > 1 else 0.0,
            'min': float(np.min(values)),
            'max': float(np.max(values)),
            'n_records': len(values)
        }
    
    def get_model_history(self, model_id: str) -> Optional[Dict[str, Any]]:
        """Get full history for a model."""
        if model_id not in self.history:
            return None
        
        return self.history[model_id]
    
    def get_performance_trend(self, model_id: str, metric: str = 'roc_auc', 
                              last_n: int = 10) -> Dict[str, Any]:
        """Get performance trend for a model (legacy method name)."""
        if model_id not in self.history:
            return {'status': 'no_data', 'message': 'No performance records found'}
        
        measurements = self.history[model_id].get('measurements', [])[-last_n:]
        
        if not measurements:
            return {'status': 'no_data', 'message': 'No performance records found'}
        
        values = [m['metrics'].get(metric) for m in measurements if m['metrics'].get(metric) is not None]
        
        if not values:
            return {'status': 'no_data', 'message': f'No {metric} records found'}
        
        trend = 'stable'
        if len(values) >= 3:
            recent_avg = np.mean(values[-3:])
            older_avg = np.mean(values[:-3]) if len(values) > 3 else values[0]
            if older_avg > 0:
                if recent_avg > older_avg * 1.02:
                    trend = 'improving'
                elif recent_avg < older_avg * 0.98:
                    trend = 'declining'
        
        return {
            'status': 'ok',
            'metric': metric,
            'values': values,
            'mean': float(np.mean(values)),
            'std': float(np.std(values)),
            'min': float(np.min(values)),
            'max': float(np.max(values)),
            'trend': trend,
            'n_records': len(values)
        }
    
    def generate_report(self, model_id: str = None) -> Dict[str, Any]:
        """Generate performance report."""
        if model_id:
            models = {model_id: self.history.get(model_id, {})}
        else:
            models = self.history
        
        if not models or all(not v for v in models.values()):
            return {'status': 'no_data', 'message': 'No performance records found'}
        
        report = {
            'generated_at': datetime.now().isoformat(),
            'total_models': len(models),
            'models': {}
        }
        
        for mid, data in models.items():
            if not data:
                continue
                
            measurements = data.get('measurements', [])
            baseline = data.get('baseline')
            latest = measurements[-1] if measurements else None
            
            model_report = {
                'n_records': len(measurements),
                'baseline': baseline,
                'latest': latest['metrics'] if latest else None
            }
            
            if baseline and latest:
                model_report['degradation_check'] = self.check_degradation(
                    mid, latest['metrics']
                )
                model_report['trend'] = self.get_performance_trend(mid)
            
            report['models'][mid] = model_report
        
        return report
    
    def print_summary(self, model_id: str = None):
        """Print performance summary."""
        report = self.generate_report(model_id)
        
        print("\n" + "="*60)
        print("PERFORMANCE MONITORING SUMMARY")
        print("="*60)
        
        if report.get('status') == 'no_data':
            print("\nNo performance data available.")
            return
        
        for mid, data in report.get('models', {}).items():
            print(f"\n📊 Model: {mid}")
            print(f"   Records: {data.get('n_records', 0)}")
            
            if data.get('baseline'):
                print(f"   Baseline: AUC={data['baseline'].get('roc_auc', 'N/A'):.4f}")
            if data.get('latest'):
                print(f"   Latest: AUC={data['latest'].get('roc_auc', 'N/A'):.4f}")
            
            if 'degradation_check' in data:
                dc = data['degradation_check']
                status_icon = '🔴' if dc.get('alert') else ('🟡' if dc.get('degraded') else '🟢')
                print(f"   Status: {status_icon} {dc.get('status', 'unknown').upper()}")
                if dc.get('degraded'):
                    print(f"   Degradation: {dc.get('degradation_pct', 0):.1f}%")
        
        print("="*60)


def main():
    """Main entry point."""
    import yaml
    
    config_path = Path('configs/config.yaml')
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    
    monitor = PerformanceMonitor(config)
    
    # Demo: Set baseline
    monitor.set_baseline('v1.0.0', {'roc_auc': 0.95, 'f1': 0.87, 'precision': 0.85, 'recall': 0.89})
    
    # Demo: Log production performance
    monitor.log_performance('v1.0.0', {'roc_auc': 0.93, 'f1': 0.85, 'precision': 0.83, 'recall': 0.87}, 
                           dataset_name='production', sample_size=5000)
    
    # Demo: Check degradation
    degradation = monitor.check_degradation('v1.0.0', {'roc_auc': 0.93, 'f1': 0.85})
    print(f"\nDegradation Check: {degradation}")
    
    monitor.print_summary()


if __name__ == '__main__':
    main()