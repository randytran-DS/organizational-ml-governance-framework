"""
Drift Detection Module
======================

Statistical drift detection including:
- Kolmogorov-Smirnov (KS) test for numeric features
- Population Stability Index (PSI)
- Chi-square test for categorical features
- Drift alerting

Author: Randy Tran
"""

import logging
import json
from datetime import datetime
from pathlib import Path
from typing import Dict, Any, List, Optional, Tuple

import pandas as pd
import numpy as np
from scipy import stats

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


class DriftDetector:
    """Drift detection for data and model monitoring."""
    
    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.drift_config = config.get('monitoring', {}).get('drift', {})
        self.report_path = Path(config.get('monitoring', {}).get('monitoring_report_path', 'metadata/monitoring_report.json'))
        self.report_path.parent.mkdir(parents=True, exist_ok=True)
        
        self.ks_threshold = self.drift_config.get('ks_threshold', 0.05)
        self.psi_threshold = self.drift_config.get('psi_threshold', 0.10)
        self.drift_results = {}
        
        logger.info("DriftDetector initialized")
    
    def ks_test(self, reference: pd.Series, current: pd.Series) -> Dict[str, Any]:
        """Kolmogorov-Smirnov test for numeric drift."""
        statistic, p_value = stats.ks_2samp(reference.dropna(), current.dropna())
        drifted = p_value < self.ks_threshold
        
        return {
            'statistic': float(statistic),
            'p_value': float(p_value),
            'threshold': self.ks_threshold,
            'drifted': drifted,
            'interpretation': 'Significant drift detected' if drifted else 'No significant drift'
        }
    
    def compute_psi(self, reference: pd.Series, current: pd.Series, bins: int = 10) -> Dict[str, Any]:
        """Population Stability Index calculation."""
        # Create bins from reference data
        _, bin_edges = pd.cut(reference, bins=bins, retbins=True, duplicates='drop')
        
        # Ensure edges cover both datasets
        bin_edges[0] = min(reference.min(), current.min())
        bin_edges[-1] = max(reference.max(), current.max())
        
        # Calculate distributions
        ref_counts, _ = np.histogram(reference, bins=bin_edges)
        cur_counts, _ = np.histogram(current, bins=bin_edges)
        
        # Convert to percentages
        ref_pct = ref_counts / len(reference) + 1e-10
        cur_pct = cur_counts / len(current) + 1e-10
        
        # PSI formula
        psi_values = (cur_pct - ref_pct) * np.log(cur_pct / ref_pct)
        psi = float(np.sum(psi_values))
        
        # Interpretation
        if psi < 0.10:
            interpretation = 'No significant drift'
            level = 'none'
        elif psi < 0.25:
            interpretation = 'Moderate drift - monitor closely'
            level = 'warning'
        else:
            interpretation = 'Significant drift - action required'
            level = 'critical'
        
        return {
            'psi': psi,
            'threshold': self.psi_threshold,
            'drifted': psi > self.psi_threshold,
            'level': level,
            'interpretation': interpretation
        }
    
    def chi_square_test(self, reference: pd.Series, current: pd.Series) -> Dict[str, Any]:
        """Chi-square test for categorical drift."""
        # Get value counts
        ref_counts = reference.value_counts()
        cur_counts = current.value_counts()
        
        # Align categories
        all_categories = set(ref_counts.index) | set(cur_counts.index)
        
        ref_arr = np.array([ref_counts.get(cat, 0) for cat in all_categories])
        cur_arr = np.array([cur_counts.get(cat, 0) for cat in all_categories])
        
        # Chi-square test
        chi2, p_value, dof, expected = stats.chi2_contingency([ref_arr, cur_arr])
        
        drifted = p_value < 0.05
        
        return {
            'chi2_statistic': float(chi2),
            'p_value': float(p_value),
            'degrees_of_freedom': int(dof),
            'drifted': drifted,
            'interpretation': 'Significant drift detected' if drifted else 'No significant drift'
        }
    
    def detect_drift(self, reference: pd.DataFrame, current: pd.DataFrame, 
                     features: List[str] = None) -> Dict[str, Any]:
        """Detect drift across all features."""
        if features is None:
            features = [c for c in reference.columns if c in current.columns]
        
        results = {
            'timestamp': datetime.now().isoformat(),
            'n_reference': len(reference),
            'n_current': len(current),
            'features': {},
            'summary': {'drifted_features': [], 'warning_features': [], 'stable_features': []}
        }
        
        for feature in features:
            if feature not in reference.columns or feature not in current.columns:
                continue
            
            ref_col = reference[feature]
            cur_col = current[feature]
            
            feature_result = {'feature': feature}
            
            # Determine if numeric or categorical
            if pd.api.types.is_numeric_dtype(ref_col) and ref_col.nunique() > 10:
                # Numeric feature
                feature_result['ks_test'] = self.ks_test(ref_col, cur_col)
                feature_result['psi'] = self.compute_psi(ref_col, cur_col)
                drifted = feature_result['ks_test']['drifted'] or feature_result['psi']['drifted']
            else:
                # Categorical feature
                feature_result['chi_square'] = self.chi_square_test(ref_col, cur_col)
                drifted = feature_result['chi_square']['drifted']
            
            feature_result['drifted'] = drifted
            
            # Categorize
            if drifted:
                psi_level = feature_result.get('psi', {}).get('level', 'critical')
                if psi_level == 'critical':
                    results['summary']['drifted_features'].append(feature)
                else:
                    results['summary']['warning_features'].append(feature)
            else:
                results['summary']['stable_features'].append(feature)
            
            results['features'][feature] = feature_result
        
        # Overall drift status
        n_drifted = len(results['summary']['drifted_features'])
        n_warning = len(results['summary']['warning_features'])
        n_stable = len(results['summary']['stable_features'])
        
        results['overall_status'] = 'critical' if n_drifted > 0 else ('warning' if n_warning > 0 else 'stable')
        results['drift_percentage'] = (n_drifted + n_warning) / max(len(features), 1) * 100
        
        self.drift_results = results
        return results
    
    def save_report(self, path: str = None) -> str:
        """Save drift report."""
        save_path = Path(path) if path else self.report_path
        with open(save_path, 'w') as f:
            json.dump(self.drift_results, f, indent=2, default=str)
        logger.info(f"Drift report saved to: {save_path}")
        return str(save_path)
    
    def print_summary(self):
        """Print drift summary."""
        if not self.drift_results:
            print("No drift analysis performed yet.")
            return
        
        r = self.drift_results
        print("\n" + "="*60)
        print("DRIFT DETECTION SUMMARY")
        print("="*60)
        print(f"\nOverall Status: {r['overall_status'].upper()}")
        print(f"Drift Percentage: {r['drift_percentage']:.1f}%")
        print(f"\n🔴 Drifted Features ({len(r['summary']['drifted_features'])}): {r['summary']['drifted_features'] or 'None'}")
        print(f"🟡 Warning Features ({len(r['summary']['warning_features'])}): {r['summary']['warning_features'] or 'None'}")
        print(f"🟢 Stable Features ({len(r['summary']['stable_features'])}): {r['summary']['stable_features'] or 'None'}")
        print("="*60)


def main():
    """Main entry point."""
    import yaml
    
    config_path = Path('configs/config.yaml')
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    
    # Create sample data for demo
    np.random.seed(42)
    reference = pd.DataFrame({
        'feature1': np.random.normal(0, 1, 1000),
        'feature2': np.random.exponential(1, 1000),
        'category': np.random.choice(['A', 'B', 'C'], 1000)
    })
    
    # Current data with some drift
    current = pd.DataFrame({
        'feature1': np.random.normal(0.3, 1.1, 1000),  # Slight drift
        'feature2': np.random.exponential(1.5, 1000),  # More drift
        'category': np.random.choice(['A', 'B', 'C'], 1000, p=[0.3, 0.4, 0.3])
    })
    
    detector = DriftDetector(config)
    detector.detect_drift(reference, current)
    detector.save_report()
    detector.print_summary()


if __name__ == '__main__':
    main()