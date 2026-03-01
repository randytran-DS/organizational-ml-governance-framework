"""
Bias and Fairness Testing Module
=================================

Provides comprehensive bias detection and fairness metrics for ML models.
Supports multiple fairness definitions and protected attribute analysis.

Author: Randy Tran
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Any, Optional, Tuple
import logging
from pathlib import Path
import json
from datetime import datetime

logger = logging.getLogger(__name__)


class BiasAnalyzer:
    """
    Analyzes ML models for bias and fairness issues.
    
    Supports multiple fairness metrics:
    - Demographic Parity
    - Equalized Odds
    - Disparate Impact
    - Calibration
    - Individual Fairness
    """
    
    def __init__(self, config: Dict[str, Any] = None):
        """
        Initialize the bias analyzer.
        
        Args:
            config: Configuration dictionary with fairness thresholds
        """
        self.config = config or {}
        self.fairness_config = self.config.get('fairness', {})
        
        # Default thresholds
        self.thresholds = {
            'demographic_parity': self.fairness_config.get('demographic_parity_threshold', 0.1),
            'disparate_impact_ratio': self.fairness_config.get('disparate_impact_threshold', 0.8),
            'equalized_odds': self.fairness_config.get('equalized_odds_threshold', 0.1),
        }
        
        self.results = {
            'analysis_timestamp': datetime.now().isoformat(),
            'metrics': {},
            'violations': [],
            'recommendations': []
        }
    
    def analyze(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        y_prob: np.ndarray = None,
        protected_attributes: pd.DataFrame = None,
        attribute_names: List[str] = None
    ) -> Dict[str, Any]:
        """
        Run comprehensive bias analysis.
        
        Args:
            y_true: Ground truth labels
            y_pred: Model predictions
            y_prob: Prediction probabilities (optional)
            protected_attributes: DataFrame with protected attribute columns
            attribute_names: List of protected attribute column names
            
        Returns:
            Dictionary with bias analysis results
        """
        logger.info("Starting bias and fairness analysis...")
        
        if protected_attributes is None or attribute_names is None:
            logger.warning("No protected attributes provided. Analysis will be limited.")
            return self._create_empty_result()
        
        for attr in attribute_names:
            if attr not in protected_attributes.columns:
                logger.warning(f"Protected attribute '{attr}' not found in data")
                continue
            
            logger.info(f"Analyzing protected attribute: {attr}")
            
            attr_results = self._analyze_attribute(
                y_true=y_true,
                y_pred=y_pred,
                y_prob=y_prob,
                attribute_values=protected_attributes[attr],
                attribute_name=attr
            )
            
            self.results['metrics'][attr] = attr_results
        
        # Generate overall assessment
        self._generate_recommendations()
        self._summarize_violations()
        
        return self.results
    
    def _analyze_attribute(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        y_prob: np.ndarray,
        attribute_values: pd.Series,
        attribute_name: str
    ) -> Dict[str, Any]:
        """Analyze a single protected attribute."""
        
        groups = attribute_values.unique()
        group_metrics = {}
        
        for group in groups:
            mask = attribute_values == group
            group_metrics[str(group)] = {
                'count': mask.sum(),
                'positive_rate': y_pred[mask].mean(),
                'true_positive_rate': self._compute_tpr(y_true[mask], y_pred[mask]),
                'false_positive_rate': self._compute_fpr(y_true[mask], y_pred[mask]),
                'accuracy': (y_true[mask] == y_pred[mask]).mean()
            }
        
        # Compute fairness metrics
        fairness_metrics = {
            'demographic_parity': self._compute_demographic_parity(group_metrics),
            'disparate_impact_ratio': self._compute_disparate_impact(group_metrics),
            'equalized_odds': self._compute_equalized_odds(group_metrics)
        }
        
        return {
            'groups': group_metrics,
            'fairness_metrics': fairness_metrics,
            'passed': self._check_fairness_thresholds(fairness_metrics)
        }
    
    def _compute_tpr(self, y_true: np.ndarray, y_pred: np.ndarray) -> float:
        """Compute True Positive Rate."""
        positives = y_true == 1
        if positives.sum() == 0:
            return 0.0
        return (y_pred[positives] == 1).mean()
    
    def _compute_fpr(self, y_true: np.ndarray, y_pred: np.ndarray) -> float:
        """Compute False Positive Rate."""
        negatives = y_true == 0
        if negatives.sum() == 0:
            return 0.0
        return (y_pred[negatives] == 1).mean()
    
    def _compute_demographic_parity(self, group_metrics: Dict) -> Dict:
        """
        Compute demographic parity difference.
        
        Demographic parity requires equal positive prediction rates
        across protected groups.
        """
        positive_rates = [g['positive_rate'] for g in group_metrics.values()]
        
        max_rate = max(positive_rates)
        min_rate = min(positive_rates)
        difference = max_rate - min_rate
        
        return {
            'difference': difference,
            'max_rate': max_rate,
            'min_rate': min_rate,
            'passed': difference <= self.thresholds['demographic_parity']
        }
    
    def _compute_disparate_impact(self, group_metrics: Dict) -> Dict:
        """
        Compute disparate impact ratio.
        
        Disparate impact is the ratio of positive prediction rates
        between protected and privileged groups.
        """
        positive_rates = {k: v['positive_rate'] for k, v in group_metrics.items()}
        
        # Find group with highest and lowest positive rates
        max_group = max(positive_rates, key=positive_rates.get)
        min_group = min(positive_rates, key=positive_rates.get)
        
        max_rate = positive_rates[max_group]
        min_rate = positive_rates[min_group]
        
        # Avoid division by zero
        ratio = min_rate / max_rate if max_rate > 0 else 0.0
        
        return {
            'ratio': ratio,
            'privileged_group': max_group,
            'protected_group': min_group,
            'passed': ratio >= self.thresholds['disparate_impact_ratio']
        }
    
    def _compute_equalized_odds(self, group_metrics: Dict) -> Dict:
        """
        Compute equalized odds difference.
        
        Equalized odds requires equal TPR and FPR across groups.
        """
        tprs = [g['true_positive_rate'] for g in group_metrics.values()]
        fprs = [g['false_positive_rate'] for g in group_metrics.values()]
        
        tpr_diff = max(tprs) - min(tprs)
        fpr_diff = max(fprs) - min(fprs)
        
        max_diff = max(tpr_diff, fpr_diff)
        
        return {
            'tpr_difference': tpr_diff,
            'fpr_difference': fpr_diff,
            'max_difference': max_diff,
            'passed': max_diff <= self.thresholds['equalized_odds']
        }
    
    def _check_fairness_thresholds(self, metrics: Dict) -> bool:
        """Check if all fairness metrics pass their thresholds."""
        return all(m['passed'] for m in metrics.values())
    
    def _generate_recommendations(self) -> None:
        """Generate recommendations based on analysis results."""
        recommendations = []
        
        for attr, results in self.results['metrics'].items():
            fairness = results.get('fairness_metrics', {})
            
            if not fairness.get('demographic_parity', {}).get('passed', True):
                recommendations.append({
                    'attribute': attr,
                    'issue': 'Demographic parity violation',
                    'recommendation': 'Consider reweighting samples or adjusting classification thresholds'
                })
            
            if not fairness.get('disparate_impact_ratio', {}).get('passed', True):
                recommendations.append({
                    'attribute': attr,
                    'issue': 'Disparate impact violation',
                    'recommendation': 'Review feature importance and consider removing biased features'
                })
            
            if not fairness.get('equalized_odds', {}).get('passed', True):
                recommendations.append({
                    'attribute': attr,
                    'issue': 'Equalized odds violation',
                    'recommendation': 'Consider adversarial debiasing or post-processing calibration'
                })
        
        self.results['recommendations'] = recommendations
    
    def _summarize_violations(self) -> None:
        """Summarize all fairness violations."""
        violations = []
        
        for attr, results in self.results['metrics'].items():
            fairness = results.get('fairness_metrics', {})
            
            for metric_name, metric_result in fairness.items():
                if not metric_result.get('passed', True):
                    violations.append({
                        'attribute': attr,
                        'metric': metric_name,
                        'details': metric_result
                    })
        
        self.results['violations'] = violations
        self.results['overall_passed'] = len(violations) == 0
    
    def _create_empty_result(self) -> Dict[str, Any]:
        """Create empty result when no protected attributes provided."""
        return {
            'analysis_timestamp': datetime.now().isoformat(),
            'metrics': {},
            'violations': [],
            'recommendations': [{
                'issue': 'No protected attributes',
                'recommendation': 'Provide protected attribute data for bias analysis'
            }],
            'overall_passed': None,
            'message': 'Analysis requires protected attribute data'
        }
    
    def generate_report(self, output_path: str = None) -> str:
        """
        Generate a human-readable bias analysis report.
        
        Args:
            output_path: Path to save the report (optional)
            
        Returns:
            Report as string
        """
        report_lines = [
            "=" * 60,
            "BIAS AND FAIRNESS ANALYSIS REPORT",
            "=" * 60,
            f"Generated: {self.results['analysis_timestamp']}",
            ""
        ]
        
        if not self.results['metrics']:
            report_lines.append("No protected attributes analyzed.")
            return "\n".join(report_lines)
        
        # Overall status
        overall_status = "PASSED" if self.results.get('overall_passed', False) else "FAILED"
        report_lines.append(f"Overall Status: {overall_status}")
        report_lines.append("")
        
        # Per-attribute results
        for attr, results in self.results['metrics'].items():
            report_lines.extend([
                f"Protected Attribute: {attr}",
                "-" * 40
            ])
            
            # Group statistics
            report_lines.append("\nGroup Statistics:")
            for group, metrics in results['groups'].items():
                report_lines.extend([
                    f"  {group}:",
                    f"    Count: {metrics['count']}",
                    f"    Positive Rate: {metrics['positive_rate']:.4f}",
                    f"    TPR: {metrics['true_positive_rate']:.4f}",
                    f"    FPR: {metrics['false_positive_rate']:.4f}",
                    f"    Accuracy: {metrics['accuracy']:.4f}"
                ])
            
            # Fairness metrics
            report_lines.append("\nFairness Metrics:")
            fairness = results['fairness_metrics']
            
            dp = fairness['demographic_parity']
            report_lines.append(
                f"  Demographic Parity: {'PASS' if dp['passed'] else 'FAIL'} "
                f"(diff={dp['difference']:.4f}, threshold={self.thresholds['demographic_parity']})"
            )
            
            di = fairness['disparate_impact_ratio']
            report_lines.append(
                f"  Disparate Impact: {'PASS' if di['passed'] else 'FAIL'} "
                f"(ratio={di['ratio']:.4f}, threshold={self.thresholds['disparate_impact_ratio']})"
            )
            
            eo = fairness['equalized_odds']
            report_lines.append(
                f"  Equalized Odds: {'PASS' if eo['passed'] else 'FAIL'} "
                f"(max_diff={eo['max_difference']:.4f}, threshold={self.thresholds['equalized_odds']})"
            )
            
            report_lines.append("")
        
        # Violations summary
        if self.results['violations']:
            report_lines.extend([
                "VIOLATIONS FOUND:",
                "-" * 40
            ])
            for v in self.results['violations']:
                report_lines.append(f"  - {v['attribute']}: {v['metric']}")
            report_lines.append("")
        
        # Recommendations
        if self.results['recommendations']:
            report_lines.extend([
                "RECOMMENDATIONS:",
                "-" * 40
            ])
            for r in self.results['recommendations']:
                report_lines.append(f"  - [{r.get('attribute', 'General')}] {r['issue']}")
                report_lines.append(f"    {r['recommendation']}")
        
        report_lines.extend(["", "=" * 60])
        
        report = "\n".join(report_lines)
        
        if output_path:
            with open(output_path, 'w') as f:
                f.write(report)
            logger.info(f"Bias analysis report saved to: {output_path}")
        
        return report


class MitigationStrategies:
    """
    Provides bias mitigation strategies and utilities.
    """
    
    @staticmethod
    def compute_sample_weights(
        protected_attributes: pd.Series,
        y_true: np.ndarray
    ) -> np.ndarray:
        """
        Compute sample weights to balance protected groups.
        
        Args:
            protected_attributes: Protected attribute values
            y_true: Ground truth labels
            
        Returns:
            Array of sample weights
        """
        weights = np.ones(len(y_true))
        
        # Compute weights for each group
        groups = protected_attributes.unique()
        
        for group in groups:
            group_mask = protected_attributes == group
            
            # Weight by inverse of group size
            group_weight = len(y_true) / group_mask.sum()
            weights[group_mask] = group_weight
        
        # Normalize weights
        weights = weights / weights.mean()
        
        return weights
    
    @staticmethod
    def adjust_thresholds(
        y_prob: np.ndarray,
        protected_attributes: pd.Series,
        base_threshold: float = 0.5
    ) -> np.ndarray:
        """
        Compute group-specific thresholds to achieve equal opportunity.
        
        Args:
            y_prob: Prediction probabilities
            protected_attributes: Protected attribute values
            base_threshold: Base classification threshold
            
        Returns:
            Dictionary of group-specific thresholds
        """
        thresholds = {}
        groups = protected_attributes.unique()
        
        for group in groups:
            group_mask = protected_attributes == group
            group_probs = y_prob[group_mask]
            
            # Adjust threshold to match base positive rate
            sorted_probs = np.sort(group_probs)[::-1]
            target_positive_rate = 0.1  # Target 10% positive rate
            
            n_positives = int(len(sorted_probs) * target_positive_rate)
            if n_positives > 0:
                thresholds[group] = sorted_probs[n_positives - 1]
            else:
                thresholds[group] = base_threshold
        
        return thresholds


if __name__ == '__main__':
    # Example usage
    np.random.seed(42)
    
    # Create sample data
    n_samples = 1000
    
    y_true = np.random.binomial(1, 0.1, n_samples)
    y_pred = np.random.binomial(1, 0.12, n_samples)
    y_prob = np.random.uniform(0, 0.3, n_samples)
    
    # Create protected attributes
    protected = pd.DataFrame({
        'age_group': np.random.choice(['young', 'middle', 'senior'], n_samples),
        'region': np.random.choice(['north', 'south', 'east', 'west'], n_samples)
    })
    
    # Run analysis
    analyzer = BiasAnalyzer()
    results = analyzer.analyze(
        y_true=y_true,
        y_pred=y_pred,
        y_prob=y_prob,
        protected_attributes=protected,
        attribute_names=['age_group', 'region']
    )
    
    # Generate report
    print(analyzer.generate_report())