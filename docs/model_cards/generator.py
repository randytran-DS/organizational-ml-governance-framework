"""
Model Cards Automation Module
=============================

Automated generation of model cards from model metadata, training data,
and evaluation results.

Features:
- Automatic model card generation from registry data
- Fairness analysis integration
- Performance metrics extraction
- Markdown rendering and export
- Version tracking

Author: Randy Tran
"""

import logging
import json
from datetime import datetime
from pathlib import Path
from typing import Dict, Any, List, Optional
from dataclasses import dataclass, field

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


@dataclass
class ModelCardSection:
    """Represents a section in the model card."""
    title: str
    content: str
    level: int = 2  # Markdown header level


class ModelCardGenerator:
    """
    Automated model card generator.
    
    Generates comprehensive model cards from model metadata,
    training configurations, and evaluation results.
    """
    
    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.mc_config = config.get('model_cards', {})
        self.output_path = Path(self.mc_config.get('output_path', 'docs/model_cards/'))
        self.output_path.mkdir(parents=True, exist_ok=True)
        
        self.template_path = Path('docs/model_cards/template.md')
        
        logger.info("ModelCardGenerator initialized")
    
    def generate_model_card(
        self,
        model_metadata: Dict[str, Any],
        training_config: Dict[str, Any] = None,
        evaluation_results: Dict[str, Any] = None,
        fairness_results: Dict[str, Any] = None,
        data_info: Dict[str, Any] = None,
        deployment_info: Dict[str, Any] = None,
        custom_sections: List[Dict[str, Any]] = None,
        owner: str = "Randy Tran"
    ) -> str:
        """
        Generate a complete model card.
        
        Args:
            model_metadata: Model registry metadata
            training_config: Training configuration
            evaluation_results: Evaluation metrics and results
            fairness_results: Fairness/bias analysis results
            data_info: Training data information
            deployment_info: Deployment configuration
            custom_sections: Additional custom sections
            owner: Model owner name
        
        Returns:
            Generated model card as markdown string
        """
        logger.info(f"Generating model card for: {model_metadata.get('model_id', 'unknown')}")
        
        sections = []
        
        # Header
        sections.append(self._generate_header(model_metadata))
        
        # Model Details
        sections.append(self._generate_model_details(model_metadata, owner))
        
        # Intended Use
        sections.append(self._generate_intended_use(model_metadata, training_config))
        
        # Training Data
        if data_info:
            sections.append(self._generate_training_data_section(data_info, training_config))
        
        # Evaluation Data
        if evaluation_results and 'test_data' in evaluation_results:
            sections.append(self._generate_evaluation_data_section(evaluation_results))
        
        # Performance Metrics
        if evaluation_results:
            sections.append(self._generate_performance_section(evaluation_results))
        
        # Fairness and Bias
        if fairness_results:
            sections.append(self._generate_fairness_section(fairness_results))
        
        # Limitations
        sections.append(self._generate_limitations_section(model_metadata, evaluation_results))
        
        # Ethical Considerations
        sections.append(self._generate_ethical_section(model_metadata))
        
        # Deployment Information
        if deployment_info:
            sections.append(self._generate_deployment_section(deployment_info))
        
        # Model Lineage
        sections.append(self._generate_lineage_section(model_metadata, training_config))
        
        # Approval and Governance
        sections.append(self._generate_approval_section(model_metadata))
        
        # Version History
        sections.append(self._generate_version_history(model_metadata))
        
        # Contact Information
        sections.append(self._generate_contact_section(owner))
        
        # Custom Sections
        if custom_sections:
            for section in custom_sections:
                sections.append(self._generate_custom_section(section))
        
        # Footer
        sections.append(self._generate_footer())
        
        # Combine all sections
        model_card = "\n\n".join(sections)
        
        return model_card
    
    def _generate_header(self, metadata: Dict[str, Any]) -> str:
        """Generate model card header."""
        model_name = metadata.get('algorithm', 'Unknown Model')
        model_id = metadata.get('model_id', 'unknown')
        return f"# Model Card: {model_name} ({model_id})"
    
    def _generate_model_details(self, metadata: Dict[str, Any], owner: str) -> str:
        """Generate model details section."""
        section = ModelCardSection(
            title="Model Details",
            content=""
        )
        
        basic_info = f"""
### Basic Information
- **Model ID:** {metadata.get('model_id', 'N/A')}
- **Algorithm:** {metadata.get('algorithm', 'N/A')}
- **Version:** {metadata.get('model_id', 'v1.0.0')}
- **Owner:** {owner}
- **Last Updated:** {datetime.now().strftime('%Y-%m-%d')}
- **Status:** {metadata.get('status', 'development')}

### Model Type
- **Task:** Classification
- **Problem Type:** Binary Classification
- **Use Case:** {metadata.get('use_case', 'General ML prediction')}
"""
        
        return f"## {section.title}\n{basic_info}"
    
    def _generate_intended_use(self, metadata: Dict[str, Any], training_config: Dict[str, Any]) -> str:
        """Generate intended use section."""
        use_case = metadata.get('use_case', 'ML prediction task')
        
        content = f"""
### Primary Use Cases
- **Intended Use:** This model is designed for {use_case}
- **Primary Users:** Data Science Team, Business Analysts
- **Out-of-Scope Uses:** 
  - Automated decision-making without human oversight
  - Use on significantly different data distributions
  - Real-time streaming applications without proper infrastructure

### Example Use Cases
```
This model is designed for {use_case}. It should be used as a decision 
support tool, not as the sole basis for automated decisions. Always 
validate predictions with domain experts for high-stakes decisions.
```
"""
        return f"## Intended Use\n{content}"
    
    def _generate_training_data_section(self, data_info: Dict[str, Any], training_config: Dict[str, Any]) -> str:
        """Generate training data section."""
        features = data_info.get('features', [])
        feature_table = self._generate_feature_table(features)
        
        content = f"""
### Data Sources
- **Source:** {data_info.get('source', 'Internal database')}
- **Time Period:** {data_info.get('time_period', 'N/A')}
- **Number of Samples:** {data_info.get('n_samples', 'N/A'):,}
- **Feature Count:** {len(features)}

### Data Composition
{feature_table}

### Data Preprocessing
- **Missing Value Handling:** {training_config.get('imputation', 'Median imputation for numeric') if training_config else 'N/A'}
- **Categorical Encoding:** {training_config.get('encoding', 'Target encoding') if training_config else 'N/A'}
- **Scaling:** {training_config.get('scaling', 'Standard scaler') if training_config else 'N/A'}
- **Feature Selection:** {training_config.get('feature_selection', 'Mutual information') if training_config else 'N/A'}
"""
        return f"## Training Data\n{content}"
    
    def _generate_feature_table(self, features: List[Dict[str, Any]]) -> str:
        """Generate feature table markdown."""
        if not features:
            return "| Feature | Type | Description | Source |\n|---------|------|-------------|--------|\n| (No features documented) | - | - | - |"
        
        table = "| Feature | Type | Description | Source |\n|---------|------|-------------|--------|\n"
        for f in features[:10]:  # Limit to 10 features
            table += f"| {f.get('name', 'N/A')} | {f.get('type', 'N/A')} | {f.get('description', 'N/A')} | {f.get('source', 'N/A')} |\n"
        
        if len(features) > 10:
            table += f"| ... | ... | ({len(features) - 10} more features) | ... |\n"
        
        return table
    
    def _generate_evaluation_data_section(self, evaluation_results: Dict[str, Any]) -> str:
        """Generate evaluation data section."""
        test_data = evaluation_results.get('test_data', {})
        
        content = f"""
### Test Set Composition
- **Split Method:** {test_data.get('split_method', 'Stratified 80/20 split')}
- **Test Set Size:** {test_data.get('test_size', 'N/A'):,}
- **Class Distribution:** {test_data.get('class_distribution', 'N/A')}

### Data Quality
- **Quality Score:** {test_data.get('quality_score', 'N/A')}
- **Known Issues:** {test_data.get('known_issues', 'None documented')}
"""
        return f"## Evaluation Data\n{content}"
    
    def _generate_performance_section(self, evaluation_results: Dict[str, Any]) -> str:
        """Generate performance metrics section."""
        metrics = evaluation_results.get('metrics', {})
        
        # Generate metrics table
        metrics_table = "| Metric | Value | Threshold | Status |\n|--------|-------|-----------|--------|\n"
        
        metric_thresholds = {
            'roc_auc': 0.85,
            'f1': 0.80,
            'precision': 0.75,
            'recall': 0.80,
            'accuracy': 0.80
        }
        
        for metric, threshold in metric_thresholds.items():
            value = metrics.get(metric)
            if value is not None:
                status = "✅ Pass" if value >= threshold else "❌ Fail"
                metrics_table += f"| {metric.upper()} | {value:.4f} | ≥ {threshold} | {status} |\n"
        
        # Cross-validation results
        cv_results = evaluation_results.get('cross_validation', {})
        cv_section = ""
        if cv_results:
            cv_section = f"""
### Cross-Validation Results
- **Method:** {cv_results.get('method', '5-Fold Stratified CV')}
- **Mean AUC:** {cv_results.get('mean_auc', 'N/A'):.4f} ± {cv_results.get('std_auc', 'N/A'):.4f}
- **Mean F1:** {cv_results.get('mean_f1', 'N/A'):.4f} ± {cv_results.get('std_f1', 'N/A'):.4f}
"""
        
        # Segment performance
        segment_results = evaluation_results.get('segment_performance', [])
        segment_table = ""
        if segment_results:
            segment_table = "\n### Performance by Segment\n"
            segment_table += "| Segment | Samples | Precision | Recall | F1 |\n|---------|---------|-----------|--------|-----|\n"
            for seg in segment_results:
                segment_table += f"| {seg.get('segment', 'N/A')} | {seg.get('samples', 'N/A'):,} | {seg.get('precision', 'N/A'):.2f} | {seg.get('recall', 'N/A'):.2f} | {seg.get('f1', 'N/A'):.2f} |\n"
        
        content = f"""
### Primary Metrics
{metrics_table}
{cv_section}
{segment_table}
"""
        return f"## Performance Metrics\n{content}"
    
    def _generate_fairness_section(self, fairness_results: Dict[str, Any]) -> str:
        """Generate fairness and bias section."""
        protected_attrs = fairness_results.get('protected_attributes', [])
        metrics = fairness_results.get('metrics', {})
        limitations = fairness_results.get('limitations', [])
        
        # Protected attributes checklist
        attr_list = ["Age groups", "Gender", "Geographic region", "Income level"]
        attrs_checked = "\n".join([f"- [{'x' if a in protected_attrs else ' '}] {a}" for a in attr_list])
        
        # Fairness metrics table
        metrics_table = "| Metric | Value | Threshold | Status |\n|--------|-------|-----------|--------|\n"
        
        fairness_thresholds = {
            'demographic_parity': 0.10,
            'equalized_odds': 0.10,
            'disparate_impact_ratio': 0.80
        }
        
        for metric, threshold in fairness_thresholds.items():
            value = metrics.get(metric)
            if value is not None:
                if metric == 'disparate_impact_ratio':
                    status = "✅ Pass" if value >= threshold else "❌ Fail"
                else:
                    status = "✅ Pass" if value <= threshold else "❌ Fail"
                metrics_table += f"| {metric.replace('_', ' ').title()} | {value:.4f} | {'≥' if metric == 'disparate_impact_ratio' else '≤'} {threshold} | {status} |\n"
        
        # Known limitations
        limitations_list = "\n".join([f"- {l}" for l in limitations]) if limitations else "- No specific limitations documented"
        
        content = f"""
### Protected Attributes Analyzed
{attrs_checked}

### Fairness Metrics
{metrics_table}

### Known Limitations
{limitations_list}
"""
        return f"## Fairness and Bias Analysis\n{content}"
    
    def _generate_limitations_section(self, metadata: Dict[str, Any], evaluation_results: Dict[str, Any]) -> str:
        """Generate limitations section."""
        content = """
### Technical Limitations
1. Model trained on historical data may not capture emerging patterns
2. Performance may degrade on out-of-distribution samples
3. Requires regular retraining to maintain performance

### Data Limitations
1. Training data may have temporal biases
2. Some segments may be underrepresented
3. Data quality depends on upstream systems

### Operational Limitations
1. Model requires adequate compute resources for inference
2. Latency constraints may apply for real-time use cases
3. Monitoring and alerting must be properly configured
"""
        return f"## Limitations and Caveats\n{content}"
    
    def _generate_ethical_section(self, metadata: Dict[str, Any]) -> str:
        """Generate ethical considerations section."""
        content = """
### Potential Risks
- **False Positives:** May incorrectly flag legitimate cases, causing customer friction
- **False Negatives:** May miss actual cases, leading to undetected issues
- **Privacy:** Predictions should be handled according to data protection policies

### Mitigation Strategies
- Human-in-the-loop review for high-stakes decisions
- Regular bias audits and fairness monitoring
- Clear escalation paths for edge cases
- Regular model retraining and validation
"""
        return f"## Ethical Considerations\n{content}"
    
    def _generate_deployment_section(self, deployment_info: Dict[str, Any]) -> str:
        """Generate deployment information section."""
        content = f"""
### Deployment Requirements
- **Python Version:** {deployment_info.get('python_version', '3.9+')}
- **Dependencies:** {', '.join(deployment_info.get('dependencies', ['scikit-learn', 'pandas', 'numpy']))}
- **Memory Requirements:** {deployment_info.get('memory_requirements', '2GB RAM')}
- **Latency Requirements:** {deployment_info.get('latency_requirements', '< 100ms p99')}

### Monitoring Configuration
- **Drift Detection:** {deployment_info.get('drift_detection', 'Enabled')}
- **Performance Monitoring:** {deployment_info.get('performance_monitoring', 'Daily')}
- **Alert Thresholds:**
  - AUC degradation > 5%: Warning
  - AUC degradation > 10%: Critical

### Rollback Plan
1. Trigger rollback alert when critical threshold exceeded
2. Revert to previous stable model version
3. Investigate root cause and document findings
4. Implement fixes and re-validate before redeployment
"""
        return f"## Deployment Information\n{content}"
    
    def _generate_lineage_section(self, metadata: Dict[str, Any], training_config: Dict[str, Any]) -> str:
        """Generate model lineage section."""
        hyperparams = metadata.get('hyperparameters', {})
        
        hyperparams_yaml = "```yaml\n"
        hyperparams_yaml += f"algorithm: {metadata.get('algorithm', 'Unknown')}\n"
        hyperparams_yaml += "hyperparameters:\n"
        for key, value in hyperparams.items():
            hyperparams_yaml += f"  {key}: {value}\n"
        hyperparams_yaml += "```"
        
        content = f"""
### Training Configuration
{hyperparams_yaml}

### Feature Engineering Pipeline
1. Missing value imputation (median/mode)
2. Outlier handling (IQR clipping)
3. Categorical encoding (target encoding)
4. Feature scaling (standard scaler)

### Related Artifacts
- **Training Script:** `models/train.py`
- **Feature Pipeline:** `features/build_features.py`
- **Config File:** `configs/config.yaml`
- **Model Artifact:** `models/artifacts/{metadata.get('model_id', 'unknown')}.pkl`
"""
        return f"## Model Lineage\n{content}"
    
    def _generate_approval_section(self, metadata: Dict[str, Any]) -> str:
        """Generate approval and governance section."""
        status_history = metadata.get('status_history', [])
        
        approval_table = "| Stage | Approver | Date | Comments |\n|-------|----------|------|----------|\n"
        
        for event in status_history:
            approval_table += f"| {event.get('status', 'N/A')} | {event.get('actor', 'N/A')} | {event.get('timestamp', 'N/A')[:10]} | Status transition |\n"
        
        content = f"""
### Model Approval
{approval_table}

### Compliance Checklist
- [{'x' if metadata.get('data_lineage') else ' '}] Data lineage documented
- [{'x' if metadata.get('bias_analysis') else ' '}] Bias analysis completed
- [{'x' if metadata.get('security_review') else ' '}] Security review passed
- [{'x' if metadata.get('performance_benchmarks') else ' '}] Performance benchmarks met
- [{'x' if metadata.get('monitoring_configured') else ' '}] Monitoring configured
- [{'x' if metadata.get('rollback_plan') else ' '}] Rollback plan documented
"""
        return f"## Approval and Governance\n{content}"
    
    def _generate_version_history(self, metadata: Dict[str, Any]) -> str:
        """Generate version history section."""
        owner = metadata.get('owner', 'Randy Tran')
        model_id = metadata.get('model_id', 'v1.0.0')
        today = datetime.now().strftime('%Y-%m-%d')
        
        content = f"""
| Version | Date | Changes | Author |
|---------|------|---------|--------|
| {model_id} | {today} | Initial release | {owner} |
"""
        return f"## Version History\n{content}"
    
    def _generate_contact_section(self, owner: str) -> str:
        """Generate contact information section."""
        content = f"""
- **Model Owner:** {owner}
- **Technical Contact:** Data Science Team
- **Business Owner:** Product Team
"""
        return f"## Contact Information\n{content}"
    
    def _generate_custom_section(self, section: Dict[str, Any]) -> str:
        """Generate a custom section."""
        title = section.get('title', 'Custom Section')
        content = section.get('content', '')
        return f"## {title}\n\n{content}"
    
    def _generate_footer(self) -> str:
        """Generate model card footer."""
        today = datetime.now().strftime('%Y-%m-%d')
        return f"\n---\n\n*This model card was automatically generated by the ML Governance Framework on {today}*"
    
    def save_model_card(
        self,
        model_id: str,
        model_card: str,
        format: str = "md"
    ) -> Path:
        """
        Save model card to file.
        
        Args:
            model_id: Model identifier
            model_card: Model card content
            format: Output format (md, txt)
        
        Returns:
            Path to saved file
        """
        filename = f"{model_id}_model_card.{format}"
        filepath = self.output_path / filename
        
        with open(filepath, 'w') as f:
            f.write(model_card)
        
        logger.info(f"Model card saved to: {filepath}")
        return filepath
    
    def generate_from_registry(
        self,
        model_id: str,
        registry,  # ModelRegistry instance
        evaluation_results: Dict[str, Any] = None,
        fairness_results: Dict[str, Any] = None
    ) -> str:
        """
        Generate model card from registry data.
        
        Args:
            model_id: Model identifier
            registry: ModelRegistry instance
            evaluation_results: Optional evaluation results
            fairness_results: Optional fairness results
        
        Returns:
            Generated model card
        """
        model_metadata = registry.get_model(model_id)
        if not model_metadata:
            raise ValueError(f"Model {model_id} not found in registry")
        
        # Prepare data info from metadata
        data_info = {
            'source': 'Training dataset',
            'n_samples': model_metadata.get('training_samples', 'N/A'),
            'features': [{'name': f, 'type': 'numeric', 'description': '', 'source': 'training data'} 
                        for f in model_metadata.get('features', [])]
        }
        
        # Prepare deployment info
        deployment_info = {
            'python_version': '3.9+',
            'memory_requirements': '2GB RAM',
            'latency_requirements': '< 100ms p99',
            'drift_detection': 'Enabled',
            'performance_monitoring': 'Daily'
        }
        
        # Generate model card
        model_card = self.generate_model_card(
            model_metadata=model_metadata,
            training_config={'imputation': 'Median', 'encoding': 'Target encoding'},
            evaluation_results=evaluation_results,
            fairness_results=fairness_results,
            data_info=data_info,
            deployment_info=deployment_info,
            owner=model_metadata.get('owner', 'Randy Tran')
        )
        
        # Save to file
        self.save_model_card(model_id, model_card)
        
        return model_card


def main():
    """Main entry point."""
    import yaml
    
    config_path = Path('configs/config.yaml')
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    
    # Initialize generator
    generator = ModelCardGenerator(config)
    
    # Sample model metadata
    model_metadata = {
        'model_id': 'v1.0.0',
        'algorithm': 'XGBoost',
        'status': 'production',
        'owner': 'Randy Tran',
        'features': ['amount', 'hour', 'customer_age', 'account_age_days'],
        'metrics': {'roc_auc': 0.95, 'f1': 0.87, 'precision': 0.85, 'recall': 0.89},
        'hyperparameters': {'n_estimators': 100, 'max_depth': 6, 'learning_rate': 0.1},
        'status_history': [
            {'status': 'development', 'actor': 'Randy Tran', 'timestamp': '2026-02-28T10:00:00'},
            {'status': 'production', 'actor': 'Lead DS', 'timestamp': '2026-02-28T15:00:00'}
        ]
    }
    
    evaluation_results = {
        'metrics': {'roc_auc': 0.95, 'f1': 0.87, 'precision': 0.85, 'recall': 0.89, 'accuracy': 0.92},
        'cross_validation': {
            'method': '5-Fold Stratified CV',
            'mean_auc': 0.94,
            'std_auc': 0.02,
            'mean_f1': 0.86,
            'std_f1': 0.03
        },
        'test_data': {
            'split_method': 'Stratified 80/20 split',
            'test_size': 2000,
            'class_distribution': '90% negative, 10% positive'
        }
    }
    
    fairness_results = {
        'protected_attributes': ['age_groups', 'gender'],
        'metrics': {
            'demographic_parity': 0.05,
            'equalized_odds': 0.08,
            'disparate_impact_ratio': 0.92
        },
        'limitations': ['Model may underperform on new customer segments']
    }
    
    data_info = {
        'source': 'Internal transaction database',
        'time_period': 'Jan 2025 - Dec 2025',
        'n_samples': 100000,
        'features': [
            {'name': 'amount', 'type': 'numeric', 'description': 'Transaction amount', 'source': 'Transaction log'},
            {'name': 'hour', 'type': 'numeric', 'description': 'Hour of day', 'source': 'Timestamp'},
            {'name': 'customer_age', 'type': 'numeric', 'description': 'Customer age', 'source': 'Profile'},
        ]
    }
    
    # Generate model card
    model_card = generator.generate_model_card(
        model_metadata=model_metadata,
        evaluation_results=evaluation_results,
        fairness_results=fairness_results,
        data_info=data_info,
        owner='Randy Tran'
    )
    
    # Save
    generator.save_model_card('v1.0.0', model_card)
    
    print("Model card generated successfully!")
    print(f"Output: docs/model_cards/v1.0.0_model_card.md")


if __name__ == '__main__':
    main()