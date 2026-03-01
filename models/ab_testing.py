"""
A/B Testing Framework
=====================

Statistical A/B testing for model comparison and deployment decisions.

Features:
- Traffic splitting strategies
- Statistical significance testing
- Multi-armed bandit support
- Experiment tracking and analytics

Author: Randy Tran
"""

import logging
import json
import math
import random
from datetime import datetime
from pathlib import Path
from typing import Dict, Any, List, Optional, Tuple, Callable
from enum import Enum
from dataclasses import dataclass, field, asdict
from scipy import stats
import numpy as np

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


class ExperimentStatus(str, Enum):
    """Experiment status enumeration."""
    DRAFT = "draft"
    RUNNING = "running"
    PAUSED = "paused"
    COMPLETED = "completed"
    CANCELLED = "cancelled"


class TrafficSplitStrategy(str, Enum):
    """Traffic splitting strategies."""
    FIXED = "fixed"  # Fixed percentage split
    EPSILON_GREEDY = "epsilon_greedy"  # Epsilon-greedy bandit
    THOMPSON = "thompson"  # Thompson sampling
    UC_B = "upper_confidence_bound"  # UCB1 algorithm


@dataclass
class ModelVariant:
    """Represents a model variant in an A/B test."""
    model_id: str
    name: str
    traffic_percentage: float = 50.0
    total_predictions: int = 0
    total_conversions: int = 0  # Successful outcomes
    sum_rewards: float = 0.0
    sum_squared_rewards: float = 0.0
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    @property
    def conversion_rate(self) -> float:
        """Calculate conversion rate."""
        if self.total_predictions == 0:
            return 0.0
        return self.total_conversions / self.total_predictions
    
    @property
    def mean_reward(self) -> float:
        """Calculate mean reward."""
        if self.total_predictions == 0:
            return 0.0
        return self.sum_rewards / self.total_predictions
    
    @property
    def reward_variance(self) -> float:
        """Calculate reward variance."""
        if self.total_predictions < 2:
            return 0.0
        mean = self.mean_reward
        return (self.sum_squared_rewards / self.total_predictions) - (mean ** 2)
    
    @property
    def reward_std(self) -> float:
        """Calculate reward standard deviation."""
        return math.sqrt(max(0, self.reward_variance))


@dataclass
class ExperimentResult:
    """Results of an A/B test experiment."""
    experiment_id: str
    variant_a: str
    variant_b: str
    metric_name: str
    variant_a_value: float
    variant_b_value: float
    relative_lift: float
    absolute_lift: float
    p_value: float
    confidence_level: float
    is_significant: bool
    effect_size: float
    sample_size: int
    test_statistic: float
    test_method: str
    timestamp: str = field(default_factory=lambda: datetime.now().isoformat())


class ABTestingFramework:
    """
    A/B Testing Framework for ML model comparison.
    
    Supports multiple traffic splitting strategies and statistical tests
    for determining model performance differences.
    """
    
    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.ab_config = config.get('ab_testing', {})
        self.storage_path = Path(self.ab_config.get('storage_path', 'metadata/ab_experiments.json'))
        self.storage_path.parent.mkdir(parents=True, exist_ok=True)
        
        self.default_significance_level = self.ab_config.get('significance_level', 0.05)
        self.default_power = self.ab_config.get('power', 0.80)
        self.min_sample_size = self.ab_config.get('min_sample_size', 100)
        
        self.experiments: Dict[str, Dict[str, Any]] = self._load_experiments()
        logger.info("ABTestingFramework initialized")
    
    def _load_experiments(self) -> Dict[str, Dict[str, Any]]:
        """Load experiments from storage."""
        if self.storage_path.exists():
            with open(self.storage_path, 'r') as f:
                return json.load(f)
        return {}
    
    def _save_experiments(self):
        """Save experiments to storage."""
        with open(self.storage_path, 'w') as f:
            json.dump(self.experiments, f, indent=2, default=str)
        logger.info(f"Experiments saved to: {self.storage_path}")
    
    def create_experiment(
        self,
        experiment_id: str,
        name: str,
        variants: List[Dict[str, Any]],
        description: str = "",
        traffic_strategy: TrafficSplitStrategy = TrafficSplitStrategy.FIXED,
        target_metric: str = "conversion_rate",
        significance_level: float = None,
        owner: str = "Randy Tran"
    ) -> Dict[str, Any]:
        """
        Create a new A/B testing experiment.
        
        Args:
            experiment_id: Unique experiment identifier
            name: Human-readable experiment name
            variants: List of variant configurations
            description: Experiment description
            traffic_strategy: Traffic splitting strategy
            target_metric: Primary metric to optimize
            significance_level: Statistical significance threshold
            owner: Experiment owner
        
        Returns:
            Created experiment configuration
        """
        if experiment_id in self.experiments:
            raise ValueError(f"Experiment {experiment_id} already exists")
        
        # Validate and normalize traffic percentages
        total_traffic = sum(v.get('traffic_percentage', 0) for v in variants)
        if abs(total_traffic - 100) > 0.01 and traffic_strategy == TrafficSplitStrategy.FIXED:
            # Normalize to 100%
            for v in variants:
                v['traffic_percentage'] = (v.get('traffic_percentage', 0) / total_traffic) * 100
        
        # Create variant objects
        variant_objects = {}
        for v in variants:
            variant = ModelVariant(
                model_id=v['model_id'],
                name=v.get('name', v['model_id']),
                traffic_percentage=v.get('traffic_percentage', 50.0),
                metadata=v.get('metadata', {})
            )
            variant_objects[v['model_id']] = asdict(variant)
        
        experiment = {
            'experiment_id': experiment_id,
            'name': name,
            'description': description,
            'status': ExperimentStatus.DRAFT.value,
            'variants': variant_objects,
            'traffic_strategy': traffic_strategy.value,
            'target_metric': target_metric,
            'significance_level': significance_level or self.default_significance_level,
            'owner': owner,
            'created_at': datetime.now().isoformat(),
            'started_at': None,
            'completed_at': None,
            'results': None,
            'events': []
        }
        
        self.experiments[experiment_id] = experiment
        self._save_experiments()
        
        logger.info(f"Created experiment: {experiment_id}")
        return experiment
    
    def start_experiment(self, experiment_id: str) -> bool:
        """Start an experiment."""
        if experiment_id not in self.experiments:
            raise ValueError(f"Experiment {experiment_id} not found")
        
        experiment = self.experiments[experiment_id]
        if experiment['status'] not in [ExperimentStatus.DRAFT.value, ExperimentStatus.PAUSED.value]:
            raise ValueError(f"Cannot start experiment in {experiment['status']} status")
        
        experiment['status'] = ExperimentStatus.RUNNING.value
        experiment['started_at'] = datetime.now().isoformat()
        experiment['events'].append({
            'event': 'started',
            'timestamp': datetime.now().isoformat()
        })
        
        self._save_experiments()
        logger.info(f"Started experiment: {experiment_id}")
        return True
    
    def pause_experiment(self, experiment_id: str) -> bool:
        """Pause a running experiment."""
        if experiment_id not in self.experiments:
            raise ValueError(f"Experiment {experiment_id} not found")
        
        experiment = self.experiments[experiment_id]
        if experiment['status'] != ExperimentStatus.RUNNING.value:
            raise ValueError("Can only pause running experiments")
        
        experiment['status'] = ExperimentStatus.PAUSED.value
        experiment['events'].append({
            'event': 'paused',
            'timestamp': datetime.now().isoformat()
        })
        
        self._save_experiments()
        logger.info(f"Paused experiment: {experiment_id}")
        return True
    
    def get_variant(
        self,
        experiment_id: str,
        user_id: str = None,
        features: Dict[str, Any] = None
    ) -> str:
        """
        Get the variant to serve for a request.
        
        Uses the configured traffic splitting strategy to determine
        which variant to serve.
        
        Args:
            experiment_id: Experiment identifier
            user_id: Optional user identifier for consistent routing
            features: Optional features for contextual bandits
        
        Returns:
            Model ID of the selected variant
        """
        if experiment_id not in self.experiments:
            raise ValueError(f"Experiment {experiment_id} not found")
        
        experiment = self.experiments[experiment_id]
        if experiment['status'] != ExperimentStatus.RUNNING.value:
            # Return control variant if not running
            return list(experiment['variants'].keys())[0]
        
        strategy = TrafficSplitStrategy(experiment['traffic_strategy'])
        variants = experiment['variants']
        variant_list = list(variants.values())
        
        if strategy == TrafficSplitStrategy.FIXED:
            return self._fixed_split(variant_list, user_id)
        elif strategy == TrafficSplitStrategy.EPSILON_GREEDY:
            return self._epsilon_greedy_split(variant_list, user_id)
        elif strategy == TrafficSplitStrategy.THOMPSON:
            return self._thompson_sampling_split(variant_list)
        elif strategy == TrafficSplitStrategy.UC_B:
            return self._ucb_split(variant_list)
        else:
            return self._fixed_split(variant_list, user_id)
    
    def _fixed_split(self, variants: List[Dict], user_id: str = None) -> str:
        """Fixed percentage traffic split."""
        if user_id:
            # Consistent hashing for user_id
            hash_value = hash(str(user_id)) % 100
            cumulative = 0
            for v in variants:
                cumulative += v['traffic_percentage']
                if hash_value < cumulative:
                    return v['model_id']
        
        # Random assignment
        r = random.random() * 100
        cumulative = 0
        for v in variants:
            cumulative += v['traffic_percentage']
            if r < cumulative:
                return v['model_id']
        
        return variants[0]['model_id']
    
    def _epsilon_greedy_split(self, variants: List[Dict], user_id: str = None, epsilon: float = 0.1) -> str:
        """Epsilon-greedy multi-armed bandit."""
        # With probability epsilon, explore randomly
        if random.random() < epsilon:
            return random.choice(variants)['model_id']
        
        # Otherwise, exploit the best variant
        best_variant = max(variants, key=lambda v: v.get('mean_reward', 0))
        return best_variant['model_id']
    
    def _thompson_sampling_split(self, variants: List[Dict]) -> str:
        """Thompson sampling for exploration-exploitation."""
        samples = []
        for v in variants:
            alpha = v.get('total_conversions', 0) + 1
            beta = v.get('total_predictions', 0) - v.get('total_conversions', 0) + 1
            sample = np.random.beta(alpha, beta)
            samples.append((v['model_id'], sample))
        
        return max(samples, key=lambda x: x[1])[0]
    
    def _ucb_split(self, variants: List[Dict]) -> str:
        """Upper Confidence Bound (UCB1) algorithm."""
        total_count = sum(v.get('total_predictions', 0) for v in variants)
        
        if total_count == 0:
            return random.choice(variants)['model_id']
        
        ucb_values = []
        for v in variants:
            n = v.get('total_predictions', 0)
            if n == 0:
                return v['model_id']  # Play unexplored arm
            
            mean = v.get('mean_reward', 0)
            ucb = mean + math.sqrt(2 * math.log(total_count) / n)
            ucb_values.append((v['model_id'], ucb))
        
        return max(ucb_values, key=lambda x: x[1])[0]
    
    def record_outcome(
        self,
        experiment_id: str,
        model_id: str,
        prediction: Any = None,
        reward: float = None,
        converted: bool = None
    ) -> bool:
        """
        Record an outcome for a variant.
        
        Args:
            experiment_id: Experiment identifier
            model_id: Variant model ID
            prediction: The prediction made (for logging)
            reward: Numerical reward value
            converted: Boolean conversion flag
        
        Returns:
            True if recorded successfully
        """
        if experiment_id not in self.experiments:
            raise ValueError(f"Experiment {experiment_id} not found")
        
        experiment = self.experiments[experiment_id]
        if model_id not in experiment['variants']:
            raise ValueError(f"Variant {model_id} not in experiment")
        
        variant = experiment['variants'][model_id]
        variant['total_predictions'] += 1
        
        if converted is not None and converted:
            variant['total_conversions'] += 1
        
        if reward is not None:
            variant['sum_rewards'] += reward
            variant['sum_squared_rewards'] += reward ** 2
        
        self._save_experiments()
        return True
    
    def analyze_experiment(
        self,
        experiment_id: str,
        method: str = "two_proportions"
    ) -> ExperimentResult:
        """
        Analyze experiment results for statistical significance.
        
        Args:
            experiment_id: Experiment identifier
            method: Statistical test method
        
        Returns:
            Experiment result with statistical analysis
        """
        if experiment_id not in self.experiments:
            raise ValueError(f"Experiment {experiment_id} not found")
        
        experiment = self.experiments[experiment_id]
        variants = list(experiment['variants'].values())
        
        if len(variants) != 2:
            raise ValueError("Analysis currently supports only 2-variant experiments")
        
        variant_a, variant_b = variants[0], variants[1]
        significance_level = experiment['significance_level']
        
        # Calculate metrics
        rate_a = variant_a['conversion_rate']
        rate_b = variant_b['conversion_rate']
        n_a = variant_a['total_predictions']
        n_b = variant_b['total_predictions']
        conv_a = variant_a['total_conversions']
        conv_b = variant_b['total_conversions']
        
        if n_a < self.min_sample_size or n_b < self.min_sample_size:
            logger.warning(f"Sample size below minimum ({self.min_sample_size})")
        
        # Two-proportion z-test
        if method == "two_proportions":
            # Pooled proportion
            p_pooled = (conv_a + conv_b) / (n_a + n_b) if (n_a + n_b) > 0 else 0
            
            # Standard error
            se = math.sqrt(p_pooled * (1 - p_pooled) * (1/n_a + 1/n_b)) if p_pooled > 0 else 0
            
            # Z-statistic
            z_score = (rate_b - rate_a) / se if se > 0 else 0
            
            # Two-tailed p-value
            p_value = 2 * (1 - stats.norm.cdf(abs(z_score)))
            
            # Effect size (Cohen's h)
            effect_size = 2 * (math.asin(math.sqrt(rate_b)) - math.asin(math.sqrt(rate_a)))
            
            test_statistic = z_score
            test_method = "two_proportion_z_test"
        
        # Chi-square test
        elif method == "chi_square":
            observed = np.array([
                [conv_a, n_a - conv_a],
                [conv_b, n_b - conv_b]
            ])
            chi2, p_value, dof, expected = stats.chi2_contingency(observed)
            
            effect_size = math.sqrt(chi2 / (n_a + n_b))
            test_statistic = chi2
            test_method = "chi_square_test"
        
        else:
            raise ValueError(f"Unknown method: {method}")
        
        # Calculate lifts
        absolute_lift = rate_b - rate_a
        relative_lift = (rate_b - rate_a) / rate_a if rate_a > 0 else 0
        
        # Determine significance
        is_significant = p_value < significance_level
        confidence_level = 1 - significance_level
        
        result = ExperimentResult(
            experiment_id=experiment_id,
            variant_a=variant_a['model_id'],
            variant_b=variant_b['model_id'],
            metric_name=experiment['target_metric'],
            variant_a_value=rate_a,
            variant_b_value=rate_b,
            relative_lift=relative_lift,
            absolute_lift=absolute_lift,
            p_value=p_value,
            confidence_level=confidence_level,
            is_significant=is_significant,
            effect_size=effect_size,
            sample_size=n_a + n_b,
            test_statistic=test_statistic,
            test_method=test_method
        )
        
        return result
    
    def complete_experiment(
        self,
        experiment_id: str,
        winner_model_id: str = None
    ) -> Dict[str, Any]:
        """
        Complete an experiment and optionally declare a winner.
        
        Args:
            experiment_id: Experiment identifier
            winner_model_id: Optional winning variant
        
        Returns:
            Completed experiment with results
        """
        if experiment_id not in self.experiments:
            raise ValueError(f"Experiment {experiment_id} not found")
        
        experiment = self.experiments[experiment_id]
        
        # Run final analysis
        try:
            result = self.analyze_experiment(experiment_id)
            experiment['results'] = asdict(result)
            
            # Auto-determine winner if not specified
            if winner_model_id is None and result.is_significant:
                winner_model_id = result.variant_b if result.relative_lift > 0 else result.variant_a
        except Exception as e:
            logger.warning(f"Could not analyze experiment: {e}")
            experiment['results'] = {'error': str(e)}
        
        experiment['status'] = ExperimentStatus.COMPLETED.value
        experiment['completed_at'] = datetime.now().isoformat()
        experiment['winner'] = winner_model_id
        experiment['events'].append({
            'event': 'completed',
            'timestamp': datetime.now().isoformat(),
            'winner': winner_model_id
        })
        
        self._save_experiments()
        logger.info(f"Completed experiment: {experiment_id}, winner: {winner_model_id}")
        return experiment
    
    def get_experiment(self, experiment_id: str) -> Optional[Dict[str, Any]]:
        """Get experiment by ID."""
        return self.experiments.get(experiment_id)
    
    def list_experiments(
        self,
        status: ExperimentStatus = None,
        owner: str = None
    ) -> List[Dict[str, Any]]:
        """List experiments, optionally filtered."""
        experiments = list(self.experiments.values())
        
        if status:
            experiments = [e for e in experiments if e['status'] == status.value]
        if owner:
            experiments = [e for e in experiments if e['owner'] == owner]
        
        return sorted(experiments, key=lambda x: x['created_at'], reverse=True)
    
    def calculate_required_sample_size(
        self,
        baseline_rate: float,
        minimum_detectable_effect: float,
        significance_level: float = None,
        power: float = None
    ) -> int:
        """
        Calculate required sample size for detecting an effect.
        
        Args:
            baseline_rate: Expected baseline conversion rate
            minimum_detectable_effect: Minimum relative effect to detect
            significance_level: Type I error rate
            power: Statistical power (1 - Type II error rate)
        
        Returns:
            Required sample size per variant
        """
        alpha = significance_level or self.default_significance_level
        beta = 1 - (power or self.default_power)
        
        # Expected treatment rate
        treatment_rate = baseline_rate * (1 + minimum_detectable_effect)
        
        # Z-scores for alpha and beta
        z_alpha = stats.norm.ppf(1 - alpha/2)
        z_beta = stats.norm.ppf(1 - beta)
        
        # Sample size formula for two proportions
        pooled_prob = (baseline_rate + treatment_rate) / 2
        n = (
            (z_alpha * math.sqrt(2 * pooled_prob * (1 - pooled_prob)) +
             z_beta * math.sqrt(baseline_rate * (1 - baseline_rate) +
                               treatment_rate * (1 - treatment_rate))) ** 2
        ) / ((treatment_rate - baseline_rate) ** 2)
        
        return math.ceil(n)
    
    def get_experiment_summary(self, experiment_id: str) -> Dict[str, Any]:
        """Get summary statistics for an experiment."""
        experiment = self.get_experiment(experiment_id)
        if not experiment:
            return None
        
        variants = experiment['variants']
        summary = {
            'experiment_id': experiment_id,
            'name': experiment['name'],
            'status': experiment['status'],
            'variants': []
        }
        
        for model_id, variant in variants.items():
            summary['variants'].append({
                'model_id': model_id,
                'name': variant['name'],
                'traffic_percentage': variant['traffic_percentage'],
                'total_predictions': variant['total_predictions'],
                'conversion_rate': variant['conversion_rate'],
                'mean_reward': variant['mean_reward']
            })
        
        if experiment['results']:
            summary['results'] = experiment['results']
        
        return summary
    
    def print_summary(self, experiment_id: str):
        """Print experiment summary."""
        summary = self.get_experiment_summary(experiment_id)
        if not summary:
            print(f"Experiment {experiment_id} not found")
            return
        
        print("\n" + "="*60)
        print(f"A/B TEST EXPERIMENT: {summary['name']}")
        print("="*60)
        print(f"\nExperiment ID: {summary['experiment_id']}")
        print(f"Status: {summary['status']}")
        
        print("\nVariants:")
        for v in summary['variants']:
            print(f"  {v['name']} ({v['model_id']}):")
            print(f"    Traffic: {v['traffic_percentage']:.1f}%")
            print(f"    Predictions: {v['total_predictions']}")
            print(f"    Conversion Rate: {v['conversion_rate']:.4f}")
            print(f"    Mean Reward: {v['mean_reward']:.4f}")
        
        if 'results' in summary and summary['results']:
            r = summary['results']
            print("\nResults:")
            print(f"  {r['variant_a']} vs {r['variant_b']}")
            print(f"  Relative Lift: {r['relative_lift']*100:.2f}%")
            print(f"  P-value: {r['p_value']:.4f}")
            print(f"  Significant: {r['is_significant']} (at {r['confidence_level']*100:.0f}% confidence)")
        
        print("="*60)


def main():
    """Main entry point."""
    import yaml
    
    config_path = Path('configs/config.yaml')
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    
    # Initialize framework
    ab = ABTestingFramework(config)
    
    # Create experiment
    ab.create_experiment(
        experiment_id='exp-001',
        name='XGBoost vs Random Forest',
        variants=[
            {'model_id': 'xgboost-v1', 'name': 'XGBoost', 'traffic_percentage': 50},
            {'model_id': 'rf-v1', 'name': 'Random Forest', 'traffic_percentage': 50}
        ],
        description='Compare fraud detection models',
        traffic_strategy=TrafficSplitStrategy.FIXED,
        owner='Randy Tran'
    )
    
    # Start experiment
    ab.start_experiment('exp-001')
    
    # Simulate traffic
    for i in range(1000):
        variant = ab.get_variant('exp-001', user_id=f'user-{i}')
        # Simulate outcomes
        converted = random.random() < (0.12 if variant == 'xgboost-v1' else 0.10)
        reward = random.gauss(0.85 if variant == 'xgboost-v1' else 0.80, 0.1)
        ab.record_outcome('exp-001', variant, converted=converted, reward=reward)
    
    # Analyze and complete
    result = ab.analyze_experiment('exp-001')
    print(f"\nAnalysis Result:")
    print(f"  Relative Lift: {result.relative_lift*100:.2f}%")
    print(f"  P-value: {result.p_value:.4f}")
    print(f"  Significant: {result.is_significant}")
    
    ab.complete_experiment('exp-001')
    ab.print_summary('exp-001')


if __name__ == '__main__':
    main()