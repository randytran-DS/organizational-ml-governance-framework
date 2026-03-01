"""
Canary Deployment System
========================

Progressive rollout system for ML models with automated rollback.

Features:
- Gradual traffic shifting
- Automated performance monitoring
- Rollback triggers based on metrics
- Integration with A/B testing framework

Author: Randy Tran
"""

import logging
import json
import time
import math
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, Any, List, Optional, Callable
from enum import Enum
from dataclasses import dataclass, field, asdict

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


class CanaryStatus(str, Enum):
    """Canary deployment status."""
    PENDING = "pending"
    INITIALIZING = "initializing"
    RUNNING = "running"
    PROMOTING = "promoting"
    ROLLING_BACK = "rolling_back"
    COMPLETED = "completed"
    FAILED = "failed"
    PAUSED = "paused"


class RollbackTrigger(str, Enum):
    """Conditions that trigger automatic rollback."""
    ERROR_RATE = "error_rate"
    LATENCY_P99 = "latency_p99"
    ACCURACY_DROP = "accuracy_drop"
    DRIFT_DETECTED = "drift_detected"
    MANUAL = "manual"
    CUSTOM_METRIC = "custom_metric"


@dataclass
class CanaryMetrics:
    """Metrics collected during canary deployment."""
    timestamp: str
    canary_traffic_percent: float
    
    # Error metrics
    error_rate_canary: float = 0.0
    error_rate_baseline: float = 0.0
    
    # Latency metrics (in milliseconds)
    latency_p50_canary: float = 0.0
    latency_p99_canary: float = 0.0
    latency_p50_baseline: float = 0.0
    latency_p99_baseline: float = 0.0
    
    # Model performance metrics
    accuracy_canary: float = 0.0
    accuracy_baseline: float = 0.0
    precision_canary: float = 0.0
    precision_baseline: float = 0.0
    recall_canary: float = 0.0
    recall_baseline: float = 0.0
    
    # Traffic metrics
    requests_canary: int = 0
    requests_baseline: int = 0
    
    # Custom metrics
    custom_metrics: Dict[str, Dict[str, float]] = field(default_factory=dict)


@dataclass
class CanaryStage:
    """A stage in the canary deployment."""
    stage_number: int
    traffic_percent: float
    duration_minutes: int
    status: str = "pending"
    started_at: Optional[str] = None
    completed_at: Optional[str] = None
    metrics: List[Dict[str, Any]] = field(default_factory=list)
    passed: bool = False


@dataclass
class RollbackEvent:
    """Record of a rollback event."""
    timestamp: str
    trigger: str
    trigger_value: float
    threshold: float
    canary_traffic_percent: float
    message: str


class CanaryDeploymentManager:
    """
    Manages canary deployments for ML models.
    
    Provides progressive rollout with automated monitoring and rollback
    capabilities to safely deploy new model versions.
    """
    
    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.canary_config = config.get('canary', {})
        self.storage_path = Path(self.canary_config.get('storage_path', 'metadata/canary_deployments.json'))
        self.storage_path.parent.mkdir(parents=True, exist_ok=True)
        
        # Default thresholds
        self.default_thresholds = {
            'error_rate_increase': 0.05,  # 5% increase in error rate
            'latency_p99_increase': 0.20,  # 20% increase in P99 latency
            'accuracy_drop': 0.05,  # 5% drop in accuracy
            'min_sample_size': 100,  # Minimum requests before evaluation
        }
        self.thresholds = {**self.default_thresholds, **self.canary_config.get('thresholds', {})}
        
        # Default stages (progressive rollout)
        self.default_stages = [
            {'traffic_percent': 1.0, 'duration_minutes': 30},
            {'traffic_percent': 5.0, 'duration_minutes': 30},
            {'traffic_percent': 10.0, 'duration_minutes': 60},
            {'traffic_percent': 25.0, 'duration_minutes': 60},
            {'traffic_percent': 50.0, 'duration_minutes': 120},
            {'traffic_percent': 100.0, 'duration_minutes': 0},  # Final promotion
        ]
        
        self.deployments: Dict[str, Dict[str, Any]] = self._load_deployments()
        logger.info("CanaryDeploymentManager initialized")
    
    def _load_deployments(self) -> Dict[str, Dict[str, Any]]:
        """Load deployments from storage."""
        if self.storage_path.exists():
            with open(self.storage_path, 'r') as f:
                return json.load(f)
        return {}
    
    def _save_deployments(self):
        """Save deployments to storage."""
        with open(self.storage_path, 'w') as f:
            json.dump(self.deployments, f, indent=2, default=str)
        logger.info(f"Deployments saved to: {self.storage_path}")
    
    def create_deployment(
        self,
        deployment_id: str,
        baseline_model_id: str,
        canary_model_id: str,
        name: str = "",
        description: str = "",
        stages: List[Dict[str, Any]] = None,
        thresholds: Dict[str, float] = None,
        auto_rollback: bool = True,
        owner: str = "Randy Tran"
    ) -> Dict[str, Any]:
        """
        Create a new canary deployment.
        
        Args:
            deployment_id: Unique deployment identifier
            baseline_model_id: Current production model ID
            canary_model_id: New model to canary test
            name: Human-readable deployment name
            description: Deployment description
            stages: Custom rollout stages
            thresholds: Custom rollback thresholds
            auto_rollback: Enable automatic rollback
            owner: Deployment owner
        
        Returns:
            Created deployment configuration
        """
        if deployment_id in self.deployments:
            raise ValueError(f"Deployment {deployment_id} already exists")
        
        # Use custom stages or defaults
        rollout_stages = stages or self.default_stages
        deployment_thresholds = {**self.thresholds, **(thresholds or {})}
        
        # Create stage objects
        stage_objects = []
        for i, stage in enumerate(rollout_stages):
            stage_obj = asdict(CanaryStage(
                stage_number=i + 1,
                traffic_percent=stage['traffic_percent'],
                duration_minutes=stage['duration_minutes']
            ))
            stage_objects.append(stage_obj)
        
        deployment = {
            'deployment_id': deployment_id,
            'name': name or f"Canary: {canary_model_id}",
            'description': description,
            'baseline_model_id': baseline_model_id,
            'canary_model_id': canary_model_id,
            'status': CanaryStatus.PENDING.value,
            'current_stage': 0,
            'current_traffic_percent': 0.0,
            'stages': stage_objects,
            'thresholds': deployment_thresholds,
            'auto_rollback': auto_rollback,
            'owner': owner,
            'created_at': datetime.now().isoformat(),
            'started_at': None,
            'completed_at': None,
            'metrics_history': [],
            'rollback_events': [],
            'events': []
        }
        
        self.deployments[deployment_id] = deployment
        self._save_deployments()
        
        logger.info(f"Created canary deployment: {deployment_id}")
        return deployment
    
    def start_deployment(self, deployment_id: str) -> bool:
        """Start a canary deployment."""
        if deployment_id not in self.deployments:
            raise ValueError(f"Deployment {deployment_id} not found")
        
        deployment = self.deployments[deployment_id]
        if deployment['status'] != CanaryStatus.PENDING.value:
            raise ValueError(f"Cannot start deployment in {deployment['status']} status")
        
        deployment['status'] = CanaryStatus.INITIALIZING.value
        deployment['started_at'] = datetime.now().isoformat()
        deployment['events'].append({
            'event': 'started',
            'timestamp': datetime.now().isoformat()
        })
        
        # Start first stage
        self._advance_stage(deployment_id)
        
        self._save_deployments()
        logger.info(f"Started canary deployment: {deployment_id}")
        return True
    
    def _advance_stage(self, deployment_id: str) -> bool:
        """Advance to the next stage."""
        deployment = self.deployments[deployment_id]
        current_stage_idx = deployment['current_stage']
        stages = deployment['stages']
        
        # Complete current stage if exists
        if current_stage_idx > 0:
            stages[current_stage_idx - 1]['status'] = 'completed'
            stages[current_stage_idx - 1]['completed_at'] = datetime.now().isoformat()
            stages[current_stage_idx - 1]['passed'] = True
        
        # Check if all stages completed
        if current_stage_idx >= len(stages):
            return self._complete_deployment(deployment_id, success=True)
        
        # Start next stage
        next_stage = stages[current_stage_idx]
        next_stage['status'] = 'running'
        next_stage['started_at'] = datetime.now().isoformat()
        
        deployment['current_stage'] = current_stage_idx + 1
        deployment['current_traffic_percent'] = next_stage['traffic_percent']
        deployment['status'] = CanaryStatus.RUNNING.value
        
        deployment['events'].append({
            'event': 'stage_advanced',
            'timestamp': datetime.now().isoformat(),
            'stage': current_stage_idx + 1,
            'traffic_percent': next_stage['traffic_percent']
        })
        
        logger.info(f"Deployment {deployment_id} advanced to stage {current_stage_idx + 1}")
        return True
    
    def get_traffic_split(self, deployment_id: str) -> Dict[str, float]:
        """
        Get the current traffic split for a deployment.
        
        Returns:
            Dict with model IDs as keys and traffic percentages as values
        """
        if deployment_id not in self.deployments:
            raise ValueError(f"Deployment {deployment_id} not found")
        
        deployment = self.deployments[deployment_id]
        
        if deployment['status'] not in [CanaryStatus.RUNNING.value, CanaryStatus.PROMOTING.value]:
            # All traffic to baseline
            return {
                deployment['baseline_model_id']: 100.0,
                deployment['canary_model_id']: 0.0
            }
        
        canary_percent = deployment['current_traffic_percent']
        baseline_percent = 100.0 - canary_percent
        
        return {
            deployment['baseline_model_id']: baseline_percent,
            deployment['canary_model_id']: canary_percent
        }
    
    def get_model_for_request(self, deployment_id: str, request_id: str = None) -> str:
        """
        Get the model ID to serve a request.
        
        Uses consistent hashing if request_id is provided for reproducibility.
        """
        import random
        
        traffic_split = self.get_traffic_split(deployment_id)
        deployment = self.deployments[deployment_id]
        
        canary_percent = traffic_split[deployment['canary_model_id']]
        
        if request_id:
            # Consistent hashing
            hash_value = hash(str(request_id)) % 100
            if hash_value < canary_percent:
                return deployment['canary_model_id']
            return deployment['baseline_model_id']
        
        # Random assignment
        if random.random() * 100 < canary_percent:
            return deployment['canary_model_id']
        return deployment['baseline_model_id']
    
    def record_metrics(
        self,
        deployment_id: str,
        metrics: CanaryMetrics
    ) -> Dict[str, Any]:
        """
        Record metrics for the current stage.
        
        Args:
            deployment_id: Deployment identifier
            metrics: CanaryMetrics object with current metrics
        
        Returns:
            Evaluation result with rollback recommendation
        """
        if deployment_id not in self.deployments:
            raise ValueError(f"Deployment {deployment_id} not found")
        
        deployment = self.deployments[deployment_id]
        
        # Store metrics
        metrics_dict = asdict(metrics)
        deployment['metrics_history'].append(metrics_dict)
        
        # Evaluate for rollback
        evaluation = self._evaluate_metrics(deployment_id, metrics)
        
        # Auto-rollback if needed
        if evaluation['should_rollback'] and deployment['auto_rollback']:
            self.rollback_deployment(
                deployment_id,
                trigger=evaluation['trigger'],
                message=evaluation['message']
            )
        
        self._save_deployments()
        return evaluation
    
    def _evaluate_metrics(
        self,
        deployment_id: str,
        metrics: CanaryMetrics
    ) -> Dict[str, Any]:
        """Evaluate metrics against thresholds."""
        deployment = self.deployments[deployment_id]
        thresholds = deployment['thresholds']
        
        evaluation = {
            'should_rollback': False,
            'trigger': None,
            'message': None,
            'violations': []
        }
        
        # Check minimum sample size
        if metrics.requests_canary < thresholds.get('min_sample_size', 100):
            return evaluation
        
        # Check error rate increase
        if metrics.error_rate_baseline > 0:
            error_increase = (metrics.error_rate_canary - metrics.error_rate_baseline) / metrics.error_rate_baseline
            if error_increase > thresholds['error_rate_increase']:
                evaluation['violations'].append({
                    'metric': 'error_rate',
                    'increase': error_increase,
                    'threshold': thresholds['error_rate_increase']
                })
        
        # Check absolute error rate
        if metrics.error_rate_canary > thresholds.get('max_error_rate', 0.10):
            evaluation['violations'].append({
                'metric': 'error_rate_absolute',
                'value': metrics.error_rate_canary,
                'threshold': thresholds.get('max_error_rate', 0.10)
            })
        
        # Check latency increase
        if metrics.latency_p99_baseline > 0:
            latency_increase = (metrics.latency_p99_canary - metrics.latency_p99_baseline) / metrics.latency_p99_baseline
            if latency_increase > thresholds['latency_p99_increase']:
                evaluation['violations'].append({
                    'metric': 'latency_p99',
                    'increase': latency_increase,
                    'threshold': thresholds['latency_p99_increase']
                })
        
        # Check accuracy drop
        if metrics.accuracy_baseline > 0:
            accuracy_drop = metrics.accuracy_baseline - metrics.accuracy_canary
            if accuracy_drop > thresholds['accuracy_drop']:
                evaluation['violations'].append({
                    'metric': 'accuracy',
                    'drop': accuracy_drop,
                    'threshold': thresholds['accuracy_drop']
                })
        
        # Determine if rollback is needed
        if evaluation['violations']:
            evaluation['should_rollback'] = True
            evaluation['trigger'] = RollbackTrigger.ERROR_RATE.value  # Primary trigger
            evaluation['message'] = f"Metric violations detected: {evaluation['violations']}"
        
        return evaluation
    
    def check_stage_completion(self, deployment_id: str) -> Dict[str, Any]:
        """
        Check if current stage has completed its duration.
        
        Returns:
            Status dict with completion info
        """
        if deployment_id not in self.deployments:
            raise ValueError(f"Deployment {deployment_id} not found")
        
        deployment = self.deployments[deployment_id]
        
        if deployment['status'] != CanaryStatus.RUNNING.value:
            return {'completed': False, 'reason': 'not_running'}
        
        current_stage_idx = deployment['current_stage'] - 1
        if current_stage_idx < 0 or current_stage_idx >= len(deployment['stages']):
            return {'completed': False, 'reason': 'invalid_stage'}
        
        current_stage = deployment['stages'][current_stage_idx]
        
        # Check duration
        if current_stage['duration_minutes'] > 0:
            started_at = datetime.fromisoformat(current_stage['started_at'])
            elapsed = datetime.now() - started_at
            required = timedelta(minutes=current_stage['duration_minutes'])
            
            if elapsed < required:
                remaining = required - elapsed
                return {
                    'completed': False,
                    'reason': 'duration_not_met',
                    'remaining_seconds': remaining.total_seconds()
                }
        
        # Stage completed, advance
        self._advance_stage(deployment_id)
        self._save_deployments()
        
        return {
            'completed': True,
            'advanced_to_stage': deployment['current_stage']
        }
    
    def promote_canary(self, deployment_id: str) -> bool:
        """
        Manually promote canary to 100% traffic.
        """
        if deployment_id not in self.deployments:
            raise ValueError(f"Deployment {deployment_id} not found")
        
        deployment = self.deployments[deployment_id]
        
        if deployment['status'] != CanaryStatus.RUNNING.value:
            raise ValueError("Can only promote running deployments")
        
        deployment['status'] = CanaryStatus.PROMOTING.value
        deployment['current_traffic_percent'] = 100.0
        deployment['events'].append({
            'event': 'manual_promote',
            'timestamp': datetime.now().isoformat()
        })
        
        # Complete deployment
        self._complete_deployment(deployment_id, success=True)
        
        self._save_deployments()
        logger.info(f"Manually promoted canary deployment: {deployment_id}")
        return True
    
    def rollback_deployment(
        self,
        deployment_id: str,
        trigger: str = RollbackTrigger.MANUAL.value,
        message: str = "Manual rollback"
    ) -> bool:
        """
        Rollback a canary deployment.
        
        Args:
            deployment_id: Deployment identifier
            trigger: What triggered the rollback
            message: Rollback message
        
        Returns:
            True if rollback successful
        """
        if deployment_id not in self.deployments:
            raise ValueError(f"Deployment {deployment_id} not found")
        
        deployment = self.deployments[deployment_id]
        
        deployment['status'] = CanaryStatus.ROLLING_BACK.value
        deployment['current_traffic_percent'] = 0.0
        
        # Record rollback event
        rollback_event = asdict(RollbackEvent(
            timestamp=datetime.now().isoformat(),
            trigger=trigger,
            trigger_value=0.0,  # Would be populated with actual value
            threshold=0.0,
            canary_traffic_percent=deployment['current_traffic_percent'],
            message=message
        ))
        deployment['rollback_events'].append(rollback_event)
        
        deployment['events'].append({
            'event': 'rollback',
            'timestamp': datetime.now().isoformat(),
            'trigger': trigger,
            'message': message
        })
        
        # Complete as failed
        self._complete_deployment(deployment_id, success=False)
        
        self._save_deployments()
        logger.warning(f"Rolled back canary deployment: {deployment_id}. Reason: {message}")
        return True
    
    def _complete_deployment(self, deployment_id: str, success: bool) -> bool:
        """Complete a deployment."""
        deployment = self.deployments[deployment_id]
        
        deployment['status'] = CanaryStatus.COMPLETED.value if success else CanaryStatus.FAILED.value
        deployment['completed_at'] = datetime.now().isoformat()
        
        deployment['events'].append({
            'event': 'completed',
            'timestamp': datetime.now().isoformat(),
            'success': success
        })
        
        logger.info(f"Completed canary deployment: {deployment_id}, success={success}")
        return True
    
    def pause_deployment(self, deployment_id: str) -> bool:
        """Pause a running deployment."""
        if deployment_id not in self.deployments:
            raise ValueError(f"Deployment {deployment_id} not found")
        
        deployment = self.deployments[deployment_id]
        
        if deployment['status'] != CanaryStatus.RUNNING.value:
            raise ValueError("Can only pause running deployments")
        
        deployment['status'] = CanaryStatus.PAUSED.value
        deployment['events'].append({
            'event': 'paused',
            'timestamp': datetime.now().isoformat()
        })
        
        self._save_deployments()
        logger.info(f"Paused canary deployment: {deployment_id}")
        return True
    
    def resume_deployment(self, deployment_id: str) -> bool:
        """Resume a paused deployment."""
        if deployment_id not in self.deployments:
            raise ValueError(f"Deployment {deployment_id} not found")
        
        deployment = self.deployments[deployment_id]
        
        if deployment['status'] != CanaryStatus.PAUSED.value:
            raise ValueError("Can only resume paused deployments")
        
        deployment['status'] = CanaryStatus.RUNNING.value
        deployment['events'].append({
            'event': 'resumed',
            'timestamp': datetime.now().isoformat()
        })
        
        self._save_deployments()
        logger.info(f"Resumed canary deployment: {deployment_id}")
        return True
    
    def get_deployment(self, deployment_id: str) -> Optional[Dict[str, Any]]:
        """Get deployment by ID."""
        return self.deployments.get(deployment_id)
    
    def list_deployments(
        self,
        status: CanaryStatus = None,
        owner: str = None
    ) -> List[Dict[str, Any]]:
        """List deployments, optionally filtered."""
        deployments = list(self.deployments.values())
        
        if status:
            deployments = [d for d in deployments if d['status'] == status.value]
        if owner:
            deployments = [d for d in deployments if d['owner'] == owner]
        
        return sorted(deployments, key=lambda x: x['created_at'], reverse=True)
    
    def get_deployment_summary(self, deployment_id: str) -> Dict[str, Any]:
        """Get summary of a deployment."""
        deployment = self.get_deployment(deployment_id)
        if not deployment:
            return None
        
        return {
            'deployment_id': deployment['deployment_id'],
            'name': deployment['name'],
            'status': deployment['status'],
            'baseline_model': deployment['baseline_model_id'],
            'canary_model': deployment['canary_model_id'],
            'current_traffic_percent': deployment['current_traffic_percent'],
            'current_stage': deployment['current_stage'],
            'total_stages': len(deployment['stages']),
            'auto_rollback': deployment['auto_rollback'],
            'rollback_count': len(deployment['rollback_events']),
            'started_at': deployment['started_at'],
            'completed_at': deployment['completed_at']
        }
    
    def print_summary(self, deployment_id: str):
        """Print deployment summary."""
        summary = self.get_deployment_summary(deployment_id)
        if not summary:
            print(f"Deployment {deployment_id} not found")
            return
        
        deployment = self.deployments[deployment_id]
        
        print("\n" + "="*60)
        print(f"CANARY DEPLOYMENT: {summary['name']}")
        print("="*60)
        print(f"\nDeployment ID: {summary['deployment_id']}")
        print(f"Status: {summary['status']}")
        print(f"\nBaseline Model: {summary['baseline_model']}")
        print(f"Canary Model: {summary['canary_model']}")
        print(f"\nCurrent Traffic Split:")
        print(f"  Canary: {summary['current_traffic_percent']:.1f}%")
        print(f"  Baseline: {100 - summary['current_traffic_percent']:.1f}%")
        
        print(f"\nProgress: Stage {summary['current_stage']}/{summary['total_stages']}")
        for stage in deployment['stages']:
            status_icon = "✓" if stage['passed'] else ("→" if stage['status'] == 'running' else "○")
            print(f"  {status_icon} Stage {stage['stage_number']}: {stage['traffic_percent']:.1f}% for {stage['duration_minutes']}min")
        
        if deployment['rollback_events']:
            print(f"\nRollback Events: {len(deployment['rollback_events'])}")
            for event in deployment['rollback_events']:
                print(f"  - {event['timestamp']}: {event['trigger']} - {event['message']}")
        
        print("="*60)


def main():
    """Main entry point."""
    import yaml
    
    config_path = Path('configs/config.yaml')
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    
    # Initialize manager
    canary = CanaryDeploymentManager(config)
    
    # Create deployment
    canary.create_deployment(
        deployment_id='deploy-001',
        baseline_model_id='xgboost-v1',
        canary_model_id='xgboost-v2',
        name='XGBoost v2 Rollout',
        description='Progressive rollout of improved XGBoost model',
        owner='Randy Tran'
    )
    
    # Start deployment
    canary.start_deployment('deploy-001')
    
    # Simulate traffic and metrics
    for i in range(5):
        model = canary.get_model_for_request('deploy-001', request_id=f'req-{i}')
        print(f"Request {i}: Routed to {model}")
    
    # Record metrics
    metrics = CanaryMetrics(
        timestamp=datetime.now().isoformat(),
        canary_traffic_percent=1.0,
        error_rate_canary=0.01,
        error_rate_baseline=0.02,
        latency_p99_canary=150.0,
        latency_p99_baseline=180.0,
        accuracy_canary=0.95,
        accuracy_baseline=0.93,
        requests_canary=500,
        requests_baseline=49500
    )
    
    result = canary.record_metrics('deploy-001', metrics)
    print(f"\nMetrics evaluation: {result}")
    
    # Print summary
    canary.print_summary('deploy-001')


if __name__ == '__main__':
    main()