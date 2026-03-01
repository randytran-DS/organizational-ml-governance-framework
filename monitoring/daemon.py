"""
Monitoring Daemon Module
========================

Persistent monitoring daemon for continuous drift and performance monitoring.
Supports scheduled checks, alerting, and integration with external systems.

Author: Randy Tran
"""

import logging
import json
import time
import threading
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, Any, List, Optional, Callable
from dataclasses import dataclass, field
from enum import Enum
import smtplib
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart

logger = logging.getLogger(__name__)


class AlertSeverity(Enum):
    """Alert severity levels."""
    INFO = "info"
    WARNING = "warning"
    ERROR = "error"
    CRITICAL = "critical"


class CheckType(Enum):
    """Types of monitoring checks."""
    DRIFT = "drift"
    PERFORMANCE = "performance"
    HEALTH = "health"
    CUSTOM = "custom"


@dataclass
class Alert:
    """Alert representation."""
    alert_id: str
    check_type: CheckType
    severity: AlertSeverity
    model_id: str
    message: str
    details: Dict[str, Any]
    timestamp: datetime = field(default_factory=datetime.now)
    acknowledged: bool = False
    acknowledged_by: Optional[str] = None
    acknowledged_at: Optional[datetime] = None
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            'alert_id': self.alert_id,
            'check_type': self.check_type.value,
            'severity': self.severity.value,
            'model_id': self.model_id,
            'message': self.message,
            'details': self.details,
            'timestamp': self.timestamp.isoformat(),
            'acknowledged': self.acknowledged,
            'acknowledged_by': self.acknowledged_by,
            'acknowledged_at': self.acknowledged_at.isoformat() if self.acknowledged_at else None,
        }


@dataclass
class CheckResult:
    """Result of a monitoring check."""
    check_type: CheckType
    model_id: str
    status: str  # 'ok', 'warning', 'alert'
    message: str
    details: Dict[str, Any]
    timestamp: datetime = field(default_factory=datetime.now)
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            'check_type': self.check_type.value,
            'model_id': self.model_id,
            'status': self.status,
            'message': self.message,
            'details': self.details,
            'timestamp': self.timestamp.isoformat(),
        }


class Alerter:
    """Base class for alerting handlers."""
    
    def send_alert(self, alert: Alert) -> bool:
        """Send an alert. Returns True if successful."""
        raise NotImplementedError


class EmailAlerter(Alerter):
    """Email-based alerting."""
    
    def __init__(self, config: Dict[str, Any]):
        self.smtp_host = config.get('smtp_host', 'localhost')
        self.smtp_port = config.get('smtp_port', 587)
        self.smtp_user = config.get('smtp_user')
        self.smtp_password = config.get('smtp_password')
        self.from_address = config.get('from_address', 'alerts@mlgov.local')
        self.to_addresses = config.get('to_addresses', [])
        self.use_tls = config.get('use_tls', True)
    
    def send_alert(self, alert: Alert) -> bool:
        """Send alert via email."""
        if not self.to_addresses:
            logger.warning("No email recipients configured")
            return False
        
        try:
            msg = MIMEMultipart()
            msg['From'] = self.from_address
            msg['To'] = ', '.join(self.to_addresses)
            msg['Subject'] = f"[{alert.severity.value.upper()}] ML Governance Alert - {alert.model_id}"
            
            body = f"""
ML Governance Alert
===================

Alert ID: {alert.alert_id}
Model: {alert.model_id}
Severity: {alert.severity.value}
Type: {alert.check_type.value}
Time: {alert.timestamp}

Message:
{alert.message}

Details:
{json.dumps(alert.details, indent=2)}
"""
            msg.attach(MIMEText(body, 'plain'))
            
            with smtplib.SMTP(self.smtp_host, self.smtp_port) as server:
                if self.use_tls:
                    server.starttls()
                if self.smtp_user and self.smtp_password:
                    server.login(self.smtp_user, self.smtp_password)
                server.send_message(msg)
            
            logger.info(f"Alert email sent: {alert.alert_id}")
            return True
            
        except Exception as e:
            logger.error(f"Failed to send email alert: {e}")
            return False


class SlackAlerter(Alerter):
    """Slack webhook-based alerting."""
    
    def __init__(self, config: Dict[str, Any]):
        self.webhook_url = config.get('webhook_url')
        self.channel = config.get('channel', '#ml-alerts')
        self.username = config.get('username', 'ML Governance Bot')
    
    def send_alert(self, alert: Alert) -> bool:
        """Send alert to Slack."""
        if not self.webhook_url:
            logger.warning("Slack webhook URL not configured")
            return False
        
        try:
            import urllib.request
            
            color = {
                AlertSeverity.INFO: '#36a64f',
                AlertSeverity.WARNING: '#ffcc00',
                AlertSeverity.ERROR: '#ff6600',
                AlertSeverity.CRITICAL: '#ff0000',
            }.get(alert.severity, '#808080')
            
            payload = {
                'channel': self.channel,
                'username': self.username,
                'attachments': [{
                    'color': color,
                    'title': f'ML Governance Alert - {alert.model_id}',
                    'fields': [
                        {'title': 'Severity', 'value': alert.severity.value, 'short': True},
                        {'title': 'Type', 'value': alert.check_type.value, 'short': True},
                        {'title': 'Message', 'value': alert.message, 'short': False},
                    ],
                    'footer': alert.alert_id,
                    'ts': int(alert.timestamp.timestamp()),
                }]
            }
            
            data = json.dumps(payload).encode('utf-8')
            req = urllib.request.Request(
                self.webhook_url,
                data=data,
                headers={'Content-Type': 'application/json'}
            )
            
            with urllib.request.urlopen(req) as response:
                if response.status == 200:
                    logger.info(f"Slack alert sent: {alert.alert_id}")
                    return True
                else:
                    logger.error(f"Slack returned status {response.status}")
                    return False
                    
        except Exception as e:
            logger.error(f"Failed to send Slack alert: {e}")
            return False


class WebhookAlerter(Alerter):
    """Generic webhook alerting."""
    
    def __init__(self, config: Dict[str, Any]):
        self.webhook_url = config.get('webhook_url')
        self.headers = config.get('headers', {})
    
    def send_alert(self, alert: Alert) -> bool:
        """Send alert to webhook."""
        if not self.webhook_url:
            return False
        
        try:
            import urllib.request
            
            payload = alert.to_dict()
            data = json.dumps(payload).encode('utf-8')
            
            headers = {'Content-Type': 'application/json'}
            headers.update(self.headers)
            
            req = urllib.request.Request(self.webhook_url, data=data, headers=headers, method='POST')
            
            with urllib.request.urlopen(req) as response:
                return 200 <= response.status < 300
                
        except Exception as e:
            logger.error(f"Failed to send webhook alert: {e}")
            return False


class MonitoringDaemon:
    """
    Persistent monitoring daemon for ML models.
    
    Features:
    - Scheduled drift and performance checks
    - Multiple alerting channels
    - Configurable check intervals
    - Alert history and acknowledgment
    """
    
    def __init__(self, config: Dict[str, Any]):
        """Initialize MonitoringDaemon with configuration."""
        self.config = config
        daemon_config = config.get('monitoring', {}).get('daemon', {})
        
        self.check_interval = daemon_config.get('check_interval_seconds', 300)  # 5 minutes default
        self.alerts_path = Path(daemon_config.get('alerts_path', 'metadata/alerts.json'))
        self.history_path = Path(daemon_config.get('history_path', 'metadata/check_history.json'))
        
        # Ensure directories exist
        self.alerts_path.parent.mkdir(parents=True, exist_ok=True)
        
        # State
        self.alerts: List[Alert] = []
        self.check_history: List[CheckResult] = []
        self.alerters: List[Alerter] = []
        self.checks: Dict[str, Callable] = {}
        
        # Threading
        self._running = False
        self._thread: Optional[threading.Thread] = None
        self._stop_event = threading.Event()
        
        # Load existing data
        self._load_alerts()
        self._load_history()
        
        # Initialize alerters
        self._init_alerters(daemon_config)
        
        logger.info(f"MonitoringDaemon initialized with {self.check_interval}s interval")
    
    def _load_alerts(self) -> None:
        """Load existing alerts."""
        if self.alerts_path.exists():
            try:
                with open(self.alerts_path, 'r') as f:
                    data = json.load(f)
                
                for alert_data in data.get('alerts', []):
                    alert = Alert(
                        alert_id=alert_data['alert_id'],
                        check_type=CheckType(alert_data['check_type']),
                        severity=AlertSeverity(alert_data['severity']),
                        model_id=alert_data['model_id'],
                        message=alert_data['message'],
                        details=alert_data['details'],
                        timestamp=datetime.fromisoformat(alert_data['timestamp']),
                        acknowledged=alert_data.get('acknowledged', False),
                        acknowledged_by=alert_data.get('acknowledged_by'),
                        acknowledged_at=datetime.fromisoformat(alert_data['acknowledged_at']) if alert_data.get('acknowledged_at') else None,
                    )
                    self.alerts.append(alert)
                
                logger.info(f"Loaded {len(self.alerts)} alerts")
            except Exception as e:
                logger.error(f"Error loading alerts: {e}")
    
    def _save_alerts(self) -> None:
        """Save alerts to storage."""
        data = {
            'alerts': [alert.to_dict() for alert in self.alerts],
            'updated_at': datetime.now().isoformat(),
        }
        
        with open(self.alerts_path, 'w') as f:
            json.dump(data, f, indent=2, default=str)
    
    def _load_history(self) -> None:
        """Load check history."""
        if self.history_path.exists():
            try:
                with open(self.history_path, 'r') as f:
                    data = json.load(f)
                
                for result_data in data.get('history', []):
                    result = CheckResult(
                        check_type=CheckType(result_data['check_type']),
                        model_id=result_data['model_id'],
                        status=result_data['status'],
                        message=result_data['message'],
                        details=result_data['details'],
                        timestamp=datetime.fromisoformat(result_data['timestamp']),
                    )
                    self.check_history.append(result)
                
                logger.info(f"Loaded {len(self.check_history)} history records")
            except Exception as e:
                logger.error(f"Error loading history: {e}")
    
    def _save_history(self) -> None:
        """Save check history."""
        # Keep only last 1000 entries
        history_to_save = self.check_history[-1000:]
        
        data = {
            'history': [result.to_dict() for result in history_to_save],
            'updated_at': datetime.now().isoformat(),
        }
        
        with open(self.history_path, 'w') as f:
            json.dump(data, f, indent=2, default=str)
    
    def _init_alerters(self, config: Dict[str, Any]) -> None:
        """Initialize alerting handlers."""
        alerting_config = config.get('alerting', {})
        
        if alerting_config.get('email', {}).get('enabled'):
            self.alerters.append(EmailAlerter(alerting_config['email']))
        
        if alerting_config.get('slack', {}).get('enabled'):
            self.alerters.append(SlackAlerter(alerting_config['slack']))
        
        if alerting_config.get('webhook', {}).get('enabled'):
            self.alerters.append(WebhookAlerter(alerting_config['webhook']))
        
        logger.info(f"Initialized {len(self.alerters)} alerters")
    
    def register_check(self, name: str, check_func: Callable) -> None:
        """Register a custom check function."""
        self.checks[name] = check_func
        logger.info(f"Registered check: {name}")
    
    def _generate_alert_id(self) -> str:
        """Generate a unique alert ID."""
        import secrets
        return f"alert_{datetime.now().strftime('%Y%m%d%H%M%S')}_{secrets.token_hex(4)}"
    
    def create_alert(self, check_type: CheckType, severity: AlertSeverity, 
                     model_id: str, message: str, details: Dict = None) -> Alert:
        """Create and store a new alert."""
        alert = Alert(
            alert_id=self._generate_alert_id(),
            check_type=check_type,
            severity=severity,
            model_id=model_id,
            message=message,
            details=details or {},
        )
        
        self.alerts.append(alert)
        self._save_alerts()
        
        # Send alert through all alerters
        for alerter in self.alerters:
            try:
                alerter.send_alert(alert)
            except Exception as e:
                logger.error(f"Alerter {type(alerter).__name__} failed: {e}")
        
        logger.warning(f"Alert created: {alert.alert_id} - {message}")
        return alert
    
    def acknowledge_alert(self, alert_id: str, acknowledged_by: str) -> bool:
        """Acknowledge an alert."""
        for alert in self.alerts:
            if alert.alert_id == alert_id:
                alert.acknowledged = True
                alert.acknowledged_by = acknowledged_by
                alert.acknowledged_at = datetime.now()
                self._save_alerts()
                logger.info(f"Alert {alert_id} acknowledged by {acknowledged_by}")
                return True
        return False
    
    def get_active_alerts(self, model_id: str = None) -> List[Alert]:
        """Get unacknowledged alerts."""
        alerts = [a for a in self.alerts if not a.acknowledged]
        if model_id:
            alerts = [a for a in alerts if a.model_id == model_id]
        return alerts
    
    def log_check_result(self, result: CheckResult) -> None:
        """Log a check result to history."""
        self.check_history.append(result)
        self._save_history()
    
    def run_drift_check(self, model_id: str, reference_data: Any, current_data: Any) -> CheckResult:
        """Run drift detection check."""
        try:
            from monitoring.drift import DriftDetector
            
            detector = DriftDetector(self.config)
            drift_results = detector.detect_drift(reference_data, current_data)
            
            status = 'ok'
            message = 'No significant drift detected'
            
            if drift_results.get('overall_status') == 'alert':
                status = 'alert'
                message = 'Significant drift detected'
                
                self.create_alert(
                    check_type=CheckType.DRIFT,
                    severity=AlertSeverity.WARNING,
                    model_id=model_id,
                    message=message,
                    details=drift_results
                )
            elif drift_results.get('overall_status') == 'warning':
                status = 'warning'
                message = 'Minor drift detected'
            
            result = CheckResult(
                check_type=CheckType.DRIFT,
                model_id=model_id,
                status=status,
                message=message,
                details=drift_results
            )
            
            self.log_check_result(result)
            return result
            
        except Exception as e:
            logger.error(f"Drift check failed: {e}")
            return CheckResult(
                check_type=CheckType.DRIFT,
                model_id=model_id,
                status='error',
                message=f"Check failed: {str(e)}",
                details={'error': str(e)}
            )
    
    def run_performance_check(self, model_id: str, current_metrics: Dict[str, float]) -> CheckResult:
        """Run performance degradation check."""
        try:
            from monitoring.performance import PerformanceMonitor
            
            monitor = PerformanceMonitor(self.config)
            degradation = monitor.check_degradation(model_id, current_metrics)
            
            status = 'ok'
            message = 'Performance stable'
            
            if degradation.get('status') == 'alert':
                status = 'alert'
                message = f"Performance degraded by {degradation.get('degradation_pct', 0):.1f}%"
                
                self.create_alert(
                    check_type=CheckType.PERFORMANCE,
                    severity=AlertSeverity.ERROR,
                    model_id=model_id,
                    message=message,
                    details=degradation
                )
            elif degradation.get('status') == 'degraded':
                status = 'warning'
                message = f"Performance degradation detected: {degradation.get('degradation_pct', 0):.1f}%"
            
            result = CheckResult(
                check_type=CheckType.PERFORMANCE,
                model_id=model_id,
                status=status,
                message=message,
                details=degradation
            )
            
            self.log_check_result(result)
            return result
            
        except Exception as e:
            logger.error(f"Performance check failed: {e}")
            return CheckResult(
                check_type=CheckType.PERFORMANCE,
                model_id=model_id,
                status='error',
                message=f"Check failed: {str(e)}",
                details={'error': str(e)}
            )
    
    def _run_checks(self) -> None:
        """Run all registered checks."""
        logger.info("Running scheduled checks...")
        
        for name, check_func in self.checks.items():
            try:
                check_func()
            except Exception as e:
                logger.error(f"Check '{name}' failed: {e}")
    
    def _daemon_loop(self) -> None:
        """Main daemon loop."""
        logger.info("Monitoring daemon started")
        
        while not self._stop_event.is_set():
            try:
                self._run_checks()
            except Exception as e:
                logger.error(f"Error in daemon loop: {e}")
            
            # Wait for next interval or stop signal
            self._stop_event.wait(self.check_interval)
        
        logger.info("Monitoring daemon stopped")
    
    def start(self) -> None:
        """Start the monitoring daemon."""
        if self._running:
            logger.warning("Daemon is already running")
            return
        
        self._running = True
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._daemon_loop, daemon=True)
        self._thread.start()
        
        logger.info("Monitoring daemon started in background")
    
    def stop(self) -> None:
        """Stop the monitoring daemon."""
        if not self._running:
            return
        
        self._stop_event.set()
        if self._thread:
            self._thread.join(timeout=10)
        
        self._running = False
        logger.info("Monitoring daemon stopped")
    
    def is_running(self) -> bool:
        """Check if daemon is running."""
        return self._running
    
    def get_status(self) -> Dict[str, Any]:
        """Get daemon status."""
        return {
            'running': self._running,
            'check_interval': self.check_interval,
            'registered_checks': list(self.checks.keys()),
            'total_alerts': len(self.alerts),
            'active_alerts': len(self.get_active_alerts()),
            'history_size': len(self.check_history),
            'alerters': [type(a).__name__ for a in self.alerters],
        }
    
    def run_once(self) -> None:
        """Run checks once without starting daemon."""
        self._run_checks()


def main():
    """Demo usage of MonitoringDaemon."""
    import tempfile
    
    with tempfile.TemporaryDirectory() as tmpdir:
        config = {
            'monitoring': {
                'daemon': {
                    'check_interval_seconds': 60,
                    'alerts_path': f'{tmpdir}/alerts.json',
                    'history_path': f'{tmpdir}/history.json',
                    'alerting': {
                        'email': {'enabled': False},
                        'slack': {'enabled': False},
                        'webhook': {'enabled': False},
                    }
                }
            }
        }
        
        daemon = MonitoringDaemon(config)
        
        # Register a custom check
        def custom_health_check():
            logger.info("Running health check...")
            # Simulate check
            result = CheckResult(
                check_type=CheckType.HEALTH,
                model_id='v1.0.0',
                status='ok',
                message='Model is healthy',
                details={'latency_ms': 50}
            )
            daemon.log_check_result(result)
        
        daemon.register_check('health_check', custom_health_check)
        
        # Run once
        daemon.run_once()
        
        # Create a test alert
        daemon.create_alert(
            check_type=CheckType.DRIFT,
            severity=AlertSeverity.WARNING,
            model_id='v1.0.0',
            message='Data drift detected in feature "amount"',
            details={'feature': 'amount', 'psi': 0.15}
        )
        
        # Print status
        print(json.dumps(daemon.get_status(), indent=2))
        
        # Print active alerts
        for alert in daemon.get_active_alerts():
            print(f"Alert: {alert.alert_id} - {alert.message}")


if __name__ == '__main__':
    logging.basicConfig(level=logging.INFO)
    main()
</task_progress>
</write_to_file>