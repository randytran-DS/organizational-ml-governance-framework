"""
Approval Notification Service
==============================

Multi-channel notification system for approval workflows.
Supports email, Slack, webhooks, and in-app notifications.

Author: Randy Tran
"""

import logging
import os
import smtplib
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart
from abc import ABC, abstractmethod
from typing import List, Optional, Dict, Any
from datetime import datetime
from dataclasses import dataclass, field
from enum import Enum
import json
import asyncio

import httpx

logger = logging.getLogger(__name__)


class NotificationChannel(str, Enum):
    """Available notification channels."""
    EMAIL = "email"
    SLACK = "slack"
    WEBHOOK = "webhook"
    IN_APP = "in_app"


class NotificationPriority(str, Enum):
    """Notification priority levels."""
    LOW = "low"
    NORMAL = "normal"
    HIGH = "high"
    URGENT = "urgent"


@dataclass
class Notification:
    """Notification data structure."""
    channel: NotificationChannel
    subject: str
    body: str
    recipients: List[str]
    priority: NotificationPriority = NotificationPriority.NORMAL
    metadata: Dict[str, Any] = field(default_factory=dict)
    template_name: Optional[str] = None
    created_at: datetime = field(default_factory=datetime.utcnow)
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            'channel': self.channel.value,
            'subject': self.subject,
            'body': self.body,
            'recipients': self.recipients,
            'priority': self.priority.value,
            'metadata': self.metadata,
            'template_name': self.template_name,
            'created_at': self.created_at.isoformat()
        }


class NotificationSender(ABC):
    """Abstract base class for notification senders."""
    
    @abstractmethod
    async def send(self, notification: Notification) -> bool:
        """Send notification. Returns True if successful."""
        pass
    
    @abstractmethod
    def is_configured(self) -> bool:
        """Check if the sender is properly configured."""
        pass


class EmailSender(NotificationSender):
    """Email notification sender using SMTP."""
    
    def __init__(
        self,
        smtp_host: str = "localhost",
        smtp_port: int = 587,
        smtp_user: Optional[str] = None,
        smtp_password: Optional[str] = None,
        from_address: str = "noreply@ml-governance.local",
        use_tls: bool = True
    ):
        self.smtp_host = smtp_host
        self.smtp_port = smtp_port
        self.smtp_user = smtp_user
        self.smtp_password = smtp_password
        self.from_address = from_address
        self.use_tls = use_tls
    
    def is_configured(self) -> bool:
        return bool(self.smtp_host and self.smtp_host != "localhost")
    
    async def send(self, notification: Notification) -> bool:
        """Send email notification."""
        if not self.is_configured():
            logger.warning("Email sender not configured")
            return False
        
        try:
            msg = MIMEMultipart('alternative')
            msg['Subject'] = notification.subject
            msg['From'] = self.from_address
            msg['To'] = ', '.join(notification.recipients)
            
            # Add plain text and HTML versions
            text_part = MIMEText(notification.body, 'plain')
            html_part = MIMEText(self._format_html(notification), 'html')
            msg.attach(text_part)
            msg.attach(html_part)
            
            # Send email in thread pool to avoid blocking
            loop = asyncio.get_event_loop()
            await loop.run_in_executor(None, self._send_email, msg, notification.recipients)
            
            logger.info(f"Email sent to {notification.recipients}")
            return True
            
        except Exception as e:
            logger.error(f"Failed to send email: {e}")
            return False
    
    def _send_email(self, msg: MIMEMultipart, recipients: List[str]):
        """Synchronous email sending."""
        with smtplib.SMTP(self.smtp_host, self.smtp_port) as server:
            if self.use_tls:
                server.starttls()
            if self.smtp_user and self.smtp_password:
                server.login(self.smtp_user, self.smtp_password)
            server.sendmail(self.from_address, recipients, msg.as_string())
    
    def _format_html(self, notification: Notification) -> str:
        """Format notification as HTML email."""
        priority_colors = {
            NotificationPriority.LOW: '#6c757d',
            NotificationPriority.NORMAL: '#007bff',
            NotificationPriority.HIGH: '#ffc107',
            NotificationPriority.URGENT: '#dc3545'
        }
        
        color = priority_colors.get(notification.priority, '#007bff')
        
        html = f"""
        <!DOCTYPE html>
        <html>
        <head>
            <style>
                body {{ font-family: Arial, sans-serif; line-height: 1.6; color: #333; }}
                .container {{ max-width: 600px; margin: 0 auto; padding: 20px; }}
                .header {{ background-color: {color}; color: white; padding: 20px; text-align: center; }}
                .content {{ background-color: #f9f9f9; padding: 20px; }}
                .metadata {{ background-color: #e9ecef; padding: 10px; margin-top: 20px; border-radius: 5px; }}
                .footer {{ text-align: center; padding: 20px; color: #6c757d; font-size: 12px; }}
            </style>
        </head>
        <body>
            <div class="container">
                <div class="header">
                    <h2>{notification.subject}</h2>
                </div>
                <div class="content">
                    {notification.body.replace(chr(10), '<br>')}
                </div>
                <div class="metadata">
                    <strong>Priority:</strong> {notification.priority.value.upper()}<br>
                    <strong>Time:</strong> {notification.created_at.strftime('%Y-%m-%d %H:%M:%S UTC')}
                </div>
                <div class="footer">
                    <p>This is an automated message from the ML Governance Framework.</p>
                </div>
            </div>
        </body>
        </html>
        """
        return html


class SlackSender(NotificationSender):
    """Slack notification sender using webhooks."""
    
    def __init__(self, webhook_url: Optional[str] = None, channel: Optional[str] = None):
        self.webhook_url = webhook_url or os.environ.get('SLACK_WEBHOOK_URL')
        self.channel = channel
    
    def is_configured(self) -> bool:
        return bool(self.webhook_url)
    
    async def send(self, notification: Notification) -> bool:
        """Send Slack notification."""
        if not self.is_configured():
            logger.warning("Slack sender not configured")
            return False
        
        try:
            # Build Slack message
            payload = self._build_slack_payload(notification)
            
            async with httpx.AsyncClient() as client:
                response = await client.post(
                    self.webhook_url,
                    json=payload,
                    headers={'Content-Type': 'application/json'}
                )
                
                if response.status_code == 200:
                    logger.info(f"Slack notification sent: {notification.subject}")
                    return True
                else:
                    logger.error(f"Slack notification failed: {response.text}")
                    return False
                    
        except Exception as e:
            logger.error(f"Failed to send Slack notification: {e}")
            return False
    
    def _build_slack_payload(self, notification: Notification) -> Dict[str, Any]:
        """Build Slack message payload."""
        priority_colors = {
            NotificationPriority.LOW: '#6c757d',
            NotificationPriority.NORMAL: '#007bff',
            NotificationPriority.HIGH: '#ffc107',
            NotificationPriority.URGENT: '#dc3545'
        }
        
        color = priority_colors.get(notification.priority, '#007bff')
        
        payload = {
            "attachments": [
                {
                    "color": color,
                    "title": notification.subject,
                    "text": notification.body,
                    "fields": [],
                    "footer": "ML Governance Framework",
                    "ts": int(notification.created_at.timestamp())
                }
            ]
        }
        
        # Add metadata as fields
        for key, value in notification.metadata.items():
            if isinstance(value, (str, int, float, bool)):
                payload["attachments"][0]["fields"].append({
                    "title": key.replace('_', ' ').title(),
                    "value": str(value),
                    "short": True
                })
        
        # Override channel if specified
        if self.channel:
            payload["channel"] = self.channel
        
        return payload


class WebhookSender(NotificationSender):
    """Generic webhook notification sender."""
    
    def __init__(
        self,
        webhook_url: Optional[str] = None,
        secret: Optional[str] = None,
        headers: Optional[Dict[str, str]] = None
    ):
        self.webhook_url = webhook_url or os.environ.get('NOTIFICATION_WEBHOOK_URL')
        self.secret = secret or os.environ.get('WEBHOOK_SECRET')
        self.headers = headers or {}
    
    def is_configured(self) -> bool:
        return bool(self.webhook_url)
    
    async def send(self, notification: Notification) -> bool:
        """Send webhook notification."""
        if not self.is_configured():
            logger.warning("Webhook sender not configured")
            return False
        
        try:
            payload = notification.to_dict()
            
            headers = {
                'Content-Type': 'application/json',
                **self.headers
            }
            
            # Add signature if secret is configured
            if self.secret:
                import hmac
                import hashlib
                payload_str = json.dumps(payload)
                signature = hmac.new(
                    self.secret.encode(),
                    payload_str.encode(),
                    hashlib.sha256
                ).hexdigest()
                headers['X-Signature'] = signature
            
            async with httpx.AsyncClient() as client:
                response = await client.post(
                    self.webhook_url,
                    json=payload,
                    headers=headers
                )
                
                if 200 <= response.status_code < 300:
                    logger.info(f"Webhook notification sent: {notification.subject}")
                    return True
                else:
                    logger.error(f"Webhook notification failed: {response.status_code}")
                    return False
                    
        except Exception as e:
            logger.error(f"Failed to send webhook notification: {e}")
            return False


class InAppSender(NotificationSender):
    """In-app notification sender (stores in database)."""
    
    def __init__(self, storage: Optional[Any] = None):
        """
        Initialize in-app sender.
        
        Args:
            storage: Storage backend (database session or Redis client)
        """
        self.storage = storage
        self._notifications: List[Dict[str, Any]] = []  # Fallback in-memory storage
    
    def is_configured(self) -> bool:
        return True  # Always available with in-memory fallback
    
    async def send(self, notification: Notification) -> bool:
        """Store in-app notification."""
        try:
            notification_data = notification.to_dict()
            notification_data['id'] = len(self._notifications) + 1
            notification_data['read'] = False
            
            self._notifications.append(notification_data)
            
            logger.info(f"In-app notification stored: {notification.subject}")
            return True
            
        except Exception as e:
            logger.error(f"Failed to store in-app notification: {e}")
            return False
    
    def get_notifications(self, user_id: str, unread_only: bool = False) -> List[Dict[str, Any]]:
        """Get notifications for a user."""
        notifications = [
            n for n in self._notifications
            if user_id in n.get('recipients', [])
        ]
        
        if unread_only:
            notifications = [n for n in notifications if not n.get('read', False)]
        
        return sorted(notifications, key=lambda x: x['created_at'], reverse=True)
    
    def mark_read(self, notification_id: int) -> bool:
        """Mark notification as read."""
        for n in self._notifications:
            if n.get('id') == notification_id:
                n['read'] = True
                return True
        return False


class NotificationService:
    """
    Central notification service.
    
    Manages multiple notification channels and provides a unified interface
    for sending notifications.
    
    Usage:
        service = NotificationService()
        service.add_sender(NotificationChannel.EMAIL, EmailSender(...))
        service.add_sender(NotificationChannel.SLACK, SlackSender(...))
        
        await service.notify(
            channels=[NotificationChannel.EMAIL, NotificationChannel.SLACK],
            subject="Approval Required",
            body="Model v1.0.0 requires approval",
            recipients=["approver@example.com"]
        )
    """
    
    def __init__(self):
        self._senders: Dict[NotificationChannel, NotificationSender] = {}
        self._templates: Dict[str, str] = {}
        self._notification_history: List[Dict[str, Any]] = []
    
    def add_sender(self, channel: NotificationChannel, sender: NotificationSender):
        """Add a notification sender for a channel."""
        self._senders[channel] = sender
        logger.info(f"Added sender for channel: {channel.value}")
    
    def get_sender(self, channel: NotificationChannel) -> Optional[NotificationSender]:
        """Get sender for a channel."""
        return self._senders.get(channel)
    
    async def notify(
        self,
        channels: List[NotificationChannel],
        subject: str,
        body: str,
        recipients: List[str],
        priority: NotificationPriority = NotificationPriority.NORMAL,
        metadata: Optional[Dict[str, Any]] = None,
        template_name: Optional[str] = None
    ) -> Dict[str, bool]:
        """
        Send notification through multiple channels.
        
        Args:
            channels: List of channels to send through
            subject: Notification subject
            body: Notification body
            recipients: List of recipients
            priority: Notification priority
            metadata: Additional metadata
            template_name: Template name if using templates
        
        Returns:
            Dict mapping channel to success status
        """
        results = {}
        
        for channel in channels:
            sender = self._senders.get(channel)
            if not sender:
                logger.warning(f"No sender configured for channel: {channel.value}")
                results[channel.value] = False
                continue
            
            if not sender.is_configured():
                logger.warning(f"Sender not configured for channel: {channel.value}")
                results[channel.value] = False
                continue
            
            notification = Notification(
                channel=channel,
                subject=subject,
                body=body,
                recipients=recipients,
                priority=priority,
                metadata=metadata or {},
                template_name=template_name
            )
            
            try:
                success = await sender.send(notification)
                results[channel.value] = success
                
                # Store in history
                self._notification_history.append({
                    **notification.to_dict(),
                    'success': success
                })
                
            except Exception as e:
                logger.error(f"Error sending via {channel.value}: {e}")
                results[channel.value] = False
        
        return results
    
    async def notify_approval_request(
        self,
        model_id: str,
        model_name: str,
        requested_by: str,
        approvers: List[str],
        workflow_id: str,
        notes: Optional[str] = None,
        channels: Optional[List[NotificationChannel]] = None
    ) -> Dict[str, bool]:
        """Send approval request notification."""
        subject = f"Approval Required: Model {model_id}"
        
        body = f"""
Model Approval Request

Model ID: {model_id}
Model Name: {model_name}
Requested By: {requested_by}
Workflow ID: {workflow_id}
"""
        
        if notes:
            body += f"\nNotes: {notes}\n"
        
        body += f"""
Please review and approve or reject this request.

Time: {datetime.utcnow().strftime('%Y-%m-%d %H:%M:%S UTC')}
"""
        
        return await self.notify(
            channels=channels or [NotificationChannel.EMAIL, NotificationChannel.IN_APP],
            subject=subject,
            body=body,
            recipients=approvers,
            priority=NotificationPriority.HIGH,
            metadata={
                'model_id': model_id,
                'workflow_id': workflow_id,
                'requested_by': requested_by,
                'type': 'approval_request'
            },
            template_name='approval_request'
        )
    
    async def notify_approval_completed(
        self,
        model_id: str,
        approved: bool,
        approver: str,
        notes: Optional[str] = None,
        recipients: Optional[List[str]] = None,
        channels: Optional[List[NotificationChannel]] = None
    ) -> Dict[str, bool]:
        """Send approval completion notification."""
        status = "Approved" if approved else "Rejected"
        subject = f"Model {status}: {model_id}"
        
        body = f"""
Model Approval Update

Model ID: {model_id}
Status: {status}
Approver: {approver}
"""
        
        if notes:
            body += f"\nNotes: {notes}\n"
        
        body += f"""
Time: {datetime.utcnow().strftime('%Y-%m-%d %H:%M:%S UTC')}
"""
        
        priority = NotificationPriority.NORMAL if approved else NotificationPriority.HIGH
        
        return await self.notify(
            channels=channels or [NotificationChannel.EMAIL, NotificationChannel.IN_APP],
            subject=subject,
            body=body,
            recipients=recipients or [],
            priority=priority,
            metadata={
                'model_id': model_id,
                'approved': approved,
                'approver': approver,
                'type': 'approval_completed'
            },
            template_name='approval_completed'
        )
    
    async def notify_status_change(
        self,
        model_id: str,
        old_status: str,
        new_status: str,
        actor: str,
        reason: Optional[str] = None,
        recipients: Optional[List[str]] = None,
        channels: Optional[List[NotificationChannel]] = None
    ) -> Dict[str, bool]:
        """Send model status change notification."""
        subject = f"Model Status Changed: {model_id}"
        
        body = f"""
Model Status Update

Model ID: {model_id}
Previous Status: {old_status}
New Status: {new_status}
Changed By: {actor}
"""
        
        if reason:
            body += f"\nReason: {reason}\n"
        
        body += f"""
Time: {datetime.utcnow().strftime('%Y-%m-%d %H:%M:%S UTC')}
"""
        
        return await self.notify(
            channels=channels or [NotificationChannel.IN_APP],
            subject=subject,
            body=body,
            recipients=recipients or [],
            priority=NotificationPriority.NORMAL,
            metadata={
                'model_id': model_id,
                'old_status': old_status,
                'new_status': new_status,
                'actor': actor,
                'type': 'status_change'
            },
            template_name='status_change'
        )
    
    async def notify_alert(
        self,
        alert_type: str,
        model_id: str,
        message: str,
        severity: str,
        details: Optional[Dict[str, Any]] = None,
        recipients: Optional[List[str]] = None,
        channels: Optional[List[NotificationChannel]] = None
    ) -> Dict[str, bool]:
        """Send alert notification."""
        subject = f"[{severity.upper()}] {alert_type}: {model_id}"
        
        priority_map = {
            'low': NotificationPriority.LOW,
            'warning': NotificationPriority.NORMAL,
            'high': NotificationPriority.HIGH,
            'critical': NotificationPriority.URGENT
        }
        
        body = f"""
ALERT: {alert_type}

Model ID: {model_id}
Severity: {severity.upper()}
Message: {message}

Time: {datetime.utcnow().strftime('%Y-%m-%d %H:%M:%S UTC')}
"""
        
        if details:
            body += "\nDetails:\n"
            for key, value in details.items():
                body += f"  {key}: {value}\n"
        
        return await self.notify(
            channels=channels or [NotificationChannel.EMAIL, NotificationChannel.SLACK, NotificationChannel.IN_APP],
            subject=subject,
            body=body,
            recipients=recipients or [],
            priority=priority_map.get(severity.lower(), NotificationPriority.NORMAL),
            metadata={
                'alert_type': alert_type,
                'model_id': model_id,
                'severity': severity,
                'details': details or {},
                'type': 'alert'
            },
            template_name='alert'
        )
    
    def get_notification_history(
        self,
        limit: int = 100,
        channel: Optional[NotificationChannel] = None,
        success_only: bool = False
    ) -> List[Dict[str, Any]]:
        """Get notification history."""
        history = self._notification_history
        
        if channel:
            history = [h for h in history if h.get('channel') == channel.value]
        
        if success_only:
            history = [h for h in history if h.get('success', False)]
        
        return sorted(history, key=lambda x: x['created_at'], reverse=True)[:limit]


def create_notification_service_from_config(config: Dict[str, Any]) -> NotificationService:
    """
    Create notification service from configuration.
    
    Args:
        config: Notification configuration dict
    
    Returns:
        Configured NotificationService
    """
    service = NotificationService()
    
    # Email configuration
    email_config = config.get('email', {})
    if email_config.get('enabled', False):
        service.add_sender(
            NotificationChannel.EMAIL,
            EmailSender(
                smtp_host=email_config.get('smtp_host', 'localhost'),
                smtp_port=email_config.get('smtp_port', 587),
                smtp_user=email_config.get('smtp_user'),
                smtp_password=email_config.get('smtp_password'),
                from_address=email_config.get('from_address', 'noreply@ml-governance.local'),
                use_tls=email_config.get('use_tls', True)
            )
        )
    
    # Slack configuration
    slack_config = config.get('slack', {})
    if slack_config.get('enabled', False):
        service.add_sender(
            NotificationChannel.SLACK,
            SlackSender(
                webhook_url=slack_config.get('webhook_url'),
                channel=slack_config.get('channel')
            )
        )
    
    # Webhook configuration
    webhook_config = config.get('webhook', {})
    if webhook_config.get('enabled', False):
        service.add_sender(
            NotificationChannel.WEBHOOK,
            WebhookSender(
                webhook_url=webhook_config.get('url'),
                secret=webhook_config.get('secret'),
                headers=webhook_config.get('headers', {})
            )
        )
    
    # In-app is always enabled
    service.add_sender(NotificationChannel.IN_APP, InAppSender())
    
    return service