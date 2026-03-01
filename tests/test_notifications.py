"""
Unit Tests for Notification Service
====================================

Tests for multi-channel notification system.

Author: Randy Tran
"""

import pytest
from datetime import datetime
from unittest.mock import Mock, patch, AsyncMock, MagicMock
import asyncio
import json

from approvals.notifications import (
    NotificationService, Notification, NotificationSender,
    EmailSender, SlackSender, WebhookSender, InAppSender,
    NotificationChannel, NotificationPriority,
    create_notification_service_from_config
)


# Test fixtures
@pytest.fixture
def notification_service():
    """Create a NotificationService instance."""
    return NotificationService()


@pytest.fixture
def sample_notification():
    """Create a sample notification."""
    return Notification(
        channel=NotificationChannel.EMAIL,
        subject='Test Subject',
        body='Test body content',
        recipients=['user@example.com'],
        priority=NotificationPriority.NORMAL,
        metadata={'key': 'value'}
    )


@pytest.fixture
def configured_service():
    """Create a configured notification service with all senders."""
    service = NotificationService()
    
    # Add mock senders
    email_sender = Mock(spec=EmailSender)
    email_sender.is_configured.return_value = True
    email_sender.send = AsyncMock(return_value=True)
    
    slack_sender = Mock(spec=SlackSender)
    slack_sender.is_configured.return_value = True
    slack_sender.send = AsyncMock(return_value=True)
    
    webhook_sender = Mock(spec=WebhookSender)
    webhook_sender.is_configured.return_value = True
    webhook_sender.send = AsyncMock(return_value=True)
    
    in_app_sender = Mock(spec=InAppSender)
    in_app_sender.is_configured.return_value = True
    in_app_sender.send = AsyncMock(return_value=True)
    
    service.add_sender(NotificationChannel.EMAIL, email_sender)
    service.add_sender(NotificationChannel.SLACK, slack_sender)
    service.add_sender(NotificationChannel.WEBHOOK, webhook_sender)
    service.add_sender(NotificationChannel.IN_APP, in_app_sender)
    
    return service


class TestNotification:
    """Tests for Notification dataclass."""
    
    def test_notification_creation(self):
        """Test creating a notification."""
        notification = Notification(
            channel=NotificationChannel.EMAIL,
            subject='Test',
            body='Body',
            recipients=['user@example.com']
        )
        
        assert notification.channel == NotificationChannel.EMAIL
        assert notification.subject == 'Test'
        assert notification.priority == NotificationPriority.NORMAL
        assert notification.metadata == {}
    
    def test_notification_with_all_fields(self):
        """Test notification with all fields."""
        notification = Notification(
            channel=NotificationChannel.SLACK,
            subject='Alert',
            body='Alert body',
            recipients=['channel1', 'channel2'],
            priority=NotificationPriority.URGENT,
            metadata={'model_id': 'model_123'},
            template_name='alert_template'
        )
        
        assert notification.channel == NotificationChannel.SLACK
        assert notification.priority == NotificationPriority.URGENT
        assert len(notification.recipients) == 2
        assert notification.template_name == 'alert_template'
    
    def test_notification_to_dict(self, sample_notification):
        """Test notification serialization."""
        result = sample_notification.to_dict()
        
        assert result['channel'] == 'email'
        assert result['subject'] == 'Test Subject'
        assert result['body'] == 'Test body content'
        assert result['recipients'] == ['user@example.com']
        assert result['priority'] == 'normal'
        assert 'created_at' in result


class TestEmailSender:
    """Tests for EmailSender."""
    
    def test_email_sender_creation(self):
        """Test creating email sender."""
        sender = EmailSender(
            smtp_host='smtp.example.com',
            smtp_port=587,
            smtp_user='user',
            smtp_password='pass',
            from_address='noreply@example.com'
        )
        
        assert sender.smtp_host == 'smtp.example.com'
        assert sender.smtp_port == 587
    
    def test_is_configured_true(self):
        """Test is_configured returns True when configured."""
        sender = EmailSender(smtp_host='smtp.example.com')
        assert sender.is_configured() is True
    
    def test_is_configured_false(self):
        """Test is_configured returns False when not configured."""
        sender = EmailSender(smtp_host='localhost')
        assert sender.is_configured() is False
    
    def test_format_html(self):
        """Test HTML email formatting."""
        sender = EmailSender()
        notification = Notification(
            channel=NotificationChannel.EMAIL,
            subject='Test',
            body='Line 1\nLine 2',
            recipients=['user@example.com'],
            priority=NotificationPriority.HIGH
        )
        
        html = sender._format_html(notification)
        
        assert '<html>' in html
        assert 'Test' in html
        assert 'Line 1' in html
        assert 'HIGH' in html
    
    @pytest.mark.asyncio
    async def test_send_not_configured(self):
        """Test send returns False when not configured."""
        sender = EmailSender(smtp_host='localhost')
        notification = Notification(
            channel=NotificationChannel.EMAIL,
            subject='Test',
            body='Body',
            recipients=['user@example.com']
        )
        
        result = await sender.send(notification)
        assert result is False


class TestSlackSender:
    """Tests for SlackSender."""
    
    def test_slack_sender_creation(self):
        """Test creating Slack sender."""
        sender = SlackSender(
            webhook_url='https://hooks.slack.com/services/xxx',
            channel='#alerts'
        )
        
        assert sender.webhook_url == 'https://hooks.slack.com/services/xxx'
        assert sender.channel == '#alerts'
    
    def test_is_configured_true(self):
        """Test is_configured returns True when webhook set."""
        sender = SlackSender(webhook_url='https://hooks.slack.com/services/xxx')
        assert sender.is_configured() is True
    
    def test_is_configured_false(self):
        """Test is_configured returns False when no webhook."""
        sender = SlackSender()
        assert sender.is_configured() is False
    
    def test_build_slack_payload(self):
        """Test building Slack payload."""
        sender = SlackSender(channel='#test-channel')
        notification = Notification(
            channel=NotificationChannel.SLACK,
            subject='Alert Subject',
            body='Alert body content',
            recipients=['#test-channel'],
            priority=NotificationPriority.HIGH,
            metadata={'model_id': 'model_123', 'status': 'drift_detected'}
        )
        
        payload = sender._build_slack_payload(notification)
        
        assert 'attachments' in payload
        assert payload['attachments'][0]['title'] == 'Alert Subject'
        assert payload['attachments'][0]['text'] == 'Alert body content'
        assert payload['channel'] == '#test-channel'
        assert len(payload['attachments'][0]['fields']) == 2  # metadata fields
    
    def test_build_slack_payload_priority_colors(self):
        """Test Slack payload uses correct priority colors."""
        sender = SlackSender()
        
        priorities_colors = [
            (NotificationPriority.LOW, '#6c757d'),
            (NotificationPriority.NORMAL, '#007bff'),
            (NotificationPriority.HIGH, '#ffc107'),
            (NotificationPriority.URGENT, '#dc3545')
        ]
        
        for priority, expected_color in priorities_colors:
            notification = Notification(
                channel=NotificationChannel.SLACK,
                subject='Test',
                body='Body',
                recipients=[],
                priority=priority
            )
            
            payload = sender._build_slack_payload(notification)
            assert payload['attachments'][0]['color'] == expected_color
    
    @pytest.mark.asyncio
    async def test_send_not_configured(self):
        """Test send returns False when not configured."""
        sender = SlackSender()
        notification = Notification(
            channel=NotificationChannel.SLACK,
            subject='Test',
            body='Body',
            recipients=[]
        )
        
        result = await sender.send(notification)
        assert result is False


class TestWebhookSender:
    """Tests for WebhookSender."""
    
    def test_webhook_sender_creation(self):
        """Test creating webhook sender."""
        sender = WebhookSender(
            webhook_url='https://example.com/webhook',
            secret='webhook_secret',
            headers={'X-Custom-Header': 'value'}
        )
        
        assert sender.webhook_url == 'https://example.com/webhook'
        assert sender.secret == 'webhook_secret'
    
    def test_is_configured_true(self):
        """Test is_configured returns True when URL set."""
        sender = WebhookSender(webhook_url='https://example.com/webhook')
        assert sender.is_configured() is True
    
    def test_is_configured_false(self):
        """Test is_configured returns False when no URL."""
        sender = WebhookSender()
        assert sender.is_configured() is False
    
    @pytest.mark.asyncio
    async def test_send_not_configured(self):
        """Test send returns False when not configured."""
        sender = WebhookSender()
        notification = Notification(
            channel=NotificationChannel.WEBHOOK,
            subject='Test',
            body='Body',
            recipients=[]
        )
        
        result = await sender.send(notification)
        assert result is False


class TestInAppSender:
    """Tests for InAppSender."""
    
    def test_in_app_sender_creation(self):
        """Test creating in-app sender."""
        sender = InAppSender()
        assert sender.is_configured() is True
    
    @pytest.mark.asyncio
    async def test_send_stores_notification(self):
        """Test that send stores notification."""
        sender = InAppSender()
        notification = Notification(
            channel=NotificationChannel.IN_APP,
            subject='Test Notification',
            body='Notification body',
            recipients=['user123']
        )
        
        result = await sender.send(notification)
        assert result is True
        
        # Verify notification was stored
        notifications = sender.get_notifications('user123')
        assert len(notifications) == 1
        assert notifications[0]['subject'] == 'Test Notification'
    
    @pytest.mark.asyncio
    async def test_get_notifications_for_user(self):
        """Test getting notifications for specific user."""
        sender = InAppSender()
        
        # Send notifications to different users
        await sender.send(Notification(
            channel=NotificationChannel.IN_APP,
            subject='To User1',
            body='Body',
            recipients=['user1']
        ))
        await sender.send(Notification(
            channel=NotificationChannel.IN_APP,
            subject='To User2',
            body='Body',
            recipients=['user2']
        ))
        await sender.send(Notification(
            channel=NotificationChannel.IN_APP,
            subject='To Both',
            body='Body',
            recipients=['user1', 'user2']
        ))
        
        user1_notifications = sender.get_notifications('user1')
        assert len(user1_notifications) == 2
        
        user2_notifications = sender.get_notifications('user2')
        assert len(user2_notifications) == 2
    
    @pytest.mark.asyncio
    async def test_get_unread_notifications(self):
        """Test getting only unread notifications."""
        sender = InAppSender()
        
        await sender.send(Notification(
            channel=NotificationChannel.IN_APP,
            subject='Notification 1',
            body='Body',
            recipients=['user1']
        ))
        await sender.send(Notification(
            channel=NotificationChannel.IN_APP,
            subject='Notification 2',
            body='Body',
            recipients=['user1']
        ))
        
        # Mark one as read
        sender.mark_read(1)
        
        unread = sender.get_notifications('user1', unread_only=True)
        assert len(unread) == 1
    
    @pytest.mark.asyncio
    async def test_mark_read(self):
        """Test marking notification as read."""
        sender = InAppSender()
        
        await sender.send(Notification(
            channel=NotificationChannel.IN_APP,
            subject='Test',
            body='Body',
            recipients=['user1']
        ))
        
        result = sender.mark_read(1)
        assert result is True
        
        # Verify it's marked as read
        notifications = sender.get_notifications('user1')
        assert notifications[0]['read'] is True
    
    def test_mark_read_nonexistent(self):
        """Test marking nonexistent notification as read."""
        sender = InAppSender()
        result = sender.mark_read(999)
        assert result is False


class TestNotificationService:
    """Tests for NotificationService."""
    
    def test_add_sender(self, notification_service):
        """Test adding a sender."""
        sender = Mock(spec=NotificationSender)
        notification_service.add_sender(NotificationChannel.EMAIL, sender)
        
        assert notification_service.get_sender(NotificationChannel.EMAIL) == sender
    
    def test_get_sender_not_found(self, notification_service):
        """Test getting nonexistent sender returns None."""
        result = notification_service.get_sender(NotificationChannel.EMAIL)
        assert result is None
    
    @pytest.mark.asyncio
    async def test_notify_single_channel(self, configured_service):
        """Test sending notification to single channel."""
        results = await configured_service.notify(
            channels=[NotificationChannel.EMAIL],
            subject='Test',
            body='Body',
            recipients=['user@example.com']
        )
        
        assert results['email'] is True
        
        # Verify sender was called
        email_sender = configured_service.get_sender(NotificationChannel.EMAIL)
        email_sender.send.assert_called_once()
    
    @pytest.mark.asyncio
    async def test_notify_multiple_channels(self, configured_service):
        """Test sending notification to multiple channels."""
        results = await configured_service.notify(
            channels=[NotificationChannel.EMAIL, NotificationChannel.SLACK],
            subject='Test',
            body='Body',
            recipients=['user@example.com']
        )
        
        assert results['email'] is True
        assert results['slack'] is True
    
    @pytest.mark.asyncio
    async def test_notify_no_sender_configured(self, notification_service):
        """Test notify when sender not configured."""
        results = await notification_service.notify(
            channels=[NotificationChannel.EMAIL],
            subject='Test',
            body='Body',
            recipients=['user@example.com']
        )
        
        assert results['email'] is False
    
    @pytest.mark.asyncio
    async def test_notify_sender_not_configured(self, notification_service):
        """Test notify when sender's is_configured returns False."""
        mock_sender = Mock(spec=NotificationSender)
        mock_sender.is_configured.return_value = False
        notification_service.add_sender(NotificationChannel.EMAIL, mock_sender)
        
        results = await notification_service.notify(
            channels=[NotificationChannel.EMAIL],
            subject='Test',
            body='Body',
            recipients=['user@example.com']
        )
        
        assert results['email'] is False
    
    @pytest.mark.asyncio
    async def test_notify_approval_request(self, configured_service):
        """Test sending approval request notification."""
        results = await configured_service.notify_approval_request(
            model_id='model_123',
            model_name='Test Model',
            requested_by='developer',
            approvers=['approver@example.com'],
            workflow_id='wf_123',
            notes='Please review'
        )
        
        assert 'email' in results
        assert 'in_app' in results
        
        # Verify notification was sent with correct data
        email_sender = configured_service.get_sender(NotificationChannel.EMAIL)
        call_args = email_sender.send.call_args
        notification = call_args[0][0]
        
        assert 'Approval Required' in notification.subject
        assert 'model_123' in notification.body
        assert notification.priority == NotificationPriority.HIGH
    
    @pytest.mark.asyncio
    async def test_notify_approval_completed_approved(self, configured_service):
        """Test sending approval completed notification (approved)."""
        results = await configured_service.notify_approval_completed(
            model_id='model_123',
            approved=True,
            approver='reviewer',
            notes='Looks good',
            recipients=['developer@example.com']
        )
        
        email_sender = configured_service.get_sender(NotificationChannel.EMAIL)
        call_args = email_sender.send.call_args
        notification = call_args[0][0]
        
        assert 'Approved' in notification.subject
        assert notification.priority == NotificationPriority.NORMAL
    
    @pytest.mark.asyncio
    async def test_notify_approval_completed_rejected(self, configured_service):
        """Test sending approval completed notification (rejected)."""
        results = await configured_service.notify_approval_completed(
            model_id='model_123',
            approved=False,
            approver='reviewer',
            notes='Needs improvement',
            recipients=['developer@example.com']
        )
        
        email_sender = configured_service.get_sender(NotificationChannel.EMAIL)
        call_args = email_sender.send.call_args
        notification = call_args[0][0]
        
        assert 'Rejected' in notification.subject
        assert notification.priority == NotificationPriority.HIGH
    
    @pytest.mark.asyncio
    async def test_notify_status_change(self, configured_service):
        """Test sending status change notification."""
        results = await configured_service.notify_status_change(
            model_id='model_123',
            old_status='development',
            new_status='production',
            actor='admin',
            reason='Approved for production',
            recipients=['team@example.com']
        )
        
        in_app_sender = configured_service.get_sender(NotificationChannel.IN_APP)
        call_args = in_app_sender.send.call_args
        notification = call_args[0][0]
        
        assert 'Status Changed' in notification.subject
        assert 'development' in notification.body
        assert 'production' in notification.body
    
    @pytest.mark.asyncio
    async def test_notify_alert(self, configured_service):
        """Test sending alert notification."""
        results = await configured_service.notify_alert(
            alert_type='Drift Detected',
            model_id='model_123',
            message='Data drift detected in feature_1',
            severity='high',
            details={'feature': 'feature_1', 'ks_statistic': 0.15},
            recipients=['ops@example.com']
        )
        
        email_sender = configured_service.get_sender(NotificationChannel.EMAIL)
        call_args = email_sender.send.call_args
        notification = call_args[0][0]
        
        assert 'HIGH' in notification.subject
        assert 'Drift Detected' in notification.subject
        assert notification.priority == NotificationPriority.HIGH
    
    @pytest.mark.asyncio
    async def test_notify_alert_critical(self, configured_service):
        """Test critical alert uses urgent priority."""
        results = await configured_service.notify_alert(
            alert_type='Critical Error',
            model_id='model_123',
            message='Model failing',
            severity='critical'
        )
        
        slack_sender = configured_service.get_sender(NotificationChannel.SLACK)
        call_args = slack_sender.send.call_args
        notification = call_args[0][0]
        
        assert notification.priority == NotificationPriority.URGENT
    
    def test_get_notification_history(self, configured_service):
        """Test getting notification history."""
        # History is populated after sending notifications
        assert configured_service.get_notification_history() == []
    
    @pytest.mark.asyncio
    async def test_notification_history_populated(self, configured_service):
        """Test that notification history is populated after sending."""
        await configured_service.notify(
            channels=[NotificationChannel.EMAIL],
            subject='Test',
            body='Body',
            recipients=['user@example.com']
        )
        
        history = configured_service.get_notification_history()
        assert len(history) == 1
        assert history[0]['subject'] == 'Test'


class TestCreateNotificationServiceFromConfig:
    """Tests for create_notification_service_from_config function."""
    
    def test_create_service_with_email(self):
        """Test creating service with email configuration."""
        config = {
            'email': {
                'enabled': True,
                'smtp_host': 'smtp.example.com',
                'smtp_port': 587,
                'smtp_user': 'user',
                'smtp_password': 'pass',
                'from_address': 'noreply@example.com'
            }
        }
        
        service = create_notification_service_from_config(config)
        
        assert service.get_sender(NotificationChannel.EMAIL) is not None
        assert service.get_sender(NotificationChannel.IN_APP) is not None
    
    def test_create_service_with_slack(self):
        """Test creating service with Slack configuration."""
        config = {
            'slack': {
                'enabled': True,
                'webhook_url': 'https://hooks.slack.com/services/xxx',
                'channel': '#alerts'
            }
        }
        
        service = create_notification_service_from_config(config)
        
        assert service.get_sender(NotificationChannel.SLACK) is not None
    
    def test_create_service_with_webhook(self):
        """Test creating service with webhook configuration."""
        config = {
            'webhook': {
                'enabled': True,
                'url': 'https://example.com/webhook',
                'secret': 'secret'
            }
        }
        
        service = create_notification_service_from_config(config)
        
        assert service.get_sender(NotificationChannel.WEBHOOK) is not None
    
    def test_create_service_all_channels(self):
        """Test creating service with all channels configured."""
        config = {
            'email': {
                'enabled': True,
                'smtp_host': 'smtp.example.com'
            },
            'slack': {
                'enabled': True,
                'webhook_url': 'https://hooks.slack.com/services/xxx'
            },
            'webhook': {
                'enabled': True,
                'url': 'https://example.com/webhook'
            }
        }
        
        service = create_notification_service_from_config(config)
        
        assert service.get_sender(NotificationChannel.EMAIL) is not None
        assert service.get_sender(NotificationChannel.SLACK) is not None
        assert service.get_sender(NotificationChannel.WEBHOOK) is not None
        assert service.get_sender(NotificationChannel.IN_APP) is not None
    
    def test_create_service_disabled_channels(self):
        """Test that disabled channels are not added."""
        config = {
            'email': {
                'enabled': False,
                'smtp_host': 'smtp.example.com'
            },
            'slack': {
                'enabled': False
            }
        }
        
        service = create_notification_service_from_config(config)
        
        assert service.get_sender(NotificationChannel.EMAIL) is None
        assert service.get_sender(NotificationChannel.SLACK) is None
        # In-app is always enabled
        assert service.get_sender(NotificationChannel.IN_APP) is not None


class TestNotificationPriority:
    """Tests for notification priority handling."""
    
    def test_priority_values(self):
        """Test priority enum values."""
        assert NotificationPriority.LOW.value == 'low'
        assert NotificationPriority.NORMAL.value == 'normal'
        assert NotificationPriority.HIGH.value == 'high'
        assert NotificationPriority.URGENT.value == 'urgent'


class TestNotificationChannel:
    """Tests for notification channel enum."""
    
    def test_channel_values(self):
        """Test channel enum values."""
        assert NotificationChannel.EMAIL.value == 'email'
        assert NotificationChannel.SLACK.value == 'slack'
        assert NotificationChannel.WEBHOOK.value == 'webhook'
        assert NotificationChannel.IN_APP.value == 'in_app'


# Run tests
if __name__ == '__main__':
    pytest.main([__file__, '-v'])