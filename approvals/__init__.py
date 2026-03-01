"""
Approvals Module
================

Multi-level approval workflow system with notifications.

Author: Randy Tran
"""

from .notifications import (
    NotificationService,
    NotificationChannel,
    NotificationPriority,
    Notification,
    EmailSender,
    SlackSender,
    WebhookSender,
    InAppSender,
    create_notification_service_from_config
)

__all__ = [
    'NotificationService',
    'NotificationChannel',
    'NotificationPriority',
    'Notification',
    'EmailSender',
    'SlackSender',
    'WebhookSender',
    'InAppSender',
    'create_notification_service_from_config'
]