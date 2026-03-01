"""
Database Repositories
=====================

Repository pattern implementation for database operations.
Provides clean separation between business logic and data access.

Author: Randy Tran
"""

import logging
from datetime import datetime, timedelta
from typing import List, Optional, Dict, Any, TypeVar, Generic, Type
from sqlalchemy.orm import Session
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy import and_, or_, desc, asc

from .models import (
    Base, ModelRecord, StatusHistory, ApprovalWorkflow, ApprovalStep,
    AuditLog, PerformanceRecord, NotificationTemplate, ModelStatus, ApprovalStatus
)

logger = logging.getLogger(__name__)

T = TypeVar('T', bound=Base)


class BaseRepository(Generic[T]):
    """
    Base repository with common CRUD operations.
    
    Provides a foundation for specific repositories with
    standard create, read, update, delete operations.
    """
    
    def __init__(self, session: Session, model_class: Type[T]):
        self.session = session
        self.model_class = model_class
    
    def get_by_id(self, id: int) -> Optional[T]:
        """Get entity by ID."""
        return self.session.query(self.model_class).filter(
            self.model_class.id == id
        ).first()
    
    def get_all(self, skip: int = 0, limit: int = 100) -> List[T]:
        """Get all entities with pagination."""
        return self.session.query(self.model_class).offset(skip).limit(limit).all()
    
    def create(self, **kwargs) -> T:
        """Create new entity."""
        entity = self.model_class(**kwargs)
        self.session.add(entity)
        self.session.flush()  # Get ID without committing
        return entity
    
    def update(self, entity: T, **kwargs) -> T:
        """Update entity."""
        for key, value in kwargs.items():
            if hasattr(entity, key):
                setattr(entity, key, value)
        self.session.flush()
        return entity
    
    def delete(self, entity: T) -> bool:
        """Delete entity."""
        try:
            self.session.delete(entity)
            self.session.flush()
            return True
        except SQLAlchemyError as e:
            logger.error(f"Failed to delete entity: {e}")
            return False
    
    def count(self) -> int:
        """Count all entities."""
        return self.session.query(self.model_class).count()


class ModelRepository(BaseRepository[ModelRecord]):
    """
    Repository for model records.
    
    Provides specialized queries for model management.
    """
    
    def __init__(self, session: Session):
        super().__init__(session, ModelRecord)
    
    def get_by_model_id(self, model_id: str) -> Optional[ModelRecord]:
        """Get model by its unique model_id string."""
        return self.session.query(ModelRecord).filter(
            ModelRecord.model_id == model_id
        ).first()
    
    def get_by_status(self, status: ModelStatus, skip: int = 0, limit: int = 100) -> List[ModelRecord]:
        """Get models by status."""
        return self.session.query(ModelRecord).filter(
            ModelRecord.status == status
        ).order_by(desc(ModelRecord.created_at)).offset(skip).limit(limit).all()
    
    def get_by_owner(self, owner: str, skip: int = 0, limit: int = 100) -> List[ModelRecord]:
        """Get models by owner."""
        return self.session.query(ModelRecord).filter(
            ModelRecord.owner == owner
        ).order_by(desc(ModelRecord.created_at)).offset(skip).limit(limit).all()
    
    def get_by_algorithm(self, algorithm: str) -> List[ModelRecord]:
        """Get models by algorithm type."""
        return self.session.query(ModelRecord).filter(
            ModelRecord.algorithm == algorithm
        ).all()
    
    def get_production_models(self) -> List[ModelRecord]:
        """Get all models currently in production."""
        return self.session.query(ModelRecord).filter(
            and_(
                ModelRecord.status == ModelStatus.PRODUCTION,
                ModelRecord.is_production == True
            )
        ).all()
    
    def get_current_production(self) -> Optional[ModelRecord]:
        """Get the most recent production model."""
        return self.session.query(ModelRecord).filter(
            and_(
                ModelRecord.status == ModelStatus.PRODUCTION,
                ModelRecord.is_production == True
            )
        ).order_by(desc(ModelRecord.approval_date)).first()
    
    def search(
        self,
        query: Optional[str] = None,
        status: Optional[ModelStatus] = None,
        owner: Optional[str] = None,
        algorithm: Optional[str] = None,
        tags: Optional[List[str]] = None,
        skip: int = 0,
        limit: int = 100
    ) -> List[ModelRecord]:
        """
        Search models with multiple filters.
        
        Args:
            query: Search in model_id, description, algorithm
            status: Filter by status
            owner: Filter by owner
            algorithm: Filter by algorithm
            tags: Filter by tags (any match)
            skip: Pagination offset
            limit: Max results
        """
        q = self.session.query(ModelRecord)
        
        if query:
            q = q.filter(or_(
                ModelRecord.model_id.ilike(f'%{query}%'),
                ModelRecord.description.ilike(f'%{query}%'),
                ModelRecord.algorithm.ilike(f'%{query}%')
            ))
        
        if status:
            q = q.filter(ModelRecord.status == status)
        
        if owner:
            q = q.filter(ModelRecord.owner == owner)
        
        if algorithm:
            q = q.filter(ModelRecord.algorithm == algorithm)
        
        if tags:
            # JSON contains any of the tags
            q = q.filter(ModelRecord.tags.contains(tags))
        
        return q.order_by(desc(ModelRecord.created_at)).offset(skip).limit(limit).all()
    
    def register_model(
        self,
        model_id: str,
        algorithm: str,
        features: List[str],
        metrics: Dict[str, float],
        owner: str,
        hyperparameters: Optional[Dict] = None,
        feature_importance: Optional[Dict] = None,
        description: Optional[str] = None,
        version: Optional[str] = None,
        artifact_path: Optional[str] = None,
        tags: Optional[List[str]] = None
    ) -> ModelRecord:
        """
        Register a new model.
        
        Creates model record and initial status history.
        """
        # Check if model_id already exists
        existing = self.get_by_model_id(model_id)
        if existing:
            raise ValueError(f"Model with ID '{model_id}' already exists")
        
        # Create model record
        model = self.create(
            model_id=model_id,
            algorithm=algorithm,
            features=features,
            metrics=metrics,
            owner=owner,
            hyperparameters=hyperparameters or {},
            feature_importance=feature_importance or {},
            description=description,
            version=version,
            artifact_path=artifact_path,
            tags=tags or [],
            status=ModelStatus.DEVELOPMENT,
            training_date=datetime.utcnow()
        )
        
        # Create initial status history
        history = StatusHistory(
            model_id=model.id,
            from_status=None,
            to_status=ModelStatus.DEVELOPMENT,
            actor=owner,
            reason="Initial registration"
        )
        self.session.add(history)
        
        logger.info(f"Model registered: {model_id} by {owner}")
        return model
    
    def transition_status(
        self,
        model_id: str,
        new_status: ModelStatus,
        actor: str,
        reason: Optional[str] = None
    ) -> Optional[ModelRecord]:
        """
        Transition model to a new status.
        
        Creates status history entry and updates model.
        """
        model = self.get_by_model_id(model_id)
        if not model:
            logger.warning(f"Model not found: {model_id}")
            return None
        
        old_status = model.status
        
        # Create status history
        history = StatusHistory(
            model_id=model.id,
            from_status=old_status,
            to_status=new_status,
            actor=actor,
            reason=reason
        )
        self.session.add(history)
        
        # Update model status
        updates = {'status': new_status}
        
        # Handle production-specific updates
        if new_status == ModelStatus.PRODUCTION:
            updates['is_production'] = True
            updates['approver'] = actor
            updates['approval_date'] = datetime.utcnow()
        
        # Handle deprecation
        if new_status == ModelStatus.DEPRECATED:
            updates['is_production'] = False
            updates['deprecated_at'] = datetime.utcnow()
            updates['deprecated_by'] = actor
            if reason:
                updates['deprecation_reason'] = reason
        
        self.update(model, **updates)
        
        logger.info(f"Model {model_id} transitioned: {old_status.value} -> {new_status.value} by {actor}")
        return model
    
    def approve_model(
        self,
        model_id: str,
        approver: str,
        notes: Optional[str] = None
    ) -> Optional[ModelRecord]:
        """Approve a model and transition to validated status."""
        model = self.get_by_model_id(model_id)
        if not model:
            return None
        
        model.approver = approver
        model.approval_date = datetime.utcnow()
        model.approval_notes = notes
        
        return self.transition_status(model_id, ModelStatus.VALIDATED, approver, notes)
    
    def deprecate_model(
        self,
        model_id: str,
        actor: str,
        reason: str
    ) -> Optional[ModelRecord]:
        """Deprecate a model."""
        return self.transition_status(model_id, ModelStatus.DEPRECATED, actor, reason)
    
    def get_status_history(self, model_id: str) -> List[StatusHistory]:
        """Get status history for a model."""
        model = self.get_by_model_id(model_id)
        if not model:
            return []
        return self.session.query(StatusHistory).filter(
            StatusHistory.model_id == model.id
        ).order_by(asc(StatusHistory.created_at)).all()
    
    def get_summary(self) -> Dict[str, Any]:
        """Get registry summary statistics."""
        total = self.count()
        
        status_counts = {}
        for status in ModelStatus:
            count = self.session.query(ModelRecord).filter(
                ModelRecord.status == status
            ).count()
            status_counts[status.value] = count
        
        production_models = self.get_production_models()
        
        return {
            'total_models': total,
            'status_counts': status_counts,
            'production_models': len(production_models),
            'current_production': production_models[0].model_id if production_models else None,
            'last_updated': datetime.utcnow().isoformat()
        }


class ApprovalRepository(BaseRepository[ApprovalWorkflow]):
    """
    Repository for approval workflows.
    
    Manages multi-level approval processes.
    """
    
    def __init__(self, session: Session):
        super().__init__(session, ApprovalWorkflow)
    
    def get_by_workflow_id(self, workflow_id: str) -> Optional[ApprovalWorkflow]:
        """Get workflow by workflow_id."""
        return self.session.query(ApprovalWorkflow).filter(
            ApprovalWorkflow.workflow_id == workflow_id
        ).first()
    
    def get_pending_approvals(
        self,
        approver_role: Optional[str] = None,
        skip: int = 0,
        limit: int = 100
    ) -> List[ApprovalWorkflow]:
        """Get pending approval requests."""
        q = self.session.query(ApprovalWorkflow).filter(
            ApprovalWorkflow.status == ApprovalStatus.PENDING
        )
        
        if approver_role:
            # Join with approval steps to filter by role
            q = q.join(ApprovalStep).filter(
                and_(
                    ApprovalStep.approver_role == approver_role,
                    ApprovalStep.status == ApprovalStatus.PENDING
                )
            )
        
        return q.order_by(asc(ApprovalWorkflow.created_at)).offset(skip).limit(limit).all()
    
    def get_by_model(self, model_id: str) -> List[ApprovalWorkflow]:
        """Get all approval workflows for a model."""
        from .models import ModelRecord
        
        model = self.session.query(ModelRecord).filter(
            ModelRecord.model_id == model_id
        ).first()
        
        if not model:
            return []
        
        return self.session.query(ApprovalWorkflow).filter(
            ApprovalWorkflow.model_id == model.id
        ).order_by(desc(ApprovalWorkflow.created_at)).all()
    
    def create_approval_request(
        self,
        model_id: str,
        requested_by: str,
        target_status: ModelStatus,
        request_notes: Optional[str] = None,
        required_levels: int = 1,
        approver_roles: Optional[List[str]] = None,
        expires_in_hours: Optional[int] = 72
    ) -> ApprovalWorkflow:
        """
        Create a new approval request.
        
        Args:
            model_id: Model to approve
            requested_by: User requesting approval
            target_status: Target status after approval
            request_notes: Notes for approvers
            required_levels: Number of approval levels required
            approver_roles: Roles that can approve each level
            expires_in_hours: Hours until request expires
        """
        from .models import ModelRecord
        
        # Get model record
        model = self.session.query(ModelRecord).filter(
            ModelRecord.model_id == model_id
        ).first()
        
        if not model:
            raise ValueError(f"Model not found: {model_id}")
        
        # Check for existing pending approval
        existing = self.session.query(ApprovalWorkflow).filter(
            and_(
                ApprovalWorkflow.model_id == model.id,
                ApprovalWorkflow.status == ApprovalStatus.PENDING
            )
        ).first()
        
        if existing:
            raise ValueError(f"Pending approval already exists for model {model_id}")
        
        # Create workflow
        workflow = self.create(
            model_id=model.id,
            requested_by=requested_by,
            request_notes=request_notes,
            target_status=target_status,
            required_levels=required_levels,
            approval_level=1,
            status=ApprovalStatus.PENDING,
            expires_at=datetime.utcnow() + timedelta(hours=expires_in_hours) if expires_in_hours else None
        )
        
        # Create approval steps
        if approver_roles:
            for i, role in enumerate(approver_roles[:required_levels], 1):
                step = ApprovalStep(
                    workflow_id=workflow.id,
                    level=i,
                    approver_role=role,
                    status=ApprovalStatus.PENDING
                )
                self.session.add(step)
        else:
            # Default single-level approval
            step = ApprovalStep(
                workflow_id=workflow.id,
                level=1,
                approver_role='reviewer',
                status=ApprovalStatus.PENDING
            )
            self.session.add(step)
        
        logger.info(f"Approval request created for model {model_id} by {requested_by}")
        return workflow
    
    def approve(
        self,
        workflow_id: str,
        approver: str,
        notes: Optional[str] = None,
        level: Optional[int] = None
    ) -> ApprovalWorkflow:
        """
        Approve an approval request.
        
        For multi-level approvals, advances to next level or completes.
        """
        workflow = self.get_by_workflow_id(workflow_id)
        if not workflow:
            raise ValueError(f"Workflow not found: {workflow_id}")
        
        if workflow.status != ApprovalStatus.PENDING:
            raise ValueError(f"Workflow is not pending: {workflow.status}")
        
        # Check expiration
        if workflow.expires_at and workflow.expires_at < datetime.utcnow():
            workflow.status = ApprovalStatus.CANCELLED
            self.session.flush()
            raise ValueError("Approval request has expired")
        
        # Find the appropriate step to approve
        if level:
            step = self.session.query(ApprovalStep).filter(
                and_(
                    ApprovalStep.workflow_id == workflow.id,
                    ApprovalStep.level == level
                )
            ).first()
        else:
            # Get next pending step
            step = self.session.query(ApprovalStep).filter(
                and_(
                    ApprovalStep.workflow_id == workflow.id,
                    ApprovalStep.status == ApprovalStatus.PENDING
                )
            ).order_by(asc(ApprovalStep.level)).first()
        
        if not step:
            raise ValueError("No pending approval step found")
        
        # Approve the step
        step.status = ApprovalStatus.APPROVED
        step.approver_user = approver
        step.approved_at = datetime.utcnow()
        step.notes = notes
        
        # Check if all levels approved
        workflow.approval_level += 1
        
        if workflow.approval_level > workflow.required_levels:
            # All levels approved - complete workflow
            workflow.status = ApprovalStatus.APPROVED
            workflow.approved_by = approver
            workflow.approved_at = datetime.utcnow()
            workflow.approval_notes = notes
            
            # Transition model status
            model_repo = ModelRepository(self.session)
            model = self.session.query(ModelRecord).get(workflow.model_id)
            if model:
                model_repo.transition_status(
                    model.model_id,
                    workflow.target_status,
                    approver,
                    f"Approved via workflow {workflow_id}"
                )
        
        logger.info(f"Workflow {workflow_id} approved at level {step.level} by {approver}")
        return workflow
    
    def reject(
        self,
        workflow_id: str,
        rejector: str,
        reason: str
    ) -> ApprovalWorkflow:
        """Reject an approval request."""
        workflow = self.get_by_workflow_id(workflow_id)
        if not workflow:
            raise ValueError(f"Workflow not found: {workflow_id}")
        
        if workflow.status != ApprovalStatus.PENDING:
            raise ValueError(f"Workflow is not pending: {workflow.status}")
        
        workflow.status = ApprovalStatus.REJECTED
        workflow.rejected_by = rejector
        workflow.rejected_at = datetime.utcnow()
        workflow.rejection_reason = reason
        
        # Mark all pending steps as rejected
        pending_steps = self.session.query(ApprovalStep).filter(
            and_(
                ApprovalStep.workflow_id == workflow.id,
                ApprovalStep.status == ApprovalStatus.PENDING
            )
        ).all()
        
        for step in pending_steps:
            step.status = ApprovalStatus.REJECTED
        
        logger.info(f"Workflow {workflow_id} rejected by {rejector}: {reason}")
        return workflow
    
    def cancel(self, workflow_id: str, reason: str) -> ApprovalWorkflow:
        """Cancel an approval request."""
        workflow = self.get_by_workflow_id(workflow_id)
        if not workflow:
            raise ValueError(f"Workflow not found: {workflow_id}")
        
        workflow.status = ApprovalStatus.CANCELLED
        logger.info(f"Workflow {workflow_id} cancelled: {reason}")
        return workflow


class AuditRepository(BaseRepository[AuditLog]):
    """
    Repository for audit logs.
    
    Provides comprehensive audit trail functionality.
    """
    
    def __init__(self, session: Session):
        super().__init__(session, AuditLog)
    
    def log_action(
        self,
        action: str,
        resource_type: str,
        resource_id: str,
        actor: str,
        model_id: Optional[int] = None,
        old_value: Optional[Dict] = None,
        new_value: Optional[Dict] = None,
        details: Optional[Dict] = None,
        actor_ip: Optional[str] = None,
        correlation_id: Optional[str] = None,
        success: bool = True,
        error_message: Optional[str] = None
    ) -> AuditLog:
        """
        Log an auditable action.
        
        Args:
            action: Action type (e.g., 'model_create', 'status_transition')
            resource_type: Type of resource (e.g., 'model', 'approval')
            resource_id: ID of the affected resource
            actor: User performing the action
            model_id: Related model ID (if applicable)
            old_value: Previous value (for updates)
            new_value: New value (for updates)
            details: Additional context
            actor_ip: IP address of actor
            correlation_id: ID to link related actions
            success: Whether action succeeded
            error_message: Error message if failed
        """
        log = self.create(
            timestamp=datetime.utcnow(),
            action=action,
            resource_type=resource_type,
            resource_id=resource_id,
            actor=actor,
            model_id=model_id,
            old_value=old_value,
            new_value=new_value,
            details=details,
            actor_ip=actor_ip,
            correlation_id=correlation_id,
            success=success,
            error_message=error_message
        )
        
        logger.debug(f"Audit log created: {action} by {actor} on {resource_type}/{resource_id}")
        return log
    
    def get_by_resource(
        self,
        resource_type: str,
        resource_id: str,
        skip: int = 0,
        limit: int = 100
    ) -> List[AuditLog]:
        """Get audit logs for a specific resource."""
        return self.session.query(AuditLog).filter(
            and_(
                AuditLog.resource_type == resource_type,
                AuditLog.resource_id == resource_id
            )
        ).order_by(desc(AuditLog.timestamp)).offset(skip).limit(limit).all()
    
    def get_by_actor(
        self,
        actor: str,
        skip: int = 0,
        limit: int = 100
    ) -> List[AuditLog]:
        """Get audit logs by actor."""
        return self.session.query(AuditLog).filter(
            AuditLog.actor == actor
        ).order_by(desc(AuditLog.timestamp)).offset(skip).limit(limit).all()
    
    def get_by_model(self, model_id: str, skip: int = 0, limit: int = 100) -> List[AuditLog]:
        """Get audit logs for a model."""
        from .models import ModelRecord
        
        model = self.session.query(ModelRecord).filter(
            ModelRecord.model_id == model_id
        ).first()
        
        if not model:
            return []
        
        return self.session.query(AuditLog).filter(
            AuditLog.model_id == model.id
        ).order_by(desc(AuditLog.timestamp)).offset(skip).limit(limit).all()
    
    def get_by_action(
        self,
        action: str,
        skip: int = 0,
        limit: int = 100
    ) -> List[AuditLog]:
        """Get audit logs by action type."""
        return self.session.query(AuditLog).filter(
            AuditLog.action == action
        ).order_by(desc(AuditLog.timestamp)).offset(skip).limit(limit).all()
    
    def get_by_date_range(
        self,
        start_date: datetime,
        end_date: datetime,
        skip: int = 0,
        limit: int = 100
    ) -> List[AuditLog]:
        """Get audit logs within date range."""
        return self.session.query(AuditLog).filter(
            and_(
                AuditLog.timestamp >= start_date,
                AuditLog.timestamp <= end_date
            )
        ).order_by(desc(AuditLog.timestamp)).offset(skip).limit(limit).all()
    
    def get_by_correlation_id(self, correlation_id: str) -> List[AuditLog]:
        """Get all logs with same correlation ID."""
        return self.session.query(AuditLog).filter(
            AuditLog.correlation_id == correlation_id
        ).order_by(asc(AuditLog.timestamp)).all()


class PerformanceRepository(BaseRepository[PerformanceRecord]):
    """Repository for performance records."""
    
    def __init__(self, session: Session):
        super().__init__(session, PerformanceRecord)
    
    def get_by_model(
        self,
        model_id: str,
        skip: int = 0,
        limit: int = 100
    ) -> List[PerformanceRecord]:
        """Get performance records for a model."""
        from .models import ModelRecord
        
        model = self.session.query(ModelRecord).filter(
            ModelRecord.model_id == model_id
        ).first()
        
        if not model:
            return []
        
        return self.session.query(PerformanceRecord).filter(
            PerformanceRecord.model_id == model.id
        ).order_by(desc(PerformanceRecord.measured_at)).offset(skip).limit(limit).all()
    
    def get_latest(self, model_id: str) -> Optional[PerformanceRecord]:
        """Get latest performance record for a model."""
        records = self.get_by_model(model_id, limit=1)
        return records[0] if records else None
    
    def log_performance(
        self,
        model_id: str,
        metrics: Dict[str, float],
        sample_size: Optional[int] = None,
        drift_detected: bool = False,
        drift_details: Optional[Dict] = None,
        alert_triggered: bool = False,
        alert_details: Optional[Dict] = None
    ) -> PerformanceRecord:
        """Log a performance measurement."""
        from .models import ModelRecord
        
        model = self.session.query(ModelRecord).filter(
            ModelRecord.model_id == model_id
        ).first()
        
        if not model:
            raise ValueError(f"Model not found: {model_id}")
        
        record = self.create(
            model_id=model.id,
            measured_at=datetime.utcnow(),
            metrics=metrics,
            sample_size=sample_size,
            drift_detected=drift_detected,
            drift_details=drift_details,
            alert_triggered=alert_triggered,
            alert_details=alert_details
        )
        
        logger.info(f"Performance logged for model {model_id}")
        return record
    
    def get_performance_trend(
        self,
        model_id: str,
        metric: str,
        limit: int = 30
    ) -> List[Dict[str, Any]]:
        """Get performance trend for a specific metric."""
        records = self.get_by_model(model_id, limit=limit)
        
        trend = []
        for record in reversed(records):
            if metric in (record.metrics or {}):
                trend.append({
                    'timestamp': record.measured_at.isoformat(),
                    'value': record.metrics[metric],
                    'drift_detected': record.drift_detected,
                    'alert_triggered': record.alert_triggered
                })
        
        return trend