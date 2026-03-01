"""
Unit Tests for Database Repositories
=====================================

Tests for the repository pattern implementation.

Author: Randy Tran
"""

import pytest
from datetime import datetime, timedelta
from typing import Generator
import uuid

from sqlalchemy import create_engine
from sqlalchemy.orm import Session, sessionmaker

from database.models import (
    Base, ModelRecord, StatusHistory, ApprovalWorkflow, ApprovalStep,
    AuditLog, PerformanceRecord, NotificationTemplate,
    ModelStatus, ApprovalStatus, NotificationType
)
from database.repositories import (
    BaseRepository, ModelRepository, ApprovalRepository,
    AuditRepository, PerformanceRepository
)


# Test fixtures
@pytest.fixture
def db_session() -> Generator[Session, None, None]:
    """Create an in-memory SQLite database for testing."""
    engine = create_engine('sqlite:///:memory:')
    Base.metadata.create_all(engine)
    
    SessionLocal = sessionmaker(bind=engine)
    session = SessionLocal()
    
    yield session
    
    session.close()


@pytest.fixture
def model_repo(db_session: Session) -> ModelRepository:
    """Create a ModelRepository instance."""
    return ModelRepository(db_session)


@pytest.fixture
def approval_repo(db_session: Session) -> ApprovalRepository:
    """Create an ApprovalRepository instance."""
    return ApprovalRepository(db_session)


@pytest.fixture
def audit_repo(db_session: Session) -> AuditRepository:
    """Create an AuditRepository instance."""
    return AuditRepository(db_session)


@pytest.fixture
def performance_repo(db_session: Session) -> PerformanceRepository:
    """Create a PerformanceRepository instance."""
    return PerformanceRepository(db_session)


@pytest.fixture
def sample_model_data() -> dict:
    """Sample model data for testing."""
    return {
        'model_id': f'test_model_{uuid.uuid4().hex[:8]}',
        'algorithm': 'random_forest',
        'features': ['feature_1', 'feature_2', 'feature_3'],
        'metrics': {'accuracy': 0.95, 'f1': 0.92},
        'owner': 'test_user',
        'hyperparameters': {'n_estimators': 100, 'max_depth': 10},
        'description': 'Test model for unit testing',
        'version': '1.0.0',
        'tags': ['test', 'classification']
    }


class TestBaseRepository:
    """Tests for BaseRepository."""
    
    def test_get_by_id(self, db_session: Session):
        """Test getting entity by ID."""
        repo = BaseRepository(db_session, ModelRecord)
        
        # Create a model
        model = ModelRecord(
            model_id='test_model_1',
            algorithm='test_algo',
            features=['f1'],
            metrics={'acc': 0.9},
            owner='user1',
            status=ModelStatus.DEVELOPMENT
        )
        db_session.add(model)
        db_session.flush()
        
        # Get by ID
        result = repo.get_by_id(model.id)
        assert result is not None
        assert result.model_id == 'test_model_1'
    
    def test_get_all(self, db_session: Session):
        """Test getting all entities with pagination."""
        repo = BaseRepository(db_session, ModelRecord)
        
        # Create multiple models
        for i in range(5):
            model = ModelRecord(
                model_id=f'model_{i}',
                algorithm='test_algo',
                features=[],
                metrics={},
                owner='user1',
                status=ModelStatus.DEVELOPMENT
            )
            db_session.add(model)
        db_session.flush()
        
        # Get all with pagination
        results = repo.get_all(skip=0, limit=3)
        assert len(results) == 3
        
        results = repo.get_all(skip=3, limit=3)
        assert len(results) == 2
    
    def test_count(self, db_session: Session):
        """Test counting entities."""
        repo = BaseRepository(db_session, ModelRecord)
        
        # Create models
        for i in range(3):
            model = ModelRecord(
                model_id=f'count_model_{i}',
                algorithm='test',
                features=[],
                metrics={},
                owner='user1',
                status=ModelStatus.DEVELOPMENT
            )
            db_session.add(model)
        db_session.flush()
        
        assert repo.count() == 3


class TestModelRepository:
    """Tests for ModelRepository."""
    
    def test_register_model(self, model_repo: ModelRepository, sample_model_data: dict):
        """Test registering a new model."""
        model = model_repo.register_model(**sample_model_data)
        
        assert model.id is not None
        assert model.model_id == sample_model_data['model_id']
        assert model.status == ModelStatus.DEVELOPMENT
        assert model.owner == sample_model_data['owner']
        
        # Verify status history was created
        db_session = model_repo.session
        history = db_session.query(StatusHistory).filter(
            StatusHistory.model_id == model.id
        ).first()
        assert history is not None
        assert history.to_status == ModelStatus.DEVELOPMENT
    
    def test_register_duplicate_model_raises_error(self, model_repo: ModelRepository, sample_model_data: dict):
        """Test that registering duplicate model raises error."""
        model_repo.register_model(**sample_model_data)
        
        with pytest.raises(ValueError, match="already exists"):
            model_repo.register_model(**sample_model_data)
    
    def test_get_by_model_id(self, model_repo: ModelRepository, sample_model_data: dict):
        """Test getting model by model_id."""
        model_repo.register_model(**sample_model_data)
        
        result = model_repo.get_by_model_id(sample_model_data['model_id'])
        assert result is not None
        assert result.model_id == sample_model_data['model_id']
    
    def test_get_by_status(self, model_repo: ModelRepository):
        """Test getting models by status."""
        # Create models with different statuses
        for i, status in enumerate([ModelStatus.DEVELOPMENT, ModelStatus.PRODUCTION, ModelStatus.DEVELOPMENT]):
            model = ModelRecord(
                model_id=f'status_model_{i}',
                algorithm='test',
                features=[],
                metrics={},
                owner='user1',
                status=status
            )
            model_repo.session.add(model)
        model_repo.session.flush()
        
        # Get by status
        dev_models = model_repo.get_by_status(ModelStatus.DEVELOPMENT)
        assert len(dev_models) == 2
        
        prod_models = model_repo.get_by_status(ModelStatus.PRODUCTION)
        assert len(prod_models) == 1
    
    def test_get_by_owner(self, model_repo: ModelRepository):
        """Test getting models by owner."""
        # Create models with different owners
        for i, owner in enumerate(['alice', 'bob', 'alice']):
            model = ModelRecord(
                model_id=f'owner_model_{i}',
                algorithm='test',
                features=[],
                metrics={},
                owner=owner,
                status=ModelStatus.DEVELOPMENT
            )
            model_repo.session.add(model)
        model_repo.session.flush()
        
        alice_models = model_repo.get_by_owner('alice')
        assert len(alice_models) == 2
        
        bob_models = model_repo.get_by_owner('bob')
        assert len(bob_models) == 1
    
    def test_get_production_models(self, model_repo: ModelRepository):
        """Test getting production models."""
        # Create models
        for i in range(3):
            is_prod = i == 0
            model = ModelRecord(
                model_id=f'prod_model_{i}',
                algorithm='test',
                features=[],
                metrics={},
                owner='user1',
                status=ModelStatus.PRODUCTION if is_prod else ModelStatus.DEVELOPMENT,
                is_production=is_prod
            )
            model_repo.session.add(model)
        model_repo.session.flush()
        
        prod_models = model_repo.get_production_models()
        assert len(prod_models) == 1
        assert prod_models[0].is_production
    
    def test_transition_status(self, model_repo: ModelRepository, sample_model_data: dict):
        """Test transitioning model status."""
        model = model_repo.register_model(**sample_model_data)
        
        # Transition to staging
        updated = model_repo.transition_status(
            sample_model_data['model_id'],
            ModelStatus.STAGING,
            'test_user',
            'Ready for staging'
        )
        
        assert updated.status == ModelStatus.STAGING
        
        # Verify history was created
        history = model_repo.get_status_history(sample_model_data['model_id'])
        assert len(history) == 2  # Initial + transition
    
    def test_transition_to_production(self, model_repo: ModelRepository, sample_model_data: dict):
        """Test transitioning to production sets is_production flag."""
        model = model_repo.register_model(**sample_model_data)
        
        updated = model_repo.transition_status(
            sample_model_data['model_id'],
            ModelStatus.PRODUCTION,
            'approver'
        )
        
        assert updated.status == ModelStatus.PRODUCTION
        assert updated.is_production
        assert updated.approver == 'approver'
        assert updated.approval_date is not None
    
    def test_deprecate_model(self, model_repo: ModelRepository, sample_model_data: dict):
        """Test deprecating a model."""
        model = model_repo.register_model(**sample_model_data)
        
        # First transition to production
        model_repo.transition_status(
            sample_model_data['model_id'],
            ModelStatus.PRODUCTION,
            'approver'
        )
        
        # Then deprecate
        deprecated = model_repo.deprecate_model(
            sample_model_data['model_id'],
            'admin',
            'No longer needed'
        )
        
        assert deprecated.status == ModelStatus.DEPRECATED
        assert not deprecated.is_production
        assert deprecated.deprecation_reason == 'No longer needed'
        assert deprecated.deprecated_by == 'admin'
    
    def test_search_models(self, model_repo: ModelRepository):
        """Test searching models with filters."""
        # Create various models
        models = [
            ModelRecord(model_id='rf_model_1', algorithm='random_forest', features=[], metrics={}, owner='alice', status=ModelStatus.DEVELOPMENT, tags=['classification']),
            ModelRecord(model_id='rf_model_2', algorithm='random_forest', features=[], metrics={}, owner='bob', status=ModelStatus.PRODUCTION, tags=['classification'], is_production=True),
            ModelRecord(model_id='xgb_model_1', algorithm='xgboost', features=[], metrics={}, owner='alice', status=ModelStatus.DEVELOPMENT, tags=['regression']),
        ]
        for m in models:
            model_repo.session.add(m)
        model_repo.session.flush()
        
        # Search by query
        results = model_repo.search(query='rf_model')
        assert len(results) == 2
        
        # Search by algorithm
        results = model_repo.search(algorithm='xgboost')
        assert len(results) == 1
        
        # Search by owner
        results = model_repo.search(owner='alice')
        assert len(results) == 2
        
        # Search by status
        results = model_repo.search(status=ModelStatus.PRODUCTION)
        assert len(results) == 1
    
    def test_get_summary(self, model_repo: ModelRepository):
        """Test getting registry summary."""
        # Create models with different statuses
        for i, status in enumerate([ModelStatus.DEVELOPMENT, ModelStatus.PRODUCTION, ModelStatus.DEPRECATED]):
            model = ModelRecord(
                model_id=f'summary_model_{i}',
                algorithm='test',
                features=[],
                metrics={},
                owner='user1',
                status=status,
                is_production=(status == ModelStatus.PRODUCTION)
            )
            model_repo.session.add(model)
        model_repo.session.flush()
        
        summary = model_repo.get_summary()
        
        assert summary['total_models'] == 3
        assert summary['status_counts']['development'] == 1
        assert summary['status_counts']['production'] == 1
        assert summary['status_counts']['deprecated'] == 1
        assert summary['production_models'] == 1


class TestApprovalRepository:
    """Tests for ApprovalRepository."""
    
    @pytest.fixture
    def model_for_approval(self, model_repo: ModelRepository) -> ModelRecord:
        """Create a model for approval testing."""
        return model_repo.register_model(
            model_id='approval_test_model',
            algorithm='test',
            features=['f1'],
            metrics={'acc': 0.9},
            owner='requester'
        )
    
    def test_create_approval_request(self, approval_repo: ApprovalRepository, model_for_approval: ModelRecord):
        """Test creating an approval request."""
        workflow = approval_repo.create_approval_request(
            model_id='approval_test_model',
            requested_by='requester',
            target_status=ModelStatus.PRODUCTION,
            request_notes='Please approve for production'
        )
        
        assert workflow.id is not None
        assert workflow.status == ApprovalStatus.PENDING
        assert workflow.requested_by == 'requester'
        assert workflow.target_status == ModelStatus.PRODUCTION
    
    def test_create_approval_request_nonexistent_model(self, approval_repo: ApprovalRepository):
        """Test creating approval for nonexistent model raises error."""
        with pytest.raises(ValueError, match="Model not found"):
            approval_repo.create_approval_request(
                model_id='nonexistent',
                requested_by='user',
                target_status=ModelStatus.PRODUCTION
            )
    
    def test_create_duplicate_approval_request(self, approval_repo: ApprovalRepository, model_for_approval: ModelRecord):
        """Test that duplicate pending approvals raise error."""
        approval_repo.create_approval_request(
            model_id='approval_test_model',
            requested_by='user1',
            target_status=ModelStatus.PRODUCTION
        )
        
        with pytest.raises(ValueError, match="Pending approval already exists"):
            approval_repo.create_approval_request(
                model_id='approval_test_model',
                requested_by='user2',
                target_status=ModelStatus.PRODUCTION
            )
    
    def test_approve_workflow(self, approval_repo: ApprovalRepository, model_repo: ModelRepository, model_for_approval: ModelRecord):
        """Test approving a workflow."""
        workflow = approval_repo.create_approval_request(
            model_id='approval_test_model',
            requested_by='requester',
            target_status=ModelStatus.PRODUCTION
        )
        
        # Approve
        approved = approval_repo.approve(
            workflow.workflow_id,
            'approver',
            'Looks good'
        )
        
        assert approved.status == ApprovalStatus.APPROVED
        assert approved.approved_by == 'approver'
        
        # Verify model status was updated
        model = model_repo.get_by_model_id('approval_test_model')
        assert model.status == ModelStatus.PRODUCTION
    
    def test_reject_workflow(self, approval_repo: ApprovalRepository, model_for_approval: ModelRecord):
        """Test rejecting a workflow."""
        workflow = approval_repo.create_approval_request(
            model_id='approval_test_model',
            requested_by='requester',
            target_status=ModelStatus.PRODUCTION
        )
        
        # Reject
        rejected = approval_repo.reject(
            workflow.workflow_id,
            'reviewer',
            'Not ready for production'
        )
        
        assert rejected.status == ApprovalStatus.REJECTED
        assert rejected.rejected_by == 'reviewer'
        assert rejected.rejection_reason == 'Not ready for production'
    
    def test_get_pending_approvals(self, approval_repo: ApprovalRepository, model_repo: ModelRepository):
        """Test getting pending approvals."""
        # Create multiple models and approval requests
        for i in range(3):
            model_repo.register_model(
                model_id=f'pending_model_{i}',
                algorithm='test',
                features=[],
                metrics={},
                owner='user1'
            )
            approval_repo.create_approval_request(
                model_id=f'pending_model_{i}',
                requested_by='user1',
                target_status=ModelStatus.PRODUCTION
            )
        
        pending = approval_repo.get_pending_approvals()
        assert len(pending) == 3
    
    def test_multi_level_approval(self, approval_repo: ApprovalRepository, model_for_approval: ModelRecord):
        """Test multi-level approval workflow."""
        workflow = approval_repo.create_approval_request(
            model_id='approval_test_model',
            requested_by='requester',
            target_status=ModelStatus.PRODUCTION,
            required_levels=2,
            approver_roles=['lead_ds', 'ml_engineer']
        )
        
        # Verify steps were created
        assert len(workflow.approval_steps) == 2
        
        # First level approval
        approved = approval_repo.approve(
            workflow.workflow_id,
            'lead_ds_user',
            'Approved by lead',
            level=1
        )
        
        assert approved.approval_level == 2
        assert approved.status == ApprovalStatus.PENDING  # Still pending
        
        # Second level approval
        approved = approval_repo.approve(
            workflow.workflow_id,
            'ml_eng_user',
            'Approved by engineer',
            level=2
        )
        
        assert approved.status == ApprovalStatus.APPROVED


class TestAuditRepository:
    """Tests for AuditRepository."""
    
    def test_log_action(self, audit_repo: AuditRepository):
        """Test logging an action."""
        log = audit_repo.log_action(
            action='model_create',
            resource_type='model',
            resource_id='model_123',
            actor='user1',
            details={'model_name': 'test_model'}
        )
        
        assert log.id is not None
        assert log.action == 'model_create'
        assert log.actor == 'user1'
        assert log.success is True
    
    def test_log_failed_action(self, audit_repo: AuditRepository):
        """Test logging a failed action."""
        log = audit_repo.log_action(
            action='model_delete',
            resource_type='model',
            resource_id='model_123',
            actor='user1',
            success=False,
            error_message='Model not found'
        )
        
        assert log.success is False
        assert log.error_message == 'Model not found'
    
    def test_get_by_resource(self, audit_repo: AuditRepository):
        """Test getting logs by resource."""
        # Create multiple logs
        for i in range(3):
            audit_repo.log_action(
                action=f'action_{i}',
                resource_type='model',
                resource_id='model_123',
                actor='user1'
            )
        
        logs = audit_repo.get_by_resource('model', 'model_123')
        assert len(logs) == 3
    
    def test_get_by_actor(self, audit_repo: AuditRepository):
        """Test getting logs by actor."""
        # Create logs for different actors
        for actor in ['alice', 'bob', 'alice']:
            audit_repo.log_action(
                action='test_action',
                resource_type='model',
                resource_id='model_1',
                actor=actor
            )
        
        alice_logs = audit_repo.get_by_actor('alice')
        assert len(alice_logs) == 2
        
        bob_logs = audit_repo.get_by_actor('bob')
        assert len(bob_logs) == 1
    
    def test_get_by_date_range(self, audit_repo: AuditRepository):
        """Test getting logs by date range."""
        # Create logs
        audit_repo.log_action(
            action='action_1',
            resource_type='model',
            resource_id='model_1',
            actor='user1'
        )
        
        start = datetime.utcnow() - timedelta(hours=1)
        end = datetime.utcnow() + timedelta(hours=1)
        
        logs = audit_repo.get_by_date_range(start, end)
        assert len(logs) >= 1
    
    def test_get_by_correlation_id(self, audit_repo: AuditRepository):
        """Test getting logs by correlation ID."""
        correlation_id = str(uuid.uuid4())
        
        # Create related logs
        for i in range(3):
            audit_repo.log_action(
                action=f'step_{i}',
                resource_type='workflow',
                resource_id=f'workflow_{i}',
                actor='user1',
                correlation_id=correlation_id
            )
        
        logs = audit_repo.get_by_correlation_id(correlation_id)
        assert len(logs) == 3


class TestPerformanceRepository:
    """Tests for PerformanceRepository."""
    
    @pytest.fixture
    def model_with_performance(self, model_repo: ModelRepository) -> ModelRecord:
        """Create a model for performance testing."""
        return model_repo.register_model(
            model_id='perf_test_model',
            algorithm='test',
            features=['f1'],
            metrics={'acc': 0.9},
            owner='user1'
        )
    
    def test_log_performance(self, performance_repo: PerformanceRepository, model_with_performance: ModelRecord):
        """Test logging performance."""
        record = performance_repo.log_performance(
            model_id='perf_test_model',
            metrics={'accuracy': 0.92, 'f1': 0.88},
            sample_size=1000,
            drift_detected=False
        )
        
        assert record.id is not None
        assert record.metrics['accuracy'] == 0.92
        assert record.sample_size == 1000
    
    def test_log_performance_with_drift(self, performance_repo: PerformanceRepository, model_with_performance: ModelRecord):
        """Test logging performance with drift detection."""
        record = performance_repo.log_performance(
            model_id='perf_test_model',
            metrics={'accuracy': 0.75},
            drift_detected=True,
            drift_details={'feature_1': {'ks_statistic': 0.15, 'p_value': 0.01}},
            alert_triggered=True
        )
        
        assert record.drift_detected is True
        assert record.alert_triggered is True
        assert 'feature_1' in record.drift_details
    
    def test_get_by_model(self, performance_repo: PerformanceRepository, model_with_performance: ModelRecord):
        """Test getting performance records by model."""
        # Create multiple records
        for i in range(3):
            performance_repo.log_performance(
                model_id='perf_test_model',
                metrics={'accuracy': 0.9 - i * 0.01}
            )
        
        records = performance_repo.get_by_model('perf_test_model')
        assert len(records) == 3
    
    def test_get_latest(self, performance_repo: PerformanceRepository, model_with_performance: ModelRecord):
        """Test getting latest performance record."""
        # Create multiple records
        for acc in [0.9, 0.91, 0.92]:
            performance_repo.log_performance(
                model_id='perf_test_model',
                metrics={'accuracy': acc}
            )
        
        latest = performance_repo.get_latest('perf_test_model')
        assert latest.metrics['accuracy'] == 0.92
    
    def test_get_performance_trend(self, performance_repo: PerformanceRepository, model_with_performance: ModelRecord):
        """Test getting performance trend."""
        # Create records
        for acc in [0.85, 0.88, 0.90, 0.91, 0.92]:
            performance_repo.log_performance(
                model_id='perf_test_model',
                metrics={'accuracy': acc}
            )
        
        trend = performance_repo.get_performance_trend('perf_test_model', 'accuracy', limit=5)
        
        assert len(trend) == 5
        # Trend should be ordered chronologically
        values = [t['value'] for t in trend]
        assert values == [0.85, 0.88, 0.90, 0.91, 0.92]
    
    def test_log_performance_nonexistent_model(self, performance_repo: PerformanceRepository):
        """Test logging performance for nonexistent model raises error."""
        with pytest.raises(ValueError, match="Model not found"):
            performance_repo.log_performance(
                model_id='nonexistent_model',
                metrics={'accuracy': 0.9}
            )


class TestModelRecordToDict:
    """Tests for model to_dict serialization."""
    
    def test_model_to_dict(self, model_repo: ModelRepository, sample_model_data: dict):
        """Test model serialization to dictionary."""
        model = model_repo.register_model(**sample_model_data)
        
        result = model.to_dict()
        
        assert result['model_id'] == sample_model_data['model_id']
        assert result['algorithm'] == sample_model_data['algorithm']
        assert result['owner'] == sample_model_data['owner']
        assert result['status'] == 'development'
        assert isinstance(result['created_at'], str)
        assert isinstance(result['training_date'], str)


class TestApprovalWorkflowToDict:
    """Tests for approval workflow to_dict serialization."""
    
    def test_workflow_to_dict(self, approval_repo: ApprovalRepository, model_repo: ModelRepository):
        """Test workflow serialization to dictionary."""
        model_repo.register_model(
            model_id='dict_test_model',
            algorithm='test',
            features=[],
            metrics={},
            owner='user1'
        )
        
        workflow = approval_repo.create_approval_request(
            model_id='dict_test_model',
            requested_by='requester',
            target_status=ModelStatus.PRODUCTION
        )
        
        result = workflow.to_dict()
        
        assert result['requested_by'] == 'requester'
        assert result['status'] == 'pending'
        assert result['target_status'] == 'production'
        assert isinstance(result['created_at'], str)


# Run tests
if __name__ == '__main__':
    pytest.main([__file__, '-v'])