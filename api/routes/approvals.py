"""
Approval Workflow API Routes
============================

REST API endpoints for approval workflow operations.

Author: Randy Tran
"""

from fastapi import APIRouter, Depends, HTTPException, Query, status, BackgroundTasks
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
from typing import List, Optional
from datetime import datetime

from database.session import get_session
from database.repositories import ApprovalRepository, ModelRepository, AuditRepository
from database.models import ApprovalStatus, ModelStatus
from approvals.notifications import NotificationService, NotificationChannel
from pydantic import BaseModel, Field


router = APIRouter(prefix="/approvals", tags=["Approvals"])
security = HTTPBearer()


# Pydantic models
class ApprovalRequest(BaseModel):
    """Approval request."""
    model_id: str = Field(..., description="Model to approve")
    target_status: str = Field(default="production", description="Target status after approval")
    notes: Optional[str] = Field(None, description="Request notes")
    required_levels: Optional[int] = Field(default=1, description="Number of approval levels required")
    approver_roles: Optional[List[str]] = Field(None, description="Required approver roles")


class ApprovalDecision(BaseModel):
    """Approval/rejection decision."""
    approved: bool = Field(..., description="Whether approved")
    notes: Optional[str] = Field(None, description="Decision notes")
    level: Optional[int] = Field(None, description="Approval level (for multi-level)")


class ApprovalResponse(BaseModel):
    """Approval workflow response."""
    id: int
    workflow_id: str
    model_id: str
    status: str
    requested_by: str
    target_status: str
    approval_level: int
    required_levels: int
    request_notes: Optional[str]
    approved_by: Optional[str]
    approved_at: Optional[str]
    approval_notes: Optional[str]
    rejected_by: Optional[str]
    rejected_at: Optional[str]
    rejection_reason: Optional[str]
    created_at: str
    updated_at: str


class ApprovalSummary(BaseModel):
    """Approval summary."""
    total_pending: int
    total_approved: int
    total_rejected: int
    pending_for_user: int


def get_current_user(credentials: HTTPAuthorizationCredentials = Depends(security)) -> str:
    """Extract user from token (simplified)."""
    return "user_from_token"


def get_notification_service() -> NotificationService:
    """Get notification service instance."""
    # In production, configure with actual settings
    return NotificationService()


@router.post("", response_model=ApprovalResponse, status_code=status.HTTP_201_CREATED)
def create_approval_request(
    request: ApprovalRequest,
    background_tasks: BackgroundTasks,
    user: str = Depends(get_current_user),
    session = Depends(get_session),
    notification_service: NotificationService = Depends(get_notification_service)
):
    """
    Create a new approval request.
    
    Initiates an approval workflow for model promotion.
    """
    approval_repo = ApprovalRepository(session)
    model_repo = ModelRepository(session)
    audit_repo = AuditRepository(session)
    
    # Validate model exists
    model = model_repo.get_by_model_id(request.model_id)
    if not model:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Model '{request.model_id}' not found"
        )
    
    # Validate target status
    try:
        target_status = ModelStatus(request.target_status.lower())
    except ValueError:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Invalid target status. Valid values: {[s.value for s in ModelStatus]}"
        )
    
    # Check for existing pending approval
    existing = approval_repo.get_pending_for_model(request.model_id)
    if existing:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Pending approval already exists for model '{request.model_id}'"
        )
    
    try:
        workflow = approval_repo.create_approval_request(
            model_id=request.model_id,
            requested_by=user,
            target_status=target_status,
            request_notes=request.notes,
            required_levels=request.required_levels or 1,
            approver_roles=request.approver_roles
        )
        
        audit_repo.log_action(
            action='approval_request_create',
            resource_type='approval_workflow',
            resource_id=workflow.workflow_id,
            actor=user,
            details={
                'model_id': request.model_id,
                'target_status': request.target_status
            }
        )
        
        session.commit()
        
        # Send notification in background
        # background_tasks.add_task(
        #     notification_service.notify_approval_request,
        #     model_id=request.model_id,
        #     model_name=model.algorithm,
        #     requested_by=user,
        #     approvers=['approvers@example.com'],  # Get from config
        #     workflow_id=workflow.workflow_id,
        #     notes=request.notes
        # )
        
        return ApprovalResponse(**workflow.to_dict())
        
    except ValueError as e:
        session.rollback()
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(e))


@router.get("", response_model=List[ApprovalResponse])
def list_approvals(
    status: Optional[str] = Query(None, description="Filter by status"),
    requested_by: Optional[str] = Query(None, description="Filter by requester"),
    model_id: Optional[str] = Query(None, description="Filter by model"),
    skip: int = Query(0, ge=0),
    limit: int = Query(50, ge=1, le=100),
    session = Depends(get_session)
):
    """
    List approval workflows with optional filtering.
    """
    approval_repo = ApprovalRepository(session)
    
    filters = {}
    if status:
        try:
            filters['status'] = ApprovalStatus(status.lower())
        except ValueError:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Invalid status. Valid values: {[s.value for s in ApprovalStatus]}"
            )
    
    workflows = approval_repo.search(
        status=filters.get('status'),
        requested_by=requested_by,
        model_id=model_id,
        skip=skip,
        limit=limit
    )
    
    return [ApprovalResponse(**w.to_dict()) for w in workflows]


@router.get("/pending", response_model=List[ApprovalResponse])
def list_pending_approvals(
    session = Depends(get_session)
):
    """
    List all pending approval requests.
    
    Returns workflows awaiting approval.
    """
    approval_repo = ApprovalRepository(session)
    workflows = approval_repo.get_pending_approvals()
    return [ApprovalResponse(**w.to_dict()) for w in workflows]


@router.get("/summary", response_model=ApprovalSummary)
def get_approval_summary(
    user: str = Depends(get_current_user),
    session = Depends(get_session)
):
    """
    Get approval workflow summary statistics.
    """
    approval_repo = ApprovalRepository(session)
    summary = approval_repo.get_summary(user)
    return ApprovalSummary(**summary)


@router.get("/{workflow_id}", response_model=ApprovalResponse)
def get_approval(
    workflow_id: str,
    session = Depends(get_session)
):
    """
    Get a specific approval workflow.
    """
    approval_repo = ApprovalRepository(session)
    workflow = approval_repo.get_by_workflow_id(workflow_id)
    
    if not workflow:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Approval workflow '{workflow_id}' not found"
        )
    
    return ApprovalResponse(**workflow.to_dict())


@router.post("/{workflow_id}/decide", response_model=ApprovalResponse)
def make_decision(
    workflow_id: str,
    decision: ApprovalDecision,
    background_tasks: BackgroundTasks,
    user: str = Depends(get_current_user),
    session = Depends(get_session),
    notification_service: NotificationService = Depends(get_notification_service)
):
    """
    Make an approval decision.
    
    Approve or reject the workflow. For multi-level workflows,
    partial approvals advance to the next level.
    """
    approval_repo = ApprovalRepository(session)
    model_repo = ModelRepository(session)
    audit_repo = AuditRepository(session)
    
    workflow = approval_repo.get_by_workflow_id(workflow_id)
    if not workflow:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Approval workflow '{workflow_id}' not found"
        )
    
    if workflow.status != ApprovalStatus.PENDING:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Workflow is already {workflow.status.value}"
        )
    
    try:
        if decision.approved:
            updated = approval_repo.approve(
                workflow_id=workflow_id,
                approver=user,
                notes=decision.notes,
                level=decision.level
            )
            
            audit_repo.log_action(
                action='approval_approve',
                resource_type='approval_workflow',
                resource_id=workflow_id,
                actor=user,
                details={'level': decision.level, 'notes': decision.notes}
            )
            
            # If fully approved, send notification
            if updated.status == ApprovalStatus.APPROVED:
                model = model_repo.get_by_model_id(updated.model_id)
                # background_tasks.add_task(
                #     notification_service.notify_approval_completed,
                #     model_id=updated.model_id,
                #     approved=True,
                #     approver=user,
                #     notes=decision.notes,
                #     recipients=[updated.requested_by]
                # )
        else:
            updated = approval_repo.reject(
                workflow_id=workflow_id,
                rejected_by=user,
                reason=decision.notes
            )
            
            audit_repo.log_action(
                action='approval_reject',
                resource_type='approval_workflow',
                resource_id=workflow_id,
                actor=user,
                details={'reason': decision.notes}
            )
            
            # Send rejection notification
            # background_tasks.add_task(
            #     notification_service.notify_approval_completed,
            #     model_id=updated.model_id,
            #     approved=False,
            #     approver=user,
            #     notes=decision.notes,
            #     recipients=[updated.requested_by]
            # )
        
        session.commit()
        return ApprovalResponse(**updated.to_dict())
        
    except ValueError as e:
        session.rollback()
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(e))


@router.post("/{workflow_id}/cancel", response_model=ApprovalResponse)
def cancel_approval(
    workflow_id: str,
    reason: Optional[str] = Query(None, description="Cancellation reason"),
    user: str = Depends(get_current_user),
    session = Depends(get_session)
):
    """
    Cancel a pending approval request.
    
    Only the requester or admin can cancel.
    """
    approval_repo = ApprovalRepository(session)
    audit_repo = AuditRepository(session)
    
    workflow = approval_repo.get_by_workflow_id(workflow_id)
    if not workflow:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Approval workflow '{workflow_id}' not found"
        )
    
    if workflow.status != ApprovalStatus.PENDING:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Cannot cancel workflow in {workflow.status.value} status"
        )
    
    # Check permission (requester or admin)
    if workflow.requested_by != user:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Only the requester can cancel the approval"
        )
    
    try:
        cancelled = approval_repo.cancel(workflow_id, user, reason)
        
        audit_repo.log_action(
            action='approval_cancel',
            resource_type='approval_workflow',
            resource_id=workflow_id,
            actor=user,
            details={'reason': reason}
        )
        
        session.commit()
        return ApprovalResponse(**cancelled.to_dict())
        
    except ValueError as e:
        session.rollback()
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(e))


@router.get("/{workflow_id}/steps")
def get_approval_steps(
    workflow_id: str,
    session = Depends(get_session)
):
    """
    Get approval steps for a multi-level workflow.
    """
    approval_repo = ApprovalRepository(session)
    
    workflow = approval_repo.get_by_workflow_id(workflow_id)
    if not workflow:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Approval workflow '{workflow_id}' not found"
        )
    
    steps = approval_repo.get_steps(workflow_id)
    return [{
        'level': step.level,
        'approver_role': step.approver_role,
        'approver_user': step.approver_user,
        'status': step.status.value,
        'approved_at': step.approved_at.isoformat() if step.approved_at else None,
        'notes': step.notes
    } for step in steps]


@router.get("/model/{model_id}/pending", response_model=Optional[ApprovalResponse])
def get_pending_for_model(
    model_id: str,
    session = Depends(get_session)
):
    """
    Get pending approval for a specific model.
    """
    approval_repo = ApprovalRepository(session)
    workflow = approval_repo.get_pending_for_model(model_id)
    
    if workflow:
        return ApprovalResponse(**workflow.to_dict())
    return None