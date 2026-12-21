from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Query, Request, Response
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.api.auth_deps import require_superadmin
from app.db.models import ROLE_SUPERADMIN, User, UserInvitation
from app.db.session import get_session
from app.schemas.admin import (
    AdminInvitationListResponse,
    AdminInvitationOut,
    AdminUserListResponse,
    AdminUserOut,
    InvitationStatusLiteral,
    InviteUserRequest,
    InviteUserResponse,
    RevokeSessionsResponse,
    RoleLiteral,
    UpdateUserRequest,
)
from app.services.auth_service import audit, revoke_user_sessions, utcnow
from app.services.invite_service import (
    InvalidEmailError,
    InvalidRoleError,
    InviteAlreadyUsedError,
    InviteNotFoundError,
    InviteRevokedError,
    PendingInviteExistsError,
    UserAlreadyExistsError,
    create_invitation,
    revoke_invitation,
)

router = APIRouter()


@router.get("/admin/users", response_model=AdminUserListResponse)
def list_users(
    _admin: Annotated[User, Depends(require_superadmin)],
    session: Annotated[Session, Depends(get_session)],
    role: Annotated[RoleLiteral | None, Query()] = None,
    is_active: Annotated[bool | None, Query()] = None,
    limit: Annotated[int, Query(ge=1, le=200)] = 50,
    offset: Annotated[int, Query(ge=0)] = 0,
):
    stmt = select(User)
    count_stmt = select(func.count()).select_from(User)

    if role is not None:
        stmt = stmt.where(User.role == role)
        count_stmt = count_stmt.where(User.role == role)
    if is_active is not None:
        stmt = stmt.where(User.is_active == is_active)
        count_stmt = count_stmt.where(User.is_active == is_active)

    total = int(session.scalar(count_stmt) or 0)
    users = session.scalars(stmt.order_by(User.id).limit(limit).offset(offset)).all()
    return AdminUserListResponse(
        items=[AdminUserOut.model_validate(u) for u in users],
        total=total,
    )


@router.post("/admin/users/invite", response_model=InviteUserResponse, status_code=201)
def invite_user(
    body: InviteUserRequest,
    request: Request,
    admin: Annotated[User, Depends(require_superadmin)],
    session: Annotated[Session, Depends(get_session)],
):
    """Create a single-use onboarding invite.

    Returns ``invite_token`` once; until email delivery is implemented, the superadmin must
    deliver this token to the invitee over an approved out-of-band channel.
    """
    try:
        invite, raw_token = create_invitation(
            session,
            email=body.email,
            role=body.role,
            invited_by=admin,
            expire_hours=body.expire_hours,
        )
    except InvalidEmailError as exc:
        raise HTTPException(status_code=422, detail=str(exc))
    except InvalidRoleError as exc:
        raise HTTPException(status_code=422, detail=str(exc))
    except (UserAlreadyExistsError, PendingInviteExistsError) as exc:
        raise HTTPException(status_code=409, detail=str(exc))

    audit(
        session,
        "user_invited",
        request=request,
        user=admin,
        target_type="user_invitation",
        target_id=str(invite.id),
        detail={"email": invite.email, "role": invite.role},
    )
    session.commit()
    return InviteUserResponse(
        id=invite.id,
        email=invite.email,
        role=invite.role,
        expires_at=invite.expires_at,
        invite_token=raw_token,
    )


@router.patch("/admin/users/{user_id}", response_model=AdminUserOut)
def update_user(
    user_id: int,
    body: UpdateUserRequest,
    request: Request,
    admin: Annotated[User, Depends(require_superadmin)],
    session: Annotated[Session, Depends(get_session)],
):
    target = session.get(User, user_id, with_for_update=True, populate_existing=True)
    if target is None:
        raise HTTPException(status_code=404, detail="User not found.")

    if target.id == admin.id:
        if body.is_active is False:
            raise HTTPException(status_code=400, detail="You cannot deactivate your own account.")
        if body.role is not None and body.role != target.role:
            raise HTTPException(status_code=400, detail="You cannot change your own role.")

    changes: dict = {}
    deactivated = False
    revoked_count = 0

    if body.role is not None and body.role != target.role:
        changes["role"] = {"from": target.role, "to": body.role}
        target.role = body.role

    if body.full_name is not None:
        cleaned_name = body.full_name.strip()
        if not cleaned_name:
            raise HTTPException(status_code=422, detail="Full name cannot be blank.")
        if cleaned_name != target.full_name:
            changes["full_name"] = {"from": target.full_name, "to": cleaned_name}
            target.full_name = cleaned_name

    if body.unlock and (target.locked_until is not None or target.failed_login_count > 0):
        changes["unlocked"] = True
        target.locked_until = None
        target.failed_login_count = 0

    if body.is_active is not None and body.is_active != target.is_active:
        changes["is_active"] = {"from": target.is_active, "to": body.is_active}
        target.is_active = body.is_active
        if body.is_active is False:
            deactivated = True
            revoked_count = revoke_user_sessions(session, target.id)
            changes["revoked_sessions"] = revoked_count

    if changes:
        action = "user_deactivated" if deactivated else "user_updated"
        audit(
            session,
            action,
            request=request,
            user=admin,
            target_type="user",
            target_id=str(target.id),
            detail=changes,
        )
        session.commit()
    return AdminUserOut.model_validate(target)


@router.post("/admin/users/{user_id}/revoke-sessions", response_model=RevokeSessionsResponse)
def revoke_sessions_endpoint(
    user_id: int,
    request: Request,
    admin: Annotated[User, Depends(require_superadmin)],
    session: Annotated[Session, Depends(get_session)],
):
    target = session.get(User, user_id, with_for_update=True, populate_existing=True)
    if target is None:
        raise HTTPException(status_code=404, detail="User not found.")

    revoked_count = revoke_user_sessions(session, target.id)
    audit(
        session,
        "user_sessions_revoked",
        request=request,
        user=admin,
        target_type="user",
        target_id=str(target.id),
        detail={"revoked_count": revoked_count},
    )
    session.commit()
    return RevokeSessionsResponse(detail="Sessions revoked.", revoked_count=revoked_count)


@router.get("/admin/invitations", response_model=AdminInvitationListResponse)
def list_invitations(
    _admin: Annotated[User, Depends(require_superadmin)],
    session: Annotated[Session, Depends(get_session)],
    status: Annotated[InvitationStatusLiteral | None, Query()] = None,
    limit: Annotated[int, Query(ge=1, le=200)] = 50,
    offset: Annotated[int, Query(ge=0)] = 0,
):
    stmt = select(UserInvitation)
    count_stmt = select(func.count()).select_from(UserInvitation)
    now = utcnow()

    if status == "pending":
        cond = (
            UserInvitation.accepted_at.is_(None),
            UserInvitation.revoked_at.is_(None),
            UserInvitation.expires_at > now,
            User.is_active.is_(True),
            User.role == ROLE_SUPERADMIN,
        )
        stmt = stmt.join(User, UserInvitation.invited_by == User.id).where(*cond)
        count_stmt = count_stmt.join(User, UserInvitation.invited_by == User.id).where(*cond)
    elif status == "accepted":
        stmt = stmt.where(UserInvitation.accepted_at.is_not(None))
        count_stmt = count_stmt.where(UserInvitation.accepted_at.is_not(None))
    elif status == "revoked":
        stmt = stmt.where(UserInvitation.revoked_at.is_not(None))
        count_stmt = count_stmt.where(UserInvitation.revoked_at.is_not(None))
    elif status == "expired":
        cond = (
            UserInvitation.accepted_at.is_(None),
            UserInvitation.revoked_at.is_(None),
            UserInvitation.expires_at <= now,
        )
        stmt = stmt.where(*cond)
        count_stmt = count_stmt.where(*cond)

    total = int(session.scalar(count_stmt) or 0)
    invites = session.scalars(stmt.order_by(UserInvitation.id.desc()).limit(limit).offset(offset)).all()
    return AdminInvitationListResponse(
        items=[AdminInvitationOut.model_validate(inv) for inv in invites],
        total=total,
    )


@router.delete("/admin/invitations/{invitation_id}", status_code=204, response_class=Response)
def revoke_invitation_endpoint(
    invitation_id: int,
    request: Request,
    admin: Annotated[User, Depends(require_superadmin)],
    session: Annotated[Session, Depends(get_session)],
):
    try:
        invite = revoke_invitation(session, invitation_id)
    except InviteNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    except InviteAlreadyUsedError as exc:
        raise HTTPException(status_code=409, detail=str(exc))
    except InviteRevokedError as exc:
        raise HTTPException(status_code=410, detail=str(exc))

    audit(
        session,
        "user_invitation_revoked",
        request=request,
        user=admin,
        target_type="user_invitation",
        target_id=str(invite.id),
        detail={"email": invite.email, "role": invite.role},
    )
    session.commit()
    return Response(status_code=204)
