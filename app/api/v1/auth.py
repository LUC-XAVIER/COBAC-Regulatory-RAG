from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Request, Response
from sqlalchemy.orm import Session

from app.api.auth_deps import CSRF_COOKIE, SESSION_COOKIE, get_current_user
from app.core.config import settings
from app.core.security import csrf_token_for
from app.db.models import User
from app.db.session import get_session
from app.schemas.auth import (
    AcceptInviteRequest,
    ChangePasswordRequest,
    LoginRequest,
    UserOut,
)
from app.services.auth_service import (
    WeakPassword,
    WrongPassword,
    audit,
    authenticate,
    change_password,
    client_ip,
    create_session,
    delete_session,
)
from app.services.invite_service import (
    InvalidInviteError,
    InviteAlreadyUsedError,
    InviteExpiredError,
    InviteRevokedError,
    InviterInvalidError,
    UserAlreadyExistsError,
    accept_invitation,
)
from app.services.rate_limit import RateLimiter

router = APIRouter()

# at most this many attempts per minute from one address (in memory, one process)
login_limiter = RateLimiter(limit=settings.LOGIN_RATE_LIMIT_PER_MINUTE, window_seconds=60)
invite_limiter = RateLimiter(limit=settings.INVITE_RATE_LIMIT_PER_MINUTE, window_seconds=60)

GENERIC_LOGIN_ERROR = "Invalid email or password."


def _user_out(user: User, session_token: str) -> UserOut:
    return UserOut(
        id=user.id,
        email=user.email,
        full_name=user.full_name,
        role=user.role,
        csrf_token=csrf_token_for(session_token, settings.SECRET_KEY),
    )


def _set_cookies(response: Response, session_token: str) -> None:
    lifetime = settings.SESSION_MAX_HOURS * 3600
    response.set_cookie(
        SESSION_COOKIE, session_token, max_age=lifetime, path="/",
        httponly=True,                      # JavaScript cannot read it, so a script injected into the page cannot steal it
        secure=settings.COOKIE_SECURE,      # only sent over HTTPS
        samesite="lax",                     # not sent with requests started by other sites
    )
    response.set_cookie(
        CSRF_COOKIE, csrf_token_for(session_token, settings.SECRET_KEY), max_age=lifetime, path="/",
        httponly=False, secure=settings.COOKIE_SECURE, samesite="lax",
    )


@router.post("/auth/login", response_model=UserOut)
def login(body: LoginRequest, request: Request, response: Response, session: Session = Depends(get_session)):
    if not login_limiter.allow(client_ip(request) or "unknown"):
        raise HTTPException(status_code=429, detail="Too many attempts. Please try again in a minute.")

    result = authenticate(session, body.email, body.password)
    if result.user is None:
        audit(
            session, "login_failed", request=request,
            user_id=result.user_id,
            detail={"reason": result.reason},
        )
        session.commit()  # keeps the failed-attempt counter and the lockout
        raise HTTPException(status_code=401, detail=GENERIC_LOGIN_ERROR)

    token = create_session(session, result.user, request)
    audit(session, "login_success", request=request, user=result.user)
    session.commit()
    _set_cookies(response, token)
    return _user_out(result.user, token)


@router.get("/auth/me", response_model=UserOut)
def me(request: Request, user: User = Depends(get_current_user)):
    return _user_out(user, request.cookies[SESSION_COOKIE])


@router.post("/auth/logout")
def logout(
    request: Request, response: Response,
    user: User = Depends(get_current_user), session: Session = Depends(get_session),
):
    delete_session(session, request.cookies[SESSION_COOKIE])
    audit(session, "logout", request=request, user=user)
    session.commit()
    response.delete_cookie(SESSION_COOKIE, path="/")
    response.delete_cookie(CSRF_COOKIE, path="/")
    return {"detail": "Logged out."}


@router.post("/auth/change-password")
def change_password_endpoint(
    body: ChangePasswordRequest, request: Request,
    user: User = Depends(get_current_user), session: Session = Depends(get_session),
):
    try:
        change_password(session, user, body.current_password, body.new_password, request.cookies[SESSION_COOKIE])
    except WrongPassword:
        audit(session, "password_change_failed", request=request, user=user)
        session.commit()
        raise HTTPException(status_code=400, detail="Current password is incorrect.")
    except WeakPassword as exc:
        raise HTTPException(status_code=422, detail="New password " + "; ".join(exc.problems) + ".")
    audit(session, "password_changed", request=request, user=user)
    session.commit()
    return {"detail": "Password changed. Other devices have been logged out."}


@router.post("/auth/accept-invite", response_model=UserOut, status_code=201)
def accept_invite_endpoint(
    body: AcceptInviteRequest,
    request: Request,
    response: Response,
    session: Annotated[Session, Depends(get_session)],
):
    if not invite_limiter.allow(client_ip(request) or "unknown"):
        raise HTTPException(status_code=429, detail="Too many attempts. Please try again in a minute.")

    if not body.full_name.strip():
        raise HTTPException(status_code=422, detail="Full name is required.")

    try:
        user = accept_invitation(session, body.token, body.full_name, body.password)
    except InvalidInviteError:
        audit(session, "invite_accept_failed", request=request, detail={"reason": "invalid_token"})
        session.commit()
        raise HTTPException(status_code=400, detail="Invalid invitation token.")
    except InviteAlreadyUsedError:
        audit(session, "invite_accept_failed", request=request, detail={"reason": "already_used"})
        session.commit()
        raise HTTPException(status_code=410, detail="This invitation has already been used.")
    except InviteRevokedError:
        audit(session, "invite_accept_failed", request=request, detail={"reason": "revoked"})
        session.commit()
        raise HTTPException(status_code=410, detail="This invitation has been revoked.")
    except InviterInvalidError:
        audit(session, "invite_accept_failed", request=request, detail={"reason": "inviter_invalid"})
        session.commit()
        raise HTTPException(status_code=410, detail="This invitation is no longer valid.")
    except InviteExpiredError:
        audit(session, "invite_accept_failed", request=request, detail={"reason": "expired"})
        session.commit()
        raise HTTPException(status_code=410, detail="This invitation has expired.")
    except UserAlreadyExistsError:
        audit(session, "invite_accept_failed", request=request, detail={"reason": "user_already_exists"})
        session.commit()
        raise HTTPException(status_code=409, detail="A user with this email already exists.")
    except WeakPassword as exc:
        session.rollback()
        audit(session, "invite_accept_failed", request=request, detail={"reason": "weak_password"})
        session.commit()
        raise HTTPException(status_code=422, detail="Password " + "; ".join(exc.problems) + ".")

    token = create_session(session, user, request)
    audit(
        session,
        "invite_accepted",
        request=request,
        user=user,
        target_type="user",
        target_id=str(user.id),
        detail={"role": user.role},
    )
    session.commit()
    _set_cookies(response, token)
    return _user_out(user, token)
