from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Request, Response
from sqlalchemy.orm import Session

from app.api.auth_deps import (
    CSRF_COOKIE,
    SESSION_COOKIE,
    get_current_user,
    require_admin,
)
from app.core.config import settings
from app.core.security import csrf_token_for
from app.db.models import User
from app.db.session import get_session
from app.schemas.auth import (
    AcceptInviteRequest,
    ChangePasswordRequest,
    LoginRequest,
    TotpSetupResponse,
    TotpVerifyRequest,
    TotpVerifyResponse,
    UserOut,
)
from app.services.auth_service import (
    WeakPassword,
    WrongPassword,
    audit,
    authenticate,
    change_password,
    complete_login,
    create_session,
    delete_session,
    record_failed_login_attempt,
    revoke_other_sessions,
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
from app.services.rate_limit import build_rate_limiter, rate_limit_key
from app.services.totp_service import (
    InvalidTotpCodeError,
    TotpAlreadyEnabledError,
    TotpNotSetupError,
    setup_totp,
    verify_and_enable_totp,
    verify_login_2fa,
)

router = APIRouter()

# at most this many attempts per minute from one address (in memory, one process)
login_limiter = build_rate_limiter(limit=settings.LOGIN_RATE_LIMIT_PER_MINUTE, window_seconds=60)
invite_limiter = build_rate_limiter(limit=settings.INVITE_RATE_LIMIT_PER_MINUTE, window_seconds=60)
totp_verify_limiter = build_rate_limiter(limit=settings.LOGIN_RATE_LIMIT_PER_MINUTE, window_seconds=60)

GENERIC_LOGIN_ERROR = "Invalid email or password."


def _user_out(user: User, session_token: str) -> UserOut:
    return UserOut(
        id=user.id,
        email=user.email,
        full_name=user.full_name,
        role=user.role,
        totp_enabled=user.totp_enabled,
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
def login(
    body: LoginRequest,
    request: Request,
    response: Response,
    session: Annotated[Session, Depends(get_session)],
):
    limit_key = rate_limit_key(request)
    if not login_limiter.allow(limit_key):
        raise HTTPException(
            status_code=429,
            detail="Too many attempts. Please try again in a minute.",
            headers={"Retry-After": str(login_limiter.retry_after(limit_key))},
        )

    result = authenticate(session, body.email, body.password)
    if result.user is None:
        audit(
            session, "login_failed", request=request,
            user_id=result.user_id,
            detail={"reason": result.reason},
        )
        session.commit()  # keeps the failed-attempt counter and the lockout
        raise HTTPException(status_code=401, detail=GENERIC_LOGIN_ERROR)

    login_detail: dict | None = None
    if result.user.totp_enabled:
        has_totp = bool(body.totp_code and body.totp_code.strip())
        has_recovery = bool(body.recovery_code and body.recovery_code.strip())
        if not has_totp and not has_recovery:
            audit(session, "login_2fa_required", request=request, user=result.user)
            session.commit()
            raise HTTPException(
                status_code=401,
                detail="Two-factor authentication code required.",
                headers={"X-2FA-Required": "true"},
            )

        ok, method = verify_login_2fa(
            result.user,
            settings.SECRET_KEY,
            totp_code=body.totp_code,
            recovery_code=body.recovery_code,
        )
        if not ok:
            locked = record_failed_login_attempt(result.user)
            audit(
                session,
                "login_2fa_failed",
                request=request,
                user=result.user,
                detail={"reason": "locked_now" if locked else "invalid_2fa_code"},
            )
            session.commit()
            raise HTTPException(status_code=401, detail="Invalid two-factor authentication code.")

        complete_login(result.user)
        if method == "recovery":
            audit(session, "login_2fa_recovery_used", request=request, user=result.user)
        login_detail = {"2fa": method}

    token = create_session(session, result.user, request)
    audit(session, "login_success", request=request, user=result.user, detail=login_detail)
    session.commit()
    _set_cookies(response, token)
    return _user_out(result.user, token)


@router.post("/auth/2fa/setup", response_model=TotpSetupResponse)
def totp_setup_endpoint(
    request: Request,
    user: Annotated[User, Depends(require_admin)],
    session: Annotated[Session, Depends(get_session)],
):
    locked_user = session.get(User, user.id, with_for_update=True, populate_existing=True)
    if locked_user is None:
        raise HTTPException(status_code=401, detail="Not authenticated.")
    try:
        secret, uri = setup_totp(locked_user, settings.SECRET_KEY)
    except TotpAlreadyEnabledError:
        raise HTTPException(status_code=409, detail="Two-factor authentication is already enabled.")

    audit(session, "totp_setup_initiated", request=request, user=locked_user)
    session.commit()
    return TotpSetupResponse(secret=secret, provisioning_uri=uri)


@router.post("/auth/2fa/verify", response_model=TotpVerifyResponse)
def totp_verify_endpoint(
    body: TotpVerifyRequest,
    request: Request,
    user: Annotated[User, Depends(require_admin)],
    session: Annotated[Session, Depends(get_session)],
):
    limit_key = rate_limit_key(request, user=user)
    if not totp_verify_limiter.allow(limit_key):
        audit(
            session,
            "totp_verify_rate_limited",
            request=request,
            user=user,
            detail={"reason": "rate_limit_exceeded"},
        )
        session.commit()
        raise HTTPException(
            status_code=429,
            detail="Too many attempts. Please try again in a minute.",
            headers={"Retry-After": str(totp_verify_limiter.retry_after(limit_key))},
        )
    locked_user = session.get(User, user.id, with_for_update=True, populate_existing=True)
    if locked_user is None:
        raise HTTPException(status_code=401, detail="Not authenticated.")
    try:
        recovery_codes = verify_and_enable_totp(locked_user, body.code, settings.SECRET_KEY)
    except TotpAlreadyEnabledError:
        raise HTTPException(status_code=409, detail="Two-factor authentication is already enabled.")
    except TotpNotSetupError:
        raise HTTPException(status_code=400, detail="Two-factor authentication setup has not been initiated.")
    except InvalidTotpCodeError:
        audit(session, "totp_verify_failed", request=request, user=locked_user)
        session.commit()
        raise HTTPException(status_code=400, detail="Invalid two-factor authentication code.")

    current_token = request.cookies.get(SESSION_COOKIE)
    if current_token:
        revoke_other_sessions(session, locked_user.id, current_token)
    audit(session, "totp_enabled", request=request, user=locked_user)
    session.commit()
    return TotpVerifyResponse(enabled=True, recovery_codes=recovery_codes)


@router.get("/auth/me", response_model=UserOut)
def me(request: Request, user: Annotated[User, Depends(get_current_user)]):
    return _user_out(user, request.cookies[SESSION_COOKIE])


@router.post("/auth/logout")
def logout(
    request: Request,
    response: Response,
    user: Annotated[User, Depends(get_current_user)],
    session: Annotated[Session, Depends(get_session)],
):
    delete_session(session, request.cookies[SESSION_COOKIE])
    audit(session, "logout", request=request, user=user)
    session.commit()
    response.delete_cookie(SESSION_COOKIE, path="/")
    response.delete_cookie(CSRF_COOKIE, path="/")
    return {"detail": "Logged out."}


@router.post("/auth/change-password")
def change_password_endpoint(
    body: ChangePasswordRequest,
    request: Request,
    user: Annotated[User, Depends(get_current_user)],
    session: Annotated[Session, Depends(get_session)],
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
    limit_key = rate_limit_key(request)
    if not invite_limiter.allow(limit_key):
        raise HTTPException(
            status_code=429,
            detail="Too many attempts. Please try again in a minute.",
            headers={"Retry-After": str(invite_limiter.retry_after(limit_key))},
        )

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
