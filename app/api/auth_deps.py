import hmac
from typing import Annotated

from fastapi import Depends, Header, HTTPException, Request
from sqlalchemy.orm import Session

from app.core.config import settings
from app.core.security import csrf_token_for
from app.db.models import ROLE_ADMIN, ROLE_SUPERADMIN, User
from app.db.session import get_session
from app.services.auth_service import get_user_for_token

SESSION_COOKIE = "session"
CSRF_COOKIE = "csrf_token"
SAFE_METHODS = {"GET", "HEAD", "OPTIONS"}


def get_current_user(
    request: Request,
    session: Annotated[Session, Depends(get_session)],
    # declared here so that /docs shows a box for it
    x_csrf_token: Annotated[str | None, Header(alias="X-CSRF-Token")] = None,
) -> User:
    token = request.cookies.get(SESSION_COOKIE)
    if not token:
        raise HTTPException(status_code=401, detail="Not authenticated.")
    user = get_user_for_token(session, token)
    if user is None:
        raise HTTPException(status_code=401, detail="Not authenticated.")

    # Requests that change something must prove they come from our own pages
    if request.method not in SAFE_METHODS:
        expected = csrf_token_for(token, settings.SECRET_KEY)
        if not x_csrf_token or not hmac.compare_digest(x_csrf_token, expected):
            raise HTTPException(status_code=403, detail="Invalid or missing CSRF token.")
    return user


def require_roles(*roles: str):
    def dependency(user: Annotated[User, Depends(get_current_user)]) -> User:
        if user.role not in roles:
            raise HTTPException(status_code=403, detail="You do not have permission to do this.")
        return user

    return dependency


require_admin = require_roles(ROLE_ADMIN, ROLE_SUPERADMIN)
require_superadmin = require_roles(ROLE_SUPERADMIN)
