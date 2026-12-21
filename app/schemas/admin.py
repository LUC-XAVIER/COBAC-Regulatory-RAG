from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

RoleLiteral = Literal["user", "admin", "superadmin"]
InvitationStatusLiteral = Literal["pending", "accepted", "revoked", "expired"]


class AdminUserOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    email: str
    full_name: str
    role: str
    is_active: bool
    failed_login_count: int
    locked_until: datetime | None
    last_login_at: datetime | None
    created_at: datetime
    totp_enabled: bool


class AdminUserListResponse(BaseModel):
    items: list[AdminUserOut]
    total: int


class InviteUserRequest(BaseModel):
    email: str = Field(max_length=320)
    role: RoleLiteral = "user"
    expire_hours: int | None = Field(default=None, ge=1, le=168)


class InviteUserResponse(BaseModel):
    id: int
    email: str
    role: str
    expires_at: datetime
    invite_token: str  # returned once at creation; only its SHA-256 hash is stored


class UpdateUserRequest(BaseModel):
    role: RoleLiteral | None = None
    is_active: bool | None = None
    unlock: bool | None = None
    full_name: str | None = Field(default=None, min_length=1, max_length=200)


class RevokeSessionsResponse(BaseModel):
    detail: str
    revoked_count: int


class AdminInvitationOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    email: str
    role: str
    expires_at: datetime
    accepted_at: datetime | None
    revoked_at: datetime | None
    invited_by: int | None
    created_at: datetime


class AdminInvitationListResponse(BaseModel):
    items: list[AdminInvitationOut]
    total: int
