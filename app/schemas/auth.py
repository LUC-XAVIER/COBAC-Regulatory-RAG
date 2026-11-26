from pydantic import BaseModel, Field


class LoginRequest(BaseModel):
    email: str = Field(max_length=320)
    password: str = Field(max_length=1024)


class ChangePasswordRequest(BaseModel):
    current_password: str = Field(max_length=1024)
    new_password: str = Field(max_length=1024)


class UserOut(BaseModel):
    id: int
    email: str
    full_name: str
    role: str
    organisation_id: int | None
    organisation_name: str | None
    csrf_token: str  # send it back in the X-CSRF-Token header on every POST, PUT, PATCH, DELETE