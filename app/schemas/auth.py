from pydantic import BaseModel, Field, model_validator


class LoginRequest(BaseModel):
    email: str = Field(max_length=320)
    password: str = Field(max_length=1024)
    totp_code: str | None = Field(default=None, max_length=16)
    recovery_code: str | None = Field(default=None, max_length=32)

    @model_validator(mode="after")
    def _exclusive_second_factor(self) -> "LoginRequest":
        has_totp = bool(self.totp_code and self.totp_code.strip())
        has_recovery = bool(self.recovery_code and self.recovery_code.strip())
        if has_totp and has_recovery:
            raise ValueError("Provide either totp_code or recovery_code, not both.")
        return self


class ChangePasswordRequest(BaseModel):
    current_password: str = Field(max_length=1024)
    new_password: str = Field(max_length=1024)


class AcceptInviteRequest(BaseModel):
    token: str = Field(min_length=1, max_length=256)
    full_name: str = Field(min_length=1, max_length=200)
    password: str = Field(max_length=1024)


class TotpSetupResponse(BaseModel):
    secret: str
    provisioning_uri: str


class TotpVerifyRequest(BaseModel):
    code: str = Field(min_length=1, max_length=16)


class TotpVerifyResponse(BaseModel):
    enabled: bool
    recovery_codes: list[str]


class UserOut(BaseModel):
    id: int
    email: str
    full_name: str
    role: str
    totp_enabled: bool = False
    csrf_token: str  # send it back in the X-CSRF-Token header on every POST, PUT, PATCH, DELETE
