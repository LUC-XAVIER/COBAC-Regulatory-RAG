from types import SimpleNamespace

import pytest
from fastapi import HTTPException

from app.api.auth_deps import require_admin, require_superadmin


def user(role):
    return SimpleNamespace(role=role)


@pytest.mark.parametrize("role, allowed", [("user", False), ("admin", True), ("superadmin", True)])
def test_require_admin(role, allowed):
    if allowed:
        assert require_admin(user=user(role)).role == role
    else:
        with pytest.raises(HTTPException) as error:
            require_admin(user=user(role))
        assert error.value.status_code == 403


@pytest.mark.parametrize("role, allowed", [("user", False), ("admin", False), ("superadmin", True)])
def test_require_superadmin(role, allowed):
    if allowed:
        assert require_superadmin(user=user(role)).role == role
    else:
        with pytest.raises(HTTPException) as error:
            require_superadmin(user=user(role))
        assert error.value.status_code == 403