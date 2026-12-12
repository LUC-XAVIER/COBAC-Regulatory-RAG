from types import SimpleNamespace

import pytest
from fastapi import HTTPException

from app.api.auth_deps import require_admin, require_superadmin
from app.db.models import ROLE_ADMIN, ROLE_SUPERADMIN, ROLE_USER, User


def user(role):
    return SimpleNamespace(role=role)


def test_user_model_defines_all_three_roles_in_constraint():
    assert (ROLE_USER, ROLE_ADMIN, ROLE_SUPERADMIN) == ("user", "admin", "superadmin")
    role_check = next(c for c in User.__table__.constraints if c.name == "ck_users_role")
    sql = str(role_check.sqltext)
    assert "'user'" in sql and "'admin'" in sql and "'superadmin'" in sql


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