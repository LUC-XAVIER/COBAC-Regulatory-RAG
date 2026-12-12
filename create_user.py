"""Create an account from the command line (the first administrator, or any user while the
invitation screens do not exist yet).

  uv run python create_user.py --role superadmin --email root@bank.cm --name "Super Admin"
  uv run python create_user.py --role admin      --email you@bank.cm  --name "Your Name"
  uv run python create_user.py --role user       --email colleague@bank.cm --name "Colleague Name"

The password is typed at a hidden prompt, so it never appears on screen or in the shell history.
"""
import argparse
import getpass
import re
import sys

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.security import hash_password, password_problems
from app.db.models import ROLE_ADMIN, ROLE_SUPERADMIN, ROLE_USER, User
from app.db.session import get_engine
from app.services.auth_service import audit

parser = argparse.ArgumentParser()
parser.add_argument("--role", required=True, choices=[ROLE_USER, ROLE_ADMIN, ROLE_SUPERADMIN])
parser.add_argument("--email", required=True)
parser.add_argument("--name", required=True)
args = parser.parse_args()

email = args.email.strip().lower()
if not re.fullmatch(r"[^@\s]+@[^@\s]+\.[^@\s]+", email):
    sys.exit("That does not look like an email address.")

password = getpass.getpass("Password: ")
if password != getpass.getpass("Repeat the password: "):
    sys.exit("The two passwords differ.")
problems = password_problems(password, email)
if problems:
    sys.exit("Password " + "; ".join(problems) + ".")

with Session(get_engine()) as session:
    if session.scalar(select(User.id).where(User.email == email)):
        sys.exit("An account with this email already exists.")

    user = User(email=email, full_name=args.name, password_hash=hash_password(password), role=args.role)
    session.add(user)
    session.flush()
    audit(session, "user_created", target_type="user", target_id=str(user.id),
          detail={"role": args.role, "via": "command line"})
    session.commit()
    print(f"Created {args.role}: {email}")
