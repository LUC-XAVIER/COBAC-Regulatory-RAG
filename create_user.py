"""Create an account from the command line (the first administrator, or any user while the
invitation screens do not exist yet).

  uv run python create_user.py --role super_admin --email you@example.com --name "Your Name"
  uv run python create_user.py --role org_admin --org "Banque X" --email a@bank.cm --name "A B"
  uv run python create_user.py --role user --org "Banque X" --email c@bank.cm --name "C D"

The password is typed at a hidden prompt, so it never appears on screen or in the shell history.
"""
import argparse
import getpass
import re
import sys

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.security import hash_password, password_problems
from app.db.models import ROLE_SUPER_ADMIN, Organisation, User
from app.db.session import get_engine
from app.services.auth_service import audit

parser = argparse.ArgumentParser()
parser.add_argument("--role", required=True, choices=["user", "org_admin", "super_admin"])
parser.add_argument("--email", required=True)
parser.add_argument("--name", required=True)
parser.add_argument("--org", help="organisation name (required unless the role is super_admin)")
args = parser.parse_args()

email = args.email.strip().lower()
if not re.fullmatch(r"[^@\s]+@[^@\s]+\.[^@\s]+", email):
    sys.exit("That does not look like an email address.")
if args.role == ROLE_SUPER_ADMIN and args.org:
    sys.exit("A super_admin belongs to the platform: leave --org out.")
if args.role != ROLE_SUPER_ADMIN and not args.org:
    sys.exit("--org is required for this role.")

password = getpass.getpass("Password: ")
if password != getpass.getpass("Repeat the password: "):
    sys.exit("The two passwords differ.")
problems = password_problems(password, email)
if problems:
    sys.exit("Password " + "; ".join(problems) + ".")

with Session(get_engine()) as session:
    if session.scalar(select(User.id).where(User.email == email)):
        sys.exit("An account with this email already exists.")

    organisation = None
    if args.org:
        organisation = session.scalar(select(Organisation).where(Organisation.name == args.org))
        if organisation is None:
            organisation = Organisation(name=args.org)
            session.add(organisation)
            session.flush()
            print(f"Created organisation: {args.org}")

    user = User(
        email=email,
        full_name=args.name,
        password_hash=hash_password(password),
        role=args.role,
        organisation_id=organisation.id if organisation else None,
    )
    session.add(user)
    session.flush()
    audit(session, "user_created", user_id=None, organisation_id=user.organisation_id,
          target_type="user", target_id=str(user.id), detail={"role": args.role, "via": "command line"})
    session.commit()
    print(f"Created {args.role}: {email}")