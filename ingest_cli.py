"""Upload PDFs to a running server as a super_admin.

  uv run python ingest_cli.py data/raw/some_file.pdf [another.pdf ...]

Asks for the email and password (hidden), logs in, then uploads. Server address: --url.
"""
import argparse
import getpass
import sys
from pathlib import Path

import httpx

parser = argparse.ArgumentParser()
parser.add_argument("files", nargs="+", type=Path)
parser.add_argument("--url", default="http://127.0.0.1:8000")
args = parser.parse_args()

email = input("Email: ").strip()
password = getpass.getpass("Password: ")

with httpx.Client(base_url=args.url, timeout=600) as client:
    login = client.post("/api/v1/auth/login", json={"email": email, "password": password})
    if login.status_code != 200:
        sys.exit(f"Login failed ({login.status_code}): {login.json().get('detail')}")
    csrf = login.json()["csrf_token"]

    uploads = [("files", (p.name, p.read_bytes(), "application/pdf")) for p in args.files]
    response = client.post("/api/v1/ingest", files=uploads, headers={"X-CSRF-Token": csrf})
    print(response.status_code, response.json())