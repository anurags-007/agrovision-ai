"""CLI utility to create or ensure an administrator account exists."""

from __future__ import annotations

import argparse

from sqlalchemy import select

from backend.app.database.session import SessionLocal, init_db
from backend.app.models.entities import User
from backend.app.services.security import hash_password


def ensure_admin(email: str, full_name: str, password: str) -> None:
    init_db()
    normalized = email.strip().lower()
    with SessionLocal() as db:
        user = db.scalar(select(User).where(User.email == normalized))
        if user is None:
            user = User(
                email=normalized,
                full_name=full_name.strip(),
                hashed_password=hash_password(password),
                role="admin",
                is_active=True,
                email_verified=True,
            )
            db.add(user)
            db.commit()
            print(f"[seed_admin] Created admin account: {normalized}")
        else:
            user.role = "admin"
            user.is_active = True
            user.email_verified = True
            db.commit()
            print(f"[seed_admin] Promoted existing account to admin: {normalized}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Create or promote an AgroVision AI admin user.")
    parser.add_argument("--email", default="admin@agrovision.ai")
    parser.add_argument("--name", default="AgroVision Admin")
    parser.add_argument("--password", required=True)
    args = parser.parse_args()
    ensure_admin(args.email, args.name, args.password)


if __name__ == "__main__":
    main()
