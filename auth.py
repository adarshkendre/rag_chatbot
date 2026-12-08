"""Local demo authentication backed by salted PBKDF2 password hashes."""

from __future__ import annotations

import hashlib
import hmac
import re
import secrets
import sqlite3
from pathlib import Path

from database import (
    DATABASE_PATH,
    create_customer,
    get_customer_by_username,
    initialize_database,
)

_PASSWORD_ITERATIONS = 310_000
_DUMMY_SALT = b"cartcare-auth-timing-salt"
_USERNAME_PATTERN = re.compile(r"[A-Za-z0-9_.-]{3,32}\Z")


class AuthenticationError(ValueError):
    """Raised when signup or login cannot be completed."""


def _hash_password(password: str, salt: bytes) -> bytes:
    return hashlib.pbkdf2_hmac(
        "sha256",
        password.encode("utf-8"),
        salt,
        _PASSWORD_ITERATIONS,
    )


def register_customer(
    username: str,
    password: str,
    db_path: str | Path = DATABASE_PATH,
) -> tuple[int, str]:
    normalized_username = username.strip()
    if not _USERNAME_PATTERN.fullmatch(normalized_username):
        raise AuthenticationError(
            "Username must be 3-32 characters and contain only letters, numbers, '.', '_' or '-'."
        )
    if len(password) < 12:
        raise AuthenticationError("Password must be at least 12 characters.")
    if len(password) > 256:
        raise AuthenticationError("Password must be no more than 256 characters.")

    initialize_database(db_path)
    salt = secrets.token_bytes(16)
    password_hash = _hash_password(password, salt)
    try:
        customer_id = create_customer(
            normalized_username,
            salt,
            password_hash,
            db_path,
        )
    except sqlite3.IntegrityError as error:
        if "UNIQUE constraint failed: customers.username" in str(error):
            raise AuthenticationError("That username is already registered.") from error
        raise
    return customer_id, normalized_username


def authenticate_customer(
    username: str,
    password: str,
    db_path: str | Path = DATABASE_PATH,
) -> tuple[int, str] | None:
    if not isinstance(password, str) or len(password) > 256:
        return None
    initialize_database(db_path)
    customer = get_customer_by_username(username.strip(), db_path)
    if customer is None:
        _hash_password(password, _DUMMY_SALT)
        return None

    expected_hash = bytes(customer["password_hash"])
    provided_hash = _hash_password(password, bytes(customer["password_salt"]))
    if not hmac.compare_digest(expected_hash, provided_hash):
        return None
    return int(customer["id"]), str(customer["username"])
