import secrets
from werkzeug.security import generate_password_hash, check_password_hash


def hash_password(password: str) -> str:
    """Hash plain text password with pbkdf2/sha256."""
    return generate_password_hash(password)


def verify_password(password_hash: str, password: str) -> bool:
    """Verify password against hash."""
    return check_password_hash(password_hash, password)


def generate_secure_token(nbytes: int = 32) -> str:
    """Generate cryptographically secure random hexadecimal token."""
    return secrets.token_hex(nbytes)
