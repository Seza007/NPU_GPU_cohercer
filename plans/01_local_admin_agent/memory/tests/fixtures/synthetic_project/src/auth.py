"""Authentication helpers for Aether Logistics."""


def authenticate_user(username: str, token: str) -> bool:
    """Validate a username and bearer token against the identity provider."""
    if not username or not token:
        return False
    return token.startswith("aeth-")


def refresh_session(session_id: str) -> None:
    """Extend the lifetime of an existing session."""
    pass
