"""Telegram owner allowlist helpers."""


def parse_allowed_user_ids(raw: str) -> set[int]:
    """Parse comma-separated numeric Telegram user IDs."""
    if not raw.strip():
        return set()
    return {int(item.strip()) for item in raw.split(",") if item.strip()}
