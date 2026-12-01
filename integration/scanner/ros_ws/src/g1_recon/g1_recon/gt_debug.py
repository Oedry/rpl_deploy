import os


def enabled(config_value=False):
    value = os.environ.get("G1_GT_DEBUG")
    if value is None:
        return bool(config_value)
    normalized = value.strip().lower()
    if normalized in ("1", "true", "yes", "on"):
        return True
    if normalized in ("0", "false", "no", "off", ""):
        return False
    raise ValueError("G1_GT_DEBUG must be an explicit boolean value")
