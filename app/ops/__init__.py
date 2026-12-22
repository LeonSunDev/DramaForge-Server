"""Local deployment and maintenance commands."""


class OpsError(RuntimeError):
    """An operator-facing error that contains no secret configuration."""
