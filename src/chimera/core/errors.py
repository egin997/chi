class ChimeraError(Exception):
    """Base error for all expected Chimera failures."""


class UnsupportedSourceError(ChimeraError):
    """Raised when a collector cannot handle a source."""


class IntegrityError(ChimeraError):
    """Raised when persisted content does not match its checksum."""


class HeldOutContaminationError(IntegrityError):
    """Raised when evaluation-only material reaches a training authority boundary."""
