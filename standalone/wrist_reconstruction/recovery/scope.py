"""Isolate optional construction allowances from all standard workers."""
from contextlib import contextmanager
from contextvars import ContextVar

_active = ContextVar("recovery_active", default=False)


def recovering():
    return _active.get()


@contextmanager
def recovery_scope():
    if recovering():
        raise RuntimeError("Nested reconstruction recovery is forbidden")
    token = _active.set(True)
    try:
        yield
    finally:
        _active.reset(token)
