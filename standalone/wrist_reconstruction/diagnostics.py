"""Nonessential views may fail independently of numerical handoffs."""
from contextlib import contextmanager
from contextvars import ContextVar

_events = ContextVar("review_issues", default=None)


@contextmanager
def collect_reviews():
    issues = []
    token = _events.set(issues)
    try:
        yield issues
    finally:
        _events.reset(token)


def review(draw, *args, **kwargs):
    """Only for side effects that have no influence on geometry or admission."""
    issues = _events.get()
    if issues is None:
        return draw(*args, **kwargs)
    try:
        return draw(*args, **kwargs)
    except Exception as exc:
        issues.append(dict(view=getattr(draw, "__name__", type(draw).__name__), error=type(exc).__name__, detail=str(exc)))
        return None
