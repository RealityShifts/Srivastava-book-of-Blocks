"""Optional runtime type checking via jaxtyping + beartype, and a magnitude
warning on activations and weights.

Set ``CHECK_TYPES=0`` in the environment to disable the jaxtyping/beartype
checks (annotations remain as static documentation).

Magnitude warning: every ``@typecheck``-ed call also looks at every floating
point tensor going in and coming out (nested tuples / lists / dicts included)
and, for a module, at all of its parameters, and issues a
:class:`MagnitudeWarning` naming each tensor that has any element with
``|x| > MAGNITUDE_LIMIT`` (default 16), or a NaN. Parameters are read only at
the outermost checked call, so nested blocks do not re-read the same weights.
Every occurrence is reported (the warning filter for this category is
``"always"``). Set ``MAGNITUDE_LIMIT=0`` to turn it off. The check costs one
``abs().amax()`` per tensor and one device sync per checked call. While
``torch.compile`` traces, neither check runs.

With ``CHECK_TYPES=0`` and ``MAGNITUDE_LIMIT=0`` the decorator is a no-op.

Usage::

    from ._typecheck import typecheck

    @typecheck
    def forward(self, x: Float[Tensor, "B C H W"]) -> Float[Tensor, "B C H W"]:
        ...
"""

from __future__ import annotations

import functools
import os
import threading
import warnings
from typing import Any, Callable, TypeVar

import torch
import torch.nn as nn

F = TypeVar("F", bound=Callable)

ENABLE_RUNTIME_CHECKS = os.getenv("CHECK_TYPES", "1") == "1"
MAGNITUDE_LIMIT = float(os.getenv("MAGNITUDE_LIMIT", "16"))


class MagnitudeWarning(UserWarning):
    """An activation or weight has an element with ``|x| > MAGNITUDE_LIMIT`` (or a NaN)."""


warnings.simplefilter("always", MagnitudeWarning)

_depth = threading.local()


def _float_tensors(obj: Any, prefix: str) -> list:
    """``(name, tensor)`` for every non-empty floating / complex tensor inside nested tuples, lists and dicts."""
    if isinstance(obj, torch.Tensor):
        ok = obj.numel() > 0 and (obj.is_floating_point() or obj.is_complex())
        return [(prefix, obj)] if ok else []
    out: list = []
    if isinstance(obj, (tuple, list)):
        for i, item in enumerate(obj):
            out += _float_tensors(item, f"{prefix}[{i}]")
    elif isinstance(obj, dict):
        for key, item in obj.items():
            out += _float_tensors(item, f"{prefix}[{key!r}]")
    return out


def check_magnitude(where: str, named: list, limit: float = MAGNITUDE_LIMIT) -> list:
    """Warn once, listing every ``(name, tensor)`` in ``named`` with an element ``|x| > limit`` or a NaN.
    Returns the offending ``(name, max|x|)`` pairs."""
    if not named:
        return []
    by_device: dict = {}
    for i, (_, t) in enumerate(named):
        by_device.setdefault(t.device, []).append(i)
    peaks = [0.0] * len(named)
    with torch.no_grad():
        for idx in by_device.values():
            vals = torch.stack([named[i][1].detach().abs().amax().float() for i in idx]).cpu().tolist()
            for i, v in zip(idx, vals):
                peaks[i] = v
    bad = [(named[i][0], v) for i, v in enumerate(peaks) if not v <= limit]    # NaN fails <=
    if bad:
        warnings.warn(f"{where}: |x| > {limit:g} in " + ", ".join(f"{n} (max |x| = {v:.4g})" for n, v in bad),
                      MagnitudeWarning, stacklevel=4)
    return bad


def _where(fn: Callable, args: tuple) -> str:
    if args and isinstance(args[0], nn.Module):
        return f"{type(args[0]).__name__}.{fn.__name__}"
    return getattr(fn, "__qualname__", repr(fn))


def _check_call(fn: Callable, args: tuple, kwargs: dict, out: Any, outermost: bool) -> None:
    module = args[0] if args and isinstance(args[0], nn.Module) else None
    rest = args[1:] if module is not None else args
    named = _float_tensors(list(rest), "in") + _float_tensors(kwargs, "in") + _float_tensors(out, "out")
    if outermost and module is not None:
        named += [(f"param {n}", p) for n, p in module.named_parameters()
                  if p.numel() > 0 and (p.is_floating_point() or p.is_complex())]
    check_magnitude(_where(fn, args), named)


if ENABLE_RUNTIME_CHECKS:
    from beartype import beartype
    from jaxtyping import jaxtyped

    _checked: Callable | None = jaxtyped(typechecker=beartype)
else:
    _checked = None


def typecheck(fn: F) -> F:
    """Full jaxtyping+beartype check (unless ``CHECK_TYPES=0``) and the magnitude warning (unless
    ``MAGNITUDE_LIMIT=0``) on every eager call. While torch.compile (Dynamo) is tracing, the unchecked
    function is called instead: beartype cannot be traced (graph breaks, false errors on fake tensors),
    so compiled code is checked only through its eager calls (and the checked callers around it)."""
    if isinstance(fn, type):                    # checked dataclasses: jaxtyping checks their __init__ itself
        return _checked(fn) if _checked is not None else fn
    if _checked is None and MAGNITUDE_LIMIT <= 0:
        return fn
    chk = _checked(fn) if _checked is not None else fn

    @functools.wraps(fn)
    def wrapper(*a, **k):
        if torch.compiler.is_compiling():
            return fn(*a, **k)
        if MAGNITUDE_LIMIT <= 0:
            return chk(*a, **k)
        depth = getattr(_depth, "n", 0)
        _depth.n = depth + 1
        try:
            out = chk(*a, **k)
        finally:
            _depth.n = depth
        _check_call(fn, a, k, out, outermost=depth == 0)
        return out
    return wrapper  # type: ignore[return-value]


__all__ = ["typecheck", "check_magnitude", "MagnitudeWarning", "ENABLE_RUNTIME_CHECKS", "MAGNITUDE_LIMIT"]
