"""Optional runtime type checking via jaxtyping + beartype, and a magnitude
warning on activations and weights.

Set ``CHECK_TYPES=0`` in the environment to disable the jaxtyping/beartype
checks (annotations remain as static documentation).

Magnitude warning: every ``@typecheck``-ed call also looks at every inexact
(float / complex) array going in and coming out (any pytree) and, for an
``nnx.Module``, at all of its ``nnx.Param`` values, and issues a
:class:`MagnitudeWarning` naming each array that has any element with
``|x| > MAGNITUDE_LIMIT`` (default 16), or a NaN. Parameters are read only at
the outermost checked call, so nested blocks do not re-read the same weights.
The peaks are computed in JAX and reported through ``jax.debug.callback``, so
the warning also fires inside ``jit`` / ``scan`` / ``vmap`` (once per traced
execution). Every occurrence is reported (the warning filter for this
category is ``"always"``). Set ``MAGNITUDE_LIMIT=0`` to turn it off.

With ``CHECK_TYPES=0`` and ``MAGNITUDE_LIMIT=0`` the decorator is a no-op.

Usage::

    from ._typecheck import typecheck

    @typecheck
    def __call__(self, x: Float[Array, "B H W C"]) -> Float[Array, "B H W C"]:
        ...
"""

from __future__ import annotations

import functools
import os
import threading
import warnings
from typing import Any, Callable, TypeVar

import jax
import jax.numpy as jnp
from flax import nnx

F = TypeVar("F", bound=Callable)

ENABLE_RUNTIME_CHECKS = os.getenv("CHECK_TYPES", "1") == "1"
MAGNITUDE_LIMIT = float(os.getenv("MAGNITUDE_LIMIT", "16"))


class MagnitudeWarning(UserWarning):
    """An activation or weight has an element with ``|x| > MAGNITUDE_LIMIT`` (or a NaN)."""


warnings.simplefilter("always", MagnitudeWarning)

_depth = threading.local()


def _inexact_arrays(tree: Any, prefix: str) -> list:
    """``(name, array)`` for every non-empty float / complex array leaf of ``tree`` (tracers included)."""
    out = []
    for path, leaf in jax.tree_util.tree_flatten_with_path(tree)[0]:
        if isinstance(leaf, jax.Array) and leaf.size > 0 and jnp.issubdtype(leaf.dtype, jnp.inexact):
            out.append((prefix + jax.tree_util.keystr(path), leaf))
    return out


def _report(where: str, names: tuple, limit: float, peaks) -> None:
    bad = [(n, float(v)) for n, v in zip(names, peaks.tolist()) if not v <= limit]   # NaN fails <=
    if bad:
        warnings.warn(f"{where}: |x| > {limit:g} in " + ", ".join(f"{n} (max |x| = {v:.4g})" for n, v in bad),
                      MagnitudeWarning, stacklevel=2)


def check_magnitude(where: str, named: list, limit: float = MAGNITUDE_LIMIT) -> None:
    """Warn once, listing every ``(name, array)`` in ``named`` with an element ``|x| > limit`` or a NaN.
    Works on concrete arrays and inside traced code."""
    if not named:
        return
    peaks = jnp.stack([jnp.max(jnp.abs(a)).astype(jnp.float32) for _, a in named])
    jax.debug.callback(functools.partial(_report, where, tuple(n for n, _ in named), limit), peaks)


def _where(fn: Callable, args: tuple) -> str:
    if args and isinstance(args[0], nnx.Module):
        return f"{type(args[0]).__name__}.{fn.__name__}"
    return getattr(fn, "__qualname__", repr(fn))


def _check_call(fn: Callable, args: tuple, kwargs: dict, out: Any, outermost: bool) -> None:
    module = args[0] if args and isinstance(args[0], nnx.Module) else None
    rest = args[1:] if module is not None else args
    named = _inexact_arrays(list(rest), "in") + _inexact_arrays(kwargs, "in") + _inexact_arrays(out, "out")
    if outermost and module is not None:
        named += _inexact_arrays(nnx.state(module, nnx.Param), "param ")
    check_magnitude(_where(fn, args), named)


if ENABLE_RUNTIME_CHECKS:
    from beartype import beartype
    from jaxtyping import jaxtyped

    _checked: Callable | None = jaxtyped(typechecker=beartype)
else:
    _checked = None


def typecheck(fn: F) -> F:
    """Full jaxtyping+beartype check (unless ``CHECK_TYPES=0``) and the magnitude warning (unless
    ``MAGNITUDE_LIMIT=0``) on every call."""
    if isinstance(fn, type):                    # checked dataclasses: jaxtyping checks their __init__ itself
        return _checked(fn) if _checked is not None else fn
    if _checked is None and MAGNITUDE_LIMIT <= 0:
        return fn
    chk = _checked(fn) if _checked is not None else fn
    if MAGNITUDE_LIMIT <= 0:
        return chk  # type: ignore[return-value]

    @functools.wraps(fn)
    def wrapper(*a, **k):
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
