"""Optional runtime type checking via jaxtyping + beartype.

Set ``CHECK_TYPES=0`` in the environment to disable all runtime checks and
fall back to a pure no-op decorator (zero overhead, annotations remain as
static documentation).

Usage::

    from ._typecheck import typecheck

    @typecheck
    def forward(self, x: Float[Tensor, "B C H W"]) -> Float[Tensor, "B C H W"]:
        ...
"""

from __future__ import annotations

import os
from typing import Callable, TypeVar

F = TypeVar("F", bound=Callable)

ENABLE_RUNTIME_CHECKS = os.getenv("CHECK_TYPES", "1") == "1"

if ENABLE_RUNTIME_CHECKS:
    from beartype import beartype
    from jaxtyping import jaxtyped

    import functools

    import torch

    _checked = jaxtyped(typechecker=beartype)

    def typecheck(fn: F) -> F:
        """Full jaxtyping+beartype check on every eager call. While torch.compile (Dynamo) is tracing, the
        unchecked function is called instead: beartype cannot be traced (graph breaks, false errors on fake
        tensors), so compiled code is checked only through its eager calls (and the checked callers around it)."""
        chk = _checked(fn)
        if isinstance(fn, type):                    # checked dataclasses: jaxtyping checks their __init__ itself
            return chk

        @functools.wraps(fn)
        def wrapper(*a, **k):
            if torch.compiler.is_compiling():
                return fn(*a, **k)
            return chk(*a, **k)
        return wrapper  # type: ignore[return-value]
else:
    def typecheck(fn: F) -> F:
        return fn


__all__ = ["typecheck", "ENABLE_RUNTIME_CHECKS"]
