"""Optional runtime type checking via jaxtyping + beartype, and a magnitude
warning on every number a checked forward produces.

Set ``CHECK_TYPES=0`` in the environment to disable the jaxtyping/beartype
checks (annotations remain as static documentation).

Magnitude warning (``MAGNITUDE_LIMIT``, default 16; ``0`` turns it off).
While the outermost ``@typecheck``-ed call runs, the following are measured
(``abs().amax()``, kept on the device) and, when it returns, ONE
:class:`MagnitudeWarning` lists every place where some element had
``|x| > MAGNITUDE_LIMIT`` or a NaN:

* the float inputs and outputs of every checked call, and every parameter
  of the outermost checked module;
* with ``MAGNITUDE_INTERMEDIATES=1`` (default): the float output of EVERY
  torch op run inside it (projections, RoPE, matmuls, norms, ... - views
  skipped), through a ``TorchFunctionMode``;
* for every ``scaled_dot_product_attention`` call, whoever makes it: the
  attention scores ``S = q k^T * scale`` (mask / ``is_causal`` respected),
  which fused kernels never materialise. They are recomputed in row chunks,
  roughly one extra ``q k^T`` per attention call.

Places are named by module path and method, e.g.
``blocks.13.attn (Rope3DSelfAttention.forward) > sdpa scores``. One device
sync per outermost checked call. Every occurrence is reported (the warning
filter for this category is ``"always"``). While ``torch.compile`` traces,
nothing is checked.

Some numbers are big by design (RoPE / timestep angles before sin/cos, pixel
coordinates, int8 ranges, masking sentinels). ``MAGNITUDE_IGNORE`` (a regex on
the place names in the warning) leaves chosen places out; NaN is always
reported. Default: nothing is left out.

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
import re
import threading
import warnings
import weakref
from typing import Any, Callable, TypeVar

import torch
import torch.nn as nn
from torch.overrides import TorchFunctionMode

F = TypeVar("F", bound=Callable)

ENABLE_RUNTIME_CHECKS = os.getenv("CHECK_TYPES", "1") == "1"
MAGNITUDE_LIMIT = float(os.getenv("MAGNITUDE_LIMIT", "16"))
MAGNITUDE_INTERMEDIATES = os.getenv("MAGNITUDE_INTERMEDIATES", "1") == "1"
#: Regex on place names to leave out of the warning (NaN is never left out), e.g.
#: ``MAGNITUDE_IGNORE='TimeEmbedding|rope|arange'``. Empty (default): nothing is ignored.
MAGNITUDE_IGNORE = re.compile(os.environ["MAGNITUDE_IGNORE"]) if os.getenv("MAGNITUDE_IGNORE") else None
#: Max elements of one score chunk when recomputing attention scores.
SCORE_CHUNK_ELEMS = 1 << 26
#: Max places listed in one warning (the total count is always given).
MAX_LISTED = 40


class MagnitudeWarning(UserWarning):
    """Some number had ``|x| > MAGNITUDE_LIMIT`` (or was NaN)."""


warnings.simplefilter("always", MagnitudeWarning)

_tls = threading.local()
_module_names: "weakref.WeakKeyDictionary[nn.Module, dict]" = weakref.WeakKeyDictionary()


def _is_float(t: torch.Tensor) -> bool:
    return t.numel() > 0 and (t.is_floating_point() or t.is_complex())


def _float_tensors(obj: Any, prefix: str) -> list:
    """``(name, tensor)`` for every non-empty floating / complex tensor inside nested tuples, lists and dicts."""
    if isinstance(obj, torch.Tensor):
        return [(prefix, obj)] if _is_float(obj) else []
    out: list = []
    if isinstance(obj, (tuple, list)):
        for i, item in enumerate(obj):
            out += _float_tensors(item, f"{prefix}[{i}]")
    elif isinstance(obj, dict):
        for key, item in obj.items():
            out += _float_tensors(item, f"{prefix}[{key!r}]")
    return out


# ----------------------------------------------------------------------------- recording

class _Peaks:
    """Running max |x| per place, kept on the device until :meth:`report`."""

    def __init__(self) -> None:
        self.vals: dict = {}

    def add(self, key: str, t: torch.Tensor) -> None:
        with torch.no_grad(), torch._C.DisableTorchFunction():    # our own ops are not intermediates
            v = t.detach().abs().amax().float()
            prev = self.vals.get(key)
            self.vals[key] = v if prev is None else torch.maximum(prev, v.to(prev.device))

    def report(self, where: str, limit: float, stacklevel: int) -> list:
        if not self.vals:
            return []
        keys = list(self.vals)
        by_device: dict = {}
        for i, k in enumerate(keys):
            by_device.setdefault(self.vals[k].device, []).append(i)
        peaks = [0.0] * len(keys)
        for idx in by_device.values():
            for i, v in zip(idx, torch.stack([self.vals[keys[i]] for i in idx]).cpu().tolist()):
                peaks[i] = v
        bad = [(keys[i], v) for i, v in enumerate(peaks) if not v <= limit]       # NaN fails <=
        if MAGNITUDE_IGNORE is not None:
            bad = [(k, v) for k, v in bad if v != v or not MAGNITUDE_IGNORE.search(k)]   # NaN is never ignored
        if bad:
            bad.sort(key=lambda kv: -kv[1] if kv[1] == kv[1] else float("-inf"))
            bad.sort(key=lambda kv: kv[1] == kv[1])                               # NaN first
            lines = [f"  {k}: max |x| = {v:.4g}" for k, v in bad[:MAX_LISTED]]
            if len(bad) > MAX_LISTED:
                lines.append(f"  ... and {len(bad) - MAX_LISTED} more")
            warnings.warn(f"{where}: {len(bad)} place(s) with |x| > {limit:g} or NaN\n" + "\n".join(lines),
                          MagnitudeWarning, stacklevel=stacklevel)
        return bad


def _block() -> str:
    stack = getattr(_tls, "stack", None)
    return stack[-1] if stack else "?"


def _record(key: str, t: torch.Tensor) -> None:
    peaks = getattr(_tls, "peaks", None)
    if peaks is not None:
        peaks.add(key, t)


def attention_score_peak(q: torch.Tensor, k: torch.Tensor, attn_mask: Any = None, is_causal: bool = False,
                         scale: float | None = None) -> torch.Tensor:
    """max |q k^T * scale| over the positions the mask lets through, as a 0-d float tensor on q's device
    (computed in row chunks of at most ``SCORE_CHUNK_ELEMS`` scores)."""
    with torch.no_grad():
        q, k = q.detach(), k.detach()
        if k.dim() == q.dim() and k.dim() >= 3 and k.shape[-3] != q.shape[-3] and q.shape[-3] % k.shape[-3] == 0:
            k = k.repeat_interleave(q.shape[-3] // k.shape[-3], dim=-3)          # GQA
        s = scale if scale is not None else q.shape[-1] ** -0.5
        Tq, Tk = q.shape[-2], k.shape[-2]
        lead = max(1, q[..., :1, :1].numel())
        rows = max(1, SCORE_CHUNK_ELEMS // max(1, lead * Tk))
        best = torch.zeros((), device=q.device, dtype=torch.float32)
        kt = k.transpose(-2, -1)
        for r0 in range(0, Tq, rows):
            r1 = min(Tq, r0 + rows)
            S = (q[..., r0:r1, :] @ kt).float().abs() * s
            if is_causal:
                keep = torch.ones(r1 - r0, Tk, dtype=torch.bool, device=q.device).tril(r0)
                S = S.masked_fill(~keep, 0)
            if attn_mask is not None:
                m = attn_mask[..., r0:r1, :] if attn_mask.dim() >= 2 and attn_mask.shape[-2] == Tq else attn_mask
                keep = m if m.dtype == torch.bool else torch.isfinite(m)
                S = S.masked_fill(~keep, 0)
            best = torch.maximum(best, S.amax())
        return best


def _sdpa_scores(args: tuple, kwargs: dict) -> torch.Tensor | None:
    names = ("query", "key", "value", "attn_mask", "dropout_p", "is_causal", "scale")
    a = dict(zip(names, args))
    a.update(kwargs)
    q, k = a.get("query"), a.get("key")
    if not (isinstance(q, torch.Tensor) and isinstance(k, torch.Tensor)):
        return None
    return attention_score_peak(q, k, a.get("attn_mask"), bool(a.get("is_causal", False)), a.get("scale"))


class _IntermediateMode(TorchFunctionMode):
    """Records max |x| of every float output of every torch op, and the scores of every SDPA call."""

    def __torch_function__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        out = func(*args, **kwargs)
        if torch.compiler.is_compiling():
            return out
        try:
            name = getattr(func, "__name__", None) or str(func)
            where = _block()
            if name == "scaled_dot_product_attention":
                peak = _sdpa_scores(args, kwargs)
                if peak is not None:
                    _record(f"{where} > sdpa scores", peak)
            for sub, t in _float_tensors(out, ""):
                if not t._is_view():
                    _record(f"{where} > {name}{sub}", t)
        except Exception as e:                       # the check must not break the forward, but say so
            if not getattr(_tls, "mode_failed", False):
                _tls.mode_failed = True
                warnings.warn(f"magnitude check could not measure {func!r}: {type(e).__name__}: {e} "
                              "(further failures in this thread are not reported)", RuntimeWarning)
        return out


# ----------------------------------------------------------------------------- naming

def _module_path(root: nn.Module | None, mod: nn.Module) -> str | None:
    if root is None:
        return None
    names = _module_names.get(root)
    if names is None or id(mod) not in names:
        names = {id(m): n for n, m in root.named_modules()}
        _module_names[root] = names
    return names.get(id(mod))


def _where(fn: Callable, args: tuple) -> str:
    if args and isinstance(args[0], nn.Module):
        label = f"{type(args[0]).__name__}.{fn.__name__}"
        path = _module_path(getattr(_tls, "root", None), args[0])
        return f"{path} ({label})" if path else label
    return getattr(fn, "__qualname__", repr(fn))


# ----------------------------------------------------------------------------- public helper

def check_magnitude(where: str, named: list, limit: float = MAGNITUDE_LIMIT) -> list:
    """Warn once, listing every ``(name, tensor)`` in ``named`` with an element ``|x| > limit`` or a NaN.
    Returns the offending ``(name, max|x|)`` pairs. Usable on its own, outside any checked call."""
    peaks = _Peaks()
    for n, t in named:
        if isinstance(t, torch.Tensor) and _is_float(t):
            peaks.add(n, t)
    return peaks.report(where, limit, stacklevel=3)


# ----------------------------------------------------------------------------- decorator

if ENABLE_RUNTIME_CHECKS:
    from beartype import beartype
    from jaxtyping import jaxtyped

    _checked: Callable | None = jaxtyped(typechecker=beartype)
else:
    _checked = None


def _run_checked(fn: Callable, chk: Callable, a: tuple, k: dict) -> Any:
    depth = getattr(_tls, "depth", 0)
    outermost = depth == 0
    module = a[0] if a and isinstance(a[0], nn.Module) else None
    mode = None
    if outermost:
        _tls.peaks, _tls.stack, _tls.root = _Peaks(), [], module
        if MAGNITUDE_INTERMEDIATES:
            mode = _IntermediateMode()
    where = _where(fn, a)
    _tls.stack.append(where)
    _tls.depth = depth + 1
    try:
        rest = a[1:] if module is not None else a
        for n, t in _float_tensors(list(rest), "in") + _float_tensors(k, "in"):
            _record(f"{where} > {n}", t)
        if mode is not None:
            with mode:
                out = chk(*a, **k)
        else:
            out = chk(*a, **k)
        for n, t in _float_tensors(out, "out"):
            _record(f"{where} > {n}", t)
        if outermost and module is not None:
            for n, p in module.named_parameters():
                if _is_float(p):
                    _record(f"param {n}", p)
    finally:
        _tls.depth = depth
        _tls.stack.pop()
        if outermost:
            peaks, _tls.peaks, _tls.root = _tls.peaks, None, None
    if outermost:
        peaks.report(where, MAGNITUDE_LIMIT, stacklevel=4)
    return out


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
        return _run_checked(fn, chk, a, k)
    return wrapper  # type: ignore[return-value]


__all__ = ["typecheck", "check_magnitude", "attention_score_peak", "MagnitudeWarning",
           "ENABLE_RUNTIME_CHECKS", "MAGNITUDE_LIMIT", "MAGNITUDE_INTERMEDIATES"]
