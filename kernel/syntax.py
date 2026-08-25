"""Core term syntax for the kernel.

Terms use de Bruijn INDICES for variables. A global reference is `Const(name)`
and always refers to an entry in the global environment; the kernel never
trusts a name that is not present there.

This module is part of the trusted computing base (TCB).
"""

from dataclasses import dataclass
from typing import Optional, Tuple


# ---------------------------------------------------------------------------
# Terms
# ---------------------------------------------------------------------------

class Term:
    __slots__ = ()
    _hash = None


@dataclass(frozen=True)
class Sort(Term):
    """Type_i, i a concrete natural level."""
    level: int


@dataclass(frozen=True)
class Var(Term):
    """de Bruijn index."""
    idx: int


@dataclass(frozen=True)
class Pi(Term):
    """(x : a) -> b, b binds x."""
    a: Term
    b: Term


@dataclass(frozen=True)
class Lam(Term):
    """fun (x : a) => b   -- domain annotation is mandatory in kernel terms."""
    a: Term
    b: Term


@dataclass(frozen=True)
class App(Term):
    f: Term
    a: Term


@dataclass(frozen=True)
class Sigma(Term):
    """(x : a) * b, b binds x."""
    a: Term
    b: Term


@dataclass(frozen=True)
class Pair(Term):
    """Dependent pair; checkable against an expected Sigma type."""
    a: Term
    b: Term


@dataclass(frozen=True)
class Fst(Term):
    p: Term


@dataclass(frozen=True)
class Snd(Term):
    p: Term


@dataclass(frozen=True)
class Const(Term):
    """Global constant: def / axiom / inductive type / constructor / recursor."""
    name: str


def shift(t: Term, d: int, cutoff: int = 0) -> Term:
    """Add d to every free variable index >= cutoff."""
    if d == 0:
        return t
    k = t.__class__
    if k is Var:
        return Var(t.idx + d) if t.idx >= cutoff else t
    if k is Sort or k is Const:
        return t
    if k is Pi or k is Sigma:
        return k(shift(t.a, d, cutoff), shift(t.b, d, cutoff + 1))
    if k is Lam:
        return Lam(shift(t.a, d, cutoff), shift(t.b, d, cutoff + 1))
    if k is App:
        return App(shift(t.f, d, cutoff), shift(t.a, d, cutoff))
    if k is Pair:
        return Pair(shift(t.a, d, cutoff), shift(t.b, d, cutoff))
    if k is Fst:
        return Fst(shift(t.p, d, cutoff))
    if k is Snd:
        return Snd(shift(t.p, d, cutoff))
    raise AssertionError(f"shift: unknown term {t!r}")


def subst1(body: Term, repl: Term) -> Term:
    """Substitute Var(0) of `body` by `repl` (already shifted for its target
    context), decreasing all other free indices by one."""
    return subst(body, repl, 0)


def subst(body: Term, repl: Term, depth: int) -> Term:
    """Substitute the variable at de Bruijn position `depth` (0-based from
    innermost binder) by `repl` inside `body`."""
    k = body.__class__
    if k is Var:
        i = body.idx
        if i == depth:
            return shift(repl, depth)
        if i > depth:
            return Var(i - 1)
        return body
    if k is Sort or k is Const:
        return body
    if k is Pi or k is Sigma:
        return k(subst(body.a, repl, depth), subst(body.b, repl, depth + 1))
    if k is Lam:
        return Lam(subst(body.a, repl, depth), subst(body.b, repl, depth + 1))
    if k is App:
        return App(subst(body.f, repl, depth), subst(body.a, repl, depth))
    if k is Pair:
        return Pair(subst(body.a, repl, depth), subst(body.b, repl, depth))
    if k is Fst:
        return Fst(subst(body.p, repl, depth))
    if k is Snd:
        return Snd(subst(body.p, repl, depth))
    raise AssertionError(f"subst: unknown term {body!r}")


def instantiate(b: Term, arg: Term) -> Term:
    """b is the body of a binder; plug `arg` in for Var(0)."""
    return subst1(b, arg)


def max_level(a: int, b: int) -> int:
    return a if a >= b else b


class _BinderMark:
    """Unique identity marker per translated binder (avoids name clashes)."""
    __slots__ = ()


def translate(t: Term, old_names, new_names):
    """Rename de Bruijn variables of t from an old naming to a new naming.

    `old_names` / `new_names` are lists of binder names, innermost LAST, of
    EQUAL length; entering a binder pushes a fresh unique marker on both.
    Var(k) at binder-depth d resolves against old_names; the result is rebuilt
    against new_names.  Used to move constructor-relative terms into contexts
    where extra binders were inserted in the middle (where a uniform shift
    would be wrong).
    """
    c = t.__class__
    if c is Var:
        name = old_names[-1 - t.idx]
        for off, n in enumerate(reversed(new_names)):
            if n is name or n == name:
                return Var(off)
        raise ValueError(f"translate: name {name!r} missing from new scope")
    if c is Sort or c is Const:
        return t
    if c is Pi or c is Sigma or c is Lam:
        mark = _BinderMark()
        b = translate(t.b, old_names + [mark], new_names + [mark])
        return c(translate(t.a, old_names, new_names), b)
    if c is App:
        return App(translate(t.f, old_names, new_names),
                   translate(t.a, old_names, new_names))
    if c is Pair:
        return Pair(translate(t.a, old_names, new_names),
                    translate(t.b, old_names, new_names))
    if c is Fst:
        return Fst(translate(t.p, old_names, new_names))
    if c is Snd:
        return Snd(translate(t.p, old_names, new_names))
    raise ValueError(f"translate: unknown node {t!r}")


def free_in(t: Term, k: int, depth: int = 0) -> bool:
    """Does variable with original index k occur free in t?"""
    c = t.__class__
    if c is Var:
        return t.idx == k + depth
    if c is Sort or c is Const:
        return False
    if c in (Pi, Sigma, Lam):
        return free_in(t.a, k, depth) or free_in(t.b, k, depth + 1)
    if c is App:
        return free_in(t.f, k, depth) or free_in(t.a, k, depth)
    if c is Pair:
        return free_in(t.a, k, depth) or free_in(t.b, k, depth)
    if c is Fst or c is Snd:
        return free_in(t.p, k, depth)
    raise AssertionError


# ---------------------------------------------------------------------------
# Global environment entries
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class IndDef:
    """An inductive declaration as recorded by the kernel after validation."""
    name: str
    params: Tuple[Tuple[str, Term], ...]     # parameter telescope
    indices: Tuple[Tuple[str, Term], ...]    # index telescope
    level: int                               # D : Sort level
    ctors: Tuple[str, ...]                   # constructor global names, in order


@dataclass(frozen=True)
class CtorDef:
    name: str
    ind: str
    cidx: int                # constructor ordinal
    nfields: int             # number of explicit fields
    type: Term               # full checked type telescope -> D params indices


@dataclass(frozen=True)
class RecDef:
    name: str
    ind: str
    type: Term


@dataclass(frozen=True)
class DefEntry:
    """A plain (possibly opaque=axiom) definition."""
    name: str
    type: Term
    value: Optional[Term]    # None => axiom/postulate
