"""Bidirectional type checker for the core theory.

check(ctx, term, expected) / infer(ctx, term) -> Value

Typing rules implemented (T = Sort i):

    G |- A : T_i     G, x:A |- B : T_j
    ------------------------------------   (i,j concrete; predicative max)
            G |- (x:A) -> B : T_max(i,j)

    same for Sigma;  Pair/Fst/Snd with the usual rules;
    Lam must be annotated and is checked against a Pi;
    Const(name) looks up the global environment (already validated).

This module is part of the trusted computing base (TCB).
"""

from .syntax import (Sort, Var, Pi, Lam, App, Sigma, Pair, Fst, Snd, Const)
from .nbe import (KernelError, VSort, VPi, VLam, VSigma, VPair, VVar,
                  VNeutral, Closure, eval, conv, quote)


class TypeError_(KernelError):
    pass


def _whnf_is_type(ctx, t, what):
    tv = infer(ctx, t)
    if tv.__class__ is not VSort:
        raise TypeError_(
            f"{what} is not a type: {t!r} has type {quote(tv, len(ctx))!r}")
    return tv.level


class Ctx:
    """Typing context: list of (name, type-Value), innermost last."""
    __slots__ = ("entries",)

    def __init__(self, entries=()):
        self.entries = tuple(entries)

    def push(self, name, ty):
        return Ctx(self.entries + ((name, ty),))

    def __len__(self):
        return len(self.entries)

    def var_type(self, k):
        if k >= len(self.entries):
            raise TypeError_(f"de Bruijn index {k} out of scope "
                             f"(context has {len(self.entries)} entries)")
        return self.entries[-1 - k][1]

    def env(self):
        """Evaluation environment: variable at stack position i (from the
        bottom) evaluates to the neutral VNeutral(VVar(i)).  Types are kept
        separately in `entries`; eval only needs neutral placeholders."""
        from .nbe import VVar, VNeutral
        return [VNeutral(VVar(i)) for i in range(len(self.entries))]

    def __repr__(self):
        return "[" + ", ".join(f"{n}:{t!r}" for n, t in self.entries) + "]"


EMPTY = Ctx()


def infer(ctx: Ctx, t) -> "Value":
    c = t.__class__
    if c is Var:
        return ctx.var_type(t.idx)
    if c is Sort:
        return VSort(t.level + 1)
    if c is Const:
        from .nbe import GLOBAL_ENV
        if t.name not in GLOBAL_ENV:
            raise TypeError_(f"unknown constant {t.name}")
        return GLOBAL_ENV.type_of(t.name)
    if c is Pi or c is Sigma:
        ia = _whnf_is_type(ctx, t.a, "domain")
        dom_v = eval(t.a, ctx.env())
        body_ty = infer(ctx.push("_", dom_v), t.b)
        if body_ty.__class__ is not VSort:
            raise TypeError_(f"codomain of {c.__name__} is not a type: "
                             f"{t.b!r}")
        ib = body_ty.level
        return VSort(max(ia, ib))
    if c is Lam:
        ia = _whnf_is_type(ctx, t.a, "lambda domain")
        dom_v = eval(t.a, ctx.env())
        body_ty = infer(ctx.push("_", dom_v), t.b)
        lvl = len(ctx)
        # close body_ty over the binder
        closed = Closure(ctx.env(), quote(body_ty, len(ctx) + 1))
        return VPi(dom_v, closed)
    if c is App:
        tf = infer(ctx, t.f)
        if tf.__class__ is not VPi:
            raise TypeError_(f"cannot apply non-function "
                             f"(function has type {quote(tf, len(ctx))!r})")
        check(ctx, t.a, tf.a)
        return tf.cl.apply(eval(t.a, ctx.env()))
    if c is Pair:
        raise TypeError_("dependent pair requires an expected Sigma type; "
                         "annotate it or use it in checking position")
    if c is Fst:
        tp = infer(ctx, t.p)
        if tp.__class__ is not VSigma:
            raise TypeError_("fst applied to non-Sigma")
        return tp.a
    if c is Snd:
        tp = infer(ctx, t.p)
        if tp.__class__ is not VSigma:
            raise TypeError_("snd applied to non-Sigma")
        pv = eval(t.p, ctx.env())
        fstv = _proj_fst(pv)
        return tp.cl.apply(fstv)
    raise TypeError_(f"infer: unknown term node {t!r}")


def _proj_fst(v):
    from .nbe import vfst
    return vfst(v)


def check(ctx: Ctx, t, expected: "Value"):
    c = t.__class__
    if c is Lam:
        exp_n = expected
        if exp_n.__class__ is not VPi:
            raise TypeError_("checking a lambda against non-Pi type")
        ia = _whnf_is_type(ctx, t.a, "lambda domain")
        ann_v = eval(t.a, ctx.env())
        if not conv(ann_v, exp_n.a, len(ctx)):
            import os
            if os.environ.get("DTPA_DEBUG"):
                print("LAM MISMATCH ctx=", [(n, repr(tv)[:40])
                                            for n, tv in ctx.entries])
                print("  ann term:", t.a)
                print("  ann_v:", repr(ann_v)[:300])
                print("  exp.a:", repr(exp_n.a)[:300])
            raise TypeError_(
                f"lambda domain annotation {quote(ann_v, len(ctx))!r} does not "
                f"match expected domain {quote(exp_n.a, len(ctx))!r}")
        lvl = len(ctx)
        body_expected = exp_n.cl.apply(VNeutral(VVar(lvl)))
        check(ctx.push("_", exp_n.a), t.b, body_expected)
        return
    if c is Pair:
        if expected.__class__ is not VSigma:
            raise TypeError_("checking a pair against non-Sigma type")
        check(ctx, t.a, expected.a)
        av = eval(t.a, ctx.env())
        check(ctx, t.b, expected.cl.apply(av))
        return
    inferred = infer(ctx, t)
    if not conv(inferred, expected, len(ctx)):
        raise TypeError_(
            f"type mismatch:\n  inferred: {quote(inferred, len(ctx))!r}\n"
            f"  expected: {quote(expected, len(ctx))!r}\n"
            f"  in term : {t!r}")


def check_type(ctx: Ctx, t) -> int:
    """Check t is a well-formed type; return its universe level."""
    return _whnf_is_type(ctx, t, "type expression")


def type_check_closed(t) -> "Value":
    """Infer the type of a closed term; returns the type as a value."""
    return infer(EMPTY, t)
