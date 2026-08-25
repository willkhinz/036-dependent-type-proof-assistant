"""Elaboration: surface AST -> explicit kernel terms.

This module is NOT part of the trusted computing base.  It may use metavariables
and heuristic unification freely because its output is re-checked by the kernel;
a bug here can only cause spurious errors or (via a solved-but-wrong meta) a
term the kernel will REJECT -- never a false proof.

Metavariables are represented as `Meta` terms during elaboration and evaluated
to neutrals headed by `VMH`; solutions are stored as terms over the context
depth at which the meta was created.  `zonk` substitutes them out before the
kernel ever sees the term.
"""

from kernel.syntax import (Sort, Var, Pi, Lam, App, Sigma, Pair, Fst, Snd,
                           Const, shift, IndDef, CtorDef, RecDef, DefEntry)
from kernel import nbe as K
from kernel.check import Ctx, TypeError_


class ElabError(Exception):
    pass


# ---------------------------------------------------------------------------
# Metavariables
# ---------------------------------------------------------------------------

class MVar:
    __slots__ = ("id", "depth", "solution")

    def __init__(self, mid, depth):
        self.id = mid
        self.depth = depth
        self.solution = None


class Meta(K.Term):
    """Frontend-only term node standing for an unsolved argument."""
    __slots__ = ("mv",)

    def __init__(self, mv):
        self.mv = mv


class VMH(K.Value):
    """Neutral head for an unsolved meta."""
    __slots__ = ("mv",)

    def __init__(self, mv):
        self.mv = mv

    def __repr__(self):
        return f"?m{self.mv.id}"


def _is_meta_neutral(v):
    return (v.__class__ is K.VNeutral and v.head.__class__ is VMH
            and len(v.spine) == 0)


# ---------------------------------------------------------------------------
# Frontend evaluation / quoting (thin wrappers over the kernel's NbE)
# ---------------------------------------------------------------------------

def feval(t, env):
    """Frontend evaluation: like the kernel's eval but tolerant of Meta
    nodes at any depth (they become VMH-headed neutrals)."""
    c = t.__class__
    if c is Meta:
        return K.VNeutral(VMH(t.mv))
    if c is Var:
        i = t.idx
        if i >= len(env):
            raise ElabError(f"unbound variable index {i}")
        return env[-1 - i]
    if c is Sort:
        return K.VSort(t.level)
    if c is Const:
        return K.eval_const(t.name)
    if c is Pi:
        return K.VPi(feval(t.a, env), K.Closure(env, t.b))
    if c is Lam:
        return K.VLam(feval(t.a, env), K.Closure(env, t.b))
    if c is App:
        return _fvapply(feval(t.f, env), feval(t.a, env))
    if c is Sigma:
        return K.VSigma(feval(t.a, env), K.Closure(env, t.b))
    if c is Pair:
        return K.VPair(feval(t.a, env), feval(t.b, env))
    if c is Fst:
        return _fvfst(feval(t.p, env))
    if c is Snd:
        return _fvsnd(feval(t.p, env))
    raise ElabError(f"feval: unknown term node {t!r}")


def _fvapply(vf, va):
    c = vf.__class__
    if c is K.VLam:
        return vf.cl.apply(va)
    if c is K.VNeutral:
        return K.VNeutral(vf.head, vf.spine + (K.OpApp(va),))
    if c is K.VCtor:
        return K.VCtor(vf.name, vf.args + (va,))
    if c is K.VRec:
        return K.try_iota(K.VRec(vf.ind, vf.arity, vf.args + (va,)))
    raise ElabError("ill-typed application during elaboration")


def _fvfst(vp):
    if vp.__class__ is K.VPair:
        return vp.a
    if vp.__class__ is K.VNeutral:
        return K.VNeutral(vp.head, vp.spine + (K.OpFst(),))
    raise ElabError("fst of non-pair during elaboration")


def _fvsnd(vp):
    if vp.__class__ is K.VPair:
        return vp.b
    if vp.__class__ is K.VNeutral:
        return K.VNeutral(vp.head, vp.spine + (K.OpSnd(),))
    raise ElabError("snd of non-pair during elaboration")


def fquote(v, lvl):
    """Readback that tolerates VMH-headed neutrals (metas) at any depth."""
    c = v.__class__
    if c is K.VSort:
        return Sort(v.level)
    if c is K.VVar:
        return Var(lvl - 1 - v.level)
    if c is VMH:
        return Meta(v.mv)
    if c is K.VNeutral:
        h = v.head
        if h.__class__ is VMH:
            t = Meta(h.mv)
        elif h.__class__ is K.VVar:
            t = Var(lvl - 1 - h.level)
        else:
            t = Const(h.name)
        for op in v.spine:
            if op.__class__ is K.OpApp:
                t = App(t, fquote(op.arg, lvl))
            elif op.__class__ is K.OpFst:
                t = Fst(t)
            else:
                t = Snd(t)
        return t
    if c is K.VPi:
        return Pi(fquote(v.a, lvl),
                  fquote(v.cl.apply(K.VNeutral(K.VVar(lvl))), lvl + 1))
    if c is K.VLam:
        return Lam(fquote(v.a, lvl),
                   fquote(v.cl.apply(K.VNeutral(K.VVar(lvl))), lvl + 1))
    if c is K.VSigma:
        return Sigma(fquote(v.a, lvl),
                     fquote(v.cl.apply(K.VNeutral(K.VVar(lvl))), lvl + 1))
    if c is K.VPair:
        return Pair(fquote(v.a, lvl), fquote(v.b, lvl))
    if c is K.VCtor:
        t = Const(v.name)
        for a in v.args:
            t = App(t, fquote(a, lvl))
        return t
    if c is K.VRec:
        t = Const(K.GLOBAL_ENV.rec_name(v.ind))
        for a in v.args:
            t = App(t, fquote(a, lvl))
        return t
    raise ElabError(f"fquote: unknown value {v!r}")


# ---------------------------------------------------------------------------
# Meta-aware conversion with first-order assignment
# ---------------------------------------------------------------------------

def uconv(u, v, lvl):
    if _is_meta_neutral(u):
        return _solve(u.head.mv, v, lvl)
    if _is_meta_neutral(v):
        return _solve(v.head.mv, u, lvl)
    cu, cv = u.__class__, v.__class__
    if cu is K.VSort:
        return cv is K.VSort and u.level == v.level
    if cu is K.VLam:
        if cv is K.VLam:
            fr = K.VNeutral(K.VVar(lvl))
            return (uconv(u.a, v.a, lvl)
                    and uconv(u.cl.apply(fr), v.cl.apply(fr), lvl + 1))
            # eta fallthrough below
        return uconv(u.cl.apply(_fr(lvl)), _eta(v, lvl), lvl + 1)
    if cv is K.VLam:
        return uconv(_eta(u, lvl), v.cl.apply(_fr(lvl)), lvl + 1)
    if cu is K.VNeutral and cv is K.VNeutral:
        hu, hv = u.head, v.head
        if hu.__class__ is not hv.__class__:
            return False
        if hu.__class__ is K.VVar:
            if hu.level != hv.level:
                return False
        elif hu.__class__ is VMH:
            if hu.mv is not hv.mv:
                return False
        else:
            if hu.name != hv.name:
                return False
        if len(u.spine) != len(v.spine):
            return False
        for ou, ov in zip(u.spine, v.spine):
            if ou.__class__ is not ov.__class__:
                return False
            if ou.__class__ is K.OpApp and not uconv(ou.arg, ov.arg, lvl):
                return False
        return True
    if cu is K.VPi and cv is K.VPi:
        fr = _fr(lvl)
        return uconv(u.a, v.a, lvl) and uconv(u.cl.apply(fr),
                                              v.cl.apply(fr), lvl + 1)
    if cu is K.VSigma and cv is K.VSigma:
        fr = _fr(lvl)
        return uconv(u.a, v.a, lvl) and uconv(u.cl.apply(fr),
                                              v.cl.apply(fr), lvl + 1)
    if cu is K.VPair and cv is K.VPair:
        return uconv(u.a, v.a, lvl) and uconv(u.b, v.b, lvl)
    if cu is K.VCtor and cv is K.VCtor:
        if u.name != v.name or len(u.args) != len(v.args):
            return False
        return all(uconv(x, y, lvl) for x, y in zip(u.args, v.args))
    if cu is K.VRec and cv is K.VRec:
        if u.ind != v.ind or len(u.args) != len(v.args):
            return False
        return all(uconv(x, y, lvl) for x, y in zip(u.args, v.args))
    if cu is K.VInd and cv is K.VInd:
        return u.name == v.name
    return False


def _fr(lvl):
    return K.VNeutral(K.VVar(lvl))


def _eta(v, lvl):
    if v.__class__ is K.VNeutral:
        return K.VNeutral(v.head, v.spine + (K.OpApp(_fr(lvl)),))
    return K.vapply(v, _fr(lvl))


def _occurs_meta(t, mv, depth=0):
    c = t.__class__
    if c is Meta:
        return t.mv is mv or (t.mv.solution is not None
                              and _occurs_meta(t.mv.solution, mv, depth))
    if c in (Sort, Const, Var):
        return False
    if c is Pi or c is Sigma or c is Lam:
        return (_occurs_meta(t.a, mv, depth)
                or _occurs_meta(t.b, mv, depth + 1))
    if c is App:
        return (_occurs_meta(t.f, mv, depth)
                or _occurs_meta(t.a, mv, depth))
    if c is Pair:
        return (_occurs_meta(t.a, mv, depth)
                or _occurs_meta(t.b, mv, depth))
    if c is Fst or c is Snd:
        return _occurs_meta(t.p, mv, depth)
    return False


def _solve(mv, v, lvl):
    if mv.solution is not None:
        if lvl != mv.depth:
            return False
        env = [K.VNeutral(K.VVar(i)) for i in range(mv.depth)]
        return uconv(feval(mv.solution, env), v, lvl)
    if lvl != mv.depth:
        raise ElabError(
            f"meta ?m{mv.id} created at depth {mv.depth} but solved at "
            f"{lvl}; supply the argument explicitly")
    sol = fquote(v, lvl)
    if _occurs_meta(sol, mv):
        return False
    mv.solution = sol
    return True


def zonk(t, depth=0):
    """Substitute solved metas throughout; error if any remain."""
    c = t.__class__
    if c is Meta:
        mv = t.mv
        if mv.solution is None:
            raise ElabError(f"unsolved metavariable ?m{mv.id}")
        sol = shift(mv.solution, depth - mv.depth)
        return zonk(sol, depth)
    if c in (Sort, Const, Var):
        return t
    if c is Pi or c is Sigma or c is Lam:
        return c(zonk(t.a, depth), zonk(t.b, depth + 1))
    if c is App:
        return App(zonk(t.f, depth), zonk(t.a, depth))
    if c is Pair:
        return Pair(zonk(t.a, depth), zonk(t.b, depth))
    if c is Fst:
        return Fst(zonk(t.p, depth))
    if c is Snd:
        return Snd(zonk(t.p, depth))
    raise ElabError(f"zonk: unknown node {t!r}")


# ---------------------------------------------------------------------------
# Implicit-argument registry (filled by the declaration loader)
# ---------------------------------------------------------------------------

IMPLICITS = {}       # global name -> list[bool] per leading Pi binder


def implicits_for(name):
    return IMPLICITS.get(name)


# ---------------------------------------------------------------------------
# The elaborator proper
# ---------------------------------------------------------------------------

class LocalVar:
    __slots__ = ("name", "ty")

    def __init__(self, name, ty):
        self.name = name
        self.ty = ty


class Elaborator:
    def __init__(self):
        self._meta_counter = 0

    def elaborate_top(self, ast, ctx, expected=None):
        """Public entry: elaborate + unify against expected + zonk.
        Inferred types may be None when the context carries untyped locals
        (declaration headers); the kernel re-checks everything afterwards."""
        term, ty = self._infer(ast, list(ctx), expected=expected)
        n = len(list(ctx))
        if expected is not None and ty is not None and \
                not uconv(ty, expected, n):
            raise ElabError(
                f"elaboration type mismatch:\n  inferred: "
                f"{K.quote(ty, len(list(ctx)))}\n  expected: "
                f"{K.quote(expected, len(list(ctx)))}")
        return zonk(term)

    def fresh_meta(self, depth):
        self._meta_counter += 1
        return MVar(self._meta_counter - 1, depth)

    # -- context helpers ---------------------------------------------------
    @staticmethod
    def env_of(ctx):
        return [K.VNeutral(K.VVar(i)) for i in range(len(ctx))]

    # -- entry points --------------------------------------------------------
    def infer(self, ast, ctx):
        return self._infer(ast, ctx)

    def check(self, ast, expected, ctx):
        term, ty = self._infer(ast, ctx, expected=expected)
        if ty is not None and not uconv(ty, expected, len(ctx)):
            raise ElabError(
                f"elaboration type mismatch:\n  inferred: "
                f"{fquote(ty, len(ctx))}\n  expected: "
                f"{fquote(expected, len(ctx))}")
        return term

    # -- internals -------------------------------------------------------------
    def _new_meta_term(self, ctx):
        mv = self.fresh_meta(len(ctx))
        return Meta(mv)

    def _resolve_local(self, name, ctx):
        for idx, lv in enumerate(reversed(ctx)):
            if lv.name == name:
                return Var(idx), ctx[len(ctx) - 1 - idx].ty
        return None, None

    def _const_type(self, name):
        return K.GLOBAL_ENV.type_of(name)

    def _infer(self, ast, ctx, expected=None):
        c = ast.__class__.__name__

        if c == "SVar":
            name = ast.name
            t, ty = self._resolve_local(name, ctx)
            if t is not None:
                return t, ty
            if name in K.GLOBAL_ENV:
                from frontend.parser import SApp as _SApp
                if implicits_for(name):
                    # let the application machinery fill leading/trailing
                    # implicit binders (positional semantics)
                    return self._app(_SApp(ast, []), ctx, expected)
                return Const(name), self._const_type(name)
            raise ElabError(f"unknown identifier {name}")

        if c == "SSort":
            return Sort(ast.level), K.VSort(ast.level + 1)

        if c == "SNum":
            return self._numeral(ast.value, ctx)

        if c == "SLam":
            return self._lam(ast, ctx, expected)

        if c == "SPi":
            return self._pi(ast, ctx)

        if c == "SSigma":
            a, ta = self._infer(ast.first, ctx)
            ta_lvl = self._must_sort(ta, ctx, "sigma first component")
            dom_v = feval(a, self.env_of(ctx))
            b, tb = self._infer(ast.second, ctx + [LocalVar("_", dom_v)])
            tb_lvl = self._must_sort(tb, ctx + [LocalVar("_", dom_v)],
                                     "sigma second component")
            from kernel.syntax import max_level
            return Sigma(a, b), K.VSort(max_level(ta_lvl, tb_lvl))

        if c == "SApp":
            return self._app(ast, ctx, expected)

        if c == "SPair":
            if expected is None or expected.__class__ is not K.VSigma:
                raise ElabError("pair notation requires an expected sigma "
                                "type")
            a_t = self.check(ast.a, expected.a, ctx)
            av = feval(a_t, self.env_of(ctx))
            b_t = self.check(ast.b, expected.cl.apply(av), ctx)
            return Pair(a_t, b_t), expected

        if c == "SFst":
            p, tp = self._infer(ast.p, ctx)
            if tp.__class__ is not K.VSigma:
                raise ElabError("fst of non-sigma")
            return Fst(p), tp.a

        if c == "SSnd":
            p, tp = self._infer(ast.p, ctx)
            if tp.__class__ is not K.VSigma:
                raise ElabError("snd of non-sigma")
            pv = feval(p, self.env_of(ctx))
            fstv = K.vfst(pv)
            return Snd(p), tp.cl.apply(fstv)

        raise ElabError(f"elaborate: unknown AST node {c}")

    def _numeral(self, k, ctx):
        for g in ("Nat", "zero", "succ"):
            if g not in K.GLOBAL_ENV:
                raise ElabError(f"numeral literals need the prelude ({g})")
        nat_ty = self._const_type("Nat")
        t = Const("zero")
        for _ in range(k):
            t = App(Const("succ"), t)
        return t, nat_ty

    def _must_sort(self, ty, ctx, what):
        if ty.__class__ is not K.VSort:
            raise ElabError(f"{what} is not a universe")
        return ty.level

    def _pi(self, ast, ctx):
        from kernel.syntax import max_level
        levels = []
        cur = list(ctx)
        tele_terms = []
        for (nm, ty_ast, imp) in ast.telescope:
            t, tt = self._infer(ty_ast, cur)
            # Untyped locals (declaration headers) carry no level; default 0.
            lvl = 0 if tt is None else self._must_sort(tt, cur,
                                                       f"binder {nm}")
            levels.append((lvl, t))
            dom_v = feval(t, self.env_of(cur))
            cur = cur + [LocalVar(nm, dom_v)]
            tele_terms.append(t)
        body, bt = self._infer(ast.body, cur)
        blvl = 0 if bt is None else self._must_sort(bt, cur, "codomain")
        out = body
        for nm_idx in range(len(tele_terms) - 1, -1, -1):
            out = Pi(tele_terms[nm_idx], out)
        total = blvl
        for lvl, _ in levels:
            total = max_level(total, lvl)
        return out, K.VSort(total)

    def _lam(self, ast, ctx, expected):
        binders = list(ast.binders)
        anns = []           # kernel annotation terms (may contain metas)
        doms = []           # domain values
        cur = list(ctx)
        exp = expected
        for (nm, ty_ast, imp) in binders:
            if exp is not None and exp.__class__ is K.VPi:
                dom_v = exp.a
                if ty_ast is not None:
                    ann_t, _ = self._infer(ty_ast, cur)
                    if not uconv(feval(ann_t, self.env_of(cur)), dom_v,
                                 len(cur)):
                        raise ElabError(
                            f"lambda binder {nm}: annotation does not match "
                            f"the expected domain")
                    ann = zonk(ann_t, len(cur))
                else:
                    ann = fquote(dom_v, len(cur))
                body_exp = exp.cl.apply(_fr(len(cur)))
            else:
                if ty_ast is None:
                    raise ElabError(
                        f"lambda binder {nm} needs an annotation (or an "
                        f"expected function type)")
                ann_t, _ = self._infer(ty_ast, cur)
                ann = zonk(ann_t, len(cur))
                dom_v = feval(ann, self.env_of(cur))
                body_exp = None
            anns.append(ann)
            doms.append(dom_v)
            cur.append(LocalVar(nm, dom_v))
            exp = body_exp
        body_t, body_ty = self._infer(ast.body, cur)
        out = body_t
        for ann in reversed(anns):
            out = Lam(ann, out)
        # assemble the Pi type value bottom-up
        ty_val = body_ty
        n0 = len(ctx)
        for i in range(len(anns) - 1, -1, -1):
            depth_i = n0 + i                      # context length at binder i
            q = fquote(ty_val, depth_i + 1)       # db 0 == binder i
            env_i = [K.VNeutral(K.VVar(k)) for k in range(depth_i)]
            ty_val = K.VPi(doms[i], K.Closure(env_i, q))
        return out, ty_val

    def _app(self, ast, ctx, expected):
        head = ast.head
        bang = ast.bang
        # resolve head
        if head.__class__.__name__ == "SVar":
            name = head.name
            ht, hty = self._resolve_local(name, ctx)
            flags = None
            if ht is None:
                if name not in K.GLOBAL_ENV:
                    raise ElabError(f"unknown identifier {name}")
                ht = Const(name)
                hty = self._const_type(name)
                flags = implicits_for(name)
            else:
                flags = None
        else:
            ht, hty = self._infer(head, ctx)
            flags = None
        if flags is None:
            # count leading pis as explicit
            flags = []

        out = ht
        tf = hty
        ai = 0          # next explicit arg
        bi = 0          # next braced (implicit-marked) arg
        fi = 0          # binder ordinal
        args = ast.args
        braced = getattr(ast, "braced", ())
        env = self.env_of(ctx)
        if tf is None:
            # Head is a local of unknown type (declaration-header context):
            # elaborate arguments in infer mode and assemble blindly; the
            # kernel will validate the result later.
            for arg in ast.args:
                at, _aty = self._infer(arg, ctx)
                out = App(out, at)
            for barg in getattr(ast, "braced", ()):
                at, _aty = self._infer(barg, ctx)
                out = App(out, at)
            return out, None

        # Syntactic binder plan for the implicit-stealing lookahead.
        plan = None
        if ht.__class__ is Const:
            entry = K.GLOBAL_ENV.get(ht.name)
            if entry is not None and getattr(entry, "type", None) is not None:
                pt = entry.type
                plan = []
                while pt.__class__ is Pi:
                    plan.append(False)
                    pt = pt.b

        while True:
            if tf.__class__ is not K.VPi:
                break
            is_impl = fi < len(flags) and flags[fi]
            if is_impl:
                if bi < len(braced):
                    at = self.check(braced[bi], tf.a, ctx)
                    out = App(out, at)
                    tf = tf.cl.apply(feval(at, env))
                    bi += 1
                    fi += 1
                    continue
                reserve = sum(1 for j in range(fi + 1, len(plan or []))
                              if not plan[j])
                if ai < len(args) and len(args) - ai > reserve:
                    # steal a positional argument for this implicit slot
                    arg = args[ai]
                    at = self.check(arg, tf.a, ctx)
                    out = App(out, at)
                    tf = tf.cl.apply(feval(at, env))
                    ai += 1
                    fi += 1
                    continue
                mt = self._new_meta_term(ctx)
                out = App(out, mt)
                tf = tf.cl.apply(feval(mt, env))
                fi += 1
                continue
            # explicit binder
            if ai < len(args):
                arg = args[ai]
                at = self.check(arg, tf.a, ctx)
                out = App(out, at)
                tf = tf.cl.apply(feval(at, env))
                ai += 1
                fi += 1
                continue
            break
        if ai < len(args) or bi < len(braced):
            raise ElabError(
                f"too many arguments in application "
                f"(head accepted {ai} explicit / {bi} implicit)")
        # fill trailing implicits
        while tf.__class__ is K.VPi and fi < len(flags) and flags[fi]:
            mt = self._new_meta_term(ctx)
            out = App(out, mt)
            tf = tf.cl.apply(feval(mt, env))
            fi += 1
        return out, tf


def _dummy():
    raise ElabError("internal: dummy closure evaluated")


def elaborate(ast, ctx=(), expected=None):
    """Elaborate a surface AST in a local context (list of LocalVar).
    Returns a fully zonked, kernel-ready term."""
    e = Elaborator()
    term, ty = e._infer(ast, list(ctx), expected=expected)
    if expected is not None and not uconv(ty, expected, len(list(ctx))):
        raise ElabError("elaboration failed to meet expected type")
    zt = zonk(term)
    return zt
