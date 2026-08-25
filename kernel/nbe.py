"""Normalization-by-evaluation (NbE) engine and conversion checking.

This module is the heart of definitional equality and is firmly inside the
trusted computing base (TCB).  It is deliberately small:

  * eval   : Term -> Env -> Value      (eager, call-by-value NbE)
  * quote  : Value -> Level -> Term    (readback to beta/iota-normal form)
  * conv   : conversion checking up to beta / iota / delta / eta(for functions)

Values:
  VSort, VPi, VLam, VSigma, VPair  -- canonical
  VNeutral(head, spine)            -- variables (+ projections/applications)
  VCtor                            -- constructor application (partial or full)
  VRec                             -- recursor application (partial or stuck)
  VAx, VInd                        -- opaque constants / inductive type names

Environments map de Bruijn indices: env[-1 - k] is the value of Var(k);
i.e. the environment is the context value-list with the innermost entry last.
"""

from .syntax import (Term, Sort, Var, Pi, Lam, App, Sigma, Pair, Fst, Snd,
                     Const, IndDef, CtorDef, RecDef)


class KernelError(Exception):
    pass


# ---------------------------------------------------------------------------
# Values
# ---------------------------------------------------------------------------

class Value:
    __slots__ = ()


class VSort(Value):
    __slots__ = ("level",)

    def __init__(self, level):
        self.level = level

    def __repr__(self):
        return f"Type{self.level}"


class Closure:
    """A suspended binder body: term + captured environment."""
    __slots__ = ("env", "body")

    def __init__(self, env, body):
        self.env = env
        self.body = body

    def apply(self, v):
        return eval(self.body, self.env + [v])


class VPi(Value):
    __slots__ = ("a", "cl")

    def __init__(self, a, cl):
        self.a = a
        self.cl = cl

    def __repr__(self):
        return f"({self.a!r} -> _)"


class VLam(Value):
    __slots__ = ("a", "cl")

    def __init__(self, a, cl):
        self.a = a
        self.cl = cl

    def __repr__(self):
        return "<fun>"


class VSigma(Value):
    __slots__ = ("a", "cl")

    def __init__(self, a, cl):
        self.a = a
        self.cl = cl


class VPair(Value):
    __slots__ = ("a", "b")

    def __init__(self, a, b):
        self.a = a
        self.b = b


class VVar(Value):
    """Neutral variable, tracked by de Bruijn LEVEL (0 = outermost)."""
    __slots__ = ("level",)

    def __init__(self, level):
        self.level = level

    def __repr__(self):
        return f"#{self.level}"


class VAx(Value):
    """Opaque constant (axiom / opaque def without unfolding)."""
    __slots__ = ("name",)

    def __init__(self, name):
        self.name = name


class VInd(Value):
    """An inductive type name used as a term."""
    __slots__ = ("name",)

    def __init__(self, name):
        self.name = name


class SpineOp:
    __slots__ = ()


class OpApp(SpineOp):
    __slots__ = ("arg",)

    def __init__(self, arg):
        self.arg = arg


class OpFst(SpineOp):
    __slots__ = ()


class OpSnd(SpineOp):
    __slots__ = ()


class VNeutral(Value):
    __slots__ = ("head", "spine")

    def __init__(self, head, spine=()):
        self.head = head          # VVar | VAx | VInd
        self.spine = tuple(spine)

    def __repr__(self):
        s = repr(self.head)
        for op in self.spine:
            if isinstance(op, OpApp):
                s = f"({s} {op.arg!r})"
            elif isinstance(op, OpFst):
                s = f".1({s})"
            else:
                s = f".2({s})"
        return s


class VCtor(Value):
    """Constructor application. args grows to nparams + nfields."""
    __slots__ = ("name", "args")

    def __init__(self, name, args=()):
        self.name = name
        self.args = tuple(args)

    def __repr__(self):
        if not self.args:
            return self.name
        return "(" + self.name + " " + " ".join(repr(a) for a in self.args) + ")"


class VRec(Value):
    """(Possibly partial) recursor application.

    Slots fill in order: params..., motive, methods..., indices..., target.
    Complete + neutral target => stuck; conversion compares componentwise.
    """
    __slots__ = ("ind", "arity", "args")

    def __init__(self, ind, arity, args=()):
        self.ind = ind
        self.arity = arity        # total number of args
        self.args = tuple(args)

    def __repr__(self):
        return "(" + self.ind + ".rec " + " ".join(map(repr, self.args)) + ")"


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------

def eval(t: Term, env):
    k = t.__class__
    if k is Var:
        i = t.idx
        if i >= len(env):
            raise KernelError(f"unbound variable index {i}")
        return env[-1 - i]
    if k is Sort:
        return VSort(t.level)
    if k is Const:
        return eval_const(t.name)
    if k is Pi:
        return VPi(eval(t.a, env), Closure(env, t.b))
    if k is Lam:
        return VLam(eval(t.a, env), Closure(env, t.b))
    if k is App:
        return vapply(eval(t.f, env), eval(t.a, env))
    if k is Sigma:
        return VSigma(eval(t.a, env), Closure(env, t.b))
    if k is Pair:
        return VPair(eval(t.a, env), eval(t.b, env))
    if k is Fst:
        return vfst(eval(t.p, env))
    if k is Snd:
        return vsnd(eval(t.p, env))
    raise KernelError(f"eval: unknown term node {t!r}")


def vapply(vf, va):
    c = vf.__class__
    if c is VLam:
        return vf.cl.apply(va)
    if c is VNeutral:
        return VNeutral(vf.head, vf.spine + (OpApp(va),))
    if c is VCtor:
        return VCtor(vf.name, vf.args + (va,))
    if c is VRec:
        nv = VRec(vf.ind, vf.arity, vf.args + (va,))
        return try_iota(nv)
    raise KernelError("ill-typed application encountered during evaluation")


def vfst(vp):
    if vp.__class__ is VPair:
        return vp.a
    if vp.__class__ is VNeutral:
        return VNeutral(vp.head, vp.spine + (OpFst(),))
    raise KernelError("projection of non-pair during evaluation")


def vsnd(vp):
    if vp.__class__ is VPair:
        return vp.b
    if vp.__class__ is VNeutral:
        return VNeutral(vp.head, vp.spine + (OpSnd(),))
    raise KernelError("projection of non-pair during evaluation")


def try_iota(rec: VRec):
    """If `rec` has all arguments and the target is a constructor value,
    perform the iota reduction; otherwise return the (stuck) recursor."""
    if len(rec.args) < rec.arity:
        return rec
    tgt = rec.args[-1]
    if tgt.__class__ is not VCtor:
        return rec                      # stuck on neutral scrutinee
    ind = GLOBAL_ENV.inductive(rec.ind)
    cname = tgt.name
    cd = GLOBAL_ENV.constructor(cname)
    if cd.ind != rec.ind:
        raise KernelError("iota: scrutinee constructor of wrong inductive")
    if len(tgt.args) != len(ind.params) + cd.nfields:
        raise KernelError("iota: partially applied constructor as scrutinee")
    pvals = tgt.args[:len(ind.params)]
    fvals = tgt.args[len(ind.params):]
    # Recompute the recursor with the *constructor's* parameter values to be
    # safe (they must agree with rec.args[:nparams] by typing).
    motive = rec.args[len(ind.params)]
    methods = rec.args[len(ind.params) + 1: len(ind.params) + 1 + len(ind.ctors)]
    idx_vals = rec.args[len(ind.params) + 1 + len(ind.ctors):-1]
    del idx_vals  # target's own indices; iota ignores them
    mval = methods[cd.cidx]
    args = list(fvals)
    # Build induction hypotheses for recursive fields.
    for (fty, is_rec, idx_exprs, j) in GLOBAL_ENV.field_info(cd):
        fv = fvals[j]
        if is_rec:
            env = list(pvals) + list(fvals[:j])
            ih_idx = [eval(e, env) for e in idx_exprs]
            ih = try_iota(VRec(rec.ind, rec.arity,
                               list(pvals) + [motive] + list(methods)
                               + ih_idx + [fv]))
            args.append(ih)
    out = mval
    for a in args:
        out = vapply(out, a)
    return out


# ---------------------------------------------------------------------------
# Quoting (readback to normal forms)
# ---------------------------------------------------------------------------

def quote(v: Value, lvl: int) -> Term:
    c = v.__class__
    if c is VSort:
        return Sort(v.level)
    if c is VVar:
        return Var(lvl - 1 - v.level)
    if c is VAx or c is VInd:
        return Const(v.name)
    if c is VNeutral:
        t = quote_head(v.head, lvl)
        for op in v.spine:
            if isinstance(op, OpApp):
                t = App(t, quote(op.arg, lvl))
            elif isinstance(op, OpFst):
                t = Fst(t)
            else:
                t = Snd(t)
        return t
    if c is VPi:
        return Pi(quote(v.a, lvl),
                  quote(v.cl.apply(_fresh(lvl)), lvl + 1))
    if c is VLam:
        return Lam(quote(v.a, lvl),
                   quote(v.cl.apply(_fresh(lvl)), lvl + 1))
    if c is VSigma:
        return Sigma(quote(v.a, lvl),
                     quote(v.cl.apply(_fresh(lvl)), lvl + 1))
    if c is VPair:
        return Pair(quote(v.a, lvl), quote(v.b, lvl))
    if c is VCtor:
        t = Const(v.name)
        for a in v.args:
            t = App(t, quote(a, lvl))
        return t
    if c is VRec:
        t = Const(GLOBAL_ENV.rec_name(v.ind))
        for a in v.args:
            t = App(t, quote(a, lvl))
        return t
    raise KernelError(f"quote: unknown value {v!r}")


def quote_head(h, lvl):
    if h.__class__ is VVar:
        return Var(lvl - 1 - h.level)
    if h.__class__ in (VAx, VInd):
        return Const(h.name)
    raise KernelError("bad neutral head")


# ---------------------------------------------------------------------------
# Conversion checking
# ---------------------------------------------------------------------------

def conv(u: Value, v: Value, lvl: int) -> bool:
    cu, cv = u.__class__, v.__class__
    if cu is VSort:
        return cv is VSort and u.level == v.level
    if cu is VLam:
        if cv is VLam:
            return (conv(u.a, v.a, lvl)
                    and conv(u.cl.apply(_fresh(lvl)),
                             v.cl.apply(_fresh(lvl)), lvl + 1))
        # eta expansion of the other side
        return conv(u.cl.apply(_fresh(lvl)), _eta_apply(v, lvl), lvl + 1)
    if cv is VLam:
        return conv(_eta_apply(u, lvl), v.cl.apply(_fresh(lvl)), lvl + 1)
    if cu is VNeutral and cv is VNeutral:
        return _conv_neutral(u, v, lvl)
    if cu is VPi and cv is VPi:
        return (conv(u.a, v.a, lvl)
                and conv(u.cl.apply(_fresh(lvl)), v.cl.apply(_fresh(lvl)),
                         lvl + 1))
    if cu is VSigma and cv is VSigma:
        return (conv(u.a, v.a, lvl)
                and conv(u.cl.apply(_fresh(lvl)), v.cl.apply(_fresh(lvl)),
                         lvl + 1))
    if cu is VPair and cv is VPair:
        return conv(u.a, v.a, lvl) and conv(u.b, v.b, lvl)
    if cu is VCtor and cv is VCtor:
        if u.name != v.name or len(u.args) != len(v.args):
            return False
        return all(conv(x, y, lvl) for x, y in zip(u.args, v.args))
    if cu is VRec and cv is VRec:
        if u.ind != v.ind or len(u.args) != len(v.args):
            return False
        return all(conv(x, y, lvl) for x, y in zip(u.args, v.args))
    if cu is VInd and cv is VInd:
        return u.name == v.name
    if cu is VAx and cv is VAx:
        return u.name == v.name
    return False


def _fresh(lvl):
    return VNeutral(VVar(lvl))


def _eta_apply(v, lvl):
    """Apply a neutral-like value to a fresh variable (eta expansion)."""
    return vapply(v, _fresh(lvl))


def _conv_neutral(u, v, lvl):
    hu, hv = u.head, v.head
    if hu.__class__ is not hv.__class__:
        return False
    if hu.__class__ is VVar:
        if hu.level != hv.level:
            return False
    else:
        if hu.name != hv.name:
            return False
    if len(u.spine) != len(v.spine):
        return False
    for ou, ov in zip(u.spine, v.spine):
        if ou.__class__ is not ov.__class__:
            return False
        if ou.__class__ is OpApp and not conv(ou.arg, ov.arg, lvl):
            return False
    return True


# ---------------------------------------------------------------------------
# Global environment (kernel-side registry)
# ---------------------------------------------------------------------------

class GlobalEnv:
    """Registry of global constants.  Entries are added only through the
    declaration processors (which type-check before inserting)."""

    def __init__(self):
        self.entries = {}     # name -> DefEntry | IndDef | CtorDef | RecDef
        self._type_cache = {}
        self._value_cache = {}
        self._finfo_cache = {}

    # -- lookups ----------------------------------------------------------
    def __contains__(self, name):
        return name in self.entries

    def get(self, name):
        return self.entries.get(name)

    def inductive(self, name) -> IndDef:
        e = self.entries.get(name)
        if not isinstance(e, IndDef):
            raise KernelError(f"{name} is not an inductive type")
        return e

    def constructor(self, name) -> CtorDef:
        e = self.entries.get(name)
        if not isinstance(e, CtorDef):
            raise KernelError(f"{name} is not a constructor")
        return e

    def rec_name(self, ind):
        return ind + ".rec"

    def rec(self, ind) -> RecDef:
        e = self.entries.get(self.rec_name(ind))
        if not isinstance(e, RecDef):
            raise KernelError(f"missing recursor for {ind}")
        return e

    def ind_type_term(self, name):
        """The type of the inductive constant itself:
        (params) -> (indices) -> Sort level."""
        t = self._type_cache.get(name)
        if isinstance(t, VSort) or t is not None:
            pass
        e = self.inductive(name)
        key = ("__term__", name)
        cached = getattr(self, "_ind_ty_terms", None)
        if cached is None:
            cached = {}
            self._ind_ty_terms = cached
        tt = cached.get(key)
        if tt is None:
            out = Sort(e.level)
            for _nm, ty in reversed(list(e.params) + list(e.indices)):
                out = Pi(ty, out)
            tt = out
            cached[key] = tt
        return tt

    def type_of(self, name):
        t = self._type_cache.get(name)
        if t is None:
            e = self.entries[name]
            if isinstance(e, IndDef):
                t = eval(self.ind_type_term(name), [])
            else:
                t = eval(e.type, [])
            self._type_cache[name] = t
        return t

    def value_of(self, name):
        """Value of a constant used as a term."""
        v = self._value_cache.get(name)
        if v is None:
            e = self.entries[name]
            if isinstance(e, IndDef):
                v = VNeutral(VInd(name))
            elif isinstance(e, CtorDef):
                v = VCtor(name)
            elif isinstance(e, RecDef):
                arity = (len(self.inductive(e.ind).params) + 1
                         + len(self.inductive(e.ind).ctors)
                         + len(self.inductive(e.ind).indices) + 1)
                v = VRec(e.ind, arity)
            else:
                if e.value is None:
                    v = VNeutral(VAx(name))
                else:
                    v = eval(e.value, [])
                    self._value_cache[name] = v
                    return v
            self._value_cache[name] = v
        return v

    def field_info(self, cd: CtorDef):
        """Decompose a constructor type into its FIELDS (skipping the leading
        parameter binders), flagging recursive ones and remembering their
        index expressions (for IH synthesis).  Cached per constructor name."""
        cached = self._finfo_cache.get(cd.name)
        if cached is not None:
            return cached
        ind = self.inductive(cd.ind)
        nparams = len(ind.params)
        out = []
        t = cd.type
        skip = nparams
        j = 0
        while t.__class__ is Pi:
            if skip > 0:
                skip -= 1
                t = t.b
                continue
            ft = t.a
            head, args = spine_of(ft)
            is_rec = (head.__class__ is Const and head.name == cd.ind)
            # index exprs are declared in context params ++ fields-before-j;
            # callers must evaluate them against exactly that prefix.
            idx_exprs = args[nparams:] if is_rec else []
            out.append((ft, is_rec, list(idx_exprs), j))
            j += 1
            t = t.b
        result = tuple(out)
        self._finfo_cache[cd.name] = result
        return result


def spine_of(t: Term):
    """Return (head, [args]) of an application spine."""
    args = []
    while t.__class__ is App:
        args.append(t.a)
        t = t.f
    args.reverse()
    return t, args


GLOBAL_ENV = GlobalEnv()


def eval_const(name):
    return GLOBAL_ENV.value_of(name)


# Convenience re-export
def nf(t: Term) -> Term:
    """Normal form of a closed term."""
    return quote(eval(t, []), 0)
