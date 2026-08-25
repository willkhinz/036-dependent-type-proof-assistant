"""Declaration processing: definitions, axioms, inductive types, positivity
checking and eliminator (recursor) generation.

Everything validates BEFORE inserting into the global environment, so a
rejected declaration cannot leave partial state behind.

This module is part of the trusted computing base (TCB).
"""

from .syntax import (Sort, Var, Pi, Lam, App, Sigma, Pair, Fst, Snd, Const,
                     IndDef, CtorDef, RecDef, DefEntry, shift)
from .nbe import (KernelError, GLOBAL_ENV, Value, VVar, VNeutral, VSort,
                  eval, conv, spine_of)
from .check import Ctx, EMPTY, infer, check, check_type


class DeclError(KernelError):
    pass


# ---------------------------------------------------------------------------
# Plain definitions / axioms
# ---------------------------------------------------------------------------

def add_def(name, type_term, value_term=None):
    if name in GLOBAL_ENV:
        raise DeclError(f"duplicate global name {name}")
    check_type(EMPTY, type_term)
    ty_val = eval(type_term, [])
    if value_term is not None:
        check(EMPTY, value_term, ty_val)
    GLOBAL_ENV.entries[name] = DefEntry(name, type_term, value_term)


def add_axiom(name, type_term):
    add_def(name, type_term, None)


# ---------------------------------------------------------------------------
# Open contexts: typing contexts whose variables are neutral VVar values
# ---------------------------------------------------------------------------

class OpenCtx:
    """A context of bound variables with neutral values, for checking
    open terms (telescopes, constructor types)."""

    def __init__(self):
        self.names = []     # innermost last
        self.types = []     # evaluated types, aligned with names

    def env(self):
        """Evaluation environment: variable k gets a neutral value."""
        return [VNeutral(VVar(i)) for i in range(len(self.names))]

    def ctx(self):
        return Ctx(tuple(zip(self.names, self.types)))

    def bind(self, name, type_term):
        ty_val = eval(type_term, self.env())
        self.names.append(name)
        self.types.append(ty_val)
        return ty_val

    def __len__(self):
        return len(self.names)


class _Scope:
    """Name -> de Bruijn index helper for building terms bottom-up."""

    def __init__(self, names=()):
        self.stack = list(names)

    def push(self, name):
        self.stack.append(name)

    def ref(self, name):
        for off, n in enumerate(reversed(self.stack)):
            if n == name:
                return Var(off)
        raise DeclError(f"internal error: unknown scope name {name}")

    def db(self, pos_from_bottom):
        return len(self.stack) - 1 - pos_from_bottom

    def __len__(self):
        return len(self.stack)


def _appspine(head, args):
    t = head
    for a in args:
        t = App(t, a)
    return t


# ---------------------------------------------------------------------------
# Inductive declarations
# ---------------------------------------------------------------------------

def process_data(name, params, indices, level, ctor_specs):
    """Register `data Name params : indices -> Sort level`.

    params/indices : [(binder_name, type_term)] -- each type term relative to
                     the preceding binders of its own telescope.
    ctor_specs     : [(ctor_name, ctor_type_term)] -- constructor type written
                     relative to params ++ preceding fields, ending in an
                     application `D pbar ibar`.
    """
    if name in GLOBAL_ENV:
        raise DeclError(f"duplicate global name {name}")
    seen = {name}
    for cn, _ in ctor_specs:
        if cn in seen or cn in GLOBAL_ENV:
            raise DeclError(f"duplicate constructor/global name {cn}")
        seen.add(cn)
    if not ctor_specs:
        raise DeclError(f"inductive {name}: at least one constructor required")

    # -- validate header telescopes -----------------------------------------
    oc = OpenCtx()
    for bn, bt in params + indices:
        check_type(oc.ctx(), bt)
        oc.bind(bn, bt)

    np, ni = len(params), len(indices)
    param_names = [pn for pn, _ in params]

    # -- provisional registration so constructor types can name D itself -----
    ind = IndDef(name, tuple(params), tuple(indices), level,
                 tuple())   # ctors filled in after validation
    GLOBAL_ENV.entries[name] = ind

    def _rollback():
        GLOBAL_ENV.entries.pop(name, None)
        GLOBAL_ENV._type_cache.pop(name, None)
        GLOBAL_ENV._value_cache.pop(name, None)

    try:
        # -- parse & structurally validate constructors ----------------------
        parsed = []
        for cn, ct in ctor_specs:
            fields, idx_args, nf = _validate_ctor(cn, ct, name, np, ni)
            parsed.append((cn, fields, idx_args, nf))

        # -- well-typedness of constructor types (whole telescope) -----------
        for (cn, ct), (_, _, _, _) in zip(ctor_specs, parsed):
            opc = OpenCtx()
            for pn, pty in params:
                opc.bind(pn, pty)
            check_type(opc.ctx(), ct)

        # -- strict positivity ------------------------------------------------
        for cn, fields, _idx, nf in parsed:
            for j, ft in enumerate(fields):
                _check_positivity(name, np, ft, prev_fields=j,
                                  ctx_desc=f"{name}.{cn} field {j}")

        # -- universe levels: every field type must live at Sort <= level ----
        for cn, fields, _idx, nf in parsed:
            opc = OpenCtx()
            for pn, pty in params:
                opc.bind(pn, pty)
            for j, ft in enumerate(fields):
                tv = infer(opc.ctx(), ft)
                if tv.__class__ is not VSort:
                    raise DeclError(f"{name}.{cn}: field {j} is not a type")
                if tv.level > level:
                    raise DeclError(
                        f"{name}.{cn}: field {j} lives in Sort {tv.level}, "
                        f"above the inductive's declared Sort {level}")
                opc.bind(f"_f{j}", ft)

        ind = IndDef(name, tuple(params), tuple(indices), level,
                     tuple(cn for cn, _, _, _ in parsed))
        rec_name = name + ".rec"
        rec_ty = _build_rec_type(ind, parsed)

        # -- replace provisional entry with the complete declaration ---------
        GLOBAL_ENV.entries[name] = ind
        GLOBAL_ENV._type_cache.pop(name, None)
        GLOBAL_ENV._value_cache.pop(name, None)

        # -- register constructors so the recursor can be checked ------------
        for k, ((cn, ct), (_, _, _, nf)) in enumerate(zip(ctor_specs, parsed)):
            wrapped = ct
            for _pn, pty in reversed(params):
                wrapped = Pi(pty, wrapped)
            GLOBAL_ENV.entries[cn] = CtorDef(cn, name, k, nf, wrapped)

        # -- final sanity: our own generated recursor must typecheck ----------
        check_type(EMPTY, rec_ty)
    except Exception:
        _rollback()
        for cn, _, _, _ in parsed:
            GLOBAL_ENV.entries.pop(cn, None)
            GLOBAL_ENV._type_cache.pop(cn, None)
            GLOBAL_ENV._value_cache.pop(cn, None)
        raise

    # -- commit ----------------------------------------------------------------
    try:
        GLOBAL_ENV.entries[rec_name] = RecDef(rec_name, name, rec_ty)
    except Exception:
        keys = ([cn for cn, _, _, _ in parsed] + [rec_name])
        for key in keys:
            GLOBAL_ENV.entries.pop(key, None)
            GLOBAL_ENV._type_cache.pop(key, None)
            GLOBAL_ENV._value_cache.pop(key, None)
        raise

    return ind


def _validate_ctor(cname, ct, ind_name, np, ni):
    """Peel the constructor telescope.  Returns (field_types, index_exprs,
    nfields)."""
    fields = []
    t = ct
    while t.__class__ is Pi:
        fields.append(t.a)
        t = t.b
    head, args = spine_of(t)
    if head.__class__ is not Const or head.name != ind_name:
        raise DeclError(
            f"constructor {cname}: conclusion must be an application of "
            f"{ind_name}, got {t!r}")
    if len(args) != np + ni:
        raise DeclError(
            f"constructor {cname}: conclusion applies {ind_name} to "
            f"{len(args)} arguments, expected {np} params + {ni} indices")
    nf = len(fields)
    total = nf + np
    for i in range(np):
        expected_idx = total - 1 - i
        a = args[i]
        if not (a.__class__ is Var and a.idx == expected_idx):
            raise DeclError(
                f"constructor {cname}: parameter {i} of {ind_name} must be "
                f"used uniformly in the conclusion (got {a!r})")
    return fields, args[np:], nf


def _occurs_const(t, const_name, depth=0):
    c = t.__class__
    if c is Const:
        return t.name == const_name
    if c in (Sort, Var):
        return False
    if c in (Pi, Lam, Sigma):
        return (_occurs_const(t.a, const_name, depth)
                or _occurs_const(t.b, const_name, depth + 1))
    if c is App:
        return (_occurs_const(t.f, const_name, depth)
                or _occurs_const(t.a, const_name, depth))
    if c is Pair:
        return (_occurs_const(t.a, const_name, depth)
                or _occurs_const(t.b, const_name, depth))
    if c in (Fst, Snd):
        return _occurs_const(t.p, const_name, depth)
    return False


def _check_positivity(ind_name, np, F, prev_fields, ctx_desc):
    """Strict positivity of `ind_name` inside field type F.

    Allowed occurrences of D inside F:
      * bare `D` when D has no parameters;
      * `D p1 .. pnp` where each pi is exactly the corresponding parameter
        variable (uniform occurrence);
      always in strictly positive position (never left of an arrow), and never
      inside its own index arguments.  Occurrences under a lambda are rejected
      outright (keeps the checker simple and conservative).
    """
    # Within the field's context (params ++ prev_fields), param i counted from
    # the left has de Bruijn index (prev_fields + np - 1 - i).
    param_idx = {i: (prev_fields + np - 1 - i) for i in range(np)}

    def walk(t, d):
        c = t.__class__
        if c is Const:
            if t.name == ind_name and np != 0:
                raise DeclError(
                    f"{ctx_desc}: bare occurrence of parameterised "
                    f"{ind_name}")
            return
        if c in (Sort, Var):
            return
        if c is Pi:
            if _occurs_const(t.a, ind_name):
                raise DeclError(
                    f"{ctx_desc}: {ind_name} occurs in a negative position "
                    f"(left of an arrow): {t!r}")
            walk(t.b, d + 1)
            return
        if c is App:
            head, args = spine_of(t)
            if head.__class__ is Const and head.name == ind_name:
                if len(args) < np:
                    raise DeclError(
                        f"{ctx_desc}: partially applied recursive occurrence "
                        f"of {ind_name}")
                for i in range(np):
                    want = param_idx[i] + d
                    if not (args[i].__class__ is Var and args[i].idx == want):
                        raise DeclError(
                            f"{ctx_desc}: non-uniform recursive occurrence "
                            f"of {ind_name}: {t!r}")
                for extra in args[np:]:
                    if _occurs_const(extra, ind_name):
                        raise DeclError(
                            f"{ctx_desc}: {ind_name} occurs inside its own "
                            f"index arguments: {t!r}")
                return
            walk(head, d)
            for a in args:
                walk(a, d)
            return
        if c is Lam:
            if _occurs_const(t.a, ind_name) or _occurs_const(t.b, ind_name):
                raise DeclError(
                    f"{ctx_desc}: {ind_name} occurs under a lambda in a "
                    f"field type (rejected by conservativity)")
            return
        if c is Pair:
            walk(t.a, d)
            walk(t.b, d)
            return
        if c in (Fst, Snd):
            walk(t.p, d)
            return
        raise DeclError(f"{ctx_desc}: unexpected node {t!r}")

    walk(F, 0)


# ---------------------------------------------------------------------------
# Eliminator generation
#
# rec_D : (pbar) ->
#         (P : (ibar) -> (x : D pbar ibar) -> Sort l) ->
#         (m_c : (fields_c) -> (IH_f : P ibar_f f) -> P ibar_c (c pbar fbar)) ->
#         (ibar) -> (x : D pbar ibar) -> P ibar x
#
# The motive does NOT re-take the parameters; they are fixed by rec's own
# parameter binders.
# ---------------------------------------------------------------------------

def _build_rec_type(ind: IndDef, parsed):
    name = ind.name
    params, indices = ind.params, ind.indices
    np, ni, nc = len(params), len(indices), len(parsed)
    l = ind.level

    scope = _Scope()
    pis = []      # (binder_name, type_term) in binding order

    # ---- parameters -------------------------------------------------------
    for pn, pty in params:
        pis.append((pn, pty))
        scope.push(pn)

    def pref(i):
        return scope.ref(params[i][0])

    # ---- motive (context currently == params) ------------------------------
    #   (i1 : I1) -> .. -> (in : In) -> (x : D pbar ibar) -> Sort l
    # Index type I_k is declared relative to params but sits under the k
    # earlier index binders, hence shift k.  Built inside-out.
    ms = _Scope(list(scope.stack))
    for iname, _ in indices:
        ms.push(iname)
    x_ty = _appspine(Const(name),
                     [ms.ref(pn) for pn, _ in params]
                     + [ms.ref(iname) for iname, _ in indices])
    motive = Pi(x_ty, Sort(l))
    for k in range(ni - 1, -1, -1):
        iname, ity = indices[k]
        motive = Pi(shift(ity, k), motive)
    pis.append(("_P", motive))
    scope.push("_P")

    # ---- methods ------------------------------------------------------------
    for k, (cn, fields, idx_args, nf) in enumerate(parsed):
        sP = 1 + k          # binders sitting between params and the fields
        mty = _method_type(ind, cn, fields, idx_args, nf, np, scope, sP)
        pis.append((f"_m{k}", mty))
        scope.push(f"_m{k}")

    # ---- indices --------------------------------------------------------------
    run = 0
    base = 1 + nc
    for iname, ity in indices:
        pis.append((iname, shift(ity, base + run)))
        scope.push(iname)
        run += 1

    # ---- target -----------------------------------------------------------------
    x_ty = _appspine(Const(name),
                     [scope.ref(pn) for pn, _ in params]
                     + [scope.ref(iname) for iname, _ in indices])
    pis.append(("_tgt", x_ty))
    scope.push("_tgt")

    # ---- result -----------------------------------------------------------------
    out = _appspine(scope.ref("_P"),
                    [scope.ref(iname) for iname, _ in indices]
                    + [scope.ref("_tgt")])

    for nm, ty in reversed(pis):
        out = Pi(ty, out)
    return out


def _method_type(ind, cname, fields, idx_args, nf, np, outer_scope, sP):
    """Method type for constructor `cname`, valid in a context equal to
    `outer_scope` (params ++ _P ++ previous method binders).

    Constructor-relative terms (field types, index expressions) are declared
    against the context params ++ preceding fields.  In the method context,
    _P and previous methods sit BETWEEN the params and the fields, so we
    translate by NAME rather than shifting (the terms reference variables on
    both sides of the inserted binders).
    """
    from .syntax import translate
    param_names = [pn for pn, _ in ind.params]
    sc = _Scope(list(outer_scope.stack))
    pis = []

    old_prefix = list(param_names)   # grows with field names as we go

    def move(t):
        return translate(t, old_prefix + [], sc.stack + [])

    for j, ft in enumerate(fields):
        pis.append((f"_f{j}", move(ft)))
        sc.push(f"_f{j}")
        old_prefix.append(f"_f{j}")

    # recursive-field info straight from the parsed field types
    finfo = []
    for ft in fields:
        head, args = spine_of(ft)
        is_rec = (head.__class__ is Const and head.name == ind.name)
        finfo.append((is_rec, args[len(ind.params):] if is_rec else []))

    np_params = len(ind.params)
    ih = 0
    for j, (is_rec, iargs) in enumerate(finfo):
        if not is_rec:
            continue
        # index exprs are declared against params ++ fields-before-j
        saved = old_prefix[:]
        del old_prefix[np_params + j:]
        ih_ty = _appspine(sc.ref("_P"),
                          [move(a) for a in iargs]
                          + [sc.ref(f"_f{j}")])
        old_prefix[:] = saved
        pis.append((f"_ih{j}", ih_ty))
        sc.push(f"_ih{j}")
        ih += 1

    body = _appspine(sc.ref("_P"),
                     [move(a) for a in idx_args]
                     + [_appspine(Const(cname),
                                  [sc.ref(pn) for pn in param_names]
                                  + [sc.ref(f"_f{j}") for j in range(nf)])])

    out = body
    for nm, ty in reversed(pis):
        out = Pi(ty, out)
    return out
