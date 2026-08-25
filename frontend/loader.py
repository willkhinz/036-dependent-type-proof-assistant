"""Declaration loader: parses source files and drives the kernel.

This is the orchestration layer of the frontend.  It is NOT trusted: every
kernel entry point it calls performs its own validation, and theorem proofs
are re-checked by the kernel after tactic elaboration.
"""

import os

from kernel.syntax import Pi as kPi, Lam as kLam
from kernel import nbe as K
from kernel.check import EMPTY, check as kernel_check, check_type
from kernel.inductives import add_def, process_data
from .parser import parse_file, ParseError, SPi, SLam
from .elaborate import Elaborator, ElabError, feval, fquote, zonk, LocalVar
from .tactics import Solver, Goal, TacError


class LoadError(Exception):
    pass


# ---------------------------------------------------------------------------
# Frontend-visible state (order matters for export / independent checking)
# ---------------------------------------------------------------------------

class Session:
    def __init__(self):
        self.order = []       # [('data'|'def'|'axiom'|'theorem', name)]
        self.theorems = {}    # name -> {'type': Term, 'term': Term}

    # -- helpers ---------------------------------------------------------
    def _reg(self, kind, name):
        if any(n == name for (_k, n) in self.order):
            raise LoadError(f"duplicate declaration name {name}")
        self.order.append((kind, name))


def _elaborate_type_telescope(elab, binders, body_ast):
    """Elaborate `binders -> body_ast`; returns (full_ty_term, anns, lvs)."""
    lvs = []
    anns = []
    for (nm, ty_ast, imp) in binders:
        if ty_ast is None:
            raise ElabError(f"binder {nm} in a declaration needs a type")
        ann = elab.elaborate_top(ty_ast, lvs)
        dom_v = feval(ann, [K.VNeutral(K.VVar(i)) for i in range(len(lvs))])
        lvs.append(LocalVar(nm, dom_v))
        anns.append(ann)
    body = elab.elaborate_top(body_ast, lvs)
    full = body
    for ann in reversed(anns):
        full = kPi(ann, full)
    return full, anns, lvs


def _extract_flags(ast):
    """Implicit flags from the leading SPi telescope of a type AST."""
    flags = []
    node = ast
    while node.__class__ is SPi:
        for (_nm, _ty, imp) in node.telescope:
            flags.append(imp)
        node = node.body
    return flags


class _DeclDriver:
    def __init__(self, session):
        self.session = session
        self.elab = Elaborator()

    def env_for(self, lvs):
        return [K.VNeutral(K.VVar(i)) for i in range(len(lvs))]

    # -- data -------------------------------------------------------------
    def data(self, d):
        lvs = []
        params_k = []
        for (nm, ty_ast, imp) in d.params:
            t = self.elab.elaborate_top(ty_ast, lvs)
            lvs.append(LocalVar(nm, None))
            params_k.append((nm, t))
        nparams = len(params_k)
        indices_k = []
        for (nm, ty_ast, _imp) in d.indices:
            t = self.elab.elaborate_top(ty_ast, lvs)
            lvs.append(LocalVar(nm, None))
            indices_k.append((nm, t))
        ctor_types = []
        # Provisionally register the type name (with its telescope) so
        # constructor types can reference and apply it; remove before full
        # validation.
        from kernel.syntax import IndDef as kIndDef
        K.GLOBAL_ENV.entries[d.name] = kIndDef(d.name, tuple(params_k),
                                               tuple(indices_k),
                                               d.sort_level, ())
        try:
            for (cn, cty_ast) in d.ctors:
                param_lvs = lvs[:nparams]
                t = self.elab.elaborate_top(cty_ast, list(param_lvs))
                ctor_types.append((cn, t))
        finally:
            K.GLOBAL_ENV.entries.pop(d.name, None)
            K.GLOBAL_ENV._type_cache.pop(d.name, None)
            K.GLOBAL_ENV._value_cache.pop(d.name, None)
        process_data(d.name, params_k, indices_k, d.sort_level, ctor_types)
        for (cn, _t) in ctor_types:
            from .elaborate import IMPLICITS
            IMPLICITS[cn] = [True] * nparams
        from .elaborate import IMPLICITS
        IMPLICITS[d.name] = [False] * (nparams + len(indices_k))
        IMPLICITS[d.name + ".rec"] = [False] * (nparams + 1 + len(d.ctors)
                                                + len(indices_k) + 1)
        self.session._reg("data", d.name)

    # -- def ----------------------------------------------------------------
    def definition(self, d):
        if d.binders:
            full, anns, lvs = _elaborate_type_telescope(self.elab, d.binders,
                                                        d.ty)
            flags = [imp for (_nm, _ty, imp) in d.binders]
            expected_body = feval(
                _peel_pis(full, len(anns)),
                [K.VNeutral(K.VVar(i)) for i in range(len(lvs))])
        else:
            full = self.elab.elaborate_top(d.ty, [])
            flags = _extract_flags(d.ty)
            anns = []
            lvs = []
            expected_body = feval(full, [])
        if d.value is None:
            raise LoadError(f"def {d.name}: missing value")

        # Provisional opaque entry so the body may reference itself
        # (recursive definitions); replaced by the real definition below.
        from kernel.syntax import DefEntry as kDefEntry
        K.GLOBAL_ENV.entries[d.name] = kDefEntry(d.name, full, None)
        K.GLOBAL_ENV._type_cache.pop(d.name, None)
        K.GLOBAL_ENV._value_cache.pop(d.name, None)
        try:
            value = self.elab.elaborate_top(d.value, lvs,
                                            expected=expected_body)
        except Exception:
            K.GLOBAL_ENV.entries.pop(d.name, None)
            K.GLOBAL_ENV._type_cache.pop(d.name, None)
            K.GLOBAL_ENV._value_cache.pop(d.name, None)
            raise
        wrapped = zonk(value, len(lvs))
        for ann in reversed(anns):
            wrapped = kLam(ann, wrapped)
        # authoritative kernel validation of the (possibly recursive) def
        kernel_check(EMPTY, wrapped, feval(full, []))
        K.GLOBAL_ENV.entries[d.name] = kDefEntry(d.name, full, wrapped)
        K.GLOBAL_ENV._type_cache.pop(d.name, None)
        K.GLOBAL_ENV._value_cache.pop(d.name, None)
        from .elaborate import IMPLICITS
        IMPLICITS[d.name] = flags
        self.session._reg("def", d.name)

    # -- axiom ---------------------------------------------------------------
    def axiom(self, d):
        if d.binders:
            full, _anns, _lvs = _elaborate_type_telescope(self.elab,
                                                          d.binders, d.ty)
            flags = [imp for (_nm, _ty, imp) in d.binders]
        else:
            full = self.elab.elaborate_top(d.ty, [])
            flags = _extract_flags(d.ty)
        add_def(d.name, full, None)
        from .elaborate import IMPLICITS
        IMPLICITS[d.name] = flags
        self.session._reg("axiom", d.name)

    # -- theorem ----------------------------------------------------------------
    def theorem(self, d):
        st = self.elab.elaborate_top(d.ty, [])
        st = zonk(st)
        check_type(EMPTY, st)
        expected = feval(st, [])
        if d.by_block is not None:
            solver = Solver()
            proof = solver.run_block(Goal([], st), d.by_block)
        else:
            proof = self.elab.elaborate_top(d.term, [], expected=expected)
        # authoritative verification (independent of how `proof` was built)
        kernel_check(EMPTY, proof, expected)
        self.session.theorems[d.name] = {"type": st, "term": proof}
        self.session._reg("theorem", d.name)

    def dispatch(self, d):
        cls = d.__class__.__name__
        if cls == "DData":
            return self.data(d)
        if cls == "DDef":
            return self.definition(d)
        if cls == "DAxiom":
            return self.axiom(d)
        if cls == "DTheorem":
            return self.theorem(d)
        raise LoadError(f"unknown declaration {cls}")


def _peel_pis(t, k):
    for _ in range(k):
        t = t.b
    return t


def load_source(src, session=None, filename="<input>"):
    """Parse and process declarations; returns the Session."""
    session = session or Session()
    try:
        decls = parse_file(src)
    except ParseError as e:
        raise LoadError(f"{filename}: {e}")
    driver = _DeclDriver(session)
    for d in decls:
        try:
            driver.dispatch(d)
        except (ElabError, TacError, K.KernelError) as e:
            raise LoadError(f"{filename}:{getattr(d, 'line', '?')} "
                            f"[{getattr(d, 'name', '?')}]: {e}")
    return session


def load_file(path, session=None):
    with open(path, "r") as fh:
        return load_source(fh.read(), session=session, filename=path)


def load_files(paths, session=None):
    session = session or Session()
    for p in paths:
        load_file(p, session=session)
    return session
