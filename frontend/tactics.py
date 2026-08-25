"""Tactic engine: compiles tactic blocks into explicit kernel proof terms.

NOT part of the trusted computing base: every term produced here is handed to
`kernel.check`, which independently verifies it against the goal.  The kernel
never sees tactic states -- only closed, fully explicit terms.

Goal state: (ctx, goal_type_term); ctx entries carry SYNTACTIC types over the
same context.  Values are produced on demand via NbE with neutral variables.
"""

from kernel.syntax import (Sort, Var, Pi, Lam, App, Sigma, Pair, Fst, Snd,
                           Const, shift, subst1, IndDef, CtorDef, RecDef)
from kernel.nbe import spine_of
from kernel import nbe as K
from kernel.check import Ctx as K_Ctx
from kernel.check import check as kernel_check_, infer as kernel_infer
from .elaborate import (Elaborator, ElabError, feval, fquote, uconv, zonk,
                        LocalVar)


class TacError(Exception):
    pass


# ===========================================================================
# de Bruijn utilities
# ===========================================================================

def abstract_var(t, j, d=0):
    """Turn free variable j of t into the body-slot of one new outermost
    binder: occurrences of j (tracked through t's own binders) become the
    innermost slot; other free variables above j shift down."""
    c = t.__class__
    if c is Var:
        if t.idx == j + d:
            return Var(d)
        if t.idx > j + d:
            return Var(t.idx - 1)
        return t
    if c in (Sort, Const):
        return t
    if c in (Pi, Sigma, Lam):
        return c(abstract_var(t.a, j, d), abstract_var(t.b, j, d + 1))
    if c is App:
        return App(abstract_var(t.f, j, d), abstract_var(t.a, j, d))
    if c is Pair:
        return Pair(abstract_var(t.a, j, d), abstract_var(t.b, j, d))
    if c is Fst:
        return Fst(abstract_var(t.p, j, d))
    if c is Snd:
        return Snd(abstract_var(t.p, j, d))
    raise TacError(f"abstract_var: unknown node {t!r}")


def alpha_eq(a, b, d=0):
    """Structural equality of a with b shifted up by d."""
    if a.__class__ is not b.__class__:
        return False
    c = a.__class__
    if c is Var:
        return a.idx == b.idx + d
    if c is Sort:
        return a.level == b.level
    if c is Const:
        return a.name == b.name
    if c in (Pi, Sigma, Lam):
        return alpha_eq(a.a, b.a, d) and alpha_eq(a.b, b.b, d + 1)
    if c is App:
        return alpha_eq(a.f, b.f, d) and alpha_eq(a.a, b.a, d)
    if c is Pair:
        return alpha_eq(a.a, b.a, d) and alpha_eq(a.b, b.b, d)
    if c in (Fst, Snd):
        return alpha_eq(a.p, b.p, d)
    return False


def abstract_term(t, pat, d=0, found=None):
    """Replace every occurrence of `pat` (matched at the same binder depth,
    patterns under t's binders matched with the corresponding shift) by the
    bound slot Var(depth)."""
    if found is None:
        found = [False]
    if alpha_eq(t, pat, 0):
        found[0] = True
        return Var(d)
    c = t.__class__
    if c in (Sort, Const, Var):
        return t
    if c in (Pi, Sigma, Lam):
        return c(abstract_term(t.a, pat, d, found),
                 abstract_term(t.b, shift(pat, 1), d + 1, found))
    if c is App:
        return App(abstract_term(t.f, pat, d, found),
                   abstract_term(t.a, pat, d, found))
    if c is Pair:
        return Pair(abstract_term(t.a, pat, d, found),
                    abstract_term(t.b, pat, d, found))
    if c in (Fst, Snd):
        return c(abstract_term(t.p, pat, d, found))
    raise TacError("abstract_term: unknown node")


def delete_vars(t, desc_sorted):
    """Remove context entries (given DESCENDING by original index) from t's
    context, shifting the remaining variables."""
    for j in desc_sorted:
        t = abstract_var_keep_slot_count(t, j)
    return t


def abstract_var_keep_slot_count(t, j):
    """Like abstract_var but the removed slot does NOT become a binder: other
    variables simply close ranks (index > j decrease by one)."""
    def go(t, d=0):
        c = t.__class__
        if c is Var:
            if t.idx == j + d:
                raise TacError("delete_vars: variable still occurs")
            if t.idx > j + d:
                return Var(t.idx - 1)
            return t
        if c in (Sort, Const):
            return t
        if c in (Pi, Sigma, Lam):
            return c(go(t.a, d), go(t.b, d + 1))
        if c is App:
            return App(go(t.f, d), go(t.a, d))
        if c is Pair:
            return Pair(go(t.a, d), go(t.b, d))
        if c in (Fst, Snd):
            return c(go(t.p, d))
        raise TacError("delete_vars: unknown node")
    return go(t)


def insert_slots(t, asc_sorted):
    """Re-insert deleted context slots (ASCENDING original positions) into a
    term defined over the reduced context."""
    out = t
    for p in asc_sorted:
        out = shift(out, 1, cutoff=p)
    return out


def rebase_tele(t, tele_len, repl, d=0):
    """Rebuild constructor-relative term t (free variables live in a declared
    telescope of length `tele_len`) over a new context given by `repl`: a list
    of tele_len replacement terms valid in the NEW context at depth 0.
    Occurrences under t's own binders splice shift(repl[q], depth)."""
    c = t.__class__
    if c is Var:
        q = tele_len - 1 - (t.idx - d)
        if q < 0:
            raise TacError("rebase: variable outside telescope")
        return shift(repl[q], d)
    if c in (Sort, Const):
        return t
    if c in (Pi, Sigma, Lam):
        return c(rebase_tele(t.a, tele_len, repl, d),
                 rebase_tele(t.b, tele_len, repl, d + 1))
    if c is App:
        return App(rebase_tele(t.f, tele_len, repl, d),
                   rebase_tele(t.a, tele_len, repl, d))
    if c is Pair:
        return Pair(rebase_tele(t.a, tele_len, repl, d),
                    rebase_tele(t.b, tele_len, repl, d))
    if c in (Fst, Snd):
        return c(rebase_tele(t.p, tele_len, repl, d))
    raise TacError("rebase_tele: unknown node")


# ===========================================================================
# Goal state
# ===========================================================================

class Goal:
    __slots__ = ("ctx", "ty")

    def __init__(self, ctx, ty):
        # normalise entries to [name, syntactic-type, type-Value|None]
        norm = []
        for e in ctx:
            if len(e) == 2:
                nm, ty_t = e
                norm.append([nm, ty_t, None])
            else:
                norm.append(list(e))
        self.ctx = norm
        self.ty = ty

    @property
    def lvl(self):
        return len(self.ctx)

    def env(self):
        return [K.VNeutral(K.VVar(i)) for i in range(self.lvl)]

    def ty_value(self):
        return feval(self.ty, self.env())

    def kernel_ctx(self):
        entries = []
        for (n, _ty_t, ty_v) in self.ctx:
            if ty_v is None:
                ty_v = feval(_ty_t, self.env())
            entries.append((n, ty_v))
        return K_Ctx(tuple(entries))

    def names(self):
        return [e[0] for e in self.ctx]

    def __repr__(self):
        from .parser import show_term
        return f"|- {show_term(self.ty, self.names())}"


# ===========================================================================
# Solver
# ===========================================================================

class Solver:
    def __init__(self):
        self.elaborator = Elaborator()

    # ------------------------------------------------------------------
    # entry point
    # ------------------------------------------------------------------
    def run_block(self, goal, tacs):
        return self._seq(goal, list(tacs))

    def _seq(self, goal, tacs):
        if not tacs:
            raise TacError(f"tactic block ended with goals remaining: {goal!r}")
        head, rest = tacs[0], tacs[1:]
        res = self.apply_tac(goal, head)
        if res[0] == "done":
            if rest:
                raise TacError(f"tactic '{head.op}' solved the goal but "
                               f"more tactics follow")
            return res[1]
        _, ng, wrap = res
        inner = self._seq(ng, rest)
        return wrap(inner)

    def apply_tac(self, goal, tac):
        op = tac.op
        if op in ("intro", "intros"):
            return self.tac_intros(goal, tac.args)
        if op == "exact":
            return ("done", self.tac_exact(goal, tac.args[0]))
        if op in ("refl", "reflexivity"):
            return ("done", self.tac_refl(goal))
        if op == "symmetry":
            return self.tac_symmetry(goal)
        if op == "rewrite":
            return self.tac_rewrite(goal, tac.args[0])
        if op == "induction":
            return self.tac_induction(goal, tac)
        if op == "cases":
            return ("done", self.tac_cases(goal, tac))
        if op == "trivial":
            return ("done", self.tac_trivial(goal))
        raise TacError(f"unknown tactic '{op}'")

    # ------------------------------------------------------------------
    # elaboration glue
    # ------------------------------------------------------------------
    def elab_check(self, ast, goal):
        lvs = [LocalVar(e[0], e[2]) for e in goal.ctx]
        term = self.elaborator.check(ast, goal.ty_value(), lvs)
        z = zonk(term, goal.lvl)
        self.verify(goal, z)
        return z

    def elab_infer(self, ast, goal):
        lvs = [LocalVar(e[0], e[2]) for e in goal.ctx]
        t, ty = self.elaborator._infer(ast, lvs)
        return zonk(t, goal.lvl), ty

    def verify(self, goal, term):
        """Authoritative kernel verification of a candidate proof term."""
        expected = goal.ty_value()
        kernel_check_(goal.kernel_ctx(), term, expected)

    def type_of_term(self, goal, term):
        return kernel_infer(goal.kernel_ctx(), term)

    # ------------------------------------------------------------------
    # basic tactics
    # ------------------------------------------------------------------
    def tac_exact(self, goal, ast):
        return self.elab_check(ast, goal)

    def tac_refl(self, goal):
        ind, args = _as_id_app(goal.ty_value())
        if ind != "Id":
            raise TacError("refl: goal is not an equality")
        T_v, x_v, y_v = args
        if not uconv(x_v, y_v, goal.lvl):
            raise TacError("refl: the two sides are not convertible")
        T_t = fquote(T_v, goal.lvl)
        a_t = fquote(x_v, goal.lvl)
        term = App(App(Const("refl"), T_t), a_t)
        self.verify(goal, term)
        return term

    def tac_trivial(self, goal):
        try:
            return self.tac_refl(goal)
        except TacError:
            pass
        gv = goal.ty_value()
        if gv.__class__ is K.VNeutral:
            head_t = fquote(gv, goal.lvl)
            head, args = spine_of(head_t)
            if head.__class__ is Const and head.name == "True":
                term = Const("tt")
                self.verify(goal, term)
                return term
        raise TacError("trivial: goal is neither a reflexivity equality nor "
                       "True")

    def tac_intros(self, goal, names):
        wraps = []
        cur = goal
        for nm in names:
            res = self.tac_intro(cur, nm)
            wraps.append(res[2])
            cur = res[1]

        def compose(inner):
            for w in reversed(wraps):
                inner = w(inner)
            return inner
        return ("open", cur, compose)

    def tac_intro(self, goal, name):
        gv = goal.ty_value()
        if gv.__class__ is not K.VPi:
            raise TacError(f"intro: goal is not a function type: {goal!r}")
        dom_t = fquote(gv.a, goal.lvl)
        dom_v = gv.a
        body_t = fquote(gv.cl.apply(K.VNeutral(K.VVar(goal.lvl))),
                        goal.lvl + 1)
        ng = Goal(goal.ctx + [(name, dom_t, dom_v)], body_t)

        def wrap(inner):
            return Lam(dom_t, inner)
        return ("open", ng, wrap)

    def tac_symmetry(self, goal):
        ind, args = _as_id_app(goal.ty_value())
        if ind != "Id":
            raise TacError("symmetry: goal is not an equality")
        T_t = fquote(args[0], goal.lvl)
        x_t = fquote(args[1], goal.lvl)
        y_t = fquote(args[2], goal.lvl)
        ng = Goal(goal.ctx, App(App(App(Const("Id"), T_t), y_t), x_t))

        def wrap(inner):
            # idsym : {A}{x y}(p : Id A x y) -> Id A y x   (4 explicit args)
            out = Const("idsym")
            for a in (T_t, x_t, y_t, inner):
                out = App(out, a)
            return out
        return ("open", ng, wrap)

    # ------------------------------------------------------------------
    # rewrite (at the root of an equality goal, all occurrences)
    # ------------------------------------------------------------------
    def tac_rewrite(self, goal, h_ast):
        h_term, h_ty = self.elab_infer(h_ast, goal)
        hid, hargs = _as_id_app(h_ty)
        if hid != "Id":
            raise TacError("rewrite: hypothesis is not an equality")
        T_v, u_v, v_v = hargs
        gid, gargs = _as_id_app(goal.ty_value())
        if gid != "Id":
            raise TacError("rewrite: goal is not an equality")

        T_t = fquote(T_v, goal.lvl)
        u_t = fquote(u_v, goal.lvl)
        v_t = fquote(v_v, goal.lvl)
        h_t = zonk(h_term, goal.lvl)

        # orientation 1: replace u by v   (h : u = v used forwards)
        # orientation 2: replace v by u   (h used backwards)
        attempts = ((u_t, v_t, False), (v_t, u_t, True))
        for (src_t, dst_t, backwards) in attempts:
            found = [False]
            mot_body = abstract_term(goal.ty, src_t, 0, 0, found)
            if not found[0]:
                continue
            motive = Lam(T_t, mot_body)
            new_goal_t = subst1(mot_body, shift(dst_t, 1))
            # J transports along p : Id T dst src:  m : G[dst] |- G[src].
            # Our subproof proves G[dst] (= new goal); we want G[src]
            # (= original).  So J's p must be Id T dst src:
            if not backwards:       # src=u, dst=v: need Id T v u
                p_t = _mk_idsym(T_t, u_t, v_t, h_t)
            else:                   # src=v, dst=u: need Id T u v = h itself
                p_t = h_t

            def wrap(sub, T_t=T_t, dst_t=dst_t, src_t=src_t,
                     motive=motive, p_t=p_t):
                out = Const("Id.rec")
                for a in (T_t, dst_t, motive, sub, src_t, p_t):
                    out = App(out, a)
                return out
            ng = Goal(goal.ctx, new_goal_t)
            return ("open", ng, wrap)
        raise TacError("rewrite: neither side of the hypothesis occurs in "
                       "the goal")

    # ------------------------------------------------------------------
    # induction (on a local variable, optionally generalizing others)
    # ------------------------------------------------------------------
    def tac_induction(self, goal, tac):
        target = tac.args[0]
        gens = list(tac.gen)
        tgt_db = _find_local(goal.ctx, target)
        if tgt_db is None:
            raise TacError(f"induction: no local named '{target}'")

        ty_t = goal.ctx[tgt_db][1]
        ty_v = feval(ty_t, goal.env())
        ind_name, targs = _ind_head_and_args(ty_v)
        if ind_name is None:
            raise TacError("induction: target is not of an inductive type")
        ind = K.GLOBAL_ENV.inductive(ind_name)
        np, ni = len(ind.params), len(ind.indices)
        if len(targs) != np + ni:
            raise TacError("induction: target type is not fully applied")

        param_terms = [fquote(targs[k], goal.lvl) for k in range(np)]
        idx_terms = [fquote(targs[np + k], goal.lvl) for k in range(ni)]

        # ---- plan the motive binders --------------------------------------
        # Desired motive:  fun (i1)..(ini) (x) (g1)..(gm) => goal'
        # (outermost-first).  We process innermost-first, wrapping a Lam at
        # every step so slots nest correctly.
        idx_items = []
        for k, it in enumerate(idx_terms):
            db = _as_bare_local(it)
            if db is not None:
                idx_items.append(["var", db, goal.ctx[db][0],
                                  goal.ctx[db][1]])
            else:
                ann_v = self.type_of_term(goal, it)
                ann_t = fquote(ann_v, goal.lvl)
                idx_items.append(["term", it, f"_i{k}", ann_t])
        gen_items = []
        for gn in gens:
            gdb = _find_local(goal.ctx, gn)
            if gdb is None:
                raise TacError(f"induction: no local named '{gn}'")
            gen_items.append(["var", gdb, gn, goal.ctx[gdb][1]])
        tgt_item = ["var", tgt_db, target, ty_t]

        ordered = (list(reversed(gen_items)) + [tgt_item]
                   + list(reversed(idx_items)))

        # ---- abstract + wrap, innermost-first ------------------------------
        dropped_so_far = []           # original dbs removed so far
        wraps = 0                     # lambdas wrapped so far
        motive = goal.ty
        for it in ordered:
            if it[0] == "term":
                found = [False]
                core = abstract_term(motive, it[1], 0, 0, found)
                if not found[0]:
                    raise TacError(
                        "induction: index expression does not occur in the "
                        "goal")
            else:
                # free variables have been shifted by `wraps` outer lambdas
                # and decremented once per already-removed larger variable.
                bigger = sum(1 for d in dropped_so_far if d > it[1])
                cur_db = it[1] + wraps - bigger
                core = abstract_var(motive, cur_db)
            ann_o = delete_vars(it[3], sorted(set(dropped_so_far),
                                              reverse=True))
            motive = Lam(ann_o, core)
            wraps += 1
            if it[0] == "var":
                dropped_so_far.append(it[1])

        dropped_desc = sorted(set(dropped_so_far), reverse=True)
        dropped_asc = sorted(dropped_desc)

        import sys as _sys
        print("DBG2 tgt", tgt_db, "dropped", dropped_asc,
              "ctx", [e[0] for e in goal.ctx],
              "ordered", [(it[0], it[1] if it[0]=='var' else it[2]) for it in ordered],
              file=_sys.stderr)
        # motive now lives directly over the reduced context O
        o_ctx = [list(e) for i, e in enumerate(goal.ctx)
                 if i not in set(dropped_asc)]

        def to_outer(t_full):
            return delete_vars(t_full, dropped_desc)

        motive_o = motive
        param_o = [to_outer(t) for t in param_terms]
        idx_o = [to_outer(t) for t in idx_terms]

        # ---- branches ------------------------------------------------------
        methods = []
        for cn in ind.ctors:
            cd = K.GLOBAL_ENV.constructor(cn)
            fi = K.GLOBAL_ENV.field_info(cd)
            nf = cd.nfields
            n_ih = sum(1 for (_f, r, _ix, _j) in fi if r)
            clause = _find_clause(tac.clauses, cd.name)
            if clause is None:
                raise TacError(f"induction: missing case '{cd.name}'")
            _cn, binders, block = clause
            if len(binders) != nf + n_ih:
                raise TacError(
                    f"case {cd.name}: expected {nf + n_ih} binder names "
                    f"(fields then IHs), got {len(binders)}")

            bctx = list(o_ctx)
            base = len(o_ctx)
            total_added = nf + n_ih
            full_len = base + total_added
            full_env = [K.VNeutral(K.VVar(i)) for i in range(full_len)]
            # FULL-context de Bruijn index of field j / the whole block:
            fdb = lambda j: total_added - 1 - j
            for j in range(nf):
                ft_b = rebase_tele(fi[j][0], np + j,
                                   param_o + [Var(fdb(q))
                                              for q in range(j)])
                bctx.append([binders[j], ft_b,
                             feval(ft_b, full_env)])
            r = 0
            for (ft, is_rec, ix, jj) in fi:
                if not is_rec:
                    continue
                repl = param_o + [Var(fdb(q)) for q in range(jj)]
                ih_idx_args = [rebase_tele(e, np + jj, repl) for e in ix]
                ih_ty = motive_o
                for pt in param_o:
                    ih_ty = App(ih_ty, pt)
                for e in ih_idx_args:
                    ih_ty = App(ih_ty, e)
                ih_ty = App(ih_ty, Var(fdb(jj)))
                bctx.append([binders[nf + r], ih_ty,
                             feval(ih_ty, full_env)])
                r += 1

            # branch goal: motive applied to ctor index outputs + ctor app
            concl_ix = _ctor_index_outputs(cd, np)
            rebased = [rebase_tele(e, np + nf,
                                   param_o + [Var(fdb(q))
                                              for q in range(nf)])
                       for e in concl_ix]
            # NOTE: the motive does not re-take the params; they are fixed
            # inside it already.
            bg = motive_o
            for e in rebased:
                bg = App(bg, e)
            capp = Const(cd.name)
            for pt in param_o:
                capp = App(capp, pt)
            for j in range(nf):
                capp = App(capp, Var(fdb(j)))
            bg = App(bg, capp)

            # wrapper annotations: each added binder's type expressed in
            # the context OUTSIDE that wrapper (uniform down-shift).
            wrap_anns = []
            for j in range(nf):
                pos = base + j
                ann = shift(bctx[pos][1], pos - full_len)
                wrap_anns.append(ann)
            r = 0
            for (ft, is_rec, ix, jj) in fi:
                if not is_rec:
                    continue
                pos = base + nf + r
                ann = shift(bctx[pos][1], pos - full_len)
                wrap_anns.append(ann)
                r += 1

            bgoal = Goal(bctx, bg)
            mt = self.run_block(bgoal, block)
            self.verify(bgoal, mt)
            for ann in reversed(wrap_anns):
                mt = Lam(ann, mt)
            methods.append(mt)

        # ---- assemble --------------------------------------------------------
        # The motive and the methods live in the REDUCED context O (target
        # and generalized variables removed); they are lifted back into the
        # full context here.  The scrutinee, parameters and indices are
        # original full-context terms.
        def lift(t_o):
            return insert_slots(t_o, dropped_asc)

        app = Const(ind_name + ".rec")
        for pt in param_terms:
            app = App(app, pt)
        app = App(app, lift(motive_o))
        for m in methods:
            app = App(app, lift(m))
        for it in idx_terms:
            app = App(app, it)
        app = App(app, Var(tgt_db))

        self.verify(goal, app)
        return ("done", app)

    # ------------------------------------------------------------------
    # cases (on an arbitrary term of a parameterised inductive type)
    # ------------------------------------------------------------------
    def tac_cases(self, goal, tac):
        tgt_ast = tac.args[0]
        h_term, h_ty = self.elab_infer(tgt_ast, goal)
        ind_name, hargs = _ind_head_and_args(h_ty)
        if ind_name is None:
            raise TacError("cases: scrutinee is not of an inductive type")
        ind = K.GLOBAL_ENV.inductive(ind_name)
        np, ni = len(ind.params), len(ind.indices)
        if ni != 0:
            raise TacError(
                "cases: indexed families unsupported; use 'induction'")
        if len(hargs) != np:
            raise TacError("cases: scrutinee type is not fully applied")
        h_t = zonk(h_term, goal.lvl)
        ann = fquote(h_ty, goal.lvl)

        found = [False]
        mot_body = abstract_term(goal.ty, h_t, 0, 0, found)
        if not found[0]:
            raise TacError("cases: scrutinee does not occur in the goal")
        motive = Lam(ann, mot_body)

        param_terms = [fquote(hargs[k], goal.lvl) for k in range(np)]

        methods = []
        for cn in ind.ctors:
            cd = K.GLOBAL_ENV.constructor(cn)
            fi = K.GLOBAL_ENV.field_info(cd)
            nf = cd.nfields
            n_ih = sum(1 for (_f, r, _ix, _j) in fi if r)
            clause = _find_clause(tac.clauses, cd.name)
            if clause is None:
                raise TacError(f"cases: missing case '{cd.name}'")
            _cn, binders, block = clause
            if len(binders) != nf + n_ih:
                raise TacError(
                    f"case {cd.name}: expected {nf + n_ih} binders")
            bctx = list(goal.ctx)
            base = len(goal.ctx)
            field_db = [base + (nf + n_ih - 1 - j) for j in range(nf)]
            for j in range(nf):
                ft_b = rebase_tele(fi[j][0], np + j,
                                   param_terms + [Var(field_db[q])
                                                  for q in range(j)])
                bctx.append((binders[j], ft_b))
            r = 0
            for (ft, is_rec, ix, jj) in fi:
                if not is_rec:
                    continue
                ih_ty = motive
                for pt in param_terms:
                    ih_ty = App(ih_ty, pt)
                ih_ty = App(ih_ty, Var(field_db[jj]))
                bctx.append((binders[nf + r], ih_ty))
                r += 1
            bg = motive
            for pt in param_terms:
                bg = App(bg, pt)
            capp = Const(cd.name)
            for pt in param_terms:
                capp = App(capp, pt)
            for j in range(nf):
                capp = App(capp, Var(fdb(j)))
            bg = App(bg, capp)

            wrap_anns = []
            for j in range(nf):
                pos = base + j
                wrap_anns.append(shift(bctx[pos][1], pos - full_len))
            r = 0
            for (ft, is_rec, ix, jj) in fi:
                if not is_rec:
                    continue
                pos = base + nf + r
                wrap_anns.append(shift(bctx[pos][1], pos - full_len))
                r += 1

            bgoal = Goal(bctx, bg)
            mt = self.run_block(bgoal, block)
            self.verify(bgoal, mt)
            for ann in reversed(wrap_anns):
                mt = Lam(ann, mt)
            methods.append(mt)

        app = Const(ind_name + ".rec")
        for pt in param_terms:
            app = App(app, pt)
        app = App(app, motive)
        for m in methods:
            app = App(app, m)
        app = App(app, h_t)
        self.verify(goal, app)
        return app


# ===========================================================================
# helpers
# ===========================================================================

def _mk_idsym(T_t, x_t, y_t, p_t):
    out = Const("idsym")
    for a in (T_t, x_t, y_t, p_t):
        out = App(out, a)
    return out


def _as_id_app(gv):
    """Recognise `Id A x y`; returns ('Id', [A,x,y]) or (None, args)."""
    head, args = _spine_value(gv)
    name = None
    if head.__class__ is K.VInd:
        name = head.name
    elif head.__class__ is K.VNeutral and \
            head.head.__class__ is not K.VVar:
        name = getattr(head.head, "name", None)
    if name == "Id" and len(args) == 3:
        return "Id", args
    return name, args


def _spine_value(v):
    args = []
    while v.__class__ is K.VNeutral and v.spine and \
            v.spine[-1].__class__ is K.OpApp:
        args.append(v.spine[-1].arg)
        v = K.VNeutral(v.head, v.spine[:-1])
    args.reverse()
    return v, args


def _ind_head_and_args(ty_v):
    """If ty_v is a (possibly applied) inductive type name, return
    (IndDef-name, args); else (None, args)."""
    head, args = _spine_value(ty_v)
    if head.__class__ is K.VNeutral and not head.spine:
        head = head.head
        if head.__class__ is K.VInd:
            return head.name, args
        if head.__class__ is K.VAx:
            return head.name, args
    return None, args


def _find_local(ctx, name):
    for idx, e in enumerate(reversed(ctx)):
        if e[0] == name:
            return idx
    return None


def _as_bare_local(t):
    return t.idx if t.__class__ is Var else None


def _find_clause(clauses, cname):
    for (cn, bs, blk) in clauses:
        if cn == cname:
            return (cn, bs, blk)
    return None


def _ctor_index_outputs(cd, np):
    head, args = spine_of(cd.type)
    return args[np:]
