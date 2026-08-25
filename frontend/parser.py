"""Tokenizer and recursive-descent parser for the surface language.

Produces a small surface AST (S_* classes) plus declaration records.
The parser knows nothing about scoping or types -- it is deliberately dumb,
which keeps it OUT of the trusted computing base (a parser bug can at worst
reject a good program or mis-parse into something the kernel rejects; it can
never make the kernel accept an invalid proof).
"""

from kernel.syntax import (Sort, Var, Pi, Lam, App, Sigma, Pair, Fst, Snd,
                           Const)


class ParseError(Exception):
    pass


# ---------------------------------------------------------------------------
# Tokens
# ---------------------------------------------------------------------------

KEYWORDS = {"def", "data", "axiom", "theorem", "where", "fun", "forall",
            "by", "qed", "with", "generalizing", "Type", "fst", "snd"}

# Tactics are parsed contextually inside `by { ... }` blocks (so that e.g. a
# constructor named `refl` does not collide with the `refl` tactic).
TAC_OPS = {"intro", "intros", "exact", "refl", "reflexivity", "symmetry",
           "rewrite", "induction", "cases", "split", "trivial"}

SYMBOLS = ["=>", "->", ":=", "(", ")", "{", "}", ":", "|", ",", ";",
           "*", "@"]


class Tok:
    __slots__ = ("kind", "val", "line", "col")

    def __init__(self, kind, val, line, col):
        self.kind = kind      # 'kw' | 'ident' | 'num' | 'sym' | 'eof'
        self.val = val
        self.line = line
        self.col = col

    def __repr__(self):
        return f"{self.kind}:{self.val}@{self.line}"


def tokenize(src):
    toks = []
    i, line, col = 0, 1, 1
    n = len(src)
    while i < n:
        c = src[i]
        if c == "\n":
            i += 1
            line += 1
            col = 1
            continue
        if c in " \t\r":
            i += 1
            col += 1
            continue
        if src.startswith("--", i):
            while i < n and src[i] != "\n":
                i += 1
            continue
        if src.startswith("{-", i):
            j = src.find("-}", i)
            if j < 0:
                raise ParseError(f"line {line}: unterminated block comment")
            line += src.count("\n", i, j)
            i = j + 2
            continue
        if c.isdigit():
            j = i
            while j < n and src[j].isdigit():
                j += 1
            toks.append(Tok("num", int(src[i:j]), line, col))
            col += j - i
            i = j
            continue
        if c.isalpha() or c == "_":
            j = i
            while j < n and (src[j].isalnum() or src[j] in "_'."):
                j += 1
            word = src[i:j]
            base = word.split(".")[0]
            if word in KEYWORDS or base in KEYWORDS:
                toks.append(Tok("kw", word, line, col))
            else:
                toks.append(Tok("ident", word, line, col))
            col += j - i
            i = j
            continue
        matched = False
        for sym in SYMBOLS:
            if src.startswith(sym, i):
                # ':' followed by '=' is ':=' (already in SYMBOLS order)
                toks.append(Tok("sym", sym, line, col))
                i += len(sym)
                col += len(sym)
                matched = True
                break
        if not matched:
            raise ParseError(f"line {line}: unexpected character {c!r}")
    toks.append(Tok("eof", "", line, col))
    return toks


# ---------------------------------------------------------------------------
# Surface AST
# ---------------------------------------------------------------------------

class SNode:
    __slots__ = ()


class SVar(SNode):
    __slots__ = ("name",)

    def __init__(self, name):
        self.name = name


class SSort(SNode):
    __slots__ = ("level",)

    def __init__(self, level):
        self.level = level


class SNum(SNode):
    __slots__ = ("value",)

    def __init__(self, value):
        self.value = value


class SApp(SNode):
    """head applied to args; bang=True means '@'.

    `args` are ordinary (explicit-slot) arguments; `braced` are
    `{...}`-marked arguments consumed by implicit slots, both in order."""
    __slots__ = ("head", "args", "braced", "bang")

    def __init__(self, head, args, braced=(), bang=False):
        self.head = head
        self.args = args
        self.braced = tuple(braced)
        self.bang = bang


class SLam(SNode):
    __slots__ = ("binders", "body")     # binders: [(name, ty|None, implicit)]

    def __init__(self, binders, body):
        self.binders = binders
        self.body = body


class SPi(SNode):
    __slots__ = ("telescope", "body")   # telescope: [(name, ty, implicit)]

    def __init__(self, telescope, body):
        self.telescope = telescope
        self.body = body


class SSigma(SNode):
    __slots__ = ("first", "second", "dep")

    def __init__(self, first, second, dep):
        self.first = first
        self.second = second
        self.dep = dep                  # second binds the first component


class SPair(SNode):
    __slots__ = ("a", "b")

    def __init__(self, a, b):
        self.a = a
        self.b = b


class SFst(SNode):
    __slots__ = ("p",)

    def __init__(self, p):
        self.p = p


class SSnd(SNode):
    __slots__ = ("p",)

    def __init__(self, p):
        self.p = p


# Declarations ---------------------------------------------------------------

class DData:
    __slots__ = ("name", "params", "indices", "sort_level", "ctors", "line")

    def __init__(self, name, params, indices, sort_level, ctors, line):
        self.name = name
        self.params = params          # [(name, tyAST, implicit)]
        self.indices = indices        # [(name, tyAST)]
        self.sort_level = sort_level
        self.ctors = ctors            # [(name, tyAST)]
        self.line = line


class DDef:
    __slots__ = ("name", "binders", "ty", "value", "line")

    def __init__(self, name, binders, ty, value, line):
        self.name = name
        self.binders = binders        # [(name, tyAST, implicit)]
        self.ty = ty                  # AST | None
        self.value = value
        self.line = line


class DAxiom:
    __slots__ = ("name", "binders", "ty", "line")

    def __init__(self, name, binders, ty, line):
        self.name = name
        self.binders = binders
        self.ty = ty
        self.line = line


class DTheorem:
    __slots__ = ("name", "ty", "by_block", "term", "line")

    def __init__(self, name, ty, by_block, term, line):
        self.name = name
        self.ty = ty
        self.by_block = by_block      # list of tactic ASTs | None
        self.term = term              # direct term AST | None
        self.line = line


# Tactic ASTs ------------------------------------------------------------------

class TTac:
    __slots__ = ("op", "args", "clauses", "gen")

    def __init__(self, op, args=(), clauses=(), gen=()):
        self.op = op
        self.args = args              # tuple of ASTs / names
        self.clauses = clauses        # [(ctor_name, [binder names], block)]
        self.gen = gen                # generalizing names


# ---------------------------------------------------------------------------
# Parser
# ---------------------------------------------------------------------------

class Parser:
    def __init__(self, src):
        self.toks = tokenize(src)
        self.pos = 0

    def peek(self, k=0):
        return self.toks[min(self.pos + k, len(self.toks) - 1)]

    def next(self):
        t = self.toks[self.pos]
        self.pos += 1
        return t

    def expect(self, kind, val=None):
        t = self.next()
        if t.kind != kind or (val is not None and t.val != val):
            raise ParseError(
                f"line {t.line}: expected {val or kind}, got {t.val!r}")
        return t

    def accept(self, kind, val=None):
        t = self.peek()
        if t.kind == kind and (val is None or t.val == val):
            return self.next()
        return None

    def at_kw(self, *vals):
        t = self.peek()
        return t.kind == "kw" and t.val in vals

    # ---------------- terms ----------------

    def parse_term(self):
        return self.parse_arrow()

    def parse_arrow(self):
        # fun binders => body
        if self.at_kw("fun"):
            self.next()
            binders = self.parse_binders()
            self.expect("sym", "=>")
            body = self.parse_arrow()
            return SLam(binders, body)
        # (x : A) -> B   |   {x : A} -> B   |  forall binders , B
        t = self.peek()
        if t.kind == "sym" and t.val == "(":
            save = self.pos
            self.next()
            if self._peek_binder_colon():
                tele = self.parse_paren_binders_after_lparen()
                self.expect("sym", "->")
                body = self.parse_arrow()
                return SPi(tele, body)
            self.pos = save
        if t.kind == "sym" and t.val == "{":
            save = self.pos
            self.next()
            if self._peek_binder_colon():
                tele = self.parse_brace_binders_after_lbrace()
                self.expect("sym", "->")
                body = self.parse_arrow()
                return SPi(tele, body)
            self.pos = save
        if self.at_kw("forall"):
            self.next()
            tele = self.parse_binders()
            self.expect("sym", ",")
            body = self.parse_arrow()
            return SPi(tele, body)
        lhs = self.parse_sigma()
        if self.accept("sym", "->"):
            rhs = self.parse_arrow()
            return SPi([("", lhs, False)], rhs)
        return lhs

    def parse_sigma(self):
        lhs = self.parse_app()
        if self.accept("sym", "*"):
            rhs = self.parse_sigma()
            dep = "?"   # dependency decided during elaboration by occurrence
            return SSigma(lhs, rhs, dep)
        return lhs

    def parse_app(self):
        t = self.peek()
        bang = False
        if t.kind == "sym" and t.val == "@":
            self.next()
            bang = True
        head = self.parse_atom()
        args = []
        braced = []
        while True:
            t = self.peek()
            if t.kind == "sym" and t.val == "{":
                # braced implicit argument: {term}
                save = self.pos
                self.next()
                inner = self.parse_term()
                if self.accept("sym", "}"):
                    braced.append(inner)
                    continue
                self.pos = save
                break
            if t.kind in ("ident", "num") or \
               (t.kind == "kw" and t.val == "Type") or \
               (t.kind == "kw" and t.val in ("fst", "snd")):
                args.append(self.parse_atom())
            elif t.kind == "sym" and t.val == "(" and \
                    not self._looks_like_binder_group():
                args.append(self.parse_atom())
            else:
                break

        if not args and not braced and not bang:
            return head
        return SApp(head, args, braced, bang)

    def parse_atom(self):
        t = self.peek()
        if t.kind == "num":
            self.next()
            return SNum(t.val)
        import re as _re
        if (t.kind == "kw" and t.val == "Type") or \
           (t.kind == "ident" and _re.fullmatch(r"Type\d*", t.val)):
            if t.kind == "ident":
                self.next()
                return SSort(int(t.val[4:] or 0))
            self.next()
            lvl = 0
            t2 = self.peek()
            if t2.kind == "num":
                self.next()
                lvl = t2.val
            return SSort(lvl)
        if t.kind == "ident":
            self.next()
            return SVar(t.val)
        if t.kind == "kw" and t.val in ("fst", "snd"):
            self.next()
            arg = self.parse_atom()
            return SFst(arg) if t.val == "fst" else SSnd(arg)
        if t.kind == "sym" and t.val == "(":
            self.next()
            inner = self.parse_term()
            if self.accept("sym", ","):
                second = self.parse_term()
                self.expect("sym", ")")
                return SPair(inner, second)
            self.expect("sym", ")")
            return inner
        if t.kind == "sym" and t.val == "{":
            # grouped term in braces (rare) -- treat as parens
            self.next()
            inner = self.parse_term()
            self.expect("sym", "}")
            return inner
        raise ParseError(f"line {t.line}: unexpected token {t.val!r}")

    # ---------------- binders ----------------

    def _looks_like_binder_group(self):
        """Current token is '('; does it start `(ids : ...)`?"""
        k = 1
        t = self.peek(k)
        seen = False
        while t.kind == "ident":
            seen = True
            k += 1
            t = self.peek(k)
        return seen and t.kind == "sym" and t.val == ":"

    def _peek_binder_colon(self):
        # called AFTER consuming the opening '(' or '{': ident(s) then ':'
        k = 0
        t = self.peek(k)
        seen_ident = False
        while t.kind == "ident":
            seen_ident = True
            k += 1
            t = self.peek(k)
        return seen_ident and t.kind == "sym" and t.val == ":"

    def parse_paren_binders_after_lparen(self, ty_parser=None):
        ty_parser = ty_parser or self.parse_term
        tele = []
        while True:
            names = []
            while self.peek().kind == "ident":
                names.append(self.next().val)
            self.expect("sym", ":")
            ty = ty_parser()
            for nm in names:
                tele.append((nm, ty, False))
            if self.accept("sym", ")"):
                break
            # another binder group inside the same parens? unsupported
            raise ParseError(f"line {self.peek().line}: expected ')'")
        return tele

    def parse_brace_binders_after_lbrace(self):
        tele = []
        while True:
            names = []
            while self.peek().kind == "ident":
                names.append(self.next().val)
            self.expect("sym", ":")
            ty = self.parse_term()
            for nm in names:
                tele.append((nm, ty, True))
            if self.accept("sym", "}"):
                break
            raise ParseError(f"line {self.peek().line}: expected '}}'")
        return tele

    def parse_binders(self):
        """Sequence of (x) / (x : T) / {x : T} binders."""
        tele = []
        while True:
            t = self.peek()
            if t.kind == "ident":
                self.next()
                tele.append((t.val, None, False))
            elif t.kind == "sym" and t.val == "(":
                self.next()
                tele.extend(self.parse_paren_binders_after_lparen())
            elif t.kind == "sym" and t.val == "{":
                self.next()
                tele.extend(self.parse_brace_binders_after_lbrace())
            else:
                break
        return tele

    def parse_params(self):
        return self.parse_binders()

    # ---------------- declarations ----------------

    def parse_file(self):
        decls = []
        while self.peek().kind != "eof":
            decls.append(self.parse_decl())
        return decls

    def parse_decl(self):
        t = self.peek()
        if self.at_kw("data"):
            return self.parse_data()
        if self.at_kw("def"):
            return self.parse_def()
        if self.at_kw("axiom"):
            return self.parse_axiom()
        if self.at_kw("theorem"):
            return self.parse_theorem()
        raise ParseError(f"line {t.line}: expected declaration, got {t.val!r}")

    def parse_data(self):
        start = self.expect("kw", "data")
        name = self.expect("ident").val
        params = self.parse_params()
        self.expect("sym", ":")
        indices = []
        while True:
            if self.peek().kind == "sym" and self.peek().val == "(":
                self.next()
                # header binder types are parsed without top-level arrows so
                # that the final `-> Sort` cannot be swallowed; wrap complex
                # types in extra parens.
                indices.extend(
                    self.parse_paren_binders_after_lparen(self.parse_sigma))
                if self.accept("sym", "->"):
                    continue
                raise ParseError(
                    f"line {self.peek().line}: expected '->' after index "
                    f"binders")
            break
        sort_ast = self.parse_sigma()
        if not isinstance(sort_ast, SSort):
            raise ParseError(
                f"line {start.line}: data {name}: final component after "
                f"':' must be a universe (TypeN)")
        self.expect("kw", "where")
        ctors = []
        while self.accept("sym", "|"):
            cname = self.expect("ident").val
            self.expect("sym", ":")
            cty = self.parse_term()
            ctors.append((cname, cty))
        return DData(name, params, indices, sort_ast.level, ctors, start.line)

    def parse_def(self):
        start = self.expect("kw", "def")
        name = self.expect("ident").val
        binders = self.parse_params()
        ty = None
        if self.accept("sym", ":"):
            ty = self.parse_term()
        self.expect("sym", ":=")
        if self.at_kw("by"):
            raise ParseError(f"line {start.line}: 'def' does not take tactic "
                             f"proofs; use 'theorem'")
        value = self.parse_term()
        return DDef(name, binders, ty, value, start.line)

    def parse_axiom(self):
        start = self.expect("kw", "axiom")
        name = self.expect("ident").val
        binders = self.parse_params()
        self.expect("sym", ":")
        ty = self.parse_term()
        return DAxiom(name, binders, ty, start.line)

    def parse_theorem(self):
        start = self.expect("kw", "theorem")
        name = self.expect("ident").val
        binders = self.parse_params()
        if binders:
            raise ParseError(
                f"line {start.line}: theorem binders go in the statement "
                f"(use forall/->)")
        self.expect("sym", ":")
        ty = self.parse_term()
        self.expect("sym", ":=")
        if self.accept("kw", "by"):
            block = self.parse_tacblock()
            self.accept("kw", "qed")
            return DTheorem(name, ty, block, None, start.line)
        term = self.parse_term()
        return DTheorem(name, ty, None, term, start.line)

    # ---------------- tactics ----------------

    def parse_tacblock(self):
        tacs = []
        while True:
            tacs.append(self.parse_tac())
            if self.accept("sym", ";"):
                if self.peek().kind == "kw" and self.peek().val == "qed":
                    break
                continue
            break
        return tacs

    def parse_tac(self):
        t = self.next()
        if t.kind not in ("kw", "ident") or t.val not in TAC_OPS:
            raise ParseError(f"line {t.line}: expected tactic, got {t.val!r}")
        op = t.val
        if op in ("intro", "intros"):
            names = []
            while self.peek().kind == "ident":
                names.append(self.next().val)
            if not names:
                raise ParseError(f"line {t.line}: {op} needs a name")
            return TTac(op, args=tuple(names))
        if op == "exact":
            return TTac(op, args=(self.parse_term(),))
        if op in ("refl", "reflexivity"):
            return TTac("refl")
        if op == "symmetry":
            return TTac(op)
        if op == "rewrite":
            return TTac(op, args=(self.parse_term(),))
        if op == "induction":
            target = self.expect("ident").val
            gen = ()
            if self.accept("kw", "generalizing"):
                gens = []
                while self.peek().kind == "ident":
                    gens.append(self.next().val)
                gen = tuple(gens)
            clauses = self.parse_with_clauses()
            return TTac(op, args=(target,), clauses=clauses, gen=gen)
        if op == "cases":
            tgt = self.parse_term()
            clauses = self.parse_with_clauses(optional_empty_ok=True)
            return TTac(op, args=(tgt,), clauses=clauses)
        if op == "split":
            return TTac(op)
        if op == "trivial":
            return TTac(op)
        raise ParseError(f"line {t.line}: unknown tactic {op}")

    def parse_with_clauses(self, optional_empty_ok=False):
        clauses = []
        if self.accept("kw", "with"):
            while True:
                self.accept("sym", "|")
                cname = self.expect("ident").val
                binders = []
                while self.peek().kind == "ident":
                    binders.append(self.next().val)
                self.expect("sym", "=>")
                block = self.parse_tacblock()
                clauses.append((cname, binders, block))
                if not self.accept("sym", "|"):
                    break
            return clauses
        if optional_empty_ok:
            return []
        raise ParseError(f"line {self.peek().line}: expected 'with'")


def parse_file(src):
    return Parser(src).parse_file()


def parse_term(src):
    p = Parser(src)
    t = p.parse_term()
    p.expect("eof")
    return t


# ---------------------------------------------------------------------------
# Pretty-printing kernel terms (for error messages and exports)
# ---------------------------------------------------------------------------

def show_term(t, names=None):
    """Render a kernel term. `names` optionally provides context names
    (innermost last) for de Bruijn indices."""
    k = t.__class__
    if k is Var:
        if names and t.idx < len(names):
            return names[-1 - t.idx]
        return f"#{t.idx}"
    if k is Sort:
        return f"Type{t.level}" if t.level > 0 else "Type"
    if k is Const:
        return t.name
    if k is App:
        return f"({show_term(t.f, names)} {show_term(t.a, names)})"
    if k is Pi:
        b = names + ["x"] if names is not None else None
        return f"({show_term(t.a, names)} -> {show_term(t.b, b)})"
    if k is Lam:
        b = names + ["x"] if names is not None else None
        return f"(fun {show_term(t.a, names)} => {show_term(t.b, b)})"
    if k is Sigma:
        b = names + ["x"] if names is not None else None
        return f"({show_term(t.a, names)} * {show_term(t.b, b)})"
    if k is Pair:
        return f"({show_term(t.a, names)}, {show_term(t.b, names)})"
    if k is Fst:
        return f"fst({show_term(t.p, names)})"
    if k is Snd:
        return f"snd({show_term(t.p, names)})"
    return repr(t)
