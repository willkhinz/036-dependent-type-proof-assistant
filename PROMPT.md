# SCALE & MEMORY CONSTRAINT — read this before writing any test

This whole project — building it AND verifying it — must run comfortably on a single
laptop with well under 1GB of RAM and well under a few minutes of wall-clock time for
the full test suite, even at maximum verification thoroughness. This is a hard
constraint, not a suggestion: a previous run of this exact harness crashed the host
machine (kernel panic from memory exhaustion) because verification harnesses were
generating and holding huge numbers of test cases, huge synthetic datasets, or huge
in-memory corpora simultaneously.

Wherever the brief below names a large scale — hundreds of thousands of fuzz cases,
millions of rows, billion-scale data, tens of thousands of benchmark instances — treat
that number as illustrative of the KIND of adversarial/thorough testing intended, not
a literal target. Replace it with a small, sharply chosen set: tens to a few hundred
cases is almost always enough if they're the right cases. Rigor comes from how well
you've targeted real edge cases and failure modes, not from statistical volume.

Concretely:
- Any generated test corpus must be small (KBs, not GBs) and should stream or be
  discarded rather than held entirely in memory when there's any chance it's large.
- Prefer a fixed, small, seeded set of adversarial/boundary cases over large random
  sampling. If you do randomized/property-based testing, cap it at a few hundred
  trials, not thousands or more.
- Never spawn more than a couple of heavy child processes (compilers, solvers,
  simulators) concurrently from within your own test harness.
- If a requirement below is only meaningful at large scale (e.g. "billion-scale
  storage", "10 million rows"), explicitly downscale it in your README (state the
  scale you actually tested at, e.g. "10,000 rows" or "50MB dataset") and explain why
  that's sufficient to validate the same algorithmic properties — the point is
  proving the mechanism is correct, not literally reproducing production scale.
- Your test suite's peak memory usage and wall-clock time are themselves things to
  measure and report in the README, the same way you report other metrics.

Everything else in this brief still applies at full rigor — this constraint governs
*scale*, not *correctness standards*.

---

# Build: a dependently-typed proof assistant kernel that proves real theorems, with an independently-checkable proof term output

Implement a small dependently-typed proof assistant: a core type theory (a Calculus of Constructions or Martin-Löf style, your choice, defended) with a trusted kernel type-checker, a surface tactic language for interactive proof construction, and enough of a standard library to state and prove genuinely nontrivial theorems — with proof terms that an independently-implemented, minimal checker (not sharing code with your kernel) can verify from scratch.

## Why brutal
- The entire soundness of a proof assistant rests on the kernel type-checker being correct; a bug there means the system can "prove" false statements, which is not a performance bug or a UX bug, it's total failure of the system's actual purpose. This means the kernel must be small, carefully reasoned about, and independently re-verified, not just tested.
- Dependent types require correct handling of definitional equality (including reduction under binders, universe levels if you have them, and — the classically hard part — correctly and efficiently deciding when two types are equal up to computation) — getting conversion checking wrong either rejects valid proofs or, worse, accepts invalid ones.
- A usable tactic language needs to produce actual proof terms the kernel can check (not just "trust the tactic ran successfully") — this separation between an untrusted elaborator/tactic engine and a trusted, independently-checkable kernel is the actual architecture that makes proof assistants trustworthy, and skipping it defeats the point.
- Proving something genuinely nontrivial (not `P -> P`) — e.g., a real property of a real data structure (list reversal is an involution, a sorting function is correct, or similar) — requires the library and tactic support to actually be usable, not a toy that only proves the examples you hand-picked.

## Requirements
1. A core dependent type theory with a small, carefully specified trusted kernel: type-checking, definitional equality via reduction (beta at minimum), and dependent function/pair types.
2. Inductive types (at minimum: naturals, lists, and one non-trivial user-defined inductive with dependent motive, i.e., real dependent pattern matching / eliminators).
3. A tactic language for interactive proof construction, elaborating to explicit proof terms — the kernel must never trust a tactic, only the term it produces.
4. An independently-implemented (separate codebase, not sharing your kernel's code) minimal proof-term checker, used to verify every proof your system claims to have proven.
5. A standard library sufficient to state and prove at least 3 genuinely nontrivial theorems (not trivial reflexivity proofs) — e.g., properties of sorting, list operations, or basic arithmetic identities requiring induction.
6. Universe handling (even a simple stratified/no-universe-polymorphism version) with a documented and tested consistency argument for why it doesn't allow Girard's-paradox-style inconsistency.
7. Clear separation and documentation of the trusted computing base — exactly what has to be correct for the system's proofs to be trustworthy, and what doesn't.

## Harness and tests
- **Independent re-verification, the centerpiece:** for every theorem your system proves, export the proof term and verify it with the separately-implemented, minimal independent checker (different codebase from your kernel). Every claimed theorem must pass independent verification — this is the actual soundness evidence for the whole project, not a nice-to-have.
- **Soundness stress test:** attempt to construct proofs of false statements (e.g., a proof of `False`, or of `0 = 1`) via various known type-theory pitfalls (non-terminating reduction masquerading as a proof, incorrect universe handling, malformed inductive elimination) and verify the kernel rejects every attempt.
- **Definitional equality correctness:** a battery of type-checking tests where two types are equal only after nontrivial reduction (including under binders), verifying the kernel correctly accepts these and correctly rejects genuinely unequal types, including tricky near-miss cases.
- **Real theorem proofs:** the 3+ nontrivial theorems proven, each with the actual proof term inspectable and independently checked, plus a description of why each is nontrivial (what would go wrong with a naive/incorrect implementation).
- **Tactic-to-kernel separation test:** deliberately introduce a bug into the tactic engine (in a test branch) that would produce an invalid proof term, and verify the kernel correctly rejects the resulting term rather than trusting the tactic's claimed success — proving the separation is real, not just architecturally intended.
- **Performance on realistic proofs:** report type-checking and elaboration time for your nontrivial theorem proofs, and identify (even if you don't fully solve) where performance would become a problem for larger developments.

## Deliverable
A complete, buildable implementation plus the verification harness as a runnable CLI. Use git and commit incrementally so progress is inspectable. Write a README stating: the architecture and why you chose it, the invariants you rely on, your measured results against ground truth or the reference implementation, and an explicit limits section — what this cannot do, and why. Any number in the README you did not actually measure must be labeled unmeasured. Never report a metric you did not compute.

Scope note: this is a multi-day-sized problem for a human team. Do not deliver a sketch, a skeleton, a subset, or a "production-ready foundation". Build the real thing, run the harness, fix what it finds, and iterate until the numbers are genuinely good.

DO NOT ASK ME ANY QUESTIONS. MAKE ASSUMPTIONS. DO NOT STOP UNTIL YOU ARE CONVICTED OF THE PERFECTION OF YOUR WORK
