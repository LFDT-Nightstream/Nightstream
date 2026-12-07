# `PGLToMathlib/`: lemmas staged for Mathlib

Generic facts the formalization needs and Mathlib does not have, written to be upstreamed. Once a
file is in Mathlib, it is deleted here and its users import Mathlib's. The layout follows
Plonky3-lean's `ToCompPoly/`.

## Rules

- **Written as Mathlib code.** Mathlib's namespaces (`Polynomial`, `MvPolynomial`, `Nat`, `Int`)
  and style, at the path the file would have upstream. Docstrings state the mathematics; they do
  not refer to the paper or the protocols.
- **Modules**, as Mathlib's files are: `module`, `public import`, and an `@[expose] public section`.
- **Imports Mathlib and `PGLToMathlib` only**, never `ProtogaLattice` (`scripts/check.sh` enforces
  this). `ProtogaLattice` may import it, as its lowest layer.
- **The project's rules apply:** no `sorry`, no `native_decide`, no axioms, warnings as errors,
  and an `#audit_axioms` line in `tests/` for every theorem.

## Contents

| File | Upstream destination | What |
|---|---|---|
| `Algebra/MvPolynomial/Grid.lean` | `Mathlib/Algebra/Polynomial/Roots.lean` and `Mathlib/Combinatorics/Nullstellensatz.lean` | A polynomial of low degree vanishing on a grid of a sampling set is zero, over any commutative ring; the total degree of a substitution |
| `Algebra/MvPolynomial/SchwartzZippel.lean` | `Mathlib/Algebra/MvPolynomial/SchwartzZippel.lean` | Schwartz–Zippel over sampling sets of a commutative ring, generalizing Mathlib's integral-domain version |
| `Data/Fintype/Perm.lean` | `Mathlib/Data/Fintype/Perm.lean` | Permutations that extend a partial injection: their number, and a new point's value uniform over the unused values (lazy sampling) |
| `Data/Int/Digits.lean` | `Mathlib/Data/Int/` (new file) | Signed and balanced digits of integers and the ranges they represent |
