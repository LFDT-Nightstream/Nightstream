import ProtogaLattice.Proofs.Compression.Fresh.Direct.CubeRows

/-!
# The bundled sum of a CCS with a table of cubes

Decision record: `paper/decisions/DR-051-final-proof-size-reduction.md`, section 8. The bundled
sum `∑_i eq(τ, i) P(M z)_i` of a CCS has rounds of degree one more than the CCS's longest term
(`FqCCS.bundle_roundTruth`), 8 at v1. Here the sum reads one more table `Y` in place of every
three copies of matrix `d`, and its rounds have degree one more than the longest term with
cubes, 4 at v1. Where `Y` is the cube of matrix `d`'s table it is the bundled sum.

* `FqCCS.cubedTables`: the matrices' tables and the table of cubes.
* `FqCCS.cubedTruth`, `FqCCS.cubedRound`, `FqCCS.cubedBundle_rounds`: **the sum and its true
  rounds.**
* `FqCCS.cubedBundle_start`: **for a table that holds the cubes, the sum starts at the bundled
  sum.**
* `FqCCS.cubedBundle_final`: after the last challenge it is the extension of `eq(τ, ·)` times
  the combination with cubes of the tables' extensions.
-/

namespace ProtogaLattice.Exec.FqCCS

open MvPolynomial ProtogaLattice.Protocols.HashAccumulation ProtogaLattice.RoK ProtogaLattice.Exec
  ProtogaLattice.Protocols ProtogaLattice.Compression.Lib

variable {q : ℕ} [NeZero q] [Fact q.Prime] {M s m : ℕ} {K : Type} [Field K] [Algebra (ZMod q) K]

/-- **The tables of the sum with cubes** on `(1, x, w)`: `none` is the table `Y` and `some l`
is matrix `l`. -/
noncomputable def cubedTables (C : FqCCS q (2 ^ m) M s) (x : Fin (C.w + C.w) → K)
    (w : Fin M → K) (Y : (Fin m → Bool) → K) : Option (Fin s) → (Fin m → Bool) → K
  | none => Y
  | some l => fun i => aeval (Sum.elim x w) (C.linPoly l (binEquiv m i))

/-- **The sum with cubes** after the challenges `point`. -/
noncomputable def cubedTruth (C : FqCCS q (2 ^ m) M s) (d : Fin s) (τ : Fin m → K)
    (x : Fin (C.w + C.w) → K) (w : Fin M → K) (Y : (Fin m → Bool) → K) : List K → K :=
  combTruth m (bundleTables τ (C.cubedTables x w Y)) (bundleComb (C.cubedComb (K := K) d))

/-- **The true round polynomials of the sum with cubes.** -/
noncomputable def cubedRound (C : FqCCS q (2 ^ m) M s) (d : Fin s) (τ : Fin m → K)
    (x : Fin (C.w + C.w) → K) (w : Fin M → K) (Y : (Fin m → Bool) → K) :
    List K → Polynomial K :=
  combRound m (bundleTables τ (C.cubedTables x w Y)) (bundleComb (C.cubedComb (K := K) d))

omit [NeZero q] in
/-- **The sum with cubes has true rounds** of degree at most one more than the longest term
with cubes, for every table `Y`. -/
theorem cubedBundle_rounds (C : FqCCS q (2 ^ m) M s) (d : Fin s) (τ : Fin m → K)
    (x : Fin (C.w + C.w) → K) (w : Fin M → K) (Y : (Fin m → Bool) → K) :
    RoundTruth (C.cubedLongest d + 1) m (C.cubedTruth d τ x w Y) (C.cubedRound d τ x w Y) :=
  bundle_rounds τ _ (C.cubedComb_degree d)

omit [NeZero q] in
/-- **For a table that holds the cubes of matrix `d`'s table, the sum starts at the bundled
sum.** -/
theorem cubedBundle_start (C : FqCCS q (2 ^ m) M s) (d : Fin s) (τ : Fin m → K)
    (x : Fin (C.w + C.w) → K) (w : Fin M → K) (Y : (Fin m → Bool) → K)
    (cube : ∀ i, Y i = aeval (Sum.elim x w) (C.linPoly d (binEquiv m i)) ^ 3) :
    C.cubedTruth d τ x w Y [] = C.toSystem.bundle τ x w :=
  bundle_start C.toSystem τ x w _ _ fun i =>
    (C.rowVal_toSystem x w i).trans
      (C.eval_cubedComb d (fun o => C.cubedTables x w Y o i) (cube i)).symm

omit [NeZero q] in
/-- **After the last challenge** the sum is the extension of `eq(τ, ·)` at the point times the
combination with cubes of the tables' extensions there. -/
theorem cubedBundle_final (C : FqCCS q (2 ^ m) M s) (d : Fin s) (τ : Fin m → K)
    (x : Fin (C.w + C.w) → K) (w : Fin M → K) (Y : (Fin m → Bool) → K) (point : List K)
    (full : point.length = m) :
    C.cubedTruth d τ x w Y point =
      mle point (onIndex fun i => eqVal (cube i) τ) *
        eval (fun o => mle point (onIndex (C.cubedTables x w Y o))) (C.cubedComb (K := K) d) :=
  bundle_final τ _ _ point full

end ProtogaLattice.Exec.FqCCS
