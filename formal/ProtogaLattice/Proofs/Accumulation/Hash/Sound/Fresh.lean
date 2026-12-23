import ProtogaLattice.Proofs.Accumulation.Hash.BaseWord
import ProtogaLattice.Proofs.Accumulation.Hash.Sound.ZeroCheck

/-!
# The fresh instances' zero-check

Paper: ePrint 2025/753, Lemma 5.11 with Appendix D.2's two fields, for one candidate codeword. A
fresh word is over the base field `F` and enters the relation lifted to `K`. A codeword `u` of the
extension code within `e < d` positions of the lift is the fresh word of a witness `w` over `F`
(`exists_freshWord_of_hammingDist_lt`), and if `(x, w)` does not satisfy the system then
`P̂(τ, x, w) = 0` on a share at most `m / |K|` of the `τ`, with `m = log M`.

* `bundle_eq_mlFold`: `P̂(τ, z)` is the fold by `τ` of the equations' values, so the zero-check is
  `Sound.ZeroCheck`'s at the family `S.rowVal x w`.
* `rowVal_ne_zero_of_not_sat`: a pair over `F` that does not satisfy the system has a non-zero
  family of values over `K`.
* One coordinate of `τ` at a time: `card_foldHead_eq_zero_le` or `card_prefixFold_eq_zero_le` at
  that family.
* `fresh_zerocheck_density`: all `m` coordinates at once. `fresh_step`: the lemma.

The paper's proof draws `τ` from `F^{log ℓ}`. It is `F^{log M}`, as Construction 5.10 has it.
-/

namespace ProtogaLattice.Protocols.HashAccumulation

open Finset ProtogaLattice.RoK ProtogaLattice.RoK.Code ProtogaLattice.Compression.Lib

section Algebra

variable {F K : Type*} [Field F] [Field K] [Algebra F K] {m κ k : ℕ}

theorem bundle_eq_mlFold (S : EquationSystem F m κ k) (τ : Fin m → K) (x : Fin κ → K)
    (w : Fin k → K) : S.bundle τ x w = mlFold τ (S.rowVal x w) :=
  rfl

/-- A pair over `F` that does not satisfy the system has an equation with a non-zero value over
`K`. -/
theorem rowVal_ne_zero_of_not_sat (S : EquationSystem F m κ k) {x : Fin κ → F} {w : Fin k → F}
    (h : ¬ S.Sat x w) :
    S.rowVal (K := K) (fun j => algebraMap F K (x j)) (liftMsg w) ≠ 0 := fun hz =>
  h ((S.sat_algebraMap_iff (K := K) x w).mp fun i => congrFun hz i)

end Algebra

variable {F : Type*} {K : Type} [Field F] [Field K] [Algebra F K] [Fintype K] [DecidableEq F]
  [DecidableEq K] {m κ k ν : ℕ}

omit [DecidableEq F] in
/-- The zero-check of a fresh instance: a pair over `F` that does not satisfy the system has
`P̂(τ, x, w) = 0` on a share at most `m / |K|` of the `τ ∈ K^m`. -/
theorem fresh_zerocheck_density (S : EquationSystem F m κ k) {x : Fin κ → F} {w : Fin k → F}
    (h : ¬ S.Sat x w) :
    density (univ.filter fun τ : Fin m → K =>
      S.bundle τ (fun j => algebraMap F K (x j)) (liftMsg w) = 0) ≤ (m : ℝ) / Fintype.card K :=
  density_mlFold_eq_zero_le (K := K) m (rowVal_ne_zero_of_not_sat S h)

/-- **The fresh instances' step** (ePrint 2025/753, Lemma 5.11 with a base field, for one
candidate). For a base code `C` of distance `d` and `e < d`, a codeword `u` of the extension code
within `e` positions of the lift of a word `f` over `F` is the fresh word of a witness `w` over
`F` whose base codeword is within `e` of `f`, and if `(x, w)` does not satisfy the system, the
bundled zero-check target vanishes on a share at most `m / |K|` of the `τ`. -/
theorem fresh_step (C : Code.LinearCode F k (2 ^ ν)) (S : EquationSystem F m κ k) {d e : ℕ}
    (hC : HasDist (C.words : Set (Fin (2 ^ ν) → F)) d) (he : e < d) {u : (Fin ν → Bool) → K}
    (hu : u ∈ Set.range (C.extend K).onCube.encode) {f : (Fin ν → Bool) → F}
    (hclose : hammingDist u (liftWord K f) ≤ e) (x : Fin κ → F) :
    ∃ w : Fin k → F, u = freshWord (C.extend K).onCube w ∧
      hammingDist (cubeWord ν (C.enc w)) f ≤ e ∧
      (¬ S.Sat x w →
        density (univ.filter fun τ : Fin m → K =>
          S.bundle τ (fun j => algebraMap F K (x j)) (liftMsg w) = 0) ≤
            (m : ℝ) / Fintype.card K) := by
  obtain ⟨w, hw, hdist⟩ := exists_freshWord_of_hammingDist_lt C hC hu (hclose.trans_lt he)
  exact ⟨w, hw, hdist ▸ hclose, fresh_zerocheck_density S⟩

end ProtogaLattice.Protocols.HashAccumulation
