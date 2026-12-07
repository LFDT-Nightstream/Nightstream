import ProtogaLattice.Implementation.Folding.Merged.Computation.Prover

/-!
# DR-015's merged sum-check: the ring tables bound to `E` through the matrices

Decision record: `paper/decisions/DR-029-starstream-prover.md`, "What a fold costs, and why". The
coefficient rounds bind the `ℓ₀` coefficient bits at `ρ`. After the last one each whole-cube table
of the merged sum-check is one element of `E` a position: its ring element's entry
`∑_k ofBase(c_k) · ℓ_k`, with `ℓ_k = eq(ρ, k)` over the slots (`entryC`, Rust's `entry`). The entry
is linear in the ring element, so the table of `L_{l+1}(u, w) = M^priv_l w′`, with `w′_0 = u` and
`w′_b = w_b`, is `M^priv_l` applied in `E` to the entries of `w′`, which are those of `L_0 = w` but
at column `0`. Rust reads it from `L_0`'s table, a product in `E` a cell, where the sum in the ring
took a ring product a cell and the entry 64 products a position.

* `entryC_zero`, `entryC_add`, `entryC_scale`: the entry is linear over `ℤ_q`.
* `entryC_mulVecRing`: the entry of `(M_l w′)_j` is `M_l` applied to the entries of `w′` at row
  `j` (`mulVecE`), over the same cells in the same order.
* `entryC_claimLC_succ`: the entry of `L_{l+1}(u, w)_j` reads column `0` as the entry of `u` and
  column `b ≥ 1` as the entry of `w_b`.
* `ofBase_mul`: a product with `ofBase c` is `c` times each coordinate, Rust's `E::scale`.
-/

namespace ProtogaLattice.Exec

open Finset

variable {q r μ : ℕ} [Fact q.Prime]

/-- A ring element once every coefficient bit is bound: `∑_k ofBase(c_k) · ℓ_k`, with
`ℓ_k = eq(ρ, k)` over the slots (Rust's `entry` at slot `0`). -/
def entryC (ℓ : Fin μ → Fq2 q r) (x : RqC q μ) : Fq2 q r :=
  ∑ k, Fq2.ofBase (x.coeff k) * ℓ k

/-- `(M_l v)_j` in `E`, for values `v` in `E` at the columns: `∑ ofBase(v) · v_b` over the cells
`(j, b, v)` of matrix `l` in row `j`, in the list's order. -/
def mulVecE {n M s : ℕ} (C : FqCCS q n M s) (l : Fin s) (v : Fin M → Fq2 q r) (j : Fin n) :
    Fq2 q r :=
  ((C.mats l).filter fun c => c.row = j).foldr (fun c acc => Fq2.ofBase c.val * v c.col + acc) 0

/-- A product with `ofBase c` scales each coordinate by `c`: Rust's `E::scale`. -/
theorem ofBase_mul (c : Fin q) (x : Fq2 q r) : Fq2.ofBase c * x = ⟨c * x.re, c * x.im⟩ := by
  rw [Fq2.mul_def]
  simp [Fq2.ofBase]

theorem entryC_zero (ℓ : Fin μ → Fq2 q r) : entryC ℓ (0 : RqC q μ) = 0 := by
  have h : ∀ k, (0 : RqC q μ).coeff k = 0 := fun k => RqC.coeff_ofFn _ k
  have h0 : (Fq2.ofBase 0 : Fq2 q r) = 0 := rfl
  simp only [entryC, h, h0, zero_mul, sum_const_zero]

theorem entryC_add (ℓ : Fin μ → Fq2 q r) (x y : RqC q μ) :
    entryC ℓ (x + y) = entryC ℓ x + entryC ℓ y := by
  have h : ∀ k, (x + y).coeff k = x.coeff k + y.coeff k := fun k => RqC.coeff_ofFn _ k
  simp only [entryC, h, ofBase_eq_algebraMap, toZ_add, map_add, add_mul, sum_add_distrib]

theorem entryC_scale (ℓ : Fin μ → Fq2 q r) (c : Fin q) (x : RqC q μ) :
    entryC ℓ (RqC.scale c x) = Fq2.ofBase c * entryC ℓ x := by
  have h : ∀ k, (RqC.scale c x).coeff k = c * x.coeff k := fun k => RqC.coeff_ofFn _ k
  simp only [entryC, h, ofBase_eq_algebraMap, toZ_mul, map_mul, mul_sum, mul_assoc]

/-- The entry of `(M_l w′)_j` over `R_q` is `M_l` applied in `E` to the entries of `w′`. -/
theorem entryC_mulVecRing [NeZero μ] {ℓn ℓz s : ℕ} (ℓ : Fin μ → Fq2 q r)
    (C : FqCCS q (2 ^ ℓn) (2 ^ ℓz) s) (l : Fin s) (w' : Fin (2 ^ ℓz) → RqC q μ)
    (j : Fin (2 ^ ℓn)) :
    entryC ℓ (mulVecRing C l w' j) = mulVecE C l (fun b => entryC ℓ (w' b)) j := by
  rw [mulVecRing, mulVecE]
  generalize (C.mats l).filter (fun c => c.row = j) = L
  induction L with
  | nil => exact entryC_zero ℓ
  | cons c L ih => rw [List.foldr_cons, List.foldr_cons, entryC_add, entryC_scale, ih]

/-- The entry of `L_{l+1}(u, w)_j` is `M^priv_l` applied in `E` to the entries of `w′`: `u`'s at
column `0` and `w_b`'s at column `b ≥ 1`. -/
theorem entryC_claimLC_succ [NeZero μ] {ℓ₁ s : ℕ} (ℓ : Fin μ → Fq2 q r)
    (cs : FqCCS q (2 ^ ℓ₁) (2 ^ ℓ₁) s) (u : RqC q μ) (w : Fin (2 ^ ℓ₁) → RqC q μ) (l : Fin s)
    (j : Fin (2 ^ ℓ₁)) :
    entryC ℓ (claimLC cs u w l.succ j) =
      mulVecE (privCCS cs) l (fun b => if b.val = 0 then entryC ℓ u else entryC ℓ (w b)) j := by
  rw [claimLC, Fin.cases_succ, entryC_mulVecRing]
  congr 1
  funext b
  rw [ringValUC]
  split_ifs <;> rfl

end ProtogaLattice.Exec
