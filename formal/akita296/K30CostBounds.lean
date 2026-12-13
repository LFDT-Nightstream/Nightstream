import K30Cost
import NightstreamFPrime.Spec.Compression.Akita.Key20Tower

set_option autoImplicit false
set_option maxRecDepth 4096
set_option maxHeartbeats 1000000

namespace ProtogaLattice.Akita.K30

open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Extract
open scoped BigOperators

theorem combined {front back : ℝ} (prefixBound : front ≤ 922 * (1 / 2 ^ 120))
    (suffixBound : back ≤ 1 / 2 ^ 110) : front + back ≤ 1 / 2 ^ 108 :=
  (add_le_add prefixBound suffixBound).trans (by norm_num)

theorem statistical {q loops : ℕ} {error : ℝ} (queries : q ≤ 2 ^ 21) (retries : loops ≤ 4096)
    (small : error ≤ 1 / 2 ^ 108) :
    (q + 1) * error + (q + 1 : ℝ) * loops / 2 ^ 64 ≤ (1 : ℝ) / 2 ^ 20 := by
  have q' : (q : ℝ) ≤ 2 ^ 21 := by exact_mod_cast queries
  have l' : (loops : ℝ) ≤ 4096 := by exact_mod_cast retries
  calc
    _ ≤ (q + 1 : ℝ) * (1 / 2 ^ 108) + (q + 1 : ℝ) * loops / 2 ^ 64 := by gcongr
    _ ≤ (2 ^ 21 + 1) * (1 / 2 ^ 108 : ℝ) + (2 ^ 21 + 1) * 4096 / 2 ^ 64 := by gcongr
    _ ≤ _ := by norm_num

theorem joint {n : ℕ} {msis : ℝ} (count : n ≤ 17) (hard : msis ≤ 1 / 2 ^ 12) :
    n * (1 / 2 ^ 20) + msis < 1 / 2 ^ 10 := by
  have n' : (n : ℝ) ≤ 17 := by exact_mod_cast count
  calc
    _ ≤ (17 : ℝ) * (1 / 2 ^ 20) + 1 / 2 ^ 12 := by gcongr
    _ < _ := by norm_num

namespace Opening.Engine
attribute [local instance low] Classical.propDecidable

variable {N total : ℕ} {Wire Coord Slot E : Type} [Field E] [Algebra Zq E]
  [Fintype Coord] [DecidableEq Coord] [Fintype Slot] [Nonempty Slot] [Finite Wire]
  {a : Schedule} {s : Fin N → Zq} {start loops tree q : ℕ} {loss : ℝ}
  {commit : Wire → (g : Fin 3) → (a.root.shape g).Payload}
  {value : Wire → Fin 3 → E} {place : Wire → Fin 3 → List E}
  {accept : Prefix Wire (Option Coord → Slot) total → Prop}
  (x : Engine a s start commit value place accept loss loops tree)
  (p : Prover Wire Coord Slot total)

theorem pinned (bounded : p.QueryBound q) (queries : q ≤ 2 ^ 21)
    (retries : loops ≤ 4096) (small : loss ≤ 1 / 2 ^ 110) :
    x.failure p (2 ^ 64) ≤ 1 / 2 ^ 20 + x.msis p (2 ^ 64) := by
  refine (x.failure_le p bounded (by positivity)).trans (add_le_add ?_ le_rfl)
  rw [Nat.cast_pow, Nat.cast_ofNat]
  exact statistical queries retries (small.trans (by norm_num))

noncomputable def calls (b : ℕ) : ℝ := 𝔼 coins : Coins Wire Coord Slot total b, (x.runs p coins : ℝ)

theorem pinned_ten (bounded : p.QueryBound q) (queries : q ≤ 2 ^ 21)
    (retries : loops ≤ 4096) (small : loss ≤ 1 / 2 ^ 110)
    (hard : x.msis p (2 ^ 64) ≤ 1 / 2 ^ 12) :
    x.failure p (2 ^ 64) < 1 / 2 ^ 10 ∧
      x.calls p (2 ^ 64) ≤ tree + (q + 1) * (tree - 1) := by
  have h := joint (n := 1) (by decide) hard
  rw [Nat.cast_one, one_mul] at h
  exact ⟨(x.pinned p bounded queries retries small).trans_lt h, x.expected_runs p bounded _⟩

end Opening.Engine
end ProtogaLattice.Akita.K30

#audit_axioms ProtogaLattice.Akita.K30.combined
#audit_axioms ProtogaLattice.Akita.K30.statistical
#audit_axioms ProtogaLattice.Akita.K30.joint
#audit_axioms ProtogaLattice.Akita.K30.Opening.Engine.pinned
#audit_axioms ProtogaLattice.Akita.K30.Opening.Engine.pinned_ten
