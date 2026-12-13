import K30Route

set_option autoImplicit false
set_option maxRecDepth 16384
set_option maxHeartbeats 1400000
set_option synthInstance.maxSize 512

namespace ProtogaLattice.Akita.K30.Route

open Exec Exec.IVC.Lane Exec.IVC.Lane.RecursiveFold
open NightstreamFPrime.Spec.Compression.Akita
open Fresh24.W24 (Located)
open Bundle.Application (probability)
open Bundle (project)
open scoped BigOperators
attribute [local instance] Circuit.fact_nonSquare_v1 fieldAlgebra quadratic
attribute [local instance low] Classical.propDecidable

noncomputable section

variable {e k : ℕ} {r : Registration e k} {h : Admitted r}
  {Wire : Type} (f : Route h Wire) (s : Supply) (p : Prover r Wire) (coins : Coins r Wire)

def indices (r : Registration e k) : List r.Index :=
  none :: (List.finRange r.packets).map some

theorem covers (i : r.Index) : i ∈ indices r := by
  cases i <;> simp [indices]

abbrev Kernel (h : Admitted r) (s : Supply) :=
  Σ i : r.Index, Located s (view (h.row i)).views

def solve : Option (Kernel h s) :=
  (indices r).findSome? fun i => ((f.packet i).solve s (project p i coins) (coins i)).map (Sigma.mk i)

def MSIS : Prop := (f.solve s p coins).isSome

def Skipped : Prop := ∃ i, (f.packet i).Skipped s (project p i coins) (coins i)

theorem found (i : r.Index) (hit : (f.packet i).Hit s (project p i coins) (coins i)) :
    f.MSIS s p coins := by
  rw [MSIS, solve, List.isSome_findSome?, List.any_eq_true]
  exact ⟨i, covers i, by rw [Option.isSome_map]; exact hit⟩

theorem recover_or_report (miss : (f.app s).failed p coins) :
    f.Skipped s p coins ∨ f.MSIS s p coins := by
  obtain ⟨i, accepted, failed⟩ := miss
  let v := project p i coins
  match got : (f.packet i).output s v (coins i) with
  | none => exact .inl ⟨i, accepted, got⟩
  | some result =>
    rcases ((f.packet i).result s v (coins i) result got).2 with good | kernel
    · exact (failed ((f.formats i).clear (h.plan i) s v (coins i) good)).elim
    · exact .inr (f.found s p coins i kernel)

variable [Finite Wire] {q bits : ℕ}

theorem statistical (bounded : p.QueryBound q) (limit : q ≤ queries) :
    probability (f.Skipped s p) ≤ (Fintype.card r.Index : ℝ) / 2^20 := by
  have le := Bundle.union_le p bounded (fun i => (f.packet i).Skipped s)
    (bound := fun _ => 1 / 2^20) (fun i v hq => (f.packet i).skipped_le s v hq limit)
  rw [Finset.sum_const, Finset.card_univ, nsmul_eq_mul, mul_one_div] at le
  refine le_of_eq_of_le (Finset.expect_congr rfl fun t _ => ?_) le
  exact ite_congr rfl (fun _ => rfl) (fun _ => rfl)

def primitive (bits : ℕ) :=
  probability (f.MSIS s p) + probability ((f.app s).Collision p) +
    probability (fun t => (f.app s).Round p t bits)

private theorem union4 {Ω : Type} [Fintype Ω] (a b c d w : Ω → Prop)
    (incl : ∀ t, a t → b t ∨ c t ∨ d t ∨ w t) :
    probability a ≤ probability b + (probability c + probability d + probability w) := by
  unfold probability
  rw [← Finset.expect_add_distrib, ← Finset.expect_add_distrib, ← Finset.expect_add_distrib]
  refine Finset.expect_le_expect fun t _ => ?_
  have := incl t
  split_ifs <;> norm_num
  tauto

theorem loss (bounded : p.QueryBound q) (limit : q ≤ queries) (event : Coins r Wire → Prop)
    (split : ∀ t, event t →
      (f.app s).failed p t ∨ (f.app s).Collision p t ∨ (f.app s).Round p t bits) :
    probability event ≤ (Fintype.card r.Index : ℝ) / 2^20 + f.primitive s p bits := by
  refine le_trans ?_ (add_le_add_left (f.statistical s p bounded limit) _)
  apply union4
  intro t bad
  rcases split t bad with miss | other
  · exact (f.recover_or_report s p t miss).imp_right Or.inl
  · exact .inr (.inr other)

theorem ten (bounded : p.QueryBound q) (limit : q ≤ queries)
    (hard : f.primitive s p bits ≤ 3 / 2^12) (event : Coins r Wire → Prop)
    (split : ∀ t, event t →
      (f.app s).failed p t ∨ (f.app s).Collision p t ∨ (f.app s).Round p t bits) :
    probability event < 1 / 2^10 := by
  have count : (Fintype.card r.Index : ℝ) ≤ 17 := by exact_mod_cast h.packet_limit
  refine (f.loss s p bounded limit event split).trans_lt ?_
  exact (add_le_add (div_le_div_of_nonneg_right count (by positivity)) hard).trans_lt (by norm_num)

theorem primitive_le (kernel : probability (f.MSIS s p) ≤ 1 / 2^12)
    (collision : probability ((f.app s).Collision p) ≤ 1 / 2^12)
    (round : probability (fun t => (f.app s).Round p t bits) ≤ 1 / 2^12) :
    f.primitive s p bits ≤ 3 / 2^12 :=
  (add_le_add (add_le_add kernel collision) round).trans (by norm_num)

end
end ProtogaLattice.Akita.K30.Route

#audit_axioms ProtogaLattice.Akita.K30.Route.covers
#audit_axioms ProtogaLattice.Akita.K30.Route.found
#audit_axioms ProtogaLattice.Akita.K30.Route.recover_or_report
#audit_axioms ProtogaLattice.Akita.K30.Route.statistical
#audit_axioms ProtogaLattice.Akita.K30.Route.loss
#audit_axioms ProtogaLattice.Akita.K30.Route.ten
#audit_axioms ProtogaLattice.Akita.K30.Route.primitive_le
