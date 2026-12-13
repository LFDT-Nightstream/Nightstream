import K30ApplicationBound

set_option autoImplicit false
set_option maxRecDepth 16384
set_option maxHeartbeats 1200000
set_option synthInstance.maxSize 512

namespace ProtogaLattice.Akita.K30.Bundle.Application

open Exec.IVC.Lane.RecursiveFold (Registration)
open Fresh24 Fresh24.Transaction
open Fin.CommRing
open scoped BigOperators
attribute [local instance] Exec.Circuit.fact_nonSquare_v1
attribute [local instance low] Classical.propDecidable

variable {e : ℕ} {Wire Coord Slot : Type} {total b q bits : ℕ}

def TrueClaim (r : Registration e 3) (tx : Create) : Prop :=
  ExecutesCreate tx r.endpoints fun boundary =>
    ∀ c, ∃ ws : List (r.lane c).types.Witness,
      ws.length = r.prior c + 1 ∧ Pieces.Execution (r.data c) ws ∧ RunEndpoints (r.data c) ws boundary c

section

variable {r : Registration e 3} (a : Application r Wire Coord Slot total b)
  (p : Joint r.Index Wire Coord Slot total) (t : Sample r.Index Wire Coord Slot total b)

theorem true_of_recovered (success : a.Recovered p t) :
    TrueClaim r (a.tx (output p t)) := by
  obtain ⟨⟨_, _, executed, ends⟩, io⟩ := success
  exact ⟨fun c => ⟨_, (executed c).1, (executed c).2, ends c⟩, io⟩

def FalseAcceptance : Prop := a.Accepted p t ∧ ¬ TrueClaim r (a.tx (output p t))

def Missed : Prop := a.Accepted p t ∧ ¬ a.Recovered p t

variable [Finite Wire] [Fintype Coord] [DecidableEq Coord] [Fintype Slot]

theorem false_le_missed :
    probability (a.FalseAcceptance p) ≤ probability (a.Missed p) := by
  unfold probability
  refine Finset.expect_le_expect fun t _ => ?_
  by_cases h : a.FalseAcceptance p t
  · have miss : a.Missed p t := ⟨h.1, fun success => h.2 (a.true_of_recovered p t success)⟩
    rw [ite_eq_left h, ite_eq_left miss]
  · rw [ite_eq_right h]
    split <;> norm_num

theorem primitive_nonneg : 0 ≤ a.primitiveCost p bits := by
  unfold primitiveCost msisCost probability
  refine add_nonneg (add_nonneg ?_ ?_) ?_
  · exact Finset.expect_nonneg fun _ _ => Finset.sum_nonneg fun _ _ => by split <;> norm_num
  · exact Finset.expect_nonneg fun _ _ => by split <;> norm_num
  · exact Finset.expect_nonneg fun _ _ => by split <;> norm_num

variable [Nonempty Slot]

theorem missed_le (bounded : p.QueryBound q) (localBound : a.Local q) (gate : r.Gates bits) :
    probability (a.Missed p) ≤ 7 / 2 ^ 20 + a.primitiveCost p bits := by
  by_cases occurs : ∃ z, a.Missed p z
  · obtain ⟨z, hit⟩ := occurs
    have limit : (Fintype.card r.Index : ℝ) ≤ 7 := by exact_mod_cast Registration.index_three _ hit.1.1.1
    exact (a.loss p bounded localBound (a.Missed p)
      (fun t h => (a.create p t gate h.1).resolve_left h.2)).trans
        (add_le_add (div_le_div_of_nonneg_right limit (by positivity)) le_rfl)
  · push Not at occurs
    simpa [probability, occurs] using add_nonneg (show (0 : ℝ) ≤ 7 / 2 ^ 20 by norm_num)
      (a.primitive_nonneg p (bits := bits))

end

variable [Finite Wire] [Fintype Coord] [DecidableEq Coord] [Fintype Slot] [Nonempty Slot]
  {A : Type} [Fintype A] [Nonempty A]
  {registry : A → Registration e 3}
  (a : ∀ z, Application (registry z) Wire Coord Slot total b)
  (p : ∀ z, Joint (registry z).Index Wire Coord Slot total)

theorem advice_ten_bit (bounded : ∀ z, (p z).QueryBound q) (localBound : ∀ z, (a z).Local q)
    (gate : ∀ z, (registry z).Gates bits)
    (hard : (𝔼 z, (a z).primitiveCost (p z) bits) ≤ 3 / 2 ^ 12) :
    (𝔼 z, probability ((a z).FalseAcceptance (p z))) ≤ (𝔼 z, probability ((a z).Missed (p z))) ∧
    (𝔼 z, probability ((a z).Missed (p z))) ≤ 7 / 2 ^ 20 + 3 / 2 ^ 12 ∧
    (𝔼 z, probability ((a z).Missed (p z))) < 1 / 2 ^ 10 := by
  have bound := Finset.expect_le_expect (s := Finset.univ) fun z _ =>
    (a z).missed_le (p z) (bounded z) (localBound z) (gate z)
  rw [Finset.expect_add_distrib, Finset.expect_const Finset.univ_nonempty] at bound
  have le := bound.trans (add_le_add le_rfl hard)
  exact ⟨Finset.expect_le_expect fun z _ => (a z).false_le_missed (p z), le, le.trans_lt (by norm_num)⟩

end ProtogaLattice.Akita.K30.Bundle.Application

#audit_axioms ProtogaLattice.Akita.K30.Bundle.Application.true_of_recovered
#audit_axioms ProtogaLattice.Akita.K30.Bundle.Application.false_le_missed
#audit_axioms ProtogaLattice.Akita.K30.Bundle.Application.missed_le
#audit_axioms ProtogaLattice.Akita.K30.Bundle.Application.advice_ten_bit
