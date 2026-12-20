import ProtogaLattice.Proofs.Compression.Transfer.Direct.ObservedFile

/-! # A one-sided comparison with uniform challenges -/

namespace ProtogaLattice.Exec.IVC.Lane.TableRead

open CompressedArgument Compression.Game Compression.Lib BatchHistory Finset
open scoped Classical

theorem first_marginal {Ω Δ : Type} [Fintype Ω] [Fintype Δ] [Nonempty Δ] (P : Ω → Prop) :
    chance (fun t : Ω × Δ => P t.1) = chance P := by
  unfold chance
  rw [← Finset.univ_product_univ, Finset.expect_product]
  refine Finset.expect_congr rfl fun r _ => ?_
  exact Fintype.expect_const (ι := Δ) (if P r then (1 : ℝ) else 0)

/-- For each fixed choice of the bad set, the remaining tape samples a
uniform challenge. The auxiliary tape can include unused coordinates. -/
structure Trial (D : Type) [Fintype D] where
  Domain : Type
  [finite : Fintype Domain]
  bad : Finset Domain
  sample : D → Domain
  uniform : ∀ s : Finset Domain, chance (fun r => sample r ∈ s) = density s

attribute [instance] Trial.finite

variable {D : Type} [Fintype D]

def Trial.draw (g : Trial D) (d : D) : Observation := observe g.bad (g.sample d)

def rare (ε : ℝ) (p : Observation) : Prop := p.risk ≤ ε ∧ p.hit

theorem trial_rare (g : Trial D) {ε : ℝ} (pos : 0 ≤ ε) :
    chance (fun d => rare ε (g.draw d)) ≤ ε := by
  change chance (fun d => density g.bad ≤ ε ∧ g.sample d ∈ g.bad) ≤ ε
  by_cases h : density g.bad ≤ ε
  · simp only [h,true_and]
    exact (g.uniform g.bad).trans_le h
  · simpa [h,chance] using pos

/-- Each comparison preserves the joint uniform tapes. Different slots may
reuse randomness. No independence across slots is required. -/
structure Comparison (T : Type) (Q : ℕ) where
  Aux : Type
  [finite : Fintype Aux]
  [inhabitedTape : Nonempty Aux]
  trial : Fin Q → T → Trial Aux
  perm : Fin Q → Equiv.Perm (T × Aux)

attribute [instance] Comparison.finite Comparison.inhabitedTape

namespace Comparison

variable {T : Type} {Q : ℕ} (C : Comparison T Q)

abbrev Tape := T × C.Aux

def query (i : Fin Q) (t : C.Tape) : Observation :=
  (C.trial i (C.perm i t).1).draw (C.perm i t).2

def gap (log : T → Observation → Prop) (t : C.Tape) : Prop :=
  ∃ p, log t.1 p ∧ p.hit ∧ ¬ ∃ i, C.query i t = p

variable [Fintype T] [Nonempty T]

theorem compare (test : Observation → Prop) {ε : ℝ}
    (low : ∀ g : Trial C.Aux, chance (fun d => test (g.draw d)) ≤ ε) (i : Fin Q) :
    chance (fun t => test (C.query i t)) ≤ ε := by
  unfold chance query
  refine (Fintype.expect_equiv (C.perm i) _
    (fun t => if test ((C.trial i t.1).draw t.2) then (1 : ℝ) else 0) (fun _ => rfl)).trans_le ?_
  rw [← univ_product_univ, expect_product]
  exact (expect_le_expect (fun t _ => low (C.trial i t))).trans_eq (Fintype.expect_const ε)

theorem bound (log : T → Observation → Prop) (event : T → Prop)
    {ε : ℝ} (pos : 0 ≤ ε) (density : ∀ t p, log t p → p.risk ≤ ε)
    (hits : ∀ t, event t → ∃ p, log t p ∧ p.hit) :
    chance event ≤ Q * ε + chance (C.gap log) := by
  rw [← first_marginal (Δ := C.Aux)]
  refine le_trans ?_ (add_le_add
    (whole (fun i t => rare ε (C.query i t)) (C.compare _ (fun g => trial_rare g pos))) le_rfl)
  unfold chance
  rw [← expect_add_distrib]
  refine expect_le_expect fun t _ => ?_
  by_cases h : event t.1
  · obtain ⟨p,saw,hit⟩ := hits _ h
    by_cases same : ∃ i, C.query i t = p
    · obtain ⟨i,eq⟩ := same
      have yes : ∃ i, rare ε (C.query i t) := ⟨i,eq.symm ▸ (show rare ε p from ⟨density _ _ saw,hit⟩)⟩
      simp only [h,yes,ite_true]
      split <;> norm_num
    · have lost : C.gap log t := ⟨p,saw,hit,same⟩
      simp only [h,lost,ite_true]
      split <;> norm_num
  · simp only [h,ite_false]
    positivity

end Comparison

end ProtogaLattice.Exec.IVC.Lane.TableRead
