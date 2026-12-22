import tests.Research.CycloRefresh.Loss

/-! # Paired terminal results with different hard and light witnesses -/

namespace ProtogaLattice.Research.CycloRefresh
open ProtogaLattice.Params Function
open scoped Matrix
noncomputable section
set_option maxRecDepth 8000

variable {m κ : ℕ} (A : Matrix (Fin κ) (Fin m) R)

def Tail.Generated (p : Tail m κ 1) (seed light : Vec m) : Prop :=
  p.leaf = seed + p.x 0 • light ∧ p.other 0 = seed + p.y 0 • light

theorem Tail.roundtrip (p : Tail m κ 1) {root : Vec κ} (obs : p.Observed A root)
    {seed light : Vec m} (generated : p.Generated seed light) :
    p.fresh 0 = light ∧ p.before = seed := by
  obtain ⟨hx, hy, ne, _⟩ := obs.2 0
  have unit := nega64ChallengeSet.isUnit_sub _ hy _ hx ne
  have value : p.fresh 0 = light := by
    rw [fresh, generated.2, generated.1, add_sub_add_left_eq_sub, ← sub_smul, smul_smul,
      Ring.inverse_mul_cancel _ unit, one_smul]
  refine ⟨value, ?_⟩
  rw [before, mixTail, Fin.sum_univ_one, value, generated.1, add_sub_cancel_right]

def Handoff.Generated (h : Handoff m κ 1) (base hard light other : Vec m) : Prop :=
  h.base.Generated (base + (third + h.x) • hard) light ∧
  h.alt.Generated (base + (third + h.y) • hard) other

theorem Handoff.roundtrip (h : Handoff m κ 1) {root : Vec κ} (obs : h.Observed A root)
    {base hard light other : Vec m} (generated : h.Generated base hard light other) :
    h.mixed = base ∧ h.hard = hard ∧ h.base.fresh 0 = light ∧ h.alt.fresh 0 = other := by
  obtain ⟨hx, hy, ne, left, right⟩ := obs
  have orig := h.base.roundtrip A left generated.1
  have alt := h.alt.roundtrip A right generated.2
  have unit : IsUnit ((third + h.x) - (third + h.y)) := by
    rw [add_sub_add_left_eq_sub]
    exact nega64ChallengeSet.isUnit_sub _ hx _ hy ne
  have found : h.hard = hard := by
    change Ring.inverse ((third + h.x) - (third + h.y)) • (h.base.before - h.alt.before) = _
    rw [orig.2, alt.2, add_sub_add_left_eq_sub _ _ base, ← sub_smul, smul_smul,
      Ring.inverse_mul_cancel _ unit, one_smul]
  refine ⟨?_, found, orig.1, alt.1⟩
  change h.base.before - (third + h.x) • h.hard = _
  rw [found, orig.2, add_sub_cancel_right]

theorem TwoRefresh.roundtrip (p : TwoRefresh m κ 1) (obs : p.Observed A)
    (v : Fin 11 → Vec m) (h f g : Vec m) (hs fs gs : Fin 11 → Vec m)
    (base : p.base.Generated (mixInputs v p.x) h f g)
    (siblings : ∀ i, (p.alt i).Generated (mixInputs v (update p.x i (p.y i))) (hs i) (fs i) (gs i)) :
    (∀ i, p.column i = v i) ∧ p.base.hard = h ∧ p.base.base.fresh 0 = f ∧
    p.base.alt.fresh 0 = g ∧ ∀ i, (p.alt i).hard = hs i ∧
      (p.alt i).base.fresh 0 = fs i ∧ (p.alt i).alt.fresh 0 = gs i := by
  have left := p.base.roundtrip A obs.1 base
  have right (i) := (p.alt i).roundtrip A (obs.2 i).2.2.2 (siblings i)
  refine ⟨?_, left.2.1, left.2.2.1, left.2.2.2, fun i => (right i).2⟩
  intro i
  obtain ⟨hx, hy, ne, _⟩ := obs.2 i
  have unit := nega64ChallengeSet.isUnit_sub _ hy _ hx ne
  rw [column, left.1, (right i).1, mix_difference, smul_smul, Ring.inverse_mul_cancel _ unit,
    one_smul]

open Nested Finset

example : Fintype.card (Slot 1) = 48 := slots_count 1
example : #(edges 1) = 47 := edge_count 1

example {X : Type} (D : Finset X) (accept : (Site 1 → X) → Prop) (pos : 0 < #D) :
    ∑ w ∈ Replay.trials D (Site 1), Nested.probes D accept w ≤
      #(Replay.trials D (Site 1)) * 95 := expected D accept pos

example {X : Type} (D : Finset X) (w : Trial 1 D) (mem : w ∈ Replay.trials D (Site 1)) :
    lostEdge D (fun v => v = w.1) w := by
  by_contra complete
  have ok := all_live D (fun v => v = w.1) (w := w) rfl complete
  have h := Replay.change_at D (fun v => v = w.1) (p := []) (i := reset 0) mem
    (ok (some 0, false, none))
  have same := (Replay.node_ok D (fun v => v = w.1) mem (ok (some 0, false, none))).2
  exact h.2.2.1 (congrFun same (reset 0))

end
end ProtogaLattice.Research.CycloRefresh
