import tests.Research.CycloRefresh.Schedule

/-! # Transferring single-run error bounds to selected replays -/

namespace ProtogaLattice.Research.CycloRefresh.Replay
open Finset Function Classical
noncomputable section
variable {I X : Type} [Fintype I] [DecidableEq I] (D : Finset X)
  (accept : (I → X) → Prop) (i : I)

def flipWindow (w : Window I X (#D)) : Window I X (#D) :=
  let y := select D accept w i
  (update w.1 i y, Equiv.swap (w.1 i) y ∘ w.2)

omit [Fintype I] in
theorem hit_swap (u : I → X) (y : X) (ok : accept u) (other : hit accept i u y)
    (z : X) : hit accept i (update u i y) (Equiv.swap (u i) y z) ↔ hit accept i u z := by
  by_cases h : z = u i
  · simp [h, hit]
  by_cases g : z = y
  · subst z
    simp [hit, other.1, Ne.symm other.1, ok, other.2]
  simp [hit, Equiv.swap_apply_of_ne_of_ne h g, h, g]

omit [Fintype I] in
theorem flip_select (w : Window I X (#D)) (ok : accept w.1)
    (other : hit accept i w.1 (select D accept w i)) :
    select D accept (flipWindow D accept i w) i = w.1 i := by
  let y := select D accept w i
  let indices := {j ∈ (univ : Finset (Fin (#D))) | hit accept i w.1 (w.2 j)}
  have existsHit : indices.Nonempty := by
    by_contra miss
    have same : select D accept w i = w.1 i := by
      unfold select
      rw [dite_eq_right miss]
    exact other.1 same
  have same : {j ∈ (univ : Finset (Fin (#D))) |
        hit accept i (flipWindow D accept i w).1 ((flipWindow D accept i w).2 j)} = indices := by
    ext j
    simp only [indices, mem_filter, mem_univ, true_and]
    exact hit_swap accept i _ _ ok other _
  have orig : w.2 (indices.min' existsHit) = y := by
    unfold y select
    rw [dite_eq_left existsHit]
  unfold select
  rw [same, dite_eq_left existsHit]
  change Equiv.swap (w.1 i) y (w.2 (indices.min' existsHit)) = _
  rw [orig, Equiv.swap_apply_right]

omit [Fintype I] in
theorem flip_back (w : Window I X (#D)) (ok : accept w.1)
    (other : hit accept i w.1 (select D accept w i)) :
    flipWindow D accept i (flipWindow D accept i w) = w := by
  rw [flipWindow]
  rw [flip_select D accept i w ok other]
  apply Prod.ext
  · simp [flipWindow]
  · funext j
    simp [flipWindow, Equiv.swap_comm (select D accept w i) (w.1 i)]

theorem flip_mem {w : Window I X (#D)} (mem : w ∈ trials D I)
    (y : select D accept w i ∈ D) : flipWindow D accept i w ∈ trials D I := by
  simp only [trials, windows, tapes, samples, mem_product, Fintype.mem_piFinset, flipWindow] at *
  constructor
  · intro j
    by_cases h : j = i
    · simpa [h] using y
    simpa [h] using mem.1 j
  · intro j
    by_cases h : w.2 j = w.1 i
    · simpa [h] using y
    by_cases g : w.2 j = select D accept w i
    · simpa [g] using mem.1 i
    simpa [Equiv.swap_apply_of_ne_of_ne h g] using mem.2 j

def paired (w : Window I X (#D)) := accept w.1 ∧ ¬ failed D accept w

theorem transfer (bad : (I → X) → Prop) :
    let Ω := trials D I
    #{w ∈ Ω | paired D accept w ∧ bad (update w.1 i (select D accept w i))} ≤
    #{w ∈ Ω | accept w.1 ∧ bad w.1} := by
  intro Ω
  let source := {w ∈ Ω | paired D accept w ∧ bad (update w.1 i (select D accept w i))}
  have facts (w) (h : w ∈ source) :
      flipWindow D accept i (flipWindow D accept i w) = w ∧
      flipWindow D accept i w ∈ {v ∈ Ω | accept v.1 ∧ bad v.1} := by
    obtain ⟨mem, ⟨ok, success⟩, fault⟩ := mem_filter.mp h
    have sel := selected D accept mem ok success i
    exact ⟨flip_back D accept i w ok ⟨sel.2.1, sel.2.2.1⟩,
      mem_filter.mpr ⟨flip_mem D accept i mem sel.1, sel.2.2.1, fault⟩⟩
  apply card_le_card_of_injOn (flipWindow D accept i)
  · exact fun w h => (facts w h).2
  · intro u hu v hv same
    exact (facts u hu).1.symm.trans ((congrArg _ same).trans (facts v hv).1)

def tainted (bad : (I → X) → Prop) (w : Window I X (#D)) :=
  bad w.1 ∨ ∃ j, bad (update w.1 j (select D accept w j))

theorem bundle (bad : (I → X) → Prop) :
    let Ω := trials D I
    #{w ∈ Ω | paired D accept w ∧ tainted D accept bad w} ≤
      (1 + Fintype.card I) * #{w ∈ Ω | accept w.1 ∧ bad w.1} := by
  intro Ω
  let base := {w ∈ Ω | accept w.1 ∧ bad w.1}
  let E := fun j => {w ∈ Ω | paired D accept w ∧ bad (update w.1 j (select D accept w j))}
  have incl : {w ∈ Ω | paired D accept w ∧ tainted D accept bad w} ⊆ base ∪ univ.biUnion E := by
    intro w hw
    obtain ⟨mem, good, orig | ⟨j, alt⟩⟩ := mem_filter.mp hw
    · exact mem_union_left _ (mem_filter.mpr ⟨mem, good.1, orig⟩)
    · exact mem_union_right _ (mem_biUnion.mpr ⟨j, mem_univ _, mem_filter.mpr ⟨mem, good, alt⟩⟩)
  have all : ∑ j, #(E j) ≤ ∑ _ : I, #base :=
    sum_le_sum fun j _ => transfer D accept j bad
  rw [sum_const, smul_eq_mul, card_univ] at all
  rw [add_mul, one_mul]
  exact (card_le_card incl).trans ((card_union_le _ _).trans
    (Nat.add_le_add le_rfl (card_biUnion_le.trans all)))

end
end ProtogaLattice.Research.CycloRefresh.Replay
