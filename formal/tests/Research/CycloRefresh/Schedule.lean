import tests.Research.CycloRefresh.Replay

/-! # One-coordinate replay from the original transcript -/

open Finset Function ProtogaLattice.RoK
namespace ProtogaLattice.Research.CycloRefresh.Replay

open Classical
noncomputable section
variable {I X : Type} [Fintype I] [DecidableEq I] (D : Finset X)
  (accept : (I → X) → Prop)

def active (_ : I) (w : I → X) := accept w

def hit (i : I) (w : I → X) (y : X) :=
  y ≠ w i ∧ accept (update w i y)

theorem diagonal : Sparse D 1 (active accept) (hit accept) := by
  intro i w _ x _ _
  have incl : {y ∈ D | active accept i (update w i y) ∧ ¬hit accept i (update w i x) y}
      ⊆ ({x} : Finset X) := by
    intro y hy
    obtain ⟨_, pass, no⟩ := mem_filter.mp hy
    apply mem_singleton.mpr
    by_contra h
    exact no ⟨by simpa using h, by simpa [active] using pass⟩
  exact (card_le_card incl).trans (by simp)

abbrev Window (I X : Type) (M : ℕ) := (I → X) × (Fin M → X)

def trials (I : Type) [Fintype I] [DecidableEq I] := windows (I := I) D (#D)

def failed := lost (#D) (active accept) (hit accept)

def probes := work (#D) (active accept) (hit accept)

def select (w : Window I X (#D)) (i : I) : X :=
  let hits := {j ∈ (univ : Finset (Fin (#D))) | hit accept i w.1 (w.2 j)}
  if h : hits.Nonempty then w.2 (hits.min' h) else w.1 i

theorem selected_at {w : Window I X (#D)} (member : w ∈ trials D I) (ok : accept w.1)
    (i : I) (found : ∃ j, hit accept i w.1 (w.2 j)) :
    let y := select D accept w i
    y ∈ D ∧ y ≠ w.1 i ∧ accept (update w.1 i y) ∧
      ∃ j, y = w.2 j ∧ (∀ k < j, ¬ hit accept i w.1 (w.2 k)) ∧
        j.val + 1 ≤ extra (#D) (active accept) (hit accept) i w := by
  let hits := {j ∈ (univ : Finset (Fin (#D))) | hit accept i w.1 (w.2 j)}
  obtain ⟨j₀, ok₀⟩ := found
  have h : hits.Nonempty := ⟨j₀, mem_filter.mpr ⟨mem_univ _, ok₀⟩⟩
  let j := hits.min' h
  have good := (mem_filter.mp (hits.min'_mem h)).2
  have early : ∀ k < j, ¬ hit accept i w.1 (w.2 k) := by
    intro k hk hk'
    exact (not_le_of_gt hk) (hits.min'_le k (mem_filter.mpr ⟨mem_univ _, hk'⟩))
  have sample : w.2 ∈ samples D (#D) := (mem_product.mp member).2
  rw [samples, Fintype.mem_piFinset] at sample
  have sel : select D accept w i = w.2 j := by unfold select; rw [dite_eq_left h]
  dsimp only
  rw [sel]
  refine ⟨sample j, good.1, good.2, j, rfl, early, ?_⟩
  rw [extra, ite_eq_left (show active accept i w.1 from ok), searchCost]
  have incl : Finset.Iic j ⊆ {k ∈ (univ : Finset (Fin (#D))) | ∀ a < k, ¬hit accept i w.1 (w.2 a)} := by
    intro k hk
    exact mem_filter.mpr ⟨mem_univ _, fun a ha => early a (ha.trans_le (mem_Iic.mp hk))⟩
  simpa using card_le_card incl

theorem selected {w : Window I X (#D)} (member : w ∈ trials D I) (ok : accept w.1)
    (success : ¬failed D accept w) (i : I) :
    let y := select D accept w i
    y ∈ D ∧ y ≠ w.1 i ∧ accept (update w.1 i y) ∧
      ∃ j, y = w.2 j ∧ (∀ k < j, ¬ hit accept i w.1 (w.2 k)) ∧
        j.val + 1 ≤ extra (#D) (active accept) (hit accept) i w := by
  apply selected_at D accept member ok i
  by_contra! miss
  exact success ⟨i, ok, miss⟩

theorem schedule (pos : 0 < #D) :
    let Ω := trials D I
    #{w ∈ Ω | failed D accept w} * #D ≤ #Ω * Fintype.card I ∧
    ∑ w ∈ Ω, probes D accept w ≤ #Ω * (1 + 2 * Fintype.card I) := by
  intro Ω
  obtain ⟨miss, cost⟩ := global_bound D (#D) 1 (active accept) (hit accept)
    (by simp) (diagonal D accept)
  rw [mul_one] at miss
  refine ⟨miss, ?_⟩
  apply Nat.le_of_mul_le_mul_right _ pos
  exact cost.trans (le_of_eq (by unfold Ω trials; ring))

end
end ProtogaLattice.Research.CycloRefresh.Replay
