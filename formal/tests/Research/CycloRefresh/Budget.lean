import tests.Research.CycloRefresh.Composition
import tests.Research.CycloRefresh.Scan

/-! # Expected replay work and the loss from a fixed cutoff -/

namespace ProtogaLattice.Research.CycloRefresh.Experiment
open ProtogaLattice.Protocols.IVC Finset Classical

noncomputable section
set_option maxRecDepth 8000
variable {T : Types} {m κ r : ℕ} {Transcript : Type}
  (e : Experiment T m κ r Transcript) (D : Finset R)

def runs (w : Trial r D) := Replay.probes D e.acceptsTape w

theorem expected_runs (pos : 0 < #D) :
    let Ω := Replay.trials D (Site r)
    ∑ w ∈ Ω, e.runs D w ≤ #Ω * (1 + 22 * r) := by
  intro Ω
  have h := (Replay.schedule D e.acceptsTape pos).2
  rw [show Fintype.card (Site r) = r * 11 by simp [Site],
    show 2 * (r * 11) = 22 * r by ring] at h
  exact h

theorem expected_work (pos : 0 < #D) (full stage : ℕ) (actual : Trial r D → ℕ)
    (accounted : ∀ w ∈ Replay.trials D (Site r),
      actual w ≤ e.runs D w * full + (r + 2) * stage) :
    let Ω := Replay.trials D (Site r)
    ∑ w ∈ Ω, actual w ≤ #Ω * ((1 + 22 * r) * full + (r + 2) * stage) := by
  intro Ω
  refine (sum_le_sum accounted).trans ?_
  rw [sum_add_distrib, ← sum_mul, sum_const, smul_eq_mul, mul_add #Ω, ← mul_assoc #Ω (1 + 22 * r) full]
  exact Nat.add_le_add (Nat.mul_le_mul_right _ (e.expected_runs D pos)) le_rfl

theorem polynomial_work (pos : 0 < #D) (a d : ℕ) (actual : Trial r D → ℕ)
    (accounted : ∀ w ∈ Replay.trials D (Site r),
      actual w ≤ e.runs D w * (a * (r + 1)^d) + (r + 2) * (a * (r + 1)^d)) :
    let Ω := Replay.trials D (Site r)
    ∑ w ∈ Ω, actual w ≤ #Ω * (23 * a * (r + 1)^(d + 1)) := by
  intro Ω
  refine (e.expected_work D pos _ _ actual accounted).trans (Nat.mul_le_mul_left _ ?_)
  rw [← add_mul, pow_succ, show 23 * a * ((r + 1) ^ d * (r + 1)) =
    (23 * (r + 1)) * (a * (r + 1)^d) by ring]
  exact Nat.mul_le_mul_right _ (by omega)

theorem timeouts (pos : 0 < #D) (budget : ℕ) :
    let Ω := Replay.trials D (Site r)
    #{w ∈ Ω | budget < e.runs D w} * (budget + 1) ≤ #Ω * (1 + 22 * r) := by
  intro Ω
  let late := {w ∈ Ω | budget < e.runs D w}
  calc
    _ = ∑ _ ∈ late, (budget + 1) := by rw [sum_const, smul_eq_mul]
    _ ≤ ∑ w ∈ late, e.runs D w := sum_le_sum fun _ h => (mem_filter.mp h).2
    _ ≤ ∑ w ∈ Ω, e.runs D w :=
      sum_le_sum_of_subset_of_nonneg (filter_subset _ _) fun _ _ _ => Nat.zero_le _
    _ ≤ _ := e.expected_runs D pos

variable (S : Scheme T) (rel : Relations T) (A : Matrix (Fin κ) (Fin m) R)
  (registered : Header T κ → Vec m → Prop)

def stopped (budget : ℕ) (w : Trial r D) :=
  e.bad S rel D w ∨ (e.acceptsTape w.1 ∧ budget < e.runs D w)

theorem limited_composition (sound : S.CircuitSound rel) (inside : D ⊆ C) (pos : 0 < #D)
    (budget : ℕ) :
    let Ω := Replay.trials D (Site r)
    #{w ∈ Ω | e.stopped D S rel budget w} * #D * (budget + 1) ≤
      (#Ω * (11 * r) + (∑ i, #(e.charges rel A registered D i)) * #D) * (budget + 1) +
      #Ω * (1 + 22 * r) * #D := by
  intro Ω
  let incorrect := {w ∈ Ω | e.bad S rel D w}
  let late := {w ∈ Ω | budget < e.runs D w}
  have incl : {w ∈ Ω | e.stopped D S rel budget w} ⊆ incorrect ∪ late := by
    intro w hw
    obtain ⟨mem, invalid | ⟨_, over⟩⟩ := mem_filter.mp hw
    · exact mem_union_left _ (mem_filter.mpr ⟨mem, invalid⟩)
    · exact mem_union_right _ (mem_filter.mpr ⟨mem, over⟩)
  have count := (card_le_card incl).trans (card_union_le _ _)
  refine (Nat.mul_le_mul_right _ (Nat.mul_le_mul_right _ count)).trans ?_
  rw [add_mul, add_mul, mul_right_comm (#late)]
  exact Nat.add_le_add (Nat.mul_le_mul_right _ (e.composition S rel A registered D sound inside pos))
    (Nat.mul_le_mul_right _ (e.timeouts D pos budget))

theorem bounded_reconstruction {w : Trial r D} (mem : w ∈ Replay.trials D (Site r))
    (pass : e.acceptsTape w.1) (budget : ℕ) (ok : ¬e.stopped D S rel budget w)
    (test : Site r → R → Bool)
    (correct : ∀ i x, test i x = true ↔ Replay.hit e.acceptsTape i w.1 x)
    (stream : ℕ → R) (samples : ∀ j : Fin (#D), stream j.val = w.2 j) :
    let result := Replay.table test stream w.1 univ.toList (budget - 1)
    result.1 = e.mate D w ∧ 1 + result.2 ≤ e.runs D w ∧ e.runs D w ≤ budget ∧
      (e.claim (e.run w.1)).Valid S (e.extract rel D w) := by
  have paired : ¬Replay.failed D e.acceptsTape w :=
    fun fail => ok (Or.inl ⟨pass, Or.inl fail⟩)
  have valid : (e.claim (e.run w.1)).Valid S (e.extract rel D w) := by
    by_contra bad
    exact ok (Or.inl ⟨pass, Or.inr bad⟩)
  have bound : e.runs D w ≤ budget := le_of_not_gt fun gt => ok (Or.inr ⟨pass, gt⟩)
  have h := Replay.table_selected D e.acceptsTape mem pass paired test correct stream samples
    (univ : Finset (Site r)).toList (nodup_toList _) (budget - 1) (by
      rw [toList_toFinset]
      unfold runs Replay.probes Replay.work at bound
      omega)
  rw [toList_toFinset] at h
  exact ⟨funext fun i => h.1 i (by simp), Nat.add_le_add le_rfl h.2, bound, valid⟩

end
end ProtogaLattice.Research.CycloRefresh.Experiment
