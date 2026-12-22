import tests.Research.CycloRefresh.Nested

/-! # Lazy retry samples, bounded search and total cost with terminal decoding -/

namespace ProtogaLattice.Research.CycloRefresh
open Finset Function Classical
noncomputable section

namespace Replay
variable {I X : Type} [DecidableEq I] (D : Finset X)
  (accept : (I → X) → Prop) (w : Window I X (#D))

def relabel : List I → X → X
  | [], x => x
  | i :: p, x =>
    let prev := node D accept p w
    Equiv.swap (prev.1 i) (select D accept prev i) (relabel p x)

theorem relabel_sample (p : List I) (j : Fin (#D)) :
    relabel D accept w p (w.2 j) = (node D accept p w).2 j := by
  induction p with
  | nil => rfl
  | cons i p ih =>
    rw [relabel, ih]
    rfl

variable [Fintype I]

theorem bounded_child {p : List I} {i : I} (mem : w ∈ trials D I)
    (ok : live D accept (i :: p) w) (test : X → Bool)
    (correct : ∀ x, test x = true ↔ hit accept i (node D accept p w).1 x)
    (stream : ℕ → X) (samples : ∀ j : Fin (#D), stream j.val = w.2 j)
    (fuel : ℕ) (enough : price D accept (i :: p) w ≤ fuel) :
    let out := scan test (relabel D accept w p ∘ stream) 0 fuel
    out.1 = some ((node D accept (i :: p) w).1 i) ∧ out.2 ≤ price D accept (i :: p) w := by
  obtain ⟨prev, pass⟩ := node_ok D accept mem ok.1
  have tape (j : Fin (#D)) : (relabel D accept w p ∘ stream) j.val = (node D accept p w).2 j := by
    rw [comp_apply, samples, relabel_sample]
  rw [price, ite_eq_left ok.1] at enough
  dsimp only
  rw [price, ite_eq_left ok.1, node, flipWindow]
  simp only [update_self]
  exact scan_at D accept prev pass i ok.2 test correct _ tape fuel enough

end Replay

namespace Nested
open Replay
variable {t : ℕ} {X : Type} (D : Finset X) (accept : (Site t → X) → Prop)

theorem depth (s : Slot t) : (path s).length ≤ 3 := by
  rcases s with ⟨_ | i, _ | _, _ | j⟩ <;> simp [path]

theorem timeout (pos : 0 < #D) (budget : ℕ) :
    let Ω := trials D (Site t)
    #{w ∈ Ω | budget < probes D accept w} * (budget + 1) ≤ #Ω * (47 + 48 * t) := by
  intro Ω
  let over := {w ∈ Ω | budget < probes D accept w}
  calc
    _ = ∑ _ ∈ over, (budget + 1) := by rw [sum_const, smul_eq_mul]
    _ ≤ ∑ w ∈ over, probes D accept w := sum_le_sum fun _ hw => (mem_filter.mp hw).2
    _ ≤ ∑ w ∈ Ω, probes D accept w :=
      sum_le_sum_of_subset_of_nonneg (filter_subset _ _) fun _ _ _ => Nat.zero_le _
    _ ≤ _ := expected D accept pos

theorem total_work (pos : 0 < #D) (full opening : ℕ) (cost actual : Trial t D → ℕ)
    (terminal : ∑ w ∈ trials D (Site t), cost w ≤ #(trials D (Site t)) * opening)
    (account : ∀ w ∈ trials D (Site t),
      actual w ≤ probes D accept w * full + expense D accept cost w) :
    let Ω := trials D (Site t)
    ∑ w ∈ Ω, actual w ≤ #Ω * ((47 + 48 * t) * full + 24 * (t + 1) * opening) := by
  intro Ω
  refine (sum_le_sum account).trans ?_
  rw [sum_add_distrib, ← sum_mul, mul_add #Ω, ← mul_assoc #Ω (47 + 48 * t)]
  have h := (terminal_work D accept cost).trans (Nat.mul_le_mul_left _ terminal)
  rw [mul_left_comm (24 * (t + 1))] at h
  exact Nat.add_le_add (Nat.mul_le_mul_right _ (expected D accept pos)) h

theorem polynomial (pos : 0 < #D) (a d : ℕ) (cost actual : Trial t D → ℕ)
    (terminal : ∑ w ∈ trials D (Site t), cost w ≤ #(trials D (Site t)) * (a * (t+1)^d))
    (account : ∀ w ∈ trials D (Site t),
      actual w ≤ probes D accept w * (a * (t+1)^d) + expense D accept cost w) :
    let Ω := trials D (Site t)
    ∑ w ∈ Ω, actual w ≤ #Ω * (72 * a * (t+1)^(d+1)) := by
  intro Ω
  refine (total_work D accept pos _ _ cost actual terminal account).trans
    (Nat.mul_le_mul_left _ ?_)
  rw [← add_mul, pow_succ,
    show 72 * a * ((t+1)^d * (t+1)) = (72 * (t+1)) * (a * (t+1)^d) by ring]
  exact Nat.mul_le_mul_right _ (by omega)

end Nested
end
end ProtogaLattice.Research.CycloRefresh
