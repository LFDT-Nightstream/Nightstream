import tests.Research.CycloRefresh.Transfer
import tests.Research.CycloRefresh.Scan

/-! # Cost and failure mass of replays reached through earlier successful forks -/

namespace ProtogaLattice.Research.CycloRefresh.Replay
open Finset Function Classical

noncomputable section
variable {I X : Type} [DecidableEq I] (D : Finset X) (accept : (I → X) → Prop)

def node : List I → Window I X (#D) → Window I X (#D)
  | [], w => w
  | i :: p, w => flipWindow D accept i (node p w)

def live : List I → Window I X (#D) → Prop
  | [], w => accept w.1
  | i :: p, w => live p w ∧ ∃ j,
    hit accept i (node D accept p w).1 ((node D accept p w).2 j)

def price : List I → Window I X (#D) → ℕ
  | [], _ => 0
  | i :: p, w => if live D accept p w then
      extra (#D) (active accept) (hit accept) i (node D accept p w) else 0

def missed : List I → Window I X (#D) → Prop
  | [], _ => False
  | i :: p, w => live D accept p w ∧ ¬live D accept (i :: p) w

variable [Fintype I] {w : Window I X (#D)}

theorem node_ok {p : List I} (mem : w ∈ trials D I) (ok : live D accept p w) :
    node D accept p w ∈ trials D I ∧ accept (node D accept p w).1 := by
  induction p with
  | nil => exact ⟨mem, ok⟩
  | cons i p ih =>
    obtain ⟨prev, pass⟩ := ih ok.1
    have h := selected_at D accept prev pass i ok.2
    exact ⟨flip_mem D accept i prev h.1, h.2.2.1⟩

theorem change_at {p : List I} {i : I} (mem : w ∈ trials D I)
    (ok : live D accept (i :: p) w) :
    let x := (node D accept p w).1
    let y := (node D accept (i :: p) w).1
    x i ∈ D ∧ y i ∈ D ∧ y i ≠ x i ∧ y = update x i (y i) := by
  obtain ⟨prev, pass⟩ := node_ok D accept mem ok.1
  have h := selected_at D accept prev pass i ok.2
  have tape := (mem_product.mp prev).1
  rw [tapes, Fintype.mem_piFinset] at tape
  simp only [node, flipWindow, update_self]
  exact ⟨tape i, h.1, h.2.1, trivial⟩

theorem node_injective (p : List I) {u v : Window I X (#D)}
    (mu : u ∈ trials D I) (mv : v ∈ trials D I)
    (hu : live D accept p u) (hv : live D accept p v)
    (eq : node D accept p u = node D accept p v) : u = v := by
  induction p with
  | nil => exact eq
  | cons i p ih =>
    have back (a : Window I X (#D)) (ma : a ∈ trials D I)
        (ha : live D accept (i :: p) a) :
        flipWindow D accept i (node D accept (i :: p) a) = node D accept p a := by
      obtain ⟨prev, pass⟩ := node_ok D accept ma ha.1
      have h := selected_at D accept prev pass i ha.2
      exact flip_back D accept i _ pass ⟨h.2.1, h.2.2.1⟩
    exact ih hu.1 hv.1 ((back u mu hu).symm.trans ((congrArg _ eq).trans (back v mv hv)))

theorem node_count (p : List I) (defect : Window I X (#D) → Prop) :
    let Ω := trials D I
    #{w ∈ Ω | live D accept p w ∧ defect (node D accept p w)} ≤
      #{w ∈ Ω | accept w.1 ∧ defect w} := by
  intro Ω
  apply card_le_card_of_injOn (node D accept p)
  · intro a ha
    obtain ⟨mem, ok, issue⟩ := mem_filter.mp ha
    obtain ⟨prev, pass⟩ := node_ok D accept mem ok
    exact mem_filter.mpr ⟨prev, pass, issue⟩
  · intro u hu v hv
    obtain ⟨mu, lu, _⟩ := mem_filter.mp hu
    obtain ⟨mv, lv, _⟩ := mem_filter.mp hv
    exact node_injective D accept p mu mv lu lv

theorem node_cost (p : List I) (cost : Window I X (#D) → ℕ) :
    let Ω := trials D I
    ∑ w ∈ Ω, (if live D accept p w then cost (node D accept p w) else 0) ≤
      ∑ w ∈ Ω, cost w := by
  intro Ω
  let seen := {w ∈ Ω | live D accept p w}
  have inj : Set.InjOn (node D accept p) ↑seen := by
    intro a ha b hb
    obtain ⟨ma, la⟩ := mem_filter.mp ha
    obtain ⟨mb, lb⟩ := mem_filter.mp hb
    exact node_injective D accept p ma mb la lb
  have incl : seen.image (node D accept p) ⊆ Ω := by
    intro y hy
    obtain ⟨a, ha, rfl⟩ := mem_image.mp hy
    obtain ⟨ma, la⟩ := mem_filter.mp ha
    exact (node_ok D accept ma la).1
  rw [← sum_filter, ← sum_image inj]
  exact sum_le_sum_of_subset_of_nonneg incl fun _ _ _ => Nat.zero_le _

theorem edge_loss (p : List I) :
    let Ω := trials D I
    #{w ∈ Ω | missed D accept p w} * #D ≤ #Ω := by
  intro Ω
  cases p with
  | nil =>
    have empty : {a ∈ Ω | missed D accept [] a} = ∅ := by ext a; rw [mem_filter]; simp [missed]
    simp [empty]
  | cons i p =>
    have count : #{w ∈ Ω | missed D accept (i :: p) w} ≤
        #{w ∈ Ω | active accept i w.1 ∧ ∀ j, ¬ hit accept i w.1 (w.2 j)} := by
      apply card_le_card_of_injOn (node D accept p)
      · intro a ha
        obtain ⟨ma, h, miss⟩ := mem_filter.mp ha
        have reached := node_ok D accept ma h
        exact mem_filter.mpr ⟨reached.1, reached.2, fun j hj => miss ⟨h, j, hj⟩⟩
      · intro a ha b hb
        obtain ⟨ma, la, _⟩ := mem_filter.mp ha
        obtain ⟨mb, lb, _⟩ := mem_filter.mp hb
        exact node_injective D accept p ma mb la lb
    have one := (one_index D (#D) 1 (active accept) (hit accept) (by simp)
      (diagonal D accept) i).1
    rw [mul_one] at one
    exact (Nat.mul_le_mul_right _ count).trans one

theorem edge_cost (p : List I) (pos : 0 < #D) :
    let Ω := trials D I
    ∑ w ∈ Ω, price D accept p w ≤ #Ω * 2 := by
  intro Ω
  cases p with
  | nil => simp [price]
  | cons i p =>
    refine (node_cost D accept p (extra (#D) (active accept) (hit accept) i)).trans ?_
    apply Nat.le_of_mul_le_mul_right _ pos
    have one := (one_index D (#D) 1 (active accept) (hit accept) (by simp)
      (diagonal D accept) i).2
    exact one.trans (le_of_eq (by unfold Ω trials; ring))

end
end ProtogaLattice.Research.CycloRefresh.Replay
