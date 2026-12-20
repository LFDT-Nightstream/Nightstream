import ProtogaLattice.Proofs.Compression.Transfer.WorkCurve

/-! # Expected work of adaptively reached replay attempts -/

namespace ProtogaLattice.Exec.IVC.Lane.ReplayWork

open Finset Compression.Game
open scoped BigOperators

structure Trace (Ω : Type) where
  attempts : Ω → ℕ
  cost : Ω → ℕ → ℕ

variable {Ω : Type}

def Trace.work (t : Trace Ω) (ω : Ω) : ℕ :=
  ∑ j ∈ range (t.attempts ω), t.cost ω j

variable [Fintype Ω]

def Trace.Priced (t : Trace Ω) (n perRun : ℕ) : Prop :=
  (𝔼 ω, (t.attempts ω : ℝ)) ≤ n ∧
  ∀ j, (𝔼 ω, if j < t.attempts ω then (t.cost ω j : ℝ) else 0) ≤
    (perRun : ℝ) * chance (fun ω => j < t.attempts ω)

theorem sum_reached {m limit : ℕ} (le : m ≤ limit) (f : ℕ → ℝ) :
    (∑ j ∈ range limit, if j < m then f j else 0) = ∑ j ∈ range m, f j := by
  rw [← sum_filter]
  have eq : (range limit).filter (· < m) = range m := by
    ext j
    simp only [mem_filter, mem_range]
    exact and_iff_right_of_imp fun h => h.trans_le le
  rw [eq]

theorem Trace.mean (t : Trace Ω) {n perRun : ℕ} (h : t.Priced n perRun) :
    (𝔼 ω, (t.work ω : ℝ)) ≤ ↑(n * perRun : ℕ) := by
  let limit := univ.sup t.attempts
  have le (ω : Ω) : t.attempts ω ≤ limit := le_sup (mem_univ ω)
  have work (ω : Ω) : (t.work ω : ℝ) =
      ∑ j ∈ range limit, if j < t.attempts ω then (t.cost ω j : ℝ) else 0 := by
    rw [sum_reached (le ω), Trace.work, Nat.cast_sum]
  have count : (∑ j ∈ range limit, chance (fun ω => j < t.attempts ω)) =
      𝔼 ω, (t.attempts ω : ℝ) := by
    unfold chance
    rw [← expect_sum_comm]
    refine expect_congr rfl fun ω _ => ?_
    have reached := sum_reached (le ω) (fun _ => 1)
    rw [sum_const, card_range, nsmul_eq_mul, mul_one] at reached
    refine Eq.trans (sum_congr rfl fun j _ => ?_) reached
    by_cases hj : j < t.attempts ω <;> simp [hj]
  simp only [work, expect_sum_comm]
  refine (sum_le_sum fun j _ => h.2 j).trans ?_
  rw [← mul_sum, count, Nat.cast_mul, mul_comm (n : ℝ)]
  exact mul_le_mul_of_nonneg_left h.1 (by positivity)

theorem stages {k : ℕ} (ts : Fin k → Trace Ω) {n perRun : ℕ}
    (h : ∀ i, (ts i).Priced n perRun) :
    (𝔼 ω, ((∑ i, (ts i).work ω : ℕ) : ℝ)) ≤ ↑(k * n * perRun : ℕ) := by
  simp only [Nat.cast_sum, expect_sum_comm]
  refine (sum_le_sum fun i _ => (ts i).mean (h i)).trans ?_
  rw [sum_const, card_univ, Fintype.card_fin, nsmul_eq_mul, mul_assoc k, ← Nat.cast_mul]

structure Account (Ω : Type) (levels : ℕ) where
  trials : Fin levels → Trace Ω
  preparation : ℕ
  overhead : Ω → ℕ

variable {levels : ℕ}

def Account.total (a : Account Ω levels) (ω : Ω) : ℕ :=
  a.preparation + a.overhead ω + ∑ i, (a.trials i).work ω

noncomputable def Account.mean (a : Account Ω levels) : ℝ :=
  𝔼 ω, (a.total ω : ℝ)

def Account.Priced (a : Account Ω levels) (preprocessing calls perRun : ℕ) : Prop :=
  preprocessing ≤ a.preparation ∧
  (𝔼 ω, ((a.preparation + a.overhead ω : ℕ) : ℝ)) ≤ perRun ∧
  ∀ i, (a.trials i).Priced calls perRun

theorem Account.mean_le (a : Account Ω levels) {prep n t : ℕ} (h : a.Priced prep n t) :
    a.mean ≤ ((t + levels * n * t : ℕ) : ℝ) := by
  unfold mean total
  simp only [Nat.cast_add,expect_add_distrib]
  have over := h.2.1
  simp only [Nat.cast_add,expect_add_distrib] at over
  exact add_le_add over (stages a.trials h.2.2)

open AkitaCheckpoint BatchHistory

theorem opening_mean (a : Account Ω 1) {prep K Q t : ℕ} (pos : 0 < K)
    (h : a.Priced prep (calls K Q) t) : a.mean ≤ (bindingWork K Q t : ℝ) := by
  refine (a.mean_le h).trans (Nat.cast_le.mpr ?_)
  rw [one_mul]
  have inter : t ≤ K*t := Nat.le_mul_of_pos_left t pos
  exact (Nat.add_le_add inter (grow K Q t).1).trans_eq (by unfold bindingWork; ring)

theorem fold_mean (a : Account Ω 63) {prep q t : ℕ} (h : a.Priced prep (3*q+4) t) :
    a.mean ≤ ((t + foldWork q t : ℕ) : ℝ) := a.mean_le h

theorem fold_kernel {Γ : Type} [Fintype Γ] {a : Account Ω 63} {prep q t bits : ℕ} (ev : Γ → Prop)
    (price : a.Priced prep (3*q+4) t)
    (hard : chance ev ≤ a.mean / 2^bits) :
    chance ev ≤ linearRate (t + foldWork q t) bits := by
  exact hard.trans (div_le_div_of_nonneg_right (fold_mean a price) (by positivity))

end ProtogaLattice.Exec.IVC.Lane.ReplayWork
