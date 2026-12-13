import ProtogaLattice.Proofs.Compression.Akita.Registered.Family
import ProtogaLattice.Proofs.Compression.Transfer.ReplayWork

/-! # Charging the reported matrix once in a family of registered reductions -/

namespace ProtogaLattice.Exec.IVC.Lane.AkitaFamily

open AkitaKey30Instances SeededCheckpointTransfer Compression.Game Finset ReplayWork
  AkitaCheckpoint BatchHistory
open scoped Classical BigOperators

abbrev Report := AkitaKey30Break ⊕ Witness
abbrev Target := {I : Instance // I ∈ allInstances}

def digest : Option Report → Prop
  | some (.inl b) => b.IsDigest
  | _ => False

def capacity : Option Report → Prop
  | some (.inl b) => b.IsCapacity
  | _ => False

def witness : Option Report → Option Witness
  | some (.inl (.terminalMsis w)) => some (ofTerminal w)
  | some (.inr w) => some w
  | _ => none

def target (report : Option Report) : Option Target :=
  (witness report).map fun w => ⟨w.I,w.mem⟩

theorem reported (r : Option Report) :
    r = none ∨ digest r ∨ capacity r ∨ (target r).isSome := by
  rcases r with _|((⟨_,_,_⟩|⟨_,_,_,_,_,_⟩|⟨_⟩)|_)
  · exact .inl rfl
  · exact .inr (.inl trivial)
  · exact .inr (.inr (.inl trivial))
  · exact .inr (.inr (.inr rfl))
  · exact .inr (.inr (.inr rfl))

variable {Ω : Type} [Fintype Ω] (report : Ω → Option Report)

theorem by_target :
    chance (fun ω => (target (report ω)).isSome) =
      ∑ I : Target, chance (fun ω => target (report ω) = some I) := by
  unfold chance
  rw [← expect_sum_comm]
  refine expect_congr rfl fun ω _ => ?_
  cases h : target (report ω) <;> simp [h]

theorem family_bound {prep K Q perRun bits : ℕ} (pos : 0 < K)
    {T : Target → Type} [∀ I, Fintype (T I)]
    (accounts : ∀ I, Account (T I) 1) (rate : Target → ℝ)
    (prices : ∀ I, (accounts I).Priced prep (calls K Q) perRun)
    (nonneg : ∀ I, 0 ≤ rate I)
    (aggregate : ∑ I, rate I ≤ 1/2^bits)
    (hard : ∀ I, chance (fun ω => target (report ω) = some I) ≤ (accounts I).mean * rate I) :
    chance (fun ω => (target (report ω)).isSome) ≤ linearRate (bindingWork K Q perRun) bits := by
  rw [by_target]
  refine (sum_le_sum fun I _ => (hard I).trans
    (mul_le_mul_of_nonneg_right (opening_mean _ pos (prices I)) (nonneg I))).trans ?_
  rw [← mul_sum,linearRate,div_eq_mul_inv]
  exact mul_le_mul_of_nonneg_left (by simpa only [one_div] using aggregate) (by positivity)

theorem split_reports (bad : Ω → Prop) :
    chance bad ≤ chance (fun ω => bad ω ∧ report ω = none) +
      chance (fun ω => digest (report ω)) + chance (fun ω => capacity (report ω)) +
      chance (fun ω => (target (report ω)).isSome) := by
  unfold chance
  rw [← expect_add_distrib,← expect_add_distrib,← expect_add_distrib]
  refine expect_le_expect fun ω _ => ?_
  have covered := reported (report ω)
  split_ifs <;> norm_num
  tauto

end ProtogaLattice.Exec.IVC.Lane.AkitaFamily
