import ProtogaLattice.Proofs.Compression.Akita.Terminal.Checkpoint.Coverage
import ProtogaLattice.Implementation.Compression.Akita.Terminal.Nonce.Inputs

/-!
# Selecting and rewinding an authenticated Akita terminal input in the ideal permutation game
-/

namespace ProtogaLattice.Exec.IVC.Lane.AkitaTerminalInverseCoverage

open AkitaTerminalPool AkitaTerminalPoolOrbit AkitaTerminalPoolGrinding AkitaTerminalForkTrials
  AkitaTerminalObservedGroup AkitaTerminalCheckpointSearch AkitaTerminalPoolOracle AkitaTerminalCheckpointCoverage
  AkitaTerminalNonceInputs RoK RoK.PermutationVisits Finset

attribute [local irreducible] menu

noncomputable def inverseLoss (Q : ℕ) : ℚ := permEscapeSum (fun _ => 17*2^1546) (2^1600) 0 Q

theorem inverse_loss_le (Q : ℕ) (room : Q ≤ 2^1600) :
    inverseLoss Q ≤ Q * ((17*2^1546 : ℕ) : ℚ) / ((2^1600+1-Q : ℕ) : ℚ) := by
  unfold inverseLoss permEscapeSum
  rw [mul_div_assoc]
  have pos : 0 < 2^1600+1-Q := by omega
  have inc (j : ℕ) (hj : j ∈ range Q) :
      ((17*2^1546 : ℕ) : ℚ) / ((2^1600-0-j : ℕ) : ℚ) ≤ ((17*2^1546 : ℕ) : ℚ) / ((2^1600+1-Q : ℕ) : ℚ) := by
    apply div_le_div_of_nonneg_left (Nat.cast_nonneg _) (by exact_mod_cast pos)
    have small := mem_range.mp hj
    exact_mod_cast (show 2^1600+1-Q ≤ 2^1600-0-j by omega)
  exact (sum_le_sum inc).trans_eq (by rw [sum_const,card_range,nsmul_eq_mul])

theorem inverse_visits_bound {α : Type*} (a : OracleRun α)
    (targets : Finset State) (limit : ℕ) (size : targets.card ≤ limit)
    (Q : ℕ) (bounded : a.QueryBound Q) (n : ℕ) :
    mass (S := State) [] (fun p (_ : Tape n) => PermEscapes (SelectedCheckpoint.inverseTargets targets) a [] p) ≤ permEscapeSum (fun _ => limit) (2^1600) 0 Q * mass (S := State) [] (fun _ (_ : Tape n) => True) := by
  classical
  let esc := SelectedCheckpoint.inverseTargets targets
  have count : ∀ h t, ¬PermQuery.Known h t → (esc h t).card ≤ limit := by
    intro h t _
    cases t with
    | inl x => exact (show (0:ℕ) ≤ _ from Nat.zero_le _)
    | inr y => exact size
  have raw := card_permEscapes_le_of_agrees esc (fun _ => limit) count bounded []
  have numerator : (Nat.card {p : World // Agrees p [] ∧ PermEscapes esc a [] p} : ℚ) ≤
      permEscapeSum (fun _ => limit) (2^1600) 0 Q * Nat.card {p : World // Agrees p []} := by
    simpa only [state_dimensions.2,dom,List.map_nil,List.toFinset_nil,card_empty,Nat.card_eq_fintype_card,
      Fintype.card_subtype] using raw
  simp only [mass,PermutationCheckpoint.worlds,and_true,mul_sum]
  exact sum_le_sum fun _ _ => numerator

theorem inverse_targets_bound {α : Type*} (a : OracleRun α) (report : α → Report)
    (targets : Finset State) (limit : ℕ) (size : targets.card ≤ limit)
    (tags : ∀ p c, report (a.run (PermQuery.answer p)) = some c → c.1 ∈ targets) (Q : ℕ) (bounded : a.QueryBound Q) (n : ℕ) :
    mass (S := State) [] (fun p (_ : Tape n) => Prior a report [] p) ≤ permEscapeSum (fun _ => limit) (2^1600) 0 Q * mass (S := State) [] (fun _ (_ : Tape n) => True) := by
  classical
  apply le_trans _ (inverse_visits_bound a targets limit size Q bounded n)
  apply PermutationVisits.mono
  rintro p old _ ⟨c,valid,past | first⟩
  · exact (List.not_mem_nil past).elim
  · exact SelectedCheckpoint.inverse_hit targets c.1 a [] p old (by simp) (tags _ _ ((authenticated ..).mp valid).1) first

theorem inverse_bound {α : Type*} (a : OracleRun α) (report : α → Report)
    (tags : ∀ p c, report (a.run (PermQuery.answer p)) = some c → Tagged c.1) (Q : ℕ) (bounded : a.QueryBound Q) (n : ℕ) :
    mass (S := State) [] (fun p (_ : Tape n) => Prior a report [] p) ≤ inverseLoss Q * mass (S := State) [] (fun _ (_ : Tape n) => True) :=
  inverse_targets_bound a report menu _ tag_count (fun p c pass => (mem_menu _).mpr (tags p c pass)) Q bounded n

theorem empty_history {α : Type*} (a : OracleRun α) (report : α → Report)
    (tags : ∀ p c, report (a.run (PermQuery.answer p)) = some c → Tagged c.1) (base : Tuple) (n k : ℕ) (positive : 0 < k)
    (Q : ℕ) (bounded : a.QueryBound Q) (room : Q+76 ≤ 2^1088) :
    mass (S := State) [] (Lost key base n (checked a report) []) ≤
      (inverseLoss Q + (Q+38)*capLoss (Q+38) + (Q+38)*loss n k) * mass (S := State) [] (fun _ (_ : Tape n) => True) := by
  have bound := authenticated_loss a report base n k positive [] Q bounded (by change 0+(Q+38)+38 ≤ _; rwa [zero_add,Nat.add_assoc])
  simp only [dom,List.map_nil,List.toFinset_nil,card_empty,zero_add] at bound
  apply bound.trans
  apply (add_le_add_left (inverse_bound a report tags Q bounded n) _).trans_eq
  ring

end ProtogaLattice.Exec.IVC.Lane.AkitaTerminalInverseCoverage
