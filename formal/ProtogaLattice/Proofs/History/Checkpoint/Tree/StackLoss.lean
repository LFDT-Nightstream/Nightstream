import ProtogaLattice.Proofs.History.Checkpoint.Replay.Value.Causal

/-! # Loss and retry work for the selected terminal readings -/

namespace ProtogaLattice.Exec.IVC.CheckpointStackLoss
open AdaptiveFoldGame HistoryAddressResume HistoryByteSubmission HistoryJointOracle
  CheckpointSupport CheckpointValueAddress CheckpointValueCausal CheckpointNestedPair CheckpointEndRead
  CheckpointValueMix CheckpointValueLoss CheckpointPairLoss OracleComp Finset Fintype
open CheckpointReportFork (submit validate validation)
open CheckpointFinalEntry (Words)
open HistoryAdaptiveFork.ChosenFile.Retry (Tape)
open scoped BigOperators

variable (a : Application) (seed : List UInt8) (A : Submitter a seed) (n : ℕ) (xs : Tape Words n) (m : ℕ)

def BreakFound (H : Oracle) (ys : Tape Draw m) :=
  ∃ p y r, (evalWithAnswerFn (answer H) (program a seed A n xs m ys)).1 = some (p,y,r) ∧
    Break a seed H (CheckpointValueCausal.replace a seed H (addr a seed p.1.1) y) p r

theorem account (base : Oracle) (t : Table a seed) (ys : Tape Draw m) :
    let H := field a seed base t
    let orig := CheckpointPairLoss.original a seed A n xs H
    let out := (evalWithAnswerFn (answer H) (program a seed A n xs m ys)).1
    mass (∃ p, orig = some p ∧ WrongRead a seed H p) ≤
      mass (∃ p, orig = some p ∧ Revealed a seed H p) + mass (BreakFound a seed A n xs m H ys) +
      mass (Returned a seed A base (comparison a seed A n xs m ys) t) + (mass orig.isSome - mass out.isSome) := by
  classical
  intro H orig out
  have pos (e : Prop) : 0 ≤ CheckpointPairLoss.mass e := by unfold CheckpointPairLoss.mass; split <;> norm_num
  have nonneg := pos (∃ p, orig = some p ∧ Revealed a seed H p)
  have br := pos (BreakFound a seed A n xs m H ys)
  have rt := pos (Returned a seed A base (comparison a seed A n xs m ys) t)
  cases h : out with
  | none =>
    by_cases b : ∃ p, orig = some p ∧ WrongRead a seed H p
    · obtain ⟨p,hit,wrong⟩ := b
      rw [hit] at nonneg ⊢
      rw [show mass ((some p).isSome = true) = 1 from ite_eq_left rfl,show mass ((none : Option (Pair a seed × Draw × Pair a seed)).isSome = true) = 0 from ite_eq_right (by simp)]
      rw [show mass _ = 1 from ite_eq_left (show ∃ z, some p = some z ∧ WrongRead a seed H z from ⟨p,rfl,wrong⟩)]
      linarith
    · rw [show mass _ = 0 from ite_eq_right b]
      simpa only [Option.isSome_none,Bool.false_eq_true,show CheckpointPairLoss.mass False = 0 from ite_eq_right id,sub_zero] using
        add_nonneg (add_nonneg (add_nonneg nonneg br) rt) (pos orig.isSome)
  | some v =>
    rcases v with ⟨p,y,r⟩
    have hp := ((validation a seed _ _ _ _).1 (CheckpointForkStage.retained a seed Prod.fst (reports a seed A n xs)
      (stage a seed) H m ys p r y h).1).1
    change orig = some p at hp
    rw [hp] at nonneg ⊢
    simp only [Option.isSome_some,sub_self,add_zero]
    by_cases w : WrongRead a seed H p
    · rw [show mass (∃ z, some p = some z ∧ WrongRead a seed H z) = 1 from ite_eq_left ⟨p,rfl,w⟩]
      rcases detect a seed A n xs m ys base t p r y h w with b | sh | col
      · rw [show mass (BreakFound a seed A n xs m H ys) = 1 from ite_eq_left ⟨p,y,r,h,b⟩]
        linarith
      · rw [show mass (∃ z, some p = some z ∧ Revealed a seed H z) = 1 from ite_eq_left ⟨p,rfl,sh⟩]
        linarith
      · rw [show mass (Returned a seed A base (comparison a seed A n xs m ys) t) = 1 from ite_eq_left col]
        linarith
    · rw [show mass (∃ z, some p = some z ∧ WrongRead a seed H z) = 0 from ite_eq_right (by simpa using w)]
      linarith

theorem atom (x : Draw) : (𝔼 y : Draw, if y = x then (1:ℝ) else 0) = 1/(Params.v1Modulus:ℝ)^6 := by
  rw [Fintype.expect_eq_sum_div_card]
  simp [Draw,CheckpointGamma.E,Fq2.card,← pow_mul]

noncomputable def cost (base : Oracle) (P : Submitter a seed) :=
  (𝔼 t : Table a seed, ((atDepth (stageDepth a seed 28) (reads (field a seed base t) P)).length : ℝ))+1

theorem charged (base : Oracle) :
    let H := field a seed base
    let orig := fun t => CheckpointPairLoss.original a seed A n xs (H t)
    let P := submit a seed Prod.fst (reports a seed A n xs)
    ((𝔼 t : Table a seed, mass (∃ p, orig t = some p ∧ WrongRead a seed (H t) p)) ≤
      (𝔼 t : Table a seed, mass (∃ p, orig t = some p ∧ Revealed a seed (H t) p)) +
      (𝔼 t : Table a seed, 𝔼 ys : Tape Draw m, mass (BreakFound a seed A n xs m (H t) ys)) +
      cost a seed base A * (3/(Params.v1Modulus:ℝ)^2) +
      cost a seed base P * (1/((m:ℝ)+1)+1/(Params.v1Modulus:ℝ)^6)) ∧
      (𝔼 t : Table a seed, 𝔼 ys : Tape Draw m, ((evalWithAnswerFn (answer (H t)) (program a seed A n xs m ys)).2 : ℝ)) ≤ cost a seed base P := by
  classical
  intro H orig P
  have retry := CheckpointForkStage.bounded a seed Prod.fst (reports a seed A n xs) (stage a seed) base m (1/(Params.v1Modulus:ℝ)^6)
    (by positivity) (fun x => (atom x).le)
  refine ⟨?_,retry.2⟩
  have point := expect_le_expect (s := univ) fun (t : Table a seed) _ =>
    expect_le_expect (s := univ) fun (ys : Tape Draw m) _ => account a seed A n xs m base t ys
  simp only [Fintype.expect_const,expect_add_distrib,expect_sub_distrib] at point
  apply point.trans
  apply add_le_add (add_le_add le_rfl _) _
  · rw [expect_comm]
    have col := expect_le_expect (s := univ) fun (ys : Tape Draw m) _ =>
      CheckpointValueLoss.adaptive a seed A base (comparison a seed A n xs m ys)
    exact col.trans_eq (Fintype.expect_const _)
  · have eq (t : Table a seed) : evalWithAnswerFn (answer (H t)) (validate a seed Prod.fst (reports a seed A n xs)) = orig t :=
      CheckpointFinalFork.pair_valid a seed id A (H t) n xs
    let out := fun t ys => (evalWithAnswerFn (answer (H t)) (program a seed A n xs m ys)).1
    have b := retry.1
    change (𝔼 t, if (evalWithAnswerFn (answer (H t)) (validate a seed Prod.fst (reports a seed A n xs))).isSome then (1:ℝ) else 0) -
      cost a seed base P * (1/((m:ℝ)+1)+1/(Params.v1Modulus:ℝ)^6) ≤
      (𝔼 t, 𝔼 ys, if (out t ys).isSome then (1:ℝ) else 0) at b
    simp_rw [eq] at b
    simp only [CheckpointPairLoss.mass_bool]
    exact sub_le_iff_le_add.mpr ((sub_le_iff_le_add.mp b).trans_eq (add_comm _ _))

end ProtogaLattice.Exec.IVC.CheckpointStackLoss
