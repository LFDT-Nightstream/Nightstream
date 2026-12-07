import ProtogaLattice.Proofs.History.Checkpoint.Recovery.HistoryReplay

/-! # The cumulative opening loss on the records reached under one shared permutation -/

namespace ProtogaLattice.Exec.IVC.CheckpointHistoryLoss
open AdaptiveFoldGame HistoryAdaptiveFork.ChosenFile CheckpointBlockChosen CheckpointBlockExposure CheckpointBlockWork
  CheckpointPermutation CheckpointNestedBlock CheckpointReachedPair CheckpointHistoryReplay
  AdaptiveChildStage LaneCost Protocols.IVC OracleComp OracleSpec Finset Fintype
open scoped BigOperators
variable (setup : KeyInput)
local notation "seed" => List.ofFn setup.seed

open scoped Classical in
noncomputable def reports (c : Limits) (stage : Stage setup) (event : Option (List UInt8) → Prop) : ℝ :=
  𝔼 p : World, 𝔼 i, 𝔼 m, 𝔼 s, 𝔼 l, 𝔼 r, 𝔼 b,
    if event (CheckpointPhysicalOutcome.run setup.app seed (submit setup stage) c.slack c.inner c.alpha c.sigma c.lambda
      c.rounds c.initial i m s l r b p) then 1 else 0

noncomputable def charge (c : Limits) (stage : Stage setup) (N : ℕ) : ℝ :=
  CheckpointPhysicalYield.totalLoss N c.inner c.alpha c.sigma c.lambda c.rounds c.initial c.slack +
    reports setup c stage (CheckpointPhysicalOutcome.Digest setup.app seed) +
    reports setup c stage (CheckpointPhysicalOutcome.MSIS setup.app seed)

open scoped Classical in
theorem stage_loss (c : Limits) (stage : Stage setup) (N : ℕ)
    (budget : MixedBound (CheckpointPermutation.guard setup.app seed (verified setup.app seed (submit setup stage))) N)
    (room : N < Params.v1Modulus^5) :
    (𝔼 p : World, 𝔼 inner, if missed setup c stage inner p then (1:ℝ) else 0) ≤ charge setup c stage N := by
  classical
  have gap := expect_le_expect (s := univ) fun p _ => expect_le_expect (s := univ) fun inner _ =>
    CheckpointReachedPair.loss setup stage c.slack c.inner inner p
  simp_rw [expect_sub_distrib,Fintype.expect_const] at gap
  have raw := CheckpointPhysicalOutcome.from_original setup.app seed (submit setup stage) c.slack c.inner c.alpha
    c.sigma c.lambda c.rounds c.initial N budget room
  unfold charge reports CheckpointHistoryReplay.missed
  linarith only [gap,raw]

variable (schedule : ℕ → Limits) (N : ℕ → ℕ)

def Covered : (d : ℕ) → Stage setup → Prop
  | 0, _ => True
  | d+1, stage =>
    MixedBound (CheckpointPermutation.guard setup.app seed (verified setup.app seed (submit setup stage))) (N d) ∧
      N d < Params.v1Modulus^5 ∧ ∀ bits, Covered d
        (CheckpointReachedPath.next setup stage (schedule d).slack (schedule d).inner bits)

noncomputable def total : (d : ℕ) → Stage setup → ℝ
  | 0, _ => 0
  | d+1, stage => charge setup (schedule d) stage (N d) +
    𝔼 bits, total d (CheckpointReachedPath.next setup stage (schedule d).slack (schedule d).inner bits)

theorem tape_split {d : ℕ} (f : Tapes schedule (d+1) → ℝ) :
    (𝔼 t, f t) = 𝔼 b : (schedule d).Tape, 𝔼 r : Tapes schedule d, f (b,r) := by
  change ((univ : Finset ((schedule d).Tape × Tapes schedule d)).expect f) = _
  rw [←univ_product_univ]
  exact expect_product _ _ (fun z : (schedule d).Tape × Tapes schedule d => f (z.1,z.2))

open scoped Classical in
theorem cumulative (d : ℕ) (stage : Stage setup) (budget : Covered setup schedule N d stage) :
    (𝔼 p : World, 𝔼 tape : Tapes schedule d,
      if occurs setup schedule (missed setup) d stage tape p then (1:ℝ) else 0) ≤ total setup schedule N d stage := by
  classical
  induction d generalizing stage with
  | zero => simp [occurs,total]
  | succ d ih =>
    obtain ⟨bound,room,rest⟩ := budget
    let advance := fun b => CheckpointReachedPath.next setup stage (schedule d).slack (schedule d).inner b
    let atRoot := fun p b => if missed setup (schedule d) stage b p then (1:ℝ) else 0
    let below := fun p b r => if occurs setup schedule (missed setup) d (advance b) r p then (1:ℝ) else 0
    have point (p : World) (b : (schedule d).Tape) (r : Tapes schedule d) :
        (if occurs setup schedule (missed setup) (d+1) stage (b,r) p then (1:ℝ) else 0) ≤ atRoot p b + below p b r := by
      by_cases h : missed setup (schedule d) stage b p
      · have hit : occurs setup schedule (missed setup) (d+1) stage (b,r) p := Or.inl h
        simp [hit,atRoot,h,below]; split <;> norm_num
      · by_cases l : occurs setup schedule (missed setup) d (advance b) r p
        · have hit : occurs setup schedule (missed setup) (d+1) stage (b,r) p := Or.inr l
          simp [hit,atRoot,h,below,l]
        · have no : ¬ occurs setup schedule (missed setup) (d+1) stage (b,r) p := fun e => e.elim h l
          simp [no,atRoot,h,below,l]
    have all := expect_le_expect (s := univ) fun p _ => expect_le_expect (s := univ) fun b _ =>
      expect_le_expect (s := univ) fun r _ => point p b r
    simp only [expect_add_distrib,Fintype.expect_const] at all
    simp_rw [tape_split schedule]
    apply all.trans
    change _ ≤ charge setup (schedule d) stage (N d) + 𝔼 b, total setup schedule N d (advance b)
    apply add_le_add (stage_loss setup (schedule d) stage (N d) bound room)
    rw [expect_comm]
    exact expect_le_expect fun b _ => ih (advance b) (rest b)

end ProtogaLattice.Exec.IVC.CheckpointHistoryLoss
