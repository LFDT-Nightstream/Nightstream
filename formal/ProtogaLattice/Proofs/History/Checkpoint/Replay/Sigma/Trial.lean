import ProtogaLattice.Proofs.History.Checkpoint.Replay.Sigma.Block
import ProtogaLattice.Proofs.History.Checkpoint.Replay.Four.Experiment

/-! # A sigma retry with a successful four-leaf subtree as its acceptance test -/

namespace ProtogaLattice.Exec.IVC.CheckpointSigmaTrial
open AdaptiveFoldGame HistoryAdaptiveFork.ChosenFile CheckpointBlockChosen CheckpointBlockVisit
  CheckpointPermutation CheckpointBlockExposure CheckpointFinalBlock CheckpointAlphaBlock
  CheckpointNestedBlock CheckpointFourExperiment CheckpointBlockWork CheckpointBlockVisits
  CheckpointSigmaBlock CheckpointStageCharge RoK.PermQuery RoK.SelectedCheckpoint Finset Fintype
open OracleComp OracleSpec
open scoped BigOperators
local notation "Q" => Params.v1Modulus
variable (a : Application) (seed : List UInt8)

open scoped Classical in
noncomputable def atInput (x : Block) (child : World → Option (Four a seed)) (p : World) : Option (Four a seed) := do
  let out ← child p
  if rawInput a seed out.1.1.1 p = x then some out else none

noncomputable def outer {x : Block} {h : List (Block × Block)} (fresh : x ∉ h.map Prod.fst) (room : h.length < Q^5)
    (child : World → Option (Four a seed)) (slack k : ℕ) (tape : Retry.Tape (Coin slack) k) (p : World) :=
  branch (fresh_swap h fresh) (swapRoom room) (fun w => atInput a seed x child (w.trans exchange.symm))
    slack k tape (p.trans exchange)

noncomputable def gain (child : World → Option (Four a seed)) (slack k : ℕ) : Meter a seed :=
  fun _ _ _ f r p => 𝔼 t, win (outer a seed f r child slack k t p.val)

noncomputable def base (child : World → Option (Four a seed)) : Meter a seed :=
  fun x _ _ _ _ p => win (atInput a seed x child p.val)

theorem gain_le (child : World → Option (Four a seed)) (slack k : ℕ) (x l h f r p) :
    gain a seed child slack k x l h f r p ≤ base a seed child x l h f r p := by
  apply expect_le univ_nonempty
  intro t _
  let read := fun w : World => atInput a seed x child (w.trans exchange.symm)
  have bound := CheckpointFourRate.branch_le (worldEquiv h p) (fresh_swap h f) (swapRoom r) read slack k t
  change win (outer a seed f r child slack k t p.val) ≤ win (read (worldEquiv h p).val) at bound
  simpa only [base,read,worldEquiv,Equiv.coe_fn_mk,Equiv.trans_assoc,Equiv.self_trans_symm,Equiv.trans_refl] using bound

theorem fixed_loss (child : World → Option (Four a seed)) (slack k : ℕ)
    (x l h f r) (p₀ : Completion h) :
    (𝔼 p, base a seed child x l h f r p) - (𝔼 p, gain a seed child slack k x l h f r p) ≤
      CheckpointBlockVisit.loss h.length k + k*(1/2^slack) := by
  let e := worldEquiv h
  let read := fun w : World => atInput a seed x child (w.trans exchange.symm)
  have lo := finite_loss (e p₀) (fresh_swap h f) (swapRoom r) read slack k
  have back (p : Completion h) : read (e p).val = atInput a seed x child p.val := by
    simp [read,e,worldEquiv,Equiv.trans_assoc]
  have b := Fintype.expect_equiv e (fun p => base a seed child x l h f r p) (fun p => win (read p.val))
    (fun p => congrArg win (back p).symm)
  have g := Fintype.expect_equiv e (fun p => gain a seed child slack k x l h f r p)
    (fun p => 𝔼 t, win (branch (fresh_swap h f) (swapRoom r) read slack k t p.val)) (fun _ => rfl)
  rw [b,g]
  have same : (swapLog h).length = h.length := by simp [swapLog]
  exact sub_le_comm.mp (by simpa only [same] using lo)

end ProtogaLattice.Exec.IVC.CheckpointSigmaTrial
