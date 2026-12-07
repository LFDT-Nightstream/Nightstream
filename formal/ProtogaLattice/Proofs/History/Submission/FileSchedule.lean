import ProtogaLattice.Proofs.History.Checkpoint.Addresses.ChallengeSchedule
import ProtogaLattice.Proofs.History.Submission.ChosenFile

/-! # Replaying the 33 byte-oracle reads of a v1 fold file -/

namespace ProtogaLattice.Exec.IVC.AdaptiveFoldGame.HistoryFileSchedule

open HistoryAdaptiveFork.ChosenFile HistoryFoldCollision HistoryChallengeSchedule HistoryAddressResume OracleComp

variable (a : Application) (seed : List UInt8) (f : File a seed)

noncomputable def reads := chart (a.lane seed).xof (fileStatement a seed f) f.proof

theorem schedule :
    ((reads a seed f).map Prod.fst).Nodup ∧
      (reads a seed f).length = 33 ∧ ((reads a seed f).map Prod.snd).sum = 1120 := by
  let X := (a.lane seed).xof
  let st := fileStatement a seed f
  have widths := chart_sizes X st f.proof
  change ((chart X st f.proof).map Prod.fst).Nodup ∧ _
  refine ⟨distinct_addresses X st f.proof rfl,?_,?_⟩
  · change (chart X st f.proof).length = 33
    rw [← List.length_map (f := Prod.snd),widths]
    rfl
  · change ((chart X st f.proof).map Prod.snd).sum = 1120
    rw [widths]
    rfl

theorem replay (rows : (i : Fin (reads a seed f).length) → Fin ((reads a seed f).get i).2 → UInt8) :
    let X := (a.lane seed).xof
    let st := fileStatement a seed f
    let bytes := fun i => List.ofFn (rows i)
    let H := patch X.toFS.oracle (reads a seed f) bytes
    evalWithAnswerFn (answer H) (HistoryChallengeSchedule.run X st f.proof) =
        laneChallenges (LaneReplyFork.withOracle X H) st f.proof ∧
      (runLog (answer H) (HistoryChallengeSchedule.run X st f.proof)).map (fun e => e.2) = List.ofFn bytes :=
  patched_challenges (a.lane seed).xof (fileStatement a seed f) f.proof rfl _ _ (fun _ => List.length_ofFn)

end ProtogaLattice.Exec.IVC.AdaptiveFoldGame.HistoryFileSchedule
