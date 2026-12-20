import ProtogaLattice.Proofs.History.Checkpoint.Ideal.Bounds
import ProtogaLattice.Proofs.History.Checkpoint.Replay.Pair.Presence

/-! # The byte certificate at a shared first permutation query -/

namespace ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte
open Protocols.IVC AdaptiveFoldGame HistoryFoldCollision HistoryAdaptiveFork.ChosenFile
  CheckpointPermutation CheckpointFinalBlock CheckpointBlockExposure CheckpointBlockChronology
  CheckpointBlockMatch CheckpointBlockVisit CheckpointBlockFamily CheckpointBlockLeaf
  CheckpointBlockWork CheckpointNestedBlock CheckpointSelectedCharge
  _root_.OracleComp _root_.OracleSpec RoK.SelectedCheckpoint Finset Fintype
open CheckpointBlockChosen (World Producer checkedProgram escape report)
open scoped Classical BigOperators
attribute [local instance] Circuit.fact_nonSquare_v1
attribute [local irreducible] paths fieldChallenges Params.nega64ChallengeSet
local notation "Q" => Params.v1Modulus

variable (a : Application) (seed : List UInt8) (A : Producer a seed) (p q : World) (r t : Submission a seed)

noncomputable def environment : Environment := ⟨leafOracle a seed p,p⟩

theorem original_result :
    result A (environment a seed p) = evalWithAnswerFn (CheckpointPermutation.answers p)
      (simulateQ (lower a seed) (verified a seed A)) := by
  apply Option.ext
  intro y
  refine Iff.trans ?_ (verified_row a seed p A y).symm
  change Returned a seed (environment a seed p) A y ↔ _
  rw [returned,byte_value,← verifies,(mixed a seed p A).1]
  rfl

theorem forward_result :
    (forward (checkedProgram a seed A)).run (RoK.PermQuery.answer p) = result A (environment a seed p) := by
  rw [original_result,checkedProgram,forward_run,guard_value]

theorem decoded_final (f : File a seed) :
    finalValue (environment a seed p) (HistoryAdaptiveFork.checkpoint a seed f) =
      RqC.toRq (CheckpointFinalEntry.decode (finalWords (fileOutput a seed p f))) := by
  have e := (CheckpointFinalEntry.value a seed (leafOracle a seed p) f).symm.trans (file_challenges p a seed f).2
  have h := congrArg RqC.toRq e
  simp only [finalValue,environment,fileOutput,finalInput,leafOracle] at h ⊢
  exact h

theorem from_site (s : Site Block (Option (Submission a seed))) (p₀ : Completion s.before)
    (one : evalWithAnswerFn (CheckpointPermutation.answers p₀.val) (simulateQ (lower a seed) (verified a seed A)) = some r)
    (clean : Clean a seed (guardedRun a seed A) p₀.val)
    (site : (inspect (finalInput a seed r.1 p₀.val) (forward (guardedRun a seed A)) []).run
      (RoK.PermQuery.answer p₀.val) = .found s)
    (fresh : finalInput a seed r.1 p₀.val ∉ s.before.map Prod.fst)
    (room : s.before.length < Q^5) (m : ℕ)
    (xs : Retry.Tape (UnusedWords (key (finalInput a seed r.1 p₀.val) s.before p₀) s.before) m)
    (hit : CheckpointBlockChosen.attempt p₀ fresh room (report a seed (finalInput a seed r.1 p₀.val)
      s.next s.before) m xs = some (q,t)) :
    Valid A ⟨environment a seed p₀.val,environment a seed q,r,t⟩ := by
  obtain ⟨two,_,agree,same,alpha,diff⟩ :=
    CheckpointBlockOpening.attempt_match a seed A r s p₀ one clean site fresh room m xs q t hit
  obtain ⟨got,ok⟩ := (verified_row a seed p₀.val A r).mp one
  obtain ⟨s',found,_,_,logged,_,_⟩ := accepted_history a seed p₀.val A r got ok clean
  have eq : s' = s := Result.found.inj (found.symm.trans site)
  subst s'
  refine ⟨(original_result a seed A p₀.val).trans one,(original_result a seed A q).trans two,same,?_,?_⟩
  · intro tr n mem ne
    have e := CheckpointBlockPrior.scheduled_equal a seed r.1 p₀.val q tr n mem
      (fun b hb => agree b (logged b hb)) alpha
    simp only [CheckpointFinalFork.replace,CheckpointEntryRetry.replaceEntry,ite_eq_right ne] at e
    exact e.symm
  · change finalValue (environment a seed p₀.val) (HistoryAdaptiveFork.checkpoint a seed r.1) ≠
      finalValue (environment a seed q) (HistoryAdaptiveFork.checkpoint a seed r.1)
    rw [decoded_final,same,decoded_final]
    exact fun h => diff (RqC.toRq_injective h)

end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte
