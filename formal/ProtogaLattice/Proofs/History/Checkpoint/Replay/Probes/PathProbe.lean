import ProtogaLattice.Proofs.History.Checkpoint.Replay.Raw.Retry
import ProtogaLattice.Proofs.History.Checkpoint.Final.Fork

/-! # Checking a replayed prover witness against the original fold file -/

namespace ProtogaLattice.Exec.IVC.CheckpointPathProbe

open AdaptiveFoldGame HistoryFoldCollision HistoryAdaptiveFork.ChosenFile HistoryByteSubmission
  HistoryAddressResume HistoryJointOracle HistoryCheckpointBytes InteractiveGame OracleComp
attribute [local instance] Circuit.fact_nonSquare_v1
attribute [local irreducible] paths
set_option maxRecDepth 4000

variable (a : Application) (seed : List UInt8) (A : Submitter a seed) (b : HistoryRawPath.Blocks) (f : File a seed)

noncomputable def probe (y : ↥paths) : Option Leaf := do
  let H := HistoryRawRetry.replyOracle a seed f b y.val
  let r ← evalWithAnswerFn (answer H) A
  if evalWithAnswerFn (answer H) (check a seed (f,r.2)) then
    some (y.val.2.2.2,fun i => RqC.toRq (r.2 i)) else none

theorem checked (y : ↥paths) (l : Leaf) (hit : probe a seed A b f y = some l) :
    let pr := HistoryRawRetry.plan a seed b A f
    Retry.acceptsPath a seed f pr y = true ∧ l = (y.val.2.2.2,Protocols.stepOut1 pr y.val) := by
  classical
  intro pr
  let H := HistoryRawRetry.replyOracle a seed f b y.val
  cases raw : evalWithAnswerFn (answer H) A with
  | none =>
    change ((evalWithAnswerFn (answer H) A).bind _) = some l at hit
    rw [raw] at hit
    contradiction
  | some r =>
    change ((evalWithAnswerFn (answer H) A).bind _) = some l at hit
    rw [raw,Option.bind_some] at hit
    split at hit
    · rename_i valid
      cases Option.some.inj hit
      have w : HistoryRawRetry.witness a seed f b A y.val = r.2 := by
        simp only [HistoryRawRetry.witness,witnessProgram,evalWithAnswerFn_map,show HistoryRawRetry.replyOracle a seed f b y.val = H from rfl,raw]
        rfl
      have ok := (HistoryRawRetry.check_fixed a seed f b y r.2).1 ((checked_row a seed H _).1 valid)
      rw [← w] at ok
      have pass := (HistoryCausalFile.accepts_iff a seed f _ y.val y.property).1 ok
      refine ⟨decide_eq_true pass.2,?_⟩
      change (_,fun i => RqC.toRq (r.2 i)) = (_,fun i => RqC.toRq (HistoryRawRetry.witness a seed f b A y.val i))
      rw [w]
    · cases hit

theorem reselected (y : ↥paths) (cap : f.folds < 64) (hit : HistoryRawRetry.replayMatches a seed f b A y = true) :
    (probe a seed A b f y).isSome := by
  classical
  let H := HistoryRawRetry.replyOracle a seed f b y.val
  change (evalWithAnswerFn (answer H) (HistoryJointOracle.checked a seed A)).any _ = true at hit
  cases raw : evalWithAnswerFn (answer H) (HistoryJointOracle.checked a seed A) with
  | none => simp [raw] at hit
  | some r =>
    rw [raw,Option.any_some,decide_eq_true_eq] at hit
    obtain ⟨got,valid⟩ := (returned a seed H A r).mp raw
    have good := (same_verification a seed f hit.1.symm cap _ r.2 valid).resolve_right (fun ne => ne.1 hit.2.symm)
    have yes := (checked_row a seed H (f,r.2)).2 good
    simp [probe,show HistoryRawRetry.replyOracle a seed f b y.val = H from rfl,got,yes]

def firstValue {S V : Type} (probe : S → Option V) : (m : ℕ) → Retry.Tape S m → Option V × ℕ
  | 0,_ => (none,0)
  | n+1,(x,xs) =>
    match probe x with
    | some l => (some l,1)
    | none => let (out,calls) := firstValue probe n xs; (out,calls+1)

theorem firstValue_eq {S V : Type} (probe : S → Option V) (leaf : S → V)
    (read : ∀ x l, probe x = some l → l = leaf x) (m : ℕ) (xs : Retry.Tape S m) :
    let found := Retry.search (fun x => (probe x).isSome) m xs
    firstValue probe m xs = (found.1.map leaf,found.2) := by
  induction m with
  | zero => rfl
  | succ n ih =>
    obtain ⟨x,xs⟩ := xs
    cases h : probe x with
    | none => simp [firstValue,Retry.search,h,ih]
    | some l => simp [firstValue,Retry.search,h,read x l h]

end ProtogaLattice.Exec.IVC.CheckpointPathProbe
