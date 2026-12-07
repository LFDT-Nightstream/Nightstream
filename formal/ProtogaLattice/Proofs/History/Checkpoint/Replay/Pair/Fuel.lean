import ProtogaLattice.Proofs.History.Checkpoint.Replay.Pair.Opening
import ProtogaLattice.Proofs.History.Checkpoint.Replay.Pair.Calls

/-! # A hard query limit for composing the forward predecessor extractor -/

namespace ProtogaLattice.Exec.IVC.CheckpointPairFuel
open CheckpointPermutation CheckpointBlockWork OracleComp OracleSpec
variable {T F V : Type}

def cutoff : ℕ → RoK.OracleComp T F (Option V) → RoK.OracleComp T F (Option V)
  | _, .pure v => .pure v
  | 0, .query _ _ => .pure none
  | n+1, .query x k => .query x fun v => cutoff n (k v)

theorem cutoff_bound (n : ℕ) (c : RoK.OracleComp T F (Option V)) : (cutoff n c).QueryBound n := by
  induction n generalizing c with
  | zero => cases c <;> exact .pure _ _
  | succ n ih => cases c with
    | pure v => exact .pure _ _
    | query x k => exact .query fun v => ih (k v)

theorem cutoff_value (P : T → F) (n : ℕ) (c : RoK.OracleComp T F (Option V)) (fits : (c.trace P).length ≤ n) :
    (cutoff n c).run P = c.run P := by
  induction n generalizing c with
  | zero =>
    cases c with
    | pure => rfl
    | query => simp [RoK.OracleComp.trace] at fits
  | succ n ih =>
    cases c with
    | pure => rfl
    | query x k => exact ih (k (P x)) (Nat.le_of_succ_le_succ fits)

theorem embed_bound {c : RoK.OracleComp Block Block V} {n : ℕ} (h : c.QueryBound n) :
    MixedBound (simulateQ direct (lift c)) n := by
  induction h with
  | pure v n =>
    simp only [lift,simulateQ_pure,MixedBound]
    simp
  | @query x k n _ ih =>
    simp only [lift,simulateQ_bind,simulateQ_spec_query]
    apply (isQueryBound_query_bind_iff ..).mpr
    exact ⟨by change 1 ≤ n+1; omega,fun v => by simpa only [MixedBound,callBound,Nat.add_sub_cancel] using ih v⟩


open AdaptiveFoldGame HistoryAdaptiveFork.ChosenFile CheckpointBlockChosen CheckpointBlockExposure CheckpointNestedBlock

def limit (N n : ℕ) := 3*N+1+n*(2*N)

variable (a : Application) (seed : List UInt8) (A : Producer a seed) (N slack n : ℕ)
  (inner : Retry.Tape (Coin slack) n)

noncomputable def program := cutoff (limit N n) (CheckpointPairOpening.program a seed A slack n inner)

theorem bounded : (program a seed A N slack n inner).QueryBound (limit N n) :=
  cutoff_bound ..

theorem mixed_bound : MixedBound (simulateQ direct (lift (program a seed A N slack n inner))) (limit N n) :=
  embed_bound (bounded ..)

theorem value (p : World) (budget : MixedBound (guard a seed (verified a seed A)) N) :
    (program a seed A N slack n inner).run p = (CheckpointPhysicalPair.run a seed A slack n inner p).1 := by
  rw [program,cutoff_value,CheckpointPairOpening.value]
  rw [CheckpointPairOpening.trace]
  exact CheckpointPairCalls.run_bound a seed A N p slack n inner budget

end ProtogaLattice.Exec.IVC.CheckpointPairFuel
