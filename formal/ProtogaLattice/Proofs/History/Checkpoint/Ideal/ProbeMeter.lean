import ProtogaLattice.Proofs.History.Checkpoint.Ideal.Meter
import ProtogaLattice.Proofs.History.Checkpoint.Replay.Pair.Program

/-! # Charging one coin when a final challenge probe starts -/

namespace ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Lazy.Plan
open AdaptiveFoldGame HistoryAdaptiveFork.ChosenFile CheckpointFullOutput Finset Fintype
open scoped BigOperators
open CheckpointPairOracle CheckpointPermutation CheckpointBlockSampling CheckpointBlockChosen

variable {S α β : Type}

def map (f : α → β) : Plan S α → Plan S β
  | .pure x => .pure (f x)
  | .ask x next => .ask x fun y => map f (next y)
  | .retry next => .retry fun u => map f (next u)

theorem erase_map (f : α → β) (P : Plan S α) : (map f P).erase = f <$> P.erase := by
  induction P with
  | pure => rfl
  | ask x next ih => exact congrArg (RoK.OracleComp.query x) (funext ih)
  | retry next ih => exact ih ()

theorem retries_map (p : Equiv.Perm S) (f : α → β) (P : Plan S α) :
    (map f P).retries p = P.retries p := by
  induction P with
  | pure => rfl
  | ask x next ih => exact ih (p x)
  | retry next ih => exact congrArg Nat.succ (ih ())

variable (decode : S → α) (probe : α → Calls (Option β))

def probes : (m : ℕ) → Retry.Tape S m → Plan Block (Option β)
  | 0,_ => .pure none
  | n+1,t => .retry fun _ =>
    thenDo (probe (decode t.1)) fun
      | some v => .pure (some v)
      | none => probes n t.2

theorem erase_probes (m : ℕ) (bits : Retry.Tape S m) :
    (probes decode probe m bits).erase =
      CheckpointPairOracle.first probe m (mapTape decode m bits) := by
  induction m with
  | zero => rfl
  | succ n ih =>
    obtain ⟨x,xs⟩ := bits
    erw [probes.eq_def,erase,erase_then,mapTape,CheckpointPairOracle.first]
    apply congrArg (RoK.OracleComp.bind (probe (decode x)))
    funext v
    cases v with
    | none => exact ih xs
    | some => rfl

theorem retries_probes (p : World) (test : α → Bool)
    (same : ∀ y, ((probe y).run p).isSome = test y)
    (m : ℕ) (bits : Retry.Tape S m) :
    (probes decode probe m bits).retries p =
      (Retry.search test m (mapTape decode m bits)).2 := by
  induction m with
  | zero => rfl
  | succ n ih =>
    obtain ⟨x,xs⟩ := bits
    erw [probes.eq_def,retries,retries_then,mapTape,Retry.search,← same]
    dsimp only
    cases (probe (decode x)).run p with
    | none => exact congrArg Nat.succ (ih xs)
    | some => rfl

end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Lazy.Plan
