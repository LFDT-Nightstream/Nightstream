import ProtogaLattice.Proofs.History.Checkpoint.Ideal.PairCharge

/-! # Changing unread final-challenge coins preserves the retained pair -/

namespace ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Lazy
open Protocols.IVC AdaptiveFoldGame HistoryFoldCollision HistoryAdaptiveFork.ChosenFile
  CheckpointPermutation CheckpointFinalBlock CheckpointBlockExposure CheckpointBlockChronology
  CheckpointBlockMatch CheckpointBlockFamily CheckpointBlockLeaf
  CheckpointBlockWork CheckpointNestedBlock CheckpointSelectedCharge
  _root_.OracleComp _root_.OracleSpec RoK.SelectedCheckpoint Finset Fintype
open CheckpointBlockChosen (World Producer checkedProgram escape report)
open scoped Classical BigOperators
attribute [local instance] Circuit.fact_nonSquare_v1
attribute [local irreducible] paths fieldChallenges Params.nega64ChallengeSet
local notation "Q" => Params.v1Modulus
open CheckpointFullOutput CheckpointPairFuel
open CheckpointBlockSampling
open CheckpointBlockChosen (cached cached_search attemptRun)

def splice {X : Type} : (n : ℕ) → Retry.Tape X n → Retry.Tape X n → ℕ → Retry.Tape X n
  | 0,_,_,_ => ()
  | _+1,_,fill,0 => fill
  | n+1,(x,t),(_,s),k+1 => (x,splice n t s k)

theorem search_splice {X : Type} (accept : X → Bool) (n : ℕ) (t fill : Retry.Tape X n) :
    Retry.search accept n (splice n t fill (Retry.search accept n t).2) = Retry.search accept n t := by
  induction n with
  | zero => rfl
  | succ n ih =>
    obtain ⟨x,t⟩ := t
    obtain ⟨y,s⟩ := fill
    cases h : accept x <;> simp [Retry.search,h,splice,ih]

theorem map_splice {X Y : Type} (f : X → Y) (n : ℕ) (t fill : Retry.Tape X n) (k : ℕ) :
    mapTape f n (splice n t fill k) = splice n (mapTape f n t) (mapTape f n fill) k := by
  induction n generalizing k with
  | zero => rfl
  | succ n ih =>
    obtain ⟨x,t⟩ := t
    obtain ⟨y,s⟩ := fill
    cases k <;> simp [mapTape,splice,ih] <;> rfl

theorem cast_splice {X Y : Type} (eq : X = Y) (n : ℕ) (t fill : Retry.Tape X n) (k : ℕ) :
    cast (congrArg (fun Z => Retry.Tape Z n) eq) (splice n t fill k) =
      splice n (cast (congrArg (fun Z => Retry.Tape Z n) eq) t)
        (cast (congrArg (fun Z => Retry.Tape Z n) eq) fill) k := by
  subst Y
  rfl

theorem cached_splice {X α : Type} (next : X → World) (read : World → Option α) (bad : X → Bool)
    (n : ℕ) (t fill : Retry.Tape X n) :
    cached next read bad n (splice n t fill (cached next read bad n t).2) = cached next read bad n t := by
  simp only [cached_search,search_splice]

theorem trial_splice {α : Type} {x : Block} {h : Hist Block} (p : Completion h)
    (fresh : x ∉ h.map Prod.fst) (room : h.length < Q^5) (read : World → Option α)
    (slack m : ℕ) (t fill : Bits slack m) :
    CheckpointNestedBlock.trial p fresh room read slack m
      (splice m t fill (CheckpointNestedBlock.trial p fresh room read slack m t).2) =
      CheckpointNestedBlock.trial p fresh room read slack m t := by
  have eq : Coin slack = CheckpointBlockSampling.BitTrial (CheckpointBlockVisit.key x h p) h
      (padding (CheckpointBlockVisit.key x h p) h slack) := by
    rw [CheckpointBlockSampling.BitTrial,width_eq _ _ room]
  have step (k : ℕ) : coinsEquiv (CheckpointBlockVisit.key x h p) h room slack m (splice m t fill k) =
      splice m (coinsEquiv (CheckpointBlockVisit.key x h p) h room slack m t)
        (coinsEquiv (CheckpointBlockVisit.key x h p) h room slack m fill) k := cast_splice eq m t fill k
  unfold CheckpointNestedBlock.trial
  dsimp only
  rw [step,map_splice]
  exact cached_splice ..

variable (a : Application) (seed : List UInt8) (A : Producer a seed) (slack m : ℕ)
local notation "F" => CheckpointPhysicalPair.counted a seed A slack m

theorem counted_splice (p : World) (t fill : Bits slack m) :
    F (splice m t fill (F t p).2) p = F t p := by
  unfold CheckpointPhysicalPair.counted
  dsimp only
  split
  · rfl
  next =>
    split <;> try rfl
    next s found =>
      simp only [found]
      split
      next live => simp only [CheckpointPhysicalPair.resume,trial_splice]
      next => rfl

theorem retained_splice (i : Sample slack m) (fill : Bits slack m) :
    retained a seed A slack m (i.1,splice m i.2 fill (pairDraws a seed A slack m i)) =
      retained a seed A slack m i := by
  simp only [retained,suppliedPair,replayWorld,pairDraws,counted_splice]

end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Lazy
