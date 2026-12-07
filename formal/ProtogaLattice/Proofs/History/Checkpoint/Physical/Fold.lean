import ProtogaLattice.Proofs.History.Checkpoint.Replay.Initial.Evidence
import ProtogaLattice.Proofs.History.Checkpoint.Replay.Initial.Trial

/-! # The predecessor extractor on one accepted fold in a physical permutation -/

namespace ProtogaLattice.Exec.IVC.CheckpointPhysicalFold
open CheckpointNestedBlock
variable {R V W : Type}

def attach (root : Option R) (trial : Unit → Option (V × W) × ℕ) : Option (R × W) × ℕ :=
  match root with
  | none => (none,0)
  | some r =>
    let (alt,cost) := trial ()
    (alt.map (fun pair => (r,pair.2)),cost)

theorem attach_result (root : Option R) (trial : Unit → Option (V × W) × ℕ) (r : R) (w : W)
    (hit : (attach root trial).1 = some (r,w)) :
    root = some r ∧ ∃ v, (trial ()).1 = some (v,w) := by
  cases first : root with
  | none => simp [attach,first] at hit
  | some t =>
    rcases alt : (trial ()).1 with _ | ⟨v,u⟩ <;> simp [attach,first,alt] at hit
    exact ⟨congrArg some hit.1,⟨v,by rw [← hit.2]⟩⟩

theorem attach_loss (root : Option R) (trial : Unit → Option (V × W) × ℕ) (base : Option V)
    (one : root.isSome → base.isSome) (two : (trial ()).1.isSome → base.isSome) :
    win root - win (attach root trial).1 ≤ win base - win (trial ()).1 := by
  cases root <;> cases t : (trial ()).1 <;> cases base <;> simp_all [attach,win]

theorem attach_work (root : Option R) (trial : Unit → Option (V × W) × ℕ) :
    (attach root trial).2 ≤ (trial ()).2 := by cases root <;> simp [attach]


open AdaptiveFoldGame HistoryAdaptiveFork.ChosenFile CheckpointBlockChosen CheckpointBlockExposure CheckpointPermutation
  CheckpointFinalBlock CheckpointEightProgram CheckpointLambdaProgram CheckpointRealInitial
variable (a : Application) (seed : List UInt8) (A : Producer a seed) (slack n m k u z cap : ℕ)
  (inner : Retry.Tape (Coin slack) n) (middle : Retry.Tape (Coin slack) m)
  (sigma : Retry.Tape (Coin slack) k) (lambda : Retry.Tape (CheckpointLambdaTrial.Coin slack) u)
  (rounds : Retry.Tape (CheckpointLambdaTrial.Coin slack) z) (bits : Retry.Tape (CheckpointWalkTrial.Coin slack) cap) (p : World)

local notation "eight" => CheckpointEightProgram.run a seed A slack n m k inner middle sigma
local notation "sixteen" => CheckpointLambdaProgram.run a seed A slack n m k u inner middle sigma lambda
local notation "collection" => CheckpointAllRounds.run a seed A sixteen z slack rounds p
local notation "probe" => CheckpointInitialTrial.counted a seed A eight cap slack bits p

noncomputable def run := attach collection.1 (fun () => probe)

theorem run_result (root : Sixteen a seed) (alts : CheckpointAllRounds.Alternates a seed)
    (q : World) (alt : Eight a seed)
    (hit : (run a seed A slack n m k u z cap inner middle sigma lambda rounds bits p).1 =
      some ((root,alts),q,alt)) : ExtractedOrBreak a seed p root alts q alt := by
  obtain ⟨col,l,trial⟩ := attach_result collection.1 (fun () => probe) (root,alts) (q,alt) hit
  have orig := (CheckpointAllRounds.run_result a seed A sixteen z slack rounds p root alts col).1
  have left := CheckpointRealRound.child_run a seed A slack n m k u inner middle sigma lambda p root orig
  obtain ⟨checked,right,s,found,agree,same,safe⟩ := CheckpointInitialTrial.run_result a seed A eight cap slack bits p l q alt trial
  obtain rfl : l = root.1 := Option.some.inj (checked.symm.trans left)
  exact CheckpointInitialEvidence.physical_opening a seed A slack n m k u z inner middle sigma lambda rounds p
    root alts col q alt right s found agree same safe

theorem additional_loss :
    win collection.1 - win (run a seed A slack n m k u z cap inner middle sigma lambda rounds bits p).1 ≤
      win (eight p) - win probe.1 := by
  apply attach_loss
  · intro ok
    obtain ⟨⟨root,alts⟩,hit⟩ := Option.isSome_iff_exists.mp ok
    have orig := (CheckpointAllRounds.run_result a seed A sixteen z slack rounds p root alts hit).1
    exact Option.isSome_iff_exists.mpr ⟨_,CheckpointRealRound.child_run a seed A slack n m k u inner middle sigma lambda p root orig⟩
  · intro ok
    obtain ⟨⟨l,q,r⟩,hit⟩ := Option.isSome_iff_exists.mp ok
    exact Option.isSome_iff_exists.mpr ⟨_,(CheckpointInitialTrial.run_result a seed A eight cap slack bits p l q r hit).1⟩

theorem additional_work_eq :
    (run a seed A slack n m k u z cap inner middle sigma lambda rounds bits p).2 =
      if collection.1.isSome then probe.2 else 0 := by
  unfold run
  cases collection.1 <;> rfl

theorem additional_work :
    (run a seed A slack n m k u z cap inner middle sigma lambda rounds bits p).2 ≤ probe.2 :=
  attach_work collection.1 (fun () => probe)

end ProtogaLattice.Exec.IVC.CheckpointPhysicalFold
