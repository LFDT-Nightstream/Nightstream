import ProtogaLattice.Proofs.History.Checkpoint.Replay.Round.Extraction

/-! # A predecessor opening from the joint initial challenge test -/

namespace ProtogaLattice.Exec.IVC.CheckpointRealInitial
open CheckpointPairValidity CheckpointPredecessor CheckpointRoundCausal
open AdaptiveFoldGame HistoryAdaptiveFork.ChosenFile HistoryAddressResume HistoryByteSubmission CheckpointSupport CheckpointNestedPair
  HistoryFoldCollision HistoryJointOracle CheckpointTrueRound Math Protocols Relations InteractiveGame OracleComp
open scoped Matrix
attribute [local instance] Circuit.fact_nonSquare_v1
attribute [local irreducible] Params.nega64ChallengeSet
variable (a : Application) (seed : List UInt8)

theorem valid_opening (H G : Oracle) (r s : Submission a seed)
    (hr : evalWithAnswerFn (answer H) (check a seed r) = true)
    (hs : evalWithAnswerFn (answer G) (check a seed s) = true)
    (key : HistoryReplayGammaLimit.address a seed r.1 = HistoryReplayGammaLimit.address a seed s.1)
    (ne : (CheckpointLeaf.read a seed H r).1 ≠ (CheckpointLeaf.read a seed G s).1)
    (valid : Valid a seed r.1 (candidate (CheckpointLeaf.read a seed H r) (CheckpointLeaf.read a seed G s))) :
    CheckpointTerminalRows.DigestCollision a seed r.1 s.1 ∨
      r.1.Extracted (a.relation seed) (asOpening (candidate (CheckpointLeaf.read a seed H r) (CheckpointLeaf.read a seed G s))) := by
  let m := CheckpointLeaf.read a seed G s
  have inputs := CheckpointGammaFork.same_inputs a seed r.1 s.1 key
    (CheckpointTreeRows.depth a seed H r hr) (CheckpointTreeRows.depth a seed G s hs)
  by_cases running : r.1.running = s.1.running
  swap
  · exact Or.inl ⟨running,inputs.2.2⟩
  right
  have bl := CheckpointLeaf.bounded a seed H r hr
  have bm := CheckpointLeaf.bounded a seed G s hs
  have boundm : Bounded a seed r.1 m := ⟨bm.1,by rw [running,inputs.2.1]; exact bm.2.1,bm.2.2⟩
  obtain ⟨op0,op1⟩ := interpolate_open _ (Params.nega64ChallengeSet.isUnit_sub _ bl.1 _ boundm.1 ne) bl.2.1 boundm.2.1
  exact extracted_of_openings a seed H r m hr valid op0 op1

open AdaptiveFoldGame HistoryAdaptiveFork.ChosenFile HistoryFoldCollision HistoryCheckpointBytes
  CheckpointPermutation CheckpointFinalBlock CheckpointBlockLeaf CheckpointRoundCausal
  CheckpointPredecessor CheckpointJointSum CheckpointKernelCheck CheckpointValueMix
  HistoryAddressResume CheckpointSupport Math Protocols OracleComp OracleSpec CheckpointBlockChosen
  CheckpointEndRead CheckpointTrueRound HistoryJointOracle CheckpointValueAddress
  CheckpointBlockExposure CheckpointAlphaBlock CheckpointNestedBlock CheckpointEightProgram
  CheckpointLambdaPoly RoK.SelectedCheckpoint RoK.PermQuery CheckpointBlockWork CheckpointFourExperiment
open CheckpointLambdaPair
open CheckpointGamma (E)

noncomputable def residual (f : File a seed) (uv : WitnessPair) (α : Fin 25 → E) (β : Fin 6 → E) (γ : E) : E :=
  evaluated (freshRange a seed uv) α + γ * evaluated (CheckpointPairValidity.freshCCS a seed f uv) α +
    γ^2 * evaluated (CheckpointPairValidity.running a seed f uv) β

def jointSafe (f : File a seed) (uv : WitnessPair) (α : Fin 25 → E) (β : Fin 6 → E) (γ : E) : Prop :=
  Valid a seed f uv ∨ residual a seed f uv α β γ ≠ 0

theorem jointSafe_eq (f g : File a seed) (uv : WitnessPair) (α : Fin 25 → E) (β : Fin 6 → E) (γ : E)
    (st : fileStatement a seed f = fileStatement a seed g) : jointSafe a seed f uv α β γ ↔ jointSafe a seed g uv α β γ := by
  have state : f.fresh.2 = g.fresh.2 := congrArg (fun s => s.state) st
  have run : f.running = g.running := congrArg (fun s => s.acc) st
  have ccs : CheckpointPairValidity.freshCCS a seed f uv = CheckpointPairValidity.freshCCS a seed g uv := by
    funext i; simp only [CheckpointPairValidity.freshCCS,state]
  have acc : CheckpointPairValidity.running a seed f uv = CheckpointPairValidity.running a seed g uv := by
    funext i; simp only [CheckpointPairValidity.running,run]
  simp only [jointSafe,Valid,residual,ccs,acc,state,run]

theorem opening_from_valid (A : Producer a seed) (slack n m k : ℕ)
    (inner : Retry.Tape (Coin slack) n) (middle : Retry.Tape (Coin slack) m)
    (sigma : Retry.Tape (Coin slack) k) (p : World) (t : Eight a seed)
    (hit : CheckpointEightProgram.run a seed A slack n m k inner middle sigma p = some t)
    (valid : Valid a seed t.1.1.1.1 (opening a seed p t)) :
    CheckpointTerminalRows.DigestCollision a seed t.1.1.1.1 t.1.1.2.2.1 ∨
      t.1.1.1.1.Extracted (a.relation seed) (asOpening (opening a seed p t)) := by
  have child := original_child a seed A slack n m k inner middle sigma p t hit
  have ok := CheckpointFourExperiment.original_evidence a seed A slack n m inner middle p
    t.1.1.1 t.1.1.2.2 t.1.2.2.1 t.1.2.2.2.2 t.1.1.2.1 t.1.2.1 t.1.2.2.2.1 child
  have checked (i : Fin 4) := verified_check a seed (worlds a seed p t false i) A (records a seed t false i) (ok.2.2.1 i)
  have vk := (CheckpointRingCausal.compatible a seed .sigma _ _ (ok.2.2.2.1 1)).1
  have key := (CheckpointRound.compatible a seed _ _ 24 (CheckpointValueAddress.compatible a seed _ _ vk).1).1
  exact valid_opening a seed (leafOracle a seed p) (leafOracle a seed t.1.1.2.1) t.1.1.1 t.1.1.2.2 (checked 0) (checked 1) key.symm ok.2.2.2.2 valid

theorem joint_opening (p q : World) (l r : Eight a seed) (A : Producer a seed)
    (slack n m k : ℕ) (inner : Retry.Tape (Coin slack) n) (middle : Retry.Tape (Coin slack) m) (sigma : Retry.Tape (Coin slack) k)
    (left : CheckpointEightProgram.run a seed A slack n m k inner middle sigma p = some l)
    (right : CheckpointEightProgram.run a seed A slack n m k inner middle sigma q = some r)
    (key : HistoryReplayGammaLimit.address a seed l.1.1.1.1 = HistoryReplayGammaLimit.address a seed r.1.1.1.1)
    (sum : start a seed (leafOracle a seed p) l.1.1.1.1 = RoK.cubeSum
      (CheckpointRealRound.recoveredTarget a seed (leafOracle a seed p) l.1.1.1.1 (opening a seed p l)))
    (safe : let c := ch a seed (leafOracle a seed p) l.1.1.1.1
      jointSafe a seed r.1.1.1.1 (opening a seed q r) c.α c.βlo c.γ) :
    CheckpointLambdaPair.Break a seed (fun b : Bool => if b then q else p) (fun b : Bool => if b then r else l) ∨
      l.1.1.1.1.Extracted (a.relation seed) (asOpening (opening a seed p l)) := by
  rcases shared_at_gamma a seed (fun b : Bool => if b then q else p) (fun b : Bool => if b then r else l) A slack n m k
      (fun _ => inner) (fun _ => middle) (fun _ => sigma) (fun b => by cases b <;> first | exact left | exact right)
      key with br | ⟨w,st,_⟩
  · exact Or.inl br
  let c := ch a seed (leafOracle a seed p) l.1.1.1.1
  change opening a seed p l = opening a seed q r at w
  change jointSafe a seed r.1.1.1.1 _ c.α c.βlo c.γ at safe
  rw [← w, ← jointSafe_eq a seed l.1.1.1.1 r.1.1.1.1 _ _ _ _ st] at safe
  rcases safe with valid | nz
  · rcases opening_from_valid a seed A slack n m k inner middle sigma p l left valid with collision | op
    · exact Or.inl (Or.inl ⟨(false,false,0),(false,false,1),collision⟩)
    · exact Or.inr op
  · exact (nz ((cube_sum_residual a seed _ _ _).mp sum)).elim

open CheckpointLambdaProgram

def ExtractedOrBreak (p : World) (root : Sixteen a seed) (alts : Fin 25 → World × Sixteen a seed)
    (q : World) (alt : Eight a seed) : Prop :=
    CheckpointLambdaPair.Break a seed (fun b : Bool => if b then root.2.1 else p)
      (fun b : Bool => if b then root.2.2 else root.1) ∨
    (∃ j : Fin 25, CheckpointLambdaPair.Break a seed (fun b : Bool => if b then (alts j).1 else p)
        (fun b : Bool => (if b then (alts j).2 else root).1)) ∨
    CheckpointLambdaPair.Break a seed (fun b : Bool => if b then q else p) (fun b : Bool => if b then alt else root.1) ∨
    root.1.1.1.1.1.Extracted (a.relation seed) (asOpening (opening a seed p root.1))

theorem probed_opening (A : Producer a seed) (slack n m k u z : ℕ)
    (inner : Retry.Tape (Coin slack) n) (middle : Retry.Tape (Coin slack) m)
    (sigma : Retry.Tape (Coin slack) k) (lambda : Retry.Tape (CheckpointLambdaTrial.Coin slack) u)
    (rounds : Retry.Tape (CheckpointLambdaTrial.Coin slack) z) (p : World) (root : Sixteen a seed)
    (alts : Fin 25 → World × Sixteen a seed)
    (hit : (CheckpointAllRounds.run a seed A (CheckpointLambdaProgram.run a seed A slack n m k u inner middle sigma lambda)
      z slack rounds p).1 = some (root,alts))
    (q : World) (alt : Eight a seed)
    (right : CheckpointEightProgram.run a seed A slack n m k inner middle sigma q = some alt)
    (key : HistoryReplayGammaLimit.address a seed root.1.1.1.1.1 = HistoryReplayGammaLimit.address a seed alt.1.1.1.1)
    (safe : let c := ch a seed (leafOracle a seed p) root.1.1.1.1.1
      jointSafe a seed alt.1.1.1.1 (opening a seed q alt) c.α c.βlo c.γ) :
    ExtractedOrBreak a seed p root alts q alt := by
  let child := CheckpointLambdaProgram.run a seed A slack n m k u inner middle sigma lambda
  have orig := (CheckpointAllRounds.run_result a seed A child z slack rounds p root alts hit).1
  have eight := CheckpointRealRound.child_run a seed A slack n m k u inner middle sigma lambda p root orig
  rcases CheckpointRoundExtraction.original_sum a seed A slack n m k u z inner middle sigma lambda rounds p root alts hit with br | br | sum
  · exact Or.inl br
  · exact Or.inr (Or.inl br)
  · exact Or.inr (Or.inr (joint_opening a seed p q root.1 alt A slack n m k inner middle sigma eight right key sum.1 safe))

end ProtogaLattice.Exec.IVC.CheckpointRealInitial
