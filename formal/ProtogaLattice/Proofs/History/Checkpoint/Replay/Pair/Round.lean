import ProtogaLattice.Proofs.History.Checkpoint.Replay.Pair.Agreement
import ProtogaLattice.Proofs.History.Checkpoint.Replay.Full.Trial
import ProtogaLattice.Proofs.History.Checkpoint.Replay.Initial.Round
import ProtogaLattice.Proofs.History.Checkpoint.Replay.Deployed.Round
import ProtogaLattice.Proofs.History.Checkpoint.Replay.Round.Uniform
import ProtogaLattice.Proofs.History.Checkpoint.Replay.Round.Block

/-! # Round discrepancies shared by two capped checkpoint pairs -/

namespace ProtogaLattice.Exec.IVC.CheckpointPairRound
open AdaptiveFoldGame HistoryAdaptiveFork.ChosenFile HistoryFoldCollision CheckpointBlockChosen CheckpointBlockVisit
  CheckpointPermutation CheckpointBlockWork CheckpointBlockExposure CheckpointFinalBlock CheckpointBlockFamily
  CheckpointNestedBlock CheckpointPairCertificate CheckpointPairProgram CheckpointBlockLeaf CheckpointReplayResidual
  CheckpointPhysicalReport CheckpointBlockMatch CheckpointReplayCompare CheckpointReplayMatch CheckpointRoundCausal
  CheckpointTrueRound RoK RoK.SelectedCheckpoint

variable (a : Application) (seed : List UInt8) (j : Fin 25) (p q : World) (v u : Reading a seed)

noncomputable abbrev difference (p : World) (v : Reading a seed) :=
  CheckpointRealRound.discrepancy a seed (leafOracle a seed p) v.original.1 (recovered a seed v) j

theorem transfer (A : Producer a seed) (slack n L : ℕ) (left right : Retry.Tape (Coin slack) n)
    (hv : (attemptPair a seed A slack n L left).run p = some v)
    (hu : (attemptPair a seed A slack n L right).run q = some u)
    (cleanP : Clean a seed (guardedRun a seed A) p) (cleanQ : Clean a seed (guardedRun a seed A) q)
    (s : Site Block (Option (Row a seed)))
    (site : (inspect (CheckpointRoundBlock.rawInput a seed j v.original.1 p) (scanProgram a seed A) []).run
      (RoK.PermQuery.answer p) = .found s)
    (agree : RoK.Agrees q s.before)
    (same : CheckpointRoundBlock.rawInput a seed j v.original.1 p = CheckpointRoundBlock.rawInput a seed j u.original.1 q) :
    difference a seed j p v = difference a seed j q u ∨
      ∃ b, report a seed v u = some b ∧ checkBytes a seed b = true := by
  have rawP := (support a seed p A slack n left v (uncapped a seed A slack n L p left v hv)).2.2.2.1
  have rawQ := (support a seed q A slack n right u (uncapped a seed A slack n L q right u hu)).2.2.2.1
  obtain ⟨ops,alpha,beta,gamma,prior,_,st⟩ := CheckpointRoundBlock.matching a seed j A p q _ _ s
    (CheckpointFixedRow.verified_output a seed p A _ rawP) (CheckpointFixedRow.verified_output a seed q A _ rawQ)
    cleanP cleanQ site agree same
  rcases CheckpointPairAgreement.shared a seed p q v u A slack n L left right hv hu cleanP cleanQ st with ⟨st,ws⟩ | win
  case inr => exact Or.inr win
  left
  have run := congrArg (fun z => z.acc) st
  have pub := congrArg (fun z => z.state) st
  have key : CheckpointRound.addr a seed v.original.1 j = CheckpointRound.addr a seed u.original.1 j := by
    rw [CheckpointRoundBlock.at_address,CheckpointRoundBlock.at_address,ops]
  change v.original.1.running = u.original.1.running at run
  change v.original.1.fresh.2 = u.original.1.fresh.2 at pub
  have eqT : CheckpointRealRound.recoveredTarget a seed (leafOracle a seed p) v.original.1 (recovered a seed v) =
      CheckpointRealRound.recoveredTarget a seed (leafOracle a seed q) u.original.1 (recovered a seed u) := by
    simp only [CheckpointRealRound.recoveredTarget,CheckpointTrueRound.target,lane,run,pub,ws]
    rw [alpha,beta,gamma]
  apply congrArg₂ (· - ·) (CheckpointRealRound.common_message a seed _ _ _ _ j key st beta gamma prior)
  rw [eqT]
  apply congrArg ((honest _) j)
  funext i
  exact prior ⟨i.val,by omega⟩ i.isLt


open CheckpointFullOutput Finset Fintype
open scoped BigOperators Classical

noncomputable def unreportedCrossing (A : Producer a seed) (x : Block) (out : Option (Reading a seed)) : ℝ :=
  if ∃ u, out = some u ∧ Clean a seed (guardedRun a seed A) q ∧
    x = CheckpointRoundBlock.rawInput a seed j u.original.1 q ∧ report a seed v u = none ∧
    CheckpointRealRound.Crosses a seed (leafOracle a seed q) u.original.1 (recovered a seed u) j then 1 else 0

theorem crossing_le (A : Producer a seed) (slack n L : ℕ) (left : Retry.Tape (Coin slack) n)
    (hv : (attemptPair a seed A slack n L left).run p = some v)
    (clean : Clean a seed (guardedRun a seed A) p) (s : Site Block (Option (Row a seed)))
    (site : (inspect (CheckpointRoundBlock.rawInput a seed j v.original.1 p) (scanProgram a seed A) []).run
      (RoK.PermQuery.answer p) = .found s)
    (q : World) (agree : RoK.Agrees q s.before) (right : Retry.Tape (Coin slack) n) :
    let x := CheckpointRoundBlock.rawInput a seed j v.original.1 p
    unreportedCrossing a seed j q v A x ((attemptPair a seed A slack n L right).run q) ≤
      if difference a seed j p v ≠ 0 ∧ (difference a seed j p v).eval (CheckpointRoundUniform.scalar (q x)) = 0
      then 1 else 0 := by
  intro x
  unfold unreportedCrossing
  split
  next yes =>
    obtain ⟨u,hu,ok,same,none,cross⟩ := yes
    rcases transfer a seed j p q v u A slack n L left right hv hu clean ok s site agree same with eqn | ⟨_,b,_⟩
    · have val := CheckpointRoundBlock.file_challenge a seed j u.original.1 q
      rw [← same] at val
      change _ = CheckpointRoundUniform.scalar (q x) at val
      change difference a seed j q u ≠ 0 ∧ _ at cross
      have good : difference a seed j p v ≠ 0 ∧ (difference a seed j p v).eval (CheckpointRoundUniform.scalar (q x)) = 0 :=
        ⟨fun h => cross.1 (eqn.symm.trans h),by rw [← val,eqn]; exact cross.2⟩
      exact le_of_eq (ite_eq_left good).symm
    · simp [none] at b
  next => split <;> norm_num

theorem root_mass (h : Hist Block) (N : ℕ) (size : h.length ≤ N) (room : N < Params.v1Modulus^16) :
    let d := difference a seed j p v
    (𝔼 y : Unused h, if d ≠ 0 ∧ d.eval (CheckpointRoundUniform.scalar y.val) = 0 then (1:ℝ) else 0) ≤
      CheckpointRoundUniform.rootLoss N := by
  intro d
  by_cases ne : d = 0
  · simp only [ne,ne_eq,not_true_eq_false,false_and,ite_false,Finset.expect_const_zero]
    unfold CheckpointRoundUniform.rootLoss
    positivity
  · refine le_trans ?_ (CheckpointRoundUniform.unused_root d ne
      (CheckpointRealRound.round_degree a seed (leafOracle a seed p) v.original.1 (recovered a seed v) j) h N size room)
    apply Finset.expect_le_expect
    intro y _
    split
    next yes => rw [ite_eq_left yes.2]
    next => split <;> norm_num

theorem unused_crossing (A : Producer a seed) (slack n L : ℕ) (left : Retry.Tape (Coin slack) n)
    (hv : (attemptPair a seed A slack n L left).run p = some v)
    (clean : Clean a seed (guardedRun a seed A) p) (s : Site Block (Option (Row a seed)))
    (site : (inspect (CheckpointRoundBlock.rawInput a seed j v.original.1 p) (scanProgram a seed A) []).run
      (RoK.PermQuery.answer p) = .found s)
    (N : ℕ) (size : s.before.length ≤ N) (room : N < Params.v1Modulus^16)
    (retry : Unused s.before → Retry.Tape (Coin slack) n) :
    let x := CheckpointRoundBlock.rawInput a seed j v.original.1 p
    let world := fun y : Unused s.before => replace p x y.val
    (𝔼 y, unreportedCrossing a seed j (world y) v A x ((attemptPair a seed A slack n L (retry y)).run (world y))) ≤
      CheckpointRoundUniform.rootLoss N := by
  intro x world
  refine le_trans ?_ (root_mass a seed j p v s.before N size room)
  apply Finset.expect_le_expect
  intro y _
  have ag := RoK.SelectedCheckpoint.located x (scanProgram a seed A) [] p (by simp [RoK.Agrees]) (by simp) s
    (by simpa only [inspect,List.map_nil,List.not_mem_nil,ite_false] using site)
  have agree := replace_agrees (⟨p,ag.1⟩ : CheckpointFullOutput.Completion s.before) ag.2.1 y
  have bound := crossing_le a seed j p v A slack n L left hv clean s site (world y) agree (retry y)
  dsimp only at bound
  simpa only [x,world,replace_at] using bound

def samplerBits (h : Hist Block) (free : Nonempty (Unused h)) (padding : ℕ) :
    CheckpointFullTrial.Coin padding ≃
      (Fin (InteractiveGame.sampleWidth (plan blockCodec h).1 (CheckpointFullTrial.padding h padding)) → Bool) :=
  Equiv.cast (by rw [CheckpointFullTrial.width h free padding])

def sampleOutput (h : Hist Block) (free : Nonempty (Unused h)) (padding : ℕ) (bits : CheckpointFullTrial.Coin padding) :=
  draw blockCodec h free (CheckpointFullTrial.padding h padding) (samplerBits h free padding bits)

theorem sampled_crossing (A : Producer a seed) (slack n L : ℕ) (left : Retry.Tape (Coin slack) n)
    (hv : (attemptPair a seed A slack n L left).run p = some v)
    (clean : Clean a seed (guardedRun a seed A) p) (s : Site Block (Option (Row a seed)))
    (site : (inspect (CheckpointRoundBlock.rawInput a seed j v.original.1 p) (scanProgram a seed A) []).run
      (RoK.PermQuery.answer p) = .found s)
    (N : ℕ) (size : s.before.length ≤ N) (room : N < Params.v1Modulus^16)
    (padding : ℕ) (retry : CheckpointFullTrial.Coin padding → Retry.Tape (Coin slack) n) :
    let x := CheckpointRoundBlock.rawInput a seed j v.original.1 p
    ∃ (fresh : x ∉ s.before.map Prod.fst) (old : RoK.Agrees p s.before),
      let free := CheckpointFullTrial.unused fresh (⟨p,old⟩ : CheckpointFullOutput.Completion s.before)
      let world := fun b => (proposal blockCodec s.before fresh free ⟨p,old⟩ (sampleOutput s.before free padding b)).val
      (𝔼 b, unreportedCrossing a seed j (world b) v A x ((attemptPair a seed A slack n L (retry b)).run (world b))) ≤
        CheckpointRoundUniform.rootLoss N + 1/2^padding := by
  intro x
  have ag := RoK.SelectedCheckpoint.located x (scanProgram a seed A) [] p (by simp [RoK.Agrees]) (by simp) s
    (by simpa only [inspect,List.map_nil,List.not_mem_nil,ite_false] using site)
  refine ⟨ag.2.1,ag.1,?_⟩
  intro free world
  let d := difference a seed j p v
  let test (y : Unused s.before) : ℝ := if d ≠ 0 ∧ d.eval (CheckpointRoundUniform.scalar y.val) = 0 then 1 else 0
  refine le_trans (b := 𝔼 b, test (sampleOutput s.before free padding b)) ?_ ?_
  · apply Finset.expect_le_expect
    intro b _
    let q := proposal blockCodec s.before ag.2.1 free ⟨p,ag.1⟩ (sampleOutput s.before free padding b)
    have bound := crossing_le a seed j p v A slack n L left hv clean s site q.val q.property (retry b)
    dsimp only at bound
    simpa only [world,x,q,proposal_output,test,d] using bound
  · let bits := samplerBits s.before free padding
    have mean := Fintype.expect_equiv bits (fun b => test (sampleOutput s.before free padding b))
      (fun t => test (draw blockCodec s.before free (CheckpointFullTrial.padding s.before padding) t)) (fun _ => rfl)
    rw [mean]
    have gap := (abs_le.mp (draw_bias blockCodec s.before free (CheckpointFullTrial.padding s.before padding) test
      (fun y => by unfold test; split <;> norm_num) (fun y => by unfold test; split <;> norm_num))).2
    have mass : (𝔼 y, test y) ≤ CheckpointRoundUniform.rootLoss N := root_mass a seed j p v s.before N size room
    linarith [CheckpointFullTrial.bias s.before padding]

theorem selected_crossing (A : Producer a seed) (slack n L : ℕ) (left : Retry.Tape (Coin slack) n)
    (hv : (attemptPair a seed A slack n L left).run p = some v)
    (clean : Clean a seed (guardedRun a seed A) p) (N : ℕ)
    (budget : MixedBound (CheckpointPermutation.guard a seed (verified a seed A)) N) (room : N < Params.v1Modulus^16)
    (padding : ℕ) (retry : CheckpointFullTrial.Coin padding → Retry.Tape (Coin slack) n) :
    let x := CheckpointRoundBlock.rawInput a seed j v.original.1 p
    ∃ s : Site Block (Option (Row a seed)),
      (inspect x (scanProgram a seed A) []).run (RoK.PermQuery.answer p) = .found s ∧
      ∃ (fresh : x ∉ s.before.map Prod.fst) (old : RoK.Agrees p s.before),
      let free := CheckpointFullTrial.unused fresh (⟨p,old⟩ : CheckpointFullOutput.Completion s.before)
      let world := fun b => (proposal blockCodec s.before fresh free ⟨p,old⟩ (sampleOutput s.before free padding b)).val
      (𝔼 b, unreportedCrossing a seed j (world b) v A x ((attemptPair a seed A slack n L (retry b)).run (world b))) ≤
        CheckpointRoundUniform.rootLoss N + 1/2^padding := by
  intro x
  have raw := (support a seed p A slack n left v (uncapped a seed A slack n L p left v hv)).2.2.2.1
  have checked := CheckpointFixedRow.verified_output a seed p A _ raw
  obtain ⟨got,ok⟩ := (verified_row a seed p A _).mp checked
  obtain ⟨s,site,_⟩ := CheckpointRoundBlock.accepted_history a seed j p A v.original got ok clean
  change (inspect x (scanProgram a seed A) []).run (RoK.PermQuery.answer p) = .found s at site
  have len := found_length x (checkedProgram a seed A) [] p s N (mixed_bound a seed _ N budget)
    (by simpa only [inspect,List.map_nil,List.not_mem_nil,ite_false] using site)
  exact ⟨s,site,sampled_crossing a seed j p v A slack n L left hv clean s site N (by simpa using len) room padding retry⟩

end ProtogaLattice.Exec.IVC.CheckpointPairRound
