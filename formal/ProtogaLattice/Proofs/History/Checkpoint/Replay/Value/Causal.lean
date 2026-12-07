import ProtogaLattice.Proofs.History.Checkpoint.Replay.Value.Loss

/-! # Reconstructing terminal readings before a stacking retry -/

namespace ProtogaLattice.Exec.IVC.CheckpointValueCausal
open AdaptiveFoldGame HistoryAdaptiveFork.ChosenFile HistoryAddressResume HistoryByteSubmission HistoryJointOracle
  CheckpointSupport HistoryAddressPrefixes CheckpointValueAddress HistoryFoldCollision CheckpointRoundCausal
  CheckpointTrueRound CheckpointEndRead Math CheckpointNestedPair CheckpointReportFork OracleComp
open CheckpointFinalEntry (Words)
open CheckpointValueLoss (Key Table field mask Collides)
open CheckpointValueMix (Revealed)
open scoped BigOperators
open Fintype Finset

variable (a : Application) (seed : List UInt8)

theorem readings_eq (H G : Oracle) (f g : File a seed)
    (same : addr a seed f = addr a seed g) (st : fileStatement a seed f = fileStatement a seed g)
    (outside : ∀ tr n, tr ≠ addr a seed f → H tr n = G tr n) (u : NegaQ Params.v1Modulus 64) (w : Witness) :
    readings a seed H f u w = readings a seed G g u w := by
  have last : (addr a seed f).getLast? = some (squeeze "sum/lambda" kindE 3) := by simp [addr,appendValues]
  obtain ⟨key,_,_⟩ := compatible a seed f g same
  obtain ⟨gamma,rows⟩ := CheckpointRound.compatible a seed f g 24 key
  have all (z : File a seed) : z.proof.roundBytes.take ((24 : Fin 25).val+1) = z.proof.roundBytes :=
    List.take_of_length_le (by simp [StackProof.roundBytes])
  rw [all,all] at rows
  have rho : (ch a seed H f).ρ = (ch a seed G g).ρ := by
    funext i
    have eq : CheckpointRound.addr a seed f i = CheckpointRound.addr a seed g i := by simp only [CheckpointRound.addr,gamma,rows]
    have end' := CheckpointFoldTree.round_end (HistoryReplayGammaLimit.address a seed f) (f.proof.roundBytes.take (i.val+1))
      (show f.proof.roundBytes.take (i.val+1) ≠ [] by simp [StackProof.roundBytes])
    have ne : CheckpointRound.addr a seed f i ≠ addr a seed f := by
      intro clash
      have mismatch := end'.symm.trans ((congrArg List.getLast? clash).trans last)
      exact (by decide : (squeeze "sum/r" kindE 1).payload ≠ (squeeze "sum/lambda" kindE 3).payload) (congrArg Op.payload (Option.some.inj mismatch))
    simp only [ch,CheckpointRound.verifier_challenge,← eq,outside _ 16 ne]
  have beta : (ch a seed H f).βlo = (ch a seed G g).βlo := by
    have other (tr : Transcript) : tr ++ [squeeze "sum/beta" kindE 6] ≠ addr a seed f := by
      intro clash
      have end' := (congrArg List.getLast? clash).trans last
      exact (by decide : (squeeze "sum/beta" kindE 6).payload ≠ (squeeze "sum/lambda" kindE 3).payload) (congrArg Op.payload (by simpa using end'))
    simp only [ch,laneChallenges,LaneReplyFork.withOracle_reads,← st,Transcript.squeeze]
    apply congrArg
    exact outside _ _ (other _)
  have run : f.running = g.running := congrArg (fun s => s.acc) st
  simp only [readings,run,beta,rho]

variable (A : Submitter a seed) (n : ℕ) (xs : Retry.Tape Words n) (m : ℕ) (ys : Retry.Tape Draw m)

noncomputable abbrev program := CheckpointForkStage.fork a seed Prod.fst (reports a seed A n xs) (CheckpointValueAddress.stage a seed) m ys
noncomputable abbrev replace := CheckpointForkStage.replace a seed (CheckpointValueAddress.stage a seed)

noncomputable def comparison (Z : Oracle) (k : Key a seed) : Bool × Values :=
  let out := CheckpointBlindRetry.Stage.attempts a seed Prod.fst (reports a seed A n xs) (CheckpointValueAddress.stage a seed) Z k.val m ys
  match out.1 with
  | none => (true,0)
  | some (y,r) =>
    let g := r.1.1
    let w := witnesses a seed (replace a seed Z k.val y) r
    let fresh := readings a seed Z g 1 w.2
    if g.proof.v1 ≠ fresh then (true,fresh) else (false,readings a seed Z g (RqC.toRq g.running.u) w.1)

theorem detect (base : Oracle) (t : CheckpointValueLoss.Table a seed) (p r : Pair a seed) (y : Draw)
    (hit : (evalWithAnswerFn (answer (field a seed base t)) (program a seed A n xs m ys)).1 = some (p,y,r))
    (wrong : WrongRead a seed (field a seed base t) p) :
    let H := field a seed base t
    Break a seed H (replace a seed H (addr a seed p.1.1) y) p r ∨ Revealed a seed H p ∨
      CheckpointValueLoss.Returned a seed A base (comparison a seed A n xs m ys) t := by
  classical
  intro H
  let k0 := addr a seed p.1.1
  let G := replace a seed H k0 y
  obtain ⟨orig,alt,key,_⟩ := CheckpointForkStage.retained a seed Prod.fst (reports a seed A n xs) (CheckpointValueAddress.stage a seed) H m ys p r y hit
  change addr a seed r.1.1 = k0 at key
  have original := ((validation a seed _ _ _ _).mp orig).1
  have alternate := ((validation a seed _ _ _ _).mp alt).1
  have returned := CheckpointNestedPair.original_return a seed A n xs H p original
  let k : Key a seed := ⟨k0,covers a seed H A p.1 returned⟩
  let Z := mask a seed H k
  obtain ⟨roundKey,v1,v0⟩ := compatible a seed r.1.1 p.1.1 key
  rcases agreement a seed A n xs 24 H G p r original alternate roundKey with br | ⟨st,ws⟩
  · exact Or.inl br
  right
  by_cases showRead : Revealed a seed H p
  · exact Or.inl showRead
  right
  refine ⟨p.1,returned,k,rfl,?_⟩
  let f := p.1.1
  let g := r.1.1
  let w := witnesses a seed H p
  let fresh := readings a seed H f 1 w.2
  let run := readings a seed H f (RqC.toRq f.running.u) w.1
  let x := (ch a seed H f).lam
  have blind := (CheckpointBlindRetry.Stage.retained a seed Prod.fst (reports a seed A n xs) (CheckpointValueAddress.stage a seed) 0 H m ys p r y hit).1
  change (CheckpointBlindRetry.Stage.attempts a seed Prod.fst (reports a seed A n xs) (CheckpointValueAddress.stage a seed) Z k.val m ys).1 = some (y,r) at blind
  have cancel : replace a seed Z k.val y = G := by
    funext tr i
    by_cases h : tr = k.val <;> simp [replace,Z,mask,CheckpointForkStage.replace,CheckpointEntryRetry.replaceEntry,G,k,h,k0]
  have sameReads := readings_eq a seed H Z f g key.symm st (fun tr i ne => by simp [Z,mask,CheckpointEntryRetry.replaceEntry,k,k0,f,ne])
  have eqRun : f.running = g.running := congrArg (fun s => s.acc) st
  have freshEq : readings a seed Z g 1 w.2 = fresh := (sameReads 1 w.2).symm
  have runEq : readings a seed Z g (RqC.toRq g.running.u) w.1 = run := eqRun ▸ (sameReads _ w.1).symm
  have valid := (decision_iff a seed f p.1.2 _).2 (((HistoryJointOracle.returned a seed H A p.1).1 returned).2)
  simp only [decision,laneHolds,Bool.and_eq_true,decide_eq_true_eq] at valid
  change Collides a seed x (CheckpointValueLoss.side (comparison a seed A n xs m ys Z k).1 f.proof.v1 f.proof.v0) (comparison a seed A n xs m ys Z k).2
  have calcRef : comparison a seed A n xs m ys Z k = if f.proof.v1 ≠ fresh then (true,fresh) else (false,run) := by
    simp only [comparison,blind,cancel,ws]
    change (if g.proof.v1 ≠ readings a seed Z g 1 w.2 then _ else _) = _
    rw [freshEq,runEq,show g.proof.v1 = f.proof.v1 from v1]
  rw [calcRef]
  split
  · rename_i ne
    exact ⟨ne,valid.1.2.1.2.symm.trans (Classical.not_not.mp fun bad => showRead (Or.inl bad))⟩
  · rename_i eq
    have ne : f.proof.v0 ≠ run := by
      rcases wrong with ⟨i,bad⟩ | bad
      · exact (bad (congrFun (Classical.not_not.mp eq) i.castSucc)).elim
      · exact fun same => bad (congrFun same (Fin.last 5))
    exact ⟨ne,valid.1.2.2.symm.trans (Classical.not_not.mp fun bad => showRead (Or.inr bad))⟩

end ProtogaLattice.Exec.IVC.CheckpointValueCausal
