import ProtogaLattice.Proofs.History.Checkpoint.Replay.Initial.Uniform
import ProtogaLattice.Proofs.History.Checkpoint.Replay.Initial.Words
import ProtogaLattice.Proofs.History.Checkpoint.Replay.Lambda.Block

/-! # Physical joint initial challenge decoding and its shared statement prefix -/

namespace ProtogaLattice.Exec.IVC.CheckpointInitialBlock
open AdaptiveFoldGame HistoryAdaptiveFork.ChosenFile HistoryFoldCollision HistoryAddressPrefixes
  CheckpointFinalBlock CheckpointPermutation CheckpointBlockChronology CheckpointBlockExposure
  CheckpointBlockMatch CheckpointRoundCausal CheckpointBlockLeaf OracleSpec OracleComp RoK.SelectedCheckpoint
local notation "Q" => Params.v1Modulus
variable (a : Application) (seed : List UInt8)

noncomputable def absorbedOps (f : File a seed) :=
  laneStatementTranscript (a.lane seed).xof.digest (fileStatement a seed f)

noncomputable def tail (f : File a seed) := (blocks (ℓ₂ := 3) f.proof).flatten

theorem file_ops (f : File a seed) :
    HistoryAdaptiveFork.checkpoint a seed f = absorbedOps a seed f ++ tail a seed f :=
  CheckpointObserved.final_ops _ _ _

theorem tailLen (f g : File a seed) : (tail a seed f).length = (tail a seed g).length :=
  (CheckpointFileSchedule.proof_schedule a seed f g).length_eq

noncomputable abbrev program := CheckpointAbsorbedSite.program a seed (absorbedOps a seed)
noncomputable abbrev rawInput := CheckpointAbsorbedSite.inputAt a seed (absorbedOps a seed)

theorem full (f : File a seed) (p : Equiv.Perm Block) : ((program a seed f).run p).1.squeezePos = Fin.last 12 := by
  change ((RoK.Duplex.run (r := Duplex.rate) (Duplex.rootOf (tag a seed))
    ((absorbedOps a seed f).map Duplex.opOf)).run p).1.squeezePos = Fin.last 12
  rw [← Duplex.run_eq]
  simp only [absorbedOps,laneStatementTranscript,laneStatementAbsorbs]
  split <;> simp [Duplex.run,Transcript.absorb,Duplex.step,Duplex.opOf,RoK.Duplex.step,RoK.Duplex.absorb] <;> rfl

def reqα := squeeze "sum/alpha" kindE 25
def reqβ := squeeze "sum/beta" kindE 6
def reqγ := squeeze "sum/gamma" kindE 1

theorem split_tail (f : File a seed) :
    tail a seed f = reqα :: reqβ :: reqγ :: ((f.proof.roundBytes.map roundOps).flatten ++
      [absorb "sum/values" f.proof.valueBytes,squeeze "sum/lambda" kindE 3] ++
      (CheckpointLambdaBlock.tail a seed f).drop 1) := by
  simp [tail,blocks,reqα,reqβ,reqγ,CheckpointLambdaBlock.tail,CheckpointSigmaBlock.afterClaims,List.append_assoc]
  rfl

theorem query (f : File a seed) (p : Equiv.Perm Block) (n : ℕ) :
    (rawInput a seed f p,p (rawInput a seed f p)) ∈
    rawTrace a seed p (.inl (HistoryAdaptiveFork.checkpoint a seed f,n)) := by
  change _ ∈ (RoK.Duplex.run (r := Duplex.rate) (Duplex.rootOf (tag a seed))
    ((HistoryAdaptiveFork.checkpoint a seed f).map Duplex.opOf)).trace p
  rw [file_ops,List.map_append,RoK.Duplex.run,CheckpointBlockCoverage.fold_trace]
  apply List.mem_append_right
  have first : Duplex.opOf (q := Q) reqα = .squeeze 50 := rfl
  simp only [split_tail,List.map_cons,first,List.foldlM_cons,RoK.OracleComp.bind_eq,RoK.OracleComp.trace_bind]
  apply List.mem_append_left
  simp only [RoK.Duplex.step,RoK.OracleComp.trace_map,RoK.Duplex.squeeze,RoK.OracleComp.bind_eq,RoK.OracleComp.trace_bind]
  apply List.mem_append_left
  change (rawInput a seed f p,p (rawInput a seed f p)) ∈ (RoK.Duplex.squeezeOne ((program a seed f).run p).1).trace p
  simp only [RoK.Duplex.squeezeOne,full,ite_true,RoK.OracleComp.trace_map,RoK.OracleComp.trace_ask,List.mem_singleton]
  rfl

noncomputable abbrev accepted_history :=
  CheckpointAbsorbedSite.accepted_history a seed (absorbedOps a seed) (tail a seed) (file_ops a seed) (query a seed)

theorem gamma_address (f : File a seed) :
    HistoryReplayGammaLimit.address a seed f = absorbedOps a seed f ++ [reqα,reqβ,reqγ] := by
  rw [← CheckpointInitialFork.gamma]
  rfl

theorem returned_statement (A : OracleComp Mixed (Option (Submission a seed)))
    (p q : Equiv.Perm Block) (r t : Submission a seed) (s : Site Block (Option (Submission a seed)))
    (one : evalWithAnswerFn (answers p) (simulateQ (lower a seed) A) = some r)
    (two : evalWithAnswerFn (answers q) (simulateQ (lower a seed) A) = some t)
    (cleanP : Clean a seed (simulateQ (lower a seed) (guard a seed A)) p) (cleanQ : Clean a seed (simulateQ (lower a seed) (guard a seed A)) q)
    (hf : r.1.folds < 64) (hg : t.1.folds < 64)
    (site : (inspect (rawInput a seed r.1 p) (forward (simulateQ (lower a seed) (guard a seed A))) []).run (RoK.PermQuery.answer p) = .found s)
    (agree : RoK.Agrees q s.before) (same : rawInput a seed r.1 p = rawInput a seed t.1 q) :
    absorbedOps a seed r.1 = absorbedOps a seed t.1 ∧
      (fileStatement a seed r.1 = fileStatement a seed t.1 ∨
        CheckpointTerminalRows.DigestCollision a seed r.1 t.1) := by
  have b := CheckpointAbsorbedSite.returned_blocks a seed (absorbedOps a seed) (tail a seed) (file_ops a seed)
    (query a seed) A p q r t s one two cleanP cleanQ site agree same
  have ops := CheckpointAbsorbedSite.matching_ops a seed (absorbedOps a seed) r.1 (tail a seed)
    (file_ops a seed) t.1 (tailLen a seed) hf hg b
  have gamma : HistoryReplayGammaLimit.address a seed r.1 = HistoryReplayGammaLimit.address a seed t.1 := by
    rw [gamma_address,gamma_address,ops]
  obtain ⟨idx,fresh,digest⟩ := CheckpointGammaFork.same_inputs a seed r.1 t.1 gamma hf hg
  refine ⟨ops,?_⟩
  by_cases run : r.1.running = t.1.running
  · exact Or.inl (by simp only [fileStatement,idx,fresh,run])
  · exact Or.inr ⟨run,digest⟩

theorem matching (A : OracleComp Mixed (Option (Submission a seed)))
    (p q : Equiv.Perm Block) (r t : Submission a seed) (s : Site Block (Option (Submission a seed)))
    (one : evalWithAnswerFn (answers p) (simulateQ (lower a seed) (verified a seed A)) = some r)
    (two : evalWithAnswerFn (answers q) (simulateQ (lower a seed) (verified a seed A)) = some t)
    (cleanP : Clean a seed (guardedRun a seed A) p) (cleanQ : Clean a seed (guardedRun a seed A) q)
    (site : (inspect (rawInput a seed r.1 p) (forward (guardedRun a seed A)) []).run (RoK.PermQuery.answer p) = .found s)
    (agree : RoK.Agrees q s.before) (same : rawInput a seed r.1 p = rawInput a seed t.1 q) :
    absorbedOps a seed r.1 = absorbedOps a seed t.1 ∧
      (fileStatement a seed r.1 = fileStatement a seed t.1 ∨
        CheckpointTerminalRows.DigestCollision a seed r.1 t.1) := by
  obtain ⟨_,ok⟩ := (verified_row a seed p A r).mp one
  obtain ⟨_,ok'⟩ := (verified_row a seed q A t).mp two
  have hf := CheckpointFileSchedule.accepted_index a seed r.1 ok
  have hg := CheckpointFileSchedule.accepted_index a seed t.1 ok'
  exact returned_statement a seed (verified a seed A) p q r t s one two cleanP cleanQ hf hg site agree same

end ProtogaLattice.Exec.IVC.CheckpointInitialBlock

namespace ProtogaLattice.Exec.IVC.CheckpointInitialBlock
open CheckpointFinalBlock CheckpointPermutation CheckpointInitialUniform
  AdaptiveFoldGame HistoryAdaptiveFork.ChosenFile HistoryFoldCollision CheckpointBlockLeaf CheckpointRoundCausal

def alphaWords (r : Rates) :=
  List.ofFn (r 0) ++ List.ofFn (r 1) ++ List.ofFn (r 2) ++ List.ofFn (r 3) ++ [r 4 0,r 4 1]

def betaWords (r : Rates) :=
  List.ofFn (fun i : Fin 10 => r 4 ⟨i.val+2,by omega⟩) ++ [r 5 0,r 5 1]

def gammaWords (r : Rates) := [r 5 2,r 5 3]

theorem contiguous (p : Block → Block) (st : Duplex.State Params.v1Modulus) (h : st.squeezePos = Fin.last 12) :
    let r := CheckpointInitialWalk.rates p st.block
    let u := (RoK.Duplex.squeeze st 50).run p
    let v := (RoK.Duplex.squeeze u.2 12).run p
    let w := (RoK.Duplex.squeeze v.2 2).run p
    u.1 = alphaWords r ∧ v.1 = betaWords r ∧ w.1 = gammaWords r := by
  have shape : CheckpointInitialWalk.fullState st.block st.absorbPos = st := by
    cases st
    simp only [CheckpointInitialWalk.fullState] at ⊢
    congr
    exact h.symm
  have values := (CheckpointInitialWalk.readings p st.block st.absorbPos).1
  dsimp only [CheckpointInitialWalk.read] at values
  rw [shape] at values
  exact ⟨congrArg Prod.fst values,congrArg (fun z => z.2.1) values,congrArg (fun z => z.2.2) values⟩

theorem decoded (r : Rates) :
    sampleEs Params.v1Modulus 2 25 ((Duplex.bytesOfElems (alphaWords r)).take 400) = (pack r).1 ∧
      sampleEs Params.v1Modulus 2 6 ((Duplex.bytesOfElems (betaWords r)).take 96) = (pack r).2.1 ∧
      sampleE Params.v1Modulus 2 ((Duplex.bytesOfElems (gammaWords r)).take 16) = (pack r).2.2.1 := by
  refine ⟨?_,?_,?_⟩
  · rw [Circuit.sampleEs_pairE (by decide) 25 _ (by simp [alphaWords])]
    funext i
    fin_cases i <;> rfl
  · rw [Circuit.sampleEs_pairE (by decide) 6 _ (by simp [betaWords])]
    funext i
    fin_cases i <;> rfl
  · exact (Circuit.sampleE_take (by decide) _ rfl).trans rfl

theorem squeeze_step (p : Block → Block) (pp : F × F) (tr : Transcript) (op : Op) (n : ℕ)
    (ok : Duplex.opOf (q := Params.v1Modulus) op = .squeeze n) :
    Duplex.run ⟨p⟩ pp (tr ++ [op]) =
      let out := (RoK.Duplex.squeeze (Duplex.run ⟨p⟩ pp tr).1 n).run p
      (out.2,out.1) := by
  have step : Duplex.run ⟨p⟩ pp (tr ++ [op]) = Duplex.step ⟨p⟩ (Duplex.run ⟨p⟩ pp tr) op := by
    simp only [Duplex.run,List.foldl_append,List.foldl_cons,List.foldl_nil]
  rw [step]
  simp only [Duplex.step,ok,RoK.Duplex.step,RoK.OracleComp.run_map]

set_option maxHeartbeats 1200000 in
theorem file_challenges (a : Application) (seed : List UInt8) (f : File a seed) (p : Equiv.Perm Block) :
    let r := CheckpointInitialWalk.rates p (rawInput a seed f p)
    let c := ch a seed (leafOracle a seed p) f
    c.α = (pack r).1 ∧ c.βlo = (pack r).2.1 ∧ c.γ = (pack r).2.2.1 := by
  intro r c
  let H := leafOracle a seed p
  let st := ((program a seed f).run p).1
  let pre := absorbedOps a seed f
  let ta := pre ++ [reqα]
  let tb := ta ++ [reqβ]
  let tg := tb ++ [reqγ]
  have shapeA : CheckpointInitialFork.addr a seed .alpha f = ta := rfl
  have shapeB : CheckpointInitialFork.addr a seed .beta f = tb := by
    simp only [tb,ta,pre,absorbedOps,CheckpointInitialFork.addr,CheckpointInitialFork.Point.ops,
      List.append_assoc,List.cons_append,List.nil_append]
    rfl
  have shapeG : CheckpointInitialFork.addr a seed .gamma f = tg := by
    simp only [tg,tb,ta,pre,absorbedOps,CheckpointInitialFork.addr,CheckpointInitialFork.Point.ops,
      List.append_assoc,List.cons_append,List.nil_append]
    rfl
  have initial : (Duplex.run ⟨p⟩ (tag a seed) pre).1 = st :=
    congrArg Prod.fst (Duplex.run_eq ..)
  have ea : Duplex.run ⟨p⟩ (tag a seed) ta =
      let out := (RoK.Duplex.squeeze st 50).run p
      (out.2,out.1) := by
    rw [show ta = pre ++ [reqα] from rfl,squeeze_step p _ _ _ 50 rfl,initial]
  have eb : Duplex.run ⟨p⟩ (tag a seed) tb =
      let out := (RoK.Duplex.squeeze ((RoK.Duplex.squeeze st 50).run p).2 12).run p
      (out.2,out.1) := by
    rw [show tb = ta ++ [reqβ] from rfl,squeeze_step p _ _ _ 12 rfl,ea]
  have eg : Duplex.run ⟨p⟩ (tag a seed) tg =
      let out := (RoK.Duplex.squeeze ((RoK.Duplex.squeeze ((RoK.Duplex.squeeze st 50).run p).2 12).run p).2 2).run p
      (out.2,out.1) := by
    rw [show tg = tb ++ [reqγ] from rfl,squeeze_step p _ _ _ 2 rfl,eb]
  obtain ⟨u,v,w⟩ := contiguous p st (full a seed f p)
  change ((RoK.Duplex.squeeze st 50).run p).1 = alphaWords r at u
  change ((RoK.Duplex.squeeze ((RoK.Duplex.squeeze st 50).run p).2 12).run p).1 = betaWords r at v
  change ((RoK.Duplex.squeeze ((RoK.Duplex.squeeze ((RoK.Duplex.squeeze st 50).run p).2 12).run p).2 2).run p).1 = gammaWords r at w
  obtain ⟨α,β,γ⟩ := decoded r
  have reply (tr : Transcript) (m : ℕ) :
      H tr m = (Duplex.bytesOfElems (Duplex.run ⟨p⟩ (tag a seed) tr).2).take m := rfl
  refine ⟨?_,?_,?_⟩
  · change CheckpointInitialFork.draw a seed .alpha H f = _
    rw [CheckpointInitialFork.challenge,shapeA,reply,ea]
    dsimp only [CheckpointInitialFork.parse,CheckpointInitialFork.Point.count,Nat.reduceMul]
    rw [u]
    exact α
  · change CheckpointInitialFork.draw a seed .beta H f = _
    rw [CheckpointInitialFork.challenge,shapeB,reply,eb]
    dsimp only [CheckpointInitialFork.parse,CheckpointInitialFork.Point.count,Nat.reduceMul]
    rw [v]
    exact β
  · change CheckpointInitialFork.draw a seed .gamma H f (0 : Fin 1) = _
    rw [CheckpointInitialFork.challenge,shapeG,reply,eg]
    dsimp only [CheckpointInitialFork.parse,CheckpointInitialFork.Point.count,Nat.reduceMul]
    rw [w]
    exact γ

end ProtogaLattice.Exec.IVC.CheckpointInitialBlock
