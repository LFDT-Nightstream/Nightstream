import ProtogaLattice.Proofs.History.Checkpoint.Replay.Lambda.Block

/-! # Physical checkpoints and compatible prefixes for the 25 sum-check rounds -/

namespace ProtogaLattice.Exec.IVC.CheckpointRoundBlock
open AdaptiveFoldGame HistoryAdaptiveFork.ChosenFile HistoryFoldCollision HistoryAddressPrefixes
  CheckpointFinalBlock CheckpointPermutation CheckpointBlockChronology CheckpointBlockExposure
  CheckpointBlockMatch CheckpointRoundCausal CheckpointBlockLeaf OracleSpec OracleComp RoK.SelectedCheckpoint
local notation "Q" => Params.v1Modulus
variable (a : Application) (seed : List UInt8) (j : Fin 25)

def request := squeeze "sum/r" kindE 1

noncomputable def absorbedOps (f : File a seed) :=
  HistoryReplayGammaLimit.address a seed f ++ (f.proof.roundBytes.take j.val |>.map roundOps).flatten ++
    [absorb "sum/round" (f.proof.roundBytes[j.val]'(by simp [StackProof.roundBytes]))]

noncomputable def tail (f : File a seed) :=
  [request] ++ ((f.proof.roundBytes.drop (j.val+1)).map roundOps).flatten ++
    [absorb "sum/values" f.proof.valueBytes,squeeze "sum/lambda" kindE 3] ++
    (CheckpointLambdaBlock.tail a seed f).drop 1

theorem parts (f : File a seed) :
    f.proof.roundBytes =
      f.proof.roundBytes.take j.val ++ [f.proof.roundBytes[j.val]'(by simp [StackProof.roundBytes])] ++
        f.proof.roundBytes.drop (j.val+1) := by
  have ok : j.val < f.proof.roundBytes.length := by simp [StackProof.roundBytes]
  conv_lhs => rw [← List.take_append_drop j.val f.proof.roundBytes]
  rw [List.drop_eq_getElem_cons ok,List.append_assoc]
  rfl

theorem take_parts (f : File a seed) :
    f.proof.roundBytes.take (j.val+1) =
      f.proof.roundBytes.take j.val ++ [f.proof.roundBytes[j.val]'(by simp [StackProof.roundBytes])] := by
  exact List.take_concat_get' _ _ (by simp [StackProof.roundBytes]) |>.symm

theorem at_address (f : File a seed) :
    CheckpointRound.addr a seed f j = absorbedOps a seed j f ++ [request] := by
  unfold CheckpointRound.addr CheckpointRound.extend
  rw [take_parts a seed j f]
  simp only [absorbedOps,List.map_append,List.map_cons,List.map_nil,List.flatten_append,List.flatten_cons,
    List.flatten_nil,List.append_nil,List.nil_append,roundOps,request,List.append_assoc,List.cons_append]

theorem file_ops (f : File a seed) :
    HistoryAdaptiveFork.checkpoint a seed f = absorbedOps a seed j f ++ tail a seed j f := by
  rw [CheckpointLambdaBlock.file_ops]
  have cutoff : f.proof.roundBytes.take ((24 : Fin 25).val + 1) = f.proof.roundBytes :=
    List.take_of_length_le (by simp [StackProof.roundBytes])
  simp only [CheckpointLambdaBlock.absorbedOps,CheckpointRound.addr,cutoff,CheckpointRound.extend]
  have split := congrArg (fun ms : List (List UInt8) => (ms.map roundOps).flatten) (parts a seed j f)
  rw [split]
  simp only [absorbedOps,tail,request,roundOps,CheckpointLambdaBlock.tail,List.map_append,List.map_cons,
    List.flatten_append,List.flatten_cons,List.nil_append,List.drop_succ_cons,List.drop_zero,List.append_assoc,List.cons_append]

theorem tailLen (f g : File a seed) : (tail a seed j f).length = (tail a seed j g).length := by
  have len (ms : List (List UInt8)) : (ms.map roundOps).flatten.length = 2*ms.length := by
    induction ms with
    | nil => simp
    | cons x xs ih =>
      simp only [List.map_cons,List.flatten_cons,List.length_append,List.length_cons,List.length_nil,roundOps,ih]
      omega
  have sz (r : File a seed) : r.proof.roundBytes.length = 25 := by simp [StackProof.roundBytes]
  simp only [tail,CheckpointLambdaBlock.tail,CheckpointSigmaBlock.afterClaims,List.length_append,
    List.length_cons,List.length_nil,len,List.length_drop,sz]

noncomputable abbrev program := CheckpointAbsorbedSite.program a seed (absorbedOps a seed j)
noncomputable abbrev rawInput := CheckpointAbsorbedSite.inputAt a seed (absorbedOps a seed j)

theorem full (f : File a seed) (p : Equiv.Perm Block) : ((program a seed j f).run p).1.squeezePos = Fin.last 12 := by
  change ((RoK.Duplex.run (r := Duplex.rate) (Duplex.rootOf (tag a seed))
    ((absorbedOps a seed j f).map Duplex.opOf)).run p).1.squeezePos = Fin.last 12
  rw [← Duplex.run_eq]
  simp [absorbedOps,Duplex.run,List.foldl_append,Duplex.step,Duplex.opOf,absorb,RoK.Duplex.step,RoK.Duplex.absorb]
  rfl

theorem query (f : File a seed) (p : Equiv.Perm Block) (n : ℕ) :
    (rawInput a seed j f p,p (rawInput a seed j f p)) ∈
    rawTrace a seed p (.inl (HistoryAdaptiveFork.checkpoint a seed f,n)) := by
  change _ ∈ (RoK.Duplex.run (r := Duplex.rate) (Duplex.rootOf (tag a seed))
    ((HistoryAdaptiveFork.checkpoint a seed f).map Duplex.opOf)).trace p
  rw [file_ops,List.map_append,RoK.Duplex.run,CheckpointBlockCoverage.fold_trace]
  apply List.mem_append_right
  have first : Duplex.opOf (q := Q) request = .squeeze 2 := rfl
  simp only [tail,CheckpointLambdaBlock.tail,List.drop_succ_cons,List.drop_zero,
    List.cons_append,List.nil_append,List.map_cons,first,List.foldlM_cons,
    RoK.OracleComp.bind_eq,RoK.OracleComp.trace_bind]
  apply List.mem_append_left
  simp only [RoK.Duplex.step,RoK.OracleComp.trace_map,RoK.Duplex.squeeze,
    RoK.OracleComp.bind_eq,RoK.OracleComp.trace_bind]
  apply List.mem_append_left
  change (rawInput a seed j f p,p (rawInput a seed j f p)) ∈ (RoK.Duplex.squeezeOne ((program a seed j f).run p).1).trace p
  simp only [RoK.Duplex.squeezeOne,full,ite_true,RoK.OracleComp.trace_map,RoK.OracleComp.trace_ask,List.mem_singleton]
  rfl

noncomputable abbrev accepted_history :=
  CheckpointAbsorbedSite.accepted_history a seed (absorbedOps a seed j) (tail a seed j) (file_ops a seed j) (query a seed j)


def decode (b : Block) : CheckpointGamma.E := ⟨b.1 0,b.1 1⟩

theorem squeezeTwo (st : Duplex.State Q) (h : st.squeezePos = Fin.last 12) :
    RoK.Duplex.squeeze st 2 = RoK.OracleComp.query st.block
      (fun b => pure ([b.1 0,b.1 1],atPos b 2)) := by
  have first : RoK.Duplex.squeezeOne st =
      (fun b : Block => (b.1 0,atPos b 1)) <$> RoK.OracleComp.ask st.block := by
    simp only [RoK.Duplex.squeezeOne,h,ite_true]
    rfl
  rw [RoK.Duplex.squeeze,first]
  apply congrArg (RoK.OracleComp.query st.block)
  funext b
  change ((fun p => (b.1 0 :: p.1,p.2)) <$> RoK.Duplex.squeeze (atPos b 1) 1) = _
  rw [slice b 1 1 (by decide),mapPure]
  rfl

theorem file_challenge (f : File a seed) (p : Equiv.Perm Block) :
    (ch a seed (leafOracle a seed p) f).ρ j = decode (p (rawInput a seed j f p)) := by
  rw [ch,CheckpointRound.verifier_challenge]
  change sampleE Q 2 (Duplex.oracle ⟨p⟩ (tag a seed) (CheckpointRound.addr a seed f j) 16) = _
  rw [at_address,Duplex.oracle]
  have step : Duplex.run ⟨p⟩ (tag a seed) (absorbedOps a seed j f ++ [request]) =
      Duplex.step ⟨p⟩ (Duplex.run ⟨p⟩ (tag a seed) (absorbedOps a seed j f)) request := by
    simp only [Duplex.run,List.foldl_append,List.foldl_cons,List.foldl_nil]
  rw [step,Duplex.step,Duplex.run_eq]
  have first : Duplex.opOf (q := Q) request = .squeeze 2 := rfl
  simp only [first,RoK.Duplex.step,RoK.OracleComp.run_map]
  change sampleE Q 2 ((Duplex.bytesOfElems
    ((RoK.Duplex.squeeze ((program a seed j f).run p).1 2).run p).1).take 16) = _
  rw [squeezeTwo _ (full a seed j f p)]
  let b := p (rawInput a seed j f p)
  change sampleE Q 2 ((Duplex.bytesOfElems [b.1 0,b.1 1]).take 16) = _
  exact Circuit.sampleE_take (by decide) _ rfl

theorem earlier_queries (f : File a seed) :
    (∀ pt, CheckpointInitialFork.addr a seed pt f <+: absorbedOps a seed j f) ∧
      ∀ i : Fin 25, i < j → CheckpointRound.addr a seed f i <+: absorbedOps a seed j f := by
  have initial (pt : CheckpointInitialFork.Point) :
      CheckpointInitialFork.addr a seed pt f <+: HistoryReplayGammaLimit.address a seed f := by
    rw [← CheckpointInitialFork.gamma]
    cases pt
    · exact ⟨[CheckpointInitialFork.Point.beta.request,CheckpointInitialFork.Point.gamma.request], by
        simp only [CheckpointInitialFork.addr,CheckpointInitialFork.Point.ops,List.append_assoc]; rfl⟩
    · exact ⟨[CheckpointInitialFork.Point.gamma.request], by
        simp only [CheckpointInitialFork.addr,CheckpointInitialFork.Point.ops,List.append_assoc]; rfl⟩
    · exact List.prefix_refl _
  refine ⟨fun pt => (initial pt).trans ((List.prefix_append _ _).trans (List.prefix_append _ _)),?_⟩
  intro i lt
  have take := List.take_prefix (i.val+1) (f.proof.roundBytes.take j.val)
  rw [List.take_take,Nat.min_eq_left (show i.val+1 ≤ j.val by omega)] at take
  obtain ⟨rest,eq⟩ := (take.map roundOps).flatten
  exact ⟨rest ++ [absorb "sum/round" (f.proof.roundBytes[j.val]'(by simp [StackProof.roundBytes]))],
    by simp only [CheckpointRound.addr,CheckpointRound.extend,absorbedOps,← eq,List.append_assoc]⟩

theorem prior (f g : File a seed) (p q : Equiv.Perm Block)
    (key : CheckpointRound.addr a seed f j = CheckpointRound.addr a seed g j)
    (logged : ∀ e ∈ (program a seed j f).trace p, q e.1 = e.2) :
    let c := ch a seed (leafOracle a seed p) f
    let d := ch a seed (leafOracle a seed q) g
    c.α = d.α ∧ c.βlo = d.βlo ∧ c.γ = d.γ ∧ ∀ i : Fin 25, i < j → c.ρ i = d.ρ i := by
  intro c d
  let H := leafOracle a seed p
  let G := leafOracle a seed q
  have earlier (tr : Transcript) (n : ℕ) (incl : tr <+: absorbedOps a seed j f) : H tr n = G tr n :=
    (CheckpointBlockPrior.earlier_reply (tag a seed) tr (absorbedOps a seed j f) incl p q logged n).symm
  obtain ⟨gamma,rows⟩ := CheckpointRound.compatible a seed f g j key
  have initial (pt : CheckpointInitialFork.Point) :
      CheckpointInitialFork.draw a seed pt H f = CheckpointInitialFork.draw a seed pt G g := by
    have shared : CheckpointInitialFork.addr a seed pt f = CheckpointInitialFork.addr a seed pt g := by
      rw [← CheckpointInitialFork.gamma,← CheckpointInitialFork.gamma] at gamma
      simp only [CheckpointInitialFork.addr,List.append_left_inj] at gamma
      simp only [CheckpointInitialFork.addr,gamma]
    rw [CheckpointInitialFork.challenge,CheckpointInitialFork.challenge,← shared,
      earlier _ _ ((earlier_queries a seed j f).1 pt)]
  refine ⟨initial .alpha,initial .beta,congrFun (initial .gamma) (0 : Fin 1),?_⟩
  · intro i lt
    have eq := congrArg (List.take (i.val+1)) rows
    simp only [List.take_take,Nat.min_eq_left (show i.val+1 ≤ j.val+1 by omega)] at eq
    have shared : CheckpointRound.addr a seed f i = CheckpointRound.addr a seed g i := by
      simp only [CheckpointRound.addr,gamma,eq]
    change (ch a seed H f).ρ i = (ch a seed G g).ρ i
    rw [ch,ch,CheckpointRound.verifier_challenge,CheckpointRound.verifier_challenge,← shared]
    exact congrArg _ (earlier _ 16 ((earlier_queries a seed j f).2 i lt))

theorem returned_matching (A : OracleComp Mixed (Option (Submission a seed)))
    (p q : Equiv.Perm Block) (r t : Submission a seed) (s : Site Block (Option (Submission a seed)))
    (one : evalWithAnswerFn (answers p) (simulateQ (lower a seed) A) = some r)
    (two : evalWithAnswerFn (answers q) (simulateQ (lower a seed) A) = some t)
    (cleanP : Clean a seed (simulateQ (lower a seed) (guard a seed A)) p) (cleanQ : Clean a seed (simulateQ (lower a seed) (guard a seed A)) q)
    (hf : r.1.folds < 64) (hg : t.1.folds < 64)
    (site : (inspect (rawInput a seed j r.1 p) (forward (simulateQ (lower a seed) (guard a seed A))) []).run (RoK.PermQuery.answer p) = .found s)
    (agree : RoK.Agrees q s.before) (same : rawInput a seed j r.1 p = rawInput a seed j t.1 q) :
    let c := ch a seed (leafOracle a seed p) r.1
    let d := ch a seed (leafOracle a seed q) t.1
    absorbedOps a seed j r.1 = absorbedOps a seed j t.1 ∧
      c.α = d.α ∧ c.βlo = d.βlo ∧ c.γ = d.γ ∧ (∀ i : Fin 25, i < j → c.ρ i = d.ρ i) ∧
      r.1.proof.roundBytes.take (j.val+1) = t.1.proof.roundBytes.take (j.val+1) ∧
      (fileStatement a seed r.1 = fileStatement a seed t.1 ∨
        CheckpointTerminalRows.DigestCollision a seed r.1 t.1) := by
  intro c d
  have blocks := CheckpointAbsorbedSite.returned_blocks a seed (absorbedOps a seed j) (tail a seed j) (file_ops a seed j)
    (query a seed j) A p q r t s one two cleanP cleanQ site agree same
  have ops := CheckpointAbsorbedSite.matching_ops a seed (absorbedOps a seed j) r.1 (tail a seed j)
    (file_ops a seed j) t.1 (tailLen a seed j) hf hg blocks
  have key : CheckpointRound.addr a seed r.1 j = CheckpointRound.addr a seed t.1 j := by
    rw [at_address,at_address,ops]
  obtain ⟨gamma,rows⟩ := CheckpointRound.compatible a seed r.1 t.1 j key
  obtain ⟨idx,fresh,digest⟩ := CheckpointGammaFork.same_inputs a seed r.1 t.1 gamma hf hg
  obtain ⟨s',loc,_,_,logged,_,_⟩ := CheckpointAbsorbedSite.returned_history a seed (absorbedOps a seed j) (tail a seed j) (file_ops a seed j) (query a seed j) p A r one cleanP
  have eq : s' = s := Result.found.inj (loc.symm.trans site)
  subst s'
  obtain ⟨alpha,beta,gammaEq,earlier⟩ := prior a seed j r.1 t.1 p q key (fun e he => agree e (logged e he))
  refine ⟨ops,alpha,beta,gammaEq,earlier,rows,?_⟩
  by_cases run : r.1.running = t.1.running
  · exact Or.inl (by simp only [fileStatement,idx,fresh,run])
  · exact Or.inr ⟨run,digest⟩

theorem matching (A : OracleComp Mixed (Option (Submission a seed)))
    (p q : Equiv.Perm Block) (r t : Submission a seed) (s : Site Block (Option (Submission a seed)))
    (one : evalWithAnswerFn (answers p) (simulateQ (lower a seed) (verified a seed A)) = some r)
    (two : evalWithAnswerFn (answers q) (simulateQ (lower a seed) (verified a seed A)) = some t)
    (cleanP : Clean a seed (guardedRun a seed A) p) (cleanQ : Clean a seed (guardedRun a seed A) q)
    (site : (inspect (rawInput a seed j r.1 p) (forward (guardedRun a seed A)) []).run (RoK.PermQuery.answer p) = .found s)
    (agree : RoK.Agrees q s.before) (same : rawInput a seed j r.1 p = rawInput a seed j t.1 q) :
    let c := ch a seed (leafOracle a seed p) r.1
    let d := ch a seed (leafOracle a seed q) t.1
    absorbedOps a seed j r.1 = absorbedOps a seed j t.1 ∧
      c.α = d.α ∧ c.βlo = d.βlo ∧ c.γ = d.γ ∧ (∀ i : Fin 25, i < j → c.ρ i = d.ρ i) ∧
      r.1.proof.roundBytes.take (j.val+1) = t.1.proof.roundBytes.take (j.val+1) ∧
      (fileStatement a seed r.1 = fileStatement a seed t.1 ∨
        CheckpointTerminalRows.DigestCollision a seed r.1 t.1) := by
  intro c d
  obtain ⟨got,ok⟩ := (verified_row a seed p A r).mp one
  obtain ⟨_,ok'⟩ := (verified_row a seed q A t).mp two
  have hf := CheckpointFileSchedule.accepted_index a seed r.1 ok
  have hg := CheckpointFileSchedule.accepted_index a seed t.1 ok'
  exact returned_matching a seed j (verified a seed A) p q r t s one two cleanP cleanQ hf hg site agree same

end ProtogaLattice.Exec.IVC.CheckpointRoundBlock
