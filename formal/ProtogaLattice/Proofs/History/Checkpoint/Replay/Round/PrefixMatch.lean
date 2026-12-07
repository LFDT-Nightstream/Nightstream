import ProtogaLattice.Proofs.History.Checkpoint.Replay.FirstSumcheck

/-! # Matching recorded prefixes at a sumcheck round -/

namespace ProtogaLattice.Exec.IVC.CheckpointRoundPrefixMatch
open LaneCost Protocols.IVC CheckpointPermutation CheckpointRoundOrder CheckpointFirstSumcheck CheckpointOriginalInitial
  CheckpointInitialBlock CheckpointFileSchedule HistoryAddressPrefixes AdaptiveFoldGame.HistoryFoldCollision
open scoped Classical BigOperators
attribute [local instance] Circuit.fact_nonSquare_v1

noncomputable def calls (k : KeyInput) (f : FoldClaim k.lane.types) (p : Equiv.Perm Block) (j : Fin 25) :=
  RoK.Duplex.run (r := Duplex.rate) (Duplex.rootOf (tag k.app (List.ofFn k.seed)))
    ((beforeReply k f p j).map Duplex.opOf)

private def tailOps (k : KeyInput) (f : FoldClaim k.lane.types) (j : Fin 25) :=
  (f.proof.roundBytes.take j.val).flatMap roundOps ++
    [absorb "sum/round" (f.proof.roundBytes[j.val]'(by simp [StackProof.roundBytes]))]

private theorem parts (k : KeyInput) (f : FoldClaim k.lane.types) (p : Equiv.Perm Block) (j : Fin 25) :
    beforeReply k f p j = roundStart k f p ++ tailOps k f j := List.append_assoc ..

private theorem paired (k : KeyInput) (f g : FoldClaim k.lane.types) (j : Fin 25) :
    List.Forall₂ Aligned (tailOps k f j) (tailOps k g j) := by
  have rows : List.Forall₂ (List.Forall₂ Aligned) (f.proof.roundBytes.map roundOps) (g.proof.roundBytes.map roundOps) := by
    simp only [StackProof.roundBytes,List.map_append]
    exact List.rel_append (paired_rounds _ _) (paired_rounds _ _)
  apply List.rel_append
  · simpa only [List.flatMap_def,List.map_take] using List.rel_flatten (List.forall₂_take j.val rows)
  · have row := rows.get (i := j.val) (by simp [StackProof.roundBytes]) (by simp [StackProof.roundBytes])
    simp only [List.get_eq_getElem,List.getElem_map,roundOps,List.forall₂_cons] at row
    exact .cons row.1 .nil

attribute [local irreducible] Params.v1Modulus CheckpointTargetCheck.digest Kind14RetryProgram.keyWords in
theorem statement_paired (k : KeyInput) (f g : FoldClaim k.lane.types) (p q : Equiv.Perm Block)
    (hf : f.folds < 64) (hg : g.folds < 64) :
    List.Forall₂ Aligned (statementOps k f p) (statementOps k g q) := by
  let pp := fun (v : Equiv.Perm Block) => Duplex.bytesOfElems (List.ofFn ((Kind14RetryProgram.keyWords k).run v))
  have setup : Encoded (pp p) (pp q) := ⟨⟨_,_,rfl,rfl⟩,by simp [pp,Circuit.length_bytesOfElems]⟩
  have index (n : ℕ) (hn : n < 64) : wordBytes 8 n = Duplex.bytesOfElems [⟨n,hn.trans (by unfold Params.v1Modulus; decide : 64 < Params.v1Modulus)⟩] := by
    simp [Duplex.bytesOfElems]
  have ix : Encoded (wordBytes 8 f.folds) (wordBytes 8 g.folds) :=
    ⟨⟨_,_,index _ hf,index _ hg⟩,by simp only [length_wordBytes]⟩
  have width (u : AdaptiveFoldGame.FramedStateHash.Running) (v : Equiv.Perm Block) : ((CheckpointTargetCheck.digest u).run v).length = 4 := by
    rw [CheckpointTargetTrace.terminal_words]; rfl
  have digest : Encoded (Duplex.bytesOfElems ((CheckpointTargetCheck.digest f.running).run p))
      (Duplex.bytesOfElems ((CheckpointTargetCheck.digest g.running).run q)) :=
    ⟨⟨_,_,rfl,rfl⟩,by simp only [Circuit.length_bytesOfElems,width]⟩
  have state : Encoded (encodeFn (fun u : Fin Params.v1Modulus => wordBytes 8 u.val) _ f.fresh.2)
      (encodeFn (fun u : Fin Params.v1Modulus => wordBytes 8 u.val) _ g.fresh.2) :=
    ⟨⟨_,_,Circuit.encodeFn_wordBytes ..,Circuit.encodeFn_wordBytes ..⟩,by simp only [Circuit.encodeFn_wordBytes,Circuit.length_bytesOfElems,List.length_ofFn]⟩
  unfold statementOps statement laneStatementTranscript laneStatementAbsorbs
  split
  · exact .cons (absorb_aligned _ setup) (.cons (absorb_aligned _ ix) (.cons (absorb_aligned _ digest)
      (.cons (absorb_aligned _ (vec_encoded _ _)) .nil)))
  · exact .cons (absorb_aligned _ setup) (.cons (absorb_aligned _ ix) (.cons (absorb_aligned _ digest)
      (.cons (absorb_aligned _ (vec_encoded _ _)) (.cons (absorb_aligned _ state) .nil))))

theorem aligned_at_address (t : Fin Params.v1Modulus × Fin Params.v1Modulus)
    (a b : Transcript) (p q : Equiv.Perm Block) (h : List (Block × Block))
    (unique : RoK.ChainsUnique {Duplex.rootOf t} h) (aligned : List.Forall₂ Aligned a b)
    (left : ∀ e ∈ (RoK.Duplex.run (r := Duplex.rate) (Duplex.rootOf t) (a.map Duplex.opOf)).trace p, e ∈ h)
    (right : ∀ e ∈ (RoK.Duplex.run (r := Duplex.rate) (Duplex.rootOf t) (b.map Duplex.opOf)).trace q, e ∈ h)
    (same : (Duplex.run ⟨p⟩ t a).1.block = (Duplex.run ⟨q⟩ t b).1.block) : a = b := by
  let root := Duplex.rootOf t
  let ops := fun tr : Transcript => tr.map (Duplex.opOf (q := Params.v1Modulus))
  have chain (tr : Transcript) (v : Equiv.Perm Block)
      (logged : ∀ e ∈ (RoK.Duplex.run (r := Duplex.rate) root (ops tr)).trace v, e ∈ h) :
      RoK.backTrack {root} h (Duplex.run ⟨v⟩ t tr).1.block = .found (root,(RoK.Duplex.blocks (r := 12) root (ops tr)).reverse) := by
    simp only [Duplex.run_eq]
    exact RoK.Duplex.backTrack_run_end (O := ⇑v) (Finset.mem_singleton_self root) _ unique logged
  have one := chain a p left
  rw [same,chain b q right] at one
  have blocksEq : RoK.Duplex.blocks (r := 12) root (ops a) = RoK.Duplex.blocks (r := 12) root (ops b) := by simpa using one.symm
  have erased {a b : Transcript} (rel : List.Forall₂ Aligned a b) :
      (a.map (Duplex.opOf (q := Params.v1Modulus))).map RoK.SpongeOp.erase =
      (b.map (Duplex.opOf (q := Params.v1Modulus))).map RoK.SpongeOp.erase := by
    induction rel with
    | nil => rfl
    | cons he _ ih => exact congrArg₂ List.cons (erased_aligned he) ih
  have eq := RoK.Duplex.Layout.blocks_inj_same_schedule (r := Duplex.rate) (by decide) root (erased aligned) blocksEq
  apply fixed_schedule_opOf_injective (by decide : Params.v1Modulus ≤ 2^64) _ eq
  apply aligned.imp
  rintro _ _ ⟨lab,done | ⟨x,y,⟨xs,ys,l,r⟩,_⟩⟩
  · exact ⟨lab,Or.inl done⟩
  · exact ⟨lab,Or.inr ⟨x,y,xs,ys,l,r⟩⟩

theorem same_ops (k : KeyInput) (f g : FoldClaim k.lane.types) (p q : Equiv.Perm Block) (j : Fin 25)
    (hf : f.folds < 64) (hg : g.folds < 64)
    (h : List (Block × Block)) (unique : RoK.ChainsUnique {Duplex.rootOf (tag k.app (List.ofFn k.seed))} h)
    (left : ∀ e ∈ (calls k f p j).trace p, e ∈ h) (right : ∀ e ∈ (calls k g q j).trace q, e ∈ h)
    (same : address k f p j = address k g q j) :
    statementOps k f p = statementOps k g q ∧ beforeReply k f p j = beforeReply k g q j := by
  have statements := statement_paired k f g p q hf hg
  have al : List.Forall₂ Aligned (beforeReply k f p j) (beforeReply k g q j) := by
    rw [parts,parts]
    apply List.rel_append _ (paired k f g j)
    apply List.rel_append statements
    exact .cons (squeeze_aligned ..) (.cons (squeeze_aligned ..) (.cons (squeeze_aligned ..) .nil))
  have both := aligned_at_address _ _ _ p q h unique al left right same
  refine ⟨?_,both⟩
  rw [parts,parts] at both
  simp only [roundStart,List.append_assoc] at both
  have eqStart := congrArg (List.take (statementOps k f p).length) both
  rw [List.take_left,statements.length_eq,List.take_left] at eqStart
  exact eqStart

private theorem packed (k : KeyInput) (f : FoldClaim k.lane.types) (p : Equiv.Perm Block) (j : Fin 25) :
    CheckpointRound.extend (roundStart k f p) (f.proof.roundBytes.take (j.val+1)) =
      beforeReply k f p j ++ [CheckpointRoundBlock.request] := by
  rw [CheckpointRoundBlock.take_parts k.app (List.ofFn k.seed) j f]
  simp only [beforeReply,CheckpointRound.extend,List.map_append,List.map_cons,List.map_nil,List.flatten_append,
    List.flatten_cons,List.flatten_nil,List.append_nil,roundOps,CheckpointRoundBlock.request,List.append_assoc,List.cons_append,List.nil_append]

attribute [local irreducible] Params.v1Modulus Kind14RetryProgram.keyWords CheckpointTargetCheck.digest in
theorem inputs (k : KeyInput) (f g : FoldClaim k.lane.types) (p q : Equiv.Perm Block) (j : Fin 25)
    (st : fileStatement k.app (List.ofFn k.seed) f = fileStatement k.app (List.ofFn k.seed) g)
    (saved : f.witness = g.witness) (base : statementOps k f p = statementOps k g q)
    (ops : beforeReply k f p j = beforeReply k g q j)
    (logged : ∀ e ∈ (calls k f p j).trace p, q e.1 = e.2) : RoundPrefix k f g p q j := by
  let t := tag k.app (List.ofFn k.seed)
  let start := statementOps k f p
  let stop := beforeReply k f p j
  have prior (tr : Transcript) (n : ℕ) (incl : tr <+: stop) :
      Duplex.oracle ⟨p⟩ t tr n = Duplex.oracle ⟨q⟩ t tr n :=
    (CheckpointBlockPrior.earlier_reply t tr stop incl p q logged n).symm
  have startIncl : roundStart k f p <+: stop := ⟨_,parts ..⟩
  have init (v : Equiv.Perm Block) (g : FoldClaim k.lane.types) :
      let H := Duplex.oracle ⟨v⟩ t
      let a := statementOps k g v
      let c := verifierChallenges k g v
      c.α = sampleEs Params.v1Modulus 2 25 (H (a ++ [reqα]) 400) ∧
        c.βlo = sampleEs Params.v1Modulus 2 6 (H (a ++ [reqα,reqβ]) 96) ∧
        c.γ = sampleE Params.v1Modulus 2 (H (roundStart k g v) 16) := by
    simp only [verifierChallenges,laneChallenges,LaneReplyFork.withOracle_reads,Transcript.squeeze,
      statementOps,statement,roundStart,reqα,reqβ,reqγ,squeeze,List.append_assoc]
    exact ⟨rfl,rfl,rfl⟩
  have startEq : roundStart k f p = roundStart k g q := by simp only [roundStart,base]
  have a := prior (start ++ [reqα]) 400 ((show start ++ [reqα] <+: roundStart k f p from
    ⟨[reqβ,reqγ],by simp [roundStart,start,List.append_assoc]⟩).trans startIncl)
  have b := prior (start ++ [reqα,reqβ]) 96 ((show start ++ [reqα,reqβ] <+: roundStart k f p from
    ⟨[reqγ],by simp [roundStart,start,List.append_assoc]⟩).trans startIncl)
  have c := prior _ 16 startIncl
  have rows : f.proof.roundBytes.take (j.val+1) = g.proof.roundBytes.take (j.val+1) := by
    have equal := (packed k f p j).trans ((congrArg (· ++ [CheckpointRoundBlock.request]) ops).trans (packed k g q j).symm)
    simpa only [CheckpointRound.messages,startEq,List.append_right_inj] using congrArg HistoryCheckpointBytes.absorbed equal
  have key : CheckpointRound.addr k.app (List.ofFn k.seed) f j = CheckpointRound.addr k.app (List.ofFn k.seed) g j := by
    simp only [CheckpointRound.addr,HistoryReplayGammaLimit.address,rows,st]
  refine ⟨st,saved,(init p f).1.trans ?_,(init p f).2.1.trans ?_,(init p f).2.2.trans ?_,
    CheckpointRound.typed_messages k.app (List.ofFn k.seed) f g j key,?_⟩
  · rw [(init q g).1,←base]
    exact congrArg _ a
  · rw [(init q g).2.1,←base]
    exact congrArg _ b
  · rw [(init q g).2.2,←startEq]
    exact congrArg _ c
  · intro i lt
    have atRound (u : FoldClaim k.lane.types) (v : Equiv.Perm Block) :
        (verifierChallenges k u v).ρ i = sampleE Params.v1Modulus 2 (Duplex.oracle ⟨v⟩ t
          (CheckpointRound.extend (roundStart k u v) (u.proof.roundBytes.take (i.val+1))) 16) := by
      simp only [verifierChallenges,laneChallenges,LaneReplyFork.withOracle_reads,Transcript.squeeze]
      apply CheckpointRound.sample_at
      simp [StackProof.roundBytes]
    have earlier := congrArg (List.take (i.val+1)) rows
    simp only [List.take_take,Nat.min_eq_left (show i.val+1 ≤ j.val+1 by omega)] at earlier
    rw [atRound,atRound,←startEq,←earlier]
    apply congrArg
    apply prior
    have take := List.take_prefix (i.val+1) (f.proof.roundBytes.take j.val)
    rw [List.take_take,Nat.min_eq_left (show i.val+1 ≤ j.val by omega)] at take
    obtain ⟨rest,eq⟩ := (take.map roundOps).flatten
    exact ⟨rest ++ [absorb "sum/round" (f.proof.roundBytes[j.val]'(by simp [StackProof.roundBytes]))],by simp only [stop,beforeReply,CheckpointRound.extend,←eq,List.append_assoc]⟩

theorem physical_prefix (k : KeyInput) (f g : FoldClaim k.lane.types) (p q : Equiv.Perm Block) (j : Fin 25)
    (hf : f.folds < 64) (hg : g.folds < 64)
    (st : fileStatement k.app (List.ofFn k.seed) f = fileStatement k.app (List.ofFn k.seed) g)
    (saved : f.witness = g.witness) (h : List (Block × Block))
    (unique : RoK.ChainsUnique {Duplex.rootOf (tag k.app (List.ofFn k.seed))} h)
    (left : ∀ e ∈ (calls k f p j).trace p, e ∈ h) (right : ∀ e ∈ (calls k g q j).trace q, e ∈ h)
    (same : address k f p j = address k g q j)
    (logged : ∀ e ∈ (calls k f p j).trace p, q e.1 = e.2) : RoundPrefix k f g p q j := by
  obtain ⟨base,ops⟩ := same_ops k f g p q j hf hg h unique left right same
  exact inputs k f g p q j st saved base ops logged

theorem physical_difference (k : KeyInput) (f g : FoldClaim k.lane.types)
    (p q : Equiv.Perm Block) (j : Fin 25) (hf : f.folds < 64) (hg : g.folds < 64)
    (st : fileStatement k.app (List.ofFn k.seed) f = fileStatement k.app (List.ofFn k.seed) g)
    (saved : f.witness = g.witness) (h : List (Block × Block))
    (unique : RoK.ChainsUnique {Duplex.rootOf (tag k.app (List.ofFn k.seed))} h)
    (left : ∀ e ∈ (calls k f p j).trace p, e ∈ h) (right : ∀ e ∈ (calls k g q j).trace q, e ∈ h)
    (same : address k f p j = address k g q j)
    (logged : ∀ e ∈ (calls k f p j).trace p, q e.1 = e.2) :
    difference k f p j = difference k g q j :=
  same_difference k f g p q j (physical_prefix k f g p q j hf hg st saved h unique left right same logged)

open CheckpointOriginalStack CheckpointSetupProjection

theorem through_query (k : KeyInput) (f : FoldClaim k.lane.types) (p : Equiv.Perm Block) (j : Fin 25) :
    (calls k f p j).trace p ++ [(address k f p j,p (address k f p j))] <+: (stackingCalls k f p).trace p := by
  have more := ((List.take_prefix (j.val+1) f.proof.roundBytes).map roundOps).flatten
  obtain ⟨rest,hr⟩ := more
  have splitOps : stackingPrefix k f p = beforeReply k f p j ++
      ([CheckpointRoundBlock.request] ++ rest ++ [absorb "sum/values" f.proof.valueBytes]) := by
    have full := packed k f p j
    simp only [stackingPrefix,roundSuffix,List.flatMap_def,←hr,CheckpointRound.extend,roundStart,List.append_assoc] at full ⊢
    simp only [←List.append_assoc] at full ⊢
    rw [full]
  rw [stackingCalls,splitOps,List.map_append,RoK.Duplex.run,CheckpointBlockCoverage.fold_trace]
  let a := calls k f p j
  have state : (a.run p).1 = (Duplex.run ⟨p⟩ (tag k.app (List.ofFn k.seed)) (beforeReply k f p j)).1 :=
    congrArg Prod.fst (Duplex.run_eq ⟨p⟩ _ _).symm
  have full : (a.run p).1.squeezePos = Fin.last 12 := by
    rw [state]
    simp [beforeReply,Duplex.run,List.foldl_append,Duplex.step,Duplex.opOf,absorb,RoK.Duplex.step,RoK.Duplex.absorb]
    rfl
  change _ <+: a.trace p ++ _
  simp only [List.cons_append,List.map_cons,List.foldlM_cons,RoK.OracleComp.bind_eq,RoK.OracleComp.trace_bind]
  have op : Duplex.opOf (q := Params.v1Modulus) CheckpointRoundBlock.request = .squeeze 2 := rfl
  rw [op]
  have first : (RoK.Duplex.step (a.run p) (.squeeze 2)).trace p = [(address k f p j,p (address k f p j))] := by
    simp only [RoK.Duplex.step,RoK.OracleComp.trace_map]
    rw [CheckpointRoundBlock.squeezeTwo _ full]
    change [((a.run p).1.block,p (a.run p).1.block)] = _
    rw [state]
    rfl
  change _ <+: a.trace p ++ ((RoK.Duplex.step (a.run p) (.squeeze 2)).trace p ++ _)

  rw [first,←List.append_assoc]
  exact List.prefix_append ..

open AdaptiveFoldGame AdaptiveFoldGame.Kind14History CheckpointOriginalFoldTrace RoK.PermQuery in
theorem accepted_prefix_log (h : List (Block × Block)) (z : Seed) (A : Producer) (allowance : ℕ)
    (q : Equiv.Perm Block) (s : Submission)
    (c : Claim (s.key z).lane.types (s.key z).lane.types.RunningWitness)
    (proof : FinalProof (s.key z).lane.types (s.key z).lane.types.RunningWitness) (j : Fin 25)
    (decoded : Kind14Arguments.decode (A.run (answer q)) = some s) (read : s.read z = some c)
    (has : c.proof = some proof) (pass : (inspect z (A.run (answer q)) allowance).run q = true) :
    let k := s.key z
    let f := input k c.steps proof
    ∀ e ∈ (CheckpointRoundPrefixMatch.calls k f q j).trace q,
      e ∈ RoK.known h ((program z A allowance).trace (answer q)) := by
  intro k f e he
  apply accepted_log h z A allowance q s c proof decoded read has pass
  apply CheckpointComputeTrace.compute_final_trace
  apply (stacking_trace k f q).subset
  exact List.mem_append_left _ ((through_query k f q j).subset (List.mem_append_left _ he))

open AdaptiveFoldGame AdaptiveFoldGame.Kind14History CheckpointOriginalFoldTrace RoK.PermQuery
  CheckpointChainOrigin RoK.SelectedCheckpoint in
theorem before_located (h : List (Block × Block)) (z : Seed) (A : Producer) (allowance : ℕ)
    (p : Equiv.Perm Block) (s : Submission)
    (c : Claim (s.key z).lane.types (s.key z).lane.types.RunningWitness)
    (proof : FinalProof (s.key z).lane.types (s.key z).lane.types.RunningWitness) (prefixCalls : List (Block × Block)) (x : Block)
    (decoded : Kind14Arguments.decode (A.run (answer p)) = some s) (read : s.read z = some c)
    (has : c.proof = some proof) (pass : (CheckpointOriginalFoldTrace.inspect z (A.run (answer p)) allowance).run p = true)
    (ordered : ¬ Unordered h z A allowance p) :
    let k := s.key z
    let f := input k c.steps proof
    (prefixCalls ++ [(x,p x)]).Sublist (foldTrace k f (CheckpointComputeTrace.finalSuffix k f) p) →
    ∀ cp, (RoK.SelectedCheckpoint.inspect x A h).run (answer p) = .found cp →
      ∀ e ∈ prefixCalls, e ∈ cp.before := by
  intro k f earlier cp found
  obtain ⟨pre,rest,split,hist,fresh⟩ := CheckpointOriginalSite.cut h p x A cp found
  have good : (foldTrace k f (CheckpointComputeTrace.finalSuffix k f) p).Sublist
      (newForward h ((program z A allowance).trace (answer p))) := by
    by_contra bad
    exact ordered ⟨pass,s,c,proof,decoded,read,has,bad⟩
  have sub := earlier.trans good
  rw [CheckpointOriginalFoldTrace.program,RoK.OracleComp.trace_bind,split,List.append_assoc,List.cons_append] at sub
  have prior := CheckpointOriginalSite.earlier h pre _ _ x (p x) (hist ▸ fresh) sub
  intro e he
  rw [hist]
  exact CheckpointDigestPrefix.forward_known _ _ _ (prior.subset he)

open AdaptiveFoldGame AdaptiveFoldGame.Kind14History CheckpointOriginalFoldTrace RoK.PermQuery
  CheckpointChainOrigin RoK.SelectedCheckpoint in
theorem original_recorded (h : List (Block × Block)) (z : Seed) (A : Producer) (allowance : ℕ)
    (p : Equiv.Perm Block) (s : Submission)
    (c : Claim (s.key z).lane.types (s.key z).lane.types.RunningWitness)
    (proof : FinalProof (s.key z).lane.types (s.key z).lane.types.RunningWitness) (j : Fin 25)
    (decoded : Kind14Arguments.decode (A.run (answer p)) = some s) (read : s.read z = some c)
    (has : c.proof = some proof) (pass : (CheckpointOriginalFoldTrace.inspect z (A.run (answer p)) allowance).run p = true)
    (ordered : ¬ Unordered h z A allowance p) :
    let k := s.key z
    let f := input k c.steps proof
    let x := address k f p j
    ∀ cp, (RoK.SelectedCheckpoint.inspect x A h).run (answer p) = .found cp →
      ∀ e ∈ (CheckpointRoundPrefixMatch.calls k f p j).trace p, e ∈ cp.before := by
  intro k f x
  exact before_located h z A allowance p s c proof _ x decoded read has pass ordered
    ((through_query k f p j).sublist.trans ((List.prefix_append ..).sublist.trans (stacking_trace k f p).sublist))

open RoK.PermQuery Finset
attribute [local irreducible] Params.v1Modulus

def Changed {α : Type} (k : KeyInput) (h : List (Block × Block))
    (A : RoK.OracleComp (RoK.PermQuery Block) Block α) (q : Equiv.Perm Block) : Prop :=
  ∃ (f g : FoldClaim k.lane.types) (p : Equiv.Perm Block) (j : Fin 25),
    f.folds < 64 ∧ g.folds < 64 ∧
    fileStatement k.app (List.ofFn k.seed) f = fileStatement k.app (List.ofFn k.seed) g ∧
    f.witness = g.witness ∧ address k f p j = address k g q j ∧
    (∀ e ∈ (calls k f p j).trace p, e ∈ h) ∧
    (∀ e ∈ (calls k g q j).trace q, e ∈ RoK.known h (A.trace (answer q))) ∧
    ¬ RoundPrefix k f g p q j

theorem changed_rate {α : Type} (k : KeyInput) (h : List (Block × Block))
    (ref : Equiv.Perm Block) (consistent : RoK.Agrees ref h)
    (unique : RoK.ChainsUnique {Duplex.rootOf (tag k.app (List.ofFn k.seed))} h)
    (A : RoK.OracleComp (RoK.PermQuery Block) Block α) (n : ℕ) (budget : A.QueryBound n) :
    (#{q : Equiv.Perm Block | RoK.Agrees q h ∧ Changed k h A q} : ℚ) /
      #{q : Equiv.Perm Block | RoK.Agrees q h} ≤
      RoK.permEscapeSum (fun i => (2*i+1+1)*Params.v1Modulus^12) (Fintype.card Block) (RoK.dom h).card n := by
  let roots : Finset (Fin Duplex.capacity → Fin Params.v1Modulus) := {Duplex.rootOf (tag k.app (List.ofFn k.seed))}
  have positive : 0 < #{q : Equiv.Perm Block | RoK.Agrees q h} :=
    card_pos.mpr ⟨ref,mem_filter.mpr ⟨mem_univ _,consistent⟩⟩
  apply (div_le_iff₀ (by exact_mod_cast positive)).mpr
  apply le_trans _ (RoK.card_permEscapes_le_of_agrees (RoK.capEsc roots) _ _ budget h)
  · apply Nat.cast_le.mpr
    apply card_le_card
    intro q member
    obtain ⟨agree,f,g,p,j,hf,hg,st,saved,same,left,right,changed⟩ := (mem_filter.mp member).2
    refine mem_filter.mpr ⟨mem_univ _,agree,?_⟩
    by_contra clean
    rw [RoK.permEscapes_iff_traceEscapes] at clean
    have joined := RoK.chainsUnique_known (σ := q) (fun _ he => RoK.OracleComp.eq_of_mem_trace (A := A) he) agree unique clean
    exact changed (physical_prefix k f g p q j hf hg st saved _ joined
      (fun e he => RoK.mem_known.mpr (.inl (left e he))) right same (fun e he => agree e (left e he)))
  · intro m t _
    simpa [roots] using RoK.card_capEsc_le roots m t

end ProtogaLattice.Exec.IVC.CheckpointRoundPrefixMatch
