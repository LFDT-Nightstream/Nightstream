import ProtogaLattice.Proofs.History.Checkpoint.Replay.FinalRowMatch
import ProtogaLattice.Proofs.History.Checkpoint.Replay.Statement.Visit

/-! # Stacking evidence on the terminal packet -/

namespace ProtogaLattice.Exec.IVC.CheckpointTerminalStatement
open LaneCost Protocols.IVC CheckpointDeciderLine CheckpointOriginalInitial CheckpointTerminalSigma
  CheckpointPermutation CheckpointRoundOrder AdaptiveFoldGame.HistoryFoldCollision
open scoped Classical
attribute [local instance] Circuit.fact_nonSquare_v1
attribute [local irreducible] Params.v1Modulus Kind14RetryProgram.keyWords CheckpointTargetCheck.digest
private theorem field_inj {u v : Fin Params.v1Modulus} (eq : wordBytes 8 u.val = wordBytes 8 v.val) : u = v := by
  have hq : Params.v1Modulus ≤ 2^64 := by unfold Params.v1Modulus; decide
  have a := (decodeCoeff_eq_some hq _ u).mpr eq
  have b := (decodeCoeff_eq_some hq _ v).mpr rfl
  exact Option.some.inj (a.symm.trans b)

theorem statement_fields (k : KeyInput) (f g : FoldClaim k.lane.types) (p q : Equiv.Perm Block)
    (hf : f.folds < 64) (hg : g.folds < 64) (same : statementOps k f p = statementOps k g q) :
    f.folds = g.folds ∧ f.fresh = g.fresh ∧ (CheckpointTargetCheck.digest f.running).run p =
      (CheckpointTargetCheck.digest g.running).run q := by
  have hq : 64 < Params.v1Modulus := by unfold Params.v1Modulus; decide
  have ix (eq : wordBytes 8 f.folds = wordBytes 8 g.folds) : f.folds = g.folds :=
    congrArg Fin.val (field_inj (u := ⟨_,hf.trans hq⟩) (v := ⟨_,hg.trans hq⟩) eq)
  have dig {a b : List (Fin Params.v1Modulus)} (eq : Duplex.bytesOfElems a = Duplex.bytesOfElems b) : a = b := by
    simpa only [Circuit.elemsOfBytes_bytesOfElems (by unfold Params.v1Modulus; decide : Params.v1Modulus ≤ 2^64)] using
      congrArg (Duplex.elemsOfBytes (q := Params.v1Modulus)) eq
  unfold statementOps statement laneStatementTranscript laneStatementAbsorbs at same
  split at same
  next zero =>
    simp only [List.append_nil,List.foldl_cons,List.foldl_nil,Transcript.absorb,List.nil_append,List.cons_append,
      List.cons.injEq,Op.mk.injEq,true_and,and_true,fileStatement] at same
    obtain ⟨_,index,digest,fresh⟩ := same
    refine ⟨ix index,Prod.ext (CheckpointRingCausal.vec_inj fresh) ?_,dig digest⟩
    funext i
    have hi := i.isLt
    change i.val < k.lane.dk.cs.w + k.lane.dk.cs.w at hi
    change k.lane.dk.cs.w = 0 at zero
    omega
  next =>
    simp only [List.foldl_cons,List.foldl_nil,Transcript.absorb,List.nil_append,List.cons_append,
      List.cons.injEq,Op.mk.injEq,true_and,and_true,fileStatement] at same
    obtain ⟨_,index,digest,fresh,state⟩ := same
    refine ⟨ix index,Prod.ext (CheckpointRingCausal.vec_inj fresh) ?_,dig digest⟩
    exact VerifierCompact.encodeFn_injective (fun _ _ eq => field_inj eq) (fun a => length_wordBytes 8 a.val) _ state

theorem of_stacking_prefix (k : KeyInput) (f g : FoldClaim k.lane.types) (p q : Equiv.Perm Block)
    (hf : f.folds < 64) (hg : g.folds < 64) (stack : CheckpointOriginalStack.stackingPrefix k f p = CheckpointOriginalStack.stackingPrefix k g q) :
    fileStatement k.app (List.ofFn k.seed) f = fileStatement k.app (List.ofFn k.seed) g ∨
      (f.running ≠ g.running ∧ (CheckpointTargetCheck.digest f.running).run p = (CheckpointTargetCheck.digest g.running).run q) := by
  have size := (CheckpointRoundPrefixMatch.statement_paired k f g p q hf hg).length_eq
  have cut := congrArg (List.take (statementOps k f p).length) stack
  simp only [CheckpointOriginalStack.stackingPrefix,List.append_assoc] at cut
  rw [List.take_left,size,List.take_left] at cut
  obtain ⟨index,fresh,digest⟩ := statement_fields k f g p q hf hg cut
  by_cases run : f.running = g.running
  · left
    simp only [fileStatement,index,fresh,run]
  · exact .inr ⟨run,digest⟩

theorem of_sigma_ops (k : KeyInput) (f g : FoldClaim k.lane.types) (p q : Equiv.Perm Block)
    (hf : f.folds < 64) (hg : g.folds < 64) (same : ops k f p = ops k g q) :
    fileStatement k.app (List.ofFn k.seed) f = fileStatement k.app (List.ofFn k.seed) g ∨
      (f.running ≠ g.running ∧ (CheckpointTargetCheck.digest f.running).run p = (CheckpointTargetCheck.digest g.running).run q) := by
  have claims : beforeClaims k f p = beforeClaims k g q := by simpa [ops] using congrArg List.dropLast same
  have stack : CheckpointOriginalStack.stackingPrefix k f p = CheckpointOriginalStack.stackingPrefix k g q := by simpa [beforeClaims] using claims
  exact of_stacking_prefix k f g p q hf hg stack

theorem at_sigma (k : KeyInput) (f g : FoldClaim k.lane.types) (p q : Equiv.Perm Block)
    (hf : f.folds < 64) (hg : g.folds < 64) (h : List (Block × Block))
    (unique : RoK.ChainsUnique {Duplex.rootOf (tag k.app (List.ofFn k.seed))} h)
    (left : ∀ e ∈ (calls k f p).trace p, e ∈ h) (right : ∀ e ∈ (calls k g q).trace q, e ∈ h)
    (site : sigmaSite k f p = sigmaSite k g q) :
    fileStatement k.app (List.ofFn k.seed) f = fileStatement k.app (List.ofFn k.seed) g ∨
      (f.running ≠ g.running ∧ (CheckpointTargetCheck.digest f.running).run p = (CheckpointTargetCheck.digest g.running).run q) := by
  have block (v : Equiv.Perm Block) (t : CheckpointFinalBlock.F × CheckpointFinalBlock.F)
      (pre : Transcript) (payload : List UInt8) :
      (Duplex.run ⟨v⟩ t (pre ++ [HistoryAddressPrefixes.absorb "sum/claims" payload])).1.block =
        CheckpointFinalBlock.input v t pre payload := by
    simp only [CheckpointFinalBlock.input, CheckpointFinalBlock.absorbed, Duplex.run_eq,
      List.map_append, List.map_cons, List.map_nil, HistoryAddressPrefixes.absorb, Duplex.opOf]
  apply of_sigma_ops k f g p q hf hg
  apply CheckpointRoundPrefixMatch.aligned_at_address _ _ _ p q h unique (aligned_ops k f g p q hf hg) left right
  simpa only [ops, block, sigmaSite] using! site

open CheckpointFullOutput CheckpointOriginalFoldTrace RoK.PermQuery
open CheckpointSetupProjection CheckpointTargetCheck RoK CheckpointPresetReturn

theorem original_digest (k : KeyInput) (f : FoldClaim k.lane.types) (h : Hist Block) (A : Producer)
    (allowance total : ℕ) (p : Equiv.Perm Block) (x : Block) (cp : SelectedCheckpoint.Site Block (List Bool))
    (read : readFold k.seed (A.run (answer p)) = some ⟨k,f⟩)
    (pass : (CheckpointOriginalVerifier.inspect k.seed (A.run (answer p)) allowance total).run p = true)
    (found : (SelectedCheckpoint.inspect x A h).run (answer p) = .found cp)
    (first : ∃ a, (foldTrace k f (CheckpointComputeTrace.finalSuffix k f) p).head? = some (a,p a) ∧ (a,p a) ∈ cp.before)
    (stable : ¬ CheckpointOriginalDigest.Changed .running h k.seed A allowance p) (q : Completion cp.before) :
    (digest f.running).run q.val = (digest f.running).run p := by
  obtain ⟨pr,rest,split,hist,_⟩ := CheckpointOriginalSite.cut h p x A cp found
  obtain ⟨a,head,seen⟩ := first
  have old : a ∈ dom (known h pr) := List.mem_toFinset.mpr (List.mem_map.mpr ⟨_,hist ▸ seen,rfl⟩)
  obtain ⟨z,app⟩ := k
  simp only [readFold,Option.bind_eq_bind,Option.bind_eq_some_iff] at read
  obtain ⟨s,decoded,c,read,g,has,eq⟩ := read
  split at eq
  · contradiction
  next nz =>
    have accepted := ((CheckpointOriginalVerifier.positive_replay z _ s allowance total c g p decoded read has
      (Nat.pos_of_ne_zero nz)).mp pass).2.2
    cases Option.some.inj eq
    by_contra ne
    apply stable
    refine ⟨accepted,s,c,g,decoded,read,has,pr,_,a,q.val,split,head,old,hist ▸ q.property,?_⟩
    simpa only [CheckpointDigestPrefix.computation,CheckpointDigestPrefix.root,CheckpointDigestPrefix.words,digest] using ne

theorem sigma_first (k : KeyInput) (f : FoldClaim k.lane.types) (p : Equiv.Perm Block) :
    ∃ a, (foldTrace k f (CheckpointComputeTrace.finalSuffix k f) p).head? = some (a,p a) ∧
      (a,p a) ∈ (calls k f p).trace p := by
  let tail := CheckpointRoundOrder.roundSuffix k f ++ [HistoryAddressPrefixes.absorb "sum/values" f.proof.valueBytes,
    HistoryAddressPrefixes.squeeze "sum/lambda" kindE 3, HistoryAddressPrefixes.absorb "sum/claims" f.proof.claimBytes]
  obtain ⟨a,first,_⟩ := CheckpointSetupAddress.physical_first (fileStatement k.app (List.ofFn k.seed) f)
    ((Kind14RetryProgram.keyWords k).run p) ((digest f.running).run p) (by rw [CheckpointTargetTrace.terminal_words]; rfl)
    (Duplex.rootOf (tag k.app (List.ofFn k.seed))) p tail
  have head : ((calls k f p).trace p).head? = some (a,p a) := by
    simpa only [CheckpointTerminalSigma.calls,ops,beforeClaims,CheckpointOriginalStack.stackingPrefix,statementOps,statement,tail,List.append_assoc,List.cons_append,List.nil_append,Exec.Duplex.rate,Exec.Duplex.capacity] using first
  obtain ⟨rest,full⟩ := through_query k f p
  refine ⟨a,?_,List.mem_of_mem_head? head⟩
  rw [←full]
  simp only [List.head?_append,head,Option.some_or]

noncomputable def checkDigest (bytes : List UInt8) : Kind14RetryProgram.Program Bool :=
  match CheckpointPhysicalReport.decode bytes with
  | some (.digest u v) => (digest u).bind fun left =>
      (fun right => decide (u ≠ v ∧ left = right)) <$> digest v
  | _ => .pure false

theorem check_calls (bytes : List UInt8) : (checkDigest bytes).QueryBound 330 := by
  unfold checkDigest
  split
  next u v _ => exact (digest_calls u).bind (RoK.OracleComp.Ensures.of_forall (fun _ => trivial) _) (fun _ _ => (digest_calls v).map)
  next => exact .pure _ _

theorem checked_pair (u v : CheckpointPhysicalReport.Acc) (q : Equiv.Perm Block) :
    (checkDigest (CheckpointPhysicalReport.encode (.digest u v))).run q = true ↔ u ≠ v ∧ (digest u).run q = (digest v).run q := by
  simp only [checkDigest,CheckpointPhysicalReport.decode_encode,RoK.OracleComp.run_bind,RoK.OracleComp.run_map,decide_eq_true_eq]

theorem deployed_pair (k : KeyInput) (u v : CheckpointPhysicalReport.Acc) :
    let bytes := CheckpointPhysicalReport.encode (.digest u v)
    (checkDigest bytes).run CheckpointDeployedWorld.world = CheckpointPhysicalReport.checkBytes k.app (List.ofFn k.seed) bytes := by
  intro bytes
  apply Bool.eq_iff_iff.mpr
  rw [checked_pair]
  simp only [bytes,CheckpointPhysicalReport.checkBytes,CheckpointPhysicalReport.decode_encode,Option.any_some,
    CheckpointPhysicalReport.digest_iff,CheckpointPhysicalReport.digest_deployed]
  have deployed (w : CheckpointPhysicalReport.Acc) : (digest w).run CheckpointDeployedWorld.world = Circuit.laneAccDigest 2 Params.v1.words w := by
    unfold digest
    rfl
  rw [deployed,deployed]
  apply and_congr_right
  intro _
  constructor
  · exact congrArg Duplex.bytesOfElems
  · intro eq
    have out := congrArg (Duplex.elemsOfBytes (q := Params.v1Modulus)) eq
    simpa only [Circuit.elemsOfBytes_bytesOfElems (by unfold Params.v1Modulus; decide : Params.v1Modulus ≤ 2^64)] using out

section
open AdaptiveFoldGame CheckpointBlockExposure CheckpointFirstSumcheck CheckpointReachedPair CheckpointOriginalInitial
open CheckpointInitialWalk CheckpointSetupFold

private theorem statement_or_report (k : KeyInput) (f g : FoldClaim k.lane.types) (p q : Equiv.Perm Block)
    (hf : f.folds < 64) (hg : g.folds < 64) (h : Hist Block)
    (left : ∀ e ∈ (selectInput k f).trace p, e ∈ h) (agree : RoK.Agrees q h)
    (log : Hist Block) (sub : ∀ e ∈ h, e ∈ log)
    (unique : RoK.ChainsUnique {Duplex.rootOf (tag k.app (List.ofFn k.seed))} log)
    (right : ∀ e ∈ foldTrace k g [] q, e ∈ log) (addr : (initialState k f p).block = (initialState k g q).block) :
    fileStatement k.app (List.ofFn k.seed) f = fileStatement k.app (List.ofFn k.seed) g ∨
      (checkDigest (CheckpointPhysicalReport.encode (.digest f.running g.running))).run q = true := by
  simp only [selectInput,RoK.OracleComp.bind_eq,RoK.OracleComp.trace_bind,RoK.OracleComp.trace_map] at left
  have kept := (CheckpointFinalBlock.replay_trace (digest f.running) p q fun e he =>
    agree e (left e (List.mem_append_right _ (List.mem_append_left _ he)))).1
  have ops := CheckpointRoundPrefixMatch.aligned_at_address _ _ _ p q log unique
    (CheckpointRoundPrefixMatch.statement_paired k f g p q hf hg)
    (fun e he => sub e (left e (List.mem_append_right _ (List.mem_append_right _ he))))
    (fun e he => right e (by simpa only [foldTrace,List.append_nil,statementOps,statement] using he)) addr
  obtain ⟨index,fresh,eq⟩ := statement_fields k f g p q hf hg ops
  by_cases same : f.running = g.running
  · left; simp only [fileStatement,index,fresh,same]
  · exact .inr ((checked_pair _ _ q).mpr ⟨same,kept.trans eq⟩)

noncomputable def packetProgram (k : KeyInput) (stage : Stage k) :=
  forward (simulateQ (lower k.app (List.ofFn k.seed)) (CheckpointReachedPair.packet k stage))

private noncomputable def packetFold (k : KeyInput) (allowance : ℕ) (bs : List Bool) :=
  match CheckpointPending.readPacket k bs with
  | none => RoK.OracleComp.pure none
  | some g => limited k g allowance

noncomputable def checkedStage (k : KeyInput) (stage : Stage k) (allowance : ℕ) :=
  (packetProgram k stage).bind fun bs => (fun _ => bs) <$> (packetFold k allowance bs).mapQuery (Sum.inl : Block → PermQuery Block)

theorem checkedStage_value (k : KeyInput) (stage : Stage k) (allowance : ℕ) (p : Equiv.Perm Block) :
    (checkedStage k stage allowance).run (answer p) = stageBytes k stage p := by
  simp only [checkedStage,RoK.OracleComp.run_bind,RoK.OracleComp.run_map]
  exact forward_run ..

theorem checkedStage_forward (k : KeyInput) (stage : Stage k) (allowance : ℕ) :
    CheckpointPairOracle.Forward (checkedStage k stage allowance) := by
  apply CheckpointPairOracle.forward_bind (CheckpointPairOracle.of_lowered _) _
  intro bs
  apply CheckpointPairOracle.forward_map
  generalize packetFold k allowance bs = P
  induction P with
  | pure => exact .pure _
  | query x next ih => exact .ask x _ ih

theorem stage_calls (k : KeyInput) (stage : Stage k) (allowance queries : ℕ)
    (budget : (packetProgram k stage).QueryBound queries) : (checkedStage k stage allowance).QueryBound (queries+allowance) := by
  apply budget.bind (RoK.OracleComp.Ensures.of_forall (fun _ => trivial) _)
  intro bs _
  apply RoK.OracleComp.QueryBound.map
  apply RoK.OracleComp.QueryBound.mapQuery
  unfold packetFold
  split
  · exact .pure _ _
  · exact CheckpointPairFuel.cutoff_bound ..

theorem stage_read (k : KeyInput) (stage : Stage k) (p : Equiv.Perm Block)
    (g : FoldClaim k.lane.types) (allowance : ℕ) {u} (rd : CheckpointPending.readPacket k (stageBytes k stage p) = some g)
    (ok : (limited k g allowance).run p = some u) {e}
    (seen : e ∈ (_root_.OracleComp.runLog (answers p) (compute k g)).map (fun v => (v.1,v.2))) :
    (.inl e.1,e.2) ∈ (checkedStage k stage allowance).trace (answer p) := by
  rw [checkedStage,RoK.OracleComp.trace_bind,RoK.OracleComp.trace_map,RoK.OracleComp.trace_mapQuery]
  apply List.mem_append_right
  apply List.mem_map.mpr
  refine ⟨e,?_,rfl⟩
  change e ∈ (packetFold k allowance ((packetProgram k stage).run (answer p))).trace p
  rw [show (packetProgram k stage).run (answer p) = stageBytes k stage p from forward_run ..]
  simpa only [packetFold,rd,CheckpointComputeTrace.limited_trace k g p allowance u ok] using seen

theorem stage_log (k : KeyInput) (stage : Stage k) (h : Hist Block) (p : Equiv.Perm Block)
    (g : FoldClaim k.lane.types) (allowance : ℕ) {u} (rd : CheckpointPending.readPacket k (stageBytes k stage p) = some g)
    (ok : (limited k g allowance).run p = some u) {e}
    (seen : e ∈ (_root_.OracleComp.runLog (answers p) (compute k g)).map (fun v => (v.1,v.2))) :
    e ∈ known h ((checkedStage k stage allowance).trace (answer p)) := by
  exact mem_known.mpr (.inr ⟨_,stage_read k stage p g allowance rd ok seen,rfl⟩)

private theorem packet_statement_le (k : KeyInput) (stage : Stage k) (f : FoldClaim k.lane.types) (p : Equiv.Perm Block)
    (h : Hist Block) (hf : f.folds < 64)
    (unique : ChainsUnique {Duplex.rootOf (tag k.app (List.ofFn k.seed))} h)
    (logged : ∀ e ∈ (selectInput k f).trace p, e ∈ h) (allowance : ℕ) (q : Completion h) :
    (if ∃ (g : FoldClaim k.lane.types) (u : k.lane.types.Running),
      CheckpointPending.readPacket k (stageBytes k stage q.val) = some g ∧ g.folds < 64 ∧
      (limited k g allowance).run q.val = some u ∧ (initialState k g q.val).block = (initialState k f p).block ∧
      fileStatement k.app (List.ofFn k.seed) f ≠ fileStatement k.app (List.ofFn k.seed) g ∧
      (checkDigest (CheckpointPhysicalReport.encode (.digest f.running g.running))).run q.val = false then (1:ℝ) else 0) ≤
      @ite ℝ (PermEscapes (capEsc {Duplex.rootOf (tag k.app (List.ofFn k.seed))}) (checkedStage k stage allowance) h q.val)
        (Classical.propDecidable _) 1 0 := by
  let B := checkedStage k stage allowance
  split
  next hit =>
    obtain ⟨g,u,rd,hg,ok,addr,different,failed⟩ := hit
    split
    · exact le_rfl
    next clean =>
      have safe := fun esc => clean ((permEscapes_iff_traceEscapes _ _ _ _).mpr esc)
      have joined := chainsUnique_known (σ := q.val) (fun _ he => RoK.OracleComp.eq_of_mem_trace (A := B) he) q.property unique safe
      apply False.elim
      refine Bool.false_ne_true (failed.symm.trans ((statement_or_report k f g p q.val hf hg h logged q.property _ (fun _ he => mem_known.mpr (.inl he))
        joined ?_ addr.symm).resolve_left different))
      intro e he
      apply stage_log k stage h q.val g allowance rd ok
      apply CheckpointComputeTrace.compute_final_trace
      simp only [foldTrace,List.map_append,RoK.Duplex.run,CheckpointBlockCoverage.fold_trace]
      exact List.mem_append_left _ (by simpa only [foldTrace,List.append_nil,RoK.Duplex.run] using he)
  next => split <;> norm_num

open scoped BigOperators in
theorem packet_statement_rate (k : KeyInput) (stage : Stage k) (f : FoldClaim k.lane.types) (p : Equiv.Perm Block)
    (h : Hist Block) (ref : Completion h) (hf : f.folds < 64)
    (unique : ChainsUnique {Duplex.rootOf (tag k.app (List.ofFn k.seed))} h)
    (logged : ∀ e ∈ (selectInput k f).trace p, e ∈ h) (queries allowance : ℕ)
    (budget : (packetProgram k stage).QueryBound queries) :
    (𝔼 q : Completion h, if ∃ (g : FoldClaim k.lane.types) (u : k.lane.types.Running),
      CheckpointPending.readPacket k (stageBytes k stage q.val) = some g ∧ g.folds < 64 ∧
      (limited k g allowance).run q.val = some u ∧ (initialState k g q.val).block = (initialState k f p).block ∧
      fileStatement k.app (List.ofFn k.seed) f ≠ fileStatement k.app (List.ofFn k.seed) g ∧
      (checkDigest (CheckpointPhysicalReport.encode (.digest f.running g.running))).run q.val = false then (1:ℝ) else 0) ≤
      (permEscapeSum (fun i => (2*i+1+1)*Params.v1Modulus^12) (Fintype.card Block)
        (dom h).card (queries+allowance) : ℚ) := by
  let B := checkedStage k stage allowance
  apply le_trans _ (CheckpointSelectedSigma.capacity_mean k h ref B _ (stage_calls k stage allowance queries budget))
  exact Finset.expect_le_expect fun q _ => packet_statement_le k stage f p h hf unique logged allowance q

open CheckpointDeployedWorld in
open scoped BigOperators in
attribute [local irreducible] initialState Outcome fileStatement Report checkDigest in
set_option maxRecDepth 8192 in
theorem initial_miss_le (k : KeyInput) (stage : Stage k) (f : FoldClaim k.lane.types)
    (original : Equiv.Perm Block) {out} (computed : evalWithAnswerFn (answers original) (compute k f) = some out)
    (opened : (k.app.relation (List.ofFn k.seed)).running (f.folds+1) out f.witness) (zero : f.fresh.1 = 0) (hf : f.folds < 64)
    (h : Hist Block) (unique : ChainsUnique {Duplex.rootOf (tag k.app (List.ofFn k.seed))} h)
    (logged : ∀ e ∈ (selectInput k f).trace original, e ∈ h) (allowance : ℕ) (q : Completion h) :
    let x := (initialState k f original).block
    (if ∃ (g : FoldClaim k.lane.types) (u : k.lane.types.Running),
      CheckpointPending.readPacket k (stageBytes k stage q.val) = some g ∧ g.folds < 64 ∧
      (limited k g allowance).run q.val = some u ∧ (initialState k g q.val).block = x ∧
      (k.app.relation (List.ofFn k.seed)).running (g.folds+1) u g.witness ∧
      (checkDigest (CheckpointPhysicalReport.encode (.digest f.running g.running))).run q.val = false ∧
      ¬ Report k f.witness g.witness ∧ ¬ (Preserves k f g ∧ Pending k g q.val 0) then (1:ℝ) else 0) ≤
      @ite ℝ (PermEscapes (capEsc {Duplex.rootOf (tag k.app (List.ofFn k.seed))}) (checkedStage k stage allowance) h q.val)
        (Classical.propDecidable _) 1 0 +
      CheckpointZeroFresh.initialScore k f ((fun j => (f.witness j).toRq),0) (rates q.val x) := by
  intro x
  have cap := packet_statement_le k stage f original h hf unique logged allowance q
  have mask := inner_stalled_le k f original computed opened zero x q.val
  split
  next hit =>
    obtain ⟨g,u,rd,hg,ok,addr,opened,noDigest,noKernel,stalled⟩ := hit
    by_cases st : fileStatement k.app (List.ofFn k.seed) g = fileStatement k.app (List.ofFn k.seed) f
    · rw [limited_run] at ok
      split at ok
      · rw [ite_eq_left (show ∃ g u, _ from ⟨g,u,ok,opened,st,addr,noKernel,stalled⟩)] at mask
        exact mask.trans (le_add_of_nonneg_left (by split <;> norm_num))
      · cases ok
    · rw [ite_eq_left (show ∃ g u, _ from ⟨g,u,rd,hg,ok,addr,Ne.symm st,noDigest⟩)] at cap
      exact cap.trans (le_add_of_nonneg_right (by simp only [CheckpointZeroFresh.initialScore]; split <;> norm_num))
  next =>
    apply add_nonneg
    · split <;> norm_num
    · simp only [CheckpointZeroFresh.initialScore]; split <;> norm_num

open CheckpointDeployedWorld in
open scoped BigOperators in
attribute [local irreducible] initialState Outcome fileStatement Report checkDigest in
set_option maxRecDepth 8192 in
theorem packet_initial_evidence (k : KeyInput) (stage : Stage k) (f : FoldClaim k.lane.types)
    (original : Equiv.Perm Block) {out} (computed : evalWithAnswerFn (answers original) (compute k f) = some out)
    (opened : (k.app.relation (List.ofFn k.seed)).running (f.folds+1) out f.witness) (zero : f.fresh.1 = 0) (hf : f.folds < 64)
    (h : Hist Block) (ref : Completion h) (unique : ChainsUnique {Duplex.rootOf (tag k.app (List.ofFn k.seed))} h)
    (logged : ∀ e ∈ (selectInput k f).trace original, e ∈ h) (fresh : (initialState k f original).block ∉ h.map Prod.fst)
    (room : h.length + 6 ≤ Params.v1Modulus^12) (queries allowance : ℕ) (budget : (packetProgram k stage).QueryBound queries) :
    let x := (initialState k f original).block
    (𝔼 q : Completion h, if ∃ (g : FoldClaim k.lane.types) (u : k.lane.types.Running),
      CheckpointPending.readPacket k (stageBytes k stage q.val) = some g ∧ g.folds < 64 ∧
      (limited k g allowance).run q.val = some u ∧ (initialState k g q.val).block = x ∧
      (k.app.relation (List.ofFn k.seed)).running (g.folds+1) u g.witness ∧
      (checkDigest (CheckpointPhysicalReport.encode (.digest f.running g.running))).run q.val = false ∧
      ¬ Report k f.witness g.witness ∧ ¬ (Preserves k f g ∧ Pending k g q.val 0) then (1:ℝ) else 0) ≤
      (permEscapeSum (fun i => (2*i+1+1)*Params.v1Modulus^12) (Fintype.card Block) (dom h).card (queries+allowance) : ℚ) +
        (27/(Params.v1Modulus:ℝ)^2 + CheckpointInitialAverage.capLoss h.length) := by
  intro x
  have cap := CheckpointSelectedSigma.capacity_mean k h ref _ _ (stage_calls k stage allowance queries budget)
  have mask := CheckpointZeroFresh.adaptive_physical_rate k f (fun _ _ => f) (fun _ _ j => (f.witness j).toRq)
    (fun _ _ => rfl) h x ref fresh room
  apply le_trans _ (add_le_add cap mask)
  rw [←Finset.expect_add_distrib]
  exact Finset.expect_le_expect fun q _ => initial_miss_le k stage f original computed opened zero hf h unique logged allowance q


end

open scoped BigOperators in
set_option maxRecDepth 8192 in
theorem selected (k : KeyInput) (f : FoldClaim k.lane.types) (h : Hist Block) (A : Producer)
    (queries allowance total : ℕ) (budget : A.QueryBound queries) (p : Completion h)
    (read : readFold k.seed (A.run (answer p.val)) = some ⟨k,f⟩)
    (pass : (CheckpointOriginalVerifier.inspect k.seed (A.run (answer p.val)) allowance total).run p.val = true)
    (ordered : ¬ Unordered h k.seed A allowance p.val) (cp : SelectedCheckpoint.Site Block (List Bool))
    (found : (SelectedCheckpoint.inspect (sigmaSite k f p.val) A h).run (answer p.val) = .found cp)
    (unique : ChainsUnique {Duplex.rootOf (tag k.app (List.ofFn k.seed))} cp.before) :
    let x := sigmaSite k f p.val
    (𝔼 q : Completion cp.before, if ∃ g, let bytes := (cp.next (q.val x)).run (answer q.val)
      readFold k.seed bytes = some ⟨k,g⟩ ∧ (CheckpointOriginalVerifier.inspect k.seed bytes allowance total).run q.val = true ∧
      sigmaSite k g q.val = x ∧ fileStatement k.app (List.ofFn k.seed) f ≠ fileStatement k.app (List.ofFn k.seed) g ∧
      (checkDigest (CheckpointPhysicalReport.encode (.digest f.running g.running))).run q.val = false then (1:ℝ) else 0) ≤
      (if CheckpointOriginalDigest.Changed .running h k.seed A allowance p.val then (1:ℝ) else 0) +
        (permEscapeSum (fun i => (2*i+1+1)*Params.v1Modulus^12) (Fintype.card Block)
          (dom cp.before).card (queries+allowance) : ℚ) := by
  intro x
  let B := program k.seed A allowance
  let esc := PermEscapes (capEsc {Duplex.rootOf (tag k.app (List.ofFn k.seed))}) B cp.before
  let _ (v : Equiv.Perm Block) : Decidable (esc v) := Classical.propDecidable _
  have orig := CheckpointSelectedSumcheck.checked_trace k f h A allowance total p.val _ x (through_query k f p.val).sublist read pass
  have left := orig.2.2 ordered cp found
  obtain ⟨a,head,seen⟩ := sigma_first k f p.val
  have restore := original_digest k f h A allowance total p.val x cp read pass found ⟨a,head,left _ seen⟩
  unfold SelectedCheckpoint.inspect at found
  split at found
  · cases found
  next fresh =>
    have site := SelectedCheckpoint.located x A h p.val p.property fresh cp found
    let _ : Nonempty (Completion cp.before) := ⟨⟨p.val,site.1⟩⟩
    have cap := CheckpointSelectedSigma.capacity_mean k cp.before ⟨p.val,site.1⟩ B _ (CheckpointOriginalFoldTrace.calls k.seed A queries allowance budget)
    apply le_trans _ (add_le_add_right cap _)
    rw [←Fintype.expect_const (ι := Completion cp.before) (if CheckpointOriginalDigest.Changed .running h k.seed A allowance p.val then (1:ℝ) else 0),←Finset.expect_add_distrib]
    apply Finset.expect_le_expect
    intro q _
    split
    next hit =>
      obtain ⟨g,rd,ok,addr,different,failed⟩ := hit
      rw [←(site.2.2 q.val q.property).1] at rd ok
      by_cases unstable : CheckpointOriginalDigest.Changed .running h k.seed A allowance p.val
      · rw [ite_eq_left unstable]; split <;> norm_num
      rw [ite_eq_right unstable,zero_add]
      by_cases bad : esc q.val
      · rw [ite_eq_left bad]
      rw [ite_eq_right bad]
      have alt := CheckpointSelectedSumcheck.checked_trace k g cp.before A allowance total q.val _ _ (through_query k g q.val).sublist rd ok
      have clean := fun hit => bad ((permEscapes_iff_traceEscapes _ _ _ _).mpr hit)
      have joined := chainsUnique_known (σ := q.val) (fun _ he => OracleComp.eq_of_mem_trace (A := B) he) q.property unique clean
      obtain ⟨ne,eq⟩ := (at_sigma k f g p.val q.val orig.1 alt.1 _ joined
        (fun e he => mem_known.mpr (.inl (left e he))) alt.2.1 addr.symm).resolve_left different
      have win := (checked_pair f.running g.running q.val).mpr ⟨ne,(restore unstable q).trans eq⟩
      simp [win] at failed
    next => split <;> split <;> norm_num

open AdaptiveFoldGame AdaptiveFoldGame.Kind14History AdaptiveFoldGame.HistoryAdaptiveFork.ChosenFile
  CheckpointOriginalStack CheckpointAdaptiveStack CheckpointOriginalSite CheckpointStatementVisit
open scoped BigOperators
attribute [local irreducible] readFold CheckpointOriginalVerifier.inspect checkDigest

noncomputable def stackingBad (k : KeyInput) (f : FoldClaim k.lane.types) (p : Equiv.Perm Block)
    (cp : SelectedCheckpoint.Site Block (List Bool)) (allowance total : ℕ) (q : Completion cp.before) : Bool :=
  let x := (stackingState k f p).block
  let side := decide (f.proof.v1 ≠ sideReadings k f p true)
  let bytes := fun (q : Completion cp.before) => (cp.next (q.val x)).run (answer q.val)
  decide (¬ (Exposes k f p q.val (bytes q) allowance total side ∨
    ∃ g, (readFold k.seed (bytes q) = some ⟨k,g⟩ ∧ (CheckpointOriginalVerifier.inspect k.seed (bytes q) allowance total).run q.val = true ∧
      (stackingState k g q.val).block = x) ∧ (checkDigest (CheckpointPhysicalReport.encode (.digest f.running g.running))).run q.val = true))

noncomputable def stackingAt (k : KeyInput) (f : FoldClaim k.lane.types) (p : Equiv.Perm Block)
    (cp : SelectedCheckpoint.Site Block (List Bool)) (queries allowance total trials : ℕ) : ℝ × ℝ :=
  let x := (stackingState k f p).block
  let bad := stackingBad k f p cp allowance total
  let choose := address .stacking (fun a => decide (a = k.app)) k.seed allowance total
  let accept := fun q : Completion cp.before => CheckpointStatementVisit.accepts choose x cp.next cp.before q.val
  (𝔼 coins, Retry.miss bad (Retry.search accept trials coins).1,
    ((permEscapeSum (fun i => (2*i+1+1)*Params.v1Modulus^12) (Fintype.card Block)
      (dom cp.before).card (queries+allowance) : ℚ) + CheckpointLambdaUniform.rootLoss cp.before.length) *
      Retry.calls (Retry.rejects accept) trials)

theorem discrepant_side (k : KeyInput) (f : FoldClaim k.lane.types) (p : Equiv.Perm CheckpointPermutation.Block)
    (wrong : ReadingMismatch k f p) :
    let side := decide (f.proof.v1 ≠ CheckpointOriginalStack.sideReadings k f p true)
    (if side then f.proof.v1 else f.proof.v0) ≠ CheckpointOriginalStack.sideReadings k f p side := by
  intro side
  by_cases fresh : f.proof.v1 = CheckpointOriginalStack.sideReadings k f p true
  · simp only [side,fresh,ne_eq,not_true_eq_false,decide_false,Bool.false_eq_true,ite_false]
    rcases wrong with ⟨j,ne⟩ | ne
    · exact (ne (congrFun fresh _)).elim
    · exact fun eq => ne (congrFun eq _)
  · simpa only [side,decide_eq_true fresh,ite_true] using fresh
private theorem bad_hit_le (hit bad escape root : Prop) [Decidable hit] [Decidable bad] [Decidable escape] [Decidable root]
    (keep : hit → bad → ¬ escape → ¬ root → False) :
    (if hit then (if bad then (1:ℝ) else 0) else 0) ≤ (if escape then 1 else 0) + (if root then 1 else 0) := by
  split_ifs <;> norm_num; tauto

set_option maxRecDepth 8192 in
theorem selected_stacking_rows (k : KeyInput) (f : FoldClaim k.lane.types) (h : Hist Block) (A : Producer)
    (queries allowance total trials : ℕ) (budget : A.QueryBound queries) (p : Completion h)
    (rd : readFold k.seed (A.run (answer p.val)) = some ⟨k,f⟩)
    (full : (CheckpointOriginalVerifier.inspect k.seed (A.run (answer p.val)) allowance total).run p.val = true)
    (stable : ∀ src, ¬ CheckpointOriginalDigest.Changed src h k.seed A allowance p.val) :
    let x := (stackingState k f p.val).block
    f.fresh.1 = 0 → ReadingMismatch k f p.val →
    (¬ Unordered h k.seed A allowance p.val) →
    ∀ cp, (SelectedCheckpoint.inspect x A h).run (answer p.val) = .found cp →
      ChainsUnique {Duplex.rootOf (tag k.app (List.ofFn k.seed))} cp.before → cp.before.length < Params.v1Modulus^16 →
      let choose := CheckpointStatementVisit.address .stacking (fun a => decide (a = k.app)) k.seed allowance total
      let accept := fun q : Completion cp.before => CheckpointStatementVisit.accepts choose x cp.next cp.before q.val
      (stackingAt k f p.val cp queries allowance total trials).1 ≤ (Retry.rejects accept)^trials +
        (stackingAt k f p.val cp queries allowance total trials).2 := by
  obtain ⟨z,app⟩ := k
  have raw := rd
  simp only [readFold,Option.bind_eq_bind,Option.bind_eq_some_iff] at raw
  obtain ⟨s,decoded,c,read,proof,has,eq⟩ := raw
  split at eq
  · cases eq
  next nonzero =>
    cases Option.some.inj eq
    let k := s.key z
    let f := input k c.steps proof
    have positive := Nat.pos_of_ne_zero nonzero
    intro x zero wrong ordered cp found unique room choose accept
    let side := decide (f.proof.v1 ≠ sideReadings k f p.val true)
    let bytes := fun q : Completion cp.before => (cp.next (q.val x)).run (answer q.val)
    let B := program z A allowance
    let hist := fun (b : Hist Block) (v : Equiv.Perm Block) => known b (B.trace (answer v))
    have foldPass := ((CheckpointOriginalVerifier.positive_replay z _ s allowance total c proof p.val decoded read has positive).mp full).2.2
    have anchor : ReturnsOpening k f f.witness allowance (CheckpointOriginalChallenge.site k f p.val) (A.run (answer p.val)) p.val :=
      ⟨foldPass,s,c,proof,decoded,read,has,rfl,rfl,rfl,rfl,rfl⟩
    have orig := CheckpointSelectedSumcheck.checked_trace k f h A allowance total p.val _ x (stacking_trace k f p.val).sublist rd full
    have logged := orig.2.2 ordered cp found
    have different := discrepant_side k f p.val wrong
    have roots := recorded_stacking_root h z A allowance p s c proof foldPass decoded read has stable side different cp found logged room
    have ins := found
    unfold SelectedCheckpoint.inspect at ins
    split at ins
    · simp only [RoK.OracleComp.run_pure'] at ins
      cases ins
    next free =>
      have site := SelectedCheckpoint.located x A h p.val p.property free cp ins
      have cap := CheckpointSelectedSigma.capacity_mean k cp.before ⟨p.val,site.1⟩ B _ (CheckpointOriginalFoldTrace.calls z A queries allowance budget)
      let _ : Nonempty (Completion cp.before) := ⟨⟨p.val,site.1⟩⟩
      dsimp only [stackingAt,stackingBad]
      rw [Retry.failure]
      apply add_le_add le_rfl
      apply mul_le_mul_of_nonneg_right _ (by rw [←Retry.cost accept]; exact Finset.expect_nonneg (fun _ _ => Nat.cast_nonneg _))
      apply le_trans _ (add_le_add cap roots)
      rw [←Finset.expect_add_distrib]
      apply Finset.expect_le_expect
      intro q _
      change (if accept q then (if _ then (1:ℝ) else 0) else 0) ≤ _
      dsimp only [Pi.add_apply]
      with_reducible refine @bad_hit_le _ _ _ _ ?_ ?_ ?_ ?_ ?_
      intro returned no overflow hidden
      have miss := of_decide_eq_true no
      obtain ⟨g,rg,pass,addr⟩ := CheckpointStatementVisit.same_key_return .stacking k (fun a => decide (a = k.app))
        (fun _ yes => of_decide_eq_true yes) (bytes q) x q.val allowance total (of_decide_eq_true returned)
      change (stackingState k g q.val).block = x at addr
      have kept := stacking_replay h z A allowance p.val s c proof foldPass decoded read has stable cp found logged q.val q.property
      have prefixEq : stackingPrefix k f q.val = stackingPrefix k f p.val := kept.1
      have trace := CheckpointFinalBlock.replay_trace (stackingCalls k f p.val) p.val q.val kept.2.1
      have incl : ∀ e ∈ (stackingCalls k f q.val).trace q.val, e ∈ hist cp.before q.val := by
        intro e he
        have callsEq : stackingCalls k f q.val = stackingCalls k f p.val := by simp only [stackingCalls,prefixEq]
        rw [callsEq,trace.2] at he
        exact mem_known.mpr (.inl (logged _ he))
      have alt := CheckpointSelectedSumcheck.checked_trace k g cp.before A allowance total q.val _ _
        (stacking_trace k g q.val).sublist ((site.2.2 q.val q.property).1 ▸ rg) ((site.2.2 q.val q.property).1 ▸ pass)
      have joined := chainsUnique_known (σ := q.val) (fun _ he => OracleComp.eq_of_mem_trace (A := B) he)
        q.property unique (fun bad => overflow ((permEscapes_iff_traceEscapes _ _ _ _).mpr bad))
      have addr' : (stackingState k g q.val).block = (stackingState k f q.val).block := by
        rw [addr]
        simp only [x,stackingState,prefixEq,Duplex.run_eq]
        exact congrArg (fun t => t.1.block) trace.1.symm
      have ops := same_physical_prefix k g f q.val alt.1 orig.1 _ joined alt.2.1 incl addr'
      rcases of_stacking_prefix k g f q.val q.val alt.1 orig.1 ops with st | ⟨ne,eq⟩
      · exact miss (.inl ((exposes_or_root k f g p.val q.val _ _ allowance total side zero anchor rg pass st ops kept.1).resolve_right hidden))
      · exact miss (.inr ⟨g,⟨rg,pass,addr⟩,(checked_pair _ _ _).mpr ⟨Ne.symm ne,eq.symm⟩⟩)

open CheckpointReachedPair CheckpointSetupFold CheckpointOriginalChallenge CheckpointValueMix CheckpointFirstSumcheck

private noncomputable def stackingRoot (k : KeyInput) (f : FoldClaim k.lane.types) (p : Equiv.Perm Block) (side : Bool) (b : Block) : ℝ :=
  if mix k.app (List.ofFn k.seed) (CheckpointLambdaUniform.triples b) (if side then f.proof.v1 else f.proof.v0) =
    mix k.app (List.ofFn k.seed) (CheckpointLambdaUniform.triples b) (sideReadings k f p side) then (1:ℝ) else 0

attribute [local irreducible] stackingPrefix stackingState sideReadings candidateRow in
set_option maxRecDepth 8192 in
private theorem stacking_miss_le (k : KeyInput) (stage : CheckpointReachedPair.Stage k) (f : FoldClaim k.lane.types)
    (p : Equiv.Perm Block) {out} (computed : evalWithAnswerFn (answers p) (compute k f) = some out)
    (opened : (k.app.relation (List.ofFn k.seed)).running (f.folds+1) out f.witness) (zero : f.fresh.1 = 0) (hf : f.folds < 64)
    (side : Bool) (h : Hist Block) (unique : ChainsUnique {Duplex.rootOf (tag k.app (List.ofFn k.seed))} h)
    (logged : ∀ e ∈ (Kind14RetryProgram.keyWords k).trace p ++ (digest f.running).trace p ++ (stackingCalls k f p).trace p, e ∈ h)
    (allowance : ℕ) (q : Completion h) :
    let x := (stackingState k f p).block
    (if ∃ g, (openedPacket k (stageBytes k stage q.val) allowance).run q.val = some g ∧
      g.folds < 64 ∧ (stackingState k g q.val).block = x ∧
      (checkDigest (CheckpointPhysicalReport.encode (.digest f.running g.running))).run q.val = false ∧
      ¬ Report k f.witness g.witness ∧ ¬ (Preserves k f g ∧ candidateRow k g q.val side ≠ 0) then (1:ℝ) else 0) ≤
      @ite ℝ (PermEscapes (capEsc {Duplex.rootOf (tag k.app (List.ofFn k.seed))}) (checkedStage k stage allowance) h q.val)
        (Classical.propDecidable _) 1 0 + stackingRoot k f p side (q.val x) := by
  intro x
  let B := checkedStage k stage allowance
  split
  next hit =>
    obtain ⟨g,pass,hg,addr,noDigest,noKernel,stalled⟩ := hit
    obtain ⟨rd,fits,u,replay,openedG⟩ := (openedPacket_iff ..).mp pass
    have ok : (limited k g allowance).run q.val = some u := by simpa only [limited_run,ite_eq_left fits] using replay
    split
    · dsimp only [stackingRoot]; split_ifs <;> norm_num
    next clean =>
      rw [zero_add]
      have keep e (he : e ∈ (stackingCalls k f p).trace p) := logged e (List.mem_append_right _ he)
      have kept e he := q.property e (keep e he)
      have ops : stackingPrefix k f q.val = stackingPrefix k f p := by
        unfold stackingPrefix statementOps
        have pp := (CheckpointFinalBlock.replay_trace (Kind14RetryProgram.keyWords k) p q.val fun e he =>
          q.property e (logged e (List.mem_append_left _ (List.mem_append_left _ he)))).1
        have acc := (CheckpointFinalBlock.replay_trace (digest f.running) p q.val fun e he =>
          q.property e (logged e (List.mem_append_left _ (List.mem_append_right _ he)))).1
        rw [pp,acc]
      have t := CheckpointFinalBlock.replay_trace (stackingCalls k f p) p q.val kept
      have callsEq : stackingCalls k f q.val = stackingCalls k f p := by simp only [stackingCalls,ops]
      have atX : (stackingState k f q.val).block = x := by
        simp only [x,stackingState,ops,Duplex.run_eq]
        exact congrArg (fun v => v.1.block) t.1
      have joined := chainsUnique_known (σ := q.val) (fun _ he => RoK.OracleComp.eq_of_mem_trace (A := B) he)
        q.property unique (fun bad => clean ((permEscapes_iff_traceEscapes _ _ _ _).mpr bad))
      have same := same_physical_prefix k g f q.val hg hf _ joined
        (fun e he => stage_log k stage h q.val g allowance rd ok (CheckpointComputeTrace.compute_final_trace k g q.val e
          ((stacking_trace k g q.val).subset (List.mem_append_left _ he))))
        (fun e he => mem_known.mpr (.inl (keep e (by simpa only [callsEq,t.2] using he)))) (addr.trans atX.symm)
      rcases of_stacking_prefix k g f q.val q.val hg hf same with st | ⟨ne,collision⟩
      · have w := (zero_fresh_bounded k f _ _ _ _ zero (inner_bounded k f f p computed opened rfl)
          (inner_bounded k f g q.val replay openedG st)).resolve_right noKernel
        have rows : candidateRow k g q.val side = 0 := Classical.byContradiction fun nz => stalled ⟨⟨st,w.symm⟩,nz⟩
        obtain ⟨v1,v0,beta,rho,lam⟩ := same_stack_data k g f q.val st same
        have acc : g.running = f.running := congrArg (fun s => s.acc) st
        have mixEq := checked_side_mix k g q.val (fold_of_output k g q.val replay) side (fun i => congrFun rows i)
        have readings : sideReadings k g q.val side = sideReadings k f q.val side := by
          simp only [sideReadings,candidateReadings,acc,←w,beta,rho]
        have fixed : sideReadings k f q.val side = sideReadings k f p side := by
          simp only [sideReadings,preserved_readings k f p q.val ops kept]
        rw [v1,v0,readings,fixed,lam,stacking_reply,atX] at mixEq
        simp only [stackingRoot,mixEq,ite_true,le_refl]
      · exact (Bool.false_ne_true (noDigest.symm.trans ((checked_pair _ _ _).mpr ⟨Ne.symm ne,collision.symm⟩))).elim
  next => dsimp only [stackingRoot]; split_ifs <;> norm_num

attribute [local irreducible] stackingPrefix stackingState sideReadings candidateRow in
set_option maxRecDepth 8192 in
theorem packet_stacking_evidence (k : KeyInput) (stage : CheckpointReachedPair.Stage k) (f : FoldClaim k.lane.types)
    (p : Equiv.Perm Block) {out} (computed : evalWithAnswerFn (answers p) (compute k f) = some out)
    (opened : (k.app.relation (List.ofFn k.seed)).running (f.folds+1) out f.witness) (zero : f.fresh.1 = 0) (hf : f.folds < 64)
    (side : Bool) (wrong : (if side then f.proof.v1 else f.proof.v0) ≠ sideReadings k f p side)
    (h : Hist Block) (ref : Completion h) (unique : ChainsUnique {Duplex.rootOf (tag k.app (List.ofFn k.seed))} h)
    (logged : ∀ e ∈ (Kind14RetryProgram.keyWords k).trace p ++ (digest f.running).trace p ++ (stackingCalls k f p).trace p, e ∈ h)
    (fresh : (stackingState k f p).block ∉ h.map Prod.fst) (room : h.length < Params.v1Modulus^16)
    (queries allowance : ℕ) (budget : (packetProgram k stage).QueryBound queries) :
    let x := (stackingState k f p).block
    (𝔼 q : Completion h, if ∃ g, (openedPacket k (stageBytes k stage q.val) allowance).run q.val = some g ∧
      g.folds < 64 ∧ (stackingState k g q.val).block = x ∧
      (checkDigest (CheckpointPhysicalReport.encode (.digest f.running g.running))).run q.val = false ∧
      ¬ Report k f.witness g.witness ∧ ¬ (Preserves k f g ∧ candidateRow k g q.val side ≠ 0) then (1:ℝ) else 0) ≤
      (permEscapeSum (fun i => (2*i+1+1)*Params.v1Modulus^12) (Fintype.card Block) (dom h).card (queries+allowance) : ℚ) +
        CheckpointLambdaUniform.rootLoss h.length := by
  intro x
  let stat := stackingRoot k f p side
  have roots : (𝔼 q : Completion h, stat (q.val x)) ≤ CheckpointLambdaUniform.rootLoss h.length := by
    let base : Unused h := ⟨ref.val x,current_unused fresh ref⟩
    let _ : Nonempty (Reference x base.val h) := ⟨(split fresh base ref).1⟩
    rw [independent fresh base]
    simp only [show ∀ r : Reference x base.val h, ∀ y : Unused h, ((split fresh base).symm (r,y)).val x = y.val
      from fun _ _ => replace_at ..,Fintype.expect_const]
    exact CheckpointLambdaUniform.unused_root k.app _ _ _ wrong h _ le_rfl room
  have cap := CheckpointSelectedSigma.capacity_mean k h ref _ _ (stage_calls k stage allowance queries budget)
  apply le_trans _ (add_le_add cap roots)
  rw [←Finset.expect_add_distrib]
  exact Finset.expect_le_expect fun q _ => stacking_miss_le k stage f p computed opened zero hf side h unique logged allowance q

open CheckpointFullOutput in
attribute [local irreducible] blockCodec draw proposal stackingPrefix stackingState sideReadings candidateRow in
set_option maxRecDepth 8192 in
theorem finite_packet_stacking (k : KeyInput) (stage : CheckpointReachedPair.Stage k) (f : FoldClaim k.lane.types)
    (p : Equiv.Perm Block) {out} (computed : evalWithAnswerFn (answers p) (compute k f) = some out)
    (opened : (k.app.relation (List.ofFn k.seed)).running (f.folds+1) out f.witness) (zero : f.fresh.1 = 0) (hf : f.folds < 64)
    (side : Bool) (wrong : (if side then f.proof.v1 else f.proof.v0) ≠ sideReadings k f p side)
    (h : Hist Block) (ref : Completion h) (unique : ChainsUnique {Duplex.rootOf (tag k.app (List.ofFn k.seed))} h)
    (logged : ∀ e ∈ (Kind14RetryProgram.keyWords k).trace p ++ (digest f.running).trace p ++ (stackingCalls k f p).trace p, e ∈ h)
    (fresh : (stackingState k f p).block ∉ h.map Prod.fst) (room : h.length < Params.v1Modulus^16)
    (allowance slack : ℕ) :
    let x := (stackingState k f p).block
    let free : Nonempty (Unused h) := ⟨⟨ref.val x,current_unused fresh ref⟩⟩
    let replay := fun b => proposal blockCodec h fresh free ref (draw blockCodec h free slack b)
    (𝔼 b, let q := replay b; if ∃ g, (openedPacket k (stageBytes k stage q.val) allowance).run q.val = some g ∧
      g.folds < 64 ∧ (stackingState k g q.val).block = x ∧
      (checkDigest (CheckpointPhysicalReport.encode (.digest f.running g.running))).run q.val = false ∧
      ¬ Report k f.witness g.witness ∧ ¬ (Preserves k f g ∧ candidateRow k g q.val side ≠ 0) then (1:ℝ) else 0) ≤
      (𝔼 b, @ite ℝ (PermEscapes (capEsc {Duplex.rootOf (tag k.app (List.ofFn k.seed))}) (checkedStage k stage allowance) h
        (replay b).val) (Classical.propDecidable _) 1 0) + (CheckpointLambdaUniform.rootLoss h.length + 1/2^slack) := by
  intro x free replay
  let stat := stackingRoot k f p side
  have masked : (𝔼 b, stat ((replay b).val x)) ≤ CheckpointLambdaUniform.rootLoss h.length + 1/2^slack :=
    proposal_output_mean_le blockCodec h fresh free ref slack stat
      (fun _ => by dsimp only [stat,stackingRoot]; split_ifs <;> norm_num)
      (fun _ => by dsimp only [stat,stackingRoot]; split_ifs <;> norm_num)
      (CheckpointLambdaUniform.unused_root k.app (List.ofFn k.seed) _ _ wrong h _ le_rfl room)
  apply le_trans _ (add_le_add le_rfl masked)
  rw [←Finset.expect_add_distrib]
  exact Finset.expect_le_expect fun b _ => stacking_miss_le k stage f p computed opened zero hf side h unique logged allowance (replay b)

end ProtogaLattice.Exec.IVC.CheckpointTerminalStatement
