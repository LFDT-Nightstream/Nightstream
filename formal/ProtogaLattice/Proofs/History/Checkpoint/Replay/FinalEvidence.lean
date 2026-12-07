import ProtogaLattice.Proofs.History.Checkpoint.Replay.Terminal.Statement
import ProtogaLattice.Proofs.History.Checkpoint.Replay.ReplayPrefix

/-! # Evidence from retries at the final and sumcheck challenges -/

namespace ProtogaLattice.Exec.IVC.CheckpointFinalEvidence
open LaneCost Protocols.IVC CheckpointDeciderLine CheckpointOriginalInitial CheckpointPermutation
  CheckpointFullOutput CheckpointOriginalFoldTrace CheckpointOriginalOwner CheckpointOriginalChallenge
  AdaptiveFoldGame.HistoryFoldCollision CheckpointRoundOrder CheckpointTerminalStatement RoK RoK.PermQuery
open CheckpointFinalBlock
open scoped BigOperators Classical
attribute [local instance] Circuit.fact_nonSquare_v1
attribute [local irreducible] Params.v1Modulus site beforeCalls equation readFold CheckpointOriginalVerifier.inspect checkDigest

def Physical (k : KeyInput) (g : FoldClaim k.lane.types) (bytes : List Bool) (x : Block)
    (q : Equiv.Perm Block) (allowance total : ℕ) : Prop :=
  readFold k.seed bytes = some ⟨k,g⟩ ∧ (CheckpointOriginalVerifier.inspect k.seed bytes allowance total).run q = true ∧
    site k g q = x

def Evidence (k : KeyInput) (f g : FoldClaim k.lane.types) (q : Equiv.Perm Block) : Prop :=
  Report k f.witness g.witness ∨ (checkDigest (CheckpointPhysicalReport.encode (.digest f.running g.running))).run q = true

open CheckpointPhysicalReport (encode) in
noncomputable def report (k : KeyInput) (f g : FoldClaim k.lane.types) : Kind14RetryProgram.Program (Option (List UInt8)) :=
  let v := fun i => f.witness i - g.witness i
  let collision := encode (.digest f.running g.running)
  if CheckpointKernelCheck.kernel k.app (List.ofFn k.seed) v then .pure (some (encode (.msis v)))
  else (fun hit => if hit then some collision else none) <$> checkDigest collision

open AdaptiveFoldGame in
private theorem kernel_checked (k : KeyInput) (f g : FoldClaim k.lane.types) :
    CheckpointKernelCheck.kernel k.app (List.ofFn k.seed) (fun i => f.witness i - g.witness i) = true ↔
      Report k f.witness g.witness := by
  let v := fun i => f.witness i - g.witness i
  rw [CheckpointKernelCheck.kernel_iff,v1Break_eq]
  change _ ↔ ∃ w, (readOctets (seedBits (RqC.encodeVec v))).bind _ = some w ∧ _
  rw [vectorRoundtrip (by rw [Params.v1Modulus_eq]; decide : Params.v1Modulus ≤ 2^64)]
  simp only [Option.some.injEq,exists_eq_left',v]

theorem report_found (k : KeyInput) (f g : FoldClaim k.lane.types) (q : Equiv.Perm Block) :
    ((report k f g).run q).isSome = true ↔ Evidence k f g q := by
  dsimp only [report,Evidence]
  split
  next ok => exact ⟨fun _ => .inl ((kernel_checked ..).mp ok),fun _ => rfl⟩
  next no =>
    have absent := fun h => no ((kernel_checked k f g).mpr h)
    simp only [RoK.OracleComp.run_map]
    split <;> simp_all

theorem report_calls (k : KeyInput) (f g : FoldClaim k.lane.types) : (report k f g).QueryBound 330 := by
  dsimp only [report]
  split
  · exact .pure _ _
  · exact (check_calls _).map

open CheckpointPhysicalReport (encode) in
theorem report_sound (k : KeyInput) (f g : FoldClaim k.lane.types) (q : Equiv.Perm Block) (bytes : List UInt8)
    (out : (report k f g).run q = some bytes) :
    let v := fun i => f.witness i - g.witness i
    (bytes = encode (.msis v) ∧ f.Extracted (k.app.relation (List.ofFn k.seed)) (.inr v)) ∨
      (bytes = encode (.digest f.running g.running) ∧ (checkDigest bytes).run q = true) := by
  intro v
  dsimp only [report] at out
  split at out
  next ker =>
    cases Option.some.inj out
    exact .inl ⟨rfl,(CheckpointKernelCheck.kernel_iff ..).mp ker⟩
  next =>
    rw [RoK.OracleComp.run_map] at out
    split at out
    next digest => cases Option.some.inj out; exact .inr ⟨rfl,digest⟩
    next => cases out

theorem original_evidence (k : KeyInput) (f g v : FoldClaim k.lane.types)
    (p q r : Equiv.Perm Block) (original replay : List Bool) (allowance total : ℕ)
    (zero : f.fresh.1 = 0) (read : readFold k.seed original = some ⟨k,f⟩)
    (pass : (CheckpointOriginalVerifier.inspect k.seed original allowance total).run p = true)
    (replayRead : readFold k.seed replay = some ⟨k,g⟩)
    (replayPass : (CheckpointOriginalVerifier.inspect k.seed replay allowance total).run q = true)
    (st : fileStatement k.app (List.ofFn k.seed) f = fileStatement k.app (List.ofFn k.seed) g)
    (evidence : Evidence k g v r) : Report k f.witness g.witness ∨ Evidence k f v r := by
  have anchor := matching_return k f f _ allowance total p read pass rfl
  rcases matching_witness k f g f.witness zero allowance _ _ p anchor _ allowance total q replayRead replayPass st.symm with saved | report
  · have acc : f.running = g.running := congrArg (fun s => s.acc) st
    exact .inr (by simpa only [Evidence,saved,acc] using evidence)
  · exact .inl report

private theorem final_digest (k : KeyInput) (f : FoldClaim k.lane.types) (h : Hist Block) (A : Producer)
    (allowance total : ℕ) (p : Equiv.Perm Block) (cp : SelectedCheckpoint.Site Block (List Bool))
    (read : readFold k.seed (A.run (answer p)) = some ⟨k,f⟩)
    (pass : (CheckpointOriginalVerifier.inspect k.seed (A.run (answer p)) allowance total).run p = true)
    (found : (SelectedCheckpoint.inspect (site k f p) A h).run (answer p) = .found cp)
    (left : ∀ e ∈ (beforeCalls k f p).trace p, e ∈ cp.before)
    (stable : ¬ CheckpointOriginalDigest.Changed .running h k.seed A allowance p) (q : Completion cp.before) :
    (CheckpointTargetCheck.digest f.running).run q.val = (CheckpointTargetCheck.digest f.running).run p := by
  obtain ⟨parts,a,head⟩ := final_trace_parts k f p
  exact original_digest k f h A allowance total p _ cp read pass found
    ⟨a,by simp only [parts,List.head?_append,head,Option.some_or],left _ (List.mem_of_mem_head? head)⟩ stable q

set_option maxRecDepth 8192 in
theorem returned (k : KeyInput) (f : FoldClaim k.lane.types) (h : Hist Block) (A : Producer)
    (zero : f.fresh.1 = 0) (allowance total : ℕ) (p : Completion h)
    (read : readFold k.seed (A.run (answer p.val)) = some ⟨k,f⟩)
    (pass : (CheckpointOriginalVerifier.inspect k.seed (A.run (answer p.val)) allowance total).run p.val = true)
    (cp : SelectedCheckpoint.Site Block (List Bool))
    (found : (SelectedCheckpoint.inspect (site k f p.val) A h).run (answer p.val) = .found cp)
    (left : ∀ e ∈ (beforeCalls k f p.val).trace p.val, e ∈ cp.before)
    (unique : ChainsUnique {Duplex.rootOf (tag k.app (List.ofFn k.seed))} cp.before)
    (q : Completion cp.before) (g : FoldClaim k.lane.types)
    (hit : Physical k g ((cp.next (q.val (site k f p.val))).run (answer q.val)) (site k f p.val) q.val allowance total)
    (stable : ¬ CheckpointOriginalDigest.Changed .running h k.seed A allowance p.val)
    (clean : ¬ PermEscapes (capEsc {Duplex.rootOf (tag k.app (List.ofFn k.seed))}) (program k.seed A allowance) cp.before q.val) :
    let b := q.val (site k f p.val)
    Evidence k f g q.val ∨ (equation k f p.val).eval (CheckpointFinalEntry.decode (alphaWords b)).toRq
      (CheckpointFinalEntry.decode (finalWords b)).toRq = 0 := by
  intro b
  obtain ⟨rd,ok,addr⟩ := hit
  have preserved := final_digest k f h A allowance total p.val cp read pass found left stable q
  have original := CheckpointSelectedSumcheck.checked_trace k f h A allowance total p.val ((beforeCalls k f p.val).trace p.val)
    (site k f p.val) (by rw [(final_trace_parts k f p.val).1]) read pass
  have loc := (SelectedCheckpoint.inspected p.property found).2.2 q.val q.property
  rw [←loc.1] at rd ok
  have alt := CheckpointSelectedSumcheck.checked_trace k g cp.before A allowance total q.val
    ((beforeCalls k g q.val).trace q.val) (site k g q.val) (by rw [(final_trace_parts k g q.val).1]) rd ok
  let B := program k.seed A allowance
  have joined := chainsUnique_known (σ := q.val) (fun _ he => OracleComp.eq_of_mem_trace (A := B) he)
    q.property unique (fun escape => clean ((permEscapes_iff_traceEscapes ..).mpr escape))
  have ops := CheckpointFinalRowMatch.physical_ops k f g p.val q.val original.1 alt.1 _ joined
    (fun e he => mem_known.mpr (.inl (left e he))) alt.2.1 addr.symm
  have pre := congrArg List.dropLast ops
  simp only [CheckpointFinalRowMatch.ops,List.dropLast_append_cons,List.dropLast_singleton,List.append_nil,CheckpointFinalRowMatch.pre,
    List.append_left_inj] at pre
  rcases of_sigma_ops k f g p.val q.val original.1 alt.1 pre with st | ⟨ne,dig⟩
  · have anchor := matching_return k f f _ allowance total p.val read pass rfl
    rcases matching_witness k f g f.witness zero allowance _ _ p.val anchor _ allowance total q.val rd ok st.symm with saved | report
    · have eq := CheckpointFinalRowMatch.fixed_equation k f g p.val q.val st saved ops (fun e he => q.property e (left e he))
      have root := accepted_equation k g _ q.val allowance total rd ok
      exact .inr (by simpa only [b,addr,←eq] using root)
    · exact .inl (.inl report)
  · exact .inl (.inr ((checked_pair ..).mpr ⟨ne,preserved.trans dig⟩))

open CheckpointRoundPrefixMatch CheckpointFirstSumcheck CheckpointOriginalFoldTrace CheckpointSetupProjection CheckpointTargetCheck in
private theorem round_first (k : KeyInput) (f : FoldClaim k.lane.types) (p : Equiv.Perm Block) (j : Fin 25) :
    ∃ a, (foldTrace k f (CheckpointComputeTrace.finalSuffix k f) p).head? = some (a,p a) ∧
      (a,p a) ∈ (CheckpointRoundPrefixMatch.calls k f p j).trace p := by
  let tail := [CheckpointInitialBlock.reqα,CheckpointInitialBlock.reqβ,CheckpointInitialBlock.reqγ] ++
    ((f.proof.roundBytes.take j.val).flatMap HistoryAddressPrefixes.roundOps ++
      [HistoryAddressPrefixes.absorb "sum/round" (f.proof.roundBytes[j.val]'(by simp [StackProof.roundBytes]))])
  obtain ⟨a,first,_⟩ := CheckpointSetupAddress.physical_first (fileStatement k.app (List.ofFn k.seed) f)
    ((Kind14RetryProgram.keyWords k).run p) ((CheckpointTargetCheck.digest f.running).run p) (by rw [CheckpointTargetTrace.terminal_words]; rfl)
    (Duplex.rootOf (tag k.app (List.ofFn k.seed))) p tail
  have head : ((CheckpointRoundPrefixMatch.calls k f p j).trace p).head? = some (a,p a) := by
    simpa only [CheckpointRoundPrefixMatch.calls,beforeReply,CheckpointRound.extend,roundStart,statementOps,statement,
      tail,List.flatMap_def,List.append_assoc,List.cons_append,List.nil_append,Exec.Duplex.rate,Exec.Duplex.capacity] using first
  obtain ⟨rest,full⟩ := (CheckpointRoundPrefixMatch.through_query k f p j).trans
    ((List.prefix_append ..).trans (CheckpointOriginalStack.stacking_trace k f p))
  refine ⟨a,?_,List.mem_of_mem_head? head⟩
  rw [←full]
  simp only [List.head?_append,head,Option.some_or]

section
open CheckpointSetupProjection CheckpointInitialBlock HistoryAddressPrefixes
local notation "Modulus" => Params.v1Modulus

noncomputable def initialCalls (k : KeyInput) (f : FoldClaim k.lane.types) (p : Equiv.Perm Block) :=
  RoK.Duplex.run (r := 12) (Duplex.rootOf (tag k.app (List.ofFn k.seed))) ((statementOps k f p).map Duplex.opOf)

private theorem first_squeeze (st : Duplex.State Modulus) (h : st.squeezePos = Fin.last 12) (n : ℕ) (p : Block → Block) :
    ∃ more, (RoK.Duplex.squeeze st (n+1)).trace p = (st.block,p st.block) :: more := by
  have first : RoK.Duplex.squeezeOne st =
      (fun b : Block => (b.1 0,atPos b 1)) <$> RoK.OracleComp.ask st.block := by
    simp only [RoK.Duplex.squeezeOne,h,ite_true]
    rfl
  rw [RoK.Duplex.squeeze,first,RoK.OracleComp.bind_eq,RoK.OracleComp.trace_bind,RoK.OracleComp.trace_map,RoK.OracleComp.trace_ask]
  exact ⟨_,rfl⟩

theorem initial_prefix (k : KeyInput) (f : FoldClaim k.lane.types) (p : Equiv.Perm Block) :
    let x := (initialState k f p).block
    (initialCalls k f p).trace p ++ [(x,p x)] <+: foldTrace k f (CheckpointComputeTrace.finalSuffix k f) p := by
  intro x
  let t := tag k.app (List.ofFn k.seed)
  let a := initialCalls k f p
  have state : (a.run p).1 = initialState k f p :=
    congrArg Prod.fst (Duplex.run_eq ⟨p⟩ t (statementOps k f p)).symm
  have full : (a.run p).1.squeezePos = Fin.last 12 := by
    rw [state]
    simp only [initialState,statementOps,statement,laneStatementTranscript,laneStatementAbsorbs]
    split <;> simp [Duplex.run,Transcript.absorb,Duplex.step,Duplex.opOf,RoK.Duplex.step,RoK.Duplex.absorb] <;> rfl
  obtain ⟨after,splitOps⟩ : ∃ after, CheckpointComputeTrace.finalSuffix k f = reqα :: after :=
    ⟨_,by simp [CheckpointComputeTrace.finalSuffix,blocks,reqα,squeeze]; rfl⟩
  change _ <+: (RoK.Duplex.run (r := 12) (Duplex.rootOf t)
    ((statementOps k f p ++ CheckpointComputeTrace.finalSuffix k f).map Duplex.opOf)).trace p
  rw [splitOps,List.map_append,RoK.Duplex.run,CheckpointBlockCoverage.fold_trace]
  change _ <+: a.trace p ++ _
  rw [List.map_cons,List.foldlM_cons,RoK.OracleComp.bind_eq,RoK.OracleComp.trace_bind]
  have op : Duplex.opOf (q := Modulus) reqα = .squeeze 50 := rfl
  rw [op]
  obtain ⟨more,call⟩ : ∃ more, (RoK.Duplex.step (a.run p) (.squeeze 50)).trace p = (x,p x) :: more := by
    simp only [RoK.Duplex.step,RoK.OracleComp.trace_map]
    obtain ⟨more,eq⟩ := first_squeeze (a.run p).1 full 49 p
    exact ⟨more,by rw [eq,state]⟩
  change _ <+: a.trace p ++ ((RoK.Duplex.step (a.run p) (.squeeze 50)).trace p ++ _)
  rw [call,List.cons_append,← List.singleton_append (l := more ++ _),← List.append_assoc]
  exact List.prefix_append ..

end

noncomputable def priorCalls (j : CheckpointStatementVisit.Stage) (k : KeyInput) (f : FoldClaim k.lane.types) (p : Equiv.Perm Block) :=
  match j with
  | .initial => (initialCalls k f p).trace p
  | .round i => (CheckpointRoundPrefixMatch.calls k f p i).trace p
  | .stacking => (CheckpointOriginalStack.stackingCalls k f p).trace p
  | .sigma => (CheckpointTerminalSigma.calls k f p).trace p
  | .final => (beforeCalls k f p).trace p

open CheckpointSetupProjection in
theorem stage_prefix (j : CheckpointStatementVisit.Stage) (k : KeyInput) (f : FoldClaim k.lane.types) (p : Equiv.Perm Block) :
    priorCalls j k f p ++ [(j.site k f p,p (j.site k f p))] <+: foldTrace k f (CheckpointComputeTrace.finalSuffix k f) p := by
  cases j with
  | initial => exact initial_prefix ..
  | round i =>
    exact (CheckpointRoundPrefixMatch.through_query k f p i).trans
      ((List.prefix_append ..).trans (CheckpointOriginalStack.stacking_trace k f p))
  | stacking => exact CheckpointOriginalStack.stacking_trace ..
  | sigma => exact CheckpointTerminalSigma.through_query ..
  | final => rw [(final_trace_parts k f p).1]; rfl

open CheckpointSetupProjection CheckpointTargetCheck in
private theorem stage_first (j : CheckpointStatementVisit.Stage) (k : KeyInput) (f : FoldClaim k.lane.types) (p : Equiv.Perm Block) :
    ∃ a, (foldTrace k f (CheckpointComputeTrace.finalSuffix k f) p).head? = some (a,p a) ∧ (a,p a) ∈ priorCalls j k f p := by
  cases j with
  | initial =>
    obtain ⟨a,first,_⟩ := CheckpointSetupAddress.physical_first (fileStatement k.app (List.ofFn k.seed) f)
      ((Kind14RetryProgram.keyWords k).run p) ((digest f.running).run p) (by rw [CheckpointTargetTrace.terminal_words]; rfl)
      (Duplex.rootOf (tag k.app (List.ofFn k.seed))) p []
    have hd : ((initialCalls k f p).trace p).head? = some (a,p a) := by
      simpa only [initialCalls,statementOps,statement,List.append_nil] using first
    obtain ⟨tail,full⟩ := initial_prefix k f p
    exact ⟨a,by rw [←full]; simp only [List.head?_append,hd,Option.some_or],List.mem_of_mem_head? hd⟩
  | round i => exact round_first k f p i
  | stacking =>
    obtain ⟨a,head,seen⟩ := round_first k f p 0
    exact ⟨a,head,(CheckpointRoundPrefixMatch.through_query k f p 0).subset (List.mem_append_left _ seen)⟩
  | sigma => exact sigma_first k f p
  | final =>
    obtain ⟨parts,a,head⟩ := final_trace_parts k f p
    exact ⟨a,by simp only [parts,List.head?_append,head,Option.some_or],List.mem_of_mem_head? head⟩

open CheckpointSetupProjection CheckpointOriginalDigest CheckpointDigestTiming CheckpointDigestPrefix
  CheckpointOriginalSite CheckpointPresetReturn CheckpointReachedPair CheckpointFirstSumcheck CheckpointSetupFold
  CheckpointInitialWalk CheckpointChainOrigin CheckpointTargetCheck in
set_option maxRecDepth 8192 in
theorem packet_selected_prefix_rate (j : CheckpointStatementVisit.Stage) (source : DigestSource) (k : KeyInput) (stage : Stage k)
    (queries allowance : ℕ) (budget : (packetProgram k stage).QueryBound queries) :
    let miss := fun (p : Equiv.Perm Block) => ∃ (f : FoldClaim k.lane.types) (u : k.lane.types.Running) (cp : SelectedCheckpoint.Site Block (List Bool)),
      CheckpointPending.readPacket k (stageBytes k stage p) = some f ∧ (limited k f allowance).run p = some u ∧
      (SelectedCheckpoint.inspect (j.site k f p) (checkedStage k stage allowance) []).run (answer p) = .found cp ∧
      (¬ ChainsUnique {Duplex.rootOf (tag k.app (List.ofFn k.seed))} cp.before ∨
        ∃ e ∈ (computation source k f).trace p ++ priorCalls j k f p, e ∉ cp.before)
    ((Finset.univ.filter miss).card : ℚ) / Fintype.card (Equiv.Perm Block) ≤
      permEscapeSum (fun i => (2*i+1+CheckpointOriginalDigest.roots.card)*Params.v1Modulus^12) (Fintype.card Block) 0 (queries+allowance) +
        permEscapeSum (fun i => (i+1)*Params.v1Modulus^12) (Fintype.card Block) 0 (queries+allowance) := by
  intro miss
  have rate := event_rate source [] (Equiv.refl Block) (by simp [Agrees]) _ _ (stage_calls k stage allowance queries budget) miss
  suffices cover : ∀ p, Agrees p [] → miss p → PermEscapes (capEsc CheckpointOriginalDigest.roots) (checkedStage k stage allowance) [] p ∨
      LateTerminal source [] (checkedStage k stage allowance) p by
    simpa [Agrees,dom] using rate cover
  intro p agree bad
  obtain ⟨f,u,cp,rd,ok,found,defect⟩ := bad
  let B := checkedStage k stage allowance
  by_cases esc : PermEscapes (capEsc CheckpointOriginalDigest.roots) B [] p
  · exact .inl esc
  right
  let x := j.site k f p
  obtain ⟨pre,rest,split,hist,free⟩ := cut [] p x B cp found
  obtain ⟨a,head,seenHead⟩ := stage_first j k f p
  let roots := CheckpointOriginalDigest.roots
  have rootIn : Duplex.rootOf (tag k.app (List.ofFn k.seed)) ∈ roots := Finset.mem_image.mpr ⟨_,Finset.mem_univ _,rfl⟩
  obtain ambiguous | ⟨e,seen,absent⟩ := defect
  · exfalso
    apply ambiguous
    rw [hist]
    have safe := fun bad => esc ((permEscapes_iff_traceEscapes ..).mpr bad)
    rw [split,traceEscapes_append] at safe
    have unique := chainsUnique_known (σ := p) (roots := roots) (h := []) (tr := pre)
      (fun e he => RoK.OracleComp.eq_of_mem_trace (A := B) (split ▸ List.mem_append_left _ he)) agree chainsUnique_nil (fun bad => safe (.inl bad))
    have lift (v ch) (c : BTChain {Duplex.rootOf (tag k.app (List.ofFn k.seed))} (known [] pre) v ch) :
        BTChain roots (known [] pre) v ch := by
      induction ch generalizing v with
      | nil => exact (Finset.singleton_subset_iff.mpr rootIn) c
      | cons e es ih => exact ⟨c.1,c.2.1,ih _ c.2.2⟩
    exact fun v a b ha hb => unique v a b (lift v a ha) (lift v b hb)
  have all := CheckpointSetupProjection.ordered_calls p roots [] agree B esc _ rootIn _ (a,p a)
    (by simp) head (fun entry he => stage_log k stage [] p f allowance rd ok (CheckpointComputeTrace.compute_final_trace k f p entry he))
  have sub := (stage_prefix j k f p).sublist.trans all
  rw [split] at sub
  have earlier := CheckpointOriginalSite.earlier [] pre _ _ x (p x) (hist ▸ free) sub
  have left := fun t ht => CheckpointDigestPrefix.forward_known [] pre t (earlier.subset ht)
  have prior : a ∈ dom (known [] pre) := List.mem_toFinset.mpr (List.mem_map.mpr ⟨_,left _ seenHead,rfl⟩)
  obtain kept | late := before_or_late source [] p agree roots B pre _ split esc k f _ a head prior (root_mem source k)
    (fun entry he => stage_log k stage [] p f allowance rd ok (digest_log source k f p entry he))
  · exact (absent (hist ▸ (List.mem_append.mp seen).elim (kept e) (left e))).elim
  · exact late

open AdaptiveFoldGame CheckpointFirstSumcheck CheckpointReachedPair CheckpointRoundPrefixMatch CheckpointTargetCheck
  CheckpointOriginalSite CheckpointSetupFold in
set_option maxRecDepth 8192 in
private theorem round_prefix_of_packet (k : KeyInput) (stage : CheckpointReachedPair.Stage k) (f g : FoldClaim k.lane.types)
    (p : Equiv.Perm Block) {out} (computed : evalWithAnswerFn (answers p) (compute k f) = some out)
    (opened : (k.app.relation (List.ofFn k.seed)).running (f.folds+1) out f.witness)
    (zero : f.fresh.1 = 0) (hf : f.folds < 64) (j : Fin 25) (h : Hist Block) (q : Completion h)
    (unique : ChainsUnique {Duplex.rootOf (tag k.app (List.ofFn k.seed))} h)
    (logged : ∀ e ∈ (digest f.running).trace p ++ priorCalls (.round j) k f p, e ∈ h)
    (allowance : ℕ) (gate : (openedPacket k (stageBytes k stage q.val) allowance).run q.val = some g) (hg : g.folds < 64)
    (addr : address k f p j = address k g q.val j) (quiet : ¬ Evidence k f g q.val)
    (clean : ¬ PermEscapes (capEsc {Duplex.rootOf (tag k.app (List.ofFn k.seed))}) (checkedStage k stage allowance) h q.val) :
    RoundPrefix k f g p q.val j := by
  let B := checkedStage k stage allowance
  obtain ⟨rd,fits,u,replayed,valid⟩ := (openedPacket_iff ..).mp gate
  have ok : (limited k g allowance).run q.val = some u := by simpa only [limited_run,ite_eq_left fits] using replayed
  have joined := chainsUnique_known (σ := q.val) (fun _ he => RoK.OracleComp.eq_of_mem_trace (A := B) he)
    q.property unique (fun hit => clean ((permEscapes_iff_traceEscapes ..).mpr hit))
  have prior := fun e he => logged e (List.mem_append_right _ he)
  obtain ⟨base,ops⟩ := same_ops k f g p q.val j hf hg _ joined (fun e he => mem_known.mpr (.inl (prior e he)))
    (fun e he => stage_log k stage h q.val g allowance rd ok (CheckpointComputeTrace.compute_final_trace k g q.val e
      ((stage_prefix (.round j) k g q.val).subset (List.mem_append_left _ he)))) addr
  obtain ⟨index,fresh,dig⟩ := statement_fields k f g p q.val hf hg base
  by_cases acc : f.running = g.running
  · have st : fileStatement k.app (List.ofFn k.seed) f = fileStatement k.app (List.ofFn k.seed) g := by
      simp only [fileStatement,index,fresh,acc]
    have saved := (zero_fresh_bounded k f _ _ _ _ zero (inner_bounded k f f p computed opened rfl)
      (inner_bounded k f g q.val replayed valid st.symm)).resolve_right (fun win => quiet (.inl win))
    exact inputs k f g p q.val j st saved base ops (fun e he => q.property e (prior e he))
  · have kept := (CheckpointFinalBlock.replay_trace (digest f.running) p q.val
      (fun e he => q.property e (logged e (List.mem_append_left _ he)))).1
    exact (quiet (.inr ((checked_pair ..).mpr ⟨acc,kept.trans dig⟩))).elim

open AdaptiveFoldGame CheckpointFirstSumcheck CheckpointReachedPair CheckpointRoundPrefixMatch CheckpointTargetCheck
  CheckpointOriginalSite CheckpointSetupFold in
set_option maxRecDepth 8192 in
theorem packet_polynomial_rate (k : KeyInput) (stage : CheckpointReachedPair.Stage k) (f : FoldClaim k.lane.types)
    (p : Equiv.Perm Block) {out} (computed : evalWithAnswerFn (answers p) (compute k f) = some out)
    (opened : (k.app.relation (List.ofFn k.seed)).running (f.folds+1) out f.witness)
    (zero : f.fresh.1 = 0) (hf : f.folds < 64) (j : Fin 25) (h : Hist Block) (ref : Completion h)
    (unique : ChainsUnique {Duplex.rootOf (tag k.app (List.ofFn k.seed))} h)
    (logged : ∀ e ∈ (digest f.running).trace p ++ priorCalls (.round j) k f p, e ∈ h)
    (queries allowance : ℕ) (budget : (packetProgram k stage).QueryBound queries) :
    (𝔼 q : Completion h, if ∃ g : FoldClaim k.lane.types,
      (openedPacket k (stageBytes k stage q.val) allowance).run q.val = some g ∧ g.folds < 64 ∧
      address k f p j = address k g q.val j ∧ ¬ Evidence k f g q.val ∧
      ¬ RoundPrefix k f g p q.val j then (1:ℝ) else 0) ≤
      (permEscapeSum (fun i => (2*i+1+1)*Params.v1Modulus^12) (Fintype.card Block)
        (dom h).card (queries+allowance) : ℚ) := by
  apply le_trans _ (CheckpointSelectedSigma.capacity_mean k h ref _ _ (stage_calls k stage allowance queries budget))
  apply Finset.expect_le_expect
  intro q _
  split
  next hit =>
    obtain ⟨g,gate,hg,addr,quiet,changed⟩ := hit
    split
    · exact le_rfl
    next clean => exact (changed (round_prefix_of_packet k stage f g p computed opened zero hf j h q unique logged allowance gate hg addr quiet clean)).elim
  next => split <;> norm_num

section
open CheckpointFirstSumcheck CheckpointTargetCheck CheckpointSetupFold CheckpointTerminalSigma

attribute [local irreducible] blockCodec draw proposal compute digest checkedStage priorCalls CheckpointStatementVisit.Stage.site candidateRow sigmaSite openedPacket stageBytes fileStatement

private theorem packet_mask_rate (j : CheckpointStatementVisit.Stage) (k : KeyInput) (stage : CheckpointReachedPair.Stage k)
    (f : FoldClaim k.lane.types) (p : Equiv.Perm Block) {out} (computed : evalWithAnswerFn (answers p) (compute k f) = some out)
    (opened : (k.app.relation (List.ofFn k.seed)).running (f.folds+1) out f.witness) (zero : f.fresh.1 = 0)
    (h : Hist Block) {T : Type} [Fintype T] (sample : T → Completion h)
    (unique : ChainsUnique {Duplex.rootOf (tag k.app (List.ofFn k.seed))} h)
    (logged : ∀ e ∈ (digest f.running).trace p ++ priorCalls j k f p, e ∈ h)
    (allowance : ℕ) (capacity : ℝ)
    (escape : (𝔼 t, @ite ℝ (PermEscapes (capEsc {Duplex.rootOf (tag k.app (List.ofFn k.seed))})
      (checkedStage k stage allowance) h (sample t).val) (Classical.propDecidable _) 1 0) ≤ capacity)
    (progress : FoldClaim k.lane.types → Equiv.Perm Block → Prop)
    (same : ∀ g q, g.folds < 64 → ∀ log : Hist Block, ChainsUnique {Duplex.rootOf (tag k.app (List.ofFn k.seed))} log →
      (∀ e ∈ priorCalls j k f p, e ∈ log) → (∀ e ∈ priorCalls j k g q, e ∈ log) → j.site k f p = j.site k g q →
      fileStatement k.app (List.ofFn k.seed) f = fileStatement k.app (List.ofFn k.seed) g ∨
        (f.running ≠ g.running ∧ (digest f.running).run p = (digest g.running).run q)) (loss : ℝ)
    (rate : (𝔼 t, let q := sample t; if ∃ (g : FoldClaim k.lane.types) (u : k.lane.types.Running) (log : Hist Block),
      evalWithAnswerFn (answers q.val) (compute k g) = some u ∧ (k.app.relation (List.ofFn k.seed)).running (g.folds+1) u g.witness ∧
      fileStatement k.app (List.ofFn k.seed) g = fileStatement k.app (List.ofFn k.seed) f ∧ j.site k g q.val = j.site k f p ∧
      ChainsUnique {Duplex.rootOf (tag k.app (List.ofFn k.seed))} log ∧ (∀ e ∈ h, e ∈ log) ∧
      (∀ e ∈ priorCalls j k g q.val, e ∈ log) ∧ ¬ Report k f.witness g.witness ∧ ¬ progress g q.val then (1:ℝ) else 0) ≤ loss) :
    (𝔼 t, let q := sample t; if ∃ g, (openedPacket k (stageBytes k stage q.val) allowance).run q.val = some g ∧ g.folds < 64 ∧
      j.site k g q.val = j.site k f p ∧ ¬ Evidence k f g q.val ∧ ¬ (Preserves k f g ∧ progress g q.val) then (1:ℝ) else 0) ≤
      capacity + loss := by
  let B := checkedStage k stage allowance
  apply le_trans _ (add_le_add escape rate)
  rw [←Finset.expect_add_distrib]
  apply Finset.expect_le_expect
  intro t _
  generalize sample t = q
  dsimp only
  split
  next hit =>
    obtain ⟨g,gate,hg,addr,quiet,mask⟩ := hit
    split
    · split <;> norm_num
    next clean =>
      obtain ⟨rd,fits,u,replayed,valid⟩ := (openedPacket_iff ..).mp gate
      have ok : (limited k g allowance).run q.val = some u := by simpa only [limited_run,ite_eq_left fits] using replayed
      have joined := chainsUnique_known (σ := q.val) (fun _ he => RoK.OracleComp.eq_of_mem_trace (A := B) he)
        q.property unique (fun hit => clean ((permEscapes_iff_traceEscapes ..).mpr hit))
      have sub := fun e (he : e ∈ h) => (mem_known (h := h) (tr := B.trace (answer q.val))).mpr (.inl he)
      have right := fun e he => stage_log k stage h q.val g allowance rd ok (CheckpointComputeTrace.compute_final_trace k g q.val e
        ((stage_prefix j k g q.val).subset (List.mem_append_left _ he)))
      rcases same g q.val hg _ joined (fun e he => sub e (logged e (List.mem_append_right _ he))) right addr.symm with st | ⟨ne,dig⟩
      · have saved := (CheckpointOriginalSite.zero_fresh_bounded k f _ _ _ _ zero (inner_bounded k f f p computed opened rfl)
          (inner_bounded k f g q.val replayed valid st.symm)).resolve_right (fun r => quiet (.inl r))
        have stuck := fun progress => mask ⟨⟨st.symm,saved.symm⟩,progress⟩
        rw [ite_eq_left ⟨g,u,_,replayed,valid,st.symm,addr,joined,sub,right,fun r => quiet (.inl r),stuck⟩,zero_add]
      · have kept := (CheckpointFinalBlock.replay_trace (digest f.running) p q.val
          (fun e he => q.property e (logged e (List.mem_append_left _ he)))).1
        exact (quiet (.inr ((checked_pair ..).mpr ⟨ne,kept.trans dig⟩))).elim
  next => split <;> split <;> norm_num

theorem packet_sigma_evidence (k : KeyInput) (stage : CheckpointReachedPair.Stage k) (f : FoldClaim k.lane.types)
    (p : Equiv.Perm Block) {out} (computed : evalWithAnswerFn (answers p) (compute k f) = some out)
    (opened : (k.app.relation (List.ofFn k.seed)).running (f.folds+1) out f.witness) (zero : f.fresh.1 = 0)
    (depth : f.folds < 64) (side : Bool) (nz : candidateRow k f p side ≠ 0) (h : Hist Block) (ref : Completion h)
    (unique : ChainsUnique {Duplex.rootOf (tag k.app (List.ofFn k.seed))} h)
    (logged : ∀ e ∈ (digest f.running).trace p ++ priorCalls .sigma k f p, e ∈ h)
    (fresh : sigmaSite k f p ∉ h.map Prod.fst) (room : h.length < Params.v1Modulus^16)
    (queries allowance : ℕ) (budget : (packetProgram k stage).QueryBound queries) :
    (𝔼 q : Completion h, if ∃ g, (openedPacket k (stageBytes k stage q.val) allowance).run q.val = some g ∧ g.folds < 64 ∧
      sigmaSite k g q.val = sigmaSite k f p ∧ ¬ Evidence k f g q.val ∧ ¬ (Preserves k f g ∧ (equation k g q.val).Nonzero) then (1:ℝ) else 0) ≤
      (permEscapeSum (fun i => (2*i+1+1)*Params.v1Modulus^12) (Fintype.card Block) (dom h).card (queries+allowance) : ℚ) +
        CheckpointPairRing.affineLoss h.length := by
  have rate := CheckpointSelectedSigma.inner_sigma_rate k f p computed opened zero depth side nz h ref fresh room
    (fun e he => logged e (List.mem_append_right _ (by simpa only [priorCalls] using he)))
  simpa only [CheckpointStatementVisit.Stage.site,id_eq] using packet_mask_rate .sigma k stage f p computed opened zero h (id : Completion h → Completion h) unique logged
    allowance _ (CheckpointSelectedSigma.capacity_mean k h ref _ _ (stage_calls k stage allowance queries budget)) (fun g q => (equation k g q).Nonzero)
    (fun g q hg => by simpa only [priorCalls,CheckpointStatementVisit.Stage.site] using at_sigma k f g p q depth hg)
    _ (by simpa only [priorCalls,CheckpointStatementVisit.Stage.site,id_eq] using rate)

theorem finite_packet_sigma (k : KeyInput) (stage : CheckpointReachedPair.Stage k) (f : FoldClaim k.lane.types)
    (p : Equiv.Perm Block) {out} (computed : evalWithAnswerFn (answers p) (compute k f) = some out)
    (opened : (k.app.relation (List.ofFn k.seed)).running (f.folds+1) out f.witness) (zero : f.fresh.1 = 0)
    (depth : f.folds < 64) (side : Bool) (nz : candidateRow k f p side ≠ 0) (h : Hist Block) (ref : Completion h)
    (unique : ChainsUnique {Duplex.rootOf (tag k.app (List.ofFn k.seed))} h)
    (logged : ∀ e ∈ (digest f.running).trace p ++ priorCalls .sigma k f p, e ∈ h)
    (fresh : sigmaSite k f p ∉ h.map Prod.fst) (room : h.length < Params.v1Modulus^16)
    (allowance slack : ℕ) :
    let available : Nonempty (Unused h) := ⟨⟨ref.val (sigmaSite k f p),current_unused fresh ref⟩⟩
    let sample := fun bits => proposal blockCodec h fresh available ref (draw blockCodec h available slack bits)
    (𝔼 bits, let q := sample bits; if ∃ g, (openedPacket k (stageBytes k stage q.val) allowance).run q.val = some g ∧ g.folds < 64 ∧
      sigmaSite k g q.val = sigmaSite k f p ∧ ¬ Evidence k f g q.val ∧ ¬ (Preserves k f g ∧ (equation k g q.val).Nonzero) then (1:ℝ) else 0) ≤
      (𝔼 bits, @ite ℝ (PermEscapes (capEsc {Duplex.rootOf (tag k.app (List.ofFn k.seed))}) (checkedStage k stage allowance)
        h (sample bits).val) (Classical.propDecidable _) 1 0) + (CheckpointPairRing.affineLoss h.length + 1/2^slack) := by
  intro available sample
  have rate := CheckpointSelectedSigma.finite_sigma_rate k f p computed opened zero depth side nz h ref fresh room slack
    (fun e he => logged e (List.mem_append_right _ (by simpa only [priorCalls] using he)))
  simpa only [CheckpointStatementVisit.Stage.site] using packet_mask_rate .sigma k stage f p computed opened zero h sample unique logged
    allowance _ le_rfl (fun g q => (equation k g q).Nonzero)
    (fun g q hg => by simpa only [priorCalls,CheckpointStatementVisit.Stage.site] using at_sigma k f g p q depth hg)
    _ (by simpa only [priorCalls,CheckpointStatementVisit.Stage.site,sample] using rate)

private theorem final_statement (k : KeyInput) (f : FoldClaim k.lane.types) (p : Equiv.Perm Block) (depth : f.folds < 64)
    (g : FoldClaim k.lane.types) (q : Equiv.Perm Block) (hg : g.folds < 64) (log : Hist Block)
    (uniq : ChainsUnique {Duplex.rootOf (tag k.app (List.ofFn k.seed))} log)
    (left : ∀ e ∈ priorCalls .final k f p, e ∈ log) (right : ∀ e ∈ priorCalls .final k g q, e ∈ log)
    (addr : CheckpointStatementVisit.Stage.final.site k f p = CheckpointStatementVisit.Stage.final.site k g q) :
    fileStatement k.app (List.ofFn k.seed) f = fileStatement k.app (List.ofFn k.seed) g ∨
      (f.running ≠ g.running ∧ (digest f.running).run p = (digest g.running).run q) :=
  of_sigma_ops k f g p q depth hg (by
      simp only [priorCalls,CheckpointStatementVisit.Stage.site] at left right addr
      have eq := congrArg List.dropLast (CheckpointFinalRowMatch.physical_ops k f g p q depth hg log uniq left right addr)
      simpa only [CheckpointFinalRowMatch.ops,List.dropLast_append_cons,List.dropLast_singleton,List.append_nil,
        CheckpointFinalRowMatch.pre,List.append_left_inj] using eq)

private theorem indicator_le {P : Prop} (a b : Decidable P) :
    @ite ℝ P a 1 0 ≤ @ite ℝ P b 1 0 := (Subsingleton.elim a b) ▸ le_rfl

theorem packet_final_evidence (k : KeyInput) (stage : CheckpointReachedPair.Stage k) (f : FoldClaim k.lane.types)
    (p : Equiv.Perm Block) {out} (computed : evalWithAnswerFn (answers p) (compute k f) = some out)
    (opened : (k.app.relation (List.ofFn k.seed)).running (f.folds+1) out f.witness) (zero : f.fresh.1 = 0)
    (depth : f.folds < 64) (nz : (equation k f p).Nonzero) (h : Hist Block) (ref : Completion h)
    (unique : ChainsUnique {Duplex.rootOf (tag k.app (List.ofFn k.seed))} h)
    (logged : ∀ e ∈ (digest f.running).trace p ++ priorCalls .final k f p, e ∈ h)
    (fresh : site k f p ∉ h.map Prod.fst) (room : h.length < Params.v1Modulus^16)
    (queries allowance : ℕ) (budget : (packetProgram k stage).QueryBound queries) :
    (𝔼 q : Completion h, if ∃ g, (openedPacket k (stageBytes k stage q.val) allowance).run q.val = some g ∧ g.folds < 64 ∧
      site k g q.val = site k f p ∧ ¬ Evidence k f g q.val then (1:ℝ) else 0) ≤
      (permEscapeSum (fun i => (2*i+1+1)*Params.v1Modulus^12) (Fintype.card Block) (dom h).card (queries+allowance) : ℚ) +
        rootLoss h.length := by
  have rate := CheckpointFinalRowMatch.inner_final_rate k f p computed opened zero depth nz h ref fresh room
    fun e he => logged e (List.mem_append_right _ (by simpa only [priorCalls] using he))
  classical
  simpa only [and_false,not_false_eq_true,and_true,priorCalls,CheckpointStatementVisit.Stage.site,id_eq] using packet_mask_rate .final k stage f p computed opened zero h (id : Completion h → Completion h) unique logged allowance _
    (CheckpointSelectedSigma.capacity_mean k h ref _ _ (stage_calls k stage allowance queries budget)) (fun _ _ => False)
    (final_statement k f p depth) _ (by
      apply le_trans _ rate
      apply Finset.expect_le_expect
      intro t _
      simp only [id_eq,priorCalls,CheckpointStatementVisit.Stage.site,not_false_eq_true,and_true,CheckpointFinalRowMatch.UnreportedFinal]
      exact indicator_le _ _)

theorem finite_packet_final (k : KeyInput) (stage : CheckpointReachedPair.Stage k) (f : FoldClaim k.lane.types)
    (p : Equiv.Perm Block) {out} (computed : evalWithAnswerFn (answers p) (compute k f) = some out)
    (opened : (k.app.relation (List.ofFn k.seed)).running (f.folds+1) out f.witness) (zero : f.fresh.1 = 0)
    (depth : f.folds < 64) (nz : (equation k f p).Nonzero) (h : Hist Block) (ref : Completion h)
    (unique : ChainsUnique {Duplex.rootOf (tag k.app (List.ofFn k.seed))} h)
    (logged : ∀ e ∈ (digest f.running).trace p ++ priorCalls .final k f p, e ∈ h)
    (fresh : site k f p ∉ h.map Prod.fst) (room : h.length < Params.v1Modulus^16)
    (allowance slack : ℕ) :
    let available : Nonempty (Unused h) := ⟨⟨ref.val (site k f p),current_unused fresh ref⟩⟩
    let sample := fun bits => proposal blockCodec h fresh available ref (draw blockCodec h available slack bits)
    (𝔼 bits, let q := sample bits; if ∃ g, (openedPacket k (stageBytes k stage q.val) allowance).run q.val = some g ∧ g.folds < 64 ∧
      site k g q.val = site k f p ∧ ¬ Evidence k f g q.val then (1:ℝ) else 0) ≤
      (𝔼 bits, @ite ℝ (PermEscapes (capEsc {Duplex.rootOf (tag k.app (List.ofFn k.seed))}) (checkedStage k stage allowance)
        h (sample bits).val) (Classical.propDecidable _) 1 0) + (rootLoss h.length + 1/2^slack) := by
  intro available sample
  have rate := CheckpointFinalRowMatch.finite_final_rate k f p computed opened zero depth nz h ref fresh room slack
    fun e he => logged e (List.mem_append_right _ (by simpa only [priorCalls] using he))
  classical
  simpa only [and_false,not_false_eq_true,and_true,priorCalls,CheckpointStatementVisit.Stage.site,id_eq] using packet_mask_rate .final k stage f p computed opened zero h sample unique logged allowance _ le_rfl (fun _ _ => False)
    (final_statement k f p depth) _ (by
      apply le_trans _ rate
      apply Finset.expect_le_expect
      intro t _
      simp only [sample,priorCalls,CheckpointStatementVisit.Stage.site,not_false_eq_true,and_true,CheckpointFinalRowMatch.UnreportedFinal]
      exact indicator_le _ _)

set_option maxRecDepth 8192 in
theorem finite_final_visit_rate (k : KeyInput) (stage : CheckpointReachedPair.Stage k) (h : Hist Block)
    (ref : Completion h) (x : Block) (fresh : x ∉ h.map Prod.fst) (room : h.length < Params.v1Modulus^16)
    (unique : ChainsUnique {Duplex.rootOf (tag k.app (List.ofFn k.seed))} h)
    (queries allowance slack : ℕ) (budget : (packetProgram k stage).QueryBound queries) :
    let packet := fun p => (openedPacket k (stageBytes k stage p) allowance).run p
    let free : Nonempty (Unused h) := ⟨⟨ref.val x,current_unused fresh ref⟩⟩
    (𝔼 p : Completion h, match packet p.val with
      | none => 0
      | some f => if f.folds < 64 ∧ f.fresh.1 = 0 ∧ (equation k f p.val).Nonzero ∧ site k f p.val = x ∧
          (∀ e ∈ (digest f.running).trace p.val ++ priorCalls .final k f p.val, e ∈ h) then
          𝔼 bits, let q := proposal blockCodec h fresh free p (draw blockCodec h free slack bits)
                  if ∃ g, packet q.val = some g ∧ g.folds < 64 ∧ site k g q.val = x ∧ ¬ Evidence k f g q.val
                  then (1:ℝ) else 0
        else 0) ≤
      (permEscapeSum (fun i => (2*i+1+1)*Params.v1Modulus^12) (Fintype.card Block) (dom h).card (queries+allowance) : ℚ) +
        rootLoss h.length + 2/2^slack := by
  intro packet free
  let _ : Nonempty (Completion h) := ⟨ref⟩
  let risk (q : Completion h) := @ite ℝ (PermEscapes (capEsc {Duplex.rootOf (tag k.app (List.ofFn k.seed))})
    (checkedStage k stage allowance) h q.val) (Classical.propDecidable _) 1 0
  have pos (q) : 0 ≤ risk q := by dsimp only [risk]; split <;> norm_num
  have bias := proposal_bias blockCodec h fresh ref slack risk pos (fun q => by dsimp only [risk]; split <;> norm_num)
  have cap := CheckpointSelectedSigma.capacity_mean k h ref _ _ (stage_calls k stage allowance queries budget)
  change (𝔼 q, risk q) ≤ _ at cap
  let residual := rootLoss h.length + 1/2^slack
  have nn : 0 ≤ residual := by unfold residual rootLoss atom; positivity
  apply le_trans (b := (𝔼 p : Completion h, ((𝔼 bits,
    risk (proposal blockCodec h fresh free p (draw blockCodec h free slack bits))) + residual)))
  · apply Finset.expect_le_expect
    intro p _
    have off : 0 ≤ (𝔼 bits, risk (proposal blockCodec h fresh free p (draw blockCodec h free slack bits))) + residual :=
      add_nonneg (Finset.expect_nonneg fun _ _ => pos _) nn
    dsimp only
    split
    next => exact off
    next f hit =>
      split
      next ok =>
        obtain ⟨depth,zero,nz,rfl,logged⟩ := ok
        obtain ⟨_,_,u,out,valid⟩ := (openedPacket_iff ..).mp hit
        exact finite_packet_final k stage f p.val out valid zero depth nz h p unique logged fresh room allowance slack
      next => exact off
  · rw [Finset.expect_add_distrib,Fintype.expect_const]
    dsimp only at bias
    dsimp only [residual]
    rw [show (2:ℝ)/2^slack = 1/2^slack + 1/2^slack by ring]
    linarith only [(abs_le.mp bias).2,cap]

end

section
open CheckpointFirstSumcheck CheckpointReachedPair CheckpointSetupFold CheckpointTargetCheck
private theorem advance (k : KeyInput) (f g : FoldClaim k.lane.types) (p q : Equiv.Perm Block) (j : Fin 25)
    (pre : RoundPrefix k f g p q j) (pending : Pending k f p j.val) (same : address k g q j = address k f p j)
    (miss : (difference k f p j).eval (CheckpointRoundUniform.scalar (q (address k f p j))) ≠ 0) :
    Pending k g q (j.val+1) := by
  refine ⟨pending.1 ∘ pre.correctStart_iff.mpr,?_⟩
  intro i hi
  rcases lt_or_eq_of_le (show i ≤ j by omega) with lt | rfl
  · exact fun hit => pending.2 i lt ((pre.prior_eval i lt).trans hit)
  · rwa [←same_difference k f g p q i pre,physical_reply,same]

private theorem round_miss_le (k : KeyInput) (stage : CheckpointReachedPair.Stage k) (f : FoldClaim k.lane.types)
    (p : Equiv.Perm Block) {out} (computed : evalWithAnswerFn (answers p) (compute k f) = some out)
    (opened : (k.app.relation (List.ofFn k.seed)).running (f.folds+1) out f.witness)
    (zero : f.fresh.1 = 0) (hf : f.folds < 64) (j : Fin 25) (pending : Pending k f p j.val)
    (h : Hist Block) (q : Completion h) (unique : ChainsUnique {Duplex.rootOf (tag k.app (List.ofFn k.seed))} h)
    (logged : ∀ e ∈ (digest f.running).trace p ++ priorCalls (.round j) k f p, e ∈ h)
    (allowance : ℕ) :
    (if ∃ g, (openedPacket k (stageBytes k stage q.val) allowance).run q.val = some g ∧
      g.folds < 64 ∧ address k g q.val j = address k f p j ∧ ¬ Evidence k f g q.val ∧
      ¬ (RoundPrefix k f g p q.val j ∧ Pending k g q.val (j.val+1)) then (1:ℝ) else 0) ≤
      @ite ℝ (PermEscapes (capEsc {Duplex.rootOf (tag k.app (List.ofFn k.seed))}) (checkedStage k stage allowance) h q.val)
        (Classical.propDecidable _) 1 0 +
        (if difference k f p j ≠ 0 ∧ (difference k f p j).eval (CheckpointRoundUniform.scalar (q.val (address k f p j))) = 0 then 1 else 0) := by
  split
  next hit =>
    obtain ⟨g,gate,depth,addr,quiet,stalled⟩ := hit
    split
    · split <;> norm_num
    next clean =>
      split
      · norm_num
      next outside =>
        have pre := round_prefix_of_packet k stage f g p computed opened zero hf j h q unique logged allowance gate depth addr.symm quiet clean
        have nz := pending_polynomial k f p j (fold_of_output k f p computed) pending
        exact (stalled ⟨pre,advance k f g p q.val j pre pending addr (fun root => outside ⟨nz,root⟩)⟩).elim
  next => split <;> split <;> norm_num

theorem packet_round_advance (k : KeyInput) (stage : CheckpointReachedPair.Stage k) (f : FoldClaim k.lane.types)
    (p : Equiv.Perm Block) {out} (computed : evalWithAnswerFn (answers p) (compute k f) = some out)
    (opened : (k.app.relation (List.ofFn k.seed)).running (f.folds+1) out f.witness)
    (zero : f.fresh.1 = 0) (hf : f.folds < 64) (j : Fin 25) (pending : Pending k f p j.val)
    (h : Hist Block) (ref : Completion h) (unique : ChainsUnique {Duplex.rootOf (tag k.app (List.ofFn k.seed))} h)
    (logged : ∀ e ∈ (digest f.running).trace p ++ priorCalls (.round j) k f p, e ∈ h)
    (fresh : address k f p j ∉ h.map Prod.fst) (room : h.length < Params.v1Modulus^16)
    (queries allowance : ℕ) (budget : (packetProgram k stage).QueryBound queries) :
    (𝔼 q : Completion h, if ∃ g, (openedPacket k (stageBytes k stage q.val) allowance).run q.val = some g ∧
      g.folds < 64 ∧ address k g q.val j = address k f p j ∧ ¬ Evidence k f g q.val ∧
      ¬ (RoundPrefix k f g p q.val j ∧ Pending k g q.val (j.val+1)) then (1:ℝ) else 0) ≤
      (permEscapeSum (fun i => (2*i+1+1)*Params.v1Modulus^12) (Fintype.card Block) (dom h).card (queries+allowance) : ℚ) +
        CheckpointRoundUniform.rootLoss h.length := by
  have cap := CheckpointSelectedSigma.capacity_mean k h ref _ _ (stage_calls k stage allowance queries budget)
  apply le_trans _ (add_le_add cap (CheckpointSelectedSumcheck.fixed_root k f p j h ref _ fresh room))
  rw [←Finset.expect_add_distrib]
  exact Finset.expect_le_expect fun q _ => round_miss_le k stage f p computed opened zero hf j pending h q unique logged allowance

attribute [local irreducible] blockCodec draw proposal difference CheckpointFirstSumcheck.address CheckpointRoundUniform.scalar in
set_option maxRecDepth 8192 in
theorem finite_packet_round (k : KeyInput) (stage : CheckpointReachedPair.Stage k) (f : FoldClaim k.lane.types)
    (p : Equiv.Perm Block) {out} (computed : evalWithAnswerFn (answers p) (compute k f) = some out)
    (opened : (k.app.relation (List.ofFn k.seed)).running (f.folds+1) out f.witness)
    (zero : f.fresh.1 = 0) (hf : f.folds < 64) (j : Fin 25) (pending : Pending k f p j.val)
    (h : Hist Block) (ref : Completion h) (unique : ChainsUnique {Duplex.rootOf (tag k.app (List.ofFn k.seed))} h)
    (logged : ∀ e ∈ (digest f.running).trace p ++ priorCalls (.round j) k f p, e ∈ h)
    (fresh : address k f p j ∉ h.map Prod.fst) (room : h.length < Params.v1Modulus^16)
    (allowance slack : ℕ) :
    let x := address k f p j
    let free : Nonempty (Unused h) := ⟨⟨ref.val x,current_unused fresh ref⟩⟩
    let sample := fun bits => proposal blockCodec h fresh free ref (draw blockCodec h free slack bits)
    (𝔼 bits, let q := sample bits; if ∃ g, (openedPacket k (stageBytes k stage q.val) allowance).run q.val = some g ∧
      g.folds < 64 ∧ address k g q.val j = address k f p j ∧ ¬ Evidence k f g q.val ∧
      ¬ (RoundPrefix k f g p q.val j ∧ Pending k g q.val (j.val+1)) then (1:ℝ) else 0) ≤
      (𝔼 bits, @ite ℝ (PermEscapes (capEsc {Duplex.rootOf (tag k.app (List.ofFn k.seed))}) (checkedStage k stage allowance) h
        (sample bits).val) (Classical.propDecidable _) 1 0) + (CheckpointRoundUniform.rootLoss h.length + 1/2^slack) := by
  intro x free sample
  let d := difference k f p j
  have nz : d ≠ 0 := pending_polynomial k f p j (fold_of_output k f p computed) pending
  let score (b : Block) := if d.eval (CheckpointRoundUniform.scalar b) = 0 then (1:ℝ) else 0
  have roots := CheckpointRoundUniform.unused_root d nz (degree k f p j) h _ le_rfl room
  have rare : (𝔼 bits, score ((sample bits).val x)) ≤ CheckpointRoundUniform.rootLoss h.length + 1/2^slack :=
    proposal_output_mean_le blockCodec h fresh free ref slack score
      (fun _ => by dsimp only [score]; split <;> norm_num) (fun _ => by dsimp only [score]; split <;> norm_num) roots
  apply le_trans _ (add_le_add le_rfl rare)
  rw [←Finset.expect_add_distrib]
  apply Finset.expect_le_expect
  intro bits _
  have live : difference k f p j ≠ 0 := nz
  simpa only [score,d,x,and_iff_right live] using round_miss_le k stage f p computed opened zero hf j pending h (sample bits) unique logged allowance

end

open CheckpointSetupProjection in
private theorem stage_digest (stage : CheckpointStatementVisit.Stage) (k : KeyInput) (f : FoldClaim k.lane.types)
    (h : Hist Block) (A : Producer) (allowance total : ℕ) (p : Equiv.Perm Block) (cp : SelectedCheckpoint.Site Block (List Bool))
    (read : readFold k.seed (A.run (answer p)) = some ⟨k,f⟩)
    (pass : (CheckpointOriginalVerifier.inspect k.seed (A.run (answer p)) allowance total).run p = true)
    (found : (SelectedCheckpoint.inspect (stage.site k f p) A h).run (answer p) = .found cp)
    (ordered : ¬ Unordered h k.seed A allowance p) (stable : ¬ CheckpointOriginalDigest.Changed .running h k.seed A allowance p)
    (q : Completion cp.before) : (CheckpointTargetCheck.digest f.running).run q.val = (CheckpointTargetCheck.digest f.running).run p := by
  obtain ⟨a,head,seen⟩ := stage_first stage k f p
  have logs := (CheckpointSelectedSumcheck.checked_trace k f h A allowance total p _ _
    (stage_prefix stage k f p).sublist read pass).2.2 ordered cp found
  exact original_digest k f h A allowance total p _ cp read pass found ⟨a,head,logs _ seen⟩ stable q

theorem stage_report_stable (stage : CheckpointStatementVisit.Stage) (k : KeyInput) (f g : FoldClaim k.lane.types) (h : Hist Block) (A : Producer)
    (allowance total : ℕ) (p : Completion h) (cp : SelectedCheckpoint.Site Block (List Bool))
    (read : readFold k.seed (A.run (answer p.val)) = some ⟨k,f⟩)
    (pass : (CheckpointOriginalVerifier.inspect k.seed (A.run (answer p.val)) allowance total).run p.val = true)
    (found : (SelectedCheckpoint.inspect (stage.site k f p.val) A h).run (answer p.val) = .found cp)
    (q : Completion cp.before)
    (rd : readFold k.seed ((cp.next (q.val (stage.site k f p.val))).run (answer q.val)) = some ⟨k,g⟩)
    (ok : (CheckpointOriginalVerifier.inspect k.seed ((cp.next (q.val (stage.site k f p.val))).run (answer q.val)) allowance total).run q.val = true)
    (addr : stage.site k g q.val = stage.site k f p.val)
    (ready : ∀ w ∈ [p.val,q.val], ¬ Unordered h k.seed A allowance w ∧ ¬ CheckpointOriginalDigest.Changed .running h k.seed A allowance w) :
    (report k f g).run q.val = (report k f g).run p.val := by
  have fresh : stage.site k f p.val ∉ h.map Prod.fst := by intro mem; simp [SelectedCheckpoint.inspect,mem] at found
  have loc := found
  simp only [SelectedCheckpoint.inspect,ite_eq_right fresh] at loc
  obtain ⟨old,_,resume⟩ := SelectedCheckpoint.located _ A h p.val p.property fresh cp loc
  have again := (CheckpointReplayPrefix.locate_again _ A h p.val q.val cp loc q.property).1
  have selected : (SelectedCheckpoint.inspect (stage.site k g q.val) A h).run (answer q.val) = .found cp := by
    simpa only [addr,SelectedCheckpoint.inspect,ite_eq_right fresh] using again
  rw [←(resume q.val q.property).1] at rd ok
  have left := stage_digest stage k f h A allowance total p.val cp read pass found
    (ready _ (by simp)).1 (ready _ (by simp)).2 q
  have right := stage_digest stage k g h A allowance total q.val cp rd ok selected
    (ready _ (by simp)).1 (ready _ (by simp)).2 ⟨p.val,old⟩
  have checks : (checkDigest (CheckpointPhysicalReport.encode (.digest f.running g.running))).run q.val =
      (checkDigest (CheckpointPhysicalReport.encode (.digest f.running g.running))).run p.val := by
    apply Bool.eq_iff_iff.mpr
    rw [checked_pair,checked_pair,left,←right]
  dsimp only [report]
  split
  · rfl
  · simp only [RoK.OracleComp.run_map,checks]

open AdaptiveFoldGame.HistoryAdaptiveFork.ChosenFile Finset
open CheckpointFinalEntry (decode)

noncomputable def acceptAt (k : KeyInput) (x : Block) (cp : SelectedCheckpoint.Site Block (List Bool))
    (allowance total : ℕ) (q : Completion cp.before) : Bool :=
  CheckpointStatementVisit.accepts (CheckpointStatementVisit.address .final (fun a => decide (a = k.app)) k.seed allowance total)
    x cp.next cp.before q.val

private theorem acceptAt_iff (k : KeyInput) (x : Block) (cp : SelectedCheckpoint.Site Block (List Bool))
    (allowance total : ℕ) (q : Completion cp.before) : acceptAt k x cp allowance total q = true ↔
    ∃ g, Physical k g ((cp.next (q.val x)).run (answer q.val)) x q.val allowance total := by
  rw [acceptAt,CheckpointStatementVisit.accepts,decide_eq_true_eq]
  constructor
  · exact CheckpointStatementVisit.same_key_return .final k _ (fun _ => of_decide_eq_true) _ _ _ allowance total
  · rintro ⟨g,rd,ok,site⟩
    exact (CheckpointStatementVisit.address_iff ..).mpr ⟨k,g,rd,decide_eq_true rfl,ok,site⟩

noncomputable def reportFrom (k : KeyInput) (f : FoldClaim k.lane.types) (bytes : List Bool) :
    Kind14RetryProgram.Program (Option (List UInt8)) :=
  match readFold k.seed bytes with
  | some ⟨l,g⟩ => if same : l = k then report k f (same ▸ g) else .pure none
  | none => .pure none

private theorem reportFrom_read (k : KeyInput) (f g : FoldClaim k.lane.types) (bytes : List Bool)
    (read : readFold k.seed bytes = some ⟨k,g⟩) : reportFrom k f bytes = report k f g := by
  simp only [reportFrom,read,dite_true]

open AdaptiveFoldGame CheckpointPhysicalReport in
theorem reportFrom_opening (k : KeyInput) (f : FoldClaim k.lane.types) (raw : List Bool)
    (p : Equiv.Perm Block) (bs : List UInt8) (hit : (reportFrom k f raw).run p = some bs) :
    (∃ o, readOpening bs = some o ∧ f.Extracted (k.app.relation (List.ofFn k.seed)) o) ∨
      (checkDigest bs).run p = true := by
  unfold reportFrom at hit
  split at hit
  next l g _ =>
    split at hit
    next same =>
      subst l
      rcases report_sound k f g p bs hit with ⟨rfl,valid⟩ | ⟨_,digest⟩
      · exact .inl ⟨_,(readOpening_canonical ..).mpr rfl,valid⟩
      · exact .inr digest
    next => cases hit
  next => cases hit

theorem reportFrom_calls (k : KeyInput) (f : FoldClaim k.lane.types) (bytes : List Bool) :
    (reportFrom k f bytes).QueryBound 330 := by
  unfold reportFrom
  split
  · split
    · exact report_calls ..
    · exact .pure _ _
  · exact .pure _ _

noncomputable def outputAt (k : KeyInput) (f : FoldClaim k.lane.types) (x : Block)
    (cp : SelectedCheckpoint.Site Block (List Bool)) (q : Completion cp.before) : Option (List UInt8) :=
  (reportFrom k f ((cp.next (q.val x)).run (answer q.val))).run q.val

theorem output_of_evidence (k : KeyInput) (f g : FoldClaim k.lane.types) (x : Block)
    (cp : SelectedCheckpoint.Site Block (List Bool)) (q : Completion cp.before)
    (read : readFold k.seed ((cp.next (q.val x)).run (answer q.val)) = some ⟨k,g⟩)
    (win : Evidence k f g q.val) : ¬ (outputAt k f x cp q).isNone = true := by
  rw [outputAt,reportFrom_read k f g _ read,Option.isNone_iff_eq_none]
  exact Option.isSome_iff_ne_none.mp ((report_found ..).mpr win)

section
open AdaptiveFoldGame.Kind14History CheckpointStatementVisit CheckpointSelectionLaw
variable (app : AdaptiveFoldGame.Application) (z : Seed) (A : Producer) (h : Hist Block)
    (allowance total trials : ℕ)

noncomputable def reportDrift (p q : Equiv.Perm Block) : ℝ :=
  match readFold z (A.run (answer p)) with
  | none => 0
  | some ⟨k,f⟩ =>
    let test := reportFrom k f (A.run (answer q))
    if test.run p = test.run q then 0 else 1

theorem stage_drift_rate (stage : Stage) (ref : Completion h) (N : ℕ) (bound : A.QueryBound N)
    (room : h.length+N < Params.v1Modulus^5) :
    let select := CheckpointStatementVisit.address stage (fun a => decide (a = app)) z allowance total
    let risk := fun p => if Unordered h z A allowance p ∨ CheckpointOriginalDigest.Changed .running h z A allowance p
      then (1:ℝ) else 0
    (𝔼 p : Completion h, successful select (reportDrift z A p.val) A h trials p) ≤
      2 * (𝔼 p : Completion h, risk p.val) := by
  intro select risk
  have nonneg (q) : 0 ≤ risk q := by dsimp only [risk]; split <;> norm_num
  have point (p : Completion h) : successful select (reportDrift z A p.val) A h trials p ≤
      risk p.val + successful select risk A h trials p := by
    unfold successful
    cases orig : select (A.run (answer p.val)) p.val with
    | none => simpa only [add_zero] using nonneg p.val
    | some x =>
      cases found : (SelectedCheckpoint.inspect x A h).run (answer p.val) with
      | absent | previous | inverse => simpa only [found,add_zero] using nonneg p.val
      | found cp =>
        simp only [found]
        have located := SelectedCheckpoint.inspected p.property found
        let _ : Nonempty (Completion cp.before) := ⟨⟨p.val,located.1⟩⟩
        rw [← Fintype.expect_const (risk p.val) (ι := Retry.Tape (Completion cp.before) trials),← expect_add_distrib]
        apply expect_le_expect
        intro bits _
        cases hit : (sample select x cp trials bits).1 with
        | none => simpa only [Option.map_none,Option.getD_none,add_zero] using nonneg p.val
        | some q =>
          simp only [Option.map_some,Option.getD_some]
          obtain ⟨k,f,rd,adm,ok,site⟩ := (address_iff ..).mp orig
          have seed := readFold_seed rd
          subst z
          dsimp only [reportDrift]
          rw [rd]
          change (if (reportFrom k f (A.run (answer q.val))).run p.val = (reportFrom k f (A.run (answer q.val))).run q.val
            then (0:ℝ) else 1) ≤ _
          split
          next => exact add_nonneg (nonneg _) (nonneg _)
          next different =>
            by_cases a : Unordered h k.seed A allowance p.val ∨ CheckpointOriginalDigest.Changed .running h k.seed A allowance p.val
            · simpa only [risk,ite_eq_left a,le_add_iff_nonneg_right] using nonneg q.val
            by_cases b : Unordered h k.seed A allowance q.val ∨ CheckpointOriginalDigest.Changed .running h k.seed A allowance q.val
            · simp only [risk,ite_eq_right a,ite_eq_left b,zero_add,le_refl]
            change stage.site k f p.val = x at site
            subst x
            have chosen := CheckpointStatementVisit.returned select _ cp trials bits q hit
            have appEq := of_decide_eq_true adm
            obtain ⟨g,read,pass,addr⟩ := same_key_return stage k _ (fun _ yes => (of_decide_eq_true yes).trans appEq.symm)
              _ _ q.val allowance total chosen
            have loc := located.2.2 q.val q.property
            rw [←loc.1] at read
            rw [reportFrom_read k f g _ read] at different
            apply False.elim (different ?_)
            exact (stage_report_stable stage k f g h A allowance total p cp rd ok found q (loc.1 ▸ read) pass addr
              (by simpa [List.mem_cons,not_or] using And.intro (not_or.mp a) (not_or.mp b))).symm
  have avg := expect_le_expect (s := univ) (fun p _ => point p)
  rw [expect_add_distrib] at avg
  rw [two_mul]
  exact avg.trans (add_le_add_right (original_distribution select risk A h ref trials N bound room nonneg) _)


end

noncomputable def terminalOutput (k : KeyInput) (f : FoldClaim k.lane.types) (x : Block)
    (cp : SelectedCheckpoint.Site Block (List Bool)) (allowance total trials : ℕ)
    (bits : Retry.Tape (Completion cp.before) trials) : Option (List UInt8) :=
  (Retry.search (acceptAt k x cp allowance total) trials bits).1.bind (outputAt k f x cp)

open CheckpointPhysicalReport (encode) in
theorem terminal_output_sound (k : KeyInput) (f : FoldClaim k.lane.types) (x : Block)
    (cp : SelectedCheckpoint.Site Block (List Bool)) (allowance total trials : ℕ)
    (bits : Retry.Tape (Completion cp.before) trials) (bytes : List UInt8)
    (out : terminalOutput k f x cp allowance total trials bits = some bytes) :
    ∃ q g, (Retry.search (acceptAt k x cp allowance total) trials bits).1 = some q ∧
      Physical k g ((cp.next (q.val x)).run (answer q.val)) x q.val allowance total ∧
      (let v := fun i => f.witness i - g.witness i
       (bytes = encode (.msis v) ∧ f.Extracted (k.app.relation (List.ofFn k.seed)) (.inr v)) ∨
       (bytes = encode (.digest f.running g.running) ∧ (checkDigest bytes).run q.val = true)) := by
  obtain ⟨q,found,produced⟩ := Option.bind_eq_some_iff.mp out
  have hit := CheckpointBlockChosen.search_read _ trials bits q found
  obtain ⟨g,physical⟩ := (acceptAt_iff k x cp allowance total q).mp hit
  unfold outputAt at produced
  rw [reportFrom_read k f g _ physical.1] at produced
  exact ⟨q,g,found,physical,report_sound k f g q.val bytes produced⟩

section
open CheckpointStatementVisit
variable (k : KeyInput) (root : FoldClaim k.lane.types) (original : Equiv.Perm Block) (A : Producer)
    (h : Hist Block) (allowance total : ℕ) (tries : Stage → ℕ)
    (coins : ∀ j (cp : SelectedCheckpoint.Site Block (List Bool)), Completion cp.before → Retry.Tape (Completion cp.before) (tries j))

noncomputable def scanWith {R : Type} (choose : Stage → List Bool → Equiv.Perm Block → Option Block)
    (check : Equiv.Perm Block → Equiv.Perm Block → List Bool → Option (List UInt8))
    (finish : Option (List UInt8) → R) (draw : ∀ j (cp : SelectedCheckpoint.Site Block (List Bool)),
      Completion cp.before → (Retry.Tape (Completion cp.before) (tries j) → R) → R) :
    List Stage → Equiv.Perm Block → R
  | [], _ => finish none
  | j :: rest, p =>
    let select := choose j
    match select (A.run (answer p)) p with
    | none => finish none
    | some x =>
      match (SelectedCheckpoint.inspect x A h).run (answer p) with
      | .found cp =>
        if saved : Agrees p cp.before then draw j cp ⟨p,saved⟩ fun tape =>
          match (sample select x cp (tries j) tape).1 with
          | none => finish none
          | some q =>
            match check p q.val ((cp.next (q.val x)).run (answer q.val)) with
            | some bytes => finish (some bytes)
            | none => scanWith choose check finish draw rest q.val
        else finish none
      | _ => finish none

theorem scan_return (choose : Stage → List Bool → Equiv.Perm Block → Option Block)
    (check : Equiv.Perm Block → Equiv.Perm Block → List Bool → Option (List UInt8))
    (stages : List Stage) (p : Equiv.Perm Block) (bytes : List UInt8)
    (out : scanWith A h tries choose check id (fun j cp v run => run (coins j cp v)) stages p = some bytes) :
    ∃ j ∈ stages, ∃ x, ∃ cp : SelectedCheckpoint.Site Block (List Bool), ∃ view q : Completion cp.before,
      choose j (A.run (answer view.val)) view.val = some x ∧ (SelectedCheckpoint.inspect x A h).run (answer view.val) = .found cp ∧
      (sample (choose j) x cp (tries j) (coins j cp view)).1 = some q ∧
      check view.val q.val ((cp.next (q.val x)).run (answer q.val)) = some bytes := by
  induction stages generalizing p with
  | nil => cases out
  | cons j rest ih =>
    rw [scanWith] at out
    split at out
    next => cases out
    next x selected =>
      split at out
      next cp located =>
        split at out
        next saved =>
          dsimp only at out
          split at out
          next => cases out
          next q found =>
            split at out
            next b hit =>
              cases Option.some.inj out
              exact ⟨j,List.mem_cons_self,x,cp,⟨p,saved⟩,q,selected,located,found,hit⟩
            next =>
              obtain ⟨j',mem,k⟩ := ih q.val out
              exact ⟨j',List.mem_cons_of_mem _ mem,k⟩
        next => cases out
      next => cases out

noncomputable abbrev scanReports :=
  scanWith A h tries (fun j => CheckpointStatementVisit.address j (fun a => decide (a = k.app)) k.seed allowance total) (fun _ _ raw => (reportFrom k root raw).run original) id
    (fun j cp p run => run (coins j cp p))

open CheckpointPhysicalReport (encode) in
theorem scanReports_sound (stages : List Stage) (p : Equiv.Perm Block) (bytes : List UInt8)
    (out : scanReports k root original A h allowance total tries coins stages p = some bytes) :
    ∃ j ∈ stages, ∃ x, ∃ cp : SelectedCheckpoint.Site Block (List Bool), ∃ view q : Completion cp.before, ∃ g,
      let select := CheckpointStatementVisit.address j (fun a => decide (a = k.app)) k.seed allowance total
      let raw := (cp.next (q.val x)).run (answer q.val)
      select (A.run (answer view.val)) view.val = some x ∧ (SelectedCheckpoint.inspect x A h).run (answer view.val) = .found cp ∧
      (sample select x cp (tries j) (coins j cp view)).1 = some q ∧ readFold k.seed raw = some ⟨k,g⟩ ∧
      (CheckpointOriginalVerifier.inspect k.seed raw allowance total).run q.val = true ∧ j.site k g q.val = x ∧
      (let v := fun i => root.witness i - g.witness i
       (bytes = encode (.msis v) ∧ root.Extracted (k.app.relation (List.ofFn k.seed)) (.inr v)) ∨
       (bytes = encode (.digest root.running g.running) ∧ (checkDigest bytes).run original = true)) := by
  obtain ⟨j,mem,x,cp,view,q,selected,located,found,hit⟩ := scan_return A h tries coins _ _ stages p bytes out
  have addr := CheckpointStatementVisit.returned _ x cp (tries j) (coins j cp view) q found
  obtain ⟨g,read,pass,site⟩ := same_key_return j k _ (fun _ => of_decide_eq_true) _ x q.val allowance total addr
  rw [reportFrom_read k root g _ read] at hit
  exact ⟨j,mem,x,cp,view,q,g,selected,located,found,read,pass,site,report_sound k root g original _ hit⟩

open AdaptiveFoldGame.Kind14History in
noncomputable def withFoldCheck (z : Seed) (A : Producer) (allowance : ℕ) : Producer :=
  A.bind fun raw => (fun _ => raw) <$> (CheckpointOriginalFoldTrace.inspect z raw allowance).mapQuery Sum.inl

open AdaptiveFoldGame.Kind14History in
theorem withFoldCheck_run (z : Seed) (A : Producer) (allowance : ℕ) (p : Equiv.Perm Block) :
    (withFoldCheck z A allowance).run (answer p) = A.run (answer p) := by
  simp only [withFoldCheck,RoK.OracleComp.run_bind,RoK.OracleComp.run_map]

open AdaptiveFoldGame.Kind14History in
theorem withFoldCheck_calls (z : Seed) (A : Producer) (queries allowance : ℕ) (bound : A.QueryBound queries) :
    (withFoldCheck z A allowance).QueryBound (queries+allowance) := by
  apply bound.bind (RoK.OracleComp.Ensures.of_forall (fun _ => trivial) _)
  intro raw _
  exact (show ((CheckpointOriginalFoldTrace.inspect z raw allowance).mapQuery (Sum.inl : Block → PermQuery Block)).QueryBound allowance by
    simpa only [program,RoK.OracleComp.bind,Nat.zero_add] using
      CheckpointOriginalFoldTrace.calls z (.pure raw) 0 allowance (.pure _ _)).map

noncomputable def originalReports (z : AdaptiveFoldGame.Kind14History.Seed) : Option (List UInt8) := do
  let ⟨k,f⟩ ← readFold z (A.run (answer original))
  scanReports k f original (withFoldCheck z A allowance) h allowance total tries coins (.initial :: CheckpointSelectionLaw.foldStages) original

open CheckpointPhysicalReport (encode checkBytes) in
theorem original_reports_deployed (z : AdaptiveFoldGame.Kind14History.Seed) (bytes : List UInt8)
    (out : originalReports CheckpointDeployedWorld.world A h allowance total tries coins z = some bytes) :
    ∃ k f, readFold z (A.run (answer CheckpointDeployedWorld.world)) = some ⟨k,f⟩ ∧
      k.seed = z ∧ checkBytes k.app (List.ofFn z) bytes = true ∧
      ((∃ v, bytes = encode (.msis v) ∧ f.Extracted (k.app.relation (List.ofFn z)) (.inr v)) ∨
        ∃ other, bytes = encode (.digest f.running other) ∧ (checkDigest bytes).run CheckpointDeployedWorld.world = true) := by
  obtain ⟨⟨key,f⟩,read,scan⟩ := Option.bind_eq_some_iff.mp out
  have seed := readFold_seed read
  subst z
  obtain ⟨j,_,x,cp,view,q,g,_,_,_,_,_,_,wire⟩ := scanReports_sound key f _ (withFoldCheck key.seed A allowance) h allowance total tries coins _ _ bytes scan
  refine ⟨key,f,read,rfl,?_⟩
  rcases wire with ⟨rfl,win⟩ | ⟨rfl,hit⟩
  · exact ⟨(CheckpointPhysicalReport.checkBytes_encode ..).trans ((CheckpointPhysicalReport.msis_iff ..).mpr win),
      .inl ⟨_,rfl,win⟩⟩
  · exact ⟨(deployed_pair key f.running g.running).symm.trans hit,.inr ⟨_,rfl,hit⟩⟩

end

private theorem terminal_miss (k : KeyInput) (f : FoldClaim k.lane.types) (x : Block)
    (cp : SelectedCheckpoint.Site Block (List Bool)) (allowance total trials : ℕ)
    (bits : Retry.Tape (Completion cp.before) trials) :
    (if (terminalOutput k f x cp allowance total trials bits).isNone then (1:ℝ) else 0) =
      Retry.miss (fun q => (outputAt k f x cp q).isNone) (Retry.search (acceptAt k x cp allowance total) trials bits).1 := by
  unfold terminalOutput
  cases (Retry.search _ trials bits).1 <;> rfl

noncomputable def located (k : KeyInput) (f : FoldClaim k.lane.types) (x : Block)
    (cp : SelectedCheckpoint.Site Block (List Bool)) (queries allowance total trials : ℕ) : ℝ × ℝ :=
  let accept := acceptAt k x cp allowance total
  let r := Retry.rejects accept
  let cap := (permEscapeSum (fun i => (2*i+1+1)*Params.v1Modulus^12) (Fintype.card Block)
    (dom cp.before).card (queries+allowance) : ℝ)
  (𝔼 bits, if (terminalOutput k f x cp allowance total trials bits).isNone then (1:ℝ) else 0,
    r^trials + (rootLoss cp.before.length + cap) * Retry.calls r trials)

set_option maxRecDepth 8192 in
theorem retry (k : KeyInput) (f : FoldClaim k.lane.types) (h : Hist Block) (A : Producer)
    (zero : f.fresh.1 = 0) (queries allowance total trials : ℕ) (budget : A.QueryBound queries) (p : Completion h)
    (read : readFold k.seed (A.run (answer p.val)) = some ⟨k,f⟩)
    (pass : (CheckpointOriginalVerifier.inspect k.seed (A.run (answer p.val)) allowance total).run p.val = true)
    (ordered : ¬ Unordered h k.seed A allowance p.val) (cp : SelectedCheckpoint.Site Block (List Bool))
    (found : (SelectedCheckpoint.inspect (site k f p.val) A h).run (answer p.val) = .found cp)
    (unique : ChainsUnique {Duplex.rootOf (tag k.app (List.ofFn k.seed))} cp.before)
    (room : cp.before.length < Params.v1Modulus^16) (live : (equation k f p.val).Nonzero) :
    let s := located k f (site k f p.val) cp queries allowance total trials
    s.1 - s.2 ≤ if CheckpointOriginalDigest.Changed .running h k.seed A allowance p.val then (1:ℝ) else 0 := by
  let x := site k f p.val
  let accept := acceptAt k x cp allowance total
  let bad := fun q => (outputAt k f x cp q).isNone
  let r := Retry.rejects accept
  let cap := (permEscapeSum (fun i => (2*i+1+1)*Params.v1Modulus^12) (Fintype.card Block)
    (dom cp.before).card (queries+allowance) : ℝ)
  obtain ⟨old,free,_⟩ := SelectedCheckpoint.inspected p.property found
  let _ : Nonempty (Completion cp.before) := ⟨⟨p.val,old⟩⟩
  let B := program k.seed A allowance
  let esc := PermEscapes (capEsc {Duplex.rootOf (tag k.app (List.ofFn k.seed))}) B cp.before
  let _ (v : Equiv.Perm Block) : Decidable (esc v) := Classical.propDecidable _
  have capMean := CheckpointSelectedSigma.capacity_mean k cp.before ⟨p.val,old⟩ B _ (CheckpointOriginalFoldTrace.calls k.seed A queries allowance budget)
  have roots := (equation k f p.val).fresh_root live cp.before x ⟨p.val,old⟩ free room
  have callsNN : 0 ≤ Retry.calls r trials := by rw [←Retry.cost accept]; exact expect_nonneg (fun _ _ => Nat.cast_nonneg _)
  dsimp only [located]
  simp_rw [terminal_miss]
  change (𝔼 bits, Retry.miss bad (Retry.search accept trials bits).1) - (r^trials + (rootLoss cp.before.length+cap)*Retry.calls r trials) ≤ _
  by_cases unstable : CheckpointOriginalDigest.Changed .running h k.seed A allowance p.val
  · rw [ite_eq_left unstable]
    have prob : (𝔼 bits, Retry.miss bad (Retry.search accept trials bits).1) ≤ 1 := by
      apply expect_le Finset.univ_nonempty
      intro bits _
      cases (Retry.search accept trials bits).1 <;> simp [Retry.miss]; split <;> norm_num
    have r0 : 0 ≤ r := expect_nonneg (fun _ _ => by split <;> norm_num)
    have c0 : 0 ≤ cap := (expect_nonneg (fun _ _ => by split <;> norm_num)).trans capMean
    have root0 : 0 ≤ rootLoss cp.before.length := (expect_nonneg (fun _ _ => by split <;> norm_num)).trans roots
    linarith [mul_nonneg (add_nonneg root0 c0) callsNN,pow_nonneg r0 trials]
  rw [ite_eq_right unstable,sub_nonpos,Retry.failure]
  apply add_le_add_right
  apply mul_le_mul_of_nonneg_right _ callsNN
  have orig := CheckpointSelectedSumcheck.checked_trace k f h A allowance total p.val ((beforeCalls k f p.val).trace p.val) x
    (by rw [(final_trace_parts k f p.val).1]) read pass
  apply le_trans _ (add_le_add roots capMean)
  rw [←expect_add_distrib]
  unfold Retry.badMass
  apply expect_le_expect
  intro q _
  split
  next hit =>
    obtain ⟨g,physical⟩ := (acceptAt_iff k x cp allowance total q).mp hit
    change (if bad q then (1:ℝ) else 0) ≤ _
    split
    next no =>
      by_cases escape : esc q.val
      · rw [ite_eq_left escape]; split <;> norm_num
      · rcases returned k f h A zero allowance total p read pass cp found (orig.2.2 ordered cp found) unique q g physical unstable escape with evidence | root
        · exact (output_of_evidence k f g x cp q physical.1 evidence no).elim
        · rw [ite_eq_left root,ite_eq_right escape]; norm_num
    next => split <;> split <;> norm_num
  next => split <;> split <;> norm_num

open AdaptiveFoldGame.Kind14History

noncomputable def original (h : Hist Block) (z : Seed) (A : Producer) (queries allowance total trials : ℕ)
    (p : Completion h) : ℝ × ℝ :=
  let bytes := A.run (answer p.val)
  match readFold z bytes with
  | none => (0,0)
  | some ⟨k,f⟩ =>
    if (CheckpointOriginalVerifier.inspect z bytes allowance total).run p.val = true ∧ f.fresh.1 = 0 ∧ (equation k f p.val).Nonzero then
      let x := site k f p.val
      match (SelectedCheckpoint.inspect x A h).run (answer p.val) with
      | .found cp =>
        if ¬ Unordered h z A allowance p.val ∧ ChainsUnique {Duplex.rootOf (tag k.app (List.ofFn z))} cp.before ∧
            cp.before.length < Params.v1Modulus^16 then located k f x cp queries allowance total trials
        else (1,1)
      | _ => (1,1)
    else (0,0)

private theorem pointwise (h : Hist Block) (z : Seed) (A : Producer) (queries allowance total trials : ℕ)
    (budget : A.QueryBound queries) (p : Completion h) :
    let s := original h z A queries allowance total trials p
    s.1 - s.2 ≤ if CheckpointOriginalDigest.Changed .running h z A allowance p.val then (1:ℝ) else 0 := by
  dsimp only [original]
  have nn : 0 ≤ (if CheckpointOriginalDigest.Changed .running h z A allowance p.val then (1:ℝ) else 0) := by split <;> norm_num
  split
  next => simpa only [sub_self] using nn
  next k f rd =>
    have seed := readFold_seed rd
    subst z
    split
    next good =>
      split
      next cp found =>
        split
        next ready =>
          exact retry k f h A good.2.1 queries allowance total trials budget p rd good.1 ready.1 cp found ready.2.1 ready.2.2 good.2.2
        next => simpa only [sub_self] using nn
      next => simpa only [sub_self] using nn
    next => simpa only [sub_self] using nn

theorem rate (h : Hist Block) (ref : Completion h) (z : Seed) (A : Producer) (queries allowance total trials : ℕ)
    (budget : A.QueryBound queries) :
    let s := original h z A queries allowance total trials
    let P := (dom h).card
    let M := Fintype.card Block
    let n := queries + allowance
    (𝔼 p, (s p).1) ≤ (𝔼 p, (s p).2) + ((permEscapeSum (fun i => (2*i+1+CheckpointOriginalDigest.roots.card)*Params.v1Modulus^12) M P n +
      permEscapeSum (fun i => (i+1)*Params.v1Modulus^12) M P n : ℚ) : ℝ) := by
  intro s P M n
  rw [add_comm,←sub_le_iff_le_add,←expect_sub_distrib]
  apply (expect_le_expect (fun p _ => pointwise h z A queries allowance total trials budget p)).trans
  rw [CheckpointPresetRetry.mass_indicator]
  have bound := CheckpointOriginalDigest.rate .running h ref.val ref.property z A queries allowance budget
  dsimp only at bound
  simpa only [Rat.cast_div,Rat.cast_natCast] using (Rat.cast_le (K := ℝ)).mpr bound

noncomputable def afterSigma (h : Hist Block) (z : Seed) (A : Producer) (queries allowance total trials : ℕ)
    (q : Equiv.Perm Block) : ℝ :=
  if ok : Agrees q h then (original h z A queries allowance total trials ⟨q,ok⟩).1 else 0

theorem nonnegative (h : Hist Block) (z : Seed) (A : Producer) (queries allowance total trials : ℕ)
    (q : Equiv.Perm Block) : 0 ≤ afterSigma h z A queries allowance total trials q := by
  unfold afterSigma
  split
  next ok =>
    dsimp only [original]
    split
    next => rfl
    next k f rd =>
      split
      next good =>
        split
        next cp found =>
          split
          next =>
            unfold located
            apply expect_nonneg
            intro bits _
            split <;> norm_num
          next => norm_num
        next => norm_num
      next => rfl
  next => rfl

theorem selected_rate (h : Hist Block) (ref : Completion h) (z : Seed) (A : Producer)
    (acceptsApp : AdaptiveFoldGame.Application → Bool) (queries allowance total sigmaTrials finalTrials : ℕ)
    (budget : A.QueryBound queries) (room : h.length+queries < Params.v1Modulus^5) :
    let sigma := CheckpointStatementVisit.address .sigma acceptsApp z allowance total
    let limit := original h z A queries allowance total finalTrials
    let P := (dom h).card
    let M := Fintype.card Block
    let n := queries + allowance
    (𝔼 p : Completion h, (CheckpointStatementVisit.selected sigma A h sigmaTrials false p +
      CheckpointSelectionLaw.successful sigma (afterSigma h z A queries allowance total finalTrials) A h sigmaTrials p)) ≤
      (𝔼 p, CheckpointStatementVisit.unavailable sigma A h p) + queries / ((sigmaTrials:ℝ)+1) +
      ((𝔼 p, (limit p).2) + ((permEscapeSum (fun i => (2*i+1+CheckpointOriginalDigest.roots.card)*Params.v1Modulus^12) M P n +
        permEscapeSum (fun i => (i+1)*Params.v1Modulus^12) M P n : ℚ) : ℝ)) := by
  intro sigma limit P M n
  rw [expect_add_distrib]
  apply add_le_add (CheckpointStatementVisit.physical .sigma acceptsApp z A h ref queries allowance total sigmaTrials budget room).1
  apply (CheckpointSelectionLaw.original_distribution sigma _ A h ref sigmaTrials queries budget room (nonnegative h z A queries allowance total finalTrials)).trans
  have same (p : Completion h) : afterSigma h z A queries allowance total finalTrials p.val = (limit p).1 := by
    simp only [afterSigma,dite_eq_left p.property,Subtype.coe_eta,limit]
  simp_rw [same]
  exact rate h ref z A queries allowance total finalTrials budget

open CheckpointRoundPrefixMatch CheckpointSetupProjection CheckpointPresetReturn in
private theorem initial_return (k : KeyInput) (f g : FoldClaim k.lane.types) (h : Hist Block) (A : Producer)
    (p : Completion h) (allowance total : ℕ)
    (read : readFold k.seed (A.run (answer p.val)) = some ⟨k,f⟩)
    (pass : (CheckpointOriginalVerifier.inspect k.seed (A.run (answer p.val)) allowance total).run p.val = true)
    (zero : f.fresh.1 = 0) (cp : SelectedCheckpoint.Site Block (List Bool))
    (found : (SelectedCheckpoint.inspect (initialState k f p.val).block A h).run (answer p.val) = .found cp)
    (ordered : ¬ Unordered h k.seed A allowance p.val)
    (unique : ChainsUnique {Duplex.rootOf (tag k.app (List.ofFn k.seed))} cp.before)
    (stable : ¬ CheckpointOriginalDigest.Changed .running h k.seed A allowance p.val)
    (q : Completion cp.before)
    (rd : readFold k.seed (A.run (answer q.val)) = some ⟨k,g⟩)
    (ok : (CheckpointOriginalVerifier.inspect k.seed (A.run (answer q.val)) allowance total).run q.val = true)
    (addr : (initialState k g q.val).block = (initialState k f p.val).block)
    (clean : ¬ PermEscapes (capEsc {Duplex.rootOf (tag k.app (List.ofFn k.seed))}) (program k.seed A allowance) cp.before q.val) :
    Evidence k f g q.val ∨ (Matches k f g (A.run (answer q.val)) allowance total (initialState k f p.val).block q.val ∧
      f.witness = g.witness) := by
  have orig := CheckpointSelectedSumcheck.checked_trace k f h A allowance total p.val _ _ (initial_prefix k f p.val).sublist read pass
  have alt := CheckpointSelectedSumcheck.checked_trace k g cp.before A allowance total q.val _ _ (initial_prefix k g q.val).sublist rd ok
  have joined := chainsUnique_known (σ := q.val)
    (fun _ he => OracleComp.eq_of_mem_trace (A := program k.seed A allowance) he) q.property unique
    (fun hit => clean ((permEscapes_iff_traceEscapes ..).mpr hit))
  have ops := aligned_at_address _ _ _ p.val q.val _ joined (statement_paired k f g p.val q.val orig.1 alt.1)
    (fun e he => mem_known.mpr (.inl (orig.2.2 ordered cp found e he))) alt.2.1 addr.symm
  obtain ⟨index,fresh,digests⟩ := statement_fields k f g p.val q.val orig.1 alt.1 ops
  by_cases running : f.running = g.running
  · have st : fileStatement k.app (List.ofFn k.seed) g = fileStatement k.app (List.ofFn k.seed) f := by
      simp only [fileStatement,index,fresh,running]
    rcases matching_witness k f g f.witness zero _ _ _ p.val (matching_return k f f _ allowance total p.val read pass rfl)
      _ allowance total q.val rd ok st with saved | report
    · exact .inr ⟨⟨rd,ok,st,addr⟩,saved⟩
    · exact .inl (.inl report)
  · have digest := stage_digest .initial k f h A allowance total p.val cp read pass found ordered stable q
    exact .inl (.inr ((checked_pair ..).mpr ⟨running,digest.trans digests⟩))

open CheckpointFirstSumcheck (Pending) in
noncomputable def initialBad (k : KeyInput) (f : FoldClaim k.lane.types) (A : Producer) (p : Equiv.Perm Block)
    (cp : SelectedCheckpoint.Site Block (List Bool)) (q : Completion cp.before) : Bool :=
  (outputAt k f (initialState k f p).block cp q).isNone && decide (¬ ∃ g,
    readFold k.seed (A.run (answer q.val)) = some ⟨k,g⟩ ∧ g.running = f.running ∧
    g.witness = f.witness ∧ g.fresh.1 = 0 ∧ Pending k g q.val 0)

open AdaptiveFoldGame.HistoryAdaptiveFork.ChosenFile CheckpointStatementVisit Finset in
theorem initial_retry (k : KeyInput) (f : FoldClaim k.lane.types) (h : Hist Block) (A : Producer) (p : Completion h)
    (queries allowance total trials : ℕ) (budget : A.QueryBound queries)
    (read : readFold k.seed (A.run (answer p.val)) = some ⟨k,f⟩)
    (pass : (CheckpointOriginalVerifier.inspect k.seed (A.run (answer p.val)) allowance total).run p.val = true)
    (zero : f.fresh.1 = 0) (cp : SelectedCheckpoint.Site Block (List Bool))
    (found : (SelectedCheckpoint.inspect (initialState k f p.val).block A h).run (answer p.val) = .found cp)
    (ordered : ¬ Unordered h k.seed A allowance p.val)
    (unique : ChainsUnique {Duplex.rootOf (tag k.app (List.ofFn k.seed))} cp.before)
    (stable : ¬ CheckpointOriginalDigest.Changed .running h k.seed A allowance p.val)
    (room : cp.before.length + 6 ≤ Params.v1Modulus^12) :
    let x := (initialState k f p.val).block
    let choose := CheckpointStatementVisit.address .initial (fun a => decide (a = k.app)) k.seed allowance total
    let accept := fun q : Completion cp.before => accepts choose x cp.next cp.before q.val
    let cap := (permEscapeSum (fun i => (2*i+1+1)*Params.v1Modulus^12) (Fintype.card Block)
      (dom cp.before).card (queries+allowance) : ℝ)
    (𝔼 bits, Retry.miss (initialBad k f A p.val cp) (sample choose x cp trials bits).1) ≤
      (Retry.rejects accept)^trials +
        (27/(Params.v1Modulus:ℝ)^2 + CheckpointInitialAverage.capLoss cp.before.length + cap)*Retry.calls (Retry.rejects accept) trials := by
  intro x choose accept cap
  obtain ⟨raw,hidden⟩ := CheckpointOriginalInitial.original_retry k f zero A h p allowance total read pass cp found room
  have loc := SelectedCheckpoint.inspected p.property found
  let _ : Nonempty (Completion cp.before) := ⟨⟨p.val,loc.1⟩⟩
  let B := program k.seed A allowance
  let escape := PermEscapes (capEsc {Duplex.rootOf (tag k.app (List.ofFn k.seed))}) B cp.before
  have caps := CheckpointSelectedSigma.capacity_mean k cp.before ⟨p.val,loc.1⟩ B _ (CheckpointOriginalFoldTrace.calls k.seed A queries allowance budget)
  change (𝔼 bits, Retry.miss _ (Retry.search accept trials bits).1) ≤ _
  rw [Retry.failure]
  apply add_le_add_right
  apply mul_le_mul_of_nonneg_right _ (by rw [←Retry.cost accept]; exact expect_nonneg (fun _ _ => Nat.cast_nonneg _))
  apply le_trans _ (add_le_add hidden caps)
  rw [←expect_add_distrib]
  unfold Retry.badMass
  apply expect_le_expect
  intro q _
  split
  next hit =>
    have chosen := of_decide_eq_true (show accepts choose x cp.next cp.before q.val = true from hit)
    rw [←raw q] at chosen
    obtain ⟨g,rd,ok,addr⟩ := same_key_return .initial k _ (fun _ => of_decide_eq_true) _ x q.val allowance total chosen
    change (if initialBad k f A p.val cp q then (1:ℝ) else 0) ≤ _
    split
    next bad =>
      have ⟨missing,other⟩ := Bool.and_eq_true_iff.mp (show initialBad k f A p.val cp q = true from bad)
      by_cases esc : escape q.val
      · rw [ite_eq_left esc]; split <;> norm_num
      · rcases initial_return k f g h A p allowance total read pass zero cp found ordered unique stable q rd ok addr esc with ev | ⟨matched,saved⟩
        · exact (output_of_evidence k f g x cp q ((raw q) ▸ rd) ev missing).elim
        · have clean := fun report => output_of_evidence k f g x cp q ((raw q) ▸ rd) (.inl report) missing
          have start : CorrectStart k g q.val := by
            by_contra no
            exact of_decide_eq_true other ⟨g,rd,congrArg (fun s => s.acc) matched.2.2.1,saved.symm,
              (congrArg (fun s => s.fresh) matched.2.2.1).trans zero,no,by intro i hi; omega⟩
          have hide : Hidden k f f.witness ((cp.next (q.val x)).run (answer q.val)) allowance total x q.val :=
            ⟨g,(raw q) ▸ matched,start,clean⟩
          rw [ite_eq_left hide,ite_eq_right esc]; norm_num
    next => split <;> split <;> norm_num
  next => split <;> split <;> norm_num

open CheckpointRoundPrefixMatch CheckpointFirstSumcheck

open CheckpointPresetReturn in
theorem round_return (k : KeyInput) (f g : FoldClaim k.lane.types) (h : Hist Block) (A : Producer) (p : Completion h)
    (allowance total : ℕ) (j : Fin 25) (pending : Pending k f p.val j.val)
    (zero : f.fresh.1 = 0)
    (read : readFold k.seed (A.run (answer p.val)) = some ⟨k,f⟩)
    (pass : (CheckpointOriginalVerifier.inspect k.seed (A.run (answer p.val)) allowance total).run p.val = true)
    (cp : SelectedCheckpoint.Site Block (List Bool))
    (found : (SelectedCheckpoint.inspect (address k f p.val j) A h).run (answer p.val) = .found cp)
    (ordered : ¬ Unordered h k.seed A allowance p.val)
    (unique : ChainsUnique {Duplex.rootOf (tag k.app (List.ofFn k.seed))} cp.before)
    (stable : ¬ CheckpointOriginalDigest.Changed .running h k.seed A allowance p.val)
    (q : Completion cp.before) (rd : readFold k.seed (A.run (answer q.val)) = some ⟨k,g⟩)
    (ok : (CheckpointOriginalVerifier.inspect k.seed (A.run (answer q.val)) allowance total).run q.val = true)
    (addr : address k g q.val j = address k f p.val j)
    (clean : ¬ PermEscapes (capEsc {Duplex.rootOf (tag k.app (List.ofFn k.seed))}) (program k.seed A allowance) cp.before q.val) :
    Evidence k f g q.val ∨
      (RoundPrefix k f g p.val q.val j ∧
        (Pending k g q.val (j.val+1) ∨ (difference k f p.val j ≠ 0 ∧
          (difference k f p.val j).eval (CheckpointRoundUniform.scalar (q.val (address k f p.val j))) = 0))) := by
  have orig := CheckpointSelectedSumcheck.checked_records k f h A allowance total p.val j read pass
  have left := orig.2.2 ordered cp found
  have alt := CheckpointSelectedSumcheck.checked_records k g cp.before A allowance total q.val j rd ok
  have joined := chainsUnique_known (σ := q.val)
    (fun _ he => OracleComp.eq_of_mem_trace (A := program k.seed A allowance) he) q.property unique
    (fun hit => clean ((permEscapes_iff_traceEscapes ..).mpr hit))
  have old : ∀ e ∈ (CheckpointRoundPrefixMatch.calls k f p.val j).trace p.val, e ∈ known cp.before ((program k.seed A allowance).trace (answer q.val)) := fun e he => mem_known.mpr (Or.inl (left e he))
  obtain ⟨a,head,seen⟩ := round_first k f p.val j
  have digest := original_digest k f h A allowance total p.val _ cp read pass found ⟨a,head,left _ seen⟩ stable q
  obtain ⟨base,ops⟩ := same_ops k f g p.val q.val j orig.1 alt.1 _ joined old alt.2.1 addr.symm
  obtain ⟨index,fresh,digests⟩ := statement_fields k f g p.val q.val orig.1 alt.1 base
  by_cases running : f.running = g.running
  · have st : fileStatement k.app (List.ofFn k.seed) f = fileStatement k.app (List.ofFn k.seed) g := by
      simp only [fileStatement,index,fresh,running]
    have anchor := matching_return k f f _ allowance total p.val read pass rfl
    rcases matching_witness k f g f.witness zero _ _ _ p.val anchor _ allowance total q.val rd ok st.symm with saved | report
    · have pre := inputs k f g p.val q.val j st saved base ops (fun e he => q.property e (left e he))
      refine .inr ⟨pre,?_⟩
      by_cases landed : (difference k f p.val j).eval (CheckpointRoundUniform.scalar (q.val (address k f p.val j))) = 0
      · exact .inr ⟨pending_polynomial k f p.val j (checked_fold k f _ p.val allowance total read pass) pending,landed⟩
      · exact .inl (advance k f g p.val q.val j pre pending addr landed)
    · exact .inl (.inl report)
  · exact .inl (.inr ((checked_pair ..).mpr ⟨running,digest.trans digests⟩))

open AdaptiveFoldGame.HistoryAdaptiveFork.ChosenFile CheckpointStatementVisit Finset in
noncomputable def roundBad (k : KeyInput) (f : FoldClaim k.lane.types) (A : Producer) (p : Equiv.Perm Block) (j : Fin 25)
    (cp : SelectedCheckpoint.Site Block (List Bool)) (q : Completion cp.before) : Bool :=
  let x := CheckpointFirstSumcheck.address k f p j
  (outputAt k f x cp q).isNone && decide (¬ ∃ g,
    readFold k.seed (A.run (answer q.val)) = some ⟨k,g⟩ ∧ RoundPrefix k f g p q.val j ∧ Pending k g q.val (j.val+1))

open AdaptiveFoldGame.HistoryAdaptiveFork.ChosenFile CheckpointStatementVisit Finset in
noncomputable def roundAt (k : KeyInput) (f : FoldClaim k.lane.types) (A : Producer) (p : Equiv.Perm Block) (j : Fin 25)
    (cp : SelectedCheckpoint.Site Block (List Bool)) (queries allowance total trials : ℕ) : ℝ × ℝ :=
  let x := CheckpointFirstSumcheck.address k f p j
  let choose := CheckpointStatementVisit.address (.round j) (fun a => decide (a = k.app)) k.seed allowance total
  let accept := fun q : Completion cp.before => accepts choose x cp.next cp.before q.val
  let bad := roundBad k f A p j cp
  let r := Retry.rejects accept
  let cap := (permEscapeSum (fun i => (2*i+1+1)*Params.v1Modulus^12) (Fintype.card Block)
    (dom cp.before).card (queries+allowance) : ℝ)
  (𝔼 bits, Retry.miss bad (sample choose x cp trials bits).1,
    r^trials + (CheckpointRoundUniform.rootLoss cp.before.length + cap)*Retry.calls r trials)

open AdaptiveFoldGame.HistoryAdaptiveFork.ChosenFile CheckpointStatementVisit Finset in
set_option maxRecDepth 8192 in
theorem round_retry (k : KeyInput) (f : FoldClaim k.lane.types) (h : Hist Block) (A : Producer) (p : Completion h)
    (queries allowance total trials : ℕ) (budget : A.QueryBound queries) (j : Fin 25)
    (pending : Pending k f p.val j.val) (zero : f.fresh.1 = 0)
    (read : readFold k.seed (A.run (answer p.val)) = some ⟨k,f⟩)
    (pass : (CheckpointOriginalVerifier.inspect k.seed (A.run (answer p.val)) allowance total).run p.val = true)
    (cp : SelectedCheckpoint.Site Block (List Bool))
    (found : (SelectedCheckpoint.inspect (CheckpointFirstSumcheck.address k f p.val j) A h).run (answer p.val) = .found cp)
    (ordered : ¬ Unordered h k.seed A allowance p.val)
    (unique : ChainsUnique {Duplex.rootOf (tag k.app (List.ofFn k.seed))} cp.before)
    (stable : ¬ CheckpointOriginalDigest.Changed .running h k.seed A allowance p.val)
    (room : cp.before.length < Params.v1Modulus^16) :
    let scores := roundAt k f A p.val j cp queries allowance total trials
    0 ≤ scores.1 ∧ scores.1 ≤ scores.2 := by
  dsimp only [roundAt]
  constructor
  · apply expect_nonneg
    intro bits _
    cases (sample _ _ cp trials bits).1 <;> simp [Retry.miss]; split <;> norm_num
  let x := CheckpointFirstSumcheck.address k f p.val j
  let choose := CheckpointStatementVisit.address (.round j) (fun a => decide (a = k.app)) k.seed allowance total
  let accept := fun q : Completion cp.before => accepts choose x cp.next cp.before q.val
  let bad := roundBad k f A p.val j cp
  obtain ⟨old,free,loc⟩ := SelectedCheckpoint.inspected p.property found
  let _ : Nonempty (Completion cp.before) := ⟨⟨p.val,old⟩⟩
  let B := program k.seed A allowance
  let esc := PermEscapes (capEsc {Duplex.rootOf (tag k.app (List.ofFn k.seed))}) B cp.before
  have caps := CheckpointSelectedSigma.capacity_mean k cp.before ⟨p.val,old⟩ B _ (CheckpointOriginalFoldTrace.calls k.seed A queries allowance budget)
  have roots := CheckpointSelectedSumcheck.fixed_root k f p.val j cp.before ⟨p.val,old⟩ x free room
  change (𝔼 bits, Retry.miss bad (Retry.search accept trials bits).1) ≤ _
  rw [Retry.failure]
  apply add_le_add_right
  apply mul_le_mul_of_nonneg_right _ (by rw [←Retry.cost accept]; exact expect_nonneg (fun _ _ => Nat.cast_nonneg _))
  apply le_trans _ (add_le_add roots caps)
  rw [←expect_add_distrib]
  unfold Retry.badMass
  apply expect_le_expect
  intro q _
  split
  next hit =>
    have chosen := of_decide_eq_true (show accepts choose x cp.next cp.before q.val = true from hit)
    rw [←(loc q.val q.property).1] at chosen
    obtain ⟨g,rd,ok,addr⟩ := same_key_return (.round j) k _ (fun _ => of_decide_eq_true) _ x q.val allowance total chosen
    change (if bad q then (1:ℝ) else 0) ≤ _
    split
    next no =>
      have ⟨missing,pendingMiss⟩ := Bool.and_eq_true_iff.mp (show bad q = true from no)
      have stalled := of_decide_eq_true pendingMiss
      by_cases escape : esc q.val
      · rw [ite_eq_left escape]; split <;> norm_num
      · rcases round_return k f g h A p allowance total j pending zero read pass cp found ordered unique stable q rd ok addr escape with win | ⟨pre,next | root⟩
        · exact (output_of_evidence k f g x cp q ((loc q.val q.property).1 ▸ rd) win missing).elim
        · exact (stalled ⟨g,rd,pre,next⟩).elim
        · rw [ite_eq_left root,ite_eq_right escape]; norm_num
    next => split <;> split <;> norm_num
  next => split <;> split <;> norm_num

end ProtogaLattice.Exec.IVC.CheckpointFinalEvidence
