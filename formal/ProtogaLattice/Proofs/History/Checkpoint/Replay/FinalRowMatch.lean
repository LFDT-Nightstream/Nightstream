import ProtogaLattice.Proofs.History.Checkpoint.Replay.Selected.Sigma

/-! # Matching reports at the selected final row -/

namespace ProtogaLattice.Exec.IVC.CheckpointFinalRowMatch
open LaneCost Protocols.IVC CheckpointDeciderLine CheckpointOriginalInitial HistoryAddressPrefixes CheckpointOriginalStack
  CheckpointPermutation CheckpointRoundOrder CheckpointInitialBlock AdaptiveFoldGame.HistoryFoldCollision
open scoped Classical BigOperators
attribute [local instance] Circuit.fact_nonSquare_v1
attribute [local irreducible] Params.v1Modulus Kind14RetryProgram.keyWords CheckpointTargetCheck.digest

theorem pre (k : KeyInput) (f : FoldClaim k.lane.types) (p : Equiv.Perm Block) :
    CheckpointOriginalChallenge.pre k f p = CheckpointTerminalSigma.ops k f p ++
      [squeeze "fold/sigma" kindC 1,squeeze "fold/delta" kindC 1] := by
  simp only [CheckpointOriginalChallenge.pre,CheckpointOriginalChallenge.foldPrefix,LaneFinalFork.before,
    laneRoundsT,CheckpointTerminalSigma.ops,beforeClaims,stackingPrefix,statementOps,statement,roundSuffix,
    reqα,reqβ,reqγ,rounds_end,Transcript.absorb,Transcript.squeeze,squeeze,absorb,List.flatMap_def,
    List.append_assoc]
  rfl

theorem sigma_before_final (k : KeyInput) (f : FoldClaim k.lane.types) (p : Equiv.Perm Block) :
    (sigmaSite k f p,p (sigmaSite k f p)) ∈ (CheckpointOriginalOwner.beforeCalls k f p).trace p := by
  let t := tag k.app (List.ofFn k.seed)
  let ops := CheckpointTerminalSigma.ops k f p
  let squeezes := [squeeze "fold/sigma" kindC 1,squeeze "fold/delta" kindC 1]
  let run := fun tr : Transcript => RoK.Duplex.run (r := Duplex.rate) (Duplex.rootOf t) (tr.map Duplex.opOf)
  have saved : run ops = CheckpointFinalBlock.absorbProgram t (beforeClaims k f p) f.proof.claimBytes := by
    simp only [run,ops,CheckpointTerminalSigma.ops,CheckpointFinalBlock.absorbProgram,List.map_append]; rfl
  unfold CheckpointOriginalOwner.beforeCalls CheckpointFinalBlock.absorbProgram
  rw [List.map_append,RoK.Duplex.run,CheckpointBlockCoverage.fold_trace]
  apply List.mem_append_left
  rw [pre,List.map_append,CheckpointBlockCoverage.fold_trace]
  apply List.mem_append_right
  change _ ∈ ((squeezes.map Duplex.opOf).foldlM RoK.Duplex.step ((run ops).run p)).trace p
  have trace : ((squeezes.map Duplex.opOf).foldlM RoK.Duplex.step ((run ops).run p)).trace p =
      [(sigmaSite k f p,p (sigmaSite k f p))] := by
    rw [saved]
    exact CheckpointOriginalOwner.tail_trace p t (beforeClaims k f p) f.proof.claimBytes
  rw [trace]
  exact List.mem_singleton_self _

noncomputable def ops (k : KeyInput) (f : FoldClaim k.lane.types) (p : Equiv.Perm Block) :=
  CheckpointOriginalChallenge.pre k f p ++ [absorb "fold/F" (RqC.encodeVec f.proof.F)]

theorem fixed_equation (k : KeyInput) (f g : FoldClaim k.lane.types) (p q : Equiv.Perm Block)
    (st : fileStatement k.app (List.ofFn k.seed) f = fileStatement k.app (List.ofFn k.seed) g)
    (saved : f.witness = g.witness) (same : ops k f p = ops k g q)
    (kept : ∀ e ∈ (CheckpointOriginalOwner.beforeCalls k f p).trace p, q e.1 = e.2) :
    equation k f p = equation k g q := by
  let t := tag k.app (List.ofFn k.seed)
  have earlier : CheckpointOriginalChallenge.pre k f p = CheckpointOriginalChallenge.pre k g q := by
    simpa [ops] using congrArg List.dropLast same
  have F : f.proof.F = g.proof.F := by
    apply CheckpointRingCausal.vec_inj
    simpa only [ops,earlier,List.append_right_inj,List.cons.injEq,and_true,absorb,Op.mk.injEq,true_and] using same
  have sop : CheckpointTerminalSigma.ops k f p = CheckpointTerminalSigma.ops k g q := by
    simpa only [pre,List.append_left_inj] using earlier
  have before (tr : Transcript) (inc : tr <+: ops k f p) (n : ℕ) :
      Duplex.oracle ⟨p⟩ t tr n = Duplex.oracle ⟨q⟩ t tr n :=
    (CheckpointBlockPrior.earlier_reply t tr _ inc p q kept n).symm
  have incl : CheckpointTerminalSigma.ops k f p <+: ops k f p := by
    rw [ops,pre,List.append_assoc]
    exact List.prefix_append ..
  obtain ⟨suffix,eq⟩ := incl
  have sub : (CheckpointTerminalSigma.calls k f p).trace p <+: (CheckpointOriginalOwner.beforeCalls k f p).trace p := by
    change _ <+: (RoK.Duplex.run (r := Duplex.rate) (Duplex.rootOf t) ((ops k f p).map Duplex.opOf)).trace p
    rw [←eq,List.map_append,RoK.Duplex.run,CheckpointBlockCoverage.fold_trace]
    exact List.prefix_append ..
  have rows := CheckpointTerminalSigma.rows k f g p q st saved sop (fun e he => kept e (sub.subset he))
  let sigma := squeeze "fold/sigma" kindC 1
  let delta := squeeze "fold/delta" kindC 1
  have ch (u : FoldClaim k.lane.types) (v : Equiv.Perm Block) :
      (verifierChallenges k u v).σ = sampleChallenge Params.v1Modulus 64
        (Duplex.oracle ⟨v⟩ t (CheckpointTerminalSigma.ops k u v ++ [sigma]) 40) ∧
      (verifierChallenges k u v).δ = sampleChallenge Params.v1Modulus 64
        (Duplex.oracle ⟨v⟩ t (CheckpointTerminalSigma.ops k u v ++ [sigma,delta]) 40) := by
    simp only [verifierChallenges,laneChallenges,LaneReplyFork.withOracle_reads,Transcript.squeeze,rounds_end,
      CheckpointTerminalSigma.ops,beforeClaims,stackingPrefix,statementOps,statement,roundSuffix,reqα,reqβ,reqγ,
      Transcript.absorb,squeeze,absorb,sigma,delta,List.flatMap_def,List.append_assoc]
    exact ⟨rfl,rfl⟩
  have sig := before (CheckpointTerminalSigma.ops k f p ++ [sigma]) (by
    refine ⟨[delta,absorb "fold/F" (RqC.encodeVec f.proof.F)],?_⟩
    simp [ops,pre,sigma,delta,List.append_assoc]) 40
  have del := before (CheckpointTerminalSigma.ops k f p ++ [sigma,delta]) (by
    rw [ops,pre]; exact List.prefix_append ..) 40
  simp only [equation,rows,F,(ch f p).1,(ch g q).1,(ch f p).2,(ch g q).2,←sop,sig,del]

open CheckpointFileSchedule CheckpointOriginalOwner CheckpointOriginalChallenge in
attribute [local irreducible] Duplex.run RoK.Duplex.run CheckpointOriginalChallenge.pre in
theorem physical_ops (k : KeyInput) (f g : FoldClaim k.lane.types) (p q : Equiv.Perm Block)
    (hf : f.folds < 64) (hg : g.folds < 64)
    (h : List (Block × Block))
    (unique : RoK.ChainsUnique {Duplex.rootOf (tag k.app (List.ofFn k.seed))} h)
    (left : ∀ e ∈ (beforeCalls k f p).trace p, e ∈ h) (right : ∀ e ∈ (beforeCalls k g q).trace q, e ∈ h)
    (addr : site k f p = site k g q) : ops k f p = ops k g q := by
  have aligned : List.Forall₂ Aligned (ops k f p) (ops k g q) := by
    simp only [ops,CheckpointFinalRowMatch.pre]
    apply List.rel_append
    · exact List.rel_append (CheckpointTerminalSigma.aligned_ops k f g p q hf hg)
        (.cons (squeeze_aligned ..) (.cons (squeeze_aligned ..) .nil))
    · exact .cons (absorb_aligned _ (vec_encoded _ _)) .nil
  unfold beforeCalls CheckpointFinalBlock.absorbProgram at left right
  unfold site CheckpointFinalBlock.input CheckpointFinalBlock.absorbed at addr
  exact CheckpointRoundPrefixMatch.aligned_at_address (tag k.app (List.ofFn k.seed)) (ops k f p) (ops k g q) p q h unique aligned left right addr

open CheckpointFileSchedule CheckpointOriginalOwner CheckpointOriginalChallenge in
attribute [local irreducible] Duplex.run RoK.Duplex.run CheckpointOriginalChallenge.pre in

theorem physical_equation (k : KeyInput) (f g : FoldClaim k.lane.types) (p q : Equiv.Perm Block)
    (hf : f.folds < 64) (hg : g.folds < 64)
    (st : fileStatement k.app (List.ofFn k.seed) f = fileStatement k.app (List.ofFn k.seed) g)
    (saved : f.witness = g.witness) (h : List (Block × Block))
    (unique : RoK.ChainsUnique {Duplex.rootOf (tag k.app (List.ofFn k.seed))} h)
    (left : ∀ e ∈ (beforeCalls k f p).trace p, e ∈ h) (right : ∀ e ∈ (beforeCalls k g q).trace q, e ∈ h)
    (addr : site k f p = site k g q)
    (agree : ∀ e ∈ (beforeCalls k f p).trace p, q e.1 = e.2) : equation k f p = equation k g q := by
  exact fixed_equation k f g p q st saved (physical_ops k f g p q hf hg h unique left right addr) agree

section
open CheckpointOriginalSite CheckpointOriginalOwner CheckpointOriginalChallenge CheckpointFullOutput Finset
  CheckpointFinalEntry CheckpointFinalBlock
attribute [local irreducible] equation site rootLoss

def UnreportedFinal (k : KeyInput) (f : FoldClaim k.lane.types) (p : Equiv.Perm Block) (h : Hist Block)
    (q : Completion h) : Prop :=
  ∃ (g : FoldClaim k.lane.types) (u : k.lane.types.Running) (log : Hist Block),
      evalWithAnswerFn (answers q.val) (CheckpointSetupFold.compute k g) = some u ∧
      (k.app.relation (List.ofFn k.seed)).running (g.folds+1) u g.witness ∧
      fileStatement k.app (List.ofFn k.seed) g = fileStatement k.app (List.ofFn k.seed) f ∧ site k g q.val = site k f p ∧
      RoK.ChainsUnique {Duplex.rootOf (tag k.app (List.ofFn k.seed))} log ∧
      (∀ e ∈ h, e ∈ log) ∧ (∀ e ∈ (beforeCalls k g q.val).trace q.val, e ∈ log) ∧ ¬ Report k f.witness g.witness

set_option maxRecDepth 8192 in
private theorem unreported_root (k : KeyInput) (f : FoldClaim k.lane.types)
    (p : Equiv.Perm Block) {out} (computed : evalWithAnswerFn (answers p) (CheckpointSetupFold.compute k f) = some out)
    (opened : (k.app.relation (List.ofFn k.seed)).running (f.folds+1) out f.witness) (zero : f.fresh.1 = 0)
    (depth : f.folds < 64) (h : Hist Block) (logged : ∀ e ∈ (beforeCalls k f p).trace p, e ∈ h)
    (q : Completion h) (hit : UnreportedFinal k f p h q) :
    (equation k f p).eval (decode (alphaWords (q.val (site k f p)))).toRq
      (decode (finalWords (q.val (site k f p)))).toRq = 0 := by
  have anchor := inner_bounded k f f p computed opened rfl
  obtain ⟨g,u,log,computed,opened,st,address,unique,sub,right,quiet⟩ := hit
  have bounded := inner_bounded k f g q.val computed opened st
  have same := (zero_fresh_bounded k f _ _ _ _ zero anchor bounded).resolve_right quiet
  have chk : laneDecide _ _ _ _ _ _ u g.witness = true := opened
  rw [computed_output k g q.val u computed] at chk
  have root := checked_equation k g q.val chk
  dsimp only at root
  have idx : g.folds = f.folds := congrArg (fun s => s.index) st
  have eq := physical_equation k f g p q.val depth (idx ▸ depth) st.symm same log unique
    (fun e he => sub e (logged e he)) right address.symm (fun e he => q.property e (logged e he))
  simpa only [address,←eq] using root

theorem inner_final_rate (k : KeyInput) (f : FoldClaim k.lane.types)
    (p : Equiv.Perm Block) {out} (computed : evalWithAnswerFn (answers p) (CheckpointSetupFold.compute k f) = some out)
    (opened : (k.app.relation (List.ofFn k.seed)).running (f.folds+1) out f.witness) (zero : f.fresh.1 = 0)
    (depth : f.folds < 64) (nz : (equation k f p).Nonzero) (h : Hist Block) (ref : Completion h)
    (free : site k f p ∉ h.map Prod.fst) (room : h.length < Params.v1Modulus^16)
    (logged : ∀ e ∈ (beforeCalls k f p).trace p, e ∈ h) :
    (𝔼 q : Completion h, if UnreportedFinal k f p h q then (1:ℝ) else 0) ≤ rootLoss h.length := by
  apply le_trans _ ((equation k f p).fresh_root nz h _ ref free room)
  apply expect_le_expect
  intro q _
  by_cases hit : UnreportedFinal k f p h q
  · simp only [hit,unreported_root k f p computed opened zero depth h logged q hit,ite_true,le_refl]
  · rw [ite_eq_right hit]; split <;> norm_num

theorem finite_final_rate (k : KeyInput) (f : FoldClaim k.lane.types)
    (p : Equiv.Perm Block) {out} (computed : evalWithAnswerFn (answers p) (CheckpointSetupFold.compute k f) = some out)
    (opened : (k.app.relation (List.ofFn k.seed)).running (f.folds+1) out f.witness) (zero : f.fresh.1 = 0)
    (depth : f.folds < 64) (nz : (equation k f p).Nonzero) (h : Hist Block) (ref : Completion h)
    (free : site k f p ∉ h.map Prod.fst) (room : h.length < Params.v1Modulus^16)
    (slack : ℕ) (logged : ∀ e ∈ (beforeCalls k f p).trace p, e ∈ h) :
    let available : Nonempty (Unused h) := ⟨⟨ref.val (site k f p),current_unused free ref⟩⟩
    (𝔼 bits, let q := proposal blockCodec h free available ref (draw blockCodec h available slack bits)
             if UnreportedFinal k f p h q then (1:ℝ) else 0) ≤ rootLoss h.length + 1/2^slack := by
  intro available
  apply le_trans _ ((equation k f p).finite_root nz h _ ref free room slack)
  apply expect_le_expect
  intro bits _
  dsimp only
  split
  next hit => rw [ite_eq_left (unreported_root k f p computed opened zero depth h logged _ hit)]
  next => split <;> norm_num

end

open CheckpointFullOutput CheckpointOriginalOwner CheckpointOriginalChallenge CheckpointOriginalFoldTrace RoK.PermQuery Finset in
attribute [local irreducible] CheckpointOriginalOwner.beforeCalls CheckpointOriginalChallenge.site equation in
theorem recorded_final_hit (k : KeyInput) (f : FoldClaim k.lane.types) (h : Hist Block) (A : Producer)
    (queries allowance total : ℕ) (budget : A.QueryBound queries) (p : Completion h)
    (read : readFold k.seed (A.run (answer p.val)) = some ⟨k,f⟩)
    (pass : (CheckpointOriginalVerifier.inspect k.seed (A.run (answer p.val)) allowance total).run p.val = true)
    (cp : RoK.SelectedCheckpoint.Site Block (List Bool))
    (found : (RoK.SelectedCheckpoint.inspect (site k f p.val) A h).run (answer p.val) = .found cp)
    (left : ∀ e ∈ (CheckpointOriginalOwner.beforeCalls k f p.val).trace p.val, e ∈ cp.before)
    (unique : RoK.ChainsUnique {Duplex.rootOf (tag k.app (List.ofFn k.seed))} cp.before)
    (room : cp.before.length < Params.v1Modulus^16) (nonzero : (equation k f p.val).Nonzero) :
    let x := site k f p.val
    (𝔼 q : Completion cp.before, if ∃ g,
      let bytes := (cp.next (q.val x)).run (answer q.val)
      readFold k.seed bytes = some ⟨k,g⟩ ∧ (CheckpointOriginalVerifier.inspect k.seed bytes allowance total).run q.val = true ∧
      site k g q.val = x ∧ fileStatement k.app (List.ofFn k.seed) f = fileStatement k.app (List.ofFn k.seed) g ∧
      f.witness = g.witness then (1:ℝ) else 0) ≤
      CheckpointDeciderLine.rootLoss cp.before.length +
      (RoK.permEscapeSum (fun i => (2*i+1+1)*Params.v1Modulus^12) (Fintype.card Block)
        (RoK.dom cp.before).card (queries+allowance) : ℚ) := by
  intro x
  let history := cp.before
  let roots : Finset (Fin Duplex.capacity → Fin Params.v1Modulus) := {Duplex.rootOf (tag k.app (List.ofFn k.seed))}
  let B := CheckpointOriginalFoldTrace.program k.seed A allowance
  let esc := RoK.PermEscapes (RoK.capEsc roots) B history
  let _ (v : Equiv.Perm Block) : Decidable (esc v) := Classical.propDecidable _

  have orig := CheckpointSelectedSumcheck.checked_trace k f h A allowance total p.val ((beforeCalls k f p.val).trace p.val) x
    (by rw [(final_trace_parts k f p.val).1]) read pass
  unfold RoK.SelectedCheckpoint.inspect at found
  split at found
  · contradiction
  next fresh =>
    have site := RoK.SelectedCheckpoint.located x A h p.val p.property fresh cp found
    have affine := (equation k f p.val).fresh_root nonzero history x ⟨p.val,site.1⟩ site.2.1 room
    have cap := CheckpointSelectedSigma.capacity_mean k history ⟨p.val,site.1⟩ B _ (CheckpointOriginalFoldTrace.calls k.seed A queries allowance budget)
    apply le_trans _ (add_le_add affine cap)
    rw [←Finset.expect_add_distrib]
    apply Finset.expect_le_expect
    intro q _
    split
    next hit =>
      obtain ⟨g,rd,ok,addr,st,saved⟩ := hit
      rw [←(site.2.2 q.val q.property).1] at rd ok
      by_cases bad : esc q.val
      · rw [ite_eq_left bad]
        split <;> norm_num
      · rw [ite_eq_right bad,add_zero]
        have alt := CheckpointSelectedSumcheck.checked_trace k g history A allowance total q.val ((beforeCalls k g q.val).trace q.val) (CheckpointOriginalChallenge.site k g q.val)
          (by rw [(final_trace_parts k g q.val).1]) rd ok
        have clean := fun hit => bad ((RoK.permEscapes_iff_traceEscapes _ _ _ _).mpr hit)
        have joined := RoK.chainsUnique_known (σ := q.val) (fun _ he => RoK.OracleComp.eq_of_mem_trace (A := B) he)
          q.property unique clean
        have same := physical_equation k f g p.val q.val orig.1 alt.1 st saved _ joined
          (fun e he => RoK.mem_known.mpr (.inl (left e he))) alt.2.1 addr.symm (fun e he => q.property e (left e he))
        have root := accepted_equation k g _ q.val allowance total rd ok
        dsimp only at root
        rw [addr,←same] at root
        rw [ite_eq_left root]
    next => split <;> split <;> norm_num

open CheckpointFullOutput CheckpointOriginalOwner CheckpointOriginalChallenge CheckpointOriginalFoldTrace RoK.PermQuery Finset in
attribute [local irreducible] CheckpointOriginalOwner.beforeCalls CheckpointOriginalChallenge.site equation in
theorem selected_final_hit (k : KeyInput) (f : FoldClaim k.lane.types) (h : Hist Block) (A : Producer)
    (queries allowance total : ℕ) (budget : A.QueryBound queries) (p : Completion h)
    (read : readFold k.seed (A.run (answer p.val)) = some ⟨k,f⟩)
    (pass : (CheckpointOriginalVerifier.inspect k.seed (A.run (answer p.val)) allowance total).run p.val = true)
    (ordered : ¬ Unordered h k.seed A allowance p.val) (cp : RoK.SelectedCheckpoint.Site Block (List Bool))
    (found : (RoK.SelectedCheckpoint.inspect (site k f p.val) A h).run (answer p.val) = .found cp)
    (unique : RoK.ChainsUnique {Duplex.rootOf (tag k.app (List.ofFn k.seed))} cp.before)
    (room : cp.before.length < Params.v1Modulus^16) (nonzero : (equation k f p.val).Nonzero) :
    let x := site k f p.val
    (𝔼 q : Completion cp.before, if ∃ g,
      let bytes := (cp.next (q.val x)).run (answer q.val)
      readFold k.seed bytes = some ⟨k,g⟩ ∧ (CheckpointOriginalVerifier.inspect k.seed bytes allowance total).run q.val = true ∧
      site k g q.val = x ∧ fileStatement k.app (List.ofFn k.seed) f = fileStatement k.app (List.ofFn k.seed) g ∧
      f.witness = g.witness then (1:ℝ) else 0) ≤
      CheckpointDeciderLine.rootLoss cp.before.length +
      (RoK.permEscapeSum (fun i => (2*i+1+1)*Params.v1Modulus^12) (Fintype.card Block)
        (RoK.dom cp.before).card (queries+allowance) : ℚ) := by
  have trace := CheckpointSelectedSumcheck.checked_trace k f h A allowance total p.val
    ((CheckpointOriginalOwner.beforeCalls k f p.val).trace p.val) (CheckpointOriginalChallenge.site k f p.val)
    (by rw [(CheckpointOriginalOwner.final_trace_parts k f p.val).1]) read pass
  exact recorded_final_hit k f h A queries allowance total budget p read pass cp found
    (trace.2.2 ordered cp found) unique room nonzero

def Matches (k : KeyInput) (f g : FoldClaim k.lane.types) (bytes : List Bool) (x : Block)
    (q : Equiv.Perm Block) (allowance total : ℕ) : Prop :=
  readFold k.seed bytes = some ⟨k,g⟩ ∧ (CheckpointOriginalVerifier.inspect k.seed bytes allowance total).run q = true ∧
  CheckpointOriginalChallenge.site k g q = x ∧ fileStatement k.app (List.ofFn k.seed) f = fileStatement k.app (List.ofFn k.seed) g

open CheckpointFullOutput CheckpointOriginalFoldTrace RoK.PermQuery Finset in
attribute [local irreducible] readFold CheckpointOriginalVerifier.inspect in
set_option maxRecDepth 8192 in

theorem recorded_report (k : KeyInput) (f : FoldClaim k.lane.types) (h : Hist Block) (A : Producer)
    (zero : f.fresh.1 = 0) (queries allowance total : ℕ) (budget : A.QueryBound queries) (p : Completion h)
    (read : readFold k.seed (A.run (answer p.val)) = some ⟨k,f⟩)
    (pass : (CheckpointOriginalVerifier.inspect k.seed (A.run (answer p.val)) allowance total).run p.val = true)
    (cp : RoK.SelectedCheckpoint.Site Block (List Bool))
    (found : (RoK.SelectedCheckpoint.inspect (CheckpointOriginalChallenge.site k f p.val) A h).run (answer p.val) = .found cp)
    (left : ∀ e ∈ (CheckpointOriginalOwner.beforeCalls k f p.val).trace p.val, e ∈ cp.before)
    (unique : RoK.ChainsUnique {Duplex.rootOf (tag k.app (List.ofFn k.seed))} cp.before)
    (room : cp.before.length < Params.v1Modulus^16) (nonzero : (equation k f p.val).Nonzero) :
    let x := CheckpointOriginalChallenge.site k f p.val
    let matched := fun (q : Completion cp.before) g => Matches k f g ((cp.next (q.val x)).run (answer q.val)) x q.val allowance total
    (𝔼 q, if ∃ g, matched q g ∧ Report k f.witness g.witness then (0:ℝ) else 1) ≤
      (𝔼 q, if ∃ g, matched q g then (0:ℝ) else 1) +
        (CheckpointDeciderLine.rootLoss cp.before.length +
          (RoK.permEscapeSum (fun i => (2*i+1+1)*Params.v1Modulus^12) (Fintype.card Block)
            (RoK.dom cp.before).card (queries+allowance) : ℚ)) := by
  intro x matched
  have cost := recorded_final_hit k f h A queries allowance total budget p read pass cp found left unique room nonzero
  have anchor := matching_return k f f _ allowance total p.val read pass rfl
  apply le_trans _ (add_le_add_right cost _)
  rw [←expect_add_distrib]
  apply expect_le_expect
  intro q _
  split
  next => split <;> split <;> norm_num
  next absent =>
    by_cases any : ∃ g, matched q g
    · obtain ⟨g,m⟩ := any
      have witness := matching_witness k f g f.witness zero allowance _ _ p.val anchor _ allowance total q.val m.1 m.2.1 m.2.2.2.symm
      rcases witness with saved | report
      · rw [ite_eq_left (show ∃ g, matched q g from ⟨g,m⟩),ite_eq_left (Exists.intro g ⟨m.1,m.2.1,m.2.2.1,m.2.2.2,saved⟩)]
        norm_num
      · exact (absent ⟨g,m,report⟩).elim
    · rw [ite_eq_right any]
      split <;> norm_num

open CheckpointFullOutput CheckpointOriginalFoldTrace RoK.PermQuery Finset in
attribute [local irreducible] readFold CheckpointOriginalVerifier.inspect in
set_option maxRecDepth 8192 in

theorem selected_report (k : KeyInput) (f : FoldClaim k.lane.types) (h : Hist Block) (A : Producer)
    (zero : f.fresh.1 = 0) (queries allowance total : ℕ) (budget : A.QueryBound queries) (p : Completion h)
    (read : readFold k.seed (A.run (answer p.val)) = some ⟨k,f⟩)
    (pass : (CheckpointOriginalVerifier.inspect k.seed (A.run (answer p.val)) allowance total).run p.val = true)
    (ordered : ¬ Unordered h k.seed A allowance p.val) (cp : RoK.SelectedCheckpoint.Site Block (List Bool))
    (found : (RoK.SelectedCheckpoint.inspect (CheckpointOriginalChallenge.site k f p.val) A h).run (answer p.val) = .found cp)
    (unique : RoK.ChainsUnique {Duplex.rootOf (tag k.app (List.ofFn k.seed))} cp.before)
    (room : cp.before.length < Params.v1Modulus^16) (nonzero : (equation k f p.val).Nonzero) :
    let x := CheckpointOriginalChallenge.site k f p.val
    let matched := fun (q : Completion cp.before) g => Matches k f g ((cp.next (q.val x)).run (answer q.val)) x q.val allowance total
    (𝔼 q, if ∃ g, matched q g ∧ Report k f.witness g.witness then (0:ℝ) else 1) ≤
      (𝔼 q, if ∃ g, matched q g then (0:ℝ) else 1) +
        (CheckpointDeciderLine.rootLoss cp.before.length +
          (RoK.permEscapeSum (fun i => (2*i+1+1)*Params.v1Modulus^12) (Fintype.card Block)
            (RoK.dom cp.before).card (queries+allowance) : ℚ)) := by
  have trace := CheckpointSelectedSumcheck.checked_trace k f h A allowance total p.val
    ((CheckpointOriginalOwner.beforeCalls k f p.val).trace p.val) (CheckpointOriginalChallenge.site k f p.val)
    (by rw [(CheckpointOriginalOwner.final_trace_parts k f p.val).1]) read pass
  exact recorded_report k f h A zero queries allowance total budget p read pass cp found
    (trace.2.2 ordered cp found) unique room nonzero

end ProtogaLattice.Exec.IVC.CheckpointFinalRowMatch
