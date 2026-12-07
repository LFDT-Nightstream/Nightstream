import ProtogaLattice.Proofs.History.Checkpoint.Replay.Original.Initial

/-! # The first sumcheck discrepancy on replay -/

/-! The first reconciliation of reported and honest sums. Compare the PaperLib contributors'
`sumcheck_soundness` [proof](https://github.com/google-deepmind/formal-papers/blob/642cfe616ff9cac7357068d0bb3f4043ef4a7be6/PaperLib/Computability/Complexity/MultilinearSumcheck.lean#L441). -/

namespace ProtogaLattice.Exec.IVC.CheckpointFirstSumcheck
open RoK Math Protocols.IVC LaneCost CheckpointPermutation CheckpointRoundOrder CheckpointOriginalInitial
  CheckpointSetupProjection CheckpointGamma CheckpointFullOutput
open scoped BigOperators Classical
attribute [local instance] Circuit.fact_nonSquare_v1

private theorem first_agreement {n : ℕ} {a b : E} {g h : Fin n → Polynomial E} {r : Fin n → E}
    (reported : RoundChecks 8 a g r) (honestChecks : RoundChecks 8 b h r) (wrong : a ≠ b) :
    (∃ j, (∀ i < j, (g i).eval (r i) ≠ (h i).eval (r i)) ∧
      g j ≠ h j ∧ (g j).eval (r j) = (h j).eval (r j)) ∨
    ((∀ i, (g i).eval (r i) ≠ (h i).eval (r i)) ∧ reducedClaim a g r ≠ reducedClaim b h r) := by
  induction n generalizing a b with
  | zero => exact .inr ⟨fun i => i.elim0,wrong⟩
  | succ n ih =>
    obtain ⟨_,gl,gt⟩ := roundChecks_succ.mp reported
    obtain ⟨_,hl,ht⟩ := roundChecks_succ.mp honestChecks
    by_cases atZero : (g 0).eval (r 0) = (h 0).eval (r 0)
    · exact .inl ⟨0,fun _ lt => (Fin.not_lt_zero _ lt).elim,fun same => wrong (gl.symm.trans (same ▸ hl)),atZero⟩
    rcases ih gt ht atZero with ⟨j,prior,different,hit⟩ | ⟨prior,last⟩
    · refine .inl ⟨j.succ,?_,different,hit⟩
      exact Fin.cases (fun _ => atZero) (fun i lt => prior i (Fin.succ_lt_succ_iff.mp lt))
    · exact .inr ⟨Fin.cases atZero prior,by simpa only [reducedClaim_succ] using last⟩

noncomputable def difference (k : KeyInput) (f : FoldClaim k.lane.types) (p : Equiv.Perm Block) (j : Fin 25) :=
  let ch := verifierChallenges k f p
  laneRoundPolys k.lane.idx k.lane.bits f.running ch f.proof j - (honest (candidateTarget k f p)).msgs ch.ρ j

def Pending (k : KeyInput) (f : FoldClaim k.lane.types) (p : Equiv.Perm Block) (n : ℕ) : Prop :=
  ¬ CorrectStart k f p ∧ ∀ i : Fin 25, i.val < n → (difference k f p i).eval ((verifierChallenges k f p).ρ i) ≠ 0

open AdaptiveFoldGame.HistoryFoldCollision in
structure Preserves (k : KeyInput) (f g : FoldClaim k.lane.types) : Prop where
  statement : fileStatement k.app (List.ofFn k.seed) g = fileStatement k.app (List.ofFn k.seed) f
  saved : g.witness = f.witness

def FirstRoot (k : KeyInput) (f : FoldClaim k.lane.types) (p : Equiv.Perm Block) (j : Fin 25) : Prop :=
  let r := (verifierChallenges k f p).ρ
  (∀ i < j, (difference k f p i).eval (r i) ≠ 0) ∧
    difference k f p j ≠ 0 ∧ (difference k f p j).eval (r j) = 0

def Outcome (k : KeyInput) (f : FoldClaim k.lane.types) (p : Equiv.Perm Block) : Prop :=
    (∃ j, FirstRoot k f p j ∧ (difference k f p j).natDegree ≤ 8) ∨
    ((∀ j, (difference k f p j).eval ((verifierChallenges k f p).ρ j) ≠ 0) ∧
      ReadingMismatch k f p ∧ ProjectionFailure k f p)

private theorem reported_checks (k : KeyInput) (f : FoldClaim k.lane.types) (p : Equiv.Perm Block) :
    let ch := verifierChallenges k f p
    RoundChecks 8 (claimedSum k f p) (laneRoundPolys k.lane.idx k.lane.bits f.running ch f.proof) ch.ρ := by
  intro ch
  apply roundChecksAt_roundPolys (D := fun _ => 8)
  intro i
  exact ⟨CheckpointRoundRoots.message_length k.app _ f i,by decide⟩

theorem degree (k : KeyInput) (f : FoldClaim k.lane.types) (p : Equiv.Perm Block) (j : Fin 25) :
    (difference k f p j).natDegree ≤ 8 := by
  let ch := verifierChallenges k f p
  have truth := (sumcheck_complete (Q := candidateTarget k f p)
    (CheckpointTrueRound.lane_degree k.app _ f (fun i => (f.witness i).toRq) 0 ch.α ch.βlo ch.γ) ch.ρ).1
  exact (Polynomial.natDegree_sub_le ..).trans (max_le (reported_checks k f p j).1 (truth j).1)

theorem on_fold (k : KeyInput) (f : FoldClaim k.lane.types) (p : Equiv.Perm Block)
    (fold : FoldChecks k f p)
    (wrong : ¬ CorrectStart k f p) :
    Outcome k f p := by
  unfold Outcome
  let ch := verifierChallenges k f p
  have reported := reported_checks k f p
  obtain ⟨hc,last⟩ := sumcheck_complete (Q := candidateTarget k f p)
    (CheckpointTrueRound.lane_degree k.app _ f (fun j => (f.witness j).toRq) 0 ch.α ch.βlo ch.γ) ch.ρ
  rcases first_agreement reported hc wrong with ⟨j,prior,ne,hit⟩ | ⟨prior,ne⟩
  · refine .inl ⟨j,⟨?_,sub_ne_zero.mpr ne,?_⟩,(Polynomial.natDegree_sub_le ..).trans (max_le (reported j).1 (hc j).1)⟩
    · simpa only [difference,Polynomial.eval_sub,sub_ne_zero] using prior
    · exact (Polynomial.eval_sub ..).trans (sub_eq_zero.mpr hit)
  · have miss := checked_readings k f p fold (fun eq => ne (eq.trans last.symm))
    exact .inr ⟨by simpa only [difference,Polynomial.eval_sub,sub_ne_zero] using prior,miss,
      checked_projection k f p fold miss⟩

theorem on_accepted (k : KeyInput) (f : FoldClaim k.lane.types)
    (accepted : f.Accepted k.lane.scheme (k.app.relation (List.ofFn k.seed)))
    (wrong : ¬ CorrectStart k f CheckpointDeployedWorld.world) : Outcome k f CheckpointDeployedWorld.world :=
  on_fold k f _ (fold_of_output k f _ ((CheckpointSetupFold.deployed k f).trans accepted.1)) wrong

open AdaptiveFoldGame.HistoryFoldCollision CheckpointOriginalChallenge CheckpointInitialWalk
  CheckpointZeroFresh OracleComp in
theorem inner_stalled_le (k : KeyInput) (f : FoldClaim k.lane.types)
    (original : Equiv.Perm Block) {out} (computed : evalWithAnswerFn (CheckpointPermutation.answers original) (CheckpointSetupFold.compute k f) = some out)
    (opened : (k.app.relation (List.ofFn k.seed)).running (f.folds+1) out f.witness) (zero : f.fresh.1 = 0)
    (x : Block) (p : Equiv.Perm Block) :
    (if ∃ (g : FoldClaim k.lane.types) (u : k.lane.types.Running),
      evalWithAnswerFn (CheckpointPermutation.answers p) (CheckpointSetupFold.compute k g) = some u ∧
      (k.app.relation (List.ofFn k.seed)).running (g.folds+1) u g.witness ∧
      fileStatement k.app (List.ofFn k.seed) g = fileStatement k.app (List.ofFn k.seed) f ∧
      (initialState k g p).block = x ∧ ¬ Report k f.witness g.witness ∧ ¬ (Preserves k f g ∧ Pending k g p 0) then (1:ℝ) else 0) ≤
      initialScore k f ((fun j => (f.witness j).toRq),0) (rates p x) := by
  have anchor := inner_bounded k f f original computed opened rfl
  split
  next hit =>
    obtain ⟨g,u,replayed,opened,statement,atX,noReport,stalled⟩ := hit
    have bounded := inner_bounded k f g p replayed opened statement
    have saved := (CheckpointOriginalSite.zero_fresh_bounded k f _ _ _ _ zero anchor bounded).resolve_right noReport
    have start := Classical.byContradiction fun wrong => stalled ⟨⟨statement,saved.symm⟩,wrong,fun _ h => (Nat.not_lt_zero _ h).elim⟩
    exact (initial_score_of_match k f g _ x p start saved statement atX).ge
  next => simp only [initialScore]; split <;> norm_num

open AdaptiveFoldGame.HistoryFoldCollision CheckpointOriginalChallenge CheckpointInitialWalk
  CheckpointZeroFresh OracleComp in
theorem inner_stalled_rate (k : KeyInput) (f : FoldClaim k.lane.types)
    (original : Equiv.Perm Block) {out} (computed : evalWithAnswerFn (CheckpointPermutation.answers original) (CheckpointSetupFold.compute k f) = some out)
    (opened : (k.app.relation (List.ofFn k.seed)).running (f.folds+1) out f.witness) (zero : f.fresh.1 = 0)
    (h : History) (x : Block) (ref : Completion h) (fresh : x ∉ h.map Prod.fst) (room : h.length + 6 ≤ Params.v1Modulus^12) :
    (𝔼 p : Completion h, if ∃ (g : FoldClaim k.lane.types) (u : k.lane.types.Running),
      evalWithAnswerFn (CheckpointPermutation.answers p.val) (CheckpointSetupFold.compute k g) = some u ∧
      (k.app.relation (List.ofFn k.seed)).running (g.folds+1) u g.witness ∧
      fileStatement k.app (List.ofFn k.seed) g = fileStatement k.app (List.ofFn k.seed) f ∧
      (initialState k g p.val).block = x ∧ ¬ Report k f.witness g.witness ∧ ¬ (Preserves k f g ∧ Pending k g p.val 0) then (1:ℝ) else 0) ≤
      27/(Params.v1Modulus:ℝ)^2 + CheckpointInitialAverage.capLoss h.length := by
  apply le_trans _ (adaptive_physical_rate k f (fun _ _ => f) (fun _ _ j => (f.witness j).toRq) (fun _ _ => rfl) h x ref fresh room)
  exact Finset.expect_le_expect fun p _ => inner_stalled_le k f original computed opened zero x p.val

section
open CheckpointSetupFold AdaptiveFoldGame HistoryFoldCollision HistoryAdaptiveFork.ChosenFile CheckpointFullOutput Finset
  CheckpointDeployedWorld CheckpointReachedPair
noncomputable def openedPacket (k : KeyInput) (bytes : List Bool) (allowance : ℕ) :
    Kind14RetryProgram.Program (Option (FoldClaim k.lane.types)) :=
  match CheckpointPending.readPacket k bytes with
  | none => pure none
  | some g => (fun out => out.bind fun u => if (k.app.relation (List.ofFn k.seed)).running (g.folds+1) u g.witness
      then some g else none) <$> limited k g allowance

theorem openedPacket_iff (k : KeyInput) (bytes : List Bool) (allowance : ℕ) (p : Equiv.Perm Block) (g : FoldClaim k.lane.types) :
    (openedPacket k bytes allowance).run p = some g ↔ CheckpointPending.readPacket k bytes = some g ∧
      (_root_.OracleComp.runLog (answers p) (compute k g)).length ≤ allowance ∧ ∃ u,
      evalWithAnswerFn (answers p) (compute k g) = some u ∧ (k.app.relation (List.ofFn k.seed)).running (g.folds+1) u g.witness := by
  unfold openedPacket
  cases rd : CheckpointPending.readPacket k bytes with
  | none => change none = some g ↔ none = some g ∧ _; simp
  | some v =>
    rw [RoK.OracleComp.run_map,limited_run]
    by_cases eq : v = g
    · subst g; split <;> simp_all [Option.bind_eq_some_iff]
    · split <;> simp_all [Option.bind_eq_some_iff,ite_eq_iff]

noncomputable def matchedPacket (k : KeyInput) (f : FoldClaim k.lane.types) (x : Block) (bs : List Bool) (allowance : ℕ) :
    Kind14RetryProgram.Program (Option (FoldClaim k.lane.types)) := do
  let some g ← openedPacket k bs allowance | pure none
  if fileStatement k.app (List.ofFn k.seed) g ≠ fileStatement k.app (List.ofFn k.seed) f then return none
  (fun site => if site = some x then some g else none) <$>
    CheckpointPairFuel.cutoff allowance (some <$> CheckpointOriginalInitial.selectInput k g)

theorem matchedPacket_calls (k : KeyInput) (f : FoldClaim k.lane.types) (x : Block) (bytes : List Bool) (allowance : ℕ) :
    (matchedPacket k f x bytes allowance).QueryBound (allowance + allowance) := by
  have opened : (openedPacket k bytes allowance).QueryBound allowance := by
    unfold openedPacket
    split
    · exact .pure _ _
    · exact (CheckpointPairFuel.cutoff_bound allowance _).map
  unfold matchedPacket
  apply opened.bind (RoK.OracleComp.Ensures.of_forall (fun _ => trivial) _)
  intro report _
  cases report with
  | none => exact .pure _ _
  | some g =>
    dsimp only
    split
    · exact .pure _ _
    · exact (CheckpointPairFuel.cutoff_bound allowance _).map

private theorem matchedPacket_iff (k : KeyInput) (f g : FoldClaim k.lane.types) (x : Block) (bs : List Bool) (limit : ℕ) (p : Equiv.Perm Block) :
    (matchedPacket k f x bs limit).run p = some g ↔
      (openedPacket k bs limit).run p = some g ∧ fileStatement k.app (List.ofFn k.seed) g = fileStatement k.app (List.ofFn k.seed) f ∧
      (initialState k g p).block = x := by
  simp only [matchedPacket,RoK.OracleComp.bind_eq,RoK.OracleComp.run_bind]
  cases hit : (openedPacket k bs limit).run p with
  | none => change none = some g ↔ none = some g ∧ _; simp
  | some v =>
    have fits := ((openedPacket_iff k bs limit p v).mp hit).2.1
    have fits' := (select_length k v p).trans fits
    simp only [ne_eq,ite_not]
    split
    next st =>
      rw [RoK.OracleComp.run_map,CheckpointPairFuel.cutoff_value,RoK.OracleComp.run_map,select_value]
      · by_cases eq : v = g <;> simp_all [ite_eq_iff]
      · simpa only [RoK.OracleComp.trace_map] using fits'
    next st =>
      change none = some g ↔ some v = some g ∧ _
      by_cases eq : v = g <;> simp_all

noncomputable def stageBytes (k : KeyInput) (stage : Stage k) (p : Equiv.Perm Block) :=
  evalWithAnswerFn (answers p) (simulateQ (CheckpointPermutation.lower k.app (List.ofFn k.seed)) (CheckpointReachedPair.packet k stage))

theorem reached_opening (k : KeyInput) (stage : Stage k) (f : FoldClaim k.lane.types) (allowance : ℕ)
    (pending : (StageProjection.split (stateAt k stage world).2).2 = some f)
    (accepted : f.Accepted k.lane.scheme (k.app.relation (List.ofFn k.seed))) (fits : foldCalls k ≤ allowance) :
    (openedPacket k (stageBytes k stage world) allowance).run world = some f := by
  apply (openedPacket_iff ..).mpr
  refine ⟨?_,(deployed_calls k f).trans fits,f.folded,(deployed k f).trans accepted.1,accepted.2⟩
  change CheckpointPending.readPacket k (evalWithAnswerFn _ _) = some f
  rw [emits]
  exact (CheckpointPending.read_packet (stateAt k stage world)).trans pending

theorem reached_packet (k : KeyInput) (stage : Stage k) (f : FoldClaim k.lane.types) (allowance : ℕ)
    (pending : (StageProjection.split (stateAt k stage world).2).2 = some f)
    (accepted : f.Accepted k.lane.scheme (k.app.relation (List.ofFn k.seed))) (fits : foldCalls k ≤ allowance) :
    (matchedPacket k f (initialState k f world).block (stageBytes k stage world) allowance).run world = some f :=
  (matchedPacket_iff ..).mpr ⟨reached_opening k stage f allowance pending accepted fits,rfl,rfl⟩

attribute [local irreducible] matchedPacket initialState fileStatement Outcome CheckpointOriginalInitial.Report Params.v1Modulus in
set_option maxRecDepth 8192 in
theorem packet_retry (k : KeyInput) (f : FoldClaim k.lane.types)
    (accepted : f.Accepted k.lane.scheme (k.app.relation (List.ofFn k.seed))) (zero : f.fresh.1 = 0)
    (h : Hist Block) (ref : Completion h) (x : Block) (fresh : x ∉ h.map Prod.fst) (room : h.length + 6 ≤ Params.v1Modulus^12)
    (stage : Stage k) (allowance trials : ℕ) :
    letI : Nonempty (Completion h) := ⟨ref⟩
    let packet := fun q : Completion h => (matchedPacket k f x (stageBytes k stage q.val) allowance).run q.val
    let usable := fun q => (packet q).isSome
    let stuck := fun q => (packet q).any fun g => decide (¬ Report k f.witness g.witness ∧ ¬ Outcome k g q.val)
    let r := Retry.rejects usable
    (𝔼 coins, Retry.miss stuck (Retry.search usable trials coins).1) ≤ r^trials +
        (27/(Params.v1Modulus:ℝ)^2 + CheckpointInitialAverage.capLoss h.length) * Retry.calls r trials ∧
      (𝔼 coins, ((Retry.search usable trials coins).2 : ℝ)) = Retry.calls r trials := by
  let _ : Nonempty (Completion h) := ⟨ref⟩
  intro packet usable stuck r
  refine ⟨?_,Retry.cost usable trials⟩
  rw [Retry.failure]
  apply add_le_add_right
  apply mul_le_mul_of_nonneg_right _ (Retry.calls_nonneg (Finset.expect_nonneg fun q _ => by split <;> norm_num) _)
  apply le_trans _ (inner_stalled_rate k f world ((deployed k f).trans accepted.1) accepted.2 zero h x ref fresh room)
  apply Finset.expect_le_expect
  intro q _
  cases found : packet q with
  | none => simp [usable,found]; split <;> norm_num
  | some g =>
    have matchG := (matchedPacket_iff k f g x _ allowance q.val).mp found
    obtain ⟨_,_,u,computed,opened⟩ := (openedPacket_iff k _ allowance q.val g).mp matchG.1
    by_cases no : ¬ Report k f.witness g.witness ∧ ¬ Outcome k g q.val
    · simp only [usable,stuck,found,Option.isSome_some,Option.any_some,decide_eq_true no,Retry.miss,ite_true]
      split
      · exact le_rfl
      next absent => exact (absent ⟨g,u,computed,opened,matchG.2.1,matchG.2.2,no.1,fun ok => no.2 (on_fold k g q.val (fold_of_output k g q.val computed) ok.2.1)⟩).elim
    · simp [usable,stuck,Retry.miss,found,no]; split <;> norm_num

end

open HistoryAddressPrefixes CheckpointInitialBlock CheckpointRoundBlock

noncomputable def roundStart (k : KeyInput) (f : FoldClaim k.lane.types) (p : Equiv.Perm Block) :=
  statementOps k f p ++ [reqα,reqβ,reqγ]

noncomputable def beforeReply (k : KeyInput) (f : FoldClaim k.lane.types) (p : Equiv.Perm Block) (j : Fin 25) :=
  CheckpointRound.extend (roundStart k f p) (f.proof.roundBytes.take j.val) ++
    [absorb "sum/round" (f.proof.roundBytes[j.val]'(by simp [StackProof.roundBytes]))]

noncomputable def address (k : KeyInput) (f : FoldClaim k.lane.types) (p : Equiv.Perm Block) (j : Fin 25) :=
  (Duplex.run ⟨p⟩ (tag k.app (List.ofFn k.seed)) (beforeReply k f p j)).1.block

attribute [local irreducible] Params.v1Modulus Kind14RetryProgram.keyWords CheckpointTargetCheck.digest in
theorem physical_reply (k : KeyInput) (f : FoldClaim k.lane.types) (p : Equiv.Perm Block) (j : Fin 25) :
    (verifierChallenges k f p).ρ j = CheckpointRoundUniform.scalar (p (address k f p j)) := by
  let T := tag k.app (List.ofFn k.seed)
  let H := Duplex.oracle ⟨p⟩ T
  have atRound : (verifierChallenges k f p).ρ j =
      ((scRounds H "sum/round" "sum/r" (roundStart k f p) f.proof.roundBytes).1.getD j.val 0) := by
    change verifierRho k f p j = _
    unfold verifierRho laneChallenges
    rw [LaneReplyFork.withOracle_reads]
    simp only [Transcript.squeeze,List.append_assoc,List.cons_append,List.nil_append]
    rfl
  rw [atRound,CheckpointRound.sample_at _ _ _ _ (by simp [StackProof.roundBytes])]
  have ops : CheckpointRound.extend (roundStart k f p) (f.proof.roundBytes.take (j.val+1)) =
      beforeReply k f p j ++ [request] := by
    rw [take_parts k.app (List.ofFn k.seed) j f]
    simp only [beforeReply,CheckpointRound.extend,List.map_append,List.map_cons,List.map_nil,List.flatten_append,
      List.flatten_cons,List.flatten_nil,List.append_nil,roundOps,request,List.append_assoc,List.cons_append,List.nil_append]
  rw [ops]
  let st := (Duplex.run ⟨p⟩ T (beforeReply k f p j)).1
  have full : st.squeezePos = Fin.last 12 := by
    simp [st,beforeReply,Duplex.run,List.foldl_append,Duplex.step,Duplex.opOf,absorb,RoK.Duplex.step,RoK.Duplex.absorb]
    rfl
  change sampleE _ _ ((Duplex.bytesOfElems (Duplex.run ⟨p⟩ T (beforeReply k f p j ++ [request])).2).take 16) = _
  rw [squeeze_step p T _ request 2 rfl]
  change sampleE _ _ ((Duplex.bytesOfElems ((RoK.Duplex.squeeze st 2).run p).1).take 16) = _
  rw [squeezeTwo st full]
  exact Circuit.sampleE_take (by rw [Params.v1Modulus_eq]; decide) _ rfl

structure RoundPrefix (k : KeyInput) (f g : FoldClaim k.lane.types) (p q : Equiv.Perm Block) (j : Fin 25) : Prop where
  statement : AdaptiveFoldGame.HistoryFoldCollision.fileStatement k.app (List.ofFn k.seed) f =
    AdaptiveFoldGame.HistoryFoldCollision.fileStatement k.app (List.ofFn k.seed) g
  saved : f.witness = g.witness
  alpha : (verifierChallenges k f p).α = (verifierChallenges k g q).α
  beta : (verifierChallenges k f p).βlo = (verifierChallenges k g q).βlo
  gamma : (verifierChallenges k f p).γ = (verifierChallenges k g q).γ
  messages : ∀ i ≤ j, f.proof.msgs i = g.proof.msgs i
  earlier : ∀ i < j, (verifierChallenges k f p).ρ i = (verifierChallenges k g q).ρ i

theorem same_difference (k : KeyInput) (f g : FoldClaim k.lane.types) (p q : Equiv.Perm Block) (j : Fin 25)
    (pre : RoundPrefix k f g p q j) : difference k f p j = difference k g q j := by
  have run : f.running = g.running := congrArg (fun s => s.acc) pre.statement
  have pub : f.fresh.2 = g.fresh.2 := congrArg (fun s => s.state) pre.statement
  have target : candidateTarget k f p = candidateTarget k g q := by
    simp only [candidateTarget,CheckpointTrueRound.lane,run,pub,pre.saved,pre.alpha,pre.beta,pre.gamma]
  unfold difference
  apply congrArg₂ (· - ·)
  · simp only [laneRoundPolys,roundPolys,run,pre.beta,pre.gamma,pre.messages j le_rfl]
    congr 2
    apply CheckpointRoundCausal.claim_prefix
    intro i earlier
    exact ⟨pre.messages i (Fin.le_of_lt earlier),pre.earlier i earlier⟩
  · rw [target]
    apply congrArg ((honest _) j)
    funext i
    exact pre.earlier ⟨i.val,by omega⟩ i.isLt

theorem RoundPrefix.correctStart_iff {k : KeyInput} {f g : FoldClaim k.lane.types} {p q : Equiv.Perm Block}
    {j : Fin 25} (pre : RoundPrefix k f g p q j) : CorrectStart k f p ↔ CorrectStart k g q := by
  have run : f.running = g.running := congrArg (fun s => s.acc) pre.statement
  have pub : f.fresh.2 = g.fresh.2 := congrArg (fun s => s.state) pre.statement
  simp only [CorrectStart,claimedSum,candidateTarget,CheckpointTrueRound.lane,run,pub,pre.saved,pre.alpha,pre.beta,pre.gamma]

theorem RoundPrefix.prior_eval {k : KeyInput} {f g : FoldClaim k.lane.types} {p q : Equiv.Perm Block}
    {j : Fin 25} (pre : RoundPrefix k f g p q j) (i : Fin 25) (lt : i < j) :
    (difference k f p i).eval ((verifierChallenges k f p).ρ i) =
      (difference k g q i).eval ((verifierChallenges k g q).ρ i) := by
  have restricted : RoundPrefix k f g p q i := { pre with
    messages := fun t hi => pre.messages t (hi.trans lt.le)
    earlier := fun t hi => pre.earlier t (hi.trans lt) }
  rw [same_difference k f g p q i restricted,pre.earlier i lt]

theorem pending_end (k : KeyInput) (f : FoldClaim k.lane.types) (p : Equiv.Perm Block)
    (fold : FoldChecks k f p)
    (pending : Pending k f p 25) : ReadingMismatch k f p := by
  rcases on_fold k f p fold pending.1 with ⟨i,hit,_⟩ | terminal
  · exact (pending.2 i i.isLt hit.2.2).elim
  · exact terminal.2.1

theorem pending_polynomial (k : KeyInput) (f : FoldClaim k.lane.types) (p : Equiv.Perm Block) (j : Fin 25)
    (fold : FoldChecks k f p)
    (pending : Pending k f p j.val) : difference k f p j ≠ 0 := by
  intro zero
  have atJ : (difference k f p j).eval ((verifierChallenges k f p).ρ j) = 0 := by rw [zero,Polynomial.eval_zero]
  rcases on_fold k f p fold pending.1 with ⟨i,hit,_⟩ | terminal
  · rcases lt_trichotomy i j with lt | rfl | gt
    · exact pending.2 i lt hit.2.2
    · exact hit.2.1 zero
    · exact hit.1 j gt atJ
  · exact terminal.1 j atJ

theorem replay_progress (k : KeyInput) (f g : FoldClaim k.lane.types) (p q : Equiv.Perm Block)
    (j : Fin 25) (pre : RoundPrefix k f g p q j) (root : FirstRoot k f p j) (wrong : ¬ CorrectStart k f p)
    (fold : FoldChecks k g q)
    (escaped : (difference k f p j).eval ((verifierChallenges k g q).ρ j) ≠ 0) :
    (¬ CorrectStart k g q ∧ ∃ i > j, FirstRoot k g q i) ∨ ReadingMismatch k g q := by
  have stillWrong := wrong ∘ pre.correctStart_iff.mpr
  rcases on_fold k g q fold stillWrong with ⟨i,hit,_⟩ | terminal
  · refine .inl ⟨stillWrong,i,?_,hit⟩
    by_contra! early
    rcases lt_or_eq_of_le early with lt | rfl
    · exact root.1 i lt ((pre.prior_eval i lt).trans hit.2.2)
    · exact escaped ((congrArg (fun d : Polynomial E => d.eval ((verifierChallenges k g q).ρ i))
        (same_difference k f g p q i pre)).trans hit.2.2)
  · exact .inr terminal.2.1
def ReturnedRoot (k : KeyInput) (bytes : List Bool) (p : Equiv.Perm Block) (f : FoldClaim k.lane.types)
    (j : Fin 25) (x : Block) (allowance total : ℕ) : Prop :=
  readFold k.seed bytes = some ⟨k,f⟩ ∧ (CheckpointOriginalVerifier.inspect k.seed bytes allowance total).run p = true ∧
    FirstRoot k f p j ∧ address k f p j = x

attribute [local irreducible] difference Params.v1Modulus address in
set_option maxRecDepth 8192 in
theorem retry_root_bound (k : KeyInput) (f : FoldClaim k.lane.types) (j : Fin 25) (h : Hist Block)
    (p : Completion h) (fresh : address k f p.val j ∉ h.map Prod.fst) (room : h.length < Params.v1Modulus^16)
    (bytes : Unused h → List Bool) (allowance total : ℕ) :
    let x := address k f p.val j
    let q := fun y : Unused h => (⟨replace p.val x y.val,replace_agrees p fresh y⟩ : Completion h)
    let hit := fun y g => ReturnedRoot k (bytes y) (q y).val g j x allowance total
    (𝔼 y, if ∃ g, hit y g then (1:ℝ) else 0) ≤ CheckpointRoundUniform.rootLoss h.length +
      (𝔼 y, if ∃ g, hit y g ∧ ¬ RoundPrefix k f g p.val (q y).val j then (1:ℝ) else 0) := by
  intro x q hit
  let _ : Nonempty (Unused h) := ⟨⟨p.val x,current_unused fresh p⟩⟩
  let d := difference k f p.val j
  let root := fun y : Unused h => if d ≠ 0 ∧ d.eval (CheckpointRoundUniform.scalar y.val) = 0 then (1:ℝ) else 0
  have cost : (𝔼 y, root y) ≤ CheckpointRoundUniform.rootLoss h.length := by
    by_cases live : d ≠ 0
    · rw [show root = (fun y : Unused h => if d.eval (CheckpointRoundUniform.scalar y.val) = 0 then (1:ℝ) else 0) from
        funext fun _ => if_congr (and_iff_right live) rfl rfl]
      exact CheckpointRoundUniform.unused_root d live (degree k f p.val j) h h.length le_rfl room
    · rw [show root = (fun _ : Unused h => (0:ℝ)) from funext fun _ => ite_eq_right (fun both => live both.1), Fintype.expect_const]
      unfold CheckpointRoundUniform.rootLoss
      positivity
  apply le_trans _ (add_le_add_left cost _)
  rw [←Finset.expect_add_distrib]
  apply Finset.expect_le_expect
  intro y _
  by_cases existsHit : ∃ g, hit y g
  · obtain ⟨g,found⟩ := existsHit
    rw [ite_eq_left (show ∃ g, hit y g from ⟨g,found⟩)]
    by_cases shared : RoundPrefix k f g p.val (q y).val j
    · have eq := same_difference k f g p.val (q y).val j shared
      have reply := physical_reply k g (q y).val j
      rw [found.2.2.2] at reply
      change _ = CheckpointRoundUniform.scalar (replace p.val x y.val x) at reply
      rw [replace_at] at reply
      have crossing : FirstRoot k g (q y).val j := found.2.2.1
      have zero := crossing.2.2
      rw [reply,←eq] at zero
      have yes : d ≠ 0 ∧ d.eval (CheckpointRoundUniform.scalar y.val) = 0 := ⟨fun z => crossing.2.1 (eq.symm.trans z),zero⟩
      simp only [root,ite_eq_left yes]
      split <;> norm_num
    · rw [ite_eq_left (show ∃ g, hit y g ∧ ¬ RoundPrefix k f g p.val (q y).val j from ⟨g,found,shared⟩)]
      unfold root
      split <;> norm_num
  · simp only [existsHit,ite_false]
    unfold root
    split <;> split <;> norm_num

open AdaptiveFoldGame Kind14History CheckpointInitialWalk RoK SelectedCheckpoint PermQuery Finset in
theorem original_retry_outcome (k : KeyInput) (f : FoldClaim k.lane.types) (zero : f.fresh.1 = 0)
    (A : CheckpointOriginalFoldTrace.Producer) (h : CheckpointInitialWalk.History)
    (p : CheckpointInitialAverage.Worlds h) (allowance total : ℕ)
    (read : readFold k.seed (A.run (answer p.val)) = some ⟨k,f⟩)
    (pass : (CheckpointOriginalVerifier.inspect k.seed (A.run (answer p.val)) allowance total).run p.val = true)
    (cp : Site Block (List Bool)) (found : (CheckpointOriginalInitial.locate k.seed A h allowance).run (answer p.val) = .found cp)
    (room : cp.before.length + 6 ≤ Params.v1Modulus^12) :
    let x := (initialState k f p.val).block
    (∀ q : CheckpointInitialAverage.Worlds cp.before, A.run (answer q.val) = (cp.next (q.val x)).run (answer q.val)) ∧
    let bytes := fun q : CheckpointInitialAverage.Worlds cp.before => (cp.next (q.val x)).run (answer q.val)
    (𝔼 q, if ∃ g, Matches k f g (bytes q) allowance total x q.val ∧
        (Report k f.witness g.witness ∨ (f.witness = g.witness ∧ CheckpointFirstSumcheck.Outcome k g q.val)) then (0:ℝ) else 1) ≤
      (𝔼 q, if ∃ g, Matches k f g (bytes q) allowance total x q.val then (0:ℝ) else 1) +
        (27/(Params.v1Modulus:ℝ)^2 + CheckpointInitialAverage.capLoss cp.before.length) :=
  CheckpointOriginalInitial.original_evidence k f zero A h p allowance total read pass cp found room
    (fun g v => f.witness = g.witness ∧ CheckpointFirstSumcheck.Outcome k g v)
    (fun g v bytes decoded verified saved bad => ⟨saved,CheckpointFirstSumcheck.on_fold k g v (checked_fold k g bytes v allowance total decoded verified) bad⟩)

section
open RoK CheckpointPermutation CheckpointFullOutput RoK.PermutationWalk
open scoped Classical BigOperators

private def proposalRelabel (h : Hist Block) (free : Nonempty (Unused h)) (old : Block) (y : Unused h) : Equiv.Perm Block :=
  (Equiv.swap old (anchor blockCodec h free).val).trans (Equiv.swap (anchor blockCodec h free).val y.val)

private theorem proposal_walk_count (h t : Hist Block) (sub : ∀ e ∈ h, e ∈ t)
    (x old : Block) (seen : (x,old) ∈ t) (fresh : x ∉ h.map Prod.fst)
    (free : Nonempty (Unused h)) (y : Unused h) (ys : List Block) (ref : Completion t)
    (clean : Fresh (t.map fun e => (e.1,proposalRelabel h free old y e.2)) y.val ys) :
    Nat.card {p : Completion t // walk (proposal blockCodec h fresh free ⟨p.val,fun e he => p.property e (sub e he)⟩ y).val
        y.val ys.length = ys} =
      (Fintype.card Block - ((dom t).card + ys.length)).factorial := by
  let relabel := proposalRelabel h free old y
  let target := t.map fun e => (e.1,relabel e.2)
  have same (p : Equiv.Perm Block) : Agrees p t ↔ Agrees (p.trans relabel) target := by
    constructor
    · intro agrees e he
      obtain ⟨v,hv,rfl⟩ := List.mem_map.mp he
      exact congrArg relabel (agrees v hv)
    · intro agrees e he
      exact relabel.injective (agrees _ (List.mem_map_of_mem he))
  let changeOutput : Completion t ≃ Completion target := {
    toFun p := ⟨p.val.trans relabel,(same p.val).mp p.property⟩
    invFun q := ⟨q.val.trans relabel.symm,(same _).mpr (by simpa only [Equiv.trans_assoc,Equiv.symm_trans_self,Equiv.trans_refl] using q.property)⟩
    left_inv p := Subtype.ext (by simp [Equiv.trans_assoc])
    right_inv q := Subtype.ext (by simp [Equiv.trans_assoc]) }
  have eq (p : Completion t) :
      (proposal blockCodec h fresh free ⟨p.val,fun e he => p.property e (sub e he)⟩ y).val = (changeOutput p).val := by
    rw [proposal_permutation]
    change _ = p.val.trans relabel
    simp only [relabel,proposalRelabel,←Equiv.trans_assoc,p.property (x,old) seen]
  simp_rw [eq]
  let walkEq (q : Completion target) : Prop := walk q.val y.val ys.length = ys
  change Nat.card {p // walkEq (changeOutput p)} = _
  rw [Nat.card_congr (changeOutput.subtypeEquiv (q := walkEq) (fun _ => Iff.rfl))]
  rw [Nat.card_congr (Equiv.subtypeSubtypeEquivSubtypeInter (fun q : Equiv.Perm Block => Agrees q target)
    (fun q => walk q y.val ys.length = ys))]
  rw [history_count (changeOutput ref).val target (changeOutput ref).property y.val ys clean]
  simp only [target,dom,List.map_map,Function.comp_def]

attribute [local irreducible] Params.v1Modulus proposal in
set_option maxRecDepth 8192 in
private theorem proposal_walk_mass (h t : Hist Block) (sub : ∀ e ∈ h, e ∈ t)
    (x old : Block) (seen : (x,old) ∈ t) (fresh : x ∉ h.map Prod.fst)
    (free : Nonempty (Unused h)) (y : Unused h) (ys : List Block) (ref : Completion t)
    (room : ys.length ≤ Fintype.card Block - (dom t).card)
    (clean : Fresh (t.map fun e => (e.1,proposalRelabel h free old y e.2)) y.val ys) :
    (1:ℝ)/(Fintype.card Block:ℝ)^ys.length ≤
      𝔼 p : Completion t, if walk (proposal blockCodec h fresh free ⟨p.val,fun e he => p.property e (sub e he)⟩ y).val
        y.val ys.length = ys then 1 else 0 := by
  let test (p : Completion t) : Prop :=
    walk (proposal blockCodec h fresh free ⟨p.val,fun e he => p.property e (sub e he)⟩ y).val y.val ys.length = ys
  let M := Fintype.card Block
  let n := M - (dom t).card
  have M0 : 0 < (M:ℝ) := Nat.cast_pos.mpr (Fintype.card_pos_iff.mpr ⟨x⟩)
  have den : Fintype.card (Completion t) = n.factorial := by
    simpa only [Fintype.card_subtype] using card_agrees ref.property
  have num : Fintype.card {p // test p} = (n-ys.length).factorial := by
    simpa only [Nat.card_eq_fintype_card,n,M,Nat.sub_sub] using proposal_walk_count h t sub x old seen fresh free y ys ref clean
  change (1:ℝ)/(M:ℝ)^ys.length ≤ 𝔼 p : Completion t, if test p then (1:ℝ) else 0
  rw [Fintype.expect_eq_sum_div_card,Finset.sum_boole,←Fintype.card_subtype,num,den]
  rw [div_le_div_iff₀ (by positivity) (by exact_mod_cast Nat.factorial_pos _),one_mul]
  exact_mod_cast calc
    n.factorial = (n-ys.length).factorial * n.descFactorial ys.length := (Nat.factorial_mul_descFactorial room).symm
    _ ≤ (n-ys.length).factorial * M^ys.length :=
      Nat.mul_le_mul_left _ ((Nat.descFactorial_le_pow ..).trans (Nat.pow_le_pow_left (Nat.sub_le ..) _))

open Finset in
private theorem score_le_of_clean_mass {A B : Type} [Fintype A] [Fintype B] [Nonempty A] [Nonempty B]
    (take : A → B) (good : B → Prop) (score : B → ℝ) (nonneg : ∀ b, 0 ≤ score b) (unit : ∀ b, score b ≤ 1)
    (mass : ∀ b, good b → (1:ℝ)/Fintype.card B ≤ 𝔼 a, if take a = b then 1 else 0) :
    (𝔼 a, score (take a)) ≤ (𝔼 b, score b) + (𝔼 b, if good b then 0 else 1) := by
  have all : (𝔼 a : A, (1 - score (take a))) =
      ∑ b, (1 - score b) * (𝔼 a, if take a = b then (1:ℝ) else 0) := by
    simp_rw [mul_expect, mul_ite, mul_one, mul_zero, ←expect_sum_comm]
    exact expect_congr rfl fun a _ => by simp
  have some : (𝔼 b, if good b then 1 - score b else 0) ≤ (𝔼 a : A, (1 - score (take a))) := by
    rw [all,Fintype.expect_eq_sum_div_card,div_eq_mul_inv,sum_mul]
    apply sum_le_sum
    intro b _
    by_cases yes : good b
    · simpa only [ite_eq_left yes,one_div] using mul_le_mul_of_nonneg_left (mass b yes) (sub_nonneg.mpr (unit b))
    · simp only [ite_eq_right yes,zero_mul]
      exact mul_nonneg (sub_nonneg.mpr (unit b)) (expect_nonneg fun _ _ => by split <;> norm_num)
  have other : (𝔼 b : B, (1 - score b)) ≤ (𝔼 b, if good b then 1 - score b else 0) + (𝔼 b, if good b then 0 else 1) := by
    rw [←expect_add_distrib]
    apply expect_le_expect
    intro b _
    by_cases hb : good b
    · simp [hb]
    · simpa [hb] using show 0 ≤ score b from nonneg b
  rw [expect_sub_distrib,Fintype.expect_const] at some other
  linarith

open Finset CheckpointInitialWalk in
attribute [local irreducible] Params.v1Modulus proposal in
set_option maxRecDepth 8192 in
private theorem proposal_six_mean (h t : Hist Block) (sub : ∀ e ∈ h, e ∈ t) (x old : Block) (seen : (x,old) ∈ t)
    (fresh : x ∉ h.map Prod.fst) (free : Nonempty (Unused h)) (ref : Completion t)
    (room : 5 ≤ Fintype.card Block - (dom t).card)
    (score : (Block × (Fin 5 → Block)) → ℝ) (nonneg : ∀ b, 0 ≤ score b) (unit : ∀ b, score b ≤ 1)
    (good : (Block × (Fin 5 → Block)) → Prop)
    (unused : ∀ b, good b → b.1 ∉ h.map Prod.snd)
    (clean : ∀ b hb, Fresh (t.map fun e => (e.1,proposalRelabel h free old ⟨b.1,unused b hb⟩ e.2)) b.1 (List.ofFn b.2)) :
    let alt := fun (p : Completion t) (y : Unused h) => proposal blockCodec h fresh free ⟨p.val,fun e he => p.property e (sub e he)⟩ y
    let read := fun (q : Completion h) => (q.val x,fun i : Fin 5 => path (n := 5) q.val (q.val x) i)
    (𝔼 y : Unused h, 𝔼 p : Completion t, score (read (alt p y))) ≤
      (𝔼 b, score b) + (𝔼 b, if good b then 0 else 1) := by
  intro alt read
  let _ : Nonempty (Unused h) := free
  let _ : Nonempty (Completion t) := ⟨ref⟩
  let _ : Nonempty Block := ⟨x⟩
  rw [←expect_product' (s := univ) (t := univ),univ_product_univ]
  apply score_le_of_clean_mass (fun a : Unused h × Completion t => read (alt a.2 a.1)) good score nonneg unit
  rintro ⟨b,rs⟩ goodB
  let y : Unused h := ⟨b,unused _ goodB⟩
  let test (p : Completion t) : Prop := walk (alt p y).val y.val (List.ofFn rs).length = List.ofFn rs
  have fixed (p : Completion t) (u : Unused h) : (alt p u).val x = u.val := proposal_output ..
  have eq (u : Unused h) (p : Completion t) :
      (read (alt p u) = (b,rs)) ↔ u = y ∧ test p := by
    change ((alt p u).val x,_) = (b,rs) ↔ _
    rw [fixed p u,Prod.mk.injEq]
    constructor
    · rintro ⟨e,pathEq⟩
      have eu : u = y := Subtype.ext e
      subst u
      refine ⟨rfl,?_⟩
      simp only [test,List.length_ofFn]
      rw [←path_list]
      exact congrArg List.ofFn pathEq
    · rintro ⟨rfl,tail⟩
      refine ⟨rfl,?_⟩
      apply List.ofFn_injective
      rw [path_list]
      simpa only [test,List.length_ofFn] using tail
  have each : (𝔼 a : Unused h × Completion t, if read (alt a.2 a.1) = (b,rs) then (1:ℝ) else 0) =
      ((1:ℝ)/Fintype.card (Unused h)) * (𝔼 p : Completion t, if test p then (1:ℝ) else 0) := by
    rw [←univ_product_univ,expect_product]
    have iter (u : Unused h) : (𝔼 p : Completion t, if read (alt p u) = (b,rs) then (1:ℝ) else 0) =
        if u = y then (𝔼 p : Completion t, if test p then (1:ℝ) else 0) else 0 := by
      by_cases hu : u = y <;> simp [eq,hu]
    simp_rw [iter]
    rw [Fintype.expect_eq_sum_div_card,Finset.sum_ite_eq',ite_eq_left (mem_univ y)]
    ring
  apply le_trans _ (show _ ≤ _ from by
    refine le_of_eq (each.symm.trans ?_)
    exact expect_congr rfl fun a _ => by
      by_cases yes : read (alt a.2 a.1) = (b,rs) <;> simp [yes])
  rw [Fintype.card_prod,Fintype.card_fun,Fintype.card_fin,Nat.cast_mul,Nat.cast_pow,div_mul_eq_div_div,div_eq_mul_inv]
  have M : Fintype.card (Unused h) ≤ Fintype.card Block := Fintype.card_le_of_injective Subtype.val Subtype.val_injective
  have inv : (Fintype.card Block:ℝ)⁻¹ ≤ (Fintype.card (Unused h):ℝ)⁻¹ :=
    inv_anti₀ (Nat.cast_pos.mpr Fintype.card_pos) (Nat.cast_le.mpr M)
  simp only [one_div]
  apply mul_le_mul inv _ (by positivity) (by positivity)
  simpa only [List.length_ofFn,alt,test,one_div] using
    proposal_walk_mass h t sub x old seen fresh free y (List.ofFn rs) ref (by simpa using room) (clean _ goodB)

open Finset in
private theorem iid_dirty {S : Type} [Fintype S] [Nonempty S] [DecidableEq S] (guard : Finset S) (n : ℕ) :
    (𝔼 f : Fin (n+1) → S, if Function.Injective f ∧ (∀ i, f i ∉ guard) then (0:ℝ) else 1) ≤
      (((n+1)*guard.card + (n+1)^2 : ℕ) : ℝ)/Fintype.card S := by
  let fail (f : Fin (n+1) → S) : ℝ := if Function.Injective f ∧ (∀ i, f i ∉ guard) then 0 else 1
  let hit (i : Fin (n+1)) (f : Fin (n+1) → S) : ℝ := if f i ∈ guard then 1 else 0
  let same (i j : Fin (n+1)) (f : Fin (n+1) → S) : ℝ := if i ≠ j ∧ f i = f j then 1 else 0
  have one (z : S) : (𝔼 a : S, if a = z then (1:ℝ) else 0) = 1/Fintype.card S := by
    rw [Fintype.expect_eq_sum_div_card]
    simp
  have hitRate (i : Fin (n+1)) : (𝔼 f, hit i f) = (guard.card : ℝ)/Fintype.card S := by
    rw [←Fintype.expect_equiv (Fin.insertNthEquiv (fun _ => S) i) _ _ (fun _ => rfl),
      ←univ_product_univ,expect_product]
    simp only [hit,Fin.insertNthEquiv,Equiv.coe_fn_mk,Fin.insertNth_apply_same,Fintype.expect_const]
    rw [Fintype.expect_eq_sum_div_card,sum_boole]
    simp
  have sameRate (i j : Fin (n+1)) : (𝔼 f, same i j f) ≤ (1:ℝ)/Fintype.card S := by
    by_cases ij : i = j
    · simp [same,ij]
    obtain ⟨v,rfl⟩ := Fin.exists_succAbove_eq (Ne.symm ij)
    rw [←Fintype.expect_equiv (Fin.insertNthEquiv (fun _ => S) i) _ _ (fun _ => rfl),
      ←univ_product_univ,expect_product]
    rw [expect_comm]
    simp only [same,Fin.insertNthEquiv,Equiv.coe_fn_mk,Fin.insertNth_apply_same,Fin.insertNth_apply_succAbove]
    have inner (g : Fin n → S) : (𝔼 a : S, if i ≠ i.succAbove v ∧ a = g v then (1:ℝ) else 0) = 1/Fintype.card S := by
      calc
        _ = (𝔼 a : S, if a = g v then (1:ℝ) else 0) :=
          expect_congr rfl fun a _ => by by_cases ev : a = g v <;> simp [ev,ij]
        _ = _ := one _
    simp only [inner,Fintype.expect_const,le_refl]
  have covers (f : Fin (n+1) → S) : fail f ≤ (∑ i, hit i f) + (∑ i, ∑ j, same i j f) := by
    have hit0 (i) : 0 ≤ hit i f := by dsimp [hit]; split <;> norm_num
    have same0 (i j) : 0 ≤ same i j f := by dsimp [same]; split <;> norm_num
    dsimp only [fail]
    split
    · exact add_nonneg (sum_nonneg fun i _ => hit0 i) (sum_nonneg fun i _ => sum_nonneg fun j _ => same0 i j)
    next bad =>
      by_cases ok : ∀ i, f i ∉ guard
      · have ni : ¬ Function.Injective f := fun inj => bad ⟨inj,ok⟩
        unfold Function.Injective at ni
        push Not at ni
        obtain ⟨i,j,eq,ne⟩ := ni
        have ij : same i j f = 1 := by simp [same,ne,eq]
        rw [←ij]
        exact ((single_le_sum (fun j _ => same0 i j) (mem_univ j)).trans
          (single_le_sum (fun i _ => sum_nonneg fun j _ => same0 i j) (mem_univ i))).trans
          (le_add_of_nonneg_left (sum_nonneg fun i _ => hit0 i))
      · push Not at ok
        obtain ⟨i,hi⟩ := ok
        have hi' : hit i f = 1 := by simp [hit,hi]
        rw [←hi']
        exact (single_le_sum (fun i _ => hit0 i) (mem_univ i)).trans
          (le_add_of_nonneg_right (sum_nonneg fun i _ => sum_nonneg fun j _ => same0 i j))
  apply le_trans (expect_le_expect fun f _ => covers f)
  rw [expect_add_distrib,expect_sum_comm,expect_sum_comm]
  simp_rw [expect_sum_comm _ univ (fun f j => same _ j f),hitRate]
  apply le_trans (add_le_add le_rfl (sum_le_sum fun i _ => sum_le_sum fun j _ => sameRate i j))
  simp only [sum_const,card_univ,Fintype.card_fin,nsmul_eq_mul,Nat.cast_add,Nat.cast_mul,Nat.cast_pow]
  ring_nf
  exact le_rfl

open Finset CheckpointInitialWalk in
attribute [local irreducible] Params.v1Modulus proposal in
set_option maxRecDepth 8192 in
set_option maxHeartbeats 500000 in
theorem proposal_six_rate (h t : Hist Block) (sub : ∀ e ∈ h, e ∈ t) (x old : Block) (seen : (x,old) ∈ t)
    (fresh : x ∉ h.map Prod.fst) (free : Nonempty (Unused h)) (ref : Completion t)
    (room : 5 ≤ Fintype.card Block - (dom t).card)
    (score : Rates → ℝ) (nonneg : ∀ b, 0 ≤ score b) (unit : ∀ b, score b ≤ 1) :
    let alt := fun (p : Completion t) (y : Unused h) => proposal blockCodec h fresh free ⟨p.val,fun e he => p.property e (sub e he)⟩ y
    (𝔼 y : Unused h, 𝔼 p : Completion t, score (rates (alt p y).val x)) ≤
      (𝔼 b : Rates, score b) + ((12*t.length+42 : ℕ) : ℝ)/Fintype.card Block := by
  intro alt
  let _ : Nonempty Block := ⟨x⟩
  let guard := ((t.map Prod.fst).toFinset ∪ (t.map Prod.snd).toFinset) ∪ { (anchor blockCodec h free).val }
  let cons := Fin.consEquiv (fun _ : Fin 6 => Block)
  let good (b : Block × (Fin 5 → Block)) : Prop := Function.Injective (cons b) ∧ ∀ i, cons b i ∉ guard
  let stat (b : Block × (Fin 5 → Block)) : ℝ := score fun i => (cons b i).1
  have input {z : Block} (bad : z ∉ guard) : z ∉ t.map Prod.fst := fun hz =>
    bad (by simp [guard,hz])
  have output {z : Block} (bad : z ∉ guard) : z ∉ t.map Prod.snd := fun hz =>
    bad (by simp [guard,hz])
  have unused (b) (hb : good b) : b.1 ∉ h.map Prod.snd := by
    intro put
    obtain ⟨e,he,eq⟩ := List.mem_map.mp put
    exact output (show b.1 ∉ guard from hb.2 0) (List.mem_map.mpr ⟨e,sub e he,eq⟩)
  have clean (b) (hb : good b) :
      Fresh (t.map fun e => (e.1,proposalRelabel h free old ⟨b.1,unused b hb⟩ e.2)) b.1 (List.ofFn b.2) := by
    have avoids : b.1 ∉ guard := hb.2 0
    apply fresh_of_distinct
    · simpa only [List.map_map,Function.comp_def] using input avoids
    · apply List.nodup_ofFn_ofInjective
      intro i j eq
      exact Fin.succ_injective _ (hb.1 (show cons b i.succ = cons b j.succ from eq))
    · intro atHead
      obtain ⟨i,eq⟩ := List.mem_ofFn.mp atHead
      exact Fin.succ_ne_zero i (hb.1 (show cons b i.succ = cons b 0 from eq))
    · intro z hz
      obtain ⟨i,rfl⟩ := List.mem_ofFn.mp hz
      have outside : b.2 i ∉ guard := hb.2 i.succ
      refine ⟨by simpa only [List.map_map,Function.comp_def] using input outside,?_⟩
      have oldNe : b.2 i ≠ old := fun eq => outside (by rw [eq]; simp [guard,List.mem_map.mpr ⟨(x,old),seen,rfl⟩])
      have anchorNe : b.2 i ≠ (anchor blockCodec h free).val := fun eq => outside (by simp [guard,eq])
      have headNe : b.2 i ≠ b.1 := fun eq => Fin.succ_ne_zero i (hb.1 (show cons b i.succ = cons b 0 from eq))
      intro clash
      simp only [List.map_map,Function.comp_def] at clash
      obtain ⟨e,he,eq⟩ := List.mem_map.mp clash
      have fix : proposalRelabel h free old ⟨b.1,unused b hb⟩ (b.2 i) = b.2 i := by
        simp only [proposalRelabel,Equiv.trans_apply,Equiv.swap_apply_of_ne_of_ne oldNe anchorNe,
          Equiv.swap_apply_of_ne_of_ne anchorNe headNe]
      have same := (proposalRelabel h free old ⟨b.1,unused b hb⟩).injective (eq.trans fix.symm)
      exact output outside (List.mem_map.mpr ⟨e,he,same⟩)
  have read (q : Completion h) :
      stat (q.val x,fun i : Fin 5 => path (n := 5) q.val (q.val x) i) = score (rates q.val x) := by
    apply congrArg score
    funext i
    refine Fin.cases ?_ (fun j => ?_) i
    · rfl
    · rfl
  have joint := proposal_six_mean h t sub x old seen fresh free ref room stat (fun b => nonneg _) (fun b => unit _) good unused clean
  simp only [read] at joint
  apply joint.trans (add_le_add ?_ ?_)
  · rw [Fintype.expect_equiv cons stat (fun f => score fun i => (f i).1) (fun _ => rfl)]
    let e : (Fin 6 → Block) ≃ Rates × Profile := {
      toFun := fun f => (fun i => (f i).1,fun i => (f i).2)
      invFun := fun z i => (z.1 i,z.2 i)
      left_inv := fun _ => rfl
      right_inv := fun _ => rfl }
    rw [Fintype.expect_equiv e (fun f => score fun i => (f i).1) (fun z => score z.1) (fun _ => rfl),
      ←univ_product_univ,expect_product]
    simp only [Fintype.expect_const,le_refl]
  · apply le_trans (Fintype.expect_equiv cons (fun b => @ite ℝ (good b) (Classical.propDecidable _) 0 1)
      (fun f => if Function.Injective f ∧ (∀ i, f i ∉ guard) then (0:ℝ) else 1)
      (fun b => by by_cases hb : good b <;> simp_all [good])).le
    apply (iid_dirty guard 5).trans
    have domSize : (t.map Prod.fst).toFinset.card ≤ t.length := by simpa using (t.map Prod.fst).toFinset_card_le
    have ranSize : (t.map Prod.snd).toFinset.card ≤ t.length := by simpa using (t.map Prod.snd).toFinset_card_le
    have guardSize := (card_union_le _ _ : guard.card ≤ ((t.map Prod.fst).toFinset ∪ (t.map Prod.snd).toFinset).card + _)
    have both := card_union_le (t.map Prod.fst).toFinset (t.map Prod.snd).toFinset
    rw [card_singleton] at guardSize
    change guard.card ≤ ((t.map Prod.fst).toFinset ∪ (t.map Prod.snd).toFinset).card + 1 at guardSize
    apply div_le_div_of_nonneg_right _ (Nat.cast_nonneg _)
    exact_mod_cast (show (5+1)*guard.card + (5+1)^2 ≤ 12*t.length+42 by omega)

end

end ProtogaLattice.Exec.IVC.CheckpointFirstSumcheck
