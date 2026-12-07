import ProtogaLattice.Proofs.History.Checkpoint.Replay.DeciderLine
import ProtogaLattice.Proofs.History.Checkpoint.Replay.Round.PrefixMatch

/-! # Physical rows through the terminal stacking query -/

namespace ProtogaLattice.Exec.IVC.CheckpointTerminalSigma
open CheckpointOriginalStack LaneCost Protocols.IVC CheckpointDeciderLine CheckpointOriginalInitial HistoryAddressPrefixes
  CheckpointPermutation CheckpointRoundOrder CheckpointInitialBlock AdaptiveFoldGame.HistoryFoldCollision
open scoped Classical BigOperators
attribute [local instance] Circuit.fact_nonSquare_v1
attribute [local irreducible] Params.v1Modulus Kind14RetryProgram.keyWords CheckpointTargetCheck.digest

noncomputable def ops (k : KeyInput) (f : FoldClaim k.lane.types) (p : Equiv.Perm Block) : Transcript :=
  beforeClaims k f p ++ [absorb "sum/claims" f.proof.claimBytes]

noncomputable def calls (k : KeyInput) (f : FoldClaim k.lane.types) (p : Equiv.Perm Block) :=
  RoK.Duplex.run (r := Duplex.rate) (Duplex.rootOf (tag k.app (List.ofFn k.seed))) ((ops k f p).map Duplex.opOf)

theorem rows (k : KeyInput) (f g : FoldClaim k.lane.types) (p q : Equiv.Perm Block)
    (st : fileStatement k.app (List.ofFn k.seed) f = fileStatement k.app (List.ofFn k.seed) g)
    (saved : f.witness = g.witness) (same : ops k f p = ops k g q)
    (kept : ∀ e ∈ (calls k f p).trace p, q e.1 = e.2) :
    candidateRow k f p = candidateRow k g q := by
  let t := tag k.app (List.ofFn k.seed)
  have prev (tr : Transcript) (n : ℕ) (inc : tr <+: ops k f p) :
      Duplex.oracle ⟨p⟩ t tr n = Duplex.oracle ⟨q⟩ t tr n :=
    (CheckpointBlockPrior.earlier_reply t tr _ inc p q kept n).symm
  have claims : beforeClaims k f p = beforeClaims k g q := by simpa [ops] using congrArg List.dropLast same
  have stack : stackingPrefix k f p = stackingPrefix k g q := by simpa [beforeClaims] using claims
  have cb : f.proof.claimBytes = g.proof.claimBytes := by simpa [ops,claims,absorb] using same
  have sz : (statementOps k f p).length = (statementOps k g q).length := by
    unfold statementOps statement laneStatementTranscript laneStatementAbsorbs
    split <;> rfl
  have start : statementOps k f p = statementOps k g q := by
    have cut := congrArg (List.take (statementOps k f p).length) stack
    simp only [stackingPrefix,List.append_assoc] at cut
    rw [List.take_left,sz,List.take_left] at cut
    exact cut
  have ms : f.proof.roundBytes = g.proof.roundBytes := by
    have rounds := congrArg List.dropLast stack
    simp only [stackingPrefix,List.dropLast_append_cons,List.dropLast_singleton,List.append_nil,start,List.append_right_inj] at rounds
    change CheckpointRound.extend [reqα,reqβ,reqγ] f.proof.roundBytes =
      CheckpointRound.extend [reqα,reqβ,reqγ] g.proof.roundBytes at rounds
    simpa only [CheckpointRound.messages,List.append_right_inj] using congrArg HistoryCheckpointBytes.absorbed rounds
  have run : f.running = g.running := congrArg (fun s => s.acc) st
  have sq := congrArg (fun bs => (bs.take 1024,bs.drop 1024)) cb
  have recover (u : FoldClaim k.lane.types) : (u.proof.claimBytes.take 1024,u.proof.claimBytes.drop 1024) =
      (RqC.encodeVec u.proof.Y1,RqC.encodeVec u.proof.Y0) := by
    rw [StackProof.claimBytes,← show (RqC.encodeVec u.proof.Y1).length = 1024 from RqC.length_encodeVec _,List.take_left,List.drop_left]
  change (_,_) = (_,_) at sq
  rw [recover,recover] at sq
  have y1 := CheckpointRingCausal.vec_inj (congrArg Prod.fst sq)
  have y0 := CheckpointRingCausal.vec_inj (congrArg Prod.snd sq)
  have beta (u : FoldClaim k.lane.types) (v : Equiv.Perm Block) : (verifierChallenges k u v).βlo =
      sampleEs Params.v1Modulus 2 6 (Duplex.oracle ⟨v⟩ t (statementOps k u v ++ [reqα,reqβ]) 96) := by
    simp only [verifierChallenges,laneChallenges,LaneReplyFork.withOracle_reads,Transcript.squeeze,statementOps,
      statement,reqα,reqβ,squeeze,List.append_assoc]; rfl
  have beq : (verifierChallenges k f p).βlo = (verifierChallenges k g q).βlo := by
    rw [beta,beta,←start]
    apply congrArg
    apply prev
    refine ⟨reqγ :: (f.proof.roundBytes.flatMap roundOps ++ [absorb "sum/values" f.proof.valueBytes,squeeze "sum/lambda" kindE 3,absorb "sum/claims" f.proof.claimBytes]),?_⟩
    simp [ops,beforeClaims,stackingPrefix,roundSuffix,List.append_assoc]
  have rho (u : FoldClaim k.lane.types) (v : Equiv.Perm Block) (j : Fin 25) : (verifierChallenges k u v).ρ j =
      sampleE Params.v1Modulus 2 (Duplex.oracle ⟨v⟩ t (CheckpointRound.extend (statementOps k u v ++ [reqα,reqβ,reqγ])
        (u.proof.roundBytes.take (j.val+1))) 16) := by
    simp only [verifierChallenges,laneChallenges,LaneReplyFork.withOracle_reads,Transcript.squeeze]
    apply CheckpointRound.sample_at
    simp [StackProof.roundBytes]
  have req : (verifierChallenges k f p).ρ = (verifierChallenges k g q).ρ := by
    funext j
    rw [rho,rho,←ms,←start]
    apply congrArg
    apply prev
    refine ⟨(f.proof.roundBytes.drop (j.val+1)).flatMap roundOps ++ [absorb "sum/values" f.proof.valueBytes,
      squeeze "sum/lambda" kindE 3,absorb "sum/claims" f.proof.claimBytes],?_⟩
    simp only [CheckpointRound.extend,ops,beforeClaims,stackingPrefix,roundSuffix,List.flatMap_def,List.append_assoc,List.cons_append,List.nil_append]
    congr 2
    rw [←List.append_assoc,←List.flatten_append,←List.map_append,List.take_append_drop]
  have lam (u : FoldClaim k.lane.types) (v : Equiv.Perm Block) : (verifierChallenges k u v).lam =
      sampleEs Params.v1Modulus 2 3 (Duplex.oracle ⟨v⟩ t (beforeClaims k u v) 48) := by
    simp only [verifierChallenges,laneChallenges,LaneReplyFork.withOracle_reads,Transcript.squeeze,rounds_end,
      beforeClaims,stackingPrefix,statementOps,statement,roundSuffix,reqα,reqβ,reqγ,Transcript.absorb,squeeze,absorb,
      List.flatMap_def,List.append_assoc]
    rfl
  have leq : (verifierChallenges k f p).lam = (verifierChallenges k g q).lam := by
    rw [lam,lam,←claims]
    exact congrArg _ (prev _ _ (List.prefix_append ..))
  funext side i
  simp only [candidateRow,run,saved,y1,y0,beq,req,leq]
open CheckpointFileSchedule in
theorem aligned_ops (k : KeyInput) (f g : FoldClaim k.lane.types) (p q : Equiv.Perm Block)
    (hf : f.folds < 64) (hg : g.folds < 64) : List.Forall₂ Aligned (ops k f p) (ops k g q) := by
  apply List.rel_append
  · apply List.rel_append
    · simp only [stackingPrefix,List.append_assoc]
      exact List.rel_append (CheckpointRoundPrefixMatch.statement_paired k f g p q hf hg) (CheckpointAdaptiveStack.values_schedule k f g)
    · exact .cons (squeeze_aligned ..) .nil
  · exact .cons (absorb_aligned _ (append_encoded (vec_encoded _ _) (vec_encoded _ _))) .nil

open CheckpointFileSchedule in
theorem physical_rows (k : KeyInput) (f g : FoldClaim k.lane.types) (p q : Equiv.Perm Block)
    (hf : f.folds < 64) (hg : g.folds < 64)
    (st : fileStatement k.app (List.ofFn k.seed) f = fileStatement k.app (List.ofFn k.seed) g)
    (saved : f.witness = g.witness) (h : List (Block × Block))
    (unique : RoK.ChainsUnique {Duplex.rootOf (tag k.app (List.ofFn k.seed))} h)
    (left : ∀ e ∈ (calls k f p).trace p, e ∈ h) (right : ∀ e ∈ (calls k g q).trace q, e ∈ h)
    (addr : sigmaSite k f p = sigmaSite k g q)
    (agree : ∀ e ∈ (calls k f p).trace p, q e.1 = e.2) : candidateRow k f p = candidateRow k g q := by
  have physical (u : FoldClaim k.lane.types) (v : Equiv.Perm Block) :
      (Duplex.run ⟨v⟩ (tag k.app (List.ofFn k.seed)) (ops k u v)).1.block = sigmaSite k u v := by
    simp only [sigmaSite,CheckpointFinalBlock.input,CheckpointFinalBlock.absorbed,ops,Duplex.run_eq,List.map_append]
    rfl
  exact rows k f g p q st saved (CheckpointRoundPrefixMatch.aligned_at_address _ _ _ p q h unique (aligned_ops k f g p q hf hg) left right
    ((physical f p).trans (addr.trans (physical g q).symm))) agree

open CheckpointSetupProjection in
attribute [local irreducible] CheckpointComputeTrace.finalSuffix in
theorem through_query (k : KeyInput) (f : FoldClaim k.lane.types) (p : Equiv.Perm Block) :
    (calls k f p).trace p ++ [(sigmaSite k f p,p (sigmaSite k f p))] <+:
      foldTrace k f (CheckpointComputeTrace.finalSuffix k f) p := by
  let t := tag k.app (List.ofFn k.seed)
  let pre := ops k f p
  let squeezes := [squeeze "fold/sigma" kindC 1,squeeze "fold/delta" kindC 1]
  let late := [absorb "fold/F" (RqC.encodeVec f.proof.F),squeeze "fold/alpha" kindC 1,squeeze "fold/c" kindC 1]
  have full : statementOps k f p ++ CheckpointComputeTrace.finalSuffix k f = (pre ++ squeezes) ++ late := by
    simp [CheckpointComputeTrace.finalSuffix,pre,ops,beforeClaims,stackingPrefix,roundSuffix,reqα,reqβ,reqγ,
      blocks,squeezes,late,List.flatMap_def,List.append_assoc]
  let step := fun tr : Transcript => RoK.Duplex.run (r := Duplex.rate) (Duplex.rootOf t) (tr.map Duplex.opOf)
  have same : step pre = CheckpointFinalBlock.absorbProgram t (beforeClaims k f p) f.proof.claimBytes := by
    simp only [step,pre,ops,CheckpointFinalBlock.absorbProgram,List.map_append]; rfl
  have first : (step (pre ++ squeezes)).trace p = (calls k f p).trace p ++ [(sigmaSite k f p,p (sigmaSite k f p))] := by
    change (RoK.Duplex.run _ ((pre ++ squeezes).map Duplex.opOf)).trace p = _
    rw [List.map_append,RoK.Duplex.run,CheckpointBlockCoverage.fold_trace]
    change (step pre).trace p ++ _ = (step pre).trace p ++ _
    apply congrArg (List.append ((step pre).trace p))
    change ((squeezes.map Duplex.opOf).foldlM RoK.Duplex.step ((step pre).run p)).trace p = _
    rw [same]
    exact CheckpointOriginalOwner.tail_trace p t (beforeClaims k f p) f.proof.claimBytes
  change _ <+: (RoK.Duplex.run (r := Duplex.rate) (Duplex.rootOf t)
    ((statementOps k f p ++ CheckpointComputeTrace.finalSuffix k f).map Duplex.opOf)).trace p
  rw [←first,full,List.map_append,RoK.Duplex.run,CheckpointBlockCoverage.fold_trace]
  exact List.prefix_append ..

end ProtogaLattice.Exec.IVC.CheckpointTerminalSigma
