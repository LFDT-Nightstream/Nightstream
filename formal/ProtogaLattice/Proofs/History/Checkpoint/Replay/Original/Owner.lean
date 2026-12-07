import ProtogaLattice.Proofs.History.Checkpoint.Replay.Original.Unread
import ProtogaLattice.Proofs.History.Checkpoint.Replay.Preset.Retry

/-! # Locating the original final challenge in the producer’s own query trace -/

namespace ProtogaLattice.Exec.IVC.CheckpointOriginalOwner
open CheckpointPermutation CheckpointPresetReturn CheckpointChainOrigin RoK PermQuery
theorem fresh_append (h : History) (a b : Trace) :
    newForward h (a ++ b) = newForward h a ++ newForward (known h a) b := by
  induction a generalizing h with
  | nil => rfl
  | cons e a ih =>
    obtain ⟨t,u⟩ := e
    cases t <;> simp only [List.cons_append,newForward,known,ih] <;> first | rfl | split <;> rfl
theorem owned_prefix (h : History) (a b : Trace) (xs : History) (e : Block × Block)
    (ordered : (xs++[e]).Sublist (newForward h (a++b))) (knownAtSubmission : e.1 ∈ (known h a).map Prod.fst) :
    (xs++[e]).Sublist (newForward h a) := by
  rw [fresh_append] at ordered
  obtain ⟨front,back,eq,sub,tail⟩ := List.sublist_append_iff.mp ordered
  by_cases empty : back = []
  · subst back; rw [eq,List.append_nil]; exact sub
  · let y := back.getLast empty
    have backEq : back = back.dropLast ++ [y] := (List.dropLast_append_getLast empty).symm
    have same : e = y := by simpa using congrArg List.getLast? (eq.trans (congrArg (front ++ ·) backEq))
    exact False.elim ((CheckpointPresetRetry.new_fresh _ _ _ _ (tail.subset (List.getLast_mem empty))) (by change y.1 ∈ _; rw [←same]; exact knownAtSubmission))

open Math Protocols.IVC AdaptiveFoldGame LaneCost Kind14History CheckpointPermutation
  CheckpointFinalBlock CheckpointOriginalFoldTrace CheckpointOriginalChallenge CheckpointTargetCheck
  HistoryFoldCollision CheckpointSetupProjection
private theorem squeeze_trace (p : Equiv.Perm Block) (a : Duplex.State Params.v1Modulus × List F)
    (full : a.1.squeezePos = Fin.last 12) :
    (([RoK.SpongeOp.squeeze 5, .squeeze 5].foldlM RoK.Duplex.step a).trace p) =
      [(a.1.block,p a.1.block)] := by
  have one := congrArg (fun comp => RoK.OracleComp.trace comp p) (one_call a.1)
  have state : {a.1 with squeezePos := Fin.last 12} = a.1 := by rw [←full]
  change ((RoK.Duplex.squeeze {a.1 with squeezePos := Fin.last 12} 5 >>= _).trace p) = _ at one
  rw [state] at one
  simp only [RoK.OracleComp.bind_eq,RoK.OracleComp.trace_bind,RoK.OracleComp.trace_map,RoK.OracleComp.trace_ask] at one
  simp only [List.foldlM_cons,List.foldlM_nil,RoK.Duplex.step,RoK.OracleComp.bind_eq,RoK.OracleComp.trace_bind,
    RoK.OracleComp.trace_map,RoK.OracleComp.run_map]
  exact one

theorem tail_trace (p : Equiv.Perm Block) (pp : F × F) (before : Transcript) (payload : List UInt8) :
    let a := (absorbProgram pp before payload).run p
    let x := CheckpointFinalBlock.input p pp before payload
    (([HistoryAddressPrefixes.squeeze "fold/alpha" kindC 1,LaneFinalFork.request].map Duplex.opOf).foldlM
      RoK.Duplex.step a).trace p = [(x,p x)] := by
  intro a x
  have run : a = absorbed p pp before payload := (Duplex.run_eq ..).symm
  have full : a.1.squeezePos = Fin.last 12 := by
    rw [run]
    simp [absorbed,Duplex.run,List.foldl_append,Duplex.step,Duplex.opOf,HistoryAddressPrefixes.absorb,RoK.Duplex.step,RoK.Duplex.absorb]
    rfl
  have words := (by decide +kernel : Duplex.requested (kindC :: wordBytes 4 1) = 5)
  have ops : [HistoryAddressPrefixes.squeeze "fold/alpha" kindC 1,LaneFinalFork.request].map
      (Duplex.opOf (q := Params.v1Modulus)) = [.squeeze 5,.squeeze 5] := by
    simp [HistoryAddressPrefixes.squeeze,LaneFinalFork.request,Duplex.opOf,words]
  rw [ops,←show a.1.block = x from congrArg (fun b => b.1.block) run]
  exact squeeze_trace p a full

attribute [local irreducible] Params.v1Modulus laneStatementTranscript Kind14RetryProgram.keyWords digest RoK.Duplex.run CheckpointComputeTrace.finalSuffix
noncomputable def beforeCalls (k : KeyInput) (f : FoldClaim k.lane.types) (p : Equiv.Perm Block) :=
  absorbProgram (tag k.app (List.ofFn k.seed)) (pre k f p) (RqC.encodeVec f.proof.F)

set_option maxRecDepth 8192 in
theorem final_trace_parts (k : KeyInput) (f : FoldClaim k.lane.types) (p : Equiv.Perm Block) :
    foldTrace k f (CheckpointComputeTrace.finalSuffix k f) p =
      (beforeCalls k f p).trace p ++ [(site k f p,p (site k f p))] ∧
    ∃ a, ((beforeCalls k f p).trace p).head? = some (a,p a) := by
  let seed := List.ofFn k.seed
  let st := {fileStatement k.app seed f with pp := Duplex.bytesOfElems (List.ofFn ((Kind14RetryProgram.keyWords k).run p))}
  let X := {k.lane.xof with digest := fun (_ : FramedStateHash.Running) => Duplex.bytesOfElems ((digest f.running).run p)}
  let payload := RqC.encodeVec f.proof.F
  let ops := pre k f p ++ [HistoryAddressPrefixes.absorb "fold/F" payload]
  have trace := final_transcript k f p
  constructor
  · unfold foldTrace
    change ((RoK.Duplex.run (r := 12) (Duplex.rootOf (tag k.app seed))
        ((laneStatementTranscript X.digest st ++ CheckpointComputeTrace.finalSuffix k f).map Duplex.opOf)).trace p) = ((beforeCalls k f p).trace p) ++ [(site k f p,p (site k f p))]
    rw [trace,List.map_append,RoK.Duplex.run,CheckpointBlockCoverage.fold_trace]
    unfold beforeCalls absorbProgram RoK.Duplex.run
    apply congrArg (List.append _)
    simpa only [site,absorbProgram,RoK.Duplex.run] using tail_trace p (tag k.app seed) (pre k f p) payload
  · let tail := CheckpointRoundOrder.roundSuffix k f ++
      [HistoryAddressPrefixes.absorb "sum/values" f.proof.valueBytes,HistoryAddressPrefixes.squeeze "sum/lambda" kindE 3,
       HistoryAddressPrefixes.absorb "sum/claims" f.proof.claimBytes,HistoryAddressPrefixes.squeeze "fold/sigma" kindC 1,
       HistoryAddressPrefixes.squeeze "fold/delta" kindC 1,HistoryAddressPrefixes.absorb "fold/F" payload]
    have endOps : CheckpointComputeTrace.finalSuffix k f =
        tail ++ [HistoryAddressPrefixes.squeeze "fold/alpha" kindC 1,LaneFinalFork.request] := by
      simp [tail,CheckpointComputeTrace.finalSuffix,HistoryAddressPrefixes.blocks, List.append_assoc,
        LaneFinalFork.request,HistoryAddressPrefixes.squeeze,CheckpointRoundOrder.roundSuffix,CheckpointInitialBlock.reqα,CheckpointInitialBlock.reqβ,CheckpointInitialBlock.reqγ,payload,List.flatMap_def]
    have same : laneStatementTranscript X.digest st ++ tail = ops := by
      apply List.append_cancel_right (bs := [HistoryAddressPrefixes.squeeze "fold/alpha" kindC 1,LaneFinalFork.request])
      rw [List.append_assoc,←endOps,trace]
    obtain ⟨a,head,_⟩ := CheckpointSetupAddress.physical_first (fileStatement k.app seed f)
      ((Kind14RetryProgram.keyWords k).run p) ((digest f.running).run p) (by rw [CheckpointTargetTrace.terminal_words]; rfl)
      (Exec.Duplex.rootOf (tag k.app seed)) p tail
    refine ⟨a,?_⟩
    change ((RoK.Duplex.run (r := 12) (Duplex.rootOf (tag k.app seed)) (ops.map Duplex.opOf)).trace p).head? = _
    rw [←same]
    exact head

set_option maxRecDepth 8192 in
theorem final_trace (k : KeyInput) (f : FoldClaim k.lane.types) (p : Equiv.Perm Block) :
    ∃ prior, foldTrace k f (CheckpointComputeTrace.finalSuffix k f) p =
      prior ++ [(site k f p,p (site k f p))] :=
  ⟨_,(final_trace_parts k f p).1⟩

open CheckpointFullOutput Finset
open scoped BigOperators Classical

def Missing (h : History) (z : Seed) (A : Producer) (allowance : ℕ) (p : Equiv.Perm Block) : Prop :=
  let bs := A.run (answer p)
  (CheckpointOriginalFoldTrace.inspect z bs allowance).run p = true ∧
    ∃ (s : Submission) (c : Claim (s.key z).lane.types (s.key z).lane.types.RunningWitness)
      (proof : FinalProof (s.key z).lane.types (s.key z).lane.types.RunningWitness),
      Kind14Arguments.decode bs = some s ∧ s.read z = some c ∧ c.proof = some proof ∧ proof.fresh.1 ≠ 0 ∧
      let k := s.key z
      let f := CheckpointOriginalFoldTrace.input k c.steps proof
      ¬ ((foldTrace k f (CheckpointComputeTrace.finalSuffix k f) p).Sublist (newForward h (A.trace (answer p))) ∧
        ∃ checkpoint, (SelectedCheckpoint.inspect (site k f p) A h).run (answer p) = .found checkpoint)

attribute [local irreducible] foldTrace site CheckpointOriginalFoldTrace.input
  SelectedCheckpoint.inspect CheckpointOriginalFoldTrace.inspect newForward known
set_option maxRecDepth 8192 in
theorem missing_cases (h : History) (z : Seed) (A : Producer) (allowance : ℕ) (p : Equiv.Perm Block)
    (miss : Missing h z A allowance p) :
    Unordered h z A allowance p ∨
      CheckpointOriginalUnread.Unread z (A.run (answer p)) allowance (known h (A.trace (answer p))) p := by
  obtain ⟨yes,s,c,proof,decoded,read,has,nonzero,absent⟩ := miss
  let k := s.key z
  let f := CheckpointOriginalFoldTrace.input k c.steps proof
  let x := site k f p
  let tr := A.trace (answer p)
  by_cases fresh : x ∉ (known h tr).map Prod.fst
  · exact .inr ⟨yes,s,c,proof,decoded,read,has,nonzero,fresh⟩
  left
  refine ⟨yes,s,c,proof,decoded,read,has,?_⟩
  change ¬ (foldTrace k f (CheckpointComputeTrace.finalSuffix k f) p).Sublist (newForward h ((program z A allowance).trace (answer p)))
  intro ordered
  obtain ⟨prior,eq⟩ := final_trace k f p
  rw [eq,program,OracleComp.trace_bind] at ordered
  have before := owned_prefix h tr _ prior (x,p x) ordered (not_not.mp fresh)
  apply absent
  exact ⟨by rw [eq]; exact before,CheckpointPresetRetry.found_of_new h A p x (p x)
    (before.subset (List.mem_append_right _ (.head [])))⟩

attribute [local irreducible] Missing Unordered CheckpointOriginalUnread.Unread CheckpointOriginalUnread.atomCost
set_option maxRecDepth 8192 in
theorem rate (h : History) (ref : Completion h) (A : Seed → Producer) (queries allowance : ℕ)
    (budget : ∀ z, (A z).QueryBound queries) (room : h.length + queries + (allowance+1) < Params.v1Modulus^16) :
    let n := queries+allowance
    let P := (dom h).card
    let M := Fintype.card Block
    (𝔼 z : Seed, 𝔼 p : Completion h, if Missing h z (A z) allowance p.val then (1:ℝ) else 0) ≤
      (((P : ℚ)/2^256 + (permEscapeSum (fun i => (2*i+1+Params.v1Modulus^2)*Params.v1Modulus^12) M P n +
        permEscapeSum (fun _ => P*Params.v1Modulus^12) M P n) : ℚ) : ℝ) +
      (allowance+1 : ℕ) * CheckpointOriginalUnread.atomCost (h.length+queries+(allowance+1)) := by
  intro n P M
  let order z := 𝔼 p : Completion h, if Unordered h z (A z) allowance p.val then (1:ℝ) else 0
  have per (z : Seed) : (𝔼 p : Completion h, if Missing h z (A z) allowance p.val then (1:ℝ) else 0) ≤
      order z + (allowance+1 : ℕ) * CheckpointOriginalUnread.atomCost (h.length+queries+(allowance+1)) := by
    apply le_trans _ (add_le_add (le_refl (order z)) (CheckpointOriginalUnread.producer_unread z _ queries allowance (budget z) h ref room))
    dsimp only [order]
    rw [←expect_add_distrib]
    apply expect_le_expect
    intro p _
    by_cases fail : Missing h z (A z) allowance p.val
    · obtain unord | unread := missing_cases h z (A z) allowance p.val fail
      · rw [ite_eq_left unord]; split_ifs <;> norm_num
      · rw [ite_eq_left unread]; split_ifs <;> norm_num
    · rw [ite_eq_right fail]; split_ifs <;> norm_num
  apply (expect_le_expect (s := univ) (fun z _ => per z)).trans
  rw [expect_add_distrib,Fintype.expect_const]
  apply add_le_add _ (le_refl _)
  simp only [order,CheckpointPresetRetry.mass_indicator]
  have count := (Rat.cast_le (K := ℝ)).mpr (order_rate h ref.val ref.property A queries allowance budget)
  rw [Fintype.expect_eq_sum_div_card] at count ⊢
  push_cast at count ⊢
  exact count

end ProtogaLattice.Exec.IVC.CheckpointOriginalOwner
