import ProtogaLattice.Proofs.Compression.Akita.Physical.Terminal
import ProtogaLattice.Proofs.Compression.Akita.Physical.BatchRoots

/-! # Permutation output targets for false norms on the terminal trace
Akita d50f700, `stages/{physical_l2_norm,stage2}.rs` and `akita-sumcheck/src/proof_stream.rs`. -/

namespace ProtogaLattice.Exec.IVC.Lane.AkitaPhysicalRoundRoots
open Compression.Lib CompressedArgument AkitaSumcheckWire AkitaExtensionPermutation AkitaTerminalPoolGrinding
attribute [local instance] Circuit.fact_nonSquare_v1
attribute [local irreducible] targets AkitaSuccessor.alphaAt AkitaRingSwitch.workPasses

theorem replayed_target (f : Format) (first : Bool) (state : Array UInt64) (raw : List UInt8)
    (last : Array UInt64) (tail : List UInt8) (pre : List (Round f)) (r : Round f) (post : List (Round f))
    (chain : Replayed f first state raw (pre ++ r :: post) last tail)
    (roots : Finset E) (hit : r.challenge ∈ roots) : stateBytes r.state ∈ targets f.workBits roots := by
  induction pre generalizing first state raw with
  | nil =>
    obtain ⟨_,_,computed,work,decoded⟩ := (readRound_iff ..).mp chain.1
    have width : r.state.size = 25 := computed ▸ AkitaTerminalAbsorption.output_size _
    exact (target_native r.state width f.workBits roots).mpr ⟨work,r.challenge,hit,decoded⟩
  | cons h pre ih => exact ih false h.state h.remaining chain.2

open AkitaStageTwoReplay AkitaStageTwoRounds in
theorem cubic_site (honest : List E → Polynomial E) (rs : List AkitaStageTwoReplay.Round) (previous : List E) (claim : E)
    (hit : Collision honest (rs.map fun r => (r.body,r.challenge)) previous claim) :
    ∃ pre r post, rs = pre ++ r :: post ∧ r.challenge ∈ zeros (coeffPoly (AkitaStageTwoRounds.coefficients
      (finish (pre.map fun s => (s.body,s.challenge)) claim) r.body) - honest (previous ++ pre.map (·.challenge))) := by
  induction rs generalizing previous claim with
  | nil => exact False.elim hit
  | cons h rs ih =>
    rcases hit with now | later
    · exact ⟨[],h,rs,rfl,by simpa [finish] using now⟩
    · obtain ⟨pre,r,post,split,root⟩ := ih _ _ later
      exact ⟨h :: pre,r,post,by rw [split]; rfl,by simpa [finish,List.append_assoc] using root⟩

open AkitaPhysicalSumcheck AkitaPhysicalTerminal AkitaTerminalPhysicalRange

noncomputable def mergePick (t : Tables) (leaf : Leaf) (norm : E) : Pick :=
  ⟨.batching,batchRoots t leaf.point 8 leaf.gamma leaf.input norm,zeros_card_le_of_natDegree_le (linePoly_natDegree ..)⟩

noncomputable def fusedPick (t : Tables) (leaf : Leaf) (merge : E) (pre : List WireRound) (claim : E)
    (r : WireRound) (fits : pre.length < leaf.point.length) : Pick :=
  ⟨.fused,roundRoots t leaf 8 merge (pre.map (·.challenge)) (pre.foldl advance claim) r.body,
    round_card _ _ _ _ _ _ _ (by simpa using fits)⟩

noncomputable def cubicRoots (tabs : AkitaStageTwoRelation.Tables E) (p : List E) (beta : E)
    (pre : List AkitaStageTwoReplay.Round) (claim : E) (r : AkitaStageTwoReplay.Round) : Finset E :=
  zeros (coeffPoly (AkitaStageTwoRounds.coefficients
    (AkitaStageTwoRounds.finish (pre.map fun s => (s.body,s.challenge)) claim) r.body) -
      AkitaStageTwoRelation.rounds tabs p beta (pre.map (·.challenge)))

noncomputable def cubicPick (tabs : AkitaStageTwoRelation.Tables E) (p : List E) (beta : E)
    (pre : List AkitaStageTwoReplay.Round) (claim : E) (r : AkitaStageTwoReplay.Round) (fits : pre.length < p.length) : Pick :=
  ⟨.cubic,cubicRoots tabs p beta pre claim r,zeros_card_le_of_natDegree_le ((Polynomial.natDegree_sub_le ..).trans
    (max_le (coeffPoly_natDegree _) ((AkitaStageTwoRelation.model tabs p beta).degree _ (by simpa using fits))))⟩

theorem cubic_native (tabs : AkitaStageTwoRelation.Tables E) (p : List E) (beta claim : E)
    (initial : Array UInt64) (raw : List UInt8) (c : AkitaStageTwoReplay.Checkpoint)
    (parsed : AkitaTerminalHandoff.read initial raw claim = some c) (len : c.point.length = p.length)
    (hit : AkitaStageTwoRounds.Collision (AkitaStageTwoRelation.rounds tabs p beta) c.steps [] claim) :
    ∃ (pre : List AkitaStageTwoReplay.Round) (r : AkitaStageTwoReplay.Round) (post : List AkitaStageTwoReplay.Round) (fits : pre.length < p.length), c.rounds = pre ++ r :: post ∧
      stateBytes r.state ∈ targets 2 (cubicPick tabs p beta pre claim r fits).roots := by
  obtain ⟨pre,r,post,split,root⟩ := cubic_site _ c.rounds [] claim hit
  obtain ⟨_,chain,_,_,_⟩ := AkitaTerminalHandoff.verified _ _ _ _ parsed
  rw [split] at chain
  have length : c.rounds.length = p.length := by simpa [AkitaStageTwoReplay.Checkpoint.point] using len
  rw [split,List.length_append,List.length_cons] at length
  refine ⟨pre,r,post,by omega,split,?_⟩
  apply replayed_target AkitaStageTwoReplay.wire _ _ _ _ _ pre r post chain
  simpa only [cubicPick,cubicRoots,List.nil_append] using root

def FusedNative (t : Tables) (leaf : Leaf) : Prop :=
  ∃ (bytes : List.Vector UInt8 16) (raw : List UInt8) (merge : Draw) (tr : Trace fused),
    let reported := wordValue bytes.val
    let start := ((AkitaOrdinaryChild.Cursor.mk leaf.state 0).word reported.toUInt64).word 0
    let claim := leaf.input + merge.challenge * (reported : E)
    leaf.remaining = bytes.val ++ raw ∧ draw 1 start raw = some merge ∧
    readRounds fused leaf.point.length true (absorbElement merge.state 0 claim) merge.remaining = some tr ∧
    (stateBytes merge.state ∈ targets 1 (mergePick t leaf (reported : E)).roots ∨
      ∃ (pre : List WireRound) (r : WireRound) (post : List WireRound) (fits : pre.length < leaf.point.length),
        tr.rounds = pre ++ r :: post ∧ stateBytes r.state ∈ targets 3 (fusedPick t leaf merge.challenge pre claim r fits).roots)

theorem fused_native (t : Tables) (leaf : Leaf) (hit : FusedHit t leaf) : FusedNative t leaf := by
  obtain ⟨bytes,raw,merge,tr,split,merged,parsed,hit⟩ := hit
  refine ⟨bytes,raw,merge,tr,split,merged,parsed,?_⟩
  obtain ⟨len,chain⟩ := (readRounds_iff ..).mp parsed
  rcases hit with m | ⟨pre,r,post,parts,h⟩
  · left
    obtain ⟨_,_,eo,work,decoded⟩ := AkitaPhysicalBatchRoots.decoded _ _ _ _ merged
    have width : merge.state.size = 25 := eo ▸ AkitaTerminalAbsorption.output_size _
    exact (target_native merge.state width 1 (mergePick t leaf _).roots).mpr ⟨work,merge.challenge,m,decoded⟩
  · right
    rw [parts] at len chain
    simp only [List.length_append,List.length_cons] at len
    exact ⟨pre,r,post,by omega,parts,replayed_target fused _ _ _ _ _ pre r post chain _ h⟩

def CubicNative (tabs : AkitaStageTwoRelation.Tables E) (p : List E) (beta claim : E)
    (c : AkitaStageTwoReplay.Checkpoint) : Prop :=
  ∃ (pre : List AkitaStageTwoReplay.Round) (r : AkitaStageTwoReplay.Round) (post : List AkitaStageTwoReplay.Round)
    (fits : pre.length < p.length), c.rounds = pre ++ r :: post ∧
    stateBytes r.state ∈ targets 2 (cubicPick tabs p beta pre claim r fits).roots

open AkitaPhysicalStageTwo AkitaPhysicalBatchRoots in
def NativeTargets (t : AkitaStageTwoRelation.Tables E) (leaf : Leaf) (cap : Nat) (range : RangeOutput)
    (c : AkitaStageTwoReplay.Checkpoint) (relation opening : E) : Prop :=
    FusedNative (physicalTables t terminalShape 64) leaf ∨
      ∃ r, readDirectRange 8 leaf cap = some r ∧
        (NativeLanded r.eta.state range.batch.state r.eta.challenge
          (schedule t terminalShape 64 r.point ⟨r.image,r.virtual,relation,opening⟩) ∨
        CubicNative (augmented t terminalShape 64 range.point range.virtualChallenge) range.point range.batch.challenge
          (range.claim relation opening) c)

open AkitaPhysicalNorm AkitaPhysicalStageTwo AkitaPhysicalBatchRoots in
theorem restored_native (t : AkitaStageTwoRelation.Tables E) (leaf : Leaf) (cap : Nat) (range : RangeOutput)
    (c : AkitaStageTwoReplay.Checkpoint) (relation opening : E)
    (direct : readDirect leaf cap = some range) (arity : range.point.length = 17)
    (cubic : AkitaTerminalHandoff.read range.batch.state range.batch.remaining (range.claim relation opening) = some c)
    (restored : Restored t leaf cap range c relation opening) :
    NativeTargets t leaf cap range c relation opening := by
  rcases restored with fusedHit | ⟨r,parsed,maskedOrCollision⟩
  · exact Or.inl (fused_native _ _ fusedHit)
  refine Or.inr ⟨r,parsed,?_⟩
  obtain ⟨r',rr,next⟩ := Option.bind_eq_some_iff.mp direct
  have eqn := Option.some.inj (parsed.symm.trans rr)
  subst r'
  obtain ⟨batch,batched,done⟩ := Option.bind_eq_some_iff.mp next
  cases done
  change r.point.length = 17 at arity
  rcases maskedOrCollision with m | coll
  · left
    apply native_mask _ _ _ _ _ _ _ _ _ parsed batched _ _ m
    · rw [arity]; decide
    · exact fun i d => address_lt (shape := terminalShape) (by decide) (by decide) (by rw [arity]; decide) i d
  · right
    exact cubic_native _ _ _ _ _ _ c cubic ((AkitaTerminalHandoff.verified _ _ _ _ cubic).1.trans arity.symm) coll

open AkitaPhysicalStageTwo AkitaTerminalCubicOutput in
theorem false_norm_targets (witness baseWeight : Nat → E) (p : AkitaTerminalRawRelation.Prepared)
    (sw : AkitaTerminalWitness.Checkpoint) (leaf : Leaf) (cap : Nat) (range : RangeOutput) (c : AkitaStageTwoReplay.Checkpoint)
    (accepted : readDirect leaf cap = some range) (arity : range.point.length = 17)
    (parsed : AkitaTerminalHandoff.read range.batch.state range.batch.remaining
      (range.claim (p.fields.relation sw.alpha sw.tau1.point) (p.fields.openingClaim sw.tau1.point)) = some c)
    (wrong : (wordValue (leaf.remaining.take 16) : E) ≠
      (physicalTables (rawTables witness baseWeight) terminalShape 64).norm leaf.point.length)
    (matrix : E) (weightBound : matrix + traceWeight p sw c.point = mle c.point baseWeight)
    (witnessBound : c.witness = mle c.point witness) (checked : c.outputClaim = output p sw range c.point c.witness matrix) :
    NativeTargets (rawTables witness baseWeight) leaf cap range c (p.fields.relation sw.alpha sw.tau1.point)
      (p.fields.openingClaim sw.tau1.point) :=
  restored_native _ _ _ _ _ _ _ accepted arity parsed
    (terminal_restoration witness baseWeight p sw leaf cap range c accepted arity parsed wrong matrix weightBound witnessBound checked)

end ProtogaLattice.Exec.IVC.Lane.AkitaPhysicalRoundRoots
