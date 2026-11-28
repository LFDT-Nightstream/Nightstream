import NightstreamFPrime.Lifecycle.Nebula.EtaRetryFinder
import NightstreamFPrime.Lifecycle.BoundedDepth.RandomOracle.LightReverseClock
import NightstreamFPrime.Lifecycle.RandomOracle.FreshQueries
import tests.FreshQuerySupport
import tests.PublicRetryLaw
import tests.WasmLightVisits
import tests.AxiomsFoldGate
import NightstreamFPrime.Export.BoundedDepth.EtaSponge

namespace WasmReverseWork

open NightstreamFPrime.Spec
open NightstreamFPrime.Lifecycle.BoundedDepth.RandomOracle

-- Assumption1.light_failure_le and LightKnowledge.statisticalError.
theorem cutoff_or_ring (queries tries card : ℕ)
    (large : card ≤ 2 * ((2 * (queries + 1)) * queries + 1)) :
    tries ≤ 2 * (queries + 1) ∨ card ≤ 2 * (tries * queries + 1) := by
  by_cases small : tries ≤ 2 * (queries + 1)
  · exact Or.inl small
  · exact Or.inr (large.trans (by gcongr; omega))

theorem cutoff_or_second_ring (tries : ℕ) :
    tries ≤ 2 * (2^127 + 1) ∨
      productionChallengeSetCardinality ≤ 2 * (LightReverseClock.stageCalls tries (2^127) + 1) := by
  rcases cutoff_or_ring (2^127) tries productionChallengeSetCardinality (by decide +kernel) with h | h
  · exact Or.inl h
  · apply Or.inr (h.trans _)
    gcongr
    unfold LightReverseClock.stageCalls
    nlinarith

open NightstreamFPrime.Lifecycle.RandomOracle.Fork (sampleError)
open NightstreamFPrime.Lifecycle.BoundedDepth.RandomOracle.LightKnowledge (statisticalError)

theorem second_stage_exhausts (tries : ℕ) (positive : 0 < tries) :
    (1 / 2 : ℝ) ≤ (2^127 + 1 : ℝ) / tries ∨
    (1 / 2 : ℝ) ≤ statisticalError (LightReverseClock.stageCalls tries (2^127)) := by
  rcases cutoff_or_second_ring tries with early | later
  · left
    rw [le_div_iff₀ (by exact_mod_cast positive)]
    have h : (tries : ℝ) ≤ 2*(2^127+1 : ℝ) := by exact_mod_cast early
    linarith
  · right
    let k := LightReverseClock.stageCalls tries (2^127)
    let card := Folding.Nifs.NonInteractive.PiRlcSampler.scalarCount
    have same : card = productionChallengeSetCardinality := by decide +kernel
    have pos : 0 < (card : ℝ) := by exact_mod_cast (show 0 < card by decide +kernel)
    have bound : (card : ℝ) ≤ 2 * ((k+1 : ℕ) : ℝ) := by rw [same]; exact_mod_cast later
    have half : (1/2 : ℝ) ≤ ((k+1 : ℕ) : ℝ) / card := by
      rw [le_div_iff₀ pos]
      linarith
    have dist := Folding.Nifs.NonInteractive.PiRlcSampler.distance_nonnegative
    have sample : 1 / (card : ℝ) ≤ sampleError := by unfold sampleError; dsimp [card]; linarith
    unfold statisticalError
    change 1/2 ≤ ((k+1 : ℕ) : ℝ)*sampleError + _
    calc
      _ ≤ _ := half
      _ = ((k+1 : ℕ) : ℝ)*(1/(card : ℝ)) := by ring
      _ ≤ _ := le_add_of_le_of_nonneg (mul_le_mul_of_nonneg_left sample (by positivity)) (by positivity)

private def branchPoints (branches queries : ℕ) := branches * (queries - 1)

open NightstreamFPrime.Spec.Folding.PiCCS.PaperJoint
open NightstreamFPrime.Lifecycle.PaperAlgebra
open NightstreamFPrime.Lifecycle

open NightstreamFPrime.Lifecycle.RandomOracle
open NightstreamFPrime.Spec.RandomOracle (OracleComp)
open scoped BigOperators
open Classical

theorem light_cutoff_le_reachable {width : ℕ}
    {fits : ringDegree * publicRingColumns ≤ RingCarrierLayout.carrierWidth width}
    (ajtai : AjtaiKey (logicalWidth := width) (publicFits := fits)) (key : BoundedDepth.CircuitKey width fits)
    (a : OracleComp (RomModel.LightPoint width fits) Test.Answer (ForkLink.Attempt width fits))
    {q : ℕ} (bounded : a.QueryBound q) (tries : ℕ) (positive : 0 < tries) :
    (𝔼 o, 𝔼 tape : Fin tries → RomModel.Oracle width fits, if Fork.Succeeds (LightFork.game ajtai key) a o ∧
      ¬ UniquenessLink.Extracted ajtai (a.run o) (LightReverseClock.fromTrace ajtai key a o tries tape)
      then (1 : ℝ) else 0) ≤ LightKnowledge.knowledgeError ajtai key a q +
      FreshQueries.reachableCount (Fork.Hits (LightFork.game ajtai key) a LightFork.first) / tries :=
  LightReverseClock.failure_le_reachable ajtai key a bounded tries positive

theorem cutoff_or_fresh_trace {width : ℕ}
    {fits : ringDegree * publicRingColumns ≤ RingCarrierLayout.carrierWidth width}
    (ajtai : AjtaiKey (logicalWidth := width) (publicFits := fits)) (key : BoundedDepth.CircuitKey width fits)
    (base : ForkLink.Attempt width fits) (tries : ℕ) (positive : 0 < tries) (akita : ℚ) (priced : 0 < akita) :
    (1/2 : ℚ) < akita + (2^127+1 : ℚ)/tries ∨
      (WasmFreshQuerySupport.HasFreshSupport (LightFork.game ajtai key) base (fun _ _ => 0)
        (2^127) tries (branchPoints (2^22) (2^127)) ∧
        (1/2 : ℚ) < akita + ((branchPoints (2^22) (2^127) : ℕ) : ℚ) / productionChallengeSetCardinality) := by
  by_cases enough : 2^22 ≤ tries
  · right
    refine ⟨WasmFreshQuerySupport.light_rho_support ajtai key base tries enough _ rfl, ?_⟩
    have high : (1/2 : ℚ) < ((branchPoints (2^22) (2^127) : ℕ) : ℚ) / productionChallengeSetCardinality :=
      by decide +kernel
    linarith
  · left
    have h : tries ≤ 2^22 := Nat.le_of_not_ge enough
    have cap : (tries : ℚ) ≤ 2^22 := by exact_mod_cast h
    have loss : (1/2 : ℚ) < (2^127+1 : ℚ)/tries := by
      rw [lt_div_iff₀ (by exact_mod_cast positive)]
      linarith
    linarith

example : 2 * branchPoints 1593091 (2^127) < productionChallengeSetCardinality ∧
    productionChallengeSetCardinality ≤ 2 * branchPoints 1593092 (2^127) := by decide +kernel

private theorem twoRunThreshold (reachable collision t : ℚ) (ht : 0 < t)
    (large : 1/4 < reachable * collision) (nonneg : 0 ≤ reachable) (hc : 0 ≤ collision) :
    1/2 < reachable*t + collision/(4*t) := by
  have h := sq_nonneg (reachable*t - collision/(4*t))
  have eq : 4*(reachable*t)*(collision/(4*t)) = reachable*collision := by
    field_simp
  have positive : 0 ≤ reachable*t + collision/(4*t) := by positivity
  nlinarith

section Chains

open NightstreamFPrime.Lifecycle
open NightstreamFPrime.Lifecycle.Nebula
open NightstreamFPrime.Export.BoundedDepth.EtaSponge
open Nebula

private def framed (rate words : ℕ) := (words + rate) / rate

private def headerReads (rate digest : ℕ) (lane : Lane) :=
  framed rate (headerTag lane).toList.length + framed rate digest

private def linkReads (rate digest : ℕ) (lane : Lane) (words : ℕ) :=
  framed rate (chainTag lane).toList.length + framed rate (1 + digest) + framed rate words

example (lane : Lane) (pd : NightstreamFPrime.Lifecycle.Nebula.Digest) :
    (blockChunks (blocks (.header lane pd))).length = headerReads Poseidon2.rate 4 lane := by
  simp only [blocks, blockChunks, List.flatMap_cons, List.flatMap_nil, List.append_nil,
    List.length_append, chunks_length, block, List.length_cons, digestWords, List.length_ofFn,
    textWords, List.length_map]
  cases lane <;> rfl

example (lane : Lane) (idx : ℕ) (prev : NightstreamFPrime.Lifecycle.Nebula.Digest) (packed : List ℕ) :
    (blockChunks (blocks (.chain lane idx prev packed))).length =
      linkReads Poseidon2.rate 4 lane packed.length := by
  simp only [blocks, blockChunks, List.flatMap_cons, List.flatMap_nil, List.append_nil,
    List.length_append, chunks_length, block, List.length_cons, digestWords, List.length_ofFn,
    textWords, List.length_map]
  cases lane <;> change 3 + (1 + (packed.length + 1 + 12 - 1) / 12) =
    3 + 1 + (packed.length + 12) / 12 <;> omega

def pairChainCalls (p : Geometry) (rate digest : ℕ) : ℕ :=
  let lane := fun l => headerReads rate digest l + p.n * linkReads rate digest l (p.laneLength l)
  2 * (lane .ops + 2 * lane .mem)

end Chains

private def twoSamplerReads (calls : ℕ) := 2*(calls+1)+1

example {Point Answer Output : Type} [DecidableEq Point]
    (sampler : RandomOracle.OracleComp Point Answer Output) (calls : ℕ)
    (bounded : sampler.QueryBound calls) (point : Output → Point) (oracle : Point → Answer)
    (fresh : Answer) :
    let selected := point (sampler.run oracle)
    let checked := sampler.thenQuery point
    (checked.queries oracle).length + (checked.queries (Function.update oracle selected fresh)).length + 1 ≤
      twoSamplerReads calls := by
  dsimp only
  have clock := bounded.thenQuery (point := point)
  have first := clock.queries_length_le oracle
  have second := clock.queries_length_le (Function.update oracle (point (sampler.run oracle)) fresh)
  unfold twoSamplerReads
  omega

-- EtaRound.EtaSampler and RandomOracle.OracleComp.queryAll.
example {Point Answer Output : Type} (oracle : Point → Answer) (output : Output) (points : List Point) :
    let c : RandomOracle.OracleComp Point Answer Output := RandomOracle.OracleComp.queryAll output points
    c.run oracle = output ∧ c.queries oracle = points := by
  induction points with
  | nil => exact ⟨rfl, rfl⟩
  | cons point rest ih =>
    exact ⟨ih.1, congrArg (point :: ·) ih.2⟩

def check (label : String) (size : Nebula.WasmSize) (akita : ℚ) : Except String String := do
  let p := size.geometry
  let depth := p.sMax * p.n
  let good := depth - 1
  let tries := 2^138
  let work := 2^128
  let base := work + 2^64
  let calls := LightReverseClock.nestedCalls depth tries base
  let skipBase := LightReverseClock.nestedCalls good tries base
  let executions := (tries + 1)^depth
  let mut retryExecutions := 0
  for _ in [:depth] do
    retryExecutions := tries + (tries + 1) * retryExecutions
  unless retryExecutions + 1 == executions do throw "reverse stage replay count changed"
  let pureReruns := executions - 1
  let memoryRuns := 2 * executions
  unless 2*pureReruns+2 == memoryRuns do throw "memory replay count changed"
  let rootCharge := ((calls+1) * p.sMax * p.maxTuples^3 : ℕ) / (fieldModulus : ℚ)^3
  let half := work / 2
  let branches := 2^22
  let distinct := branchPoints branches half
  let verifierPoints := (NightstreamFPrime.Lifecycle.cubeVariables / (Poseidon2.rate / 2) + 1) +
    NightstreamFPrime.Lifecycle.cubeVariables + 1
  let freshCap := half + tries * (half-1) + verifierPoints
  unless verifierPoints == 34 && branches ≤ tries && distinct < freshCap &&
      productionChallengeSetCardinality < distinct &&
      (1 : ℚ) < akita + (distinct : ℚ) / productionChallengeSetCardinality do
    throw "distinct-address hard cap unexpectedly fits"
  let second := LightReverseClock.stageCalls tries half
  let mut stageQueries := half
  let mut cutoffFits := 0
  let answerCount := fieldModulus^Poseidon2.rate
  for d in [:depth] do
    let ceiling := min (stageQueries+1) answerCount
    unless ceiling.log2 == min (127+138*d) 767 do throw "accepted-stage finite-answer cap changed"
    if 2*ceiling < tries then cutoffFits := cutoffFits+1
    stageQueries := LightReverseClock.stageCalls tries stageQueries
  unless cutoffFits == 1 && stageQueries == LightReverseClock.nestedCalls depth tries half do
    throw "accepted-fold query ceilings or reverse-stage indexing changed"
  let ring := (second + 1 : ℕ) / (productionChallengeSetCardinality : ℚ)
  let truncated := ((half+1 : ℕ) : ℚ) / tries
  unless 2 ≤ good && 0 < akita && 1 < ring && 1 < akita + truncated + ring && 1 < rootCharge do
    throw "expanded fold and memory certificate unexpectedly passed"
  let chain := pairChainCalls p 11 5
  let memoryReads := twoSamplerReads calls + chain
  let foldBase := half + 2^64
  let nestedFresh := LightReverseClock.nestedFreshCap depth tries foldBase
  let jointFresh := 2*(nestedFresh + half + 1)+1
  unless nestedFresh < LightReverseClock.nestedCalls depth tries foldBase && work < jointFresh do
    throw "nested shared-table accounting changed"
  let finderCalls := 2 * half + chain
  let range := (fieldModulus : ℚ)^5
  let collision : ℚ := ((finderCalls+2 : ℕ) : ℚ)^2 / (2*range) + (finderCalls : ℚ)^2 / range
  unless (1/4 : ℚ) < (half : ℚ) * collision do throw "two-run memory retry unexpectedly fits"
  return s!"{label}: accepted-fold query ceilings alone put H/E below half at {cutoffFits}/{depth} scheduled stages\n{label}: replay budget fails; slots={depth} live≤{good} log2floor(leaf runs,fold reads,live-prefix reads,two sampler runs with chains)=({executions.log2},{calls.log2},{skipBase.log2},{memoryReads.log2}); chain permutations={pairChainCalls p 12 4}/{chain}\n{label}: fresh-address budget fails: {depth} slots, {verifierPoints} verifier points, 1593092 distinct suffix branches reach half; log2floor(eta union,disagreement union,nested fresh draws,two histories)=({(2*half).log2},{(2*half-1).log2},{nestedFresh.log2},{jointFresh.log2})"

end WasmReverseWork
