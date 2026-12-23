import ProtogaLattice.Proofs.IVC.Scheme.Septenary
import ProtogaLattice.Claims.Compression.KeyBinding
import ProtogaLattice.Claims.FPrime.V2Key28
import ProtogaLattice.Claims.FPrime.BoundedNonce
import ProtogaLattice.Claims.IVC.V2Key28Completeness
import ProtogaLattice.Claims.IVC.V2Key28KnowledgeSoundness
import ProtogaLattice.Implementation.Export.Circuits.LanePackageKey28Vectors
import tests.Meta.AxiomAudit

/-! # Rank-16 balanced radix-7 circuit, folding and compressed extraction -/

namespace ProtogaLattice.Tests.ExecV2Key28

open Exec Exec.Circuit Exec.IVC Params Protocols Math Relations Protocols.IVC Compression.Game Finset
open scoped Matrix
open ProtogaLattice.Compression.Verifier (VerifierData error)

attribute [local instance high] neZero_64
attribute [local instance] fact_nonSquare_v1
local notation "Q" => v1Modulus

/-- Parameter words, dimensions, interactive errors for the full box and accepted grid and both whole-witness
bounds compared with the externally supplied ceiling. -/
def V2Key28ParamsAndAdps16Gate : Prop :=
  (v2Key28.words = [v1Modulus, 64, 16, 2 ^ 18, 8, 1, 1, 2, 64, 3, 2, 27] ∧
    v2Key28Ternary.words = [v1Modulus, 64, 16, 2 ^ 18, 8, 1, 1, 2, 64, 1, 2, 27] ∧
    4096 ^ 2 = v2Key28.m * v2Key28.N ∧ v2Key28.gammaInf = 24576 ∧ v2Key28Ternary.gammaInf = 8192 ∧
    2 * v2Key28.gammaInf + 1 < 2 ^ 16 ∧
    v2Key28.wholeL2MSIS = ⟨16, 2 ^ 18, 64, v1Modulus, 19747307520⟩ ∧
    v2Key28Ternary.wholeL2MSIS = ⟨16, 2 ^ 18, 64, v1Modulus, 6582435840⟩ ∧
    v2Key28.bNC = 4 ∧ v2Key28.laneProofBits = 5824 * 8 ∧ v2Key28.laneAccElems = 1912 ∧
    RoK.treeSize (v2Key28.laneRoundList 18) = 2 ^ 37 * 3 * 9 ^ 24) ∧
  RoK.knowledgeError (v2Key28.laneRoundList 18) < 1 / 2 ^ 120 ∧
  (∀ {n : ℕ} (X : Key28Shape n), X.dk.cs.degree = 7 →
    let C := Exec.IVC.Key28.chain X
    Exec.IVC.Key28.key28RoundList (boxQ15ChallengeSet 27 (by decide)).C.card =
      List.replicate 24 (2, C.S.card) ++ List.replicate 6 (2, C.S.card) ++ [(3, C.S.card)] ++
      List.replicate 24 (mergedKh C.b C.cs.degree + 1, C.S.card) ++
      List.replicate 3 (2, C.S.card) ++ List.replicate 4 (2, C.grid.card)) ∧
  RoK.knowledgeError (Exec.IVC.Key28.key28RoundList (boxQ15ChallengeSet 27 (by decide)).C.card) <
    1 / 2 ^ 120 ∧
  RoK.treeSize (Exec.IVC.Key28.key28RoundList (boxQ15ChallengeSet 27 (by decide)).C.card) =
    2 ^ 37 * 3 * 9 ^ 24 ∧
  laneUnits 6 18 4 7 + 3 = 227 ∧
  (nonceMissCount (boxQ15ChallengeSet 27 (by decide)).C (2 ^ 8) : ℝ) /
    (Nat.card (Fin (2 ^ 8) → Fin 5 → Fin Q) : ℝ) < 1 / ((2 ^ 128 : ℕ) : ℝ) ∧
  ((2 ^ 8 : ℕ) : ℝ) * ((1 + 1 / 2 ^ 171) * ((1 : ℕ) : ℝ) / 5 ^ 64) ≤
    1 / ((2 ^ 140 : ℕ) : ℝ) ∧
  adps16Ceiling = 83800000000 ∧
  v2Key28.wholeL2MSIS.β < adps16Ceiling ∧ v2Key28Ternary.wholeL2MSIS.β < adps16Ceiling

theorem paramsAndGate : V2Key28ParamsAndAdps16Gate :=
  ⟨v2Key28_parameters, v2Key28_step_knowledgeError_lt, Exec.IVC.Key28.chain_rounds,
    Claims.IVC.v2Key28Lane_grid_error, Exec.IVC.Key28.grid_tree_size, Exec.IVC.Key28.grid_units,
    uniform_t27_nonce8_honest_failure_lt, bounded_nonce_grinding_bits.2, rfl, v2Key28_bounds_below_ceiling⟩

/-- For at most 128 claims on the rank-16 lane cube within the lookup and span bounds,
the radix-7 verifier's error per query is at most two to the negative 120. -/
def V2Key28CompressError : Prop :=
  ∀ {ℓz n : ℕ} (A : Matrix (Fin 16) (Fin (2 ^ 18)) (NegaQ Q (2 ^ 6)))
    (L : Fin n → SpanLayout ℓz (2 ^ 18) (2 ^ 6))
    (cs : Fin n → FieldCCS (ZMod Q) (6 + 18) ℓz 4)
    (bound : Fin n → ℕ) (table : Fin n → Bool) (layout : Compress.Layout n)
    (vf : VerifierData (Exec.IVC.Key28.compression A L cs bound table layout)),
    (vf.columnVars = 2 ∧ (∀ c, (layout.witness c).vars ≤ 24) ∧
      (∀ c, bound c ≤ 24576) ∧ n ≤ 128 ∧ layout.spanVars ≤ 31) → error vf ≤ 1 / 2 ^ 120

theorem compressError : V2Key28CompressError := Claims.IVC.v2Key28_compress_error

set_option maxRecDepth 20000
set_option maxHeartbeats 1200000

section Binding

open Params.Key28Binding

universe v

/-- The binding extractor for radix 7 and its specialization to the accepted Q15 grid. -/
def V2Key28LaneBindKnowledge : Prop :=
  (∀ {q : ℕ} [Fact q.Prime] {E : Type v} [Field E] [Algebra (ZMod q) E]
    (S : Finset E) (Ch : ChallengeSet (negaNorm q 64)) {ℓ₁ ℓz s : ℕ} (ℓ₂ : ℕ)
    (cs : FieldCCS (ZMod q) (6 + ℓ₁) ℓz s),
    #S = Q ^ 2 → 35 * 5 ^ 64 / 100 ≤ #Ch.C → laneUnits 6 ℓ₁ 4 cs.degree + ℓ₂ ≤ 255 →
      Knowledge S Ch ℓ₂ cs) ∧
  (∀ {E : Type v} [Field E] [Algebra (ZMod Q) E] (S : Finset E) {ℓ₁ ℓz s : ℕ}
    (cs : FieldCCS (ZMod Q) (6 + ℓ₁) ℓz s),
    #S = Q ^ 2 → ℓ₁ ≤ 18 → cs.degree ≤ 7 → Knowledge S q15 3 cs) ∧
  q15.C = (boxQ15ChallengeSet 27 (by decide)).C ∧ q15.T = 128 ∧
  35 * 5 ^ 64 / 100 ≤ #q15.C ∧ laneUnits 6 18 4 7 + 3 = 227 ∧
  cap = 3 * 2 ^ 120 + 1 ∧ threshold = 3 / cap ∧
  threshold < 1 / 2 ^ 120 ∧ threshold * cap = 3 ∧
  6 * 128 * 24576 * 4096 < adps16Ceiling

theorem laneBindKnowledge : V2Key28LaneBindKnowledge.{v} :=
  ⟨Claims.IVC.v2Key28Lane_bind_knowledge, Claims.IVC.v2Key28Lane_bind_q15,
    rfl, rfl, q15_card, Exec.IVC.Key28.grid_units, rfl, rfl, Claims.IVC.v2Key28Lane_bind_bounds⟩

local notation "R" => NegaQ Q 64
local notation "E₂" => Fq2 Q 2

open Classical in
/-- For every rank-16 key the zero witness gives an honest degree-seven instance with acceptance one. -/
def V2Key28LaneBindNonVacuous : Prop :=
  ∀ (A : Matrix (Fin 16) (Fin (2 ^ 18)) R) (lay : Layout Q 24 (2 ^ 18) 64),
    ∃ (cs : FieldCCS (ZMod Q) 24 24 4) (bits : Fin 6 ↪ (Fin 3 → Bool))
      (pr : StackStepProver R E₂ 6 24 3 6 2 (2 ^ 18) 1),
      let S : Finset E₂ := univ
      let Acc := LaneStepAccepts (negaCoeffRep Q 64) (negaCtTwist E₂ 64) (binEquiv 6)
        Fq2.basis (negaRingTwist Q 64) (binEquiv 18) lay bits (negaNorm Q 64) A 4 24576
        cs ∅ 0 ⟨0, 0, 0, 0, 0, 0, 0⟩ 0 pr
      #S = Q ^ 2 ∧ cs.degree = 7 ∧ Knowledge (ℓ₁ := 18) S q15 3 cs ∧
      35 * 5 ^ 64 / 100 ≤ #q15.C ∧ ∀ y : StackTuple R E₂ 6 24 3, y.2.2.2 ∈ q15.C → Acc y

open Classical in
theorem laneBindNonVacuous : V2Key28LaneBindNonVacuous := by
  intro A lay
  let cs : FieldCCS (ZMod Q) 24 24 4 := ⟨0, [(1, [3, 3, 3, 3, 3, 3, 3])]⟩
  let bits := (Fin.castLEEmb (by decide : 6 ≤ 2 ^ 3)).trans (binEquiv 3).symm.toEmbedding
  let inst : StackAccInst R E₂ 16 24 4 64 2 1 := ⟨0, 0, 0, 0, 0, 0, 0⟩
  have fresh : CCSFreshRelLane (negaCoeffRep Q 64) (negaNorm Q 64) A lay cs ∅ 0 3 0 0 :=
    ⟨Matrix.mulVec_zero A, (negaNorm Q 64).vecNorm_le_iff.mpr fun _ => by
      simp [(negaNorm Q 64).norm_zero], fun _ => by simp [cs, FieldCCS.rowVal, FieldCCS.mulVec]⟩
  have complete := lane_step_complete (negaCoeffRep Q 64) (negaCtTwist E₂ 64) (binEquiv 6)
    Fq2.basis (negaRingTwist Q 64) (binEquiv 18) lay bits negaNorm_norm_le_iff (b := 4)
    (by decide) le_rfl q15 A cs ∅ 0 inst fresh
    (laneAccRel_zero _ _ _ _ _ _ _ (24576 - 128 * 3) 0 0)
  refine ⟨cs, bits, laneStepHonest (negaCoeffRep Q 64) (negaCtTwist E₂ 64) (binEquiv 6)
    Fq2.basis (negaRingTwist Q 64) (binEquiv 18) lay bits 4 cs ∅ 0 inst 0 0 0, ?_⟩
  intro S Acc
  have hS : #S = Q ^ 2 := card_univ.trans (Fq2.card _ _)
  refine ⟨hS, rfl, Claims.IVC.v2Key28Lane_bind_q15 (ℓ₁ := 18) S cs hS le_rfl le_rfl, ?_⟩
  exact ⟨q15_card, fun y hy => (complete y hy).1⟩

end Binding

section
open Exec.Circuit.Key28

/-- The chain application fits from 17 column variables and encodes the honest base transition. -/
def V2Key28LaneBase : Prop :=
  ∀ {ℓz : ℕ} (h8 : 4 + 4 < 2 ^ ℓz) (seed : List UInt8), 17 ≤ ℓz →
    let Z := v2Key28LaneBase h8 seed chainApp.block chainApp.block.fields
    V2Key28LaneFits h8 chainApp.block chainApp.block.fields ∧
    (slot Z).width = 3701 ∧ (rows (ops Z)).length = 94420 ∧ lastCol Z = 97918 ∧
    ∀ key z a, Honest Z a (key28BaseInput h8 seed key z) (key28BaseOutput h8 seed key z) →
      let input := key28BaseInput h8 seed key z
      let output := key28BaseOutput h8 seed key z
      (v2SamplerT27B8.scheme Z a).Transition input output ∧
        (assembled h8 Z).dk.cs.satC (write Z a input output) = true ∧ Encoded Z (write Z a input output)

theorem laneBase : V2Key28LaneBase :=
  fun h8 seed => Claims.FPrime.v2Key28_base h8 seed

/-- Satisfaction implies the sampled transition. Honest transitions with fitting spans encode and satisfy F′. -/
def V2Key28LaneFPrime : Prop :=
  ∀ {ℓz : ℕ} (h8 : 4 + 4 < 2 ^ ℓz) (seed : List UInt8) (B : Block Q 4) (spans : List Span),
    V2Key28LaneFits h8 B spans →
    let Y := v2Key28LaneBase h8 seed B spans
    (∀ z, (∀ j : Fin (2 ^ ℓz), j.val = 0 → z j = 1) →
      (assembled h8 Y).dk.cs.satC z = true →
      let step := read Y (circuitEnv z)
      (v2SamplerT27B8.scheme Y (adviceAt Y (circuitEnv z))).Transition step.1 step.2 ∧
        (assembled h8 Y).dk.cs.outOf z = step.2.x ∧
        (assembled h8 Y).dk.cs.inOf z = Y.stateHash step.1.prior ∧ step.1.iteration + 1 < Q) ∧
    (B.FitsSpans spans → ∀ a inp out,
      (v2SamplerT27B8.scheme Y a).Transition inp out → inp.iteration + 1 < Q → Honest Y a inp out →
      (assembled h8 Y).dk.cs.satC (write Y a inp out) = true ∧
        (assembled h8 Y).dk.cs.outOf (write Y a inp out) = out.x ∧ Encoded Y (write Y a inp out))

theorem laneFPrime : V2Key28LaneFPrime :=
  fun h8 seed B spans => Claims.FPrime.v2Key28_augmented h8 seed B spans

end

/-- A canonical step has 5856 bytes. Every accepted proof replays four valid nonces with operator norms at most 27. -/
def V2Key28StepReplay : Prop :=
  ∀ {ℓz : ℕ} (h8 : 4 + 4 < 2 ^ ℓz) (seed : List UInt8) (B : Block Q 4) (spans : List Span),
    let X := v2Key28LaneIVC h8 seed B spans
    (∀ π a, (Circuit.Key28.encode X π a).length = 5856) ∧
    ∀ x bs U, v2Key28FsVerify X x bs = some U →
      ∃ π a, Circuit.Key28.decode X bs = some (π, a) ∧
        v2SamplerT27B8.HonestRequests 28 (SamplerContract.requestsWith X a x π) a ∧
        SamplerContract.ReplayBound (ℓ₁ := 18) 27
          (Circuit.Key28.replay 18 a (SamplerContract.requestsWith X a x π))

theorem stepReplay : V2Key28StepReplay :=
  fun h8 seed B spans =>
    ⟨Claims.FPrime.v2Key28_encode_length _ (key28_profile h8 seed B spans),
      fun x _ _ h => (Claims.FPrime.v2Key28FsVerify_bound _ x h).2⟩

/-- Valid runs of at most 64 steps are accepted when nonce search succeeds at the base and every fold. -/
def V2Key28LaneComplete : Prop :=
  ∀ {ℓz : ℕ} (h8 : 4 + 4 < 2 ^ ℓz) (seed : List UInt8) (B : Block Q 4) (spans : List Span),
    V2Key28LaneFits h8 B spans → B.FitsSpans spans →
    let X := v2Key28LaneIVC h8 seed B spans
    let Y := v2Key28LaneBase h8 seed B spans
    let S := v2Key28LaneScheme h8 seed B spans
    ∀ (z : X.types.State) (ws : List X.types.Witness)
    (_valid : S.ValidRun z ws) (_length : ws.length ≤ 64)
    (_found : Key28.NoncesFound X z (Circuit.Key28.write Y) ws),
    S.Accepts (Key28.finalCheck X)
      ⟨ws.length, z, ws.foldl X.F z, Key28.prove X (Circuit.Key28.write Y) z ws⟩

theorem laneComplete : V2Key28LaneComplete :=
  fun h8 seed B spans => Claims.IVC.v2Key28Lane_complete h8 seed B spans

/-- An honest terminal transition with a bounded running opening satisfies both split relations. -/
def V2Key28LaneTerminal : Prop :=
  ∀ {ℓz : ℕ} (h8 : 4 + 4 < 2 ^ ℓz) (seed : List UInt8) (B : Block Q 4) (spans : List Span),
    V2Key28LaneFits h8 B spans → B.FitsSpans spans →
    let X := v2Key28LaneIVC h8 seed B spans
    let Y := v2Key28LaneBase h8 seed B spans
    ∀ (a : Circuit.Key28.Advice) (i : Input X.types) (o : Output X.types)
    (W : X.types.RunningWitness) (b : ℕ)
    (_key : i.key = X.ppElems) (_step : i.iteration < 64)
    (_tr : (v2SamplerT27B8.scheme X a).Transition i o) (_hon : Circuit.Key28.ValidAdvice X i a)
    (_running : Key28.Running X b o.runningNext W) (_bound : b ≤ 24576),
    let z := Circuit.Key28.write Y a i o
    let w := X.lay.encodeLaneCBase 7 z
    let u := (X.key *ᵥ w, X.dk.cs.pubOf z)
    let R := v2Key28LaneRelations h8 seed B spans
    (v2Key28LaneScheme h8 seed B spans).AcceptsSplit
      (P := X.types.RunningWitness × X.types.FreshWitness)
      (fun k U f pair => R.running (k - 1) U pair.1 ∧ R.fresh f pair.2)
      ⟨i.iteration + 1, i.z0, o.zNext, some ⟨o.runningNext, u, (i.proof, a), W, w⟩⟩

theorem laneTerminal : V2Key28LaneTerminal :=
  fun h8 seed B spans => Claims.IVC.v2Key28Lane_terminal h8 seed B spans

/-- An accepted degree-seven tree yields bounded collisions and, on zero differences, running and fresh witnesses. -/
def V2Key28TreeExtraction : Prop :=
  ∀ {ℓz : ℕ} (X : Key28Shape ℓz), X.dk.cs.degree = 7 →
    let C := Key28.chain X
    let R := NegaQ Q 64
    let E := Fq2 Q 2
    ∀ (st : List (StackTuple R E 6 24 3) → StackPick R E 6 24 3) (_valid : C.ValidStrategy st)
    {L : ℕ} (tr : LaneTree Q R E 16 6 18 ℓz 3 (2 ^ 18) 6 2 1 L)
    (h : List (StackTuple R E 6 24 3)) (inst : StackAccInst R E 16 24 4 64 2 1)
    (_accepted : C.Accepts inst tr),
    CollOKWholeL2 C st Key28.beta h inst tr ∧
      (C.AllZero st h inst tr →
        LaneAccRelWholeL2 C.bE C.rt C.pos C.lay C.A
          (C.cs.priv C.P) (100663296 + (L : ℝ) * 27 * 12288)
          inst (laneExt C st h inst tr) ∧
        FreshOKWholeL2 C st 12288 h inst tr ∧ Key28.FreshTree X st h inst tr)

theorem treeExtraction : V2Key28TreeExtraction :=
  fun X => Claims.IVC.v2Key28Lane_extraction X

/-- Through depth 64 the whole-witness extraction bound stays within the registered Module-SIS radius. -/
def V2Key28BetaBound : Prop :=
  ∀ j : ℕ, j ≤ 64 → 6 * 27 * (24576 + (j : ℝ) * 27 * 3) * 4096 ≤ v2Key28.wholeL2MSIS.β

theorem betaBound : V2Key28BetaBound :=
  fun _ => Claims.IVC.v2Key28Lane_beta

/-- The registered whole-witness radius is below the supplied ADPS16 ceiling. -/
def V2Key28BetaCeiling : Prop :=
  v2Key28.wholeL2MSIS.β < adps16Ceiling

theorem betaCeiling : V2Key28BetaCeiling :=
  v2Key28_bounds_below_ceiling.1

open SamplerContract in
/-- The T27 sampler with eight nonce bits realizes the transition and bounds the replay. -/
def V2Key28SamplerTransition : Prop :=
  ∀ {r M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t : ℕ} [Fact (NonSquare v1Modulus r)]
    (X : LaneIVC v1Modulus r 64 M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t) (aux : v2SamplerT27B8.Advice (Lin v1Modulus))
    (k : ℕ) (hk : 2 ^ k + 1 < v1Modulus), X.sponge = Duplex.v1 → 1 ≤ t → X.L = 2 ^ k →
    ∀ (inp : LaneFInput X) (m : ℕ) (env : Env v1Modulus), (v2SamplerT27B8.fPrimeFC X aux k hk inp).Spec m env →
    ∀ ω : Fin X.ww → Fin v1Modulus, X.valid (inp.eval env ω).zi ω →
    X.F (inp.eval env ω).zi ω = (fun j => (inp.zNext j).eval env) →
    let advice := v2SamplerT27B8.readAdvice aux env
    (v2SamplerT27B8.scheme X advice).Transition (inp.eval env ω)
      (((v2SamplerT27B8.fPrimeFC X aux k hk inp).main.output m).eval env) ∧
    ReplayBound 27 (v2SamplerT27B8.replay (r := r) (ℓ₀ := ℓ₀) (ℓ₁ := ℓ₁) (ℓ₂ := ℓ₂)
      advice (v2SamplerT27B8.requests X advice (inp.stmt.eval r env) (inp.π.eval r env)))

theorem samplerTransition : V2Key28SamplerTransition :=
  Claims.FPrime.v2SamplerT27B8_transition

/-- A fresh witness for a fitting circuit gives a valid transition and its public output. -/
def V2Key28CircuitSound : Prop :=
  ∀ {ℓz : ℕ} (h8 : 4 + 4 < 2 ^ ℓz) (seed : List UInt8) (B : Block Q 4) (spans : List Span),
    V2Key28LaneFits h8 B spans →
    (v2Key28LaneScheme h8 seed B spans).CircuitSound (v2Key28LaneRelations h8 seed B spans)

theorem circuitSound : V2Key28CircuitSound :=
  fun h8 seed B spans => Claims.IVC.v2Key28Lane_circuitSound h8 seed B spans

/-- Reverse extraction loses at most the depth times the fold error under fold knowledge, closure and initial admission. -/
def V2Key28LaneKnowledgeSound : Prop :=
  ∀ {ℓz : ℕ} (h8 : 4 + 4 < 2 ^ ℓz) (seed : List UInt8) (B : Block Q 4) (spans : List Span),
    V2Key28LaneFits h8 B spans →
    let X := v2Key28LaneIVC h8 seed B spans
    let S := v2Key28LaneScheme h8 seed B spans
    let R := v2Key28LaneRelations h8 seed B spans
    let T := Key28.types X
    ∀ {Admitted : NifsAdversary T → Prop} {StageAdmitted : Stage T X.types.RunningWitness → Prop}
    {Efficient : (A : NifsAdversary T) → NifsExtractor A → Prop} {ε : ℝ}
    (_ha : Assumption1 S R Admitted Efficient ε) (_closed : Closed S R Admitted StageAdmitted Efficient)
    (A : Adversary T X.types.RunningWitness) (n : ℕ)
    (_stage : StageAdmitted (A.stage S fun _ _ W => W)) (_depth : ∀ t, (A.claim t).steps ≤ n),
    ∃ ch : Chain S R (A.stage S fun _ _ W => W) n, ch.Efficient Efficient ∧
      ((ch.last.failures S R (Key28.finalCheck X)).card : ℝ) ≤
        n * ε * Fintype.card ch.last.Tape

theorem laneKnowledgeSound : V2Key28LaneKnowledgeSound :=
  fun h8 seed B spans => Claims.IVC.v2Key28Lane_knowledgeSound h8 seed B spans

/-- An incorrect registered parameter digest rules out every proof and every submitted run vector. -/
def V2Key28ParameterBinding : Prop :=
  ∀ {k n : ℕ} (X : Key28.Shape n) (cfg : Key28.Config k) (i : Fin k),
    cfg.pp i ≠ X.ppElems → ∀ wire runs, ¬ Key28.Gate X cfg wire runs

theorem parameterBinding : V2Key28ParameterBinding := by
  rintro k n X cfg i mismatch wire runs ⟨_, _, digests, _⟩
  exact mismatch (digests i)

/-- Legal batches fitting both capacities use the row's exact witness and padded inverse dimensions. -/
def V2Key28MultiRunLayout : Prop :=
  ∀ {k n : ℕ} (X : Key28.Shape n) (idx : X.idx = binEquiv 6), X.b = 4 → 1 ≤ k → k ≤ 64 →
    ∀ (st : Fin k → Lane.Key28File.Statement) (row : ℕ × ℕ),
    (∀ i, 0 < (st i).steps ∧ (st i).steps ≤ 64) →
    let steps := fun i => (st i).steps
    Key28.StockFits row steps →
    ∀ (commitment prefixes wire vk : List UInt8) (size : ℕ) (ranks : Fin k → ℕ)
      (pp : Fin k → Lane.Key28File.State),
      let cfg := Key28.registered st row commitment prefixes size vk ranks pp
      Key28.ReadyLayout X cfg wire idx ∧ (cfg.layout steps).witnessVars = row.1 ∧
      (cfg.layout steps).spanVars + 2 + cfg.zeros steps = row.2 ∧ Lane.claimCount steps ≤ 128

theorem multiRunLayout : V2Key28MultiRunLayout := by
  intro k n X idx hb lo hi st row legal steps stock commitment prefixes wire vk size ranks pp cfg
  refine ⟨Key28.readyLayout_stock X wire idx hb lo hi st row commitment prefixes size vk ranks pp legal stock,
    rfl, ?_, Key28.claims_le steps hi⟩
  have inverse : (cfg.layout steps).spanVars + 2 ≤ row.2 := stock.2.2
  change (cfg.layout steps).spanVars + 2 + (row.2 - (cfg.layout steps).spanVars - 2) = row.2
  omega

/-- The three stock rows fit one, three and four legal runs respectively. The largest fits sixteen one-step runs. -/
def V2Key28StockBatches : Prop :=
  ∀ {k : ℕ} (steps : Fin k → ℕ) (row : ℕ × ℕ),
    (∀ i, steps i ≤ 64) →
    (row = (26, 27) ∧ k = 1) ∨ (row = (27, 28) ∧ k ≤ 3) ∨
    (row = (28, 28) ∧ k ≤ 4) ∨ (row = (28, 28) ∧ k ≤ 16 ∧ ∀ i, steps i = 1) →
    Key28.StockFits row steps

theorem stockBatches : V2Key28StockBatches :=
  fun steps row => Key28.stockFits_batch steps row

open Lane.Key28Schedule in
#guard [witnessLen [2], witnessLen [64], witnessLen [1,2], witnessLen [2,64]] =
  [33555456, 33619968, 50332672, 67239936]

open Lane.Key28Schedule in
#guard [pick [2], pick [64], pick [1,2], pick [2,64]] =
  [some (26,27), some (26,27), some (26,27), some (27,28)]

open Lane.Key28Schedule in
#guard [pick [], pick [0], pick [65], pick (List.replicate 65 1)] = [none, none, none, none]

private def countSlices {k : ℕ} (steps : Fin k → ℕ) : List (ℕ × ℕ) :=
  let layout := Key28.registeredLayout (28,28) steps
  (List.ofFn fun i => ((layout.counts i).offset, (layout.counts i).vars)).take (Key28.runningCount steps)

#guard countSlices ![2] = [(33554432,10)]
#guard countSlices ![64] = [(33554432,16)]
#guard countSlices ![1,2] = [(50331648,10)]
#guard countSlices ![2,64] = [(67108864,10),(67174400,16)]

private def stockCheck (row : ℕ × ℕ) (runs count : ℕ) : Bool :=
  let steps := fun _ : Fin runs => count
  let layout := Key28.registeredLayout row steps
  letI : Decidable (Key28.StockFits row steps) := by unfold Key28.StockFits; infer_instance
  layout.witnessVars == row.1 && decide (Key28.StockFits row steps)

#guard stockCheck (26, 27) 1 2
#guard stockCheck (27, 28) 3 2
#guard stockCheck (28, 28) 4 2
#guard stockCheck (28, 28) 16 1
#guard !stockCheck (28, 28) 5 2
#guard !stockCheck (28, 28) 17 1

open Classical in
/-- For a selected run, an admitted opening simulation, fold knowledge and closure give the split extraction bound including residual collisions and whole-witness breaks. -/
def V2Key28LaneCompressedKnowledgeSound : Prop :=
  ∀ {ℓz : ℕ} (h8 : 4 + 4 < 2 ^ ℓz) (seed : List UInt8) (B : Block Q 4) (spans : List Span),
    V2Key28LaneFits h8 B spans →
    ∀ {k : ℕ} (c : Fin k) (cfg : Key28.Config k) (wire : List UInt8),
    let X := v2Key28LaneIVC h8 seed B spans
    let S := v2Key28LaneScheme h8 seed B spans
    let R := v2Key28LaneRelations h8 seed B spans
    let T := Key28.types X
    let G := Key28.setup X cfg wire rfl
    let D := Key28.Result X k
    let accept := Key28.accepted X c cfg wire
    let extract := Key28.extractOf X c G
    ∀ (_ready : Key28.ReadyLayout X cfg wire rfl)
    {Admitted : NifsAdversary T → Prop} {StageAdmitted : Stage T D → Prop}
    {Efficient : (a : NifsAdversary T) → NifsExtractor a → Prop} {ε : ℝ}
    (_ha : Assumption1 S R Admitted Efficient ε) (_closed : Closed S R Admitted StageAdmitted Efficient)
    (queries : ℕ) (opening : ℝ) {Real : Type} (wins : Real → ℝ)
    (_knowledge : Key28.AdmittedOpeningKnowledge G.game wins (Key28.FalseHistory X c)
      (fun sim => StageAdmitted ((Key28.adversary X c G sim queries).stageSplit S R extract))
      queries opening)
    (real : Real),
    ∃ sim : Strategy D,
      ∃ ch : Chain S R ((Key28.adversary X c G sim queries).stageSplit S R extract) 63,
        ch.Efficient Efficient ∧
        ((ch.last.failuresOf S R (S.AcceptsSplit accept)).card : ℝ) ≤
          (63 * ε + queries * (1 / 2 ^ 120)) * Fintype.card ch.last.Tape ∧
        wins real ≤ 63 * ε + queries * (1 / 2 ^ 120) + opening +
          ((univ.filter fun d : ch.last.Tape =>
            (∃ a b, ch.last.pending d = Pending.done (Extraction.collision a b)) ∨
              ∃ b, ch.last.pending d = Pending.done (Extraction.broken b)).card : ℝ) /
            Fintype.card ch.last.Tape

theorem laneCompressedKnowledgeSound : V2Key28LaneCompressedKnowledgeSound :=
  fun h8 seed B spans fits _ c cfg wire =>
    Claims.IVC.v2Key28Lane_knowledgeSound_compressed h8 seed B spans c cfg wire fits

private def increment : Block Q 4 :=
  let v := Lin.var (q := Q)
  ⟨1, [Row.equal (v 1 + v 0) (v 9), Row.equal (v 9) (v 5)]⟩

private def nonceShape : Circuit.Key28.Shape 16 2 4 where
  sponge := Duplex.v1
  params := (Circuit.Key28.profile 2).words
  dk := ⟨List.replicate 32 2, compile 256 16 4 increment.rows, by decide⟩
  lay := spanLayoutC 4 4 64 23 9 [.field]
  layWords := spanWords 9 [.field]
  b := 4
  L := 64
  T := 27
  idx := binEquiv 6
  bits := Protocols.binBits (by decide : 4 + 2 ≤ 2 ^ 3)
  zw := 4
  app := increment

private def writeIncrement : Exec.IVC.Key28.Writer nonceShape :=
  fun _ inp _ j => increment.env inp.zi inp.witness j.val

#guard
  let z : nonceShape.types.State := fun _ => 1
  let ws : List nonceShape.types.Witness := [fun _ => 2, fun _ => 3]
  Exec.IVC.Key28.NoncesFound nonceShape z writeIncrement ws

end ProtogaLattice.Tests.ExecV2Key28

#audit_axioms ProtogaLattice.Exec.Circuit.laneChallenges_eq_ops_of_oracle
#audit_axioms ProtogaLattice.Exec.Circuit.SamplerContract.map_boundedStackOps
#audit_axioms ProtogaLattice.Exec.Circuit.SamplerContract.boundedStackOps_depend
#audit_axioms ProtogaLattice.Exec.Circuit.Key28.erase_ops
#audit_axioms ProtogaLattice.Exec.Circuit.Key28.calls_shape
#audit_axioms ProtogaLattice.Exec.Circuit.Key28.decode_eq_some_iff
#audit_axioms ProtogaLattice.Exec.bounded_nonce_four_sequential
#audit_axioms ProtogaLattice.Exec.IVC.Key28.prefix_eq private_in ProtogaLattice.Proofs.IVC.Scheme.Key28Prover
#audit_axioms ProtogaLattice.Exec.IVC.Key28.replay_prefix private_in ProtogaLattice.Proofs.IVC.Scheme.Key28Prover
#audit_axioms ProtogaLattice.Exec.IVC.Key28.finalCheck_running
#audit_axioms ProtogaLattice.Exec.IVC.Key28.readyLayout_stock
#audit_axioms ProtogaLattice.Exec.IVC.Key28.pick_stockFits
#audit_axioms ProtogaLattice.Exec.IVC.Lane.Key28Schedule.histogram_aligned
#audit_axioms ProtogaLattice.Exec.IVC.Lane.Key28Schedule.place_ge
#audit_axioms ProtogaLattice.Exec.IVC.Lane.Key28Schedule.witnessLen_eq
#audit_axioms ProtogaLattice.Exec.IVC.Lane.Key28Schedule.cursor_le
#audit_axioms ProtogaLattice.Exec.IVC.Lane.Key28Schedule.cursor_next
#audit_axioms ProtogaLattice.Exec.IVC.Lane.Key28Schedule.witnessLen_le
#audit_axioms ProtogaLattice.Exec.IVC.Lane.Key28Transcript.key28StateHash_eq
#audit_axioms ProtogaLattice.Exec.IVC.Lane.Key28Transcript.readDraws_of_widths
#audit_axioms ProtogaLattice.Exec.IVC.Lane.Key28Transcript.operations_widths
#audit_axioms ProtogaLattice.Exec.IVC.Lane.Key28Transcript.readDraws_run
#audit_axioms ProtogaLattice.Exec.IVC.Lane.Key28Transcript.replay_available
#audit_axioms ProtogaLattice.Exec.IVC.Lane.Key28File.inverseValue_mle
#audit_axioms ProtogaLattice.Exec.IVC.Lane.Key28File.terminal_iff
#audit_axioms ProtogaLattice.Exec.IVC.Lane.Key28File.aggregate_relation
#audit_axioms ProtogaLattice.Exec.IVC.Lane.Key28File.fresh_tables_zero
#audit_axioms ProtogaLattice.Exec.IVC.Lane.Key28File.clear
#audit_axioms ProtogaLattice.Exec.IVC.Lane.Key28File.replayRead_iff
#audit_axioms ProtogaLattice.Exec.IVC.Lane.Key28File.File.pre
#audit_axioms ProtogaLattice.Exec.IVC.Lane.Key28File.witnesses
#audit_axioms ProtogaLattice.Exec.IVC.Lane.Key28File.replayRead_canonical
#audit_axioms ProtogaLattice.Exec.IVC.Lane.Key28File.read_pre
#audit_axioms ProtogaLattice.Exec.IVC.Key28.stockFits_batch
#audit_axioms ProtogaLattice.Exec.IVC.Key28.claims_le
#audit_axioms ProtogaLattice.Exec.Septenary.product_eq private_in ProtogaLattice.Proofs.IVC.Scheme.Septenary
#audit_axioms ProtogaLattice.Exec.Septenary.inv7_divisible
#audit_axioms ProtogaLattice.Exec.Septenary.inv7_candidates
#audit_axioms ProtogaLattice.Exec.Septenary.inv7_centre
#audit_axioms ProtogaLattice.Exec.Septenary.septenary_step
#audit_axioms ProtogaLattice.Exec.Septenary.inv7Test_iff
#audit_axioms ProtogaLattice.Exec.Septenary.wordProduct_eq
#audit_axioms ProtogaLattice.Exec.Septenary.wordTest_eq
#audit_axioms ProtogaLattice.Exec.Septenary.wordTest_candidate
#audit_axioms ProtogaLattice.Exec.Septenary.inv7_select
#audit_axioms ProtogaLattice.Exec.Septenary.septenary_balDigits

#audit_axioms ProtogaLattice.Exec.Circuit.Key28Claims.v2Key28_augmented
#audit_axioms ProtogaLattice.Exec.Circuit.Key28Claims.v2Key28_base

#audit_axioms ProtogaLattice.Export.LanePackageKey28.xc_eq

#audit_axioms ProtogaLattice.Exec.Circuit.Key28.andThen_main
#audit_axioms ProtogaLattice.Exec.Circuit.Key28.mapOut_main
#audit_axioms ProtogaLattice.Exec.Circuit.Key28.draw_main
#audit_axioms ProtogaLattice.Exec.Circuit.Key28.gadget_main
#audit_axioms ProtogaLattice.Exec.Circuit.Key28.ops_eq
#audit_axioms ProtogaLattice.Exec.Circuit.Key28.lastCol_eq
#audit_axioms ProtogaLattice.Exec.Circuit.Key28.program_eq
#audit_axioms ProtogaLattice.Exec.Circuit.Key28.circuit_eq

#audit_axioms ProtogaLattice.Exec.Circuit.Key28.lanePubSize_linked_key28
#audit_axioms ProtogaLattice.Exec.Circuit.Key28.gadget_sized
#audit_axioms ProtogaLattice.Exec.Circuit.Key28.transcript_sized
#audit_axioms ProtogaLattice.Exec.Circuit.Key28.verifier_sized
#audit_axioms ProtogaLattice.Exec.Circuit.Key28.sized

#audit_axioms ProtogaLattice.Exec.Circuit.SamplerContract.read_agree
#audit_axioms ProtogaLattice.Exec.Circuit.SamplerContract.transcript_pre
#audit_axioms ProtogaLattice.Exec.Circuit.SamplerContract.verifier_pre
#audit_axioms ProtogaLattice.Exec.Circuit.SamplerContract.fold_pre
#audit_axioms ProtogaLattice.Exec.Circuit.SamplerContract.fPrime_pre

#audit_axioms ProtogaLattice.Exec.Circuit.SamplerContract.AuxBelow.mono
#audit_axioms ProtogaLattice.Exec.Circuit.SamplerContract.absorbs_depend
#audit_axioms ProtogaLattice.Exec.Circuit.SamplerContract.transcript_depends
#audit_axioms ProtogaLattice.Exec.Circuit.SamplerContract.verifier_depends
#audit_axioms ProtogaLattice.Exec.Circuit.SamplerContract.fold_depends
#audit_axioms ProtogaLattice.Exec.Circuit.SamplerContract.fPrime_depends

#audit_axioms ProtogaLattice.Exec.Circuit.v2Key28_chainApp_fits
#audit_axioms ProtogaLattice.Exec.Circuit.Key28.depends
#audit_axioms ProtogaLattice.Exec.Circuit.Key28.transition
#audit_axioms ProtogaLattice.Exec.Circuit.Key28.nonce_read
#audit_axioms ProtogaLattice.Exec.Circuit.Key28.first_read
#audit_axioms ProtogaLattice.Exec.Circuit.Key28.pre_with_slots
#audit_axioms ProtogaLattice.Exec.Circuit.Key28.pre_from_eval
#audit_axioms ProtogaLattice.Exec.Circuit.Key28.pre
#audit_axioms ProtogaLattice.Exec.Circuit.Key28.dimensions
#audit_axioms ProtogaLattice.Exec.Circuit.Key28.block_zi
#audit_axioms ProtogaLattice.Exec.Circuit.Key28.witness_step
#audit_axioms ProtogaLattice.Exec.Circuit.v2Key28_fprime_sound
#audit_axioms ProtogaLattice.Exec.Circuit.v2Key28_fprime_encodes
#audit_axioms ProtogaLattice.Exec.Circuit.Key28.reach
#audit_axioms ProtogaLattice.Exec.Circuit.v2Key28_radix_encoding
#audit_axioms ProtogaLattice.Exec.Circuit.Key28.baseTransition
#audit_axioms ProtogaLattice.Exec.Circuit.v2Key28_fprime_base

#audit_axioms ProtogaLattice.Exec.IVC.Key28.error_withForm
#audit_axioms ProtogaLattice.Exec.IVC.Key28.error_le

#audit_axioms ProtogaLattice.Exec.IVC.Key28.chain_rounds
#audit_axioms ProtogaLattice.Exec.IVC.Key28.grid_units
#audit_axioms ProtogaLattice.Exec.IVC.Key28.grid_tree_size
#audit_axioms ProtogaLattice.Exec.IVC.Key28.grid_error
#audit_axioms ProtogaLattice.Exec.IVC.Key28.grid_card
#audit_axioms ProtogaLattice.Exec.IVC.Key28.beta_le
#audit_axioms ProtogaLattice.Exec.IVC.Key28.extraction

#audit_axioms ProtogaLattice.Exec.IVC.Key28.fresh_write
#audit_axioms ProtogaLattice.Exec.IVC.Key28.running_bound
#audit_axioms ProtogaLattice.Exec.IVC.Key28.transition
#audit_axioms ProtogaLattice.Exec.IVC.Key28.sound
#audit_axioms ProtogaLattice.Exec.IVC.Key28.complete_on
#audit_axioms ProtogaLattice.Exec.IVC.v2Key28Lane_circuitSound
#audit_axioms ProtogaLattice.Exec.IVC.v2Key28Lane_run
#audit_axioms ProtogaLattice.Exec.IVC.v2Key28Lane_reverse
#audit_axioms ProtogaLattice.Exec.IVC.v2Key28Lane_terminal
#audit_axioms ProtogaLattice.Exec.IVC.v2Key28Lane_complete
#audit_axioms ProtogaLattice.Exec.IVC.v2Key28Lane_knowledgeSound_compressed

#audit_axioms ProtogaLattice.Params.Key28Binding.bounds
#audit_axioms ProtogaLattice.Params.Key28Binding.digit_bound
#audit_axioms ProtogaLattice.Params.Key28Binding.q15_card
#audit_axioms ProtogaLattice.Params.Key28Binding.error_lt
#audit_axioms ProtogaLattice.Params.Key28Binding.success
#audit_axioms ProtogaLattice.Params.Key28Binding.geometric
#audit_axioms ProtogaLattice.Params.Key28Binding.search_cost
#audit_axioms ProtogaLattice.Params.Key28Binding.calls_le
#audit_axioms ProtogaLattice.Params.Key28Binding.knowledge
#audit_axioms ProtogaLattice.Params.Key28Binding.q15_knowledge

#audit_axioms ProtogaLattice.Params.v2Key28_bounds_below_ceiling
#audit_axioms ProtogaLattice.Exec.Compress.Lane.error_le_key28
#audit_axioms ProtogaLattice.Exec.Compress.Lane.v2Key28_compress_error_128

#audit_axioms ProtogaLattice.Params.v2Key28_parameters
#audit_axioms ProtogaLattice.Params.v2Key28_step_knowledgeError_lt

#audit_axioms ProtogaLattice.Tests.ExecV2Key28.paramsAndGate
#audit_axioms ProtogaLattice.Tests.ExecV2Key28.compressError
#audit_axioms ProtogaLattice.Tests.ExecV2Key28.laneBindKnowledge
#audit_axioms ProtogaLattice.Tests.ExecV2Key28.laneBindNonVacuous
#audit_axioms ProtogaLattice.Tests.ExecV2Key28.laneBase
#audit_axioms ProtogaLattice.Tests.ExecV2Key28.laneFPrime
#audit_axioms ProtogaLattice.Tests.ExecV2Key28.stepReplay
#audit_axioms ProtogaLattice.Tests.ExecV2Key28.laneComplete
#audit_axioms ProtogaLattice.Tests.ExecV2Key28.laneTerminal
#audit_axioms ProtogaLattice.Tests.ExecV2Key28.treeExtraction
#audit_axioms ProtogaLattice.Tests.ExecV2Key28.betaBound
#audit_axioms ProtogaLattice.Tests.ExecV2Key28.betaCeiling
#audit_axioms ProtogaLattice.Tests.ExecV2Key28.samplerTransition
#audit_axioms ProtogaLattice.Tests.ExecV2Key28.circuitSound
#audit_axioms ProtogaLattice.Tests.ExecV2Key28.laneKnowledgeSound
#audit_axioms ProtogaLattice.Tests.ExecV2Key28.parameterBinding
#audit_axioms ProtogaLattice.Tests.ExecV2Key28.multiRunLayout
#audit_axioms ProtogaLattice.Tests.ExecV2Key28.stockBatches
#audit_axioms ProtogaLattice.Tests.ExecV2Key28.laneCompressedKnowledgeSound
#audit_axioms ProtogaLattice.Exec.Circuit.Key28.advice_sound
#audit_axioms ProtogaLattice.Exec.Circuit.Key28.circuit_valid
#audit_axioms ProtogaLattice.Exec.Circuit.Key28.decode_encode
#audit_axioms ProtogaLattice.Exec.Circuit.Key28.fprime_valid
#audit_axioms ProtogaLattice.Exec.Circuit.Key28.gadget_pass
#audit_axioms ProtogaLattice.Exec.Circuit.Key28.honest_initial
#audit_axioms ProtogaLattice.Exec.Circuit.Key28.inputStatement_pos
#audit_axioms ProtogaLattice.Exec.Circuit.Key28.passes_iff
#audit_axioms ProtogaLattice.Exec.Circuit.Key28.replay_bound
#audit_axioms ProtogaLattice.Exec.Circuit.Key28.replay_eq
#audit_axioms ProtogaLattice.Exec.Circuit.Key28.stmt_eval
#audit_axioms ProtogaLattice.Exec.Circuit.Key28.transcript_valid
#audit_axioms ProtogaLattice.Exec.Circuit.Key28.valid_read
#audit_axioms ProtogaLattice.Exec.Circuit.q15Passes_iff
#audit_axioms ProtogaLattice.Exec.Circuit.v2Key28FsVerify_bound
#audit_axioms ProtogaLattice.Exec.Circuit.v2Key28FsVerify_encode
#audit_axioms ProtogaLattice.Exec.Compress.Lane.cells_laneEntryBase
#audit_axioms ProtogaLattice.Exec.Compress.Lane.claim_ringsBase
#audit_axioms ProtogaLattice.Exec.Compress.Lane.claim_soundBase
#audit_axioms ProtogaLattice.Exec.Compress.Lane.form_evalABase
#audit_axioms ProtogaLattice.Exec.Compress.Lane.form_evalKBase
#audit_axioms ProtogaLattice.Exec.Compress.Lane.freshCheck_truthBase
#audit_axioms ProtogaLattice.Exec.Compress.Lane.freshRowBase_binEquiv
#audit_axioms ProtogaLattice.Exec.Compress.Lane.freshTruthBase
#audit_axioms ProtogaLattice.Exec.Compress.Lane.freshTruthBase_final
#audit_axioms ProtogaLattice.Exec.Compress.Lane.freshTruthBase_start
#audit_axioms ProtogaLattice.Exec.Compress.Lane.freshBase_valid
#audit_axioms ProtogaLattice.Exec.Compress.Lane.laneFormBase_point
#audit_axioms ProtogaLattice.Exec.Compress.Lane.laneRowsBase_val
#audit_axioms ProtogaLattice.Exec.Compress.Lane.matrixSpec_laneVerifierBase
#audit_axioms ProtogaLattice.Exec.Compress.Lane.mle_freshRowBase
#audit_axioms ProtogaLattice.Exec.Compress.Lane.right_commitBase
#audit_axioms ProtogaLattice.Exec.Compress.Lane.right_evalABase
#audit_axioms ProtogaLattice.Exec.Compress.Lane.right_evalKBase
#audit_axioms ProtogaLattice.Exec.Compress.Lane.ringLeft_commitBase
#audit_axioms ProtogaLattice.Exec.Compress.Lane.ringLeft_evalABase
#audit_axioms ProtogaLattice.Exec.Compress.Lane.ringLeft_evalKBase
#audit_axioms ProtogaLattice.Exec.Compress.Lane.runRowsBase_entry
#audit_axioms ProtogaLattice.Exec.Compress.Lane.runRowsBase_rows
#audit_axioms ProtogaLattice.Exec.IVC.Key28.advance_ready
#audit_axioms ProtogaLattice.Exec.IVC.Key28.adversary_steps
#audit_axioms ProtogaLattice.Exec.IVC.Key28.challenges_eq
#audit_axioms ProtogaLattice.Exec.IVC.Key28.fold_complete
#audit_axioms ProtogaLattice.Exec.IVC.Key28.fold_ready
#audit_axioms ProtogaLattice.Exec.IVC.Key28.frame_advice
#audit_axioms ProtogaLattice.Exec.IVC.Key28.freshTree_of_whole
#audit_axioms ProtogaLattice.Exec.IVC.Key28.fresh_of_tree
#audit_axioms ProtogaLattice.Exec.IVC.Key28.fresh_read
#audit_axioms ProtogaLattice.Exec.IVC.Key28.gate_bound
#audit_axioms ProtogaLattice.Exec.IVC.Key28.registeredSetup_lookups
#audit_axioms ProtogaLattice.Exec.IVC.Key28.verifyRegisteredBits_gate
#audit_axioms ProtogaLattice.Exec.IVC.Key28.nc7_bound
#audit_axioms ProtogaLattice.Exec.IVC.Key28.premises
#audit_axioms ProtogaLattice.Exec.IVC.Key28.ready_transition
#audit_axioms ProtogaLattice.Exec.IVC.Key28.run_ready
#audit_axioms ProtogaLattice.Exec.IVC.Key28.start_ready
#audit_axioms ProtogaLattice.Exec.IVC.Lane.RadixCompressSetup.clear_of_layout
#audit_axioms ProtogaLattice.Exec.IVC.Lane.RadixCompressSetup.game_avoids
#audit_axioms ProtogaLattice.Exec.IVC.Lane.RadixCompressSetup.game_densityLe
#audit_axioms ProtogaLattice.Exec.IVC.Lane.RadixCompressSetup.game_ends
#audit_axioms ProtogaLattice.Exec.IVC.Lane.RadixCompressSetup.sound
#audit_axioms ProtogaLattice.Exec.IVC.Lane.radixFreshOK_of
#audit_axioms ProtogaLattice.Exec.IVC.key28_clear
#audit_axioms ProtogaLattice.Exec.IVC.key28_decider
#audit_axioms ProtogaLattice.Exec.IVC.key28_encodes
#audit_axioms ProtogaLattice.Exec.IVC.key28_link
#audit_axioms ProtogaLattice.Exec.IVC.key28_profile
#audit_axioms ProtogaLattice.Exec.IVC.key28_transition
#audit_axioms ProtogaLattice.Exec.LaneLayoutC.toRq_entryCBase
#audit_axioms ProtogaLattice.Exec.LaneLayoutC.toRq_rowValCBase
#audit_axioms ProtogaLattice.Exec.freshRelLane_of_honestBase
#audit_axioms ProtogaLattice.Exec.laneDecideBase_iff
#audit_axioms ProtogaLattice.Exec.laneInitAcc_validBase
#audit_axioms ProtogaLattice.Exec.toLaneAcc_laneOut_honestBase
#audit_axioms ProtogaLattice.Exec.toMv_laneVPolyBase
#audit_axioms ProtogaLattice.Exec.toRq_laneRowsCBase
#audit_axioms ProtogaLattice.Exec.toRq_laneValCBase
#audit_axioms ProtogaLattice.Exec.toSpec_laneHonestClaimsCBase
#audit_axioms ProtogaLattice.Exec.toSpec_laneScCBase
#audit_axioms ProtogaLattice.Exec.toZ_pubZCBase
#audit_axioms ProtogaLattice.Protocols.IVC.Chain.split_transfer
#audit_axioms ProtogaLattice.Exec.IVC.key28_transfer
#audit_axioms ProtogaLattice.Exec.IVC.Key28.terminal
#audit_axioms ProtogaLattice.Exec.IVC.Key28.terminal_for

#audit_axioms ProtogaLattice.Exec.Compress.Lane.claimCheck_honestBase
#audit_axioms ProtogaLattice.Exec.Compress.Lane.claims_completeBase
#audit_axioms ProtogaLattice.Exec.Compress.Lane.claims_decideBase
#audit_axioms ProtogaLattice.Exec.Compress.Lane.claims_soundBase
#audit_axioms ProtogaLattice.Exec.Compress.Lane.compress_soundBase
#audit_axioms ProtogaLattice.Exec.Compress.Lane.countsNonzero_paramsBase
#audit_axioms ProtogaLattice.Exec.Compress.Lane.entryCellsBase_three
#audit_axioms ProtogaLattice.Exec.Compress.Lane.freshBase_zero
#audit_axioms ProtogaLattice.Exec.Compress.Lane.freshCCSTableBase_three
#audit_axioms ProtogaLattice.Exec.Compress.Lane.freshCheck_honestBase
#audit_axioms ProtogaLattice.Exec.Compress.Lane.freshRowBase_three
#audit_axioms ProtogaLattice.Exec.Compress.Lane.freshTablesBase_three
#audit_axioms ProtogaLattice.Exec.Compress.Lane.freshZBase_three
#audit_axioms ProtogaLattice.Exec.Compress.Lane.honestValuesBase_three
#audit_axioms ProtogaLattice.Exec.Compress.Lane.laneFormBase_three
#audit_axioms ProtogaLattice.Exec.Compress.Lane.laneRowsBase_three
#audit_axioms ProtogaLattice.Exec.Compress.Lane.laneVerifierBase_three
#audit_axioms ProtogaLattice.Exec.Compress.Lane.paramsBase_three
#audit_axioms ProtogaLattice.Exec.Compress.Lane.runRowsBase_three
#audit_axioms ProtogaLattice.Exec.IVC.Lane.CompressSetup.Premises.toRadix
#audit_axioms ProtogaLattice.Exec.IVC.Lane.CompressSetup.game_three
#audit_axioms ProtogaLattice.Exec.IVC.Lane.RadixCompressSetup.clear_of_checks
#audit_axioms ProtogaLattice.Exec.IVC.Lane.RadixCompressSetup.complete
#audit_axioms ProtogaLattice.Exec.IVC.Lane.radixFreshOK_spec
#audit_axioms ProtogaLattice.Exec.LaneLayoutC.colDigCBase_three
#audit_axioms ProtogaLattice.Exec.LaneLayoutC.colDigC_eqBase
#audit_axioms ProtogaLattice.Exec.LaneLayoutC.colValCBase_three
#audit_axioms ProtogaLattice.Exec.LaneLayoutC.entryCBase_three
#audit_axioms ProtogaLattice.Exec.LaneLayoutC.rowValCBase_three
#audit_axioms ProtogaLattice.Exec.LaneLayoutC.rowValC_eq_mulVecRingBase
#audit_axioms ProtogaLattice.Exec.LaneLayoutC.rowVal_foldrBase
#audit_axioms ProtogaLattice.Exec.laneDecideBase_three
#audit_axioms ProtogaLattice.Exec.laneDecide_initBase
#audit_axioms ProtogaLattice.Exec.laneHonestClaimsCBase_three
#audit_axioms ProtogaLattice.Exec.laneRowsCBase_three
#audit_axioms ProtogaLattice.Exec.laneScCBase_three
#audit_axioms ProtogaLattice.Exec.laneValCBase_three
#audit_axioms ProtogaLattice.Exec.pubZCBase_three
