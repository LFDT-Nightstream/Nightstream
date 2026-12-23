import ProtogaLattice.Proofs.IVC.Scheme.V2Key28
import ProtogaLattice.Proofs.Parameters.Key28Binding

/-! # Binding, whole-witness tree extraction and conditional reverse extraction at rank 16 -/

namespace ProtogaLattice.Claims.IVC

open Exec Exec.Circuit Exec.IVC Math Relations Protocols Protocols.IVC Compression.Game Finset

attribute [local instance high] neZero_64
attribute [local instance] fact_nonSquare_v1
set_option maxRecDepth 20000
set_option maxHeartbeats 1000000

theorem v2Key28Lane_grid_error :
    RoK.knowledgeError (Key28.key28RoundList (boxQ15ChallengeSet 27 (by decide)).C.card) < 1 / 2 ^ 120 :=
  Exec.IVC.Key28.grid_error

section Binding

open Params

theorem v2Key28Lane_bind_bounds :
    Key28Binding.threshold < 1 / 2 ^ 120 ∧ Key28Binding.threshold * Key28Binding.cap = 3 ∧
    6 * 128 * 24576 * 4096 < adps16Ceiling :=
  Key28Binding.bounds

theorem v2Key28Lane_bind_knowledge {q : ℕ} [Fact q.Prime] {E : Type*} [Field E] [Algebra (ZMod q) E]
    (S : Finset E) (Ch : ChallengeSet (negaNorm q 64)) {ℓ₁ ℓz s : ℕ} (ℓ₂ : ℕ)
    (cs : FieldCCS (ZMod q) (6 + ℓ₁) ℓz s)
    (hS : #S = v1Modulus ^ 2) (hC : 35 * 5 ^ 64 / 100 ≤ #Ch.C)
    (hU : laneUnits 6 ℓ₁ 4 cs.degree + ℓ₂ ≤ 255) :
    Key28Binding.Knowledge S Ch ℓ₂ cs :=
  Key28Binding.knowledge S Ch ℓ₂ cs hS hC hU

theorem v2Key28Lane_bind_q15 {E : Type*} [Field E] [Algebra (ZMod v1Modulus) E]
    (S : Finset E) {ℓ₁ ℓz s : ℕ} (cs : FieldCCS (ZMod v1Modulus) (6 + ℓ₁) ℓz s)
    (hS : #S = v1Modulus ^ 2) (hℓ : ℓ₁ ≤ 18) (hd : cs.degree ≤ 7) :
    Key28Binding.Knowledge S Key28Binding.q15 3 cs :=
  Key28Binding.q15_knowledge S cs hS hℓ hd

end Binding

section Tree

variable {ℓz : ℕ} (X : Key28Shape ℓz)

theorem v2Key28Lane_extraction (deg : X.dk.cs.degree = 7) :
    let C := Key28.chain X
    let R := NegaQ Params.v1Modulus 64
    let E := Fq2 Params.v1Modulus 2
    ∀ (st : List (StackTuple R E 6 24 3) → StackPick R E 6 24 3) (_valid : C.ValidStrategy st)
    {L : ℕ} (tr : LaneTree Params.v1Modulus R E 16 6 18 ℓz 3 (2 ^ 18) 6 2 1 L)
    (h : List (StackTuple R E 6 24 3)) (inst : StackAccInst R E 16 24 4 64 2 1)
    (_accepted : C.Accepts inst tr),
    CollOKWholeL2 C st Key28.beta h inst tr ∧
      (C.AllZero st h inst tr →
        LaneAccRelWholeL2 C.bE C.rt C.pos C.lay C.A
          (C.cs.priv C.P) (100663296 + (L : ℝ) * 27 * 12288)
          inst (laneExt C st h inst tr) ∧
        FreshOKWholeL2 C st 12288 h inst tr ∧ Key28.FreshTree X st h inst tr) :=
  Key28.extraction X deg

theorem v2Key28Lane_beta {j : ℕ} (hj : j ≤ 64) :
    Key28.beta j ≤ Params.v2Key28.wholeL2MSIS.β :=
  Key28.beta_le hj

end Tree

variable {ℓz : ℕ} (h8 : 4 + 4 < 2 ^ ℓz) (seed : List UInt8) (B : Block Params.v1Modulus 4) (spans : List Span)

theorem v2Key28Lane_circuitSound (fits : V2Key28LaneFits h8 B spans) :
    (v2Key28LaneScheme h8 seed B spans).CircuitSound (v2Key28LaneRelations h8 seed B spans) :=
  Exec.IVC.v2Key28Lane_circuitSound h8 seed B spans fits

theorem v2Key28Lane_knowledgeSound (fits : V2Key28LaneFits h8 B spans) :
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
        n * ε * Fintype.card ch.last.Tape :=
  Exec.IVC.v2Key28Lane_reverse h8 seed B spans fits

open Math Protocols Compression.Verifier in
theorem v2Key28_compress_error {ℓz n : ℕ}
    (A : Matrix (Fin 16) (Fin (2 ^ 18)) (NegaQ Params.v1Modulus (2 ^ 6)))
    (L : Fin n → SpanLayout ℓz (2 ^ 18) (2 ^ 6))
    (cs : Fin n → FieldCCS (ZMod Params.v1Modulus) (6 + 18) ℓz 4)
    (bound : Fin n → ℕ) (table : Fin n → Bool) (layout : Compress.Layout n)
    (vf : VerifierData (Exec.IVC.Key28.compression A L cs bound table layout))
    (fit : vf.columnVars = 2 ∧ (∀ c, (layout.witness c).vars ≤ 24) ∧
      (∀ c, bound c ≤ 24576) ∧ n ≤ 128 ∧ layout.spanVars ≤ 31) :
    error vf ≤ 1 / 2 ^ 120 :=
  Exec.IVC.Key28.error_le A L cs bound table layout vf fit

variable {k : ℕ} (c : Fin k) (cfg : Key28.Config k) (wire : List UInt8)

open Classical in
theorem v2Key28Lane_knowledgeSound_compressed (fits : V2Key28LaneFits h8 B spans) :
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
            Fintype.card ch.last.Tape :=
  Exec.IVC.v2Key28Lane_knowledgeSound_compressed h8 seed B spans fits c cfg wire

end ProtogaLattice.Claims.IVC
