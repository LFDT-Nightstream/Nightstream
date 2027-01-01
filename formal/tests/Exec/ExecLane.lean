import ProtogaLattice
import tests.Meta.AxiomAudit

/-!
# DR-030's executable step on the lane cube

DR-030 (`paper/decisions/DR-030-hybrid-encoding.md`, unit H3) builds the executable layer of the
step on the lane cube in `Implementation/Folding/Lane/Computation/` and ties it to the spec (`Spec/Folding/Lane/`). Each
`def … : Prop` states one claim and the `theorem` after it proves it from the library, for every
oracle and accumulator digest (`LaneHash`), so for DR-008's in particular.

* `StackTwistForms`, `StackProofEncoding`, `StackProofPayloads`: v1's ring twist and DR-027's
  stacked claim's products, executable, are the spec's; a proof decodes exactly from its own
  encoding of `stackProofLen` bytes, the payloads the transcript absorbs.
* `LaneEncodes`: the layout's encoding decodes to the assignment on every column of positive width,
  with coefficients in `{−1, 0, 1}` when each column of positive width fits its span, and every
  column of width `0` but the constant decodes to `0`.
* `LaneSpanLayout`: DR-033's span layout (`spanLayoutC`), the lanes packed in column order: a
  column of positive width has `w`
  digits or is a `lane` span's with one; when the elements fit, every column before
  `head + |spans|` but the constant has a digit; and its words in `pp` determine its head and
  spans.
* `LaneRowsAgree`: a row's ring value, read over `R_q`, is the spec's `laneRowVal`.
* `LaneFSVerifyAccepts`: the verifier accepts exactly when the fold index is below `L`, the proof
  decodes and `laneAccepts` accepts at the derived path; its output read over `R_q` is the spec's
  `laneStepOut`. `LaneFSVerifyStep`: it accepts with an output in `LaneAccRel` at `w` exactly when
  `LaneStepAccepts` holds at the derived tuple. `LaneFSRejectsLength`: a proof of another length is
  rejected.
* `LaneFSHonest`: the honest prover is accepted, `LaneStepAccepts` holds for `laneStepHonest`, and
  the output is in `LaneAccRel` with bound `γ + T(b − 1)` and has `e = 0`.
* `LaneDecideAgrees`: the final check accepts exactly the accumulators in `LaneAccRel`.
* `LaneRunDecides`: every step of an honest run is accepted and the last state passes the final
  check.

The `#guard` lines are tests, not proofs. They run two honest steps over `q = 2^64 − 59` with
`ℤ_q[X]/(X^4 + 1)`, two elements and `boolCCS 3` on `bitLayoutC 2 1`, from the starting state:
every step is accepted, the final check accepts the last state at `2 T (b − 1)` and rejects it with
`e` changed, and the second proof with any byte of its values plus one is rejected.

`vectors/lane_fs/` and `vectors/lane_run/` (`Export.LaneFs`, `Export.LaneRun`) run the step at
`ℤ_q[X]/(X^64 + 1)`; this file checks that every theorem their files name exists.
-/

namespace ProtogaLattice.Tests.ExecLane

open ProtogaLattice.Math ProtogaLattice.Relations ProtogaLattice.RoK ProtogaLattice.Protocols
  ProtogaLattice.Exec
open scoped Matrix

/-! ## The layout -/

/-- The layout's encoding decodes to the assignment on every column of positive width, its
coefficients are in `{−1, 0, 1}` when every column of positive width fits its span, and every
column of width `0` but the constant decodes to `0`. -/
def LaneEncodes : Prop :=
  ∀ (q N ℓz m : ℕ) [Fact q.Prime] [NeZero N] (L : LaneLayoutC ℓz m N)
    (z : Fin (2 ^ ℓz) → Fin q),
    (∀ c, c ≠ (fun _ => false) → 1 ≤ L.span.width c →
      L.decodeLaneC (L.encodeLaneC z) (binEquiv ℓz c) = z (binEquiv ℓz c)) ∧
    ((∀ c, 1 ≤ L.span.width c → |centre (z (binEquiv ℓz c))| ≤ balReach 3 1 (L.span.width c)) →
      ∀ k, RqC.infNorm (L.encodeLaneC z k) ≤ 1) ∧
    ∀ c, c ≠ (fun _ => false) → L.span.width c = 0 → L.decodeLaneC (L.encodeLaneC z) (binEquiv ℓz c) = 0

theorem laneEncodes : LaneEncodes := fun _ _ _ _ _ _ L z =>
  ⟨fun c hc hw => L.decodeLaneC_encodeLaneC z c hc hw, fun h k => L.infNorm_encodeLaneC_le z h k,
    fun c hc h0 => L.decodeLaneC_of_width_zero _ c hc h0⟩

/-- DR-033's span layout of `2^{ℓz}` columns on `m` elements, the lanes packed in column order: a
column of positive width has `w` digits, or is a `lane` span's with one digit; when the layout's
elements fit in `m`, every column before `head + |spans|` but the constant has a digit; and its
words in `pp` determine its head and its spans. -/
def LaneSpanLayout : Prop :=
  (∀ (ℓz m N w head : ℕ) [NeZero N] (spans : List Span) (c : Fin ℓz → Bool),
    (1 ≤ (spanLayoutC ℓz m N w head spans).span.width c →
      (spanLayoutC ℓz m N w head spans).span.width c = w ∨
        (head ≤ binEquiv ℓz c ∧ spans[(binEquiv ℓz c : ℕ) - head]? = some .lane ∧
          (spanLayoutC ℓz m N w head spans).span.width c = 1)) ∧
    (c ≠ (fun _ => false) → 1 ≤ w → (binEquiv ℓz c : ℕ) < head + spans.length →
      spanElements N w head spans ≤ m → 1 ≤ (spanLayoutC ℓz m N w head spans).span.width c)) ∧
  ∀ (head head' : ℕ) (spans spans' : List Span), spanWords head spans = spanWords head' spans' →
    head = head' ∧ spans = spans'

theorem laneSpanLayout : LaneSpanLayout :=
  ⟨fun _ _ _ _ _ _ _ _ => ⟨spanLayoutC_width, fun hc h1 hcol hm => spanLayoutC_width_pos hc h1 hcol hm⟩,
    fun _ _ _ _ h => spanWords_injective h⟩

/-- Row `y`'s ring value `M_l(y, 0) u + ∑_k entry(l, y, k) w_k`, read over `R_q`, is the spec's. -/
def LaneRowsAgree : Prop :=
  ∀ (q N ℓn ℓz m s : ℕ) [Fact q.Prime] [NeZero N] (L : LaneLayoutC ℓz m N)
    (cs : FqCCS q (2 ^ ℓn) (2 ^ ℓz) s) (l : Fin s) (u : RqC q N) (w : Fin m → RqC q N)
    (y : Fin ℓn → Bool),
    RqC.toRq (L.rowValC cs l u w (binEquiv ℓn y)) =
      laneRowVal (negaRingTwist q N) (L.span.toLayout q) cs.toSpec l (RqC.toRq u)
        (fun k => RqC.toRq (w k)) y

theorem laneRowsAgree : LaneRowsAgree := fun _ _ _ _ _ _ _ _ L cs l u w y =>
  L.toRq_rowValC cs l u w y

/-! ## The verifier -/

/-- The verifier accepts exactly when the fold index is below `L`, the proof decodes and
`laneAccepts` accepts at the derived path, and then outputs `laneOut`; that output read over `R_q`
is the spec's `laneStepOut`, for a layout of `M ≥ N` slots. -/
def LaneFSVerifyAccepts : Prop :=
  ∀ (q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t : ℕ) [NeZero q] [Fact q.Prime] [Fact (NonSquare q r)] [NeZero N],
    N ≤ M → ∀ (b : ℕ) (xof : LaneHash q r N κ ℓ₀ ℓ₁ s ℓ₂ t)
    (cs : FqCCS q (2 ^ (ℓ₀ + ℓ₁)) (2 ^ ℓz) s) (L : ℕ) (idx : (Fin ℓ₀ → Bool) ≃ Fin M)
    (bits : Fin (s + 2) ↪ (Fin ℓ₂ → Bool)) (st : LaneStatement q r N κ ℓ₀ ℓ₁ s ℓ₂ t cs.w)
    (bs : List UInt8) (out : LaneAccC (RqC q N) (Fq2 q r) κ ℓ₀ ℓ₁ s ℓ₂ t N × ℕ),
    (laneFsVerify xof cs b L idx bits st bs = some out ↔
      st.index < L ∧
        ∃ π : StackProof q r N ℓ₀ ℓ₁ (mergedKh b cs.degree) (mergedKh b cs.degree) (s + 2) t,
          decodeStackProof N ℓ₀ ℓ₁ (mergedKh b cs.degree) (mergedKh b cs.degree) (s + 2) t bs =
            some π ∧
          laneAccepts (negaCoeffRep q N) (negaCtTwist (Fq2 q r) N) idx Fq2.basis
            (negaRingTwist q N) bits b cs.toSpec cs.pubSet (cs.pubVals st.state)
            (toLaneAcc idx bits st.acc) (laneChallenges xof st π).α
            (laneChallenges xof st π).βlo (laneChallenges xof st π).γ
            (laneChallenges xof st π).ρ (laneChallenges xof st π).lam
            (laneRoundPolys idx bits st.acc (laneChallenges xof st π) π) π.v1 π.v0
            (fun c => RqC.toRq (π.Y1 c)) (fun c => RqC.toRq (π.Y0 c)) ∧
          out = (laneOut idx bits st (laneChallenges xof st π) π, st.index + 1)) ∧
    ∀ {kh m : ℕ} (ch : StackChallenges q r N ℓ₀ (ℓ₀ + ℓ₁) ℓ₂)
      (π : StackProof q r N ℓ₀ ℓ₁ kh kh (s + 2) t) (g : Fin (ℓ₀ + ℓ₁) → Polynomial (Fq2 q r))
      (wt : Fin m → NegaQ q N),
      toLaneAcc idx bits (laneOut idx bits st ch π) =
        laneStepOut (negaCoeffRep q N) (negaCtTwist (Fq2 q r) N) idx Fq2.basis
          (negaRingTwist q N) bits (toLaneAcc idx bits st.acc) (fun i => RqC.toRq (st.fresh i))
          (π.toSpec g wt) (stackTuple ch)

theorem laneFSVerifyAccepts : LaneFSVerifyAccepts :=
  fun _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ hM _ xof cs L idx bits st bs out =>
    ⟨laneFsVerify_eq_some_iff xof cs L idx bits st bs out,
      fun ch π g wt => toLaneAcc_laneOut hM idx bits st ch π g wt⟩

/-- The verifier accepts with an output in `LaneAccRel` at `w` exactly when the fold index is below
`L`, the proof decodes and `LaneStepAccepts` holds at the derived tuple, for the prover that the
proof denotes. -/
def LaneFSVerifyStep : Prop :=
  ∀ (q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t : ℕ) [NeZero q] [Fact q.Prime] [Fact (NonSquare q r)] [NeZero N],
    N ≤ M → ∀ (b : ℕ) (lay : LaneLayoutC ℓz (2 ^ ℓ₁) N) (xof : LaneHash q r N κ ℓ₀ ℓ₁ s ℓ₂ t)
    (cs : FqCCS q (2 ^ (ℓ₀ + ℓ₁)) (2 ^ ℓz) s) (L : ℕ) (idx : (Fin ℓ₀ → Bool) ≃ Fin M)
    (bits : Fin (s + 2) ↪ (Fin ℓ₂ → Bool)) (st : LaneStatement q r N κ ℓ₀ ℓ₁ s ℓ₂ t cs.w)
    (bs : List UInt8) (Nm : NormModel (NegaQ q N)) (A : Matrix (Fin κ) (Fin (2 ^ ℓ₁)) (NegaQ q N))
    (γ : ℕ) (w : Fin (2 ^ ℓ₁) → NegaQ q N),
    (∃ out, laneFsVerify xof cs b L idx bits st bs = some out ∧
        LaneAccRel Fq2.basis (negaRingTwist q N) (binEquiv ℓ₁) (lay.span.toLayout q) Nm A
          (cs.toSpec.priv cs.pubSet) γ (toLaneAcc idx bits out.1) w) ↔
      st.index < L ∧
        ∃ π : StackProof q r N ℓ₀ ℓ₁ (mergedKh b cs.degree) (mergedKh b cs.degree) (s + 2) t,
          decodeStackProof N ℓ₀ ℓ₁ (mergedKh b cs.degree) (mergedKh b cs.degree) (s + 2) t bs =
            some π ∧
          LaneStepAccepts (negaCoeffRep q N) (negaCtTwist (Fq2 q r) N) idx Fq2.basis
            (negaRingTwist q N) (binEquiv ℓ₁) (lay.span.toLayout q) bits Nm A b γ cs.toSpec
            cs.pubSet (cs.pubVals st.state) (toLaneAcc idx bits st.acc)
            (fun i => RqC.toRq (st.fresh i))
            (π.toSpec (laneRoundPolys idx bits st.acc (laneChallenges xof st π) π) w)
            (stackTuple (laneChallenges xof st π))

theorem laneFSVerifyStep : LaneFSVerifyStep :=
  fun _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ hM _ lay xof cs L idx bits st bs Nm A γ w =>
    laneFsVerify_laneStepAccepts hM lay xof cs L idx bits st bs Nm A γ w

/-- A proof of any other length than `stackProofLen` is rejected. -/
def LaneFSRejectsLength : Prop :=
  ∀ (q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t : ℕ) [NeZero q] [Fact q.Prime] [Fact (NonSquare q r)] [NeZero N]
    (xof : LaneHash q r N κ ℓ₀ ℓ₁ s ℓ₂ t) (cs : FqCCS q (2 ^ (ℓ₀ + ℓ₁)) (2 ^ ℓz) s) (b L : ℕ)
    (idx : (Fin ℓ₀ → Bool) ≃ Fin M) (bits : Fin (s + 2) ↪ (Fin ℓ₂ → Bool))
    (st : LaneStatement q r N κ ℓ₀ ℓ₁ s ℓ₂ t cs.w) (bs : List UInt8),
    bs.length ≠
        stackProofLen N ℓ₀ ℓ₁ (mergedKh b cs.degree) (mergedKh b cs.degree) (s + 2) t →
      laneFsVerify xof cs b L idx bits st bs = none

theorem laneFSRejectsLength : LaneFSRejectsLength :=
  fun _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ xof cs b L idx bits st _ h =>
    laneFsVerify_eq_none_of_length xof cs b L idx bits st h

/-! ## The honest step and run -/

/-- The honest step, from `lane_step_complete`: for a fresh witness in `CCSFreshRelLane` with bound
`b − 1` and an accumulator witness in `LaneAccRel` with bound `γ`, the verifier accepts the honest
proof, `LaneStepAccepts` holds for `laneStepHonest`, and the output is in `LaneAccRel` with bound
`γ + T(b − 1)` at `w_0 + c w_1`, with `e = 0`. -/
def LaneFSHonest : Prop :=
  ∀ (q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t : ℕ) [NeZero q] [Fact q.Prime] [Fact (NonSquare q r)] [NeZero N],
    q ≤ 2 ^ 64 → 5 ≤ q → N ≤ M → ∀ {b : ℕ}, 1 ≤ b →
    ∀ (Ch : ChallengeSet (negaNorm q N)), (∀ x ∈ Math.negaChallenges q N 2, x ∈ Ch.C) →
    ∀ (xof : LaneHash q r N κ ℓ₀ ℓ₁ s ℓ₂ t) (cs : FqCCS q (2 ^ (ℓ₀ + ℓ₁)) (2 ^ ℓz) s) (L : ℕ)
      (lay : LaneLayoutC ℓz (2 ^ ℓ₁) N) (idx : (Fin ℓ₀ → Bool) ≃ Fin M)
      (bits : Fin (s + 2) ↪ (Fin ℓ₂ → Bool)) (A : Matrix (Fin κ) (Fin (2 ^ ℓ₁)) (NegaQ q N))
      (st : LaneStatement q r N κ ℓ₀ ℓ₁ s ℓ₂ t cs.w), st.index < L →
    ∀ (w0 w1 : Fin (2 ^ ℓ₁) → RqC q N) {γ : ℕ},
      CCSFreshRelLane (negaCoeffRep q N) (negaNorm q N) A (lay.span.toLayout q) cs.toSpec
        cs.pubSet (cs.pubVals st.state) (b - 1) (fun i => RqC.toRq (st.fresh i))
        (fun i => RqC.toRq (w1 i)) →
      LaneAccRel Fq2.basis (negaRingTwist q N) (binEquiv ℓ₁) (lay.span.toLayout q) (negaNorm q N)
        A (cs.toSpec.priv cs.pubSet) γ (toLaneAcc idx bits st.acc) (fun i => RqC.toRq (w0 i)) →
      let P := laneHonestClaimsC b lay idx bits cs st.state st.acc w0 w1
      let π := laneFsProof xof b cs.degree idx bits st P
      let ch := laneChallenges xof st π
      laneFsVerify xof cs b L idx bits st (laneFsProve xof b cs.degree idx bits st P) =
          some (laneOut idx bits st ch π, st.index + 1) ∧
        LaneStepAccepts (negaCoeffRep q N) (negaCtTwist (Fq2 q r) N) idx Fq2.basis
          (negaRingTwist q N) (binEquiv ℓ₁) (lay.span.toLayout q) bits (negaNorm q N) A b
          (γ + Ch.T * (b - 1)) cs.toSpec cs.pubSet (cs.pubVals st.state)
          (toLaneAcc idx bits st.acc) (fun i => RqC.toRq (st.fresh i))
          (laneStepHonest (negaCoeffRep q N) (negaCtTwist (Fq2 q r) N) idx Fq2.basis
            (negaRingTwist q N) (binEquiv ℓ₁) (lay.span.toLayout q) bits b cs.toSpec cs.pubSet
            (cs.pubVals st.state) (toLaneAcc idx bits st.acc) (fun i => RqC.toRq (st.fresh i))
            (fun i => RqC.toRq (w0 i)) fun i => RqC.toRq (w1 i))
          (stackTuple ch) ∧
        LaneAccRel Fq2.basis (negaRingTwist q N) (binEquiv ℓ₁) (lay.span.toLayout q)
          (negaNorm q N) A (cs.toSpec.priv cs.pubSet) (γ + Ch.T * (b - 1))
          (toLaneAcc idx bits (laneOut idx bits st ch π))
          ((fun i => RqC.toRq (w0 i)) + RqC.toRq ch.c • fun i => RqC.toRq (w1 i)) ∧
        (laneOut idx bits st ch π).e = 0

theorem laneFSHonest : LaneFSHonest :=
  fun _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ hq h5 hM _ hb Ch hC xof cs L lay idx bits A st hL w0 w1 _
    hw1 hw0 => laneFsVerify_honest hq h5 hM hb Ch hC xof cs L lay idx bits A st hL w0 w1 hw1 hw0

/-- The final check accepts exactly the accumulators in DR-030's relation with that bound, for the
key read over `R_q`. -/
def LaneDecideAgrees : Prop :=
  ∀ (q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t : ℕ) [Fact q.Prime] [Fact (NonSquare q r)] [NeZero N]
    (L : LaneLayoutC ℓz (2 ^ ℓ₁) N) (idx : (Fin ℓ₀ → Bool) ≃ Fin M)
    (bits : Fin (s + 2) ↪ (Fin ℓ₂ → Bool)) (cs : FqCCS q (2 ^ (ℓ₀ + ℓ₁)) (2 ^ ℓz) s)
    (A : Matrix (Fin κ) (Fin (2 ^ ℓ₁)) (RqC q N)) (bound : ℕ)
    (a : LaneAccC (RqC q N) (Fq2 q r) κ ℓ₀ ℓ₁ s ℓ₂ t N) (w : Fin (2 ^ ℓ₁) → RqC q N),
    laneDecide L idx bits cs A bound a w = true ↔
      LaneAccRel Fq2.basis (negaRingTwist q N) (binEquiv ℓ₁) (L.span.toLayout q) (negaNorm q N)
        (A.map RqC.toRq) (cs.toSpec.priv cs.pubSet) bound (toLaneAcc idx bits a)
        fun j => RqC.toRq (w j)

theorem laneDecideAgrees : LaneDecideAgrees :=
  fun _ _ _ _ _ _ _ _ _ _ _ _ _ _ L idx bits cs A bound a w => laneDecide_iff L idx bits cs A bound a w

/-- From the starting state, every honest step is accepted and the final check accepts the last
state with any bound of at least `k T (b − 1)`, for fresh witnesses of norm below `b` whose
decodings, with the public columns set, satisfy the CCS. -/
def LaneRunDecides : Prop :=
  ∀ (q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t : ℕ) [NeZero q] [Fact q.Prime] [Fact (NonSquare q r)] [NeZero N],
    q ≤ 2 ^ 64 → 5 ≤ q → N ≤ M → ∀ {b : ℕ}, 1 ≤ b →
    ∀ (Ch : ChallengeSet (negaNorm q N)), (∀ x ∈ Math.negaChallenges q N 2, x ∈ Ch.C) →
    ∀ (xof : LaneHash q r N κ ℓ₀ ℓ₁ s ℓ₂ t) (cs : FqCCS q (2 ^ (ℓ₀ + ℓ₁)) (2 ^ ℓz) s)
      (lay : LaneLayoutC ℓz (2 ^ ℓ₁) N) (idx : (Fin ℓ₀ → Bool) ≃ Fin M)
      (bits : Fin (s + 2) ↪ (Fin ℓ₂ → Bool)) (A : Matrix (Fin κ) (Fin (2 ^ ℓ₁)) (RqC q N))
      (pp : List UInt8) (L : ℕ)
      (ws : List ((Fin (cs.w + cs.w) → Fin q) × (Fin (2 ^ ℓ₁) → RqC q N))),
      (∀ p ∈ ws, (∀ j, RqC.infNorm (p.2 j) ≤ b - 1) ∧ cs.satC (pubZC lay cs p.1 p.2) = true) →
      ws.length ≤ L → ∀ {bound : ℕ}, ws.length * (Ch.T * (b - 1)) ≤ bound →
      let run := laneHonestRun xof cs b lay idx bits A pp laneInitState ws
      (∀ p ∈ run.1, (laneFsVerify xof cs b L idx bits p.1 p.2).isSome) ∧
        laneDecide lay idx bits cs A bound run.2.acc run.2.w = true

theorem laneRunDecides : LaneRunDecides :=
  fun _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ hq h5 hM _ hb Ch hC xof cs lay idx bits A pp L ws hws hlen _
    hbound => laneHonestRun_decide hq h5 hM hb Ch hC xof cs lay idx bits A pp L ws hws hlen hbound

/-! ## Two honest steps over `ℤ_q[X]/(X^4 + 1)` -/

section Toy

open Export (q)
open Export.Fs (nr boolCCS kap)

local instance : Fact q.Prime := ⟨Params.v1_prime⟩

local instance : Fact (NonSquare q nr) := ⟨nonSquare_v1⟩

/-- The toy ring `ℤ_q[X]/(X^4 + 1)`. -/
abbrev R4 := RqC q 4

/-- The coefficient layout `{0,1}^2 ≃ Fin 4`. -/
def idx2 : (Fin 2 → Bool) ≃ Fin 4 :=
  binEquiv 2

/-- `boolCCS 3`'s `s + 2 = 5` readings at the points `bits(k)` of `{0,1}^3`. -/
def bits5 : Fin 5 ↪ (Fin 3 → Bool) :=
  binBits (by decide)

/-- Each of the 7 bits on its own lane of 2 elements of 4 coefficients. -/
def lay : LaneLayoutC 3 (2 ^ 1) 4 :=
  bitLayoutC 2 1

/-- `boolCCS 3`: its 8 rows are the 8 lanes. -/
def cs : FqCCS q (2 ^ (2 + 1)) (2 ^ 3) 3 :=
  boolCCS 3

/-- DR-008's hashes at these sizes, under DR-007's words with `N = 4`, `κ = 2`, `m = 2` and
`n = 6`. -/
def xof : LaneHash q nr 4 kap 2 1 3 3 1 :=
  laneHash Duplex.v1 { Params.v1 with N := 4, κ := kap, m := 2 ^ 1, n := 3 * 2 }.words 4 kap 2 1
    (mergedKh 2 cs.degree) 3 3 1 0

/-- A commitment key: entry `(i, j)` has coefficient `k` equal to `1000003 i + 7919 j + 31 k + 1`. -/
def keyA : Matrix (Fin kap) (Fin (2 ^ 1)) R4 :=
  fun i j => RqC.ofFn fun k => Fin.ofNat q (1000003 * i.val + 7919 * j.val + 31 * k.val + 1)

/-- The assignment `(1, b_1, …, b_7)` with `b_i` bit `i` of `n`. -/
def assign (n : ℕ) : Fin (2 ^ 3) → Fin q :=
  fun i => if i.val = 0 then 1 else Fin.ofNat q (n / 2 ^ (i.val - 1) % 2)

/-- A step's public state (empty) and its fresh witness, the layout's encoding. -/
def input (n : ℕ) : (Fin (cs.w + cs.w) → Fin q) × (Fin (2 ^ 1) → R4) :=
  (cs.pubOf (assign n), lay.encodeLaneC (assign n))

/-- The run of two honest steps on the bits of `77` and `42`. -/
def run : List (LaneStatement q nr 4 kap 2 1 3 3 1 cs.w × List UInt8) ×
    LaneRunState q nr 4 kap 2 1 3 3 1 (2 ^ 1) :=
  laneHonestRun xof cs 2 lay idx2 bits5 keyA (Duplex.bytesOfElems ([1, 2, 3, 4] : List (Fin q)))
    laneInitState [input 77, input 42]

def verifies (st : LaneStatement q nr 4 kap 2 1 3 3 1 cs.w) (bs : List UInt8) : Bool :=
  (laneFsVerify xof cs 2 64 idx2 bits5 st bs).isSome

/-- `bs` with byte `i` plus one. -/
def bump (bs : List UInt8) (i : ℕ) : List UInt8 :=
  bs.set i (bs.getD i 0 + 1)

#guard cs.satC (assign 77) && cs.satC (assign 42)
#guard List.ofFn (pubZC lay cs (input 77).1 (input 77).2) == List.ofFn (assign 77)
#guard run.1.length == 2 && run.1.all fun p => verifies p.1 p.2
#guard laneDecide lay idx2 bits5 cs keyA (2 * 128) run.2.acc run.2.w
#guard !laneDecide lay idx2 bits5 cs keyA (2 * 128) { run.2.acc with e := run.2.acc.e + 1 } run.2.w
-- The values start after the `3` rounds of `max(2b, deg + 1) = 4` elements of `E`, 16 bytes each.
#guard match run.1 with
  | _ :: (st, bs) :: _ => (List.range (2 * 5 * 16)).all fun i => !verifies st (bump bs (192 + i))
  | _ => false

end Toy

-- Every theorem a lane vector file names exists.
/-! ## DR-027's stacked claims and proof, which the step on the lane cube reads -/

section Stacked

open ProtogaLattice.Exec

/-- v1's ring twist and the stacked claim's products, executable, are the spec's
(`Implementation.Folding.Stack.Twist` at `negaRingTwist`), over `E = F_q[u]/(u² − r)` with the basis `1, u` and
`R_q = ℤ_q[X]/(X^N + 1)` read through `RqC.toRq`: the twist `negaTwRC c` is `negaTwR` of the
coefficients, `twRC C a` is coordinate `a` of the multiplier `G_C`, `ctRC y = ct(y_0) + ct(y_1) u`,
and `mulCoordC C y` is the product `G_C · y` by its coordinates. -/
def StackTwistForms : Prop :=
  ∀ (q r N : ℕ) [Fact q.Prime] [Fact (NonSquare q r)] [NeZero N],
    (∀ c : Fin N → Fin q, RqC.toRq (negaTwRC c) = negaTwR fun t => toZ (c t)) ∧
    (∀ (C : Fin N → Fq2 q r) (a : Fin 2),
      RqC.toRq (twRC C a) = twR Fq2.basis (negaRingTwist q N) C a) ∧
    (∀ y : Fin 2 → RqC q N,
      (ctRC y : Fq2 q r) = ctR (negaCoeffRep q N) Fq2.basis fun a => RqC.toRq (y a)) ∧
    ∀ (C : Fin N → Fq2 q r) (y : Fin 2 → RqC q N),
      (fun a => RqC.toRq (mulCoordC C y a)) =
        mulCoord Fq2.basis (negaRingTwist q N) C fun b => RqC.toRq (y b)

theorem stackTwistForms : StackTwistForms := by
  intro q r N _ _ _
  exact ⟨negaTwRC_eq, twRC_eq, ctRC_eq, mulCoordC_eq⟩

/-- A proof decodes exactly from its own encoding, and that encoding has `stackProofLen` bytes. -/
def StackProofEncoding : Prop :=
  ∀ (q r D ℓ₀ ℓ₁ kl kh J t : ℕ), q ≤ 2 ^ 64 → ∀ (bs : List UInt8)
    (π : StackProof q r D ℓ₀ ℓ₁ kl kh J t),
    (decodeStackProof D ℓ₀ ℓ₁ kl kh J t bs = some π ↔ encodeStackProof π = bs) ∧
      (encodeStackProof π).length = stackProofLen D ℓ₀ ℓ₁ kl kh J t

theorem stackProofEncoding : StackProofEncoding := fun _ _ _ _ _ _ _ _ _ hq bs π =>
  ⟨decodeStackProof_eq_some_iff hq bs π, length_encodeStackProof π⟩

/-- The proof's bytes are the payloads that the transcript absorbs after the statement, in order:
each round's message, the values `v_1` then `v_0` (`sum/values`), the claims `Ŷ_1` then `Ŷ_0`
(`sum/claims`), and `F` (`fold/F`). -/
def StackProofPayloads : Prop :=
  ∀ (q r D ℓ₀ ℓ₁ kl kh J t : ℕ) (π : StackProof q r D ℓ₀ ℓ₁ kl kh J t),
    encodeStackProof π = π.roundBytes.flatten ++ π.valueBytes ++ π.claimBytes ++ RqC.encodeVec π.F

theorem stackProofPayloads : StackProofPayloads := fun _ _ _ _ _ _ _ _ _ π => by
  simp only [encodeStackProof, StackProof.roundBytes, StackProof.valueBytes, StackProof.claimBytes,
    encodeFn, List.flatten_append, List.append_assoc]

end Stacked

open Lean Elab Command in
run_cmd do
  let env ← getEnv
  for n in Export.LaneFs.allTheorems ++ Export.LaneRun.allTheorems ++
      Export.LaneGolden.allTheorems do
    unless env.contains n.toName do
      throwError m!"lane vector files name {n}, which does not exist"

/-! ## Axiom audit: targets and every library theorem of `Implementation/Folding/Lane/Computation/` -/

#audit_axioms ProtogaLattice.Tests.ExecLane.laneEncodes
#audit_axioms ProtogaLattice.Tests.ExecLane.stackTwistForms
#audit_axioms ProtogaLattice.Tests.ExecLane.stackProofEncoding
#audit_axioms ProtogaLattice.Tests.ExecLane.stackProofPayloads
#audit_axioms ProtogaLattice.Tests.ExecLane.laneRowsAgree
#audit_axioms ProtogaLattice.Tests.ExecLane.laneSpanLayout
#audit_axioms ProtogaLattice.Tests.ExecLane.laneFSVerifyAccepts
#audit_axioms ProtogaLattice.Tests.ExecLane.laneFSVerifyStep
#audit_axioms ProtogaLattice.Tests.ExecLane.laneFSRejectsLength
#audit_axioms ProtogaLattice.Tests.ExecLane.laneFSHonest
#audit_axioms ProtogaLattice.Tests.ExecLane.laneDecideAgrees
#audit_axioms ProtogaLattice.Tests.ExecLane.laneRunDecides
-- Implementation.Folding.Lane.Computation.Layout
#audit_axioms ProtogaLattice.Exec.LaneLayoutC.toZ_weightC
#audit_axioms ProtogaLattice.Exec.LaneLayoutC.toZ_decodeLaneC
#audit_axioms ProtogaLattice.Exec.LaneLayoutC.coeff_encodeLaneC_lane
#audit_axioms ProtogaLattice.Exec.LaneLayoutC.decodeLaneC_encodeLaneC
#audit_axioms ProtogaLattice.Exec.LaneLayoutC.infNorm_encodeLaneC_le
#audit_axioms ProtogaLattice.Exec.LaneLayoutC.toRq_entryC
#audit_axioms ProtogaLattice.Exec.LaneLayoutC.toRq_rowValC
#audit_axioms ProtogaLattice.Exec.zcoeff_negaTwRC
#audit_axioms ProtogaLattice.Exec.negaTwRC_add
#audit_axioms ProtogaLattice.Exec.negaTwRC_mul
#audit_axioms ProtogaLattice.Exec.negaTwRC_zero
#audit_axioms ProtogaLattice.Exec.RqC.scale_zero_left
#audit_axioms ProtogaLattice.Exec.RqC.scale_add_left
#audit_axioms ProtogaLattice.Exec.RqC.scale_mul_left
#audit_axioms ProtogaLattice.Exec.RqC.scale_sum
#audit_axioms ProtogaLattice.Exec.LaneLayoutC.rowVal_foldr
#audit_axioms ProtogaLattice.Exec.LaneLayoutC.rowValC_eq_mulVecRing
#audit_axioms ProtogaLattice.Exec.RqC.zcoeff_sum
#audit_axioms ProtogaLattice.Exec.negaTwRC_sumFin
#audit_axioms ProtogaLattice.Exec.LaneLayoutC.colDigC_eq
#audit_axioms ProtogaLattice.Exec.LaneLayoutC.decodeLaneC_of_width_zero
#audit_axioms ProtogaLattice.Exec.spanWords_injective
#audit_axioms ProtogaLattice.Exec.spanLanes_cons
#audit_axioms ProtogaLattice.Exec.spanLanes_append
#audit_axioms ProtogaLattice.Exec.spanLanes_take_succ
#audit_axioms ProtogaLattice.Exec.spanLanes_take_le
#audit_axioms ProtogaLattice.Exec.spanLanes_take_le_self
#audit_axioms ProtogaLattice.Exec.spanPlace_cases
#audit_axioms ProtogaLattice.Exec.head_end_le
#audit_axioms ProtogaLattice.Exec.spanPlace_end_le
#audit_axioms ProtogaLattice.Exec.spanPlace_lt
#audit_axioms ProtogaLattice.Exec.spanWidth_le
#audit_axioms ProtogaLattice.Exec.spanWidth_cut
#audit_axioms ProtogaLattice.Exec.spanWidth_eq
#audit_axioms ProtogaLattice.Exec.spanLane_injective
#audit_axioms ProtogaLattice.Exec.spanAt_lanes
#audit_axioms ProtogaLattice.Exec.spanFind_place
#audit_axioms ProtogaLattice.Exec.spanOwner_lane
#audit_axioms ProtogaLattice.Exec.spanLayoutC_width_apply
#audit_axioms ProtogaLattice.Exec.spanLayoutC_lane
#audit_axioms ProtogaLattice.Exec.spanLayoutC_width
#audit_axioms ProtogaLattice.Exec.spanLayoutC_width_pos
-- Implementation.Folding.Lane.Computation.Verifier
#audit_axioms ProtogaLattice.Exec.laneCfOfC_eq
#audit_axioms ProtogaLattice.Exec.toRqLin_laneToLinC
#audit_axioms ProtogaLattice.Exec.kCoeffLC_eq
#audit_axioms ProtogaLattice.Exec.ctAtC_mul_eq_sum
#audit_axioms ProtogaLattice.Exec.zcoeff_mul_mono_zero
#audit_axioms ProtogaLattice.Exec.kCoeffLC_eq_twRead
#audit_axioms ProtogaLattice.Exec.laneWt0C_eq
#audit_axioms ProtogaLattice.Exec.laneWtKC_eq
#audit_axioms ProtogaLattice.Exec.laneCfOf_wtC
#audit_axioms ProtogaLattice.Exec.laneFinalVC_eq
#audit_axioms ProtogaLattice.Exec.laneHolds_iff
-- Implementation.Folding.Lane.Computation.Prover
#audit_axioms ProtogaLattice.Exec.claimsOfTab_eq
#audit_axioms ProtogaLattice.Exec.ringRows_eq private_in ProtogaLattice.Implementation.Folding.Lane.Computation.Prover
#audit_axioms ProtogaLattice.Exec.laneValC_eq_laneValRows private_in ProtogaLattice.Implementation.Folding.Lane.Computation.Prover
#audit_axioms ProtogaLattice.Exec.toRq_laneValC
#audit_axioms ProtogaLattice.Exec.toZ_pubZC
#audit_axioms ProtogaLattice.Exec.toMv_laneVPoly
#audit_axioms ProtogaLattice.Exec.getElem_laneTabs_eq
#audit_axioms ProtogaLattice.Exec.getElem_laneTabs_cf
#audit_axioms ProtogaLattice.Exec.getElem_laneTabs_ccs
#audit_axioms ProtogaLattice.Exec.getElem_laneTabs_k
#audit_axioms ProtogaLattice.Exec.getElem_laneTabs_eh
#audit_axioms ProtogaLattice.Exec.getElem_laneTabs_cf0
#audit_axioms ProtogaLattice.Exec.getElem_laneTabs_e
#audit_axioms ProtogaLattice.Exec.getElem_laneTabs_v
#audit_axioms ProtogaLattice.Exec.toV_laneTExpr
#audit_axioms ProtogaLattice.Exec.toSpec_laneScC
#audit_axioms ProtogaLattice.Exec.laneCfC_eq
#audit_axioms ProtogaLattice.Exec.stackProver_ext
#audit_axioms ProtogaLattice.Exec.toSpec_laneHonestC
-- Implementation.Folding.Lane.Computation.Decide
#audit_axioms ProtogaLattice.Exec.toRq_laneRowsC
#audit_axioms ProtogaLattice.Exec.laneDecide_iff
#audit_axioms ProtogaLattice.Exec.laneInitAcc_valid
#audit_axioms ProtogaLattice.Exec.laneDecide_init
-- Implementation.Folding.Lane.Computation.Step
#audit_axioms ProtogaLattice.Exec.laneStatementTranscript_track
#audit_axioms ProtogaLattice.Exec.laneChallengesS_eq
#audit_axioms ProtogaLattice.Exec.laneChallenges_eq_laneChallengesS
#audit_axioms ProtogaLattice.Exec.laneHash_oracle
-- Implementation.Folding.Lane.Computation.StepSpec
#audit_axioms ProtogaLattice.Exec.laneChallenges_order
#audit_axioms ProtogaLattice.Exec.laneChallenges_lam_congr
#audit_axioms ProtogaLattice.Exec.laneChallenges_sigma_congr
#audit_axioms ProtogaLattice.Exec.laneFsVerify_eq_some_iff_holds
#audit_axioms ProtogaLattice.Exec.laneFsVerify_eq_some_iff
#audit_axioms ProtogaLattice.Exec.laneFsVerify_eq_none_of_length
#audit_axioms ProtogaLattice.Exec.laneFsCheck_eq_error_iff
#audit_axioms ProtogaLattice.Exec.toLaneAcc_laneOut
#audit_axioms ProtogaLattice.Exec.laneStepAccepts_toSpec_iff
#audit_axioms ProtogaLattice.Exec.laneFsVerify_laneStepAccepts
#audit_axioms ProtogaLattice.Exec.toLaneC_laneHonestClaimsC
#audit_axioms ProtogaLattice.Exec.laneRoundBytes_eq
#audit_axioms ProtogaLattice.Exec.laneFsProof_spec
#audit_axioms ProtogaLattice.Exec.laneFsProof_msgs
#audit_axioms ProtogaLattice.Exec.vAccL_toLaneAcc
#audit_axioms ProtogaLattice.Exec.laneFsVerify_fsProve
#audit_axioms ProtogaLattice.Exec.hfoldHonest_lane_eq_zero
#audit_axioms ProtogaLattice.Exec.toLaneAcc_laneOut_honest
#audit_axioms ProtogaLattice.Exec.laneFsVerify_honest
-- Implementation.Folding.Lane.Computation.RunSpec
#audit_axioms ProtogaLattice.Exec.freshRelLane_of_honest
#audit_axioms ProtogaLattice.Exec.laneHonestStep_complete
#audit_axioms ProtogaLattice.Exec.laneHonestRun_complete
#audit_axioms ProtogaLattice.Exec.laneHonestRun_decide


-- Library theorems the deleted stacked tests audited (DR-030's unit H6e)
-- ?
#audit_axioms ProtogaLattice.Exec.Circuit.run_absorb'
#audit_axioms ProtogaLattice.Exec.Circuit.run_squeeze'
-- Proofs.CCS.Computation.Fresh
#audit_axioms ProtogaLattice.Exec.freshRel_of_honest
-- Implementation.Circuits.Assembly.Block
#audit_axioms ProtogaLattice.Exec.Circuit.AppCircuit.block_complete
#audit_axioms ProtogaLattice.Exec.Circuit.AppCircuit.block_sound
-- Implementation.Nebula.Circuit.MemorySize
#audit_axioms ProtogaLattice.Exec.Circuit.isZeroCircuit_sized
-- Implementation.Folding.Stack.Computation.Acc
#audit_axioms ProtogaLattice.Exec.mulCoordCoeffC_eq
-- Implementation.Folding.Stack.Computation.Reads
#audit_axioms ProtogaLattice.Exec.readCfC_eq
#audit_axioms ProtogaLattice.Exec.stackCfC_eq
#audit_axioms ProtogaLattice.Exec.stackClaimC_eq
-- Implementation.Folding.Stack.Computation.StepSpec
#audit_axioms ProtogaLattice.Exec.decodeStackProof_encodeStackProof
#audit_axioms ProtogaLattice.Exec.decodeStackProof_eq_some_iff
#audit_axioms ProtogaLattice.Exec.length_encodeStackProof
#audit_axioms ProtogaLattice.Exec.length_of_decodeStackProof
-- Implementation.Folding.Stack.Computation.Twist
#audit_axioms ProtogaLattice.Exec.ctRC_eq
#audit_axioms ProtogaLattice.Exec.mulCoordC_eq
#audit_axioms ProtogaLattice.Exec.negaTwRC_eq
#audit_axioms ProtogaLattice.Exec.laneMultiplier_coeff
#audit_axioms ProtogaLattice.Exec.twRC_eq

end ProtogaLattice.Tests.ExecLane
