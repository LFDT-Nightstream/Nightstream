import ProtogaLattice.Implementation.Folding.Lane.Computation.Step
import ProtogaLattice.Implementation.Folding.Stack.Computation.StepSpec
import ProtogaLattice.Spec.Folding.Lane.Step

/-!
# DR-030: the step on the lane cube, non-interactive: what its verifier accepts, and its prover

Decision record: `paper/decisions/DR-030-hybrid-encoding.md`, section 3, for `Implementation.Folding.Lane.Computation.Step`, as
DR-027's `Implementation.Folding.Stack.Computation.StepSpec`. The spec is `Spec.Folding.Lane.Step` (`LaneStepAccepts`,
`laneStepOut`, `lane_step_complete`) at the instance of `Implementation.Folding.Lane.Computation.Verifier`. The proof's encoding
lemmas, the tuple `stackTuple` and the spec prover `StackProof.toSpec` are DR-027's.

* `laneChallenges_order`: `λ⃗` is read after the round messages and the values, `σ` and `δ` after
  the claims, so `λ⃗` does not depend on the claims or `F` (`laneChallenges_lam_congr`,
  `laneChallenges_sigma_congr`).
* `laneFsVerify_eq_some_iff`: the verifier accepts exactly when the fold index is below `L`, the
  proof decodes, and `laneAccepts` accepts at the derived path; it then outputs `laneOut`.
* `toLaneAcc_laneOut`: the output read over `R_q` is the spec's `laneStepOut`.
  `laneFsVerify_laneStepAccepts`: the verifier accepts with an output in `LaneAccRel` at `w`
  exactly when `LaneStepAccepts` holds at the derived tuple.
* `laneFsProof_spec`: the verifier derives from the prover's proof the prover's own challenges.
  `laneFsVerify_fsProve`: completeness for any prover by its claims that passes `laneAccepts` on
  every path. `laneFsVerify_honest`, from `lane_step_complete`: the honest proof is accepted, its
  output is the spec's `laneStepOut`, in `LaneAccRel` with bound `γ + T(b − 1)` at `w_0 + c w_1`,
  and its `e` is `0`.
-/

namespace ProtogaLattice.Exec

variable (radix : ℕ)

open MvPolynomial Finset ProtogaLattice.Math ProtogaLattice.Relations ProtogaLattice.RoK
  ProtogaLattice.Protocols

variable {q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t : ℕ} [NeZero q]

/-! ## The order of the challenges -/

/-- The transcript through the sum-check: the statement's absorbs, `α`, `β_lo` and `γ`, then each
round's message and its challenge. It reads the round messages and nothing else of the proof. -/
def laneRoundsT {w : ℕ} (xof : LaneHash q r N κ ℓ₀ ℓ₁ s ℓ₂ t)
    (st : LaneStatement q r N κ ℓ₀ ℓ₁ s ℓ₂ t w) (rounds : List (List UInt8)) : Transcript :=
  let H := xof.toFS.oracle
  let tr₁ := ((laneStatementTranscript xof.digest st).squeeze H "sum/alpha" kindE (ℓ₀ + ℓ₁)
    (16 * (ℓ₀ + ℓ₁))).2
  let tr₂ := (tr₁.squeeze H "sum/beta" kindE ℓ₀ (16 * ℓ₀)).2
  let tr₃ := (tr₂.squeeze H "sum/gamma" kindE 1 16).2
  (scRounds (q := q) (r := r) H "sum/round" "sum/r" tr₃ rounds).2

/-- The order of DR-027's section 7: `λ⃗` is read from the oracle on the transcript through the
sum-check with the values `v_1`, `v_0` absorbed last; `σ` on that transcript with `λ⃗`'s request and
then the claims `Ŷ_1`, `Ŷ_0` absorbed, and `δ` after it. -/
theorem laneChallenges_order {kh J w : ℕ} (xof : LaneHash q r N κ ℓ₀ ℓ₁ s ℓ₂ t)
    (st : LaneStatement q r N κ ℓ₀ ℓ₁ s ℓ₂ t w) (π : StackProof q r N ℓ₀ ℓ₁ kh kh J t) :
    let Tlam := laneRoundsT xof st π.roundBytes ++
      [⟨.absorb, labelBytes "sum/values", π.valueBytes⟩,
        ⟨.squeeze, labelBytes "sum/lambda", kindE :: wordBytes 4 ℓ₂⟩]
    let Tσ := Tlam ++ [⟨.absorb, labelBytes "sum/claims", π.claimBytes⟩,
        ⟨.squeeze, labelBytes "fold/sigma", kindC :: wordBytes 4 1⟩]
    (laneChallenges xof st π).lam = sampleEs q r ℓ₂ (xof.toFS.oracle Tlam (16 * ℓ₂)) ∧
      (laneChallenges xof st π).σ = sampleChallenge q N (xof.toFS.oracle Tσ (8 * 5)) ∧
      (laneChallenges xof st π).δ = sampleChallenge q N (xof.toFS.oracle
        (Tσ ++ [⟨.squeeze, labelBytes "fold/delta", kindC :: wordBytes 4 1⟩]) (8 * 5)) := by
  intro Tlam Tσ
  set H := xof.toFS.oracle
  obtain ⟨αb, tr₁, h1⟩ : ∃ a tr, (laneStatementTranscript xof.digest st).squeeze H
      "sum/alpha" kindE (ℓ₀ + ℓ₁) (16 * (ℓ₀ + ℓ₁)) = (a, tr) := ⟨_, _, rfl⟩
  obtain ⟨βb, tr₂, h2⟩ : ∃ a tr, tr₁.squeeze H "sum/beta" kindE ℓ₀ (16 * ℓ₀) = (a, tr) :=
    ⟨_, _, rfl⟩
  obtain ⟨γb, tr₃, h3⟩ : ∃ a tr, tr₂.squeeze H "sum/gamma" kindE 1 16 = (a, tr) := ⟨_, _, rfl⟩
  obtain ⟨rs, tr₄, h4⟩ : ∃ (rs : List (Fq2 q r)) (tr : Transcript),
      scRounds (q := q) (r := r) H "sum/round" "sum/r" tr₃ π.roundBytes = (rs, tr) :=
    ⟨_, _, rfl⟩
  have hT : laneRoundsT xof st π.roundBytes = tr₄ := by
    simp only [laneRoundsT, H, h1, h2, h3, h4]
  refine ⟨?_, ?_, ?_⟩ <;>
    · simp only [Tσ, Tlam, hT, laneChallenges, H, h1, h2, h3, h4]
      simp only [Transcript.squeeze, Transcript.absorb, List.append_assoc, List.cons_append,
        List.nil_append]

/-- `λ⃗` depends on the proof only through the round messages and the values. -/
theorem laneChallenges_lam_congr {kh J w : ℕ} (xof : LaneHash q r N κ ℓ₀ ℓ₁ s ℓ₂ t)
    (st : LaneStatement q r N κ ℓ₀ ℓ₁ s ℓ₂ t w) {π π' : StackProof q r N ℓ₀ ℓ₁ kh kh J t}
    (hr : π.roundBytes = π'.roundBytes) (hv : π.valueBytes = π'.valueBytes) :
    (laneChallenges xof st π).lam = (laneChallenges xof st π').lam := by
  rw [(laneChallenges_order xof st π).1, (laneChallenges_order xof st π').1, hr, hv]

/-- `σ` and `δ` depend on the proof only through the round messages, the values and the
claims. -/
theorem laneChallenges_sigma_congr {kh J w : ℕ} (xof : LaneHash q r N κ ℓ₀ ℓ₁ s ℓ₂ t)
    (st : LaneStatement q r N κ ℓ₀ ℓ₁ s ℓ₂ t w) {π π' : StackProof q r N ℓ₀ ℓ₁ kh kh J t}
    (hr : π.roundBytes = π'.roundBytes) (hv : π.valueBytes = π'.valueBytes)
    (hc : π.claimBytes = π'.claimBytes) :
    (laneChallenges xof st π).σ = (laneChallenges xof st π').σ ∧
      (laneChallenges xof st π).δ = (laneChallenges xof st π').δ := by
  obtain ⟨-, h1, h2⟩ := laneChallenges_order xof st π
  obtain ⟨-, h1', h2'⟩ := laneChallenges_order xof st π'
  exact ⟨by rw [h1, h1', hr, hv, hc], by rw [h2, h2', hr, hv, hc]⟩

/-! ## The verifier -/

variable [Fact q.Prime] [Fact (NonSquare q r)] [NeZero N]

/-- DR-003's basis `bE` of `E = F_q[u]/(u^2 − r)`: `1, u`. -/
local notation "bF" => (Fq2.basis : Module.Basis (Fin 2) (ZMod q) (Fq2 q r))

/-- The representative of `R_q` (`Protocols.negaCoeffRep`). -/
local notation "crT" => negaCoeffRep q N

/-- The constant-term identity of `X^N + 1` over `E` (`Protocols.negaCtTwist`). -/
local notation "ctwT" => negaCtTwist (Fq2 q r) N

/-- The ring twist of `X^N + 1` (`Protocols.negaRingTwist`). -/
local notation "rtT" => negaRingTwist q N

/-- The round polynomials that the verifier recovers from the messages of `π` at the challenges
`ch`, from the claimed sum `γ² v_acc` of the input accumulator `a`'s linear equation. -/
noncomputable def laneRoundPolys {kh J : ℕ} (idx : (Fin ℓ₀ → Bool) ≃ Fin M)
    (bits : Fin (s + 2) ↪ (Fin ℓ₂ → Bool)) (a : LaneAccC (RqC q N) (Fq2 q r) κ ℓ₀ ℓ₁ s ℓ₂ t N)
    (ch : StackChallenges q r N ℓ₀ (ℓ₀ + ℓ₁) ℓ₂) (π : StackProof q r N ℓ₀ ℓ₁ kh kh J t) :
    Fin (ℓ₀ + ℓ₁) → Polynomial (Fq2 q r) :=
  fun i => (roundPolys π.msgs ch.ρ (ch.γ ^ 2 * vAccLC idx ch.βlo (laneToLinC idx bits a).c0) i).toPoly

/-- The verifier accepts exactly when the fold index is below `L`, the proof decodes and the
stacked front end's check holds at the derived challenges; it then outputs `laneOut`. -/
theorem laneFsVerify_eq_some_iff_holds (xof : LaneHash q r N κ ℓ₀ ℓ₁ s ℓ₂ t)
    (cs : FqCCS q (2 ^ (ℓ₀ + ℓ₁)) (2 ^ ℓz) s) (b L : ℕ) (idx : (Fin ℓ₀ → Bool) ≃ Fin M)
    (bits : Fin (s + 2) ↪ (Fin ℓ₂ → Bool)) (st : LaneStatement q r N κ ℓ₀ ℓ₁ s ℓ₂ t cs.w)
    (bs : List UInt8) (out : LaneAccC (RqC q N) (Fq2 q r) κ ℓ₀ ℓ₁ s ℓ₂ t N × ℕ) :
    laneFsVerify xof cs b L idx bits st bs = some out ↔
      st.index < L ∧ ∃ π : StackProof q r N ℓ₀ ℓ₁ (mergedKh b cs.degree) (mergedKh b cs.degree) (s + 2) t,
        decodeStackProof N ℓ₀ ℓ₁ (mergedKh b cs.degree) (mergedKh b cs.degree) (s + 2) t bs = some π ∧
        laneHolds idx bits b cs st.state st.acc (laneChallenges xof st π).α
          (laneChallenges xof st π).βlo (laneChallenges xof st π).γ
          (laneChallenges xof st π).ρ (laneChallenges xof st π).lam π.msgs π.v1 π.v0 π.Y1
          π.Y0 = true ∧
        out = (laneOut idx bits st (laneChallenges xof st π) π, st.index + 1) := by
  unfold laneFsVerify laneFsCheck
  split_ifs with hL hlen
  · simp only [Except.toOption, reduceCtorEq, false_iff, not_and, not_exists]
    intro h
    omega
  · simp only [Except.toOption, reduceCtorEq, false_iff, not_and, not_exists]
    exact fun _ π hπ => absurd (length_of_decodeStackProof hπ) hlen
  · split
    · rename_i hπ
      simp [Except.toOption, hπ]
    · rename_i π hπ
      simp only [hπ, Option.some.injEq, exists_eq_left', show st.index < L by omega, true_and]
      split_ifs with h1
      · simp [Except.toOption, h1, eq_comm]
      · simp [Except.toOption, h1]

/-- What the verifier accepts, read through the spec: the fold index is below `L`, the proof
decodes, and the stacked front end `laneAccepts` accepts at the derived path
`((α, β_lo, γ, r'), λ⃗)`, for the input accumulator read over `R_q` and the statement's public
state, the recovered round polynomials, the values and the claims; it then outputs `laneOut` and
the next fold index. -/
theorem laneFsVerify_eq_some_iff {b : ℕ} (xof : LaneHash q r N κ ℓ₀ ℓ₁ s ℓ₂ t)
    (cs : FqCCS q (2 ^ (ℓ₀ + ℓ₁)) (2 ^ ℓz) s) (L : ℕ) (idx : (Fin ℓ₀ → Bool) ≃ Fin M)
    (bits : Fin (s + 2) ↪ (Fin ℓ₂ → Bool)) (st : LaneStatement q r N κ ℓ₀ ℓ₁ s ℓ₂ t cs.w)
    (bs : List UInt8) (out : LaneAccC (RqC q N) (Fq2 q r) κ ℓ₀ ℓ₁ s ℓ₂ t N × ℕ) :
    laneFsVerify xof cs b L idx bits st bs = some out ↔
      st.index < L ∧ ∃ π : StackProof q r N ℓ₀ ℓ₁ (mergedKh b cs.degree) (mergedKh b cs.degree) (s + 2) t,
        decodeStackProof N ℓ₀ ℓ₁ (mergedKh b cs.degree) (mergedKh b cs.degree) (s + 2) t bs = some π ∧
        laneAccepts crT ctwT idx bF rtT bits b cs.toSpec cs.pubSet (cs.pubVals st.state)
          (toLaneAcc idx bits st.acc) (laneChallenges xof st π).α
          (laneChallenges xof st π).βlo (laneChallenges xof st π).γ
          (laneChallenges xof st π).ρ (laneChallenges xof st π).lam
          (laneRoundPolys idx bits st.acc (laneChallenges xof st π) π) π.v1 π.v0
          (fun c => RqC.toRq (π.Y1 c)) (fun c => RqC.toRq (π.Y0 c)) ∧
        out = (laneOut idx bits st (laneChallenges xof st π) π, st.index + 1) := by
  rw [laneFsVerify_eq_some_iff_holds]
  refine and_congr_right fun _ => exists_congr fun π => and_congr_right fun _ =>
    and_congr_left fun _ => ?_
  have hms : ∀ i, (π.msgs i).length = laneDeg (ℓ₀ + ℓ₁) b cs.degree i := fun i => by
    refine Fin.addCases (fun j => ?_) (fun j => ?_) i <;>
      simp [StackProof.msgs, laneDeg, mergedKh]
  exact laneHolds_iff idx bits cs st.state st.acc _ _ _ _ _ hms π.v1 π.v0 π.Y1 π.Y0

/-- A proof of any other length than `stackProofLen` is rejected. -/
theorem laneFsVerify_eq_none_of_length (xof : LaneHash q r N κ ℓ₀ ℓ₁ s ℓ₂ t)
    (cs : FqCCS q (2 ^ (ℓ₀ + ℓ₁)) (2 ^ ℓz) s) (b L : ℕ) (idx : (Fin ℓ₀ → Bool) ≃ Fin M)
    (bits : Fin (s + 2) ↪ (Fin ℓ₂ → Bool)) (st : LaneStatement q r N κ ℓ₀ ℓ₁ s ℓ₂ t cs.w)
    {bs : List UInt8}
    (h : bs.length ≠ stackProofLen N ℓ₀ ℓ₁ (mergedKh b cs.degree) (mergedKh b cs.degree) (s + 2) t) :
    laneFsVerify xof cs b L idx bits st bs = none := by
  unfold laneFsVerify laneFsCheck
  split_ifs <;> simp_all [Except.toOption]

/-- What each of the verifier's reasons to reject means, in the order it checks. -/
theorem laneFsCheck_eq_error_iff (xof : LaneHash q r N κ ℓ₀ ℓ₁ s ℓ₂ t)
    (cs : FqCCS q (2 ^ (ℓ₀ + ℓ₁)) (2 ^ ℓz) s) (b L : ℕ) (idx : (Fin ℓ₀ → Bool) ≃ Fin M)
    (bits : Fin (s + 2) ↪ (Fin ℓ₂ → Bool)) (st : LaneStatement q r N κ ℓ₀ ℓ₁ s ℓ₂ t cs.w)
    (bs : List UInt8) (e : RejectReason) :
    laneFsCheck xof cs b L idx bits st bs = .error e ↔
      match e with
      | .indexAtCap => L ≤ st.index
      | .length => st.index < L ∧
          bs.length ≠ stackProofLen N ℓ₀ ℓ₁ (mergedKh b cs.degree) (mergedKh b cs.degree) (s + 2) t
      | .nonCanonical => st.index < L ∧
          bs.length = stackProofLen N ℓ₀ ℓ₁ (mergedKh b cs.degree) (mergedKh b cs.degree) (s + 2) t ∧
          decodeStackProof (q := q) (r := r) N ℓ₀ ℓ₁ (mergedKh b cs.degree) (mergedKh b cs.degree) (s + 2) t
            bs = none
      | .finalCheck => st.index < L ∧
          ∃ π : StackProof q r N ℓ₀ ℓ₁ (mergedKh b cs.degree) (mergedKh b cs.degree) (s + 2) t,
            decodeStackProof N ℓ₀ ℓ₁ (mergedKh b cs.degree) (mergedKh b cs.degree) (s + 2) t bs = some π ∧
            laneHolds idx bits b cs st.state st.acc (laneChallenges xof st π).α
              (laneChallenges xof st π).βlo (laneChallenges xof st π).γ
              (laneChallenges xof st π).ρ (laneChallenges xof st π).lam π.msgs π.v1 π.v0
              π.Y1 π.Y0 = false := by
  unfold laneFsCheck
  split_ifs with hL hlen
  · cases e <;> simp [hL]
  · have hL' : st.index < L := not_le.mp hL
    cases e
    · simp [hL]
    · simp [hL', hlen]
    · simp [hlen]
    · simp only [Except.error.injEq, reduceCtorEq, false_iff, not_and, not_exists]
      exact fun _ π hπ _ => hlen (length_of_decodeStackProof hπ)
  · push Not at hlen
    split
    · rename_i hπ
      cases e <;> simp [hπ, hlen, not_le.mp hL]
    · rename_i π hπ
      simp only [hπ]
      split_ifs with h1 <;> cases e <;> simp_all

/-! ## The output and the spec's step -/

/-- The verifier's output, read over `R_q`, is the spec's `laneStepOut` for the prover that the
proof denotes, at the tuple of the challenges, whatever its round polynomials and output witness:
DR-001's verifier on `(cm_0, Ŷ_0, σ⃗, 0, u_0)` and `(cm_1, Ŷ_1)` at `(δ, α_f, c)` with `F` and
`G = 0`, the carried point `r'_hi`, and the multipliers `stackMult` of the path, for a layout of
`M ≥ N` slots. -/
theorem toLaneAcc_laneOut (hM : N ≤ M) (idx : (Fin ℓ₀ → Bool) ≃ Fin M)
    (bits : Fin (s + 2) ↪ (Fin ℓ₂ → Bool)) {kh m w : ℕ}
    (st : LaneStatement q r N κ ℓ₀ ℓ₁ s ℓ₂ t w) (ch : StackChallenges q r N ℓ₀ (ℓ₀ + ℓ₁) ℓ₂)
    (π : StackProof q r N ℓ₀ ℓ₁ kh kh (s + 2) t) (g : Fin (ℓ₀ + ℓ₁) → Polynomial (Fq2 q r))
    (wt : Fin m → NegaQ q N) :
    toLaneAcc idx bits (laneOut idx bits st ch π) =
      laneStepOut crT ctwT idx bF rtT bits (toLaneAcc idx bits st.acc)
        (fun i => RqC.toRq (st.fresh i)) (π.toSpec g wt) (stackTuple ch) := by
  simp only [laneStepOut, stackTuple, laneMult]
  rw [← laneCfOf_wtC hM idx bits st.acc ch.βlo ch.ρ]
  simp only [laneOut, withTab₂, toLaneAcc, stackInst, StackProof.toSpec, laneFoldInput,
    execVerifier, hfoldVerifier, pointFoldInput, sigmaVec, Fin.sum_univ_one, map_zero, add_zero]
  congr 1 <;> (try funext i) <;>
    simp [← RqC.equivRq_apply, map_add, map_mul, map_pow, map_sum, Pi.add_apply, Pi.smul_apply,
      smul_eq_mul]

/-- `LaneStepAccepts` for the prover that a proof denotes on one path, with output witness `w`:
the stacked front end accepts the path with the round polynomials `g`, the values and the claims,
and `w` is in `LaneAccRel` at the output accumulator `laneStepOut`. -/
theorem laneStepAccepts_toSpec_iff {m : ℕ} (Nm : NormModel (NegaQ q N))
    (A : Matrix (Fin κ) (Fin m) (NegaQ q N)) (b γ : ℕ) (idx : (Fin ℓ₀ → Bool) ≃ Fin M)
    (pos : (Fin ℓ₁ → Bool) ≃ Fin m) (bits : Fin (s + 2) ↪ (Fin ℓ₂ → Bool))
    (lay : Layout q ℓz m N) (cs : FieldCCS (ZMod q) (ℓ₀ + ℓ₁) ℓz s) (P : Finset (Fin ℓz → Bool))
    (x : (Fin ℓz → Bool) → ZMod q)
    (inst : StackAccInst (NegaQ q N) (Fq2 q r) κ (ℓ₀ + ℓ₁) s N 2 t) (cm1 : Fin κ → NegaQ q N)
    {kh : ℕ} (π : StackProof q r N ℓ₀ ℓ₁ kh kh (s + 2) t)
    (g : Fin (ℓ₀ + ℓ₁) → Polynomial (Fq2 q r)) (w : Fin m → NegaQ q N)
    (y : (StackPath (Fq2 q r) ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ × NegaQ q N) × NegaQ q N × NegaQ q N × NegaQ q N) :
    LaneStepAccepts crT ctwT idx bF rtT pos lay bits Nm A b γ cs P x inst cm1 (π.toSpec g w) y ↔
      laneAccepts crT ctwT idx bF rtT bits b cs P x inst y.1.1.1.1 y.1.1.1.2.1 y.1.1.1.2.2.1
          y.1.1.1.2.2.2 y.1.1.2 g π.v1 π.v0 (fun c => RqC.toRq (π.Y1 c))
          (fun c => RqC.toRq (π.Y0 c)) ∧
        LaneAccRel bF rtT pos lay Nm A (cs.priv P) γ
          (laneStepOut crT ctwT idx bF rtT bits inst cm1 (π.toSpec g w) y) w := by
  refine and_congr Iff.rfl ?_
  rw [laneStepOut, laneAccRel_stackInst_iff]
  exact ⟨fun h => h.2.2, fun h => ⟨(hfoldChecks_one_iff _).mpr rfl, rfl, h⟩⟩

/-- The verifier accepts with an output whose read over `R_q` holds at `w` in `LaneAccRel`
exactly when the fold index is below `L`, the proof decodes, and `LaneStepAccepts` holds at the
tuple of the challenges the transcript derives, for the prover that the proof denotes with the
recovered round polynomials and the output witness `w`, for a layout of `M ≥ N` slots. -/
theorem laneFsVerify_laneStepAccepts (hM : N ≤ M) {b : ℕ} (lay : LaneLayoutC ℓz (2 ^ ℓ₁) N)
    (xof : LaneHash q r N κ ℓ₀ ℓ₁ s ℓ₂ t) (cs : FqCCS q (2 ^ (ℓ₀ + ℓ₁)) (2 ^ ℓz) s) (L : ℕ)
    (idx : (Fin ℓ₀ → Bool) ≃ Fin M) (bits : Fin (s + 2) ↪ (Fin ℓ₂ → Bool))
    (st : LaneStatement q r N κ ℓ₀ ℓ₁ s ℓ₂ t cs.w) (bs : List UInt8)
    (Nm : NormModel (NegaQ q N)) (A : Matrix (Fin κ) (Fin (2 ^ ℓ₁)) (NegaQ q N)) (γ : ℕ)
    (w : Fin (2 ^ ℓ₁) → NegaQ q N) :
    (∃ out, laneFsVerify xof cs b L idx bits st bs = some out ∧
        LaneAccRel bF rtT (binEquiv ℓ₁) (lay.span.toLayout q) Nm A (cs.toSpec.priv cs.pubSet) γ
          (toLaneAcc idx bits out.1) w) ↔
      st.index < L ∧ ∃ π : StackProof q r N ℓ₀ ℓ₁ (mergedKh b cs.degree) (mergedKh b cs.degree) (s + 2) t,
        decodeStackProof N ℓ₀ ℓ₁ (mergedKh b cs.degree) (mergedKh b cs.degree) (s + 2) t bs = some π ∧
        LaneStepAccepts crT ctwT idx bF rtT (binEquiv ℓ₁) (lay.span.toLayout q) bits Nm A b γ
          cs.toSpec cs.pubSet
          (cs.pubVals st.state) (toLaneAcc idx bits st.acc) (fun i => RqC.toRq (st.fresh i))
          (π.toSpec (laneRoundPolys idx bits st.acc (laneChallenges xof st π) π) w)
          (stackTuple (laneChallenges xof st π)) := by
  simp only [laneFsVerify_eq_some_iff, laneStepAccepts_toSpec_iff]
  constructor
  · rintro ⟨out, ⟨hL, π, hπ, hacc, rfl⟩, hrel⟩
    refine ⟨hL, π, hπ, hacc, ?_⟩
    rw [← toLaneAcc_laneOut hM idx bits st _ π _ w]
    exact hrel
  · rintro ⟨hL, π, hπ, hacc, hrel⟩
    refine ⟨_, ⟨hL, π, hπ, hacc, rfl⟩, ?_⟩
    show LaneAccRel _ _ _ _ _ _ _ _
      (toLaneAcc idx bits (laneOut idx bits st (laneChallenges xof st π) π)) w
    rw [toLaneAcc_laneOut hM idx bits st _ π
      (laneRoundPolys idx bits st.acc (laneChallenges xof st π) π) w]
    exact hrel

/-! ## The prover -/

def laneHonestClaimsCBase (b : ℕ) (L : LaneLayoutC ℓz (2 ^ ℓ₁) N) (idx : (Fin ℓ₀ → Bool) ≃ Fin M)
    (bits : Fin (s + 2) ↪ (Fin ℓ₂ → Bool)) (cs : FqCCS q (2 ^ (ℓ₀ + ℓ₁)) (2 ^ ℓz) s)
    (x : Fin (cs.w + cs.w) → Fin q)
    (a : LaneAccC (RqC q N) (Fq2 q r) κ ℓ₀ ℓ₁ s ℓ₂ t N) (w0 w1 : Fin (2 ^ ℓ₁) → RqC q N) :
    StackClaimsProverC q r N ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ ((s + 1) * 2) t :=
  let Lin := laneToLinC idx bits a
  withTab w0 fun w0 => withTab w1 fun w1 =>
  ⟨laneScCBase radix b L idx cs x Lin w0 w1, fun _ _ _ ρ => laneValCBase radix L cs ρ 1 w1,
    fun _ _ _ ρ => laneValCBase radix L cs ρ Lin.u w0, fun _ _ _ _ => 0⟩

theorem laneHonestClaimsCBase_three :
    laneHonestClaimsCBase (q := q) (r := r) (N := N) (M := M) (κ := κ)
      (ℓ₀ := ℓ₀) (ℓ₁ := ℓ₁) (ℓz := ℓz) (s := s) (ℓ₂ := ℓ₂) (t := t) 3 = laneHonestClaimsC := rfl

theorem toSpec_laneHonestClaimsCBase (hM : N ≤ M) (b : ℕ) (L : LaneLayoutC ℓz (2 ^ ℓ₁) N)
    (idx : (Fin ℓ₀ → Bool) ≃ Fin M) (bits : Fin (s + 2) ↪ (Fin ℓ₂ → Bool))
    (cs : FqCCS q (2 ^ (ℓ₀ + ℓ₁)) (2 ^ ℓz) s) (x : Fin (cs.w + cs.w) → Fin q)
    (a : LaneAccC (RqC q N) (Fq2 q r) κ ℓ₀ ℓ₁ s ℓ₂ t N) (w0 w1 : Fin (2 ^ ℓ₁) → RqC q N) :
    ((laneHonestClaimsCBase radix b L idx bits cs x a w0 w1).toLaneC idx bits a).toSpec =
      laneHonest crT ctwT idx bF rtT (binEquiv ℓ₁) (L.span.toLayoutBase radix q) bits b cs.toSpec
        cs.pubSet (cs.pubVals x) (toLaneAcc idx bits a) (fun i => RqC.toRq (w0 i))
        (fun i => RqC.toRq (w1 i)) := by
  have hLin := toRqLin_laneToLinC idx bits a
  have hC : ∀ βlo ρ, laneCfC idx (laneToLinC idx bits a) βlo ρ =
      laneCf crT ctwT idx bF ((toLaneAcc idx bits a).toLin bF rtT) βlo ρ := fun βlo ρ => by
    rw [laneCfC_eq hM, hLin]
  refine stackProver_ext ?_ ?_ ?_ ?_ ?_
  · funext α βlo γ
    show (laneScCBase radix b L idx cs x (laneToLinC idx bits a) w0 w1 α βlo γ).run.toSpec = _
    rw [toSpec_laneScCBase, hLin]
    rfl
  · funext α βlo γ ρ k
    show readCfC (laneCfC idx (laneToLinC idx bits a) βlo ρ k)
      (claimOf (laneValCBase radix L cs ρ 1 w1)) = _
    rw [readCfC_eq, hC]
    simp only [claimOf, toRq_laneValCBase, RqC.toRq_one]
    rfl
  · funext α βlo γ ρ k
    show readCfC (laneCfC idx (laneToLinC idx bits a) βlo ρ k)
      (claimOf (laneValCBase radix L cs ρ (laneToLinC idx bits a).u w0)) = _
    rw [readCfC_eq, hC]
    simp only [claimOf, toRq_laneValCBase]
    rfl
  · funext α βlo γ ρ lam
    show (fun c => RqC.toRq (stackClaimC bits (laneCfC idx (laneToLinC idx bits a) βlo ρ) lam
      (claimOf (laneValCBase radix L cs ρ 1 w1)) c)) = _
    rw [stackClaimC_eq, hC]
    simp only [claimOf, toRq_laneValCBase, RqC.toRq_one]
    rfl
  · funext α βlo γ ρ lam
    show (fun c => RqC.toRq (stackClaimC bits (laneCfC idx (laneToLinC idx bits a) βlo ρ) lam
      (claimOf (laneValCBase radix L cs ρ (laneToLinC idx bits a).u w0)) c)) = _
    rw [stackClaimC_eq, hC]
    simp only [claimOf, toRq_laneValCBase]
    rfl

theorem toSpec_laneHonestC (hM : N ≤ M) (b : ℕ) (L : LaneLayoutC ℓz (2 ^ ℓ₁) N)
    (idx : (Fin ℓ₀ → Bool) ≃ Fin M) (bits : Fin (s + 2) ↪ (Fin ℓ₂ → Bool))
    (cs : FqCCS q (2 ^ (ℓ₀ + ℓ₁)) (2 ^ ℓz) s) (x : Fin (cs.w + cs.w) → Fin q)
    (a : LaneAccC (RqC q N) (Fq2 q r) κ ℓ₀ ℓ₁ s ℓ₂ t N) (w0 w1 : Fin (2 ^ ℓ₁) → RqC q N) :
    (laneHonestC b L idx bits cs x a w0 w1).toSpec =
      laneHonest crT ctwT idx bF rtT (binEquiv ℓ₁) (L.span.toLayout q) bits b cs.toSpec
        cs.pubSet (cs.pubVals x) (toLaneAcc idx bits a) (fun i => RqC.toRq (w0 i))
        (fun i => RqC.toRq (w1 i)) :=
  toSpec_laneHonestClaimsCBase 3 hM b L idx bits cs x a w0 w1

/-- The honest prover by its claims is the honest prover `laneHonestC`. -/
theorem toLaneC_laneHonestClaimsC (b : ℕ) (lay : LaneLayoutC ℓz (2 ^ ℓ₁) N)
    (idx : (Fin ℓ₀ → Bool) ≃ Fin M) (bits : Fin (s + 2) ↪ (Fin ℓ₂ → Bool))
    (cs : FqCCS q (2 ^ (ℓ₀ + ℓ₁)) (2 ^ ℓz) s) (x : Fin (cs.w + cs.w) → Fin q)
    (a : LaneAccC (RqC q N) (Fq2 q r) κ ℓ₀ ℓ₁ s ℓ₂ t N) (w0 w1 : Fin (2 ^ ℓ₁) → RqC q N) :
    (laneHonestClaimsC b lay idx bits cs x a w0 w1).toLaneC idx bits a =
      laneHonestC b lay idx bits cs x a w0 w1 :=
  rfl

omit [Fact q.Prime] [Fact (NonSquare q r)] in
/-- Every round message has `mergedKh b deg + 1` coefficients on the lane cube, so the round
bytes split at `ℓ₀`. -/
theorem laneRoundBytes_eq {b deg : ℕ} (g : Fin (ℓ₀ + ℓ₁) → UPoly (Fq2 q r)) :
    (List.ofFn fun i : Fin (ℓ₀ + ℓ₁) =>
        encodeRound (compress (laneDeg (ℓ₀ + ℓ₁) b deg i) (g i))) =
      List.ofFn (fun j : Fin ℓ₀ => encodeRound (compress (mergedKh b deg) (g (Fin.castAdd ℓ₁ j)))) ++
        List.ofFn fun j : Fin ℓ₁ =>
          encodeRound (compress (mergedKh b deg) (g (Fin.natAdd ℓ₀ j))) := by
  rw [List.ofFn_add]
  rfl

/-- The verifier derives from the prover's proof the challenges the prover used, and the proof's
round messages, values, claims and `F` are those of the stacked prover `toStackC` at them. -/
theorem laneFsProof_spec {w : ℕ} (xof : LaneHash q r N κ ℓ₀ ℓ₁ s ℓ₂ t) (b deg : ℕ)
    (idx : (Fin ℓ₀ → Bool) ≃ Fin M) (bits : Fin (s + 2) ↪ (Fin ℓ₂ → Bool))
    (st : LaneStatement q r N κ ℓ₀ ℓ₁ s ℓ₂ t w)
    (P : StackClaimsProverC q r N ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ ((s + 1) * 2) t) :
    let π := laneFsProof xof b deg idx bits st P
    let ch := laneChallenges xof st π
    let Q := P.toLaneC idx bits st.acc
    π.lo = (fun j => compress (mergedKh b deg) ((Q.sc ch.α ch.βlo ch.γ).run.msgs ch.ρ (Fin.castAdd ℓ₁ j))) ∧
      π.hi = (fun j => compress (mergedKh b deg)
        ((Q.sc ch.α ch.βlo ch.γ).run.msgs ch.ρ (Fin.natAdd ℓ₀ j))) ∧
      π.v1 = Q.v1 ch.α ch.βlo ch.γ ch.ρ ∧ π.v0 = Q.v0 ch.α ch.βlo ch.γ ch.ρ ∧
      π.Y1 = Q.Y1 ch.α ch.βlo ch.γ ch.ρ ch.lam ∧ π.Y0 = Q.Y0 ch.α ch.βlo ch.γ ch.ρ ch.lam ∧
      π.F = Q.F ((ch.α, ch.βlo, ch.γ, ch.ρ), ch.lam) ch.σ ch.δ := by
  intro π ch Q
  set H := xof.toFS.oracle
  obtain ⟨αb, tr₁, h1⟩ : ∃ a tr, (laneStatementTranscript xof.digest st).squeeze H
      "sum/alpha" kindE (ℓ₀ + ℓ₁) (16 * (ℓ₀ + ℓ₁)) = (a, tr) := ⟨_, _, rfl⟩
  obtain ⟨βb, tr₂, h2⟩ : ∃ a tr, tr₁.squeeze H "sum/beta" kindE ℓ₀ (16 * ℓ₀) = (a, tr) :=
    ⟨_, _, rfl⟩
  obtain ⟨γb, tr₃, h3⟩ : ∃ a tr, tr₂.squeeze H "sum/gamma" kindE 1 16 = (a, tr) := ⟨_, _, rfl⟩
  obtain ⟨rs, tr₄, h4⟩ : ∃ rs tr, scRoundsProve H "sum/round" "sum/r"
      (laneDeg (ℓ₀ + ℓ₁) b deg) (P.sc (sampleEs q r (ℓ₀ + ℓ₁) αb) (sampleEs q r ℓ₀ βb)
        (sampleE q r γb)).run (ℓ₀ + ℓ₁) tr₃ [] = (rs, tr) := ⟨_, _, rfl⟩
  obtain ⟨suffix, hs1, hs2⟩ := scRoundsProve_spec H "sum/round" "sum/r"
    (laneDeg (ℓ₀ + ℓ₁) b deg) (P.sc (sampleEs q r (ℓ₀ + ℓ₁) αb) (sampleEs q r ℓ₀ βb)
      (sampleE q r γb)).run (ℓ₀ + ℓ₁) tr₃ [] (by simp)
  rw [h4] at hs1 hs2
  simp only [List.nil_append] at hs1
  subst hs1
  simp only [List.length_nil, List.drop_zero] at hs2
  have hlo : π.lo = fun j => compress (mergedKh b deg) ((P.sc (sampleEs q r (ℓ₀ + ℓ₁) αb)
      (sampleEs q r ℓ₀ βb) (sampleE q r γb)).run.msgs (fun i => rs.getD i.val 0)
        (Fin.castAdd ℓ₁ j)) := by
    simp only [π, laneFsProof, withTab, withTab₂, withTabBy, H, h1, h2, h3, h4]
  have hhi : π.hi = fun j => compress (mergedKh b deg) ((P.sc (sampleEs q r (ℓ₀ + ℓ₁) αb)
      (sampleEs q r ℓ₀ βb) (sampleE q r γb)).run.msgs (fun i => rs.getD i.val 0)
        (Fin.natAdd ℓ₀ j)) := by
    simp only [π, laneFsProof, withTab, withTab₂, withTabBy, H, h1, h2, h3, h4]
  have hv1 : π.v1 = Q.v1 (sampleEs q r (ℓ₀ + ℓ₁) αb) (sampleEs q r ℓ₀ βb) (sampleE q r γb)
      (fun i => rs.getD i.val 0) := by
    simp only [π, Q, laneFsProof, StackClaimsProverC.toLaneC, laneCfC, withTab, withTab₂, withTabBy, H,
      h1, h2, h3, h4]
  have hv0 : π.v0 = Q.v0 (sampleEs q r (ℓ₀ + ℓ₁) αb) (sampleEs q r ℓ₀ βb) (sampleE q r γb)
      (fun i => rs.getD i.val 0) := by
    simp only [π, Q, laneFsProof, StackClaimsProverC.toLaneC, laneCfC, withTab, withTab₂, withTabBy, H,
      h1, h2, h3, h4]
  have hY1 : π.Y1 = Q.Y1 (sampleEs q r (ℓ₀ + ℓ₁) αb) (sampleEs q r ℓ₀ βb) (sampleE q r γb)
      (fun i => rs.getD i.val 0) (sampleEs q r ℓ₂ ((tr₄.absorb "sum/values" π.valueBytes).squeeze
        H "sum/lambda" kindE ℓ₂ (16 * ℓ₂)).1) := by
    simp only [π, Q, laneFsProof, StackClaimsProverC.toLaneC, laneCfC, stackClaimC, StackProof.valueBytes,
      withTab, withTab₂, withTabBy, H, h1, h2, h3, h4]
  have hY0 : π.Y0 = Q.Y0 (sampleEs q r (ℓ₀ + ℓ₁) αb) (sampleEs q r ℓ₀ βb) (sampleE q r γb)
      (fun i => rs.getD i.val 0) (sampleEs q r ℓ₂ ((tr₄.absorb "sum/values" π.valueBytes).squeeze
        H "sum/lambda" kindE ℓ₂ (16 * ℓ₂)).1) := by
    simp only [π, Q, laneFsProof, StackClaimsProverC.toLaneC, laneCfC, stackClaimC, StackProof.valueBytes,
      withTab, withTab₂, withTabBy, H, h1, h2, h3, h4]
  have hF : π.F = Q.F (((sampleEs q r (ℓ₀ + ℓ₁) αb), (sampleEs q r ℓ₀ βb), (sampleE q r γb),
      (fun i => rs.getD i.val 0)), sampleEs q r ℓ₂ ((tr₄.absorb "sum/values" π.valueBytes).squeeze
        H "sum/lambda" kindE ℓ₂ (16 * ℓ₂)).1)
      (sampleChallenge q N ((((tr₄.absorb "sum/values" π.valueBytes).squeeze H "sum/lambda" kindE
        ℓ₂ (16 * ℓ₂)).2.absorb "sum/claims" π.claimBytes).squeeze H "fold/sigma" kindC 1
          (8 * 5)).1)
      (sampleChallenge q N (((((tr₄.absorb "sum/values" π.valueBytes).squeeze H "sum/lambda" kindE
        ℓ₂ (16 * ℓ₂)).2.absorb "sum/claims" π.claimBytes).squeeze H "fold/sigma" kindC 1
          (8 * 5)).2.squeeze H "fold/delta" kindC 1 (8 * 5)).1) := by
    simp only [π, Q, laneFsProof, StackClaimsProverC.toLaneC, laneCfC, StackProof.valueBytes,
      StackProof.claimBytes, withTab, withTab₂, withTabBy, H, h1, h2, h3, h4]
  have hrb : π.roundBytes = List.ofFn fun i : Fin (ℓ₀ + ℓ₁) =>
      encodeRound (compress (laneDeg (ℓ₀ + ℓ₁) b deg i) ((P.sc (sampleEs q r (ℓ₀ + ℓ₁) αb)
        (sampleEs q r ℓ₀ βb) (sampleE q r γb)).run.msgs (fun i => rs.getD i.val 0) i)) := by
    rw [laneRoundBytes_eq, StackProof.roundBytes, hlo, hhi]
  have hch : ch.α = sampleEs q r (ℓ₀ + ℓ₁) αb ∧ ch.βlo = sampleEs q r ℓ₀ βb ∧
      ch.γ = sampleE q r γb ∧ ch.ρ = (fun i => rs.getD i.val 0) ∧
      ch.lam = sampleEs q r ℓ₂ ((tr₄.absorb "sum/values" π.valueBytes).squeeze H "sum/lambda"
        kindE ℓ₂ (16 * ℓ₂)).1 ∧
      ch.σ = sampleChallenge q N ((((tr₄.absorb "sum/values" π.valueBytes).squeeze H "sum/lambda"
        kindE ℓ₂ (16 * ℓ₂)).2.absorb "sum/claims" π.claimBytes).squeeze H "fold/sigma" kindC 1
          (8 * 5)).1 ∧
      ch.δ = sampleChallenge q N (((((tr₄.absorb "sum/values" π.valueBytes).squeeze H "sum/lambda"
        kindE ℓ₂ (16 * ℓ₂)).2.absorb "sum/claims" π.claimBytes).squeeze H "fold/sigma" kindC 1
          (8 * 5)).2.squeeze H "fold/delta" kindC 1 (8 * 5)).1 := by
    refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_⟩ <;>
      simp only [ch, laneChallenges, H, h1, h2, h3, hrb, hs2]
  obtain ⟨hα, hβ, hγ, hρ, hlam, hσ, hδ⟩ := hch
  rw [hα, hβ, hγ, hρ, hlam, hσ, hδ]
  exact ⟨hlo, hhi, hv1, hv0, hY1, hY0, hF⟩

/-- The proof's messages as lists are those of the prover's round polynomials, with the lengths
`mergedDeg`. -/
theorem laneFsProof_msgs {w : ℕ} (xof : LaneHash q r N κ ℓ₀ ℓ₁ s ℓ₂ t) (b deg : ℕ)
    (idx : (Fin ℓ₀ → Bool) ≃ Fin M) (bits : Fin (s + 2) ↪ (Fin ℓ₂ → Bool))
    (st : LaneStatement q r N κ ℓ₀ ℓ₁ s ℓ₂ t w)
    (P : StackClaimsProverC q r N ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ ((s + 1) * 2) t) :
    let π := laneFsProof xof b deg idx bits st P
    let ch := laneChallenges xof st π
    π.msgs = fun i => List.ofFn (compress (laneDeg (ℓ₀ + ℓ₁) b deg i)
      ((P.sc ch.α ch.βlo ch.γ).run.msgs ch.ρ i)) := by
  intro π ch
  obtain ⟨hlo, hhi, -⟩ := laneFsProof_spec xof b deg idx bits st P
  funext i
  refine Fin.addCases (fun j => ?_) (fun j => ?_) i
  · rw [StackProof.msgs, Fin.append_left, hlo]
    exact congrArg (fun k => List.ofFn (compress k ((P.sc ch.α ch.βlo ch.γ).run.msgs ch.ρ
      (Fin.castAdd ℓ₁ j)))) (by simp [laneDeg, mergedKh] :
        mergedKh b deg = laneDeg (ℓ₀ + ℓ₁) b deg (Fin.castAdd ℓ₁ j))
  · rw [StackProof.msgs, Fin.append_right, hhi]
    exact congrArg (fun k => List.ofFn (compress k ((P.sc ch.α ch.βlo ch.γ).run.msgs ch.ρ
      (Fin.natAdd ℓ₀ j)))) (by simp [laneDeg, mergedKh] :
        mergedKh b deg = laneDeg (ℓ₀ + ℓ₁) b deg (Fin.natAdd ℓ₀ j))

/-- The claimed sum's `v_acc` of the input read over `R_q` is the executable one. -/
theorem vAccL_toLaneAcc (idx : (Fin ℓ₀ → Bool) ≃ Fin M) (bits : Fin (s + 2) ↪ (Fin ℓ₂ → Bool))
    (a : LaneAccC (RqC q N) (Fq2 q r) κ ℓ₀ ℓ₁ s ℓ₂ t N) (βlo : Fin ℓ₀ → Fq2 q r) :
    vAccL crT ctwT idx βlo ((toLaneAcc idx bits a).toLin bF rtT).c0 =
      vAccLC idx βlo (laneToLinC idx bits a).c0 := by
  rw [← toRqLin_laneToLinC, vAccLC_eq]
  rfl

/-! ## Completeness -/

/-- The non-interactive stacked step is complete: if the stacked prover that `P` is passes the
spec's front end on every path, at the statement's accumulator and public state, the verifier
accepts its proof, with any `F`, and outputs `laneOut` at the derived challenges and the next
fold index. -/
theorem laneFsVerify_fsProve (hq : q ≤ 2 ^ 64) {b : ℕ}
    (xof : LaneHash q r N κ ℓ₀ ℓ₁ s ℓ₂ t) (cs : FqCCS q (2 ^ (ℓ₀ + ℓ₁)) (2 ^ ℓz) s) (L : ℕ)
    (idx : (Fin ℓ₀ → Bool) ≃ Fin M) (bits : Fin (s + 2) ↪ (Fin ℓ₂ → Bool))
    (st : LaneStatement q r N κ ℓ₀ ℓ₁ s ℓ₂ t cs.w) (hL : st.index < L)
    (P : StackClaimsProverC q r N ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ ((s + 1) * 2) t)
    (hP : ∀ π, (P.toLaneC idx bits st.acc).toSpec.LaneAccepts crT ctwT idx bF rtT bits b cs.toSpec
      cs.pubSet (cs.pubVals st.state) (toLaneAcc idx bits st.acc) π) :
    laneFsVerify xof cs b L idx bits st (laneFsProve xof b cs.degree idx bits st P) =
      some (laneOut idx bits st (laneChallenges xof st (laneFsProof xof b cs.degree idx bits st P))
        (laneFsProof xof b cs.degree idx bits st P), st.index + 1) := by
  obtain ⟨-, -, hv1, hv0, hY1, hY0, -⟩ := laneFsProof_spec xof b cs.degree idx bits st P
  have hmsgs := laneFsProof_msgs xof b cs.degree idx bits st P
  dsimp only at hmsgs
  refine (laneFsVerify_eq_some_iff xof cs L idx bits st _ _).mpr
    ⟨hL, laneFsProof xof b cs.degree idx bits st P, decodeStackProof_encodeStackProof hq _, ?_,
      rfl⟩
  set π := laneFsProof xof b cs.degree idx bits st P
  set ch := laneChallenges xof st π
  have hacc := hP ((ch.α, ch.βlo, ch.γ, ch.ρ), ch.lam)
  simp only [StackProver.LaneAccepts, laneAccepts, StackProverC.toSpec, SumcheckProverC.toSpec_msgs,
    FqCCS.degree_toSpec, vAccL_toLaneAcc,
    show (P.toLaneC idx bits st.acc).sc = P.sc from rfl] at hacc
  obtain ⟨hrc, hfin, h1, h0⟩ := hacc
  have hK : ∀ i, 1 ≤ laneDeg (ℓ₀ + ℓ₁) b cs.degree i := fun i => by
    simp only [laneDeg]
    omega
  have hrec := toPoly_roundPolys hK hrc
  rw [laneAccepts, FqCCS.degree_toSpec, vAccL_toLaneAcc]
  unfold laneRoundPolys
  simp only [hmsgs, hrec, hv1, hv0, hY1, hY0]
  exact ⟨hrc, hfin, h1, h0⟩

omit [NeZero q] in
/-- The spec's honest fold on stacked claims that are exact sends `F = 0` and `G = 0`: every
stacked row of the accumulator and of the fresh input vanishes. -/
theorem hfoldHonest_lane_eq_zero {R E : Type*} [CommRing R] [Algebra (ZMod q) R] {D : ℕ}
    {cr : CoeffRep q R D} [Field E] [Algebra (ZMod q) E] {ν : ℕ}
    (bE : Module.Basis (Fin ν) (ZMod q) E) (rt : RingTwist cr) {m : ℕ}
    (pos : (Fin ℓ₁ → Bool) ≃ Fin m) (lay : Layout q ℓz m D)
    (cs : FieldCCS (ZMod q) (ℓ₀ + ℓ₁) ℓz s) (rr : Fin (ℓ₀ + ℓ₁) → E)
    (G : Fin (s + 1) → Fin D → E) (cm0 cm1 : Fin κ → R) (u0 σ : R) (Y0 Y1 : Fin ν → R)
    (w0 w1 : Fin m → R) (h1 : ∀ a, laneStackRow bE rt pos lay cs rr G a 1 Y1 w1 = 0)
    (h0 : ∀ a, laneStackRow bE rt pos lay cs rr G a u0 Y0 w0 = 0) (δ α : R) :
    (hfoldHonest 1 (laneStackRowPoly bE rt pos lay cs rr G)
        (pointFoldInput t cm0 cm1 u0 Y0 Y1 σ) (Fin.cons w0 fun _ => w1)).F δ = 0 ∧
      (hfoldHonest 1 (laneStackRowPoly bE rt pos lay cs rr G)
        (pointFoldInput t cm0 cm1 u0 Y0 Y1 σ) (Fin.cons w0 fun _ => w1)).G δ α = 0 := by
  constructor
  · funext i
    show (foldF (sigmaVec t σ) (fun i => homogenize 1 (laneStackRowPoly bE rt pos lay cs rr G i))
      (Option.elim' u0 (Sum.elim Y0 w0)) δ).coeff ((i : ℕ) + 1) = 0
    have hz : foldF (sigmaVec t σ) (fun i => homogenize 1 (laneStackRowPoly bE rt pos lay cs rr G i))
        (Option.elim' u0 (Sum.elim Y0 w0)) δ = 0 := by
      simp only [foldF, eval_homogenize_laneStackRowPoly, h0, map_zero, mul_zero,
        Finset.sum_const_zero]
    rw [hz, Polynomial.coeff_zero]
  · refine (hfoldChecks_one_iff _).mp (hfoldChecks_hfoldHonest
      (fun i => totalDegree_laneStackRowPoly_le bE rt pos lay cs rr G i) (fun j i => ?_) δ α)
    show MvPolynomial.eval (Sum.elim Y1 w1) (laneStackRowPoly bE rt pos lay cs rr G i) = 0
    rw [eval_laneStackRowPoly]
    exact h1 i

theorem toLaneAcc_laneOut_honestBase (hM : N ≤ M) (xof : LaneHash q r N κ ℓ₀ ℓ₁ s ℓ₂ t) (b : ℕ)
    (lay : LaneLayoutC ℓz (2 ^ ℓ₁) N) (idx : (Fin ℓ₀ → Bool) ≃ Fin M)
    (bits : Fin (s + 2) ↪ (Fin ℓ₂ → Bool)) (cs : FqCCS q (2 ^ (ℓ₀ + ℓ₁)) (2 ^ ℓz) s)
    (st : LaneStatement q r N κ ℓ₀ ℓ₁ s ℓ₂ t cs.w) (w0 w1 : Fin (2 ^ ℓ₁) → RqC q N)
    (σ δ αF c : RqC q N) :
    let π := laneFsProof xof b cs.degree idx bits st
      (laneHonestClaimsCBase radix b lay idx bits cs st.state st.acc w0 w1)
    let ch := { laneChallenges xof st π with σ, δ, αF, c }
    toLaneAcc idx bits (laneOut idx bits st ch π) =
      laneStepOut crT ctwT idx bF rtT bits (toLaneAcc idx bits st.acc)
        (fun i => RqC.toRq (st.fresh i))
        (laneStepHonest crT ctwT idx bF rtT (binEquiv ℓ₁) (lay.span.toLayoutBase radix q) bits b cs.toSpec
          cs.pubSet (cs.pubVals st.state) (toLaneAcc idx bits st.acc)
          (fun i => RqC.toRq (st.fresh i)) (fun i => RqC.toRq (w0 i)) fun i => RqC.toRq (w1 i))
        (stackTuple ch) := by
  intro π ch
  obtain ⟨-, -, -, -, hY1, hY0, hF⟩ := laneFsProof_spec xof b cs.degree idx bits st
    (laneHonestClaimsCBase radix b lay idx bits cs st.state st.acc w0 w1)
  have hspec := toSpec_laneHonestClaimsCBase radix hM b lay idx bits cs st.state st.acc w0 w1
  rw [toLaneAcc_laneOut hM idx bits st ch π (fun _ => 0) fun i => RqC.toRq (w0 i)]
  set fe := laneHonest crT ctwT idx bF rtT (binEquiv ℓ₁) (lay.span.toLayoutBase radix q) bits b cs.toSpec
    cs.pubSet (cs.pubVals st.state) (toLaneAcc idx bits st.acc) (fun i => RqC.toRq (w0 i))
    fun i => RqC.toRq (w1 i)
  have hY1' : (fun c => RqC.toRq (π.Y1 c)) = fe.Y1 ch.α ch.βlo ch.γ ch.ρ ch.lam := by
    rw [← hspec, hY1]
    rfl
  have hY0' : (fun c => RqC.toRq (π.Y0 c)) = fe.Y0 ch.α ch.βlo ch.γ ch.ρ ch.lam := by
    rw [← hspec, hY0]
    rfl
  have hF0 : (fun i => RqC.toRq (π.F i)) = 0 := funext fun i => by
    rw [hF]
    exact RqC.toRq_zero
  set G := laneMult crT ctwT idx bF bits ((toLaneAcc idx bits st.acc).toLin bF rtT) ch.βlo ch.ρ
    ch.lam
  obtain ⟨hFz, hGz⟩ := hfoldHonest_lane_eq_zero bF rtT (binEquiv ℓ₁) (lay.span.toLayoutBase radix q)
    (cs.toSpec.priv cs.pubSet) ch.ρ G (toLaneAcc idx bits st.acc).cm
    (fun i => RqC.toRq (st.fresh i)) (toLaneAcc idx bits st.acc).u (RqC.toRq ch.σ)
    (fe.Y0 ch.α ch.βlo ch.γ ch.ρ ch.lam) (fe.Y1 ch.α ch.βlo ch.γ ch.ρ ch.lam)
    (fun i => RqC.toRq (w0 i)) (fun i => RqC.toRq (w1 i))
    ((laneStackRows_eq_zero_iff bF rtT (binEquiv ℓ₁) (lay.span.toLayoutBase radix q)
      (cs.toSpec.priv cs.pubSet) _ G 1 _ _).mpr rfl)
    ((laneStackRows_eq_zero_iff bF rtT (binEquiv ℓ₁) (lay.span.toLayoutBase radix q)
      (cs.toSpec.priv cs.pubSet) _ G _ _ _).mpr rfl)
    (RqC.toRq ch.δ) (RqC.toRq ch.αF)
  simp only [laneStepOut, StackProof.toSpec, laneStepHonest, laneFoldInput, stackTuple]
  rw [hY1', hY0', hF0, hFz, hGz]

/-- The honest step's output, read over `R_q`, is the spec's: `laneStepOut` for the honest step
prover `laneStepHonest` at the tuple of the derived challenges, for a layout of `M ≥ N` slots. The
spec's honest fold sends `F = 0` and `G = 0` on the exact stacked claims. -/
theorem toLaneAcc_laneOut_honest (hM : N ≤ M) (xof : LaneHash q r N κ ℓ₀ ℓ₁ s ℓ₂ t) (b : ℕ)
    (lay : LaneLayoutC ℓz (2 ^ ℓ₁) N) (idx : (Fin ℓ₀ → Bool) ≃ Fin M)
    (bits : Fin (s + 2) ↪ (Fin ℓ₂ → Bool)) (cs : FqCCS q (2 ^ (ℓ₀ + ℓ₁)) (2 ^ ℓz) s)
    (st : LaneStatement q r N κ ℓ₀ ℓ₁ s ℓ₂ t cs.w) (w0 w1 : Fin (2 ^ ℓ₁) → RqC q N) :
    let π := laneFsProof xof b cs.degree idx bits st
      (laneHonestClaimsC b lay idx bits cs st.state st.acc w0 w1)
    let ch := laneChallenges xof st π
    toLaneAcc idx bits (laneOut idx bits st ch π) =
      laneStepOut crT ctwT idx bF rtT bits (toLaneAcc idx bits st.acc)
        (fun i => RqC.toRq (st.fresh i))
        (laneStepHonest crT ctwT idx bF rtT (binEquiv ℓ₁) (lay.span.toLayout q) bits b cs.toSpec
          cs.pubSet (cs.pubVals st.state) (toLaneAcc idx bits st.acc)
          (fun i => RqC.toRq (st.fresh i)) (fun i => RqC.toRq (w0 i)) fun i => RqC.toRq (w1 i))
        (stackTuple ch) := by
  intro π ch; exact toLaneAcc_laneOut_honestBase 3 hM xof b lay idx bits cs st w0 w1 ch.σ ch.δ ch.αF ch.c

/-- The honest step, from `lane_step_complete`: for a fresh witness `w_1` in `CCSFreshRelLane`
with bound `b − 1` at the statement's public state, an accumulator witness `w_0` in `LaneAccRel`
with bound `γ`, a layout of `M ≥ N` slots and a challenge set that contains every challenge the
sampler draws, the verifier accepts the honest proof with output `laneOut`; `LaneStepAccepts`
holds for `laneStepHonest` at the derived tuple with bound `γ + T(b − 1)`; the output read over
`R_q` is in `LaneAccRel` with that bound at `w_0 + c w_1`; and its `e` is `0`. -/
theorem laneFsVerify_honest (hq : q ≤ 2 ^ 64) (h5 : 5 ≤ q) (hM : N ≤ M) {b : ℕ} (hb : 1 ≤ b)
    (Ch : ChallengeSet (negaNorm q N)) (hC : ∀ x ∈ Math.negaChallenges q N 2, x ∈ Ch.C)
    (xof : LaneHash q r N κ ℓ₀ ℓ₁ s ℓ₂ t) (cs : FqCCS q (2 ^ (ℓ₀ + ℓ₁)) (2 ^ ℓz) s) (L : ℕ)
    (lay : LaneLayoutC ℓz (2 ^ ℓ₁) N) (idx : (Fin ℓ₀ → Bool) ≃ Fin M)
    (bits : Fin (s + 2) ↪ (Fin ℓ₂ → Bool)) (A : Matrix (Fin κ) (Fin (2 ^ ℓ₁)) (NegaQ q N))
    (st : LaneStatement q r N κ ℓ₀ ℓ₁ s ℓ₂ t cs.w) (hL : st.index < L)
    (w0 w1 : Fin (2 ^ ℓ₁) → RqC q N) {γ : ℕ}
    (hw1 : CCSFreshRelLane crT (negaNorm q N) A (lay.span.toLayout q) cs.toSpec cs.pubSet
      (cs.pubVals st.state) (b - 1) (fun i => RqC.toRq (st.fresh i)) fun i => RqC.toRq (w1 i))
    (hw0 : LaneAccRel bF rtT (binEquiv ℓ₁) (lay.span.toLayout q) (negaNorm q N) A
      (cs.toSpec.priv cs.pubSet) γ (toLaneAcc idx bits st.acc) fun i => RqC.toRq (w0 i)) :
    let P := laneHonestClaimsC b lay idx bits cs st.state st.acc w0 w1
    let π := laneFsProof xof b cs.degree idx bits st P
    let ch := laneChallenges xof st π
    laneFsVerify xof cs b L idx bits st (laneFsProve xof b cs.degree idx bits st P) =
        some (laneOut idx bits st ch π, st.index + 1) ∧
      LaneStepAccepts crT ctwT idx bF rtT (binEquiv ℓ₁) (lay.span.toLayout q) bits (negaNorm q N)
        A b (γ + Ch.T * (b - 1)) cs.toSpec cs.pubSet (cs.pubVals st.state)
        (toLaneAcc idx bits st.acc) (fun i => RqC.toRq (st.fresh i))
        (laneStepHonest crT ctwT idx bF rtT (binEquiv ℓ₁) (lay.span.toLayout q) bits b cs.toSpec
          cs.pubSet (cs.pubVals st.state) (toLaneAcc idx bits st.acc)
          (fun i => RqC.toRq (st.fresh i)) (fun i => RqC.toRq (w0 i)) fun i => RqC.toRq (w1 i))
        (stackTuple ch) ∧
      LaneAccRel bF rtT (binEquiv ℓ₁) (lay.span.toLayout q) (negaNorm q N) A
        (cs.toSpec.priv cs.pubSet) (γ + Ch.T * (b - 1))
        (toLaneAcc idx bits (laneOut idx bits st ch π))
        ((fun i => RqC.toRq (w0 i)) + RqC.toRq ch.c • fun i => RqC.toRq (w1 i)) ∧
      (laneOut idx bits st ch π).e = 0 := by
  intro P π ch
  have hc : RqC.toRq ch.c ∈ Ch.C := hC _ (toRq_sampleChallenge_mem h5 _)
  have hcomplete := fun (y : (StackPath (Fq2 q r) ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ × NegaQ q N) × NegaQ q N ×
      NegaQ q N × NegaQ q N) (hy : y.2.2.2 ∈ Ch.C) => lane_step_complete crT ctwT idx bF rtT
    (binEquiv ℓ₁) (lay.span.toLayout q) bits negaNorm_norm_le_iff hb hM Ch A cs.toSpec cs.pubSet
    (cs.pubVals st.state) (toLaneAcc idx bits st.acc) hw1 hw0 y hy
  obtain ⟨hacc, -, hrel, -, he⟩ := hcomplete (stackTuple ch) hc
  have hout := toLaneAcc_laneOut_honest hM xof b lay idx bits cs st w0 w1
  refine ⟨laneFsVerify_fsProve hq xof cs L idx bits st hL P fun path => ?_, hacc, ?_, ?_⟩
  · have h := (hcomplete ((path, 0), 0, 0, RqC.toRq ch.c) hc).1.1
    rw [toLaneC_laneHonestClaimsC, toSpec_laneHonestC hM b lay idx bits cs st.state st.acc w0 w1]
    exact h
  · rw [hout]
    exact hrel
  · refine RqC.toRq_injective ?_
    rw [RqC.toRq_zero]
    exact (congrArg StackAccInst.e hout).trans he

end ProtogaLattice.Exec
