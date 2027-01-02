import ProtogaLattice.Implementation.Folding.Lane.Computation.RefreshStep
import ProtogaLattice.Implementation.Folding.Lane.Computation.RunSpec

/-!
# The refresh step on the lane cube, non-interactive: what its verifier accepts, and its prover

Decision records: `paper/decisions/DR-020-refresh.md`, sections 2, 3 and 5, for
`Implementation.Folding.Lane.Computation.RefreshStep`, as the light step's
`Implementation.Folding.Lane.Computation.StepSpec`. The spec is `Spec.Folding.Lane.RefreshStep`
(`LaneRefreshStepAccepts`, `laneRefreshStepOut`, `laneRefresh_step_complete`) at the instance of
`Implementation.Folding.Lane.Computation.Verifier`, at a radix `d` with `K` children.

* `decodeLaneRefreshProof_eq_some_iff`: a proof decodes exactly from its own encoding, of
  `laneRefreshProofLen` bytes.
* `laneRefreshFsVerify_eq_some_iff`: the verifier accepts exactly when the fold index is below
  `L`, the proof decodes, the children's commitments recombine to the accumulator's, and
  `laneRefreshAccepts` accepts at the derived path; it then outputs `laneRefreshOut`.
  `laneRefreshFsCheck_eq_error_iff` reads each reason to reject.
* `toLaneAcc_laneRefreshOut`: the output read over `R_q` is the spec's `laneRefreshStepOut`.
  `laneRefreshFsVerify_laneRefreshStepAccepts`: the verifier accepts with an output in
  `LaneAccRel` at `w` exactly when `LaneRefreshStepAccepts` holds at the derived tuple.
* `laneRefreshFsProof_spec`: the verifier derives from the prover's proof the prover's own
  challenges. `laneRefreshFsVerify_fsProve`: completeness for any prover that passes
  `laneRefreshAccepts` on every path. `laneRefreshFsVerify_honest`, from
  `laneRefresh_step_complete`: the honest proof is accepted, its output is the spec's
  `laneRefreshStepOut`, in `LaneAccRel` with bound `(K + 1) T (b − 1)` at `∑_i c_i w_i`, and its
  `e` is `0`.
* `laneRefreshHonestStep_complete`: from an accumulator in `LaneAccRel` with a bound within the
  reach `(b − 1) ∑_{j < K} d^j` of `K` balanced digits, the honest step's proof is accepted, and
  the final check `laneDecide` accepts the next state at `(K + 1) T (b − 1)`.
* `laneFsVerify_eq_none_of_laneRefreshFsVerify` and
  `laneRefreshFsVerify_eq_none_of_laneFsVerify`: with at least one child and a commitment of
  positive rank, a refresh proof is longer than a light proof at the same parameters, so each
  verifier rejects what the other accepts, whatever the hashes. `refreshDomainLabel_ne`: the two
  domains differ.
-/

namespace ProtogaLattice.Exec

open MvPolynomial Finset ProtogaLattice.Math ProtogaLattice.Relations ProtogaLattice.RoK
  ProtogaLattice.Protocols
open scoped Matrix

variable {q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t K : ℕ} [NeZero q]

/-! ## The proof's encoding -/

omit [NeZero q] in
theorem length_encodeLaneRefreshProof {D kh J : ℕ}
    (π : LaneRefreshProof q r D κ ℓ₀ ℓ₁ kh J t K) :
    (encodeLaneRefreshProof π).length = laneRefreshProofLen D κ ℓ₀ ℓ₁ kh J t K := by
  simp only [encodeLaneRefreshProof, List.length_append, length_encodeFn _ _ length_encodeRound,
    length_encodeFn _ _ RqC.length_encodeVec, length_encodeRound, RqC.length_encodeVec,
    laneRefreshProofLen]

omit [NeZero q] in
/-- A proof decodes exactly from its own encoding. -/
theorem decodeLaneRefreshProof_eq_some_iff (hq : q ≤ 2 ^ 64) {D kh J : ℕ} (bs : List UInt8)
    (π : LaneRefreshProof q r D κ ℓ₀ ℓ₁ kh J t K) :
    decodeLaneRefreshProof D κ ℓ₀ ℓ₁ kh J t K bs = some π ↔ encodeLaneRefreshProof π = bs := by
  have hR := fun (k ℓ : ℕ) => decodeFn_eq_some _ _ _
    (length_encodeRound (q := q) (r := r) (k := k)) (decodeRound_eq_some_iff (r := r) hq) ℓ
  have hlR := fun (k ℓ : ℕ) (f : Fin ℓ → Fin k → Fq2 q r) =>
    length_encodeFn _ _ (length_encodeRound (q := q) (r := r) (k := k)) ℓ f
  have hE := fun (k : ℕ) (bs : List UInt8) (c : Fin k → Fq2 q r) =>
    decodeRound_eq_some_iff (r := r) hq bs c
  have hlE : ∀ (k : ℕ) (c : Fin k → Fq2 q r), (encodeRound c).length = k * 16 :=
    fun _ c => length_encodeRound c
  have hV := fun (m : ℕ) (bs : List UInt8) (v : Fin m → RqC q D) =>
    RqC.decodeVec_eq_some_iff hq bs v
  have hVV := fun (m ℓ : ℕ) => decodeFn_eq_some _ _ _
    (RqC.length_encodeVec (q := q) (N := D) (n := m)) (hV m) ℓ
  have hlVV := fun (m ℓ : ℕ) (f : Fin ℓ → Fin m → RqC q D) =>
    length_encodeFn _ _ (RqC.length_encodeVec (q := q) (N := D) (n := m)) ℓ f
  have h := decodePair_eq_some_iff (hVV κ K) (hlVV κ K) (decodePair_eq_some_iff (hR kh ℓ₀)
    (hlR kh ℓ₀) (decodePair_eq_some_iff (hR kh ℓ₁) (hlR kh ℓ₁) (decodePair_eq_some_iff (hE J)
      (hlE J) (decodePair_eq_some_iff (hR J K) (hlR J K) (decodePair_eq_some_iff (hV 2)
        RqC.length_encodeVec (decodePair_eq_some_iff (hVV 2 K) (hlVV 2 K) (hV t)))))))
  unfold decodeLaneRefreshProof
  constructor
  · intro hd
    split_ifs at hd with hl
    obtain ⟨p, hp, rfl⟩ := Option.map_eq_some_iff.mp hd
    exact (h bs p).mp hp
  · rintro rfl
    rw [ite_eq_right (by rw [length_encodeLaneRefreshProof]; exact fun h => h rfl)]
    exact Option.map_eq_some_iff.mpr
      ⟨(π.cms, π.lo, π.hi, π.vf, π.vc, π.Yf, π.Yc, π.F), (h _ _).mpr rfl, rfl⟩

omit [NeZero q] in
theorem decodeLaneRefreshProof_encodeLaneRefreshProof (hq : q ≤ 2 ^ 64) {D kh J : ℕ}
    (π : LaneRefreshProof q r D κ ℓ₀ ℓ₁ kh J t K) :
    decodeLaneRefreshProof D κ ℓ₀ ℓ₁ kh J t K (encodeLaneRefreshProof π) = some π :=
  (decodeLaneRefreshProof_eq_some_iff hq _ π).mpr rfl

omit [NeZero q] in
/-- A proof decodes only from `laneRefreshProofLen` bytes. -/
theorem length_of_decodeLaneRefreshProof {D kh J : ℕ} {bs : List UInt8}
    {π : LaneRefreshProof q r D κ ℓ₀ ℓ₁ kh J t K}
    (h : decodeLaneRefreshProof D κ ℓ₀ ℓ₁ kh J t K bs = some π) :
    bs.length = laneRefreshProofLen D κ ℓ₀ ℓ₁ kh J t K := by
  unfold decodeLaneRefreshProof at h
  split_ifs at h with hl
  exact not_not.mp hl

omit [NeZero q] in
/-- The proof's bytes are the payloads that the transcript absorbs after the statement, in order:
the children's commitments (`refresh/children`), each round's message, the values
(`sum/values`), the claims (`sum/claims`), and `F` (`fold/F`). -/
theorem encodeLaneRefreshProof_eq {D kh J : ℕ} (π : LaneRefreshProof q r D κ ℓ₀ ℓ₁ kh J t K) :
    encodeLaneRefreshProof π =
      π.childBytes ++ π.roundBytes.flatten ++ π.valueBytes ++ π.claimBytes ++
        RqC.encodeVec π.F := by
  simp only [encodeLaneRefreshProof, LaneRefreshProof.childBytes, LaneRefreshProof.roundBytes,
    LaneRefreshProof.valueBytes, LaneRefreshProof.claimBytes, encodeFn, List.flatten_append,
    List.append_assoc]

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

omit [NeZero N] in
theorem laneRefreshFinalVC_eq (d b : ℕ) (cs : FqCCS q (2 ^ (ℓ₀ + ℓ₁)) (2 ^ ℓz) s)
    (x : Fin (cs.w + cs.w) → Fin q) (α : Fin (ℓ₀ + ℓ₁) → Fq2 q r) (θ γ : Fq2 q r)
    (ρ : Fin (ℓ₀ + ℓ₁) → Fq2 q r) (vf : Fin (s + 2) → Fq2 q r)
    (vc : Fin K → Fin (s + 2) → Fq2 q r) :
    laneRefreshFinalVC d b cs x α θ γ ρ vf vc =
      laneRefreshFinalV d b cs.toSpec cs.pubSet (cs.pubVals x) α θ γ ρ vf vc := by
  simp only [laneRefreshFinalVC, laneRefreshFinalV, laneFinalVC_eq]

/-- The executable check accepts exactly when the spec's front end on one path,
`laneRefreshAccepts` at the input accumulator read over `R_q`, accepts the recovered round
polynomials, for messages of the lengths `laneDeg`. -/
theorem laneRefreshHolds_iff {b : ℕ} (idx : (Fin ℓ₀ → Bool) ≃ Fin M)
    (bits : Fin (s + 2) ↪ (Fin ℓ₂ → Bool)) (d : ℕ) (cs : FqCCS q (2 ^ (ℓ₀ + ℓ₁)) (2 ^ ℓz) s)
    (x : Fin (cs.w + cs.w) → Fin q) (a : LaneAccC (RqC q N) (Fq2 q r) κ ℓ₀ ℓ₁ s ℓ₂ t N)
    (α : Fin (ℓ₀ + ℓ₁) → Fq2 q r) (βlo : Fin ℓ₀ → Fq2 q r) (θ γ : Fq2 q r)
    (ρ : Fin (ℓ₀ + ℓ₁) → Fq2 q r) (lam : Fin ℓ₂ → Fq2 q r) {ms : Fin (ℓ₀ + ℓ₁) → List (Fq2 q r)}
    (hms : ∀ i, (ms i).length = laneDeg (ℓ₀ + ℓ₁) b cs.degree i) (vf : Fin (s + 2) → Fq2 q r)
    (vc : Fin K → Fin (s + 2) → Fq2 q r) (Yf : Fin 2 → RqC q N) (Yc : Fin K → Fin 2 → RqC q N) :
    laneRefreshHolds idx bits d b cs x a α βlo θ γ ρ lam ms vf vc Yf Yc = true ↔
      laneRefreshAccepts crT ctwT idx bF rtT bits d b cs.toSpec cs.pubSet (cs.pubVals x)
        (toLaneAcc idx bits a) α βlo θ γ ρ lam
        (fun i => (roundPolys ms ρ (γ ^ 2 * vAccLC idx βlo (laneToLinC idx bits a).c0) i).toPoly)
        vf vc (fun c => RqC.toRq (Yf c)) (fun j c => RqC.toRq (Yc j c)) := by
  have hpos : ∀ i, 0 < laneDeg (ℓ₀ + ℓ₁) b cs.degree i := fun i => by
    simp only [laneDeg]
    omega
  rw [laneRefreshHolds, Bool.and_eq_true, Bool.and_eq_true, decide_eq_true_iff,
    decide_eq_true_iff, List.all_eq_true, laneRefreshAccepts, FqCCS.degree_toSpec,
    vAccL_toLaneAcc, reducedClaim_roundPolys, laneRefreshFinalVC_eq, ctRC_eq]
  simp only [List.mem_finRange, true_implies, decide_eq_true_eq, ctRC_eq]
  exact ⟨fun ⟨⟨h1, h2⟩, h3⟩ =>
      ⟨roundChecksAt_roundPolys (fun i => ⟨hms i, hpos i⟩) ρ _, h1, h2, h3⟩,
    fun ⟨_, h1, h2, h3⟩ => ⟨⟨h1, h2⟩, h3⟩⟩

/-- The round polynomials that the verifier recovers from the messages of `π` at the challenges
`ch`, from the claimed sum `γ² v_acc` of the input accumulator `a`'s linear equation. -/
noncomputable def laneRefreshRoundPolys {kh J : ℕ} (idx : (Fin ℓ₀ → Bool) ≃ Fin M)
    (bits : Fin (s + 2) ↪ (Fin ℓ₂ → Bool)) (a : LaneAccC (RqC q N) (Fq2 q r) κ ℓ₀ ℓ₁ s ℓ₂ t N)
    (ch : LaneRefreshChallenges q r N ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ K)
    (π : LaneRefreshProof q r N κ ℓ₀ ℓ₁ kh J t K) : Fin (ℓ₀ + ℓ₁) → Polynomial (Fq2 q r) :=
  fun i =>
    (roundPolys π.msgs ch.ρ (ch.γ ^ 2 * vAccLC idx ch.βlo (laneToLinC idx bits a).c0) i).toPoly

/-- The verifier accepts exactly when the fold index is below `L`, the proof decodes, the
children's commitments recombine to the accumulator's, and the front end's check holds at the
derived challenges; it then outputs `laneRefreshOut`. -/
theorem laneRefreshFsVerify_eq_some_iff_holds (xof : LaneHash q r N κ ℓ₀ ℓ₁ s ℓ₂ t)
    (cs : FqCCS q (2 ^ (ℓ₀ + ℓ₁)) (2 ^ ℓz) s) (d K b L : ℕ) (idx : (Fin ℓ₀ → Bool) ≃ Fin M)
    (bits : Fin (s + 2) ↪ (Fin ℓ₂ → Bool)) (st : LaneStatement q r N κ ℓ₀ ℓ₁ s ℓ₂ t cs.w)
    (bs : List UInt8) (out : LaneAccC (RqC q N) (Fq2 q r) κ ℓ₀ ℓ₁ s ℓ₂ t N × ℕ) :
    laneRefreshFsVerify xof cs d K b L idx bits st bs = some out ↔
      st.index < L ∧
        ∃ π : LaneRefreshProof q r N κ ℓ₀ ℓ₁ (mergedKh b cs.degree) (s + 2) t K,
          decodeLaneRefreshProof N κ ℓ₀ ℓ₁ (mergedKh b cs.degree) (s + 2) t K bs = some π ∧
          recomb d π.cms = st.acc.cm ∧
          laneRefreshHolds idx bits d b cs st.state st.acc (laneRefreshChallenges xof st π).α
            (laneRefreshChallenges xof st π).βlo (laneRefreshChallenges xof st π).θ
            (laneRefreshChallenges xof st π).γ (laneRefreshChallenges xof st π).ρ
            (laneRefreshChallenges xof st π).lam π.msgs π.vf π.vc π.Yf π.Yc = true ∧
          out = (laneRefreshOut idx bits st (laneRefreshChallenges xof st π) π, st.index + 1) := by
  unfold laneRefreshFsVerify laneRefreshFsCheck
  split_ifs with hL hlen
  · simp only [Except.toOption, reduceCtorEq, false_iff, not_and, not_exists]
    intro h
    omega
  · simp only [Except.toOption, reduceCtorEq, false_iff, not_and, not_exists]
    exact fun _ π hπ => absurd (length_of_decodeLaneRefreshProof hπ) hlen
  · split
    · rename_i hπ
      simp [Except.toOption, hπ]
    · rename_i π hπ
      simp only [hπ, Option.some.injEq, exists_eq_left', show st.index < L by omega, true_and]
      split_ifs with hcm h1
      · simp [Except.toOption, hcm]
      · simp [Except.toOption, not_not.mp hcm, h1, eq_comm]
      · simp [Except.toOption, h1]

omit [NeZero q] in
/-- Reading a recombination over `R_q`. -/
theorem toRq_recomb {m : ℕ} (d : ℕ) (ws : Fin K → Fin m → RqC q N) :
    (fun i => RqC.toRq (recomb d ws i)) = recomb d fun j i => RqC.toRq (ws j i) := by
  funext i
  simp only [recomb, Finset.sum_apply, Pi.smul_apply, smul_eq_mul]
  rw [← RqC.equivRq_apply, map_sum]
  simp only [map_mul, map_pow, map_natCast, RqC.equivRq_apply]

omit [NeZero q] in
/-- The children's commitments recombine to the accumulator's exactly when they do over `R_q`. -/
theorem recomb_eq_cm_iff (idx : (Fin ℓ₀ → Bool) ≃ Fin M) (bits : Fin (s + 2) ↪ (Fin ℓ₂ → Bool))
    (d : ℕ) (cms : Fin K → Fin κ → RqC q N) (a : LaneAccC (RqC q N) (Fq2 q r) κ ℓ₀ ℓ₁ s ℓ₂ t N) :
    recomb d cms = a.cm ↔
      recomb d (fun j i => RqC.toRq (cms j i)) = (toLaneAcc idx bits a).cm := by
  rw [← toRq_recomb]
  exact ⟨fun h => by rw [h]; rfl, fun h => funext fun i => RqC.toRq_injective (congrFun h i)⟩

/-- What the verifier accepts, read through the spec: the fold index is below `L`, the proof
decodes, the children's commitments recombine to the accumulator's over `R_q`, and the front end
`laneRefreshAccepts` accepts at the derived path `((α, β_lo, θ, γ, r'), λ⃗)`, for the input
accumulator read over `R_q` and the statement's public state, the recovered round polynomials, the
values and the claims; it then outputs `laneRefreshOut` and the next fold index. -/
theorem laneRefreshFsVerify_eq_some_iff {b : ℕ} (xof : LaneHash q r N κ ℓ₀ ℓ₁ s ℓ₂ t)
    (cs : FqCCS q (2 ^ (ℓ₀ + ℓ₁)) (2 ^ ℓz) s) (d K L : ℕ) (idx : (Fin ℓ₀ → Bool) ≃ Fin M)
    (bits : Fin (s + 2) ↪ (Fin ℓ₂ → Bool)) (st : LaneStatement q r N κ ℓ₀ ℓ₁ s ℓ₂ t cs.w)
    (bs : List UInt8) (out : LaneAccC (RqC q N) (Fq2 q r) κ ℓ₀ ℓ₁ s ℓ₂ t N × ℕ) :
    laneRefreshFsVerify xof cs d K b L idx bits st bs = some out ↔
      st.index < L ∧
        ∃ π : LaneRefreshProof q r N κ ℓ₀ ℓ₁ (mergedKh b cs.degree) (s + 2) t K,
          decodeLaneRefreshProof N κ ℓ₀ ℓ₁ (mergedKh b cs.degree) (s + 2) t K bs = some π ∧
          recomb d (fun j i => RqC.toRq (π.cms j i)) = (toLaneAcc idx bits st.acc).cm ∧
          laneRefreshAccepts crT ctwT idx bF rtT bits d b cs.toSpec cs.pubSet
            (cs.pubVals st.state) (toLaneAcc idx bits st.acc)
            (laneRefreshChallenges xof st π).α (laneRefreshChallenges xof st π).βlo
            (laneRefreshChallenges xof st π).θ (laneRefreshChallenges xof st π).γ
            (laneRefreshChallenges xof st π).ρ (laneRefreshChallenges xof st π).lam
            (laneRefreshRoundPolys idx bits st.acc (laneRefreshChallenges xof st π) π) π.vf π.vc
            (fun c => RqC.toRq (π.Yf c)) (fun j c => RqC.toRq (π.Yc j c)) ∧
          out = (laneRefreshOut idx bits st (laneRefreshChallenges xof st π) π, st.index + 1) := by
  rw [laneRefreshFsVerify_eq_some_iff_holds]
  refine and_congr_right fun _ => exists_congr fun π => and_congr_right fun _ =>
    and_congr (recomb_eq_cm_iff idx bits d π.cms st.acc) (and_congr_left fun _ => ?_)
  have hms : ∀ i, (π.msgs i).length = laneDeg (ℓ₀ + ℓ₁) b cs.degree i := fun i => by
    refine Fin.addCases (fun j => ?_) (fun j => ?_) i <;>
      simp [LaneRefreshProof.msgs, laneDeg, mergedKh]
  exact laneRefreshHolds_iff idx bits d cs st.state st.acc _ _ _ _ _ _ hms π.vf π.vc π.Yf π.Yc

/-- A proof of any other length than `laneRefreshProofLen` is rejected. -/
theorem laneRefreshFsVerify_eq_none_of_length (xof : LaneHash q r N κ ℓ₀ ℓ₁ s ℓ₂ t)
    (cs : FqCCS q (2 ^ (ℓ₀ + ℓ₁)) (2 ^ ℓz) s) (d K b L : ℕ) (idx : (Fin ℓ₀ → Bool) ≃ Fin M)
    (bits : Fin (s + 2) ↪ (Fin ℓ₂ → Bool)) (st : LaneStatement q r N κ ℓ₀ ℓ₁ s ℓ₂ t cs.w)
    {bs : List UInt8}
    (h : bs.length ≠ laneRefreshProofLen N κ ℓ₀ ℓ₁ (mergedKh b cs.degree) (s + 2) t K) :
    laneRefreshFsVerify xof cs d K b L idx bits st bs = none := by
  unfold laneRefreshFsVerify laneRefreshFsCheck
  split_ifs <;> simp_all [Except.toOption]

/-- What each of the verifier's reasons to reject means, in the order it checks. -/
theorem laneRefreshFsCheck_eq_error_iff (xof : LaneHash q r N κ ℓ₀ ℓ₁ s ℓ₂ t)
    (cs : FqCCS q (2 ^ (ℓ₀ + ℓ₁)) (2 ^ ℓz) s) (d K b L : ℕ) (idx : (Fin ℓ₀ → Bool) ≃ Fin M)
    (bits : Fin (s + 2) ↪ (Fin ℓ₂ → Bool)) (st : LaneStatement q r N κ ℓ₀ ℓ₁ s ℓ₂ t cs.w)
    (bs : List UInt8) (e : LaneRefreshReject) :
    laneRefreshFsCheck xof cs d K b L idx bits st bs = .error e ↔
      match e with
      | .indexAtCap => L ≤ st.index
      | .length => st.index < L ∧
          bs.length ≠ laneRefreshProofLen N κ ℓ₀ ℓ₁ (mergedKh b cs.degree) (s + 2) t K
      | .nonCanonical => st.index < L ∧
          bs.length = laneRefreshProofLen N κ ℓ₀ ℓ₁ (mergedKh b cs.degree) (s + 2) t K ∧
          decodeLaneRefreshProof (q := q) (r := r) N κ ℓ₀ ℓ₁ (mergedKh b cs.degree) (s + 2) t K
            bs = none
      | .recombination => st.index < L ∧
          ∃ π : LaneRefreshProof q r N κ ℓ₀ ℓ₁ (mergedKh b cs.degree) (s + 2) t K,
            decodeLaneRefreshProof N κ ℓ₀ ℓ₁ (mergedKh b cs.degree) (s + 2) t K bs = some π ∧
            recomb d π.cms ≠ st.acc.cm
      | .finalCheck => st.index < L ∧
          ∃ π : LaneRefreshProof q r N κ ℓ₀ ℓ₁ (mergedKh b cs.degree) (s + 2) t K,
            decodeLaneRefreshProof N κ ℓ₀ ℓ₁ (mergedKh b cs.degree) (s + 2) t K bs = some π ∧
            recomb d π.cms = st.acc.cm ∧
            laneRefreshHolds idx bits d b cs st.state st.acc (laneRefreshChallenges xof st π).α
              (laneRefreshChallenges xof st π).βlo (laneRefreshChallenges xof st π).θ
              (laneRefreshChallenges xof st π).γ (laneRefreshChallenges xof st π).ρ
              (laneRefreshChallenges xof st π).lam π.msgs π.vf π.vc π.Yf π.Yc = false := by
  unfold laneRefreshFsCheck
  split_ifs with hL hlen
  · cases e <;> simp [hL]
  · have hL' : st.index < L := not_le.mp hL
    cases e
    · simp [hL]
    · simp [hL', hlen]
    · simp [hlen]
    · simp only [Except.error.injEq, reduceCtorEq, false_iff, not_and, not_exists]
      exact fun _ π hπ _ => hlen (length_of_decodeLaneRefreshProof hπ)
    · simp only [Except.error.injEq, reduceCtorEq, false_iff, not_and, not_exists]
      exact fun _ π hπ _ => absurd (length_of_decodeLaneRefreshProof hπ) hlen
  · push Not at hlen
    split
    · rename_i hπ
      cases e <;> simp [hπ, hlen, not_le.mp hL]
    · rename_i π hπ
      simp only [hπ]
      split_ifs with hcm h1 <;> cases e <;> simp_all

/-! ## The output and the spec's step -/

/-- The spec's tuple `((π, σ), δ, α_f, c)` at the challenges `ch`, read over `R_q`: the path
`((α, β_lo, θ, γ, r'), λ⃗)`, then `σ`, `δ`, `α_f` and the vector `c`. -/
noncomputable def laneRefreshTuple (ch : LaneRefreshChallenges q r N ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ K) :
    LaneRefreshTuple (NegaQ q N) (Fq2 q r) ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ K :=
  ((((ch.α, ch.βlo, ch.θ, ch.γ, ch.ρ), ch.lam), RqC.toRq ch.σ), RqC.toRq ch.δ, RqC.toRq ch.αF,
    fun i => RqC.toRq (ch.c i))

/-- The spec's refresh step prover that a proof denotes on one path: the children's commitments,
the round polynomials `g`, the proof's values and claims, `F`, `G = 0`, and the output witness `w`
with slack `1`. -/
noncomputable def LaneRefreshProof.toSpec {kh m : ℕ}
    (π : LaneRefreshProof q r N κ ℓ₀ ℓ₁ kh (s + 2) t K)
    (g : Fin (ℓ₀ + ℓ₁) → Polynomial (Fq2 q r)) (w : Fin m → NegaQ q N) :
    LaneRefreshStepProver (NegaQ q N) (Fq2 q r) ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ (s + 2) 2 m t κ K where
  cms j i := RqC.toRq (π.cms j i)
  fe := ⟨fun _ _ _ _ i _ => g i, fun _ => π.vf, fun _ => π.vc, fun _ c => RqC.toRq (π.Yf c),
    fun _ j c => RqC.toRq (π.Yc j c)⟩
  fold _ := ⟨fun _ i => RqC.toRq (π.F i), fun _ _ => 0, fun _ _ _ => ⟨w, 1⟩⟩

omit [NeZero q] in
theorem toRq_childSlack (u : RqC q N) (j : Fin K) :
    RqC.toRq (childSlack u j) = childSlack (RqC.toRq u) j := by
  unfold childSlack
  split_ifs
  · rfl
  · exact RqC.toRq_zero

omit [NeZero q] in
theorem toRq_refreshSlacks (u : RqC q N) (i : Fin (K + 1)) :
    RqC.toRq (refreshSlacks u i) = refreshSlacks (RqC.toRq u) i := by
  refine Fin.cases ?_ (fun j => ?_) i
  · exact RqC.toRq_one
  · exact toRq_childSlack u j

/-- A fold `∑_i c_i v_i` of the fresh entry and the children's, read over `R_q`. -/
theorem toRq_sum_smul_cons {n : ℕ} (c : Fin (K + 1) → RqC q N) (a : Fin n → RqC q N)
    (f : Fin K → Fin n → RqC q N) (k : Fin n) :
    RqC.toRq ((∑ i, c i • (Fin.cons a f : Fin (K + 1) → Fin n → RqC q N) i) k) =
      (∑ i, RqC.toRq (c i) • (Fin.cons (fun k => RqC.toRq (a k)) (fun j k => RqC.toRq (f j k)) :
        Fin (K + 1) → Fin n → NegaQ q N) i) k := by
  rw [Finset.sum_apply, Finset.sum_apply, ← RqC.equivRq_apply, map_sum]
  refine sum_congr rfl fun i _ => ?_
  refine Fin.cases ?_ (fun j => ?_) i <;>
    simp only [Fin.cons_zero, Fin.cons_succ, Pi.smul_apply, smul_eq_mul, map_mul,
      RqC.equivRq_apply]

/-- The verifier's output, read over `R_q`, is the spec's `laneRefreshStepOut` for the prover
that the proof denotes, at the tuple of the challenges, whatever its round polynomials and output
witness: DR-001's verifier on the zero accumulator, the fresh instance and the children at
`(δ, α_f, c)` with `F` and `G = 0`, read with the slack `∑_i c_i u_i`, the carried point `r'`, and
the multipliers `laneMult` of the path, for a layout of `M ≥ N` slots. -/
theorem toLaneAcc_laneRefreshOut (hM : N ≤ M) (idx : (Fin ℓ₀ → Bool) ≃ Fin M)
    (bits : Fin (s + 2) ↪ (Fin ℓ₂ → Bool)) {kh m w : ℕ}
    (st : LaneStatement q r N κ ℓ₀ ℓ₁ s ℓ₂ t w)
    (ch : LaneRefreshChallenges q r N ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ K)
    (π : LaneRefreshProof q r N κ ℓ₀ ℓ₁ kh (s + 2) t K)
    (g : Fin (ℓ₀ + ℓ₁) → Polynomial (Fq2 q r)) (wt : Fin m → NegaQ q N) :
    toLaneAcc idx bits (laneRefreshOut idx bits st ch π) =
      laneRefreshStepOut crT ctwT idx bF rtT bits (toLaneAcc idx bits st.acc)
        (fun i => RqC.toRq (st.fresh i)) (π.toSpec g wt) (laneRefreshTuple ch) := by
  simp only [laneRefreshStepOut, laneRefreshTuple, laneMult]
  rw [← laneCfOf_wtC hM idx bits st.acc ch.βlo ch.ρ]
  simp only [laneRefreshOut, withTab₂, toLaneAcc, stackInst, LaneRefreshProof.toSpec,
    laneRefreshFoldInput, starFoldInput, slackAcc, hfoldVerifier, sigmaVec, map_zero, add_zero,
    zero_add]
  congr 1
  · funext k
    exact toRq_sum_smul_cons ch.c st.fresh π.cms k
  · funext k
    rw [toRq_sum_smul_cons ch.c π.Yf π.Yc k]
    simp only [Fin.tail, Finset.sum_apply, Pi.smul_apply, Fin.cons_succ]
  · funext l
    simp only [← RqC.equivRq_apply, map_add, map_mul, map_pow]
  · simp only [← RqC.equivRq_apply, map_sum, map_mul, map_pow]
  · simp only [Finset.sum_apply, Pi.smul_apply, Fin.cons_zero, smul_eq_mul,
      ← RqC.equivRq_apply, map_sum, map_mul]
    exact sum_congr rfl fun i _ => by simp only [RqC.equivRq_apply, toRq_refreshSlacks]

/-- `LaneRefreshStepAccepts` for the prover that a proof denotes on one path, with output witness
`w`: the children's commitments recombine to the accumulator's, the front end accepts the path
with the round polynomials `g`, the values and the claims, and `w` is in `LaneAccRel` at the
output accumulator `laneRefreshStepOut`. -/
theorem laneRefreshStepAccepts_toSpec_iff {m : ℕ} (Nm : NormModel (NegaQ q N))
    (A : Matrix (Fin κ) (Fin m) (NegaQ q N)) (d b γ : ℕ) (idx : (Fin ℓ₀ → Bool) ≃ Fin M)
    (pos : (Fin ℓ₁ → Bool) ≃ Fin m) (bits : Fin (s + 2) ↪ (Fin ℓ₂ → Bool))
    (lay : Layout q ℓz m N) (cs : FieldCCS (ZMod q) (ℓ₀ + ℓ₁) ℓz s) (P : Finset (Fin ℓz → Bool))
    (x : (Fin ℓz → Bool) → ZMod q)
    (inst : StackAccInst (NegaQ q N) (Fq2 q r) κ (ℓ₀ + ℓ₁) s N 2 t) (cmf : Fin κ → NegaQ q N)
    {kh : ℕ} (π : LaneRefreshProof q r N κ ℓ₀ ℓ₁ kh (s + 2) t K)
    (g : Fin (ℓ₀ + ℓ₁) → Polynomial (Fq2 q r)) (w : Fin m → NegaQ q N)
    (y : LaneRefreshTuple (NegaQ q N) (Fq2 q r) ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ K) :
    LaneRefreshStepAccepts crT ctwT idx bF rtT pos lay bits d Nm A b γ cs P x inst cmf
        (π.toSpec g w) y ↔
      recomb d (fun j i => RqC.toRq (π.cms j i)) = inst.cm ∧
        laneRefreshAccepts crT ctwT idx bF rtT bits d b cs P x inst y.1.1.1.1 y.1.1.1.2.1
          y.1.1.1.2.2.1 y.1.1.1.2.2.2.1 y.1.1.1.2.2.2.2 y.1.1.2 g π.vf π.vc
          (fun c => RqC.toRq (π.Yf c)) (fun j c => RqC.toRq (π.Yc j c)) ∧
        LaneAccRel bF rtT pos lay Nm A (cs.priv P) γ
          (laneRefreshStepOut crT ctwT idx bF rtT bits inst cmf (π.toSpec g w) y) w := by
  refine and_congr Iff.rfl (and_congr Iff.rfl ?_)
  rw [laneRefreshStepOut, laneAccRel_stackInst_iff]
  exact ⟨fun h => starFold_out h, fun h =>
    ⟨(hfoldChecks_one_iff _).mpr rfl, rfl, (hAccRel_slackRowPoly_iff Nm A _ γ _ w).mpr h⟩⟩

/-- The verifier accepts with an output whose read over `R_q` holds at `w` in `LaneAccRel`
exactly when the fold index is below `L`, the proof decodes, and `LaneRefreshStepAccepts` holds at
the tuple of the challenges the transcript derives, for the prover that the proof denotes with the
recovered round polynomials and the output witness `w`, for a layout of `M ≥ N` slots. -/
theorem laneRefreshFsVerify_laneRefreshStepAccepts (hM : N ≤ M) {b : ℕ}
    (lay : LaneLayoutC ℓz (2 ^ ℓ₁) N) (xof : LaneHash q r N κ ℓ₀ ℓ₁ s ℓ₂ t)
    (cs : FqCCS q (2 ^ (ℓ₀ + ℓ₁)) (2 ^ ℓz) s) (d K L : ℕ) (idx : (Fin ℓ₀ → Bool) ≃ Fin M)
    (bits : Fin (s + 2) ↪ (Fin ℓ₂ → Bool)) (st : LaneStatement q r N κ ℓ₀ ℓ₁ s ℓ₂ t cs.w)
    (bs : List UInt8) (Nm : NormModel (NegaQ q N))
    (A : Matrix (Fin κ) (Fin (2 ^ ℓ₁)) (NegaQ q N)) (γ : ℕ) (w : Fin (2 ^ ℓ₁) → NegaQ q N) :
    (∃ out, laneRefreshFsVerify xof cs d K b L idx bits st bs = some out ∧
        LaneAccRel bF rtT (binEquiv ℓ₁) (lay.span.toLayout q) Nm A (cs.toSpec.priv cs.pubSet) γ
          (toLaneAcc idx bits out.1) w) ↔
      st.index < L ∧
        ∃ π : LaneRefreshProof q r N κ ℓ₀ ℓ₁ (mergedKh b cs.degree) (s + 2) t K,
          decodeLaneRefreshProof N κ ℓ₀ ℓ₁ (mergedKh b cs.degree) (s + 2) t K bs = some π ∧
          LaneRefreshStepAccepts crT ctwT idx bF rtT (binEquiv ℓ₁) (lay.span.toLayout q) bits d
            Nm A b γ cs.toSpec cs.pubSet (cs.pubVals st.state) (toLaneAcc idx bits st.acc)
            (fun i => RqC.toRq (st.fresh i))
            (π.toSpec (laneRefreshRoundPolys idx bits st.acc (laneRefreshChallenges xof st π) π)
              w)
            (laneRefreshTuple (laneRefreshChallenges xof st π)) := by
  simp only [laneRefreshFsVerify_eq_some_iff, laneRefreshStepAccepts_toSpec_iff]
  constructor
  · rintro ⟨out, ⟨hL, π, hπ, hcm, hacc, rfl⟩, hrel⟩
    refine ⟨hL, π, hπ, hcm, hacc, ?_⟩
    rw [← toLaneAcc_laneRefreshOut hM idx bits st _ π _ w]
    exact hrel
  · rintro ⟨hL, π, hπ, hcm, hacc, hrel⟩
    refine ⟨_, ⟨hL, π, hπ, hcm, hacc, rfl⟩, ?_⟩
    show LaneAccRel _ _ _ _ _ _ _ _
      (toLaneAcc idx bits (laneRefreshOut idx bits st (laneRefreshChallenges xof st π) π)) w
    rw [toLaneAcc_laneRefreshOut hM idx bits st _ π
      (laneRefreshRoundPolys idx bits st.acc (laneRefreshChallenges xof st π) π) w]
    exact hrel

/-! ## The prover -/

/-- The spec's front-end prover that an executable prover denotes. -/
noncomputable def LaneRefreshProverC.toSpec {ℓ J : ℕ}
    (P : LaneRefreshProverC q r N ℓ₀ ℓ ℓ₂ J t K) :
    RefreshProver (NegaQ q N) (Fq2 q r) ℓ₀ ℓ ℓ₂ J 2 K where
  sc α βlo θ γ := (P.sc α βlo θ γ).run.toSpec
  vf := P.vf
  vc := P.vc
  Yf π c := RqC.toRq (P.Yf π c)
  Yc π j c := RqC.toRq (P.Yc π j c)

omit [Fact q.Prime] [Fact (NonSquare q r)] [NeZero N] in
/-- The verifier derives from the prover's proof the challenges the prover used, and the proof's
commitments, round messages, values, claims and `F` are those of the prover `P` at them. -/
theorem laneRefreshFsProof_spec {w : ℕ} (xof : LaneHash q r N κ ℓ₀ ℓ₁ s ℓ₂ t) (b deg : ℕ)
    (st : LaneStatement q r N κ ℓ₀ ℓ₁ s ℓ₂ t w) (cms : Fin K → Fin κ → RqC q N)
    (P : LaneRefreshProverC q r N ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ (s + 2) t K) :
    let π := laneRefreshFsProof xof b deg st cms P
    let ch := laneRefreshChallenges xof st π
    π.cms = cms ∧
      π.lo = (fun j => compress (mergedKh b deg)
        ((P.sc ch.α ch.βlo ch.θ ch.γ).run.msgs ch.ρ (Fin.castAdd ℓ₁ j))) ∧
      π.hi = (fun j => compress (mergedKh b deg)
        ((P.sc ch.α ch.βlo ch.θ ch.γ).run.msgs ch.ρ (Fin.natAdd ℓ₀ j))) ∧
      π.vf = P.vf (ch.α, ch.βlo, ch.θ, ch.γ, ch.ρ) ∧
      π.vc = P.vc (ch.α, ch.βlo, ch.θ, ch.γ, ch.ρ) ∧
      π.Yf = P.Yf ((ch.α, ch.βlo, ch.θ, ch.γ, ch.ρ), ch.lam) ∧
      π.Yc = P.Yc ((ch.α, ch.βlo, ch.θ, ch.γ, ch.ρ), ch.lam) ∧
      π.F = P.F ((ch.α, ch.βlo, ch.θ, ch.γ, ch.ρ), ch.lam) ch.σ ch.δ := by
  intro π ch
  set H := xof.toFS.oracle
  obtain ⟨αb, tr₁, h1⟩ : ∃ a tr, ((laneStatementTranscript xof.digest st).absorb
      "refresh/children" (encodeFn RqC.encodeVec K cms)).squeeze H "sum/alpha" kindE (ℓ₀ + ℓ₁)
        (16 * (ℓ₀ + ℓ₁)) = (a, tr) := ⟨_, _, rfl⟩
  obtain ⟨βb, tr₂, h2⟩ : ∃ a tr, tr₁.squeeze H "sum/beta" kindE ℓ₀ (16 * ℓ₀) = (a, tr) :=
    ⟨_, _, rfl⟩
  obtain ⟨θb, tr₃, h3⟩ : ∃ a tr, tr₂.squeeze H "sum/theta" kindE 1 16 = (a, tr) := ⟨_, _, rfl⟩
  obtain ⟨γb, tr₄, h4⟩ : ∃ a tr, tr₃.squeeze H "sum/gamma" kindE 1 16 = (a, tr) := ⟨_, _, rfl⟩
  obtain ⟨rs, tr₅, h5⟩ : ∃ rs tr, scRoundsProve H "sum/round" "sum/r"
      (laneDeg (ℓ₀ + ℓ₁) b deg) (P.sc (sampleEs q r (ℓ₀ + ℓ₁) αb) (sampleEs q r ℓ₀ βb)
        (sampleE q r θb) (sampleE q r γb)).run (ℓ₀ + ℓ₁) tr₄ [] = (rs, tr) := ⟨_, _, rfl⟩
  obtain ⟨suffix, hs1, hs2⟩ := scRoundsProve_spec H "sum/round" "sum/r"
    (laneDeg (ℓ₀ + ℓ₁) b deg) (P.sc (sampleEs q r (ℓ₀ + ℓ₁) αb) (sampleEs q r ℓ₀ βb)
      (sampleE q r θb) (sampleE q r γb)).run (ℓ₀ + ℓ₁) tr₄ [] (by simp)
  rw [h5] at hs1 hs2
  simp only [List.nil_append] at hs1
  subst hs1
  simp only [List.length_nil, List.drop_zero] at hs2
  obtain ⟨lamb, tr₆, h6⟩ : ∃ a tr, (tr₅.absorb "sum/values"
      (encodeRound (P.vf (sampleEs q r (ℓ₀ + ℓ₁) αb, sampleEs q r ℓ₀ βb, sampleE q r θb,
          sampleE q r γb, fun i => rs.getD i.val 0)) ++
        encodeFn encodeRound K (P.vc (sampleEs q r (ℓ₀ + ℓ₁) αb, sampleEs q r ℓ₀ βb,
          sampleE q r θb, sampleE q r γb, fun i => rs.getD i.val 0)))).squeeze H "sum/lambda"
        kindE ℓ₂ (16 * ℓ₂) = (a, tr) := ⟨_, _, rfl⟩
  obtain ⟨σb, tr₇, h7⟩ : ∃ a tr, (tr₆.absorb "sum/claims"
      (RqC.encodeVec (P.Yf ((sampleEs q r (ℓ₀ + ℓ₁) αb, sampleEs q r ℓ₀ βb, sampleE q r θb,
          sampleE q r γb, fun i => rs.getD i.val 0), sampleEs q r ℓ₂ lamb)) ++
        encodeFn RqC.encodeVec K (P.Yc ((sampleEs q r (ℓ₀ + ℓ₁) αb, sampleEs q r ℓ₀ βb,
          sampleE q r θb, sampleE q r γb, fun i => rs.getD i.val 0),
            sampleEs q r ℓ₂ lamb)))).squeeze H "fold/sigma" kindC 1 (8 * 5) = (a, tr) :=
    ⟨_, _, rfl⟩
  obtain ⟨δb, tr₈, h8⟩ : ∃ a tr, tr₇.squeeze H "fold/delta" kindC 1 (8 * 5) = (a, tr) :=
    ⟨_, _, rfl⟩
  have hcms : π.cms = cms := by
    simp only [π, laneRefreshFsProof, withTab, withTab₂, withTabBy, H, h1, h2, h3, h4, h5, h6, h7,
      h8]
  have hlo : π.lo = fun j => compress (mergedKh b deg) ((P.sc (sampleEs q r (ℓ₀ + ℓ₁) αb)
      (sampleEs q r ℓ₀ βb) (sampleE q r θb) (sampleE q r γb)).run.msgs
        (fun i => rs.getD i.val 0) (Fin.castAdd ℓ₁ j)) := by
    simp only [π, laneRefreshFsProof, withTab, withTab₂, withTabBy, H, h1, h2, h3, h4, h5, h6, h7,
      h8]
  have hhi : π.hi = fun j => compress (mergedKh b deg) ((P.sc (sampleEs q r (ℓ₀ + ℓ₁) αb)
      (sampleEs q r ℓ₀ βb) (sampleE q r θb) (sampleE q r γb)).run.msgs
        (fun i => rs.getD i.val 0) (Fin.natAdd ℓ₀ j)) := by
    simp only [π, laneRefreshFsProof, withTab, withTab₂, withTabBy, H, h1, h2, h3, h4, h5, h6, h7,
      h8]
  have hvf : π.vf = P.vf (sampleEs q r (ℓ₀ + ℓ₁) αb, sampleEs q r ℓ₀ βb, sampleE q r θb,
      sampleE q r γb, fun i => rs.getD i.val 0) := by
    simp only [π, laneRefreshFsProof, withTab, withTab₂, withTabBy, H, h1, h2, h3, h4, h5, h6, h7,
      h8]
  have hvc : π.vc = P.vc (sampleEs q r (ℓ₀ + ℓ₁) αb, sampleEs q r ℓ₀ βb, sampleE q r θb,
      sampleE q r γb, fun i => rs.getD i.val 0) := by
    simp only [π, laneRefreshFsProof, withTab, withTab₂, withTabBy, H, h1, h2, h3, h4, h5, h6, h7,
      h8]
  have hYf : π.Yf = P.Yf ((sampleEs q r (ℓ₀ + ℓ₁) αb, sampleEs q r ℓ₀ βb, sampleE q r θb,
      sampleE q r γb, fun i => rs.getD i.val 0), sampleEs q r ℓ₂ lamb) := by
    simp only [π, laneRefreshFsProof, withTab, withTab₂, withTabBy, H, h1, h2, h3, h4, h5, h6, h7,
      h8]
  have hYc : π.Yc = P.Yc ((sampleEs q r (ℓ₀ + ℓ₁) αb, sampleEs q r ℓ₀ βb, sampleE q r θb,
      sampleE q r γb, fun i => rs.getD i.val 0), sampleEs q r ℓ₂ lamb) := by
    simp only [π, laneRefreshFsProof, withTab, withTab₂, withTabBy, H, h1, h2, h3, h4, h5, h6, h7,
      h8]
  have hF : π.F = P.F ((sampleEs q r (ℓ₀ + ℓ₁) αb, sampleEs q r ℓ₀ βb, sampleE q r θb,
      sampleE q r γb, fun i => rs.getD i.val 0), sampleEs q r ℓ₂ lamb) (sampleChallenge q N σb)
      (sampleChallenge q N δb) := by
    simp only [π, laneRefreshFsProof, withTab, withTab₂, withTabBy, H, h1, h2, h3, h4, h5, h6, h7,
      h8]
  have hrb : π.roundBytes = List.ofFn fun i : Fin (ℓ₀ + ℓ₁) =>
      encodeRound (compress (laneDeg (ℓ₀ + ℓ₁) b deg i) ((P.sc (sampleEs q r (ℓ₀ + ℓ₁) αb)
        (sampleEs q r ℓ₀ βb) (sampleE q r θb) (sampleE q r γb)).run.msgs
          (fun i => rs.getD i.val 0) i)) := by
    rw [laneRoundBytes_eq, LaneRefreshProof.roundBytes, hlo, hhi]
  have hch : ch.α = sampleEs q r (ℓ₀ + ℓ₁) αb ∧ ch.βlo = sampleEs q r ℓ₀ βb ∧
      ch.θ = sampleE q r θb ∧ ch.γ = sampleE q r γb ∧ ch.ρ = (fun i => rs.getD i.val 0) ∧
      ch.lam = sampleEs q r ℓ₂ lamb ∧ ch.σ = sampleChallenge q N σb ∧
      ch.δ = sampleChallenge q N δb := by
    refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩ <;>
      simp only [ch, laneRefreshChallenges, LaneRefreshProof.childBytes,
        LaneRefreshProof.valueBytes, LaneRefreshProof.claimBytes, hcms, hvf, hvc, hYf, hYc, H, h1,
        h2, h3, h4, hrb, hs2, h6, h7, h8]
  obtain ⟨hα, hβ, hθ, hγ, hρ, hlam, hσ, hδ⟩ := hch
  rw [hα, hβ, hθ, hγ, hρ, hlam, hσ, hδ]
  exact ⟨hcms, hlo, hhi, hvf, hvc, hYf, hYc, hF⟩

omit [Fact q.Prime] [Fact (NonSquare q r)] [NeZero N] in
/-- The proof's messages as lists are those of the prover's round polynomials, with the lengths
`laneDeg`. -/
theorem laneRefreshFsProof_msgs {w : ℕ} (xof : LaneHash q r N κ ℓ₀ ℓ₁ s ℓ₂ t) (b deg : ℕ)
    (st : LaneStatement q r N κ ℓ₀ ℓ₁ s ℓ₂ t w) (cms : Fin K → Fin κ → RqC q N)
    (P : LaneRefreshProverC q r N ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ (s + 2) t K) :
    let π := laneRefreshFsProof xof b deg st cms P
    let ch := laneRefreshChallenges xof st π
    π.msgs = fun i => List.ofFn (compress (laneDeg (ℓ₀ + ℓ₁) b deg i)
      ((P.sc ch.α ch.βlo ch.θ ch.γ).run.msgs ch.ρ i)) := by
  intro π ch
  obtain ⟨-, hlo, hhi, -⟩ := laneRefreshFsProof_spec xof b deg st cms P
  funext i
  refine Fin.addCases (fun j => ?_) (fun j => ?_) i
  · rw [LaneRefreshProof.msgs, Fin.append_left, hlo]
    exact congrArg (fun k => List.ofFn (compress k ((P.sc ch.α ch.βlo ch.θ ch.γ).run.msgs ch.ρ
      (Fin.castAdd ℓ₁ j)))) (by simp [laneDeg, mergedKh] :
        mergedKh b deg = laneDeg (ℓ₀ + ℓ₁) b deg (Fin.castAdd ℓ₁ j))
  · rw [LaneRefreshProof.msgs, Fin.append_right, hhi]
    exact congrArg (fun k => List.ofFn (compress k ((P.sc ch.α ch.βlo ch.θ ch.γ).run.msgs ch.ρ
      (Fin.natAdd ℓ₀ j)))) (by simp [laneDeg, mergedKh] :
        mergedKh b deg = laneDeg (ℓ₀ + ℓ₁) b deg (Fin.natAdd ℓ₀ j))

/-! ## Completeness -/

/-- The non-interactive refresh step is complete: if the children's commitments recombine to the
accumulator's and the prover that `P` denotes passes the spec's front end on every path, at the
statement's accumulator and public state, the verifier accepts its proof, with any `F`, and
outputs `laneRefreshOut` at the derived challenges and the next fold index. -/
theorem laneRefreshFsVerify_fsProve (hq : q ≤ 2 ^ 64) {b : ℕ}
    (xof : LaneHash q r N κ ℓ₀ ℓ₁ s ℓ₂ t) (cs : FqCCS q (2 ^ (ℓ₀ + ℓ₁)) (2 ^ ℓz) s) (d L : ℕ)
    (idx : (Fin ℓ₀ → Bool) ≃ Fin M) (bits : Fin (s + 2) ↪ (Fin ℓ₂ → Bool))
    (st : LaneStatement q r N κ ℓ₀ ℓ₁ s ℓ₂ t cs.w) (hL : st.index < L)
    (cms : Fin K → Fin κ → RqC q N) (hcm : recomb d cms = st.acc.cm)
    (P : LaneRefreshProverC q r N ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ (s + 2) t K)
    (hP : ∀ π, P.toSpec.LaneAccepts crT ctwT idx bF rtT bits d b cs.toSpec cs.pubSet
      (cs.pubVals st.state) (toLaneAcc idx bits st.acc) π) :
    laneRefreshFsVerify xof cs d K b L idx bits st (laneRefreshFsProve xof b cs.degree st cms P) =
      some (laneRefreshOut idx bits st
        (laneRefreshChallenges xof st (laneRefreshFsProof xof b cs.degree st cms P))
        (laneRefreshFsProof xof b cs.degree st cms P), st.index + 1) := by
  obtain ⟨hcms, -, -, hvf, hvc, hYf, hYc, -⟩ := laneRefreshFsProof_spec xof b cs.degree st cms P
  have hmsgs := laneRefreshFsProof_msgs xof b cs.degree st cms P
  dsimp only at hmsgs
  refine (laneRefreshFsVerify_eq_some_iff xof cs d K L idx bits st _ _).mpr
    ⟨hL, laneRefreshFsProof xof b cs.degree st cms P,
      decodeLaneRefreshProof_encodeLaneRefreshProof hq _,
      (recomb_eq_cm_iff idx bits d _ st.acc).mp (hcms.symm ▸ hcm), ?_, rfl⟩
  set π := laneRefreshFsProof xof b cs.degree st cms P
  set ch := laneRefreshChallenges xof st π
  have hacc := hP ((ch.α, ch.βlo, ch.θ, ch.γ, ch.ρ), ch.lam)
  simp only [RefreshProver.LaneAccepts, laneRefreshAccepts, LaneRefreshProverC.toSpec,
    SumcheckProverC.toSpec_msgs, FqCCS.degree_toSpec, vAccL_toLaneAcc] at hacc
  obtain ⟨hrc, hfin, h1, h0⟩ := hacc
  have hK : ∀ i, 1 ≤ laneDeg (ℓ₀ + ℓ₁) b cs.degree i := fun i => by
    simp only [laneDeg]
    omega
  have hrec := toPoly_roundPolys hK hrc
  rw [laneRefreshAccepts, FqCCS.degree_toSpec, vAccL_toLaneAcc]
  unfold laneRefreshRoundPolys
  simp only [hmsgs, hrec, hvf, hvc, hYf, hYc]
  exact ⟨hrc, hfin, h1, h0⟩

/-! ## The honest prover -/

/-- Two front-end provers are equal when their five parts are. -/
theorem refreshProver_ext {R E : Type*} [CommRing E] {ℓ₀' ℓ ℓ₂' J ν K' : ℕ}
    {P Q : RefreshProver R E ℓ₀' ℓ ℓ₂' J ν K'} (h1 : P.sc = Q.sc) (h2 : P.vf = Q.vf)
    (h3 : P.vc = Q.vc) (h4 : P.Yf = Q.Yf) (h5 : P.Yc = Q.Yc) : P = Q := by
  cases P
  cases Q
  cases h1
  cases h2
  cases h3
  cases h4
  cases h5
  rfl

/-- The executable sum-check prover is the spec's honest prover of `laneRefreshQ`. -/
theorem toSpec_laneRefreshScC (d b : ℕ) (L : LaneLayoutC ℓz (2 ^ ℓ₁) N)
    (idx : (Fin ℓ₀ → Bool) ≃ Fin M) (cs : FqCCS q (2 ^ (ℓ₀ + ℓ₁)) (2 ^ ℓz) s)
    (x : Fin (cs.w + cs.w) → Fin q) (Lin : AccLin (RqC q N) (Fq2 q r) (ℓ₀ + ℓ₁) ((s + 1) * 2))
    (wf : Fin (2 ^ ℓ₁) → RqC q N) (ws : Fin K → Fin (2 ^ ℓ₁) → RqC q N)
    (α : Fin (ℓ₀ + ℓ₁) → Fq2 q r) (βlo : Fin ℓ₀ → Fq2 q r) (θ γ : Fq2 q r) :
    (laneRefreshScC d b L idx cs x Lin wf ws α βlo θ γ).run.toSpec =
      honest (laneRefreshQ crT ctwT idx bF rtT (binEquiv ℓ₁) (L.span.toLayout q) d b cs.toSpec
        cs.pubSet (cs.pubVals x) (toRqLin Lin) α βlo θ γ (fun i => RqC.toRq (wf i))
        (fun j i => RqC.toRq (ws j i))) := by
  have hnc : VPoly.toMv (ncVPoly b α θ fun j => cfTab (r := r) idx (binEquiv ℓ₁) (ws j)) =
      ncQ b α θ fun j => freshCf crT idx (binEquiv ℓ₁) fun i => RqC.toRq (ws j i) := by
    simp only [cfTab_eq]
    exact toMv_ncVPoly b α θ _
  rw [laneRefreshScC]
  simp only [withTab, withTab₂]
  rw [toSpec_prover, VPoly.toMv_add, VPoly.toMv_mul, VPoly.toMv_const,
    toMv_laneVPoly L idx cs x Lin (recomb d ws) wf α βlo γ, hnc, laneRefreshQ, toRq_recomb]

/-- The executable honest prover is the spec's `laneRefreshHonest` at the public values `x`, for
a coefficient layout of `M ≥ N` slots. -/
theorem toSpec_laneRefreshHonestC (hM : N ≤ M) (d b : ℕ) (L : LaneLayoutC ℓz (2 ^ ℓ₁) N)
    (idx : (Fin ℓ₀ → Bool) ≃ Fin M) (bits : Fin (s + 2) ↪ (Fin ℓ₂ → Bool))
    (cs : FqCCS q (2 ^ (ℓ₀ + ℓ₁)) (2 ^ ℓz) s) (x : Fin (cs.w + cs.w) → Fin q)
    (a : LaneAccC (RqC q N) (Fq2 q r) κ ℓ₀ ℓ₁ s ℓ₂ t N) (wf : Fin (2 ^ ℓ₁) → RqC q N)
    (ws : Fin K → Fin (2 ^ ℓ₁) → RqC q N) :
    (laneRefreshHonestC d b L idx bits cs x a wf ws).toSpec =
      laneRefreshHonest crT ctwT idx bF rtT (binEquiv ℓ₁) (L.span.toLayout q) bits d b cs.toSpec
        cs.pubSet (cs.pubVals x) (toLaneAcc idx bits a) (fun i => RqC.toRq (wf i))
        (fun j i => RqC.toRq (ws j i)) := by
  have hLin := toRqLin_laneToLinC idx bits a
  have hC : ∀ βlo ρ, laneCfC idx (laneToLinC idx bits a) βlo ρ =
      laneCf crT ctwT idx bF ((toLaneAcc idx bits a).toLin bF rtT) βlo ρ := fun βlo ρ => by
    rw [laneCfC_eq hM, hLin]
  refine refreshProver_ext ?_ ?_ ?_ ?_ ?_
  · funext α βlo θ γ
    show (laneRefreshScC d b L idx cs x (laneToLinC idx bits a) wf ws α βlo θ γ).run.toSpec = _
    rw [toSpec_laneRefreshScC, hLin]
    rfl
  · funext ρ k
    show readCfC (laneCfC idx (laneToLinC idx bits a) ρ.2.1 ρ.2.2.2.2 k)
      (claimOf (laneValC L cs ρ.2.2.2.2 1 wf)) = _
    rw [readCfC_eq, hC]
    simp only [claimOf, toRq_laneValC, RqC.toRq_one]
    rfl
  · funext ρ j k
    show readCfC (laneCfC idx (laneToLinC idx bits a) ρ.2.1 ρ.2.2.2.2 k)
      (claimOf (laneValC L cs ρ.2.2.2.2 (childSlack (laneToLinC idx bits a).u j) (ws j))) = _
    rw [readCfC_eq, hC]
    simp only [claimOf, toRq_laneValC, toRq_childSlack]
    rfl
  · funext π
    show (fun c => RqC.toRq (stackClaimC bits (laneCfC idx (laneToLinC idx bits a) π.1.2.1
      π.1.2.2.2.2) π.2 (claimOf (laneValC L cs π.1.2.2.2.2 1 wf)) c)) = _
    rw [stackClaimC_eq, hC]
    simp only [claimOf, toRq_laneValC, RqC.toRq_one]
    rfl
  · funext π j
    show (fun c => RqC.toRq (stackClaimC bits (laneCfC idx (laneToLinC idx bits a) π.1.2.1
      π.1.2.2.2.2) π.2 (claimOf (laneValC L cs π.1.2.2.2.2
        (childSlack (laneToLinC idx bits a).u j) (ws j))) c)) = _
    rw [stackClaimC_eq, hC]
    simp only [claimOf, toRq_laneValC, toRq_childSlack]
    rfl

omit [NeZero q] [Fact q.Prime] [Fact (NonSquare q r)] [NeZero N] in
/-- The spec's honest fold of the fresh input and the children onto the zero accumulator sends
`F = 0` and `G = 0` when every input's rows vanish at its opening. -/
theorem hfoldHonest_star_eq_zero {R : Type*} [CommRing R] {m p n : ℕ}
    (f : Fin n → MvPolynomial (Fin p ⊕ Fin m) R) (cmf : Fin κ → R) (cms : Fin K → Fin κ → R)
    (u : R) (Yf : Fin p → R) (Y : Fin K → Fin p → R) (σ : R) (ws : Fin (K + 1) → Fin m → R)
    (hex : ∀ i l, eval (Option.elim' (refreshSlacks u i)
      (Sum.elim ((Fin.cons Yf Y : Fin (K + 1) → Fin p → R) i) (ws i))) (homogenize 1 (f l)) = 0)
    (δ α : R) :
    (hfoldHonest 1 (slackRowPoly f) (starFoldInput t K cmf cms u Yf Y σ) (Fin.cons 0 ws)).F δ =
        0 ∧
      (hfoldHonest 1 (slackRowPoly f) (starFoldInput t K cmf cms u Yf Y σ) (Fin.cons 0 ws)).G δ
        α = 0 := by
  constructor
  · funext i
    show (foldF (sigmaVec t σ) (fun i => homogenize 1 (slackRowPoly f i))
      (Option.elim' 0 (Sum.elim 0 0)) δ).coeff ((i : ℕ) + 1) = 0
    have h0 : (Option.elim' (0 : R) (Sum.elim (0 : Fin (p + 1) → R) (0 : Fin m → R))) =
        Option.elim' 0 0 := funext fun o => by rcases o with _ | v | v <;> rfl
    have hz : foldF (sigmaVec t σ) (fun i => homogenize 1 (slackRowPoly f i))
        (Option.elim' 0 (Sum.elim 0 0)) δ = 0 := by
      simp only [foldF, h0, eval_homogenize_zero_zero le_rfl, map_zero, mul_zero,
        Finset.sum_const_zero]
    rw [hz, Polynomial.coeff_zero]
  · refine (hfoldChecks_one_iff _).mp (hfoldChecks_hfoldHonest
      (fun i => totalDegree_slackRowPoly_le f i) (fun j i => ?_) δ α)
    show eval (Sum.elim (Fin.cons (refreshSlacks u j)
      ((Fin.cons Yf Y : Fin (K + 1) → Fin p → R) j)) (ws j)) (slackRowPoly f i) = 0
    rw [eval_slackRowPoly]
    exact hex j i

/-- The honest step's output, read over `R_q`, is the spec's: `laneRefreshStepOut` for the honest
step prover `laneRefreshStepHonest` at the tuple of the derived challenges, for children's
commitments `cms` that open to the children and a layout of `M ≥ N` slots. The spec's honest fold
sends `F = 0` and `G = 0` on the exact stacked claims. -/
theorem toLaneAcc_laneRefreshOut_honest (hM : N ≤ M) (xof : LaneHash q r N κ ℓ₀ ℓ₁ s ℓ₂ t)
    (d b : ℕ) (lay : LaneLayoutC ℓz (2 ^ ℓ₁) N) (idx : (Fin ℓ₀ → Bool) ≃ Fin M)
    (bits : Fin (s + 2) ↪ (Fin ℓ₂ → Bool)) (cs : FqCCS q (2 ^ (ℓ₀ + ℓ₁)) (2 ^ ℓz) s)
    (A : Matrix (Fin κ) (Fin (2 ^ ℓ₁)) (NegaQ q N))
    (st : LaneStatement q r N κ ℓ₀ ℓ₁ s ℓ₂ t cs.w) (wf : Fin (2 ^ ℓ₁) → RqC q N)
    (ws : Fin K → Fin (2 ^ ℓ₁) → RqC q N) (cms : Fin K → Fin κ → RqC q N)
    (hcms : ∀ j, A *ᵥ (fun i => RqC.toRq (ws j i)) = fun i => RqC.toRq (cms j i)) :
    let π := laneRefreshFsProof xof b cs.degree st cms
      (laneRefreshHonestC d b lay idx bits cs st.state st.acc wf ws)
    let ch := laneRefreshChallenges xof st π
    toLaneAcc idx bits (laneRefreshOut idx bits st ch π) =
      laneRefreshStepOut crT ctwT idx bF rtT bits (toLaneAcc idx bits st.acc)
        (fun i => RqC.toRq (st.fresh i))
        (laneRefreshStepHonest crT ctwT idx bF rtT (binEquiv ℓ₁) (lay.span.toLayout q) bits d b A
          cs.toSpec cs.pubSet (cs.pubVals st.state) (toLaneAcc idx bits st.acc)
          (fun i => RqC.toRq (st.fresh i)) (fun i => RqC.toRq (wf i))
          fun j i => RqC.toRq (ws j i))
        (laneRefreshTuple ch) := by
  intro π ch
  obtain ⟨hcm, -, -, -, -, hYf, hYc, hF⟩ := laneRefreshFsProof_spec xof b cs.degree st cms
    (laneRefreshHonestC d b lay idx bits cs st.state st.acc wf ws)
  have hspec := toSpec_laneRefreshHonestC hM d b lay idx bits cs st.state st.acc wf ws
  rw [toLaneAcc_laneRefreshOut hM idx bits st ch π (fun _ => 0)
    (0 : Fin (2 ^ ℓ₁) → NegaQ q N)]
  set fe := laneRefreshHonest crT ctwT idx bF rtT (binEquiv ℓ₁) (lay.span.toLayout q) bits d b
    cs.toSpec cs.pubSet (cs.pubVals st.state) (toLaneAcc idx bits st.acc)
    (fun i => RqC.toRq (wf i)) fun j i => RqC.toRq (ws j i)
  have hYf' : (fun c => RqC.toRq (π.Yf c)) =
      fe.Yf ((ch.α, ch.βlo, ch.θ, ch.γ, ch.ρ), ch.lam) := by
    rw [← hspec, hYf]
    rfl
  have hYc' : (fun j c => RqC.toRq (π.Yc j c)) =
      fe.Yc ((ch.α, ch.βlo, ch.θ, ch.γ, ch.ρ), ch.lam) := by
    rw [← hspec, hYc]
    rfl
  have hF0 : (fun i => RqC.toRq (π.F i)) = 0 := funext fun i => by
    rw [hF]
    exact RqC.toRq_zero
  have hcms' : (fun j i => RqC.toRq (π.cms j i)) = fun j => A *ᵥ fun i => RqC.toRq (ws j i) := by
    rw [hcm]
    exact funext fun j => (hcms j).symm
  set G := laneMult crT ctwT idx bF bits ((toLaneAcc idx bits st.acc).toLin bF rtT) ch.βlo ch.ρ
    ch.lam
  obtain ⟨hFz, hGz⟩ := hfoldHonest_star_eq_zero (t := t)
    (laneStackRowPoly bF rtT (binEquiv ℓ₁) (lay.span.toLayout q) (cs.toSpec.priv cs.pubSet) ch.ρ
      G)
    (fun i => RqC.toRq (st.fresh i)) (fun j => A *ᵥ fun i => RqC.toRq (ws j i))
    (toLaneAcc idx bits st.acc).u (fe.Yf ((ch.α, ch.βlo, ch.θ, ch.γ, ch.ρ), ch.lam))
    (fe.Yc ((ch.α, ch.βlo, ch.θ, ch.γ, ch.ρ), ch.lam)) (RqC.toRq ch.σ)
    (Fin.cons (fun i => RqC.toRq (wf i)) fun j i => RqC.toRq (ws j i))
    (fun i l => by
      rw [eval_homogenize_laneStackRowPoly]
      revert l
      refine Fin.cases ?_ (fun j => ?_) i
      · exact (laneStackRows_eq_zero_iff bF rtT (binEquiv ℓ₁) (lay.span.toLayout q)
          (cs.toSpec.priv cs.pubSet) _ G 1 _ _).mpr rfl
      · exact (laneStackRows_eq_zero_iff bF rtT (binEquiv ℓ₁) (lay.span.toLayout q)
          (cs.toSpec.priv cs.pubSet) _ G _ _ _).mpr rfl)
    (RqC.toRq ch.δ) (RqC.toRq ch.αF)
  simp only [laneRefreshStepOut, LaneRefreshProof.toSpec, laneRefreshStepHonest,
    laneRefreshFoldInput, laneRefreshTuple]
  rw [hYf', hYc', hF0, hcms', hFz, hGz]

/-- The honest step, from `laneRefresh_step_complete`: for at least one child, children `w_j` of
norm at most `b − 1` that open the commitments `cms` and whose parent `∑_j d^j w_j` is in
`LaneAccRel` at the statement's accumulator, a fresh witness `w_f` in `CCSFreshRelLane` with
bound `b − 1` at the statement's public state, a layout of `M ≥ N` slots and a challenge set that
contains every challenge the sampler draws, the verifier accepts the honest proof with output
`laneRefreshOut`; `LaneRefreshStepAccepts` holds for `laneRefreshStepHonest` at the derived tuple
with bound `(K + 1) T (b − 1)`; the output read over `R_q` is in `LaneAccRel` with that bound at
`∑_i c_i w_i`; and its `e` is `0`. -/
theorem laneRefreshFsVerify_honest (hq : q ≤ 2 ^ 64) (h5 : 5 ≤ q) (hM : N ≤ M) {b : ℕ}
    (hb : 1 ≤ b) (hK : 0 < K) (Ch : ChallengeSet (negaNorm q N))
    (hC : ∀ x ∈ Math.negaChallenges q N 2, x ∈ Ch.C) (xof : LaneHash q r N κ ℓ₀ ℓ₁ s ℓ₂ t)
    (cs : FqCCS q (2 ^ (ℓ₀ + ℓ₁)) (2 ^ ℓz) s) (d L : ℕ) (lay : LaneLayoutC ℓz (2 ^ ℓ₁) N)
    (idx : (Fin ℓ₀ → Bool) ≃ Fin M) (bits : Fin (s + 2) ↪ (Fin ℓ₂ → Bool))
    (A : Matrix (Fin κ) (Fin (2 ^ ℓ₁)) (NegaQ q N))
    (st : LaneStatement q r N κ ℓ₀ ℓ₁ s ℓ₂ t cs.w) (hL : st.index < L)
    (wf : Fin (2 ^ ℓ₁) → RqC q N) (ws : Fin K → Fin (2 ^ ℓ₁) → RqC q N)
    (cms : Fin K → Fin κ → RqC q N) {γ : ℕ}
    (hcms : ∀ j, A *ᵥ (fun i => RqC.toRq (ws j i)) = fun i => RqC.toRq (cms j i))
    (hws : ∀ j, (negaNorm q N).vecNorm (fun i => RqC.toRq (ws j i)) ≤ b - 1)
    (hwf : CCSFreshRelLane crT (negaNorm q N) A (lay.span.toLayout q) cs.toSpec cs.pubSet
      (cs.pubVals st.state) (b - 1) (fun i => RqC.toRq (st.fresh i)) fun i => RqC.toRq (wf i))
    (hacc : LaneAccRel bF rtT (binEquiv ℓ₁) (lay.span.toLayout q) (negaNorm q N) A
      (cs.toSpec.priv cs.pubSet) γ (toLaneAcc idx bits st.acc)
      (recomb d fun j i => RqC.toRq (ws j i))) :
    let P := laneRefreshHonestC d b lay idx bits cs st.state st.acc wf ws
    let π := laneRefreshFsProof xof b cs.degree st cms P
    let ch := laneRefreshChallenges xof st π
    laneRefreshFsVerify xof cs d K b L idx bits st (laneRefreshFsProve xof b cs.degree st cms P) =
        some (laneRefreshOut idx bits st ch π, st.index + 1) ∧
      LaneRefreshStepAccepts crT ctwT idx bF rtT (binEquiv ℓ₁) (lay.span.toLayout q) bits d
        (negaNorm q N) A b ((K + 1) * Ch.T * (b - 1)) cs.toSpec cs.pubSet (cs.pubVals st.state)
        (toLaneAcc idx bits st.acc) (fun i => RqC.toRq (st.fresh i))
        (laneRefreshStepHonest crT ctwT idx bF rtT (binEquiv ℓ₁) (lay.span.toLayout q) bits d b A
          cs.toSpec cs.pubSet (cs.pubVals st.state) (toLaneAcc idx bits st.acc)
          (fun i => RqC.toRq (st.fresh i)) (fun i => RqC.toRq (wf i))
          fun j i => RqC.toRq (ws j i))
        (laneRefreshTuple ch) ∧
      LaneAccRel bF rtT (binEquiv ℓ₁) (lay.span.toLayout q) (negaNorm q N) A
        (cs.toSpec.priv cs.pubSet) ((K + 1) * Ch.T * (b - 1))
        (toLaneAcc idx bits (laneRefreshOut idx bits st ch π))
        (fun i => RqC.toRq (laneRefreshWit ch.c wf ws i)) ∧
      (laneRefreshOut idx bits st ch π).e = 0 := by
  intro P π ch
  have hc : ∀ i, RqC.toRq (ch.c i) ∈ Ch.C := fun i => hC _ (toRq_sampleChallenge_mem h5 _)
  have hcomplete := fun (y : LaneRefreshTuple (NegaQ q N) (Fq2 q r) ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ K)
      (hy : ∀ i, y.2.2.2 i ∈ Ch.C) => laneRefresh_step_complete (ctw := ctwT) (idx := idx)
    (bits := bits) (d := d) negaNorm_norm_le_iff hb hM hK Ch A cs.toSpec cs.pubSet
    (cs.pubVals st.state) (toLaneAcc idx bits st.acc) hacc hws hwf y hy
  obtain ⟨hstep, hwit, hrel, -, he⟩ := hcomplete (laneRefreshTuple ch) hc
  have hout := toLaneAcc_laneRefreshOut_honest hM xof d b lay idx bits cs A st wf ws cms hcms
  have hcm : recomb d cms = st.acc.cm := by
    refine (recomb_eq_cm_iff idx bits d cms st.acc).mpr ?_
    rw [← hacc.1, mulVec_recomb]
    exact congrArg (recomb d) (funext fun j => (hcms j).symm)
  refine ⟨laneRefreshFsVerify_fsProve hq xof cs d L idx bits st hL cms hcm P fun path => ?_,
    hstep, ?_, ?_⟩
  · rw [toSpec_laneRefreshHonestC hM d b lay idx bits cs st.state st.acc wf ws]
    exact (hcomplete ((path, 0), 0, 0, fun i => RqC.toRq (ch.c i)) hc).1.2.1
  · have hw' : (fun i => RqC.toRq (laneRefreshWit ch.c wf ws i)) =
        ∑ i, RqC.toRq (ch.c i) • (Fin.cons (fun k => RqC.toRq (wf k))
          (fun j k => RqC.toRq (ws j k)) : Fin (K + 1) → Fin (2 ^ ℓ₁) → NegaQ q N) i :=
      funext fun k => toRq_sum_smul_cons ch.c wf ws k
    rw [hout, hw']
    rw [hwit] at hrel
    exact hrel
  · refine RqC.toRq_injective ?_
    rw [RqC.toRq_zero]
    exact (congrArg StackAccInst.e hout).trans he

variable (hq : q ≤ 2 ^ 64) (h5 : 5 ≤ q) (hM : N ≤ M) {b : ℕ} (hb : 1 ≤ b)
  (Ch : ChallengeSet (negaNorm q N)) (hC : ∀ x ∈ Math.negaChallenges q N 2, x ∈ Ch.C)

include hq h5 hM hb hC in
/-- One honest refresh step with `K + 1` children at a radix `0 < d ≤ 2 (b − 1) + 1`, from an
accumulator in DR-030's relation with a bound `γ` within the reach `(b − 1) ∑_{j ≤ K} d^j` of the
children's balanced digits: the verifier accepts the proof, with the next state's accumulator and
fold index; the next state is in DR-030's relation with bound `(K + 2) T (b − 1)`, whatever `γ`,
so the final check `laneDecide` accepts it at that bound; and its output has `e = 0`. -/
theorem laneRefreshHonestStep_complete (xof : LaneHash q r N κ ℓ₀ ℓ₁ s ℓ₂ t)
    (cs : FqCCS q (2 ^ (ℓ₀ + ℓ₁)) (2 ^ ℓz) s) (lay : LaneLayoutC ℓz (2 ^ ℓ₁) N)
    (idx : (Fin ℓ₀ → Bool) ≃ Fin M) (bits : Fin (s + 2) ↪ (Fin ℓ₂ → Bool))
    (A : Matrix (Fin κ) (Fin (2 ^ ℓ₁)) (RqC q N)) (pp : List UInt8) (L : ℕ) {d K γ : ℕ}
    (hd0 : 0 < d) (hd : d ≤ 2 * (b - 1) + 1) (hγ : γ ≤ (b - 1) * ∑ i ∈ range (K + 1), d ^ i)
    (st : LaneRunState q r N κ ℓ₀ ℓ₁ s ℓ₂ t (2 ^ ℓ₁)) (x : Fin (cs.w + cs.w) → Fin q)
    (wf : Fin (2 ^ ℓ₁) → RqC q N)
    (hacc : LaneAccRel bF rtT (binEquiv ℓ₁) (lay.span.toLayout q) (negaNorm q N)
      (A.map RqC.toRq) (cs.toSpec.priv cs.pubSet) γ (toLaneAcc idx bits st.acc)
      fun j => RqC.toRq (st.w j))
    (hw : ∀ j, RqC.infNorm (wf j) ≤ b - 1) (hsat : cs.satC (pubZC lay cs x wf) = true)
    (hL : st.index < L) :
    let step := laneRefreshHonestStep xof cs d (K + 1) b lay idx bits A pp st x wf
    laneRefreshFsVerify xof cs d (K + 1) b L idx bits step.1 step.2.1 =
        some (step.2.2.acc, step.2.2.index) ∧
      LaneAccRel bF rtT (binEquiv ℓ₁) (lay.span.toLayout q) (negaNorm q N) (A.map RqC.toRq)
        (cs.toSpec.priv cs.pubSet) ((K + 1 + 1) * Ch.T * (b - 1))
        (toLaneAcc idx bits step.2.2.acc) (fun j => RqC.toRq (step.2.2.w j)) ∧
      laneDecide lay idx bits cs A ((K + 1 + 1) * Ch.T * (b - 1)) step.2.2.acc step.2.2.w =
        true ∧
      step.2.2.acc.e = 0 := by
  intro step
  let ws : Fin (K + 1) → Fin (2 ^ ℓ₁) → RqC q N := RqC.vecSubDigits d (b - 1) (K + 1) st.w
  let cms : Fin (K + 1) → Fin κ → RqC q N := fun j => A *ᵥ ws j
  let stmt : LaneStatement q r N κ ℓ₀ ℓ₁ s ℓ₂ t cs.w := ⟨pp, st.index, st.acc, A *ᵥ wf, x⟩
  let π := laneRefreshFsProof xof b cs.degree stmt cms
    (laneRefreshHonestC d b lay idx bits cs x st.acc wf ws)
  let ch := laneRefreshChallenges xof stmt π
  have hstep : step = (stmt, encodeLaneRefreshProof π,
      ⟨laneRefreshOut idx bits stmt ch π, laneRefreshWit ch.c wf ws, st.index + 1⟩) := rfl
  have hsum : recomb d ws = st.w := RqC.sum_vecSubDigits d (b - 1) K st.w
  have hrecomb : (recomb d fun j i => RqC.toRq (ws j i)) = fun i => RqC.toRq (st.w i) := by
    rw [← toRq_recomb, hsum]
  have hnorm : ∀ c, RqC.infNorm (st.w c) ≤ γ := fun c => by
    rw [RqC.infNorm_eq_negaInfNorm, ← negaNorm_norm]
    exact ((negaNorm q N).norm_le_vecNorm (fun j => RqC.toRq (st.w j)) c).trans hacc.2.1
  have hws : ∀ j, (negaNorm q N).vecNorm (fun i => RqC.toRq (ws j i)) ≤ b - 1 := fun j =>
    (negaNorm q N).vecNorm_le_iff.mpr fun c => by
      rw [negaNorm_norm, ← RqC.infNorm_eq_negaInfNorm]
      exact RqC.infNorm_subDigits_le hd0 hd ((hnorm c).trans hγ) j
  have hcms : ∀ j, A.map RqC.toRq *ᵥ (fun i => RqC.toRq (ws j i)) =
      fun i => RqC.toRq (cms j i) := fun j => funext fun i => by
    rw [← RqC.toRq_commit, RqC.commit_eq_mulVec]
  obtain ⟨hv, -, hrel, he⟩ := laneRefreshFsVerify_honest hq h5 hM hb (Nat.succ_pos K) Ch hC xof cs
    d L lay idx bits (A.map RqC.toRq) stmt hL wf ws cms hcms hws
    (freshRelLane_of_honest lay cs A x hw hsat) (by rw [hrecomb]; exact hacc)
  rw [hstep]
  exact ⟨hv, hrel, (laneDecide_iff lay idx bits cs A _ _ _).mpr hrel, he⟩

/-! ## The two kinds of step -/

omit [NeZero q] [Fact q.Prime] [Fact (NonSquare q r)] [NeZero N] in
/-- With at least one child and a commitment of positive rank over a ring of positive degree, a
refresh proof is longer than a light step's proof at the same parameters. -/
theorem stackProofLen_lt_laneRefreshProofLen {D kh J : ℕ} (hK : 0 < K) (hκ : 0 < κ)
    (hD : 0 < D) :
    stackProofLen D ℓ₀ ℓ₁ kh kh J t < laneRefreshProofLen D κ ℓ₀ ℓ₁ kh J t K := by
  obtain ⟨K', rfl⟩ : ∃ K', K = K' + 1 := ⟨K - 1, by omega⟩
  have h : 0 < κ * (8 * D) := by positivity
  simp only [stackProofLen, laneRefreshProofLen, Nat.add_mul, one_mul]
  omega

/-- The light step's verifier rejects every proof that the refresh step's verifier accepts, for
at least one child and a commitment of positive rank, with any hashes, statements and caps: the
two proofs have different lengths. -/
theorem laneFsVerify_eq_none_of_laneRefreshFsVerify (hK : 0 < K) (hκ : 0 < κ) {b : ℕ}
    (xof xof' : LaneHash q r N κ ℓ₀ ℓ₁ s ℓ₂ t) (cs : FqCCS q (2 ^ (ℓ₀ + ℓ₁)) (2 ^ ℓz) s)
    (d L L' : ℕ) (idx : (Fin ℓ₀ → Bool) ≃ Fin M) (bits : Fin (s + 2) ↪ (Fin ℓ₂ → Bool))
    (st st' : LaneStatement q r N κ ℓ₀ ℓ₁ s ℓ₂ t cs.w) {bs : List UInt8}
    {out : LaneAccC (RqC q N) (Fq2 q r) κ ℓ₀ ℓ₁ s ℓ₂ t N × ℕ}
    (h : laneRefreshFsVerify xof cs d K b L idx bits st bs = some out) :
    laneFsVerify xof' cs b L' idx bits st' bs = none := by
  obtain ⟨-, π, hπ, -⟩ := (laneRefreshFsVerify_eq_some_iff_holds xof cs d K b L idx bits st bs
    out).mp h
  refine laneFsVerify_eq_none_of_length xof' cs b L' idx bits st' ?_
  rw [length_of_decodeLaneRefreshProof hπ]
  exact (stackProofLen_lt_laneRefreshProofLen hK hκ (Nat.pos_of_ne_zero (NeZero.ne N))).ne'

/-- The refresh step's verifier rejects every proof that the light step's verifier accepts, for
at least one child and a commitment of positive rank, with any hashes, statements and caps. -/
theorem laneRefreshFsVerify_eq_none_of_laneFsVerify (hK : 0 < K) (hκ : 0 < κ) {b : ℕ}
    (xof xof' : LaneHash q r N κ ℓ₀ ℓ₁ s ℓ₂ t) (cs : FqCCS q (2 ^ (ℓ₀ + ℓ₁)) (2 ^ ℓz) s)
    (d L L' : ℕ) (idx : (Fin ℓ₀ → Bool) ≃ Fin M) (bits : Fin (s + 2) ↪ (Fin ℓ₂ → Bool))
    (st st' : LaneStatement q r N κ ℓ₀ ℓ₁ s ℓ₂ t cs.w) {bs : List UInt8}
    {out : LaneAccC (RqC q N) (Fq2 q r) κ ℓ₀ ℓ₁ s ℓ₂ t N × ℕ}
    (h : laneFsVerify xof cs b L idx bits st bs = some out) :
    laneRefreshFsVerify xof' cs d K b L' idx bits st' bs = none := by
  obtain ⟨-, π, hπ, -⟩ := (laneFsVerify_eq_some_iff_holds xof cs b L idx bits st bs out).mp h
  refine laneRefreshFsVerify_eq_none_of_length xof' cs d K b L' idx bits st' ?_
  rw [length_of_decodeStackProof hπ]
  exact (stackProofLen_lt_laneRefreshProofLen hK hκ (Nat.pos_of_ne_zero (NeZero.ne N))).ne

/-- The refresh step's DR-008 domain is not the light step's. -/
theorem refreshDomainLabel_ne : refreshDomainLabel ≠ domainLabel := by
  decide

end ProtogaLattice.Exec
