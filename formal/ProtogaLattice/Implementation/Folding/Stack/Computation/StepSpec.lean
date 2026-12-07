import ProtogaLattice.Implementation.Folding.Stack.Computation.Step
import ProtogaLattice.Spec.Folding.Stack.Step

/-!
# The step's proof decodes from its encoding, and the prover it denotes

Decision record: `paper/decisions/DR-027-stacked-claims.md`, sections 7 and 8, for
`Implementation.Folding.Stack.Computation.Step`, with DR-007's encoding (`paper/decisions/DR-007-fiat-shamir-transcript.md`).
The spec is `Spec.Folding.Stack.Step`. The step on the lane cube reads its proof through these
(`Implementation.Folding.Lane.Computation.StepSpec`).

* `decodeStackProof_eq_some_iff`: a proof decodes exactly from its own encoding, which has
  `stackProofLen` bytes (`length_encodeStackProof`, `decodeStackProof_encodeStackProof`,
  `length_of_decodeStackProof`).
* `StackProof.toSpec` is the spec's step prover that a proof denotes on one path, and `stackTuple`
  the spec's tuple `((π, σ), δ, α_f, c)` of the derived challenges.
-/

namespace ProtogaLattice.Exec

open MvPolynomial Finset ProtogaLattice.Math ProtogaLattice.Relations ProtogaLattice.RoK
  ProtogaLattice.Protocols

variable {q r N M κ ℓ₀ ℓ₁ s ℓ₂ t : ℕ} [NeZero q]

/-! ## The proof's encoding -/

omit [NeZero q] in
theorem length_encodeStackProof {D kl kh J : ℕ} (π : StackProof q r D ℓ₀ ℓ₁ kl kh J t) :
    (encodeStackProof π).length = stackProofLen D ℓ₀ ℓ₁ kl kh J t := by
  simp only [encodeStackProof, List.length_append, length_encodeFn _ _ length_encodeRound,
    length_encodeRound, RqC.length_encodeVec, stackProofLen]

omit [NeZero q] in
/-- A proof decodes exactly from its own encoding. -/
theorem decodeStackProof_eq_some_iff (hq : q ≤ 2 ^ 64) {D kl kh J : ℕ} (bs : List UInt8)
    (π : StackProof q r D ℓ₀ ℓ₁ kl kh J t) :
    decodeStackProof D ℓ₀ ℓ₁ kl kh J t bs = some π ↔ encodeStackProof π = bs := by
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
  have h := decodePair_eq_some_iff (hR kl ℓ₀) (hlR kl ℓ₀) (decodePair_eq_some_iff (hR kh ℓ₁)
    (hlR kh ℓ₁) (decodePair_eq_some_iff (hE J) (hlE J) (decodePair_eq_some_iff (hE J) (hlE J)
      (decodePair_eq_some_iff (hV 2) RqC.length_encodeVec
        (decodePair_eq_some_iff (hV 2) RqC.length_encodeVec (hV t))))))
  unfold decodeStackProof
  constructor
  · intro hd
    split_ifs at hd with hl
    obtain ⟨p, hp, rfl⟩ := Option.map_eq_some_iff.mp hd
    exact (h bs p).mp hp
  · rintro rfl
    rw [ite_eq_right (by rw [length_encodeStackProof]; exact fun h => h rfl)]
    exact Option.map_eq_some_iff.mpr
      ⟨(π.lo, π.hi, π.v1, π.v0, π.Y1, π.Y0, π.F), (h _ _).mpr rfl, rfl⟩

omit [NeZero q] in
theorem decodeStackProof_encodeStackProof (hq : q ≤ 2 ^ 64) {D kl kh J : ℕ}
    (π : StackProof q r D ℓ₀ ℓ₁ kl kh J t) :
    decodeStackProof D ℓ₀ ℓ₁ kl kh J t (encodeStackProof π) = some π :=
  (decodeStackProof_eq_some_iff hq _ π).mpr rfl

omit [NeZero q] in
/-- A proof decodes only from `stackProofLen` bytes. -/
theorem length_of_decodeStackProof {D kl kh J : ℕ} {bs : List UInt8}
    {π : StackProof q r D ℓ₀ ℓ₁ kl kh J t}
    (h : decodeStackProof D ℓ₀ ℓ₁ kl kh J t bs = some π) :
    bs.length = stackProofLen D ℓ₀ ℓ₁ kl kh J t := by
  unfold decodeStackProof at h
  split_ifs at h with hl
  exact not_not.mp hl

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

/-- The spec's tuple `((π, σ), δ, α_f, c)` at the challenges `ch`, read over `R_q`: the path
`((α, β_lo, γ, r'), λ⃗)`, then `σ`, `δ`, `α_f` and `c`. -/
noncomputable def stackTuple (ch : StackChallenges q r N ℓ₀ (ℓ₀ + ℓ₁) ℓ₂) :
    (StackPath (Fq2 q r) ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ × NegaQ q N) × NegaQ q N × NegaQ q N × NegaQ q N :=
  ((((ch.α, ch.βlo, ch.γ, ch.ρ), ch.lam), RqC.toRq ch.σ), RqC.toRq ch.δ, RqC.toRq ch.αF,
    RqC.toRq ch.c)

/-- The spec's stacked step prover that a proof denotes on one path: the round polynomials `g`, the
proof's values and claims, `F`, `G = 0`, and the output witness `w` with slack `1`. -/
noncomputable def StackProof.toSpec {kl kh m : ℕ} (π : StackProof q r N ℓ₀ ℓ₁ kl kh (s + 2) t)
    (g : Fin (ℓ₀ + ℓ₁) → Polynomial (Fq2 q r)) (w : Fin m → NegaQ q N) :
    StackStepProver (NegaQ q N) (Fq2 q r) ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ (s + 2) 2 m t where
  rp _ := ⟨fun _ _ _ i _ => g i, fun _ _ _ _ => π.v1, fun _ _ _ _ => π.v0,
    fun _ _ _ _ _ c => RqC.toRq (π.Y1 c), fun _ _ _ _ _ c => RqC.toRq (π.Y0 c)⟩
  fold _ := ⟨fun _ i => RqC.toRq (π.F i), fun _ _ => 0, fun _ _ _ => ⟨w, 1⟩⟩

end ProtogaLattice.Exec
