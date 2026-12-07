import ProtogaLattice.Implementation.Transcript.FiatShamir.StepParts
import ProtogaLattice.Implementation.Folding.Stack.Computation.Prover

/-!
# The step's proof, its bytes and its pattern

Decision record: `paper/decisions/DR-027-stacked-claims.md`, sections 2, 4, 5 and 7, on DR-008's
duplex and statement (`paper/decisions/DR-008-recursion-transcript.md`) and DR-007's encoding
(`paper/decisions/DR-007-fiat-shamir-transcript.md`). The step on the lane cube
(`Implementation.Folding.Lane.Computation.Step`) sends DR-027's stacked proof at `kl = kh` under this pattern; DR-030's unit
H6e deleted the stacked step's verifier on the position cube.

* `StackProof` holds, in order: the sum-check's `ℓ₀` rounds of `kl` elements of `E` and `ℓ₁`
  rounds of `kh`, each round's coefficients other than the linear one; the fresh input's `s + 2`
  values `v_1`, then the accumulator's `v_0`; the claims `Ŷ_1`, then `Ŷ_0`, two ring elements
  each; and the fold's `F_1, …, F_t`. The proof is the absorbed payloads after the statement, with
  a fixed length (`stackProofLen`) and canonical words (`encodeStackProof`, `decodeStackProof`).
* `StackChallenges`: the challenges the transcript derives, `α`, `β_lo`, `γ`, each round's, `λ⃗`,
  `σ`, `δ`, `α_f` and `c`.
* `StackClaimsProverC` is a prover by its true claims: the sum-check's messages, the claims `Y'_1`
  and `Y'_0` and `F`.
* `stackStepPattern` is the I/O pattern that the step's tag binds.
-/

namespace ProtogaLattice.Exec

open Finset ProtogaLattice.Relations ProtogaLattice.Protocols

variable {q r N M κ ℓ₀ ℓ₁ s ℓ₂ t : ℕ} [NeZero q]

/-! ## The proof -/

/-- The stacked step's proof: the coefficient rounds' and the position rounds' messages, the `J`
values `v_1` and `v_0`, the claims `Ŷ_1` and `Ŷ_0`, and the fold's `F`. -/
structure StackProof (q r D ℓ₀ ℓ₁ kl kh J t : ℕ) where
  lo : Fin ℓ₀ → Fin kl → Fq2 q r
  hi : Fin ℓ₁ → Fin kh → Fq2 q r
  v1 : Fin J → Fq2 q r
  v0 : Fin J → Fq2 q r
  Y1 : Fin 2 → RqC q D
  Y0 : Fin 2 → RqC q D
  F : Fin t → RqC q D

namespace StackProof

variable {D kl kh J : ℕ}

/-- The round messages as lists, the coefficient rounds first. -/
def msgs (π : StackProof q r D ℓ₀ ℓ₁ kl kh J t) : Fin (ℓ₀ + ℓ₁) → List (Fq2 q r) :=
  Fin.append (fun j => List.ofFn (π.lo j)) fun j => List.ofFn (π.hi j)

/-- The round messages' bytes, as the transcript absorbs them. -/
def roundBytes (π : StackProof q r D ℓ₀ ℓ₁ kl kh J t) : List (List UInt8) :=
  List.ofFn (fun j => encodeRound (π.lo j)) ++ List.ofFn fun j => encodeRound (π.hi j)

/-- The values' bytes: `v_1`, then `v_0`. -/
def valueBytes (π : StackProof q r D ℓ₀ ℓ₁ kl kh J t) : List UInt8 :=
  encodeRound π.v1 ++ encodeRound π.v0

/-- The claims' bytes: `Ŷ_1`, then `Ŷ_0`. -/
def claimBytes (π : StackProof q r D ℓ₀ ℓ₁ kl kh J t) : List UInt8 :=
  RqC.encodeVec π.Y1 ++ RqC.encodeVec π.Y0

end StackProof

/-- The proof's bytes: the rounds, the values, the claims and `F`, in transcript order. -/
def encodeStackProof {D kl kh J : ℕ} (π : StackProof q r D ℓ₀ ℓ₁ kl kh J t) : List UInt8 :=
  encodeFn encodeRound ℓ₀ π.lo ++ (encodeFn encodeRound ℓ₁ π.hi ++ (encodeRound π.v1 ++
    (encodeRound π.v0 ++ (RqC.encodeVec π.Y1 ++ (RqC.encodeVec π.Y0 ++ RqC.encodeVec π.F)))))

/-- The proof's length in bytes: `16` per element of `E` and `8 D` per ring element. -/
def stackProofLen (D ℓ₀ ℓ₁ kl kh J t : ℕ) : ℕ :=
  ℓ₀ * (kl * 16) + (ℓ₁ * (kh * 16) + (J * 16 + (J * 16 + (2 * (8 * D) + (2 * (8 * D) +
    t * (8 * D))))))

/-- The proof with bytes `bs`, if `bs` has `stackProofLen` bytes and every word is canonical. -/
def decodeStackProof (D ℓ₀ ℓ₁ kl kh J t : ℕ) (bs : List UInt8) :
    Option (StackProof q r D ℓ₀ ℓ₁ kl kh J t) :=
  if bs.length ≠ stackProofLen D ℓ₀ ℓ₁ kl kh J t then none else
  (decodePair (ℓ₀ * (kl * 16)) (decodeFn (kl * 16) (decodeFn 16 decodeFq2 kl) ℓ₀)
    (decodePair (ℓ₁ * (kh * 16)) (decodeFn (kh * 16) (decodeFn 16 decodeFq2 kh) ℓ₁)
      (decodePair (J * 16) (decodeFn 16 decodeFq2 J)
        (decodePair (J * 16) (decodeFn 16 decodeFq2 J)
          (decodePair (2 * (8 * D)) (RqC.decodeVec 2)
            (decodePair (2 * (8 * D)) (RqC.decodeVec 2) (RqC.decodeVec t)))))) bs).map
    fun p => ⟨p.1, p.2.1, p.2.2.1, p.2.2.2.1, p.2.2.2.2.1, p.2.2.2.2.2.1, p.2.2.2.2.2.2⟩

/-! ## The challenges -/

/-- The stacked step's challenges: the front end's `α`, `β_lo`, `γ`, the sum-check's point `ρ` and
`λ⃗`, then the fold's `σ`, `δ`, `α_f` and `c`. -/
structure StackChallenges (q r D ℓ₀ ℓ ℓ₂ : ℕ) where
  α : Fin ℓ → Fq2 q r
  βlo : Fin ℓ₀ → Fq2 q r
  γ : Fq2 q r
  ρ : Fin ℓ → Fq2 q r
  lam : Fin ℓ₂ → Fq2 q r
  σ : RqC q D
  δ : RqC q D
  αF : RqC q D
  c : RqC q D

/-! ## The verifier -/

variable [Fact q.Prime] [Fact (NonSquare q r)] [NeZero N]

/-! ## The prover -/

/-- A stacked prover by its true claims: the sum-check's messages after `(α, β_lo, γ)`, the fresh
input's claims `Y'_1` and the accumulator's `Y'_0` after the sum-check's point, and the fold's
`F_1, …, F_t` after the path, `σ` and `δ`. The values and the stacked claims are read from the claims
with the verifier's vectors (`toStackC`). -/
structure StackClaimsProverC (q r N ℓ₀ ℓ ℓ₂ n t : ℕ) where
  sc : (Fin ℓ → Fq2 q r) → (Fin ℓ₀ → Fq2 q r) → Fq2 q r → SumcheckBox (Fq2 q r) ℓ
  fresh : (Fin ℓ → Fq2 q r) → (Fin ℓ₀ → Fq2 q r) → Fq2 q r → (Fin ℓ → Fq2 q r) → Fin n → RqC q N
  acc : (Fin ℓ → Fq2 q r) → (Fin ℓ₀ → Fq2 q r) → Fq2 q r → (Fin ℓ → Fq2 q r) → Fin n → RqC q N
  F : StackPath (Fq2 q r) ℓ₀ ℓ ℓ₂ → RqC q N → RqC q N → Fin t → RqC q N

/-! ## DR-008's hashes -/

/-- The stacked step's I/O pattern (DR-027, section 7): the statement's absorbs, with the public
state's `2w` elements only when `w > 0`, then `α`, `β_lo` and `γ`, the `ℓ₀` coefficient rounds of
`kl` elements of `E` and the `ℓ₁` position rounds of `kh`, each followed by its challenge, the `2J`
values, `λ⃗` of `ℓ₂` elements of `E`, the `4` ring elements of the claims, `σ`, `δ`, `F`, `α_f` and
`c`, with ring elements of `D` coefficients. -/
def stackStepPattern (D κ ℓ₀ ℓ₁ kl kh J ℓ₂ t w : ℕ) : List Op :=
  [Duplex.absorbPattern "pgl/pp" 4, Duplex.absorbPattern "pgl/index" 1,
    Duplex.absorbPattern "acc/digest" 4, Duplex.absorbPattern "fresh/cm" (κ * D)] ++
  (if w = 0 then [] else [Duplex.absorbPattern "pgl/state" (w + w)]) ++
  [Duplex.squeezePattern "sum/alpha" kindE (ℓ₀ + ℓ₁), Duplex.squeezePattern "sum/beta" kindE ℓ₀,
    Duplex.squeezePattern "sum/gamma" kindE 1] ++
  (List.range ℓ₀).flatMap (fun _ =>
    [Duplex.absorbPattern "sum/round" (2 * kl), Duplex.squeezePattern "sum/r" kindE 1]) ++
  (List.range ℓ₁).flatMap (fun _ =>
    [Duplex.absorbPattern "sum/round" (2 * kh), Duplex.squeezePattern "sum/r" kindE 1]) ++
  [Duplex.absorbPattern "sum/values" ((J + J) * 2), Duplex.squeezePattern "sum/lambda" kindE ℓ₂,
    Duplex.absorbPattern "sum/claims" ((2 + 2) * D), Duplex.squeezePattern "fold/sigma" kindC 1,
    Duplex.squeezePattern "fold/delta" kindC 1, Duplex.absorbPattern "fold/F" (t * D),
    Duplex.squeezePattern "fold/alpha" kindC 1, Duplex.squeezePattern "fold/c" kindC 1]

end ProtogaLattice.Exec
