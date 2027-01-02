import ProtogaLattice.Spec.Accumulation.Hash.Family
import Mathlib.Algebra.Module.LinearMap.Defs
import Mathlib.Algebra.Module.Pi

/-!
# The accumulation relation of hash-based accumulation

Paper: ePrint 2025/753 (WARP), Definitions 3.6, 5.6 and 5.7, Construction 5.10 with Remark 5.9,
Construction 10.4 and Appendix D. Decision record:
`paper/decisions/DR-041-refresh-certificate.md`, section 2. Specification only: no protocol, no
oracle and no soundness statement.

`F` is the field of the equation system and of the step witnesses, and `K` an `F`-algebra, the
field of the challenges and of an accumulator (Appendix D's `B` and `F`). A word has one symbol of
`K` per point of `{0,1}^ν`, so the code's length is `n = 2^ν`.

* `mleVal u α` is `û(α) = ∑_b eq(α, b) u_b`, the multilinear extension of the word `u`.
* `LinearCode K k ν` is Definition 3.6: an injective linear map from `K^k` to words. It is the
  only fact about the code that the relation reads.
* `Claim K m κ ν` is the explicit instance `(α, µ, β, η)` of Definition 5.7 at `r = 1`, with
  `β = (τ, x)` held as its two parts.
* `constrained C S pts τ x η` is Definition 5.6's `C[(α_i, µ_i)_{i ∈ [r]}, (P̂, β, η)]`, and
  membership in it is the multi-evaluation relation `R_{C,r}` of Definition 5.7.
  `Claim.Holds C S c u` is the twin constraint relation `R_C = R_{C,1}`.
* `AccInstance` and `AccWitness` are Construction 10.4's `acc.x = (rt, α, µ, β, η)` and
  `acc.w = (td, f, w)` without `td`. `AccRelation commit C S a W` is the relation that the
  construction's decider defines, stated with Definition 5.7: the root commits to the word, the
  word encodes the message, and the claim holds of the word.
* `freshWord`, `freshClaim`: the claim that Construction 10.4, step 2, makes of a pair `(x, w)`
  over `F` at the zerocheck randomness `τ`: `α = 0`, `µ = f̂(0)`, `β = (τ, x)` and `η = 0`.
* `dummyClaim S`, `dummyWitness`: the claim `(0, 0, (0, 0), P̂(0, 0))` of the zero word, for
  Remark 9.3's padding.

## Where this departs from the paper, and the choices made

* **The evaluation claim is on the codeword.** Definition 5.6 asks `û(α) = µ` of the codeword
  `u`, at `α ∈ K^{log n}`, and the equation claim `P̂(β, C⁻¹(u)) = η` of its message. Both are
  stated so.
* **`C⁻¹(u)` is a message that encodes to `u`.** The code is injective, so there is one.
* **`r = 0`.** Definition 5.6 writes the multi-constraint code as an intersection over `i ∈ [r]`,
  which at `r = 0` is every word. `constrained` keeps membership in the code and the equation
  claim at every `r`, as Construction 5.10's output in `R_{C,0}` needs.
* **The order inside `β`.** Construction 5.10 sets `β := (τ, x)` and Construction 10.4 sets
  `β_i := (x_i, τ_i)`. A `Claim` holds `τ` and `x` apart, so the relation fixes no order. A
  serialization must.
* **The commitment is abstract.** `commit` maps a word to a root. The Merkle tree's trapdoor `td`
  is a function of the word and is not carried, and `(rt, td) = MT.Commit(f)` is `rt = commit f`.
* **Two fields.** Appendix D is a sketch: it encodes a fresh witness with a code over the base
  field and lifts the codeword, and uses that the lift is the extension code's codeword of the
  lifted witness. This file takes the code over `K` alone and encodes the lifted witness
  (`freshWord`). The base code, the extension code of Definition D.2 and the identity between the
  two are not stated here. `Proofs.Accumulation.Hash.Fields` states them: with the code the
  extension of a base code, `freshWord` is the base codeword lifted (`freshWord_extend`).
* **The dummy claim** is a choice. Remark 9.3 names dummy claims and does not define them.
-/

namespace ProtogaLattice.Protocols.HashAccumulation

open Finset ProtogaLattice.RoK

/-- `û(α) = ∑_b eq(α, b) u_b`: the multilinear extension of a word on `{0,1}^ν`, at `α`. -/
def mleVal {K : Type*} [Field K] {ν : ℕ} (u : (Fin ν → Bool) → K) (α : Fin ν → K) : K :=
  ∑ b, eqVal (cube b) α * u b

/-- Definition 3.6 of ePrint 2025/753: a linear code with messages in `K^k` and words on
`{0,1}^ν`, an injective linear map. -/
structure LinearCode (K : Type*) [Field K] (k ν : ℕ) where
  encode : (Fin k → K) →ₗ[K] ((Fin ν → Bool) → K)
  injective : Function.Injective encode

/-- The explicit instance of the twin constraint relation (Definition 5.7 at `r = 1`): the
evaluation point `α` and target `µ`, the circuit evaluation point `β = (τ, x)` and target `η`. -/
structure Claim (K : Type*) (m κ ν : ℕ) where
  α : Fin ν → K
  μ : K
  τ : Fin m → K
  x : Fin κ → K
  η : K

/-- An accumulator's instance, Construction 10.4's `acc.x = (rt, α, µ, β, η)`. -/
structure AccInstance (Root K : Type*) (m κ ν : ℕ) where
  root : Root
  claim : Claim K m κ ν

/-- An accumulator's witness, Construction 10.4's `acc.w` without the commitment's trapdoor: the
word `f` and the message `w`. -/
structure AccWitness (K : Type*) (k ν : ℕ) where
  word : (Fin ν → Bool) → K
  msg : Fin k → K

variable {F K Root : Type*} [Field F] [Field K] [Algebra F K] {m κ k ν : ℕ}

/-- Definition 5.6's `C[(α_i, µ_i)_{i ∈ [r]}, (P̂, β, η)]` at `β = (τ, x)`: the codewords `u` with
`û(α_i) = µ_i` for every `i` whose message `w` has `P̂(β, w) = η`. Membership is Definition 5.7's
multi-evaluation relation `R_{C,r}`. -/
def constrained (C : LinearCode K k ν) (S : EquationSystem F m κ k) {r : ℕ}
    (pts : Fin r → (Fin ν → K) × K) (τ : Fin m → K) (x : Fin κ → K) (η : K) :
    Set ((Fin ν → Bool) → K) :=
  {u | ∃ w, C.encode w = u ∧ (∀ i, mleVal u (pts i).1 = (pts i).2) ∧ S.bundle τ x w = η}

/-- Definition 5.7's twin constraint relation `R_C = R_{C,1}`: the word `u` is in
`C[(α, µ), (P̂, β, η)]`. -/
def Claim.Holds (C : LinearCode K k ν) (S : EquationSystem F m κ k) (c : Claim K m κ ν)
    (u : (Fin ν → Bool) → K) : Prop :=
  u ∈ constrained C S (fun _ : Fin 1 => (c.α, c.μ)) c.τ c.x c.η

/-- The accumulation relation of Construction 10.4 under a commitment `commit` of words: the root
commits to the word, the word encodes the message, and the claim holds of the word
(Definition 5.7). -/
def AccRelation (commit : ((Fin ν → Bool) → K) → Root) (C : LinearCode K k ν)
    (S : EquationSystem F m κ k) (a : AccInstance Root K m κ ν) (W : AccWitness K k ν) : Prop :=
  a.root = commit W.word ∧ C.encode W.msg = W.word ∧ a.claim.Holds C S W.word

/-- A witness over `F` as a message over `K`. -/
def liftMsg (w : Fin k → F) : Fin k → K :=
  fun j => algebraMap F K (w j)

/-- The word of a fresh witness: the code over `K` on the lifted witness. -/
def freshWord (C : LinearCode K k ν) (w : Fin k → F) : (Fin ν → Bool) → K :=
  C.encode (liftMsg w)

/-- The claim that Construction 10.4, step 2, makes of a pair `(x, w)` over `F` at the zerocheck
randomness `τ`: `α = 0`, `µ = f̂(0)` (Remark 5.9), `β = (τ, x)` and `η = 0`. -/
def freshClaim (C : LinearCode K k ν) (τ : Fin m → K) (x : Fin κ → F) (w : Fin k → F) :
    Claim K m κ ν :=
  ⟨0, mleVal (freshWord C w) 0, τ, fun j => algebraMap F K (x j), 0⟩

/-- The dummy claim that pads a family of claims to a power of two (Remark 9.3): the zero word's
claim at the zero points, with `η = P̂(0, 0)`. -/
noncomputable def dummyClaim (S : EquationSystem F m κ k) : Claim K m κ ν :=
  ⟨0, 0, 0, 0, S.bundle 0 0 0⟩

/-- The dummy claim's witness: the zero word and the zero message. -/
def dummyWitness : AccWitness K k ν :=
  ⟨0, 0⟩

end ProtogaLattice.Protocols.HashAccumulation
