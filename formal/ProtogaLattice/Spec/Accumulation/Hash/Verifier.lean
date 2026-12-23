import ProtogaLattice.Spec.Accumulation.Hash.Rounds
import ProtogaLattice.Spec.Transcript.Code.Extension
import ProtogaLattice.Proofs.Compression.Lib.SumCheck

/-!
# The interactive verifier of one step of hash-based accumulation

Paper: ePrint 2025/753, Construction 9.4 (the decision phase), with Construction 10.4's claims of
the fresh instances (Construction 5.10 with Remark 5.9) and Remark 9.3's padding. Specification
only: the verifier's decision as a function of the prover's messages, the challenges and the
opened symbols. Nothing here says how a challenge is drawn. `Spec.Accumulation.Hash.Game` runs
this verifier as a public-coin game.

* `StepParams` holds the code, the equation system, the degree bound of the system that fixes the
  length of a round message of the first sum-check, the number `radius` of positions at which a
  word may differ from a codeword, and the two size conditions.
* `roundsAccept n msgs pt claim final` is the decision of a sum-check of `n` rounds: round `j`'s
  message, a list of coefficients from degree `0` up, has values at `0` and `1` that add to the
  running claim, the next claim is its value at `pt j`, and the last claim is `final`.
* `StepInput` is the statement with its words: the public inputs and the words of the fresh
  instances over `F`, and the claims and the words of the old accumulators over `K`.
  `StepInput.claims` and `StepInput.words` are the `2^λ` claims and words that Construction 10.4
  feeds Construction 9.4.
* `StepMessages` and `StepChallenges` are the prover's messages and the verifier's randomness of
  Construction 9.4, in the order of its interaction phase.
* `StepAccepts` is the decision phase.
* `Outcome` is what an accepting run leaves: the input, the challenges and the new accumulator's
  word and claim (`Outcome.newClaim`).

## Choices

* **No out-of-domain sample.** The step is used within unique decoding, where Construction 7.2's
  out-of-domain round is not needed (Section 2.9 of the paper). The game draws none.
* **The padding of `1 + s + t`.** Construction 9.4 needs `r = 1 + s + t` evaluation claims with
  `r` a power of two. Here `t` is the number of shift queries and `s` the number of dummy
  evaluation claims: `s` copies of `(ζ₀, ν₀)` in the `s` places that `evalPoints` gives the
  out-of-domain samples (`stepPoints`, `evalValues`). In the binary order of `binEquiv ρ` the
  claims are `(ζ₀, ν₀)`, its `s` copies, and the `t` shift claims.
* **The padding of `ℓ₁ + ℓ₂`.** As in `stepOpened`: the fresh claims, the old claims, then
  `dummyClaim` with the zero word, in the binary order of `binEquiv λ`. The verifier supplies the
  dummy claims and the symbol `0` of their words.
* **A fresh claim's target `µ_i` is a prover message** (Remark 5.9), and its `η` is `0`.
* **Coordinate order.** Round `j + 1` of a sum-check binds coordinate `j`, the first coordinate of
  `Fin.cons` and the low bit of `binEquiv`, as in `Spec.Accumulation.Hash.Rounds`.
-/

namespace ProtogaLattice.Protocols.HashAccumulation

open Finset Polynomial ProtogaLattice.RoK ProtogaLattice.RoK.Code ProtogaLattice.Exec
  ProtogaLattice.Compression.Lib

/-- The parameters of one accumulation step: the code, the equation system, a bound `degree` on
the system's degree, the number `radius` of positions at which a word may differ from a codeword,
`ℓ₁ + ℓ₂ ≤ 2^λ` claims, and `1 + s + t = 2^ρ` evaluation claims, `s` of them padding. -/
structure StepParams (F K : Type) [Field F] [Field K] (m κ k ν lam l₁ l₂ s t ρ : ℕ) where
  code : LinearCode K k ν
  system : EquationSystem F m κ k
  degree : ℕ
  radius : ℕ
  fits : l₁ + l₂ ≤ 2 ^ lam
  points : 1 + s + t = 2 ^ ρ

section Decision

variable {F K : Type} [Field F] [Field K] {m κ k ν lam l₁ l₂ s t ρ : ℕ}

/-- The degree of a round message of the first sum-check: `firstDegree` at the declared bound on
the system's degree. A message has one more coefficient. -/
def StepParams.roundDegree (P : StepParams F K m κ k ν lam l₁ l₂ s t ρ) : ℕ :=
  firstDegree ν m P.degree

/-- The decision of a sum-check of `n` rounds on the messages `msgs`, each the coefficients of a
round polynomial from degree `0` up, at the challenges `pt`, from the claim `claim` to the last
claim `final` (ePrint 2025/753, Construction 9.4, decision phase, steps 1 and 2). -/
def roundsAccept {D : ℕ} : (n : ℕ) → (Fin n → Fin (D + 1) → K) → (Fin n → K) → K → K → Prop
  | 0, _, _, claim, final => claim = final
  | n + 1, msgs, pt, claim, final =>
      (coeffPoly (msgs 0)).eval 0 + (coeffPoly (msgs 0)).eval 1 = claim ∧
        roundsAccept n (Fin.tail msgs) (Fin.tail pt) ((coeffPoly (msgs 0)).eval (pt 0)) final

/-- The `1 + s + t = 2^ρ` claimed values of Construction 9.4, step 6, in the binary order: `ν₀`,
its `s` copies, and the `t` values at the shift queries. It lists the values in the order in which
`evalPoints` lists the points. -/
def evalValues (h : 1 + s + t = 2 ^ ρ) (ν₀ : K) (shifted : Fin t → K) (i : Fin ρ → Bool) : K :=
  Fin.append (Fin.append (fun _ : Fin 1 => ν₀) (fun _ : Fin s => ν₀)) shifted
    (Fin.cast h.symm (binEquiv ρ i))

/-- The prover's messages of Construction 9.4: the rounds of the first sum-check, the new word
with `ν₀` and `η` (step 3), the rounds of the second sum-check, and `µ` (step 8). -/
structure StepMessages (K : Type) (D lam ν : ℕ) where
  first : Fin lam → Fin (D + 1) → K
  newWord : (Fin ν → Bool) → K
  ν₀ : K
  η : K
  second : Fin ν → Fin 3 → K
  μ : K

/-- The verifier's randomness of Construction 9.4: `τ` and `ω` (step 1), the first sum-check's
`γ` (step 2), the shift queries and `ξ` (step 6), and the second sum-check's `α` (step 7). -/
structure StepChallenges (K : Type) (lam ν t ρ : ℕ) where
  τ : Fin lam → K
  ω : K
  γ : Fin lam → K
  shift : Fin t → Fin ν → Bool
  ξ : Fin ρ → K
  α : Fin ν → K

/-- The `2^ρ` evaluation points of the second sum-check: `ζ₀ = Â(γ)`, its `s` copies, and the `t`
shift queries. -/
def stepPoints (h : 1 + s + t = 2 ^ ρ) (cs : (Fin lam → Bool) → Claim K m κ ν) (γ : Fin lam → K)
    (shift : Fin t → Fin ν → Bool) : (Fin ρ → Bool) → Fin ν → K :=
  evalPoints h (foldPoint γ cs) (fun _ => foldPoint γ cs) shift

/-- The new claim of Construction 9.4, decision phase, step 3: `(α, µ, B̂(γ), η)`. -/
def outClaim (cs : (Fin lam → Bool) → Claim K m κ ν) (γ : Fin lam → K) (α : Fin ν → K) (μ η : K) :
    Claim K m κ ν :=
  ⟨α, μ, mlFold γ fun i => (cs i).τ, mlFold γ fun i => (cs i).x, η⟩

/-- **The decision phase of Construction 9.4** on the claims `cs`, the messages `M`, the
challenges `ch` and the opened symbols: `opened j i` is the symbol of word `i` at shift query `j`.
Both sum-checks pass their round checks, the first ends at `eq(τ, γ) (ν₀ + ω η)` and the second
at `µ eq⋆(α)`. The shift claims' values are `∑_i eq(γ, i) f_i(x_j)`, from the opened symbols. -/
def StepAccepts (P : StepParams F K m κ k ν lam l₁ l₂ s t ρ)
    (cs : (Fin lam → Bool) → Claim K m κ ν) (M : StepMessages K P.roundDegree lam ν)
    (ch : StepChallenges K lam ν t ρ) (opened : Fin t → (Fin lam → Bool) → K) : Prop :=
  roundsAccept lam M.first ch.γ (firstTarget ch.τ ch.ω cs)
      (eqVal ch.τ ch.γ * (M.ν₀ + ch.ω * M.η)) ∧
    roundsAccept ν M.second ch.α
      (secondTarget ch.ξ (evalValues P.points M.ν₀ fun j => mlFold ch.γ (opened j)))
      (M.μ * eqStar ch.ξ (stepPoints P.points cs ch.γ ch.shift) ch.α)

end Decision

section Input

variable {F K : Type} [Field F] [Field K] [Algebra F K] {m κ k ν lam l₁ l₂ s t ρ : ℕ}

/-- The statement of one accumulation step with its words (Construction 10.4): the public inputs
`xs` and the words `fresh` of the `ℓ₁` fresh instances, over `F`, and the claims `olds` and the
words `oldWords` of the `ℓ₂` old accumulators, over `K`. -/
structure StepInput (F K : Type) (m κ ν l₁ l₂ : ℕ) where
  xs : Fin l₁ → Fin κ → F
  fresh : Fin l₁ → (Fin ν → Bool) → F
  olds : Fin l₂ → Claim K m κ ν
  oldWords : Fin l₂ → (Fin ν → Bool) → K

/-- The `2^λ` claims of the step: fresh claim `j` is `(0, µ_j, (τ_j, x_j), 0)` at the prover's
target `µ_j` and the zerocheck randomness `τ_j`, then the old claims, then dummy claims. -/
noncomputable def StepInput.claims (I : StepInput F K m κ ν l₁ l₂) (S : EquationSystem F m κ k)
    (μs : Fin l₁ → K) (τs : Fin l₁ → Fin m → K) : (Fin lam → Bool) → Claim K m κ ν :=
  padCube (dummyClaim S)
    (Fin.append (fun j => (⟨0, μs j, τs j, liftWord K (I.xs j), 0⟩ : Claim K m κ ν)) I.olds)

/-- The `2^λ` words of the step: the fresh words lifted to `K`, then the old words, then zero
words. -/
def StepInput.words (I : StepInput F K m κ ν l₁ l₂) : (Fin lam → Bool) → (Fin ν → Bool) → K :=
  padCube 0 (Fin.append (fun j => liftWord K (I.fresh j)) I.oldWords)

/-- What an accepting run of the step leaves: the input, the fresh targets `µ_i` and zerocheck
randomness `τ_i`, the challenges, the new word, and the new claim's `η` and `µ`. -/
structure Outcome (F K : Type) (m κ ν lam l₁ l₂ t ρ : ℕ) where
  input : StepInput F K m κ ν l₁ l₂
  μs : Fin l₁ → K
  τs : Fin l₁ → Fin m → K
  ch : StepChallenges K lam ν t ρ
  newWord : (Fin ν → Bool) → K
  η : K
  μ : K

/-- The `2^λ` claims of the run. -/
noncomputable def Outcome.claims (o : Outcome F K m κ ν lam l₁ l₂ t ρ)
    (P : StepParams F K m κ k ν lam l₁ l₂ s t ρ) : (Fin lam → Bool) → Claim K m κ ν :=
  o.input.claims P.system o.μs o.τs

/-- The new accumulator's claim `(α, µ, B̂(γ), η)`. -/
noncomputable def Outcome.newClaim (o : Outcome F K m κ ν lam l₁ l₂ t ρ)
    (P : StepParams F K m κ k ν lam l₁ l₂ s t ρ) : Claim K m κ ν :=
  outClaim (o.claims P) o.ch.γ o.ch.α o.μ o.η

end Input

end ProtogaLattice.Protocols.HashAccumulation
