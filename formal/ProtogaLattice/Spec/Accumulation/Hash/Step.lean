import ProtogaLattice.Spec.Accumulation.Hash.Relation

/-!
# The algebra of one step of hash-based accumulation

Paper: ePrint 2025/753, Construction 9.4 (equations (14), (15) and (16)) and Construction 10.4,
the prover's steps 2 and 3. Decision record: `paper/decisions/DR-041-refresh-certificate.md`,
section 2: a certificate is one accumulation step with `ℓ₁ = 65` fresh instances and `ℓ₂ = 1` old
accumulator, padded to `2^7` claims.

There is no transcript here. Every challenge is an argument, and no statement says how a challenge
is drawn or what it is drawn after. The two sum-checks are not run: their prover messages are not
modelled. Each is stated by the two claims that it joins: the sum of its summand over the cube,
and the summand's value at the challenge point (`Proofs.Accumulation.Hash.Step`).

* `mlFold γ v` is `∑_i eq(γ, i) v_i`, the value at `γ` of the multilinear polynomial through the
  values `v_i`. Equation (14)'s `F̂`, `ŵ`, `Â` and `B̂` at `γ` are `mlFold γ` of the words, the
  messages, the evaluation points and the two parts of the circuit evaluation points.
* `gVal S ω f w A Bτ Bx` is equation (15)'s `Ĝ(F, W, A, B) = (∑_b eq(A, b) F_b) + ω P̂(B, W)`.
  `firstSummand` is the first sum-check's summand `eq(τ, I) Ĝ(F̂(I), ŵ(I), Â(I), B̂(I))` at a
  point `I`, and `firstTarget` its claimed sum `σ⁽¹⁾ = ∑_i eq(τ, i) (µ_i + ω η_i)`.
* `foldWitness γ Ws` is the new accumulator's word `f = F̂(γ)` and message `w = ŵ(γ)`.
  `foldPoint γ cs` is `ζ₀ = Â(γ)`. `foldClaim S γ α cs Ws` is the new claim: the second
  sum-check's point `α`, `µ = f̂(α)`, `β = B̂(γ)` and `η = P̂(β, w)`.
* `eqStar ξ ζs` is equation (16)'s `eq⋆(X) = ∑_i eq(i, ξ) eq(ζ_i, X)`. `secondSummand` is the
  second sum-check's summand `eq⋆(X) f̂(X)`, and `secondTarget` its claimed sum
  `σ⁽²⁾ = ∑_i eq(i, ξ) ν_i`.
* `evalPoints h ζ₀ ood shift` lists the `r = 1 + s + t = 2^ρ` points `ζ_i` of Construction 9.4,
  step 6, in the binary order: `ζ₀`, the `s` out-of-domain samples, and the `t` shift queries as
  points of the cube.
* `stepOpened` is the family of claims that Construction 10.4 feeds Construction 9.4, each with
  its word and message: the `ℓ₁` fresh claims, then the `ℓ₂` old accumulators, then dummy claims
  up to `2^λ`. `stepClaims` and `stepWitnesses` are its two halves.
* `accumulate` is the new accumulator of Construction 10.4, step 4: `acc.x = (rt, α, µ, β, η)`
  with `rt = commit f`, and `acc.w = (f, w)`.

## Choices

* The new accumulator reads four of the step's challenges: each fresh instance's zerocheck
  randomness `τ_i`, the first sum-check's randomness `γ`, and the second's, `α`. The others (`τ`,
  `ω`, the out-of-domain samples, the shift queries and `ξ`) enter the sum-check claims alone.
* A family holds at most `2^λ` claims in the binary order of `binEquiv`. The paper's `binary` has
  no stated bit order.
* A fresh word is the code over `K` on the lifted witness (`freshWord`). Appendix D lifts a word
  of the base code.
-/

namespace ProtogaLattice.Protocols.HashAccumulation

open Finset ProtogaLattice.RoK ProtogaLattice.Exec

variable {F K Root : Type*} [Field F] [Field K] [Algebra F K] {m κ k ν lam ρ : ℕ}

/-- `∑_i eq(γ, i) v_i`: the multilinear polynomial through the values `v_i`, at `γ`
(equation (14) of ePrint 2025/753). -/
def mlFold {V : Type*} [AddCommMonoid V] [Module K V] (γ : Fin lam → K)
    (v : (Fin lam → Bool) → V) : V :=
  ∑ i, eqVal (cube i) γ • v i

/-- Equation (15)'s `Ĝ(F, W, A, B) = (∑_b eq(A, b) F_b) + ω P̂(B, W)`, at `B = (Bτ, Bx)`. -/
noncomputable def gVal (S : EquationSystem F m κ k) (ω : K) (f : (Fin ν → Bool) → K)
    (w : Fin k → K) (A : Fin ν → K) (Bτ : Fin m → K) (Bx : Fin κ → K) : K :=
  mleVal f A + ω * S.bundle Bτ Bx w

/-- The first sum-check's summand at a point `I`:
`eq(τ, I) Ĝ(F̂(I), ŵ(I), Â(I), B̂(I))`. -/
noncomputable def firstSummand (S : EquationSystem F m κ k) (τ : Fin lam → K) (ω : K)
    (cs : (Fin lam → Bool) → Claim K m κ ν) (Ws : (Fin lam → Bool) → AccWitness K k ν)
    (I : Fin lam → K) : K :=
  eqVal τ I * gVal S ω (mlFold I fun i => (Ws i).word) (mlFold I fun i => (Ws i).msg)
    (mlFold I fun i => (cs i).α) (mlFold I fun i => (cs i).τ) (mlFold I fun i => (cs i).x)

/-- The first sum-check's claimed sum `σ⁽¹⁾ = ∑_i eq(τ, i) (µ_i + ω η_i)`. -/
def firstTarget (τ : Fin lam → K) (ω : K) (cs : (Fin lam → Bool) → Claim K m κ ν) : K :=
  ∑ i, eqVal τ (cube i) * ((cs i).μ + ω * (cs i).η)

/-- The new accumulator's witness: the word `f = F̂(γ)` and the message `w = ŵ(γ)`. -/
def foldWitness (γ : Fin lam → K) (Ws : (Fin lam → Bool) → AccWitness K k ν) :
    AccWitness K k ν :=
  ⟨mlFold γ fun i => (Ws i).word, mlFold γ fun i => (Ws i).msg⟩

/-- `ζ₀ = Â(γ)`, the point of the folded evaluation claim. -/
def foldPoint (γ : Fin lam → K) (cs : (Fin lam → Bool) → Claim K m κ ν) : Fin ν → K :=
  mlFold γ fun i => (cs i).α

/-- The new accumulator's claim: the point `α`, `µ = f̂(α)`, `β = B̂(γ)` and `η = P̂(β, w)`. -/
noncomputable def foldClaim (S : EquationSystem F m κ k) (γ : Fin lam → K) (α : Fin ν → K)
    (cs : (Fin lam → Bool) → Claim K m κ ν) (Ws : (Fin lam → Bool) → AccWitness K k ν) :
    Claim K m κ ν :=
  ⟨α, mleVal (foldWitness γ Ws).word α, mlFold γ fun i => (cs i).τ, mlFold γ fun i => (cs i).x,
    S.bundle (mlFold γ fun i => (cs i).τ) (mlFold γ fun i => (cs i).x) (foldWitness γ Ws).msg⟩

/-- Equation (16)'s `eq⋆(X) = ∑_i eq(i, ξ) eq(ζ_i, X)`. -/
def eqStar (ξ : Fin ρ → K) (ζs : (Fin ρ → Bool) → Fin ν → K) (X : Fin ν → K) : K :=
  ∑ i, eqVal (cube i) ξ * eqVal (ζs i) X

/-- The second sum-check's summand at a point `X`: `eq⋆(X) f̂(X)`. -/
def secondSummand (ξ : Fin ρ → K) (ζs : (Fin ρ → Bool) → Fin ν → K) (f : (Fin ν → Bool) → K)
    (X : Fin ν → K) : K :=
  eqStar ξ ζs X * mleVal f X

/-- The second sum-check's claimed sum `σ⁽²⁾ = ∑_i eq(i, ξ) ν_i`. -/
def secondTarget (ξ : Fin ρ → K) (νs : (Fin ρ → Bool) → K) : K :=
  ∑ i, eqVal (cube i) ξ * νs i

/-- The `1 + s + t = 2^ρ` points of Construction 9.4, step 6, in the binary order: `ζ₀`, the `s`
out-of-domain samples, and the `t` shift queries as points of the cube. -/
def evalPoints {s t : ℕ} (h : 1 + s + t = 2 ^ ρ) (ζ₀ : Fin ν → K) (ood : Fin s → Fin ν → K)
    (shift : Fin t → Fin ν → Bool) (i : Fin ρ → Bool) : Fin ν → K :=
  Fin.append (Fin.append (fun _ : Fin 1 => ζ₀) ood) (fun j => cube (shift j))
    (Fin.cast h.symm (binEquiv ρ i))

variable {l₁ l₂ : ℕ}

/-- The claims that Construction 10.4 feeds Construction 9.4, each with its word and message: the
`ℓ₁` fresh claims at their zerocheck randomness `τs`, the `ℓ₂` old accumulators, and dummy claims
up to `2^λ`. -/
noncomputable def stepOpened (C : LinearCode K k ν) (S : EquationSystem F m κ k)
    (τs : Fin l₁ → Fin m → K) (xs : Fin l₁ → Fin κ → F) (ws : Fin l₁ → Fin k → F)
    (olds : Fin l₂ → AccInstance Root K m κ ν) (oldWs : Fin l₂ → AccWitness K k ν) :
    (Fin lam → Bool) → Claim K m κ ν × AccWitness K k ν :=
  padCube (dummyClaim S, dummyWitness)
    (Fin.append
      (fun j => (freshClaim C (τs j) (xs j) (ws j), ⟨freshWord C (ws j), liftMsg (ws j)⟩))
      (fun j => ((olds j).claim, oldWs j)))

/-- The claims of one accumulation step. -/
noncomputable def stepClaims (C : LinearCode K k ν) (S : EquationSystem F m κ k)
    (τs : Fin l₁ → Fin m → K) (xs : Fin l₁ → Fin κ → F) (ws : Fin l₁ → Fin k → F)
    (olds : Fin l₂ → AccInstance Root K m κ ν) (oldWs : Fin l₂ → AccWitness K k ν)
    (i : Fin lam → Bool) : Claim K m κ ν :=
  (stepOpened C S τs xs ws olds oldWs i).1

/-- The words and messages of one accumulation step. -/
noncomputable def stepWitnesses (C : LinearCode K k ν) (S : EquationSystem F m κ k)
    (τs : Fin l₁ → Fin m → K) (xs : Fin l₁ → Fin κ → F) (ws : Fin l₁ → Fin k → F)
    (olds : Fin l₂ → AccInstance Root K m κ ν) (oldWs : Fin l₂ → AccWitness K k ν)
    (i : Fin lam → Bool) : AccWitness K k ν :=
  (stepOpened C S τs xs ws olds oldWs i).2

/-- The new accumulator of Construction 10.4, step 4, from `ℓ₁` fresh pairs and `ℓ₂` old
accumulators in a family of `2^λ` claims: its instance `(commit f, α, f̂(α), B̂(γ), P̂(B̂(γ), w))`
and its witness `(f, w) = (F̂(γ), ŵ(γ))`. -/
noncomputable def accumulate (commit : ((Fin ν → Bool) → K) → Root) (C : LinearCode K k ν)
    (S : EquationSystem F m κ k) (lam : ℕ) (τs : Fin l₁ → Fin m → K) (γ : Fin lam → K)
    (α : Fin ν → K) (xs : Fin l₁ → Fin κ → F) (ws : Fin l₁ → Fin k → F)
    (olds : Fin l₂ → AccInstance Root K m κ ν) (oldWs : Fin l₂ → AccWitness K k ν) :
    AccInstance Root K m κ ν × AccWitness K k ν :=
  (⟨commit (foldWitness γ (stepWitnesses C S τs xs ws olds oldWs)).word,
      foldClaim S γ α (stepClaims C S τs xs ws olds oldWs)
        (stepWitnesses C S τs xs ws olds oldWs)⟩,
    foldWitness γ (stepWitnesses C S τs xs ws olds oldWs))

end ProtogaLattice.Protocols.HashAccumulation
