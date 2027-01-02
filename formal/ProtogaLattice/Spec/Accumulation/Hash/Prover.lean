import Mathlib.LinearAlgebra.Lagrange
import ProtogaLattice.Proofs.Accumulation.Hash.Compiled.Play

/-!
# The honest prover of one accumulation step, as a function

Paper: ePrint 2025/753, Construction 9.4 (the interaction phase) on the claims of
Construction 10.4. Specification only. `Proofs.Accumulation.Hash.Game`, `stepGame_complete`,
shows that a prover wins `stepGame` and gives no function. This module gives the function: each
message of the honest prover from the witnesses and from the challenges before it, the
challenges being the functions `Coins` of the messages so far.

A round message is the list of the coefficients of the round polynomial, from degree `0` up.
The prover reads the round function at the nodes `0, 1, …, D` and interpolates
(`roundCoeffs`). The nodes are distinct when the characteristic exceeds `D`.

* `roundCoeffs D g`: the coefficients of the polynomial of degree at most `D` through the values
  of `g` at `0, 1, …, D`.
* `honestFirst`: the round messages of the first sum-check. Round `j` sends the true round
  function of the current level (`Level.round`) and folds the level and the messages by the
  round's challenge.
* `honestRounds`: the round messages of a sum-check of a summand, from its partial sums. The
  second sum-check is it at `secondSummand`.
* `honestTargets`: the fresh targets `µ_i`, each fresh word's multilinear extension at `0`.
* `honestMessages`: **the honest prover's messages of one step**.
-/

namespace ProtogaLattice.Protocols.HashAccumulation

open Polynomial ProtogaLattice.RoK ProtogaLattice.RoK.Code ProtogaLattice.Exec
  ProtogaLattice.Compression.Lib

variable {F K : Type} [Field F] [Field K] {m κ k ν lam l₁ l₂ s t ρ n : ℕ}

/-- The coefficients, from degree `0` up, of the polynomial of degree at most `D` that has the
values of `g` at the nodes `0, 1, …, D` (Lagrange interpolation). -/
noncomputable def roundCoeffs (D : ℕ) (g : K → K) : Fin (D + 1) → K :=
  fun i => (Lagrange.interpolate Finset.univ (fun j : Fin (D + 1) => (j.val : K))
    fun j => g (j.val : K)).coeff i

/-- **The honest round messages of a sum-check of the summand `g`** over `r` rounds after the
challenges `pre`, the challenge of a round being `c` of the messages so far: a round sends
`roundCoeffs` of the partial sum with the round's coordinate free. -/
noncomputable def honestRounds (D : ℕ) (g : (Fin n → K) → K) :
    (r : ℕ) → (List (Fin (D + 1) → K) → K) → List K → Fin r → Fin (D + 1) → K
  | 0, _, _ => Fin.elim0
  | r + 1, c, pre =>
    Fin.cons (roundCoeffs D fun x => partialSum g (pre ++ [x]))
      (honestRounds D g r
        (fun l => c ((roundCoeffs D fun x => partialSum g (pre ++ [x])) :: l))
        (pre ++ [c [roundCoeffs D fun x => partialSum g (pre ++ [x])]]))

variable [Algebra F K]

/-- **The honest round messages of the first sum-check** from the level `L` with the messages
`w` of its words, the challenge of a round being `c` of the round messages so far: a round sends
`roundCoeffs` of the level's true round function, and the next round starts from the level and
the messages folded by the round's challenge. -/
noncomputable def honestFirst (P : StepParams F K m κ k ν lam l₁ l₂ s t ρ) :
    (r : ℕ) → (List (Fin (P.roundDegree + 1) → K) → K) → Level K m κ ν r →
      ((Fin r → Bool) → Fin k → K) → Fin r → Fin (P.roundDegree + 1) → K
  | 0, _, _, _ => Fin.elim0
  | r + 1, c, L, w =>
    Fin.cons (roundCoeffs P.roundDegree (L.round P.system P.code w))
      (honestFirst P r
        (fun l => c (roundCoeffs P.roundDegree (L.round P.system P.code w) :: l))
        (L.fold (c [roundCoeffs P.roundDegree (L.round P.system P.code w)]))
        (foldHead (c [roundCoeffs P.roundDegree (L.round P.system P.code w)]) w))

/-- The honest prover's fresh targets: `µ_i` is the multilinear extension of fresh word `i` at
the point `0`. -/
noncomputable def honestTargets (C : LinearCode K k ν) (ws : Fin l₁ → Fin k → F) : Fin l₁ → K :=
  fun j => mleVal (freshWord C (ws j)) 0

/-- The input of the step that the honest prover names: the public inputs, the fresh words `fs`
over `F`, and the old accumulators' claims and words. -/
def honestInput {Root : Type*} (xs : Fin l₁ → Fin κ → F) (fs : Fin l₁ → (Fin ν → Bool) → F)
    (olds : Fin l₂ → AccInstance Root K m κ ν) (oldWs : Fin l₂ → AccWitness K k ν) :
    StepInput F K m κ ν l₁ l₂ :=
  ⟨xs, fs, fun j => (olds j).claim, fun j => (oldWs j).word⟩

/-- **The honest prover's messages of one accumulation step** against the challenge functions
`C`, for the fresh pairs `(xs, ws)` with the words `fs` over `F` and the old accumulators `olds`
with their witnesses `oldWs`. In the order of Construction 9.4:

1. the rounds of the first sum-check are `honestFirst` from the level of the step's claims and
   words at the head challenges `τ_i`, `τ`, `ω`;
2. the new word is `F̂(γ)`, with `ν₀ = f̂(Â(γ))` and the new claim's `η`, at the challenges `γ`
   that `C` gives the rounds of the first sum-check;
3. the rounds of the second sum-check are `honestRounds` of `secondSummand` at the shift queries
   and `ξ` that `C` gives the new word, `ν₀` and `η`;
4. `µ` is the new word's multilinear extension at the challenges `α` of the second
   sum-check. -/
noncomputable def honestMessages {Root : Type*} (P : StepParams F K m κ k ν lam l₁ l₂ s t ρ)
    (C : Coins P) (xs : Fin l₁ → Fin κ → F) (ws : Fin l₁ → Fin k → F)
    (fs : Fin l₁ → (Fin ν → Bool) → F) (olds : Fin l₂ → AccInstance Root K m κ ν)
    (oldWs : Fin l₂ → AccWitness K k ν) : StepMessages K P.roundDegree lam ν :=
  let I := honestInput xs fs olds oldWs
  let μs := honestTargets P.code ws
  let head := C.head I μs
  let cs := stepClaims (lam := lam) P.code P.system head.1 xs ws olds oldWs
  let Ws := stepWitnesses (lam := lam) P.code P.system head.1 xs ws olds oldWs
  let first := honestFirst P lam (C.first I μs)
    (Level.start cs (fun i => (Ws i).word) head.2.1 head.2.2) fun i => (Ws i).msg
  let γ : Fin lam → K := fun j => C.first I μs ((List.ofFn first).take (j + 1))
  let new := foldWitness γ Ws
  let ν₀ := mleVal new.word (foldPoint γ cs)
  let η := (foldClaim P.system γ 0 cs Ws).η
  let mid := C.mid I μs first (new.word, ν₀, η)
  let second := honestRounds 2 (secondSummand mid.2 (stepPoints P.points cs γ mid.1) new.word) ν
    (C.second I μs first (new.word, ν₀, η)) []
  ⟨first, new.word, ν₀, η, second,
    mleVal new.word fun j => C.second I μs first (new.word, ν₀, η)
      ((List.ofFn second).take (j + 1))⟩

end ProtogaLattice.Protocols.HashAccumulation
