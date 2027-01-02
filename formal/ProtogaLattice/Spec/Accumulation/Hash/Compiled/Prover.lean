import ProtogaLattice.Spec.Accumulation.Hash.Prover
import ProtogaLattice.Proofs.Accumulation.Hash.Compiled.Complete

/-!
# The honest prover of the compiled step, as a function

Paper: ePrint 2025/753, Construction 10.4 with the Fiat-Shamir transcript of
`Spec.Accumulation.Hash.Compiled`. Specification only. `compiled_complete` shows that an
accepted proof exists. This module names one: the proof that the honest prover outputs, as a
function of the public inputs, the witnesses, the old accumulators with their witnesses, the
base code and the function `O` that answers the permutation's calls.

* `honestWords`: the fresh words over `F`, the base codewords of the witnesses on the cube.
* `honestStatement`: the statement, with the fresh root the commitment to those codewords.
* `honestRun`: the messages `honestMessages` of the interactive prover against the transcript's
  own challenges `spongeCoins`, and those challenges.
* `prove`: **the honest prover's output**: the new accumulator's instance, the proof and the new
  accumulator's witness.
-/

namespace ProtogaLattice.Protocols.HashAccumulation.CompiledStep

open ProtogaLattice.RoK ProtogaLattice.RoK.Code ProtogaLattice.RoK.HashTree ProtogaLattice.Exec

variable {F K : Type} [Field F] [Field K] [Algebra F K] {r c m κ k ν lam l₂ s t ρ : ℕ}
  (Z : CompiledStep F K c m κ k ν lam l₂ s t ρ) (O : Block F r c → Block F r c)
  (C₀ : Code.LinearCode F k (2 ^ ν))

/-- The fresh words of the honest prover over `F`: the base codeword of each witness, read on
the cube. -/
def honestWords (ws : Fin Z.fresh.width → Fin k → F) : Fin Z.fresh.width → (Fin ν → Bool) → F :=
  fun a => cubeWord ν (C₀.enc (ws a))

/-- The statement of the honest prover: the public inputs, the commitment on `O` to the base
codewords of the witnesses, and the old accumulators. -/
def honestStatement (xs : Fin Z.fresh.width → Fin κ → F) (ws : Fin Z.fresh.width → Fin k → F)
    (olds : Fin l₂ → AccInstance Z.acc.Digest K m κ ν) : Z.Statement :=
  ⟨xs, freshCommit Z.fresh O Z.freshHeight C₀ ws, olds⟩

/-- **The honest prover's messages and the challenges that the transcript gives them** on `O`:
`honestMessages` of the step against `spongeCoins` of the honest statement, with the `τ_i` and
the step's challenges at those messages. -/
noncomputable def honestRun (xs : Fin Z.fresh.width → Fin κ → F)
    (ws : Fin Z.fresh.width → Fin k → F) (olds : Fin l₂ → AccInstance Z.acc.Digest K m κ ν)
    (oldWs : Fin l₂ → AccWitness K k ν) :
    StepMessages K Z.step.roundDegree lam ν ×
      (Fin Z.fresh.width → Fin m → K) × StepChallenges K lam ν t ρ :=
  let coins := Z.spongeCoins O (Z.honestStatement O C₀ xs ws olds)
  let M := honestMessages Z.step coins xs ws (Z.honestWords C₀ ws) olds oldWs
  (M, coins.challenges (honestInput xs (Z.honestWords C₀ ws) olds oldWs)
    (honestTargets Z.step.code ws) M)

/-- **The honest prover of the compiled step** on `O` with the base code `C₀`, for the public
inputs `xs`, the witnesses `ws` and the old accumulators `olds` with their witnesses `oldWs`.
With `M` the messages and `ch` the challenges of `honestRun`, it outputs

* the new accumulator's instance: the commitment on `O` to the new word `M.newWord`, and the
  step's output claim at `ch` with `M.µ` and `M.η`;
* the proof `honestProof`: the fresh targets, the messages, and at each shift query of `ch` the
  opened rows with their authentication paths on `O`;
* the new accumulator's witness, that of `accumulate` at `ch`. -/
noncomputable def prove (xs : Fin Z.fresh.width → Fin κ → F)
    (ws : Fin Z.fresh.width → Fin k → F) (olds : Fin l₂ → AccInstance Z.acc.Digest K m κ ν)
    (oldWs : Fin l₂ → AccWitness K k ν) :
    AccInstance Z.acc.Digest K m κ ν × Z.Proof × AccWitness K k ν :=
  let run := Z.honestRun O C₀ xs ws olds oldWs
  (⟨treeCommit Z.acc O Z.accHeight Z.coords run.1.newWord,
      outClaim (Z.claims (Z.honestStatement O C₀ xs ws olds) (honestTargets Z.step.code ws)
        run.2.1) run.2.2.γ run.2.2.α run.1.μ run.1.η⟩,
    Z.honestProof O C₀ ws oldWs (honestTargets Z.step.code ws) run.1 run.2.2.shift,
    (accumulate (treeCommit Z.acc O Z.accHeight Z.coords) Z.step.code Z.step.system lam run.2.1
      run.2.2.γ run.2.2.α xs ws olds oldWs).2)

end ProtogaLattice.Protocols.HashAccumulation.CompiledStep
