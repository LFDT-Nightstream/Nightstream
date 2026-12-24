import ProtogaLattice.Spec.Accumulation.Hash.Compiled.Prover
import ProtogaLattice.Proofs.Accumulation.Hash.Prover

/-!
# The compiled verifier accepts the honest prover's output

Paper: ePrint 2025/753, Construction 10.4 and Theorem 10.3, completeness, for the prover
`CompiledStep.prove` of `Spec.Accumulation.Hash.Compiled.Prover`. `compiled_complete` states
that an accepted proof exists. `prove_accepts` states that the output of `prove` is one.

* `prove_accepts`: **the compiled verifier accepts `prove`** on every `O`, and the new
  accumulator is in the tree relation with the returned witness.
* `prove_verifies`: the same with the verifier's run.
-/

namespace ProtogaLattice.Protocols.HashAccumulation.CompiledStep

open Finset ProtogaLattice.RoK ProtogaLattice.RoK.Code ProtogaLattice.RoK.HashTree
  ProtogaLattice.Exec ProtogaLattice.Compression

variable {F K : Type} [Field F] [Field K] [Algebra F K] {r c m κ k ν lam l₂ s t ρ : ℕ}
  (Z : CompiledStep F K c m κ k ν lam l₂ s t ρ) (O : Block F r c → Block F r c)

/-- **The compiled verifier accepts the honest prover's output.** Let the step's code be the
extension to `K` of a code `C₀` over `F`, read on the cube, let the system's degree be at most
the step's, let the nodes `0, …, roundDegree` be distinct in `K`, and let both trees have at
least `2^ν` leaves. For fresh pairs `(xs, ws)` that satisfy the system and old accumulators in
the accumulation relation of the accumulators' tree on `O`, the compiled verifier accepts on `O`
the new accumulator and the proof of `prove` on the honest statement, and the new accumulator
is in the same accumulation relation with the witness of `prove`. `O` is any function on the
sponge's states. -/
theorem prove_accepts (C₀ : Code.LinearCode F k (2 ^ ν))
    (hcode : Z.step.code = (C₀.extend K).onCube)
    (hdeg : Z.step.system.degree ≤ Z.step.degree)
    (hD : Function.Injective fun j : Fin (Z.step.roundDegree + 1) => (j.val : K))
    (hnF : 2 ^ ν ≤ Z.fresh.arity ^ Z.freshHeight) (hnA : 2 ^ ν ≤ Z.acc.arity ^ Z.accHeight)
    (xs : Fin Z.fresh.width → Fin κ → F) (ws : Fin Z.fresh.width → Fin k → F)
    (hsat : Z.step.system.FamilySat xs ws) (olds : Fin l₂ → AccInstance Z.acc.Digest K m κ ν)
    (oldWs : Fin l₂ → AccWitness K k ν)
    (hold : ∀ j, treeAccRelation Z.acc O Z.accHeight Z.coords (C₀.extend K) Z.step.system
      (olds j) (oldWs j)) :
    Z.AcceptsOn O (Z.honestStatement O C₀ xs ws olds) (Z.prove O C₀ xs ws olds oldWs).1
        (Z.prove O C₀ xs ws olds oldWs).2.1 ∧
      treeAccRelation Z.acc O Z.accHeight Z.coords (C₀.extend K) Z.step.system
        (Z.prove O C₀ xs ws olds oldWs).1 (Z.prove O C₀ xs ws olds oldWs).2.2 := by
  have hold' : ∀ j, AccRelation (treeCommit Z.acc O Z.accHeight Z.coords) Z.step.code
      Z.step.system (olds j) (oldWs j) := fun j => by
    rw [hcode]
    exact hold j
  have hfs : ∀ j, liftWord K (Z.honestWords C₀ ws j) = freshWord Z.step.code (ws j) :=
    fun j => by rw [hcode, honestWords, freshWord_extend]
  obtain ⟨hstep, hclaim, hword, hrel⟩ := honestMessages_accepts Z.step hdeg hD
    (treeCommit Z.acc O Z.accHeight Z.coords) (Z.spongeCoins O (Z.honestStatement O C₀ xs ws olds))
    xs ws (Z.honestWords C₀ ws) hfs olds oldWs hsat hold'
  refine ⟨⟨Z.shaped_honestProof O hnF hnA C₀ ws oldWs _ _ _,
    fun j => Z.fresh.verifiesOn_openAt O hnF _ _,
    fun j i => verifiesOn_openAt_of_treeAccRelation Z.acc O Z.accHeight Z.coords Z.step.system
      (olds i) (oldWs i) (hold i) hnA _,
    fun j => Z.fresh.map_fst_openAt O hnF _ _, fun j i => Z.acc.map_fst_openAt O hnA _ _, rfl,
    ?_⟩, ?_⟩
  · have hopened : (fun j i => (honestInput xs (Z.honestWords C₀ ws) olds oldWs).words i
        ((Z.honestRun O C₀ xs ws olds oldWs).2.2.shift j)) =
        Z.opened (Z.prove O C₀ xs ws olds oldWs).2.1 :=
      funext fun j => funext fun i => Z.opened_honestProof O C₀ xs ws
        (fun j => (olds j).claim) oldWs _ _ _ j i
    rw [← hopened]
    exact hstep
  · have hnew : (Z.prove O C₀ xs ws olds oldWs).1 =
        (accumulate (treeCommit Z.acc O Z.accHeight Z.coords) Z.step.code Z.step.system lam
          (Z.honestRun O C₀ xs ws olds oldWs).2.1 (Z.honestRun O C₀ xs ws olds oldWs).2.2.γ
          (Z.honestRun O C₀ xs ws olds oldWs).2.2.α xs ws olds oldWs).1 :=
      congrArg₂ AccInstance.mk (congrArg (treeCommit Z.acc O Z.accHeight Z.coords) hword) hclaim
    unfold treeAccRelation
    rw [hnew, ← hcode]
    exact hrel

/-- **The compiled verifier's run accepts the honest prover's output**, on every `O`:
`prove_accepts` with the verifier's run. -/
theorem prove_verifies [DecidableEq F] (C₀ : Code.LinearCode F k (2 ^ ν))
    (hcode : Z.step.code = (C₀.extend K).onCube)
    (hdeg : Z.step.system.degree ≤ Z.step.degree)
    (hD : Function.Injective fun j : Fin (Z.step.roundDegree + 1) => (j.val : K))
    (hnF : 2 ^ ν ≤ Z.fresh.arity ^ Z.freshHeight) (hnA : 2 ^ ν ≤ Z.acc.arity ^ Z.accHeight)
    (xs : Fin Z.fresh.width → Fin κ → F) (ws : Fin Z.fresh.width → Fin k → F)
    (hsat : Z.step.system.FamilySat xs ws) (olds : Fin l₂ → AccInstance Z.acc.Digest K m κ ν)
    (oldWs : Fin l₂ → AccWitness K k ν)
    (hold : ∀ j, treeAccRelation Z.acc O Z.accHeight Z.coords (C₀.extend K) Z.step.system
      (olds j) (oldWs j)) :
    (Z.verify (Z.honestStatement O C₀ xs ws olds) (Z.prove O C₀ xs ws olds oldWs).1
      (Z.prove O C₀ xs ws olds oldWs).2.1).run O = true :=
  (Z.verify_run O _ _ _).mpr
    (Z.prove_accepts O C₀ hcode hdeg hD hnF hnA xs ws hsat olds oldWs hold).1

end ProtogaLattice.Protocols.HashAccumulation.CompiledStep
