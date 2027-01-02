import ProtogaLattice.Proofs.Accumulation.Hash.Compiled.Verifier
import ProtogaLattice.Proofs.Accumulation.Hash.Compiled.Play
import ProtogaLattice.Proofs.Accumulation.Hash.Fields
import ProtogaLattice.Proofs.Accumulation.Hash.Instance

/-!
# Completeness of the compiled step

Paper: ePrint 2025/753, Construction 10.4 and Theorem 10.3, completeness, for the scheme of
`Spec.Accumulation.Hash.Compiled`. The oracle `O` that answers the permutation's calls is any
function: completeness uses nothing about it.

* `spongeCoins O x`: the challenges of the compiled transcript on a statement, as functions of
  the prover's messages (`Coins`, `Proofs.Accumulation.Hash.Compiled.Play`). The new root is the
  commitment to the new word.
* `honestProof`: the proof an honest prover sends for interactive messages `M` and shift queries
  `shift`: the messages, and for each shift query the row of the fresh words and the row of each
  old accumulator's word at that position, with the honest authentication paths.
* `opened_honestProof`: the symbols that proof opens are the symbols of the step's words.
* `shaped_honestProof`: its paths have the trees' heights (`Proof.Shaped`), for trees of at least
  `2^ν` leaves.
* `compiled_complete`: for fresh pairs in the relation, with the fresh root the commitment to
  their base codewords, and old accumulators in the accumulation relation of the trees, there are
  a new accumulator, a proof and a witness such that the compiled verifier accepts on `O` and the
  new accumulator is in the accumulation relation with the witness. The messages come from the
  honest prover of `accumulate` (`stepGame_complete`) played against the transcript's own
  challenges (`stepGame_play`).
* `verify_complete`: the same with the verifier's run.
-/

namespace ProtogaLattice.Protocols.HashAccumulation.CompiledStep

open Finset ProtogaLattice.RoK ProtogaLattice.RoK.Code ProtogaLattice.RoK.HashTree
  ProtogaLattice.Exec ProtogaLattice.Compression

variable {F K : Type} [Field F] [Field K] [Algebra F K] {r c m κ k ν lam l₂ s t ρ : ℕ}
  (Z : CompiledStep F K c m κ k ν lam l₂ s t ρ) (O : Block F r c → Block F r c)

/-- The challenges of the compiled transcript on the statement `x`, as functions of the prover's
messages, with the commitment to the new word as the new root. -/
def spongeCoins (x : Z.Statement) : Coins Z.step where
  head _ μs := Z.decodeHead (Z.squeezeOn O (Z.firstOps x μs []))
  first _ μs msgs := Z.decK (Z.squeezeOn O (Z.firstOps x μs msgs))
  mid _ μs first sent := Z.decodeMid (Z.squeezeOn O (Z.secondOps x μs first
    (treeCommit Z.acc O Z.accHeight Z.coords sent.1) sent.2.1 sent.2.2 []))
  second _ μs first sent msgs := Z.decK (Z.squeezeOn O (Z.secondOps x μs first
    (treeCommit Z.acc O Z.accHeight Z.coords sent.1) sent.2.1 sent.2.2 msgs))

/-- **The honest prover's proof** for the fresh witnesses `ws`, the old accumulators' witnesses
`oldWs`, the fresh targets `μs`, the interactive messages `M` and the shift queries `shift`: the
messages, and at each shift query the opened row of the fresh words' base codewords and of each
old accumulator's word, with the honest authentication paths on `O`. -/
def honestProof (C₀ : Code.LinearCode F k (2 ^ ν)) (ws : Fin Z.fresh.width → Fin k → F)
    (oldWs : Fin l₂ → AccWitness K k ν) (μs : Fin Z.fresh.width → K)
    (M : StepMessages K Z.step.roundDegree lam ν) (shift : Fin t → Fin ν → Bool) : Z.Proof where
  μs := μs
  first := M.first
  ν₀ := M.ν₀
  second := M.second
  freshOpen j := (C₀.encodeRows ws (binEquiv ν (shift j)),
    Z.fresh.openAt O Z.freshHeight (C₀.encodeRows ws) (binEquiv ν (shift j)))
  oldOpen j i := (Z.coords ((cubeWord ν).symm (oldWs i).word (binEquiv ν (shift j))),
    Z.acc.openAt O Z.accHeight (fun q => Z.coords ((cubeWord ν).symm (oldWs i).word q))
      (binEquiv ν (shift j)))

/-- The symbols the honest proof opens are the symbols of the step's words at the shift
queries. -/
theorem opened_honestProof (C₀ : Code.LinearCode F k (2 ^ ν))
    (xs : Fin Z.fresh.width → Fin κ → F) (ws : Fin Z.fresh.width → Fin k → F)
    (olds : Fin l₂ → Claim K m κ ν) (oldWs : Fin l₂ → AccWitness K k ν)
    (μs : Fin Z.fresh.width → K) (M : StepMessages K Z.step.roundDegree lam ν)
    (shift : Fin t → Fin ν → Bool) (j : Fin t) (i : Fin lam → Bool) :
    (⟨xs, fun a => cubeWord ν (C₀.enc (ws a)), olds, fun b => (oldWs b).word⟩ :
        StepInput F K m κ ν Z.fresh.width l₂).words i (shift j) =
      Z.opened (Z.honestProof O C₀ ws oldWs μs M shift) j i := by
  unfold StepInput.words opened padCube
  split_ifs with hlt
  · generalize (⟨(binEquiv lam i).val, hlt⟩ : Fin (Z.fresh.width + l₂)) = q
    refine Fin.addCases (fun a => ?_) (fun b => ?_) q
    · rw [Fin.append_left, Fin.append_left]
      rfl
    · rw [Fin.append_right, Fin.append_right]
      simp [honestProof, cubeWord]
  · rfl

/-- **The honest proof's paths have the trees' heights**, when both trees have at least `2^ν`
leaves. -/
theorem shaped_honestProof (hnF : 2 ^ ν ≤ Z.fresh.arity ^ Z.freshHeight)
    (hnA : 2 ^ ν ≤ Z.acc.arity ^ Z.accHeight) (C₀ : Code.LinearCode F k (2 ^ ν))
    (ws : Fin Z.fresh.width → Fin k → F) (oldWs : Fin l₂ → AccWitness K k ν)
    (μs : Fin Z.fresh.width → K) (M : StepMessages K Z.step.roundDegree lam ν)
    (shift : Fin t → Fin ν → Bool) :
    Proof.Shaped Z (Z.honestProof O C₀ ws oldWs μs M shift) := by
  refine ⟨fun j => ?_, fun j i => ?_⟩
  · have h := congrArg List.length
      (Z.fresh.map_fst_openAt O hnF (C₀.encodeRows ws) (binEquiv ν (shift j)))
    rw [List.length_map,
      length_digits _ _ (lt_of_lt_of_le (binEquiv ν (shift j)).isLt hnF)] at h
    exact h
  · have h := congrArg List.length (Z.acc.map_fst_openAt O hnA
      (fun q => Z.coords ((cubeWord ν).symm (oldWs i).word q)) (binEquiv ν (shift j)))
    rw [List.length_map,
      length_digits _ _ (lt_of_lt_of_le (binEquiv ν (shift j)).isLt hnA)] at h
    exact h

variable [Fintype K] [DecidableEq K]

/-- **Completeness of the compiled step.** Let the step's code be the extension to `K` of a code
`C₀` over `F`, read on the cube, and let both trees have at least `2^ν` leaves. For fresh pairs
`(xs, ws)` that satisfy the system, with the fresh root the commitment to the base codewords of
`ws`, and old accumulators in the accumulation relation of the accumulators' tree on `O`, there
are a new accumulator, a proof and a witness such that the compiled verifier accepts on `O` and
the new accumulator is in the same accumulation relation with the witness. `O` is any function
on the sponge's states. -/
theorem compiled_complete (C₀ : Code.LinearCode F k (2 ^ ν))
    (hcode : Z.step.code = (C₀.extend K).onCube)
    (hdeg : Z.step.system.degree ≤ Z.step.degree)
    (hnF : 2 ^ ν ≤ Z.fresh.arity ^ Z.freshHeight) (hnA : 2 ^ ν ≤ Z.acc.arity ^ Z.accHeight)
    (xs : Fin Z.fresh.width → Fin κ → F) (ws : Fin Z.fresh.width → Fin k → F)
    (hsat : Z.step.system.FamilySat xs ws) (olds : Fin l₂ → AccInstance Z.acc.Digest K m κ ν)
    (oldWs : Fin l₂ → AccWitness K k ν)
    (hold : ∀ j, treeAccRelation Z.acc O Z.accHeight Z.coords (C₀.extend K) Z.step.system
      (olds j) (oldWs j)) :
    ∃ (new : AccInstance Z.acc.Digest K m κ ν) (π : Z.Proof) (W : AccWitness K k ν),
      Z.AcceptsOn O ⟨xs, freshCommit Z.fresh O Z.freshHeight C₀ ws, olds⟩ new π ∧
        treeAccRelation Z.acc O Z.accHeight Z.coords (C₀.extend K) Z.step.system new W := by
  have hold' : ∀ j, AccRelation (treeCommit Z.acc O Z.accHeight Z.coords) Z.step.code
      Z.step.system (olds j) (oldWs j) := fun j => by
    rw [hcode]
    exact hold j
  have hfs : ∀ j, liftWord K (cubeWord ν (C₀.enc (ws j))) = freshWord Z.step.code (ws j) :=
    fun j => by rw [hcode, freshWord_extend]
  have hcan := stepGame_complete Z.step hdeg (treeCommit Z.acc O Z.accHeight Z.coords) xs ws
    (fun a => cubeWord ν (C₀.enc (ws a))) hfs olds oldWs hsat hold'
  obtain ⟨I, μs, M, hstep, o, ho, hinput, hclaim, hword, hrel⟩ :=
    stepGame_play Z.step (fun ⟨o, h, _⟩ => by cases h)
      (Z.spongeCoins O ⟨xs, freshCommit Z.fresh O Z.freshHeight C₀ ws, olds⟩) hcan
  obtain rfl := Option.some.inj ho
  obtain rfl : I = _ := hinput
  generalize hch : (Z.spongeCoins O ⟨xs, freshCommit Z.fresh O Z.freshHeight C₀ ws, olds⟩).challenges
    ⟨xs, fun a => cubeWord ν (C₀.enc (ws a)), fun j => (olds j).claim, fun j => (oldWs j).word⟩
    μs M = ch at hstep hclaim hword hrel
  have hnew : (⟨treeCommit Z.acc O Z.accHeight Z.coords M.newWord,
      outClaim (Z.claims ⟨xs, freshCommit Z.fresh O Z.freshHeight C₀ ws, olds⟩ μs ch.1) ch.2.γ
        ch.2.α M.μ M.η⟩ : AccInstance Z.acc.Digest K m κ ν) =
      (accumulate (treeCommit Z.acc O Z.accHeight Z.coords) Z.step.code Z.step.system lam ch.1
        ch.2.γ ch.2.α xs ws olds oldWs).1 :=
    congrArg₂ AccInstance.mk (congrArg (treeCommit Z.acc O Z.accHeight Z.coords) hword) hclaim
  refine ⟨⟨treeCommit Z.acc O Z.accHeight Z.coords M.newWord,
      outClaim (Z.claims ⟨xs, freshCommit Z.fresh O Z.freshHeight C₀ ws, olds⟩ μs ch.1) ch.2.γ
        ch.2.α M.μ M.η⟩,
    Z.honestProof O C₀ ws oldWs μs M ch.2.shift,
    (accumulate (treeCommit Z.acc O Z.accHeight Z.coords) Z.step.code Z.step.system lam ch.1
      ch.2.γ ch.2.α xs ws olds oldWs).2, ?_, ?_⟩
  · have hopened : (fun j i => (⟨xs, fun a => cubeWord ν (C₀.enc (ws a)),
        fun j => (olds j).claim, fun j => (oldWs j).word⟩ :
          StepInput F K m κ ν Z.fresh.width l₂).words i (ch.2.shift j)) =
        Z.opened (Z.honestProof O C₀ ws oldWs μs M ch.2.shift) :=
      funext fun j => funext fun i => Z.opened_honestProof O C₀ xs ws
        (fun j => (olds j).claim) oldWs μs M ch.2.shift j i
    rw [hopened] at hstep
    subst hch
    refine ⟨Z.shaped_honestProof O hnF hnA C₀ ws oldWs μs M _, fun j => ?_, fun j i => ?_,
      fun j => ?_, fun j i => ?_, rfl, hstep⟩
    · exact Z.fresh.verifiesOn_openAt O hnF _ _
    · exact verifiesOn_openAt_of_treeAccRelation Z.acc O Z.accHeight Z.coords Z.step.system
        (olds i) (oldWs i) (hold i) hnA _
    · exact Z.fresh.map_fst_openAt O hnF _ _
    · exact Z.acc.map_fst_openAt O hnA _ _
  · unfold treeAccRelation
    rw [hnew, ← hcode]
    exact hrel

/-- **The compiled verifier accepts the honest prover**, on every oracle `O`: `compiled_complete`
with the verifier's run. -/
theorem verify_complete [DecidableEq F] (C₀ : Code.LinearCode F k (2 ^ ν))
    (hcode : Z.step.code = (C₀.extend K).onCube)
    (hdeg : Z.step.system.degree ≤ Z.step.degree)
    (hnF : 2 ^ ν ≤ Z.fresh.arity ^ Z.freshHeight) (hnA : 2 ^ ν ≤ Z.acc.arity ^ Z.accHeight)
    (xs : Fin Z.fresh.width → Fin κ → F) (ws : Fin Z.fresh.width → Fin k → F)
    (hsat : Z.step.system.FamilySat xs ws) (olds : Fin l₂ → AccInstance Z.acc.Digest K m κ ν)
    (oldWs : Fin l₂ → AccWitness K k ν)
    (hold : ∀ j, treeAccRelation Z.acc O Z.accHeight Z.coords (C₀.extend K) Z.step.system
      (olds j) (oldWs j)) :
    ∃ (new : AccInstance Z.acc.Digest K m κ ν) (π : Z.Proof) (W : AccWitness K k ν),
      (Z.verify ⟨xs, freshCommit Z.fresh O Z.freshHeight C₀ ws, olds⟩ new π).run O = true ∧
        treeAccRelation Z.acc O Z.accHeight Z.coords (C₀.extend K) Z.step.system new W := by
  obtain ⟨new, π, W, hacc, hrel⟩ :=
    Z.compiled_complete O C₀ hcode hdeg hnF hnA xs ws hsat olds oldWs hold
  exact ⟨new, π, W, (Z.verify_run O _ new π).mpr hacc, hrel⟩

end ProtogaLattice.Protocols.HashAccumulation.CompiledStep
