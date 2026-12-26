import ProtogaLattice.Proofs.FPrime.TwoSlot.AccVerifierComplete

/-!
# The compiled verifier's circuit with its capacity on forms

Decision record: `paper/decisions/DR-041-refresh-certificate.md`, section 7 (variant R).
`accVerifierFC` takes the transcript's capacity on forms and reads the compiled step `Z` through
its trees, sizes and system alone. So one circuit is the verifier of `Z.withTag τ` for the tag
`τ` that the capacity's forms hold, and its soundness and completeness are those of
`Proofs.FPrime.TwoSlot.AccVerifierSound` and `AccVerifierComplete` at that step.

* `AccArities.onTag`, `AccFits.onTag`, `AccVerifierIn.DependsBelow.onTag`: the circuit's
  hypotheses do not read the tag.
* `accCtxK_onTag`, `accCtxF_onTag`, `accVerifierFC_onTag`: **the circuit of `Z.withTag τ` on
  the same forms is the circuit of `Z`**.
* `accVerifierFC_sound_onTag`: **soundness at the tag on the capacity's forms**.
* `accVerifierFC_pre_onTag`: the circuit's precondition from acceptance at that tag.
-/

namespace ProtogaLattice.Exec.Circuit

open ProtogaLattice.Math ProtogaLattice.Relations ProtogaLattice.Protocols.HashAccumulation
  ProtogaLattice.RoK

local notation "Q" => Params.v1Modulus

attribute [local instance] fact_five_lt_v1

variable {r m κ k ν lam l₂ s t ρ : ℕ} [Fact (NonSquare Q r)] [Fact (TowerNonSquare Q r)]
  {Z : CompiledStep (ZMod Q) (Fq4 Q r) 4 m κ k ν lam l₂ s t ρ}

theorem AccArities.onTag (A : AccArities Z) (τ : Fin 4 → ZMod Q) : AccArities (Z.withTag τ) :=
  ⟨A.fresh_pos, A.fresh_two, A.acc_pos, A.acc_two⟩

theorem AccFits.onTag {η₀ : Fq4 Q r} (H : AccFits Z η₀) (τ : Fin 4 → ZMod Q) :
    AccFits (Z.withTag τ) η₀ :=
  ⟨H.coords, H.val, H.eta, H.bits, H.fresh_lt, H.acc_lt, H.fresh_leaves, H.acc_leaves⟩

theorem AccVerifierIn.DependsBelow.onTag {I : AccVerifierIn Z} {n : ℕ} (hI : I.DependsBelow n)
    (τ : Fin 4 → ZMod Q) : (I.onTag τ).DependsBelow n :=
  ⟨hI.xs, hI.freshRoot, hI.olds, hI.new, hI.μs, hI.first, hI.ν₀, hI.second, hI.freshLeaf,
    hI.freshKids, hI.oldLeaf, hI.oldKids⟩

theorem accCtxK_onTag (I : AccVerifierIn Z) (τ : Fin 4 → ZMod Q) (η₀ : Fq4 Q r)
    (outs : List (List (Lin Q))) (tg tt tx : List (KLin Q)) :
    accCtxK (I.onTag τ) η₀ ⟨outs⟩ tg tt tx = accCtxK I η₀ ⟨outs⟩ tg tt tx :=
  funext fun x => by cases x <;> rfl

theorem accCtxF_onTag (I : AccVerifierIn Z) (τ : Fin 4 → ZMod Q) (bits : Fin t → ℕ) :
    accCtxF (I.onTag τ) bits = accCtxF I bits :=
  funext fun x => by cases x <;> rfl

/-- **The circuit of the step with the tag `τ` on the same forms is the circuit of the step.** -/
theorem accVerifierFC_onTag (cap : Fin 4 → Lin Q) (A : AccArities Z) (η₀ : Fq4 Q r)
    (I : AccVerifierIn Z) (τ : Fin 4 → ZMod Q) :
    accVerifierFC cap (A.onTag τ) η₀ (I.onTag τ) = accVerifierFC cap A η₀ I := by
  have h : accPreFC cap (A.onTag τ) η₀ (I.onTag τ) = accPreFC cap A η₀ I := by
    show (transcriptFC cap I.ops).andThen (fun outs =>
      (forFC 0 fun j => accQueryFC A I (AccSqueezes.shift (Z := Z) ⟨outs⟩ j) j).andThen fun bits =>
        (eqTabFC r lam (AccSqueezes.γ (Z := Z) ⟨outs⟩)).andThen fun tg =>
          (eqTabFC r lam (AccSqueezes.τ (Z := Z) ⟨outs⟩)).andThen fun tt =>
            (eqTabFC r ρ (AccSqueezes.ξ (Z := Z) ⟨outs⟩)).andThen fun tx =>
              diffsFC r (accCtxK (I.onTag τ) η₀ ⟨outs⟩ tg tt tx) (accCtxF (I.onTag τ) bits)
                (accChecks Z.fresh.width m κ ν lam l₂ s t ρ Z.step.roundDegree)) = _
    simp only [accCtxK_onTag, accCtxF_onTag]
    rfl
  show (accPreFC cap (A.onTag τ) η₀ (I.onTag τ)).andThen zerosFC = _
  rw [h]
  rfl

/-- **Soundness at the tag on the capacity's forms.** Where the circuit's meaning holds and the
capacity's forms hold `τ`, the compiled verifier of the step with the tag `τ` accepts on
Poseidon2 what the input names. -/
theorem accVerifierFC_sound_onTag (A : AccArities Z) {η₀ : Fq4 Q r} (H : AccFits Z η₀)
    (I : AccVerifierIn Z) {cap : Fin 4 → Lin Q} {n : ℕ} {env : Env Q} (τ : Fin 4 → ZMod Q)
    (hcap : (fun j => (cap j).zval env) = τ) (hs : (accVerifierFC cap A η₀ I).Spec n env) :
    (Z.withTag τ).AcceptsOn (Duplex.poseidonZ Q) ((I.onTag τ).statement env)
      ((I.onTag τ).newInst env) ((I.onTag τ).proof env) :=
  accVerifierFC_sound (A.onTag τ) (H.onTag τ) (I.onTag τ) hcap
    ((accVerifierFC_onTag cap A η₀ I τ).symm ▸ hs)

/-- **The circuit's precondition from acceptance at the tag on the capacity's forms.** -/
theorem accVerifierFC_pre_onTag (A : AccArities Z) {η₀ : Fq4 Q r} (H : AccFits Z η₀)
    {I : AccVerifierIn Z} {cap : Fin 4 → Lin Q} {n : ℕ} {env : Env Q} (hI : I.DependsBelow n)
    (hcapD : ∀ j, (cap j).DependsBelow n) (τ : Fin 4 → ZMod Q)
    (hcap : (fun j => (cap j).zval env) = τ)
    (hacc : (Z.withTag τ).AcceptsOn (Duplex.poseidonZ Q) ((I.onTag τ).statement env)
      ((I.onTag τ).newInst env) ((I.onTag τ).proof env)) :
    (accVerifierFC cap A η₀ I).Pre n env :=
  accVerifierFC_onTag cap A η₀ I τ ▸
    accVerifierFC_pre (A.onTag τ) (H.onTag τ) (hI.onTag τ) hcapD hcap hacc

end ProtogaLattice.Exec.Circuit
