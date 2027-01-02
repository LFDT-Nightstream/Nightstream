import ProtogaLattice.Proofs.Accumulation.Hash.Agreement
import ProtogaLattice.Proofs.Accumulation.Hash.Code
import ProtogaLattice.Proofs.Transcript.Code.AgreementInstance

/-!
# The v1 agreement hypothesis for the accumulation relation's code

The accumulation relation reads a word on the cube (`cubeWord`, `LinearCode.onCube`), and the
step folds `2^λ` words by `foldGen`. `Params.V1ReedSolomonAgreement`
(`Spec.Transcript.Code.AgreementInstance`) is stated for the code on the positions and the pair
generator. This file carries it over.

* `AgreementFails.comp_equiv`, `agreementFails_cubeWord`, `MutualCorrelatedAgreement.cubeWord`:
  the event of Definition 3.15 and the property do not depend on how the positions are named.
* `V1ReedSolomonAgreement.onCube`: the hypothesis gives mutual correlated agreement, for the pair
  generator, of the code of the two-field accumulation relation at v1's Reed-Solomon code.
* `V1ReedSolomonAgreement.onCube_foldGen`: and for the step's fold of `2^λ` words, at error
  `(2^λ − 1) · 2^ν / |K|`.
-/

namespace ProtogaLattice.RoK.Code

open Finset

variable {ι ι' F : Type*} [Fintype ι] [DecidableEq ι] [Fintype ι'] [DecidableEq ι'] [Field F]
  {ℓ : ℕ} {e : ℕ}

theorem AgreementFails.comp_equiv (σ : ι' ≃ ι) {C : Set (ι → F)} {f : Fin ℓ → ι → F}
    {γ : Fin ℓ → F} (h : AgreementFails C f e γ) :
    AgreementFails ((fun u : ι → F => u ∘ σ) '' C) (fun i => f i ∘ σ) e γ := by
  obtain ⟨S, hS, ⟨u, hu, hon⟩, i, hi⟩ := h
  refine ⟨S.map σ.symm.toEmbedding, ?_, ⟨u ∘ σ, ⟨u, hu, rfl⟩, fun b hb => ?_⟩, i, ?_⟩
  · rw [card_compl, card_map, Fintype.card_congr σ, ← card_compl]
    exact hS
  · exact hon (σ b) (by simpa [mem_map_equiv] using hb)
  · rintro _ ⟨v, hv, rfl⟩
    obtain ⟨j, hj, hne⟩ := hi v hv
    exact ⟨σ.symm j, by simpa [mem_map_equiv] using hj, by simpa using hne⟩

/-- The event of Definition 3.15 for words read on the cube is the event for the words on the
positions. -/
theorem agreementFails_cubeWord {ν : ℕ} (C : Set (Fin (2 ^ ν) → F))
    (f : Fin ℓ → Fin (2 ^ ν) → F) (e : ℕ) (γ : Fin ℓ → F) :
    AgreementFails (cubeWord ν '' C) (fun i => cubeWord ν (f i)) e γ ↔ AgreementFails C f e γ := by
  constructor
  · intro h
    have h' := h.comp_equiv (Exec.binEquiv ν).symm
    have hC : (fun u : (Fin ν → Bool) → F => u ∘ (Exec.binEquiv ν).symm) '' (cubeWord ν '' C) =
        C := by
      have hid : ∀ u : Fin (2 ^ ν) → F, cubeWord ν u ∘ (Exec.binEquiv ν).symm = u := fun u =>
        funext fun j => by simp [cubeWord_apply]
      rw [Set.image_image]
      simp [hid]
    have hf : (fun i => cubeWord ν (f i) ∘ (Exec.binEquiv ν).symm) = f := by
      funext i j
      simp [cubeWord_apply]
    rwa [hC, hf] at h'
  · exact fun h => h.comp_equiv (Exec.binEquiv ν)

/-- Mutual correlated agreement of a code on `2^ν` positions is mutual correlated agreement of
its words read on the cube. -/
theorem MutualCorrelatedAgreement.cubeWord {ν : ℕ} {C : Set (Fin (2 ^ ν) → F)} {Ω : Type*}
    [Fintype Ω] {gen : Ω → Fin ℓ → F} {err : ℚ} (h : MutualCorrelatedAgreement C gen e err) :
    MutualCorrelatedAgreement (Code.cubeWord ν '' C) gen e err := by
  classical
  intro f
  have hf := h fun i => (Code.cubeWord ν).symm (f i)
  have hcard : #{α : Ω | AgreementFails (Code.cubeWord ν '' C) f e (gen α)} =
      #{α : Ω | AgreementFails C (fun i => (Code.cubeWord ν).symm (f i)) e (gen α)} :=
    congrArg card (filter_congr fun α _ => by
      rw [← agreementFails_cubeWord]
      simp)
  rwa [← hcard] at hf

end ProtogaLattice.RoK.Code

namespace ProtogaLattice.Params

open ProtogaLattice.RoK.Code

variable {K : Type*} [Field K] [Fintype K] [Algebra (ZMod v1Modulus) K] {ν k e : ℕ}

/-- The v1 hypothesis gives mutual correlated agreement, for the pair generator, of the code of
the two-field accumulation relation at v1's Reed-Solomon code: the extension code's words on the
cube. -/
theorem V1ReedSolomonAgreement.onCube (h : V1ReedSolomonAgreement K ν k) (hν : ν ≤ 25)
    (hk0 : 0 < k) (hk : k ≤ 2 ^ ν) (he : 2 * e < 2 ^ ν - k + 1) :
    MutualCorrelatedAgreement
      (Set.range ((ReedSolomon.code (ReedSolomon.geomPoints (2 : ZMod v1Modulus) (2 ^ ν))
        (v1_geomPoints_injective_of_le (Nat.pow_le_pow_right (by norm_num) hν)) hk).extend
          K).onCube.encode)
      (pairGen (F := K)) e ((2 : ℚ) ^ ν / Fintype.card K) := by
  rw [LinearCode.range_onCube_encode]
  exact (h.extend hν hk0 hk he).cubeWord

/-- The v1 hypothesis gives mutual correlated agreement of the same code for the accumulation
step's fold of `2^λ` words, at error `(2^λ − 1) · 2^ν / |K|`. -/
theorem V1ReedSolomonAgreement.onCube_foldGen (h : V1ReedSolomonAgreement K ν k) (hν : ν ≤ 25)
    (hk0 : 0 < k) (hk : k ≤ 2 ^ ν) (he : 2 * e < 2 ^ ν - k + 1) (lam : ℕ) :
    MutualCorrelatedAgreement
      (Set.range ((ReedSolomon.code (ReedSolomon.geomPoints (2 : ZMod v1Modulus) (2 ^ ν))
        (v1_geomPoints_injective_of_le (Nat.pow_le_pow_right (by norm_num) hν)) hk).extend
          K).onCube.encode)
      (foldGen (K := K) (lam := lam)) e ((2 ^ lam - 1) * ((2 : ℚ) ^ ν / Fintype.card K)) :=
  mutualCorrelatedAgreement_foldGen (h.onCube hν hk0 hk he) lam

end ProtogaLattice.Params
