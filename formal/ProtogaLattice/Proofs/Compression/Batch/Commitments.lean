import ProtogaLattice.Proofs.Compression.Batch.Profile
import ProtogaLattice.Proofs.Compression.Batch.Honest

/-! # Exact openings for the original witness and mask commitments -/

namespace ProtogaLattice.RoK.Batch

open Math Exec Exec.Circuit Exec.IVC Exec.IVC.Lane Matrix
attribute [local instance] fact_nonSquare_v1
attribute [local instance high] neZero_64
set_option maxRecDepth 4096

noncomputable section

variable {J : Type}

def unmask (out : Attempt J) (x : Coins) (W : J → Column) (i : Fin 9) (j : J) :=
  readResponses out.2 i j - point Base (x i) • W j

def TagsOpen (M : Key) (out : Attempt J) (x : Coins) (W : J → Column) : Prop :=
  ∀ j, norm64.vecNorm (W j) ≤ 1 ∧ M *ᵥ W j = witnessTag out.1 j ∧
    ∀ i, let v := unmask out x W i j
         norm64.vecNorm v ≤ 2^14+128 ∧ M *ᵥ v = maskTag out.1 i j

namespace Profile

variable {e k : ℕ} (P : Profile e k) (H : P.Paths) (W : Tables k)

def Padded : Prop := ∀ c i, ¬i ≤ (H c).last → W (c,i) = 0

theorem padded (zero : ∀ i, P.equations H W i = 0) : P.Padded H W :=
  fun c => inactive (P.base c) P.h8 (H c) (fun j => W (c,j)) (fun i => zero ⟨c,i⟩)

theorem short (zero : ∀ i, P.equations H W i = 0) (j : Row k) : norm64.vecNorm (W j) ≤ 1 := by
  obtain ⟨c,i⟩ := j
  by_cases hi : i ≤ (H c).last
  · have h := fresh_of_lane (P.base c) P.h8 (H c) (fun a => W (c,a))
      rfl (fun a => zero ⟨c,a⟩) i hi
    have norm := (freshOK_spec (ℓ₀ := 6) (ℓ₁ := 19) h).2.1
    simp only [packed,RqC.toRq_ofRq] at norm
    exact norm
  · rw [P.padded H W zero c i hi]
    exact norm64.vecNorm_le_iff.mpr fun i => by simp [Math.NormModel.norm_zero]

variable (enc : Encoding P.Paths P.Index)

def Readback (M : Key) (O : Serialized (Row k) → Coins) (out : Attempt (Row k))
    (V : Tables k) : Prop :=
  let path := (decode enc out.1).statement
  P.Opened path V ∧ P.Padded path V ∧ TagsOpen M out (O out.1) V

theorem readback (M : Key) (O : Serialized (Row k) → Coins) (out : Attempt (Row k))
    (ok : verify enc P.pre P.equations M out.1 (O out.1) out.2)
    (zero : ∀ i, P.equations (decode enc out.1).statement W i = 0)
    (tag : ∀ j, M *ᵥ W j = witnessTag out.1 j) : P.Readback enc M O out W := by
  have small := P.short _ W zero
  refine ⟨P.opens _ W ok.2.1 zero,P.padded _ W zero,fun j => ⟨small j,tag j,?_⟩⟩
  intro i
  have h := (ok.2.2 i).1 j
  refine ⟨(norm64.vecNorm_sub_le _ _).trans
    (Nat.add_le_add h.1 (Assignment.bounded _ (small j) _)),?_⟩
  have eq : M *ᵥ readResponses out.2 i j = maskTag out.1 i j + point Base (O out.1 i) • witnessTag out.1 j := h.2
  dsimp only [unmask]
  rw [mulVec_sub,eq,mulVec_smul,tag,add_sub_cancel_right]

end Profile
end
end ProtogaLattice.RoK.Batch
