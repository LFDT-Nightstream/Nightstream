import ProtogaLattice.Proofs.Compression.Batch.Protocol

/-! # Honest masked prover for an existing assignment -/

namespace ProtogaLattice.RoK.Batch

open Math Protocols Gates Matrix
set_option maxRecDepth 4096

noncomputable section

variable {X I J : Type}

structure Assignment (allowed : X → Prop) (P : X → (J → Column) → I → Base) where
  x : X
  W : J → Column
  valid : allowed x
  constraints : ∀ i, P x W i = 0
  short : ∀ j, norm64.vecNorm (W j) ≤ 1

structure Blinders (J : Type) where
  mask : Responses J
  small : ∀ i j, norm64.vecNorm (mask i j) ≤ 2^14 - 128

namespace Assignment

variable {allowed : X → Prop} {P : X → (J → Column) → I → Base}
  (a : Assignment allowed P) (b : Blinders J) (deg : ∀ x, Along (P x))

include deg in
theorem has_checks (i : Fin 9) (j : I) :
    ∃ c : Code Base, ∀ z : Base, c.poly.eval z = P a.x (a.W + z • b.mask i) j := by
  obtain ⟨p,le,e⟩ := deg a.x a.W (b.mask i) j
  exact ⟨⟨p,le,by simp only [e,zero_smul,add_zero,a.constraints]⟩,e⟩

def message (M : Key) : Address X I J :=
  ⟨a.x,fun i j => Classical.choose (a.has_checks b deg i j),
    fun j => ⟨fun i => M *ᵥ b.mask i j, M *ᵥ a.W j⟩⟩

def answer (draw : Coins) : Responses J :=
  fun i => b.mask i + point Base (draw i) • a.W

variable (enc : Encoding X I)

def prove : Producer J :=
  fun ω => (serialize enc (a.message b deg ω.1),
    writeResponses (a.answer b (ω.2 (serialize enc (a.message b deg ω.1)))))

theorem bounded (v : Column) (h : norm64.vecNorm v ≤ 1) (x : Fin 128) :
    norm64.vecNorm (point Base x • v) ≤ 128 := by
  rw [← algebraMap_smul Ring64,point,map_natCast]
  exact (vecNorm_natCast_smul_le _ _).trans
    ((Nat.mul_le_mul x.isLt h).trans (by decide : 128*1 ≤ 128))

theorem honest (M : Key) (x : Coins) :
    Check norm64 M allowed P (2^14) (a.message b deg M) x (a.answer b x) := by
  refine ⟨a.valid,fun i => ⟨fun j => ?_,fun j => ?_⟩⟩
  · constructor
    · change norm64.vecNorm (b.mask i j + point Base (x i) • a.W j) ≤ _
      exact (vecNorm_add_le _ _).trans ((Nat.add_le_add (b.small i j)
        (bounded _ (a.short j) (x i))).trans (by decide))
    · simp only [message,answer,Pi.add_apply,Pi.smul_apply,mulVec_add,mulVec_smul]
  · have eval := Classical.choose_spec (a.has_checks b deg i j) (point Base (x i))⁻¹
    refine Eq.trans ?_ eval.symm
    have eq : (point Base (x i))⁻¹ • a.answer b x i =
        a.W + (point Base (x i))⁻¹ • b.mask i := by
      unfold answer
      rw [smul_add,inv_smul_smul₀ (point_ne_zero (by decide) (x i))]
      exact add_comm _ _
    rw [eq]
    rfl

theorem verified (M : Key) (x : Coins) :
    verify enc allowed P M (serialize enc (a.message b deg M)) x (writeResponses (a.answer b x)) := by
  refine ⟨⟨(canonical_iff enc _).mpr ⟨_,rfl⟩,congrArg writeResponses (read_write_responses _)⟩,?_⟩
  rw [decode_serialize,read_write_responses]
  exact a.honest b deg M x

theorem accepts (ω : SampleSpace J) : accepted enc allowed P (a.prove b deg enc) ω :=
  a.verified b deg enc ω.1 (ω.2 (serialize enc (a.message b deg ω.1)))

theorem always_returns (ω : SampleSpace J) (x : Coins) :
    kept enc allowed P (a.prove b deg enc) ω x := by
  refine ⟨rfl,?_⟩
  have e : (rerun (a.prove b deg enc) ω x).2 = writeResponses (a.answer b x) := by
    simp only [rerun,patch,prove,Function.update_self]
  rw [e]
  exact a.verified b deg enc ω.1 x

end Assignment

end

end ProtogaLattice.RoK.Batch
