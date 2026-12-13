import ProtogaLattice.Proofs.Compression.Batch.Degree
import ProtogaLattice.Implementation.IVC.Verifier.Final

/-! # Degree of the CCS, ternary and Ajtai equations on a line -/

namespace ProtogaLattice.RoK.Batch

open Math Protocols Relations Exec Exec.Compress.Lane Matrix

section CCS

variable {F : Type} [Field F] {n e s : ℕ}
  (C : FieldCCS F n e s) (z : F → (Fin e → Bool) → F) (x : Fin n → Bool)

theorem forms_degree (hz : ∀ j, HasDegree 1 fun t => z t j) (l : Fin s) :
    HasDegree 1 fun t => C.mulVec l (z t) x :=
  HasDegree.sum Finset.univ _ (fun b => (hz b).scale (C.M l x b))

theorem factors_degree (hz : ∀ j, HasDegree 1 fun t => z t j) (ls : List (Fin s)) :
    HasDegree ls.length fun t => (ls.map fun l => C.mulVec l (z t) x).prod := by
  induction ls with
  | nil => simpa using (HasDegree.const (a := 0) (1 : F))
  | cons l ls ih =>
    rw [List.length_cons,Nat.add_comm]
    exact (forms_degree C z x hz l).mul ih

theorem row_degree (hz : ∀ j, HasDegree 1 fun t => z t j) :
    HasDegree C.degree fun t => C.rowVal (z t) x := by
  unfold FieldCCS.rowVal FieldCCS.degree
  generalize C.terms = terms
  induction terms with
  | nil => simpa using (HasDegree.const (a := 0) (0 : F))
  | cons v terms ih =>
    simp only [List.map_cons,List.sum_cons,List.foldr_cons]
    exact (((factors_degree C z x hz v.2).scale v.1).mono (le_max_left _ _)).add
      (ih.mono (le_max_right _ _))

end CCS

noncomputable section

variable {q N w κ n l e : ℕ} [Fact q.Prime] [NeZero N]

def ternary (x : ZMod q) := x * (x - 1) * (x + 1)

theorem ternary_iff (x : ZMod q) : ternary x = 0 ↔ cabs x ≤ 1 := by
  simp only [ternary,mul_eq_zero,sub_eq_zero,add_eq_zero_iff_eq_neg]
  constructor
  · rintro ((rfl|rfl)|rfl)
    · simp [cabs]
    · exact cabs_one_le
    · rw [cabs_neg]
      exact cabs_one_le
  · intro small
    have h := ZMod.coe_valMinAbs x
    unfold cabs at small
    have cases : x.valMinAbs = 0 ∨ x.valMinAbs = 1 ∨ x.valMinAbs = -1 := by omega
    rcases cases with a|a|a
    · left; left; simpa [a] using h.symm
    · left; right; simpa [a] using h.symm
    · right; simpa [a] using h.symm

theorem ternary_degree {f : ZMod q → ZMod q} (h : HasDegree 1 f) :
    HasDegree 3 fun t => ternary (f t) :=
  (h.mul (h.sub (.const 1))).mul (h.add (.const 1))

theorem coefficient_degree (u v : NegaQ q N) (j : Fin N) :
    HasDegree 1 fun t : ZMod q => Nega.cf (ZMod q) N (u + t • v) j := by
  apply (HasDegree.affine _ _).congr
  intro t
  rw [map_add,map_smul,Pi.add_apply,Pi.smul_apply,smul_eq_mul]

theorem commitment_degree (A : Matrix (Fin κ) (Fin w) (NegaQ q N))
    (u v : Fin w → NegaQ q N) (i : Fin κ) (j : Fin N) :
    HasDegree 1 fun t : ZMod q => Nega.cf (ZMod q) N ((A *ᵥ (u + t • v)) i) j := by
  simp only [mulVec_add,mulVec_smul,Pi.add_apply,Pi.smul_apply]
  exact coefficient_degree _ _ _

theorem decoding_degree (L : SpanLayout e (2 ^ l) (2 ^ n))
    (u v : Fin (2 ^ l) → NegaQ q (2 ^ n)) (i : Fin e → Bool) :
    HasDegree 1 fun t : ZMod q => freshZ L (u + t • v) i := by
  by_cases h : i = fun _ => false
  · simp only [freshZ,decodeLane,h,↓reduceIte]
    exact .const _
  · simp only [freshZ,decodeLane,h,↓reduceIte,negaCoeffRep_coeff,Pi.add_apply,Pi.smul_apply]
    refine HasDegree.sum Finset.univ _ fun a => HasDegree.sum Finset.univ _ fun j => ?_
    exact (coefficient_degree _ _ j).scale _

end

end ProtogaLattice.RoK.Batch
