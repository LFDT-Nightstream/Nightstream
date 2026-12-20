import K30FreshProtocol
import K30FreshSearch

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 1000000
set_option synthInstance.maxSize 512

namespace ProtogaLattice.Akita.K30.Fresh

open Exec Exec.IVC Exec.IVC.AdaptiveFoldGame Math Relations Protocols Protocols.IVC
open scoped Matrix
attribute [local instance] Circuit.fact_nonSquare_v1

noncomputable section

open Classical
open scoped BigOperators

variable {Root Proof : Type}

@[instance_reducible] def pointSpace (Root Proof : Type) [Finite Root] [Finite Proof] : Fintype (Point Root Proof) := by
  letI : Fintype R := Fintype.ofEquiv (Fin 64 → F) (Nega.cf F 64).toEquiv.symm
  exact Fintype.ofFinite _

attribute [local instance] pointSpace

def location : (Fin 16 × Fin (2 ^ 25)) ↪ F where
  toFun ij := ((finProdFinEquiv ij).val : F)
  inj' := by
    have lt (k : Fin (16 * 2 ^ 25)) : k.val < Params.v1Modulus := k.isLt.trans_le (by decide)
    intro i j eq
    apply finProdFinEquiv.injective
    apply Fin.ext
    simpa only [ZMod.val_natCast_of_lt (lt _)] using congrArg ZMod.val eq

variable (C : Test Root Proof) (A : Key) (v : Unmix.Vector)

def honestReply (x : F) : Reply Proof := (x, sample (encode v) x, C.prove A (encode v) x)

def trial (i : Fin 16) (j : Fin (2 ^ 25)) : Point Root Proof :=
  ((A *ᵥ v, C.commit A (encode v)), honestReply C A v (location (i, j)))

theorem trial_injective (i : Fin 16) : Function.Injective (trial C A v i) := by
  intro j k eq
  have h : location (i, j) = location (i, k) := congrArg point eq
  exact congrArg Prod.snd (location.injective h)

def honest (h : Oracle Root Proof) : Receipt Root Proof :=
  ⟨C.commit A (encode v), fun i => honestReply C A v (location (i, Search.selected (trial C A v) h i))⟩

theorem honest_admissible (short : (negaNorm Params.v1Modulus 64).vecNorm v ≤ 1)
    (h : Oracle Root Proof) : admissible C A (A *ᵥ v) (honest C A v h) := by
  constructor
  · intro i j eq
    exact congrArg Prod.fst (location.injective
      (a₁ := (i, Search.selected (trial C A v) h i))
      (a₂ := (j, Search.selected (trial C A v) h j)) eq)
  · intro i
    let x := location (i, Search.selected (trial C A v) h i)
    refine ⟨?_, range_encode v short x⟩
    have ok := C.complete A (encode v) x
    rw [project_encode] at ok
    simp only [valid, points, point, values, honest, honestReply]
    exact ok

theorem honest_paid (h : Oracle Root Proof) (ok : ¬ Search.Failure (trial C A v) h) :
    paid h (A *ᵥ v) (honest C A v h) :=
  Search.selected_zero (trial C A v) h ok

theorem honest_cost [Finite Root] [Finite Proof] :
    (𝔼 h, (Search.probes (trial C A v) h : ℝ)) ≤ 2 ^ 24 ∧
      (∀ h, Search.probes (trial C A v) h ≤ 2 ^ 29) :=
  ⟨Search.probes_le _ (trial_injective C A v), Search.probes_max _⟩

theorem honest_complete [Finite Root] [Finite Proof]
    (short : (negaNorm Params.v1Modulus 64).vecNorm v ≤ 1) :
    (𝔼 h, if admissible C A (A *ᵥ v) (honest C A v h) ∧ paid h (A *ᵥ v) (honest C A v h)
      then (0 : ℝ) else 1) ≤ 1 / 2 ^ 28 := by
  refine le_trans (Finset.expect_le_expect ?_) (Search.failure_le _ (trial_injective C A v))
  intro h _
  by_cases bad : Search.Failure (trial C A v) h
  · rw [ite_eq_left bad]
    split <;> norm_num
  · rw [ite_eq_right bad, ite_eq_left ⟨honest_admissible C A v short h, honest_paid C A v h bad⟩]

end
end ProtogaLattice.Akita.K30.Fresh

#audit_axioms ProtogaLattice.Akita.K30.Fresh.pointSpace
#audit_axioms ProtogaLattice.Akita.K30.Fresh.location
#audit_axioms ProtogaLattice.Akita.K30.Fresh.honestReply
#audit_axioms ProtogaLattice.Akita.K30.Fresh.trial
#audit_axioms ProtogaLattice.Akita.K30.Fresh.trial_injective
#audit_axioms ProtogaLattice.Akita.K30.Fresh.honest
#audit_axioms ProtogaLattice.Akita.K30.Fresh.honest_admissible
#audit_axioms ProtogaLattice.Akita.K30.Fresh.honest_paid
#audit_axioms ProtogaLattice.Akita.K30.Fresh.honest_cost
#audit_axioms ProtogaLattice.Akita.K30.Fresh.honest_complete
