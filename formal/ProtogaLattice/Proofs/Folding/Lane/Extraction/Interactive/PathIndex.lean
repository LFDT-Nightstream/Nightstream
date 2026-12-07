import ProtogaLattice.Proofs.Folding.Lane.Extraction.Interactive.Cycle

/-!
# Mixed-radix enumeration of the v1 public paths in transcript order
-/

namespace ProtogaLattice.Exec.IVC.InteractiveGame.PathIndex

open Finset Protocols Math

set_option maxRecDepth 3000

local notation "Q" => Params.v1Modulus
local notation "C" => Params.nega64ChallengeSet.C
local notation "E" => Fq2 Q 2

def product {α β : Type*} {s : Finset α} {t : Finset β} {m n : ℕ}
    (a : Fin m ≃ ↥s) (b : Fin n ≃ ↥t) : Fin (m*n) ≃ ↥(s ×ˢ t) :=
  finProdFinEquiv.symm.trans ((a.prodCongr b).trans (Equiv.Finset.prod s t).symm)

def vector {α : Type*} {s : Finset α} {m : ℕ} (n : ℕ) (a : Fin m ≃ ↥s) :
    Fin (m^n) ≃ ↥(Fintype.piFinset fun _ : Fin n => s) :=
  finFunctionFinEquiv.symm.trans {
    toFun := fun x => ⟨fun i => (a (x i)).val,Fintype.mem_piFinset.mpr fun i => (a (x i)).property⟩
    invFun := fun y i => a.symm ⟨y.val i,Fintype.mem_piFinset.mp y.property i⟩
    left_inv := fun _ => funext fun _ => a.symm_apply_apply _
    right_inv := fun _ => Subtype.ext (funext fun _ => congrArg Subtype.val (a.apply_symm_apply _)) }

theorem field_mem (x : Fin Q × Fin Q) : (⟨x.1,x.2⟩ : E) ∈ fieldChallenges := by
  unfold fieldChallenges
  with_reducible exact mem_image_of_mem _ (mem_univ x)

theorem path_set : paths = stepTuples (stackPaths fieldChallenges 6 25 3 ×ˢ C) C := rfl

attribute [local irreducible] fieldChallenges paths Params.nega64ChallengeSet

noncomputable def field : Fin (Q*Q) ≃ ↥fieldChallenges := finProdFinEquiv.symm.trans {
  toFun := fun x => ⟨(⟨x.1,x.2⟩ : E), field_mem x⟩
  invFun := fun y => (y.val.re,y.val.im)
  left_inv := fun _ => rfl
  right_inv := fun _ => rfl }

noncomputable def radix := ((Q*Q)^25*((Q*Q)^6*((Q*Q)*(Q*Q)^25)))*(Q*Q)^3

noncomputable def stack : Fin radix ≃ ↥(stackPaths fieldChallenges 6 25 3) := by
  unfold stackPaths mergedPaths radix
  with_reducible exact product (product (vector 25 field) (product (vector 6 field) (product field (vector 25 field)))) (vector 3 field)

def steps {α β : Type*} {s : Finset α} {t : Finset β} {m n : ℕ}
    (a : Fin m ≃ ↥s) (b : Fin n ≃ ↥t) : Fin ((m*n)*(n*(n*n))) ≃ ↥(stepTuples (s ×ˢ t) t) :=
  product (product a b) (product b (product b b))

def transport {α : Type*} {s t : Finset α} {n : ℕ} (eq : s = t) (e : Fin n ≃ ↥t) : Fin n ≃ ↥s :=
  eq ▸ e

def byCard {α : Type*} {s : Finset α} {n : ℕ} (e : Fin n ≃ ↥s) : Fin s.card ≃ ↥s :=
  (finCongr (by simpa only [Fintype.card_fin,Fintype.card_coe] using (Fintype.card_congr e).symm)).trans e

noncomputable def digits (c : NegaQ Q 64) (i : Fin 64) : Fin 5 :=
  Fin.ofNat 5 (((Nega.cf (ZMod Q) 64 c i).valMinAbs + 2).toNat)

theorem digits_readback (ds : Fin 64 → Fin 5) : digits (challengeOfDigits (q := Q) ds) = ds := by
  funext i
  apply Fin.ext
  have small := (ds i).isLt
  unfold digits challengeOfDigits
  rw [cf_negaOfIntCoeffs, valMinAbs_intCast_of_mem_Icc (a := 2) (by decide) ⟨by omega,by omega⟩]
  change ((((ds i).val : ℤ) - 2 + 2).toNat % 5) = _
  omega

noncomputable def rankRing (c : ↥C) : Fin (Finset.card C) :=
  Fin.cast Cycle.count.symm (finFunctionFinEquiv (digits c.val))

theorem cast_back {m n : ℕ} (h : m=n) (i : Fin m) : Fin.cast h.symm (Fin.cast h i) = i := Fin.ext rfl

theorem read_ring (i : Fin (Finset.card C)) : rankRing (Cycle.challenge i) = i := by
  simp only [rankRing,Cycle.challenge,digits_readback,Equiv.apply_symm_apply]
  with_reducible exact cast_back Cycle.count i

theorem ring_rank (c : ↥C) : Cycle.enumeration.symm c = rankRing c := by
  obtain ⟨i,rfl⟩ := Cycle.enumeration.surjective c
  exact (Cycle.enumeration.symm_apply_apply i).trans (read_ring i).symm

noncomputable def ringIndex : Fin (Finset.card C) ≃ ↥C where
  toFun := Cycle.challenge
  invFun := rankRing
  left_inv := read_ring
  right_inv c := by
    change Cycle.enumeration (rankRing c) = c
    rw [← ring_rank,Equiv.apply_symm_apply]

attribute [local irreducible] radix

noncomputable def unrank : Fin paths.card ≃ ↥paths := by
  with_reducible exact byCard (transport path_set (steps stack ringIndex))

end ProtogaLattice.Exec.IVC.InteractiveGame.PathIndex
