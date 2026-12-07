import ProtogaLattice.Proofs.History.Checkpoint.Block.Family
import ProtogaLattice.Proofs.Folding.Lane.Extraction.Interactive.Sampling

/-! # Sampling unused block replies by removing the indices in the exposed log -/

namespace ProtogaLattice.Exec.IVC.CheckpointUnusedSampler
open Finset Fintype CheckpointBlockFamily CheckpointFinalBlock CheckpointPermutation
open scoped BigOperators
local notation "Q" => Params.v1Modulus

def removeHead {n : ℕ} (p : Fin (n+1)) (xs : List (Fin (n+1))) : List (Fin n) :=
  xs.filterMap (finSuccEquiv' p)

theorem remove_mem {n : ℕ} (p : Fin (n+1)) (xs : List (Fin (n+1))) (j : Fin n) :
    j ∈ removeHead p xs ↔ p.succAbove j ∈ xs := by
  simp only [removeHead,List.mem_filterMap]
  constructor
  · rintro ⟨i,hi,atJ⟩
    rwa [← (finSuccEquiv' p).injective (atJ.trans (finSuccEquiv'_succAbove p j).symm)]
  · intro h
    exact ⟨_,h,finSuccEquiv'_succAbove p j⟩

def liftHead {n : ℕ} (p : Fin (n+1)) (xs : List (Fin (n+1))) :
    {j : Fin n // j ∉ removeHead p xs} ≃ {i : Fin (n+1) // i ∉ p::xs} where
  toFun j := ⟨p.succAbove j.val, by
    rw [List.mem_cons]
    exact fun h => h.elim (p.succAbove_ne j.val) (fun h => j.property ((remove_mem p xs j.val).2 h))⟩
  invFun i := by
    have ne : i.val ≠ p := fun h => i.property (List.mem_cons.mpr (.inl h))
    let j := (finSuccAboveEquiv p).symm ⟨i.val,ne⟩
    have eq : p.succAbove j = i.val := congrArg Subtype.val ((finSuccAboveEquiv p).apply_symm_apply ⟨i.val,ne⟩)
    exact ⟨j,fun h => i.property (List.mem_cons.mpr (.inr (eq ▸ (remove_mem p xs j).1 h)))⟩
  left_inv j := by
    apply Subtype.ext
    exact (finSuccAboveEquiv p).symm_apply_apply j.val
  right_inv i := by
    apply Subtype.ext
    exact congrArg (fun j : {i : Fin (n+1) // i ≠ p} => j.val)
      ((finSuccAboveEquiv p).apply_symm_apply ⟨i.val,fun h => i.property (List.mem_cons.mpr (.inl h))⟩)

def rankComplement (fuel : ℕ) (n : ℕ) (xs : List (Fin n)) (bound : xs.length ≤ fuel) :
    Σ m : ℕ, Fin m ≃ {i : Fin n // i ∉ xs} :=
  match xs with
  | [] => ⟨n,⟨fun i => ⟨i,List.not_mem_nil⟩,Subtype.val,fun _ => rfl,fun _ => rfl⟩⟩
  | p::tail =>
    match fuel, n with
    | 0, _ => False.elim (by simp at bound)
    | _+1, 0 => Fin.elim0 p
    | f+1, k+1 =>
      let next := rankComplement f k (removeHead p tail) (by
        have le := List.length_filterMap_le (f := finSuccEquiv' p) (l := tail)
        simp at bound
        exact le.trans bound)
      ⟨next.1,next.2.trans (liftHead p tail)⟩

def blocked (b : Block) (h : List (Block × Block)) : List (Fin (Q^5)) :=
  h.filterMap fun e =>
    if withFinal b (finalWords e.2) = e.2 then some (finFunctionFinEquiv (finalWords e.2)) else none

theorem blocked_mem (b : Block) (h : List (Block × Block)) (y : Words) :
    finFunctionFinEquiv y ∈ blocked b h ↔ withFinal b y ∈ h.map Prod.snd := by
  rw [blocked,List.mem_filterMap]
  constructor
  · rintro ⟨e,he,atY⟩
    split at atY
    next eq =>
      have wy := finFunctionFinEquiv.injective (Option.some.inj atY)
      exact List.mem_map.mpr ⟨e,he,by rw [← wy,eq]⟩
    next _ => contradiction
  · intro found
    obtain ⟨e,he,eq⟩ := List.mem_map.mp found
    exact ⟨e,he,by simp only [eq,withFinal_words,ite_true]⟩


def wordEquiv : Fin (Q^5) ≃ Words :=
  { toFun := fun i => referenceWords i.val
    invFun := finFunctionFinEquiv
    left_inv := fun i => by
      change finFunctionFinEquiv (referenceWords i.val) = i
      rw [reference_digits,Equiv.apply_symm_apply]
    right_inv := fun y => by
      change referenceWords (finFunctionFinEquiv y).val = y
      rw [reference_digits,Equiv.symm_apply_apply] }

attribute [local irreducible] available

def availableEquiv (b : Block) (h : List (Block × Block)) :
    {i : Fin (Q^5) // i ∉ blocked b h} ≃ ↥(available b h) :=
  wordEquiv.subtypeEquiv (fun i => by
    rw [mem_available,← blocked_mem]
    change i ∉ blocked b h ↔ finFunctionFinEquiv (referenceWords i.val) ∉ blocked b h
    rw [reference_digits,Equiv.apply_symm_apply])

def samplerPlan (b : Block) (h : List (Block × Block)) :=
  let blockedWords := blocked b h
  rankComplement h.length (Q^5) blockedWords (List.length_filterMap_le ..)

theorem plan_card (b : Block) (h : List (Block × Block)) :
    (samplerPlan b h).1 = (available b h).card := by
  have eq := Fintype.card_congr ((samplerPlan b h).2.trans (availableEquiv b h))
  simpa only [Fintype.card_fin,Fintype.card_coe] using eq

def enumerate (b : Block) (h : List (Block × Block)) : Fin (available b h).card ≃ ↥(available b h) :=
  (finCongr (plan_card b h).symm).trans ((samplerPlan b h).2.trans (availableEquiv b h))

open InteractiveGame

theorem sampler_bias (b : Block) (h : List (Block × Block)) (pos : (available b h).Nonempty)
    (slack : ℕ) (test : ↥(available b h) → ℝ) (lo : ∀ y, 0 ≤ test y) (hi : ∀ y, test y ≤ 1) :
    |(𝔼 bits, test (sampleSet pos (enumerate b h) slack bits)) - (𝔼 y, test y)| ≤ 1/(2^slack) :=
  sampleSet_bias pos (enumerate b h) slack test lo hi


def drawWidth (b : Block) (h : List (Block × Block)) (slack : ℕ) :=
  sampleWidth (samplerPlan b h).1 slack

theorem plan_positive (b : Block) (h : List (Block × Block)) (room : h.length < Q^5) :
    0 < (samplerPlan b h).1 := by
  rw [plan_card]
  exact lt_of_lt_of_le (by omega) (available_size b h)

def draw (b : Block) (h : List (Block × Block)) (room : h.length < Q^5) (slack : ℕ)
    (bits : Fin (drawWidth b h slack) → Bool) : ↥(available b h) :=
  let plan := samplerPlan b h
  availableEquiv b h (plan.2 (modSample (plan_positive b h room) _ bits))

theorem draw_bias (b : Block) (h : List (Block × Block)) (room : h.length < Q^5)
    (slack : ℕ) (test : ↥(available b h) → ℝ) (lo : ∀ y, 0 ≤ test y) (hi : ∀ y, test y ≤ 1) :
    |(𝔼 bits, test (draw b h room slack bits)) - (𝔼 y, test y)| ≤ 1/(2^slack) := by
  let plan := samplerPlan b h
  let e := plan.2.trans (availableEquiv b h)
  have bound := modSample_bias (plan_positive b h room) slack (fun i => test (e i)) (fun i => lo _) (fun i => hi _)
  dsimp only at bound
  rw [Equiv.sum_comp e test] at bound
  have bitsCard : Fintype.card (Fin (drawWidth b h slack) → Bool) = 2 ^ drawWidth b h slack := by
    rw [Fintype.card_fun,Fintype.card_bool,Fintype.card_fin]
  rw [Fintype.expect_eq_sum_div_card,Fintype.expect_eq_sum_div_card,bitsCard]
  simp only [Fintype.card_coe,Nat.cast_pow,Nat.cast_ofNat,draw,drawWidth,← plan_card b h,e,plan,Equiv.trans_apply] at bound ⊢
  convert bound using 1
  congr 3

def removalWork (fuel : ℕ) (n : ℕ) (xs : List (Fin n)) : ℕ :=
  match fuel,n,xs with
  | f+1,k+1,p::tail => 1+tail.length+removalWork f k (removeHead p tail)
  | _,_,_ => 0

theorem removalWork_le (fuel n : ℕ) (xs : List (Fin n)) (bound : xs.length ≤ fuel) :
    removalWork fuel n xs ≤ fuel*(fuel+1)/2 := by
  induction fuel generalizing n with
  | zero => simp [removalWork]
  | succ fuel ih =>
    cases n with
    | zero => simp [removalWork]
    | succ n =>
      cases xs with
      | nil => simp [removalWork]
      | cons p tail =>
        have len : tail.length ≤ fuel := by simp at bound; omega
        have shrink : (removeHead p tail).length ≤ fuel := (List.length_filterMap_le ..).trans len
        have prior := ih n (removeHead p tail) shrink
        have square : (fuel+1)*(fuel+1+1) = fuel*(fuel+1)+2*(fuel+1) := by ring
        change 1+tail.length+removalWork fuel n (removeHead p tail) ≤ _
        rw [square]
        omega

theorem plan_work (b : Block) (h : List (Block × Block)) :
    h.length + removalWork h.length (Q^5) (blocked b h) ≤
      h.length + h.length*(h.length+1)/2 :=
  Nat.add_le_add_left (removalWork_le _ _ _ (List.length_filterMap_le ..)) _

end ProtogaLattice.Exec.IVC.CheckpointUnusedSampler
