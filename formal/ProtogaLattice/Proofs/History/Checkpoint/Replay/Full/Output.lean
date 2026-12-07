import ProtogaLattice.Proofs.History.Checkpoint.Sampling.UnusedSampler

/-! # Resampling the entire permutation output at a fresh query -/

namespace ProtogaLattice.Exec.IVC.CheckpointFullOutput
open Equiv Finset Fintype CheckpointUnusedSampler InteractiveGame
open scoped BigOperators
variable {S : Type} [DecidableEq S]
abbrev Hist (S : Type) := List (S × S)
abbrev Completion (h : Hist S) := {p : Equiv.Perm S // RoK.Agrees p h}
abbrev Unused (h : Hist S) := {y : S // y ∉ h.map Prod.snd}
abbrev Reference (x anchor : S) (h : Hist S) := Completion ((x,anchor)::h)

omit [DecidableEq S] in
theorem current_unused {h : Hist S} {x : S} (fresh : x ∉ h.map Prod.fst) (p : Completion h) :
    p.val x ∉ h.map Prod.snd := by
  intro used
  obtain ⟨e,he,atX⟩ := List.mem_map.mp used
  exact fresh (List.mem_map.mpr ⟨e,he,p.val.injective ((p.property e he).trans atX)⟩)

def replace (p : Equiv.Perm S) (x y : S) : Equiv.Perm S := p.trans (Equiv.swap (p x) y)

theorem replace_at (p : Equiv.Perm S) (x y : S) : replace p x y x = y := Equiv.swap_apply_left _ _

theorem replace_back (p : Equiv.Perm S) (x y : S) : replace (replace p x y) x (p x) = p := by
  ext t
  simp only [replace,Equiv.trans_apply,Equiv.swap_apply_left]
  rw [Equiv.swap_comm y,Equiv.swap_apply_self]

theorem replace_agrees {x : S} {h : Hist S} (p : Completion h) (f : x ∉ h.map Prod.fst) (y : Unused h) :
    RoK.Agrees (replace p.val x y.val) h := by
  intro e he
  have old : p.val e.1 ≠ p.val x := fun eq => f (List.mem_map.mpr ⟨e,he,p.val.injective eq⟩)
  have new : p.val e.1 ≠ y.val := fun eq => y.property (List.mem_map.mpr ⟨e,he,(p.property e he).symm.trans eq⟩)
  simpa only [replace,Equiv.trans_apply,Equiv.swap_apply_of_ne_of_ne old new] using p.property e he

def split {x : S} {h : Hist S} (fresh : x ∉ h.map Prod.fst) (anchor : Unused h) :
    Completion h ≃ Reference x anchor.val h × Unused h where
  toFun p := (⟨replace p.val x anchor.val,RoK.agrees_cons.mpr ⟨replace_at ..,replace_agrees p fresh anchor⟩⟩,
    ⟨p.val x,current_unused fresh p⟩)
  invFun pair := ⟨replace pair.1.val x pair.2.val,replace_agrees ⟨pair.1.val,(RoK.agrees_cons.mp pair.1.property).2⟩ fresh pair.2⟩
  left_inv p := Subtype.ext (replace_back p.val x anchor.val)
  right_inv pair := by
    obtain ⟨p,y⟩ := pair
    apply Prod.ext
    · apply Subtype.ext
      change replace (replace p.val x y.val) x anchor.val = p.val
      have atX : p.val x = anchor.val := (RoK.agrees_cons.mp p.property).1
      exact (congrArg (replace (replace p.val x y.val) x) atX.symm).trans (replace_back ..)
    · exact Subtype.ext (replace_at ..)

variable [Fintype S]
theorem independent {x : S} {h : Hist S} (fresh : x ∉ h.map Prod.fst) (anchor : Unused h)
    (stat : Completion h → ℝ) :
    (𝔼 p : Completion h, stat p) = 𝔼 ref : Reference x anchor.val h, 𝔼 y : Unused h, stat ((split fresh anchor).symm (ref,y)) := by
  let e := split fresh anchor
  rw [Fintype.expect_equiv e stat (fun pair => stat (e.symm pair)) (fun p => congrArg stat (e.symm_apply_apply p).symm)]
  rw [← univ_product_univ,expect_product]

variable {M : ℕ} (codec : Fin M ≃ S) (h : Hist S)

def excluded := h.map (fun e => codec.symm e.2)

def plan := rankComplement h.length M (excluded codec h) (by simp [excluded])

def decodeUnused : {i : Fin M // i ∉ excluded codec h} ≃ Unused h :=
  codec.subtypeEquiv (fun i => by
    apply not_congr
    constructor
    · intro mem
      obtain ⟨e,he,eq⟩ := List.mem_map.mp mem
      exact List.mem_map.mpr ⟨e,he,by simpa using congrArg codec eq⟩
    · intro mem
      obtain ⟨e,he,eq⟩ := List.mem_map.mp mem
      exact List.mem_map.mpr ⟨e,he,by simp [eq]⟩)

def values : Fin (plan codec h).1 ≃ Unused h := (plan codec h).2.trans (decodeUnused codec h)

theorem size : (plan codec h).1 = Fintype.card (Unused h) := by
  simpa only [Fintype.card_fin] using Fintype.card_congr (values codec h)

theorem positive (free : Nonempty (Unused h)) : 0 < (plan codec h).1 := by
  rw [size]
  exact Fintype.card_pos_iff.mpr free

def draw (free : Nonempty (Unused h)) (slack : ℕ)
    (bits : Fin (sampleWidth (plan codec h).1 slack) → Bool) : Unused h :=
  values codec h (modSample (positive codec h free) _ bits)

theorem draw_bias (free : Nonempty (Unused h)) (slack : ℕ) (test : Unused h → ℝ)
    (low : ∀ y, 0 ≤ test y) (high : ∀ y, test y ≤ 1) :
    |(𝔼 bits, test (draw codec h free slack bits)) - (𝔼 y, test y)| ≤ 1/2^slack := by
  let e := values codec h
  have bound := modSample_bias (positive codec h free) slack (fun i => test (e i))
    (fun i => low _) (fun i => high _)
  dsimp only at bound
  rw [Equiv.sum_comp e test] at bound
  simpa only [Fintype.expect_eq_sum_div_card,Fintype.card_fun,Fintype.card_bool,Fintype.card_fin,Nat.cast_pow,
    Nat.cast_ofNat,←size codec h,draw,e] using bound

omit [DecidableEq S] [Fintype S] in
theorem preprocessing :
    h.length + removalWork h.length M (excluded codec h) ≤ h.length + h.length*(h.length+1)/2 :=
  Nat.add_le_add_left (removalWork_le _ _ _ (by simp [excluded])) _

def anchor (free : Nonempty (Unused h)) : Unused h := values codec h ⟨0,positive codec h free⟩

def proposal {x : S} (fresh : x ∉ h.map Prod.fst) (free : Nonempty (Unused h)) (p : Completion h) (y : Unused h) :
    Completion h :=
  let e := split fresh (anchor codec h free)
  e.symm ((e p).1,y)

theorem proposal_output {x : S} (fresh : x ∉ h.map Prod.fst) (free : Nonempty (Unused h))
    (p : Completion h) (y : Unused h) : (proposal codec h fresh free p y).val x = y.val := replace_at ..

theorem proposal_output_mean_le {x : S} (fresh : x ∉ h.map Prod.fst) (free : Nonempty (Unused h))
    (p : Completion h) (slack : ℕ) (test : S → ℝ) (lo : ∀ y, 0 ≤ test y) (hi : ∀ y, test y ≤ 1)
    {bound : ℝ} (mass : (𝔼 y : Unused h, test y.val) ≤ bound) :
    (𝔼 bits, test ((proposal codec h fresh free p (draw codec h free slack bits)).val x)) ≤ bound + 1/2^slack := by
  simp_rw [proposal_output]
  exact (sub_le_iff_le_add'.mp (abs_le.mp (draw_bias codec h free slack (fun y => test y.val)
    (fun y => lo y.val) (fun y => hi y.val))).2).trans (add_le_add mass le_rfl)

theorem proposal_permutation {x : S} (fresh : x ∉ h.map Prod.fst) (free : Nonempty (Unused h))
    (p : Completion h) (y : Unused h) :
    (proposal codec h fresh free p y).val = (p.val.trans (Equiv.swap (p.val x) (anchor codec h free).val)).trans
      (Equiv.swap (anchor codec h free).val y.val) := by
  change replace (replace p.val x _) x y.val = _
  simp only [replace,Equiv.trans_apply,Equiv.swap_apply_left]

theorem proposal_at_reference {x : S} (fresh : x ∉ h.map Prod.fst) (free : Nonempty (Unused h))
    (ref : Reference x (anchor codec h free).val h) (old : Unused h) :
    let world := fun y => (split fresh (anchor codec h free)).symm (ref,y)
    proposal codec h fresh free (world old) = world := by
  intro world
  funext y
  dsimp only [proposal,world]
  rw [Equiv.apply_symm_apply]

theorem uniform_proposal {x : S} (fresh : x ∉ h.map Prod.fst) (free : Nonempty (Unused h))
    (test : Completion h → ℝ) :
    (𝔼 p : Completion h, 𝔼 y : Unused h, test (proposal codec h fresh free p y)) = 𝔼 p, test p := by
  let : Nonempty (Unused h) := free
  let base := anchor codec h free
  rw [independent fresh base,independent fresh base test]
  simp_rw [show ∀ r old y, proposal codec h fresh free ((split fresh base).symm (r,old)) y =
      (split fresh base).symm (r,y) from fun r old y => congrFun (proposal_at_reference codec h fresh free r old) y,
    Fintype.expect_const]

theorem proposal_bias {x : S} (fresh : x ∉ h.map Prod.fst) (p₀ : Completion h) (slack : ℕ)
    (test : Completion h → ℝ) (lo : ∀ p, 0 ≤ test p) (hi : ∀ p, test p ≤ 1) :
    let free : Nonempty (Unused h) := ⟨⟨p₀.val x,current_unused fresh p₀⟩⟩
    |(𝔼 p : Completion h, 𝔼 bits, test (proposal codec h fresh free p (draw codec h free slack bits))) -
      (𝔼 q : Completion h, test q)| ≤ 1/2^slack := by
  intro free
  let : Nonempty (Completion h) := ⟨p₀⟩
  rw [←uniform_proposal codec h fresh free test]
  exact mean_bias _ _ _ (fun p => draw_bias codec h free slack (fun y => test (proposal codec h fresh free p y))
    (fun y => lo _) (fun y => hi _))

local notation "Q" => Params.v1Modulus
def blockCodec : Fin (Q^16) ≃ CheckpointPermutation.Block :=
  (finCongr (pow_add Q 12 4)).trans (finProdFinEquiv.symm.trans
    (finFunctionFinEquiv.symm.prodCongr finFunctionFinEquiv.symm))

end ProtogaLattice.Exec.IVC.CheckpointFullOutput
