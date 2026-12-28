import tests.Whiteout.JointPrivacy

/-! # Joint mass deficits and adaptive masking of the three opening layers -/

namespace Whiteout.PrivateLaw
open ProtogaLattice.Exec ProtogaLattice.Exec.IVC.Lane CompressedArgument
open Whiteout.Privacy
attribute [local instance] Circuit.fact_nonSquare_v1 Game.finite
noncomputable section

variable {X Y : Type}

open scoped Classical in
private def mass (a : Game X) (x : X) := a.mean (fun v => if v = x then 1 else 0)

open scoped Classical in
private def support (a b : Game X) :=
  Finset.univ.image a.out ∪ Finset.univ.image b.out

private def deficit (a b : Game X) :=
  ∑ x ∈ support a b, max (mass a x - mass b x) 0

private theorem expand (a : Game X) (s : Finset X) (hs : ∀ t, a.out t ∈ s) (f : X → ℝ) :
    a.mean f = ∑ x ∈ s, mass a x * f x := by
  classical
  simp only [mass,Game.mean,Finset.sum_mul]
  rw [Finset.sum_comm (s := s)]
  apply Finset.sum_congr rfl
  intro t _
  simp [mul_ite,ite_mul,hs t]

private theorem below (a b : Game X) (f : X → ℝ) (hf : Test f) :
    a.mean f - b.mean f ≤ deficit a b := by
  classical
  rw [expand a (support a b) (by intro t; exact Finset.mem_union_left _ (Finset.mem_image_of_mem _ (Finset.mem_univ t))),
    expand b (support a b) (by intro t; exact Finset.mem_union_right _ (Finset.mem_image_of_mem _ (Finset.mem_univ t))),
    ← Finset.sum_sub_distrib]
  apply Finset.sum_le_sum
  intro x _
  rw [← sub_mul]
  exact (mul_le_mul_of_nonneg_right (le_max_left _ (0 : ℝ)) (hf x).1).trans
    (mul_le_of_le_one_right (le_max_right _ _) (hf x).2)

private theorem joint (a b : Game X) : Close a b (deficit a b) := by
  intro f hf
  have compl (g : Game X) : g.mean (fun x => 1 - f x) = 1 - g.mean f := by
    rw [← g.mean_const 1]
    simp only [Game.mean,mul_sub,Finset.sum_sub_distrib,mul_one,g.coins.total]
  have reverse := below a b (fun x => 1 - f x)
    (fun x => ⟨sub_nonneg.mpr (hf x).2,sub_le_self _ (hf x).1⟩)
  rw [compl,compl] at reverse
  exact abs_le.mpr ⟨by linarith,below a b f hf⟩

private theorem minimal {a b : Game X} {ε : ℝ} (h : Close a b ε) : deficit a b ≤ ε := by
  classical
  let win := fun x => if mass b x ≤ mass a x then (1 : ℝ) else 0
  have bound := (le_abs_self _).trans (h win (by intro x; unfold win; split <;> simp))
  rw [expand a (support a b) (by intro t; exact Finset.mem_union_left _ (Finset.mem_image_of_mem _ (Finset.mem_univ t))),
    expand b (support a b) (by intro t; exact Finset.mem_union_right _ (Finset.mem_image_of_mem _ (Finset.mem_univ t))),
    ← Finset.sum_sub_distrib] at bound
  refine le_trans (Finset.sum_le_sum ?_) bound
  intro x _
  dsimp only [win]
  split
  · next h => simp [max_eq_left (sub_nonneg.mpr h)]
  · next h => simp [max_eq_right (sub_nonpos.mpr (le_of_not_ge h))]

private theorem process {a b : Game X} {ε : ℝ} (h : Close a b ε) (k : X → Game Y) :
    Close (a.bind k) (b.bind k) ε := by
  intro f hf
  rw [Game.mean_bind,Game.mean_bind]
  exact h _ fun x => (k x).range hf

private theorem switch [Fintype X] (g : Game Y) (f : X → Y → ℝ) :
    average (fun x => g.mean (f x)) = g.mean (fun y => average (fun x => f x y)) := by
  simp only [average,Game.mean,← mul_div_assoc,← Finset.sum_div,Finset.mul_sum]
  exact congrArg (fun v : ℝ => v / Fintype.card X) (Finset.sum_comm
    (f := fun x t => g.coins.weight t * f x (g.out t)))

private theorem hide_images [AddCommGroup X] [Fintype X] (noise : Game X) (msg : X)
    (publish : X → Y) :
    Close (noise.map fun x => publish (msg + x)) (Game.uniform fun x => Game.pure (publish x))
      (deficit noise (Game.uniform Game.pure)) := by
  intro f hf
  have h := joint noise (Game.uniform Game.pure) (fun x => f (publish (msg+x)))
    (fun _ => hf _)
  have mean {Y : Type} (k : X → Y) (v : Y → ℝ) :
      (Game.uniform fun x => Game.pure (k x)).mean v = average (fun x => v (k x)) := by
    rw [Game.mean_uniform]
    apply congrArg average
    exact funext fun x => Game.mean_pure _ _
  have u : (Game.uniform (α := X) Game.pure).mean (fun x => f (publish (msg+x))) =
      average (fun x => f (publish (msg+x))) := mean (Y := X) id _
  have push : (noise.map fun x => publish (msg+x)).mean f =
      noise.mean (fun x => f (publish (msg+x))) := by
    rw [Game.map,Game.mean_bind]
    apply congrArg noise.mean
    exact funext fun x => Game.mean_pure _ _
  rw [push,mean]
  rw [u] at h
  have shift : average (fun x => f (publish (msg+x))) = average (fun x => f (publish x)) := by
    unfold average
    exact congrArg (fun v : ℝ => v / Fintype.card X)
      (Equiv.sum_comp (Equiv.addLeft msg) fun x => f (publish x))
  rwa [shift] at h

private abbrev Late := Fin 457 → E

private def CausalTail (clear : Late → Late) :=
  ∀ x y i, (∀ j, j < i → x j = y j) → clear x i = clear y i

private theorem bijective {clear : Late → Late} (causal : CausalTail clear) :
    Function.Bijective (fun wire => wire - clear wire) := by
  refine (Fintype.bijective_iff_injective_and_card _).mpr ⟨?_,rfl⟩
  intro x y same
  funext i
  induction i using (measure (fun i : Fin 457 => i.val)).wf.induction with
  | h i earlier =>
    have eq := congrFun same i
    change x i - clear x i = y i - clear y i at eq
    rw [causal x y i (fun j hj => earlier j hj)] at eq
    exact sub_left_inj.mp eq

private def transmit {clear : Late → Late} (causal : CausalTail clear) :=
  (Equiv.ofBijective _ (bijective causal)).symm

private theorem late_iff {clear : Late → Late} (causal : CausalTail clear) (pads wire : Late) :
    transmit causal pads = wire ↔ wire = clear wire + pads := by
  rw [← Equiv.eq_symm_apply]
  change pads = wire - clear wire ↔ _
  rw [eq_sub_iff_add_eq, add_comm, eq_comm]

private theorem late_uniform {clear : Late → Late} (causal : CausalTail clear) (see : Late → ℝ) :
    average (fun pads => see (transmit causal pads)) = average see := by
  unfold average
  rw [Equiv.sum_comp]

end
end Whiteout.PrivateLaw
