import tests.Whiteout.Application
import tests.Whiteout.Retry

/-! # Uniform masking of an adaptive message sequence -/

namespace Whiteout.Privacy
noncomputable section

variable {K : Type} [Field K] [Fintype K]

def Causal (clear : Slots K → Slots K) : Prop :=
  ∀ (x y : Slots K) (i : Fin 359), (∀ j, j < i → x j = y j) → clear x i = clear y i

variable {clear : Slots K → Slots K}

omit [Fintype K] in
private theorem pads_injective (causal : Causal clear) :
    Function.Injective (fun wire => wire - clear wire) := by
  intro x y same
  funext i
  induction i using (measure (fun i : Fin 359 => i.val)).wf.induction with
  | h i earlier =>
    have eq := congrFun same i
    change x i - clear x i = y i - clear y i at eq
    rw [causal x y i (fun j hj => earlier j hj)] at eq
    exact sub_left_inj.mp eq

def masked (causal : Causal clear) : Equiv.Perm (Slots K) :=
  (Equiv.ofBijective (fun wire => wire - clear wire)
    ((Fintype.bijective_iff_injective_and_card _).mpr ⟨pads_injective causal, rfl⟩)).symm

theorem masked_iff (causal : Causal clear) (pads wire : Slots K) :
    masked causal pads = wire ↔ wire = clear wire + pads := by
  rw [← Equiv.eq_symm_apply]
  change pads = wire - clear wire ↔ _
  rw [eq_sub_iff_add_eq, add_comm, eq_comm]

theorem adaptive_send (p : Slots K → Inputs K) (v : Slots K → Values K)
    (causal : Causal (fun w => pack (v w) (expected (p w) (v w))))
    (pads wire : Slots K) :
    masked causal pads = wire ↔ send (p wire) (v wire) pads = wire := by
  rw [masked_iff, send, eq_comm]

def average {α : Type} [Fintype α] (f : α → ℝ) : ℝ :=
  (∑ x, f x) / Fintype.card α

theorem masked_uniform (causal : Causal clear) (observe : Slots K → ℝ) :
    average (fun pads => observe (masked causal pads)) = average observe := by
  unfold average
  rw [Equiv.sum_comp]

open scoped Classical in
theorem masked_point (causal : Causal clear) (wire : Slots K) :
    average (fun pads => if masked causal pads = wire then 1 else 0) =
      1 / (Fintype.card K : ℝ)^359 := by
  rw [masked_uniform causal (fun w => if w = wire then 1 else 0)]
  unfold average Slots
  rw [Fintype.sum_ite_eq' wire (fun _ => (1 : ℝ)), Fintype.card_fun, Fintype.card_fin, Nat.cast_pow]

theorem joint_uniform {R G : Type} [AddGroup R] [AddGroup G] [Fintype R] [Fintype G]
    (causal : Causal clear) (cross : Slots K → G → R) (garbage : Slots K → G)
    (observe : Slots K → R → G → ℝ) :
    average (fun pads => average (fun g => average (fun row =>
      observe (masked causal pads) (cross pads g + row) (garbage pads + g)))) =
    average (fun wire => average (fun e₂ => average (fun e₁ => observe wire e₁ e₂))) := by
  conv_rhs => rw [← masked_uniform causal]
  apply congrArg average
  funext pads
  have shift {A : Type} [AddGroup A] [Fintype A] (a : A) (f : A → ℝ) :
      average (fun x => f (a + x)) = average f := by
    unfold average
    exact congrArg (fun x : ℝ => x / Fintype.card A) (Equiv.sum_comp (Equiv.addLeft a) f)
  conv_rhs => rw [← shift (garbage pads)]
  apply congrArg average
  funext g
  exact shift (cross pads g) (fun e₁ => observe (masked causal pads) e₁ (garbage pads + g))

end
end Whiteout.Privacy
