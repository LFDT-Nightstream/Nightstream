import ProtogaLattice.Proofs.History.Checkpoint.Ideal.CompleteLog

/-! # Averaging over all permutations that agree with an adaptive observation -/

namespace ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Lazy.Recursive
open CheckpointFullOutput Finset Fintype
open scoped BigOperators

theorem posterior_mean {S α : Type} [DecidableEq S] [Fintype S]
    (P : RoK.OracleComp S S α) (g : Equiv.Perm S → ℝ) :
    (𝔼 p : Equiv.Perm S, 𝔼 q : Completion (P.trace p), g q.val) =
      𝔼 p : Equiv.Perm S, g p := by
  let log := fun p : Equiv.Perm S => P.trace p
  have covers : ∀ p ∈ univ, log p ∈ univ.image log := fun p hp => mem_image_of_mem log hp
  rw [Fintype.expect_eq_sum_div_card,Fintype.expect_eq_sum_div_card g]
  congr 1
  rw [← sum_fiberwise_of_maps_to covers,← sum_fiberwise_of_maps_to covers g]
  apply Finset.sum_congr rfl
  intro h hh
  obtain ⟨p,_,rfl⟩ := mem_image.mp hh
  have stable (q : Completion (log p)) : P.trace q.val = log p :=
    congrArg Prod.snd (record_agrees P p q.val q.property)
  have valid (q : Equiv.Perm S) : RoK.Agrees q (log q) :=
    fun _ he => (RoK.OracleComp.eq_of_mem_trace he).symm
  have fiber (q : Equiv.Perm S) :
      q ∈ univ.filter (fun r => log r = log p) ↔ RoK.Agrees q (log p) := by
    simp only [mem_filter,mem_univ,true_and]
    exact ⟨fun eq => eq ▸ valid q,fun ok => stable ⟨q,ok⟩⟩
  let : Nonempty (Completion (log p)) := ⟨⟨p,valid p⟩⟩
  have restrict := sum_subtype (M := ℝ) (F := inferInstanceAs (Fintype (Completion (log p)))) _ fiber
  rw [restrict,restrict g]
  let avg := fun h : Hist S => 𝔼 q : Completion h, g q.val
  change (∑ q : Completion (log p), avg (P.trace q.val)) = _
  simp_rw [stable]
  unfold avg
  rw [sum_const,card_univ,nsmul_eq_mul,Fintype.expect_eq_sum_div_card,mul_div_cancel₀]
  exact_mod_cast Fintype.card_ne_zero

end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Lazy.Recursive
