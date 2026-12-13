import ProtogaLattice.Proofs.History.Checkpoint.Ideal.ReportResidual

/-! # Bound retained control by live input prefixes and distinct terminal payloads -/

namespace ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Lazy.Delivery.Confirmed
open Protocols.IVC AdaptiveFoldGame HistoryFoldCollision HistoryAdaptiveFork.ChosenFile Finset Fintype
open CheckpointBlockChosen (World Producer)
open CheckpointBlockExposure (verified)
open CheckpointBlockWork (MixedBound)
open CheckpointGamma (E)
open SeededRecursiveUpdate (Seed)
open Rows.Sampler (randomWidth confirmedRun confirmedLimit confirmPlan forwardLimit confirmedRate)
open scoped BigOperators Classical
attribute [local instance] Circuit.fact_nonSquare_v1
set_option maxRecDepth 4096

namespace Residual

variable {τ : Type} [Fintype τ] (input : τ → Bits) (out : Response)
local notation "domain" => support input out
local notation "prefixes" => live input out
local notation "nodes" => states input out

theorem live_bound :
    (prefixes).card ≤ ∑ xs ∈ domain, (xs.length + 1) := by
  refine card_biUnion_le.trans (sum_le_sum fun xs _ => ?_)
  exact (List.toFinset_card_le xs.inits).trans_eq (List.length_inits xs)

theorem state_bound : (nodes).card ≤ (prefixes).card + 1 :=
  (card_insert_le _ _).trans (Nat.add_le_add_right card_image_le _)

theorem control_eq :
    control input out = 10 + 5*(nodes).card + ∑ f ∈ nodes, (f []).length := by
  rw [control,Scanner.price,Fintype.card_coe]
  rw [sum_subtype (p := fun f => f ∈ nodes) _ (fun _ => Iff.rfl) (fun f => (f []).length)]
  rfl

theorem terminal_bound :
    ∑ f ∈ nodes, (f []).length ≤ ∑ xs ∈ domain, (out xs).length := by
  let cost := fun f : Response => (f []).length
  have blank : cost silent = 0 := rfl
  have extra (s : Finset Response) : ∑ f ∈ insert silent s, cost f = ∑ f ∈ s, cost f := by
    by_cases h : silent ∈ s
    · rw [insert_eq_of_mem h]
    · rw [sum_insert h,blank,zero_add]
  change ∑ f ∈ insert silent _, cost f ≤ _
  rw [extra]
  refine (sum_image_le_of_nonneg (fun _ _ => Nat.zero_le _)).trans ?_
  change ∑ xs ∈ prefixes, (response input out (xs ++ [])).length ≤ _
  simp only [List.append_nil,response]
  rw [← sum_filter_of_ne (p := fun xs => xs ∈ domain) (by
    intro xs _ h
    by_contra hx
    simp [hx] at h)]
  refine le_trans ?_ (sum_le_sum_of_subset (show (prefixes).filter (· ∈ domain) ⊆ domain from
    fun _ h => (mem_filter.mp h).2))
  exact le_of_eq (sum_congr rfl fun xs h => by rw [ite_eq_left (mem_filter.mp h).2])

theorem control_bound :
    control input out ≤ 15 + 5 * (∑ xs ∈ domain, (xs.length+1)) +
      ∑ xs ∈ domain, (out xs).length := by
  rw [control_eq]
  have c := state_bound input out
  have l := live_bound input out
  exact Nat.add_le_add (by omega) (terminal_bound input out)

theorem payload_floor :
    ∑ ys ∈ univ.image (out ∘ input), ys.length ≤ control input out := by
  have inc : univ.image (out ∘ input) ⊆ (nodes).image (fun f => f []) := by
    intro ys h
    obtain ⟨t,_,rfl⟩ := mem_image.mp h
    refine mem_image.mpr ⟨suffix input out (input t),suffix_mem input out _,?_⟩
    simp only [suffix,List.append_nil,generated,Function.comp_apply]
  rw [control_eq]
  refine (sum_le_sum_of_subset inc).trans ?_
  exact (sum_image_le_of_nonneg (fun _ _ => Nat.zero_le _)).trans (Nat.le_add_left _ _)

theorem silent_control (empty : ∀ t, out (input t) = []) : control input out = 15 := by
  have eq : domain = ∅ := by
    ext xs
    simp only [support,mem_filter,mem_image,mem_univ,true_and,notMem_empty,iff_false]
    rintro ⟨⟨t,rfl⟩,bad⟩
    exact bad (empty t)
  rw [control_eq]
  simp [states,live,eq,silent]

end Residual
end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Lazy.Delivery.Confirmed
