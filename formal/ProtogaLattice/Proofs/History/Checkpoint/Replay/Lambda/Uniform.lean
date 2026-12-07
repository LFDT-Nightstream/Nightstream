import ProtogaLattice.Proofs.History.Checkpoint.Replay.Full.Output
import ProtogaLattice.Proofs.History.Checkpoint.Replay.Value.Mix
import ProtogaLattice.Proofs.History.Checkpoint.Block.Family

/-! # Distribution of the three extension-field elements read from a uniform block -/

namespace ProtogaLattice.Exec.IVC.CheckpointLambdaUniform
open AdaptiveFoldGame CheckpointPermutation CheckpointGamma CheckpointValueMix Finset Fintype
open scoped BigOperators
abbrev Word := Fin Params.v1Modulus
abbrev Tail := (Fin 6 → Word) × (Fin 4 → Word)

def triples (b : Block) (i : Fin 3) : E :=
  ⟨b.1 ⟨2*i.val,by have := i.isLt; change _ < 12; omega⟩,b.1 ⟨2*i.val+1,by have := i.isLt; change _ < 12; omega⟩⟩

def assemble (f : Fin 3 → E) (t : Tail) : Block :=
  (fun i => if h : i.val < 6 then
    let j : Fin 3 := ⟨i.val/2,by omega⟩
    if i.val%2=0 then (f j).re else (f j).im
   else t.1 ⟨i.val-6,by have hi : i.val < 12 := i.isLt; omega⟩,t.2)

def splitBlock : Block ≃ (Fin 3 → E) × Tail where
  toFun b := (triples b,(fun i => b.1 ⟨6+i.val,by have := i.isLt; change _ < 12; omega⟩,b.2))
  invFun v := assemble v.1 v.2
  left_inv b := by
    apply Prod.ext
    · funext i; fin_cases i <;> rfl
    · rfl
  right_inv v := by
    obtain ⟨f,g,c⟩ := v
    apply Prod.ext
    · funext i; fin_cases i <;> rfl
    · apply Prod.ext
      · funext i; fin_cases i <;> rfl
      · rfl

theorem decoded_mean (test : (Fin 3 → E) → ℝ) :
    (𝔼 b : Block, test (triples b)) = 𝔼 z, test z := by
  rw [Fintype.expect_equiv splitBlock (fun b => test (triples b)) (fun pair => test pair.1) (fun _ => rfl),
    ←univ_product_univ,expect_product]
  simp only [Fintype.expect_const]

open scoped Classical in
theorem lambda_root (a : Application) (seed : List UInt8) (v w : Fin 6 → E) (diff : v ≠ w) :
    (𝔼 b : Block, if mix a seed (triples b) v = mix a seed (triples b) w then (1:ℝ) else 0) ≤
      3/(Params.v1Modulus:ℝ)^2 := by
  rw [decoded_mean (fun z => if mix a seed z v = mix a seed z w then (1:ℝ) else 0)]
  exact uniform a seed v w diff

open CheckpointFullOutput
local notation "Q" => Params.v1Modulus

theorem block_card : Fintype.card Block = Q^16 := (Fintype.card_congr blockCodec.symm).trans (Fintype.card_fin _)

theorem unused_card {S : Type} [Fintype S] [DecidableEq S] (h : Hist S) :
    Fintype.card S - h.length ≤ Fintype.card (Unused h) := by
  change _ ≤ Fintype.card {y : S // y ∉ h.map Prod.snd}
  rw [Fintype.card_subtype_compl]
  apply Nat.sub_le_sub_left
  let e : {y : S // y ∈ h.map Prod.snd} ↪ ↥(h.map Prod.snd).toFinset :=
    ⟨fun y => ⟨y.val,List.mem_toFinset.mpr y.property⟩,fun a b eq => Subtype.ext (congrArg (fun y : ↥(h.map Prod.snd).toFinset => y.val) eq)⟩
  exact (Fintype.card_le_of_embedding e).trans (by simpa only [Fintype.card_coe,List.length_map] using (h.map Prod.snd).toFinset_card_le)

theorem restrict_output {S : Type} [Fintype S] [DecidableEq S] (test : S → Bool) (δ : ℝ)
    (total : (𝔼 b : S, if test b then (1:ℝ) else 0) ≤ δ)
    (h : Hist S) (N : ℕ) (size : h.length ≤ N) (room : N < Fintype.card S) :
    (𝔼 b : Unused h, if test b.val then (1:ℝ) else 0) ≤ δ*((Fintype.card S : ℝ)/(Fintype.card S-N : ℕ)) := by
  classical
  have count : (univ.filter (fun b : Unused h => test b.val)).card ≤ (univ.filter (fun b : S => test b)).card :=
    card_le_card_of_injOn (fun b : Unused h => b.val) (fun _ hy => mem_filter.mpr ⟨mem_univ _,(mem_filter.mp hy).2⟩) Subtype.val_injective.injOn
  have plenty := (Nat.sub_le_sub_left size (Fintype.card S)).trans (unused_card h)
  have pos : 0 < Fintype.card S-N := Nat.sub_pos_of_lt room
  have pop : 0 < Fintype.card S := Nat.zero_lt_of_lt room
  rw [Fintype.expect_eq_sum_div_card,Finset.sum_boole] at total ⊢
  have top := (div_le_iff₀ (by exact_mod_cast pop)).mp total
  have num : 0 ≤ δ * Fintype.card S := (Nat.cast_nonneg _).trans top
  have cast : (((univ.filter (fun b : Unused h => test b.val)).card : ℕ) : ℝ) ≤ ((univ.filter (fun b : S => test b)).card : ℝ) := by exact_mod_cast count
  apply (div_le_div_of_nonneg_right cast (by positivity)).trans
  apply (div_le_div_of_nonneg_right top (by positivity)).trans
  rw [←mul_div_assoc]
  exact div_le_div_of_nonneg_left num (by exact_mod_cast pos) (by exact_mod_cast plenty)

noncomputable def rootLoss (N : ℕ) : ℝ := (3/(Q:ℝ)^2)*((Q:ℝ)^16/(Q^16-N : ℕ))

open scoped Classical in
theorem unused_root (a : Application) (seed : List UInt8) (v w : Fin 6 → E) (diff : v ≠ w)
    (h : Hist Block) (N : ℕ) (size : h.length ≤ N) (room : N < Q^16) :
    (𝔼 b : Unused h, if mix a seed (triples b.val) v = mix a seed (triples b.val) w then (1:ℝ) else 0) ≤ rootLoss N := by
  classical
  let test (b : Block) := decide (mix a seed (triples b) v = mix a seed (triples b) w)
  have total : (𝔼 b : Block, if test b then (1:ℝ) else 0) ≤ 3/(Q:ℝ)^2 := by
    simpa only [test,decide_eq_true_eq] using lambda_root a seed v w diff
  simpa only [test,decide_eq_true_eq,rootLoss,block_card,Nat.cast_pow] using
    restrict_output test _ total h N size (by simpa only [block_card] using room)

end ProtogaLattice.Exec.IVC.CheckpointLambdaUniform
