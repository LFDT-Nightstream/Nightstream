import ProtogaLattice.Proofs.History.Checkpoint.Ideal.Rate
import ProtogaLattice.Proofs.History.Checkpoint.Replay.Initial.Uniform
import ProtogaLattice.Proofs.History.Checkpoint.Replay.Initial.Walk

/-! # Joint error in the first three challenges decoded from six rate vectors -/

namespace ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte
open Math Relations Protocols Protocols.IVC AdaptiveFoldGame HistoryFoldCollision
  HistoryAdaptiveFork.ChosenFile HistoryCheckpointBytes HistoryAddressResume HistoryByteSubmission
  ChallengeWords FinalResponse
open scoped Classical
attribute [local instance] Circuit.fact_nonSquare_v1
attribute [local irreducible] paths fieldChallenges Params.nega64ChallengeSet
local notation "Q" => Params.v1Modulus
local notation "C" => Params.nega64ChallengeSet.C
local notation "E" => Fq2 Q 2
open FoldSegment Finset Fintype
open scoped BigOperators

theorem indicator_mass {α : Type} [Fintype α] [DecidableEq α] (bad : Finset α) :
    (𝔼 x, indicator (x ∈ bad)) = (bad.card:ℝ)/Fintype.card α := by
  have eq (x : α) : indicator (x ∈ bad) = if x ∈ bad then (1:ℝ) else 0 := by
    by_cases h : x ∈ bad <;> simp [indicator,h]
  simp_rw [eq]
  rw [Fintype.expect_eq_sum_div_card,Finset.sum_boole,filter_mem_eq_inter,univ_inter]

theorem vector_mass {n : ℕ} (pos : 0 < n) (bad : Finset (Fin n → E)) (d : ℕ)
    (size : bad.card ≤ d * fieldChallenges.card^(n-1)) :
    (𝔼 x, indicator (x ∈ bad)) ≤ d/(Q:ℝ)^2 := by
  rw [indicator_mass,Fintype.card_fun,Fintype.card_fin,Fq2.card]
  rw [card_fieldChallenges] at size
  have nz : (0:ℝ) < Q := by norm_num [Params.v1Modulus_eq]
  refine le_trans (div_le_div_of_nonneg_right (Nat.cast_le.mpr size) (by positivity)) ?_
  rw [show (Q^2)^n = (Q^2)^(n-1) * Q^2 by rw [← pow_succ,Nat.sub_add_cancel pos]]
  push_cast
  rw [div_le_div_iff₀ (by positivity) (by positivity)]
  exact le_of_eq (by ring)

theorem scalar_mass (bad : Finset E) (d : ℕ) (size : bad.card ≤ d) :
    (𝔼 x, indicator (x ∈ bad)) ≤ d/(Q:ℝ)^2 := by
  rw [indicator_mass,Fq2.card,Nat.cast_pow]
  exact div_le_div_of_nonneg_right (Nat.cast_le.mpr size) (by positivity)

variable {seed : List UInt8} (s : Statement seed) (w : Openings)

def Front (a : Fin 25 → E) (b : Fin 6 → E) (c : E) : Prop :=
  let f := residuals s w
  a ∈ hide fieldChallenges f.1 f.2.1 ∨
    b ∈ hide fieldChallenges f.2.2 0 ∨
    c ∈ batchBad fieldChallenges ![check f.1 a,check f.2.1 a,check f.2.2 b]

theorem union_three (u v z : Prop) :
    indicator (u ∨ v ∨ z) ≤ indicator u + indicator v + indicator z := by
  by_cases hu : u <;> by_cases hv : v <;> by_cases hz : z <;> norm_num [indicator,hu,hv,hz]

open CheckpointInitialUniform (pack)

noncomputable def frontScore (r : CheckpointInitialWalk.Rates) :=
  indicator (Front s w (pack r).1 (pack r).2.1 (pack r).2.2.1)

theorem front_rate :
    (𝔼 r, frontScore s w r) ≤ 33/(Q:ℝ)^2 := by
  let f := residuals s w
  let U := hide fieldChallenges f.1 f.2.1
  let V := hide fieldChallenges f.2.2 0
  let Z := fun a b => batchBad fieldChallenges ![check f.1 a,check f.2.1 a,check f.2.2 b]
  have hu := vector_mass (n := 25) (by decide) U 25 (hide_bound _ _ _)
  have hv := vector_mass (n := 6) (by decide) V 6 (hide_bound _ _ _)
  have hz (a b) := scalar_mass (Z a b) 2 (batch_bound _ _)
  rw [show (𝔼 r, frontScore s w r) = _ from CheckpointInitialUniform.decoded_mean
    (fun a b c => indicator (Front s w a b c))]
  refine le_trans (expect_le_expect fun a _ => expect_le_expect fun b _ => expect_le_expect fun c _ =>
    union_three (a ∈ U) (b ∈ V) (c ∈ Z a b)) ?_
  simp only [expect_add_distrib,Fintype.expect_const]
  have z := expect_le (s := univ) univ_nonempty (fun a _ =>
    expect_le (s := univ) univ_nonempty (fun b _ => hz a b))
  norm_num only [Nat.cast_ofNat] at hu hv z
  exact (add_le_add (add_le_add hu hv) z).trans_eq (by ring)

end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte
