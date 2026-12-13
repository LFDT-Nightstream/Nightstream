import ProtogaLattice.Proofs.History.Checkpoint.Ideal.PrefixObservation
import ProtogaLattice.Proofs.History.Checkpoint.Ideal.ConfirmQueries

/-! # Hard and expected input lengths on the original uniform seeded trials -/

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

variable {b : ℕ} (F : Family b) (slack m n N d L B s h ticks : ℕ)
local notation "width" => randomWidth B s h
local notation "observer" => watchConfirmed F slack m n N d L B s h
open Rows.Sampler (randomSplit sampled requests_mean bitMean)
open Restoration (tested gamma_size finite_calls)
local notation "used" => reads F slack m n N d L B s h
local notation "input" => prefixInput F slack m n N d L B s h
attribute [local irreducible] Finset.expect Rows.Sampler.requests watchConfirmed

theorem prefix_limit (x : Trial b width) :
    (input x).length ≤ 258 + b + 2*width + 2048 * forwardLimit N L s h := by
  have front : (used x).1.length ≤ (128+s)*h := by
    simp only [reads,Rows.Sampler.prefixes,tested,gamma_size]
    exact Nat.mul_le_mul_left _ (min_le_left _ _)
  have back : (used x).2.length ≤ B := Source.consumed_size _ _ _ _ _
  have log := input_size F slack m n N d L B s h x
  simp only [observed,List.length_append,seedBits_length,List.length_ofFn] at log
  rw [prefix_size]
  unfold randomWidth at *
  omega

noncomputable def prefixMean :=
  𝔼 z, 𝔼 t, 𝔼 p : World, 𝔼 w, ((input (z,t,p,w)).length:ℝ)

noncomputable def expectedExtra (N m slack d s : ℕ) :=
  258 + 2 * (((128+s:ℕ):ℝ) * (inflation s * N) + bitMean N m slack d) +
    2048 * expectedCalls N m slack s

variable (budget : Guarded F N) (room : N < Params.v1Modulus^5)
include budget room

theorem reads_mean :
    (𝔼 z, 𝔼 t, 𝔼 p : World, 𝔼 w, (((used (z,t,p,w)).1.length:ℝ) + (used (z,t,p,w)).2.length)) ≤
      ((128+s:ℕ):ℝ) * (inflation s * N) + bitMean N m slack d := by
  refine expect_le univ_nonempty fun z _ => expect_le univ_nonempty fun t _ => ?_
  let a := (F z t).1
  let seed := List.ofFn z
  let A := (F z t).2
  let g := fun (p : World) u => ((tested s h u p a seed A).length:ℝ)
  let r := fun (p : World) u => ((sampled a seed A slack m n N d L B p u).length:ℝ)
  have inner (p : World) : (𝔼 w, (((used (z,t,p,w)).1.length:ℝ) + (used (z,t,p,w)).2.length)) =
      (𝔼 u, g p u) + 𝔼 u, r p u := by
    refine (Fintype.expect_equiv (randomSplit B s h) _ (fun x => g p x.1 + r p x.2) (fun _ => rfl)).trans ?_
    rw [← univ_product_univ,expect_product]
    simp only [expect_add_distrib,Fintype.expect_const]
  simp only [inner,expect_add_distrib]
  refine add_le_add ?_ ?_
  · simp only [g,tested,gamma_size,Nat.cast_mul,← Finset.mul_expect]
    refine mul_le_mul_of_nonneg_left (le_trans ?_ (finite_calls a seed A s h N (budget z t) room))
      (Nat.cast_nonneg _)
    exact expect_le_expect fun _ _ => expect_le_expect fun _ _ => Nat.cast_le.mpr (min_le_right _ _)
  · refine le_trans ?_ (requests_mean a seed A slack m n N d (budget z t) room L)
    refine expect_le_expect fun p _ => ?_
    unfold r sampled
    exact Source.consumed_mean _ _ _ _

theorem prefix_mean (fits : (320+slack)*m ≤ B) :
    prefixMean F slack m n N d L B s h ≤ b + expectedExtra N m slack d s := by
  have log := mul_le_mul_of_nonneg_left (calls_bound F slack m n N d L B s h budget room fits)
    (by norm_num : (0:ℝ) ≤ 2048)
  rw [← log_length] at log
  have bits := reads_mean F slack m n N d L B s h budget room
  unfold prefixMean expectedExtra
  unfold logLength at log
  simp only [prefix_size,Nat.cast_add,Nat.cast_one,Nat.cast_mul,Nat.cast_ofNat,
    expect_add_distrib,Fintype.expect_const,← Finset.mul_expect] at bits ⊢
  linarith only [log,bits]

end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Lazy.Delivery.Confirmed
