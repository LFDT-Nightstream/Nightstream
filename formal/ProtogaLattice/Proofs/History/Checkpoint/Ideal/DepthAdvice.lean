import ProtogaLattice.Proofs.History.Checkpoint.Ideal.DepthProducer
import ProtogaLattice.Proofs.History.Checkpoint.Ideal.DepthPermutation

/-! # Advice needed to predict the accepted depth in the seeded experiment -/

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

namespace Depth
open CheckpointPermutation CheckpointVerifierBudget

theorem prediction_margin {N k : ℕ} (large : 440 * (k + 2) < N) :
    ((k+N/44+2 : ℕ) : ℝ) / N < 1/40 := by
  have pos : 0 < (N:ℝ) := by exact_mod_cast (show 0 < N by omega)
  rw [div_lt_div_iff₀ pos (by norm_num),one_mul]
  exact_mod_cast (show (k+N/44+2)*40 < N by omega)

theorem block_margin :
    440 * (2^100 + 2) < Fintype.card Block := by
  rw [CheckpointLambdaUniform.block_card,Params.v1Modulus_eq]
  decide +kernel

variable {b : ℕ} (addr : Block) (select : Block → Fin 64)
  (input : Seed → Word b → Fin 4 → Fin Params.v1Modulus)

noncomputable def family : Family b := fun z t =>
  ⟨Kind14Verifier.reference,branch addr select z (input z t)⟩

local notation "A" => family addr select input

theorem family_budget : ProducerBound A 65638 :=
  fun z t => budget addr select z (input z t)

theorem family_guard : Guarded A (2^20) :=
  guarded A (S := 978961) (fun z t =>
    monoBudget _ (family_budget addr select input z t) (by decide))

noncomputable def depth (F : Family b) (z : Seed) (t : Word b) (p : World) : Option ℕ :=
  (result (F z t).2 (environment (F z t).1 (List.ofFn z) p)).map fun r => r.1.folds

attribute [local irreducible] result

theorem family_depth (z : Seed) (t : Word b) (p : World) :
    depth A z t p = some (select (p addr)).val := by
  obtain ⟨r,hit,idx⟩ := returned addr select z (input z t) p
  simp only [depth,family,hit,Option.map_some,idx]

theorem family_accept : average A acceptedMass = 1 := by
  unfold average acceptedMass
  refine (expect_congr rfl fun z _ => expect_congr rfl fun t _ =>
    expect_congr rfl fun p _ => show _ = (1:ℝ) from ?_).trans ?_
  · obtain ⟨r,hit,_⟩ := returned addr select z (input z t) p
    simp only [family,hit,Option.isSome_some,indicator,ite_true]
  · simp only [Fintype.expect_const]

variable {R : Type} [Fintype R] [Nonempty R]

noncomputable def agreement (F : Family b) (predict : Seed → Word b → R → World → Option ℕ) :=
  𝔼 z, 𝔼 t, 𝔼 r, 𝔼 p, indicator (depth F z t p = predict z t r p)

def decode (n : Option ℕ) : Fin 64 := Fin.ofNat 64 (n.getD 0)

theorem roundtrip (i : Fin 64) : decode (some i.val) = i := by
  apply Fin.ext
  exact Nat.mod_eq_of_lt i.isLt

attribute [local irreducible] agreement depth family Finset.expect
theorem advice_limit {C : Type} [Fintype C]
    (predict : C → Seed → Word b → R → World → Option ℕ) (k : ℕ)
    (size : Fintype.card C ≤ 2^k) (large : 440 * (k+2) < Fintype.card Block) :
    ∃ table : Block → Fin 64, ∀ c,
      agreement (family addr table input) (predict c) < 1/40 := by
  obtain ⟨table,h⟩ := full_prediction addr
    (fun c (ctx : Seed × Word b × R) p => decode (predict c ctx.1 ctx.2.1 ctx.2.2 p)) k size
  refine ⟨table,fun c => ?_⟩
  have bound := (h c).trans_lt (prediction_margin large)
  rw [← univ_product_univ,expect_product] at bound
  simp only [← univ_product_univ (α := Word b) (β := R),expect_product] at bound
  apply lt_of_le_of_lt _ bound
  unfold agreement
  refine expect_le_expect fun z _ => expect_le_expect fun t _ =>
    expect_le_expect fun r _ => expect_le_expect fun p _ => win_mono ?_
  rw [family_depth]
  intro eq
  rw [← eq,roundtrip]

end Depth
end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Lazy.Delivery.Confirmed
