import ProtogaLattice.Proofs.History.Checkpoint.Ideal.DepthReplay

/-! # Query-limited producers with hard-to-predict accepted depths -/

namespace ProtogaLattice.Claims.Security
open Protocols.IVC Exec Exec.IVC AdaptiveFoldGame HistoryFoldCollision HistoryAdaptiveFork.ChosenFile
open Exec.IVC.InteractiveGame Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte
open Lazy Lazy.Delivery
open Confirmed
open CheckpointPermutation (Block)
open CheckpointBlockChosen (World)
open SeededRecursiveUpdate (Seed)
open Rows.Sampler (randomWidth)
open scoped BigOperators Classical
attribute [local instance] Circuit.fact_nonSquare_v1
attribute [local irreducible] Depth.family Depth.depth Depth.agreement average acceptedMass
  ProducerBound randomWidth Finset.expect
set_option maxRecDepth 4096

variable {b : ℕ} (addr : Block) (table : Block → Fin 64)
  (input : Seed → Word b → Fin 4 → Fin Params.v1Modulus)

theorem permutation_advice_budget :
    ProducerBound (Depth.family addr table input) 65638 :=
  Depth.family_budget addr table input

theorem permutation_advice_guard :
    Guarded (Depth.family addr table input) (2^20) :=
  Depth.family_guard addr table input

theorem permutation_advice_depth (z : Seed) (t : Word b) (p : World) :
    Depth.depth (Depth.family addr table input) z t p = some (table (p addr)).val :=
  Depth.family_depth addr table input z t p

theorem permutation_advice_accept :
    average (Depth.family addr table input) acceptedMass = 1 :=
  Depth.family_accept addr table input

theorem permutation_advice_informed :
    Depth.agreement (Depth.family addr table input)
      (fun _ _ (_ : Unit) p => some (table (p addr)).val) = 1 :=
  Depth.informed addr input table

theorem permutation_advice_limit {C R : Type} [Fintype C] [Fintype R] [Nonempty R]
    (predict : C → Seed → Word b → R → World → Option ℕ) (k : ℕ)
    (size : Fintype.card C ≤ 2^k) (large : 440 * (k+2) < Fintype.card Block) :
    ∃ f : Block → Fin 64, ∀ c,
      Depth.agreement (Depth.family addr f input) (predict c) < 1/40 :=
  Depth.advice_limit addr input predict k size large

theorem permutation_advice_margin :
    440 * (2^100 + 2) < Fintype.card Block :=
  Depth.block_margin

theorem permutation_advice_description :
    440 * (StageCoinClosureLimit.Code.descriptionBits 250 + 2) < Fintype.card Block :=
  Depth.description_margin

theorem permutation_advice_control {cap : ℕ} (wire : Trial b cap → List Bool)
    (read : Trial b cap → List Bool → Option ℕ) :
    ∃ f : Block → Fin 64,
      let F := Depth.family addr f input
      ProducerBound F 65638 ∧ average F acceptedMass = 1 ∧
        ∀ (price : Charge) (out : Trial b cap → List Bool),
          price.control < 2^250 → Nonempty (ObservedMachine price wire out) →
          Depth.agreement F (Depth.predictionOf read out) < 1/40 :=
  Depth.control_limit addr input wire read

theorem permutation_advice_replay (slack m n d L B s h : ℕ)
    (wire : Trial b (randomWidth B s h) → List Bool)
    (read : Trial b (randomWidth B s h) → List Bool → Option Confirmed.Outcome) :
    ∃ f : Block → Fin 64,
      let F := Depth.family addr f input
      ProducerBound F 65638 ∧ average F acceptedMass = 1 ∧
        ∀ (price : Charge) (out : Trial b (randomWidth B s h) → List Bool),
          price.control < 2^250 → Nonempty (ObservedMachine price wire out) →
          Depth.replayAgreement F slack m n (2^20) d L B s h read out < 1/40 :=
  Depth.replay_limit slack m n d L B s h addr input wire read

end ProtogaLattice.Claims.Security
