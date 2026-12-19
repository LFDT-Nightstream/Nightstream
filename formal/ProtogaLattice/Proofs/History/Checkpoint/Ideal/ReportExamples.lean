import ProtogaLattice.Proofs.History.Checkpoint.Ideal.ReportDeadlines

/-! # Silent honest reports and the cost of retaining distinct payloads -/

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

attribute [local irreducible] Residual.control confirmedRun result answerInput randomWidth
  confirmedLimit gameAnswer

theorem copy_floor (k : ℕ) :
    2^k * k ≤ Residual.control (List.ofFn : Word k → List Bool) id := by
  have h := Residual.payload_floor (List.ofFn : Word k → List Bool) id
  rw [Function.id_comp,sum_image (List.ofFn_injective.injOn)] at h
  simpa only [List.length_ofFn,sum_const,card_univ,smul_eq_mul,Word,Fintype.card_fun,
    Fintype.card_bool,Fintype.card_fin] using h

theorem quiet_return (a : Application) (seed : List UInt8) (ps : (a.lane seed).ProverState)
    (m n d L B h ticks : ℕ) (p : World) (w : Word (randomWidth B 16 h)) :
    gameBits ⟨a,seed,takeReport 16 m n (2^20) d L B 16 h ticks a seed
      (HistoryHonest.producer a seed ps) p w⟩ = [] := by
  unfold takeReport
  cases eq : confirmedRun a seed (HistoryHonest.producer a seed ps)
      16 m n (2^20) d L B 16 h p w ticks with
  | none => rfl
  | some r =>
    rcases r with _|⟨g,e⟩
    · rfl
    · rw [HistoryHonest.exact_confirmed a seed ps m n d L B h ticks p w g e eq]
      rfl

variable {b : ℕ} (choice : Seed → Word b → Fin 4 → Fin Params.v1Modulus) (i : ℕ)
  (m n d L B h : ℕ)
local notation "A" => HistoryHonest.afterSetup choice i
local notation "args" => answerInput A 16 m n (2^20) d L B 16 h
local notation "response" => gameAnswer A 16 m n (2^20) d L B 16 h

theorem reference_control : Residual.control args response = 15 := by
  apply Residual.silent_control
  intro trial
  change (response ∘ args) trial = []
  rw [game_replay A 16 m n (2^20) d L B 16 h (guarded _ (HistoryHonest.setup_budget choice i))]
  exact quiet_return Kind14Verifier.reference (List.ofFn trial.1)
    (HistoryHonest.stateAfter trial.1 (choice trial.1 trial.2.1) i)
    m n d L B h (confirmedLimit (2^20) n L B 16 h) trial.2.2.1 trial.2.2.2

theorem reference_price (U V : ℕ) :
    reporterCharge A 16 m n (2^20) d L B 16 h U V =
      ⟨3*b+7008,U+4*V+7⟩ := by
  rw [reporter_price,reference_control]

end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Lazy.Delivery.Confirmed
