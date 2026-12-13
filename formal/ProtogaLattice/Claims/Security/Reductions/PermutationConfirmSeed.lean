import ProtogaLattice.Proofs.History.Checkpoint.Honest.ConfirmFamily

/-! # Seeded confirmed extraction on a bounded forward observation -/

namespace ProtogaLattice.Claims.Security
open Protocols.IVC Exec Exec.IVC AdaptiveFoldGame HistoryFoldCollision HistoryAdaptiveFork.ChosenFile
open Exec.IVC.InteractiveGame Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte
open Lazy Lazy.Delivery
open Lazy.Delivery.Confirmed (watchConfirmed outcome recover entriesOf takeReport openings kernelOf digestOf calls logLength)
open Rows.Sampler (randomWidth confirmedLimit forwardLimit limitedLoss)
open Restoration (finiteLoss)
open HistoryHonest (afterSetup)
open SeededRecursiveUpdate (Seed)
open PhysicalBitProgram PhysicalRecursiveStage AdaptiveChildStage
open scoped BigOperators Classical
attribute [local instance] Circuit.fact_nonSquare_v1
attribute [local irreducible] readerProfile scoreBits watchConfirmed entriesOf takeReport
  acceptedMass openings average calls logLength randomWidth forwardLimit confirmedLimit limitedLoss finiteLoss
set_option maxRecDepth 8192

section
variable {b : ℕ} (F : Family b) (slack m n N d L B s h ticks : ℕ)

theorem permutation_seeded_confirm_input (x : Trial b (randomWidth B s h)) :
    (observed (watchConfirmed F slack m n N d L B s h) x).length ≤
      256 + b + randomWidth B s h + 2048 * forwardLimit N L s h :=
  Confirmed.input_size F slack m n N d L B s h x

theorem permutation_seeded_confirm_recover (budget : Guarded F N)
    (enough : confirmedLimit N n L B s h ≤ ticks) (x : Trial b (randomWidth B s h)) :
    recover F slack m n N d L B s h ticks (observed (watchConfirmed F slack m n N d L B s h) x) =
      some (outcome F slack m n N d L B s h ticks x) :=
  Confirmed.reconstruct F slack m n N d L B s h ticks budget enough x

theorem permutation_seeded_confirm_scores (budget : Guarded F N) :
    let K := takeReport slack m n N d L B s h ticks
    kernelOf F K = scoreBits F (randomWidth B s h) (vector ∘ entriesOf F K) VectorWin ∧
      digestOf F K = scoreBits F (randomWidth B s h) (digest ∘ entriesOf F K) DigestWin :=
  Confirmed.confirmed_scores F slack m n N d L B s h ticks budget

theorem permutation_seeded_confirm_bound (budget : Guarded F N) (room : N < Params.v1Modulus^5)
    (enough : confirmedLimit N n L B s h ≤ ticks) :
    average F acceptedMass - (limitedLoss N slack m n d L B + finiteLoss N s h) -
      kernelOf F (takeReport slack m n N d L B s h ticks) -
      digestOf F (takeReport slack m n N d L B s h ticks) ≤ openings F slack m n N d L B s h ticks :=
  Confirmed.seed_bound F slack m n N d L B s h ticks budget room enough

end

theorem permutation_seeded_confirm_packet_margin :
    3/2000 < limitedLoss (2^20) 16 (2^32) (2^32) 1 (2^55) (2^64-144*2^32) +
      finiteLoss (2^20) 16 (2^32) ∧
    limitedLoss (2^20) 16 (2^32) (2^32) 2 (2^55) (2^64-144*2^32) +
      finiteLoss (2^20) 16 (2^32) < 3/2000 :=
  Rows.Sampler.packet_margin

theorem permutation_seeded_confirm_observed_limits :
    randomWidth (2^64-144*2^32) 16 (2^32) = 2^64 ∧
    confirmedLimit (2^20) (2^32) (2^55) (2^64-144*2^32) 16 (2^32) < 2^68 ∧
    forwardLimit (2^20) (2^55) 16 (2^32) < 2^56 ∧
    256 + randomWidth (2^64-144*2^32) 16 (2^32) + 2048*forwardLimit (2^20) (2^55) 16 (2^32) < 2^67 ∧
    forwardLimit (2^20) (2^147) 16 (2^136) < 2^157 ∧
    256 + randomWidth (2^158+2^151) 16 (2^136) + 2048*forwardLimit (2^20) (2^147) 16 (2^136) < 2^168 :=
  Rows.Sampler.observed_limits

section
variable {b : ℕ} (F : Family b) (budget : ProducerBound F 978961)
include budget

theorem permutation_seeded_confirm_short_observer :
    calls F 16 (2^32) (2^32) (2^20) 2 (2^55) (2^64-144*2^32) 16 (2^32) < 2^42 ∧
      logLength F 16 (2^32) (2^32) (2^20) 2 (2^55) (2^64-144*2^32) 16 (2^32) < 2^53 :=
  Confirmed.short_observer F budget

theorem permutation_seeded_confirm_short_reduction {p : Charge} {ε δ : ℝ}
    (run : ObservedMachine p (observed (watchConfirmed F 16 (2^32) (2^32) (2^20) 2 (2^55) (2^64-144*2^32) 16 (2^32)))
      (packed ∘ entriesOf F (takeReport 16 (2^32) (2^32) (2^20) 2 (2^55) (2^64-144*2^32) 16 (2^32) (2^68))))
    (sis : ReporterBound F (randomWidth (2^64-144*2^32) 16 (2^32)) (watchConfirmed F 16 (2^32) (2^32) (2^20) 2 (2^55) (2^64-144*2^32) 16 (2^32))
      (readerProfile p kernelReader) VectorWin ε)
    (hash : ReporterBound F (randomWidth (2^64-144*2^32) 16 (2^32)) (watchConfirmed F 16 (2^32) (2^32) (2^20) 2 (2^55) (2^64-144*2^32) 16 (2^32))
      (readerProfile p digestReader) DigestWin δ) :
    average F acceptedMass - 3/2000 - ε - δ ≤
      openings F 16 (2^32) (2^32) (2^20) 2 (2^55) (2^64-144*2^32) 16 (2^32) (2^68) :=
  Confirmed.short_reduction F budget run sis hash

theorem permutation_seeded_confirm_long_observer :
    calls F 16 (2^142) (2^142) (2^20) 3 (2^147) (2^158+2^151) 16 (2^136) < 2^42 ∧
      logLength F 16 (2^142) (2^142) (2^20) 3 (2^147) (2^158+2^151) 16 (2^136) < 2^53 :=
  Confirmed.long_observer F budget

theorem permutation_seeded_confirm_long_reduction {p : Charge} {ε δ : ℝ}
    (run : ObservedMachine p (observed (watchConfirmed F 16 (2^142) (2^142) (2^20) 3 (2^147) (2^158+2^151) 16 (2^136)))
      (packed ∘ entriesOf F (takeReport 16 (2^142) (2^142) (2^20) 3 (2^147) (2^158+2^151) 16 (2^136) (2^161))))
    (sis : ReporterBound F (randomWidth (2^158+2^151) 16 (2^136)) (watchConfirmed F 16 (2^142) (2^142) (2^20) 3 (2^147) (2^158+2^151) 16 (2^136))
      (readerProfile p kernelReader) VectorWin ε)
    (hash : ReporterBound F (randomWidth (2^158+2^151) 16 (2^136)) (watchConfirmed F 16 (2^142) (2^142) (2^20) 3 (2^147) (2^158+2^151) 16 (2^136))
      (readerProfile p digestReader) DigestWin δ) :
    average F acceptedMass - 1/2^100 - ε - δ ≤
      openings F 16 (2^142) (2^142) (2^20) 3 (2^147) (2^158+2^151) 16 (2^136) (2^161) :=
  Confirmed.long_reduction F budget run sis hash

end

theorem permutation_seeded_confirm_reference {b : ℕ} (input : Seed → Word b → Fin 4 → Fin Params.v1Modulus)
    (i : ℕ) (hi : i < 64) :
    let F := afterSetup input i
    ProducerBound F 978961 ∧ average F acceptedMass = 1 ∧
      1 - 3/2000 < openings F 16 (2^32) (2^32) (2^20) 2 (2^55) (2^64-144*2^32) 16 (2^32) (2^68) ∧
      1 - 1/2^100 < openings F 16 (2^142) (2^142) (2^20) 3 (2^147) (2^158+2^151) 16 (2^136) (2^161) :=
  HistoryHonest.setup_reference input i hi

end ProtogaLattice.Claims.Security
