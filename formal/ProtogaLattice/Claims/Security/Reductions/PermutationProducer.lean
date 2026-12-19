import ProtogaLattice.Proofs.IVC.Verifier.ClearFile.ProducerWork
import ProtogaLattice.Proofs.IVC.Verifier.ClearFile.ProducerReruns

/-! # Work for a seeded producer with adaptive forward permutation queries -/

namespace ProtogaLattice.Claims.Security

open Exec Exec.IVC Protocols.IVC AdaptiveFoldGame Kind14Work Kind14Work.Producer
open CheckpointPermutation (Block)
open CheckpointChosenTape (Tape bytes)
open Kind14History (Seed)
open scoped BigOperators
attribute [local instance] Circuit.fact_nonSquare_v1
set_option maxRecDepth 4096

attribute [local irreducible] state accumulator kernel missed evidenceChance Kind14Work.Producer.source RetryBound
variable {bits : ℕ → ℕ} (A : Run bits) (q : ℕ) {p : MachineProfile}

theorem permutation_producer_original (z : Seed) (t : Tape bits) (P : Block → Block) :
    (Kind14Work.Producer.original A q z t).run P = bytes (Kind14Work.Producer.execute A q P) t z :=
  Kind14Work.Producer.original_eq A q z t P

theorem permutation_producer_work (adm : TabulatedControl.Admits p bits A) :
    ∃ cert : ExpectedTime p.time bits A,
      TabulatedControl.size cert.machine.tm ≤ p.control ∧
      ∀ (seed : List Bool), seed.length = 256 → ∀ O : Block → Block,
        (TabulatedControl.size cert.machine.tm + bits 256) * 2 ^ bits 256 +
          ∑ t : Fin (bits seed.length) → Bool, Kind14Work.Producer.steps cert t q seed O ≤ Kind14Work.Producer.cost p q * 2 ^ bits 256 :=
  Kind14Work.Producer.total_work q adm

theorem permutation_producer_reruns (cert : ExpectedTime p.time bits A) (tape : ∀ n, bits n ≤ p.tape.eval n)
    (seed : List Bool) (len : seed.length = 256) (t : Fin (bits seed.length) → Bool)
    (tables : List (Block → Block)) :
    (tables.map (Kind14Work.Producer.steps cert t q seed)).sum ≤ tables.length * rerunCost p q :=
  Kind14Work.Producer.rerun_work q cert tape seed len t tables

theorem permutation_producer_timeout {Ω : Type} [Fintype Ω] [Nonempty Ω]
    (cert : ExpectedTime p.time bits A) (tape : ∀ n, bits n ≤ p.tape.eval n)
    (seed : List Bool) (len : seed.length = 256)
    (coins : Ω → Fin (bits seed.length) → Bool) (tables : Ω → List (Block → Block))
    (N : ℝ) (count : (𝔼 i : Ω, ((tables i).length : ℝ)) ≤ N)
    (U : ℕ) :
    (𝔼 i : Ω, if U < ((tables i).map (Kind14Work.Producer.steps cert (coins i) q seed)).sum then (1:ℝ) else 0) ≤
      N * rerunCost p q / (U+1 : ℝ) :=
  Kind14Work.Producer.charged_tail q cert tape seed len coins tables N count U

theorem permutation_producer_minimum (target : ℚ) : Kind14Work.Producer.minimum target ≤ tableWorkFactor target :=
  Kind14Work.Producer.includes_original target

theorem permutation_producer_half : (221911 : ℕ∞) ≤ Kind14Work.Producer.minimum (1/2) :=
  Kind14Work.Producer.half_floor

theorem permutation_producer_replay (b : ReplayBudget) (room : q ≤ b.queries) :
    (evidenceChance 32 (Kind14Work.Producer.execute A q CheckpointDeployedWorld.world) falseFile : ℝ) ≤
      missed b (Kind14Work.Producer.source A q) + state b (Kind14Work.Producer.source A q) +
        accumulator b (Kind14Work.Producer.source A q) + kernel b (Kind14Work.Producer.source A q) :=
  Kind14Work.Producer.charged_replay (A := A) b room

theorem permutation_producer_floor (target : ℚ) (W : ℕ) (plan : ℕ → ℕ → ReplayBudget)
    (cover : ∀ w < W, 12 * 8205993688 * target ≤ ((w - 19 : ℕ) : ℚ)^2 →
      ∀ (p : MachineProfile) (bits : ℕ → ℕ) (A : Run bits) (q : ℕ),
      Kind14Work.Producer.cost p q ≤ w → TabulatedControl.Admits p bits A →
      let b := plan w q
      let src := Kind14Work.Producer.source A q
      q ≤ b.queries ∧ ∃ δ : ℝ, δ < 1 ∧ RetryBound b src δ ∧
        state b src + accumulator b src + kernel b src < target * (1 - δ)) :
    (W : ℕ∞) ≤ Kind14Work.Producer.minimum target :=
  Kind14Work.Producer.replay_floor target W plan cover

end ProtogaLattice.Claims.Security
