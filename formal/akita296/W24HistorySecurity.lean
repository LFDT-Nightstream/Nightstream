import W24HistoryKernel
import W24HistoryComposition
import W24HistoryProbability
import W24HistoryUnion

set_option autoImplicit false
set_option maxRecDepth 16384
set_option maxHeartbeats 1300000

namespace ProtogaLattice.Akita.Fresh24.History

open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Replay
open W24Link
open W24Link.Work.Law (Stage stage)
open ProtogaLattice.Exec
open Starstream (Registration)
open Factored.Small (Submission widths tails)
open Factored.Small.Ideal
open Factored.Small.Ideal.Short (Job Point masked Input DigestValue Hash positions resolve back resolves
  select select_fibres Clean)
open Pieces.V2.Linked.Verifier (Oracle Experiment)
attribute [local instance] Circuit.fact_nonSquare_v1
attribute [local instance low] Classical.propDecidable
attribute [local irreducible] Factored.Small.read masked resolve Bytes.array

noncomputable section

open W24 (SetupVector Index)
open Starstream.AtSetup (matrixSuccess game)
open Starstream.HistoryLoss (budget time)
open scoped BigOperators

set_option synthInstance.maxSize 512
set_option maxHeartbeats 1600000
attribute [local irreducible] Starstream.original Starstream.recover reduction result trial check
attribute [local irreducible] Global.Hit Global.game game matrixSuccess Starstream.MissExecution

variable {Id Seed : Type} {n : ℕ} [NeZero n] [Finite Id] [Fintype Seed] [Nonempty Seed]
  (cfg : Policy Id n) (a : Producer Id Seed n) (s : SetupVector)
  (stream : W24.Lazy.StreamFees) (fees : W24.SolverFees)

theorem ten_bit (pin : Factored.Small.Sealed.Pinned s)
    (msis : ∀ i j, matrixSuccess cfg.config.registry (reduction cfg a i)
      (budget n stream) fees s j ≤ 1 / 2 ^ 23)
    (lane : ∀ i, game cfg.config.registry (reduction cfg a i) (budget n stream) s
      (Starstream.HasHit cfg.config.registry) ≤ 1 / 2 ^ 19)
    (state : Global.game cfg.registry (reduction cfg a) stream s
      (Global.StateWin cfg.registry) ≤ 1 / 2 ^ 13)
    (chain : Global.game cfg.registry (reduction cfg a) stream s
      (Global.ChainWin cfg.registry) ≤ 1 / 2 ^ 13)
    (round : Global.game cfg.registry (reduction cfg a) stream s
      (Global.RoundWin cfg.registry) ≤ 1 / 2 ^ 13) :
    falseAcceptance cfg a s ≤ missedRecovery cfg a s ∧
    missedRecovery cfg a s ≤ Starstream.HistoryLoss.ceiling n ∧
    missedRecovery cfg a s < 1 / 2 ^ 10 ∧ falseAcceptance cfg a s < 1 / 2 ^ 10 := by
  have bound := fun i => limited cfg a i s
  have whole := Global.bounded cfg.registry (reduction cfg a) stream s cfg.length_le bound state chain round
  have total := Starstream.HistoryLoss.combine_le cfg.config.registry (reduction cfg a) stream fees s
    (Miss cfg a s) (Unclean cfg a s) (Global.Hit cfg.registry (reduction cfg a) s)
    (fun sample => classification cfg a s sample pin) (recording_loss cfg a s) whole bound msis lane
  have cover := false_le_miss cfg a s
  have strict := lt_of_le_of_lt total (Starstream.HistoryLoss.ceiling_lt n cfg.length_le)
  exact ⟨cover, total, strict, lt_of_le_of_lt cover strict⟩

def SoundAt (setup : SetupVector) : Prop :=
  ∀ {Id Seed : Type} {n : ℕ} [NeZero n] [Finite Id] [Fintype Seed] [Nonempty Seed]
    (cfg : Policy Id n) (a : Producer Id Seed n) (stream : W24.Lazy.StreamFees) (fees : W24.SolverFees),
    let r := cfg.config.registry
    let p := reduction cfg a
    (∀ i j, Starstream.AtSetup.kernelSuccess r (p i) (budget n stream) fees setup j ≤ 1 / 2 ^ 23) →
    (∀ i, game r (p i) (budget n stream) setup (Starstream.HasHit r) ≤ 1 / 2 ^ 19) →
    Global.game cfg.registry p stream setup (Global.StateWin cfg.registry) ≤ 1 / 2 ^ 13 →
    Global.game cfg.registry p stream setup (Global.ChainWin cfg.registry) ≤ 1 / 2 ^ 13 →
    Global.game cfg.registry p stream setup (Global.RoundWin cfg.registry) ≤ 1 / 2 ^ 13 →
    (falseAcceptance cfg a setup ≤ missedRecovery cfg a setup ∧
      missedRecovery cfg a setup ≤ Starstream.HistoryLoss.ceiling n ∧
      missedRecovery cfg a setup < 1 / 2 ^ 10 ∧ falseAcceptance cfg a setup < 1 / 2 ^ 10) ∧
    (∀ i coins, (Starstream.reporter r (p i) (budget n stream) setup coins).cost ≤ time n stream) ∧
    (∀ i j matrix coins, (Starstream.solver r (p i) (budget n stream) fees j matrix coins).cost ≤
      fees.embed j + 1 + (fees.report j + 1 + time n stream)) ∧
    ∀ coins, (Global.reporter cfg.registry p stream setup coins).cost ≤ W24.HistoryObserver.time stream n

theorem work_factor {setup : SetupVector} (pin : Factored.Small.Sealed.Pinned setup) : SoundAt setup := by
  intro Id Seed n _ _ _ _ cfg a stream fees r p msis lane state chain round
  refine ⟨ten_bit cfg a setup stream fees pin ?_ lane state chain round, ?_, ?_, ?_⟩
  · intro i j
    rw [Starstream.AtSetup.matrix_eq_kernel]
    exact msis i j
  · exact fun i coins => (Starstream.reporter_cost r (p i) (budget n stream) setup coins).trans
      (Starstream.HistoryLoss.budget_time n stream).le
  · exact fun i => Starstream.HistoryLoss.solver_cost n stream r (p i) fees
  · exact fun coins => (Global.reporter_within cfg.registry p stream setup coins).2

theorem pinned_ten (certificate : SeedCommit.checkRegistry = true) :
    ∃ setup, Factored.Small.Sealed.Pinned setup ∧ SoundAt setup := by
  obtain ⟨setup, pin⟩ := Factored.Small.Sealed.pin_exists certificate
  exact ⟨setup, pin, work_factor pin⟩

#audit_axioms ProtogaLattice.Akita.Fresh24.History.ten_bit
#audit_axioms ProtogaLattice.Akita.Fresh24.History.work_factor
#audit_axioms ProtogaLattice.Akita.Fresh24.History.pinned_ten
end
end ProtogaLattice.Akita.Fresh24.History
