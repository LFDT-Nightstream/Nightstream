import W24HistorySmall

/-! # Akita extraction for registered DR-042 histories -/

namespace ProtogaLattice.Claims.AkitaHistory

open ProtogaLattice.Akita.Fresh24
open Starstream.HistoryLoss (budget time)
attribute [local instance] Exec.Circuit.fact_nonSquare_v1
attribute [local instance low] Classical.propDecidable
set_option maxRecDepth 16384
set_option synthInstance.maxSize 512
set_option maxHeartbeats 1300000

/-- DR-042 uses one registered history of up to 64 steps, a shared ideal challenge
and digest experiment, and a single prover ledger below 1,024 units. -/
theorem history_ten {Id Seed : Type} {n : ℕ} [NeZero n] [Finite Id] [Fintype Seed] [Nonempty Seed]
    (cfg : History.Policy Id n) (a : History.Producer Id Seed n)
    (setup : W24.SetupVector) (stream : W24.Lazy.StreamFees) (fees : W24.SolverFees)
    (pin : Factored.Small.Sealed.Pinned setup) :
    let r := cfg.config.registry
    let p := History.reduction cfg a
    (∀ i j, Starstream.AtSetup.kernelSuccess r (p i) (budget n stream) fees setup j ≤ 1 / 2 ^ 23) →
    (∀ i, Starstream.AtSetup.game r (p i) (budget n stream) setup (Starstream.HasHit r) ≤ 1 / 2 ^ 19) →
    History.Global.game cfg.registry p stream setup (History.Global.StateWin cfg.registry) ≤ 1 / 2 ^ 13 →
    History.Global.game cfg.registry p stream setup (History.Global.ChainWin cfg.registry) ≤ 1 / 2 ^ 13 →
    History.Global.game cfg.registry p stream setup (History.Global.RoundWin cfg.registry) ≤ 1 / 2 ^ 13 →
    (History.falseAcceptance cfg a setup ≤ History.missedRecovery cfg a setup ∧
      History.missedRecovery cfg a setup ≤ Starstream.HistoryLoss.ceiling n ∧
      History.missedRecovery cfg a setup < 1 / 2 ^ 10 ∧ History.falseAcceptance cfg a setup < 1 / 2 ^ 10) ∧
    (∀ i coins, (Starstream.reporter r (p i) (budget n stream) setup coins).cost ≤ time n stream) ∧
    (∀ i j matrix coins, (Starstream.solver r (p i) (budget n stream) fees j matrix coins).cost ≤
      fees.embed j + 1 + (fees.report j + 1 + time n stream)) ∧
    ∀ coins, (History.Global.reporter cfg.registry p stream setup coins).cost ≤ W24.HistoryObserver.time stream n :=
  History.work_factor pin cfg a stream fees

/-- DR-042 with the measured Small layout and the registered WASM and
interleaving segment caps. -/
theorem small_history_ten {Id Seed : Type} {n : ℕ} [Nonempty Id] [NeZero n] [Finite Id]
    [Fintype Seed] [Nonempty Seed] (data : History.Small Id n) (a : History.Producer Id Seed n)
    (setup : W24.SetupVector) (stream : W24.Lazy.StreamFees) (fees : W24.SolverFees)
    (pin : Factored.Small.Sealed.Pinned setup) :
    let cfg := data.policy
    let r := cfg.config.registry
    let p := History.reduction cfg a
    (∀ i j, Starstream.AtSetup.kernelSuccess r (p i) (budget n stream) fees setup j ≤ 1 / 2 ^ 23) →
    (∀ i, Starstream.AtSetup.game r (p i) (budget n stream) setup (Starstream.HasHit r) ≤ 1 / 2 ^ 19) →
    History.Global.game cfg.registry p stream setup (History.Global.StateWin cfg.registry) ≤ 1 / 2 ^ 13 →
    History.Global.game cfg.registry p stream setup (History.Global.ChainWin cfg.registry) ≤ 1 / 2 ^ 13 →
    History.Global.game cfg.registry p stream setup (History.Global.RoundWin cfg.registry) ≤ 1 / 2 ^ 13 →
    (1 ≤ n ∧ n ≤ 8) ∧
    (∀ seed, (History.run cfg a setup seed).Bound 5567 1039) ∧
    W24.Priced.cap (W24.HistoryCost.index n) ≤ 2093548973739879191834394624 ∧
    W24.HistoryCost.fuel n ≤ 16748391789919033534675156992 ∧
    (History.falseAcceptance cfg a setup ≤ History.missedRecovery cfg a setup ∧
      History.missedRecovery cfg a setup ≤ 1 / 2 ^ 200 + 465 / 2 ^ 20 ∧
      History.missedRecovery cfg a setup < 1 / 2 ^ 10 ∧ History.falseAcceptance cfg a setup < 1 / 2 ^ 10) ∧
    (∀ i coins, (Starstream.reporter r (p i) (budget n stream) setup coins).cost ≤ time n stream) ∧
    (∀ i j matrix coins, (Starstream.solver r (p i) (budget n stream) fees j matrix coins).cost ≤
      fees.embed j + 1 + (fees.report j + 1 + time n stream)) ∧
    ∀ coins, (History.Global.reporter cfg.registry p stream setup coins).cost ≤ W24.HistoryObserver.time stream n :=
  History.Small.measured_ten data a setup stream fees pin

end ProtogaLattice.Claims.AkitaHistory
