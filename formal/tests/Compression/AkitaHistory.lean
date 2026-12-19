import W24HistorySupport
import W24HistoryDigest
import ProtogaLattice.Claims.Compression.AkitaHistory
import tests.Meta.AxiomAudit

/-! # DR-042 history bounds and proof audits -/

namespace ProtogaLattice.Tests.AkitaHistory

open ProtogaLattice.Akita.Fresh24
open Starstream.HistoryLoss (budget time)
attribute [local instance] Exec.Circuit.fact_nonSquare_v1
attribute [local instance low] Classical.propDecidable
set_option maxRecDepth 16384
set_option synthInstance.maxSize 512
set_option maxHeartbeats 1300000

/-- The kind-17 packets in a nonempty bundle must open the registered coordinator, UTXO and
interleaving histories with aligned memory carries. -/
def HistoryTen : Prop :=
  ∀ {Id Seed : Type} {n : ℕ} [NeZero n] [Finite Id] [Fintype Seed] [Nonempty Seed]
    (cfg : History.Policy Id n) (a : History.Producer Id Seed n)
    (setup : W24.SetupVector) (stream : W24.Lazy.StreamFees) (fees : W24.SolverFees),
    Factored.Small.Sealed.Pinned setup →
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
    ∀ coins, (History.Global.reporter cfg.registry p stream setup coins).cost ≤ W24.HistoryObserver.time stream n

theorem historyTen : HistoryTen := @Claims.AkitaHistory.history_ten

/-- A registered Small history has one to eight packets and a single
query budget for its adaptive prover. -/
def SmallHistoryTen : Prop :=
  ∀ {Id Seed : Type} {n : ℕ} [Nonempty Id] [NeZero n] [Finite Id]
    [Fintype Seed] [Nonempty Seed] (data : History.Small Id n) (a : History.Producer Id Seed n)
    (setup : W24.SetupVector) (stream : W24.Lazy.StreamFees) (fees : W24.SolverFees),
    Factored.Small.Sealed.Pinned setup →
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
    ∀ coins, (History.Global.reporter cfg.registry p stream setup coins).cost ≤ W24.HistoryObserver.time stream n

theorem smallHistoryTen : SmallHistoryTen := @Claims.AkitaHistory.small_history_ten

#audit_axioms ProtogaLattice.Tests.AkitaHistory.smallHistoryTen
#audit_axioms ProtogaLattice.Akita.Fresh24.History.Template.wire_iff
#audit_axioms ProtogaLattice.Akita.Fresh24.History.Template.boundaries
#audit_axioms ProtogaLattice.Akita.Fresh24.History.Small.contents
#audit_axioms ProtogaLattice.Akita.Fresh24.Starstream.Work.Producer.ofTraces_exact
#audit_axioms ProtogaLattice.Tests.AkitaHistory.historyTen
#audit_axioms ProtogaLattice.Akita.Fresh24.Starstream.AtSetup.kernel_uniform
#audit_axioms ProtogaLattice.Akita.Fresh24.History.check_sha_iff
#audit_axioms ProtogaLattice.Akita.Fresh24.History.acceptance_pos
#audit_axioms ProtogaLattice.Akita.Fresh24.History.Registered.carry
#audit_axioms ProtogaLattice.Akita.Fresh24.History.Registered.attests
#audit_axioms ProtogaLattice.Akita.Fresh24.History.classification
#audit_axioms ProtogaLattice.Akita.Fresh24.Starstream.Work.Producer.charged
#audit_axioms ProtogaLattice.Akita.Fresh24.W24.HistoryCost.one
#audit_axioms ProtogaLattice.Akita.Fresh24.W24.HistoryCost.small
#audit_axioms ProtogaLattice.Akita.Fresh24.W24.HistoryCost.full

end ProtogaLattice.Tests.AkitaHistory
