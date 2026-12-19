import W24ByteHistory
import W24HistorySmall

set_option autoImplicit false
set_option maxRecDepth 16384
set_option maxHeartbeats 1200000
set_option synthInstance.maxSize 512

namespace ProtogaLattice.Akita.Fresh24.History.Small

open ProtogaLattice.Exec
open Factored.Small.Ideal.Short (encoding)
open Starstream.HistoryLoss (budget time)
open Starstream.Work.Bytes (compile play)
attribute [local instance] Circuit.fact_nonSquare_v1
attribute [local instance low] Classical.propDecidable

noncomputable section

variable {Id Seed : Type} {n : ℕ} [Nonempty Id] (data : Small Id n)
  (a : ByteProducer Id Seed n) (setup : W24.SetupVector)

theorem byte_ten [NeZero n] [Finite Id] [Fintype Seed] [Nonempty Seed]
    (stream : W24.Lazy.StreamFees) (fees : W24.SolverFees)
    (pin : Factored.Small.Sealed.Pinned setup) :
    let cfg := data.policy
    let typed := compile encoding a
    let r := cfg.config.registry
    let p := reduction cfg typed
    (∀ i j, Starstream.AtSetup.kernelSuccess r (p i) (budget n stream) fees setup j ≤ 1 / 2 ^ 23) →
    (∀ i, Starstream.AtSetup.game r (p i) (budget n stream) setup (Starstream.HasHit r) ≤ 1 / 2 ^ 19) →
    Global.game cfg.registry p stream setup (Global.StateWin cfg.registry) ≤ 1 / 2 ^ 13 →
    Global.game cfg.registry p stream setup (Global.ChainWin cfg.registry) ≤ 1 / 2 ^ 13 →
    Global.game cfg.registry p stream setup (Global.RoundWin cfg.registry) ≤ 1 / 2 ^ 13 →
    (1 ≤ n ∧ n ≤ 8) ∧
    (∀ seed fs hash, let l := a.ledger setup seed
      l.preparation + l.retainedInput + l.advice +
        ((play encoding a (verifyBundle cfg) setup seed).trace fs hash).length + l.onlineOther < 5584) ∧
    W24.Priced.cap (W24.HistoryCost.index n) ≤ 2093548973739879191834394624 ∧
    W24.HistoryCost.fuel n ≤ 16748391789919033534675156992 ∧
    (byteFalseAcceptance cfg a setup ≤ missedRecovery cfg typed setup ∧
      missedRecovery cfg typed setup ≤ 1 / 2 ^ 200 + 465 / 2 ^ 20 ∧
      missedRecovery cfg typed setup < 1 / 2 ^ 10 ∧ byteFalseAcceptance cfg a setup < 1 / 2 ^ 10) ∧
    (∀ i coins, (Starstream.reporter r (p i) (budget n stream) setup coins).cost ≤ time n stream) ∧
    (∀ i j matrix coins, (Starstream.solver r (p i) (budget n stream) fees j matrix coins).cost ≤
      fees.embed j + 1 + (fees.report j + 1 + time n stream)) ∧
    ∀ coins, (Global.reporter cfg.registry p stream setup coins).cost ≤ W24.HistoryObserver.time stream n := by
  intro cfg typed r p msis lane state chain round
  obtain ⟨lengths, _, requests, fuel, bound, costs⟩ :=
    measured_ten data typed setup stream fees pin msis lane state chain round
  rw [byte_eq]
  refine ⟨lengths, ?_, requests, fuel, bound, costs⟩
  intro seed fs hash
  exact lt_of_lt_of_le (byte_counts cfg a setup seed fs hash) (by omega)

end
end ProtogaLattice.Akita.Fresh24.History.Small

#audit_axioms ProtogaLattice.Akita.Fresh24.History.Small.byte_ten
