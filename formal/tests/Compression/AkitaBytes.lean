import ProtogaLattice.Claims.Compression.AkitaBytes
import tests.Meta.AxiomAudit

/-! # DR-034 and DR-038 bounds against arbitrary digest inputs -/

namespace ProtogaLattice.Tests.AkitaBytes

open ProtogaLattice.Akita.Fresh24
open Starstream.HistoryLoss (budget time)
open Starstream.Work.Bytes (compile play)
open Factored.Small.Ideal.Short (encoding)
open Factored.Small.Ideal (extended extendedTime)
attribute [local instance] Exec.Circuit.fact_nonSquare_v1
attribute [local instance low] Classical.propDecidable
set_option maxRecDepth 16384
set_option synthInstance.maxSize 512
set_option maxHeartbeats 1800000

/-- The Small verifier and prover can query one ideal digest oracle on arbitrary byte strings. -/
def ByteShortTen : Prop :=
  ∀ {Id Seed : Type} [Finite Id] [Fintype Seed] [Nonempty Id] [Nonempty Seed]
    (cfg : Factored.Small.Ideal.Protocol Id) (a : Factored.Small.Ideal.Short.ByteProducer Id Seed)
    (s : W24.SetupVector) (stream : W24.Lazy.StreamFees) (fees : W24.SolverFees),
    Factored.Small.Sealed.Pinned s →
    let r := cfg.registry
    let typed := compile encoding a
    let p := Factored.Small.Ideal.Short.reduction cfg typed
    (∀ i : W24.Index, Starstream.AtSetup.kernelSuccess r p (extended stream) fees s i ≤ 1 / 2 ^ 18) →
    Starstream.AtSetup.game r p (extended stream) s (Compact.lane r) ≤ 1 / 2 ^ 13 →
    Starstream.AtSetup.game r p (extended stream) s (Compact.state r) ≤ 1 / 2 ^ 13 →
    Starstream.AtSetup.game r p (extended stream) s (Compact.chain r) ≤ 1 / 2 ^ 13 →
    Starstream.AtSetup.game r p (extended stream) s (Compact.eta r) ≤ 1 / 2 ^ 13 →
    Factored.Small.Ideal.Short.byteFalseAcceptance cfg a s ≤ Factored.Small.Ideal.Short.missedRecovery cfg typed s ∧
    Factored.Small.Ideal.Short.missedRecovery cfg typed s ≤ 1 / 2 ^ 200 + 189 / 2 ^ 18 ∧
    Factored.Small.Ideal.Short.byteFalseAcceptance cfg a s < 1 / 2 ^ 10 ∧
    (∀ coins, (Starstream.reporter r p (extended stream) s coins).cost ≤ extendedTime stream) ∧
    ∀ i matrix coins, (Starstream.solver r p (extended stream) fees i matrix coins).cost ≤
      fees.embed i + 1 + (fees.report i + 1 + extendedTime stream)

theorem byteShortTen : ByteShortTen := @Claims.AkitaBytes.byte_short_ten

/-- The five-piece verifier shares its byte-string digest oracle with the adaptive prover. -/
def ByteLinkedTen : Prop :=
  ∀ {Id Seed : Type} [Finite Id] [Fintype Seed] [Nonempty Id] [Nonempty Seed]
    (cfg : Pieces.V2.Linked.Verifier.Protocol Id) (a : Pieces.V2.Linked.Verifier.ByteProducer Id Seed)
    (s : W24.SetupVector) (stream : W24.Lazy.StreamFees) (fees : W24.SolverFees),
    Factored.Small.Sealed.Pinned s →
    let r := cfg.registry
    let typed := compile encoding a
    let p := Pieces.V2.Linked.Verifier.reduction cfg typed
    (∀ i : W24.Index, Starstream.AtSetup.kernelSuccess r p (extended stream) fees s i ≤ 1 / 2 ^ 18) →
    Starstream.AtSetup.game r p (extended stream) s (Pieces.V2.lane r) ≤ 1 / 2 ^ 13 →
    Starstream.AtSetup.game r p (extended stream) s (Pieces.V2.state r) ≤ 1 / 2 ^ 13 →
    Starstream.AtSetup.game r p (extended stream) s (Pieces.V2.chain r) ≤ 1 / 2 ^ 13 →
    Starstream.AtSetup.game r p (extended stream) s (Pieces.V2.eta r) ≤ 1 / 2 ^ 13 →
    Pieces.V2.Linked.Verifier.byteFalseAcceptance cfg a s ≤ Pieces.V2.Linked.Verifier.missedRecovery cfg typed s ∧
    Pieces.V2.Linked.Verifier.missedRecovery cfg typed s ≤ 1 / 2 ^ 200 + 189 / 2 ^ 18 ∧
    Pieces.V2.Linked.Verifier.byteFalseAcceptance cfg a s < 1 / 2 ^ 10 ∧
    (∀ coins, (Starstream.reporter r p (extended stream) s coins).cost ≤ extendedTime stream) ∧
    ∀ i matrix coins, (Starstream.solver r p (extended stream) fees i matrix coins).cost ≤
      fees.embed i + 1 + (fees.report i + 1 + extendedTime stream)

theorem byteLinkedTen : ByteLinkedTen := @Claims.AkitaBytes.byte_linked_ten

/-- The Small history uses one shared byte oracle, one ledger and at most eight packets. -/
def ByteHistoryTen : Prop :=
  ∀ {Id Seed : Type} {n : ℕ} [Nonempty Id] [NeZero n] [Finite Id]
    [Fintype Seed] [Nonempty Seed] (data : History.Small Id n) (a : History.ByteProducer Id Seed n)
    (setup : W24.SetupVector) (stream : W24.Lazy.StreamFees) (fees : W24.SolverFees),
    Factored.Small.Sealed.Pinned setup →
    let cfg := data.policy
    let typed := compile encoding a
    let r := cfg.config.registry
    let p := History.reduction cfg typed
    (∀ i j, Starstream.AtSetup.kernelSuccess r (p i) (budget n stream) fees setup j ≤ 1 / 2 ^ 23) →
    (∀ i, Starstream.AtSetup.game r (p i) (budget n stream) setup (Starstream.HasHit r) ≤ 1 / 2 ^ 19) →
    History.Global.game cfg.registry p stream setup (History.Global.StateWin cfg.registry) ≤ 1 / 2 ^ 13 →
    History.Global.game cfg.registry p stream setup (History.Global.ChainWin cfg.registry) ≤ 1 / 2 ^ 13 →
    History.Global.game cfg.registry p stream setup (History.Global.RoundWin cfg.registry) ≤ 1 / 2 ^ 13 →
    (1 ≤ n ∧ n ≤ 8) ∧
    (∀ seed fs hash, let l := a.ledger setup seed
      l.preparation + l.retainedInput + l.advice +
        ((play encoding a (History.verifyBundle cfg) setup seed).trace fs hash).length + l.onlineOther < 5584) ∧
    W24.Priced.cap (W24.HistoryCost.index n) ≤ 2093548973739879191834394624 ∧
    W24.HistoryCost.fuel n ≤ 16748391789919033534675156992 ∧
    (History.byteFalseAcceptance cfg a setup ≤ History.missedRecovery cfg typed setup ∧
      History.missedRecovery cfg typed setup ≤ 1 / 2 ^ 200 + 465 / 2 ^ 20 ∧
      History.missedRecovery cfg typed setup < 1 / 2 ^ 10 ∧ History.byteFalseAcceptance cfg a setup < 1 / 2 ^ 10) ∧
    (∀ i coins, (Starstream.reporter r (p i) (budget n stream) setup coins).cost ≤ time n stream) ∧
    (∀ i j matrix coins, (Starstream.solver r (p i) (budget n stream) fees j matrix coins).cost ≤
      fees.embed j + 1 + (fees.report j + 1 + time n stream)) ∧
    ∀ coins, (History.Global.reporter cfg.registry p stream setup coins).cost ≤ W24.HistoryObserver.time stream n

theorem byteHistoryTen : ByteHistoryTen := @Claims.AkitaBytes.byte_history_ten

#audit_axioms ProtogaLattice.Tests.AkitaBytes.byteShortTen
#audit_axioms ProtogaLattice.Akita.Fresh24.Factored.Small.Ideal.Short.byte_counts
#audit_axioms ProtogaLattice.Akita.Fresh24.Factored.Small.Ideal.Short.byte_count_exact
#audit_axioms ProtogaLattice.Akita.Fresh24.Factored.Small.Ideal.Short.byte_bad_iff
#audit_axioms ProtogaLattice.Akita.Fresh24.Factored.Small.Ideal.Short.byte_eq
#audit_axioms ProtogaLattice.Tests.AkitaBytes.byteLinkedTen
#audit_axioms ProtogaLattice.Akita.Fresh24.Pieces.V2.Linked.Verifier.byte_counts
#audit_axioms ProtogaLattice.Akita.Fresh24.Pieces.V2.Linked.Verifier.byte_count_exact
#audit_axioms ProtogaLattice.Akita.Fresh24.Pieces.V2.Linked.Verifier.byte_bad_iff
#audit_axioms ProtogaLattice.Akita.Fresh24.Pieces.V2.Linked.Verifier.byte_eq
#audit_axioms ProtogaLattice.Tests.AkitaBytes.byteHistoryTen
#audit_axioms ProtogaLattice.Akita.Fresh24.History.byte_counts
#audit_axioms ProtogaLattice.Akita.Fresh24.History.byte_count_exact
#audit_axioms ProtogaLattice.Akita.Fresh24.History.byte_bad_iff
#audit_axioms ProtogaLattice.Akita.Fresh24.History.byte_eq
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Digest.ByteOracle.simulation
#audit_axioms ProtogaLattice.Akita.Fresh24.Factored.Small.Ideal.Short.encodeInput_injective
#audit_axioms ProtogaLattice.Akita.Fresh24.Starstream.Work.Bytes.score_eq

end ProtogaLattice.Tests.AkitaBytes
