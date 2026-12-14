import W24CreateRecovery

/-! # Akita opening recovery for Starstream create under DR-034 and DR-042 -/

namespace ProtogaLattice.Akita.Fresh24.Transaction

set_option autoImplicit false
open Starstream.HistoryLoss (budget time)
open Starstream.Work.Bytes (compile play)
open Factored.Small.Ideal.Short (encoding)
open Factored.Small.Ideal (extended extendedTime)
attribute [local instance] Exec.Circuit.fact_nonSquare_v1
attribute [local instance low] Classical.propDecidable
set_option maxRecDepth 16384
set_option synthInstance.maxSize 512
set_option maxHeartbeats 700000

/-- One kind-17 proof. The same recovered table must open the commitment and execute the registered create. -/
theorem small_ten {Id Seed : Type} [Finite Id] [Fintype Seed] [Nonempty Id] [Nonempty Seed]
    (tx : Id → Create)
    (cfg : Factored.Small.Ideal.Protocol Id) (a : Factored.Small.Ideal.Short.ByteProducer Id Seed)
    (s : W24.SetupVector) (stream : W24.Lazy.StreamFees) (fees : W24.SolverFees)
    (pin : Factored.Small.Sealed.Pinned s) :
    let r := cfg.registry
    let typed := compile encoding a
    let p := Factored.Small.Ideal.Short.reduction cfg typed
    (∀ i : W24.Index, Starstream.AtSetup.kernelSuccess r p (extended stream) fees s i ≤ 1 / 2 ^ 18) →
    Starstream.AtSetup.game r p (extended stream) s (Compact.lane r) ≤ 1 / 2 ^ 13 →
    Starstream.AtSetup.game r p (extended stream) s (Compact.state r) ≤ 1 / 2 ^ 13 →
    Starstream.AtSetup.game r p (extended stream) s (Compact.chain r) ≤ 1 / 2 ^ 13 →
    Starstream.AtSetup.game r p (extended stream) s (Compact.eta r) ≤ 1 / 2 ^ 13 →
    (∀ seed fs hash, let l := a.ledger s seed
      l.preparation + l.retainedInput + l.advice +
        ((play encoding a (Factored.Small.Ideal.Short.verify cfg) s seed).trace fs hash).length + l.onlineOther < 66106) ∧
    W24.Priced.cap (extended stream).queries = 4219544172187962375958298624 ∧
    Small.falseAcceptance tx cfg a s ≤ Small.missedOpening tx cfg typed s ∧
    Small.missedOpening tx cfg typed s ≤ 1 / 2 ^ 200 + 189 / 2 ^ 18 ∧
    Small.missedOpening tx cfg typed s < 1 / 2 ^ 10 ∧
    Small.falseAcceptance tx cfg a s < 1 / 2 ^ 10 ∧
    (∀ coins, (Starstream.reporter r p (extended stream) s coins).cost ≤ extendedTime stream) ∧
    ∀ i matrix coins, (Starstream.solver r p (extended stream) fees i matrix coins).cost ≤
      fees.embed i + 1 + (fees.report i + 1 + extendedTime stream) := by
  intro r typed p msis lane state chain round
  obtain ⟨_, error, _, costs⟩ := Factored.Small.Ideal.Short.byte_ten cfg a s stream fees pin msis lane state chain round
  obtain ⟨covered, subset⟩ := Small.extraction tx cfg s a
  have risk := subset.trans error
  have ten := lt_of_le_of_lt risk (show (1 : ℝ) / 2 ^ 200 + 189 / 2 ^ 18 < 1 / 2 ^ 10 by norm_num)
  exact ⟨Factored.Small.Ideal.Short.byte_counts cfg a s, (Factored.Small.Ideal.extendedCap stream).1,
    covered, risk, ten, lt_of_le_of_lt covered ten, costs⟩

/-- One kind-17 proof. The recovered table must execute both linked WASM pairs and interleaving. -/
theorem linked_ten {Id Seed : Type} [Finite Id] [Fintype Seed] [Nonempty Id] [Nonempty Seed]
    (tx : Id → Create)
    (cfg : Pieces.V2.Linked.Verifier.Protocol Id) (a : Pieces.V2.Linked.Verifier.ByteProducer Id Seed)
    (s : W24.SetupVector) (stream : W24.Lazy.StreamFees) (fees : W24.SolverFees)
    (pin : Factored.Small.Sealed.Pinned s) :
    let r := cfg.registry
    let typed := compile encoding a
    let p := Pieces.V2.Linked.Verifier.reduction cfg typed
    (∀ i : W24.Index, Starstream.AtSetup.kernelSuccess r p (extended stream) fees s i ≤ 1 / 2 ^ 18) →
    Starstream.AtSetup.game r p (extended stream) s (Pieces.V2.lane r) ≤ 1 / 2 ^ 13 →
    Starstream.AtSetup.game r p (extended stream) s (Pieces.V2.state r) ≤ 1 / 2 ^ 13 →
    Starstream.AtSetup.game r p (extended stream) s (Pieces.V2.chain r) ≤ 1 / 2 ^ 13 →
    Starstream.AtSetup.game r p (extended stream) s (Pieces.V2.eta r) ≤ 1 / 2 ^ 13 →
    (∀ seed fs hash, let l := a.ledger s seed
      l.preparation + l.retainedInput + l.advice +
        ((play encoding a (Pieces.V2.Linked.Verifier.verify cfg) s seed).trace fs hash).length + l.onlineOther < 66106) ∧
    W24.Priced.cap (extended stream).queries = 4219544172187962375958298624 ∧
    Linked.falseAcceptance tx cfg a s ≤ Linked.missedOpening tx cfg typed s ∧
    Linked.missedOpening tx cfg typed s ≤ 1 / 2 ^ 200 + 189 / 2 ^ 18 ∧
    Linked.missedOpening tx cfg typed s < 1 / 2 ^ 10 ∧
    Linked.falseAcceptance tx cfg a s < 1 / 2 ^ 10 ∧
    (∀ coins, (Starstream.reporter r p (extended stream) s coins).cost ≤ extendedTime stream) ∧
    ∀ i matrix coins, (Starstream.solver r p (extended stream) fees i matrix coins).cost ≤
      fees.embed i + 1 + (fees.report i + 1 + extendedTime stream) := by
  intro r typed p msis lane state chain round
  obtain ⟨_, error, _, costs⟩ := Pieces.V2.Linked.Verifier.byte_ten cfg a s stream fees pin msis lane state chain round
  obtain ⟨covered, subset⟩ := Linked.extraction tx cfg s a
  have risk := subset.trans error
  have ten := lt_of_le_of_lt risk (show (1 : ℝ) / 2 ^ 200 + 189 / 2 ^ 18 < 1 / 2 ^ 10 by norm_num)
  exact ⟨Pieces.V2.Linked.Verifier.byte_counts cfg a s, (Factored.Small.Ideal.extendedCap stream).1,
    covered, risk, ten, lt_of_le_of_lt covered ten, costs⟩

/-- One to eight kind-17 proofs. Their original openings must jointly execute a single registered create. -/
theorem history_ten {Id Seed : Type} {n : ℕ} [Nonempty Id] [NeZero n] [Finite Id]
    [Fintype Seed] [Nonempty Seed]
    (tx : Id → Create) (data : History.Small Id n) (a : History.ByteProducer Id Seed n)
    (setup : W24.SetupVector) (stream : W24.Lazy.StreamFees) (fees : W24.SolverFees)
    (pin : Factored.Small.Sealed.Pinned setup) :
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
    Multi.falseAcceptance tx cfg a setup ≤ Multi.missedOpening tx cfg typed setup ∧
    Multi.missedOpening tx cfg typed setup ≤ 1 / 2 ^ 200 + 465 / 2 ^ 20 ∧
    Multi.missedOpening tx cfg typed setup < 1 / 2 ^ 10 ∧
    Multi.falseAcceptance tx cfg a setup < 1 / 2 ^ 10 ∧
    (∀ i coins, (Starstream.reporter r (p i) (budget n stream) setup coins).cost ≤ time n stream) ∧
    (∀ i j matrix coins, (Starstream.solver r (p i) (budget n stream) fees j matrix coins).cost ≤
      fees.embed j + 1 + (fees.report j + 1 + time n stream)) ∧
    ∀ coins, (History.Global.reporter cfg.registry p stream setup coins).cost ≤ W24.HistoryObserver.time stream n := by
  intro cfg typed r p msis lane state chain round
  obtain ⟨lengths, calls, cap, fuel, ⟨_, error, strict, _⟩, costs⟩ :=
    History.Small.byte_ten data a setup stream fees pin msis lane state chain round
  obtain ⟨covered, subset⟩ := Multi.extraction tx cfg setup a
  have ten := lt_of_le_of_lt subset strict
  exact ⟨lengths, calls, cap, fuel, covered, subset.trans error, ten, lt_of_le_of_lt covered ten, costs⟩

end ProtogaLattice.Akita.Fresh24.Transaction

#audit_axioms ProtogaLattice.Akita.Fresh24.Transaction.small_ten
#audit_axioms ProtogaLattice.Akita.Fresh24.Transaction.linked_ten
#audit_axioms ProtogaLattice.Akita.Fresh24.Transaction.history_ten
