import ProtogaLattice.Claims.Compression.AkitaCreate
import W24CreatePrivateLayout
import W24MediumPrivateLayout
import W24ReadingSupport
import tests.Meta.AxiomAudit

/-! # Starstream create at the original W24 commitment -/

namespace ProtogaLattice.Tests.AkitaCreate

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

open Factored.Small.Ideal (submittedQueries work_prices query_room)

open NightstreamFPrime.Spec.Compression.Akita.Replay in
theorem registeredQueryRoom (stream : W24.Lazy.StreamFees) :
    let prices := ((Registered.ops.toList.flatMap Op.bits).map (fun g => 2 ^ g)).sum
    prices = 6856 ∧ 75 + 9 * prices + 2 ≤ 65535 ∧
      (extended stream).queries = 66103 ∧ (extended stream).queries ≤ 2 ^ 21 := by
  dsimp only
  rw [work_prices Registered.scripted]
  exact ⟨rfl, query_room stream⟩

theorem preserveProducer {Seed K R D A : Type} (p : Starstream.Work.Producer Seed K R ByteArray D A) :
    let wider := p.widen (by decide : 1023 ≤ submittedQueries)
    wider.run = p.run ∧ wider.ledger = p.ledger := p.widen_exact _

#audit_axioms ProtogaLattice.Tests.AkitaCreate.registeredQueryRoom
#audit_axioms ProtogaLattice.Tests.AkitaCreate.preserveProducer

/-- One kind-17 proof. The same recovered table must open the commitment and execute the registered create. -/
def CreateSmallTen : Prop :=
  ∀ {Id Seed : Type} [Finite Id] [Fintype Seed] [Nonempty Id] [Nonempty Seed]
    (tx : Id → Transaction.Create) (cfg : Factored.Small.Ideal.Protocol Id) (a : Factored.Small.Ideal.Short.ByteProducer Id Seed)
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
    (∀ seed fs hash, let l := a.ledger s seed
      l.preparation + l.retainedInput + l.advice +
        ((play encoding a (Factored.Small.Ideal.Short.verify cfg) s seed).trace fs hash).length + l.onlineOther < 66106) ∧
    W24.Priced.cap (extended stream).queries = 4219544172187962375958298624 ∧
    Transaction.Small.falseAcceptance tx cfg a s ≤ Transaction.Small.missedOpening tx cfg typed s ∧
    Transaction.Small.missedOpening tx cfg typed s ≤ 1 / 2 ^ 200 + 189 / 2 ^ 18 ∧
    Transaction.Small.missedOpening tx cfg typed s < 1 / 2 ^ 10 ∧
    Transaction.Small.falseAcceptance tx cfg a s < 1 / 2 ^ 10 ∧
    (∀ coins, (Starstream.reporter r p (extended stream) s coins).cost ≤ extendedTime stream) ∧
    ∀ i matrix coins, (Starstream.solver r p (extended stream) fees i matrix coins).cost ≤
      fees.embed i + 1 + (fees.report i + 1 + extendedTime stream)

theorem createSmallTen : CreateSmallTen := @Claims.AkitaCreate.create_small_ten

/-- One kind-17 proof. The recovered table must execute both linked WASM pairs and interleaving. -/
def CreateLinkedTen : Prop :=
  ∀ {Id Seed : Type} [Finite Id] [Fintype Seed] [Nonempty Id] [Nonempty Seed]
    (tx : Id → Transaction.Create) (cfg : Pieces.V2.Linked.Verifier.Protocol Id) (a : Pieces.V2.Linked.Verifier.ByteProducer Id Seed)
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
    (∀ seed fs hash, let l := a.ledger s seed
      l.preparation + l.retainedInput + l.advice +
        ((play encoding a (Pieces.V2.Linked.Verifier.verify cfg) s seed).trace fs hash).length + l.onlineOther < 66106) ∧
    W24.Priced.cap (extended stream).queries = 4219544172187962375958298624 ∧
    Transaction.Linked.falseAcceptance tx cfg a s ≤ Transaction.Linked.missedOpening tx cfg typed s ∧
    Transaction.Linked.missedOpening tx cfg typed s ≤ 1 / 2 ^ 200 + 189 / 2 ^ 18 ∧
    Transaction.Linked.missedOpening tx cfg typed s < 1 / 2 ^ 10 ∧
    Transaction.Linked.falseAcceptance tx cfg a s < 1 / 2 ^ 10 ∧
    (∀ coins, (Starstream.reporter r p (extended stream) s coins).cost ≤ extendedTime stream) ∧
    ∀ i matrix coins, (Starstream.solver r p (extended stream) fees i matrix coins).cost ≤
      fees.embed i + 1 + (fees.report i + 1 + extendedTime stream)

theorem createLinkedTen : CreateLinkedTen := @Claims.AkitaCreate.create_linked_ten

/-- One to eight kind-17 proofs. Their original openings must jointly execute a single registered create. -/
def CreateHistoryTen : Prop :=
  ∀ {Id Seed : Type} {n : ℕ} [Nonempty Id] [NeZero n] [Finite Id]
    [Fintype Seed] [Nonempty Seed]
    (tx : Id → Transaction.Create) (data : History.Small Id n) (a : History.ByteProducer Id Seed n)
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
    Transaction.Multi.falseAcceptance tx cfg a setup ≤ Transaction.Multi.missedOpening tx cfg typed setup ∧
    Transaction.Multi.missedOpening tx cfg typed setup ≤ 1 / 2 ^ 200 + 465 / 2 ^ 20 ∧
    Transaction.Multi.missedOpening tx cfg typed setup < 1 / 2 ^ 10 ∧
    Transaction.Multi.falseAcceptance tx cfg a setup < 1 / 2 ^ 10 ∧
    (∀ i coins, (Starstream.reporter r (p i) (budget n stream) setup coins).cost ≤ time n stream) ∧
    (∀ i j matrix coins, (Starstream.solver r (p i) (budget n stream) fees j matrix coins).cost ≤
      fees.embed j + 1 + (fees.report j + 1 + time n stream)) ∧
    ∀ coins, (History.Global.reporter cfg.registry p stream setup coins).cost ≤ W24.HistoryObserver.time stream n

theorem createHistoryTen : CreateHistoryTen := @Claims.AkitaCreate.create_history_ten

#audit_axioms ProtogaLattice.Tests.AkitaCreate.createSmallTen
#audit_axioms ProtogaLattice.Akita.Fresh24.Transaction.Small.event_iff
#audit_axioms ProtogaLattice.Akita.Fresh24.Transaction.Small.recovered_iff
#audit_axioms ProtogaLattice.Akita.Fresh24.Transaction.Small.executed_of_opened
#audit_axioms ProtogaLattice.Akita.Fresh24.Transaction.Small.extraction
#audit_axioms ProtogaLattice.Tests.AkitaCreate.createLinkedTen
#audit_axioms ProtogaLattice.Akita.Fresh24.Transaction.Linked.event_iff
#audit_axioms ProtogaLattice.Akita.Fresh24.Transaction.Linked.recovered_iff
#audit_axioms ProtogaLattice.Akita.Fresh24.Transaction.Linked.executed_of_opened
#audit_axioms ProtogaLattice.Akita.Fresh24.Transaction.Linked.extraction
#audit_axioms ProtogaLattice.Tests.AkitaCreate.createHistoryTen
#audit_axioms ProtogaLattice.Akita.Fresh24.Transaction.Multi.event_iff
#audit_axioms ProtogaLattice.Akita.Fresh24.Transaction.Multi.recovered_iff
#audit_axioms ProtogaLattice.Akita.Fresh24.Transaction.Multi.executed_of_opened
#audit_axioms ProtogaLattice.Akita.Fresh24.Transaction.Multi.extraction

open Factored.Small.Ideal
open Transaction.Wire

/-- DR-034 Small submitted create, Akita Theorem 10.45 and Lemma 10.47.
The prover chooses the entire submission. The ledger authenticates programs,
starts and the expected create before the two ideal tables are sampled. -/
def SubmittedTen : Prop :=
  ∀ {l : Ledger} {Seed : Type} [Fintype Seed] [Nonempty Seed]
    (r : Registration l) (a : Producer l Seed)
    (s : W24.SetupVector) (stream : W24.Lazy.StreamFees) (fees : W24.SolverFees),
    Factored.Small.Sealed.Pinned s →
    letI : Nonempty (Entry l) := ⟨r.ready.fallback⟩
    let reg := r.protocol.registry
    let typed := compile Short.encoding (adapt r a)
    let p := Short.reduction r.protocol typed
    let miss := Transaction.Small.missedOpening (fun _ => l.tx) r.protocol typed s
    (∀ i : W24.Index, Starstream.AtSetup.kernelSuccess reg p (extended stream) fees s i ≤ 1 / 2 ^ 18) →
    Starstream.AtSetup.game reg p (extended stream) s (Compact.lane reg) ≤ 1 / 2 ^ 13 →
    Starstream.AtSetup.game reg p (extended stream) s (Compact.state reg) ≤ 1 / 2 ^ 13 →
    Starstream.AtSetup.game reg p (extended stream) s (Compact.chain reg) ≤ 1 / 2 ^ 13 →
    Starstream.AtSetup.game reg p (extended stream) s (Compact.eta reg) ≤ 1 / 2 ^ 13 →
    (∀ seed fs hash,
      Transaction.Small.BadCreate (fun _ => l.tx) r.protocol ((play Short.encoding a (verify r) s seed).eval fs hash) ↔
        Forgery r ((a.run s seed).eval fs hash) fs hash) ∧
    (∀ seed fs hash, let c := a.ledger s seed
      c.preparation + c.retainedInput + c.advice +
        ((play Short.encoding a (verify r) s seed).trace fs hash).length + c.onlineOther < 66106) ∧
    W24.Priced.cap (extended stream).queries = 4219544172187962375958298624 ∧
    falseAcceptance r a s ≤ miss ∧
    miss ≤ 1 / 2 ^ 200 + 189 / 2 ^ 18 ∧
    miss < 1 / 2 ^ 10 ∧
    falseAcceptance r a s < 1 / 2 ^ 10 ∧
    (∀ coins, (Starstream.reporter reg p (extended stream) s coins).cost ≤ extendedTime stream) ∧
    ∀ i matrix coins, (Starstream.solver reg p (extended stream) fees i matrix coins).cost ≤
      fees.embed i + 1 + (fees.report i + 1 + extendedTime stream)

theorem submittedTen : SubmittedTen := @Claims.AkitaCreate.submitted_ten

#audit_axioms ProtogaLattice.Tests.AkitaCreate.submittedTen
#audit_axioms ProtogaLattice.Akita.Fresh24.Transaction.Wire.decode_some_iff
#audit_axioms ProtogaLattice.Akita.Fresh24.Transaction.Wire.claimsOK_iff
#audit_axioms ProtogaLattice.Akita.Fresh24.Transaction.Wire.proofInputs_iff
#audit_axioms ProtogaLattice.Akita.Fresh24.Transaction.Wire.select_iff
#audit_axioms ProtogaLattice.Akita.Fresh24.Transaction.Wire.Registration.original
#audit_axioms ProtogaLattice.Akita.Fresh24.Transaction.Wire.Registration.header
#audit_axioms ProtogaLattice.Akita.Fresh24.Transaction.Wire.Registration.endpoints_eq
#audit_axioms ProtogaLattice.Akita.Fresh24.Transaction.Wire.checked_iff
#audit_axioms ProtogaLattice.Akita.Fresh24.Transaction.Wire.empty_rejected
#audit_axioms ProtogaLattice.Akita.Fresh24.Transaction.Wire.verify_packet
#audit_axioms ProtogaLattice.Akita.Fresh24.Transaction.Wire.packet_iff
#audit_axioms ProtogaLattice.Akita.Fresh24.Transaction.Wire.original
#audit_axioms ProtogaLattice.Akita.Fresh24.Transaction.Wire.play_eq
#audit_axioms ProtogaLattice.Akita.Fresh24.Transaction.Wire.event_iff
#audit_axioms ProtogaLattice.Akita.Fresh24.Transaction.Wire.queries
#audit_axioms ProtogaLattice.Akita.Fresh24.Transaction.Wire.probability_eq

def MeasuredTen : Prop :=
  ∀ {l : Ledger} {Seed : Type} [Fintype Seed] [Nonempty Seed]
    (base : Registration l) (_measured : base.toPrograms.Measured) (a : Producer l Seed)
    (s : W24.SetupVector) (stream : W24.Lazy.StreamFees) (fees : W24.SolverFees)
    (post : Primitive.Fees),
    Factored.Small.Sealed.Pinned s →
    let r := Native.bindSession base
    letI : Nonempty (Entry l) := ⟨r.ready.fallback⟩
    let reg := r.protocol.registry
    let typed := compile Short.encoding (adapt r a)
    let p := Short.reduction r.protocol typed
    let miss := Transaction.Small.missedOpening (fun _ => l.tx) r.protocol typed s
    (∀ i : W24.Index, Starstream.AtSetup.kernelSuccess reg p (extended stream) fees s i ≤ 1 / 2 ^ 18) →
    Primitive.pairSuccess r post p (extended stream) s ≤ 1 / 2 ^ 13 →
    Primitive.segmentSuccess r post p (extended stream) s ≤ 1 / 2 ^ 13 →
    (∀ seed fs hash,
      Transaction.Small.BadCreate (fun _ => l.tx) r.protocol ((play Short.encoding a (verify r) s seed).eval fs hash) ↔
        Forgery r ((a.run s seed).eval fs hash) fs hash) ∧
    (∀ seed fs hash, let c := a.ledger s seed
      c.preparation + c.retainedInput + c.advice +
        ((play Short.encoding a (verify r) s seed).trace fs hash).length + c.onlineOther < 66106) ∧
    W24.Priced.cap (extended stream).queries = 4219544172187962375958298624 ∧
    falseAcceptance r a s ≤ miss ∧
    miss ≤ 1 / 2 ^ 200 + 125 / 2 ^ 18 ∧
    miss < 1 / 2 ^ 10 ∧
    falseAcceptance r a s < 1 / 2 ^ 10 ∧
    (∀ coins, (Starstream.reporter reg p (extended stream) s coins).cost ≤ extendedTime stream) ∧
    (∀ coins, (Primitive.findPair r post p (extended stream) s coins).cost ≤
      extendedTime stream + post.pair.time) ∧
    (∀ coins, (Primitive.findSegments r post p (extended stream) s coins).cost ≤
      extendedTime stream + post.segmentTime) ∧
    ∀ i matrix coins, (Starstream.solver reg p (extended stream) fees i matrix coins).cost ≤
      fees.embed i + 1 + (fees.report i + 1 + extendedTime stream)

theorem measuredTen : MeasuredTen := @Claims.AkitaCreate.measured_ten

#audit_axioms ProtogaLattice.Tests.AkitaCreate.measuredTen
#audit_axioms ProtogaLattice.Akita.Fresh24.Compact.Collision.solve_iff
#audit_axioms ProtogaLattice.Akita.Fresh24.Round.Target.density
#audit_axioms ProtogaLattice.Akita.Fresh24.Round.Target.reduce
#audit_axioms ProtogaLattice.Akita.Fresh24.Transaction.Wire.Registration.reporter_targets_le_three
#audit_axioms ProtogaLattice.Akita.Fresh24.Transaction.Wire.Primitive.eta_le
#audit_axioms ProtogaLattice.Akita.Fresh24.Transaction.Wire.Primitive.collision_le
#audit_axioms ProtogaLattice.Akita.Fresh24.Transaction.Wire.Native.openingVerdict_iff

#audit_axioms ProtogaLattice.Akita.Fresh24.Transaction.Wire.Primitive.stopped_pair
#audit_axioms ProtogaLattice.Akita.Fresh24.Transaction.Wire.Primitive.stopped_segments
#audit_axioms ProtogaLattice.Akita.Fresh24.Transaction.Wire.Registration.reporter_chain_pairs
#audit_axioms ProtogaLattice.Akita.Fresh24.Transaction.Wire.Primitive.loss

#audit_axioms ProtogaLattice.Akita.Fresh24.Transaction.Wire.Native.accepts_iff
#audit_axioms ProtogaLattice.Akita.Fresh24.Transaction.Wire.Native.Opening.checked_iff
#audit_axioms ProtogaLattice.Akita.Fresh24.Transaction.Wire.Native.accepts_iff_fixed
#audit_axioms ProtogaLattice.Akita.Fresh24.Transaction.Wire.Native.fixed_event
#audit_axioms ProtogaLattice.Akita.Fresh24.Transaction.Wire.Native.fixed_queries
#audit_axioms ProtogaLattice.Akita.Fresh24.Transaction.Wire.Native.fixedSuccess_eq
#audit_axioms ProtogaLattice.Akita.Fresh24.Transaction.Wire.Native.falseCreate_iff

def FamilyTen : Prop :=
  ∀ (s : W24.SetupVector), Factored.Small.Sealed.Pinned s →
  ∀ {l : Ledger} {Seed : Type} [Fintype Seed] [Nonempty Seed]
    (base : Registration l), base.toPrograms.Measured →
    ∀ (a : Producer l Seed) (stream : W24.Lazy.StreamFees) (fees : W24.SolverFees)
      (post : Primitive.Fees),
    let r := Native.bindSession base
    letI : Nonempty (Entry l) := ⟨r.ready.fallback⟩
    let reg := r.protocol.registry
    let typed := compile Short.encoding (adapt r a)
    let p := Short.reduction r.protocol typed
    let miss := Transaction.Small.missedOpening (fun _ => l.tx) r.protocol typed s
    Starstream.AtSetup.familySuccess reg p (extended stream) fees s ≤ 39 / 2 ^ 18 →
    Primitive.pairSuccess r post p (extended stream) s ≤ 1 / 2 ^ 13 →
    Primitive.segmentSuccess r post p (extended stream) s ≤ 1 / 2 ^ 13 →
    forgeryProbability r a s ≤ miss ∧ miss ≤ 1 / 2 ^ 200 + 125 / 2 ^ 18 ∧
    forgeryProbability r a s < 1 / 2 ^ 10 ∧
    (∀ seed fs hash, let c := a.ledger s seed
      c.preparation + c.retainedInput + c.advice +
        ((a.run s seed).trace fs hash).length + c.onlineOther < 65536) ∧
    (∀ seed fs hash, let c := a.ledger s seed
      c.preparation + c.retainedInput + c.advice +
        ((play Short.encoding a (verify r) s seed).trace fs hash).length + c.onlineOther < 66106) ∧
    W24.Priced.cap (extended stream).queries = 4219544172187962375958298624 ∧
    (∀ coins, (Primitive.findPair r post p (extended stream) s coins).cost ≤
      extendedTime stream + post.pair.time) ∧
    (∀ coins, (Primitive.findSegments r post p (extended stream) s coins).cost ≤
      extendedTime stream + post.segmentTime) ∧
    ∀ i matrix coins, (Starstream.solver reg p (extended stream) fees i matrix coins).cost ≤
      fees.embed i + 1 + (fees.report i + 1 + extendedTime stream)

theorem familyTen : FamilyTen := @Claims.AkitaCreate.family_ten

#audit_axioms ProtogaLattice.Tests.AkitaCreate.familyTen
#audit_axioms ProtogaLattice.Akita.Fresh24.Transaction.Wire.forgeryProbability_eq
#audit_axioms ProtogaLattice.Akita.Fresh24.Transaction.Wire.forgery_bound
#audit_axioms ProtogaLattice.Akita.Fresh24.Starstream.AtSetup.familySuccess_eq
#audit_axioms ProtogaLattice.Akita.Fresh24.Starstream.AtSetup.familyHit_iff
#audit_axioms ProtogaLattice.Akita.Fresh24.Transaction.Wire.Native.verify_matrices_iff
#audit_axioms ProtogaLattice.Akita.Fresh24.Transaction.Wire.Native.PrivateCells.matrixCells_eq

def MediumTen : Prop :=
  ∀ (s : W24.SetupVector), Factored.Small.Sealed.Pinned s →
  ∀ {l : Ledger} {Seed : Type} [Fintype Seed] [Nonempty Seed]
    (base : Medium.Registration l), base.Measured →
    ∀ (a : Medium.Producer l Seed) (stream : W24.Lazy.StreamFees) (fees : W24.SolverFees)
      (post : Medium.Primitive.Fees),
    let r := Medium.Native.bindSession base
    letI : Nonempty (Medium.Entry l) := ⟨r.ready.fallback⟩
    let reg := r.protocol.registry
    let typed := compile Short.encoding (Medium.adapt r a)
    let p := Pieces.V2.Linked.Verifier.reduction r.protocol typed
    let miss := Transaction.Linked.missedOpening (fun _ => l.tx) r.protocol typed s
    Starstream.AtSetup.familySuccess reg p (extended stream) fees s ≤ 39 / 2 ^ 18 →
    Medium.Primitive.pairSuccess r post p (extended stream) s ≤ 1 / 2 ^ 13 →
    Medium.Primitive.segmentSuccess r post p (extended stream) s ≤ 1 / 2 ^ 13 →
    Medium.forgeryProbability r a s ≤ miss ∧ miss ≤ 1 / 2 ^ 200 + 125 / 2 ^ 18 ∧
    Medium.forgeryProbability r a s < 1 / 2 ^ 10 ∧
    (∀ seed fs hash, let c := a.ledger s seed
      c.preparation + c.retainedInput + c.advice +
        ((a.run s seed).trace fs hash).length + c.onlineOther < 65536) ∧
    (∀ seed fs hash, let c := a.ledger s seed
      c.preparation + c.retainedInput + c.advice +
        ((play Short.encoding a (Medium.verify r) s seed).trace fs hash).length + c.onlineOther < 66106) ∧
    W24.Priced.cap (extended stream).queries = 4219544172187962375958298624 ∧
    (∀ coins, (Medium.Primitive.findPair r post p (extended stream) s coins).cost ≤
      extendedTime stream + post.pair.time) ∧
    (∀ coins, (Medium.Primitive.findSegments r post p (extended stream) s coins).cost ≤
      extendedTime stream + post.segmentTime) ∧
    ∀ i matrix coins, (Starstream.solver reg p (extended stream) fees i matrix coins).cost ≤
      fees.embed i + 1 + (fees.report i + 1 + extendedTime stream)

theorem mediumTen : MediumTen := @Claims.AkitaCreate.medium_ten

#audit_axioms ProtogaLattice.Tests.AkitaCreate.mediumTen
#audit_axioms ProtogaLattice.Akita.Fresh24.Transaction.Wire.Medium.forgeryProbability_eq
#audit_axioms ProtogaLattice.Akita.Fresh24.Transaction.Wire.Medium.forgery_bound
#audit_axioms ProtogaLattice.Akita.Fresh24.Transaction.Wire.Medium.Registration.links
#audit_axioms ProtogaLattice.Akita.Fresh24.Transaction.Wire.Medium.Primitive.solve_or_eta
#audit_axioms ProtogaLattice.Akita.Fresh24.Transaction.Wire.Medium.Primitive.search_within
#audit_axioms ProtogaLattice.Akita.Fresh24.Transaction.Wire.Medium.Native.accepts_iff_fixed
#audit_axioms ProtogaLattice.Akita.Fresh24.Transaction.Wire.Medium.Native.fixed_event
#audit_axioms ProtogaLattice.Akita.Fresh24.Transaction.Wire.Medium.Native.fixed_queries
#audit_axioms ProtogaLattice.Akita.Fresh24.Transaction.Wire.Medium.Native.fixedSuccess_eq
#audit_axioms ProtogaLattice.Akita.Fresh24.Transaction.Wire.Medium.Native.falseCreate_iff
#audit_axioms ProtogaLattice.Akita.Fresh24.Transaction.Wire.Medium.Native.verify_matrices_iff
#audit_axioms ProtogaLattice.Akita.Fresh24.Transaction.Wire.Medium.Native.PrivateCells.matrixCells_eq

/-- Callers supply authenticated circuits for a game with independent ideal challenge and digest tables. -/
def RegisteredTen : Prop :=
  SeedCommit.checkRegistry = true →
    ∃! s, Factored.Small.Sealed.Pinned s ∧ Deployed.SmallAt s ∧ Deployed.MediumAt s

theorem registeredTen : RegisteredTen := Claims.AkitaCreate.registered_ten

#audit_axioms ProtogaLattice.Tests.AkitaCreate.registeredTen
#audit_axioms ProtogaLattice.Akita.Fresh24.Transaction.Wire.Deployed.small_at
#audit_axioms ProtogaLattice.Akita.Fresh24.Transaction.Wire.Deployed.medium_at
#audit_axioms ProtogaLattice.Akita.Fresh24.Transaction.Wire.replay_cost
#audit_axioms ProtogaLattice.Akita.Fresh24.Transaction.Wire.Medium.replay_cost

open scoped BigOperators
open W24.Opening (standalone missed ordinary Costs solver)

/-- Uniform setup pages with setup abort charged as failure. Each challenge matrix is uniform. -/
def StandaloneTen : Prop :=
  ∀ {Wire Seed : Type} [Finite Wire] [Fintype Seed] [Nonempty Seed]
    (f : W24.Opening.Format Wire) (program : W24.Opening.ProverFamily Wire Seed)
    (q : ℕ) (stream : W24.Lazy.StreamFees) (fees : W24.SolverFees)
    (_bounded : ∀ s seed, (program s seed).QueryBound q) (_limit : q ≤ 2 ^ 21)
    (_msis : ∀ i, ordinary (standalone f) program q stream fees i ≤ 1 / 2 ^ 18),
    let failure := 𝔼 b : Pages.Blocks, if Pages.Good b then
      missed (standalone f) program (Pages.vector b) else 1
    failure ≤ 61 / 2 ^ 18 + 1 / 2 ^ 2917 ∧ failure < 1 / 2 ^ 10 ∧
    (∀ s seed, Costs f program q s seed) ∧
    ∀ i matrix coins, (solver (standalone f) program q stream fees i matrix coins).cost ≤
      fees.embed i + 1 + (fees.report i + 1 + W24.Opening.time q stream)

theorem standaloneTen : StandaloneTen := @Claims.AkitaCreate.standalone_ten

#audit_axioms ProtogaLattice.Tests.AkitaCreate.standaloneTen

/-- For this coefficient vector, bound the sum of all stopped solver successes. -/
def PinnedOpeningTen : Prop :=
  ∀ {Wire Seed : Type} [Finite Wire] [Fintype Seed] [Nonempty Seed]
    (f : W24.Opening.Format Wire) (program : W24.Opening.ProverFamily Wire Seed)
    (q : ℕ) (stream : W24.Lazy.StreamFees) (fees : W24.SolverFees) (s : W24.SetupVector)
    (_bounded : ∀ seed, (program s seed).QueryBound q) (_limit : q ≤ 2 ^ 21)
    (_msis : (∑ i, W24.Opening.fixedView (standalone f) program q stream fees s i) ≤ 39 / 2 ^ 18),
    missed (standalone f) program s ≤ 61 / 2 ^ 18 ∧
    missed (standalone f) program s < 1 / 2 ^ 10 ∧
    (∀ seed, Costs f program q s seed) ∧
    ∀ i matrix coins, (solver (standalone f) program q stream fees i matrix coins).cost ≤
      fees.embed i + 1 + (fees.report i + 1 + W24.Opening.time q stream)

theorem pinnedOpeningTen : PinnedOpeningTen := @Claims.AkitaCreate.pinned_opening_ten

#audit_axioms ProtogaLattice.Tests.AkitaCreate.pinnedOpeningTen

open Deployed.Template (Package)

/-- The two registered packages share a seed. One opening supplies the evaluation and all three runs. -/
def ApplicationSmallTen : Prop :=
  ∀ {Seed : Type} [Fintype Seed] [Nonempty Seed]
    (s : W24.SetupVector) (_pin : Factored.Small.Sealed.Pinned s)
    (seed : List UInt8) (w : Package .smallWasm) (i : Package .interleaving)
    (hw : w.Checked seed) (hi : i.Checked seed)
    (a : Producer Deployed.small Seed) (stream : W24.Lazy.StreamFees)
    (fees : W24.SolverFees) (post : Primitive.Fees),
    let r := (Deployed.Template.Package.smallCircuits hw hi).registration
    letI : Nonempty (Entry Deployed.small) := ⟨r.ready.fallback⟩
    let reg := r.protocol.registry
    let p := Short.reduction r.protocol (compile encoding (adapt r a))
    let miss := Original.missedOpening r a s
    Starstream.AtSetup.familySuccess reg p (extended stream) fees s ≤ 39 / 2 ^ 18 →
    Primitive.pairSuccess r post p (extended stream) s ≤ 1 / 2 ^ 13 →
    Primitive.segmentSuccess r post p (extended stream) s ≤ 1 / 2 ^ 13 →
    forgeryProbability r a s ≤ miss ∧ miss ≤ 1 / 2 ^ 200 + 125 / 2 ^ 18 ∧
    miss < 1 / 2 ^ 10 ∧ forgeryProbability r a s < 1 / 2 ^ 10 ∧
    Auxiliary.Small.Resources r.protocol (adapt r a) s stream ∧
    (∀ coins, (Primitive.findPair r post p (extended stream) s coins).cost ≤
      extendedTime stream + post.pair.time) ∧
    (∀ coins, (Primitive.findSegments r post p (extended stream) s coins).cost ≤
      extendedTime stream + post.segmentTime) ∧
    ∀ j matrix coins, (Starstream.solver reg p (extended stream) fees j matrix coins).cost ≤
      fees.embed j + 1 + (fees.report j + 1 + extendedTime stream)

theorem applicationSmallTen : ApplicationSmallTen := @Claims.AkitaCreate.application_small_ten

#audit_axioms ProtogaLattice.Tests.AkitaCreate.applicationSmallTen

/-- One opening supplies the evaluation, linked WASM pairs and the interleaving run. -/
def ApplicationMediumTen : Prop :=
  ∀ {Seed : Type} [Fintype Seed] [Nonempty Seed]
    (s : W24.SetupVector) (_pin : Factored.Small.Sealed.Pinned s)
    (seed : List UInt8) (w : Package .mediumWasm) (i : Package .interleaving)
    (hw : w.Checked seed) (hi : i.Checked seed)
    (a : Medium.Producer Deployed.medium Seed) (stream : W24.Lazy.StreamFees)
    (fees : W24.SolverFees) (post : Medium.Primitive.Fees),
    let r := (Deployed.Template.Package.mediumCircuits hw hi).registration
    letI : Nonempty (Medium.Entry Deployed.medium) := ⟨r.ready.fallback⟩
    let reg := r.protocol.registry
    let p := Pieces.V2.Linked.Verifier.reduction r.protocol (compile encoding (Medium.adapt r a))
    let miss := Medium.Original.missedOpening r a s
    Starstream.AtSetup.familySuccess reg p (extended stream) fees s ≤ 39 / 2 ^ 18 →
    Medium.Primitive.pairSuccess r post p (extended stream) s ≤ 1 / 2 ^ 13 →
    Medium.Primitive.segmentSuccess r post p (extended stream) s ≤ 1 / 2 ^ 13 →
    Medium.forgeryProbability r a s ≤ miss ∧ miss ≤ 1 / 2 ^ 200 + 125 / 2 ^ 18 ∧
    miss < 1 / 2 ^ 10 ∧ Medium.forgeryProbability r a s < 1 / 2 ^ 10 ∧
    Auxiliary.Medium.Resources r.protocol (Medium.adapt r a) s stream ∧
    (∀ coins, (Medium.Primitive.findPair r post p (extended stream) s coins).cost ≤
      extendedTime stream + post.pair.time) ∧
    (∀ coins, (Medium.Primitive.findSegments r post p (extended stream) s coins).cost ≤
      extendedTime stream + post.segmentTime) ∧
    ∀ j matrix coins, (Starstream.solver reg p (extended stream) fees j matrix coins).cost ≤
      fees.embed j + 1 + (fees.report j + 1 + extendedTime stream)

theorem applicationMediumTen : ApplicationMediumTen := @Claims.AkitaCreate.application_medium_ten

#audit_axioms ProtogaLattice.Tests.AkitaCreate.applicationMediumTen

/-- One pinned expansion. The opening and each application have their own solver hypotheses. -/
def RegisteredKnowledge : Prop :=
  SeedCommit.checkRegistry = true →
    ∃! s, Deployed.KnowledgeAt s

theorem registeredKnowledge : RegisteredKnowledge := @Claims.AkitaCreate.registered_knowledge

#audit_axioms ProtogaLattice.Tests.AkitaCreate.registeredKnowledge

section

open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Lib (mle)
open ProtogaLattice.Exec W24 W24.Opening
local notation "E" => Fq2 Memory.fieldModulus 2
noncomputable local instance : Algebra Zq E := inferInstanceAs (Algebra (ZMod Memory.fieldModulus) E)
attribute [local irreducible] standalone
variable {Wire : Type} (f : Format Wire) (s : SetupVector)
  (p : W24.Prover Wire W24Link.Coord 568) (b : ℕ) (coins : W24.Coins Wire W24Link.Coord 568 b)

theorem originalClaim (c : (standalone f s).Cert)
    (h : (standalone f s).output p coins = some (.inl c)) :
    let m := (original (f.accepts s) p coins.1).wire 75
    f.accepts s (original (f.accepts s) p coins.1) ∧ (f.point m 0).length = 24 ∧
    ∃ w, (standalone f s).recover p coins = some w ∧
      (w.certified 0).toDecommitment.Opens (rootKey s 0) (f.commitment m 0)
        ((root.shape 0).decode (w.certified 0).source) ∧
      mle (f.point m 0) (lifted E ((root.shape 0).decode (w.certified 0).source)) = f.value m 0 := by
  intro m
  have ok := (standalone f s).result p coins (.inl c) h
  have got : (standalone f s).Recovered p coins := ok.2
  obtain ⟨w, hw, hv⟩ := got
  dsimp only [m]
  rw [original_wire]
  exact ⟨ok.1, arity p coins.1 ok.1, w, hw, hv.decommit.source, hv.evaluation⟩

#audit_axioms ProtogaLattice.Tests.AkitaCreate.originalClaim

end

open Transaction
variable {l : Ledger} {Seed : Type} [Fintype Seed] (s : W24.SetupVector)

theorem small_exec (r : Registration l) (a : Producer l Seed)
    (x : Original.Sample r a) (v : Short.Result r.protocol)
    (found : Original.result r a s x = some v) (know : Original.Knowledge r a s x v) :
    let c := (r.protocol.registry v.reading.packet.entry).registered
    ExecutesCreate l.tx (smallEndpoints c) (SmallRuns c) := by
  let : Nonempty (Entry l) := ⟨r.ready.fallback⟩
  exact Transaction.Small.executed_of_opened (fun _ => l.tx) r.protocol (compile Short.encoding (adapt r a)) s x v
    ((Original.knowledge_iff r a s x v found).mp know)

theorem medium_exec (r : Medium.Registration l) (a : Medium.Producer l Seed)
    (x : Medium.Original.Sample r a) (v : Pieces.V2.Linked.Verifier.Result r.protocol)
    (found : Medium.Original.result r a s x = some v) (know : Medium.Original.Knowledge r a s x v) :
    let c := r.protocol.registry v.reading.packet.entry
    ExecutesCreate l.tx (linkedEndpoints c) (LinkedRuns c) := by
  let : Nonempty (Medium.Entry l) := ⟨r.ready.fallback⟩
  exact Transaction.Linked.executed_of_opened (fun _ => l.tx) r.protocol (compile Short.encoding (Medium.adapt r a)) s x v
    ((Medium.Original.knowledge_iff r a s x v found).mp know)

#audit_axioms ProtogaLattice.Tests.AkitaCreate.small_exec
#audit_axioms ProtogaLattice.Tests.AkitaCreate.medium_exec
#audit_axioms ProtogaLattice.Akita.Fresh24.Transaction.Wire.Original.native_support
#audit_axioms ProtogaLattice.Akita.Fresh24.Transaction.Wire.Medium.Original.native_support

end ProtogaLattice.Tests.AkitaCreate
