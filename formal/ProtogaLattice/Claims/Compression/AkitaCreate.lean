import W24RegisteredKnowledge

/-! # Akita opening recovery for Starstream create under DR-034 and DR-038 -/

namespace ProtogaLattice.Claims.AkitaCreate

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

/-- One kind-17 proof. The same recovered table must open the commitment and execute the registered create. -/
theorem create_small_ten {Id Seed : Type} [Finite Id] [Fintype Seed] [Nonempty Id] [Nonempty Seed]
    (tx : Id → Transaction.Create)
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
    Transaction.Small.falseAcceptance tx cfg a s ≤ Transaction.Small.missedOpening tx cfg typed s ∧
    Transaction.Small.missedOpening tx cfg typed s ≤ 1 / 2 ^ 200 + 189 / 2 ^ 18 ∧
    Transaction.Small.missedOpening tx cfg typed s < 1 / 2 ^ 10 ∧
    Transaction.Small.falseAcceptance tx cfg a s < 1 / 2 ^ 10 ∧
    (∀ coins, (Starstream.reporter r p (extended stream) s coins).cost ≤ extendedTime stream) ∧
    ∀ i matrix coins, (Starstream.solver r p (extended stream) fees i matrix coins).cost ≤
      fees.embed i + 1 + (fees.report i + 1 + extendedTime stream) :=
  Transaction.small_ten tx cfg a s stream fees pin

/-- One kind-17 proof. The recovered table must execute both linked WASM pairs and interleaving. -/
theorem create_linked_ten {Id Seed : Type} [Finite Id] [Fintype Seed] [Nonempty Id] [Nonempty Seed]
    (tx : Id → Transaction.Create)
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
    Transaction.Linked.falseAcceptance tx cfg a s ≤ Transaction.Linked.missedOpening tx cfg typed s ∧
    Transaction.Linked.missedOpening tx cfg typed s ≤ 1 / 2 ^ 200 + 189 / 2 ^ 18 ∧
    Transaction.Linked.missedOpening tx cfg typed s < 1 / 2 ^ 10 ∧
    Transaction.Linked.falseAcceptance tx cfg a s < 1 / 2 ^ 10 ∧
    (∀ coins, (Starstream.reporter r p (extended stream) s coins).cost ≤ extendedTime stream) ∧
    ∀ i matrix coins, (Starstream.solver r p (extended stream) fees i matrix coins).cost ≤
      fees.embed i + 1 + (fees.report i + 1 + extendedTime stream) :=
  Transaction.linked_ten tx cfg a s stream fees pin

/-- One to eight kind-17 proofs. Their original openings must jointly execute a single registered create. -/
theorem create_history_ten {Id Seed : Type} {n : ℕ} [Nonempty Id] [NeZero n] [Finite Id]
    [Fintype Seed] [Nonempty Seed]
    (tx : Id → Transaction.Create) (data : History.Small Id n) (a : History.ByteProducer Id Seed n)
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
    Transaction.Multi.falseAcceptance tx cfg a setup ≤ Transaction.Multi.missedOpening tx cfg typed setup ∧
    Transaction.Multi.missedOpening tx cfg typed setup ≤ 1 / 2 ^ 200 + 465 / 2 ^ 20 ∧
    Transaction.Multi.missedOpening tx cfg typed setup < 1 / 2 ^ 10 ∧
    Transaction.Multi.falseAcceptance tx cfg a setup < 1 / 2 ^ 10 ∧
    (∀ i coins, (Starstream.reporter r (p i) (budget n stream) setup coins).cost ≤ time n stream) ∧
    (∀ i j matrix coins, (Starstream.solver r (p i) (budget n stream) fees j matrix coins).cost ≤
      fees.embed j + 1 + (fees.report j + 1 + time n stream)) ∧
    ∀ coins, (History.Global.reporter cfg.registry p stream setup coins).cost ≤ W24.HistoryObserver.time stream n :=
  Transaction.history_ten tx data a setup stream fees pin

open Factored.Small.Ideal
open Transaction.Wire

/-- DR-034 Small submitted create, Akita Theorem 10.45 and Lemma 10.47.
The prover chooses the entire submission. The ledger authenticates programs,
starts and the expected create before the two ideal tables are sampled. -/
theorem submitted_ten {l : Ledger} {Seed : Type} [Fintype Seed] [Nonempty Seed]
    (r : Registration l) (a : Producer l Seed)
    (s : W24.SetupVector) (stream : W24.Lazy.StreamFees) (fees : W24.SolverFees)
    (pin : Factored.Small.Sealed.Pinned s) :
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
      fees.embed i + 1 + (fees.report i + 1 + extendedTime stream) :=
  Transaction.Wire.submitted_ten r a s stream fees pin

/-- DR-034, Akita Theorem 10.45 and Lemma 10.47. The Small registration uses
the replayed session. The prover and verifier share ideal challenge and digest
tables. The two Poseidon2 bounds concern outputs of the stopped reduction. -/
theorem measured_ten {l : Ledger} {Seed : Type} [Fintype Seed] [Nonempty Seed]
    (base : Registration l) (measured : base.toPrograms.Measured) (a : Producer l Seed)
    (s : W24.SetupVector) (stream : W24.Lazy.StreamFees) (fees : W24.SolverFees)
    (post : Primitive.Fees) (pin : Factored.Small.Sealed.Pinned s) :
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
      fees.embed i + 1 + (fees.report i + 1 + extendedTime stream) :=
  Transaction.Wire.measured_ten base measured a s stream fees post pin

/-- DR-034 with the original digest queries, one stopped MSIS family event and two
Poseidon2 games. The setup certificate discharges the pin in `W24Certificate.measuredPin`. -/
theorem family_ten (s : W24.SetupVector) (pin : Factored.Small.Sealed.Pinned s) :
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
      fees.embed i + 1 + (fees.report i + 1 + extendedTime stream) :=
  Transaction.Wire.sound pin

/-- DR-034 and Akita Theorem 10.45. The two WASM runs share their respective
midpoints across five linked pieces. The setup pin is discharged by
`W24Certificate.mediumPin`. -/
theorem medium_ten (s : W24.SetupVector) (pin : Factored.Small.Sealed.Pinned s) :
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
      fees.embed i + 1 + (fees.report i + 1 + extendedTime stream) :=
  Transaction.Wire.Medium.sound pin

/-- DR-034 and Akita Theorem 10.45. One checked setup supports both registered
create profiles in the ideal challenge and digest experiment. The circuit evidence,
solver prices and three success bounds are explicit in each profile.
`W24Certificate.registeredCreate` discharges the registry check. -/
theorem registered_ten (certificate : SeedCommit.checkRegistry = true) :
    ∃! s, Factored.Small.Sealed.Pinned s ∧ Deployed.SmallAt s ∧ Deployed.MediumAt s :=
  Deployed.registered certificate

open scoped BigOperators
open W24.Opening (standalone missed ordinary Costs solver)

/-- Akita Theorem 10.46 for W24 with one commitment and one evaluation. Count an
aborted setup as failure. The per-occurrence games use uniform challenge matrices. -/
theorem standalone_ten {Wire Seed : Type} [Finite Wire] [Fintype Seed] [Nonempty Seed]
    (f : W24.Opening.Format Wire) (program : W24.Opening.ProverFamily Wire Seed)
    (q : ℕ) (stream : W24.Lazy.StreamFees) (fees : W24.SolverFees)
    (bounded : ∀ s seed, (program s seed).QueryBound q) (limit : q ≤ 2 ^ 21)
    (msis : ∀ i, ordinary (standalone f) program q stream fees i ≤ 1 / 2 ^ 18) :
    let failure := 𝔼 b : Pages.Blocks, if Pages.Good b then
      missed (standalone f) program (Pages.vector b) else 1
    failure ≤ 61 / 2 ^ 18 + 1 / 2 ^ 2917 ∧ failure < 1 / 2 ^ 10 ∧
    (∀ s seed, Costs f program q s seed) ∧
    ∀ i matrix coins, (solver (standalone f) program q stream fees i matrix coins).cost ≤
      fees.embed i + 1 + (fees.report i + 1 + W24.Opening.time q stream) :=
  W24.Opening.uniform_ten f program q stream fees bounded limit msis

/-- Akita Theorem 10.46 at the specified coefficient vector, with one joint bound
on the 39 stopped MSIS searches. No averaging over setup is used. -/
theorem pinned_opening_ten {Wire Seed : Type} [Finite Wire] [Fintype Seed] [Nonempty Seed]
    (f : W24.Opening.Format Wire) (program : W24.Opening.ProverFamily Wire Seed)
    (q : ℕ) (stream : W24.Lazy.StreamFees) (fees : W24.SolverFees) (s : W24.SetupVector)
    (bounded : ∀ seed, (program s seed).QueryBound q) (limit : q ≤ 2 ^ 21)
    (msis : (∑ i, W24.Opening.fixedView (standalone f) program q stream fees s i) ≤ 39 / 2 ^ 18) :
    missed (standalone f) program s ≤ 61 / 2 ^ 18 ∧
    missed (standalone f) program s < 1 / 2 ^ 10 ∧
    (∀ seed, Costs f program q s seed) ∧
    ∀ i matrix coins, (solver (standalone f) program q stream fees i matrix coins).cost ≤
      fees.embed i + 1 + (fees.report i + 1 + W24.Opening.time q stream) := by
  obtain ⟨_, ten, resources, costs⟩ :=
    W24.Opening.pinned_at s f program q stream fees bounded limit
  exact ⟨(ten msis).1, (ten msis).2, resources, costs⟩

open Deployed.Template (Package)

/-- Akita Theorem 10.45 for the registered Small create. The recovered table
opens the claimed evaluation and supplies the runs for the original submission.
The compiler packages must satisfy the registration checks in Package.Checked. -/
theorem application_small_ten {Seed : Type} [Fintype Seed] [Nonempty Seed]
    (s : W24.SetupVector) (pin : Factored.Small.Sealed.Pinned s)
    (seed : List UInt8) (w : Package .smallWasm) (i : Package .interleaving)
    (hw : w.Checked seed) (hi : i.Checked seed)
    (a : Producer Deployed.small Seed) (stream : W24.Lazy.StreamFees)
    (fees : W24.SolverFees) (post : Primitive.Fees) :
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
      fees.embed j + 1 + (fees.report j + 1 + extendedTime stream) := by
  intro r
  let : Nonempty (Entry Deployed.small) := ⟨r.ready.fallback⟩
  intro reg p miss msis pair segment
  obtain ⟨direct, _, ten, resources, _, costs⟩ := Deployed.small_at pin
    (Deployed.Template.Package.smallCircuits hw hi) a stream fees post
  obtain ⟨bound, secure⟩ := ten msis pair segment
  refine ⟨direct, bound, ?_, secure, resources, costs⟩
  exact lt_of_le_of_lt bound (by norm_num)

/-- Akita Theorem 10.45 for the registered Medium create. The recovered table
opens the claimed evaluation and supplies the runs for the original submission.
The compiler packages must satisfy the registration checks in Package.Checked. -/
theorem application_medium_ten {Seed : Type} [Fintype Seed] [Nonempty Seed]
    (s : W24.SetupVector) (pin : Factored.Small.Sealed.Pinned s)
    (seed : List UInt8) (w : Package .mediumWasm) (i : Package .interleaving)
    (hw : w.Checked seed) (hi : i.Checked seed)
    (a : Medium.Producer Deployed.medium Seed) (stream : W24.Lazy.StreamFees)
    (fees : W24.SolverFees) (post : Medium.Primitive.Fees) :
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
      fees.embed j + 1 + (fees.report j + 1 + extendedTime stream) := by
  intro r
  let : Nonempty (Medium.Entry Deployed.medium) := ⟨r.ready.fallback⟩
  intro reg p miss msis pair segment
  obtain ⟨direct, _, ten, resources, _, costs⟩ := Deployed.medium_at pin
    (Deployed.Template.Package.mediumCircuits hw hi) a stream fees post
  obtain ⟨bound, secure⟩ := ten msis pair segment
  refine ⟨direct, bound, ?_, secure, resources, costs⟩
  exact lt_of_le_of_lt bound (by norm_num)

/-- Akita Theorems 10.45 and 10.46 on the single registered W24 setup.
W24Certificate.knowledge discharges the registry check. -/
theorem registered_knowledge (certificate : SeedCommit.checkRegistry = true) :
    ∃! s, Deployed.KnowledgeAt s :=
  Deployed.knowledge certificate

end ProtogaLattice.Claims.AkitaCreate
