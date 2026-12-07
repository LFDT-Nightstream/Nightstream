import ProtogaLattice.Proofs.History.Extraction.Chain.Soundness
import ProtogaLattice.Proofs.History.Extraction.Adaptive.Fold.Projection
import ProtogaLattice.Claims.Security.Open.Security

/-! # Running time of the recursive update in HyperNova Appendix H.3
-/

namespace ProtogaLattice.Claims.RecursiveUpdate

open Exec.IVC.AdaptiveFoldGame Protocols.IVC

open ComputedRecursiveUpdate in
/-- On each canonical stage and extractor opening, compute the complete next stage by reading
F′ fields from the opening and assembling the history, collision, break, or pending fold record. The profile charges
finite control and an affine bound in the input length. -/
theorem runtime (a : Application) (seed : List UInt8) :
    PhysicalBitProgram.At (updateCost a seed) (rowWire a seed) (CanonicalStageWire.stage a seed)
      (PhysicalPendingUpdate.recordUpdate (a.scheme seed) (a.relation seed)) :=
  ComputedRecursiveUpdate.runtime a seed

open ComputedRecursiveUpdate in
/-- The complete successor has the same finite-control and transition bounds at any two
setups whose applications have the same witness width. -/
theorem cost_by_width (a b : Application) (s t : List UInt8) (k : a.block.k = b.block.k) :
    updateCost a s = updateCost b t :=
  ComputedRecursiveUpdate.cost_by_width a b s t k

open ComputedRecursiveUpdate PhysicalChildFanout in
/-- Fixed-setup recursive closure using the computed record update, with its control and
transition bounds charged to the child stage and extractor. -/
theorem closure (a : Application) (seed : List UInt8) :
    OpenSecurity.recursive_closure seed a (CanonicalStageWire.wire a seed) FoldProjectionMachine.profile
      (fun p ext => PhysicalTapeUpdate.profile (childProfile p ext)
        (updateCost a seed).control (updateCost a seed).slope (updateCost a seed).fixed) :=
  ComputedRecursiveUpdate.closure a seed

open SharedRecursiveUpdate in
/-- A single machine for the application computes every seed's next record when given the
verification key derived for that seed, the encoded parent stage and the opening. -/
theorem shared_machine (a : Application) :
    PhysicalBitProgram.At (cost a) inputWire PhysicalBitProgram.raw (output a) ∧
    ∀ seed (p : ComputedRecursiveUpdate.Row a seed), output a (inputOf a seed p) =
      (CanonicalStageWire.stage a seed).encode (PhysicalPendingUpdate.recordUpdate (a.scheme seed) (a.relation seed) p) :=
  all_seeds a

open SeededRecursiveUpdate in
/-- For a fixed application, one machine derives the verification key from the 32-byte
setup seed and computes the successor for every canonical parent and extractor answer.
The finite control and affine time bound include key preparation. -/
theorem seeded_machine (a : Application) : ∃ budget : PhysicalBitProgram.Cost,
    PhysicalBitProgram.At budget wire PhysicalBitProgram.raw (output a) ∧
    ∀ (z : Seed) (p : ComputedRecursiveUpdate.Row a (List.ofFn z)), output a (inputOf a z p) =
      (CanonicalStageWire.stage a (List.ofFn z)).encode
        (PhysicalPendingUpdate.recordUpdate (a.scheme (List.ofFn z)) (a.relation (List.ofFn z)) p) :=
  SeededRecursiveUpdate.computes a

open AdaptiveUpdateFields FreshColumnBatch in
/-- One reader takes a successful opening and returns the F′ successor hash input for
every fitting application and seed. Its time, control and output bounds are fixed. -/
theorem adaptive_hash_input : ∃ bits : Pair → List Bool, FreshHashInput.Reads FreshHashInput.hashBound bits ∧
    ∀ (a : Application) (seed : List UInt8) (x : Pair),
      bits x = (CanonicalStageWire.hashInput a seed).encode (FreshHashInput.value a seed x) :=
  shared_hash

open AdaptiveUpdateFields FreshColumnBatch in
/-- One reader returns the bit encoding of the preceding fold proof from the opening, including the
inherited decider witness, for every fitting application and seed. -/
theorem adaptive_predecessor : ∃ bits : Pair → List Bool,
    PhysicalBitProgram.At FreshPriorFields.predecessorCost BitByteCall.successfulOpening PhysicalBitProgram.raw bits ∧
    ∀ (a : Application) (seed : List UInt8) (x : Pair),
      bits x = seedBits ((a.lane seed).clearProofBytes (FreshPriorFields.predecessor a seed x)) :=
  shared_predecessor

open Exec.IVC.LaneCost SeededRecursiveUpdate in
/-- One bit machine derives the verification key from the canonical setup request for
every application and seed. The polynomial counts transitions in terms of request bytes. -/
theorem adaptive_key : ∃ machine time, KeyMachine KeyInput.bytes id machine time :=
  adaptive_digest

open AdaptiveWitnessStream FreshColumnBatch in
/-- The DR-033 span list determines the canonical F′ witness bytes for every fitting application. -/
theorem adaptive_witness (template a : Application) (seed : List UInt8) (x : Pair) :
    seedBits (witnessBytes template a.spans x) =
      (CanonicalStageWire.witness a seed).encode ((a.relation seed).read x.2).1.witness :=
  encoded template a seed x

open AdaptiveWitnessStream in
/-- Reading every application span fits inside the encoded successful opening, including the header
and the vector preceding the fresh witness. -/
theorem adaptive_witness_fits (a : Application) :
    appStart + (a.spans.map spanBits).sum ≤ 8 + 2 * PhysicalOpeningParts.vectorBits :=
  fits a

open AdaptiveSpanMachine AdaptiveWitnessStream FreshColumnMachine FreshColumnBatch in
/-- Given the span tag and the corresponding coefficient bytes sliced from the opening, a single
byte machine produces the packed witness field in at most 131 transitions. -/
theorem adaptive_span (a : Application) (seed : List UInt8) (x : Pair) (j : Fin a.spans.length) :
    Nonempty (Turing.TM2OutputsInTime program.tm
      (UInt8.ofNat (a.spans.get j).word :: columnBytes a (column a j) (.inl x))
      (some (Exec.IVC.CompilerModel.CompilerCCS.FieldMachine.packed
        (((a.relation seed).read x.2).1.witness (index a j)))) 131) :=
  AdaptiveSpanMachine.computes a seed x j

open AdaptiveRecordAssembly AdaptiveUpdateFields in
/-- One physical machine assembles the canonical successor across all fitting applications and seeds.
Its input supplies the derived key and encoded witness along with the parent stage and opening. -/
theorem adaptive_record : PhysicalBitProgram.At (cost reference) wire PhysicalBitProgram.raw (output reference) ∧
    ∀ (a : Application) (s : List UInt8) (p : ComputedRecursiveUpdate.Row a s),
      output reference (input reference a s p) = (CanonicalStageWire.stage a s).encode
        (PhysicalPendingUpdate.recordUpdate (a.scheme s) (a.relation s) p) :=
  AdaptiveRecordAssembly.computes

open AdaptiveUpdateMachine in
/-- A single finite-control machine computes the complete next record in polynomial time in the
canonical input length in bits. Its input frames the setup request with the parent stage and opening.
The machine and polynomial are fixed before the application, seed and row are selected. -/
theorem adaptive_runtime : ∃ (m : PhysicalPolynomial.Machine) (p : Polynomial ℕ),
    (∀ k, Finite (m.tm.Γ k)) ∧ ∀ v : Input, PhysicalPolynomial.Runs m (source v) (result v) (p.eval (source v).length) :=
  AdaptiveUpdateMachine.computes

open AdaptiveUpdateMachine PhysicalRecursiveStage PhysicalBitProgram in
/-- Width-bounded expected-time composition of the adaptive update after a finite-tape producer.
Unlike `adaptive_expected`, this bound uses the deterministic polynomial `bound` on intermediate
input length and avoids multiplying by `Fintype.card τ`. -/
theorem adaptive_expected_bounded : ∃ (control : ℕ) (time : Polynomial ℕ), ∀ {τ : Type} [Fintype τ]
    (p : MachineProfile) (bound : Polynomial ℕ) (enc : Encoding τ) (choose : τ → Input),
    (∀ t, (source (choose t)).length ≤ bound.eval (enc.encode t).length) →
    TapeMachine p enc raw (source ∘ choose) →
      Nonempty (TapeMachine (AdaptiveUpdateStage.boundedProfile p bound control time) enc raw (result ∘ choose)) :=
  AdaptiveUpdateStage.expected_bounded

open AdaptiveUpdateMachine PhysicalRecursiveStage PhysicalBitProgram in
/-- A finite-tape producer of canonical request, parent and opening records can run the same
adaptive update on every tape. Without an input-width bound, this fallback multiplies the worst-case
intermediate length by `tapes` (`≥ Fintype.card τ`); prefer `adaptive_expected_bounded`. -/
theorem adaptive_expected : ∃ (control : ℕ) (time : Polynomial ℕ), ∀ {τ : Type} [Fintype τ] (p : MachineProfile)
    (tapes : ℕ) (_ : Fintype.card τ ≤ tapes) (enc : Encoding τ) (choose : τ → Input),
    TapeMachine p enc raw (source ∘ choose) →
      Nonempty (TapeMachine (AdaptiveUpdateStage.profile p tapes control time) enc raw (result ∘ choose)) :=
  AdaptiveUpdateStage.expected

open AdaptiveChildStage PhysicalRecursiveStage PhysicalBitProgram in
/-- Tape-count-independent child-stage composition: given a deterministic polynomial bound `width`
on the encoded setup and parent record, replay the admitted extractor on its fresh coins and
produce the canonical successor without multiplying expected time by `Fintype.card τ * 2^k`. -/
theorem adaptive_child_bounded : ∃ (control : ℕ) (time : Polynomial ℕ), ∀ {τ : Type} [Fintype τ] [Nonempty τ]
    (p ext : MachineProfile) (width : Polynomial ℕ) (tape : Encoding τ) (k : ℕ) (r : τ → Record)
    (run : Run (fun _ => k)) (answer : τ → (Fin k → Bool) → Opening (2^19)),
    (∀ t, (bits (r t)).length ≤ width.eval (tape.encode t).length) →
    TapeMachine p tape raw (bits ∘ r) → ext.Admits (fun _ => k) run →
    (∀ t c, run (tape.encode t) c = openingEncoding.encode (answer t c)) →
    Nonempty (TapeMachine (AdaptiveChildStage.boundedProfile p ext width control time)
      (childTape tape k) raw (fun u => bits (advance (r u.1,answer u.1 u.2)))) :=
  AdaptiveChildStage.successor_bounded

open AdaptiveChildStage PhysicalRecursiveStage PhysicalBitProgram in
/-- From a machine producing the selected setup and parent record, replay the admitted extractor
on its fresh coins and produce the same setup with the canonical successor. Without a record-width
bound, this fallback multiplies expected time by `(Fintype.card τ * 2^k)^(deg time)`;
prefer `adaptive_child_bounded`. -/
theorem adaptive_child : ∃ (control : ℕ) (time : Polynomial ℕ), ∀ {τ : Type} [Fintype τ] [Nonempty τ]
    (p ext : MachineProfile) (tape : Encoding τ) (k : ℕ) (r : τ → Record)
    (run : Run (fun _ => k)) (answer : τ → (Fin k → Bool) → Opening (2^19)),
    TapeMachine p tape raw (bits ∘ r) → ext.Admits (fun _ => k) run →
    (∀ t c, run (tape.encode t) c = openingEncoding.encode (answer t c)) →
    Nonempty (TapeMachine (AdaptiveChildStage.profile p ext (Fintype.card τ * 2^k) control time)
      (childTape tape k) raw (fun u => bits (advance (r u.1,answer u.1 u.2)))) :=
  AdaptiveChildStage.successor

open CompactRecursiveChain AdaptiveChildStage PhysicalRecursiveStage PhysicalBitProgram in
/-- Table-free `n`-step adaptive recursive extraction: iterates `adaptive_child_bounded`
with a deterministic output-width bound `ch.finalWidth`, avoiding `Fintype.card` and `2^k`
multipliers and yielding exact finite control
`base.control + ch.stageControlWeight stepControl`. -/
theorem compact_adaptive_chain : ∃ (stepControl : ℕ) (stepTime : Polynomial ℕ),
    ∀ (base : MachineProfile) (w : Polynomial ℕ) {s : TapeState} {n : ℕ} (ch : Chain s n),
      (∀ t, (bits (s.record t)).length ≤ w.eval (s.enc.encode t).length) →
      TapeMachine base s.enc raw (bits ∘ s.record) →
      Nonempty (TapeMachine (ch.finalProfile base w stepControl stepTime)
        ch.finalState.enc raw (bits ∘ ch.finalState.record)) ∧
      (∀ t, (bits (ch.finalState.record t)).length ≤
        (ch.finalWidth w stepControl stepTime).eval (ch.finalState.enc.encode t).length) ∧
      (ch.finalProfile base w stepControl stepTime).control =
        base.control + ch.stageControlWeight stepControl :=
  CompactRecursiveChain.compact_chain

open CompactRecursiveChain in
/-- Exact finite control of the `n`-step table-free adaptive chain profile. -/
theorem compact_adaptive_chain_control (base : MachineProfile) (w : Polynomial ℕ)
    (stepControl : ℕ) (stepTime : Polynomial ℕ)
    {s : TapeState} {n : ℕ} (ch : Chain s n) :
    (ch.finalProfile base w stepControl stepTime).control =
      base.control + ch.stageControlWeight stepControl :=
  ch.finalProfile_control base w stepControl stepTime

open CompactRecursiveChain in
/-- Exact primitive reporter control when plugging a table-free `n`-step chain extractor into
`PrimitiveSecurity.compact_split_keyed_history`. -/
theorem compact_split_chain_reporter_control
    (base : MachineProfile) (w : Polynomial ℕ) (stepControl : ℕ) (stepTime : Polynomial ℕ)
    {s : TapeState} {n : ℕ} (ch : Chain s n) (k : ℕ) :
    let ext := ch.finalProfile base w stepControl stepTime
    let reporter := CompactReporter.Repack.profile ext 257 k
    (FoldProjectionMachine.profileWithTape reporter reporter.tape).control =
      2 * (base.control + ch.stageControlWeight stepControl + 2 * k + 274) + 6 :=
  CompactRecursiveChain.compact_split_chain_reporter_control base w stepControl stepTime ch k

open PhysicalRecursiveStage PhysicalBitProgram InitialHistoryRecord CompactRecursiveChain AdaptiveChildStage
  InitialHistoryChain in
/-- History extraction from a bounded canonical claim producer and a chain of admitted
opening machines. The initial fold check and each subsequent update contribute to the profile. -/
theorem from_clear_claim : ∃ (rootControl stepControl : ℕ) (rootTime stepTime : Polynomial ℕ),
    ∀ {τ : Type} [Fintype τ] [Nonempty τ] (enc : Encoding τ) (claim : τ → Input)
      (p : MachineProfile) (w : Polynomial ℕ)
      (_ : ∀ t, (source (claim t)).length ≤ w.eval (enc.encode t).length)
      (_ : TapeMachine p enc raw (source ∘ claim)) {n : ℕ}
      (ch : Chain (initialState enc claim) n),
      let base := AdaptiveUpdateStage.boundedProfile p w rootControl rootTime
      let width := (Polynomial.X + 1 + rootTime * Polynomial.C rootControl).comp w
      Nonempty (TapeMachine (ch.finalProfile base width stepControl stepTime)
        ch.finalState.enc raw (bits ∘ ch.finalState.record)) :=
  InitialHistoryChain.from_clear_claim

open PhysicalRecursiveStage PhysicalBitProgram AdaptiveChildStage in
/-- The next extractor receives the original setup and the optional fold from that tape. -/
theorem pending_fold {τ : Type} [Fintype τ] (enc : Encoding τ) (r : τ → Record)
    {p : MachineProfile} (parent : TapeMachine p enc raw (bits ∘ r)) :
    Nonempty (TapeMachine (AdaptiveFoldProjection.profile p) enc raw (AdaptiveFoldProjection.packet ∘ r)) :=
  AdaptiveFoldProjection.producer enc r parent

end ProtogaLattice.Claims.RecursiveUpdate
