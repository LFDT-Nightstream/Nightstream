import ProtogaLattice.Claims.Security.Open.Security
import ProtogaLattice.Implementation.IVC.Scheme.Update.Fresh.HashInput
import ProtogaLattice.Proofs.History.Extraction.Physical.RecursiveFiber
import ProtogaLattice.Implementation.IVC.Scheme.Update.Physical.SpanUpdate

/-! # Recursive record updates and closure -/

namespace ProtogaLattice.Claims.Security

open ProtogaLattice.Protocols.IVC

open ProtogaLattice.Exec.IVC.AdaptiveFoldGame

open PhysicalRecursiveStage in
/-- The canonical stage-record suffix yields the fold adversary at a charged expected-time profile.
The parent keeps its original tape, including all previously sampled bits. -/
theorem recursive_fold_projection {T : Types} (wire : StageWire T) (metadata : Encoding (StageProjection.Header T))
    (st : Stage T T.RunningWitness) (tape : Encoding st.Tape) (p : MachineProfile)
    (ready : StageAt p (StageProjection.wire wire metadata) st tape) :
    FoldAt (FoldProjectionMachine.profile p) (StageProjection.wire wire metadata) st tape :=
  framed_fold wire metadata st tape p ready

open PhysicalRecursiveStage in
/-- On the exact child tape, a certified extractor reproduces its encoded answer with no fresh coins,
33 additional units of finite control and at most `2X + 4` additional expected steps. -/
theorem recursive_extractor_replay {T : Types} {wire : StageWire T} {st : State T}
    {tape : Encoding st.Tape} {p : MachineProfile} {k : ℕ} (M : Machine p wire st tape k) :
    Nonempty (TapeMachine (PhysicalExtractorReplay.profile p) (childTape tape k) wire.opening
      (fun u => M.answer u.1 u.2)) :=
  PhysicalExtractorReplay.child_answer M

open PhysicalChildFanout PhysicalRecursiveStage in
/-- One deterministic machine reads the child tape and emits a framed pair of the parent stage record
and the extractor answer. The profile charges both input budgets for copying and framing. -/
theorem recursive_successor_inputs {T : Types} {p ext : MachineProfile} (wire : StageWire T)
    (st : State T) (tape : Encoding st.Tape) (k : ℕ) (M : Machine ext wire st tape k)
    (ready : StageAt p wire st tape) :
    Nonempty (TapeMachine (childProfile p ext) (childTape tape k) (pairEncoding wire.stage wire.opening)
      (fun u => ((st.claim u.1, st.pending u.1), M.answer u.1 u.2))) :=
  child_pair wire st tape k M ready

open PhysicalPendingUpdate PhysicalTapeUpdate PhysicalChildFanout in
/-- The physical v1 wire compares the full key, iteration, initial and current states, and
running accumulator. The machine returns one bit in at most twice the framed input length plus one transition. -/
theorem recursive_hash_input_comparison (a : Application) (seed : List UInt8) :
    let enc := CanonicalStageWire.hashInput a seed
    letI := (a.scheme seed).decEq
    Nonempty (AffineMachine (controlSize Exec.IVC.FramedEqual.machine.tm) 2 1 (pairEncoding enc enc) bit
      (fun pair => decide (pair.1 = pair.2))) :=
  hashInputs a seed

open PhysicalPendingUpdate PhysicalChildFanout in
/-- The fixed-setup byte reader returns an updated stage exactly when the input encodes a canonical
parent-record and extractor-answer pair and the output encodes the corresponding update. -/
theorem recursive_record_bytes (a : Application) (seed : List UInt8) (bits output : List Bool) :
    let stage := CanonicalStageWire.stage a seed
    run a seed bits = some output ↔ ∃ row, (pairEncoding stage openingEncoding).encode row = bits ∧
      stage.encode (recordUpdate (a.scheme seed) (a.relation seed) row) = output :=
  run_iff a seed bits output

open PhysicalPendingUpdate PhysicalTapeUpdate PhysicalChildFanout in
/-- At fixed setup, a machine with pointwise linear cost on canonical record–answer pairs
implements recursive closure if it computes the pending-record update on every such pair. -/
theorem recursive_closure_of_record_update (a : Application) (seed : List UInt8) (control slope fixed : ℕ)
    (update : AffineMachine control slope fixed
      (pairEncoding (CanonicalStageWire.wire a seed).stage (CanonicalStageWire.wire a seed).opening)
      (CanonicalStageWire.wire a seed).stage (recordUpdate (a.scheme seed) (a.relation seed))) :
    OpenSecurity.recursive_closure seed a (CanonicalStageWire.wire a seed) FoldProjectionMachine.profile
      (fun p ext => PhysicalTapeUpdate.profile (childProfile p ext) control slope fixed) :=
  canonicalClosure a seed control slope fixed update

open PhysicalBitProgram PhysicalChildFanout PhysicalPendingUpdate in
/-- At fixed v1 setup, a finite machine updates every canonical record–answer pair at the
program's charged control and pointwise affine time. -/
theorem recursive_update_time (a : Application) (seed : List UInt8) :
    At (PhysicalCanonicalUpdate.program a seed).cost
      (pairEncoding (CanonicalStageWire.stage a seed) openingEncoding) (CanonicalStageWire.stage a seed)
      (recordUpdate (a.scheme seed) (a.relation seed)) :=
  PhysicalCanonicalUpdate.runtime a seed

/-- The control budget of this particular canonical advancement program includes at least one
table label per bit string at the maximum bounded input length. -/
theorem recursive_update_table_control (a : Application) (seed : List UInt8) :
    2^PhysicalUpdateFields.inputBits ≤ (PhysicalCanonicalUpdate.program a seed).cost.control :=
  PhysicalCanonicalUpdate.controlFloor a seed

/-- The recursive successor reads the running accumulator from the canonical clear proof.
The streaming selector has the stated finite-control size. The table key still includes
the full opening. -/
theorem recursive_update_key_size :
    PhysicalUpdateFields.runningBits = 126592 ∧
    PhysicalUpdatePrefix.takeControl PhysicalUpdateFields.runningBits = 379805 ∧
    PhysicalUpdateFields.inputBits = 4295222541 :=
  PhysicalUpdatePrefix.key_size

open PhysicalChildFanout in
/-- The canonical v1 wire satisfies physical recursive closure at a fixed setup with the
framed fold-projection profile and the composed successor profile. -/
theorem canonical_recursive_closure (a : Application) (seed : List UInt8) :
    OpenSecurity.recursive_closure seed a (CanonicalStageWire.wire a seed) FoldProjectionMachine.profile
      (fun p ext => PhysicalTapeUpdate.profile (childProfile p ext)
        (PhysicalCanonicalUpdate.program a seed).cost.control (PhysicalCanonicalUpdate.program a seed).cost.slope
        (PhysicalCanonicalUpdate.program a seed).cost.fixed) :=
  PhysicalCanonicalUpdate.closure a seed

open PhysicalBitProgram PhysicalChildFanout PhysicalPendingUpdate in
/-- The canonical successor forwards the inherited witness from the supplied opening into
the prior clear proof. It reads the fresh witness through the fixed-setup table. -/
theorem recursive_forwarded_update (a : Application) (seed : List UInt8) :
    At (PhysicalInheritedUpdate.program a seed).cost
      (pairEncoding (CanonicalStageWire.stage a seed) openingEncoding) (CanonicalStageWire.stage a seed)
      (recordUpdate (a.scheme seed) (a.relation seed)) :=
  PhysicalInheritedUpdate.runtime a seed

/-- Finite-table key-width cap and control floor for the update that forwards the inherited witness. -/
theorem recursive_forwarded_key_size (a : Application) (seed : List UInt8) :
    PhysicalInheritedUpdate.inputBits = 2147738885 ∧
      2^PhysicalInheritedUpdate.inputBits ≤ (PhysicalInheritedUpdate.budget a seed).control :=
  PhysicalInheritedUpdate.key_size a seed

open PhysicalChildFanout in
/-- Legacy fixed-setup closure using the finite-table successor (`≥ 2^2,147,738,885` control;
see `recursive_forwarded_key_size`). Prefer `RecursiveUpdate.closure` for table-free bounds. -/
theorem canonical_forwarded_closure (a : Application) (seed : List UInt8) :
    OpenSecurity.recursive_closure seed a (CanonicalStageWire.wire a seed) FoldProjectionMachine.profile
      (fun p ext => PhysicalTapeUpdate.profile (childProfile p ext)
        (PhysicalInheritedUpdate.program a seed).cost.control (PhysicalInheritedUpdate.program a seed).cost.slope
        (PhysicalInheritedUpdate.program a seed).cost.fixed) :=
  PhysicalInheritedUpdate.closure a seed

open PhysicalBitProgram PhysicalChildFanout PhysicalPendingUpdate in
/-- At fixed setup, this recursive update uses the fresh witness prefix through the last
occupied DR-033 ring element in its lookup key. It computes the successor for
every canonical record and opening, including a break or a completed record. -/
theorem recursive_span_update (a : Application) (seed : List UInt8) :
    At (PhysicalSpanUpdate.program a seed).cost
      (pairEncoding (CanonicalStageWire.stage a seed) openingEncoding) (CanonicalStageWire.stage a seed)
      (recordUpdate (a.scheme seed) (a.relation seed)) :=
  PhysicalSpanUpdate.runtime a seed

/-- The fixed-setup lookup uses a 255,237-bit header and 4,096 bits per occupied ring element.
Its charged control remains exponential in that width. -/
theorem recursive_span_key_size (a : Application) (seed : List UInt8) :
    PhysicalSpanUpdate.keyBits a = 255237 + 4096*Exec.spanElements 64 41 Exec.Circuit.v1LaneFirstColumn a.spans ∧
      PhysicalSpanUpdate.keyBits a ≤ PhysicalInheritedUpdate.inputBits ∧
      2^(PhysicalSpanUpdate.keyBits a) ≤ (PhysicalSpanUpdate.program a seed).cost.control :=
  PhysicalSpanUpdate.key_size a seed

open PhysicalTapeUpdate PhysicalBitProgram in
/-- On a canonical opening, read the 64 bits of fresh coefficient (r,j), or return
empty output for a break. The machine takes at most the input length plus 66 transitions. -/
theorem recursive_coefficient_time (r : Fin (2^19)) (j : Fin 64) :
    Nonempty (AffineMachine (3*(FreshCoefficientRead.extent r j+1)+26) 1 66
      openingEncoding raw (FreshCoefficientRead.field r j)) :=
  FreshCoefficientRead.machine r j

open PhysicalTapeUpdate PhysicalBitProgram in
/-- For one fixed DR-033 column, scan the full canonical opening and return up to
2,624 digit bits across ring-element boundaries. A break yields empty output. -/
theorem recursive_column_time (a : Application) (c : Fin a.logCols → Bool) :
    FreshColumnRead.width a c ≤ 2624 ∧
    Nonempty (AffineMachine (3*(FreshColumnRead.start a c+FreshColumnRead.width a c+1)+26)
      1 (FreshColumnRead.width a c+2) openingEncoding raw (FreshColumnRead.packed a c)) :=
  FreshColumnRead.machine a c

attribute [local instance] Exec.Circuit.fact_nonSquare_v1 in
/-- Evaluating the DR-033 relation from packed columns in a canonical successful opening. -/
theorem recursive_column_relation (a : Application) (seed : List UInt8) (W w : WitnessVector (2^19)) :
    (Exec.IVC.v1LaneLayout a.room seed a.block a.spans).read
      (FreshColumnRead.decodedAssignment a (.inl (W,w))) = (a.relation seed).read w :=
  FreshColumnRead.relation a seed W w

attribute [local instance] Exec.Circuit.fact_nonSquare_v1 in
/-- From a successful opening’s canonical bytes, compute one fixed DR-033 column in the
compiler’s 64 ASCII bit bytes. One transition skips 1,024 bytes. Finite control
includes the unrolled pop instructions and block counter. -/
theorem recursive_decoded_column_time (a : Application) (c : Fin a.logCols → Bool) (seed : List UInt8) :
    Exec.IVC.LaneCost.computesWithin (controlSize FreshDigitArithmetic.program.tm + 626951)
      (fun p : WitnessVector (2^19) × WitnessVector (2^19) => openingBytes (.inl p))
      (fun p => Exec.IVC.CompilerModel.CompilerCCS.FieldMachine.packed ((a.lane seed).lay.decodeAt p.2 c))
      (fun _ => 524425) :=
  FreshColumnMachine.computes a c seed

attribute [local instance] Exec.Circuit.fact_nonSquare_v1 in
/-- On the extractor’s canonical successful opening tape, one fixed DR-033 column
takes at most 4,832,362,774 transitions and returns 64 little-endian field bits. -/
theorem recursive_decoded_column_bits (a : Application) (c : Fin a.logCols → Bool) (seed : List UInt8) :
    Nonempty (PhysicalTapeUpdate.AffineMachine (controlSize FreshDigitArithmetic.program.tm + 627252)
      0 4832362774 BitByteCall.successfulOpening PhysicalBitProgram.raw
      (fun x => List.ofFn fun i : Fin 64 => ((a.lane seed).lay.decodeAt x.2 c).val.testBit i.val)) :=
  BitByteCall.column a c seed

open FreshColumnBatch PhysicalTapeUpdate PhysicalBitProgram in
attribute [local instance] Exec.Circuit.fact_nonSquare_v1 in
/-- From a successful opening, compute every DR-033 field word in column order. Parsing
the emitted bits gives the full assignment read by the registered folding relation. -/
theorem recursive_assignment_bits (a : Application) (seed : List UInt8) :
    Nonempty (AffineMachine (14+2^a.logCols*(controlSize FreshDigitArithmetic.program.tm+627252+62))
      0 (time (2^a.logCols)) BitByteCall.successfulOpening raw (fields a seed (columns a))) ∧
    ∀ x, (fields a seed (columns a) x).length = 129*2^a.logCols ∧
      (Exec.IVC.v1LaneLayout a.room seed a.block a.spans).read (assignment a (fields a seed (columns a) x)) =
        (a.relation seed).read x.2 :=
  all_columns a seed

open FreshStateWitness PhysicalTapeUpdate in
attribute [local instance] Exec.Circuit.fact_nonSquare_v1 in
/-- On a successful opening, compute the canonical state and witness fields consumed by the
recursive successor. The application witness starts with the four next-state words. -/
theorem recursive_history_fields (a : Application) (seed : List UInt8) :
    Nonempty (AffineMachine (fieldControl 4) 0 (fieldTime 4) BitByteCall.successfulOpening
      (CanonicalStageWire.state a seed) (fun x => ((a.relation seed).read x.2).1.zi)) ∧
    Nonempty (AffineMachine (fieldControl (4+a.block.k)) 0 (fieldTime (4+a.block.k))
      BitByteCall.successfulOpening (CanonicalStageWire.witness a seed)
      (fun x => ((a.relation seed).read x.2).1.witness)) :=
  history_fields a seed

open FreshStateWitness FreshPriorFields PhysicalTapeUpdate in
/-- From the canonical successful-opening encoding, compute the encoded predecessor proof by
reading 3,818 field words and appending the inherited decider witness. -/
theorem recursive_prior_fields (a : Application) (seed : List UInt8) :
    PhysicalBitProgram.At predecessorCost BitByteCall.successfulOpening PhysicalBitProgram.raw
      (fun x => seedBits ((a.lane seed).clearProofBytes (predecessor a seed x))) ∧
    Nonempty (AffineMachine (fieldControl 3818) 0 (fieldTime 3818) BitByteCall.successfulOpening
      PhysicalBitProgram.raw (fun x => seedBits (payload a seed x))) ∧
    ∀ (x : FreshColumnBatch.Pair) (decider : (a.lane seed).types.RunningWitness),
      let inp := ((a.relation seed).read x.2).1
      (a.lane seed).clearProofBytes ⟨inp.running,inp.fresh,inp.proof,decider⟩ =
        payload a seed x ++ Exec.RqC.encodeVec decider :=
  FreshPriorFields.prior_fields a seed

open FreshCounter PhysicalTapeUpdate in
/-- Separate machines read the canonical successful opening and emit the iteration, its successor
for the hash input, its truncated predecessor for the fold claim, and the bit testing for zero. -/
theorem recursive_counters (a : Application) (seed : List UInt8) :
    Nonempty (AffineMachine counterCost.control 0 4832363168 BitByteCall.successfulOpening
      CanonicalStageWire.nat (fun x => ((a.relation seed).read x.2).1.iteration)) ∧
    Nonempty (AffineMachine nextCost.control 0 4832363168 BitByteCall.successfulOpening
      CanonicalStageWire.nat (fun x => ((a.relation seed).read x.2).1.iteration + 1)) ∧
    Nonempty (AffineMachine priorCost.control 0 4832363562 BitByteCall.successfulOpening
      CanonicalStageWire.nat (fun x => ((a.relation seed).read x.2).1.iteration - 1)) ∧
    PhysicalBitProgram.At baseCost BitByteCall.successfulOpening PhysicalBitProgram.raw
      (fun x => [decide (((a.relation seed).read x.2).1.iteration = 0)]) :=
  FreshCounter.counters a seed

open FreshHashInput PhysicalTapeUpdate in
/-- From a canonical successful opening, compute the successor’s canonical hash input,
including the incremented iteration and the new running accumulator read from F′. -/
theorem recursive_next_hash_input (a : Application) (seed : List UInt8) :
    Nonempty (AffineMachine hashBound.control 0 26767253325146 BitByteCall.successfulOpening
      (CanonicalStageWire.hashInput a seed) (fun x =>
        let io := (a.relation seed).read x.2
        io.1.next io.2)) :=
  FreshHashInput.computes a seed

/-- The reference application with 150 field spans fits at column exponent 17 and has a
256,840,965-bit recursive lookup key. -/
theorem recursive_reference_key : ∃ app : Application, app.logCols = 17 ∧ app.block = Exec.Circuit.chainApp.block ∧
    app.spans = Exec.Circuit.chainApp.block.fields ∧ PhysicalSpanUpdate.keyBits app = 256840965 :=
  PhysicalSpanUpdate.reference_key

open PhysicalChildFanout in
/-- Fixed-setup recursive closure using the DR-033 span-aware successor and its charged machine costs. -/
theorem canonical_span_closure (a : Application) (seed : List UInt8) :
    OpenSecurity.recursive_closure seed a (CanonicalStageWire.wire a seed) FoldProjectionMachine.profile
      (fun p ext => PhysicalTapeUpdate.profile (childProfile p ext)
        (PhysicalSpanUpdate.program a seed).cost.control (PhysicalSpanUpdate.program a seed).cost.slope
        (PhysicalSpanUpdate.program a seed).cost.fixed) :=
  PhysicalSpanUpdate.closure a seed

open OutputSupport DecodedStageClosure PhysicalRecursiveStage PhysicalRecursiveFiber in
/-- On tapes accepted for a particular application, the attacker retains its original bits.
The time factor covers the inverse probability of acceptance for this application at the fixed seed and depth. -/
theorem recursive_application_tapes (wire : Wire) (depth : ℕ) {bits : ℕ → ℕ} (A : Run bits)
    (z : Seed) (a : Application) {β : Type} (out : Encoding β) (f : Tape bits z → β)
    (p : MachineProfile) (factor : ℕ) (active : (tapes wire depth A z a).Nonempty)
    (density : Fintype.card (Tape bits z) ≤ factor * (tapes wire depth A z a).card)
    (full : TapeMachine p (StageProduct.coinEncoding _ (Equiv.refl _)) out f) :
    Nonempty (TapeMachine (conditionalProfile p factor) (PhysicalRecursiveFiber.tape wire depth A z a) out
      (fun r => f r.val)) :=
  restrict_machine wire depth A z a out f p factor active density full

end ProtogaLattice.Claims.Security
