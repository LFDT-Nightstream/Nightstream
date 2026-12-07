import ProtogaLattice.Proofs.Compiler.Compatibility
import ProtogaLattice.Implementation.IVC.Compiler.Framing.WriterHeader
import ProtogaLattice.Proofs.Compiler.Cells.Reader
import ProtogaLattice.Proofs.Compiler.Metadata.HeadedMetadata
import ProtogaLattice.Proofs.Compiler.Gates.Scan
import ProtogaLattice.Proofs.Compiler.Shape.Bytes
import ProtogaLattice.Claims.Security.Open.Compiler
import ProtogaLattice.Proofs.Compiler.Lane.Block
import ProtogaLattice.Proofs.IVC.Scheme.Prefix
import ProtogaLattice.Implementation.Transcript.FiatShamir.Seeded

/-!
# HyperNova Definitions 12 and 29 for the uniform clear-witness lane
-/

namespace ProtogaLattice.Claims.Compiler

open Exec Exec.Circuit Exec.IVC Protocols.IVC

attribute [local instance] fact_nonSquare_v1

/-- For normalized assignments and a fitting row count, compilation preserves and reflects every row. -/
theorem constraints {q n M : ℕ} [NeZero q] (z : Fin M → Fin q) (w : ℕ) (rows : List (Row q))
    (one : Poseidon2.zAt z 0 = 1) (fits : rows.length ≤ n) :
    (compile n M w rows).satC z = true ↔ RowsHold (Poseidon2.zAt z) rows :=
  satC_compile_iff z w rows one fits

/-- The serialized CCS determines its complete structure, including its public width. -/
theorem structure_readback {q n M s : ℕ} (C : FqCCS q n M s) :
    decodeCCS (ccsWords C) = some C :=
  decodeCCS_ccsWords C

/-- Projecting a witness onto the instance equals encoding its two public states. -/
theorem instance_projection {q n M s : ℕ} [NeZero q] (C : FqCCS q n M s) (z : Fin M → Fin q) :
    Fin.append (C.inOf z) (C.outOf z) = C.pubOf z :=
  FqCCS.append_inOf_outOf C z

/-- With room for both public states, filling the private assignment and reading the public
columns recovers every supplied instance, for every supplied witness. -/
theorem instance_readback {q N ℓ₀ ℓ₁ ℓz s : ℕ} [Fact q.Prime]
    (L : LaneLayoutC ℓz (2 ^ ℓ₁) N) (C : FqCCS q (2 ^ (ℓ₀ + ℓ₁)) (2 ^ ℓz) s)
    (fits : C.w + C.w < 2 ^ ℓz) (x : Fin (C.w + C.w) → Fin q) (w : Fin (2 ^ ℓ₁) → RqC q N) :
    C.pubOf (pubZC L C x w) = x :=
  pubOf_pubZC L C fits x w

/-- The decoder accepts exactly the canonical word representation of a well-formed program. -/
theorem source_readback (words : List ℕ) (p : CompilerModel.Source) :
    CompilerModel.Program.readSource words = some p ↔ words = p.val.words :=
  CompilerModel.Program.readSource_canonical words p

/-- The finite machine for the public-instance encoder uses the eight field words in state order. -/
theorem public_encoder_time : CompilerModel.polytime CompilerModel.publicBytes
    (fun v => CompilerModel.bits (CompilerModel.fieldWords v)) CompilerModel.packPublic :=
  CompilerModel.packPublic_polytime

/-- The finite machine for the inverse returns the two four-word states with a success tag. -/
theorem public_decoder_time : CompilerModel.polytime (fun v => CompilerModel.bits (CompilerModel.fieldWords v))
    (CompilerModel.optionalBytes CompilerModel.publicBytes) CompilerModel.readPublic :=
  CompilerModel.readPublic_polytime

theorem occupied_constraints {ℓz : ℕ} (h8 : 4 + 4 < 2 ^ ℓz) (seed : List UInt8)
    (B C : Block Params.v1Modulus 4) (s t : List Span) (h : B.rows.length ≤ C.rows.length) :
    occupiedRows h8 seed B s ≤ occupiedRows h8 seed C t :=
  occupiedRows_mono h8 seed B C s t h

theorem default_instance {q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t : ℕ} [Fact q.Prime]
    [Fact (NonSquare q r)] [NeZero N] (X : LaneIVC q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t) :
    X.finalCheck 0 laneInitAcc 0 :=
  LaneIVC.default_accepts X

/-- Positive final proofs for a fixed key have identical encoded lengths at any iteration count. -/
theorem final_proof_size {q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t : ℕ} (X : LaneIVC q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t)
    (p p' : FinalProof X.types X.types.RunningWitness) :
    (X.clearProofBytes p).length = (X.clearProofBytes p').length :=
  LaneIVC.clearProofBytes_fixed X p p'

set_option maxRecDepth 100000 in
/-- Any accepted v1 prefix below the cap extends on valid advice for a block that fits its layout. -/
theorem extend_accepted {ℓz : ℕ} (h8 : 4 + 4 < 2 ^ ℓz) (seed : List UInt8)
    (B : Block Params.v1Modulus 4) (spans : List Span) (fits : V1LaneFits h8 B spans)
    (span : B.FitsSpans spans) :
    let X := v1LaneIVC h8 seed B spans
    ∀ i < 64, ∀ z0 zi p, X.verify i z0 zi p = .ok () → ∀ ω, X.valid zi ω →
      X.verify (i + 1) z0 (X.F zi ω) (X.extendPrefix (v1LaneLayout h8 seed B spans) i z0 zi p ω)
        = .ok () :=
  v1Prefix_accepts h8 seed B spans fits span

/-- Compile every well-formed four-word program of field constants, additions and
multiplications. Correct traces have valid witnesses, and every valid witness yields source
advice for the same input and output. -/
theorem source_to_lane_block : CompilerModel.SourceToLaneBlock :=
  CompilerModel.LaneBlockCompiler.compiler_correct

/-- The executable compiler emits one constraint per gate and four public output links. -/
theorem application_rows (p : CompilerModel.Program) :
    (CompilerModel.LaneBlockCompiler.block p).rows.length = p.gates.length + 4 :=
  CompilerModel.LaneBlockCompiler.block_rows p

open CompilerModel CompilerModel.CompilerCCS

/-- The complete source CCS has four rows per gate plus ten, including the source metadata. -/
theorem monotone_constraints : CompilerModel.monotone_constraints encoding :=
  CompilerCCS.monotone

/-- The source CCS accepts the encoded assignment exactly for the claimed arithmetic execution. -/
theorem ccs_execution (t : Trace) : (encode t).Valid ↔
    t.program.val.eval t.x t.w = some (List.ofFn t.y) :=
  encode_valid t

/-- Any satisfying assignment for the same shape and public words yields valid source advice. -/
theorem ccs_extraction (p : Source) (xy : Public) (e : Encoded)
    (hs : e.shape = shape p) (hi : e.instanceWords = packPublic xy) (valid : e.Valid) :
    ∃ t : Trace, readTrace e = some t ∧ t.program = p ∧ t.x = xy.1 ∧ t.y = xy.2 ∧
      t.program.val.eval t.x t.w = some (List.ofFn t.y) :=
  readTrace_valid p xy e hs hi valid

theorem ccs_trace_readback (t : Trace) : readTrace (encode t) = some t :=
  readTrace_encode t

theorem ccs_structure_readback (p : Source) : readShape (shape p) = some p :=
  readShape_shape p

/-- Serialized shape and trace sizes bound the data the two encoders must write. -/
theorem shape_size (p : Source) :
    let n := (bits p.val.words).length
    (shapeBytes (shape p)).length ≤ (n + 67) * (57 * n + 235) :=
  structure_bytes_bound p

theorem trace_size (t : Trace) :
    let n := (traceBytes t).length
    (encodedBytes (encode t)).length ≤ (n + 67) * (57 * n + 235) + 65 * (17 + 2 * n) :=
  encode_bytes_bound t

theorem shape_decoder_size (s : Shape) :
    (optionalBytes (fun p : Source => bits p.val.words) (readShape s)).length ≤ (shapeBytes s).length + 1 :=
  readShape_bytes_bound s

theorem trace_decoder_size (e : Encoded) :
    (optionalBytes traceBytes (readTrace e)).length ≤ 65 * (encodedBytes e).length + 1 :=
  readTrace_bytes_bound e

/-- Four finite-machine bounds suffice for the complete compiler obligation on the same CCS. -/
theorem compatible_of_machine_bounds
    (writeTrace : polytime traceBytes encodedBytes encode)
    (parseTrace : polytime encodedBytes (optionalBytes traceBytes) readTrace)
    (writeShape : polytime (fun p : Source => bits p.val.words) shapeBytes shape)
    (parseShape : polytime shapeBytes (optionalBytes (fun p : Source => bits p.val.words)) readShape) :
    OpenCompiler.compatible_compiler :=
  compatible_of_machines writeTrace parseTrace writeShape parseShape

theorem shape_tape_canonical (bytes : List UInt8) (s : Shape) :
    parseShape bytes = some s ↔ bytes = shapeBytes s :=
  parseShape_canonical bytes s

/-- The executable decoder returns the same optional source as the typed decoder on every
serialized CCS, including shapes that do not encode a well-formed source program. -/
theorem shape_tape_result (s : Shape) : decodeStructureBytes (shapeBytes s) =
    optionalBytes (fun p : Source => bits p.val.words) (encoding.readStructure s) :=
  decodeStructureBytes_shape s

/-- The metadata cell reader preserves the remaining tape after selecting its source word. -/
theorem metadata_cell_time {n M : ℕ} :
    polytime (fun x : FqCell Params.v1Modulus n M × List UInt8 => bits [x.1.col.val, x.1.val.val] ++ x.2)
      (fun y : ℕ × List UInt8 => bits [y.1] ++ y.2) (fun x => (readWord x.1, x.2)) :=
  CellReader.read_word_polytime

/-- The finite machine compares a matrix row index to the shape’s metadata cutoff
and returns its decision before the unconsumed bytes. -/
theorem metadata_row_time (s : Shape) (c : FqCell Params.v1Modulus s.rows s.cols) (tail : List UInt8) :
    let lo := (s.rows - 10) / 4 + 4
    Nonempty (Turing.TM2OutputsInTime RowCompare.machine (bits [lo,c.row.val] ++ tail)
      (some ((if lo ≤ c.row.val then (1 : UInt8) else (0 : UInt8)) :: tail)) (RowCompare.compareSteps lo c.row.val)) :=
  RowCompare.metadata_row s c tail

/-- Given the cutoff and the first sparse matrix, one finite machine selects exactly the
source metadata, including on repeated or unordered entries. -/
theorem matrix_metadata_time : polytime MatrixReader.matrixTape bits shapeWords :=
  MatrixReader.shapeWords_polytime

/-- Starting from the ordinary serialized CCS, one finite machine selects the metadata words
for every shape, including repeated or unordered sparse matrix entries. -/
theorem serialized_metadata_time : polytime shapeBytes bits shapeWords :=
  Metadata.shapeWords_polytime

/-- On recovered source words the gate checker enforces the field and wire bounds and returns
the unconsumed source after one valid gate. -/
theorem recovered_gate_time (bound : ℕ) (ws : List ℕ) :
    Nonempty (Turing.TM2OutputsInTime OutputReader.gateMachine (bits (bound :: ws))
      (some (optionalBytes bits (OutputReader.gateRest bound ws)))
      (14 * (bits (bound :: ws)).length + 12 * (MatrixReader.word Params.v1Modulus).length + 32)) :=
  OutputReader.gate_time bound ws

/-- The full shape reader preserves both declared dimensions for source validation. -/
theorem headed_metadata_time : polytime shapeBytes bits (fun S => S.rows :: S.cols :: shapeWords S) :=
  HeadedMetadata.headed_words_polytime

/-- The gate scanner checks each claimed gate and all four outputs. Its bound also applies
when a malformed gate count exceeds the number of physical source words. -/
theorem recovered_program_time (count bound : ℕ) (ws : List ℕ) :
    let tape := bits (count :: bound :: ws)
    Nonempty (Turing.TM2OutputsInTime GateScan.machine tape
      (some [if Validation.scan count bound ws then (1 : UInt8) else (0 : UInt8)])
      ((tape.length + 1) * (GateScan.stage tape.length + 1))) :=
  GateScan.scan_time count bound ws

/-- On every typed CCS shape serialized by shapeBytes, a single finite machine returns exactly
the canonical source or rejection tag specified by readShape. -/
theorem structure_decoder_time : polytime shapeBytes (optionalBytes (fun p : Source => bits p.val.words)) readShape :=
  StructureTime.readShape_polytime

/-- The complete encoded assignment, including malformed source metadata, is decoded in
polynomial time with the same result as the typed trace decoder. -/
theorem trace_decoder_time : polytime encodedBytes (optionalBytes traceBytes) readTrace :=
  TraceTime.readTrace_polytime

theorem source_metadata_writer_time : polytime (fun p : Source => bits p.val.words) id
    (fun p => (List.ofFn (wordCell p.val)).flatMap MatrixReader.cellBytes) :=
  WriterHeader.metadata_polytime

theorem circuit_encoding_of_writer (write : polytime traceBytes encodedBytes encode) :
    OpenCompiler.circuit_encoding encoding :=
  CompilerCCS.circuit_encoding_of_writer write

theorem partial_encodings_of_writer (write : polytime (fun p : Source => bits p.val.words) shapeBytes shape) :
    OpenCompiler.partial_encodings encoding :=
  CompilerCCS.partial_encodings_of_writer write

/-- The two forward encoders are the remaining machine-time obligations for the concrete
Definition 12 compiler. Both decoder costs and the public instance codecs are proved. -/
theorem compatible_of_writers (trace : polytime traceBytes encodedBytes encode)
    (structureWriter : polytime (fun p : Source => bits p.val.words) shapeBytes shape) :
    OpenCompiler.compatible_compiler :=
  CompilerCCS.compatible_of_writers trace structureWriter

/-- Two finite programs write every sparse cell of the first and second matrices, including
the source metadata in the first matrix. Both take the original program bytes as input. -/
theorem factor_matrix_writers : ShapeWriter.Computes ShapeWriter.a ShapeWriter.source (ShapeWriter.payload 0) ∧
    ShapeWriter.Computes ⟨FactorWriter.program true⟩ ShapeWriter.source (ShapeWriter.payload 1) :=
  Forward.factor_payloads

theorem partial_encodings_of_linear_matrix (c : BytePipeline.Routine)
    (write : ShapeWriter.Computes c ShapeWriter.source (ShapeWriter.payload 2)) :
    OpenCompiler.partial_encodings encoding :=
  Forward.partial_of_c c write

/-- The matrix writer supplies the ordered cells of matrix C. The evaluator emits the public
words and assignment on every trace, including a trace whose claimed output is incorrect. -/
theorem compatible_of_linear_matrix_and_evaluator (c evaluator : BytePipeline.Routine)
    (write : ShapeWriter.Computes c ShapeWriter.source (ShapeWriter.payload 2))
    (evaluate : ShapeWriter.Computes evaluator TraceInput.tape TraceWriter.fields) :
    OpenCompiler.compatible_compiler :=
  Forward.compatible_of_c_eval c evaluator write evaluate

/-- A single finite machine writes the complete sparse CCS from the canonical source program,
in polynomial time, including ordered and combined coefficients for aliased wires. -/
theorem structure_encoder_time : polytime (fun p : Source => bits p.val.words) shapeBytes shape :=
  StructureWriter.shape_time

/-- HyperNova Definition 12, partial encodings. The structure and public-instance encoders
and their inverses all have checked polynomial-time machines for the v1 source language. -/
theorem partial_encodings : PartialEncodings encoding :=
  StructureWriter.partial_encodings

theorem compatible_of_evaluator (evaluator : BytePipeline.Routine)
    (evaluate : ShapeWriter.Computes evaluator TraceInput.tape TraceWriter.fields) :
    OpenCompiler.compatible_compiler :=
  StructureWriter.compatible_of_evaluator evaluator evaluate

/-- The full trace encoder writes the structure, public instance and witness assignment in
polynomial time, including on a trace with an incorrect claimed public output. -/
theorem trace_encoder_time : polytime traceBytes encodedBytes encode := complete_trace_time

theorem circuit_encoding : CircuitEncoding encoding := complete_circuit_encoding

/-- One concrete encoding meets the circuit equivalence, partial encoding and row monotonicity
obligations for the v1 source language. The default running instance is in default_instance. -/
theorem compatible_compiler : OpenCompiler.compatible_compiler := compatible_compiler_proved

end ProtogaLattice.Claims.Compiler
