import ProtogaLattice.Proofs.Security.Evidence.TabulatedAdvantage
import ProtogaLattice.Claims.Security.Open.Cost
import ProtogaLattice.Claims.Security.Open.Compiler
import ProtogaLattice.Implementation.IVC.Scheme.Update.Registered.Driver
import ProtogaLattice.Implementation.Folding.Lane.Verifier.SuccinctFold
import ProtogaLattice.Implementation.Folding.Lane.Prover.Machine
import ProtogaLattice.Implementation.Folding.Lane.Prover.Input.IndexSemantics
import ProtogaLattice.Implementation.Folding.Lane.Verifier.Prefix
import ProtogaLattice.Proofs.Cost.Update.Coefficient
import ProtogaLattice.Implementation.IVC.Scheme.Update.Input.Encoding
import ProtogaLattice.Proofs.IVC.Scheme.Update.Size
import ProtogaLattice.Proofs.IVC.Verifier.Key.Layout.Size
import ProtogaLattice.Implementation.IVC.Verifier.Key.Layout.Dimension
import ProtogaLattice.Proofs.IVC.Verifier.Key.Digest.ParameterDigest
import ProtogaLattice.Proofs.IVC.Verifier.Key.BoundedPreparation
import ProtogaLattice.Proofs.IVC.Verifier.Key.Layout.CompactDimension
import ProtogaLattice.Implementation.IVC.Verifier.Clear.ProofBytes
import ProtogaLattice.Implementation.IVC.Verifier.Key.Sampler
import ProtogaLattice.Proofs.IVC.Verifier.Key.Input.Matrix
import ProtogaLattice.Proofs.IVC.Verifier.Key.Input.Layout

/-!
# HyperNova Definitions 7–8 and preprocessing the serialized v1 key
-/

namespace ProtogaLattice.Claims.Cost

/-- With unbounded column exponents, binary exponent encoding prevents any polynomial bound
in the compact request length. The proof uses an empty application with a valid 32-byte seed. -/
theorem unbounded_key_preparation (control : ℕ) (time : Polynomial ℕ) :
    ¬ OpenCost.key_preparation control time :=
  Exec.IVC.LaneCost.key_preparation_impossible control time

open Exec.IVC.LaneCost Exec.IVC.CompilerModel

attribute [local instance] Exec.Circuit.fact_nonSquare_v1

/-- One finite machine computes the complete v1 key from the compact setup request for all
Rust-supported column exponents. Its polynomial bound uses the fixed v1 row and column caps. -/
theorem bounded_key_preparation : ∃ (control : ℕ) (time : Polynomial ℕ),
    OpenCost.bounded_key_preparation control time :=
  BoundedKeyPreparation.bounded

/-- A single preprocessor computes the 32-byte verification key for every fitting v1 request,
including unbounded column exponents. The online bound charges each byte beyond 5,952 and
the complete lookup table is charged to finite control. -/
theorem succinct_fold : ∃ (prepControl : ℕ) (prep : Polynomial ℕ),
    OpenCost.succinct_fold prepControl VerifierTableCost.control prep (Polynomial.C 31048) (Polynomial.C 5952) :=
  SuccinctFold.succinct

/-- This particular online machine has a label for every full 31,048-byte prefix. -/
theorem succinct_fold_table_size : 2^248384 ≤ VerifierTableCost.control :=
  SuccinctFold.control_lower

/-- From every typed prover request, one polynomial-time machine writes the honest proof,
next accumulator, opening and full successor index. Its body uses a fixed finite table. -/
theorem fold_prover : ∃ (control : ℕ) (time : Polynomial ℕ), OpenCost.fold_prover control time :=
  FoldProverMachine.polynomial

/-- The body subroutine used by this construction allocates a distinct label for every
possible full-length normalized input, including byte strings outside the typed image. -/
theorem fold_prover_table_size : 256^878201930055182790 ≤
    Protocols.IVC.controlSize (VerifierPrefixTable.program FoldProverBodyTable.table).tm :=
  FoldProverMachine.table_size

theorem fold_prover_digest : BytePolynomial.Computes ProverInput.bytes (fun p => p.setup.lane.pp) :=
  FoldProverSetupDigest.prover_digest

theorem fold_prover_successor : BytePolynomial.Computes ProverInput.bytes
    (fun p => bits [(p.setup.lane.fold p.state).2.index]) :=
  FoldProverInput.successor

theorem fold_prover_transcript_index : BytePolynomial.Computes ProverInput.bytes (fun p => Exec.wordBytes 8 p.state.run.index) :=
  FoldProverInput.IndexBytes.absorbed_index

theorem fold_prover_index_output (p : ProverInput) :
    p.output = FoldProverInput.IndexSemantics.body p.setup.lane
      (FoldProverInput.IndexSemantics.setIndex p.setup.lane p.state (Exec.wordValue (Exec.wordBytes 8 p.state.run.index))) ++
      bits [p.state.run.index+1] :=
  FoldProverInput.IndexSemantics.canonical_output p

theorem fold_circuit_writer : BytePolynomial.Computes KeyInput.bytes FoldProverContext.bytes :=
  FoldProverContext.writer

/-- After the seed, the dimension converter consumes the exponent, writes the full dimension
and preserves the block description for every column exponent accepted by Rust. -/
theorem bounded_dimension_conversion :
    computesWithin 335 (fun s : BoundedKeyInput => s.val.bytes.drop 32)
      (fun s => bits [2 ^ s.val.app.logCols] ++ s.val.blockDescription) (fun _ => 37) :=
  dimensionMachine_key_input

open Protocols.IVC

theorem verifier_message_prefix (s : KeyInput) (c : CheckArgs s.lane) :
    Check.output ⟨s, { c with message := c.message.take 5953 }⟩ = Check.output ⟨s, c⟩ :=
  check_message_prefix s c

theorem message_prefix_time :
    computesWithin (controlSize (ReadPrefix.machine 5953)) id (List.take 5953)
      (fun bytes => 11909 + (bytes.length - 5953)) :=
  Exec.IVC.LaneCost.message_prefix_time

/-- Extending any accepted v1 prefix writes the tag and the entire clear decider witness. -/
theorem clear_update_bytes (u : Update) (accepted : u.Accepted) :
    u.nextBytes.length = 268466001 :=
  update_size u accepted

theorem clear_update_output_budget (u : Update) (accepted : u.Accepted)
    (m : Turing.TM2ComputableAux UInt8 UInt8) (steps : ℕ)
    (run : Turing.TM2OutputsInTime m.tm (u.inputBytes.map m.inputAlphabet.symm)
      (some (u.nextBytes.map m.outputAlphabet.symm)) steps) :
    268466001 ≤ u.inputBytes.length + steps * controlSize m.tm :=
  update_output_budget u accepted m steps run

/-- The honest prover’s serialized output fits within the length of its request on every state. -/
theorem fold_prover_output_size (p : ProverInput) : p.output.length ≤ p.bytes.length :=
  fold_output_le_input p

/-- Given the 672 bytes squeezed for one entry, a finite machine produces exactly its
serialized v1 ring element, including rejection and the specified zero-padding rule. -/
theorem key_element_time :
    computesWithin 3560
      (fun x : KeyInput × Fin 17 × Fin (2 ^ 19) => KeySampler.shakeBytes x.1 x.2.1 x.2.2)
      (fun x => Exec.RqC.encode (x.1.lane.key x.2.1 x.2.2)) (fun _ => 662) :=
  KeySampler.key_element_machine

/-- On the serialized 200-byte Keccak state, this fixed program computes the full FIPS 202
χ layer. Its single TM2 transition includes every byte operation in the finite control. -/
theorem keccak_chi_time :
    computesWithin 54773 (Exec.Keccak.rateBytes 200)
      (fun a => Exec.Keccak.rateBytes 200 (Exec.Keccak.chi a)) (fun _ => 1) :=
  KeccakMachine.chi_machine

/-- All 24 Keccak-f[1600] rounds on the serialized state, with the actual round constants and
an arbitrary suffix. The control bound includes the expression tree of every round. -/
theorem keccak_permutation_time :
    computesWithin 2821520
      (fun p : Array UInt64 × List UInt8 => Exec.Keccak.rateBytes 200 p.1 ++ p.2)
      (fun p => Exec.Keccak.rateBytes 200 (Exec.Keccak.keccakF p.1) ++ p.2) (fun _ => 25) :=
  KeccakMachine.permutation_time

/-- From the 32-byte seed and little-endian row and column, one finite machine computes the
corresponding 512 bytes in the actual prepared key, including the four SHAKE output blocks. -/
theorem seeded_key_entry_time :
    computesWithin 11660901 SeededKeyEntry.address
      (fun x => (x.1.keyBytes.drop (KeySampler.entryOffset x.1 x.2.1 x.2.2)).take 512) (fun _ => 788) :=
  SeededKeyEntry.serialized_entry_machine

/-- From the ordinary serialized setup request, one finite machine writes all 17 rows of
the prepared commitment matrix, in their key serialization order. -/
theorem prepared_matrix_time :
    computesWithin 796008043 KeyInput.bytes (fun s => s.keyBytes.drop (KeySampler.keyStart s))
      (fun s => s.bytes.length + 11613503498) :=
  KeyInputMatrix.prepared_matrix_from_input

/-- The layout machine recovers the prepared key's serialized layout words from the request. -/
theorem prepared_layout_time :
    computesWithin 3000 KeyInput.bytes (fun s => bits s.lane.layWords)
      (fun s => 3 * s.bytes.length ^ 2 + 16 * s.bytes.length + 16) :=
  KeyInputLayout.layout_machine

theorem digest_setup_words_time :
    computesWithin 9285 (fun s : KeyInput => List.ofFn s.seed)
      (fun s => (KeyDigestInput.encoded (KeyDigestInput.words s)).take 80) (fun _ => 1) :=
  KeyDigestInput.setup_machine

/-- On the 1,024 bits of the actual v1 duplex state, one finite program performs all
30 Poseidon2 rounds. Its control bound sums the sizes of the compiled round circuits. -/
theorem poseidon_permutation_time :
    computesWithin KeyPoseidon.permutationCost
      (fun s : Exec.Duplex.Block Params.v1Modulus => KeyFieldProgram.encode (KeyPoseidonRound.state (Exec.Duplex.ofBlock s)))
      (fun s => KeyFieldProgram.encode (KeyPoseidonRound.state (Exec.Duplex.ofBlock (Exec.Duplex.v1.permute s)))) (fun _ => 91) :=
  KeyPoseidon.duplex_permutation

/-- The pre-squeeze block determines the actual 32-byte public-parameter digest. The bound
includes the v1 permutation and conversion of its first four field elements to bytes. -/
theorem prepared_digest_squeeze_time : computesWithin (KeyPoseidon.permutationCost+268869+6)
    (fun s : KeyInput => KeyFieldProgram.encode (KeyPoseidonRound.state (Exec.Duplex.ofBlock (KeyDigestOutput.absorbed s).block)))
    (fun s => s.lane.pp) (fun _ => 94) :=
  KeyDigestOutput.digest_machine

/-- From the tagged initial state and the complete padded rate-block stream, one machine
computes the deployed 32-byte parameter digest on an application of any supported length. -/
theorem prepared_digest_absorption_time : computesWithin KeyDigestHash.control KeyDigestHash.src
    (fun s => s.lane.pp) (fun s => (KeyDigestHash.rates s).length * 1188 + 6) :=
  KeyDigestHash.machine

/-- From the two encoded parameter counts and padded field words, this machine derives the
domain tag with SHAKE256 and writes the 32-byte v1 public-parameter digest. -/
theorem tagged_parameter_digest_time : computesWithin KeyDigestPrepared.control KeyDigestPrepared.src
    (fun s => s.lane.pp) (fun s => (KeyDigestHash.rates s).length * 1188 + 82) :=
  KeyDigestPrepared.machine

/-- On the two parameter counts and canonical unpadded bytes of the setup, CCS and layout,
one finite machine computes the 32-byte v1 digest in time linear in this input length. -/
theorem parameter_digest_time : computesWithin KeyParameterDigest.control KeyParameterDigest.src
    (fun s => s.lane.pp) (fun s => 22 * (KeyParameterDigest.src s).length + 3200) :=
  KeyParameterDigest.machine

/-- Each of the four key matrices consists of the fixed v1 F′ rows and the application's
sparse cells, in serialized order, for every fitting block. -/
theorem setup_ccs_matrix (s : KeyInput) (l : Fin 4) :
    s.lane.dk.cs.mats l = (KeyCCSAssembly.package s).mats l ++ KeyCCSAssembly.appCells s l :=
  KeyCCSAssembly.matrix s l

/-- Each sparse-cell writer receives the ordinary bounded request. Given these four writers,
a single polynomial-time machine produces the complete serialized key. -/
theorem bounded_key_of_cell_writers
    (write : ∀ l, BytePolynomial.Computes KeyPreparation.input (fun s => KeyCCSWriter.application s l)) :
    ∃ (control : ℕ) (time : Polynomial ℕ), OpenCost.bounded_key_preparation control time :=
  KeyCCSWriter.key write

/-- From the exponent after the seed, write the digest field word for the column dimension
and retain the block description. The control bound counts the finite residue table. -/
theorem compact_dimension_digest : computesWithin (KeyCompactDimension.control Params.v1Modulus)
    (fun s : KeyInput => s.bytes.drop 32)
    (fun s => KeyDigestInput.encoded [2^s.app.logCols] ++ s.blockDescription)
    (fun s => (s.bytes.drop 32).length) :=
  KeyCompactDimension.request_machine

/-- Parsing a tagged prior proof recognizes exactly its canonical update-wire encoding,
including the empty prefix tag. -/
theorem clear_update_decoder (c : Configuration) (bs : List UInt8)
    (p : Option (FinalProof c.lane.types c.lane.types.RunningWitness)) :
    Exec.IVC.ClearProofCodec.tagged c.lane (by decide) bs = some p ↔ optionalBytes c.lane.clearProofBytes p = bs :=
  Exec.IVC.ClearProofCodec.update c bs p

/-- On every typed request, one 266-control machine returns the complete tagged prior proof
within one transition per input byte plus one. -/
theorem update_prior_time : ByteTime.Timed 266 (fun u => u.inputBytes.length+1) Update.inputBytes UpdateInput.prior :=
  UpdateInput.prior_affine

/-- On accepted requests, one machine returns the complete span list and all subsequent bytes. -/
theorem update_fields_after_rows (u : Update) (accepted : u.Accepted) :
    Nonempty (Turing.TM2OutputsInTime UpdateCount.suffixProgram.tm u.inputBytes (some (UpdateCount.suffix u))
      (20*u.inputBytes.length+8)) :=
  UpdateCount.suffix_time u accepted

/-- Select any row's linear form, including repeated terms and arbitrary column indices.
The result encodes the zero form for an absent row. -/
theorem update_row_form (l : Fin 4) (i : ℕ) (u : Update) (accepted : u.Accepted) :
    Nonempty (Turing.TM2OutputsInTime (UpdateCount.formProgram l i).tm u.inputBytes
      (some (KeyRowParser.formBytes (UpdateCount.formAt l i u))) (24*u.inputBytes.length+14)) :=
  UpdateCount.form_time l i u accepted

/-- Recover the index, both public states, private advice and complete prior from an accepted update. -/
theorem update_dynamic_time (u : Update) (accepted : u.Accepted) :
    Nonempty (Turing.TM2OutputsInTime UpdateInput.dynamicProgram.tm u.inputBytes (some (UpdateInput.dynamic u))
      (26*u.inputBytes.length+16)) :=
  UpdateInput.dynamic_time u accepted

/-- Convert the accepted update's ASCII seed words into the original 32 raw seed bytes and
preserve the exponent, block, span list and dynamic input. -/
theorem update_key_and_dynamic : ByteTime.Timed (controlSize UpdateInput.Seed.program.tm)
    (fun u : UpdateInput.Seed.Accepted => 2*u.val.inputBytes.length+36)
    (fun u => u.val.inputBytes) (fun u => (UpdateInput.key u).bytes ++ UpdateInput.dynamic u.val) :=
  UpdateInput.key_and_dynamic

/-- Sum every term for a fixed column of a fixed row, including duplicates and the column-zero
constant, in affine time on the entire accepted request. -/
theorem update_row_coefficient (l : Fin 4) (i c : ℕ) :
    UpdateCount.Affine (fun u : UpdateCount.AcceptedUpdate => u.val.inputBytes)
      (fun u => CompilerCCS.FieldMachine.packed ((UpdateCount.formAt l i u.val).coeffAt c)) :=
  UpdateCount.update_coefficient l i c

/-- One finite machine writes the complete next clear proof for every accepted original
request in affine time, including the setup, application, layout, advice and prior proof.
Its construction charges a lookup table over full dynamic prefixes to finite control
(`update_table_size`, at least `256^287424109959450640` control units). -/
theorem uniform_update_time : OpenCompiler.uniform_update_time :=
  UpdateMachine.uniform

open RegisteredUpdateTime in
/-- For a fixed configuration, a finite machine writes the entire next clear proof for each
accepted update in at most 27 transitions per encoded input byte plus 19. Its lookup table
uses a separate label for every full-width dynamic prefix. Constructing the table is outside
the per-request bound. -/
theorem registered_update_cost (c : Configuration) :
    ByteTime.Timed (control c) (fun r : Request c => 27*(accepted r).val.inputBytes.length + 19)
      (fun r => (accepted r).val.inputBytes) (fun r => (accepted r).val.nextBytes) ∧
    256^(bound c) ≤ controlSize (VerifierPrefixTable.program (table c)).tm ∧ bound c ≤ 2189310258 :=
  costs c

open RegisteredUpdateTime RegisteredUpdateSequence in
/-- One machine serves the whole sequence for a fixed registration. Starting at any accepted
prefix, valid advice through index 63 produces successive clear proofs. The invocations
together take at most 27 transitions per supplied request byte plus 19 per call. -/
theorem registered_sequence_cost (c : Configuration) :
    ∃ m : BytePipeline.Routine, controlSize m.machine ≤ control c ∧ ∀ (r : Request c) ws,
      r.val.i + ws.length < 64 → ValidAdvice r.val ws → TimedCalls m c (requests r.val ws) :=
  sequence_time c


/-- One byte machine computes the new index, initial state and successor state from the
dynamic request fields for every configuration. The next state is the first four advice words. -/
theorem update_header_cost :
    BytePolynomial.Computes UpdateInput.dynamic RegisteredUpdateHeader.nextHeader :=
  RegisteredUpdateHeader.header

open RegisteredUpdateDriver in
/-- One polynomial-time machine per registered configuration produces an accepted final
clear proof from one accepted initial request and framed valid advice. The 64-step cap
bounds the dispatch depth. Its finite control includes precomputed lookup tables exponential
in the bounded configuration width. -/
theorem registered_driver_cost (c : Configuration) :
    BytePolynomial.Computes Batch.bytes (fun b : Batch c => Update.nextBytes ⟨c,b.last⟩) ∧
      ∀ b : Batch c, AcceptedOutput c b.last (Update.nextBytes ⟨c,b.last⟩) :=
  verified_driver c

/-- The fixed lookup table in the affine update construction carries this many finite-control
units. The bound concerns this construction at the v1 dimensions. -/
theorem update_table_size : 256^287424109959450640 ≤
    controlSize (VerifierPrefixTable.program UpdateSnapshotMachine.table).tm :=
  UpdateSnapshotMachine.table_size

open Exec.IVC.AdaptiveFoldGame in
/-- A bound for explicit instruction tables at the translated budget suffices for every
solver admitted by the structural machine profile. -/
theorem table_budget_for_evidence {event p δ}
    (bound : TabulatedAdvantage.BoundedEvidence event (TabulatedControl.translated p) δ) :
    BoundedSuccess event p δ :=
  TabulatedAdvantage.structural_of_translated_evidence bound

end ProtogaLattice.Claims.Cost
