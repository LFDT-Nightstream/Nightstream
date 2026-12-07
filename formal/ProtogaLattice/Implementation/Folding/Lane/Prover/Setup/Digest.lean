import ProtogaLattice.Implementation.Folding.Lane.Prover.Setup.Preparation
import ProtogaLattice.Implementation.Folding.Lane.Prover.Input.Encoding

/-!
# Computing the honest fold's public parameters from its original binary request
-/

namespace ProtogaLattice.Exec.IVC.LaneCost.FoldProverSetupDigest

open Turing Protocols.IVC BytePipeline BytePolynomial ByteTime CompilerModel CompilerCCS
open FoldProverSetup (clipped)

theorem fixed (bs : List UInt8) : Computes KeyInput.bytes (fun _ => bs) :=
  ⟨⟨DimensionWriter.constant bs⟩,DimensionWriter.constant_run KeyInput.bytes bs⟩

theorem seed : Computes KeyInput.bytes (fun s => List.ofFn s.seed) := by
  refine ⟨⟨KeyInputMatrix.reader⟩,Polynomial.X+3,fun s => ?_⟩
  simp only [Polynomial.eval_add,Polynomial.eval_X,Polynomial.eval_ofNat]
  exact KeyInputMatrix.reader_time s

theorem after : Computes KeyInput.bytes KeyInputLayout.afterExp := by
  refine ⟨⟨KeyInputLayout.first⟩,Polynomial.X+2,fun s => ?_⟩
  obtain ⟨r⟩ := KeyInputLayout.first_time s
  refine ⟨{r with steps_le_m:=r.steps_le_m.trans ?_}⟩
  simp only [Polynomial.eval_add,Polynomial.eval_X,Polynomial.eval_ofNat,KeyInputLayout.input_form,
    List.length_append,List.length_ofFn,List.length_cons]; omega

theorem bounded_request : Computes KeyInput.bytes (fun s => (clipped s).val.bytes) := by
  have h := seed.append ((fixed (MatrixReader.word 25)).append after)
  have shape (s : KeyInput) : (clipped s).val.bytes =
      List.ofFn s.seed ++ (MatrixReader.word 25 ++ KeyInputLayout.afterExp s) := by
    rw [KeyInputLayout.input_form]; simp only [MatrixReader.word,List.append_assoc,List.singleton_append]; rfl
  simpa only [shape] using h

def afterSeed (s : KeyInput) := MatrixReader.word s.app.logCols ++ s.blockDescription

theorem remove_seed : Computes KeyInput.bytes afterSeed := by
  have h := ByteProgram.feasible ([] : List (ByteProgram.Expr 32)) le_rfl (fun s : KeyInput => List.ofFn s.seed) afterSeed
    (fun _ => []) (fun _ => List.length_ofFn) (fun _ => rfl)
  have shape (s : KeyInput) : List.ofFn s.seed ++ afterSeed s = s.bytes := by
    have r := s.request_after_seed
    rw [KeyCCSHeader.word] at r
    rw [afterSeed,← r,KeyInput.bytes,List.drop_left' (show (List.ofFn s.seed).length=32 from List.length_ofFn)]
  simpa only [shape,List.nil_append] using fromFixed h

theorem exponent : Computes KeyInput.bytes (fun s => bits [s.app.logCols]) := by
  apply remove_seed.follow
  refine ⟨⟨DimensionWriter.program false 0 [44]⟩,2*Polynomial.X+4,fun s => ?_⟩
  have h := DimensionWriter.time false 0 [44] 0 s.app.logCols s.blockDescription
  simp only [Polynomial.eval_add,Polynomial.eval_mul,Polynomial.eval_X,Polynomial.eval_ofNat,KeyCCSHeader.word]
  change Nonempty (TM2OutputsInTime (DimensionWriter.program false 0 [44]).tm (afterSeed s) (some (MatrixReader.word s.app.logCols)) (2*(afterSeed s).length+4))
  simpa only [DimensionWriter.skipped,Bool.false_eq_true,ite_false,List.nil_append,Fin.val_zero,Nat.add_zero,afterSeed,MatrixReader.word] using h

theorem dimension : Computes KeyInput.bytes (fun s => KeyDigestInput.encoded [2^s.app.logCols]) := by
  have m := fromTime (KeyCompactDimension.run Params.v1Modulus) Polynomial.X (by intro x; simp)
  have atExponent := m.on (fun s : KeyInput => (s.app.logCols,([] : List UInt8)))
  simp only [KeyCompactDimension.input,KeyCompactDimension.output,List.append_nil] at atExponent
  have form (s : KeyInput) : KeyDigestInput.encoded [2^s.app.logCols] =
      wordBytes 8 (KeyCompactDimension.power Params.v1Modulus s.app.logCols).val := by simp [KeyDigestInput.encoded,Duplex.bytesOfElems,KeyCompactDimension.power]
  simp only [form]
  exact exponent.follow atExponent

def sparseTail (s : KeyInput) := (ccsWords (clipped s).val.lane.dk.cs).drop 2 ++ s.lane.layWords

theorem bounded_ccs : Computes KeyPreparation.input (fun s => bits (KeyPreparation.ccs s)) :=
  KeyCCSWriter.ccs_writer fun l => KeyCellEnumeration.from_raw_rows l fun i _ => BoundedKeyPreparation.raw_row l i

theorem encoded_append (a b : List ℕ) : KeyDigestInput.encoded (a++b) = KeyDigestInput.encoded a ++ KeyDigestInput.encoded b := by
  simp only [KeyDigestInput.encoded,Duplex.bytesOfElems,List.map_append,List.flatMap_append]

theorem start_words (s : KeyInput) : ccsWords s.lane.dk.cs = [2^25,KeyCCSAssembly.Cols s] ++ (ccsWords s.lane.dk.cs).drop 2 := by
  rw [KeyCCSWords.words]
  simp only [List.cons_append,List.nil_append,List.drop_succ_cons,List.drop_zero]

theorem layout_form (s : KeyInput) : s.lane.layWords = spanWords Circuit.v1LaneFirstColumn s.app.spans := rfl

theorem same_layout (s : KeyInput) : (clipped s).val.lane.layWords = s.lane.layWords := by
  simp only [layout_form]; rfl

theorem bounded_body (s : KeyInput) : KeyPreparation.body (clipped s) = [2^25,2^25] ++ sparseTail s := by
  unfold KeyPreparation.body KeyPreparation.ccs KeyPreparation.layout sparseTail
  rw [same_layout]
  have eq := congrArg (· ++ s.lane.layWords) (start_words (clipped s).val)
  exact eq.trans (List.append_assoc ..)

theorem prefix_len : (KeyDigestInput.encoded [2^25,2^25]).length = 16 := by
  simp only [KeyDigestInput.encoded,Duplex.bytesOfElems,SeededKeyMatrix.uniform_length _ _ 8 (fun _ => length_wordBytes ..),List.length_map,List.length_cons,List.length_nil]

theorem consume_prefix {α : Type} (input tail : α → List UInt8) (header : List UInt8)
    (width : header.length = 16) (full : Computes input (fun a => header ++ tail a)) : Computes input tail := by
  have trim := ByteProgram.feasible ([] : List (ByteProgram.Expr 16)) le_rfl (fun _ : α => header)
    tail (fun _ => []) (fun _ => width) (fun _ => rfl)
  simp only [List.nil_append] at trim
  exact full.follow (fromFixed trim)

theorem bounded_raw : Computes KeyPreparation.input (fun s => KeyDigestInput.encoded (KeyPreparation.body s)) := by
  apply BytePolynomial.Computes.follow (last := KeyPreparation.encode_body)
  simpa only [KeyPreparation.body,KeyPreparation.bit_append] using bounded_ccs.append KeyPreparation.layout_writer

theorem body_from_request : Computes KeyInput.bytes (fun s => KeyDigestInput.encoded (KeyPreparation.body (clipped s))) :=
  bounded_request.follow (bounded_raw.on clipped)

theorem tail_bytes : Computes KeyInput.bytes (fun s => KeyDigestInput.encoded (sparseTail s)) := by
  apply consume_prefix _ _ _ prefix_len
  have shape (s : KeyInput) : KeyDigestInput.encoded (KeyPreparation.body (clipped s)) =
      KeyDigestInput.encoded [2^25,2^25] ++ KeyDigestInput.encoded (sparseTail s) :=
    (congrArg KeyDigestInput.encoded (bounded_body s)).trans (encoded_append ..)
  exact (congrArg (Computes KeyInput.bytes) (funext shape)).mp body_from_request

theorem tag_counts (s : KeyInput) : KeyTagFrames.src (clipped s).val = KeyTagFrames.src s := by
  have length : (ccsWords (clipped s).val.lane.dk.cs).length = (ccsWords s.lane.dk.cs).length := by
    have original := congrArg List.length (start_words s)
    have compact := congrArg List.length (start_words (clipped s).val)
    rw [FoldProverSetup.ccs_tail] at original
    simpa only [List.length_append,List.length_cons,List.length_nil] using compact.trans original.symm
  simp only [KeyTagFrames.src,KeyTagFrames.ccs,KeyTagFrames.layout,length,same_layout]

theorem counts : Computes KeyInput.bytes KeyTagFrames.src := by
  have read := (bounded_ccs.follow (KeyPreparation.length_word.on KeyPreparation.ccs)).append
    (KeyPreparation.layout_writer.follow (KeyPreparation.length_word.on KeyPreparation.layout))
  have h : Computes KeyInput.bytes (fun s => KeyTagFrames.src (clipped s).val) := bounded_request.follow (read.on clipped)
  simpa only [tag_counts] using h

theorem payload : Computes KeyInput.bytes KeyParameterDigest.payload := by
  have setup := seed.follow (fromFixed KeyDigestInput.setup_feasible)
  have params := setup.append ((fixed (KeyDigestInput.encoded [2^25])).append (dimension.append tail_bytes))
  have form (s : KeyInput) : KeyParameterDigest.payload s = (KeyDigestInput.encoded (KeyDigestInput.setup s) ++
      (KeyDigestInput.encoded [2^25] ++ (KeyDigestInput.encoded [2^s.app.logCols] ++ KeyDigestInput.encoded (sparseTail s)))) := by
    rw [KeyParameterDigest.payload,FoldProverSetup.digest_words]
    simp only [KeyCCSAssembly.Cols,← encoded_append,sparseTail,List.cons_append,List.nil_append]
  exact (congrArg (Computes KeyInput.bytes) (funext form)).mpr params

theorem digest : Computes KeyInput.bytes (fun s => s.lane.pp) := by
  have actual : Computes KeyInput.bytes KeyParameterDigest.src := counts.append payload
  exact actual.follow (fromTime KeyParameterDigest.linear (22*Polynomial.X+3200) (by intro s; simp))

theorem prover_digest : Computes ProverInput.bytes (fun p => p.setup.lane.pp) :=
  FoldProverInput.setup.follow (digest.on ProverInput.setup)

end ProtogaLattice.Exec.IVC.LaneCost.FoldProverSetupDigest
