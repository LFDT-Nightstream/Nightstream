import ProtogaLattice.Implementation.Folding.Lane.Prover.Context.Encoding
import ProtogaLattice.Implementation.Folding.Lane.Verifier.Compact.Codec

/-!
# Recovering the normalized circuit and layout from their framed words
-/

namespace ProtogaLattice.Exec.IVC.LaneCost.FoldProverContext

open CompilerModel CompilerCCS FoldProverSetup

def circuit (s : KeyInput) : FqCCS Params.v1Modulus (2^25) (2^25) 4 :=
  (clipped s).val.lane.dk.cs

def count (s : KeyInput) := (ccsWords (circuit s)).length

def record (s : KeyInput) := wordBytes 8 (count s) ++ bytes s

theorem body_eq (s : KeyInput) : body s = ccsWords (circuit s) ++ (clipped s).val.lane.layWords := rfl

theorem count_fits (s : KeyInput) : count s < 256^8 := by
  have full := body_words s
  rw [body_eq,List.length_append] at full
  unfold count
  omega

theorem readback (a b : KeyInput) (h : record a = record b) :
    circuit a = circuit b ∧ a.app.spans = b.app.spans := by
  have parts := VerifierCompact.split_fixed ((length_wordBytes 8 (count a)).trans (length_wordBytes 8 (count b)).symm) h
  have countEq := congrArg wordValue parts.1
  rw [wordValue_wordBytes,wordValue_wordBytes,Nat.mod_eq_of_lt (count_fits a),Nat.mod_eq_of_lt (count_fits b)] at countEq
  have words := congrArg readWords parts.2
  change readWords (bits (body a)) = readWords (bits (body b)) at words
  rw [readWords_bits,readWords_bits,body_eq,body_eq] at words
  have fields := VerifierCompact.split_fixed (a:=ccsWords (circuit a)) (b:=ccsWords (circuit b))
    (x:=(clipped a).val.lane.layWords) (y:=(clipped b).val.lane.layWords) countEq words
  exact ⟨ccsWords_injective fields.1,(spanWords_injective fields.2).2⟩

theorem record_writer : BytePolynomial.Computes KeyInput.bytes record := by
  have counted := FoldProverSetupDigest.bounded_ccs.follow (KeyPreparation.length_word.on KeyPreparation.ccs)
  have length := FoldProverSetupDigest.bounded_request.follow (counted.on clipped)
  exact length.append writer

theorem record_size (s : KeyInput) : (record s).length ≤ 8 + 65 * (26 + 12*2^50 + 2^25) := by
  rw [record,List.length_append,length_wordBytes]
  exact Nat.add_le_add_left (size s) 8

end ProtogaLattice.Exec.IVC.LaneCost.FoldProverContext
