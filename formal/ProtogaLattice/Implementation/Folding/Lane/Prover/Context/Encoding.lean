import ProtogaLattice.Implementation.Folding.Lane.Prover.Setup.Digest
import ProtogaLattice.Implementation.Folding.Lane.Verifier.WireSize

/-!
# Uniform size and polynomial-time construction of the normalized fold circuit and layout
-/

namespace ProtogaLattice.Exec.IVC.LaneCost.FoldProverContext

open CompilerModel CompilerCCS FoldProverSetup KeyCCSAssembly

def body (s : KeyInput) := KeyPreparation.body (clipped s)

def bytes (s : KeyInput) := bits (body s)

theorem matrix_words (s : KeyInput) (l : Fin 4) :
    (KeyCCSWords.matrixWords (clipped s).val l).length ≤ 1+3*2^50 := by
  let a := (clipped s).val
  have size := KeyCCSWords.matrix_size a l
  change (a.lane.dk.cs.mats l).length ≤ 2^25*2^25 at size
  rw [matrix] at size
  have shape := CompilerCCS.flatMap_bound ((package a).mats l ++ appCells a l) KeyCCSWords.cellWords 3 (by intros; rfl)
  change (((package a).mats l ++ appCells a l).flatMap KeyCCSWords.cellWords).length + 1 ≤ _
  omega

theorem body_words (s : KeyInput) : (body s).length ≤ 26 + 12*2^50 + 2^25 := by
  have all := CompilerCCS.flatMap_bound (List.finRange 4) (KeyCCSWords.matrixWords (clipped s).val)
    (1+3*2^50) (fun l _ => matrix_words s l)
  rw [List.length_finRange] at all
  have used :=  occupied_fits s
  have spans := ((Circuit.v1LaneFits_iff_first s.app.room _ _).mp s.app.fits).2.2.1
  change s.app.spans.length = s.app.block.k at spans
  have width : s.app.spans.length ≤ 2^25 := by unfold occupied at used; omega
  change (ccsWords (clipped s).val.lane.dk.cs ++ (Circuit.v1LaneFirstColumn :: s.app.spans.map Span.word)).length ≤ _
  rw [KeyCCSWords.words]
  simp only [List.length_append,List.length_cons,List.length_nil,List.length_map]
  change 2+18+_+1+(s.app.spans.length+1) ≤ _
  omega

theorem size (s : KeyInput) : (bytes s).length ≤ 65 * (26 + 12*2^50 + 2^25) := by
  have words := VerifierWireSize.words_length (body s) 64 (by decide) fun w hw =>
    (KeyPreparation.body_fields (clipped s) w hw).trans_le (by decide)
  have count := body_words s
  change (bits (body s)).length ≤ _
  omega

theorem writer : BytePolynomial.Computes KeyInput.bytes bytes := by
  have both := FoldProverSetupDigest.bounded_ccs.append KeyPreparation.layout_writer
  have b : BytePolynomial.Computes KeyPreparation.input (fun s => bits (KeyPreparation.body s)) := by
    simpa only [KeyPreparation.body,KeyPreparation.bit_append] using both
  exact FoldProverSetupDigest.bounded_request.follow (b.on clipped)

end ProtogaLattice.Exec.IVC.LaneCost.FoldProverContext
