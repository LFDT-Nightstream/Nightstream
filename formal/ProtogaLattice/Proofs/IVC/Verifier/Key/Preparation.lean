import ProtogaLattice.Implementation.IVC.Verifier.Key.Words.Count
import ProtogaLattice.Implementation.Machines.Bytecode.BytePolynomial
import ProtogaLattice.Implementation.IVC.Compiler.Shape.Matrix

/-!
# Deriving full bounded v1 key preparation from the assembled CCS writer
-/

namespace ProtogaLattice.Exec.IVC.LaneCost.KeyPreparation

open Turing Protocols.IVC BytePipeline ByteTime BytePolynomial CompilerModel

def input (s : BoundedKeyInput) := s.val.bytes
def ccs (s : BoundedKeyInput) := ccsWords s.val.lane.dk.cs
def layout (s : BoundedKeyInput) := s.val.lane.layWords
def body (s : BoundedKeyInput) := ccs s ++ layout s

theorem layout_writer : Computes input (fun s => bits (layout s)) := by
  have t : Timed 3000 (fun s => 3*(input s).length^2+16*(input s).length+16) input (fun s => bits (layout s)) :=
    ⟨⟨KeyInputLayout.layout⟩,KeyInputLayout.layout_control,fun s => KeyInputLayout.layout_time s.val⟩
  exact fromTime t (3*Polynomial.X^2+16*Polynomial.X+16) (by intro s; simp)

theorem seed : Computes input (fun s => List.ofFn s.val.seed) := by
  have t : Timed 911 (fun s => (input s).length+3) input (fun s => List.ofFn s.val.seed) :=
    ⟨⟨KeyInputMatrix.reader⟩,KeyInputMatrix.reader_cost.le,fun s => KeyInputMatrix.reader_time s.val⟩
  exact fromTime t (Polynomial.X+3) (by intro s; simp)

theorem body_fields (s : BoundedKeyInput) (w : ℕ) (hw : w ∈ body s) : w < Params.v1Modulus := by
  rcases List.mem_append.mp hw with hc|hl
  · exact KeyCCSWords.canonical s w hc
  · change w ∈ Circuit.v1LaneFirstColumn :: s.val.app.spans.map Span.word at hl
    rcases List.mem_cons.mp hl with rfl|hl
    · decide
    · obtain ⟨p,_,rfl⟩ := List.mem_map.mp hl
      cases p <;> decide

def elems (s : BoundedKeyInput) := (body s).map (Fin.ofNat Params.v1Modulus)

theorem field_text (s : BoundedKeyInput) : KeyWordStream.bits (elems s) = bits (body s) := by
  unfold KeyWordStream.bits elems
  rw [List.map_map]
  apply congrArg bits
  conv_rhs => rw [← List.map_id (body s)]
  apply List.map_congr_left
  intro w hw
  exact Nat.mod_eq_of_lt (body_fields s w hw)

theorem encode_body : Computes (fun s => bits (body s)) (fun s => KeyDigestInput.encoded (body s)) := by
  have h := fromTime KeyWordStream.raw (301*Polynomial.X+6) (by
    intro xs
    have count := CompilerCCS.ShapeMatrix.count_le_bits (xs.map Fin.val)
    simp only [List.length_map] at count
    simp only [Polynomial.eval_add,Polynomial.eval_mul,Polynomial.eval_ofNat,Polynomial.eval_X,KeyWordStream.bits]
    omega)
  change Computes (fun s => bits (body s)) (fun s => Duplex.bytesOfElems (elems s))
  exact (show (fun s => KeyWordStream.bits (elems s)) = (fun s => bits (body s)) from funext field_text) ▸ h.on elems

theorem length_word : Computes bits (fun ws => wordBytes 8 ws.length) :=
  fromTime KeyWordCount.run (3*Polynomial.X+6) (by intro ws; simp)

theorem bit_append (xs ys : List ℕ) : bits (xs++ys)=bits xs ++ bits ys := by simp only [bits,List.flatMap_append]

theorem digest (C : Computes input (fun s => bits (ccs s))) : Computes input (fun s => s.val.lane.pp) := by
  have both : Computes input (fun s => bits (body s)) := by simpa only [body,bit_append] using C.append layout_writer
  have counts : Computes input (fun s => KeyTagFrames.src s.val) :=
    (C.follow (length_word.on ccs)).append (layout_writer.follow (length_word.on layout))
  have setup := seed.follow ((fromFixed KeyDigestInput.setup_feasible).on Subtype.val)
  have preimage := counts.append (setup.append (both.follow encode_body))
  have combine (s : BoundedKeyInput) : KeyDigestInput.encoded (KeyDigestInput.setup s.val) ++ KeyDigestInput.encoded (body s)
      = KeyParameterDigest.payload s.val := by
    simp only [KeyParameterDigest.payload,KeyDigestInput.words,body,ccs,layout,KeyDigestInput.encoded,Duplex.bytesOfElems,
      List.map_append,List.flatMap_append,List.append_assoc]
  simp only [combine] at preimage
  have h := fromTime KeyParameterDigest.linear (22*Polynomial.X+3200) (by intro s; simp)
  exact preimage.follow (h.on Subtype.val)

theorem complete (C : Computes input (fun s => bits (ccs s))) :
    ∃ (control : ℕ) (time : Polynomial ℕ), computesWithin control input (fun s => s.val.keyBytes) (fun s => time.eval (input s).length) := by
  have m := seed.follow ((fromFixed SeededKeyMatrix.matrix).on Subtype.val)
  have h := (((digest C).append (C.append layout_writer)).append m)
  have form (s : BoundedKeyInput) : (s.val.lane.pp ++ (bits (ccs s) ++ bits (layout s))) ++ SeededKeyMatrix.matrixBytes s.val = s.val.keyBytes := by
    rw [← bit_append]; rfl
  simpa only [form] using h.realizes

end ProtogaLattice.Exec.IVC.LaneCost.KeyPreparation
