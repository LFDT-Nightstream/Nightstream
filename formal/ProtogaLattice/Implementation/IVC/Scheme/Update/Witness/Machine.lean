import ProtogaLattice.Proofs.Compiler.Dimensions.Writer
import ProtogaLattice.Implementation.Machines.Bytecode.BytePolynomial
import ProtogaLattice.Implementation.IVC.Scheme.Update.Witness.Spans.Decode

/-! # Computing application witness fields from the opening and DR-011 request
-/

namespace ProtogaLattice.Exec.IVC.AdaptiveFoldGame.AdaptiveWitnessMachine
open Turing Protocols.IVC BytePipeline Circuit FreshColumnMachine FreshColumnBatch AdaptiveSpanDecode

open LaneCost LaneCost.BytePolynomial CompilerModel CompilerModel.CompilerCCS

abbrev Input := KeyInput × Pair
def bytes (v : Input) := openingBytes (.inl v.2) ++ v.1.bytes

theorem drop_program {α : Type} (f : α → List UInt8) (n : ℕ) :
    Computes f (fun x => (f x).drop n) := by
  refine ⟨⟨CountedWindow.dropProgram n⟩,Polynomial.C (n/1024+1),fun x => ?_⟩
  rw [Polynomial.eval_C]; exact CountedWindow.drop_time n (f x)

theorem request : Computes bytes (fun v => v.1.bytes) := by
  have eqn : (fun v => (bytes v).drop openingSize) = fun v : Input => v.1.bytes := by
    funext v
    rw [bytes,←opening_length v.2.1 v.2.2,List.drop_left]
  exact eqn ▸ drop_program bytes openingSize

theorem tags : Computes bytes (fun v => AdaptiveSpanTape.words v.1.app.spans) := by
  have layout : Computes KeyInput.bytes (fun k => bits k.lane.layWords) := by
    refine ⟨⟨KeyInputLayout.layout⟩,3*Polynomial.X^2+16*Polynomial.X+16,fun k => ?_⟩
    simp only [Polynomial.eval_add,Polynomial.eval_mul,Polynomial.eval_pow,Polynomial.eval_X,Polynomial.eval_ofNat]
    exact KeyInputLayout.layout_time k
  have tail := drop_program (fun k : KeyInput => bits k.lane.layWords) KeyLayoutReader.headBytes.length
  have eqn : (fun k : KeyInput => (bits k.lane.layWords).drop KeyLayoutReader.headBytes.length) =
      fun k => AdaptiveSpanTape.words k.app.spans := by
    funext k
    rw [←KeyInputLayout.selected,List.drop_left]
    rfl
  rw [eqn] at tail
  exact request.follow ((layout.follow tail).on Prod.fst)

attribute [local irreducible] AdaptiveSpanTape.words openingBytes KeyInput.bytes bytes source in
theorem prepare : Computes bytes (fun v => descriptorInput v.1.app v.2 v.1.bytes) := by
  have sep : Computes bytes (fun _ => [255]) := ⟨⟨DimensionWriter.constant _⟩,DimensionWriter.constant_run bytes _⟩
  have rest := drop_program bytes AdaptiveSpanDecode.start
  have eqn : (fun v => (bytes v).drop AdaptiveSpanDecode.start) = fun v : Input => source v.2 ++ v.1.bytes := by
    funext v
    have room : AdaptiveSpanDecode.start ≤ (openingBytes (.inl v.2)).length := by
      rw [opening_length]; decide
    simp [bytes,List.drop_append,source,Nat.sub_eq_zero_of_le room]
  rw [eqn] at rest
  have joined := tags.append (sep.append rest)
  exact joined

def fields (v : Input) := decoded v.1.app (List.ofFn v.1.seed) v.2

theorem compiled_time {α : Type} (m : Compiled) (src dst : α → List UInt8) (t : α → ℕ)
    (run : ∀ x, Nonempty (TM2OutputsInTime m.body.tm (src x) (some (dst x)) (t x)))
    (p : Polynomial ℕ) (bound : ∀ x, t x ≤ p.eval (src x).length) : Computes src dst :=
  ⟨⟨m.body⟩,p,fun x => weaken (run x) (bound x)⟩

theorem words_length (ss : List Span) : (AdaptiveSpanTape.words ss).length = 2*ss.length := by
  induction ss with
  | nil => rfl
  | cons s ss ih => rw [AdaptiveSpanTape.word_cons]; simp only [List.length_cons,ih]; omega

theorem linear_bound (n : ℕ) (bs extra : List UInt8) (tags : List UInt8) (h : tags.length = 2*n) :
    203*n+bs.length+extra.length+9 ≤ (204*Polynomial.X+9 : Polynomial ℕ).eval (tags ++ 255::(bs++extra)).length := by
  simp only [List.length_append,List.length_cons,Polynomial.eval_add,Polynomial.eval_mul,Polynomial.eval_X,Polynomial.eval_ofNat]
  omega

theorem packed_fields : Computes bytes (fun v => (fields v).flatMap FieldMachine.packed) := by
  let src (v : Input) := descriptorInput v.1.app v.2 v.1.bytes
  let dst (v : Input) := (fields v).flatMap FieldMachine.packed
  let t (v : Input) := 203*v.1.app.spans.length+(source v.2).length+v.1.bytes.length+9
  have run (v : Input) : Nonempty (TM2OutputsInTime machine.body.tm (src v) (some (dst v)) (t v)) :=
    decoded_time v.1.app (List.ofFn v.1.seed) v.2 v.1.bytes
  refine prepare.follow (compiled_time machine src dst t run (204*Polynomial.X+9) ?_)
  intro v
  exact linear_bound _ _ _ _ (words_length v.1.app.spans)

end ProtogaLattice.Exec.IVC.AdaptiveFoldGame.AdaptiveWitnessMachine
