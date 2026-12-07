import ProtogaLattice.Implementation.IVC.Scheme.Update.Input.Dynamic
import ProtogaLattice.Implementation.IVC.Scheme.Update.Input.Seed

/-!
# Recovering the canonical key request and dynamic update fields
-/

namespace ProtogaLattice.Exec.IVC.LaneCost.UpdateInput

open Turing Protocols.IVC BytePipeline CompilerModel.CompilerCCS
open CompilerModel (Update bits fieldWords)

def key (a : Seed.Accepted) : KeyInput :=
  let c := a.val.1
  ⟨fun i => c.seed[i.val]'(by have h := a.property.1; change i.val < a.val.1.seed.length; omega),
    ⟨c.ℓz,c.h8,c.block,c.spans,c.fits⟩⟩

theorem key_seed (a : Seed.Accepted) : List.ofFn (key a).seed = a.val.1.seed := by
  apply List.ext_getElem
  · rw [List.length_ofFn,a.property.1]
  · intro i hi _; rw [List.getElem_ofFn]; rfl

theorem reformatted (a : Seed.Accepted) : Seed.withRawSeed a.val = (key a).bytes ++ dynamic a.val := by
  rw [KeyInput.bytes,key_seed]
  change Seed.withRawSeed a.val = (a.val.1.seed ++ bits ([a.val.1.ℓz,a.val.1.block.k,a.val.1.block.rows.length] ++
    a.val.1.block.rows.flatMap CompilerModel.rowWords ++ a.val.1.spans.length :: a.val.1.spans.map Span.word)) ++ dynamic a.val
  simp only [Seed.withRawSeed,Seed.rest,Seed.restWords,Update.blockWords,dynamic,List.cons_append,List.nil_append,
    ShapeMatrix.bits_cons,ShapeMatrix.bits_append,List.append_assoc]

/-- Reformat the accepted update's textual seed to the actual canonical key request prefix,
preserving the index, public states, advice, and optional clear proof as the suffix. -/
theorem key_and_dynamic : ByteTime.Timed (controlSize Seed.program.tm) (fun a : Seed.Accepted => 2*a.val.inputBytes.length+36)
    (fun a => a.val.inputBytes) (fun a => (key a).bytes ++ dynamic a.val) := by
  simpa only [reformatted] using Seed.affine

def adviceAndPrior (u : Update) := bits (fieldWords u.2.advice) ++ prior u

def publicHeader (u : Update) := [u.2.i] ++ fieldWords u.2.z0 ++ fieldWords u.2.zi

theorem public_count (u : Update) : (publicHeader u).length = 9 := by
  simp only [publicHeader,fieldWords,List.length_append,List.length_map,List.length_ofFn,List.length_singleton]
  rfl

theorem advice_input (u : Update) : dynamic u = bits (publicHeader u) ++ adviceAndPrior u := by
  simp only [dynamic,publicHeader,adviceAndPrior,ShapeMatrix.bits_append,List.append_assoc]

/-- Strip the index and eight public field words, leaving the complete advice and tagged prior. -/
theorem advice_affine : ByteTime.Timed (controlSize dynamicProgram.tm + controlSize (UpdateCount.Header.program 9).tm + 6)
    (fun a : Seed.Accepted => 27*a.val.inputBytes.length+19)
    (fun a => a.val.inputBytes) (fun a => adviceAndPrior a.val) := by
  have second : ByteTime.Timed (controlSize (UpdateCount.Header.program 9).tm)
      (fun a : Seed.Accepted => (bits (publicHeader a.val)).length+1)
      (fun a => dynamic a.val) (fun a => adviceAndPrior a.val) := by
    refine ⟨⟨UpdateCount.Header.program 9⟩,le_rfl,fun a => ?_⟩
    change Nonempty (TM2OutputsInTime (UpdateCount.Header.program 9).tm (dynamic a.val) (some (adviceAndPrior a.val)) _)
    erw [advice_input]; exact UpdateCount.Header.time (publicHeader a.val) (public_count a.val) (adviceAndPrior a.val)
  apply (dynamic_affine.thenRun second).enlarge
  intro a
  let u := a.val
  have spanLen : (dynamic u).length ≤ (UpdateCount.suffix u).length := by
    rw [← span_tape,Spans.tape]; simp only [List.length_append]; omega
  have rowLen : (UpdateCount.suffix u).length ≤ u.inputBytes.length := by
    rw [UpdateCount.input,UpdateCount.record]; simp only [List.length_append]; omega
  have headerLen : (bits (publicHeader u)).length ≤ (dynamic u).length := by
    rw [advice_input,List.length_append]; omega
  change 26*u.inputBytes.length+16+((bits (publicHeader u)).length+1)+2 ≤ 27*u.inputBytes.length+19
  omega

end ProtogaLattice.Exec.IVC.LaneCost.UpdateInput
