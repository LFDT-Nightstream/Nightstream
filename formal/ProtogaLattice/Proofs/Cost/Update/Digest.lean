import ProtogaLattice.Proofs.Cost.Update.Circuit

/-!
# Recovering the original v1 parameter digest across column exponents
-/

namespace ProtogaLattice.Exec.IVC.LaneCost.UpdateCount

open Turing Protocols.IVC BytePipeline CompilerModel CompilerCCS
open FoldProverSetup (clipped)
open FoldProverSetupDigest (start_words layout_form)

def dimension (s : KeyInput) : F := Fin.ofNat Params.v1Modulus (2^s.app.logCols)

def residue (u : Update) := wordBytes 8 (KeyCompactDimension.power Params.v1Modulus u.1.ℓz).val

theorem residue_time : Affine (fun u : AcceptedUpdate => u.val.inputBytes) (fun u => residue u.val) := by
  let input (u : AcceptedUpdate) := u.val.inputBytes
  let head (u : AcceptedUpdate) := bits [u.val.1.ℓz]
  have first : Affine input head := by
    refine ⟨_,2,4,⟨DimensionWriter.program false 0 [44]⟩,le_rfl,fun a => ?_⟩
    let u := a.val
    let tail := MatrixReader.word u.1.seed.length ++ (bits (u.1.seed.map UInt8.toNat) ++ UpdateInput.Seed.rest u)
    have src : u.inputBytes = MatrixReader.word u.1.ℓz ++ tail := (UpdateInput.Seed.input_eq u).symm
    have r := DimensionWriter.time false 0 [44] 0 u.1.ℓz tail
    change Nonempty (TM2OutputsInTime (DimensionWriter.program false 0 [44]).tm u.inputBytes (some (bits [u.1.ℓz])) (2*u.inputBytes.length+4))
    rw [src]
    simpa only [DimensionWriter.skipped,Bool.false_eq_true,ite_false,List.nil_append,Fin.val_zero,Nat.add_zero,
      ShapeMatrix.bits_cons,show bits []=[] from rfl,List.append_nil,MatrixReader.word] using r
  have last : Affine head (fun a => residue a.val) := by
    refine ⟨_,1,0,⟨KeyCompactDimension.program Params.v1Modulus⟩,le_rfl,fun a => ?_⟩
    have r := KeyCompactDimension.time Params.v1Modulus a.val.1.ℓz []
    simp only [KeyCompactDimension.input,KeyCompactDimension.output,List.append_nil] at r
    change Nonempty (TM2OutputsInTime (KeyCompactDimension.program Params.v1Modulus).tm (bits [a.val.1.ℓz])
      (some (residue a.val)) (1*(bits [a.val.1.ℓz]).length+0))
    simpa only [residue,Nat.one_mul,Nat.add_zero,ShapeMatrix.bits_cons,show bits []=[] from rfl,List.append_nil,
      MatrixReader.word_length] using r
  exact first.follow last

theorem seed_time : Affine (fun a : AcceptedUpdate => a.val.inputBytes) (fun a => a.val.1.seed) := by
  have pre : Affine (fun a : AcceptedUpdate => a.val.inputBytes) (fun a => UpdateInput.Seed.withRawSeed a.val) :=
    ⟨_,2,36,UpdateInput.Seed.affine⟩
  apply pre.follow
  refine ⟨_,1,3,⟨KeyInputMatrix.reader⟩,le_rfl,fun a => ?_⟩
  let key := a.val.1.seed
  let tail := MatrixReader.word a.val.1.ℓz ++ UpdateInput.Seed.rest a.val
  have width : key.length=32 := a.property.1
  have done := BlockMap.runs_join (BlockMap.runs_step (KeyInputMatrix.extract key width tail))
    (KeyInputMatrix.remaining (.inr none) tail key width)
  refine ⟨{steps:=_,evals_in_steps:=done,steps_le_m:=?_}⟩
  change 1+(tail.length+2) ≤ 1*(key++tail).length+3
  simp only [List.length_append,Nat.one_mul]; omega

theorem residue_readback (a b : AcceptedUpdate) (h : residue a.val=residue b.val) :
    dimension (UpdateInput.key a) = dimension (UpdateInput.key b) := by
  have field (f : F) : f.val < 256^8 := f.isLt.trans_le (by decide)
  have eq := congrArg wordValue h
  unfold residue at eq
  rw [wordValue_wordBytes,wordValue_wordBytes,Nat.mod_eq_of_lt (field _),Nat.mod_eq_of_lt (field _)] at eq
  exact Fin.ext eq

theorem shape_length (s : KeyInput) :
    (ccsWords s.lane.dk.cs).length = 2+((ccsWords (FoldProverContext.circuit s)).drop 2).length := by
  have h := congrArg List.length (start_words s)
  rw [FoldProverSetup.ccs_tail s] at h
  exact h.trans (List.length_append ..)

theorem digest_eq (a b : KeyInput) (seed : a.seed=b.seed) (circuit : FoldProverContext.circuit a=FoldProverContext.circuit b)
    (spans : a.app.spans=b.app.spans) (res : dimension a=dimension b) : a.lane.pp=b.lane.pp := by
  have layout : a.lane.layWords=b.lane.layWords := by simp only [layout_form,spans]
  have length := (shape_length a).trans ((congrArg (fun C => 2+((ccsWords C).drop 2).length) circuit).trans (shape_length b).symm)
  have pattern : ppPattern a.lane.dk.cs a.lane.layWords = ppPattern b.lane.dk.cs b.lane.layWords := by
    simp only [ppPattern,length,layout]
  have tag : KeyDigestInput.tag a = KeyDigestInput.tag b := by
    unfold KeyDigestInput.tag; rw [pattern]; rfl
  have values : (KeyDigestInput.words a).map (Fin.ofNat Params.v1Modulus) = (KeyDigestInput.words b).map (Fin.ofNat Params.v1Modulus) := by
    have setup : KeyDigestInput.setup a=KeyDigestInput.setup b := by simp only [KeyDigestInput.setup,seed]
    have tail := congrArg (fun C => (ccsWords C).drop 2) circuit
    rw [FoldProverSetup.digest_words,FoldProverSetup.digest_words,setup,layout]
    simp only [List.map_append,List.map_cons,List.map_nil]
    change KeyCompactDimension.power Params.v1Modulus a.app.logCols = KeyCompactDimension.power Params.v1Modulus b.app.logCols at res
    change (ccsWords (clipped a).val.lane.dk.cs).drop 2 = (ccsWords (clipped b).val.lane.dk.cs).drop 2 at tail
    change Fin.ofNat Params.v1Modulus (KeyCCSAssembly.Cols a) = Fin.ofNat Params.v1Modulus (KeyCCSAssembly.Cols b) at res
    rw [res,tail]
  rw [KeyDigestInput.digest,KeyDigestInput.digest,tag,values]

end ProtogaLattice.Exec.IVC.LaneCost.UpdateCount
