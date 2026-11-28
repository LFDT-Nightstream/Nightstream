import AtomReader
import PackagePieceInputs

open Aeneas Aeneas.Std Result compiler_packages nightstream_fprime bounded_depth atoms CompressionTrace
open NightstreamFPrime.Export Nightstream.SlotDecoding Nightstream.ReferencePackage Nightstream.PieceDecoding

namespace Nightstream.AtomParser

attribute [local simp] core.result.Result.Insts.CoreOpsTry.branch
  core.result.Result.Insts.CoreOpsTry_traitFromResidualResult.from_residual

private theorem readLoop (input : Slice U8) (r : Reader) (i : Usize) (out : AtomValue) (s : State)
    (m : Matches r s) (h : parse_loop input r i = .ok (.Ok out)) :
    (flush ((input.val.drop i.val).foldl (fun acc b => step acc b.val) s)).done = some (value out) := by
  unfold parse_loop loop at h
  obtain ⟨control,advance,tail⟩ := returned h
  unfold parse_loop.body at advance
  dsimp only at advance
  split at advance
  next inside =>
    have lt : i.val < input.val.length := inside
    obtain ⟨b,get,advance⟩ := returned advance
    obtain ⟨⟨res,t⟩,read,advance⟩ := returned advance
    cases res with
    | Err e =>
      simp at advance
      subst control
      cases Result.ok.injEq.mp tail
    | Ok u =>
      cases u
      simp [lift] at advance
      subst control
      have ih := readLoop input t (i.wrapping_add 1#usize) out (step s b.val) (readByte m b read) tail
      rw [sliceNextIndex _ _ lt] at ih
      have eq := readAt get
      rw [List.getElem?_eq_getElem lt,Option.some.injEq] at eq
      rw [List.drop_eq_getElem_cons lt,eq,List.foldl_cons]
      exact ih
  next stop =>
    have ge : input.val.length ≤ i.val := Nat.le_of_not_gt stop
    rw [List.drop_eq_nil_of_le ge,List.foldl_nil]
    obtain ⟨⟨res,t⟩,done,advance⟩ := returned advance
    cases res with
    | Err e =>
      simp at advance
      subst control
      cases Result.ok.injEq.mp tail
    | Ok u =>
      cases u
      simp at advance
      split at advance
      · cases last : t.done with
        | none =>
          simp [core.option.Option.ok_or,last] at advance
          subst control
          cases Result.ok.injEq.mp tail
        | some x =>
          simp [core.option.Option.ok_or,last] at advance
          subst control
          cases Result.ok.injEq.mp tail
          rw [←(flushed m done).done,last]
          rfl
      · cases Result.ok.injEq.mp advance; cases Result.ok.injEq.mp tail
termination_by input.val.length-i.val
decreasing_by rw [sliceNextIndex _ _ lt]; omega

theorem parsesRender {input : Slice U8} {v : Codec.Value} {out : AtomValue}
    (source : input.val.map UScalar.val = bytes (v.render ++ "\n"))
    (h : atoms.parse input = .ok (.Ok out)) : Represents out v := by
  have finish := readLoop input _ 0#usize out ⟨[],none,none⟩
    ⟨rfl,⟨0,rfl⟩,rfl,rfl⟩ h
  simp only [show (0#usize).val = 0 by rfl,List.drop_zero] at finish
  have doc := document v
  unfold feed at doc
  rw [←source,List.foldl_map] at doc
  exact (Option.some.inj (finish.symm.trans doc)) ▸ represents out

structure DecodedInputs (pkg : StepPackage) (manifest : Manifest) : Prop where
  width : pkg.width.val = manifest.width
  slots : pkg.slots.val.map words = manifest.slots
  pieces : List.Forall₂ PieceMatches pkg.pieces.val manifest.pieces

private theorem decodedInputs {input : Slice U8} {v : AtomValue} {pkg : StepPackage} {m : Manifest}
    (h : atoms.parse input = .ok (.Ok v)) (read : StepPackage.decode v = .ok (.Ok pkg))
    (raw : input.val.map UScalar.val = bytes ((BoundedDepth.StepPackage.Package.format.encode m).render ++ "\n")) :
    DecodedInputs pkg m := by
  have source := parsesRender raw h
  have layout := inputs read source
  exact ⟨layout.1,layout.2,packagePieces read source⟩

theorem embeddedInputs {light refresh : Slice U8} {out : artifacts.Embedded} {left right : Manifest}
    (load : artifacts.from_bytes light refresh = .ok out)
    (lightBytes : light.val.map UScalar.val = bytes ((BoundedDepth.StepPackage.Package.format.encode left).render ++ "\n"))
    (refreshBytes : refresh.val.map UScalar.val = bytes ((BoundedDepth.StepPackage.Package.format.encode right).render ++ "\n")) :
    DecodedInputs out.packages.light left ∧ DecodedInputs out.packages.refresh right := by
  obtain ⟨_,_,_,_,_,lp,rp,ld,rd,_⟩ := embedded load
  exact ⟨decodedInputs lp ld lightBytes, decodedInputs rp rd refreshBytes⟩

end Nightstream.AtomParser
