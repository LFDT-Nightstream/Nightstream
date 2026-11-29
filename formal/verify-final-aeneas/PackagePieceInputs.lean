import PieceLanes
import LaneInputs

open Aeneas Aeneas.Std Result compiler_delivery nightstream_fprime bounded_depth CompressionTrace
open NightstreamFPrime NightstreamFPrime.Circuit NightstreamFPrime.Export
open NightstreamFPrime.Export.Package NightstreamFPrime.Export.Generic.Pieces
open NightstreamFPrime.Export.BoundedDepth.StepPackage
open Nightstream.ReferencePackage Nightstream.SlotDecoding

namespace Nightstream.PieceDecoding

attribute [local simp] core.result.Result.Insts.CoreOpsTry.branch
  core.result.Result.Insts.CoreOpsTry_traitFromResidualResult.from_residual

def LanesMatch (rust : alloc.vec.Vec Linear) (lanes : List Expr) : Prop :=
  List.Forall₂ (fun r e => linear? e = some (sparse r)) rust.val lanes

theorem laneForms {rs : alloc.vec.Vec Linear} {es : List Expr} (matching : LanesMatch rs es) :
    LaneInputs.Match (rs.val.map sparse) es := by
  exact List.forall₂_map_left_iff.mpr matching

private theorem lanesDecoded {v : Json} {rust : alloc.vec.Vec Linear} {lanes : List Expr}
    (source : Represents v ((Codec.list exprFormat).encode lanes))
    (h : decode_lanes v = .ok (.Ok rust)) : LanesMatch rust lanes :=
  listDecoded (fun rep run => (laneDecoded _ rep run).1) source h

inductive PieceMatches : bounded_depth.Piece → PackagePiece → Prop where
  | rows {rs ls} : List.Forall₂ RowMatches rs.val ls → PieceMatches (.Rows rs) (.rows ls)
  | ring {a b c lanes es} : LanesMatch lanes es → PieceMatches (.Ring a b c lanes) (.ring a.val b.val c.val es)
  | block {a lanes es} : LanesMatch lanes es → PieceMatches (.Block a lanes) (.block a.val es)

theorem pieceDecoded {v : Json} {out : bounded_depth.Piece} {p : PackagePiece}
    (source : Represents v (PackagePiece.format.encode p)) (h : decode_piece v = .ok (.Ok out)) :
    PieceMatches out p := by
  unfold decode_piece at h
  obtain ⟨s,read,h⟩ := okBind h (by intro _; simp)
  simp only [core.result.Result.Insts.CoreOpsTry.branch,bind_ok] at h
  cases p with
  | rows rows =>
    obtain ⟨empty,n,items,tag,get,see⟩ := tagged (tag := 0#u64) source read
    have len : s.len.val = 2 := n
    simp only [empty,get,see,bind_ok,Bool.false_eq_true,↓reduceIte,len] at h
    obtain ⟨_,index,h⟩ := returned h
    obtain ⟨rs,rowsRun,h⟩ := okBind h (by intro _; simp)
    simp only [bind_ok] at h
    cases Result.ok.injEq.mp h
    exact .rows (listDecoded (fun rep p => rowDecoded rep p) (fieldAt items index rfl) rowsRun)
  | block start lanes =>
    obtain ⟨empty,n,items,tag,get,see⟩ := tagged (tag := 2#u64) source read
    have len : s.len.val = 3 := n
    simp only [empty,get,see,bind_ok,Bool.false_eq_true,↓reduceIte,len] at h
    obtain ⟨_,fst,h⟩ := returned h
    obtain ⟨s',num,h⟩ := okBind h (by intro _; simp)
    simp only [bind_ok] at h
    obtain ⟨_,snd,h⟩ := returned h
    obtain ⟨_,lanesRun,h⟩ := okBind h (by intro _; simp)
    simp only [bind_ok] at h
    cases Result.ok.injEq.mp h
    have eq := atomUnique (usizeWord num) (fieldAt items fst rfl)
    rw [← eq]
    exact .block (lanesDecoded (fieldAt items snd rfl) lanesRun)
  | ring cells start q lanes =>
    obtain ⟨empty,n,items,tag,get,see⟩ := tagged (tag := 1#u64) source read
    have len : s.len.val = 5 := n
    simp only [empty,get,see,bind_ok,Bool.false_eq_true,↓reduceIte,len] at h
    obtain ⟨_,fst,h⟩ := returned h
    obtain ⟨_,count,h⟩ := okBind h (by intro _; simp)
    simp only [bind_ok] at h
    obtain ⟨_,snd,h⟩ := returned h
    obtain ⟨_,beginning,h⟩ := okBind h (by intro _; simp)
    simp only [bind_ok] at h
    obtain ⟨_,third,h⟩ := returned h
    obtain ⟨_,quot,h⟩ := okBind h (by intro _; simp)
    simp only [bind_ok] at h
    obtain ⟨_,fourth,h⟩ := returned h
    obtain ⟨_,lanesRun,h⟩ := okBind h (by intro _; simp)
    simp only [bind_ok] at h
    cases Result.ok.injEq.mp h
    rw [← atomUnique (usizeWord count) (fieldAt items fst rfl),
      ← atomUnique (usizeWord beginning) (fieldAt items snd rfl), ← atomUnique (usizeWord quot) (fieldAt items third rfl)]
    exact .ring (lanesDecoded (fieldAt items fourth rfl) lanesRun)

theorem packagePieces {v : Json} {pkg : StepPackage} {manifest : Manifest}
    (parse : StepPackage.decode v = .ok (.Ok pkg))
    (source : Represents v (BoundedDepth.StepPackage.Package.format.encode manifest)) :
    List.Forall₂ PieceMatches pkg.pieces.val manifest.pieces := by
  obtain ⟨fields,pieces,_,_,get,_,fifth,_,decode,_⟩ := routed parse
  have related := arrayItems source get
  have rep := readRelated related fifth (by rfl : _ = some ((Codec.list PackagePiece.format).encode manifest.pieces))
  exact listDecoded (fun h r => pieceDecoded h r) rep decode

end Nightstream.PieceDecoding
