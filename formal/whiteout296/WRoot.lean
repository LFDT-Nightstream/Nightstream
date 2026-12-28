import NightstreamFPrime.Spec.Compression.Akita.Key20Tower

/-! # Two root groups of the direct create completion -/

namespace Whiteout.WRoot
open NightstreamFPrime.Spec.Compression.Akita

-- adapter/src/support/joint-19-21-21.json, root.params.groups.entries.
private def z : Shape := { Key20.shapeV with
  blocks := 32, blockLength := 64, sourceBase := 1024, sourceDigits := 2,
  slices := 4, slicesPositive := ⟨by decide⟩, chain := some (Key20.maps 512) }

private def aux : Shape := { Key20.shapeW with
  blocks := 8, blockLength := 512, sourceBase := 8, sourceDigits := 1,
  innerRank := 1, slices := 1, slicesPositive := ⟨by decide⟩, chain := some (Key20.maps 128) }

private def root : Batch (Fin 2) where
  shape := ![z, aux]
  carrierDegree _ := 128
  carrierPositive _ := ⟨by decide⟩
  planes _ := 2
  packing := ![4, 2]
  tower := by decide
  fold := ![⟨31,8,6⟩,⟨31,8,3⟩]
  openDegree := 128
  openDivides := by decide
  openRank := 1
  chain := some (Key20.maps 128)

end Whiteout.WRoot
