import ProtogaLattice.Proofs.Transcript.FiatShamir.Permutation
import ProtogaLattice.Implementation.Circuits.Gadgets.SpongeGen

/-! # Poseidon2 as a permutation of the blocks of the field

`Poseidon2.Pinned.permutation` is the v1 Poseidon2 as a permutation of the blocks of residues
`Fin q`. A circuit's rows and the direct close's setup are on `Duplex.poseidonZ`, the same
function on blocks of `ZMod q`. `toZ` and `ofZ` are inverse on every element, so the blocks
correspond and `Duplex.poseidonZ` at v1's `q` is a permutation of all blocks of `ZMod q`.

* `blockEquiv`: the blocks of residues are the blocks of `ZMod q`, element by element.
* `fieldPermutation`: **Poseidon2 as a permutation of the blocks of `ZMod q`.**
* `fieldPermutation_apply`, `coe_fieldPermutation`: its forward map is `Duplex.poseidonZ`.
* `poseidonZ_bijective`: `Duplex.poseidonZ` at v1's `q` is a bijection.
-/

namespace ProtogaLattice.Exec.Poseidon2.Pinned

local notation "Q" => Params.v1Modulus

/-- The blocks of residues are the blocks of `ZMod q`: `toZ` on each element, with inverse
`ofZ`. -/
def blockEquiv (q : ℕ) [NeZero q] : RoK.Block (Fin q) 12 4 ≃ RoK.Block (ZMod q) 12 4 where
  toFun := RoK.Duplex.mapBlock toZ
  invFun := RoK.Duplex.mapBlock ofZ
  left_inv b := by simp only [RoK.Duplex.mapBlock, ofZ_toZ]
  right_inv b := by simp only [RoK.Duplex.mapBlock, toZ_ofZ]

/-- **The v1 Poseidon2 as a permutation of the blocks of `ZMod q`**: `permutation` carried
along `blockEquiv`. -/
noncomputable def fieldPermutation : Equiv.Perm (RoK.Block (ZMod Q) 12 4) :=
  (blockEquiv Q).symm.trans (permutation.trans (blockEquiv Q))

/-- **The forward map of `fieldPermutation` is `Duplex.poseidonZ`**, on every block. -/
theorem fieldPermutation_apply (b : RoK.Block (ZMod Q) 12 4) :
    fieldPermutation b = Duplex.poseidonZ Q b := rfl

/-- The forward map of `fieldPermutation` is `Duplex.poseidonZ`, as functions. -/
theorem coe_fieldPermutation : ⇑fieldPermutation = Duplex.poseidonZ Q := rfl

/-- **`Duplex.poseidonZ` at v1's `q` is a bijection** of the blocks of `ZMod q`. -/
theorem poseidonZ_bijective : Function.Bijective (Duplex.poseidonZ Q) :=
  fieldPermutation.bijective

end ProtogaLattice.Exec.Poseidon2.Pinned
