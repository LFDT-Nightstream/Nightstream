import ProtogaLattice.Implementation.Transcript.Hash.Poseidon2

/-!
# Poseidon2 known-answer tests

`Implementation.Transcript.Hash.Poseidon2` against the data `paper/checks/poseidon2_params.py` pins in
`vectors/poseidon2/v1.json`, each by `#guard`:

* `grainConstants` over `q = 2^64 − 59` at `(8, 22)` gives `v1`'s literal table of 150
  constants.
* The first and last constants and the diagonal are the JSON's. That the diagonal meets the
  reference's conditions is checked in `poseidon2_params.py` only.
* The permutation of `(0, …, 15)` is the JSON's. This checks the round order, the constants'
  layout, both linear layers and the `x^7` S-box together. The Rust crate `pgl-hash` checks the
  same vector.
-/

namespace ProtogaLattice.Tests.ExecPoseidon2

open ProtogaLattice.Exec Poseidon2

instance : NeZero modulus := ⟨by decide⟩

/-- The state `(0, 1, …, n − 1)`. -/
def counting (q n : Nat) [NeZero q] : List (Fin q) :=
  (List.range n).map (Fin.ofNat q)

#guard grainConstants (q := modulus) 64 16 8 22 == v1RoundConstants

#guard (v1RoundConstants.map List.length).sum == 150
#guard (v1RoundConstants.getD 0 []).getD 0 0 == 1579613653969377219
#guard (v1RoundConstants.getD 29 []).getD 15 0 == 4615393526180652407
#guard v1Diagonal == [1, 2, 18446744073709551555, 3, 18446744073709551554, 4, 18446744073709551553,
  18446744073709551552, 6, 18446744073709551551, 7, 18446744073709551550, 8, 18446744073709551549,
  9, 18446744073709551548]

#guard (permute (q := modulus) v1 (counting modulus 16)).map Fin.val ==
  [0x6c19d75e3d73bf90, 0x06b1a0b06ce9921d, 0xa38b9423ad3d4ea1, 0x6f7b7e7691131e05,
    0x36b6f8db311dad70, 0x85b48edbd81021a7, 0x93c942c94d475a94, 0x7272d6c125f83173,
    0x91d4dba51c47970a, 0x99d715382e5edf4c, 0x496ac7557794bdec, 0x040816f41cb90eb9,
    0xde62e16d8bc6cb0d, 0x8be4e36b2c0e0ec2, 0x9a020cafb51bd341, 0xc24fe443ac09ad09]

end ProtogaLattice.Tests.ExecPoseidon2
