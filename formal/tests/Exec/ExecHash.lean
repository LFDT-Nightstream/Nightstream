import ProtogaLattice.Proofs.Transcript.Hash.Keccak
import tests.Meta.AxiomAudit

/-!
# SHAKE128 and SHAKE256 known-answer tests

`Implementation.Transcript.Hash.Keccak`'s `shake256` and `shake128` against FIPS 202: each expected output below was
generated with Python's `hashlib.shake_256` or `hashlib.shake_128`, and `#guard` evaluates the Lean
function on the same input. The inputs cover the empty string, `"abc"`, and lengths around each
rate (135, 136, 137 and 272 for SHAKE256's 136 bytes; 167, 168, 169 and 336 for SHAKE128's 168)
and past it (1000), with outputs of 32 to 300 bytes. Inputs other than `"abc"` are the bytes
`i % 251` for `i < n`. Two guards check the XOF property: a shorter output is a prefix of a longer
one. `ShakeXofLengthAndPrefix` states that property and the exact output length for every input and
length. `scripts/shake_vectors.lean` writes these cases, and more at the rate boundaries, to
`vectors/shake/shake.json`.
-/

namespace ProtogaLattice.Tests.ExecHash

open ProtogaLattice.Exec

/-- SHAKE128 and SHAKE256 return exactly the requested number of bytes, and their output at a
shorter length is the prefix of their output at a longer length on the same input. -/
def ShakeXofLengthAndPrefix : Prop :=
  ∀ (msg : List UInt8) (n : Nat),
    ((shake128 msg n).length = n ∧ (shake256 msg n).length = n) ∧
    ∀ m, m ≤ n →
      (shake128 msg n).take m = shake128 msg m ∧ (shake256 msg n).take m = shake256 msg m

theorem shakeXofLengthAndPrefix : ShakeXofLengthAndPrefix := fun msg n =>
  ⟨⟨length_shake128 msg n, length_shake256 msg n⟩,
    fun _ hmn => ⟨take_shake128 msg hmn, take_shake256 msg hmn⟩⟩

/-- Lowercase hex encoding of a byte list. -/
def toHex (bytes : List UInt8) : String :=
  String.join <| bytes.map fun b =>
    String.ofList [Nat.digitChar (b.toNat / 16), Nat.digitChar (b.toNat % 16)]

/-- The `n` test bytes `i % 251` for `i < n`. -/
def testBytes (n : Nat) : List UInt8 :=
  (List.range n).map fun i => (i % 251).toUInt8

/-- The bytes of `"abc"`. -/
def abc : List UInt8 := "abc".toUTF8.toList

#guard (shake256 (testBytes 137) 50).isPrefixOf (shake256 (testBytes 137) 200)
#guard (shake128 (testBytes 169) 50).isPrefixOf (shake128 (testBytes 169) 200)

#guard toHex (shake128 abc 32) ==
  "5881092dd818bf5cf8a3ddb793fbcba74097d5c526a6d35f97b83351940f2cc8"
#guard toHex (shake128 (testBytes 0) 32) ==
  "7f9c2ba4e88f827d616045507605853ed73b8093f6efbc88eb1a6eacfa66ef26"
#guard toHex (shake128 (testBytes 0) 200) ==
  "7f9c2ba4e88f827d616045507605853ed73b8093f6efbc88eb1a6eacfa66ef263cb1eea988004b93103cfb0aeefd2a686e01fa4a58e8a3639ca8a1e3f9ae57e235b8cc873c23dc62b8d260169afa2f75ab916a58d974918835d25e6a435085b2badfd6dfaac359a5efbb7bcc4b59d538df9a04302e10c8bc1cbf1a0b3a5120ea17cda7cfad765f5623474d368ccca8af0007cd9f5e4c849f167a580b14aabdefaee7eef47cb0fca9767be1fda69419dfb927e9df07348b196691abaeb580b32def58538b8d23f877"
#guard toHex (shake128 (testBytes 167) 32) ==
  "1e552791cc4e93a0d4a8dc47ae49228c2faa869e40e628f6ace477aec3f1ca7a"
#guard toHex (shake128 (testBytes 168) 32) ==
  "f15277eb61c4908d44a2853f3cde071ae2ed7a23461fbe162a1a98cf6875059c"
#guard toHex (shake128 (testBytes 168) 169) ==
  "f15277eb61c4908d44a2853f3cde071ae2ed7a23461fbe162a1a98cf6875059c06ffeebfca31afd9976e5592a3e7e5e94a665a8befa4b64a7f089cc0f357240320ad264522532b1759b38ec23b950e7af66e0a7515a7d233174ebb03300ad106b25f5405327efb384502fcb438f45553e1fed3387262b2641868dc9871903536fcd83d0776558a6efb637c906b17a4bddd9168c14854fd2afc0cbc09019d044e3a90e321231c3a61f4"
#guard toHex (shake128 (testBytes 169) 64) ==
  "015be3338c986d9846affa0f94b4afc2a76bc289c709e1a596ec9eccf090a773e4d69101b3a0516bfc556ffb886673b491f447926204119fed2933aea2d6091a"
#guard toHex (shake128 (testBytes 336) 200) ==
  "278918d9abddd4a3c154affd8fe4f85e8e890eb2bbf659f393ca09ec8f9254bb399f2469e1588244280aba213876b078226e34e224503bb0b51989161cb2ff6d4e1f2b0331ce9714c97a3960bbcec36002f3bbaf6e8f3c305e60fbf04d27eebe68089eb22ea2afa5c78801d48351bf8a483091806ccdcdfd5fc4e64272ebbe1bdba208ee66b536dfe24e6d7fae075d1d34799184e2872d16c885ab51f97dd228e55ea216e0914cf402ab8009cf9fad37889a223e00972d88e23db6a3ee34c92b51ab5683ac8ee8b4"
#guard toHex (shake128 (testBytes 1000) 64) ==
  "a72440f7f5aa7c14c8e0187420611da7e2ba62f5bb2e88a91b9c9448cac30078cc321c13735bc6799f955dea38f171355b3ebccc9a09639b92f0f2f91ba0d6d4"

#guard toHex (shake256 abc 32) ==
  "483366601360a8771c6863080cc4114d8db44530f8f1e1ee4f94ea37e78b5739"
#guard toHex (shake256 abc 64) ==
  "483366601360a8771c6863080cc4114d8db44530f8f1e1ee4f94ea37e78b5739d5a15bef186a5386c75744c0527e1faa9f8726e462a12a4feb06bd8801e751e4"
#guard toHex (shake256 (testBytes 0) 32) ==
  "46b9dd2b0ba88d13233b3feb743eeb243fcd52ea62b81b82b50c27646ed5762f"
#guard toHex (shake256 (testBytes 0) 64) ==
  "46b9dd2b0ba88d13233b3feb743eeb243fcd52ea62b81b82b50c27646ed5762fd75dc4ddd8c0f200cb05019d67b592f6fc821c49479ab48640292eacb3b7c4be"
#guard toHex (shake256 (testBytes 0) 300) ==
  "46b9dd2b0ba88d13233b3feb743eeb243fcd52ea62b81b82b50c27646ed5762fd75dc4ddd8c0f200cb05019d67b592f6fc821c49479ab48640292eacb3b7c4be141e96616fb13957692cc7edd0b45ae3dc07223c8e92937bef84bc0eab862853349ec75546f58fb7c2775c38462c5010d846c185c15111e595522a6bcd16cf86f3d122109e3b1fdd943b6aec468a2d621a7c06c6a957c62b54dafc3be87567d677231395f6147293b68ceab7a9e0c58d864e8efde4e1b9a46cbe854713672f5caaae314ed9083dab4b099f8e300f01b8650f1f4b1d8fcf3f3cb53fb8e9eb2ea203bdc970f50ae55428a91f7f53ac266b28419c3778a15fd248d339ede785fb7f5a1aaa96d313eacc890936c173cdcd0fab882c45755feb3aed96d477ff96390bf9a66d1368b208e21f7c10d0"
#guard toHex (shake256 (testBytes 135) 32) ==
  "c45dae624ad8a2f5aa7bac9d7557737fd91c96eedb70a6be5574d57a844eade0"
#guard toHex (shake256 (testBytes 135) 136) ==
  "c45dae624ad8a2f5aa7bac9d7557737fd91c96eedb70a6be5574d57a844eade07f4056bf081a1098101cea8132188c422136feb4687d1e2209f3fd28bedfb8f4468cba8501763511f507c9c14537403bf7804a89607b4c3f5afd484ec0c411c61e61d8784b2a0cb281ef9f44a4e32732adaba131875b0e34d587d1e63fea83b177a04230d041b8f9"
#guard toHex (shake256 (testBytes 136) 32) ==
  "b7ff4073b3f5a8eabd6e17705ca7f6761a31058f9df781a6a47e3a3063b9d67a"
#guard toHex (shake256 (testBytes 136) 137) ==
  "b7ff4073b3f5a8eabd6e17705ca7f6761a31058f9df781a6a47e3a3063b9d67a757e8dbf043dac48d2154e46d59c0b9e8bc36ba035153691fbe83b9eff5dae4a0aa01d73c984c49adc271297af1baa96931f24ef47a11781fed7722a293e223647e4be704fd5d63ee4e15a4a7cf7ad586b561b840e6225e6aae344dbe9a15fb155e4fa2ab7d7df09be"
#guard toHex (shake256 (testBytes 137) 64) ==
  "01d90952c642a5eb2a8fc9d713f843a45d7ac05132dddcb2efc9bebc27e37bcbe42130c36f3540250ab11796980e773683f28d07f0f838606fb9c45e452bd38f"
#guard toHex (shake256 (testBytes 137) 300) ==
  "01d90952c642a5eb2a8fc9d713f843a45d7ac05132dddcb2efc9bebc27e37bcbe42130c36f3540250ab11796980e773683f28d07f0f838606fb9c45e452bd38fb9ed42c8994cbad998a1971cf3d7bc763f40cb04fefe876a20c27ece851d489539e1eaa5ecd62bb20bdad6526819462c6e4efb71a45c5b46dd012647abd1d899a03d1b514fb93828a21bc9368bc24fe63808d6be567248bae61f38ba3f9e676bbe8275ba47c2ff92d770468944b9933c96435488224af296b8b542f9fd3dc0f9f8f23a3e654af44e03876a4dcdd725baddf004ff41da3e5caf8590c3312ebf76e79acdc54fb80d39689119f19bcb78a43b64a63984d77b60dbfff9e42cc1be7e051cef9428c45e476610f91296aec260c660fb61a2c4e10a262ffa559292139c76cdbda6cd0a2754dfccd964"
#guard toHex (shake256 (testBytes 272) 32) ==
  "e3299fa992163e7ffc875aff708dac93d2157e9b4ccaa2a13ba1ca4ef0b40f29"
#guard toHex (shake256 (testBytes 272) 136) ==
  "e3299fa992163e7ffc875aff708dac93d2157e9b4ccaa2a13ba1ca4ef0b40f29a8922462cee9739430c22a70d36a91fdf654d7457d79b942d7e1ad573b139bd75d1eba932153a945093284e2ed675bcff46519cc6ce25c50ad5852c13920bc706d856a91ef2dc4693919259dbb2a44b20d499865dda38ac387c32b820a9462bbaf208c2303eac7f7"
#guard toHex (shake256 (testBytes 1000) 64) ==
  "34833f03ed88bb5f083ce590c7ae5af93ede33e11f53c70e47916c7044746acbdca19a73ff13905e91f8dc25ce6e41ae59fe75441bd548dda9114aca1da71802"
#guard toHex (shake256 (testBytes 1000) 137) ==
  "34833f03ed88bb5f083ce590c7ae5af93ede33e11f53c70e47916c7044746acbdca19a73ff13905e91f8dc25ce6e41ae59fe75441bd548dda9114aca1da7180231fc22b353327cd25e00749aa277ae0fb1103ffd454d17ae8334090a8f3fb2a56df10ec63f46c91ef1d877d559b5a57b4ba9abbe4a38ef7fece7abff861c8d8554b87fd45dc83f6e41"
#guard toHex (shake256 (testBytes 1000) 300) ==
  "34833f03ed88bb5f083ce590c7ae5af93ede33e11f53c70e47916c7044746acbdca19a73ff13905e91f8dc25ce6e41ae59fe75441bd548dda9114aca1da7180231fc22b353327cd25e00749aa277ae0fb1103ffd454d17ae8334090a8f3fb2a56df10ec63f46c91ef1d877d559b5a57b4ba9abbe4a38ef7fece7abff861c8d8554b87fd45dc83f6e41c0e2b4dc62718e0d4c20d619494947308d652f47c6db1c79d2e805989f71cfa0e79ebe54006cb264db8d31562676c89ae69c8096688764b7aa6860d89cd4034f525349661911cad72e9a924e5573ab73cd2df07f46bbfe646961dd8f9cf076176ad6b1ac6822ac6384e969edd9de60d116abf05f0baba3c79ce276461698b7eca119fe073c6bdad4492c1d44c3eb5c7da93d8323d0f4948d66aa50b27e78840e063735"

end ProtogaLattice.Tests.ExecHash

#audit_axioms ProtogaLattice.Tests.ExecHash.shakeXofLengthAndPrefix
#audit_axioms ProtogaLattice.Exec.Keccak.length_rateBytes
#audit_axioms ProtogaLattice.Exec.Keccak.length_squeeze
#audit_axioms ProtogaLattice.Exec.Keccak.squeeze_prefix
#audit_axioms ProtogaLattice.Exec.Keccak.le_rate_mul_blocks
#audit_axioms ProtogaLattice.Exec.Keccak.length_take_squeeze
#audit_axioms ProtogaLattice.Exec.Keccak.take_take_squeeze
#audit_axioms ProtogaLattice.Exec.Keccak.length_shake
#audit_axioms ProtogaLattice.Exec.Keccak.take_shake
#audit_axioms ProtogaLattice.Exec.length_shake128
#audit_axioms ProtogaLattice.Exec.length_shake256
#audit_axioms ProtogaLattice.Exec.take_shake128
#audit_axioms ProtogaLattice.Exec.take_shake256
