import W24ShortDigest
namespace ProtogaLattice.Akita.Fresh24.Factored.Small.Ideal.Short
noncomputable section
set_option autoImplicit false
open NightstreamFPrime.Spec.Compression.Akita.Replay
set_option maxRecDepth 8192
set_option maxHeartbeats 800000
private theorem size_out (ls : List ℕ) (start : Array UInt64 × ByteArray)
    (step : ℕ → Array UInt64 × ByteArray → Id (ForInStep (Array UInt64 × ByteArray)))
    (ok : ∀ i s, ∃ t : Array UInt64 × ByteArray, step i s = .yield t ∧ t.2.size = s.2.size + 1) :
    (forIn ls start step : Id (Array UInt64 × ByteArray)).2.size = start.2.size + ls.length := by
  induction ls generalizing start with
  | nil => rfl
  | cons i rest ih =>
    obtain ⟨t, eq, len⟩ := ok i start
    rw [List.forIn_cons, eq]
    change (forIn rest t step : Id (Array UInt64 × ByteArray)).2.size = _
    rw [ih, len, List.length_cons]
    omega

theorem sha_size (x : ByteArray) : (Keccak.sha3_256 x).size = 32 := by
  simp only [Keccak.sha3_256, Keccak.hash, Std.Legacy.Range.forIn_eq_forIn_range', bind, pure, Id.run]
  rw [size_out]
  · rw [List.length_range']
    rfl
  · intro i s
    split <;> exact ⟨_, rfl, ByteArray.size_push⟩

attribute [local irreducible] Bytes.array

theorem array_tag (x : ByteArray) (len : x.size = 32) : Bytes.array (tag x) = x := by
  apply ByteArray.ext_getElem ((Bytes.size_array _).trans len.symm)
  intro i hi hi'
  apply UInt8.toNat_inj.mp
  have good := Bytes.getD_array (tag x) i
  rw [getElem?_pos (Bytes.array (tag x)) i hi] at good
  rw [Bytes.byteAt, dite_eq_left (show i < 32 by omega)] at good
  simp only [tag, getElem?_pos x i hi', Option.getD_some] at good
  exact good

def shaHash : Hash := byteHash (fun x => tag (Keccak.sha3_256 x))

theorem verify_sha_iff {Id : Type} {cfg : Protocol Id} (v : Result cfg) (h : v.queried shaHash) :
    let p := v.packet.publicFor v.reading.draws v.reading.opening
    let proof := v.packet.proof
    verifyProof p proof = .verdict .accept ↔
      verifyProof (p.withDigest Keccak.sha3_256) proof = .verdict .accept := by
  have eq : (fun x => Bytes.array (tag (Keccak.sha3_256 x))) = Keccak.sha3_256 :=
    funext fun x => array_tag _ (sha_size x)
  have ok := verify_bytes_iff v (fun x => tag (Keccak.sha3_256 x)) h
  rw [eq] at ok
  exact ok

#audit_axioms ProtogaLattice.Akita.Fresh24.Factored.Small.Ideal.Short.sha_size
#audit_axioms ProtogaLattice.Akita.Fresh24.Factored.Small.Ideal.Short.array_tag
#audit_axioms ProtogaLattice.Akita.Fresh24.Factored.Small.Ideal.Short.verify_sha_iff

end
end ProtogaLattice.Akita.Fresh24.Factored.Small.Ideal.Short
