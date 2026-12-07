import ProtogaLattice.Implementation.Circuits.Rows.TranscriptParts

/-!
# Bytes and the sponge's output

Decision records: `paper/decisions/DR-018-recursive-verifier.md`, Phase 5a, and
`paper/decisions/DR-027-stacked-claims.md`, unit B1, which moved them here from `IVC.Knowledge` so
that an IVC's binding proofs build on them without the two slots.

* `wordBytes_mod`, `bytesOfElems_elemsOfBytes_bytesOfElems`: the bytes of elements read back as
  elements and written again are the same bytes, for every `q`.
* `length_squeeze_run`, `length_hash`: the duplex squeezes the number of elements asked of it, and
  so does DR-008's sponge as a hash.
-/

namespace ProtogaLattice.Exec.IVC

variable {q r μ M κ ℓ₀ ℓ₁ s t : ℕ}

/-! ## Bytes and the sponge's output -/

/-- The low `n` bytes of `v` depend only on `v` modulo `256^n`. -/
theorem wordBytes_mod : ∀ n v : ℕ, wordBytes n (v % 256 ^ n) = wordBytes n v
  | 0, _ => rfl
  | n + 1, v => by
    simp only [wordBytes]
    congr 1
    · apply UInt8.toNat_inj.mp
      simp only [UInt8.toNat_ofNat', Nat.reducePow]
      exact Nat.mod_mod_of_dvd _ (dvd_pow_self 256 (Nat.succ_ne_zero n))
    · rw [pow_succ', Nat.mod_mul_right_div_self, wordBytes_mod n]

/-- Reading the elements of `bytesOfElems xs` back and writing them again gives the same bytes, for
every `q`: each element is read back as its value modulo `2^64`, whose word is its own. -/
theorem bytesOfElems_elemsOfBytes_bytesOfElems [NeZero q] (xs : List (Fin q)) :
    Duplex.bytesOfElems (Duplex.elemsOfBytes (q := q) (Duplex.bytesOfElems xs)) =
      Duplex.bytesOfElems xs := by
  have he : Duplex.elemsOfBytes (q := q) (Duplex.bytesOfElems xs) =
      xs.map fun x => Fin.ofNat q (x.val % 256 ^ 8) := by
    unfold Duplex.elemsOfBytes
    apply List.ext_getElem
    · rw [List.length_map, List.length_range, Circuit.length_bytesOfElems, List.length_map]
      omega
    · intro i _ h₂
      rw [List.getElem_map, List.getElem_range, List.getElem_map,
        show Duplex.bytesOfElems xs = xs.flatMap fun x => wordBytes 8 x.val from rfl,
        take_drop_flatMap_wordBytes xs i (by simpa using h₂), wordValue_wordBytes]
  rw [he]
  simp only [Duplex.bytesOfElems, List.flatMap_map]
  congr 1
  funext x
  rw [Fin.val_ofNat]
  by_cases hq : q ≤ 256 ^ 8
  · rw [Nat.mod_eq_of_lt (x.isLt.trans_le hq), Nat.mod_eq_of_lt x.isLt]
  · rw [Nat.mod_eq_of_lt ((Nat.mod_lt _ (by norm_num)).trans (by omega)), wordBytes_mod]

/-- The duplex squeezes `n` elements. -/
theorem length_squeeze_run {F : Type} [Add F] [Zero F] {r c : ℕ}
    (O : RoK.Block F r c → RoK.Block F r c) :
    ∀ (n : ℕ) (st : RoK.DState F r c), ((RoK.Duplex.squeeze st n).run O).1.length = n
  | 0, _ => rfl
  | n + 1, st => by
    simp only [RoK.Duplex.squeeze, RoK.OracleComp.bind_eq, RoK.OracleComp.run_bind,
      RoK.OracleComp.run_map, List.length_cons, length_squeeze_run O n]

/-- DR-008's sponge as a hash squeezes `n` elements. -/
theorem length_hash [NeZero q] (S : Duplex.Sponge q) (tag : Fin q × Fin q) (xs : List (Fin q))
    (n : ℕ) : (Duplex.hash S tag xs n).length = n := by
  simp only [Duplex.hash, RoK.Duplex.hash, RoK.OracleComp.bind_eq, RoK.OracleComp.run_bind,
    RoK.OracleComp.run_map, length_squeeze_run]

end ProtogaLattice.Exec.IVC
