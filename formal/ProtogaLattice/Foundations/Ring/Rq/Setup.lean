import Mathlib.Data.Int.CardIntervalMod
import ProtogaLattice.Implementation.CCS.Computation.Field
import ProtogaLattice.Implementation.Transcript.FiatShamir.Duplex

/-!
# The setup: the commitment key from a seed, and the public-parameter digest

Decision record: `paper/decisions/DR-011-setup-key-derivation.md`. The key's input layout follows
SuperNeo's `nightstream-ajtai-shake128-wide256-v1` setup
(`NightstreamFPrime/Spec/AjtaiSetupV1.lean`, Apache-2.0), with v1's modulus and its own setup id.
Since 2026-11-02 it samples 8-byte words with rejection, as ML-KEM and ML-DSA do.

* `keyStream seed i j`: the first `keyWords = 84` little-endian 8-byte words of SHAKE128 of the
  setup id, the 32-byte seed, `i` as 4 bytes and `j` as 8 bytes, little-endian: four blocks of its
  168-byte rate. `N = 64` coefficients need 64 words, one more than three blocks hold, so the
  fourth block is read in full.
* `keyElement q N seed i j`: key element `(i, j)` of `RqC q N`. Coefficient `t` is the `t`-th word
  of the stream below `q`, and `0` when fewer than `t + 1` of its words are below `q`
  (`coeff_keyElement`). For `N = 64` that takes 21 of 84 words at or above `q`.
* `count_reject`: for `q ≤ 2^64`, each value below `q` is exactly one word below `2^64` that is kept,
  so a uniform word, kept, is uniform below `q`. That SHAKE128's output is uniform is DR-002's
  random-oracle assumption, not a theorem here.
* `ppDigest`: DR-008's sponge hash, with the domain `ProtogaLattice/v1/pp/poseidon2`, of the seed
  as 8 four-byte words, `κ` and `m` (`pp/setup`), then the CCS's encoding `ccsWords` (`pp/ccs`),
  which ends with the state width `w` when `w > 0` (DR-014, decision 5), then the layout's words
  (`pp/layout`, DR-030's unit H7b2). Its 4 elements, as 8-byte words, are the statement's `pgl/pp`.
-/

namespace ProtogaLattice.Exec

/-! ## The key -/

/-- DR-011's setup id. -/
def setupId : String := "ProtogaLattice/v1/ajtai/shake128-reject64"

/-- Key element `(i, j)`'s SHAKE128 input: the setup id, the seed, `i` as 4 bytes and `j` as 8
bytes, little-endian. -/
def keyInput (seed : List UInt8) (i j : ℕ) : List UInt8 :=
  setupId.toUTF8.toList ++ seed ++ wordBytes 4 i ++ wordBytes 8 j

/-- How many words a key element may read: 84, four blocks of SHAKE128's 168-byte rate. -/
def keyWords : ℕ := 84

/-- Key element `(i, j)`'s stream: the first `keyWords` little-endian 8-byte words of SHAKE128 of
its input. -/
def keyStream (seed : List UInt8) (i j : ℕ) : List ℕ :=
  let out := shake128 (keyInput seed i j) (8 * keyWords)
  (List.range keyWords).map fun k => wordValue ((out.drop (8 * k)).take 8)

/-- Key element `(i, j)`: coefficient `t` is the `t`-th word of its stream below `q`, and `0` when
fewer than `t + 1` words are. -/
def keyElement (q N : ℕ) [NeZero q] (seed : List UInt8) (i j : ℕ) : RqC q N :=
  let kept := (keyStream seed i j).filter (· < q)
  RqC.ofFn fun t => Fin.ofNat q (kept.getD t.val 0)

theorem coeff_keyElement (q N : ℕ) [NeZero q] (seed : List UInt8) (i j : ℕ) (t : Fin N) :
    (keyElement q N seed i j).coeff t =
      Fin.ofNat q (((keyStream seed i j).filter (· < q)).getD t.val 0) := by
  simp only [keyElement, RqC.coeff, RqC.ofFn, Vector.getElem_ofFn, Fin.getElem_fin]

/-- The key: `κ × n` elements of `RqC q N`. -/
def deriveKey (q N κ n : ℕ) [NeZero q] (seed : List UInt8) (i : Fin κ) (j : Fin n) : RqC q N :=
  keyElement q N seed i.val j.val

/-- Each residue `a` modulo `q` has `⌊b/q⌋` preimages below `b`, one more when `a < b mod q`. -/
theorem count_mod_eq {q : ℕ} (hq : 0 < q) (b : ℕ) {a : ℕ} (ha : a < q) :
    Nat.count (fun x => x % q = a) b = b / q + if a < b % q then 1 else 0 := by
  have h := Nat.count_modEq_card (b := b) hq a
  rw [Nat.mod_eq_of_lt ha] at h
  rw [← h]
  congr 1
  funext x
  simp only [Nat.ModEq, Nat.mod_eq_of_lt ha]

/-- For `q ≤ 2^64`, each value `a < q` is exactly one word below `2^64` that is kept, `a` itself,
and its coefficient is `a`. -/
theorem count_reject {q : ℕ} (hq : q ≤ 2 ^ 64) {a : ℕ} (ha : a < q) :
    Nat.count (fun x => x < q ∧ x % q = a) (2 ^ 64) = 1 := by
  rw [Nat.count_eq_card_filter_range, Finset.card_eq_one]
  refine ⟨a, Finset.ext fun x => ?_⟩
  simp only [Finset.mem_filter, Finset.mem_range, Finset.mem_singleton]
  constructor
  · rintro ⟨-, hx, rfl⟩
    exact (Nat.mod_eq_of_lt hx).symm
  · rintro rfl
    exact ⟨lt_of_lt_of_le ha hq, ha, Nat.mod_eq_of_lt ha⟩

/-! ## The public-parameter digest -/

/-- DR-011's domain of the public-parameter digest. -/
def ppDomainLabel : String := "ProtogaLattice/v1/pp/poseidon2"

/-- The seed's 32 bytes as 8 four-byte little-endian words. -/
def seedWords (seed : List UInt8) : List ℕ :=
  (List.range 8).map fun k => wordValue ((seed.drop (4 * k)).take 4)

/-- A CCS as numbers: `n`, `M`, `s`, the terms (each its coefficient, `|S_j|` and `S_j`), the
matrices (each its number of cells, then each cell's row, column and value), then the state width
`w` when `w > 0`. -/
def ccsWords {q n M s : ℕ} (C : FqCCS q n M s) : List ℕ :=
  [n, M, s, C.terms.length] ++
    C.terms.flatMap (fun T => T.1.val :: T.2.length :: T.2.map Fin.val) ++
    ((List.finRange s).flatMap fun l =>
      (C.mats l).length :: (C.mats l).flatMap fun c => [c.row.val, c.col.val, c.val.val]) ++
    if C.w = 0 then [] else [C.w]

/-- The digest's I/O pattern, for the CCS `C` and the layout's words `layout`. -/
def ppPattern {q n M s : ℕ} (C : FqCCS q n M s) (layout : List ℕ) : List Op :=
  [Duplex.absorbPattern "pp/setup" 10, Duplex.absorbPattern "pp/ccs" (ccsWords C).length,
    Duplex.absorbPattern "pp/layout" layout.length, Duplex.squeezePattern "pp/digest" kindF 4]

/-- DR-011's public-parameter digest: the statement's `pgl/pp`, of the seed, `κ`, `m`, the CCS and
the layout's words. -/
def ppDigest (q : ℕ) [NeZero q] {n M s : ℕ} (S : Duplex.Sponge q) (params : List ℕ)
    (seed : List UInt8) (κ m : ℕ) (C : FqCCS q n M s) (layout : List ℕ) : List UInt8 :=
  Duplex.bytesOfElems (Duplex.hash S (Duplex.tag (q := q) ppDomainLabel params (ppPattern C layout))
    ((seedWords seed ++ [κ, m] ++ ccsWords C ++ layout).map (Fin.ofNat q)) 4)

end ProtogaLattice.Exec
