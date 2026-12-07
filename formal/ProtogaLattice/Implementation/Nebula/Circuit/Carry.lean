import ProtogaLattice.Implementation.Nebula.Circuit.Framing

/-!
# The memory carry's 42 words and the state digest

Decision records: `paper/decisions/DR-029-starstream-prover.md`, unit S3, and
`paper/decisions/DR-033-superneo-configuration.md`, item 2. Ported from SuperNeo at
`4630ccf`, `formal/nightstream-fprime/NightstreamFPrime/Lifecycle/Nebula/Carry.lean` (Apache-2.0;
see `NOTICE`). Only the names and the imports differ, except as follows. The carry's ring is
`Fin 3 → F`, three independent copies over `F` (DR-033), so its challenges take 3 words and its
products 12, one a copy, and it has 42 words in place of SuperNeo's 39. The state digest's tag
is this project's.

Owns the memory carry of SuperNeo's SPEC.md section 7.5 over `Fin 3 → F` and four-word digests:
its 42 words, their canonical decoding, and the state digest that binds the
application words and the carry words into the four Stage 1 application-state
words. It does not own the memory rows or the carry actions. -/

namespace ProtogaLattice.Exec.Memory

open ProtogaLattice.Protocols.Memory

/-- The memory carry over three copies of `F` and four-word digests. -/
abbrev MemoryCarry := Carry (Fin 3 → F) Digest

/-- The 42 carry words of DR-033, in field order: each counter as one word, the three challenges,
each running product as one word a copy, and each digest as four words. -/
def carryVector (c : MemoryCarry) : Fin 42 → F :=
  ![natWord c.segIdx, natWord c.idx, natWord c.ts, c.eta 0, c.eta 1, c.eta 2,
    c.products.read 0, c.products.read 1, c.products.read 2,
    c.products.write 0, c.products.write 1, c.products.write 2,
    c.products.initial 0, c.products.initial 1, c.products.initial 2,
    c.products.final 0, c.products.final 1, c.products.final 2,
    c.proposed.1 0, c.proposed.1 1, c.proposed.1 2, c.proposed.1 3,
    c.proposed.2 0, c.proposed.2 1, c.proposed.2 2, c.proposed.2 3,
    c.seen.ops 0, c.seen.ops 1, c.seen.ops 2, c.seen.ops 3,
    c.seen.initial 0, c.seen.initial 1, c.seen.initial 2, c.seen.initial 3,
    c.seen.final 0, c.seen.final 1, c.seen.final 2, c.seen.final 3,
    c.memRoot 0, c.memRoot 1, c.memRoot 2, c.memRoot 3]

/-- The carry words as a list. -/
def carryWords (c : MemoryCarry) : List F := List.ofFn (carryVector c)

theorem carryWords_length (c : MemoryCarry) : (carryWords c).length = 42 := by
  simp [carryWords]

/-- Four consecutive carry words as a digest. -/
def readDigest (v : Fin 42 → F) (start : ℕ) (fits : start + 3 < 42) : Digest :=
  fun i => v ⟨start + i, by omega⟩

/-- Three consecutive carry words as the three copies. -/
def readCopies (v : Fin 42 → F) (start : ℕ) (fits : start + 2 < 42) : Fin 3 → F :=
  fun c => v ⟨start + c, by omega⟩

/-- DR-033's decoding of the 42 carry words. Every counter is the canonical value of its word. -/
def decodeCarry (v : Fin 42 → F) : MemoryCarry where
  segIdx := (v 0).val
  idx := (v 1).val
  ts := (v 2).val
  eta := readCopies v 3 (by decide)
  products := ⟨readCopies v 6 (by decide), readCopies v 9 (by decide), readCopies v 12 (by decide),
    readCopies v 15 (by decide)⟩
  proposed := (readDigest v 18 (by decide), readDigest v 22 (by decide))
  seen := ⟨readDigest v 26 (by decide), readDigest v 30 (by decide),
    readDigest v 34 (by decide)⟩
  memRoot := readDigest v 38 (by decide)

/-- A carry whose counters are canonical field values. -/
def MemoryCarry.Canonical (c : MemoryCarry) : Prop :=
  c.segIdx < fieldModulus ∧ c.idx < fieldModulus ∧ c.ts < fieldModulus

/-- A natural value below `q` is its field word's value. -/
theorem natWord_val {n : ℕ} (small : n < fieldModulus) : (natWord n).val = n := by
  simp [natWord, Poseidon2.ofNat, Nat.mod_eq_of_lt small]

theorem natWord_of_val (x : F) : natWord x.val = x := by
  apply Fin.ext
  simp [natWord, Poseidon2.ofNat, Nat.mod_eq_of_lt x.isLt]

theorem natWord_zero : natWord 0 = 0 := rfl

theorem natWord_one : natWord 1 = 1 := rfl

theorem digest_ext {d : Digest} (start : ℕ) (fits : start + 3 < 42)
    (v : Fin 42 → F) (at0 : v ⟨start, by omega⟩ = d 0) (at1 : v ⟨start + 1, by omega⟩ = d 1)
    (at2 : v ⟨start + 2, by omega⟩ = d 2) (at3 : v ⟨start + 3, by omega⟩ = d 3) :
    readDigest v start fits = d := by
  funext i
  fin_cases i
  · exact at0
  · exact at1
  · exact at2
  · exact at3

theorem copies_ext {x : Fin 3 → F} (start : ℕ) (fits : start + 2 < 42)
    (v : Fin 42 → F) (at0 : v ⟨start, by omega⟩ = x 0) (at1 : v ⟨start + 1, by omega⟩ = x 1)
    (at2 : v ⟨start + 2, by omega⟩ = x 2) : readCopies v start fits = x := by
  funext i
  fin_cases i
  · exact at0
  · exact at1
  · exact at2

/-- Canonical decoding: decoding inverts the encoding on canonical carries. -/
theorem decodeCarry_carryVector {c : MemoryCarry} (canonical : c.Canonical) :
    decodeCarry (carryVector c) = c := by
  obtain ⟨segIdx, idx, ts, eta, ⟨r, w, i, f⟩, ⟨pOps, pFs⟩, ⟨sOps, sIni, sFin⟩, root⟩ := c
  obtain ⟨hs, hi, ht⟩ := canonical
  simp only [decodeCarry]
  congr 1
  · exact natWord_val hs
  · exact natWord_val hi
  · exact natWord_val ht
  · exact copies_ext _ _ _ rfl rfl rfl
  · congr 1 <;> exact copies_ext _ _ _ rfl rfl rfl
  · congr 1 <;> exact digest_ext _ _ _ rfl rfl rfl rfl
  · congr 1 <;> exact digest_ext _ _ _ rfl rfl rfl rfl
  · exact digest_ext _ _ _ rfl rfl rfl rfl

/-- Canonical decoding: every word vector is the encoding of its canonical decoding. -/
theorem carryVector_decodeCarry (v : Fin 42 → F) : carryVector (decodeCarry v) = v := by
  funext i
  fin_cases i <;> first | exact natWord_of_val _ | rfl

/-- Canonical decoding: the encoding is injective on canonical carries. -/
theorem carryVector_injective {c c' : MemoryCarry} (canonical : c.Canonical)
    (canonical' : c'.Canonical) (same : carryVector c = carryVector c') : c = c' := by
  rw [← decodeCarry_carryVector canonical, ← decodeCarry_carryVector canonical', same]

/-- Every decoded carry is canonical. -/
theorem decodeCarry_canonical (v : Fin 42 → F) : (decodeCarry v).Canonical :=
  ⟨(v 0).isLt, (v 1).isLt, (v 2).isLt⟩

/-- The four Stage 1 application-state words of a memory application: the
SuperNeo's SPEC.md section 7.5 state digest of the application words and the carry words. -/
def stateWords (app carry : List F) : List F :=
  digestWords (squeezeDigest (absorbed [textWords "ProtogaLattice/Nebula/v1/state", app, carry]))

theorem stateWords_length (app carry : List F) : (stateWords app carry).length = 4 := by
  simp [stateWords, digestWords]

/-- A state collision: two different absorbed chunk sequences of the state
digest with the same four words. -/
def StateCollision (app carry app' carry' : List F) : Prop :=
  TranscriptCollision [textWords "ProtogaLattice/Nebula/v1/state", app, carry]
    [textWords "ProtogaLattice/Nebula/v1/state", app', carry']

/-- Equal state words bind the application words and the carry words, or give
a Poseidon2 transcript collision. -/
theorem stateWords_eq_or_collision {app carry app' carry' : List F}
    (small : app.length < fieldModulus) (small' : app'.length < fieldModulus)
    (carrySmall : carry.length < fieldModulus)
    (carrySmall' : carry'.length < fieldModulus)
    (same : stateWords app carry = stateWords app' carry') :
    (app = app' ∧ carry = carry') ∨ StateCollision app carry app' carry' := by
  by_cases chunks : blockChunks [textWords "ProtogaLattice/Nebula/v1/state", app, carry] =
      blockChunks [textWords "ProtogaLattice/Nebula/v1/state", app', carry']
  · have tag : (textWords "ProtogaLattice/Nebula/v1/state").length < fieldModulus := by
      simp [textWords, fieldModulus, Params.v1Modulus]
    have blocksEq := blockChunks_injective
      (bs := [textWords "ProtogaLattice/Nebula/v1/state", app, carry])
      (bs' := [textWords "ProtogaLattice/Nebula/v1/state", app', carry'])
      (by simp only [List.mem_cons, List.mem_nil_iff, or_false]
          rintro b (rfl | rfl | rfl) <;> assumption)
      (by simp only [List.mem_cons, List.mem_nil_iff, or_false]
          rintro b (rfl | rfl | rfl) <;> assumption)
      chunks
    simp only [List.cons.injEq, true_and, and_true] at blocksEq
    exact Or.inl blocksEq
  · exact Or.inr ⟨chunks, List.ofFn_injective same⟩

end ProtogaLattice.Exec.Memory
