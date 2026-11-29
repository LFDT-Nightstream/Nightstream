import NightstreamFPrime.Spec.Compression.Akita.Replay.CausalCells
import NightstreamFPrime.Spec.Compression.Akita.Replay.StageReadings

/-! The address of the model for the events of the sponge before the work of a stage
(Akita revision `d50f700`; ePrint 2026/1983, revision of 2026-11-23, Lemma 10.47,
the paragraph "The prover P"; `docs/akita-work/w21/design.md`, section 3; `Replay/Simulate.lean`,
the functions `resolve` and `back`).

- `digestInput`, `eInput`, `tInput`: the bytes that `fieldDigest`, `ringDigest` and `rowsDigestOf`
  hash.
- `tDigestAt`, `eDigestAt`: the digests of the last blocks in the state before the work of a
  stage. `tFound`, `eFound`: the block of a digest in a record of digest queries, and zero when
  the record has no such block. -/

set_option autoImplicit false

namespace NightstreamFPrime.Spec.Compression.Akita.Replay

open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Extract (Address)

open Replayer

section Bytes

theorem bytesOf_append (a b : ByteArray) : bytesOf (a ++ b) = bytesOf a ++ bytesOf b := by
  unfold bytesOf
  rw [ByteArray.data_append, Array.toList_append, List.map_append]

/-- Two lists of the same count of strings of one length with the same bytes are equal. -/
theorem flatten_inj {β : Type} (n : ℕ) : ∀ (L L' : List (List β)), L.length = L'.length →
    (∀ x ∈ L, x.length = n) → (∀ x ∈ L', x.length = n) → L.flatten = L'.flatten → L = L'
  | [], [], _, _, _, _ => rfl
  | [], _ :: _, length, _, _, _ => by simp at length
  | _ :: _, [], length, _, _, _ => by simp at length
  | a :: L, b :: L', length, sized, sized', same => by
      rw [List.flatten_cons, List.flatten_cons] at same
      obtain ⟨head, tail⟩ := List.append_inj same
        ((sized a List.mem_cons_self).trans (sized' b List.mem_cons_self).symm)
      rw [head, flatten_inj n L L' (by simpa using length)
        (fun x member => sized x (List.mem_cons_of_mem a member))
        (fun x member => sized' x (List.mem_cons_of_mem b member)) tail]

theorem bytesOf_foldl {α : Type} (g : α → ByteArray) : ∀ (l : List α) (init : ByteArray),
    bytesOf (l.foldl (fun out a => out ++ g a) init) =
      bytesOf init ++ (l.map fun a => bytesOf (g a)).flatten
  | [], init => by simp
  | a :: l, init => by
      rw [List.foldl_cons, bytesOf_foldl g l, bytesOf_append, List.map_cons, List.flatten_cons,
        List.append_assoc]

theorem toList_foldl {α β : Type} (g : α → Array β) : ∀ (l : List α) (init : Array β),
    (l.foldl (fun out a => out ++ g a) init).toList =
      init.toList ++ (l.map fun a => (g a).toList).flatten
  | [], init => by simp
  | a :: l, init => by
      rw [List.foldl_cons, toList_foldl g l, Array.toList_append, List.map_cons, List.flatten_cons,
        List.append_assoc]

theorem size_foldl {α β : Type} (g g' : α → Array β) : ∀ (l : List α) (init init' : Array β),
    init.size = init'.size → (∀ a ∈ l, (g a).size = (g' a).size) →
      (l.foldl (fun out a => out ++ g a) init).size =
        (l.foldl (fun out a => out ++ g' a) init').size
  | [], _, _, size, _ => size
  | a :: l, init, init', size, sized => by
      rw [List.foldl_cons, List.foldl_cons]
      exact size_foldl g g' l _ _
        (by rw [Array.size_append, Array.size_append, size, sized a List.mem_cons_self])
        fun x member => sized x (List.mem_cons_of_mem a member)

end Bytes

section Inputs

/-- The bytes that `fieldDigest` hashes: the tag `akita-pcs/field-digest/v8` in 32 bytes, then
the 8 bytes of each word. -/
def digestInput (values : Array Fq) : ByteArray :=
  values.foldl (fun out a => out ++ Setup.littleEndian 8 a.word.toNat)
    ("akita-pcs/field-digest/v8".toUTF8 ++ ByteArray.mk (Array.replicate 7 0))

theorem fieldDigest_input (digest : ByteArray → ByteArray) (values : Array Fq) :
    fieldDigest digest values = digest (digestInput values) := rfl

/-- The bytes that `fieldDigest` hashes give the words, for two arrays of one size. -/
theorem digestInput_inj {a b : Array Fq} (same : digestInput a = digestInput b)
    (size : a.size = b.size) : a = b := by
  have bytes := congrArg bytesOf same
  unfold digestInput at bytes
  rw [← Array.foldl_toList, ← Array.foldl_toList, bytesOf_foldl, bytesOf_foldl] at bytes
  have sized : ∀ (c : Array Fq),
      ∀ x ∈ c.toList.map (fun v : Fq => bytesOf (Setup.littleEndian 8 v.word.toNat)),
        x.length = 8 := by
    intro c x member
    obtain ⟨v, -, rfl⟩ := List.mem_map.mp member
    rw [length_bytesOf]
    exact le64_size _
  have chunks := flatten_inj 8 _ _
    (by rw [List.length_map, List.length_map, Array.length_toList, Array.length_toList, size])
    (sized a) (sized b) (List.append_cancel_left bytes)
  have injective :
      Function.Injective fun v : Fq => bytesOf (Setup.littleEndian 8 v.word.toNat) := by
    intro v w equal
    have nat : v.word.toNat = w.word.toNat :=
      le64_inj v.word.toNat_lt w.word.toNat_lt (bytesOf_injective equal)
    cases v
    cases w
    exact congrArg Fq.mk (UInt64.toNat_inj.mp nat)
  exact Array.toList_inj.mp (List.map_injective_iff.mpr injective chunks)

/-- The canonical coefficients of a ring element give the element. -/
theorem canonical_inj {d : ℕ} [NeZero d] {y y' : Rq d}
    (same : Poly.ofFn d (fun k => Fq.ofNat (coeff y k).val) =
      Poly.ofFn d fun k => Fq.ofNat (coeff y' k).val) : y = y' := by
  refine ext_coeff fun k small => ?_
  have entry := congrArg (fun a => (Poly.get a k).toZq) same
  simp only [Poly.get_ofFn _ small, Fq.toZq_ofNat] at entry
  rwa [ZMod.natCast_zmod_val, ZMod.natCast_zmod_val] at entry

/-- The bytes that `ringDigest` hashes. -/
noncomputable def eInput {d : ℕ} [NeZero d] (y : Rq d) : ByteArray :=
  digestInput (Poly.ofFn d fun k => Fq.ofNat (coeff y k).val)

theorem ringDigest_input (digest : ByteArray → ByteArray) {d : ℕ} [NeZero d] (y : Rq d) :
    ringDigest digest y = digest (eInput y) := rfl

/-- The bytes that `ringDigest` hashes give the ring element. -/
theorem eInput_injective {d : ℕ} [NeZero d] : Function.Injective (eInput (d := d)) :=
  fun _ _ same => canonical_inj (digestInput_inj same (by rw [Poly.size_ofFn, Poly.size_ofFn]))

variable (S : Shape)

/-- The bytes that `rowsDigestOf` hashes. -/
noncomputable def tInput (rows : ℕ → Rq S.innerDegree) : ByteArray :=
  digestInput ((List.range S.innerRank).foldl (fun out r => out ++ Poly.ofFn S.innerDegree
    fun k => Fq.ofNat (coeff (rows r) k).val) #[])

theorem rowsDigestOf_input (digest : ByteArray → ByteArray) (rows : ℕ → Rq S.innerDegree) :
    rowsDigestOf S digest rows = digest (tInput S rows) := rfl

/-- The bytes that `rowsDigestOf` hashes give the rows `0, …, n_A − 1`. -/
theorem tInput_inj {rows rows' : ℕ → Rq S.innerDegree} (same : tInput S rows = tInput S rows') :
    ∀ r < S.innerRank, rows r = rows' r := by
  unfold tInput at same
  have lists := congrArg Array.toList (digestInput_inj same
    (size_foldl _ _ _ _ _ rfl fun r _ => by rw [Poly.size_ofFn, Poly.size_ofFn]))
  rw [toList_foldl, toList_foldl] at lists
  have sized : ∀ (rows : ℕ → Rq S.innerDegree),
      ∀ x ∈ (List.range S.innerRank).map (fun r => (Poly.ofFn S.innerDegree
        fun k => Fq.ofNat (coeff (rows r) k).val).toList), x.length = S.innerDegree := by
    intro rows x member
    obtain ⟨r, -, rfl⟩ := List.mem_map.mp member
    rw [Array.length_toList, Poly.size_ofFn]
  have chunks := flatten_inj S.innerDegree _ _ (by rw [List.length_map, List.length_map])
    (sized rows) (sized rows') (List.append_cancel_left lists)
  intro r below
  exact canonical_inj (Array.toList_inj.mp
    (List.map_inj_left.mp chunks r (List.mem_range.mpr below)))

/-- The rows `0, …, n_A − 1` of a block, and 0 in each other row. -/
noncomputable def rowsOf (rows : ℕ → Rq S.innerDegree) : ℕ → Rq S.innerDegree :=
  fun r => if r < S.innerRank then rows r else 0

theorem rowsOf_rowsOf (rows : ℕ → Rq S.innerDegree) : rowsOf S (rowsOf S rows) = rowsOf S rows := by
  funext r
  by_cases below : r < S.innerRank <;> simp [rowsOf, below]

variable {S}

theorem rowsOf_of_input {rows rows' : ℕ → Rq S.innerDegree}
    (same : tInput S rows = tInput S rows') : rowsOf S rows = rowsOf S rows' := by
  funext r
  by_cases below : r < S.innerRank
  · simp only [rowsOf, below, ↓reduceIte]
    exact tInput_inj S same r below
  · simp only [rowsOf, below, ↓reduceIte]

theorem stateOf_rows (msgs : TerminalMessages) (tLast : ℕ → Rq S.innerDegree) :
    stateOf S msgs (rowsOf S tLast) = stateOf S msgs tLast := by
  funext i r
  simp only [stateOf, rowsOf, r.isLt, ↓reduceIte]

end Inputs

section Pages

variable {E : Type} [Field E] [Algebra Zq E] [Degree2 E]
  (pub : Public) (proof proof' : ByteArray) (messages messages' : Array Message)
  (tLast tLast' : ℕ → Rq Common.terminal.innerDegree)
  (eLast eLast' : Rq Common.terminal.innerDegree)

/-- The last block of `t` in the page `j`: the block for `379 ≤ j`, and zero before. -/
noncomputable def tBlockAt (j : ℕ) : ℕ → Rq Common.terminal.innerDegree :=
  if 379 ≤ j then tLast else fun _ => 0

/-- The last block of `e` in the page `j`: the block for `472 ≤ j`, and zero before. -/
noncomputable def eBlockAt (j : ℕ) : Rq Common.terminal.innerDegree :=
  if 472 ≤ j then eLast else 0

end Pages

section Found

open scoped Classical in
/-- The last block of `t` of a digest in a record of digest queries (input, digest): the rows
`0, …, n_A − 1` of a block whose digest input has this digest in the record, and zero when the
record has no such block. -/
noncomputable def tFound (record : List (ByteArray × ByteArray)) (digest : ByteArray) :
    ℕ → Rq Common.terminal.innerDegree :=
  if found : ∃ rows, (tInput Common.terminal rows, digest) ∈ record then
    rowsOf Common.terminal (Classical.choose found)
  else fun _ => 0

open scoped Classical in
/-- The last block of `e` of a digest in a record of digest queries (input, digest): a block whose
digest input has this digest in the record, and zero when the record has no such block. -/
noncomputable def eFound (record : List (ByteArray × ByteArray)) (digest : ByteArray) :
    Rq Common.terminal.innerDegree :=
  if found : ∃ y : Rq Common.terminal.innerDegree, (eInput y, digest) ∈ record then
    Classical.choose found
  else 0

variable {record record' : List (ByteArray × ByteArray)} {digest : ByteArray}

theorem tFound_eq {tLast : ℕ → Rq Common.terminal.innerDegree}
    (listed : (tInput Common.terminal tLast, digest) ∈ record)
    (single : ∀ input, (input, digest) ∈ record → input = tInput Common.terminal tLast) :
    tFound record digest = rowsOf Common.terminal tLast := by
  have found : ∃ rows, (tInput Common.terminal rows, digest) ∈ record := ⟨tLast, listed⟩
  unfold tFound
  rw [dite_eq_left found]
  exact rowsOf_of_input (single _ (Classical.choose_spec found))

theorem eFound_eq {eLast : Rq Common.terminal.innerDegree}
    (listed : (eInput eLast, digest) ∈ record)
    (single : ∀ input, (input, digest) ∈ record → input = eInput eLast) :
    eFound record digest = eLast := by
  have found : ∃ y : Rq Common.terminal.innerDegree, (eInput y, digest) ∈ record :=
    ⟨eLast, listed⟩
  unfold eFound
  rw [dite_eq_left found]
  exact eInput_injective (single _ (Classical.choose_spec found))

theorem tFound_mono (sub : record ⊆ record')
    (single : ∀ a b d, (a, d) ∈ record' → (b, d) ∈ record' → a = b)
    (found : ∃ rows, (tInput Common.terminal rows, digest) ∈ record) :
    tFound record' digest = tFound record digest := by
  obtain ⟨rows, listed⟩ := found
  rw [tFound_eq listed fun input other => single _ _ _ (sub other) (sub listed),
    tFound_eq (sub listed) fun input other => single _ _ _ other (sub listed)]

theorem eFound_mono (sub : record ⊆ record')
    (single : ∀ a b d, (a, d) ∈ record' → (b, d) ∈ record' → a = b)
    (found : ∃ y : Rq Common.terminal.innerDegree, (eInput y, digest) ∈ record) :
    eFound record' digest = eFound record digest := by
  obtain ⟨y, listed⟩ := found
  rw [eFound_eq listed fun input other => single _ _ _ (sub other) (sub listed),
    eFound_eq (sub listed) fun input other => single _ _ _ other (sub listed)]

end Found

end NightstreamFPrime.Spec.Compression.Akita.Replay
