import NightstreamFPrime.Spec.Compression.Akita.Replay.Prefix
open NightstreamFPrime.Spec.Compression.Akita.Replay

namespace SeedPage
private theorem foldr_congr_mem {β : Type} (f g : ℕ → β → β) (b : β) : ∀ l : List ℕ,
    (∀ i ∈ l, ∀ acc, f i acc = g i acc) → l.foldr f b = l.foldr g b
  | [], _ => rfl
  | i :: l, same => by
      simp only [List.foldr_cons]
      rw [foldr_congr_mem f g b l fun j member => same j (List.mem_cons_of_mem _ member),
        same i List.mem_cons_self]


private theorem getByte (bytes : ByteArray) (i : Nat) :
    bytes.get! i = bytes.data.toList[i]?.getD 0 := by
  cases bytes with
  | mk data =>
    change data[i]! = _
    rw [← Array.getElem!_toList, List.getElem!_eq_getElem?_getD]
    rfl

private theorem wordLeft (a b : ByteArray) (at_ : Nat) (small : at_ + 8 ≤ a.size) :
    Setup.word (a ++ b) at_ = Setup.word a at_ := by
  unfold Setup.word
  apply foldr_congr_mem
  intro i h acc
  have hi := List.mem_range.mp h
  have hlen : at_ + i < a.data.toList.length := by change _ < a.size; omega
  simp only [getByte, ByteArray.data_append, Array.toList_append, List.getElem?_append_left hlen]

private theorem wordRight (a b : ByteArray) (at_ : Nat) (large : a.size ≤ at_) :
    Setup.word (a ++ b) at_ = Setup.word b (at_ - a.size) := by
  unfold Setup.word
  apply foldr_congr_mem
  intro i h acc
  have hlen : a.data.toList.length ≤ at_ + i := by change a.size ≤ _; omega
  simp only [getByte, ByteArray.data_append, Array.toList_append, List.getElem?_append_right hlen]
  congr 4
  change at_ + i - a.size = _
  omega

structure Valid (b : ByteArray) (words : Array Fq) : Prop where
  size : b.size = 8 * words.size
  word : ∀ i : Fin words.size, Fq.ofWord? (Setup.word b (8*i.val)) = some words[i.val]

theorem join {a b : ByteArray} {v w : Array Fq} (av : Valid a v) (bw : Valid b w) :
    Valid (a ++ b) (v ++ w) := by
  constructor
  · rw [ByteArray.size_append, Array.size_append, av.size, bw.size, Nat.mul_add]
  · intro ⟨i, hi⟩
    have hl := hi
    rw [Array.size_append] at hl
    change Fq.ofWord? (Setup.word (a ++ b) (8*i)) = some (v ++ w)[i]
    by_cases left : i < v.size
    · rw [wordLeft _ _ _ (by rw [av.size]; omega), Array.getElem_append_left left]
      exact av.word ⟨_, left⟩
    · have j : i-v.size < w.size := by omega
      rw [wordRight _ _ _ (by rw [av.size]; omega), av.size, ← Nat.mul_sub, Array.getElem_append_right (by omega)]
      exact bw.word ⟨_, j⟩

private def keep (n : Nat) (g : Nat → Option Fq) (i : Nat) (a : Array Fq) : Id (ForInStep (Array Fq)) :=
  if a.size = n then .done a else .yield ((g i).elim a a.push)

private def readPage (n : Nat) (raw : ByteArray) : Option (Array Fq) := Id.run do
  let kept ← forIn (List.range' 0 (n+64)) (Array.emptyWithCapacity n)
    (keep n fun i => Fq.ofWord? (Setup.word raw (8*i)))
  return if kept.size = n then some kept else none

private theorem read_eq (seed : ByteArray) (j n : Nat) :
    Setup.page seed j n = readPage n (Setup.shake256 (Setup.pageHeader seed j) (8*(n+64))) := by
  unfold Setup.page readPage keep
  simp only [Std.Legacy.Range.forIn_eq_forIn_range']
  congr 2
  rw [show [:n+64].size = n+64 by simp [Std.Legacy.Range.size]]
  congr 1
  funext i a
  by_cases full : a.size = n
  · simp only [full, ↓reduceIte]
    rfl
  · simp only [full, ite_false]
    cases Fq.ofWord? (Setup.word (Setup.shake256 (Setup.pageHeader seed j) (8*(n+64))) (8*i)) <;> rfl

private theorem wordsList {words : Array Fq} (g : Nat → Option Fq)
    (hw : ∀ i : Fin words.size, g i.val = some words[i.val]) :
    (List.range' 0 words.size).filterMap g = words.toList := by
  have same : ∀ i ∈ List.range' 0 words.size, g i = some (words.getD i Fq.zero) := by
    intro i hi
    have h : i < words.size := by simpa [← List.range_eq_range'] using hi
    simpa [Array.getD, h] using hw ⟨i,h⟩
  rw [List.filterMap_congr same]
  simp only [List.filterMap_eq_map']
  apply List.ext_getElem
  · simp
  · intro i h₁ h₂
    simp [Array.getD, show i < words.size by simpa using h₂]

theorem pageOfBytes {seed : ByteArray} {page n : Nat} {raw : ByteArray} {words : Array Fq}
    (hash : Setup.shake256 (Setup.pageHeader seed page) (8*(n+64)) = raw)
    (count : words.size = n+64) (valid : Valid raw words) :
    Setup.page seed page n = some (words.extract 0 n) := by
  rw [read_eq, hash]
  let g := fun i => Fq.ofWord? (Setup.word raw (8*i))
  let r := Id.run (forIn (List.range' 0 (n+64)) (Array.emptyWithCapacity n) (keep n g))
  have result := forIn_kept g n (keep n g) (fun _ _ => rfl) (List.range' 0 (n+64))
    (Array.emptyWithCapacity n) (by simp)
  have data := wordsList g valid.word
  rw [count] at data
  change r.toList = _ at result
  have eq : r = words.extract 0 n := by
    apply Array.toList_inj.mp
    simpa [data] using result
  have len : (words.extract 0 n).size = n := by simp [Array.size_extract, count]
  change (if r.size = n then some r else none) = _
  simp [eq,len]

end SeedPage
