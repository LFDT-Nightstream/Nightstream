import Decoder
import WordBytes

namespace W24.NativeWire
open ProtogaLattice.Compression.Akita ProtogaLattice.Compression.Akita.Replay

structure Group (α : Type) where
  values : Array α
  cursor : Nat
  remaining : Nat

def readLoop (read : Nat → Nat → Nat → Option (α × Nat × Nat)) (base remaining : Nat) :
    Nat → Option (Group α)
  | 0 => some ⟨#[],base,remaining⟩
  | n+1 => do
    let g ← readLoop read base remaining n
    let (next,c,left) ← read n g.cursor g.remaining
    return ⟨g.values.push next,c,left⟩

def words (proof : ByteArray) (offset count : Nat) : Array Fq :=
  (Array.range count).map fun i => ⟨Wire.word proof (offset + 8*i)⟩

def pairs (proof : ByteArray) (offset count : Nat) : Array Ext :=
  (Array.range count).map fun i =>
    ⟨⟨Wire.word proof (offset + 16*i)⟩,⟨Wire.word proof (offset + 16*i+8)⟩⟩

private theorem wordTail (p : ByteArray) (o n : Nat) :
    words p o (n+1) = (words p o n).push ⟨Wire.word p (o + 8*n)⟩ := by
  simp [words, Array.range_succ]

private theorem wireIfCanonical (proof : ByteArray) (offset count : Nat)
    (fits : offset + 8*count ≤ proof.size)
    (canonical : ∀ i < count, (Wire.word proof (offset+8*i)).toNat < fieldModulus) :
    Wire.fields proof offset count = some (words proof offset count) := by
  simp only [Wire.fields, Nat.not_lt.mpr fits, ite_false]
  induction count with
  | zero => simp [words]
  | succ n ih =>
    have prev := ih (by omega) (fun i hi => canonical i (by omega))
    simp only [List.range_succ, List.foldlM_append, List.foldlM_cons, List.foldlM_nil]
    change _ = some (words proof offset (n+1))
    simp only [Array.emptyWithCapacity_eq] at *
    rw [prev]
    simp [Fq.ofWord?,canonical n (by omega),wordTail]

private theorem wirePairs (proof : ByteArray) (offset count : Nat)
    (fits : offset + 16*count ≤ proof.size)
    (canonical : ∀ i < 2*count, (Wire.word proof (offset+8*i)).toNat < fieldModulus) :
    Wire.exts proof offset count = some (pairs proof offset count) := by
  have decoded := wireIfCanonical proof offset (2*count) (by omega) canonical
  simp [Wire.exts,decoded,pairs]
  intro i hi
  have real : 2*i < (words proof offset (2*count)).size := by simp [words]; omega
  have imag : 2*i+1 < (words proof offset (2*count)).size := by simp [words]; omega
  rw [getElem!_pos (words proof offset (2*count)) (2*i) real, getElem!_pos (words proof offset (2*count)) (2*i+1) imag]
  simp only [words,Array.getElem_map,Array.getElem_range]
  simp [show offset+8*(2*i) = offset+16*i by omega,
    show offset+8*(2*i+1) = offset+16*i+8 by omega]


inductive AtomKind | base | extension
open AtomKind

def AtomKind.Value : AtomKind → Type
  | .base => Fq
  | .extension => Ext

def AtomKind.width : AtomKind → Nat
  | .base => 1
  | .extension => 2

def AtomKind.atOffset (k : AtomKind) (p : ByteArray) (o : Nat) : k.Value :=
  match k with
  | .base => ⟨Wire.word p o⟩
  | .extension => ⟨⟨Wire.word p o⟩,⟨Wire.word p (o+8)⟩⟩

def AtomKind.read (k : AtomKind) (p : ByteArray) (alive allocationFailed : Bool) (o remaining : Nat) :
    Option (k.Value × Nat × Nat) :=
  match k with
  | .base => fieldRead p o remaining alive
  | .extension => extRead p o remaining alive allocationFailed

private theorem atomSuccess (k : AtomKind) (p : ByteArray) (alive failed : Bool)
    {o left cursor : Nat} {v : k.Value}
    (ok : k.read p alive failed o (p.size-o) = some (v,cursor,left)) :
    v = k.atOffset p o ∧ cursor = o+8*k.width ∧ left = p.size - cursor ∧
    cursor ≤ p.size ∧ ∀ i < k.width, (Wire.word p (o+8*i)).toNat < fieldModulus := by
  cases k with
  | base =>
    simp only [AtomKind.read,fieldRead] at ok
    split at ok
    · rename_i guard
      simp at ok
      obtain ⟨rfl,rfl,rfl⟩ := ok
      refine ⟨rfl,rfl,by omega,by omega,?_⟩
      rintro i hi
      have ii : i=0 := by change i < 1 at hi; omega
      subst i; exact guard.2.2
    · contradiction
  | extension =>
    simp only [AtomKind.read,extRead] at ok
    split at ok
    · rename_i guard
      simp at ok
      obtain ⟨rfl,rfl,rfl⟩ := ok
      refine ⟨rfl,rfl,by omega,by omega,?_⟩
      rintro i hi
      simp only [Nat.add_zero] at guard
      change i < 2 at hi
      rcases (show i=0 ∨ i=1 by omega) with rfl|rfl <;>
        simp [fieldModulus, ProtogaLattice.Params.v1Modulus] <;> omega
    · contradiction

private def samples (k : AtomKind) (p : ByteArray) (o n : Nat) :=
  (Array.range n).map fun i => k.atOffset p (o+8*k.width*i)

private theorem readSuccess (k : AtomKind) (proof : ByteArray) (offset n : Nat)
    (alive failed : Nat → Bool) (start : offset ≤ proof.size) {g : Group k.Value}
    (success : readLoop (fun i => k.read proof (alive i) (failed i)) offset (proof.size-offset) n = some g) :
    g.values = samples k proof offset n ∧ g.cursor = offset + 8*k.width*n ∧
    g.remaining = proof.size-g.cursor ∧ g.cursor ≤ proof.size ∧
    ∀ j < k.width*n, (Wire.word proof (offset+8*j)).toNat < fieldModulus := by
  induction n generalizing g with
  | zero =>
    simp [readLoop] at success
    subst g
    simp [samples,start]
  | succ n ih =>
    simp only [readLoop,Option.bind_eq_bind,Option.bind_eq_some_iff] at success
    obtain ⟨prev,up,⟨⟨v,c,left⟩,step,done⟩⟩ := success
    cases done
    obtain ⟨vals,pos,rest,_,canonical⟩ := ih up
    rw [rest] at step
    obtain ⟨value,advance,remains,fits,more⟩ := atomSuccess k proof _ _ step
    dsimp only
    rw [vals,value,pos] at *
    refine ⟨by simp [samples,Array.range_succ],?_,remains,fits,?_⟩
    · rw [advance,Nat.mul_succ]; omega
    · intro j lt
      by_cases old : j < k.width*n
      · exact canonical j old
      · have less : j-k.width*n < k.width := by rw [Nat.mul_succ] at lt; omega
        have current := more _ less
        have eq : offset+8*j = offset+8*k.width*n+8*(j-k.width*n) := by
          have sum : k.width*n + (j-k.width*n) = j := by omega
          rw [Nat.mul_assoc 8]; omega
        simpa only [eq] using current

def AtomKind.encode (k : AtomKind) : k.Value → ByteArray :=
  match k with
  | .base => fieldBytes
  | .extension => extensionBytes

def encodeGroup (k : AtomKind) (vs : Array k.Value) :=
  vs.foldl (fun acc v => acc ++ k.encode v) ByteArray.empty

private theorem encodedAtom (k : AtomKind) (p : ByteArray) (o : Nat)
    (fits : o+8*k.width ≤ p.size) :
    k.encode (k.atOffset p o) = p.extract o (o + 8*k.width) := by
  cases k with
  | base => exact wordBytes p o fits
  | extension =>
    change o+16 ≤ p.size at fits
    change le64 (Wire.word p o).toNat ++ le64 (Wire.word p (o+8)).toNat = p.extract o (o+16)
    rw [wordBytes p o (by omega),wordBytes p (o+8) (by omega),ByteArray.extract_append_extract]
    simp

private theorem encodedSamples (k : AtomKind) (p : ByteArray) (o n : Nat)
    (fits : o + 8*k.width*n ≤ p.size) :
    encodeGroup k (samples k p o n) = p.extract o (o + 8*k.width*n) := by
  induction n with
  | zero => simp [encodeGroup,samples,show Array.range 0 = #[] by decide +kernel]
  | succ n ih =>
    have step : o + 8*k.width*(n+1) = o + 8*k.width*n + 8*k.width := by rw [Nat.mul_succ]; omega
    rw [step] at fits ⊢
    have old := ih (by omega)
    have tail : samples k p o (n+1) = (samples k p o n).push (k.atOffset p (o+8*k.width*n)) := by
      simp [samples,Array.range_succ]
    simp only [encodeGroup,tail,Array.foldl_push] at *
    rw [old,encodedAtom _ _ _ fits,ByteArray.extract_append_extract]
    simp

def AtomKind.wire (k : AtomKind) (p : ByteArray) (offset count : Nat) : Option (Array k.Value) :=
  match k with
  | .base => Wire.fields p offset count
  | .extension => Wire.exts p offset count

theorem acceptedGroup (k : AtomKind) (p : ByteArray) (offset count : Nat)
    (alive failed : Nat → Bool) (initial : offset ≤ p.size) {g : Group k.Value}
    (success : readLoop (fun i => k.read p (alive i) (failed i)) offset (p.size-offset) count = some g) :
    k.wire p offset count = some g.values ∧ g.cursor = offset + 8*k.width*count ∧
    g.remaining = p.size - g.cursor ∧ g.cursor ≤ p.size ∧
    wordPadded (encodeGroup k g.values) = p.extract offset g.cursor := by
  obtain ⟨values,pos,rem,fit,canonical⟩ := readSuccess k p offset count alive failed initial success
  rw [values,pos] at *
  refine ⟨?_,rfl,rem,fit,?_⟩
  · cases k with
    | base => exact wireIfCanonical p offset count fit (by simpa [AtomKind.width] using canonical)
    | extension => exact wirePairs p offset count fit canonical
  · rw [encodedSamples k p offset count fit]
    have size : (p.extract offset (offset+8*k.width*count)).size = 8*k.width*count := by
      simp [ByteArray.size_extract, Nat.min_eq_left fit]
    unfold wordPadded
    rw [size]
    have aligned : (8*k.width*count)%8 = 0 := by simp [Nat.mul_assoc]
    rw [aligned]; simp [zeros,ByteArray.ext_iff]

def onChannel (k : AtomKind) (p : ByteArray) (offset count : Nat) (reserveOk readerOk : Bool)
    (alive failed : Nat → Bool) : Option (Group k.Value × Option ByteArray) := do
  guard reserveOk
  if count = 0 then return (⟨#[], offset, p.size-offset⟩, none)
  guard readerOk
  let g ← readLoop (fun i => k.read p (alive i) (failed i)) offset (p.size-offset) count
  return (g, some (wordPadded (encodeGroup k g.values)))

theorem acceptedChannel (k : AtomKind) (p : ByteArray) (offset count : Nat)
    (reserveOk readerOk : Bool) (alive failed : Nat → Bool) (initial : offset ≤ p.size)
    {g : Group k.Value} {payload : Option ByteArray}
    (success : onChannel k p offset count reserveOk readerOk alive failed = some (g,payload)) :
    k.wire p offset count = some g.values ∧ g.cursor = offset + 8*k.width*count ∧
      g.remaining = p.size-g.cursor ∧
      payload = (if count = 0 then none else some (p.extract offset g.cursor)) := by
  cases reserveOk <;> simp [onChannel] at success
  by_cases empty : count = 0
  · subst count; simp at success
    obtain ⟨rfl,rfl⟩ := success
    cases k <;> simp [AtomKind.wire,Wire.exts,Wire.fields,Array.emptyWithCapacity_eq,
      Nat.not_lt.mpr initial, show Array.range 0 = #[] by decide +kernel] <;> rfl
  · cases readerOk <;> simp [empty] at success
    cases step : readLoop (fun i => k.read p (alive i) (failed i)) offset (p.size-offset) count with
    | none => simp [step] at success
    | some out =>
      simp [step] at success
      obtain ⟨rfl,rfl⟩ := success
      obtain ⟨msg,end_,left,_,bytes⟩ := acceptedGroup k p offset count alive failed initial step
      exact ⟨msg,end_,left,by simp [empty,bytes]⟩

#audit_axioms W24.NativeWire.acceptedChannel
#audit_axioms W24.NativeWire.acceptedGroup
end W24.NativeWire
