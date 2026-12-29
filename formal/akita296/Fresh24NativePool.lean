import Fresh24NativeWidths
import ProtogaLattice.Compression.Akita.Replay.SamplerFairField

set_option autoImplicit false
namespace ProtogaLattice.Akita.Fresh24.NativePool
open ProtogaLattice.Compression.Akita.Replay

def accept (w : UInt64) : Option Fq :=
  if w < 18446744073709551557 then some ⟨w⟩ else none

private theorem accept_eq (w : UInt64) : accept w = Fq.ofWord? w := by
  unfold accept Fq.ofWord?
  have h : w < 18446744073709551557 ↔ w.toNat < ProtogaLattice.Compression.Akita.fieldModulus := Iff.rfl
  by_cases hw : w < 18446744073709551557
  · simp [hw, h.mp hw]
  · have hn : ¬ w.toNat < ProtogaLattice.Compression.Akita.fieldModulus := fun hl => hw (h.mpr hl)
    simp [hw, hn]

def scan : List UInt64 → Option (Fq × List UInt64)
  | [] => none
  | w :: ws => match accept w with
    | some x => some (x, ws)
    | none => scan ws

def loop : Nat → List UInt64 → Option (List Ext)
  | 0, _ => some []
  | n+1, ws => do
    let (x, tail) ← scan ws
    let (y, rest) ← scan tail
    return ⟨x,y⟩ :: (← loop n rest)

def wordLoop : List UInt64 → Nat → Option Fq → Option (List Ext)
  | [], _, _ => none
  | w :: ws, n, none =>
    if w < 18446744073709551557 then wordLoop ws n (some ⟨w⟩) else wordLoop ws n none
  | w :: ws, n, some first =>
    if w < 18446744073709551557 then
      let pair : Ext := ⟨first, ⟨w⟩⟩
      match n with
      | 0 => some [pair]
      | k+1 => (wordLoop ws k none).map (pair :: ·)
    else wordLoop ws n (some first)

private def waiting (n : Nat) (first : Option Fq) (ws : List UInt64) : Option (List Ext) :=
  match first with
  | none => loop (n+1) ws
  | some x => do
    let (y,rest) ← scan ws
    return ⟨x,y⟩ :: (← loop n rest)

private theorem wordLoop_eq (ws : List UInt64) (n : Nat) (first : Option Fq) :
    wordLoop ws n first = waiting n first ws := by
  induction ws generalizing n first with
  | nil => cases first <;> simp [wordLoop,waiting,loop,scan]
  | cons w ws ih =>
    by_cases h : w < 18446744073709551557
    · cases first with
      | none => simp [wordLoop,h,ih,waiting,loop,scan,accept]
      | some x =>
        cases n with
        | zero => simp [wordLoop,h,waiting,loop,scan,accept]
        | succ n => simp [wordLoop,h,ih,waiting,loop,scan,accept,Option.map_eq_bind]
    · cases first <;> simp [wordLoop,h,ih,waiting,loop,scan,accept]

private def pairs : Nat → List Fq → Option (List Ext)
  | 0, _ => some []
  | n+1, x :: y :: xs => return ⟨x,y⟩ :: (← pairs n xs)
  | _+1, _ => none

private theorem scan_ok {ws : List UInt64} {x xs} (h : scan ws = some (x,xs)) :
    ws.filterMap Fq.ofWord? = x :: xs.filterMap Fq.ofWord? := by
  induction ws with
  | nil => simp [scan] at h
  | cons w ws ih =>
    cases v : accept w with
    | none => exact (List.filterMap_cons_none ((accept_eq w) ▸ v)).trans (ih (by simpa [scan,v] using h))
    | some a =>
      have p : a = x ∧ ws = xs := by simpa [scan,v] using h
      obtain ⟨rfl,rfl⟩ := p
      exact List.filterMap_cons_some ((accept_eq w) ▸ v)

private theorem scan_end {ws : List UInt64} (h : scan ws = none) :
    ws.filterMap Fq.ofWord? = [] := by
  induction ws with
  | nil => rfl
  | cons w ws ih =>
    cases v : accept w with
    | none => exact (List.filterMap_cons_none ((accept_eq w) ▸ v)).trans (ih (by simpa [scan,v] using h))
    | some a => simp [scan,v] at h

private theorem loop_eq (n : Nat) (ws : List UInt64) : loop n ws = pairs n (ws.filterMap Fq.ofWord?) := by
  induction n generalizing ws with
  | zero => rfl
  | succ n ih =>
    cases x : scan ws with
    | none => simp [loop,x,scan_end x,pairs]
    | some pair =>
      rcases pair with ⟨a,l⟩
      rw [scan_ok x]
      cases y : scan l with
      | none => simp [loop,x,y,scan_end y,pairs]
      | some pair =>
        rcases pair with ⟨b,r⟩
        rw [scan_ok y]
        simp [loop,x,y,pairs,ih]

private def byIndex (xs : List Fq) (n : Nat) : List Ext :=
  (List.range n).map fun i => ⟨xs[2*i]!,xs[2*i+1]!⟩

private theorem byIndex_cons (n : Nat) (a b : Fq) (l : List Fq) :
    byIndex (a :: b :: l) (n+1) = ⟨a,b⟩ :: byIndex l n := by
  simp only [byIndex,List.range_succ_eq_map,List.map_cons,List.map_map]
  congr 1

private theorem pairs_eq (n : Nat) (xs : List Fq) :
    pairs n xs = (if xs.length < 2*n then none else some (byIndex xs n)) := by
  induction n generalizing xs with
  | zero => simp [pairs,byIndex]
  | succ n ih =>
    cases xs with
    | nil => simp [pairs]
    | cons a l =>
      cases l with
      | nil => simp [pairs]; omega
      | cons b l =>
        rw [pairs,ih,byIndex_cons]
        by_cases enough : l.length < 2*n <;> simp [enough, Nat.mul_succ]

private theorem byIndex_take (n : Nat) (xs : List Fq) : byIndex (xs.take (2*n)) n = byIndex xs n := by
  apply List.map_congr_left
  intro i hi
  have il := List.mem_range.mp hi
  simp only [List.getElem!_eq_getElem?_getD,List.getElem?_take]
  simp [show 2*i < 2*n by omega, show 2*i+1 < 2*n by omega]

theorem decode_eq (bytes : ByteArray) (n : Nat) :
    (loop n ((List.range (bytes.size / 8)).map fun i => Wire.word bytes (8*i))).map List.toArray =
      decodePool bytes n := by
  rw [loop_eq,pairs_eq,decodePool_eq]
  simp only [List.filterMap_map]
  let xs := (List.range (bytes.size / 8)).filterMap fun i => Fq.ofWord? (Wire.word bytes (8*i))
  change (if xs.length < 2*n then none else some (byIndex xs n)).map List.toArray =
    paired n (xs.take (2*n)).toArray
  unfold paired
  simp only [List.size_toArray,List.length_take]
  by_cases short : xs.length < 2*n
  · simp [short, show min (2*n) xs.length < 2*n by omega]
  · simp only [short, ite_false, Option.map_some, show ¬min (2*n) xs.length < 2*n by omega]
    congr 1
    rw [← byIndex_take n xs]
    apply Array.toList_inj.mp
    simp [byIndex]
def compiledLoop (bytes : ByteArray) : Nat → Option (Array Ext)
  | 0 => some #[]
  | n+1 => (wordLoop ((List.range (bytes.size / 8)).map fun i => Wire.word bytes (8*i)) n none).map List.toArray

theorem compiledLoop_eq (bytes : ByteArray) (n : Nat) : compiledLoop bytes n = decodePool bytes n := by
  rw [← decode_eq]
  cases n with
  | zero => rfl
  | succ n => simp [compiledLoop,wordLoop_eq,waiting]
def decode (bytes : ByteArray) (count : Nat) : Option (Array Ext) := do
  let width ← NativeWidths.returns[count]?
  if bytes.size = width then compiledLoop bytes count else none

theorem schedule_decode {zMax rice : Nat} {plan : Array Run} {ops : Array Op}
    (generated : script (layout24 zMax rice) plan = .ok ops) {key : Key} {count : Nat}
    (present : Op.challenge key count ∈ ops.toList) (bytes : ByteArray) :
    decode bytes count =
      if bytes.size = poolBytes (2*count) then decodePool bytes count else none := by
  rw [decode, NativeWidths.all_field_widths generated present]
  simp [compiledLoop_eq]
#audit_axioms ProtogaLattice.Akita.Fresh24.NativePool.schedule_decode
#audit_axioms ProtogaLattice.Akita.Fresh24.NativePool.compiledLoop_eq
#audit_axioms ProtogaLattice.Akita.Fresh24.NativePool.decode_eq
end ProtogaLattice.Akita.Fresh24.NativePool
