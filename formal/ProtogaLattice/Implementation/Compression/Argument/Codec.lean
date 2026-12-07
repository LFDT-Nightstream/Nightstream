import ProtogaLattice.Implementation.Compression.Run.Prefix

/-!
# Canonical length-prefixed fields in the kind-15 aggregate argument

The count is one canonical field word, as in `Reader::count` and `read_bytes` in
`crates/protogalattice/src/lifecycle/compressed/codec.rs`.
-/

namespace ProtogaLattice.Exec.IVC.Lane.CompressedArgument

open LaneAccCodec CompressedPrefix

abbrev Bytes := List UInt8

structure Codec (α : Type) where
  encode : α → Bytes
  read : Bytes → Option (α × Bytes)
  canonical : ∀ bs a tail, read bs = some (a,tail) ↔ bs = encode a ++ tail

def fixed {α : Type} (f : Fixed α) : Codec α :=
  ⟨f.encode, readFixed f, fun bs x tail => readFixed_iff f bs tail x⟩

def Codec.pair {α β : Type} (a : Codec α) (b : Codec β) : Codec (α × β) where
  encode p := a.encode p.1 ++ b.encode p.2
  read bs := do
    let (x,rest) ← a.read bs
    let (y,tail) ← b.read rest
    return ((x,y),tail)
  canonical bs p tail := by
    rcases p with ⟨x,y⟩
    constructor
    · intro h
      obtain ⟨⟨_,mid⟩,ha,h⟩ := Option.bind_eq_some_iff.mp h
      obtain ⟨⟨_,_⟩,hb,h⟩ := Option.bind_eq_some_iff.mp h
      cases Option.some.inj h
      rw [(a.canonical ..).mp ha,(b.canonical ..).mp hb,List.append_assoc]
    · rintro rfl
      rw [List.append_assoc]
      simp only [(a.canonical _ _ _).mpr rfl,Option.bind_eq_bind,Option.bind_some,(b.canonical _ _ _).mpr rfl]
      rfl

def word : Fixed Field := ClearProofCodec.coefficient (by decide)

def counted {α : Field → Type} (payload : (n : Field) → Fixed (α n)) : Codec ((n : Field) × α n) where
  encode p := word.encode p.1 ++ (payload p.1).encode p.2
  read bs := do
    let (n,rest) ← readFixed word bs
    if (payload n).width ≤ rest.length then
      (readFixed (payload n) rest).map fun (v,tail) => (⟨n,v⟩,tail)
    else none
  canonical bs p tail := by
    rcases p with ⟨n,v⟩
    constructor
    · intro h
      obtain ⟨⟨m,rest⟩,count,h⟩ := Option.bind_eq_some_iff.mp h
      dsimp only at h
      split at h
      · obtain ⟨⟨x,t⟩,hx,h⟩ := Option.map_eq_some_iff.mp h
        cases h
        rw [(readFixed_iff ..).mp count,(readFixed_iff ..).mp hx,List.append_assoc]
      · contradiction
    · rintro rfl
      rw [List.append_assoc]
      have len : (payload n).width ≤ ((payload n).encode v ++ tail).length := by
        rw [List.length_append,(payload n).size]
        omega
      simp only [(readFixed_iff ..).mpr rfl,Option.bind_eq_bind,Option.bind_some,ite_eq_left len,Option.map_some]

def byteVector (n : Field) : Fixed (List.Vector UInt8 n.val) where
  width := n.val
  encode v := v.val
  decode bs := if h : bs.length=n.val then some ⟨bs,h⟩ else none
  size v := v.property
  canonical bs v := by
    rcases v with ⟨l,hl⟩
    split
    · constructor
      · intro h; exact (congrArg Subtype.val (Option.some.inj h)).symm
      · rintro rfl; rfl
    · rename_i h
      exact ⟨nofun, fun eq => False.elim (h (eq ▸ hl))⟩

abbrev Blob := (n : Field) × List.Vector UInt8 n.val

def blob : Codec Blob := counted byteVector

/-- Rust `compress::akita::commitment` deserializes a compressed group, serializes it again
and checks every original byte. Both library operations may fail. -/
def akitaCommitment {α : Type} (decode : Bytes → Option α) (encode : α → Option Bytes) (bs : Bytes) : Bool :=
  (decode bs >>= encode) == some bs

theorem akitaCommitment_iff {α : Type} (decode : Bytes → Option α) (encode : α → Option Bytes) (bs : Bytes) :
    akitaCommitment decode encode bs = true ↔ ∃ c, decode bs = some c ∧ encode c = some bs := by
  rw [akitaCommitment,beq_iff_eq]
  exact Option.bind_eq_some_iff

def commitment (valid : Bytes → Bool) : Codec {x : Blob // valid x.2.val = true} where
  encode x := blob.encode x.val
  read bs := do
    let (x,tail) ← blob.read bs
    if h : valid x.2.val then some (⟨x,h⟩,tail) else none
  canonical bs p tail := by
    rcases p with ⟨p,hp⟩
    constructor
    · intro h
      obtain ⟨⟨x,t⟩,hx,h⟩ := Option.bind_eq_some_iff.mp h
      dsimp only at h
      split at h
      · cases h; exact (blob.canonical ..).mp hx
      · contradiction
    · rintro rfl
      simp only [(blob.canonical ..).mpr rfl,Option.bind_eq_bind,Option.bind_some,dite_eq_left hp]

def Codec.exact {α : Type} (c : Codec α) (bs : Bytes) : Option α := do
  let (a,rest) ← c.read bs
  if rest.isEmpty then some a else none

theorem Codec.exact_iff {α : Type} (c : Codec α) (bs : Bytes) (x : α) :
    c.exact bs = some x ↔ bs = c.encode x := by
  constructor
  · intro h
    obtain ⟨⟨y,rest⟩,hr,h⟩ := Option.bind_eq_some_iff.mp h
    dsimp only at h
    split at h
    · rename_i empty
      cases h
      have eq := (c.canonical ..).mp hr
      simpa only [List.isEmpty_iff.mp empty,List.append_nil] using eq
    · contradiction
  · rintro rfl
    have hr : c.read (c.encode x) = some (x,[]) := (c.canonical ..).mpr (List.append_nil _).symm
    simp only [Codec.exact,hr,Option.bind_eq_bind,Option.bind_some,List.isEmpty_nil,ite_true]

theorem Codec.trailing {α : Type} (c : Codec α) (x : α) (tail : Bytes) (nonempty : tail ≠ []) :
    c.exact (c.encode x ++ tail) = none := by
  rw [Codec.exact,(c.canonical ..).mpr rfl]
  simp only [Option.bind_eq_bind,Option.bind_some,ite_eq_right (fun h => nonempty (List.isEmpty_iff.mp h))]

theorem Codec.truncated {α : Type} (c : Codec α) (x : α) (n : ℕ) (short : n < (c.encode x).length) :
    c.exact ((c.encode x).take n) = none := by
  cases h : c.exact ((c.encode x).take n) with
  | none => rfl
  | some y =>
    have head := (c.exact_iff ..).mp h
    let tail := (c.encode x).drop n
    have layout : c.encode y ++ tail = c.encode x := by rw [← head,List.take_append_drop]
    have trailing : c.exact (c.encode x) = none := layout ▸ c.trailing y tail (by
      intro empty
      have z := congrArg List.length empty
      simp only [tail,List.length_drop,List.length_nil] at z
      omega)
    rw [(c.exact_iff ..).mpr rfl] at trailing
    contradiction

end ProtogaLattice.Exec.IVC.Lane.CompressedArgument
