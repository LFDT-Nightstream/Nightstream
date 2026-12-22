import ProtogaLattice.Spec.Compression.Argument.Syntax

/-! # Kind-11 LaneKey versions 1–4 (folding/mod.rs and circuit/ccs/mod.rs) -/

namespace ProtogaLattice.Exec.LaneKey

open LaneAccCodec IVC.Lane.CompressedArgument
abbrev U32 := Fin (256^4)
abbrev U64 := Fin (256^8)
abbrev Field := Fin Params.v1Modulus

def little (n : ℕ) : Fixed (Fin (256^n)) where
  width := n
  encode x := wordBytes n x.val
  decode bs := if h : bs.length = n then some ⟨wordValue bs, h ▸ wordValue_lt bs⟩ else none
  size x := length_wordBytes n x.val
  canonical bs x := by
    constructor
    · intro ok
      split at ok
      · rename_i len
        cases ok
        change wordBytes n (wordValue bs) = bs
        rw [← len, wordBytes_wordValue]
      contradiction
    · rintro rfl
      rw [dite_eq_left (length_wordBytes _ _)]
      exact congrArg some (Fin.ext ((wordValue_wordBytes _ _).trans (Nat.mod_eq_of_lt x.isLt)))

def u32 := fixed (little 4)
def u64 := fixed (little 8)

def sized {α : U32 → Type} (payload : (n : U32) → Codec (α n)) : Codec ((n : U32) × α n) where
  encode x := u32.encode x.1 ++ (payload x.1).encode x.2
  read bs := do
    let (n, rest) ← u32.read bs
    let (a, tail) ← (payload n).read rest
    return (⟨n,a⟩,tail)
  canonical bs x tail := by
    rcases x with ⟨n,a⟩
    constructor
    · intro h
      obtain ⟨⟨m,rest⟩,hm,h⟩ := Option.bind_eq_some_iff.mp h
      obtain ⟨⟨b,t⟩,hb,h⟩ := Option.bind_eq_some_iff.mp h
      cases Option.some.inj h
      rw [(u32.canonical ..).mp hm, ((payload _).canonical ..).mp hb, List.append_assoc]
    · rintro rfl
      rw [List.append_assoc]
      simp only [(u32.canonical ..).mpr rfl, Option.bind_eq_bind, Option.bind_some,
        ((payload _).canonical ..).mpr rfl]
      rfl

def readVector {α : Type} (c : Codec α) : (n : ℕ) → Bytes → Option ((Fin n → α) × Bytes)
  | 0, bs => some (Fin.elim0,bs)
  | n+1, bs => do
    let (x,rest) ← c.read bs
    let (xs,tail) ← readVector c n rest
    return (Fin.cons x xs,tail)

def vector {α : Type} (c : Codec α) (n : ℕ) : Codec (Fin n → α) where
  encode := encodeFn c.encode n
  read := readVector c n
  canonical bs xs tail := by
    induction n generalizing bs with
    | zero =>
      have eq : Fin.elim0 = xs := funext fun i => i.elim0
      simp [readVector, encodeFn, eq]
    | succ n ih =>
      constructor
      · intro h
        obtain ⟨⟨a,rest⟩,ha,h⟩ := Option.bind_eq_some_iff.mp h
        obtain ⟨⟨v,t⟩,hv,h⟩ := Option.bind_eq_some_iff.mp h
        cases Option.some.inj h
        rw [(c.canonical ..).mp ha, (ih _ _).mp hv]
        simp only [encodeFn,List.ofFn_succ,Fin.cons_zero,Fin.cons_succ,List.flatten_cons,List.append_assoc]
      · rintro rfl
        simp only [readVector,encodeFn,List.ofFn_succ,List.flatten_cons,List.append_assoc,
          (c.canonical ..).mpr rfl,Option.bind_eq_bind,Option.bind_some]
        erw [(ih _ (Fin.tail xs)).mpr rfl]
        simp only [Option.bind_some,Fin.cons_self_tail,Option.pure_def]

abbrev Array32 (α : Type) := (n : U32) × (Fin n.val → α)
def array32 {α : Type} (c : Codec α) : Codec (Array32 α) := sized fun n => vector c n.val

abbrev Term := Field × Array32 U32
abbrev Cell := U32 × U32 × Field
abbrev Summary := (s : U32) × Array32 Term × U32 × (Fin s.val → Array32 Cell)

def summaryCodec : Codec Summary :=
  let term := (fixed word).pair (array32 u32)
  let cell := u32.pair (u32.pair (fixed word))
  sized fun s => (array32 term).pair (u32.pair (vector (array32 cell) s.val))

inductive Protocol where
  | full
  | compact
  deriving DecidableEq

def version : Protocol → Bool → UInt8
  | .full, false => 1
  | .compact, false => 2
  | .full, true => 3
  | .compact, true => 4

structure Key where
  kappa : U32
  ncB : U32
  maxFolds : U32
  opBound : U64
  ell1 : U32
  ellz : U32
  summary : Summary
  pp : Fin 4 → Field

def Key.Valid (key : Key) : Prop :=
  let s := key.summary.1.val
  let terms := key.summary.2.1
  let w := key.summary.2.2.1.val
  let cells := key.summary.2.2.2
  1 ≤ key.kappa.val ∧ key.kappa.val ≤ 17 ∧ key.ncB.val ∈ [1,2,4] ∧
  1 ≤ key.maxFolds.val ∧ key.maxFolds.val ≤ 2^16 ∧ key.opBound.val ∈ [21,27,128] ∧
  1 ≤ key.ell1.val ∧ key.ell1.val + 6 ≤ 30 ∧ 1 ≤ key.ellz.val ∧ key.ellz.val ≤ 30 ∧
  2*w < 2^key.ellz.val ∧ 0 < s ∧ 0 < terms.1.val ∧
  (∀ i, 0 < (terms.2 i).2.1.val ∧ ∀ j, ((terms.2 i).2.2 j).val < s) ∧
  ∀ i j, let cell := (cells i).2 j
         cell.1.val < 2^(6 + key.ell1.val) ∧ 1 ≤ cell.2.1.val ∧ cell.2.1.val ≤ 2*w

instance (key : Key) : Decidable key.Valid := by
  unfold Key.Valid
  infer_instance

def profile := u32.pair (u32.pair u32)
def payload := u32.pair (u32.pair (summaryCodec.pair (fixed (word.vector 4))))

def header (protocol : Protocol) (bounded : Bool) : Bytes := [80,71,76,11,version protocol bounded]

def encode (protocol : Protocol) (key : Key) : Bytes :=
  let bounded := decide (key.opBound ≠ 128)
  header protocol bounded ++ (profile.encode (key.kappa,key.ncB,key.maxFolds) ++
    ((if bounded then u64.encode key.opBound else []) ++
      payload.encode (key.ell1,key.ellz,key.summary,key.pp)))

def readBound (bounded : Bool) (rest : Bytes) : Option (U64 × Bytes) :=
  if bounded then u64.read rest else some (128,rest)

def body (bounded : Bool) (bs : Bytes) : Option Key := do
  let ((k,b,l),rest) ← profile.read bs
  let (op,tail) ← readBound bounded rest
  guard (decide (op ≠ 128) = bounded)
  let (m,z,s,pp) ← payload.exact tail
  let key : Key := ⟨k,b,l,op,m,z,s,pp⟩
  guard key.Valid
  return key

def decode (protocol : Protocol) : Bytes → Option Key
  | 80 :: 71 :: 76 :: 11 :: v :: rest =>
    if v = version protocol false then body false rest
    else if v = version protocol true then body true rest
    else none
  | _ => none

end ProtogaLattice.Exec.LaneKey
