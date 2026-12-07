import ProtogaLattice.Implementation.Compression.Akita.Recursive.Norm

/-!
# Sparse group messages at the recursive Akita folds

Akita d50f700 `sampler/stream.rs::{pool_len,CandidateDecoder::candidate,first_accepted}`
and `akita-types/src/proof/fold_challenges.rs::draw_group_fold_challenges`.
The sign bits follow the increasing unit-magnitude positions and then the increasing
double-magnitude positions. The latter are unranked in the complement of the former.
-/

namespace ProtogaLattice.Exec.IVC.Lane.AkitaRecursiveGroups

open CompressedArgument

inductive Shell where
  | packing64 | plain128 | plain256 | selective64 | selective128
  deriving DecidableEq, Repr

def Shell.dimension : Shell → Nat
  | .packing64 | .selective64 => 64
  | .plain128 | .selective128 => 128
  | .plain256 => 256

def Shell.countOne : Shell → Nat
  | .plain256 => 23
  | _ => 31

def Shell.countTwo : Shell → Nat
  | .packing64 => 10
  | .selective64 => 11
  | _ => 0

def Shell.width : Shell → Nat
  | .packing64 => 128
  | .plain128 => 129
  | .selective128 => 130
  | .selective64 | .plain256 => 131

def Shell.policy : Shell → Option (AkitaRecursiveNorm.Table × Nat)
  | .selective64 => some (AkitaRecursiveNorm.table 64,18)
  | .selective128 => some (AkitaRecursiveNorm.table 128,13)
  | _ => none

def enough (count u v rNum rDen b : Nat) : Bool :=
  (b+1-count)*rNum ≥ (161+(count-1)*(b.log2+1))*rDen ||
    (b*u > count*v && (b*u-count*v)^2 ≥ 224*b*u*v)

/-- The least pool width satisfying either bound in d50f700 `sampler/stream.rs::pool_len`. -/
def Shell.pool (shell : Shell) (count : Nat) : Option Nat :=
  let search (u v rNum rDen : Nat) :=
    let upper := 4 * (count+224) * v / u + 1
    ((List.range (upper+1-count)).map (count+·)).find? (enough count u v rNum rDen)
  match shell with
  | .selective64 => search 3611 10000 64 100
  | .selective128 => search 5999 10000 132 100
  | _ => some count

abbrev Support := List (Nat × Int)

def candidate (shell : Shell) (code : Nat) : Option Support := do
  let d := shell.dimension
  let a := shell.countOne
  let b := shell.countTwo
  let rank := code >>> (a+b)
  let unitRanks := d.choose a
  guard (rank < unitRanks * (d-a).choose b)
  let ones := (AkitaSparseGroup.unrank d a (rank % unitRanks)).reverse
  let slots := (AkitaSparseGroup.unrank (d-a) b (rank / unitRanks)).reverse
  let unused := (List.range d).filter fun j => j ∉ ones
  let twos := slots.map fun j => unused[j]!
  return (ones ++ twos).zipIdx.map fun (p,i) =>
    let mag : Int := if i < a then 1 else 2
    (p,if code.testBit i then -mag else mag)

def codeAt (width : Nat) (raw : Array UInt8) (i : Nat) : Nat :=
  let start := width*i
  let bs := raw.extract (start/8) ((start+width+7)/8)
  (bs.foldr (fun b acc => b.toNat+256*acc) 0 >>> (start%8)) % 2^width

structure Group where
  shell : Shell
  count : Nat
  ambientDimension : Nat
  deriving DecidableEq, Repr

def Group.messageBytes (g : Group) (pool : Nat) := 8*((g.shell.width*pool+63)/64)

def Group.ambient (g : Group) (s : Support) : Support :=
  s.map fun (p,c) => (p*(g.ambientDimension/g.shell.dimension),c)

def Shell.keeps (s : Shell) (xs : Support) :=
  s.policy.all fun (t,bound) => AkitaRecursiveNorm.accepts t bound xs

def Group.samplePool (g : Group) (n : Nat) (message : Bytes) :
    Option (Vector { xs : Support // ∃ code, candidate g.shell code = some xs ∧ g.shell.keeps xs = true } g.count) := do
  guard (message.length = g.messageBytes n)
  let raw := message.toArray
  let mut out := #[]
  for i in [:n] do
    if out.size = g.count then break
    let code := codeAt g.shell.width raw i
    if let some c := (candidate g.shell code).attach then
      if kept : g.shell.keeps c.val then
        out := out.push ⟨c.val,code,c.property,kept⟩
  if h : out.size = g.count then return ⟨out,h⟩ else none

def Group.decodePool (g : Group) (n : Nat) (message : Bytes) : Option (Vector Support g.count) :=
  (g.samplePool n message).map (Vector.map Subtype.val)

def Group.draw (g : Group) (start : AkitaFoldResponse.Stream) :
    Option (Vector Support g.count × AkitaFoldResponse.Stream) := do
  let n ← g.shell.pool g.count
  let (msg,next) := start.take (g.messageBytes n)
  return (← g.decodePool n msg,next)

theorem Group.draw_iff (g : Group) (start last : AkitaFoldResponse.Stream) (out : Vector Support g.count) :
    g.draw start = some (out,last) ↔ ∃ n, g.shell.pool g.count = some n ∧
      g.decodePool n (start.take (g.messageBytes n)).1 = some out ∧
      (start.take (g.messageBytes n)).2 = last := by
  constructor
  · intro h
    obtain ⟨n,hn,h⟩ := Option.bind_eq_some_iff.mp h
    obtain ⟨_,ok,h⟩ := Option.bind_eq_some_iff.mp h
    cases h
    exact ⟨n,hn,ok,rfl⟩
  · rintro ⟨n,hn,decoded,rfl⟩
    simp [draw,hn,decoded]

end ProtogaLattice.Exec.IVC.Lane.AkitaRecursiveGroups
