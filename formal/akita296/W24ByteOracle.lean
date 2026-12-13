import W24QueryLedger

set_option autoImplicit false

namespace NightstreamFPrime.Spec.Compression.Akita.Digest.ByteOracle

open scoped BigOperators
attribute [local instance low] Classical.propDecidable

noncomputable section

structure Encoding (M : Type) where
  pack : M → ByteArray
  read : ByteArray → Option M
  left : ∀ m, read (pack m) = some m
  sound : ∀ x m, read x = some m → pack m = x

variable {M K R D A : Type} (e : Encoding M)

abbrev Cache (D : Type) := ByteArray → Option D

def empty : Cache D := fun _ => none

def store (c : Cache D) (x : ByteArray) (d : D) : Cache D :=
  fun y => if y = x then some d else c y

def encode : Run K R M D A → Run K R ByteArray D A
  | .done a => .done a
  | .challenge k next => .challenge k fun r => encode (next r)
  | .digest m next => .digest (e.pack m) fun d => encode (next d)

def combined (outside : ByteArray → D) (hash : M → D) (x : ByteArray) : D :=
  match e.read x with
  | some m => hash m
  | none => outside x

def supply (outside : ByteArray → D) : Run K R ByteArray D A → Run K R M D A
  | .done a => .done a
  | .challenge k next => .challenge k fun r => supply outside (next r)
  | .digest x next =>
    match e.read x with
    | some m => .digest m fun d => supply outside (next d)
    | none => supply outside (next (outside x))

def reachable [Fintype R] [Fintype D] : Run K R ByteArray D A → Finset ByteArray
  | .done _ => ∅
  | .challenge _ next => Finset.univ.biUnion fun r => reachable (next r)
  | .digest x next =>
    let rest := Finset.univ.biUnion fun d => reachable (next d)
    if e.read x = none then insert x rest else rest

def frozen [Nonempty D] {xs : Finset ByteArray} (t : ↥xs → D) (x : ByteArray) : D :=
  if h : x ∈ xs then t ⟨x, h⟩ else Classical.arbitrary D

variable [Fintype D] (fs : K → R) (score : A → ℝ)

/-- One random oracle on byte strings. Only the first request for a given string samples a reply. -/
def mean : Run K R ByteArray D A → Cache D → ℝ
  | .done a, _ => score a
  | .challenge k next, c => mean (next (fs k)) c
  | .digest x next, c =>
    let branch := fun d => mean (next d) (store c x d)
    match c x with
    | some d => branch d
    | none => 𝔼 d, branch d

end
end NightstreamFPrime.Spec.Compression.Akita.Digest.ByteOracle
