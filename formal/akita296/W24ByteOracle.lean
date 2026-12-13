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

def overlay (c : Cache D) (h : M → D) (m : M) : D :=
  (c (e.pack m)).getD (h m)

def encode : Run K R M D A → Run K R ByteArray D A
  | .done a => .done a
  | .challenge k next => .challenge k fun r => encode (next r)
  | .digest m next => .digest (e.pack m) fun d => encode (next d)

def supply : Run K R ByteArray D A → Cache D → (ℕ → D) → Run K R M D A
  | .done a, _, _ => .done a
  | .challenge k next, c, t => .challenge k fun r => supply (next r) c t
  | .digest x next, c, t =>
    match e.read x with
    | some m => .digest m fun d => supply (next d) (store c x d) t
    | none =>
      let d := (c x).getD (t 0)
      supply (next d) (store c x d) (fun i => t (i + 1))

def covered : Run K R ByteArray D A → ℕ → Prop
  | .done _, _ => True
  | .challenge _ next, n => ∀ r, covered (next r) n
  | .digest x next, n =>
    match e.read x with
    | some _ => ∀ d, covered (next d) n
    | none => 0 < n ∧ ∀ d, covered (next d) (n - 1)

def tape [Nonempty D] {n : ℕ} (t : Fin n → D) (i : ℕ) : D :=
  if h : i < n then t ⟨i, h⟩ else Classical.arbitrary D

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
