import ProtogaLattice.Implementation.Folding.Lane.Computation.Step

/-!
# Canonical decoder for the running accumulator in v1 fold and update requests
-/

namespace ProtogaLattice.Exec.LaneAccCodec

open Math

structure Fixed (α : Type) where
  width : ℕ
  encode : α → List UInt8
  decode : List UInt8 → Option α
  size : ∀ a, (encode a).length = width
  canonical : ∀ bs a, decode bs = some a ↔ encode a = bs

def Fixed.vector {α : Type} (a : Fixed α) (n : ℕ) : Fixed (Fin n → α) where
  width := n*a.width
  encode := encodeFn a.encode n
  decode := decodeFn a.width a.decode n
  size := length_encodeFn _ _ a.size n
  canonical := decodeFn_eq_some _ _ _ a.size a.canonical n

def Fixed.pair {α β : Type} (a : Fixed α) (b : Fixed β) : Fixed (α × β) where
  width := a.width + b.width
  encode p := a.encode p.1 ++ b.encode p.2
  decode := decodePair a.width a.decode b.decode
  size p := by simp only [List.length_append,a.size,b.size]
  canonical := decodePair_eq_some_iff a.canonical a.size b.canonical

variable {q r N κ ℓ₀ ℓ₁ s ℓ₂ t : ℕ}

def ringWord (hq : q ≤ 2^64) : Fixed (RqC q N) :=
  ⟨8*N,RqC.encode,RqC.decode,RqC.length_encode,RqC.decode_eq_some_iff hq⟩

def extWord (hq : q ≤ 2^64) : Fixed (Fq2 q r) :=
  ⟨16,encodeFq2,decodeFq2,length_encodeFq2,decodeFq2_eq_some_iff hq⟩

abbrev Acc := LaneAccC (RqC q N) (Fq2 q r) κ ℓ₀ ℓ₁ s ℓ₂ t N

def fields (hq : q ≤ 2^64) (r N κ ℓ₀ ℓ₁ s ℓ₂ t : ℕ) :=
  let R := ringWord (N := N) hq
  let E := extWord (r := r) hq
  (R.vector κ).pair <| (E.vector (ℓ₀+ℓ₁)).pair <| (E.vector ℓ₂).pair <|
    E.pair <| ((E.vector N).vector s).pair <| (R.vector 2).pair <| (R.vector t).pair <| R.pair R

def parse (hq : q ≤ 2^64) (bs : List UInt8) : Option (Acc (q:=q) (r:=r) (N:=N) (κ:=κ)
    (ℓ₀:=ℓ₀) (ℓ₁:=ℓ₁) (s:=s) (ℓ₂:=ℓ₂) (t:=t)) :=
  ((fields hq r N κ ℓ₀ ℓ₁ s ℓ₂ t).decode bs).map fun (cm,pt,lam,mu,k,y,b,e,u) =>
    ⟨cm,pt,lam,mu,k,y,b,e,u⟩

theorem canonical [NeZero q] (hq : q ≤ 2^64) (bs : List UInt8)
    (a : Acc (q:=q) (r:=r) (N:=N) (κ:=κ) (ℓ₀:=ℓ₀) (ℓ₁:=ℓ₁) (s:=s) (ℓ₂:=ℓ₂) (t:=t)) :
    parse hq bs = some a ↔ laneAccBytes a = bs := by
  let f := fields hq r N κ ℓ₀ ℓ₁ s ℓ₂ t
  let x := (a.cm,a.r,a.lam,a.μ0,a.K,a.Y,a.β,a.e,a.u)
  have enc : f.encode x = laneAccBytes a := by
    simp only [f,x,fields,Fixed.vector,Fixed.pair,ringWord,extWord,laneAccBytes,RqC.encodeVec,List.append_assoc]
  rw [← enc,← f.canonical bs x]
  unfold parse
  change Option.map _ (f.decode bs) = _ ↔ _
  cases h : f.decode bs with
  | none => simp
  | some p =>
    rcases p with ⟨cm,pt,lam,mu,k,y,b,e,u⟩
    cases a
    simp [x]

end ProtogaLattice.Exec.LaneAccCodec
