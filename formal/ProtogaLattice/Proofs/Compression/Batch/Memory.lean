import ProtogaLattice.Proofs.Compression.Batch.Circuit

/-! # Deterministic matrix circuits with an initially empty write-once memory -/

namespace ProtogaLattice.RoK.Batch.Gates

open scoped Classical

abbrev Bank (K : Type) := K → Option Coins

namespace Bank

variable {K : Type}

def empty : Bank K := fun _ => none

def load (s : Bank K) (i : K) (word : Coins) := (s i).getD word

noncomputable def store (s : Bank K) (i : K) (word : Coins) : Bank K :=
  Function.update s i (some (load s i word))

end Bank

inductive Wire : {ρ α : Type} → (ρ → α) → Prop
  | input {ρ : Type} : Wire (@id ρ)
  | recent {ρ α : Type} : Wire (@Prod.snd ρ α)
  | prior {ρ α β : Type} {f : ρ → α} : Wire f → Wire (fun x : ρ × β => f x.1)

inductive Local (K : Type) : Type → Type → ℕ → Type 1
  | wire {ρ α : Type} {f : ρ → α} : Wire f → Local K ρ α 0
  | fixed {ρ α : Type} : α → Local K ρ α 0
  | apply {ρ α β : Type} {a b : ℕ} {u : α → β} :
      Op u b → Local K ρ α a → Local K ρ β (a+b)
  | pair {ρ α β : Type} {a b : ℕ} :
      Local K ρ α a → Local K ρ β b → Local K ρ (α × β) (a+b)
  | set {ρ ι α : Type} {a : ℕ} :
      ι → Local K ρ (α × (ι → α)) a → Local K ρ (ι → α) a
  | cell {ρ : Type} {a : ℕ} : Coins → Local K ρ K a → Local K ρ Coins (a+fee)
  | share {ρ α β : Type} {a b : ℕ} :
      Local K ρ α a → Local K (ρ × α) β b → Local K ρ β (a+b)
  | pad {ρ α : Type} {a b : ℕ} : Local K ρ α a → a ≤ b → Local K ρ α b

namespace Local

variable {K : Type} {n : ℕ}

noncomputable def run {ρ α : Type} {n : ℕ} : Local K ρ α n → ρ → Bank K → α × Bank K
  | .wire (f := f) _, r, s => (f r,s)
  | .fixed v, _, s => (v,s)
  | .apply (u := u) _ c, r, s =>
      let x := c.run r s
      (u x.1,x.2)
  | .pair c d, r, s =>
      let x := c.run r s
      let y := d.run r x.2
      ((x.1,y.1),y.2)
  | .set i c, r, s =>
      let x := c.run r s
      (Function.update x.1.2 i x.1.1,x.2)
  | .cell w c, r, s =>
      let x := c.run r s
      (Bank.load x.2 x.1 w,Bank.store x.2 x.1 w)
  | .share c d, r, s =>
      let x := c.run r s
      d.run (r,x.1) x.2
  | .pad c _, r, s => c.run r s

noncomputable def output (c : Local K Key Column n) (M : Key) : Column :=
  (c.run M Bank.empty).1

end Local
end ProtogaLattice.RoK.Batch.Gates
