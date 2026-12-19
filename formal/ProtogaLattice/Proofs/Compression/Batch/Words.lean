import ProtogaLattice.Spec.Parameters.Modulus
import ProtogaLattice.Foundations.Ring.Nega.Norm
import ProtogaLattice.Foundations.Commitments.Ajtai

/-! # Word and array operations in the independent Module-SIS experiment -/

namespace ProtogaLattice.RoK.Batch

open Math Relations Matrix
open scoped Classical

abbrev Base := ZMod Params.v1Modulus
abbrev Ring64 := NegaQ Params.v1Modulus 64
abbrev Column := Fin (2^19) → Ring64
abbrev Image17 := Fin 17 → Ring64
abbrev Key := Matrix (Fin 17) (Fin (2^19)) Ring64
abbrev Coins := Fin 9 → Fin 128

noncomputable abbrev norm64 := negaNorm Params.v1Modulus 64

def Wins (A : Key) (v : Column) : Prop := IsMSISSolution norm64 A (2^24) v

namespace Gates

inductive Width : Type → ℕ → Prop
  | bit : Width Bool 1
  | flag : Width Prop 1
  | scalar : Width Base 64
  | ring : Width Ring64 4096
  | index {n : ℕ} : Width (Fin n) n
  | pair {α β : Type} {a b : ℕ} : Width α a → Width β b → Width (α × β) (a+b)
  | array {ι α : Type} [Fintype ι] {a : ℕ} : Width α a → Width (ι → α) (Fintype.card ι * a)
  | pad {α : Type} {a b : ℕ} : Width α a → a ≤ b → Width α b

theorem vector_width (n : ℕ) : Width (Fin n → Ring64) (n * 4096) := by
  simpa using (Width.array (ι := Fin n) Width.ring)

inductive Op : {α β : Type} → (α → β) → ℕ → Prop
  | fst {α β : Type} : Op (@Prod.fst α β) 0
  | snd {α β : Type} : Op (@Prod.snd α β) 0
  | get {ι α : Type} (i : ι) : Op (fun f : ι → α => f i) 0
  | equal {α : Type} {a : ℕ} : Width α a → Op (fun p : α × α => p.1 = p.2) a
  | select {α : Type} {a : ℕ} : Width α a →
      Op (fun p : Prop × α × α => if p.1 then p.2.1 else p.2.2) a
  | nand : Op (fun p : Bool × Bool => !(p.1 && p.2)) 1
  | flag : Op (fun p : Bool => p = true) 1
  | test : Op (fun p : Prop => decide p) 1
  | conj : Op (fun p : Prop × Prop => p.1 ∧ p.2) 1
  | neg : Op (fun p : Prop => ¬p) 1
  | fieldAdd : Op (fun p : Base × Base => p.1 + p.2) 1
  | fieldSub : Op (fun p : Base × Base => p.1 - p.2) 1
  | fieldMul : Op (fun p : Base × Base => p.1 * p.2) 1
  | fieldInv : Op (fun x : Base => x⁻¹) 128
  | bitAt (j : Fin 64) : Op (fun x : Base => x.val.testBit j.val) 1
  | indexBit {n : ℕ} (j : ℕ) : Op (fun x : Fin n => x.val.testBit j) 1
  | scalarOfIndex {n : ℕ} (h : n ≤ 2^64) : Op (fun x : Fin n => (↑(x.val+1) : Base)) 2
  | unpack : Op (fun x : Ring64 => Nega.cf Base 64 x) 0
  | pack : Op (fun x : Fin 64 → Base => (Nega.cf Base 64).symm x) 0
  | matrixEntry (i : Fin 17) (j : Fin (2^19)) : Op (fun A : Key => A i j) 0
  | product : Op (fun p : Key × Column => p.1 *ᵥ p.2) (2^39)
  | norm (b : ℕ) : Op (fun w : Column => norm64.vecNorm w ≤ b) (2^30)
  | add {n : ℕ} : Op (fun p : (Fin n → Ring64) × (Fin n → Ring64) => p.1+p.2) (128*n)
  | sub {n : ℕ} : Op (fun p : (Fin n → Ring64) × (Fin n → Ring64) => p.1-p.2) (128*n)
  | scale {n : ℕ} : Op (fun p : Base × (Fin n → Ring64) => p.1 • p.2) (128*n)

end Gates

end ProtogaLattice.RoK.Batch
