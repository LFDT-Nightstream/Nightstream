import tests.Research.CycloRefresh.Fork

/-! # Accounting for a changed hard witness and light updates -/

open scoped Matrix
namespace ProtogaLattice.Research.CycloRefresh
open ProtogaLattice.Research.CycloRefresh.Interval
set_option maxRecDepth 8000
noncomputable section
variable {m κ : ℕ} (A : Matrix (Fin κ) (Fin m) R)

structure Suffix (m κ : ℕ) where
  hard : Vec κ
  coin : R
  increments : List (Vec m)
  commitments : List (Vec κ)

namespace Suffix

variable (s : Suffix m κ)

def contribution (w : Vec m) : Vec m :=
  (third + s.coin) • readHard ((3 : R) • w) + advance 0 s.increments

def committed : Vec κ :=
  (third + s.coin) • s.hard + advance 0 s.commitments

def Checks : Prop :=
  s.coin ∈ C ∧ s.increments.length < 64 ∧
  (∀ v ∈ s.increments, N.vecNorm v ≤ 128) ∧
  s.increments.map (fun v => A *ᵥ v) = s.commitments

theorem commit_advance (xs : List (Vec m)) (u : Vec m) :
    A *ᵥ advance u xs = advance (A *ᵥ u) (xs.map fun v => A *ᵥ v) := by
  induction xs generalizing u with
  | nil => rfl
  | cons v rest ih => rw [advance, ih, List.map_cons, advance, Matrix.mulVec_add]

theorem opens_contribution {w : Vec m} (hs : s.Checks A)
    (hard : A *ᵥ readHard ((3 : R) • w) = s.hard) :
    A *ᵥ s.contribution w = s.committed := by
  rw [contribution, Matrix.mulVec_add, Matrix.mulVec_smul, hard, commit_advance,
    Matrix.mulVec_zero, hs.2.2.2, committed]

theorem remove {b h : Vec m} (hs : s.Checks A) (hb : N.vecNorm b ≤ 1408)
    (hh : N.vecNorm h ≤ 1) :
    let w := advance (third • seed b h s.coin) s.increments
    w - s.contribution w = b := by
  intro w
  obtain ⟨low, _, rem⟩ := recover b h s.coin hs.1 hb hh s.increments
    (Nat.le_of_lt hs.2.1) hs.2.2.1
  have eq : w - (third + s.coin) • h = b + advance 0 s.increments := by
    have back := congrArg (fun v : Vec m => third • v) rem
    have factor : third * shift s.coin = third + s.coin := by
      rw [shift, mul_add, mul_one, ← mul_assoc, undo, one_mul]
    simpa only [w, smul_sub, smul_smul, undo, factor, one_smul] using back
  rw [contribution, show readHard ((3 : R) • w) = h from low, ← sub_sub, eq,
    add_sub_cancel_right]

end Suffix

structure Batch (m κ : ℕ) where
  cm : Fin 11 → Vec κ
  base : Suffix m κ
  sibling : Fin 11 → Suffix m κ
  other : Fin 11 → Vec m

namespace Batch
variable (b : Batch m κ) (x y : Coins) (w : Vec m)

def fork : Fork m κ where
  cm := b.cm
  rest := b.base.committed
  changedRest i := (b.sibling i).committed
  alternate := b.other
  correction i := (b.sibling i).contribution (b.other i) - b.base.contribution w

def Checks (acc hard : Vec κ) : Prop :=
  b.base.hard = hard ∧ b.base.Checks A ∧ acc = (b.fork w).mix x + b.base.committed ∧
  ∀ i, (b.sibling i).Checks A ∧
    Opens A ((b.fork w).mix (Function.update x i (y i)) + (b.sibling i).committed)
      (b.sibling i).hard (b.other i)

theorem align {acc hard : Vec κ} (op : Opens A acc hard w)
    (ok : b.Checks A x y w acc hard) : (b.fork w).Aligned A x y acc := by
  obtain ⟨cm, checked, anchor, others⟩ := ok
  refine ⟨anchor, fun i => ⟨(others i).2.1, ?_⟩⟩
  change A *ᵥ ((b.sibling i).contribution (b.other i) - b.base.contribution w) = _
  rw [Matrix.mulVec_sub, (b.sibling i).opens_contribution A (others i).1 (others i).2.2.2.2,
    b.base.opens_contribution A checked (op.2.2.2.trans cm.symm)]
  rfl

end Batch
end
end ProtogaLattice.Research.CycloRefresh
