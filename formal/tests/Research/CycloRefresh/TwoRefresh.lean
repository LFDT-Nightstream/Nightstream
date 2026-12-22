import tests.Research.CycloRefresh.Tail
import tests.Research.CycloRefresh.Chain

/-! # Reconstructing the parent of the second refresh without a light witness log -/

namespace ProtogaLattice.Research.CycloRefresh
open ProtogaLattice.Params ProtogaLattice.Research.CycloRefresh.Interval Function
open scoped Matrix
set_option maxRecDepth 8000
noncomputable section

structure TwoRefresh (m κ t : ℕ) where
  cm : Fin 11 → Vec κ
  x : Coins
  y : Coins
  base : Handoff m κ t
  alt : Fin 11 → Handoff m κ t

namespace TwoRefresh
variable {m κ t : ℕ} (A : Matrix (Fin κ) (Fin m) R) (p : TwoRefresh m κ t)

def batch : Batch m κ where
  cm := p.cm
  base := p.base.suffix
  sibling i := (p.alt i).suffix
  other i := (p.alt i).base.leaf

def column (i : Fin 11) :=
  Ring.inverse (p.y i - p.x i) • ((p.alt i).mixed - p.base.mixed)

def digits : Digits m κ where
  low := p.column 1
  high := List.ofFn fun i : Fin 9 => p.column i.succ.succ
  commitments := List.ofFn fun i : Fin 9 => p.cm i.succ.succ

def fork := p.batch.fork p.base.base.leaf

def Observed : Prop :=
  p.base.Observed A (mixInputs p.cm p.x) ∧
  ∀ i, p.x i ∈ C ∧ p.y i ∈ C ∧ p.y i ≠ p.x i ∧
    (p.alt i).Observed A (mixInputs p.cm (update p.x i (p.y i)))

def InRange :=
  p.base.InRange ∧ (∀ i, (p.alt i).InRange) ∧ ∀ i, N.vecNorm (p.column i) ≤ 1

theorem opens_column (obs : p.Observed A) (i : Fin 11) :
    A *ᵥ p.column i = p.cm i := by
  obtain ⟨hx, hy, ne, alt⟩ := obs.2 i
  have unit := nega64ChallengeSet.isUnit_sub _ hy _ hx ne
  rw [column, Matrix.mulVec_smul, Matrix.mulVec_sub, ((p.alt i).extract A alt).1,
    (p.base.extract A obs.1).1, mix_difference, smul_smul, Ring.inverse_mul_cancel _ unit, one_smul]

theorem opens_parent {parent hard : Vec κ} (obs : p.Observed A)
    (link : p.fork.ResidualLink parent hard) :
    A *ᵥ p.digits.opening = parent ∧ A *ᵥ p.digits.low = hard := by
  have low : A *ᵥ p.digits.low = (3 : R) • parent - (3 : R) • trits p.digits.commitments :=
    (p.opens_column A obs 1).trans link.1
  have high : p.digits.high.map (fun v => A *ᵥ v) = p.digits.commitments := by
    simp [digits, p.opens_column A obs]
  refine ⟨?_, (p.opens_column A obs 1).trans link.2⟩
  rw [Digits.opening, Matrix.mulVec_smul, trits, Matrix.mulVec_add, Matrix.mulVec_smul,
    commit_trits, high, low, sub_add_cancel, smul_smul, undo, one_smul]

theorem bounded_parent {parent hard : Vec κ} (obs : p.Observed A)
    (link : p.fork.ResidualLink parent hard)
    (short : ∀ i : Fin 11, i ≠ 0 → N.vecNorm (p.column i) ≤ 1) :
    Opens A parent hard p.digits.opening ∧
      readHard ((3 : R) • p.digits.opening) = p.column 1 := by
  apply p.digits.recompose A
  refine ⟨by simp [digits], short 1 (by decide), ?_, ?_,
    (p.opens_column A obs 1).trans link.1, link.1.symm.trans link.2⟩
  · intro v mem
    obtain ⟨i, rfl⟩ := List.mem_ofFn.mp mem
    exact short _ (Fin.succ_ne_zero _)
  · simp [digits, p.opens_column A obs]

def after := mixInputs p.cm p.x + p.base.suffix.committed

theorem supply (obs : p.Observed A) (len : t < 64) (bounds : p.InRange) :
    Opens A p.after p.base.hardCm p.base.base.leaf ∧
    p.batch.Checks A p.x p.y p.base.base.leaf p.after p.base.hardCm ∧
    (∀ i, p.fork.column p.x p.y p.base.base.leaf i = p.column i) := by
  have left := p.base.checked A obs.1 len bounds.1
  have right (i) := (p.alt i).checked A (obs.2 i).2.2.2 len (bounds.2.1 i)
  refine ⟨left.2.1, ⟨rfl, left.1, rfl, fun i => ⟨(right i).1, (right i).2.1⟩⟩, ?_⟩
  intro i
  rw [Fork.column, column, ← (right i).2.2, ← left.2.2]
  congr 1
  simp only [fork, batch, Batch.fork]
  abel

theorem recover_parent {parent hard : Vec κ} (obs : p.Observed A) (len : t < 64)
    (bounds : p.InRange) (link : p.fork.ResidualLink parent hard) :
    Opens A p.after p.base.hardCm p.base.base.leaf ∧
    Opens A parent hard p.digits.opening ∧
    readHard ((3 : R) • p.digits.opening) = p.column 1 ∧
    A *ᵥ p.column 0 = p.cm 0 := by
  obtain ⟨op, checked, same⟩ := p.supply A obs len bounds
  have al := p.batch.align A p.x p.y _ op checked
  have pairs := fun i => And.intro (obs.2 i).1 (And.intro (obs.2 i).2.1 (obs.2 i).2.2.1)
  have decoded := p.fork.decode A _ _ _ op.1 al pairs
    (fun i => by rw [same]; exact bounds.2.2 i) link
  have equal : p.fork.digits p.x p.y p.base.base.leaf = p.digits := by
    simp only [Fork.digits, digits, same]
    rfl
  rw [equal, same] at decoded
  obtain ⟨previous, low⟩ := p.digits.recompose A parent hard decoded.2
  exact ⟨op, previous, low, decoded.1⟩

end TwoRefresh
end
end ProtogaLattice.Research.CycloRefresh
