import tests.Research.CycloRefresh.RoundTrip
import ProtogaLattice.Proofs.History.Extraction.Fold.Collision

/-! # Extracting light inputs and the hard witness from terminal challenge pairs -/

namespace ProtogaLattice.Research.CycloRefresh
open ProtogaLattice.Params ProtogaLattice.Exec.IVC.AdaptiveFoldGame.HistoryFoldCollision
open ProtogaLattice.Research.CycloRefresh.Interval Finset Function
open scoped Matrix
set_option maxRecDepth 8000
noncomputable section

variable {m κ t : ℕ} (A : Matrix (Fin κ) (Fin m) R)

def mixTail (v : Fin t → Vec m) (x : Fin t → R) := ∑ i, x i • v i

theorem tail_difference (v : Fin t → Vec m) (x : Fin t → R) (i : Fin t) (y : R) :
    mixTail v (update x i y) - mixTail v x = (y - x i) • v i := by
  rw [mixTail, mixTail, ← sum_sub_distrib, sum_eq_single i]
  · rw [update_self, sub_smul]
  · intro j _ diff
    rw [update_of_ne diff, sub_self]
  · simp

theorem advance_ofFn (xs : Fin t → Vec m) (z : Vec m) :
    advance z (List.ofFn xs) = z + ∑ i, xs i := by
  induction t generalizing z with
  | zero => simp [advance]
  | succ t ih =>
    rw [List.ofFn_succ, advance, ih, Fin.sum_univ_succ, add_assoc]

structure Tail (m κ t : ℕ) where
  cm : Fin t → Vec κ
  x : Fin t → R
  y : Fin t → R
  leaf : Vec m
  other : Fin t → Vec m

namespace Tail
variable (p : Tail m κ t)

def fresh (i : Fin t) := Ring.inverse (p.y i - p.x i) • (p.other i - p.leaf)

def before := p.leaf - mixTail p.fresh p.x

def Observed (root : Vec κ) : Prop :=
  A *ᵥ p.leaf = root + mixTail p.cm p.x ∧
  ∀ i, p.x i ∈ C ∧ p.y i ∈ C ∧ p.y i ≠ p.x i ∧
    A *ᵥ p.other i = root + mixTail p.cm (update p.x i (p.y i))

theorem extract {root : Vec κ} (obs : p.Observed A root) :
    A *ᵥ p.before = root ∧ ∀ i, A *ᵥ p.fresh i = p.cm i := by
  have values (i : Fin t) : A *ᵥ p.fresh i = p.cm i := by
    obtain ⟨hx, hy, ne, op⟩ := obs.2 i
    have unit := nega64ChallengeSet.isUnit_sub _ hy _ hx ne
    rw [fresh, Matrix.mulVec_smul, Matrix.mulVec_sub, op, obs.1,
      add_sub_add_left_eq_sub, tail_difference, smul_smul, Ring.inverse_mul_cancel _ unit, one_smul]
  refine ⟨?_, values⟩
  have total : A *ᵥ mixTail p.fresh p.x = mixTail p.cm p.x := by
    unfold mixTail
    rw [Matrix.mulVec_sum]
    exact sum_congr rfl fun i _ => by rw [Matrix.mulVec_smul, values]
  rw [before, Matrix.mulVec_sub, obs.1, total, add_sub_cancel_right]

def suffix (hard : Vec κ) (coin : R) : Suffix m κ where
  hard := hard
  coin := coin
  increments := List.ofFn (fun i => p.x i • p.fresh i)
  commitments := List.ofFn (fun i => p.x i • p.cm i)

theorem checks {root : Vec κ} (obs : p.Observed A root) (len : t < 64)
    (short : ∀ i, N.vecNorm (p.fresh i) ≤ 1) (hard : Vec κ) {coin : R} (hc : coin ∈ C) :
    (p.suffix hard coin).Checks A := by
  refine ⟨hc, by simpa [suffix], ?_, ?_⟩
  · intro v mem
    obtain ⟨i, rfl⟩ := List.mem_ofFn.mp mem
    exact (N.vecNorm_smul_le ..).trans (Nat.mul_le_mul
      (nega64ChallengeSet.opNorm_le _ (obs.2 i).1) (short i))
  · simp only [suffix, List.map_ofFn, comp_def, Matrix.mulVec_smul, (p.extract A obs).2]

end Tail

structure Handoff (m κ t : ℕ) where
  hardCm : Vec κ
  x : R
  y : R
  base : Tail m κ t
  alt : Tail m κ t

namespace Handoff
variable (h : Handoff m κ t)

def split := interpolate (third + h.x) (third + h.y) h.base.before h.alt.before
def mixed := h.split.1
def hard := h.split.2
def suffix := h.base.suffix h.hardCm h.x

def Observed (root : Vec κ) : Prop :=
  h.x ∈ C ∧ h.y ∈ C ∧ h.x ≠ h.y ∧
  h.base.Observed A (root + (third + h.x) • h.hardCm) ∧
  h.alt.Observed A (root + (third + h.y) • h.hardCm)

theorem extract {root : Vec κ} (obs : h.Observed A root) :
    A *ᵥ h.mixed = root ∧ A *ᵥ h.hard = h.hardCm ∧
    ∀ i, A *ᵥ h.base.fresh i = h.base.cm i := by
  obtain ⟨hx, hy, ne, base, alt⟩ := obs
  have unit : IsUnit ((third + h.x) - (third + h.y)) := by
    rw [add_sub_add_left_eq_sub]
    exact nega64ChallengeSet.isUnit_sub _ hx _ hy ne
  have left := h.base.extract A base
  have parts := interpolate_open A unit left.1 (h.alt.extract A alt).1
  exact ⟨parts.1, parts.2, left.2⟩

def InRange :=
  N.vecNorm h.mixed ≤ 1408 ∧ N.vecNorm h.hard ≤ 1 ∧ ∀ i, N.vecNorm (h.base.fresh i) ≤ 1

theorem reassemble :
    h.base.leaf = advance (third • seed h.mixed h.hard h.x) h.suffix.increments := by
  have factor : third * shift h.x = third + h.x := by
    rw [shift, mul_add, mul_one, ← mul_assoc, undo, one_mul]
  have first : h.mixed + (third + h.x) • h.hard = h.base.before := sub_add_cancel _ _
  rw [seed, smul_add, smul_smul, undo, one_smul, smul_smul, factor, first, suffix,
    Tail.suffix, advance_ofFn]
  exact (sub_add_cancel _ _).symm

theorem checked {root : Vec κ} (obs : h.Observed A root) (len : t < 64) (bounds : h.InRange) :
    h.suffix.Checks A ∧ Opens A (root + h.suffix.committed) h.hardCm h.base.leaf ∧
    h.base.leaf - h.suffix.contribution h.base.leaf = h.mixed := by
  have hs := h.base.checks A obs.2.2.2.1 len bounds.2.2 h.hardCm obs.1
  have cm : A *ᵥ h.base.leaf = root + h.suffix.committed := by
    rw [obs.2.2.2.1.1, suffix, Suffix.committed, Tail.suffix, advance_ofFn, zero_add, add_assoc]
    rfl
  refine ⟨hs, terminal_opening A _ _ _ _ _ _ _ obs.1 bounds.1 bounds.2.1
    (Nat.le_of_lt hs.2.1) hs.2.2.1 h.reassemble cm (h.extract A obs).2.1, ?_⟩
  rw [h.reassemble]
  exact h.suffix.remove A hs bounds.1 bounds.2.1

end Handoff
end
end ProtogaLattice.Research.CycloRefresh
