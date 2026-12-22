import tests.Research.CycloRefresh.Interval

/-! # Commitment and norm of the reconstructed parent opening -/

open scoped Matrix
namespace ProtogaLattice.Research.CycloRefresh
open ProtogaLattice.Research.CycloRefresh.Interval
set_option maxRecDepth 8000
noncomputable section

abbrev Vec (m : ℕ) := Fin m → R
variable {m κ : ℕ} (A : Matrix (Fin κ) (Fin m) R)

structure Digits (m κ : ℕ) where
  low : Vec m
  high : List (Vec m)
  commitments : List (Vec κ)

def Digits.opening (d : Digits m κ) : Vec m := third • trits (d.low :: d.high)

def Digits.Checked (d : Digits m κ) (acc prior : Vec κ) : Prop :=
  d.high.length = 9 ∧ N.vecNorm d.low ≤ 1 ∧
  (∀ x ∈ d.high, N.vecNorm x ≤ 1) ∧
  d.high.map (fun x => A *ᵥ x) = d.commitments ∧
  A *ᵥ d.low = (3 : R) • acc - (3 : R) • trits d.commitments ∧
  (3 : R) • acc - (3 : R) • trits d.commitments = prior

def Opens (acc prior : Vec κ) (w : Vec m) : Prop :=
  A *ᵥ w = acc ∧ tripleNorm.vecNorm w ≤ 29524 ∧
  N.vecNorm (readHard ((3 : R) • w)) ≤ 1 ∧
  A *ᵥ readHard ((3 : R) • w) = prior

theorem commit_trits (xs : List (Vec m)) :
    A *ᵥ trits xs = trits (xs.map fun x => A *ᵥ x) := by
  induction xs with
  | nil => simp [trits]
  | cons x xs ih => rw [trits, Matrix.mulVec_add, Matrix.mulVec_smul, ih, List.map_cons, trits]

theorem Digits.recompose (d : Digits m κ) (acc prior : Vec κ)
    (checked : d.Checked A acc prior) :
    Opens A acc prior d.opening ∧ readHard ((3 : R) • d.opening) = d.low := by
  obtain ⟨hlen, hlo, hhi, hcm, low, link⟩ := checked
  have digits : (3 : R) • d.opening = trits (d.low :: d.high) := by
    rw [opening, smul_smul, mul_comm (3 : R), undo, one_smul]
  have cm : A *ᵥ d.opening = acc := by
    rw [opening, Matrix.mulVec_smul, trits, Matrix.mulVec_add, Matrix.mulVec_smul,
      commit_trits, hcm, low, sub_add_cancel, smul_smul, undo, one_smul]
  have pair := low_digit _ _ _ hlen hlo hhi digits
  exact ⟨⟨cm, pair.2, pair.1.symm ▸ hlo, by rw [pair.1, low, link]⟩, pair.1⟩

theorem terminal_opening (w b h : Vec m) (c : R) (updates : List (Vec m))
    (acc prior : Vec κ) (hc : c ∈ C) (hb : N.vecNorm b ≤ 1408) (hh : N.vecNorm h ≤ 1)
    (hlen : updates.length ≤ 64) (hu : ∀ a ∈ updates, N.vecNorm a ≤ 128)
    (hw : w = advance (third • seed b h c) updates)
    (ha : A *ᵥ w = acc) (hp : A *ᵥ h = prior) :
    Opens A acc prior w := by
  subst w
  obtain ⟨heq, hn, _⟩ := recover b h c hc hb hh updates hlen hu
  exact ⟨ha, hn.trans (by decide), by rw [heq]; exact hh, by rw [heq]; exact hp⟩

end
end ProtogaLattice.Research.CycloRefresh
