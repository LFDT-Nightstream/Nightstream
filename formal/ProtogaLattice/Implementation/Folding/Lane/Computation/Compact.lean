import ProtogaLattice.Implementation.Folding.Lane.Computation.Decide
import ProtogaLattice.Implementation.Folding.Lane.Computation.Step

/-!
# The lane accumulator projected onto its folded constant term
-/

namespace ProtogaLattice.Exec.CompactLane

open Finset ProtogaLattice.Relations ProtogaLattice.Protocols

variable {q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t : ℕ} [NeZero q] [Fact q.Prime]
  [Fact (NonSquare q r)] [NeZero N]

local notation "A" => LaneAccC (RqC q N) (Fq2 q r) κ ℓ₀ ℓ₁ s ℓ₂ t N

structure Compact (R E : Type) (κ ℓ₀ ℓ₁ s ℓ₂ t N : ℕ) where
  cm : Fin κ → R
  r : Fin (ℓ₀ + ℓ₁) → E
  lam : Fin ℓ₂ → E
  μ0 : E
  K : Fin s → Fin N → E
  β : Fin t → R
  c0 : R
  u : R

local notation "C" => Compact (RqC q N) (Fq2 q r) κ ℓ₀ ℓ₁ s ℓ₂ t N

def project (a : A) : C :=
  ⟨a.cm, a.r, a.lam, a.μ0, a.K, a.β, a.e + ∑ c : Fin 2, pow a.β c * a.Y c, a.u⟩

def lift (p : C) : A := ⟨p.cm, p.r, p.lam, p.μ0, p.K, 0, p.β, p.c0, p.u⟩

omit [Fact (NonSquare q r)] in
theorem project_lift (p : C) : project (lift p) = p := by simp [project, lift]

variable (idx : (Fin ℓ₀ → Bool) ≃ Fin M) (bits : Fin (s + 2) ↪ (Fin ℓ₂ → Bool))

theorem linear_lift_project (a : A) :
    laneToLinC idx bits (lift (project a)) = laneToLinC idx bits a := by
  simp [laneToLinC, withTab, lift, project]

theorem holds_lift_project (b : ℕ) (cs : FqCCS q (2^(ℓ₀+ℓ₁)) (2^ℓz) s)
    (x : Fin (cs.w + cs.w) → Fin q) (a : A) :
    laneHolds idx bits b cs x (lift (project a)) = laneHolds idx bits b cs x a := by
  funext α βlo γ ρ lam ms v1 v0 Y1 Y0
  simp only [laneHolds, linear_lift_project]

theorem out_lift_project {kh J w : ℕ}
    (st : LaneStatement q r N κ ℓ₀ ℓ₁ s ℓ₂ t w)
    (ch : StackChallenges q r N ℓ₀ (ℓ₀ + ℓ₁) ℓ₂)
    (π : StackProof q r N ℓ₀ ℓ₁ kh kh J t) :
    laneOut idx bits {st with acc := lift (project st.acc)} ch π = laneOut idx bits st ch π := by
  unfold laneOut
  dsimp only
  simp only [linear_lift_project]
  rfl

omit [Fact (NonSquare q r)] in
theorem lift_project_init : lift (project (laneInitAcc : A)) = laneInitAcc := by
  simp [laneInitAcc, lift, project]

theorem decide_lift_project (L : LaneLayoutC ℓz (2^ℓ₁) N)
    (cs : FqCCS q (2^(ℓ₀+ℓ₁)) (2^ℓz) s)
    (key : Matrix (Fin κ) (Fin (2^ℓ₁)) (RqC q N)) (bound : ℕ)
    (a : A) (w : Fin (2^ℓ₁) → RqC q N) :
    laneDecide L idx bits cs key bound (lift (project a)) w =
      laneDecide L idx bits cs key bound a w := by
  apply Bool.eq_iff_iff.mpr
  simp only [Bool.and_eq_true, decide_eq_true_eq, laneDecide, laneRowsC, withTab, lift, project, Pi.sub_apply, mul_sub,
    Finset.sum_sub_distrib, sub_eq_iff_eq_add, Pi.zero_apply, mul_zero, Finset.sum_const_zero, add_zero]
  simp
  exact fun _ _ => decide_eq_true_iff

omit [Fact (NonSquare q r)] in
theorem challenges_lift_project {kh J w : ℕ} (xof : LaneHash q r N κ ℓ₀ ℓ₁ s ℓ₂ t)
    (dig : C → List UInt8) (st : LaneStatement q r N κ ℓ₀ ℓ₁ s ℓ₂ t w)
    (π : StackProof q r N ℓ₀ ℓ₁ kh kh J t) :
    laneChallenges { xof with digest := dig ∘ project } { st with acc := lift (project st.acc) } π =
    laneChallenges { xof with digest := dig ∘ project } st π := by
  unfold laneChallenges laneStatementTranscript laneStatementAbsorbs
  simp only [Function.comp_apply, project_lift]

set_option maxHeartbeats 1800000 in
theorem fsCheck_lift_project
    (xof : LaneHash q r N κ ℓ₀ ℓ₁ s ℓ₂ t) (dig : C → List UInt8)
    (cs : FqCCS q (2^(ℓ₀+ℓ₁)) (2^ℓz) s) (b L : ℕ)
    (st : LaneStatement q r N κ ℓ₀ ℓ₁ s ℓ₂ t cs.w) (bs : List UInt8) :
    laneFsCheck {xof with digest := dig ∘ project} cs b L idx bits
      {st with acc := lift (project st.acc)} bs =
    laneFsCheck {xof with digest := dig ∘ project} cs b L idx bits st bs := by
  unfold laneFsCheck
  dsimp only
  split
  · rfl
  split
  · rfl
  split
  · rfl
  simp only [challenges_lift_project, holds_lift_project, out_lift_project]

end ProtogaLattice.Exec.CompactLane
