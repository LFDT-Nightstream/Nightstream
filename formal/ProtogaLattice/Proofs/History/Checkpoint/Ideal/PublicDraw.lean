import ProtogaLattice.Proofs.History.Checkpoint.Ideal.ObserverPrice

/-! # Finite public packets for the observer with no permutation as input -/

namespace ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Lazy.Delivery
open Protocols.IVC AdaptiveFoldGame HistoryFoldCollision HistoryAdaptiveFork.ChosenFile
  CheckpointPhysicalReport CheckpointPhysicalOutcome CheckpointBlockWork
  Finset Fintype
open CheckpointBlockChosen (World Producer)
open scoped BigOperators Classical
attribute [local instance] Circuit.fact_nonSquare_v1
attribute [local irreducible] paths fieldChallenges Params.nega64ChallengeSet
local notation "Q" => Params.v1Modulus
open CheckpointPermutation (Block)
open CheckpointFullOutput (blockCodec Completion Hist)
open Source (splitBits packetBits)

def publicWords (J h : ℕ) := 1024*h*J

def chunks (h : ℕ) : (J : ℕ) → Word (publicWords J h) ≃ Tape 1024 h J
  | 0 => ⟨fun _ => (),fun _ => Fin.elim0,fun _ => funext fun i => Fin.elim0 i,fun _ => rfl⟩
  | J+1 =>
    (Equiv.cast (congrArg Word (Nat.mul_succ (1024*h) J |>.trans (Nat.add_comm _ _)))).trans
      ((splitBits (1024*h) (1024*h*J)).trans ((packetBits 1024 h).prodCongr (chunks h J)))

def noHistory : World ≃ Completion ([] : Hist Block) where
  toFun p := ⟨p,by simp [RoK.Agrees]⟩
  invFun p := p.val
  left_inv _ := rfl
  right_inv _ := rfl

def initial : Completion ([] : Hist Block) := noHistory (Equiv.refl _)

abbrev PublicProgram (J : ℕ) := {P : RoK.OracleComp Block Block Unit // P.QueryBound J}
abbrev PublicRecord := Unit × Hist Block

variable {J : ℕ} (P : PublicProgram J) (h : ℕ)

def publicDraw (r : Word (publicWords J h)) : Option PublicRecord :=
  Lazy.run blockCodec h P.val [] J (chunks h J r)

theorem draw_real (r : Word (publicWords J h)) (y : PublicRecord) (got : publicDraw P h r = some y) :
    ∃ p : World, Lazy.record P.val p = y := by
  obtain ⟨_,p,eq⟩ := realized blockCodec h P.val initial J (chunks h J r) y got
  exact ⟨p.val,eq⟩

noncomputable def drawRate (J h : ℕ) := gap (Q^16) 1024 J ^ h

theorem public_loss (g : PublicRecord → ℝ) (pos : ∀ x, 0 ≤ g x) :
    (𝔼 r, withAbort g (publicDraw P h r)) ≤
      𝔼 p : World, (g (Lazy.record P.val p) + drawRate J h * (P.val.trace p).length) := by
  have lim (p : Completion ([] : Hist Block)) : (P.val.trace p.val).length ≤ J :=
    CheckpointPermutation.trace_bound _ P.property
  have raw := test_bound blockCodec block_fits h P.val initial J J (by simp) lim g pos
  have changeTape := Fintype.expect_equiv (chunks h J) (fun r => withAbort g (publicDraw P h r))
    (fun t => withAbort g (Lazy.run blockCodec h P.val [] J t)) (fun _ => rfl)
  rw [changeTape]
  refine raw.trans ?_
  exact (Fintype.expect_equiv noHistory
    (fun p => g (Lazy.record P.val p) + drawRate J h * (P.val.trace p).length)
    (fun p => g (Lazy.record P.val p.val) + drawRate J h * (P.val.trace p.val).length) (fun _ => rfl)).symm.le

theorem public_lower (g : PublicRecord → ℝ) (le : ∀ x, g x ≤ 1) :
    (𝔼 p : World, g (Lazy.record P.val p)) ≤
      (𝔼 r, score g (publicDraw P h r)) + drawRate J h * (𝔼 p : World, ((P.val.trace p).length : ℝ)) := by
  have eq (x : Option PublicRecord) : withAbort (fun z => 1 - g z) x = 1 - score g x := by
    cases x <;> simp [withAbort,score]
  have bound := public_loss P h (fun z => 1 - g z) (fun z => sub_nonneg.mpr (le z))
  simp only [eq,expect_add_distrib,expect_sub_distrib,Fintype.expect_const,← Finset.mul_expect] at bound
  linarith only [bound]

end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Lazy.Delivery
