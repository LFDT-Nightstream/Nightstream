import ProtogaLattice.Proofs.History.Checkpoint.Replay.Ring.Causal

/-! # Vanishing row coefficients at two distinct sigma challenges -/

namespace ProtogaLattice.Exec.IVC.SigmaCollapse

theorem cancel {R : Type*} [CommRing R] (x y d e F G a b : R)
    (unit : IsUnit (x-y))
    (left : a+x*b=0 ∧ d*b=F) (right : a+y*b=0 ∧ e*b=G) :
    a=0 ∧ b=0 ∧ F=0 ∧ G=0 := by
  have mul : (x-y)*b=0 := by linear_combination left.1 - right.1
  have bz : b=0 := unit.mul_right_inj.mp (mul.trans (mul_zero _).symm)
  simp only [bz,mul_zero,add_zero] at left right
  exact ⟨left.1,bz,left.2.symm,right.2.symm⟩

open AdaptiveFoldGame HistoryAdaptiveFork.ChosenFile HistoryFoldCollision CheckpointSupport
  CheckpointRoundCausal CheckpointPredecessor CheckpointRingCausal HistoryAddressResume CheckpointJointSum
open CheckpointRingFork (addr)
local notation "R" => CheckpointRingFork.R
attribute [local instance] Circuit.fact_nonSquare_v1

theorem rows (a : Application) (seed : List UInt8) (H G : Oracle) (f g : File a seed)
    (uv : CheckpointTrueRound.Witness × CheckpointTrueRound.Witness)
    (key : addr a seed .sigma f = addr a seed .sigma g)
    (st : fileStatement a seed f = fileStatement a seed g)
    (beta : (ch a seed H f).βlo = (ch a seed G g).βlo)
    (rho : (ch a seed H f).ρ = (ch a seed G g).ρ)
    (lam : (ch a seed H f).lam = (ch a seed G g).lam)
    (unit : IsUnit ((ch a seed H f).σ.toRq - (ch a seed G g).σ.toRq))
    (left : ∀ bit : Bool, let row := witnessRow a seed H f (if bit then uv.2 else uv.1) bit
      row 0 + (ch a seed H f).σ.toRq * row 1 = 0 ∧
        (ch a seed H f).δ.toRq * row 1 = (if bit then 0 else (f.proof.F 0).toRq))
    (right : ∀ bit : Bool, let row := witnessRow a seed G g (if bit then uv.2 else uv.1) bit
      row 0 + (ch a seed G g).σ.toRq * row 1 = 0 ∧
        (ch a seed G g).δ.toRq * row 1 = (if bit then 0 else (g.proof.F 0).toRq)) :
    (∀ bit : Bool, witnessRow a seed H f (if bit then uv.2 else uv.1) bit = 0 ∧
      witnessRow a seed G g (if bit then uv.2 else uv.1) bit = 0) ∧
      (f.proof.F 0).toRq = 0 ∧ (g.proof.F 0).toRq = 0 := by
  have equations (bit : Bool) :
      let row := witnessRow a seed H f (if bit then uv.2 else uv.1) bit
      let other := witnessRow a seed G g (if bit then uv.2 else uv.1) bit
      row = 0 ∧ other = 0 ∧ (if bit then (0 : R) else (f.proof.F 0).toRq) = 0 ∧
        (if bit then (0 : R) else (g.proof.F 0).toRq) = 0 := by
    intro row other
    obtain ⟨_,y1,y0⟩ := compatible a seed .sigma f g key
    have run : f.running = g.running := congrArg (fun s => s.acc) st
    have eqRow : row = other := by
      funext j
      simp only [row,other,witnessRow,beta,rho,lam,run,y1,y0]
    have h₀ := congrFun eqRow 0
    have h₁ := congrFun eqRow 1
    have l := left bit
    have r := right bit
    change row 0 + _ * row 1 = 0 ∧ _ * row 1 = _ at l
    change other 0 + _ * other 1 = 0 ∧ _ * other 1 = _ at r
    rw [← h₀, ← h₁] at r
    obtain ⟨z₀,z₁,zf,zg⟩ := cancel _ _ _ _ _ _ _ _ unit l r
    have zero : row = 0 := by
      funext i
      fin_cases i
      · exact z₀
      · exact z₁
    exact ⟨zero,eqRow.symm.trans zero,zf,zg⟩
  exact ⟨fun b => ⟨(equations b).1,(equations b).2.1⟩,(equations false).2.2⟩

end ProtogaLattice.Exec.IVC.SigmaCollapse
