import ProtogaLattice.Proofs.Compression.Batch.Security

/-! # Both terminal openings against the existing v1 verifier relations -/

namespace ProtogaLattice.RoK.Batch.Profile

open Math Protocols Protocols.IVC Exec Exec.IVC Exec.IVC.Lane Exec.Circuit
attribute [local instance] fact_nonSquare_v1
attribute [local instance high] neZero_64
attribute [local irreducible] LaneIVC.stateHash LaneIVC.ppElems Duplex.hash LaneIVC.pp laneChallenges
set_option maxRecDepth 4096

noncomputable section

variable {e k : ℕ} (P : Profile e k) (H : P.Paths) (W : Tables k)

def terminal : Runs (ℓ₀ := 6) (ℓ₁ := 19) P.lane :=
  fun c => ⟨(H c).count,(H c).start,(H c).finish,
    ((H c).after (H c).last).running,((H c).after (H c).last).fresh⟩

def terminalFresh (c : Fin k) := packed (fun j => W (c,j)) (H c).last

def terminalRunning (c : Fin k) :=
  fun j => RqC.ofRq (accumulate (weight (P.lane c) (H c)) (fun i => W (c,i)) (H c).last.val j)

def TerminalOpen : Prop :=
  ∀ c, let u := P.terminal H c
       let Y := P.lane c
       u.Pre ∧ laneDecide Y.lay Y.idx Y.bits Y.dk.cs Y.key
         (runBound (ℓ₀ := 6) (ℓ₁ := 19) P.lane (stepsOf (P.terminal H)) c) u.running
         (P.terminalRunning H W c) = true ∧
       FreshOK (ℓ₀ := 6) (ℓ₁ := 19) Y u.fresh (P.terminalFresh H W c)

theorem terminal_open (opened : P.Opened H W) : P.TerminalOpen H W := by
  intro c
  obtain ⟨fresh,_,_,_,link,step⟩ := (opened c).1 (H c).last le_rfl
  refine ⟨⟨Nat.succ_pos _,(H c).last.isLt,link,?_⟩,?_,fresh⟩
  · intro one
    have h : (H c).last.val = 0 := Nat.succ.inj one
    rcases step with ⟨_,_,init⟩ | ⟨positive,_⟩
    · exact init
    · exact False.elim ((Nat.ne_of_gt (show 0 < (H c).last.val from positive)) h)
  · have bound : runBound (ℓ₀ := 6) (ℓ₁ := 19) P.lane (stepsOf (P.terminal H)) c =
        (H c).last.val*128 := by
      change ((H c).last.val+1-1)*128*1 = _
      rw [Nat.add_sub_cancel,mul_one]
    rw [bound]
    exact (opened c).2 (H c).last le_rfl

end
end ProtogaLattice.RoK.Batch.Profile
