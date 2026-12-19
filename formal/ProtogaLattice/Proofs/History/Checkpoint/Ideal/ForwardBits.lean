import ProtogaLattice.Proofs.History.Checkpoint.Ideal.ConfirmMass
import ProtogaLattice.Proofs.History.Checkpoint.Ideal.ObserverPrice

/-! # Public calls while consuming a finite word before private recovery -/

namespace ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Lazy.Demand
open AdaptiveFoldGame HistoryAdaptiveFork.ChosenFile
open RoK (OracleComp)
open Source (stream)

variable {C S α D β : Type} {m u v : ℕ} (cc : Word u ≃ C) (pc : Word v ≃ D)
  (k : Option (α × ℕ) → Source C D β)

def forwardBits : {m : ℕ} → Demand C S α m → ℕ → (b : ℕ) → Word b → OracleComp S S (Option β)
  | _,.pure a,L,b,t => .pure ((k (some (a,L))).consume cc pc b t)
  | _,.read next,L,b,t =>
    if h : u ≤ b then
      let part := Source.pull cc h t
      forwardBits (next part.1) L (b-u) part.2
    else .pure none
  | _,.ask _ _,0,b,t => .pure ((k none).consume cc pc b t)
  | _,.ask x next,L+1,b,t => .query x fun y => forwardBits (next y) L b t

variable (p : S → S) (plan : Demand C S α m) (L b : ℕ) (t : Word b)

theorem forward_value :
    (forwardBits cc pc k plan L b t).run p =
      ((stream (publicRows p plan L)).bind k).consume cc pc b t := by
  induction plan generalizing L b with
  | pure => rfl
  | read next ih =>
    simp only [forwardBits,publicRows,stream,Source.bind,Source.consume]
    split
    · exact ih _ _ _ _
    · rfl
  | ask x next ih => cases L with
    | zero => rfl
    | succ L => exact ih (p x) L b t

theorem forward_queries (fill : Retry.Tape C m) :
    ((forwardBits cc pc k plan L b t).trace p).length ≤
      min L ((((plan.supply (Source.decodeCoins cc m fill b t)).erase).trace p).length) := by
  induction plan generalizing L b with
  | pure => exact Nat.zero_le _
  | read next ih =>
    obtain ⟨c,r⟩ := fill
    simp only [forwardBits,Source.decodeCoins]
    split
    next ok =>
      erw [dite_eq_left ok]
      exact ih _ _ _ _ r
    · exact Nat.zero_le _
  | ask x next ih =>
    cases L with
    | zero => exact Nat.zero_le _
    | succ L =>
      simp only [forwardBits,supply,Plan.erase,OracleComp.trace,List.length_cons]
      have h := ih (p x) L b t fill
      omega

end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Lazy.Demand
