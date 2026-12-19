import ProtogaLattice.Proofs.History.Checkpoint.Ideal.LazyRun

/-! # A row limit for all forward queries, including cache hits -/

namespace ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Lazy
open AdaptiveFoldGame HistoryAdaptiveFork.ChosenFile CheckpointFullOutput

variable {S α : Type} [DecidableEq S] {M w : ℕ}
variable (codec : Fin M ≃ S) (k : ℕ)

def runRows (P : RoK.OracleComp S S α) (h : Hist S) (fuel : ℕ) (t : Tape w k fuel) (L : ℕ) :
    Option (α × ℕ) :=
  match P,h,fuel,t,L with
  | .pure a,_,_,_,_ => some (a,0)
  | .query _ _,_,_,_,0 => none
  | .query x next,h,fuel,t,L+1 =>
    match lookup x h with
    | some y => (runRows (next y) h fuel t L).map fun r => (r.1,r.2+1)
    | none =>
      match fuel,t with
      | 0,_ => none
      | n+1,(bits,rest) =>
        (sample codec h k bits).bind fun y =>
          (runRows (next y.val) ((x,y.val)::h) n rest L).map fun r => (r.1,r.2+1)
termination_by structural P

theorem runRows_eq (P : RoK.OracleComp S S α) (h : Hist S) (fuel : ℕ) (t : Tape w k fuel)
    (L : ℕ) :
    runRows codec k P h fuel t L = (run codec k P h fuel t).bind fun r =>
      if r.2.length ≤ L then some (r.1,r.2.length) else none := by
  induction P generalizing h fuel L with
  | pure a => simp [runRows,run]
  | query x next ih =>
    rw [runRows.eq_def,run.eq_def]
    dsimp only
    cases found : lookup x h with
    | some y =>
      cases L <;> simp only [found,ih] <;> cases run codec k (next y) h fuel t <;>
        simp [prepend,apply_ite]
    | none =>
      cases fuel with
      | zero => cases L <;> simp [found]
      | succ n =>
        obtain ⟨bits,rest⟩ := t
        cases sampled : sample codec h k bits with
        | none => cases L <;> simp [found,sampled]
        | some y =>
          cases L <;> simp only [found,sampled,Option.bind_some,ih] <;>
            cases run codec k (next y.val) ((x,y.val)::h) n rest <;> simp [prepend,apply_ite]

theorem runRows_le (P : RoK.OracleComp S S α) (h : Hist S) (fuel : ℕ) (t : Tape w k fuel)
    (L : ℕ) {r : α × ℕ} (ok : runRows codec k P h fuel t L = some r) : r.2 ≤ L := by
  rw [runRows_eq] at ok
  obtain ⟨v,_,eq⟩ := Option.bind_eq_some_iff.mp ok
  split at eq
  · cases Option.some.inj eq
    assumption
  · contradiction

end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Lazy
