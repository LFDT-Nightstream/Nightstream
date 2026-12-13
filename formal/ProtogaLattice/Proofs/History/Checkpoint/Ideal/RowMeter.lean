import ProtogaLattice.Proofs.History.Checkpoint.Ideal.RowCut

/-! # Counting forward queries through failure or cutoff -/

namespace ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Lazy
open AdaptiveFoldGame HistoryAdaptiveFork.ChosenFile CheckpointFullOutput

variable {S α : Type} [DecidableEq S] {M w : ℕ}
variable (codec : Fin M ≃ S) (k : ℕ)

def meterRows (P : RoK.OracleComp S S α) (h : Hist S) (fuel : ℕ) (t : Tape w k fuel) (L : ℕ) :
    Option α × ℕ :=
  match P,h,fuel,t,L with
  | .pure a,_,_,_,_ => (some a,0)
  | .query _ _,_,_,_,0 => (none,0)
  | .query x next,h,fuel,t,L+1 =>
    let tail := match lookup x h with
      | some y => meterRows (next y) h fuel t L
      | none =>
        match fuel,t with
        | 0,_ => (none,0)
        | n+1,(bits,rest) =>
          match sample codec h k bits with
          | none => (none,0)
          | some y => meterRows (next y.val) ((x,y.val)::h) n rest L
    (tail.1,tail.2+1)
termination_by structural P

theorem meterRows_spec (P : RoK.OracleComp S S α) (h : Hist S) (fuel : ℕ) (t : Tape w k fuel)
    (L : ℕ) :
    (meterRows codec k P h fuel t L).2 ≤ L ∧
    (meterRows codec k P h fuel t L).1.map (fun x => (x,(meterRows codec k P h fuel t L).2)) =
      runRows codec k P h fuel t L := by
  induction P generalizing h fuel L with
  | pure a => simp [meterRows,runRows]
  | query x next ih =>
    cases L with
    | zero => simp [meterRows,runRows]
    | succ L =>
      rw [meterRows.eq_def,runRows.eq_def]
      dsimp only
      cases lookup x h with
      | some y =>
        obtain ⟨le,eq⟩ := ih y h fuel t L
        dsimp only
        exact ⟨Nat.succ_le_succ le,by rw [← eq,Option.map_map]; rfl⟩
      | none =>
        cases fuel with
        | zero => simp
        | succ n =>
          obtain ⟨bits,rest⟩ := t
          dsimp only
          cases sample codec h k bits with
          | none => simp
          | some y =>
            obtain ⟨le,eq⟩ := ih y.val ((x,y.val)::h) n rest L
            dsimp only [Option.bind_some]
            exact ⟨Nat.succ_le_succ le,by rw [← eq,Option.map_map]; rfl⟩

end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Lazy
