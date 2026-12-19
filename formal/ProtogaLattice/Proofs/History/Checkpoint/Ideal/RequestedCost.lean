import ProtogaLattice.Proofs.History.Checkpoint.Ideal.RequestedPlan

/-! # Price of the two random sources, including a packet that aborts the run -/

namespace ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Lazy.Demand
open AdaptiveFoldGame HistoryAdaptiveFork.ChosenFile CheckpointFullOutput

variable {C S α : Type} [DecidableEq S] {M w m : ℕ} (codec : Fin M ≃ S) (fit : M ≤ 2^w) (k : ℕ)

theorem request_cost (u v : ℕ) (p : Demand C S α m) {h : Hist S} {c : Cache S}
    (ok : Cache.Matches codec fit c h) (n : ℕ) (t : Retry.Tape C m) (s : Tape w k n) :
    ((p.request codec fit k c n).run u v t s).2 =
      ((p.supply t).execute codec k ⟨0,0,v,u⟩ h n s).2 := by
  induction p generalizing h c n with
  | pure => rfl
  | read next ih =>
    obtain ⟨x,t⟩ := t
    exact congrArg (u + ·) (ih x ok n t s)
  | ask x next ih =>
    rw [request.eq_def,supply,Plan.execute.eq_def]
    dsimp only
    rw [ok.answer]
    cases lookup x h with
    | some y =>
      simp only [Supply.run_map,Plan.account,Nat.zero_add]
      exact ih y ok n t s
    | none =>
      cases n with
      | zero => rfl
      | succ j =>
        obtain ⟨d,s⟩ := s
        have eq := (Cache.scan_le codec fit c ok k d).1
        change (Cache.scan codec c k d).1 = (sample codec h k d).map Subtype.val at eq
        dsimp only [Supply.run]
        rw [eq]
        cases sample codec h k d with
        | none => simp [Supply.run]
        | some y =>
          simp only [Option.map_some,Supply.run_map,Plan.account,Nat.zero_add]
          exact congrArg (v + ·) (ih y.val (Cache.save_matches codec fit ok x y.val) j t s)

end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Lazy.Demand
