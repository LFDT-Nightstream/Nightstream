import ProtogaLattice.Proofs.History.Checkpoint.Ideal.PairDemand
import ProtogaLattice.Proofs.History.Checkpoint.Ideal.SupplyCap
import ProtogaLattice.Proofs.History.Checkpoint.Ideal.CachedPlan

/-! # Request a packet only for an uncached input with remaining fuel -/

namespace ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Lazy.Demand
open AdaptiveFoldGame HistoryAdaptiveFork.ChosenFile CheckpointFullOutput

variable {C S α : Type} {M w m : ℕ} (codec : Fin M ≃ S) (fit : M ≤ 2^w) (k : ℕ)

def request : {i : ℕ} → Demand C S α i → Cache S → (n : ℕ) →
    Supply C (Packet w k) (Option (α × Hist S) × ℕ) i n
  | _,.pure a,_,_ => .done (some (a,[]),0)
  | _,.read next,c,n => .coin fun x => request (next x) c n
  | _,.ask x next,c,n =>
    let hit := c.answers.read (Cache.path codec fit x)
    match hit.1 with
    | some y => (request (next y) c n).map (Plan.account x y hit.2)
    | none =>
      match n with
      | 0 => .done (none,hit.2)
      | j+1 => .packet fun bits =>
        let draw := Cache.scan codec c k bits
        match draw.1 with
        | none => .done (none,hit.2 + draw.2)
        | some y =>
          let saved := Cache.save codec fit c x y
          (request (next y) saved.1 j).map (Plan.account x y (hit.2 + (draw.2 + saved.2)))

theorem request_value (u v : ℕ) (p : Demand C S α m) (c : Cache S) (n : ℕ)
    (t : Retry.Tape C m) (s : Tape w k n) :
    ((p.request codec fit k c n).run u v t s).1 = Cache.execute codec fit k (p.supply t) c n s := by
  induction p generalizing c n with
  | pure => rfl
  | read next ih =>
    obtain ⟨x,t⟩ := t
    exact ih x c n t s
  | ask x next ih =>
    rw [request.eq_def,supply,Cache.execute.eq_def]
    dsimp only
    cases (c.answers.read (Cache.path codec fit x)).1 with
    | some y => simp only [Supply.run_map,ih]
    | none =>
      cases n with
      | zero => rfl
      | succ j =>
        obtain ⟨d,s⟩ := s
        dsimp only [Supply.run]
        cases (Cache.scan codec c k d).1 with
        | none => rfl
        | some y => simp only [Supply.run_map,ih]

end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Lazy.Demand
