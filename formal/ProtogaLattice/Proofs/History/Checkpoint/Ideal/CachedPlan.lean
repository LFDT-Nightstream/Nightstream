import ProtogaLattice.Proofs.History.Checkpoint.Ideal.CachedSample

/-! # Path visits and allocations on every interrupted query plan -/

namespace ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Lazy
open AdaptiveFoldGame HistoryAdaptiveFork.ChosenFile CheckpointFullOutput

def treePrice (w k : ℕ) : Prices := ⟨0,w+1,k*(w+1)+4*(w+1),0⟩

namespace Cache
variable {S α : Type} {M w : ℕ} (codec : Fin M ≃ S) (fit : M ≤ 2^w) (k : ℕ)

def execute : Plan S α → Cache S → (fuel : ℕ) → Tape w k fuel → Option (α × Hist S) × ℕ
  | .pure a,_,_,_ => (some (a,[]),0)
  | .retry next,c,n,t => execute (next ()) c n t
  | .ask x next,c,n,t =>
    let hit := c.answers.read (path codec fit x)
    match hit.1 with
    | some y => Plan.account x y hit.2 (execute (next y) c n t)
    | none =>
      match n,t with
      | 0,_ => (none,hit.2)
      | m+1,(bits,rest) =>
        let draw := scan codec c k bits
        match draw.1 with
        | none => (none,hit.2 + draw.2)
        | some y =>
          let saved := save codec fit c x y
          Plan.account x y (hit.2 + (draw.2 + saved.2)) (execute (next y) saved.1 m rest)

theorem account_le (x y : S) {p q : ℕ} (cost : p ≤ q) {u v : Option (α × Hist S) × ℕ}
    (tail : Within u v) : Within (Plan.account x y p u) (Plan.account x y q v) :=
  ⟨congrArg (Option.map (prepend x y)) tail.1,Nat.add_le_add cost tail.2⟩

variable [DecidableEq S]

theorem execute_le (P : Plan S α) {h : Hist S} {c : Cache S} (ok : Matches codec fit c h)
    (fuel : ℕ) (t : Tape w k fuel) :
    Within (execute codec fit k P c fuel t) (P.execute codec k (treePrice w k) h fuel t) := by
  induction P generalizing h c fuel with
  | pure => exact ⟨rfl,le_rfl⟩
  | retry next ih =>
    rw [execute,Plan.execute]
    simp only [treePrice,Nat.zero_add]
    exact ih () ok fuel t
  | ask x next ih =>
    have query := read_cost codec fit c.answers x
    rw [execute.eq_def,Plan.execute.eq_def]
    dsimp only
    rw [ok.answer]
    cases lookup x h with
    | some y => exact account_le x y query (ih y ok fuel t)
    | none =>
      cases fuel with
      | zero => exact ⟨rfl,query⟩
      | succ m =>
        obtain ⟨bits,rest⟩ := t
        obtain ⟨eq,le⟩ := scan_le codec fit c ok k bits
        change (scan codec c k bits).1 = (sample codec h k bits).map Subtype.val at eq
        change (scan codec c k bits).2 ≤ k*(w+1) at le
        dsimp only
        rw [eq]
        cases sample codec h k bits with
        | none => exact ⟨rfl,Nat.add_le_add query (le.trans (Nat.le_add_right _ _))⟩
        | some y =>
          exact account_le x y.val
            (Nat.add_le_add query (Nat.add_le_add le (save_cost codec fit c x y.val).le))
            (ih y.val (save_matches codec fit ok x y.val) m rest)

theorem loaded_plan (P : Plan S α) (h : Hist S) (fuel : ℕ) (t : Tape w k fuel) :
    (load codec fit h).2 = h.length * (4*(w+1)) ∧
    Within (execute codec fit k P (load codec fit h).1 fuel t)
      (P.execute codec k (treePrice w k) h fuel t) :=
  ⟨load_cost codec fit h,execute_le codec fit k P (load_matches codec fit h) fuel t⟩

end Cache
end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Lazy
