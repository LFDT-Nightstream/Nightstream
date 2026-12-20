import ProtogaLattice.Proofs.History.Checkpoint.Ideal.BlockDraw

/-! # A forward permutation cache with one bounded bit packet per new input -/

namespace ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Lazy
open AdaptiveFoldGame HistoryAdaptiveFork.ChosenFile CheckpointFullOutput Finset Fintype
open scoped BigOperators

variable {S α : Type} [DecidableEq S] {M w : ℕ}

abbrev Tape (w k fuel : ℕ) := Retry.Tape (Packet w k) fuel

def lookup (x : S) : Hist S → Option S
  | [] => none
  | (z,y)::h => if x = z then some y else lookup x h

theorem lookup_miss (x : S) (h : Hist S) : lookup x h = none ↔ x ∉ h.map Prod.fst := by
  induction h with
  | nil => simp [lookup]
  | cons e h ih =>
    obtain ⟨z,y⟩ := e
    by_cases eq : x = z <;> simp only [lookup,List.map_cons,List.mem_cons,eq,ite_true,ite_false,ih] <;> simp

theorem lookup_hit (x : S) {h : Hist S} (seen : x ∈ h.map Prod.fst) (p : Completion h) :
    lookup x h = some (p.val x) := by
  induction h with
  | nil => simp at seen
  | cons e h ih =>
    obtain ⟨z,y⟩ := e
    obtain ⟨eq,ok⟩ := RoK.agrees_cons.mp p.property
    by_cases same : x = z
    · simp [lookup,same,eq]
    · rw [lookup,ite_eq_right same]
      exact ih (by simpa [same] using seen) ⟨p.val,ok⟩

def prepend (x y : S) (r : α × Hist S) := (r.1,(x,y)::r.2)

variable (codec : Fin M ≃ S) (k : ℕ)

def run : RoK.OracleComp S S α → Hist S → (fuel : ℕ) → Tape w k fuel → Option (α × Hist S)
  | .pure a,_,_,_ => some (a,[])
  | .query x next,h,fuel,tape =>
    match lookup x h with
    | some y => (run (next y) h fuel tape).map (prepend x y)
    | none =>
      match fuel,tape with
      | 0,_ => none
      | n+1,(bits,rest) =>
        (sample codec h k bits).bind fun y =>
          (run (next y.val) ((x,y.val)::h) n rest).map (prepend x y.val)

def record (P : RoK.OracleComp S S α) (p : Equiv.Perm S) := (P.run p,P.trace p)

def freshCount : Hist S → Hist S → ℕ
  | _,[] => 0
  | h,(x,y)::tail => if x ∈ h.map Prod.fst then freshCount h tail else freshCount ((x,y)::h) tail + 1

theorem fresh_le (h tr : Hist S) : freshCount h tr ≤ tr.length := by
  induction tr generalizing h with
  | nil => exact le_rfl
  | cons e tr ih =>
    obtain ⟨x,y⟩ := e
    rw [freshCount,List.length_cons]
    split
    · exact (ih _).trans (Nat.le_succ _)
    · exact Nat.succ_le_succ (ih _)

theorem realized (P : RoK.OracleComp S S α) {h : Hist S} (base : Completion h)
    (fuel : ℕ) (tape : Tape w k fuel) (out : α × Hist S)
    (hit : run codec k P h fuel tape = some out) :
    freshCount h out.2 ≤ fuel ∧ ∃ p : Completion h, record P p.val = out := by
  induction P generalizing h fuel out with
  | pure a =>
    rw [run] at hit
    cases Option.some.inj hit
    exact ⟨Nat.zero_le _,base,rfl⟩
  | query x next ih =>
    rw [run.eq_def] at hit
    dsimp only at hit
    by_cases seen : x ∈ h.map Prod.fst
    · rw [lookup_hit x seen base] at hit
      obtain ⟨u,got,rfl⟩ := Option.map_eq_some_iff.mp hit
      obtain ⟨size,p,rfl⟩ := ih _ base fuel tape u got
      have eq := Option.some.inj ((lookup_hit x seen p).symm.trans (lookup_hit x seen base))
      refine ⟨by simp only [prepend,freshCount,ite_eq_left seen]; exact size,p,?_⟩
      simp only [record,RoK.OracleComp.run,RoK.OracleComp.trace,eq,prepend]
    rw [(lookup_miss x h).mpr seen] at hit
    cases fuel with
    | zero => contradiction
    | succ n =>
      obtain ⟨bits,rest⟩ := tape
      obtain ⟨y,_,ok⟩ := Option.bind_eq_some_iff.mp hit
      obtain ⟨u,got,rfl⟩ := Option.map_eq_some_iff.mp ok
      let ref := ((CheckpointFullOutput.split seen y) base).1
      obtain ⟨size,p,rfl⟩ := ih _ ref n rest u got
      obtain ⟨eq,prior⟩ := RoK.agrees_cons.mp p.property
      refine ⟨by simp only [prepend,freshCount,ite_eq_right seen]; exact Nat.succ_le_succ size,⟨p.val,prior⟩,?_⟩
      simp only [record,RoK.OracleComp.run,RoK.OracleComp.trace,eq,prepend]

end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Lazy
