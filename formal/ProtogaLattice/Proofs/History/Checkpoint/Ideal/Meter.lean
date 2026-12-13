import ProtogaLattice.Proofs.History.Checkpoint.Ideal.LazyRun

/-! # Forward queries and inner retry draws charged before continuing -/

namespace ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Lazy
open AdaptiveFoldGame HistoryAdaptiveFork.ChosenFile CheckpointFullOutput Finset Fintype
open scoped BigOperators

structure Prices where
  start : ℕ
  query : ℕ
  packet : ℕ
  retry : ℕ

inductive Plan (S α : Type)
  | pure (value : α)
  | ask (x : S) (next : S → Plan S α)
  | retry (next : Unit → Plan S α)

namespace Plan
variable {S α β : Type}

def erase : Plan S α → RoK.OracleComp S S α
  | .pure a => .pure a
  | .ask x next => .query x (fun y => erase (next y))
  | .retry next => erase (next ())

def retries (p : Equiv.Perm S) : Plan S α → ℕ
  | .pure _ => 0
  | .ask x next => retries p (next (p x))
  | .retry next => retries p (next ()) + 1

def thenDo (p : RoK.OracleComp S S α) (f : α → Plan S β) : Plan S β :=
  match p with
  | .pure a => f a
  | .query x next => .ask x fun y => thenDo (next y) f

theorem erase_then (p : RoK.OracleComp S S α) (f : α → Plan S β) :
    (thenDo p f).erase = p.bind (fun a => (f a).erase) := by
  induction p with
  | pure => rfl
  | query x next ih => exact congrArg (RoK.OracleComp.query x) (funext ih)

theorem retries_then (q : Equiv.Perm S) (p : RoK.OracleComp S S α) (f : α → Plan S β) :
    (thenDo p f).retries q = (f (p.run q)).retries q := by
  induction p with
  | pure => rfl
  | query x next ih => exact ih (q x)

def ideal (r : Prices) (p : Equiv.Perm S) : Plan S α → ℕ
  | .pure _ => 0
  | .ask x next => (r.query + r.packet) + ideal r p (next (p x))
  | .retry next => r.retry + ideal r p (next ())

theorem ideal_eq (r : Prices) (p : Equiv.Perm S) (P : Plan S α) :
    P.ideal r p = (r.query+r.packet)*(P.erase.trace p).length + r.retry * P.retries p := by
  induction P with
  | pure => simp [ideal,retries,erase]
  | ask x next ih =>
    simp only [ideal,retries,erase,RoK.OracleComp.trace,List.length_cons,ih,Nat.mul_succ]
    omega
  | retry next ih =>
    simp only [ideal,retries,erase,ih,Nat.mul_succ]
    omega

variable [DecidableEq S] {M w : ℕ} (codec : Fin M ≃ S) (k : ℕ) (r : Prices)

def account (x y : S) (fee : ℕ) (tail : Option (α × Hist S) × ℕ) :=
  (tail.1.map (prepend x y),fee + tail.2)

def execute : Plan S α → Hist S → (fuel : ℕ) → Tape w k fuel → Option (α × Hist S) × ℕ
  | .pure a,_,_,_ => (some (a,[]),0)
  | .retry next,h,n,t =>
    let tail := execute (next ()) h n t
    (tail.1,r.retry + tail.2)
  | .ask x next,h,n,t =>
    match lookup x h with
    | some y => account x y r.query (execute (next y) h n t)
    | none =>
      match n,t with
      | 0,_ => (none,r.query)
      | m+1,(bits,rest) =>
        match sample codec h k bits with
        | none => (none,r.query+r.packet)
        | some y => account x y.val (r.query+r.packet)
            (execute (next y.val) ((x,y.val)::h) m rest)

theorem execute_value (P : Plan S α) (h : Hist S) (fuel : ℕ) (t : Tape w k fuel) :
    (P.execute codec k r h fuel t).1 = run codec k P.erase h fuel t := by
  induction P generalizing h fuel with
  | pure a => rfl
  | retry next ih => exact ih () h fuel t
  | ask x next ih =>
    rw [execute.eq_def,erase,run.eq_def]
    dsimp only
    cases lookup x h with
    | some y => exact congrArg (Option.map (prepend x y)) (ih y h fuel t)
    | none =>
      cases fuel with
      | zero => rfl
      | succ n =>
        obtain ⟨b,rest⟩ := t
        dsimp only
        cases sample codec h k b with
        | none => rfl
        | some y => exact congrArg (Option.map (prepend x y.val)) (ih y.val _ n rest)

end Plan
end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Lazy
