import ProtogaLattice.Proofs.History.Checkpoint.Ideal.PairMeter

/-! # A retry consumes one coin and leaves fewer requests on every continuation -/

namespace ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Lazy
open AdaptiveFoldGame HistoryAdaptiveFork.ChosenFile CheckpointFullOutput Finset Fintype
open scoped BigOperators

inductive Demand (C S α : Type) : ℕ → Type
  | pure {n} (x : α) : Demand C S α n
  | ask {n} (x : S) (next : S → Demand C S α n) : Demand C S α n
  | read {n} (next : C → Demand C S α n) : Demand C S α (n+1)

namespace Demand
variable {C S α β : Type} {n : ℕ}

def supply : {m : ℕ} → Demand C S α m → Retry.Tape C m → Plan S α
  | _,.pure x,_ => .pure x
  | _,.ask x next,t => .ask x fun y => supply (next y) t
  | _+1,.read next,(c,t) => .retry fun _ => supply (next c) t

def map (f : α → β) : {m : ℕ} → Demand C S α m → Demand C S β m
  | _,.pure x => .pure (f x)
  | _,.ask x next => .ask x fun y => map f (next y)
  | _,.read next => .read fun c => map f (next c)

def thenDo (p : RoK.OracleComp S S α) (f : α → Demand C S β n) : Demand C S β n :=
  match p with
  | .pure a => f a
  | .query x next => .ask x fun y => thenDo (next y) f

theorem supply_map (f : α → β) (p : Demand C S α n) (t : Retry.Tape C n) :
    (p.map f).supply t = (p.supply t).map f := by
  induction p with
  | pure => rfl
  | ask x next ih => exact congrArg (Plan.ask x) (funext fun y => ih y t)
  | read next ih =>
    obtain ⟨c,t⟩ := t
    exact congrArg Plan.retry (funext fun _ => ih c t)

theorem supply_then (p : RoK.OracleComp S S α) (f : α → Demand C S β n) (t : Retry.Tape C n) :
    (thenDo p f).supply t = Plan.thenDo p (fun a => (f a).supply t) := by
  induction p with
  | pure => rfl
  | query x next ih => exact congrArg (Plan.ask x) (funext ih)

open CheckpointPermutation CheckpointPairOracle CheckpointBlockSampling

def probes (decode : C → α) (probe : α → Calls (Option β)) :
    (m : ℕ) → Demand C Block (Option β) m
  | 0 => .pure none
  | m+1 => .read fun c => thenDo (probe (decode c)) fun
      | some v => .pure (some v)
      | none => probes decode probe m

theorem supply_probes {D : Type} (convert : C → D) (decode : D → α)
    (probe : α → Calls (Option β)) (m : ℕ) (t : Retry.Tape C m) :
    (probes (decode ∘ convert) probe m).supply t =
      Plan.probes decode probe m (mapTape convert m t) := by
  induction m with
  | zero => rfl
  | succ m ih =>
    obtain ⟨c,t⟩ := t
    erw [probes,supply,mapTape,Plan.probes.eq_def]
    apply congrArg Plan.retry
    funext u
    rw [supply_then]
    apply congrArg (Plan.thenDo _)
    funext v
    cases v with
    | none => exact ih t
    | some => rfl

theorem cast_tape {D : Type} (eq : C = D) (m : ℕ) (t : Retry.Tape C m) :
    mapTape (Equiv.cast eq) m t = Equiv.cast (congrArg (fun X => Retry.Tape X m) eq) t := by
  subst D
  induction m with
  | zero => rfl
  | succ m ih =>
    obtain ⟨c,t⟩ := t
    exact congrArg (Prod.mk c) (ih t)

end Demand
end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Lazy
