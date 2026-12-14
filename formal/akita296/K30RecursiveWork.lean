import K30Recursive

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 750000
set_option synthInstance.maxSize 512

namespace ProtogaLattice.Akita.K30.Recursive

open Protocols.IVC Exec Exec.IVC Exec.IVC.Lane AdaptiveFoldGame
attribute [local instance] Circuit.fact_nonSquare_v1 fieldAlgebra quadratic

section

open Walk.Core

variable (a : Application) (seed : List UInt8)
local notation "T" => LaneIVC.types (a.lane seed)

def measureLoop (solve : Walk.Solver T) : ℕ → Pending T → Walk.Result T × ℕ
  | _, .done e => (.inr e, 0)
  | 0, .fold .. => (.inr (.history []), 0)
  | k + 1, .fold i z0 zi ws f =>
    match solve f with
    | none => (.inl f, 1)
    | some o =>
      if check a seed f o then
        let next := (Pending.fold i z0 zi ws f).advance (scheme a seed) (a.relation seed) o
        let (result, calls) := measureLoop solve k next
        (result, calls + 1)
      else (.inl f, 1)

theorem measureLoop_spec (solve : Walk.Solver T) (k : ℕ) (p : Pending T) :
    (measureLoop a seed solve k p).1 = loop a seed solve k p ∧
    (measureLoop a seed solve k p).2 ≤ k := by
  induction k generalizing p with
  | zero => cases p <;> exact ⟨rfl, le_rfl⟩
  | succ k ih =>
    cases p with
    | done e => exact ⟨rfl, Nat.zero_le _⟩
    | fold i z0 zi ws f =>
      rw [measureLoop, loop]
      cases solve f with
      | none => exact ⟨rfl, Nat.succ_le_succ (Nat.zero_le _)⟩
      | some o =>
        by_cases valid : check a seed f o = true
        · simp only [valid, ite_true]
          have next := ih ((Pending.fold i z0 zi ws f).advance (scheme a seed) (a.relation seed) o)
          exact ⟨next.1, Nat.succ_le_succ next.2⟩
        · simp only [valid, Bool.false_eq_true, ite_false]
          exact ⟨trivial, Nat.succ_le_succ (Nat.zero_le _)⟩

end

noncomputable section

open Terminal (Family Parsing Coins)

variable (d : Deployment) {Msg Tape : Type} (parse : Parsing Msg)
  (p : Family d Msg Tape) (plan : Stage.Plan d Msg Tape)
  (s : Supply) (z : Tape) (t : Coins d Msg)

noncomputable def measured (c : Fin 3) :=
  let a := Stage.App d c
  let statement := (Terminal.header d (p s z) t c).statement (d.prior c + 1)
  let witnesses := (Terminal.W d parse s (p s z) t c, Terminal.w d parse s (p s z) t c)
  let start := Pending.startSplit (P := Unit) (Walk.Core.scheme a d.seed) (a.relation d.seed)
    (fun _ _ _ _ => witnesses) (statement.claim ())
  measureLoop a d.seed (Stage.solver d p plan s z t c) (d.prior c) start

theorem measured_spec (c : Fin 3) :
    (measured d parse p plan s z t c).1 =
      IVC.outcome d parse s (p s z) t (Stage.solver d p plan s z t) c ∧
    (measured d parse p plan s z t c).2 ≤ d.prior c := by
  unfold measured IVC.outcome Walk.run
  exact measureLoop_spec _ _ _ _ _

def Resources [Finite Msg] : Prop :=
  count d ≤ 189 ∧ ∀ s z, Terminal.Resources d parse s (p s z) ∧ ∀ t,
    (Stage.trace d (p s z) t).length ≤ queries ∧
    (∀ c, let run := measured d parse p plan s z t c
          let outcome := IVC.outcome d parse s (p s z) t (Stage.solver d p plan s z t) c
          let lane := (IVC.program d (p s z) t).lane c
          run.1 = outcome ∧ Walk.history lane run.1 = Walk.history lane outcome ∧
            run.2 ≤ d.prior c) ∧
    (∑ c, (measured d parse p plan s z t c).2) ≤ count d

theorem resources [Finite Msg] (bounded : ∀ s z, (p s z).QueryBound queries) :
    Resources d parse p plan := by
  refine ⟨limit d, fun s z => ⟨Terminal.resources d parse s (p s z) (bounded s z), fun t => ?_⟩⟩
  have spec := measured_spec d parse p plan s z t
  refine ⟨Stage.trace_length d _ t (bounded s z), fun c => ?_, Finset.sum_le_sum fun c _ => (spec c).2⟩
  exact ⟨(spec c).1, congrArg (Walk.history ((IVC.program d (p s z) t).lane c)) (spec c).1, (spec c).2⟩

end
end ProtogaLattice.Akita.K30.Recursive

#audit_axioms ProtogaLattice.Akita.K30.Recursive.measureLoop_spec
#audit_axioms ProtogaLattice.Akita.K30.Recursive.measured_spec
#audit_axioms ProtogaLattice.Akita.K30.Recursive.resources
