import RecursiveFoldV1
import ProtogaLattice.Proofs.Compression.Files.History
import ProtogaLattice.Proofs.History.Checkpoint.Recovery.Predecessor

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 1000000

namespace ProtogaLattice.Akita.K30.Walk

open Protocols.IVC Exec Exec.IVC Exec.IVC.Lane AdaptiveFoldGame
attribute [local instance] Circuit.fact_nonSquare_v1

abbrev Answer (T : Types) := T.RunningWitness × T.FreshWitness ⊕ T.Break
abbrev Solver (T : Types) := FoldClaim T → Option (Answer T)
abbrev Result (T : Types) := FoldClaim T ⊕ Extraction T

namespace Core

variable (a : Application) (seed : List UInt8)

local notation "T" => LaneIVC.types (a.lane seed)
local notation "S" => a.scheme seed
local notation "R" => a.relation seed

def check (f : FoldClaim T) : Answer T → Bool
  | .inl (W, w) => CheckpointPredecessor.checkOpening a seed f W w
  | .inr b => CheckpointKernelCheck.kernel a seed b

theorem check_iff (f : FoldClaim T) (o : Answer T) :
    check a seed f o = true ↔ f.Extracted R o := by
  cases o with
  | inl pair => exact CheckpointPredecessor.checkOpening_iff a seed f pair.1 pair.2
  | inr b => exact CheckpointKernelCheck.kernel_iff a seed b

def scheme := (a.lane seed).schemeWithEquality (RecursiveFold.equal (a.lane seed))

theorem scheme_eq : scheme a seed = S :=
  congrArg (a.lane seed).schemeWithEquality (Subsingleton.elim _ _)

def loop (solve : Solver T) : ℕ → Pending T → Result T
  | _, .done e => .inr e
  | 0, .fold .. => .inr (.history [])
  | k + 1, .fold i z0 zi ws f =>
    match solve f with
    | none => .inl f
    | some o =>
      if check a seed f o then
        loop solve k ((Pending.fold i z0 zi ws f).advance (scheme a seed) R o)
      else .inl f

def Correct (solve : Solver T) (depth : ℕ) (c : Claim T Unit) (walk : Solver T → Result T) : Prop :=
  (∃ e, walk solve = .inr e ∧ e.Valid S R c ∧ counterSafe (.done e)) ∨
  ∃ f, walk solve = .inl f ∧ f.folds < depth ∧ f.Accepted S R ∧
    (∀ o, solve f = some o → ¬ f.Extracted R o) ∧
    ∀ other : Solver T, (∀ g, f.folds < g.folds → other g = solve g) →
      other f = none → walk other = .inl f

theorem loop_correct (solve : Solver T) (c : Claim T Unit) (k depth : ℕ)
    (p : Pending T) (fuel : depth ≤ k) (good : p.Good S R depth c) (safe : counterSafe p) :
    Correct a seed solve depth c (fun other => loop a seed other k p) := by
  induction k generalizing p depth with
  | zero =>
    cases p with
    | done e => exact .inl ⟨e, rfl, good, safe⟩
    | fold i _ _ _ _ => exact False.elim (by have := good.1; have := good.2.1; omega)
  | succ k ih =>
    cases p with
    | done e => exact .inl ⟨e, rfl, good, safe⟩
    | fold i z0 zi ws f =>
      have hi := good.2.1
      have index := good.2.2.2.1
      have lt : f.folds < depth := index.trans_le hi
      have stopped (other : Solver T) (stop : other f = none) :
          loop a seed other (k + 1) (.fold i z0 zi ws f) = .inl f := by rw [loop, stop]
      cases response : solve f with
      | none =>
        exact .inr ⟨f, stopped solve response, lt, good.2.2.2.2.1,
          by intro o eq; rw [response] at eq; contradiction, fun other _ => stopped other⟩
      | some o =>
        by_cases valid : check a seed f o = true
        · have extracted := (check_iff a seed f o).mp valid
          have tight : (Pending.fold i z0 zi ws f).Good S R (f.folds + 1) c :=
            ⟨good.1, index.ge, good.2.2⟩
          have next := Pending.good_advance (ReachableTerminal.circuit a seed) (o := o) tight
            (by rintro _ _ _ _ _ eq; cases eq; exact extracted)
          have inRange := CompressedFileHistory.Counters.advance_safe a seed i z0 zi ws f o safe extracted
          have step (other : Solver T) (eq : other f = some o) :
              loop a seed other (k + 1) (.fold i z0 zi ws f) =
                loop a seed other k ((Pending.fold i z0 zi ws f).advance S R o) := by
            simp only [loop, eq, valid, ite_true, scheme_eq]
          rcases ih f.folds _ (by omega) next inRange with ⟨e, done, ok⟩ | ⟨g, failed, less, acc, miss, replay⟩
          · exact .inl ⟨e, (step solve response).trans done, ok⟩
          · exact .inr ⟨g, (step solve response).trans failed, less.trans lt, acc, miss,
              fun other agree stop => (step other ((agree f less).trans response)).trans
                (replay other agree stop)⟩
        · refine .inr ⟨f, ?_, lt, good.2.2.2.2.1, ?_, fun other _ => stopped other⟩
          · simp only [loop, response, valid, Bool.false_eq_true, ite_false]
          · intro o' eq
            cases Option.some.inj (response.symm.trans eq)
            exact mt (check_iff a seed f o).mpr valid

end Core
end ProtogaLattice.Akita.K30.Walk

#audit_axioms ProtogaLattice.Akita.K30.Walk.Answer
#audit_axioms ProtogaLattice.Akita.K30.Walk.Solver
#audit_axioms ProtogaLattice.Akita.K30.Walk.Result
#audit_axioms ProtogaLattice.Akita.K30.Walk.Core.check
#audit_axioms ProtogaLattice.Akita.K30.Walk.Core.scheme
#audit_axioms ProtogaLattice.Akita.K30.Walk.Core.loop
#audit_axioms ProtogaLattice.Akita.K30.Walk.Core.Correct
#audit_axioms ProtogaLattice.Akita.K30.Walk.Core.check_iff
#audit_axioms ProtogaLattice.Akita.K30.Walk.Core.scheme_eq
#audit_axioms ProtogaLattice.Akita.K30.Walk.Core.loop_correct
