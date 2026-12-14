import K30FreshTrace
import K30WalkCore

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 1000000
set_option synthInstance.maxSize 512

namespace ProtogaLattice.Akita.K30.Fresh

open Exec Exec.IVC Exec.IVC.AdaptiveFoldGame Math Relations Protocols Protocols.IVC
open scoped Matrix
attribute [local instance] Circuit.fact_nonSquare_v1

noncomputable section

open Classical

namespace Route

variable {T : Types} (S : Scheme T) (R : Relations T)

structure Terminal (T : Types) where
  steps : ℕ
  z0 : T.State
  zn : T.State
  running : T.Running
  fresh : T.Fresh
  W : T.RunningWitness
  w : T.FreshWitness

variable (t : Terminal T)

def claim : Protocols.IVC.Claim T Unit :=
  ⟨t.steps, t.z0, t.zn, some ⟨t.running, t.fresh, (R.read t.w).1.proof, ()⟩⟩

def valid : Prop :=
  0 < t.steps ∧ S.out t.fresh = S.hash ⟨S.key, t.steps, t.z0, t.zn, t.running⟩ ∧
    R.running (t.steps - 1) t.running t.W ∧ R.fresh t.fresh t.w

def start : Pending T :=
  Pending.startSplit S R (fun _ _ _ _ => (t.W, t.w)) (claim R t)

theorem initial {n : ℕ} (sound : S.CircuitSound R) (ok : valid S R t) (cap : t.steps ≤ n + 1) :
    (start S R t).Good S R n (claim R t) :=
  Pending.good_startSplit sound (ext := fun _ _ _ _ => (t.W, t.w)) ok cap

variable (later : Walk.Solver T) (k : ℕ)

def seek (check : FoldClaim T → Walk.Answer T → Prop) : ℕ → Pending T → Option (FoldClaim T)
  | 0, _ => none
  | _ + 1, .done _ => none
  | n + 1, .fold i z0 zi ws f =>
    if f.folds = k then some f else
    if k < f.folds then
      match later f with
      | none => none
      | some o => if check f o then
          seek check n ((Pending.fold i z0 zi ws f).advance S R o) else none
    else none

def checked := seek S R later k (fun f o => f.Extracted R o)
def predicted := seek S R later k (fun _ _ => True)

theorem selected (S' : Scheme T) (R' : Relations T)
    (same : ∀ p o, Pending.advance S R p o = Pending.advance S' R' p o)
    (sound : S.CircuitSound R) (n : ℕ) (p : Pending T) (f : FoldClaim T)
    (good : p.Good S R n (claim R t)) (hit : checked S R later k n p = some f) :
    predicted S' R' later k n p = some f ∧ f.folds = k ∧ f.Accepted S R := by
  unfold checked at hit
  unfold predicted
  induction n generalizing p with
  | zero => simp only [seek, reduceCtorEq] at hit
  | succ n ih =>
    cases p with
    | done => simp only [seek, reduceCtorEq] at hit
    | fold i z0 zi ws g =>
      rw [seek] at hit ⊢
      by_cases atK : g.folds = k
      · rw [ite_eq_left atK] at hit ⊢
        exact ⟨hit, Option.some.inj hit ▸ atK, Option.some.inj hit ▸ good.2.2.2.2.1⟩
      rw [ite_eq_right atK] at hit ⊢
      split at hit
      · rename_i older
        rw [ite_eq_left older]
        cases eq : later g with
        | none => simp only [eq, reduceCtorEq] at hit
        | some o =>
          simp only [eq] at hit
          split at hit
          · rename_i extracted
            have next := Pending.good_advance sound (o := o) good
              (by rintro _ _ _ _ _ e; cases e; exact extracted)
            have found := ih _ next hit
            simp only [ite_true, ← same]
            exact found
          · contradiction
      · contradiction

theorem later_only (other : Walk.Solver T)
    (agree : ∀ g, k < g.folds → other g = later g) (n : ℕ) (p : Pending T)
    (check : FoldClaim T → Walk.Answer T → Prop) :
    seek S R other k check n p = seek S R later k check n p := by
  induction n generalizing p with
  | zero => rfl
  | succ n ih =>
    cases p with
    | done => rfl
    | fold i z0 zi ws g =>
      rw [seek, seek]
      by_cases before : k < g.folds
      · simp only [ite_eq_left before, agree g before, ih]
      · rw [ite_eq_right before, ite_eq_right before]

end Route

end
end ProtogaLattice.Akita.K30.Fresh

#audit_axioms ProtogaLattice.Akita.K30.Fresh.Route.Terminal
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Route.claim
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Route.valid
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Route.start
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Route.initial
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Route.seek
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Route.checked
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Route.predicted
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Route.selected
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Route.later_only
