import K30ChangeSampler

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 850000
set_option synthInstance.maxSize 512

namespace ProtogaLattice.Akita.K30.Change.Fold

open Exec Exec.IVC Exec.IVC.Lane Protocols.IVC
open NightstreamFPrime.Spec.Compression.Akita.Extract (Reader)
open scoped BigOperators
attribute [local instance] Circuit.fact_nonSquare_v1 fieldAlgebra quadratic

noncomputable section

variable (r : Programs) {X Msg Tape Coin : Type} (parse : Reader Msg) (guard : Filter r X)
  (p : Producer r X Msg Tape) (P : Extractors r Msg Tape Coin) (x : Plan P)
  (c : Fin 4) (k : Fin 2) (u : P.Code c)

def Failed (a : Seed) (claim : Option (FoldClaim (LaneTypes r c a)))
    (solve : K30.Walk.Solver (LaneTypes r c a)) : Prop :=
  let D := r.deploy a
  let A := D.app c
  ∃ f, claim = some f ∧ f.Accepted (A.scheme D.seed) (A.relation D.seed) ∧
    ∀ w, solve f = some w → ¬ f.Extracted (A.relation D.seed) w

def trial (d : Draw Coin) (coin : Coin) : Trial r Msg Tape := fun a s z t =>
  Failed r c a (request r parse guard p P x d a s z t c k) (call r p P a s z t c u coin)

def failureAt (i : Slot) (d : Draw Coin) : Trial r Msg Tape :=
  trial r parse guard p P x i.1 i.2 (x i.1 i.2) d (d i)

variable [Finite Msg] [Fintype Tape] [Fintype Coin]

def risk : ℝ := 𝔼 d, 𝔼 coin, mean r (trial r parse guard p P x c k u d coin)

/-- HyperNova Assumption 1 (ePrint 2023/573, pp. 15–16, 22), instantiated at
one reached fold. The program is selected before the seed and fresh draw. -/
def Knowledge (ε : ℝ) : Prop :=
  ∀ y : Plan P, ∀ j l, ∃ code, risk r parse guard p P y j l code ≤ ε

theorem risk_congr (y : Plan P) (same : ∀ j, k < j → x c j = y c j) :
    risk r parse guard p P x c k u = risk r parse guard p P y c k u := by
  unfold risk
  refine Finset.expect_congr rfl fun d _ => Finset.expect_congr rfl fun coin _ => ?_
  apply congrArg (mean r)
  funext a s z t
  unfold trial
  rw [request_congr r parse guard p P x d a s z t c y d k same (fun _ _ => rfl)]

theorem fresh_risk [Nonempty Coin] (i : Slot) :
    (𝔼 d, mean r (failureAt r parse guard p P x i d)) =
      risk r parse guard p P x i.1 i.2 (x i.1 i.2) := by
  obtain ⟨j,l⟩ := i
  rw [Families.resample (j,l)]
  refine Finset.expect_congr rfl fun d _ => Finset.expect_congr rfl fun coin _ => ?_
  apply congrArg (mean r)
  funext a s z t
  simp only [failureAt, trial, request_update, Function.update_self]

def anyFailure (d : Draw Coin) : Trial r Msg Tape :=
  fun a s z t => ∃ i, failureAt r parse guard p P x i d a s z t

theorem select [Nonempty Coin] {ε : ℝ} (knowledge : Knowledge r parse guard p P ε) :
    ∃ y : Plan P, (𝔼 d, mean r (anyFailure r parse guard p P y d)) ≤ 8 * ε := by
  obtain ⟨y, each⟩ := Stage.assembleFor (ι := Fin 4) (fun _ => 2) (fun _ => by decide)
    P.Code P.idle (fun h i j code => risk r parse guard p P h i j code ≤ ε)
    (fun h v i j code eq => by rw [risk_congr r parse guard p P h i j code v eq]) knowledge
  refine ⟨y, (Finset.expect_le_expect fun d _ =>
    mean_any r (fun i => failureAt r parse guard p P y i d)).trans ?_⟩
  rw [Finset.expect_sum_comm]
  refine (Finset.sum_le_sum fun i _ =>
    (fresh_risk r parse guard p P y i).trans_le (each i.1 i.2)).trans ?_
  norm_num [Slot, Finset.sum_const, nsmul_eq_mul]

end
end ProtogaLattice.Akita.K30.Change.Fold

#audit_axioms ProtogaLattice.Akita.K30.Change.Fold.Failed
#audit_axioms ProtogaLattice.Akita.K30.Change.Fold.trial
#audit_axioms ProtogaLattice.Akita.K30.Change.Fold.risk
#audit_axioms ProtogaLattice.Akita.K30.Change.Fold.Knowledge
#audit_axioms ProtogaLattice.Akita.K30.Change.Fold.risk_congr
#audit_axioms ProtogaLattice.Akita.K30.Change.Fold.fresh_risk
#audit_axioms ProtogaLattice.Akita.K30.Change.Fold.select
