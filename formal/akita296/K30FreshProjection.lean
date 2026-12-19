import K30FreshReporter

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 1000000
set_option synthInstance.maxSize 512

namespace ProtogaLattice.Akita.K30.Fresh

open Exec Exec.IVC Exec.IVC.AdaptiveFoldGame Math Relations Protocols Protocols.IVC
open scoped Matrix
attribute [local instance] Circuit.fact_nonSquare_v1

noncomputable section

namespace Arithmetic

open Classical
open scoped BigOperators

attribute [local instance] cubeOrder
attribute [local instance] pointSpace
attribute [local irreducible] Application.lane

namespace Lane

open ChangeLane

variable {Root Proof Link K : Type} {m : ℕ} [Field K] {r : Change.Programs}
    (D : Setup Root Proof Link K m) (b : Model r Root Proof Link (D.acc 0)) (c : Fin 4)

variable (s : Seed) (k : Fin 2) (t : Producer D b c s)

def localTurn : Local.Algorithm D :=
  Tree.observe (fun _ o => .done (((base D b c s).choose 2 k.val (admitted D b c s o)).map
    (Local.present D b c s))) t []

theorem local_bound {q : ℕ} (bound : t.Bounded q) :
    (localTurn D b c s k t).Bounded q :=
  Tree.observe_bound _ t bound (n := 0) (fun _ _ => .done _ _) []

variable (h : H Root Proof Link) (M : Randomness K m)

theorem local_log :
    Local.packetLog D (localTurn D b c s k t) h M = t.queries h (D.oracle M h) := by
  rw [Local.packetLog, localTurn, Tree.observe_log, Tree.queries, List.append_nil]

theorem local_output :
    Local.output D (localTurn D b c s k t) h M =
      ((experiment D b c s k t h M).producer.run h).map (Local.present D b c s) := by
  let x := trial D b c s t h M
  have result : (experiment D b c s k t h M).producer.run h =
      (base D b c s).choose 2 k.val (admitted D b c s (t.run h (D.oracle M h))) :=
    (finish_run x.producer (fun _ => x.choose 2 k.val) h).trans
      ((congrArg (x.choose 2 k.val) (original_output D b c s t h M)).trans
        (choose_eq D b c s k 2 M _ _))
  rw [result, Local.output, localTurn, Tree.observe_run]
  rfl

theorem observed_claim (f : Fold D b c s) (hit : reached D b c s k t h M f) :
    Local.output D (localTurn D b c s k t) h M = some (Local.present D b c s f) := by
  rw [local_output]
  exact congrArg (Option.map (Local.present D b c s)) ((trial D b c s t h M).reached_accepted
    2 k.val h f ((reached_iff D b c s k t h M f).mp hit)).2.1

theorem same_result [DecidableEq K] (f : Fold D b c s) :
    let p := Local.present D b c s f
    Local.extract D (b.pcs s c) (s, c) (key (app r s c) (List.ofFn s))
      (Local.packetLog D (localTurn D b c s k t) h M) p.image p.receipt =
    opener D b c s (t.queries h (D.oracle M h)) f := by
  rw [local_log]
  rfl

theorem misses [DecidableEq K] (bad : ∃ f, reached D b c s k t h M f ∧
    ¬ validOpening D b c s f (opener D b c s (t.queries h (D.oracle M h)) f)) :
    let P := b.pcs s c
    let A := key (app r s c) (List.ofFn s)
    Local.miss D P (s, c) A (localTurn D b c s k t) h M (Local.extract D P (s, c) A) := by
  obtain ⟨f, hit, failure⟩ := bad
  refine ⟨_, observed_claim D b c s k t h M f hit, Local.reached_accepts D b c s k t h M f hit,
    ?_⟩
  rw [same_result D b c s k t h M f]
  exact failure

end Lane

end Arithmetic

end
end ProtogaLattice.Akita.K30.Fresh

#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Lane.localTurn
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Lane.local_bound
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Lane.local_log
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Lane.local_output
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Lane.observed_claim
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Lane.same_result
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Lane.misses
