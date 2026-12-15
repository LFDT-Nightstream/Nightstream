import K30FreshPath
import K30FreshTicketSampling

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

variable (s : Seed) (k : Fin 2) (p : Producer D b c s)
    (h : H Root Proof Link) (M : Randomness K m)

def trial :=
  run D b c s M (p.record D.decode feature h M)

def experiment := (trial D b c s p h M).experiment 2 k.val

theorem original_output :
    (trial D b c s p h M).producer.run h =
      admitted D b c s (p.run h (D.oracle M h)) := by
  let v := p.record D.decode feature h M
  exact (finish_run v (fun _ => admitted D b c s) h).trans
    (congrArg (admitted D b c s) (observed_run _ _ h))

theorem original_log [DecidableEq K] :
    (trial D b c s p h M).producer.queries h = D.log (p.queries h (D.oracle M h)) := by
  let v := p.record D.decode feature h M
  exact (finish_queries v (fun _ => admitted D b c s) h).trans
    ((observed_queries _ _ h).trans (D.transcript M p h))

theorem fixed_scheme (h' : H Root Proof Link) (N : Randomness K m) :
    (trial D b c s p h M).S h = (trial D b c s p h' N).S h' := rfl

theorem selection :
    let e := experiment D b c s k p h M
    e.select (e.producer.run h) =
      select D b c s k ((p.record D.decode feature h M).run h) := by
  let v := p.record D.decode feature h M
  let x := run D b c s M v
  have input : x.producer.run h = admitted D b c s (v.run h) :=
    finish_run v (fun _ => admitted D b c s) h
  have output : (x.experiment 2 k.val).producer.run h =
      (base D b c s).choose 2 k.val (admitted D b c s (v.run h)) :=
    (finish_run x.producer (fun _ => x.choose 2 k.val) h).trans
      ((congrArg (x.choose 2 k.val) input).trans (choose_eq D b c s k 2 M v _))
  exact congrArg (x.experiment 2 k.val).select output

private theorem transfer_rare {X Y R P : Type} (C : Test R P) (A : Key)
    (x : Program R P X) (y : Program R P Y) (f : X → Option (Request R P))
    (g : Y → Option (Request R P)) (a : Oracle R P) (eq : x.queries a = y.queries a)
    (sel : f (x.run a) = g (y.run a)) : rare C A x f a ↔ rare C A y g a := by
  simp only [rare, Fresh.Ticket.Rare, Fresh.Ticket.queried,
    NightstreamFPrime.Spec.RandomOracle.OracleComp.queries_thenQueries, Function.comp_apply, eq, sel]

theorem rare_iff :
    let e := experiment D b c s k p h M
    rare e.test (key e.app e.seed) e.producer e.select h ↔
      rare (scopedTest (PCS.test (b.pcs s c)) (s, c)) (key (app r s c) (List.ofFn s))
        (p.record D.decode feature h M) (select D b c s k) h := by
  let e := experiment D b c s k p h M
  have eq : e.producer.queries h = (p.record D.decode feature h M).queries h :=
    ((trial D b c s p h M).queries 2 k.val h).trans (finish_queries _ _ _)
  exact transfer_rare e.test (key e.app e.seed) e.producer _ e.select (select D b c s k) h eq
    (selection D b c s k p h M)

variable [Finite Root] [Finite Proof] [Finite Link] [Fintype K]

theorem rare_le {q : ℕ} (bounded : p.Bounded q) (budget : q + 16 ≤ 2 ^ 40) :
    (𝔼 a, 𝔼 N, let e := experiment D b c s k p a N
      if rare e.test (key e.app e.seed) e.producer e.select a then (1 : ℝ) else 0) ≤
        1 / 2 ^ 26 := by
  dsimp only
  simp_rw [rare_iff]
  have test := Sampling.rare_le (scopedTest (PCS.test (b.pcs s c)) (s, c))
    (key (app r s c) (List.ofFn s)) (select D b c s k) D.decode p bounded budget
  refine le_trans (le_of_eq ?_) test
  refine Finset.expect_congr (congrArg (@Finset.univ _) (Subsingleton.elim _ _)) fun _ _ => ?_
  exact Finset.expect_congr (congrArg (@Finset.univ _) (Subsingleton.elim _ _)) fun _ _ => rfl

end Lane

end Arithmetic

end
end ProtogaLattice.Akita.K30.Fresh

#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Lane.trial
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Lane.experiment
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Lane.original_output
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Lane.original_log
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Lane.fixed_scheme
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Lane.selection
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Lane.rare_iff
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Lane.rare_le
