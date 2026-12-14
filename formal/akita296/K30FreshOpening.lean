import K30FreshComplete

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
open scoped BigOperators
attribute [local instance] pointSpace

attribute [local irreducible] Application.lane

structure Experiment (Root Proof : Type) (B : Accumulator Root Proof) where
  test : Test Root Proof
  app : Application
  seed : List UInt8
  digest : Digest B test app seed
  read : Decoder B test app seed
  producer : Program Root Proof (Option (Claim B test app seed))

namespace Experiment

variable {Root Proof : Type} {B : Accumulator Root Proof} (e : Experiment Root Proof B)

abbrev Fold := Claim B e.test e.app e.seed

def select (out : Option e.Fold) : Option (Request Root Proof) :=
  out.map (request B e.test e.app e.seed)

def old (f : e.Fold) : FoldClaim (e.app.lane e.seed).types :=
  original B e.test e.app e.seed f

def recover (log : List (Point Root Proof)) (f : e.Fold) : Unmix.Vector :=
  opener e.test (key e.app e.seed) log (target e.app e.seed f.fresh) f.proof.2.1

def correct (f : e.Fold) (v : Unmix.Vector) : Prop :=
  Raw.ShortFresh e.app e.seed (Raw.input e.app e.seed (e.old f)).pre v

def reached (h : Oracle Root Proof) (f : e.Fold) : Prop :=
  e.producer.run h = some f ∧ accepted B e.test e.app e.seed e.digest e.read f h

def failure (h : Oracle Root Proof) : Prop :=
  ∃ f, e.reached h f ∧ ¬ e.correct f (e.recover (e.producer.queries h) f)

def updateReport (h : Oracle Root Proof) : Option (Update B) :=
  (e.producer.run h).map (updateOf B e.test e.app e.seed)

def badUpdate (h : Oracle Root Proof) : Prop :=
  ∃ u, e.updateReport h = some u ∧ invalid B h u

def duplicate := reported e.test (key e.app e.seed) e.producer e.select
  (ambiguous e.test (key e.app e.seed))

def conflict := reported e.test (key e.app e.seed) e.producer e.select
  (inconsistent e.test (key e.app e.seed))

theorem reduction (h : Oracle Root Proof) (fail : e.failure h) :
    e.badUpdate h ∨ missing e.test (key e.app e.seed) e.producer e.select h := by
  obtain ⟨f, ⟨out, ok⟩, miss⟩ := fail
  obtain ⟨_, adm, step⟩ := accepted_split _ _ _ _ _ _ _ _ ok
  rcases step with bad | ⟨_, hit⟩
  · left
    refine ⟨_, ?_, bad⟩
    rw [updateReport, out]
    rfl
  · right
    refine ⟨target e.app e.seed f.fresh, f.proof.2.1, ?_, adm, hit, miss⟩
    rw [select, out]
    rfl

theorem opening_pair (h : Oracle Root Proof) (f : e.Fold) (ok : e.reached h f)
    (outside : ¬ e.failure h) :
    let i := Raw.input e.app e.seed (e.old f)
    let v := e.recover (e.producer.queries h) f
    Raw.ShortFresh e.app e.seed i.pre v ∧
      Raw.Good e.app e.seed i.pre (Raw.fromFresh e.app e.seed i v) := by
  have short : e.correct f (e.recover (e.producer.queries h) f) :=
    Classical.byContradiction fun bad => outside ⟨f, ok, bad⟩
  have oldOk := (accepted_split _ _ _ _ _ _ _ _ ok.2).1
  exact ⟨short, Raw.good_fromFresh e.app e.seed _ _ (Raw.ready_of_accepted _ _ _ oldOk) short⟩

variable [Finite Root] [Finite Proof]

theorem failure_le {q : ℕ} (bounded : e.producer.QueryBound q) (budget : q + 16 ≤ 2 ^ 40) :
    chance e.failure ≤ chance e.badUpdate +
      (1 / 2 ^ 26 + (chance e.duplicate + chance e.conflict)) := by
  refine (chance_mono e.reduction).trans ((chance_union _ _).trans ?_)
  exact add_le_add le_rfl (missing_le _ _ _ _ bounded budget)

end Experiment

variable {Root Proof Ω : Type} {B : Accumulator Root Proof}
  [Finite Root] [Finite Proof] [Fintype Ω]

def joint (family : Ω → Experiment Root Proof B)
    (event : Experiment Root Proof B → Oracle Root Proof → Prop) : ℝ :=
  𝔼 ω, chance (event (family ω))

variable [Nonempty Ω] (family : Ω → Experiment Root Proof B)

theorem joint_le {q : ℕ} (bounded : ∀ ω, (family ω).producer.QueryBound q)
    (budget : q + 16 ≤ 2 ^ 40) :
    joint family Experiment.failure ≤ joint family Experiment.badUpdate +
      (1 / 2 ^ 26 + (joint family Experiment.duplicate + joint family Experiment.conflict)) := by
  have h := Finset.expect_le_expect (s := Finset.univ)
    fun ω _ => (family ω).failure_le (bounded ω) budget
  simp only [Finset.expect_add_distrib, Fintype.expect_const] at h
  exact h

theorem opening_bound {q : ℕ} (bounded : ∀ ω, (family ω).producer.QueryBound q)
    (budget : q + 16 ≤ 2 ^ 40) (updates : joint family Experiment.badUpdate ≤ 1 / 2 ^ 22)
    (unique : joint family Experiment.duplicate ≤ 1 / 2 ^ 22)
    (linear : joint family Experiment.conflict ≤ 1 / 2 ^ 22) :
    joint family Experiment.failure ≤ 49 / 2 ^ 26 ∧
      joint family Experiment.failure < 1 / 2 ^ 20 := by
  have h := (joint_le family bounded budget).trans
    (add_le_add updates (add_le_add le_rfl (add_le_add unique linear)))
  exact ⟨h.trans (by norm_num), h.trans_lt (by norm_num)⟩

theorem direct_opening_bound (runs : Ω → Experiment Root Proof (direct Root Proof))
    {q : ℕ} (bounded : ∀ ω, (runs ω).producer.QueryBound q)
    (budget : q + 16 ≤ 2 ^ 40) (unique : joint runs Experiment.duplicate ≤ 1 / 2 ^ 22)
    (linear : joint runs Experiment.conflict ≤ 1 / 2 ^ 22) :
    joint runs Experiment.failure ≤ 33 / 2 ^ 26 ∧
      joint runs Experiment.failure < 1 / 2 ^ 20 := by
  have safe : joint runs Experiment.badUpdate = 0 := by
    simp only [joint, chance, Experiment.badUpdate, direct_valid, and_false, exists_false,
      ite_false, Fintype.expect_const]
  have h := (joint_le runs bounded budget).trans
    (add_le_add safe.le (add_le_add le_rfl (add_le_add unique linear)))
  exact ⟨h.trans (by norm_num), h.trans_lt (by norm_num)⟩

end
end ProtogaLattice.Akita.K30.Fresh

#audit_axioms ProtogaLattice.Akita.K30.Fresh.Experiment
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Experiment.select
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Experiment.old
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Experiment.recover
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Experiment.correct
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Experiment.reached
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Experiment.failure
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Experiment.updateReport
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Experiment.badUpdate
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Experiment.duplicate
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Experiment.conflict
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Experiment.reduction
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Experiment.opening_pair
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Experiment.failure_le
#audit_axioms ProtogaLattice.Akita.K30.Fresh.joint
#audit_axioms ProtogaLattice.Akita.K30.Fresh.joint_le
#audit_axioms ProtogaLattice.Akita.K30.Fresh.opening_bound
#audit_axioms ProtogaLattice.Akita.K30.Fresh.direct_opening_bound
