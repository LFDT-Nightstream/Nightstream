import K30FreshReduction

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 1000000
set_option synthInstance.maxSize 512

namespace ProtogaLattice.Akita.K30.Fresh

open Exec Exec.IVC Exec.IVC.AdaptiveFoldGame Math Relations Protocols Protocols.IVC
open scoped Matrix
attribute [local instance] Circuit.fact_nonSquare_v1

noncomputable section

namespace ChangeLane

open Classical
open scoped BigOperators

variable {Root Proof Link Ω Out : Type} {r : Change.Programs}
  {B : Accumulator (PCS.Tag Root Link) (Proof × Proof)}

section
attribute [local irreducible] Application.lane

structure Model (r : Change.Programs) (Root Proof Link : Type)
    (B : Accumulator (PCS.Tag Root Link) (Proof × Proof)) where
  pcs : Seed → Fin 4 → PCS.Commitment Root Proof Link
  digest : ∀ s c, Digest B (scopedTest (PCS.test (pcs s c)) (s, c)) (app r s c) (List.ofFn s)
  decode : ∀ s c, Decoder B (scopedTest (PCS.test (pcs s c)) (s, c)) (app r s c) (List.ofFn s)

end

def Model.register (b : Model r Root Proof Link B) :
    Registration r (PCS.Roots Root Link) (Proof × Proof) B :=
  ⟨fun s c => PCS.test (b.pcs s c), b.digest, b.decode⟩

abbrev Prover (Root Proof Link Ω Out : Type) :=
  Producer (PCS.Roots Root Link) (Proof × Proof) Ω Out

variable (b : Model r Root Proof Link B) (p : Prover Root Proof Link Ω Out)
  (c : Fin 4) (pick : Select b.register Ω Out c) (k : Fin 2)
  [Finite Root] [Finite Proof] [Finite Link] [Fintype Ω]

def openingRisk : ℝ := risk (family b.register p c pick) 2 k.val

def accumulatorRisk : ℝ :=
  joint (selectFamily (family b.register p c pick) 2 k.val) Experiment.badUpdate

def pointRisk : ℝ := PCS.advantage (family b.register p c pick) (fun w => b.pcs w.1 c)
  2 k.val PCS.doubleAnswer

def interpolationRisk : ℝ := PCS.advantage (family b.register p c pick) (fun w => b.pcs w.1 c)
  2 k.val PCS.interpolation

def linearRisk : ℝ := PCS.advantage (family b.register p c pick) (fun w => b.pcs w.1 c)
  2 k.val PCS.mapConflict

variable [Nonempty Ω]

theorem reduction {q : ℕ} (bounded : ∀ s ω, (p s ω).QueryBound q) (budget : q + 16 ≤ 2 ^ 40) :
    openingRisk b p c pick k ≤ accumulatorRisk b p c pick k +
      (1 / 2 ^ 26 + (pointRisk b p c pick k + (interpolationRisk b p c pick k +
        linearRisk b p c pick k))) :=
  PCS.losses (family b.register p c pick) (fun w => b.pcs w.1 c) 2 k.val (fun w => (w.1, c))
    (fun _ => rfl) (fun w => finish_bound _ _ (bounded w.1 w.2)) budget

theorem deferred_bound (static : DeferredUpdate B)
    {q : ℕ} (bounded : ∀ s ω, (p s ω).QueryBound q) (budget : q + 16 ≤ 2 ^ 40)
    (acc : accumulatorRisk b p c pick k ≤ 1 / 2 ^ 23)
    (point : pointRisk b p c pick k ≤ 1 / 2 ^ 23)
    (interp : interpolationRisk b p c pick k ≤ 1 / 2 ^ 23)
    (linear : linearRisk b p c pick k ≤ 1 / 2 ^ 23) :
    (∀ w h h', (family b.register p c pick w).S h = (family b.register p c pick w).S h') ∧
      openingRisk b p c pick k ≤ 33 / 2 ^ 26 ∧ openingRisk b p c pick k < 1 / 2 ^ 20 := by
  have h := (reduction b p c pick k bounded budget).trans
    (add_le_add acc (add_le_add le_rfl (add_le_add point (add_le_add interp linear))))
  exact ⟨fun _ h h' => deferred_scheme B _ _ _ _ static h h',
    h.trans (by norm_num), h.trans_lt (by norm_num)⟩

theorem direct_bound (model : Model r Root Proof Link (direct (PCS.Tag Root Link) (Proof × Proof)))
    (producer : Prover Root Proof Link Ω Out) (lane : Fin 4)
    (choose : Select model.register Ω Out lane) (index : Fin 2)
    {q : ℕ} (bounded : ∀ s ω, (producer s ω).QueryBound q) (budget : q + 16 ≤ 2 ^ 40)
    (point : pointRisk model producer lane choose index ≤ 1 / 2 ^ 23)
    (interp : interpolationRisk model producer lane choose index ≤ 1 / 2 ^ 23)
    (linear : linearRisk model producer lane choose index ≤ 1 / 2 ^ 23) :
    openingRisk model producer lane choose index ≤ 25 / 2 ^ 26 ∧
      openingRisk model producer lane choose index < 1 / 2 ^ 20 := by
  have zero : accumulatorRisk model producer lane choose index = 0 := by
    simp only [accumulatorRisk, joint, chance, Experiment.badUpdate, direct_valid,
      and_false, exists_false, ite_false, Fintype.expect_const]
  have h := (reduction model producer lane choose index bounded budget).trans
    (add_le_add zero.le (add_le_add le_rfl (add_le_add point (add_le_add interp linear))))
  exact ⟨h.trans (by norm_num), h.trans_lt (by norm_num)⟩

end ChangeLane

end
end ProtogaLattice.Akita.K30.Fresh

#audit_axioms ProtogaLattice.Akita.K30.Fresh.ChangeLane.Model
#audit_axioms ProtogaLattice.Akita.K30.Fresh.ChangeLane.Model.register
#audit_axioms ProtogaLattice.Akita.K30.Fresh.ChangeLane.openingRisk
#audit_axioms ProtogaLattice.Akita.K30.Fresh.ChangeLane.accumulatorRisk
#audit_axioms ProtogaLattice.Akita.K30.Fresh.ChangeLane.pointRisk
#audit_axioms ProtogaLattice.Akita.K30.Fresh.ChangeLane.interpolationRisk
#audit_axioms ProtogaLattice.Akita.K30.Fresh.ChangeLane.linearRisk
#audit_axioms ProtogaLattice.Akita.K30.Fresh.ChangeLane.reduction
#audit_axioms ProtogaLattice.Akita.K30.Fresh.ChangeLane.deferred_bound
#audit_axioms ProtogaLattice.Akita.K30.Fresh.ChangeLane.direct_bound
