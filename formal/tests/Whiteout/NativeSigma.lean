import tests.Whiteout.NativeBase

/-! # Three-response extraction with extension-ring quadratic outputs -/

namespace Whiteout.Native

open ProtogaLattice.Exec ProtogaLattice.Exec.IVC.Lane CompressedArgument
open ProtogaLattice.Math FiatShamir
attribute [local instance] Circuit.fact_nonSquare_v1 baseModule
local notation "Q" => ProtogaLattice.Params.v1Modulus
noncomputable section

structure System (V T : Type) [AddCommGroup V] [Module ChallengeRing V]
    [AddCommGroup T] [Module ChallengeRing T] where
  matrix : V →ₗ[ChallengeRing] T
  target : T
  blind : V →ₗ[ChallengeRing] ExtRing
  form : (ChallengeRing × V) →ₗ[ChallengeRing] (ChallengeRing × V) →ₗ[ChallengeRing] ExtRing

structure First (T : Type) where
  image : T
  e0 : ExtRing
  e1 : ExtRing
  e2 : ExtRing

variable {V T : Type} [AddCommGroup V] [Module ChallengeRing V]
  [AddCommGroup T] [Module ChallengeRing T]
  (p : System V T) (b : Sigma.Bounds ChallengeRing V)

def evaluate (a : First T) (c : ChallengeRing) : ExtRing :=
  a.e0 + c • a.e1 + c^2 • a.e2

def Equations (a : First T) (c : ChallengeRing) (z : V) : Prop :=
  p.matrix z = a.image + c • p.target ∧
  p.form (c,z) (c,z) + p.blind z = evaluate a c ∧ Nega.cf E 64 a.e2 0 = 0

def Accepted (a : First T) (c : ChallengeRing) (z : V) : Prop :=
  Equations p a c z ∧ b.admissible c ∧ b.size z ≤ b.H

def Binding : Prop :=
  ∀ x, p.matrix x = 0 → b.size x ≤ 4 * b.G * b.H → x = 0

private def relation (i : Fin 2) : Sigma.Relation ChallengeRing V T where
  matrix := p.matrix
  target := p.target
  blind := (project i).comp p.blind
  form := p.form.compr₂ (project i)
  zeroConstant x := Nega.cf (ZMod Q) 64 x 0 = 0

private def firstCoord (a : First T) (i : Fin 2) : Sigma.First ChallengeRing T :=
  ⟨a.image, project i a.e0, project i a.e1, project i a.e2⟩

private theorem accepted_project {a : First T} {c : ChallengeRing} {x : V}
    (h : Accepted p b a c x) (i : Fin 2) :
    Sigma.Accepted (relation p i) b (firstCoord a i) c x := by
  refine ⟨⟨h.1.1, ?_, ?_⟩, h.2⟩
  · simpa only [relation, firstCoord, LinearMap.comp_apply, LinearMap.compr₂_apply,
      Sigma.evaluate, evaluate, map_add, map_smul, smul_eq_mul] using
      congrArg (project i) h.1.2.1
  · change Nega.cf (ZMod Q) 64 (project i a.e2) 0 = 0
    rw [cf_project, h.1.2.2, map_zero, Pi.zero_apply]

theorem extract {c d e : ChallengeRing} {x y z : V} {a : First T}
    (hc : Accepted p b a c x) (hd : Accepted p b a d y) (he : Accepted p b a e z)
    (cd : IsUnit (c-d)) (ce : IsUnit (c-e)) (de : IsUnit (d-e))
    (binding : Binding p b) :
    ∃ s, p.matrix s = p.target ∧ p.form (1,s) (1,s) = a.e2 ∧
      Nega.cf E 64 (p.form (1,s) (1,s)) 0 = 0 ∧ (c-d) • s = x-y ∧
      b.size ((c-d) • s) ≤ 2 * b.H := by
  have coord (i : Fin 2) := Sigma.extract (relation p i) b
    (accepted_project p b hc i) (accepted_project p b hd i) (accepted_project p b he i)
    cd ce de binding
  obtain ⟨s, valid, _, diff, size⟩ := coord 0
  have quad : p.form (1,s) (1,s) = a.e2 := by
    apply project_ext
    intro i
    obtain ⟨t, _, eq, other, _⟩ := coord i
    have same : s = t := cd.smul_left_cancel.mp (diff.trans other.symm)
    rw [same]
    exact eq
  exact ⟨s, valid.1, quad, by rw [quad, hc.1.2.2], diff, size⟩

end
end Whiteout.Native
