import K30ChangeOpeningMessage
import PglEvaluation

/-! # DR-039. Native terminal rows and partials over the specification ring -/

set_option autoImplicit false
set_option maxRecDepth 16384
set_option maxHeartbeats 1500000
set_option synthInstance.maxSize 512

namespace ProtogaLattice.Akita.K30.Change.Wire.Opening.RingChecks

open Exec Exec.IVC Exec.IVC.Lane CompressedArgument AkitaTerminalCheck
open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Lib (eqAt)
attribute [local instance] Circuit.fact_nonSquare_v1
local instance : Fact (Nat.Prime NightstreamFPrime.Spec.fieldModulus) :=
  ⟨NightstreamFPrime.Spec.FieldPrime.fieldModulus_natPrime⟩
local instance : Algebra Zq E := inferInstanceAs (Algebra (ZMod Memory.fieldModulus) E)
local instance : Degree2 E := Fresh24.challengeDegreeTwo

noncomputable section

theorem ring_coeff (x : AkitaTerminalCheck.Ring) (i : Fin 64) :
    coeff (ring x) i.val = toZ (x.coeff i) := by
  rw [Opening.ring, coeff_ofCoeffs _ i.isLt, dite_eq_left i.isLt]
  rfl

theorem ring_toRq (x : AkitaTerminalCheck.Ring) : ring x = RqC.toRq x := by
  apply ext_coeff
  intro i lt
  let k : Fin 64 := ⟨i,lt⟩
  have h := congrFun (RqC.cf_toRq x) k
  rw [Math.Nega.cf_apply] at h
  exact (ring_coeff x k).trans h.symm

def bridge : AkitaTerminalCheck.Ring →+* Rq 64 := RqC.equivRq.toRingHom

theorem bridge_apply (x : AkitaTerminalCheck.Ring) : bridge x = ring x :=
  (ring_toRq x).symm

theorem recombine (r : Response) (inv : r.challenges 4 * r.lastInverse = 1)
    (x : Prefix) (rhs : AkitaTerminalCheck.Ring) :
    (∑ i : Fin 5, ring (r.challenges i) * ring (if h : i.val < 4 then x ⟨_,h⟩ else
      solve r.lastInverse (foldedPrefix r.challenges x) rhs)) = ring rhs := by
  simp only [← bridge_apply, ← map_mul, ← map_sum]
  apply congrArg bridge
  rw [Fin.sum_univ_castSucc]
  have e : (∑ i : Fin 4, r.challenges i.castSucc *
      (if h : i.castSucc.val < 4 then x ⟨_,h⟩ else solve r.lastInverse (foldedPrefix r.challenges x) rhs))
      = foldedPrefix r.challenges x := by
    apply Finset.sum_congr rfl
    intro i _
    rw [dite_eq_left (show i.castSucc.val < 4 from i.isLt)]
    rfl
  rw [e, dite_eq_right (by decide : ¬ (Fin.last 4).val < 4), AkitaTerminalCheck.solve, ← mul_assoc]
  change _ + r.challenges 4 * r.lastInverse * _ = _
  rw [inv, one_mul]
  abel


def partials (p : Prepared) (r : Response) (z : Z) (i : Fin 5) : Rq 64 :=
  ring (if h : i.val < 4 then r.ePrefix ⟨_,h⟩ else eLast p r z)

def state (pre : Predecessor) (A : AkitaTerminalCheck.Matrix) (r : Response) (z : Z)
    (i : Fin 5) (j : Fin 8) : Rq 64 :=
  ring (if h : i.val < 4 then pre.tPrefix ⟨_,h⟩ j else tLast pre A r z j)

def matrix (A : AkitaTerminalCheck.Matrix) :
    _root_.Matrix (Fin 8) (Fin 256 × Fin 1) (Rq 64) := fun i j => ring (A i j.1)

theorem inner (pre : Predecessor) (A : AkitaTerminalCheck.Matrix) (r : Response) (z : Z)
    (inv : r.challenges 4 * r.lastInverse = 1) :
    (matrix A).mulVec (fun j => ring (z j.1)) =
      ∑ i, ring (r.challenges i) • state pre A r z i := by
  funext j
  rw [Finset.sum_apply]
  simp only [Pi.smul_apply, smul_eq_mul, state, tLast]
  rw [recombine r inv (fun b => pre.tPrefix b j) (matVec A z j)]
  rw [_root_.Matrix.mulVec, dotProduct, Fintype.sum_prod_type]
  simp only [Fin.sum_univ_one, matrix, matVec, ← bridge_apply, map_sum, map_mul]

theorem position (p : Prepared) (r : Response) (z : Z)
    (inv : r.challenges 4 * r.lastInverse = 1) :
    (∑ i, ring (r.challenges i) * partials p r z i) =
      ∑ j, ring (p.position j) * ring (z j) := by
  rw [show (∑ i, ring (r.challenges i) * partials p r z i) = ring (eTarget p z) from
    recombine r inv r.ePrefix (eTarget p z)]
  simp only [eTarget, ← bridge_apply, map_sum, map_mul]

end

end ProtogaLattice.Akita.K30.Change.Wire.Opening.RingChecks

#audit_axioms ProtogaLattice.Akita.K30.Change.Wire.Opening.RingChecks.ring_coeff
#audit_axioms ProtogaLattice.Akita.K30.Change.Wire.Opening.RingChecks.ring_toRq
#audit_axioms ProtogaLattice.Akita.K30.Change.Wire.Opening.RingChecks.bridge
#audit_axioms ProtogaLattice.Akita.K30.Change.Wire.Opening.RingChecks.bridge_apply
#audit_axioms ProtogaLattice.Akita.K30.Change.Wire.Opening.RingChecks.recombine
#audit_axioms ProtogaLattice.Akita.K30.Change.Wire.Opening.RingChecks.partials
#audit_axioms ProtogaLattice.Akita.K30.Change.Wire.Opening.RingChecks.state
#audit_axioms ProtogaLattice.Akita.K30.Change.Wire.Opening.RingChecks.matrix
#audit_axioms ProtogaLattice.Akita.K30.Change.Wire.Opening.RingChecks.inner
#audit_axioms ProtogaLattice.Akita.K30.Change.Wire.Opening.RingChecks.position
