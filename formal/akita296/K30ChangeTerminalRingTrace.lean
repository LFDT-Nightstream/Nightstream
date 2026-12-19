import K30ChangeTerminalRingSlots

/-! # DR-039. Packed interpolation and trace evaluation of the five partials -/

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

open Fin.CommRing

private theorem halve (a : Fin Params.v1Modulus) :
    (a + a) * Fin.ofNat Params.v1Modulus 9223372036854775779 = a := by
  rw [← mul_two, mul_assoc, show (2 : Fin Params.v1Modulus) *
    Fin.ofNat Params.v1Modulus 9223372036854775779 = 1 by decide, mul_one]

theorem packed (w : ℕ → E) (i : Fin 16) :
    let p := packPsi (fun j => w j.val)
    psiSlot p i false = w i.val ∧ psiSlot p i true = w (16 + i.val) := by
  simp only [psiSlot, packPsi, RqC.coeff_ofFn, Bool.false_eq_true, ↓reduceIte,
    show i.val % 16 = i.val by omega, show i.val / 16 = 0 by omega,
    show (i.val + 16) % 16 = i.val by omega, show (i.val + 16) / 16 = 1 by omega,
    show (i.val + 32) % 16 = i.val by omega, show (i.val + 32) / 16 = 2 by omega,
    show (i.val + 48) % 16 = i.val by omega, show (i.val + 48) / 16 = 3 by omega,
    Nat.add_comm 16 i.val]
  generalize w i.val = a
  generalize w (i.val + 16) = b
  have l : a.im + b.im - (-a.im + b.im) = a.im + a.im := by abel
  have h : a.im + b.im + (-a.im + b.im) = b.im + b.im := by abel
  rw [l, h, halve, halve]
  exact ⟨rfl, rfl⟩

theorem functional (x : AkitaTerminalCheck.Ring) (w : ℕ → E) :
    innerEval x (packPsi (fun j => w j.val)) =
      packFunctional (m := 16) (by rfl) w (ring x) := by
  rw [packFunctional_apply, show 2 * 16 = 16 + 16 by rfl, Finset.sum_range_add,
    ← Fin.sum_univ_eq_sum_range, ← Fin.sum_univ_eq_sum_range, ← Finset.sum_add_distrib]
  refine Finset.sum_congr rfl fun i _ => ?_
  rw [(packed w i).1, (packed w i).2, psiSlot_low, psiSlot_high, mul_comm (w i.val),
    mul_comm (w (16 + i.val))]
  rfl

theorem extended (p : Prepared) (r : Response) (z : Z) (i : Fin 5) :
    ring (fullE p r z i) = partials p r z i := by
  refine Fin.lastCases ?_ (fun j => ?_) i
  · rw [fullE, Fin.lastCases_last, partials, dite_eq_right (by decide : ¬(Fin.last 4).val < 4)]
  · rw [fullE, Fin.lastCases_castSucc, partials, dite_eq_left (show j.castSucc.val < 4 from j.isLt)]
    rfl

def padded (rho : List E) := rho ++ List.replicate (16-rho.length) 0

def statement (pre : Predecessor) (A : AkitaTerminalCheck.Matrix) (r : Response) (z : Z)
    (rho : List E) (scale target : E) : TerminalStatement K30V29W29.terminal E :=
  Extract.TerminalStatement.ofPoint (m := 16) rfl (matrix A) (state pre A r z)
    ((padded rho).drop 13) (((padded rho).drop 5).take 8) ((padded rho).take 5) scale target

theorem accepts (pre : Predecessor) (A : AkitaTerminalCheck.Matrix) (p : Prepared) (r : Response)
    (z : Z) (rho : List E) (scale target : E) (cursor : AkitaOrdinaryChild.Cursor)
    (remaining : List UInt8) (prepared : prepare rho scale target cursor remaining = some p)
    (inv : r.challenges 4 * r.lastInverse = 1) (value : traceEval p r z = target) :
    (statement pre A r z rho scale target).Accepts (partials p r z)
      (fun i => ring (r.challenges i)) (fun j => ring (z j.1)) := by
  refine ⟨inner pre A r z inv, ?_, ?_⟩
  · refine (position p r z inv).trans ?_
    change _ = ∑ j : Fin 256, subfield (d := 64) (m := 16) rfl
      (eqAt (((padded rho).drop 5).take 8) j.val) *
      (∑ u : Fin 1, (64 : Rq 64) ^ u.val * ring (z j))
    refine Finset.sum_congr rfl fun j _ => ?_
    rw [Fin.sum_univ_one, Fin.val_zero, pow_zero, one_mul]
    unfold AkitaTerminalCheck.prepare at prepared
    obtain ⟨_, _, eq⟩ := Option.bind_eq_some_iff.mp prepared
    cases Option.some.inj eq
    dsimp only
    rw [embedding, lagrange_eq]
    rfl
  · refine Eq.trans ?_ value
    change scale * (∑ i : Fin 5, eqAt ((padded rho).drop 13) i.val *
      packFunctional (d := 64) (m := 16) rfl (eqAt ((padded rho).take 5)) (partials p r z i)) = _
    unfold AkitaTerminalCheck.prepare at prepared
    obtain ⟨_, _, eq⟩ := Option.bind_eq_some_iff.mp prepared
    cases Option.some.inj eq
    simp only [traceEval, lagrange_eq, padded, functional, extended]

end

end ProtogaLattice.Akita.K30.Change.Wire.Opening.RingChecks

#audit_axioms ProtogaLattice.Akita.K30.Change.Wire.Opening.RingChecks.packed
#audit_axioms ProtogaLattice.Akita.K30.Change.Wire.Opening.RingChecks.functional
#audit_axioms ProtogaLattice.Akita.K30.Change.Wire.Opening.RingChecks.extended
#audit_axioms ProtogaLattice.Akita.K30.Change.Wire.Opening.RingChecks.padded
#audit_axioms ProtogaLattice.Akita.K30.Change.Wire.Opening.RingChecks.statement
#audit_axioms ProtogaLattice.Akita.K30.Change.Wire.Opening.RingChecks.accepts
