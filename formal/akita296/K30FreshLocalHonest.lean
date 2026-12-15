import K30FreshLocalBound
import K30FreshTable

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

attribute [local instance] cubeOrder pointSpace

attribute [local irreducible] Fresh.honest Fresh.encode

namespace Local

open Lane

variable {Root Proof Link K : Type} {m : ℕ} [Field K] (D : Setup Root Proof Link K m)

variable (P : Pcs Root Proof Link) (id : Scope) (A : Key) (v : Unmix.Vector)
    (prior : Curve.State K m)

def batch (r : Slip Root Proof Link) :=
  Curve.batch (keys (A *ᵥ v) r) (keys_length (A *ᵥ v) r)

def lookup (r : Slip Root Proof Link) (j : Fin (32 * m + 1)) : Wire K m :=
  Curve.path D.address D.nodes prior (batch A v r) (D.samples j)

def assemble (r : Slip Root Proof Link) (y : Curve.Hint K m) : Presentation D :=
  let qs := batch A v r
  let cert := D.curve.certify (D.challenge prior qs (D.curve.commit y)) y
  ⟨A *ᵥ v, r, prior, cert, Compact.output D.curve D.address D.challenge prior qs cert⟩

def prove : Algorithm D :=
  Tree.gather (scopedTest (PCS.test P) id) A v (lookup D A v prior)
    (fun r y => some (assemble D A v prior r y))

theorem bounded :
    (prove D P id A v prior).Bounded (2 ^ 29 + (32 * m + 1)) :=
  Tree.gather_bound ..

theorem fits (small : m ≤ 3 * 2 ^ 16) :
    2 ^ 29 + (32 * m + 1) + 16 ≤ 2 ^ 40 := by omega

variable (h : H Root Proof Link) (M : Randomness K m)

def receipt := Fresh.honest (scopedTest (PCS.test P) id) A v h

def proof : Presentation D :=
  let r := receipt P id A v h
  assemble D A v prior r (Curve.honest D.address D.nodes D.samples (D.oracle M h)
    prior (batch A v r))

theorem run : output D (prove D P id A v prior) h M = some (proof D P id A v prior h M) :=
  Tree.gather_run ..

theorem used :
    (packetLog D (prove D P id A v prior) h M).length =
      Search.probes (Fresh.trial (scopedTest (PCS.test P) id) A v) h + (32 * m + 1) :=
  Tree.gather_length ..

theorem accepts_proof (short : (negaNorm Params.v1Modulus 64).vecNorm v ≤ 1)
    (valid : Curve.accepts (D.oracle M h) prior)
    (hits : ¬ Search.Failure (Fresh.trial (scopedTest (PCS.test P) id) A v) h) :
    accepts D P id A (proof D P id A v prior h M) (D.oracle M h) := by
  let C := scopedTest (PCS.test P) id
  let r := receipt P id A v h
  let qs := keys (A *ᵥ v) r
  have all : ∀ p ∈ qs, h p = 0 :=
    (paid_iff h (A *ᵥ v) r).mp (honest_paid C A v h hits)
  have len : qs.length = 16 := keys_length _ _
  have ok := (D.acc M).complete h prior qs len valid all
  have eq : (D.acc M).advance h prior qs =
      ((proof D P id A v prior h M).certificate, (proof D P id A v prior h M).next) := by
    change Compact.advance D.curve D.address D.challenge (D.oracle M) h prior qs = _
    rw [Compact.advance, dite_eq_left len]
    rfl
  rw [eq] at ok
  dsimp only [accepts, check, proof, assemble, queries]
  exact ⟨⟨honest_admissible C A v short h, ok.1⟩, ok.2⟩

theorem no_curve_report (valid : Curve.accepts (D.oracle M h) prior)
    (hits : ¬ Search.Failure (Fresh.trial (scopedTest (PCS.test P) id) A v) h) :
    ¬ fixed D (prove D P id A v prior) h M ∧
    ¬ agreement D (prove D P id A v prior) h M := by
  let r := receipt P id A v h
  let qs := batch A v r
  let y := Curve.honest D.address D.nodes D.samples (D.oracle M h) prior qs
  have paidAll : ∀ j, h (qs j) = 0 :=
    (Curve.batch_all _ _ _).mp ((paid_iff h (A *ᵥ v) r).mp (honest_paid _ _ _ h hits))
  have yes := (Compact.true_at_nodes (nodes := D.nodes) (samples := D.samples)
    D.address (D.oracle M) (D.valid M) (D.low M) prior qs h).mpr ⟨valid, paidAll⟩
  constructor
  · rintro ⟨p, emitted, clash⟩
    rw [run] at emitted
    obtain rfl := Option.some.inj emitted
    dsimp only [fixedConflict, proof, assemble, queries, Seal.conflict] at clash
    exact clash.1 ((congrArg D.curve.readings.vector yes).trans
      (D.curve.readings.fixed_eq y).symm)
  · rintro ⟨p, emitted, eq⟩
    rw [run] at emitted
    obtain rfl := Option.some.inj emitted
    dsimp only [agreementAt, proof, assemble, queries, Seal.agreement, Seal.certify] at eq
    exact eq.1 rfl

end Local

end Arithmetic

end
end ProtogaLattice.Akita.K30.Fresh

#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Local.batch
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Local.lookup
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Local.assemble
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Local.prove
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Local.bounded
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Local.fits
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Local.receipt
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Local.proof
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Local.run
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Local.used
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Local.accepts_proof
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Local.no_curve_report
