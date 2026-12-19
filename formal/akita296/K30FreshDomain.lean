import K30FreshCompact
import K30FreshTensor
import K30FreshPrefix
import K30FreshScarce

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

structure Domain (Root Proof K : Type) (m : ℕ) [Field K] where
  encode : Point Root Proof → Cube m
  decode : Cube m → Option (Point Root Proof)
  canonical : ∀ i p, decode i = some p ↔ encode p = i
  nodes : Fin 17 ↪ K
  samples : Fin (32 * m + 1) ↪ K
  curve : Seal K m nodes samples
  challenge : Curve.State K m → (Fin 16 → Point Root Proof) → curve.Root → K

namespace Domain

variable {Root Proof K : Type} {m : ℕ} [Field K] (D : Domain Root Proof K m)

theorem injective : Function.Injective D.encode := by
  intro x y eq
  exact Option.some.inj (((D.canonical (D.encode y) x).mpr eq).symm.trans
    ((D.canonical _ y).mpr rfl))

variable (M : Mask (Cube m) K)

def address (p : Point Root Proof) := embed K (D.encode p)

def oracle (h : Oracle Root Proof) := evaluate M (diagonal K D.decode h)

theorem query (h : Oracle Root Proof) (p : Point Root Proof) :
    D.oracle M h (D.address p) = bit K (h p) := by
  rw [oracle, address, evaluate_embed, diagonal, (D.canonical _ p).mpr rfl]
  rfl

theorem valid (h : Oracle Root Proof) (p : Point Root Proof) :
    D.oracle M h (D.address p) = 1 ↔ h p = 0 := by
  rw [D.query M h p]
  by_cases hit : h p = 0 <;> simp [bit, hit]

theorem low (h : Oracle Root Proof) : AlongCurves m (D.oracle M h) :=
  evaluate_along M _

def acc : Accumulator Root Proof :=
  Compact.accumulator D.curve D.address D.challenge (D.oracle M) (D.valid M) (D.low M)

theorem fixed (N : Mask (Cube m) K) (h h' : Oracle Root Proof) :
    (D.acc M).update h = (D.acc N).update h' := rfl

theorem deferred : DeferredUpdate (D.acc M) := D.fixed M M

theorem decision (h : Oracle Root Proof) (z : Wire K m) (y : K) :
    (D.acc M).accepts h (some (z, y)) ↔ D.oracle M h z = y := Iff.rfl

def conflict (h : Oracle Root Proof) :=
  Compact.conflict D.curve D.address D.challenge (D.oracle M) (D.valid M) (D.low M) h

def agreement (h : Oracle Root Proof) :=
  Compact.agreement D.curve D.address D.challenge (D.oracle M) (D.valid M) (D.low M) h

theorem invalid_report (h : Oracle Root Proof) (u : Update (D.acc M))
    (bad : invalid (D.acc M) h u) : D.conflict M h u ∨ D.agreement M h u :=
  Compact.invalid_report _ _ _ _ _ _ _ _ bad

abbrev Prover (Root Proof K : Type) (m : ℕ) (Out : Type) :=
  Tree (Point Root Proof) (Wire K m) K Out

variable {Out : Type} (p : Prover Root Proof K m Out)

def log [DecidableEq K] (qs : List (Point Root Proof ⊕ Wire K m)) : List (Point Root Proof) :=
  (Basis.empty K m).access D.decode qs

theorem transcript [DecidableEq K] (h : Oracle Root Proof) :
    p.transcript D.decode feature h M = D.log (p.queries h (D.oracle M h)) :=
  (Basis.trace_eq D.decode _).symm

end Domain

end Arithmetic

end
end ProtogaLattice.Akita.K30.Fresh

#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Domain
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Domain.injective
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Domain.address
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Domain.oracle
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Domain.query
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Domain.valid
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Domain.low
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Domain.acc
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Domain.fixed
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Domain.deferred
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Domain.decision
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Domain.conflict
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Domain.agreement
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Domain.invalid_report
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Domain.Prover
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Domain.log
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Domain.transcript
