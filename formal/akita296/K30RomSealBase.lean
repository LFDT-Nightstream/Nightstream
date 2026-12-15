import K30RomOriginMask
import K30RomOriginDecode
import K30RomOriginWalk

set_option autoImplicit false
set_option maxRecDepth 16384
set_option maxHeartbeats 800000
set_option synthInstance.maxSize 2048

namespace ProtogaLattice.Akita.K30.Change.Rom.Seal

open Exec Exec.IVC Exec.IVC.Lane Exec.IVC.AdaptiveFoldGame Protocols.IVC Math Relations
open scoped Matrix BigOperators
attribute [local instance] Circuit.fact_nonSquare_v1
attribute [local instance low] Classical.propDecidable

noncomputable section

variable (a : Application) (seed : List UInt8)
local notation "T" => LaneIVC.types (a.lane seed)

structure Header where
  digest : Pin.Digest
  line : Ajtai.Line a seed
  edge : Fresh.R

def image (x : Header a seed) := Fresh.target a seed x.line.fresh

def value (x : Header a seed) := Pin.challenge a seed x.digest x.line.fresh x.line.msg

def minor (U : (T).Running) (V : Fresh.Image) : Prop :=
  ∃ i j, RqC.toRq (U.cm i) * V j ≠ RqC.toRq (U.cm j) * V i

def passes (x : Header a seed) (U : (T).Running) : Prop :=
  negaInfNorm x.edge ≤ 1 ∧ U.r 0 = value a seed x ∧ minor a seed U (image a seed x)

variable (f : Gate.Claim a seed)

def digest (U : (T).Running) : Pin.Digest :=
  ⟨(a.lane seed).xof.digest U, by
    rw [LaneIVC.xof, laneHash, Circuit.length_bytesOfElems, length_hash]⟩

def actual : Header a seed :=
  ⟨digest a seed f.running, ⟨f.fresh, Point.round a seed f.proof⟩, 0⟩

theorem bound_value (one : f.folds = 1)
    (ok : f.Accepted (a.scheme seed) (a.relation seed)) :
    f.folded.r 0 = value a seed (actual a seed f) := by
  have eq := Point.verified a seed _ _ _ _ _ ok.1
  rw [one] at eq
  rw [eq]
  simp only [value, actual, Point.challenge, Pin.challenge, LaneGammaFork.before,
    LaneHash.toFS, laneStatementTranscript, laneStatementAbsorbs, digest]

theorem equation (ok : f.Accepted (a.scheme seed) (a.relation seed)) (i : Fin 17) :
    RqC.toRq (f.folded.cm i) = RqC.toRq (f.running.cm i) +
      (Raw.actual a seed (Raw.input a seed f)).c * Fresh.target a seed f.fresh i := by
  have fold := (((a.lane seed).scheme_verify_eq_some_iff_holds (by decide)
    (a.scheme seed).key f.folds f.running f.fresh f.proof f.folded).mp ok.1).2.2
  rw [fold]
  exact (RqC.toRq_add (f.running.cm i) ((a.lane seed).foldChallenge f * f.fresh.1 i)).trans
    (congrArg (RqC.toRq (f.running.cm i) + ·) (RqC.toRq_mul _ _))

theorem nonzero (ok : f.Accepted (a.scheme seed) (a.relation seed))
    (base : f.running.cm = 0) (g : Gate.Claim a seed)
    (next : g.Accepted (a.scheme seed) (a.relation seed))
    (prev : f.folded = g.running)
    (test : minor a seed g.folded (Fresh.target a seed g.fresh)) :
    (Raw.actual a seed (Raw.input a seed f)).c ≠ 0 := by
  intro zero
  obtain ⟨i,j,ne⟩ := test
  apply ne
  rw [equation a seed g next i, equation a seed g next j, ← prev,
    equation a seed f ok i, equation a seed f ok j, base, zero]
  simp only [Pi.zero_apply, RqC.toRq_zero, zero_mul, zero_add]
  exact mul_right_comm _ _ _

end
end ProtogaLattice.Akita.K30.Change.Rom.Seal

#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Seal.Header
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Seal.image
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Seal.value
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Seal.minor
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Seal.passes
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Seal.digest
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Seal.actual
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Seal.bound_value
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Seal.equation
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Seal.nonzero
