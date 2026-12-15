import K30RomSealChange
import K30RomSealHonest

/-! # DR-046. Masked openings and zero challenges in Change -/

set_option autoImplicit false
set_option maxRecDepth 16384
set_option maxHeartbeats 800000
set_option synthInstance.maxSize 2048

namespace ProtogaLattice.Tests.MaskedOpening

open Exec Exec.IVC Exec.IVC.Lane Exec.IVC.AdaptiveFoldGame Math Protocols.IVC
open Akita.K30 Akita.K30.Change Akita.K30.Change.Live
open Akita.K30.Change.Rom
open scoped BigOperators
attribute [local instance] Circuit.fact_nonSquare_v1 fieldAlgebra Akita.K30.quadratic
attribute [local instance low] Classical.propDecidable

attribute [local irreducible] Duplex.hash LaneIVC.pp deriveKey CompressedTranscript.key30Bytes
attribute [local irreducible] Seal.msis Seal.target Seal.clash mean Seal.jointFailure

variable (b : Live.Setup) {Tape : Type} [Fintype Tape] [Nonempty Tape]
  (p : Seal.Source b Tape) (test : Serialized.Test)
  (budget : Seal.Budget b p)
  (msis : Seal.msis b p ≤ 1 / 2^23)

include budget msis in
theorem checked (binding : ∀ c, mean b.programs (Seal.clash b true p c) ≤ 1 / 2^23) :
    Seal.jointFailure b true p test < 1 / 2^20 := by
  exact Seal.p01a b p test budget ⟨msis,binding⟩

include budget msis in
theorem unrestricted (binding : ∀ c, mean b.programs (Seal.clash b false p c) ≤ 1 / 2^23)
    (zeros : ∀ c, mean b.programs (Seal.target b false p c) ≤ 1 / 2^23) :
    Seal.jointFailure b false p test < 1 / 2^19 := by
  exact Seal.p01a_without_minor b p test budget ⟨msis,binding⟩ zeros

variable (a : Application) (seed : List UInt8)

theorem earlier (f : Rom.Gate.Claim a seed) (base : f.folds = 0) (v : Unmix.Vector) :
    let i := Raw.input a seed f
    Seal.answer a seed v i = (Raw.actual a seed i, ⟨0,0⟩) :=
  ite_eq_left base

theorem zero_later (f : Rom.Gate.Claim a seed) (later : f.folds = 1)
    (v : Unmix.Vector) (zero : (Raw.actual a seed (Raw.input a seed f)).c = 0) :
    let i := Raw.input a seed f
    Seal.answer a seed v i = (Raw.actual a seed i, ⟨1, i.z + v⟩) := by
  dsimp only
  have pos : (Raw.input a seed f).pre.folds ≠ 0 := by change f.folds ≠ 0; omega
  rw [Seal.answer, ite_eq_right pos, Raw.fromFresh, ite_eq_left zero]

theorem prior_zero (v : Unmix.Vector) (e : Fresh.R) :
    ((a.relation seed).read (fun j => RqC.ofRq (Rom.Origin.restore e v j))).1.running.cm = 0 :=
  Rom.Origin.decode a seed _ (Rom.Origin.empty e v)

theorem proportional (U : (a.lane seed).types.Running) (V : Fresh.Image) (c : Fresh.R)
    (same : ∀ i, RqC.toRq (U.cm i) = c * V i) :
    ¬ Seal.minor a seed U V := by
  rintro ⟨i,j,ne⟩
  exact ne (by rw [same, same, mul_right_comm])

end ProtogaLattice.Tests.MaskedOpening

#audit_axioms ProtogaLattice.Tests.MaskedOpening.checked
#audit_axioms ProtogaLattice.Tests.MaskedOpening.unrestricted
#audit_axioms ProtogaLattice.Tests.MaskedOpening.earlier
#audit_axioms ProtogaLattice.Tests.MaskedOpening.zero_later
#audit_axioms ProtogaLattice.Tests.MaskedOpening.prior_zero
#audit_axioms ProtogaLattice.Tests.MaskedOpening.proportional
