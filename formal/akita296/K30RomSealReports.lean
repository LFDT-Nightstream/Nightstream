import K30RomSealProfile

set_option autoImplicit false
set_option maxRecDepth 16384
set_option maxHeartbeats 800000
set_option synthInstance.maxSize 2048

namespace ProtogaLattice.Akita.K30.Change.Rom.Seal

open Exec Exec.IVC Exec.IVC.Lane Protocols.IVC Live
open NightstreamFPrime.Spec.Compression.Akita
open scoped BigOperators
attribute [local instance low] Classical.propDecidable
attribute [local irreducible] Duplex.hash LaneIVC.pp deriveKey CompressedTranscript.key30Bytes
attribute [local instance] Circuit.fact_nonSquare_v1 fieldAlgebra K30.quadratic

noncomputable section

open Exec.IVC.AdaptiveFoldGame

variable (a : Application) (seed : List UInt8)

def hitsZero (x : Raw.Prefix a seed) : Prop :=
  RqC.toRq ((a.lane seed).foldChallenge (Raw.claim a seed x)) = 0

def conflicts (x : Header a seed × Header a seed) : Prop :=
  value a seed x.1 = value a seed x.2 ∧ image a seed x.1 ≠ image a seed x.2

def reports {α : Type} (check : α → Prop) (x : Option α) : Prop :=
  ∃ y, x = some y ∧ check y

theorem zero_report (f : Option (Gate.Claim a seed)) :
    zero a seed f ↔ reports (hitsZero a seed) (f.map (Raw.«prefix» a seed)) := by
  cases f <;> simp [zero, reports, hitsZero, Raw.actual, Raw.input]

theorem clash_report (x : Header a seed) (f : Option (Gate.Claim a seed)) :
    collision a seed x f ↔
      reports (conflicts a seed) (f.map fun y => (actual a seed y, x)) := by
  cases f <;> simp [collision, reports, conflicts, image, actual]

variable (b : Setup) {Tape : Type} (p : Source b Tape)
local notation "prover" => Serialized.family b (projected b false p)
local notation "G" => Serialized.Pool.typed (guarded (pool b false p))
local notation "slot" => Fold.request b.programs (Serialized.reader b) b.registration.guard prover G
  (plan b false p) draw
local notation "μ" => mean b.programs

def preimageReport (c : Fin 4) : Serialized.Trial b (Sample b Tape) := fun i s r t =>
  let app := b.programs.app c
  reports (hitsZero app (List.ofFn i))
    ((slot i s r t c 0).map (Raw.«prefix» app (List.ofFn i)))

def bindingReport (c : Fin 4) : Serialized.Trial b (Sample b Tape) := fun i s r t =>
  let app := b.programs.app c
  let x := (seen b false p i s r t).1.1.2.1 c
  reports (conflicts app (List.ofFn i))
    ((slot i s r t c 1).map fun y => (actual app (List.ofFn i) y, x))

theorem preimage_eq (c : Fin 4) : target b false p c = preimageReport b p c := by
  funext i s r t
  exact propext ((and_iff_right rfl).trans (zero_report _ _ _))

theorem binding_eq (c : Fin 4) : clash b false p c = bindingReport b p c := by
  funext i s r t
  exact propext (clash_report _ _ _ _)

variable [Fintype Tape] [Nonempty Tape]
attribute [local irreducible] msis mean target clash jointFailure registeredMass bindingReport preimageReport

theorem profile_security (test : Serialized.Test) (lim : Budget b p)
    (family : msis b p ≤ 1 / 2^23)
    (binding : ∀ c, μ (bindingReport b p c) ≤ 1 / 2^23)
    (preimage : ∀ c, μ (preimageReport b p c) ≤ 1 / 2^23) :
    registeredMass b test p =
      μ (fun i s r t => Serialized.matchedTrial b (projected b false p) test i s r t ∧
        responds b false p i s r t) + jointFailure b false p test ∧
      jointFailure b false p test < 1 / 2^19 := by
  apply registered_p01a b test p lim
  · exact ⟨family, fun c => by rw [binding_eq]; exact binding c⟩
  · intro c
    rw [preimage_eq]
    exact preimage c

end
end ProtogaLattice.Akita.K30.Change.Rom.Seal

#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Seal.hitsZero
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Seal.conflicts
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Seal.reports
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Seal.zero_report
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Seal.clash_report
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Seal.preimageReport
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Seal.bindingReport
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Seal.preimage_eq
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Seal.binding_eq
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Seal.profile_security
