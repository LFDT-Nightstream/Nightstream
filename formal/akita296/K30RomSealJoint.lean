import K30RomSealPool
import K30RomSealMass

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

variable (b : Setup) (strict : Bool) {Tape : Type} (p : Source b Tape)
local notation "tape" => Sample b Tape
local notation "prover" => Serialized.family b (projected b strict p)
local notation "μ" => mean b.programs

def bad : Serialized.Trial b tape := fun a s r t =>
  failure b strict p a s r t ∨ ∃ c, gap b strict p c a s r t

variable [Fintype Tape] [Nonempty Tape]

theorem joint (lim : Budget b p) :
    μ (bad b strict p) ≤ 1 / 2^31 + msis b p +
      ∑ c, (μ (clash b strict p c) + μ (target b strict p c)) := by
  let events := fun c a s r t => clash b strict p c a s r t ∨ target b strict p c a s r t
  refine le_trans (mean_mono b.programs ?_)
    ((mean_union b.programs (failure b strict p) (fun a s r t => ∃ c, events c a s r t)).trans
      (add_le_add (bound b strict p lim) ((mean_any b.programs events).trans
        (Finset.sum_le_sum fun c _ => mean_union b.programs _ _))))
  rintro a s r t (fail | ⟨c, miss⟩)
  · exact .inl fail
  exact (split_gap b strict p a s r t c miss).imp_right fun h => ⟨c,h⟩

omit [Nonempty Tape] in
theorem no_target (c : Fin 4) : μ (target b true p c) = 0 := by
  simp [mean, chance, Bundle.Application.probability, target]

structure Caps : Prop where
  family : msis b p ≤ 1 / 2^23
  binding : ∀ c, μ (clash b strict p c) ≤ 1 / 2^23

theorem checked_joint (lim : Budget b p) (cap : Caps b true p) :
    μ (bad b true p) ≤ 1 / 2^31 + 5 / 2^23 := by
  refine (joint b true p lim).trans ?_
  simp only [no_target, add_zero]
  refine (add_le_add (add_le_add le_rfl cap.family)
    (Finset.sum_le_sum (fun i _ => cap.binding i))).trans ?_
  norm_num

theorem unrestricted_joint (lim : Budget b p) (cap : Caps b false p)
    (zeros : ∀ c, μ (target b false p c) ≤ 1 / 2^23) :
    μ (bad b false p) ≤ 1 / 2^31 + 9 / 2^23 := by
  refine (joint b false p lim).trans ?_
  refine (add_le_add (add_le_add le_rfl cap.family)
    (Finset.sum_le_sum (fun i _ => add_le_add (cap.binding i) (zeros i)))).trans ?_
  norm_num

end
end ProtogaLattice.Akita.K30.Change.Rom.Seal

#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Seal.bad
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Seal.joint
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Seal.no_target
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Seal.Caps
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Seal.checked_joint
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Seal.unrestricted_joint
