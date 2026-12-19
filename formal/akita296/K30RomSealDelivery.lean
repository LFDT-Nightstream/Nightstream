import K30RomSealAcceptance
import K30RomSealJoint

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
variable (test : Serialized.Test)
local notation "matchTrial" => Serialized.matchedTrial b (projected b strict p) test
local notation "μ" => mean b.programs

def delivered : Serialized.Trial b tape :=
  fun a s r t => matchTrial a s r t ∧ ¬ bad b strict p a s r t

def failed : Serialized.Trial b tape :=
  fun a s r t => matchTrial a s r t ∧ bad b strict p a s r t

variable [Fintype Tape] [Nonempty Tape]

noncomputable def loss : ℝ :=
  Serialized.unclean b (projected b strict p) test + μ (failed b strict p test)

theorem acceptance :
    probability b strict p test = μ (delivered b strict p test) + loss b strict p test := by
  rw [clean_split, loss, ← add_assoc, add_comm _ (Serialized.unclean ..), add_assoc]
  refine congrArg (Serialized.unclean b (projected b strict p) test + ·) ?_
  unfold mean chance Bundle.Application.probability
  simp only [← Finset.expect_add_distrib]
  refine Finset.expect_congr rfl fun a _ => Finset.expect_congr rfl fun s _ =>
    Finset.expect_congr rfl fun r _ => Finset.expect_congr rfl fun t _ => ?_
  by_cases h : bad b strict p a s r t <;> simp [delivered, failed, h]

theorem loss_le (lim : Budget b p) :
    loss b strict p test ≤ 1 / 2^200 + μ (bad b strict p) :=
  add_le_add (Serialized.unclean_le b (projected b strict p) test (bounded b strict p lim))
    (mean_mono b.programs fun _ _ _ _ h => h.2)

private theorem aggregate {x y z : ℝ} (hx : x ≤ 1 / 2^200 + y) (hy : y ≤ z) {r : ℝ}
    (budget : 1 / 2^200 + z < r) : x < r :=
  lt_of_le_of_lt (hx.trans (add_le_add le_rfl hy)) budget

attribute [local irreducible] loss mean bad

theorem checked (lim : Budget b p) (cap : Caps b true p) :
    probability b true p test = μ (delivered b true p test) + loss b true p test ∧
    loss b true p test < 1 / 2^20 := by
  refine ⟨acceptance b true p test, ?_⟩
  refine aggregate (loss_le b true p test lim) (checked_joint b p lim cap) ?_
  norm_num

theorem unrestricted (lim : Budget b p) (cap : Caps b false p)
    (zeros : ∀ c, μ (target b false p c) ≤ 1 / 2^23) :
    probability b false p test = μ (delivered b false p test) + loss b false p test ∧
    loss b false p test < 1 / 2^19 := by
  refine ⟨acceptance b false p test, ?_⟩
  refine aggregate (loss_le b false p test lim) (unrestricted_joint b p lim cap zeros) ?_
  norm_num

end
end ProtogaLattice.Akita.K30.Change.Rom.Seal

#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Seal.delivered
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Seal.failed
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Seal.loss
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Seal.acceptance
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Seal.loss_le
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Seal.checked
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Seal.unrestricted
