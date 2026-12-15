import K30RomSealResult
import K30RomSealAnswer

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
local notation "P" => pool b strict p
local notation "G" => Serialized.Pool.typed (guarded P)
local notation "codes" => plan b strict p
local notation "slot" => Fold.request b.programs (Serialized.reader b) b.registration.guard prover G codes draw
local notation "matchTrial" => Serialized.matchedTrial b (projected b strict p) test
local notation "μ" => mean b.programs

def responds : Serialized.Trial b tape := fun a s r t =>
  ∀ (c : Fin 4) (k : Fin 2) (f : FoldClaim (Fold.LaneTypes b.programs c a)),
    let app := b.programs.app c
    let seed := List.ofFn a
    let u := opening b p a s (r a) (seen b strict p a s r t) c
    let i := Raw.input app seed f
    slot a s r t c k = some f → f.Accepted (app.scheme seed) (app.relation seed) →
      Raw.Good app seed i.pre (answer app seed u i) ∧
      Fold.call b.programs prover G a s r t c () () f =
        Raw.solve app seed (fun j => some (answer app seed u j)) f

theorem responds_of_clean (a : Seed) (s : Supply) (r : Serialized.Bank b tape)
    (t : Coins (b.programs.deploy a) (Serialized.Body b))
    (ok : ¬ bad b strict p a s r t) : responds b strict p a s r t := by
  intro c k f
  dsimp only
  intro reached valid
  have good : Raw.Good (b.programs.app c) (List.ofFn a)
      (Raw.input (b.programs.app c) (List.ofFn a) f).pre
      (answer (b.programs.app c) (List.ofFn a) (opening b p a s (r a)
        (seen b strict p a s r t) c) (Raw.input (b.programs.app c) (List.ofFn a) f)) :=
    Classical.byContradiction fun miss => ok (.inr ⟨c, k, f, reached, valid, miss⟩)
  refine ⟨good, ?_⟩
  simp only [Fold.call, Serialized.Pool.typed, guarded, valid, ↓reduceIte, pool]
  split
  · rfl
  · rename_i later
    exact (reply _ _ _ _ later good).symm

theorem correct (a : Seed) (s : Supply) (r : Serialized.Bank b tape)
    (t : Coins (b.programs.deploy a) (Serialized.Body b))
    (ok : delivered b strict p test a s r t) :
    Accepted (b.programs.deploy a) (Serialized.reader b) (b.registration.guard a) s
      (prover a s r) t ∧ responds b strict p a s r t := by
  exact ⟨Serialized.typed b (projected b strict p) test a s r t ok.1,
    responds_of_clean b strict p a s r t ok.2⟩

variable [Fintype Tape] [Nonempty Tape]

noncomputable def jointFailure : ℝ :=
  Serialized.unclean b (projected b strict p) test +
    μ (fun a s r t => matchTrial a s r t ∧ ¬ responds b strict p a s r t)

theorem joint_split :
    probability b strict p test =
      μ (fun a s r t => matchTrial a s r t ∧ responds b strict p a s r t) +
        jointFailure b strict p test := by
  rw [clean_split, jointFailure, ← add_assoc, add_comm _ (Serialized.unclean ..), add_assoc]
  refine congrArg (Serialized.unclean b (projected b strict p) test + ·) ?_
  unfold mean chance Bundle.Application.probability
  simp only [← Finset.expect_add_distrib]
  refine Finset.expect_congr rfl fun a _ => Finset.expect_congr rfl fun s _ =>
    Finset.expect_congr rfl fun r _ => Finset.expect_congr rfl fun t _ => ?_
  by_cases h : responds b strict p a s r t <;> simp [h]

omit [Nonempty Tape] in
theorem jointFailure_le : jointFailure b strict p test ≤ loss b strict p test := by
  refine add_le_add le_rfl (mean_mono b.programs ?_)
  rintro a s r t ⟨hit, miss⟩
  exact ⟨hit, Classical.byContradiction fun ok =>
    miss (correct b strict p test a s r t ⟨hit, ok⟩).2⟩

attribute [local irreducible] jointFailure loss mean

theorem p01a (lim : Budget b p) (cap : Caps b true p) :
    jointFailure b true p test < 1 / 2^20 :=
  (jointFailure_le b true p test).trans_lt (checked b p test lim cap).2

theorem p01a_without_minor (lim : Budget b p) (cap : Caps b false p)
    (zeros : ∀ c, μ (target b false p c) ≤ 1 / 2^23) :
    jointFailure b false p test < 1 / 2^19 :=
  (jointFailure_le b false p test).trans_lt (unrestricted b p test lim cap zeros).2

end
end ProtogaLattice.Akita.K30.Change.Rom.Seal

#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Seal.responds
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Seal.responds_of_clean
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Seal.correct
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Seal.jointFailure
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Seal.joint_split
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Seal.jointFailure_le
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Seal.p01a
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Seal.p01a_without_minor
