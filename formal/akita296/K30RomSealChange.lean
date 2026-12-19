import K30RomSealRisk
import K30ChangeSubmittedTen

set_option autoImplicit false
set_option maxRecDepth 16384
set_option maxHeartbeats 1100000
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
local notation "P" => guarded (pool b strict p)
local notation "G" => Serialized.Pool.typed P
local notation "parse" => Serialized.reader b
local notation "μ" => mean b.programs
local notation "lossAt" => Serialized.jointFailure b (projected b strict p) P

variable [Fintype Tape] [Nonempty Tape]

theorem ten (lim : Budget b p) (cap : Caps b strict p)
    (zeros : strict = false → ∀ c, μ (target b false p c) ≤ 1 / 2^23)
    (exception : ∀ c k, μ (exceptional b strict p c k) ≤ allowance strict)
    (akita : Fold.matrixRisk b.programs parse prover ≤ 1 / 2^12)
    (binding : ∀ y : Fold.Plan G, (𝔼 d, μ (Fold.binding b.programs parse prover G y d)) ≤ 1 / 2^13)
    (state : ∀ y : Fold.Plan G, (𝔼 d, μ (Fold.collision b.programs parse prover G y d)) ≤ 1 / 2^13)
    (roots : ∀ y : Fold.Plan G, (𝔼 d, μ
      (Fold.endpoint b.programs b.registration parse prover G y d)) ≤ 1 / 2^13) :
    ∃ y : Fold.Plan G,
      probability b strict p (Serialized.falseOutput b) ≤ lossAt y Serialized.all ∧
      lossAt y Serialized.all ≤ 1 / 2^200 + 657 / 2^20 ∧
      (1 : ℝ) / 2^200 + 657 / 2^20 < 1 / 2^10 ∧
      (∀ f : Serialized.Test, probability b strict p f =
          Serialized.recoveredMass b (projected b strict p) P y f + lossAt y f ∧
        0 ≤ lossAt y f ∧ lossAt y f ≤ lossAt y Serialized.all) ∧
      Serialized.Recovers b (projected b strict p) P y ∧
      (∀ a, Work (b.programs.deploy a) parse (prover a)) ∧
      ∀ d a s r t, Fold.calls b.programs parse prover G y d a s r t ≤ 8 := by
  obtain ⟨y, falseBound, total, scale, split, recovery⟩ :=
    Serialized.ten b (projected b strict p) P (bounded b strict p lim) akita
      (knowledge b strict p lim cap zeros exception) binding state roots
  refine ⟨y, ?_, total, scale, ?_, recovery⟩
  · rw [probability_eq]
    exact falseBound
  · intro f
    rw [probability_eq]
    exact split f

end
end ProtogaLattice.Akita.K30.Change.Rom.Seal

#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Seal.ten
