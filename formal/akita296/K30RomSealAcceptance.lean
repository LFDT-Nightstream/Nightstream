import K30RomSealTrial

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
variable (test : Serialized.Test) [Fintype Tape] [Nonempty Tape]

noncomputable def probability : ℝ :=
  𝔼 a : Seed, 𝔼 s : Supply, 𝔼 z : Tape, 𝔼 h : Oracle,
    𝔼 hash : Compact.Hash, 𝔼 fs : Serialized.Oracle b a,
      if verifier b a strict s h (((p a s z).externalRun fs hash).run h) test fs hash
      then (1 : ℝ) else 0

omit [Nonempty Tape] in
theorem probability_eq :
    probability b strict p test = Serialized.probability b (projected b strict p) test := by
  unfold probability Serialized.probability projected frozen project
  refine Finset.expect_congr rfl fun a _ => Finset.expect_congr rfl fun s _ => ?_
  conv_rhs =>
    rw [← Finset.univ_product_univ, Finset.expect_product]
    simp only [Finset.expect_const Finset.univ_nonempty]
  conv_rhs => rw [← Finset.univ_product_univ, Finset.expect_product]
  refine Finset.expect_congr rfl fun z _ => ?_
  conv_rhs =>
    rw [← Finset.univ_product_univ, Finset.expect_product]
    simp only [Finset.expect_const Finset.univ_nonempty]
  simp only [Serialized.run, Compact.check, Digest.Run.eval_follow,
    Digest.Run.eval_map, Digest.Run.eval_logged, Script.eval_freeze, exact_check, Finset.expect_const Finset.univ_nonempty]

theorem clean_split :
    probability b strict p test = Serialized.unclean b (projected b strict p) test +
      mean b.programs (Serialized.matchedTrial b (projected b strict p) test) :=
  (probability_eq b strict p test).trans (Serialized.clean_split b (projected b strict p) test)

end
end ProtogaLattice.Akita.K30.Change.Rom.Seal

#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Seal.probability
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Seal.probability_eq
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Seal.clean_split
