import K30RomSparse

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 300000
set_option synthInstance.maxSize 512

namespace ProtogaLattice.Akita.K30.Change.Rom

open Exec Exec.IVC Exec.IVC.Lane Protocols.IVC Live
open NightstreamFPrime.Spec.Compression.Akita
open scoped BigOperators
attribute [local instance low] Classical.propDecidable
attribute [local irreducible] Duplex.hash LaneIVC.pp deriveKey CompressedTranscript.key30Bytes
attribute [local instance] Circuit.fact_nonSquare_v1 fieldAlgebra K30.quadratic Fresh.pointSpace tableSpace

noncomputable section

variable (b : Setup) {Root Proof Link Tape : Type} (reg : Registry b Root Proof Link)
  (p : Producer b Root Proof Link Tape) (test : Serialized.Test)

variable [Finite Root] [Finite Proof] [Finite Link] [Fintype Tape] [Nonempty Tape]

def probability : ℝ :=
  𝔼 a : Seed, 𝔼 s : Supply, 𝔼 z : Tape, 𝔼 h : Gate.Table Root Proof Link,
    𝔼 hash : Compact.Hash, 𝔼 fs : Serialized.Oracle b a,
      if verifier b reg a h s (((p a s z).externalRun fs hash).run h) test fs hash
      then (1 : ℝ) else 0

omit [Nonempty Tape] in
theorem probability_eq :
    probability b reg p test = Serialized.probability b (projected b reg p) test := by
  unfold probability Serialized.probability
  refine Finset.expect_congr rfl fun a _ => Finset.expect_congr rfl fun s _ => ?_
  conv_rhs => rw [← Finset.univ_product_univ, Finset.expect_product]
  refine Finset.expect_congr rfl fun z _ => Finset.expect_congr rfl fun h _ =>
    Finset.expect_congr rfl fun hash _ => Finset.expect_congr rfl fun fs _ => ?_
  simp only [Serialized.run, Compact.check, Digest.Run.eval_follow, projected,
    Digest.Run.eval_map, Script.eval_freeze, exact_check]

theorem clean_split :
    probability b reg p test = Serialized.unclean b (projected b reg p) test +
      mean b.programs (Serialized.matchedTrial b (projected b reg p) test) :=
  (probability_eq b reg p test).trans (Serialized.clean_split b (projected b reg p) test)

theorem unclean_le {q : ℕ} (lim : Budget b p q) :
    Serialized.unclean b (projected b reg p) test ≤ 1 / 2 ^ 200 :=
  Serialized.unclean_le b (projected b reg p) test (bounded b reg p lim)

end
end ProtogaLattice.Akita.K30.Change.Rom

#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.probability
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.probability_eq
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.clean_split
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.unclean_le
