import K30RomSealReplay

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
variable [Fintype Tape] [Nonempty Tape]

noncomputable def msis : ℝ :=
  𝔼 a : Seed, 𝔼 z : Tape, 𝔼 h : Compact.Hash, 𝔼 f : Serialized.Oracle b a,
    Ajtai.advantage (Origin.key (matrix b a)) Ajtai.reader (get b a)
      (fun s => (p a s z).externalRun f h)

theorem bound (lim : Budget b p) :
    mean b.programs (failure b strict p) ≤ 1 / 2^31 + msis b p := by
  unfold mean msis
  rw [← Finset.expect_const (Finset.univ_nonempty (α := Seed)) ((1 : ℝ) / 2^31),
    ← Finset.expect_add_distrib]
  refine Finset.expect_le_expect fun a _ => ?_
  refine le_trans ?_ (Ajtai.average (Origin.key (matrix b a)) Ajtai.reader (get b a)
    (fun s z h f => (p a s z).externalRun f h) (fun s z h f => (lim a s z).externalRun f h))
  unfold chance
  refine Finset.expect_le_expect fun s _ => le_of_eq ?_
  let score := fun (y : Aux Tape) (h : Compact.Hash) (f : Serialized.Oracle b a) =>
    Ajtai.failed (get b a) ((p a s y.1).externalRun f h) (Origin.key (matrix b a))
      Ajtai.reader s y.2.1 y.2.2
  refine Eq.trans ?_ (fill_mean b a s (frozen b p a s) (project b strict a s) score)
  unfold Bundle.Application.probability
  refine Finset.expect_congr rfl fun r _ => Finset.expect_congr rfl fun t _ => ?_
  unfold failure
  dsimp only
  rw [seen_eq, Digest.Run.eval_logged]
  rfl

theorem expected (lim : Budget b p) (a : Seed) :
    (𝔼 s : Supply, 𝔼 y : Aux Tape, 𝔼 h : Compact.Hash, 𝔼 f : Serialized.Oracle b a,
      ((Ajtai.packet (Origin.key (matrix b a)) Ajtai.reader s).runs s
        (Ajtai.project (get b a) ((p a s y.1).externalRun f h)) y.2 : ℝ)) ≤
      (proverCalls (2^20) : ℝ) :=
  Ajtai.average_cost (Origin.key (matrix b a)) Ajtai.reader (get b a)
    (fun s z h f => (p a s z).externalRun f h) (fun s z h f => (lim a s z).externalRun f h)

end
end ProtogaLattice.Akita.K30.Change.Rom.Seal

#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Seal.msis
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Seal.bound
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Seal.expected
