import K30RomBound
import K30RomAcceptance

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 480000
set_option synthInstance.maxSize 512

namespace ProtogaLattice.Akita.K30.Change.Rom

open Exec Exec.IVC Exec.IVC.Lane Protocols.IVC Live
open NightstreamFPrime.Spec.Compression.Akita
open scoped BigOperators
attribute [local instance low] Classical.propDecidable
attribute [local irreducible] Duplex.hash LaneIVC.pp deriveKey CompressedTranscript.key30Bytes
attribute [local instance] Circuit.fact_nonSquare_v1 fieldAlgebra K30.quadratic
attribute [local instance] Fresh.pointSpace tableSpace

noncomputable section

variable (b : Setup) {Root Proof Link Tape : Type} (reg : Registry b Root Proof Link)
  (p : Producer b Root Proof Link Tape)
local notation "tape" => TapeWith Root Proof Link Tape
local notation "prover" => Serialized.family b (projected b reg p)

variable {Coin : Type} (P : Serialized.Pool b (TapeWith Root Proof Link Tape) Coin)
  (plan : Fold.Plan P.typed)
variable (test : Serialized.Test)

local notation "matchTrial" => Serialized.matchedTrial b (projected b reg p) test

def delivered (d : Fold.Draw Coin) : Serialized.Trial b tape :=
  fun a s r t => matchTrial a s r t ∧ ¬ anyMiss b reg p P plan d a s r t

def failed (d : Fold.Draw Coin) : Serialized.Trial b tape :=
  fun a s r t => matchTrial a s r t ∧ anyMiss b reg p P plan d a s r t

variable [Finite Root] [Finite Proof] [Finite Link] [Fintype Tape] [Nonempty Tape]
  [Fintype Coin] [Nonempty Coin]

local notation "μ" => mean b.programs

def recovered : ℝ := 𝔼 d, μ (delivered b reg p P plan test d)

def failure : ℝ :=
  Serialized.unclean b (projected b reg p) test + 𝔼 d, μ (failed b reg p P plan test d)

omit [Fintype Coin] [Nonempty Coin] [Nonempty Tape] in
private theorem partition (d : Fold.Draw Coin) :
    μ matchTrial = μ (delivered b reg p P plan test d) + μ (failed b reg p P plan test d) := by
  unfold mean chance Bundle.Application.probability
  simp only [← Finset.expect_add_distrib]
  refine Finset.expect_congr rfl fun a _ => Finset.expect_congr rfl fun s _ =>
    Finset.expect_congr rfl fun r _ => Finset.expect_congr rfl fun t _ => ?_
  by_cases h : anyMiss b reg p P plan d a s r t <;> simp [delivered, failed, h]

theorem acceptance :
    probability b reg p test = recovered b reg p P plan test + failure b reg p P plan test := by
  rw [clean_split, failure, recovered, ← add_assoc, add_comm _ (Serialized.unclean ..), add_assoc,
    ← Finset.expect_add_distrib]
  simp only [← partition, Finset.expect_const Finset.univ_nonempty]

theorem failure_le {q : ℕ} (lim : Budget b p q) (cap : ∀ c, Caps b reg p P plan c) :
    failure b reg p P plan test ≤ 1 / 2 ^ 200 + 41 / 2 ^ 24 := by
  refine add_le_add (unclean_le b reg p test lim) (le_trans ?_ (all_positions b reg p P plan lim cap))
  exact Finset.expect_le_expect fun _ _ =>
    mean_mono b.programs fun _ _ _ _ miss => miss.2

end
end ProtogaLattice.Akita.K30.Change.Rom

#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.delivered
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.failed
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.recovered
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.failure
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.acceptance
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.failure_le
