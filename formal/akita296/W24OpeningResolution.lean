import W24OpeningJob
import W24MaskedPages

set_option autoImplicit false
set_option maxRecDepth 16384
set_option maxHeartbeats 500000
namespace ProtogaLattice.Akita.Fresh24.Factored.Small.Ideal.Short

open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Replay
open Replayer W24Terminal W24Link
open Replay.Simulate
open W24Link.PrefixLaw (K)
open Raw.Input (messages fullSetup)
open ProtogaLattice.Exec
attribute [local instance] Circuit.fact_nonSquare_v1
attribute [local irreducible] Circuit.CompactLane.rowsOf Circuit.CompactLane.slotOn Circuit.CompactLane.slotFC
attribute [local irreducible] masked resolve

noncomputable section
local instance : Algebra Zq K := inferInstanceAs (Algebra (ZMod Memory.fieldModulus) K)
local instance : Degree2 K := challengeDegreeTwo

namespace Job

variable {Id : Type} (x : Job Id) (digest : ByteArray → ByteArray) (y : Coupling.Y)
  (e t : DigestValue)

private theorem sameInputs (pub : Public) {zMax rice : ℕ}
    (layout : pub.layout = layout24 zMax rice) (proof : ByteArray) :
    let other := pub.withDigest digest
    inputs other (before other proof (messages other proof)) (fullSetup other) =
      inputs pub (before pub proof (messages pub proof)) (fullSetup pub) := by
  dsimp only
  rw [messages_withDigest, before_withDigest layout]
  rfl

theorem blocks_eq {ms : Array Replay.Message} {full : Array Fq} {z : Array ℤ} {b : Last} {n : ℕ}
    (h : let pub := (x.publicFor (replies e t) y).sealed
         Materialized K pub x.proof ms full z b n (completion pub (before pub x.proof ms) full)) :
    x.blocks digest y = (b.e, fun i : Fin terminal.innerRank => b.t i) := by
  let pub := (x.publicFor (replies e t) y).sealed
  have layout : pub.layout = layout24 x.plan.zMax x.plan.rice := rfl
  have seen : messages pub x.proof = ms := by rw [messages, h.checkpoints.decoded]
  have setup : fullSetup pub = full := by rw [fullSetup, h.checkpoints.terminalSetup]; rfl
  refine (sameInputs digest pub layout x.proof).trans ?_
  rw [seen, setup]
  exact inputs_eq h.record.reconstructed

theorem resolved (ok : verifyProof (x.publicFor (replies e t) y) x.proof = .verdict .accept)
    (hash : Hash)
    (queried : e = hash (.inl (x.blocks digest y).1) ∧ t = hash (.inr (x.blocks digest y).2))
    (k : ℕ) (hk : k < 568) (record : List (Input × DigestValue))
    (hasE : 567 ≤ k → Unique record (.inl (x.blocks digest y).1) e)
    (hasT : 474 ≤ k → Unique record (.inr (x.blocks digest y).2) t) :
    resolve record (masked (request (x.restored (replies e t) y) k) e t) =
      some (request (x.restored (replies e t) y) k) := by
  let pub := x.publicFor (replies e t) y
  have layout : pub.layout = layout24 x.plan.zMax x.plan.rice := rfl
  obtain ⟨ms, full, z, b, n, h⟩ := ofReplay K pub x.proof layout ok
  have blocks := x.blocks_eq digest y e t h
  let wire := x.restored (replies e t) y
  have data (j : ℕ) (_ : j ≤ k) :
      (wire.pages j).data.2 = CanonicalData.pages pub.sealed x.proof ms full z x.row j := by
    unfold wire
    rw [x.restore_eq (replies e t) y h.checkpoints]
    rfl
  change resolve record (masked (request wire k) e t) = some (request wire k)
  rw [queried.1, queried.2, blocks]
  rw [queried.1, blocks] at hasE
  rw [queried.2, blocks] at hasT
  exact complete_pages h hash record x.row wire.pages k hk data hasE hasT

end Job

#audit_axioms ProtogaLattice.Akita.Fresh24.Factored.Small.Ideal.Short.Job.blocks_eq
#audit_axioms ProtogaLattice.Akita.Fresh24.Factored.Small.Ideal.Short.Job.resolved
end
end ProtogaLattice.Akita.Fresh24.Factored.Small.Ideal.Short
