import W24ReplayFoldRoot
import W24ReplayFoldChecks

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 2000000

namespace ProtogaLattice.Akita.Fresh24.W24Link

open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Extract
open NightstreamFPrime.Spec.Compression.Akita.Replay
open NightstreamFPrime.Spec.Checkpoint
open Replayer

noncomputable section

open ProtogaLattice.Exec
attribute [local instance] Circuit.fact_nonSquare_v1
local notation "K" => Fq2 Memory.fieldModulus 2
local instance : Algebra Zq K := inferInstanceAs (Algebra (ZMod Memory.fieldModulus) K)
local instance : Degree2 K := challengeDegreeTwo

open DirectBytes (Widths Draws)
open Starstream (Registration Transcript opening registered)

/-- The linked transcript must present the Fiat–Shamir draws, work and wire data.
The six fold games follow from accepted replay. The terminal check is separate. -/
theorem verifier_of_linked (s : Supply)
    {zMax rice : ℕ} (pub : Public) (proof : ByteArray)
    (layout : pub.layout = layout24 zMax rice)
    (accepted : verifyProof pub proof = .verdict .accept)
    {messages : Array Message} (decoded : decode pub.ops proof = .ok (messages, 0))
    {raw : ByteArray} {widths : Widths} {tails : Factored.Tails}
    {a : Factored.Argument raw widths tails} {draws : Draws}
    {Id A : Type} [Registration A] {registry : Id → A} {p : Transcript Id} {version : Factored.Version}
    (link : a.Linked draws registry p version)
    (ok : a.Checked (registered registry (p.wire 0)) draws)
    (group : pub.groups = #[(a.expand draws).statement draws])
    (key : RootKeys s pub.sealed proof messages)
    (opened : (opening (p.wire 75)).opening₀ = rootOpening pub.sealed proof messages)
    (present : FoldPresentation s Page.read opening Starstream.commitment p pub.sealed proof messages)
    (links : FoldLinks opening p)
    (lastRun : terminalChecks s Page.read opening p) :
    (Starstream.experiment registry s).accept p := by
  obtain ⟨_, ms, full, z, cp⟩ := checkpointsOfAccept K pub proof layout accepted
  have same : ms = messages := congrArg Prod.fst (Except.ok.inj (cp.decoded.symm.trans decoded))
  subst ms
  have scripted := verifyProof_scripted ((verifyProof_accept_iff pub proof).mp accepted).2
  have rootMatch := rootStatement_of_linked s pub proof layout accepted decoded link group key opened
  apply (a.verifier_iff_suffix draws registry p s link ok).mpr
  have checks := checks_of_checkpoints (E := K) (pub := pub.sealed)
    (value := Starstream.value) (point := Starstream.point)
    layout scripted cp rootMatch rfl rfl present links lastRun
  exact checks

#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.verifier_of_linked

end
end ProtogaLattice.Akita.Fresh24.W24Link
