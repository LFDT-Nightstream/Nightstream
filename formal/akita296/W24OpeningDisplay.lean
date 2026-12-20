import W24OpeningJob
import W24PairedFeed
import W24ReplayDisplay

set_option autoImplicit false
set_option maxRecDepth 16384
set_option maxHeartbeats 2000000
namespace ProtogaLattice.Akita.Fresh24.Factored.Small.Ideal.Short.Job

open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Extract (Page)
open NightstreamFPrime.Spec.Compression.Akita.Replay
open ProtogaLattice.Exec
open W24Terminal Replayer
open Starstream (opening commitment)
open W24Link hiding opening
open W24Link.PrefixLaw (K)
open W24Link.Work.Law (Stage stage)
attribute [local instance] Circuit.fact_nonSquare_v1
attribute [local irreducible] Circuit.CompactLane.rowsOf Circuit.CompactLane.slotOn Circuit.CompactLane.slotFC

noncomputable section
local instance : Algebra Zq K := inferInstanceAs (Algebra (ZMod Memory.fieldModulus) K)
local instance : Degree2 K := challengeDegreeTwo

variable {Id : Type} (x : Job Id) (digest : ByteArray → ByteArray) (y : Coupling.Y)
    (s : W24.SetupVector) (aux : Paired.Tape Id) (table : Starstream.Oracle Id)
    {ms : Array Replay.Message} {full : Array Fq} {z : Array ℤ} {n : ℕ} {b : Last}

theorem display (pin : Sealed.Pinned s)
    (accepted : verifyProof (x.publicFor digest y) x.proof = .verdict .accept)
    (h : Materialized K (x.publicFor digest y).sealed x.proof ms full z b n
      (completion (x.publicFor digest y).sealed (before (x.publicFor digest y).sealed x.proof ms) full)) :
    Display s (x.restored digest y) (x.publicFor digest y).sealed x.proof ms full z := by
  let pub := x.publicFor digest y
  let plan := x.plan
  have layout : pub.layout = layout24 plan.zMax plan.rice := rfl
  have scriptOK := verifyProof_scripted ((verifyProof_accept_iff pub _).mp accepted).2
  let log := completion pub.sealed (before pub.sealed x.proof ms) full
  let sub := x.assemble pub.sealed ms log z
  let table : Starstream.Oracle Id := fun _ => Classical.arbitrary Ideal.Reply
  let p := frame sub table
  have w : ∀ k ≤ 568, p.wire k = sub.pages k := fun _ le => wire sub table le
  have bound := replayKeys s pub x.proof ms K pin.1
  have data : CanonicalData.Matches pub.sealed x.proof ms log z n x.row (fun k => opening (p.wire k)) := by
    apply Raw.matched (CanonicalData.matched layout scriptOK h x.row)
    intro k le
    rw [w k le]
    rfl
  have parts : Canonical.Slices x.early pub.sealed x.proof ms (fun k => (p.wire k).cells) := by
    apply Canonical.Slices.congr _ _ _ _ (Canonical.slices (E := K) x.early pub.sealed x.proof ms)
    intro k le
    rw [w k (by omega)]
    rfl
  have rootMatch := rootStatement_of_group s opening commitment (p.wire 75) pub x.proof layout
    accepted h.checkpoints.decoded (commitment := x.witness)
    (rho := List.ofFn x.point) (v := x.value) rfl bound.rootKeys
    (by rw [w _ (by decide)]; rfl) data.root
    (by rw [data.point]; exact congrArg Prod.fst x.row_result)
    (by rw [data.point]; exact congrArg Prod.snd x.row_result)
  rw [x.restore_eq digest y h.checkpoints]
  change Display s sub pub.sealed x.proof ms full z
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · rw [← frame_pages sub table]; exact data.root
  · intro j
    exact CanonicalData.value_at_start layout scriptOK h.checkpoints.replayed j.castSucc
  · rw [← frame_pages sub table]; exact Canonical.carry data.carry
  · rw [← frame_pages sub table]
    exact Canonical.fields (p := p) layout scriptOK h.checkpoints bound pin.2 rootMatch data parts
  · rw [← frame_pages sub table]; exact data.early
  · rw [← frame_pages sub table]; exact data.late
  · exact CanonicalData.lastNonce layout scriptOK h
  · rw [← frame_pages sub table]; exact data.response

def sourceAt (u : Paired.Block) : (d : Draw) → d.Values
  | .opening i => u.2 i
  | .early _ => Classical.arbitrary _
  | .endOfProof => ()

def openingSource : Source Id := fun a => sourceAt (aux a) (draw a)

theorem opening_emit {d : Draw} {i : Stage} (h : d = .opening i)
    (r : Ideal.Reply) (u : Paired.Block) :
    cast (congrArg Draw.Values h) (d.emit (r, sourceAt u d)) = (Paired.pack d (r, u)).2 i := by
  subst d
  simp only [Paired.pack, Function.update_self]
  rfl

theorem stream_eq (sub : Submission Id) (aux : Paired.Tape Id) (table : Starstream.Oracle Id) :
    stream (feed (openingSource aux) table) sub =
      fun i => (Paired.feed aux table (request sub (stage i))).2 i :=
  funext fun i => opening_emit (suffix_tag sub i) _ (aux (request sub (stage i)))

theorem suffix_checked (pin : Sealed.Pinned s)
    (ok : verifyProof (x.publicFor digest y) x.proof = .verdict .accept)
    (late : ∀ i : Stage, y i = (Paired.feed aux table (request (x.restored digest y) (stage i))).2 i) :
    Suffix s (frame (x.restored digest y) table) := by
  let pub := x.publicFor digest y
  let sub := x.restored digest y
  have layout : pub.layout = layout24 x.plan.zMax x.plan.rice := rfl
  obtain ⟨ms, full, z, _, _, h⟩ := ofReplay K pub x.proof layout ok
  have cp := h.checkpoints
  have scripted := verifyProof_scripted ((verifyProof_accept_iff pub _).mp ok).2
  have source : pub.sealed.sponge = Timeline.sponge (stream (feed (openingSource aux) table) sub) :=
    congrArg Timeline.sponge ((funext late).trans (stream_eq sub aux table).symm)
  have linked := Ideal.inputs sub source layout scripted cp.replayed
  have shown := x.display digest y s pin ok h
  have fields := Display.fields layout scripted (openingSource aux) table cp linked shown
  refine Sealed.suffix_of_group pub x.proof x.witness (List.ofFn x.point) x.value layout
    pin.1 pin.2 rfl ?_ ?_ ?_ ok fields
  · rw [wire _ _ (by decide : 75 ≤ 568)]
    rfl
  · rw [wire _ _ (by decide : 75 ≤ 568)]
    exact congrArg Prod.fst x.row_result
  · rw [wire _ _ (by decide : 75 ≤ 568)]
    exact congrArg Prod.snd x.row_result

#audit_axioms ProtogaLattice.Akita.Fresh24.Factored.Small.Ideal.Short.Job.display
#audit_axioms ProtogaLattice.Akita.Fresh24.Factored.Small.Ideal.Short.Job.opening_emit
#audit_axioms ProtogaLattice.Akita.Fresh24.Factored.Small.Ideal.Short.Job.stream_eq
#audit_axioms ProtogaLattice.Akita.Fresh24.Factored.Small.Ideal.Short.Job.suffix_checked

end
end ProtogaLattice.Akita.Fresh24.Factored.Small.Ideal.Short.Job
