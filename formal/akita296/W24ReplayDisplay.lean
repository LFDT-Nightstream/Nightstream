import W24ReplayPages

set_option autoImplicit false
set_option maxRecDepth 16384
set_option maxHeartbeats 2000000
namespace ProtogaLattice.Akita.Fresh24.Factored.Small.Ideal.Raw

open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Extract (Page)
open NightstreamFPrime.Spec.Compression.Akita.Replay
open ProtogaLattice.Exec
open W24Terminal Replayer
open Starstream (Transcript Oracle opening commitment)
open W24Link hiding opening
open W24Link.PrefixLaw (K)
open DirectBytes (Draws)
attribute [local instance] Circuit.fact_nonSquare_v1
attribute [local irreducible] Circuit.CompactLane.rowsOf Circuit.CompactLane.slotOn Circuit.CompactLane.slotFC

noncomputable section
local instance : Algebra Zq K := inferInstanceAs (Algebra (ZMod Memory.fieldModulus) K)
local instance : Degree2 K := challengeDegreeTwo

variable {Id : Type} {cfg : Protocol Id} {s : Supply}
    {pub : Public} {proof : ByteArray} {ms : Array Replay.Message}
    {full : Array Fq} {z : Array ℤ} {n : ℕ} {b : Last}
    {row : W24Link.Row K 3 7 7 7} {log : Log} {zMax rice : ℕ}

theorem matched {v w : ℕ → W24Link.Data K}
    (h : CanonicalData.Matches pub proof ms log z n row v) (eq : ∀ k ≤ 568, w k = v k) :
    CanonicalData.Matches pub proof ms log z n row w := by
  have carry : PageCarry id w := by
    have hh := h.carry
    cases hh
    constructor <;> simp (disch := decide) only [id, eq] <;> assumption
  refine ⟨?_, ?_, carry, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_,
    h.lastNonce, h.nonceValid, h.nonceBound, ?_⟩
  all_goals rw [eq _ (by decide)]
  · exact h.root
  · exact h.point
  · exact h.first
  · exact h.second
  · exact h.fields₃
  · exact h.fields₄
  · exact h.fields₅
  · exact h.result₀
  · exact h.result₁
  · exact h.result₂
  · exact h.result₃
  · exact h.result₄
  · exact h.result₅
  · exact h.early
  · exact h.late
  · exact h.response

namespace Input

variable (x : Input cfg) (d : Draws) (y : Coupling.Y)

theorem display (pin : Sealed.Pinned s)
    (accepted : verifyProof (x.publicFor d y) x.proof = .verdict .accept)
    (h : Materialized K (x.publicFor d y).sealed x.proof ms full z b n
      (completion (x.publicFor d y).sealed (before (x.publicFor d y).sealed x.proof ms) full)) :
    Display s (x.restored d y) (x.publicFor d y).sealed x.proof ms full z := by
  let pub := x.publicFor d y
  let plan := cfg.schedule x.entry
  have layout : pub.layout = layout24 plan.zMax plan.rice := rfl
  have scriptOK := verifyProof_scripted ((verifyProof_accept_iff pub _).mp accepted).2
  let log := completion pub.sealed (before pub.sealed x.proof ms) full
  let sub := x.assemble d pub.sealed ms log z
  let table : Oracle Id := fun _ => Classical.arbitrary Ideal.Reply
  let p := frame sub table
  have w : ∀ k ≤ 568, p.wire k = sub.pages k := fun _ le => wire sub table le
  have bound := replayKeys s pub x.proof ms K pin.1
  have data : CanonicalData.Matches pub.sealed x.proof ms log z n (x.row d) (fun k => opening (p.wire k)) := by
    apply matched (CanonicalData.matched layout scriptOK h (x.row d))
    intro k le
    rw [w k le]
    rfl
  have parts : Canonical.Slices (x.early d) pub.sealed x.proof ms (fun k => (p.wire k).cells) := by
    apply Canonical.Slices.congr _ _ _ _ (Canonical.slices (E := K) (x.early d) pub.sealed x.proof ms)
    intro k le
    rw [w k (by omega)]
    rfl
  have rootMatch := rootStatement_of_group s opening commitment (p.wire 75) pub x.proof layout
    accepted h.checkpoints.decoded (commitment := x.body.witness.payload)
    (rho := List.ofFn d.main) (v := x.body.value) rfl bound.rootKeys
    (by rw [w _ (by decide)]; rfl) data.root
    (by rw [data.point]; exact congrArg Prod.fst (x.row_result d))
    (by rw [data.point]; exact congrArg Prod.snd (x.row_result d))
  rw [x.restore_eq d y h.checkpoints]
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

end Input
#audit_axioms ProtogaLattice.Akita.Fresh24.Factored.Small.Ideal.Raw.matched
#audit_axioms ProtogaLattice.Akita.Fresh24.Factored.Small.Ideal.Raw.Input.display
end
end ProtogaLattice.Akita.Fresh24.Factored.Small.Ideal.Raw
