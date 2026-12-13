import W24OpeningJob
import W24MaskedPages

set_option autoImplicit false
set_option maxRecDepth 16384
set_option maxHeartbeats 1200000
namespace ProtogaLattice.Akita.Fresh24.Factored.Small.Ideal.Short.Job

open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Replay
open Replayer W24Terminal W24Link
open W24Link.Work.Law (Stage stage)
open Raw.Input (messages)
open ProtogaLattice.Exec

attribute [local instance] Circuit.fact_nonSquare_v1
attribute [local irreducible] Circuit.CompactLane.rowsOf Circuit.CompactLane.slotOn Circuit.CompactLane.slotFC
attribute [local irreducible] compact masked Bytes.array

noncomputable section

local instance : Algebra Zq PrefixLaw.K := inferInstanceAs (Algebra (ZMod Memory.fieldModulus) PrefixLaw.K)
local instance : Degree2 PrefixLaw.K := challengeDegreeTwo


variable {Id : Type} (x : Job Id) (digest : ByteArray → ByteArray) (y : Coupling.Y)

theorem pending_retag (other : ByteArray → ByteArray) (log : Log) (j : ℕ) :
    (x.pending digest y log).pages j = (x.pending other y log).pages j := by
  let pub := (x.publicFor other y).sealed
  have layout : pub.layout = layout24 x.plan.zMax x.plan.rice := rfl
  have swap : (x.publicFor digest y).sealed = pub.withDigest digest := rfl
  simp only [pending, swap]
  split
  · rfl
  · rw [messages_withDigest, fromLog_withDigest layout, nextCells_withDigest layout,
      nonce32_withDigest layout]
    rfl

private theorem suffix_pages
    (ok : verifyProof (x.publicFor digest y) x.proof = .verdict .accept)
    (i : Stage) (u : Coupling.Y) (prior : ∀ j : Stage, j.val < i.val → u j = y j)
    (k : ℕ) (le : k ≤ stage i) :
    erase k ((x.pending digest u []).pages k) =
      erase k ((x.restored digest y).pages k) := by
  by_cases lt : k < 75
  · simp only [pending, ite_eq_left lt, x.initial_eq digest y k lt]
  have high : k < 568 := le.trans_lt (Nat.add_lt_add_left i.isLt 75)
  have same : ∀ j : Stage, stage j < k → y j = u j :=
    fun j h => (prior j (Nat.lt_of_add_lt_add_left (h.trans_le le))).symm
  let pub := x.publicFor digest y
  have layout : pub.layout = layout24 x.plan.zMax x.plan.rice := rfl
  have checked := verifyProof_scripted ((verifyProof_accept_iff pub _).mp ok).2
  have initial : pub.sealed.sponge = Timeline.sponge y := rfl
  obtain ⟨ms, full, z, b, n, h⟩ := ofReplay PrefixLaw.K pub x.proof layout ok
  let other := {pub.sealed with sponge := Timeline.sponge u}
  have seen : messages other x.proof = ms := by
    change messages pub.sealed x.proof = ms
    rw [messages, h.checkpoints.decoded]
  have data := CausalData.fromLog_eq initial layout checked h.checkpoints.replayed
    (le_of_not_gt lt) high same [] #[] z x.row
  have ns := CausalData.nonce32_eq initial layout checked h.checkpoints.replayed
    (le_of_not_gt lt) high same
  have cs := Raw.nextCells_eq x.early initial layout checked h.checkpoints.replayed
    (le_of_not_gt lt) high same
  rw [x.restore_eq digest y h.checkpoints]
  apply erase_fromLog pub.sealed x.proof ms [] (completion pub.sealed (before pub.sealed x.proof ms) full)
    z x.row high
  all_goals simp only [pending, ite_eq_right lt, show (x.publicFor digest u).sealed = other from rfl,
    seen, assemble]
  · exact cs
  · exact ns
  · rfl
  · exact data
  · rfl

variable (e t : DigestValue)

private theorem tags
    (ok : verifyProof (x.publicFor (replies e t) y) x.proof = .verdict .accept) (i : Stage) (u : Coupling.Y)
    (prior : ∀ j : Stage, j.val < i.val → u j = y j) :
    let pub := (x.publicFor digest u).sealed
    let proof := x.proof
    let ms := messages pub proof
    (567 ≤ stage i → tag (terminalMessagesIn (atStage pub proof ms 492) 6).eDigest = e) ∧
    (474 ≤ stage i → tag (terminalMessagesIn (atStage pub proof ms 399) 6).tDigest = t) := by
  let pub := x.publicFor (replies e t) y
  let plan := x.plan
  let proof := x.proof
  have layout : pub.layout = layout24 plan.zMax plan.rice := rfl
  have initial : pub.sealed.sponge = Timeline.sponge y := rfl
  have checked := verifyProof_scripted ((verifyProof_accept_iff pub proof).mp ok).2
  obtain ⟨ms, full, z, b, n, h⟩ := ofReplay PrefixLaw.K pub proof layout ok
  let other := { pub.sealed with sponge := Timeline.sponge u }
  have seen : messages other proof = ms := by
    change messages pub.sealed proof = ms
    rw [messages, h.checkpoints.decoded]
  have high : stage i < 568 := Nat.add_lt_add_left i.isLt 75
  have same : ∀ j : Stage, stage j < stage i → y j = u j :=
    fun j lt => (prior j (Nat.lt_of_add_lt_add_left lt)).symm
  have stable (j : ℕ) (le : j ≤ stage i) :
      terminalMessagesIn (atStage (other.withDigest digest) proof ms (j - 75)) 6 =
        terminalMessagesIn (atStage pub.sealed proof ms (j - 75)) 6 := by
    have ly : other.layout = layout24 plan.zMax plan.rice := rfl
    rw [atStage_withDigest ly]
    change terminalMessagesIn (Work.state other proof ms (Work.index j)) 6 = _
    have rep := (CausalState.replace initial layout checked h.checkpoints.replayed
      (Nat.le_add_right 75 i.val) high same _ (CausalData.index_mono le high)).2
    rw [show Work.state other proof ms (Work.index j) = _ from rep]
    rfl
  have transmitted := (CausalData.transmitted_iff h).mpr h.record.digests
  intro p q m
  have swap : p = other.withDigest digest := rfl
  have read : m = ms := seen
  rw [swap, read]
  constructor
  · intro late
    rw [show terminalMessagesIn (atStage (other.withDigest digest) q ms 492) 6 = _
      from stable 567 late, ← transmitted.2]
    change tag (replies e t (eInput b.e)) = _
    rw [replies, size_eInput, ite_eq_left (by decide), tag_array]
  · intro late
    rw [show terminalMessagesIn (atStage (other.withDigest digest) q ms 399) 6 = _
      from stable 474 late, ← transmitted.1]
    change tag (replies e t (tInput terminal b.t)) = _
    rw [replies, size_tInput, ite_eq_right (by decide), tag_array]

theorem suffix_key
    (ok : verifyProof (x.publicFor (replies e t) y) x.proof = .verdict .accept) (i : Stage) (u : Coupling.Y)
    (prior : ∀ j : Stage, j.val < i.val → u j = y j) :
    x.suffix digest i u = masked (request (x.restored (replies e t) y) (stage i)) e t := by
  have high : stage i < 568 := Nat.add_lt_add_left i.isLt 75
  have seen := tags x digest y e t ok i u prior
  refine masked_congr (x.pending digest u []).pages (x.restored (replies e t) y).pages
    (stage i) high.le ?_ seen.1 seen.2
  intro k le
  rw [x.pending_retag digest u (replies e t)]
  exact suffix_pages x (replies e t) y ok i u prior k le

#audit_axioms ProtogaLattice.Akita.Fresh24.Factored.Small.Ideal.Short.Job.pending_retag
#audit_axioms ProtogaLattice.Akita.Fresh24.Factored.Small.Ideal.Short.Job.suffix_key

end
end ProtogaLattice.Akita.Fresh24.Factored.Small.Ideal.Short.Job
