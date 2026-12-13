import W24ShortVerifier
import W24MaskedPages

set_option autoImplicit false
set_option maxRecDepth 16384
set_option maxHeartbeats 1200000
namespace ProtogaLattice.Akita.Fresh24.Factored.Small.Ideal.Short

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

variable {Id : Type} {cfg : Protocol Id} (v : Result cfg)

theorem pending_retag (u : Coupling.Y) (j : ℕ) :
    (v.reading.packet.pending v.reading.draws [] u).pages j =
      (v.packet.pending v.reading.draws [] u).pages j := by
  let pub := (v.packet.publicFor v.reading.draws u).sealed
  let plan := cfg.schedule v.packet.entry
  have layout : pub.layout = layout24 plan.zMax plan.rice := rfl
  have swap : (v.reading.packet.publicFor v.reading.draws u).sealed = pub.withDigest cfg.digest := rfl
  simp only [Raw.Input.pending, swap]
  split
  · rfl
  · rw [messages_withDigest, fromLog_withDigest layout, nextCells_withDigest layout,
      nonce32_withDigest layout]
    rfl

private theorem erase_pending (x : Raw.Input cfg) (d : DirectBytes.Draws) (u : Coupling.Y)
    (log : Log) (j : ℕ) (hj : j < 568) :
    erase j ((x.pending d [] u).pages j) = erase j ((x.pending d log u).pages j) := by
  by_cases lt : j < 75
  · simp only [Raw.Input.pending, ite_eq_left lt]
  let pub := (x.publicFor d u).sealed
  apply erase_fromLog pub x.proof (messages pub x.proof) [] log #[] (x.row d) hj
  all_goals simp only [Raw.Input.pending, ite_eq_right lt, pub]
  all_goals rfl

private theorem suffix_pages (ok : v.Accepted) (i : Stage) (u : Coupling.Y)
    (prior : ∀ j : Stage, j.val < i.val → u j = v.reading.opening j)
    (k : ℕ) (le : k ≤ stage i) :
    erase k ((v.reading.packet.pending v.reading.draws [] u).pages k) =
      erase k (v.submission.pages k) := by
  have high : k < 568 := le.trans_lt (Nat.add_lt_add_left i.isLt 75)
  rw [pending_retag]
  refine (erase_pending v.packet v.reading.draws u (v.packet.finalLog v.reading.draws v.reading.opening)
    k high).trans ?_
  exact congrArg (erase k) (v.packet.pending_eq _ _ u _ ok.2.2 rfl k high fun j lt =>
    (prior j (Nat.lt_of_add_lt_add_left (lt.trans_le le))).symm)

private theorem tags (ok : v.Accepted) (i : Stage) (u : Coupling.Y)
    (prior : ∀ j : Stage, j.val < i.val → u j = v.reading.opening j) :
    let pub := (v.reading.packet.publicFor v.reading.draws u).sealed
    let proof := v.reading.packet.proof
    let ms := messages pub proof
    (567 ≤ stage i → tag (terminalMessagesIn (atStage pub proof ms 492) 6).eDigest = v.e) ∧
    (474 ≤ stage i → tag (terminalMessagesIn (atStage pub proof ms 399) 6).tDigest = v.t) := by
  let pub := v.packet.publicFor v.reading.draws v.reading.opening
  let plan := cfg.schedule v.packet.entry
  let proof := v.packet.proof
  have layout : pub.layout = layout24 plan.zMax plan.rice := rfl
  have initial : pub.sealed.sponge = Timeline.sponge v.reading.opening := rfl
  have checked := verifyProof_scripted ((verifyProof_accept_iff pub proof).mp ok.2.2).2
  obtain ⟨ms, full, z, b, n, h⟩ := ofReplay PrefixLaw.K pub proof layout ok.2.2
  let other := { pub.sealed with sponge := Timeline.sponge u }
  have seen : messages other proof = ms := by
    change messages pub.sealed proof = ms
    rw [messages, h.checkpoints.decoded]
  have high : stage i < 568 := Nat.add_lt_add_left i.isLt 75
  have same : ∀ j : Stage, stage j < stage i → v.reading.opening j = u j :=
    fun j lt => (prior j (Nat.lt_of_add_lt_add_left lt)).symm
  have stable (j : ℕ) (le : j ≤ stage i) :
      terminalMessagesIn (atStage (other.withDigest cfg.digest) proof ms (j - 75)) 6 =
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
  have swap : p = other.withDigest cfg.digest := rfl
  have read : m = ms := seen
  rw [swap, read]
  constructor
  · intro late
    rw [show terminalMessagesIn (atStage (other.withDigest cfg.digest) q ms 492) 6 = _
      from stable 567 late, ← transmitted.2]
    change tag (v.replies (eInput b.e)) = _
    rw [Result.replies, size_eInput, ite_eq_left (by decide), tag_array]
  · intro late
    rw [show terminalMessagesIn (atStage (other.withDigest cfg.digest) q ms 399) 6 = _
      from stable 474 late, ← transmitted.1]
    change tag (v.replies (tInput terminal b.t)) = _
    rw [Result.replies, size_tInput, ite_eq_right (by decide), tag_array]

theorem suffix_key (ok : v.Accepted) (i : Stage) (u : Coupling.Y)
    (prior : ∀ j : Stage, j.val < i.val → u j = v.reading.opening j) :
    suffix v.reading.packet v.reading.draws i u = masked (request v.submission (stage i)) v.e v.t := by
  have high : stage i < 568 := Nat.add_lt_add_left i.isLt 75
  have t := tags v ok i u prior
  exact masked_congr (v.reading.packet.pending v.reading.draws [] u).pages v.submission.pages
    (stage i) high.le (suffix_pages v ok i u prior) t.1 t.2

#audit_axioms ProtogaLattice.Akita.Fresh24.Factored.Small.Ideal.Short.pending_retag
#audit_axioms ProtogaLattice.Akita.Fresh24.Factored.Small.Ideal.Short.suffix_key

end
end ProtogaLattice.Akita.Fresh24.Factored.Small.Ideal.Short
