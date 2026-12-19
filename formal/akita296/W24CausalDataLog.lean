import W24CausalData

set_option autoImplicit false
set_option maxRecDepth 16384
set_option maxHeartbeats 1800000

namespace ProtogaLattice.Akita.Fresh24.W24Link.CausalData

open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Replay
open Replayer
open W24Terminal
open CanonicalData

noncomputable section

variable {pub : Public} {proof : ByteArray} {ms : Array Replay.Message}

variable {E : Type} [Field E] [Fintype E] [DecidableEq E] [Algebra Zq E] [Degree2 E]
  {full : Array Fq} {z : Array ℤ} {b sent : Last} {n : ℕ} {log : Log}

variable (h : Materialized E pub proof ms full z b n (completion pub (before pub proof ms) full))
    (listed : Listed log (before pub proof ms) b) (clean : ¬ Collision log)

include h listed clean in
theorem late_eq (v : Data E) :
    at567 pub proof ms log v = at567 pub proof ms (completion pub (before pub proof ms) full) v := by
  have a := h.stages.reads listed clean v
  have c := h.reads v
  have state := a.state.trans c.state.symm
  have partials := a.partials.trans c.partials.symm
  let t := atStage pub proof ms 492
  change stateOf terminal (terminalMessagesIn t 6) (lookup log t).t =
    stateOf terminal (terminalMessagesIn t 6) (lookup (completion pub (before pub proof ms) full) t).t at state
  change partialsOf terminal (terminalMessagesIn t 6) (lookup log t).e =
    partialsOf terminal (terminalMessagesIn t 6) (lookup (completion pub (before pub proof ms) full) t).e at partials
  exact congrArg₂ (fun x y =>
    { v with state := x, rowL := W24Terminal.row E t, scaleL := factor E t, partials := y }) state partials

include h listed clean in
theorem early_eq :
    stateFrom log (atStage pub proof ms 399) =
      stateFrom (completion pub (before pub proof ms) full) (atStage pub proof ms 399) := by
  rw [h.stages.repeatedState log, h.stages.repeatedState (completion pub (before pub proof ms) full)]
  exact congrArg Data.state (late_eq h listed clean (CanonicalData.initial (blank E)))

include h listed clean in
theorem listed_eq (row : Row E 3 7 7 7) :
    fromLog pub proof ms log z row = pages pub proof ms full z row :=
  fromLog_congr (early_eq h listed clean) (late_eq h listed clean) z row

include h listed in
theorem listed_eq_or_collision (row : Row E 3 7 7 7) :
    fromLog pub proof ms log z row = pages pub proof ms full z row ∨ Collision log := by
  by_cases bad : Collision log
  · exact .inr bad
  exact .inl (listed_eq h listed bad row)

def pairLog (pub : Public) (sent : Last) : Log :=
  [(eInput sent.e, pub.digest (eInput sent.e)),
    (tInput terminal sent.t, pub.digest (tInput terminal sent.t))]

def Conflict (pub : Public) (x y : ByteArray) : Prop :=
  x.size = y.size ∧ x ≠ y ∧ pub.digest x = pub.digest y

def PairConflict (pub : Public) (sent b : Last) : Prop :=
  Conflict pub (eInput sent.e) (eInput b.e) ∨
    Conflict pub (tInput terminal sent.t) (tInput terminal b.t)

theorem pair_completion (found : Reconstructed pub (before pub proof ms) full b) :
    pairLog pub b = (completion pub (before pub proof ms) full) := by
  obtain ⟨e, t, blocks, he, ht⟩ := found
  unfold completion pairLog
  rw [blocks, he, ht]

include h in
theorem log_eq_or_collision (valid : Digests pub (before pub proof ms) sent) :
    pairLog pub sent = (completion pub (before pub proof ms) full) ∨ PairConflict pub sent b := by
  have correct := h.record.digests
  by_cases e : eInput sent.e = eInput b.e
  · by_cases t : tInput terminal sent.t = tInput terminal b.t
    · left
      rw [← pair_completion h.record.reconstructed, pairLog, pairLog, e, t]
    · exact .inr (.inr ⟨by rw [size_tInput, size_tInput], t, valid.2.trans correct.2.symm⟩)
  · exact .inr (.inl ⟨by rw [size_eInput, size_eInput], e, valid.1.trans correct.1.symm⟩)

include h in
theorem pair_eq_or_collision (valid : Digests pub (before pub proof ms) sent) (row : Row E 3 7 7 7) :
    fromLog pub proof ms (pairLog pub sent) z row = pages pub proof ms full z row ∨
      PairConflict pub sent b :=
  (log_eq_or_collision h valid).imp_left (fun eq => congrArg (fun l => fromLog pub proof ms l z row) eq)

include h in
theorem pair_eq (valid : Digests pub (before pub proof ms) sent) (none : ¬ PairConflict pub sent b)
    (row : Row E 3 7 7 7) :
    fromLog pub proof ms (pairLog pub sent) z row = pages pub proof ms full z row :=
  (pair_eq_or_collision h valid row).resolve_right none

def Transmitted (pub : Public) (proof : ByteArray) (ms : Array Replay.Message) (sent : Last) :=
  pub.digest (tInput terminal sent.t) = (terminalMessagesIn (atStage pub proof ms 399) 6).tDigest ∧
  pub.digest (eInput sent.e) = (terminalMessagesIn (atStage pub proof ms 492) 6).eDigest

include h in
theorem transmitted_iff :
    Transmitted pub proof ms sent ↔ Digests pub (before pub proof ms) sent := by
  unfold Transmitted Digests
  rw [h.stages.firstDigest, h.stages.sentDigest, and_comm]

include h in
theorem transmitted_eq_or_collision (valid : Transmitted pub proof ms sent) (row : Row E 3 7 7 7) :
    fromLog pub proof ms (pairLog pub sent) z row = pages pub proof ms full z row ∨
      PairConflict pub sent b :=
  pair_eq_or_collision h ((transmitted_iff h).mp valid) row

#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.CausalData.late_eq
#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.CausalData.early_eq
#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.CausalData.listed_eq
#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.CausalData.listed_eq_or_collision
#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.CausalData.pair_completion
#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.CausalData.log_eq_or_collision
#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.CausalData.pair_eq_or_collision
#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.CausalData.pair_eq
#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.CausalData.transmitted_iff
#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.CausalData.transmitted_eq_or_collision

end
end ProtogaLattice.Akita.Fresh24.W24Link.CausalData
