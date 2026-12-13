import W24MaskedAddressComplete
import W24CausalDataLog

set_option autoImplicit false
set_option maxRecDepth 16384
set_option maxHeartbeats 800000

namespace ProtogaLattice.Akita.Fresh24.Factored.Small.Ideal.Short

open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Replay
open Replayer
open ProtogaLattice.Exec
open W24Link (Data)
open W24Link.PrefixLaw (K)
open W24Link.CanonicalData (fromLog)
open W24Terminal
attribute [local instance] Circuit.fact_nonSquare_v1
local instance : Algebra Zq K := inferInstanceAs (Algebra (ZMod Memory.fieldModulus) K)
local instance : Degree2 K := challengeDegreeTwo

noncomputable section

variable {Id : Type} {pub : Public} {proof : ByteArray} {ms : Array Replay.Message}
  {full : Array Fq} {z : Array ℤ} {b : Last} {n : ℕ} {log : Log}

private theorem skip {j n : ℕ} {a c d : Data K} (high : n ≤ j → c = d) :
    (if j < n then a else c) = (if j < n then a else d) := by
  split
  · rfl
  · exact high (by omega)

private theorem at474 (row : W24Link.Row K 3 7 7 7) {j : ℕ} (lo : 474 ≤ j) (hi : j < 567) :
    fromLog pub proof ms log z row j = fromLog pub proof ms log z row 474 := by
  iterate 13
    apply Eq.trans (ite_eq_right (by omega))
  exact ite_eq_left hi

private theorem early (log log' : Log) (row : W24Link.Row K 3 7 7 7) {j : ℕ} (hi : j < 474) :
    fromLog pub proof ms log z row j = fromLog pub proof ms log' z row j := by
  iterate 13
    apply skip
    intro
  omega

variable (h : Materialized K pub proof ms full z b n (completion pub (before pub proof ms) full))

include h in
theorem e_pages (row : W24Link.Row K 3 7 7 7) (w : Starstream.Message Id) {j : ℕ}
    (hj : j < 568) (late : 567 ≤ j) (hw : w.data.2 = W24Link.CanonicalData.pages pub proof ms full z row j) :
    eOf w = b.e := by
  have eq : j = 567 := by omega
  subst j
  rw [eOf, hw]
  exact congrFun (h.reads (W24Link.CanonicalData.pages pub proof ms full z row 474)).partials last

include h in
theorem t_pages (row : W24Link.Row K 3 7 7 7) (w : Starstream.Message Id) {j : ℕ}
    (hj : j < 568) (late : 474 ≤ j) (hw : w.data.2 = W24Link.CanonicalData.pages pub proof ms full z row j) :
    tOf w = fun r : Fin terminal.innerRank => b.t r.val := by
  rw [tOf, hw]
  have sent := (h.reads (W24Link.CanonicalData.pages pub proof ms full z row 474)).state
  rcases lt_or_ge j 567 with low | high
  · rw [W24Link.CanonicalData.pages, at474 row late low]
    exact congrFun ((h.repeated (W24Link.CanonicalData.pages pub proof ms full z row 474)).symm.trans sent) last
  · have eq : j = 567 := by omega
    subst j
    exact congrFun sent last

private theorem without_last {A : Type} [Zero A] (f g : Fin terminal.blocks → A)
    (same : ∀ i : Fin terminal.blocks, i.val < terminal.blocks - 1 → f i = g i) :
    Function.update f last 0 = Function.update g last 0 := by
  funext i
  by_cases eq : i = last
  · subst i
    simp only [Function.update_self]
  rw [Function.update_of_ne eq, Function.update_of_ne eq]
  apply same
  have ne : i.val ≠ terminal.blocks - 1 := fun h => eq (Fin.ext h)
  omega

private theorem erase_state (s : Replayer) (log log' : Log) :
    Function.update (stateFrom log s) last 0 = Function.update (stateFrom log' s) last 0 := by
  apply without_last
  intro i hi
  funext r
  simp only [stateFrom, stateOf, ite_eq_left hi]

private theorem erase_partial (s : Replayer) (log log' : Log) :
    Function.update (partialsOf terminal (terminalMessagesIn s 6) (W24Terminal.lookup log s).e) last 0 =
    Function.update (partialsOf terminal (terminalMessagesIn s 6) (W24Terminal.lookup log' s).e) last 0 := by
  apply without_last
  intro i hi
  simp only [partialsOf, ite_eq_left hi]

private def redact (j : ℕ) (x : Data K) : Data K :=
  { x with
    partials := if 567 ≤ j then Function.update x.partials last 0 else x.partials
    state := if 474 ≤ j then Function.update x.state last 0 else x.state }

private theorem erase_late (s prior : Replayer) (log log' : Log) (v : Data K) :
    redact 567 (fill s (W24Terminal.lookup log s) { v with state := stateFrom log prior }) =
      redact 567 (fill s (W24Terminal.lookup log' s) { v with state := stateFrom log' prior }) :=
  congrArg₂ (fun t e => { v with
    state := t, partials := e, rowL := W24Terminal.row K s, scaleL := factor K s })
    (erase_state s log log') (erase_partial s log log')

variable (pub proof ms)

private theorem redact_fromLog (log log' : Log) (z : Array ℤ) (row : W24Link.Row K 3 7 7 7)
    {j : ℕ} (hj : j < 568) :
    redact j (fromLog pub proof ms log z row j) = redact j (fromLog pub proof ms log' z row j) := by
  rcases lt_or_ge j 474 with lo | hi
  · rw [early log log' row lo]
  rcases lt_or_ge j 567 with lo' | hi'
  · rw [at474 row hi lo', at474 row hi lo']
    simp only [redact, ite_eq_left hi, ite_eq_right (Nat.not_le.mpr lo')]
    exact congrArg (fun t => { fromLog pub proof ms log z row 473 with state := t })
      (erase_state (atStage pub proof ms 399) log log')
  · have eq : j = 567 := by omega
    subst j
    exact erase_late (atStage pub proof ms 492) (atStage pub proof ms 399) log log'
      (fromLog pub proof ms log z row 473)

theorem erase_fromLog (log log' : Log) (z : Array ℤ) (row : W24Link.Row K 3 7 7 7)
    {j : ℕ} (hj : j < 568) (w w' : Starstream.Message Id)
    (data : w.data.1 = w'.data.1) (cells : w.cells = w'.cells) (nonce : w.nonce = w'.nonce)
    (requests : w.requests = w'.requests)
    (hw : w.data.2 = fromLog pub proof ms log z row j)
    (hw' : w'.data.2 = fromLog pub proof ms log' z row j) :
    erase j w = erase j w' := by
  change (⟨(w.data.1, redact j w.data.2), w.cells, w.nonce, w.requests⟩ : Starstream.Message Id) =
    ⟨(w'.data.1, redact j w'.data.2), w'.cells, w'.nonce, w'.requests⟩
  rw [hw, hw', data, cells, nonce, requests, redact_fromLog pub proof ms log log' z row hj]

variable {pub proof ms}

include h in
theorem complete_pages (hash : Hash) (record : List (Input × DigestValue))
    (row : W24Link.Row K 3 7 7 7) (w : ℕ → Starstream.Message Id) (k : ℕ) (hk : k < 568)
    (hw : ∀ j ≤ k, (w j).data.2 = W24Link.CanonicalData.pages pub proof ms full z row j)
    (le : 567 ≤ k → Unique record (.inl b.e) (hash (.inl b.e)))
    (lt : 474 ≤ k → Unique record (.inr (fun i => b.t i.val)) (hash (.inr (fun i => b.t i.val)))) :
    resolve record (masked (Pages.request 568 w k) (hash (.inl b.e))
      (hash (.inr (fun i => b.t i.val)))) = some (Pages.request 568 w k) :=
  complete hash record w k hk b.e (fun i => b.t i.val)
    (fun j hj late => e_pages h row (w j) (hj.trans_lt hk) late (hw j hj))
    (fun j hj late => t_pages h row (w j) (hj.trans_lt hk) late (hw j hj)) le lt

#audit_axioms ProtogaLattice.Akita.Fresh24.Factored.Small.Ideal.Short.e_pages
#audit_axioms ProtogaLattice.Akita.Fresh24.Factored.Small.Ideal.Short.t_pages
#audit_axioms ProtogaLattice.Akita.Fresh24.Factored.Small.Ideal.Short.erase_fromLog
#audit_axioms ProtogaLattice.Akita.Fresh24.Factored.Small.Ideal.Short.complete_pages

end
end ProtogaLattice.Akita.Fresh24.Factored.Small.Ideal.Short
