import W24CanonicalDataPages

set_option autoImplicit false
set_option maxRecDepth 16384
set_option maxHeartbeats 2400000

namespace ProtogaLattice.Akita.Fresh24.W24Link.CanonicalData

open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Replay
open Replayer
open W24Terminal

noncomputable section

variable {E : Type} [Field E] [Algebra Zq E] [Degree2 E]

structure Matches (pub : Public) (proof : ByteArray) (messages : Array Replay.Message)
    (log : Log) (z : Array ℤ) (n : ℕ) (row : Row E 3 7 7 7) (v : ℕ → Data E) : Prop where
  root : (v 75).opening₀ = rootOpening pub proof messages
  point : (v 75).row₀ = row
  carry : PageCarry id v
  first : OffloadPayload pub proof messages (v 150)
  second : FoldPayload pub proof messages packing.opening 2 (v 223).commit₂ (v 223).opening₂
  fields₃ : FoldPayload pub proof messages trace₃.opening 3 (v 310).commit₃ (v 310).opening₃
  fields₄ : FoldPayload pub proof messages trace₄.opening 4 (v 395).commit₄ (v 395).opening₄
  fields₅ : FoldPayload pub proof messages trace₅.opening 5 (v 473).commit₅ (v 473).opening₅
  result₀ : ((v 149).witnessRow.result, (v 149).prefixRow.result) =
    (foldResult E (foldState pub proof messages 0) 0, prefixResult E (foldState pub proof messages 0))
  result₁ : (v 223).row₂.result = foldResult E (foldState pub proof messages 1) 1
  result₂ : (v 310).row₃.tensor (v 310).scale₃ =
    tensorResult E (tensorState pub proof messages (some .third)) 2
  result₃ : (v 395).row₄.tensor (v 395).scale₄ =
    tensorResult E (tensorState pub proof messages (some .fourth)) 3
  result₄ : (v 473).row₅.tensor (v 473).scale₅ =
    tensorResult E (tensorState pub proof messages (some .fifth)) 4
  result₅ : (v 567).rowL.tensor (v 567).scaleL = tensorResult E (tensorState pub proof messages none) 5
  early : (v 474).state = stateFrom log (atStage pub proof messages 399)
  late : v 567 = at567 pub proof messages log (v 567)
  lastNonce : ∃ msg, messages[(prior pub proof messages 5).next]? = some msg ∧ msg.data = .nonce n true
  nonceValid : n < Extract.responseTries
  nonceBound : n < 2 ^ 32
  response : (v 568).response = zSource terminal z

variable {pub : Public} {proof : ByteArray} {messages : Array Replay.Message}
    {full : Array Fq} {z : Array ℤ} {log : Log} {n : ℕ} {b : Last}
    {zMax rice : ℕ} (layout : pub.layout = layout24 zMax rice)
    (scripted : script pub.layout pub.plan = .ok pub.ops)

include layout scripted

private theorem fold_payload (proof : ByteArray) (messages : Array Replay.Message)
    {S : Shape} (O : OpeningShape S) (j : Fin 5) :
    FoldPayload pub proof messages O j.succ (handle pub proof messages j S)
      (payloadOf O.chain _ _ (opening pub proof messages j.succ)) := by
  constructor
  · erw [commit_eq layout scripted proof messages j]
    rfl
  · rw [open_eq layout scripted proof messages j.succ]
    rfl

theorem offload_payload (proof : ByteArray) (messages : Array Replay.Message)
    (log : Log) (z : Array ℤ) (row : Row E 3 7 7 7) :
    OffloadPayload pub proof messages (fromLog pub proof messages log z row 150) := by
  constructor
  · erw [commit_eq layout scripted proof messages 0]
    rfl
  · erw [open_eq layout scripted proof messages 1]
    rfl
  · intro g
    rw [weight_eq layout scripted proof messages]
    rfl

variable [Fintype E] [DecidableEq E]

private theorem tensor_row (cp : Checkpoints E pub proof messages full z)
    (t : TraceStage) {a c k : ℕ} (dims : (fold24 t.previous).vars - 1 = a + (c + k)) :
    let x := tensorResult E (current pub proof messages (openPage t.level)) t.previous
    (unpack (x.1, x.2.2) : Row E a 0 c k).tensor x.2.1 =
      tensorResult E (tensorState pub proof messages (some t)) t.previous := by
  rw [tensor_eq layout scripted E proof messages t]
  apply unpack_tensor
  have h := tensor_length layout scripted cp t
  rw [tensor_eq layout scripted E proof messages t] at h
  exact h.trans dims

theorem matched_log (h : Materialized E pub proof messages full z b n log) (row : Row E 3 7 7 7) :
    Matches pub proof messages log z n row (fromLog pub proof messages log z row) where
  root := by rw [fromLog_at75 pub proof messages log z row layout scripted]
  point := rfl
  carry := carry pub proof messages log z row
  first := offload_payload layout scripted proof messages log z row
  second := fold_payload layout scripted proof messages packing.opening 1
  fields₃ := fold_payload layout scripted proof messages trace₃.opening 2
  fields₄ := fold_payload layout scripted proof messages trace₄.opening 3
  fields₅ := fold_payload layout scripted proof messages trace₅.opening 4
  result₀ := Prod.ext
    (unpack_result (a := 2) (b := 7) (c := 9) (k := 6) _ (witness_length layout scripted h.checkpoints))
    (unpack_result (a := 2) (b := 7) (c := 6) (k := 5) _ (prefix_length layout scripted h.checkpoints))
  result₁ := unpack_result (a := 1) (b := 6) (c := 10) (k := 5) _
    (packing_length layout scripted h.checkpoints)
  result₂ := tensor_row layout scripted h.checkpoints .third (a := 6) (c := 9) (k := 4) (by decide)
  result₃ := tensor_row layout scripted h.checkpoints .fourth (a := 6) (c := 8) (k := 4) (by decide)
  result₄ := tensor_row layout scripted h.checkpoints .fifth (a := 5) (c := 9) (k := 3) (by decide)
  result₅ := h.tensor (fromLog pub proof messages log z row 474)
  early := rfl
  late := rfl
  lastNonce := h.grinding.response
  nonceValid := h.grinding.valid
  nonceBound := h.grinding.valid.trans (by decide)
  response := rfl

theorem matched (h : Materialized E pub proof messages full z b n
    (completion pub (before pub proof messages) full)) (row : Row E 3 7 7 7) :
    Matches pub proof messages (completion pub (before pub proof messages) full) z n row
      (pages pub proof messages full z row) :=
  matched_log layout scripted h row

omit scripted in
theorem of_accept (accepted : verifyProof pub proof = .verdict .accept) (row : Row E 3 7 7 7) :
    ∃ ms setup response last nonce,
      Materialized E pub.sealed proof ms setup response last nonce
        (completion pub.sealed (before pub.sealed proof ms) setup) ∧
      Matches pub.sealed proof ms (completion pub.sealed (before pub.sealed proof ms) setup)
        response nonce row (pages pub.sealed proof ms setup response row) := by
  obtain ⟨ms, setup, response, last, nonce, h⟩ := ofReplay E pub proof layout accepted
  have ok := verifyProof_scripted ((verifyProof_accept_iff pub proof).mp accepted).2
  exact ⟨ms, setup, response, last, nonce, h, matched (pub := pub.sealed) layout ok h row⟩

def nonce32 (pub : Public) (proof : ByteArray) (messages : Array Replay.Message) (k : ℕ) : Fin (2 ^ 32) :=
  if ∃ j : Fin 7, Work.start j = k then
    Fin.ofNat _ (Work.nonce messages (Work.state pub proof messages (Work.index k - 1)))
  else 0

theorem value_at_start (replayed : (replay pub pub.ops proof messages).1 = none) (j : Fin 7) :
    (nonce32 pub proof messages (Work.start j)).val =
      Work.nonce messages (Work.state pub proof messages (Work.index (Work.start j) - 1)) := by
  have lt := Work.lowResponse
    (replay_step_ok pub proof messages replayed (Work.responseOp layout scripted j)).2
  rw [nonce32, ite_eq_left (show ∃ i : Fin 7, Work.start i = Work.start j from ⟨j, rfl⟩)]
  exact Nat.mod_eq_of_lt (lt.trans (by decide))

theorem response_nonce (h : Materialized E pub proof messages full z b n log) :
    (nonce32 pub proof messages 567).val = n := by
  have erased : pub.ops.toList.map Op.erase = skeleton (layout24 0 0) := by
    rw [script_erase (layout ▸ scripted)]; rfl
  have cut : Work.index (Work.start 6) - 1 = pub.ops.size - 5 := by
    rw [size_skeleton erased]
    decide +kernel
  change (nonce32 pub proof messages (Work.start 6)).val = n
  rw [value_at_start layout scripted h.checkpoints.replayed 6, cut]
  change Work.nonce messages (prior pub proof messages 5) = n
  obtain ⟨m, found, sent⟩ := h.grinding.response
  rw [Work.nonce, found]
  simp only [sent]

theorem lastNonce (h : Materialized E pub proof messages full z b n log) :
    ∃ msg, messages[(prior pub proof messages 5).next]? = some msg ∧
      msg.data = .nonce (nonce32 pub proof messages 567).val true := by
  rw [response_nonce layout scripted h]
  exact h.grinding.response

#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.CanonicalData.offload_payload
#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.CanonicalData.matched_log
#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.CanonicalData.matched
#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.CanonicalData.of_accept
#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.CanonicalData.value_at_start
#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.CanonicalData.response_nonce
#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.CanonicalData.lastNonce

end
end ProtogaLattice.Akita.Fresh24.W24Link.CanonicalData
