import W24LinkLevels
import W24LinkRun

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 1400000

namespace ProtogaLattice.Akita.Fresh24.W24Link

open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Extract
open NightstreamFPrime.Spec.Checkpoint

noncomputable section

variable {E Wire : Type} [Field E] [Fintype E] [DecidableEq E] [Algebra Zq E] [Degree2 E]
  (s : Supply) (read : Reader Wire) (d : Wire → Data E)
  (payload : Wire → (g : Fin 1) → (root.shape g).Payload)
  (value : Wire → Fin 1 → E) (point : Wire → Fin 1 → List E)


def terminalChecks (p : Path E Wire) : Prop :=
  let st := finalStatement s d (p.wire 567)
  let e := (d (p.wire 567)).partials
  let z := (d (p.wire 568)).response
  read.nonce (p.wire 567) < responseTries ∧
    vecNormSq z ≤ normTerminal.limit ∧
    ∃ reply, p.reply 567 = some reply ∧
      reply none ∈ workZeros (Replay.CodeSlot E) (foldWorkBits 6 (setBits true 64)) ∧
      ∃ c : Fin terminal.blocks → Rq terminal.innerDegree,
        (∀ i, Replay.CodeSlot.kept64 (reply (some (indexL i))) = some (c i)) ∧
        st.matrix.mulVec z = ∑ i, c i • st.state i ∧
        ∑ i, c i * e i = traceContract st.subfield st.position (gadget terminal.sourceBase z) ∧
        st.scale * ∑ i, st.block i * st.functional (e i) = st.value

/-- The suffix of the typed public-coin verifier. The first 75 answers belong to
the application. Each successor handle is sent before the sender's ring reduction
(Akita Figure 4). Wire 149 binds both openings before the two weights are drawn.
The terminal uses the clear messages of §8.2, including the last block. -/
structure Checks (p : Path E Wire) : Prop where
  complete : p.rest.length = 568
  rootPoint : point (p.wire 75) 0 = (d (p.wire 75)).row₀.coords
  rootValue : value (p.wire 75) 0 = (d (p.wire 75)).row₀.value
  setupFold : verifyFold (tier₀ s read d payload) p 75 149
    ((d (p.wire 149)).witnessRow.result, (d (p.wire 149)).prefixRow.result)
  firstHandle : (d (p.wire 149)).commit₁ = (d (p.wire 76)).commit₁
  weightDraw : ∃ reply, p.reply 149 = some reply ∧
    reply none ∈ workZeros (Replay.CodeSlot E) (Root.rootBits 2) ∧
    (d (p.wire 150)).weight = sample (Coord → Replay.CodeSlot E) (Fin 2 → E) (view reply)
  keepPrefix : (d (p.wire 150)).prefixRow = (d (p.wire 149)).prefixRow
  keepWitness : (d (p.wire 150)).witnessRow = (d (p.wire 149)).witnessRow
  keepCommit : (d (p.wire 150)).commit₁ = (d (p.wire 149)).commit₁
  keepOpening : (d (p.wire 150)).opening₁ = (d (p.wire 149)).opening₁
  twoGroupFold : verifyFold (tier₁ s read d) p 150 223 (d (p.wire 223)).row₂.result
  secondHandle : (d (p.wire 223)).commit₂ = (d (p.wire 151)).commit₂
  packingFold : verifyFold (tier₂ s read d) p 223 310
    ((d (p.wire 310)).row₃.tensor (d (p.wire 310)).scale₃)
  thirdHandle : (d (p.wire 310)).commit₃ = (d (p.wire 224)).commit₃
  traceFold₃ : verifyFold (tier₃ s read d) p 310 395
    ((d (p.wire 395)).row₄.tensor (d (p.wire 395)).scale₄)
  fourthHandle : (d (p.wire 395)).commit₄ = (d (p.wire 311)).commit₄
  traceFold₄ : verifyFold (tier₄ s read d) p 395 473
    ((d (p.wire 473)).row₅.tensor (d (p.wire 473)).scale₅)
  fifthHandle : (d (p.wire 473)).commit₅ = (d (p.wire 396)).commit₅
  traceFold₅ : verifyFold (tier₅ s read d) p 473 567
    ((d (p.wire 567)).rowL.tensor (d (p.wire 567)).scaleL)
  innerState : (d (p.wire 567)).state = (d (p.wire 474)).state
  terminalRun : terminalChecks s read d p

variable {s read d payload value point} {p : Path E Wire}

omit [DecidableEq E] in
theorem terminalPassed (h : terminalChecks s read d p) : (last s read d).Passed p := by
  obtain ⟨nonce, short, reply, answered, zero, c, decoded, inner, evaluation, val⟩ := h
  have challenge : (last s read d).challenge p = c := by
    funext i
    change ((p.reply 567).bind fun r => Replay.CodeSlot.kept64 (r (some (indexL i)))).getD 0 = c i
    rw [answered, Option.bind_some, decoded]
    rfl
  have wire := Prefix.wire_take (level := 567) le_rfl p
  refine ⟨⟨reply, answered, zero, ?_⟩, ?_, short, nonce⟩
  · intro i
    change (Replay.CodeSlot.kept64 (reply (some (indexL i)))).isSome
    rw [decoded]
    rfl
  · rw [challenge]
    change (finalStatement s d ((p.take 567).wire 567)).Accepts
      (d ((p.take 567).wire 567)).partials c (d (p.wire 568)).response
    rw [wire]
    exact ⟨inner, evaluation, val⟩

theorem rejectChangedState (changed : (d (p.wire 567)).state ≠ (d (p.wire 474)).state) :
    ¬Checks s read d payload value point p := fun ok => changed ok.innerState

#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.terminalPassed
#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.rejectChangedState
end
end ProtogaLattice.Akita.Fresh24.W24Link
