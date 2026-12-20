import W24ReplayNext
import NightstreamFPrime.Spec.Compression.Akita.Replay.DigestFree

/-! W24 script bound adapted from SuperNeo #296, Replay.DigestFree.script20_free,
`68b0b0d` (Apache-2.0). -/

set_option autoImplicit false
set_option maxRecDepth 16384
set_option maxHeartbeats 1800000

namespace ProtogaLattice.Akita.Fresh24.W24Terminal

open NightstreamFPrime.Spec.Compression.Game (Move)
open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Replay
open Replayer
open W24Link W24Link.CanonicalData

noncomputable section

private theorem free24 :
    ((skeleton (layout24 0 0)).take 1577).all (fun op => !op.isTerminal) = true := by
  decide +kernel

private theorem last24 : (skeleton (layout24 0 0)).length - 1 = 1577 := by decide +kernel

private theorem cut_le (k : ℕ) : stageCut k ≤ 1577 := by
  have last : stageCut 492 ≤ 1577 := by decide +kernel
  rcases lt_trichotomy k 492 with h | h | h
  · exact (stageCut_lt h (by decide)).le.trans last
  · exact h ▸ last
  · have outside : stageCuts.length ≤ k := by rw [stageCount]; omega
    simp [stageCut, List.getD, List.getElem?_eq_none outside]

variable {pub : Public} {zMax rice : ℕ} (layout : pub.layout = layout24 zMax rice)
  (digest : ByteArray → ByteArray) (proof : ByteArray) (ms : Array Replay.Message)
include layout

private theorem ops24 :
    pub.ops.size - 1 ≤ 1577 ∧
    ∀ j < 1577, ∀ level, pub.ops[j]? ≠ some (.terminal level) := by
  unfold Public.ops
  rw [layout]
  cases scripted : script (layout24 zMax rice) pub.plan with
  | error _ => simp
  | ok ops =>
    have erased : ops.toList.map Op.erase = skeleton (layout24 0 0) := by
      rw [script_erase scripted]
      rfl
    refine ⟨?_, ?_⟩
    · change ops.size - 1 ≤ 1577
      rw [size_skeleton erased, last24]
    intro j inside level found
    have at_ : ((skeleton (layout24 0 0)).take 1577)[j]? = some (.terminal level) := by
      change ops[j]? = _ at found
      rw [List.getElem?_take_of_lt inside, ← erased, List.getElem?_map, Array.getElem?_toList,
        found]
      rfl
    exact Bool.false_ne_true (List.all_eq_true.mp free24 _ (List.mem_of_getElem? at_))

theorem workState_withDigest {c : ℕ} (le : c ≤ 1577) :
    Work.state (pub.withDigest digest) proof ms c = Work.state pub proof ms c :=
  stateBefore_withDigest pub digest proof ms pub.ops c
    fun j below => (ops24 layout).2 j (below.trans_le le)

theorem before_withDigest :
    before (pub.withDigest digest) proof ms = before pub proof ms :=
  workState_withDigest layout digest proof ms (ops24 layout).1

theorem atStage_withDigest (k : ℕ) :
    atStage (pub.withDigest digest) proof ms k = atStage pub proof ms k :=
  workState_withDigest layout digest proof ms (cut_le k)

theorem current_withDigest (k : ℕ) :
    current (pub.withDigest digest) proof ms k = current pub proof ms k :=
  atStage_withDigest layout digest proof ms (k - 75)

theorem workIndex_withDigest (k : ℕ) :
    Work.state (pub.withDigest digest) proof ms (Work.index k) =
      Work.state pub proof ms (Work.index k) :=
  current_withDigest layout digest proof ms k

theorem nonce32_withDigest (k : ℕ) :
    nonce32 (pub.withDigest digest) proof ms k = nonce32 pub proof ms k := by
  have le : Work.index k - 1 ≤ 1577 := (Nat.sub_le _ _).trans (cut_le (k - 75))
  unfold nonce32
  rw [workState_withDigest layout digest proof ms le]

theorem foldState_withDigest (level : Fin 6) :
    foldState (pub.withDigest digest) proof ms level = foldState pub proof ms level := by
  have le : fusedIndex pub.layout level ≤ 1577 := by
    rw [layout]
    change fusedIndex (layout24 0 0) level ≤ 1577
    fin_cases level <;> decide +kernel
  exact workState_withDigest layout digest proof ms le

theorem tensorState_withDigest (stage : Option TraceStage) :
    tensorState (pub.withDigest digest) proof ms stage = tensorState pub proof ms stage := by
  cases stage with
  | none => exact before_withDigest layout digest proof ms
  | some stage => exact foldState_withDigest layout digest proof ms stage.level

variable {E : Type} [Field E] [Algebra Zq E] [Degree2 E]

theorem fromLog_withDigest (log : Log) (z : Array ℤ) (row : Row E 3 7 7 7) :
    fromLog (pub.withDigest digest) proof ms log z row = fromLog pub proof ms log z row := by
  funext k
  simp (config := { zeta := false }) only [fromLog, CanonicalData.opening, CanonicalData.handle,
    at567, current_withDigest layout, foldState_withDigest layout, atStage_withDigest layout]

theorem cells_withDigest (E : Type) [Field E] [Algebra Zq E] [Degree2 E] (early : List Move) :
    Canonical.cells E early (pub.withDigest digest) proof ms = Canonical.cells E early pub proof ms := by
  simp only [Canonical.cells, rootMoves, joinedMoves, foldMoves,
    foldState_withDigest layout, tensorState_withDigest layout]
  rfl

open Factored.Small.Ideal.Raw in
theorem nextCells_withDigest (early : List Move) :
    nextCells early (pub.withDigest digest) proof ms = nextCells early pub proof ms := by
  funext k
  unfold nextCells
  split
  · rfl
  · rw [workIndex_withDigest layout digest proof ms k]
    rfl

open Factored.Small.Ideal.Raw.Input

omit layout in
theorem messages_withDigest :
    messages (pub.withDigest digest) proof = messages pub proof := rfl

theorem response_withDigest :
    response (pub.withDigest digest) proof ms = response pub proof ms := by
  unfold Factored.Small.Ideal.Raw.Input.response
  rw [before_withDigest layout]
  rfl

theorem completeLog_withDigest :
    completeLog (pub.withDigest digest) proof =
      completion (pub.withDigest digest) (before pub proof (messages pub proof)) (fullSetup pub) := by
  unfold completeLog
  rw [messages_withDigest, before_withDigest layout]
  rfl

#audit_axioms ProtogaLattice.Akita.Fresh24.W24Terminal.workState_withDigest
#audit_axioms ProtogaLattice.Akita.Fresh24.W24Terminal.before_withDigest
#audit_axioms ProtogaLattice.Akita.Fresh24.W24Terminal.atStage_withDigest
#audit_axioms ProtogaLattice.Akita.Fresh24.W24Terminal.current_withDigest
#audit_axioms ProtogaLattice.Akita.Fresh24.W24Terminal.workIndex_withDigest
#audit_axioms ProtogaLattice.Akita.Fresh24.W24Terminal.nonce32_withDigest
#audit_axioms ProtogaLattice.Akita.Fresh24.W24Terminal.foldState_withDigest
#audit_axioms ProtogaLattice.Akita.Fresh24.W24Terminal.tensorState_withDigest
#audit_axioms ProtogaLattice.Akita.Fresh24.W24Terminal.fromLog_withDigest
#audit_axioms ProtogaLattice.Akita.Fresh24.W24Terminal.cells_withDigest
#audit_axioms ProtogaLattice.Akita.Fresh24.W24Terminal.nextCells_withDigest
#audit_axioms ProtogaLattice.Akita.Fresh24.W24Terminal.messages_withDigest
#audit_axioms ProtogaLattice.Akita.Fresh24.W24Terminal.response_withDigest
#audit_axioms ProtogaLattice.Akita.Fresh24.W24Terminal.completeLog_withDigest

end
end ProtogaLattice.Akita.Fresh24.W24Terminal
