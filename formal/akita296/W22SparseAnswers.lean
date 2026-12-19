import W22SparseReadout
import W22ReceiveFold
import W22FieldReplay

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 1600000
set_option synthInstance.maxSize 512

namespace ProtogaLattice.Akita.W22.Native.Sparse

open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Extract
open NightstreamFPrime.Spec.Compression.Akita.Replay
open NightstreamFPrime.Spec.Checkpoint
open Fresh24.W24Link.Work (nonce state)
open Exec

noncomputable section

variable {E Wire : Type} [Fintype E] {p : Path E Wire}

def Paid (p : Path E Wire) : Prop :=
  ∀ k, 71 ≤ k → k < 507 → ∀ reply, p.reply k = some reply →
    reply none ∈ workZeros (CodeSlot E) (Work.bits k)

section Tiers

variable {Block : Type} {Ring : Block → Type} {Stmt Brk Wit Weak Result : Type}
    (T : Tier Block Ring Stmt Brk Wit Weak Wire Coord (CodeSlot E) (Option Result) Table)

def Schedule (a b : ℕ) : Prop :=
  71 ≤ a ∧ a < b ∧ b ≤ 507 ∧
    ((planBits Registered.layout).drop (a - 71)).take (b - a) = T.foldBits :: T.bits

variable {T} {a b : ℕ}

omit [Fintype E] in
private theorem Schedule.atIndex (h : Schedule T a b) (k : ℕ) (lt : k < b - a) :
    Work.bits (a + k) = (T.foldBits :: T.bits).getD k 0 := by
  have lo := h.1
  rw [← h.2.2.2]
  simp [List.getD, Work.bits, List.getElem?_drop, lt, show a + k - 71 = a - 71 + k by omega]

theorem FoldReply.answer {c : (i : Block) → Ring i}
    (reply : FoldReply p T a c) (complete : p.rest.length = 507)
    (paid : Paid p) (low : T.read.nonce (p.wire a) < responseTries) (schedule : Schedule T a b) :
    FoldAnswer T p a b c := by
  obtain ⟨r, got, decode⟩ := reply
  have lo := schedule.1
  have before := schedule.2.1
  have hi := schedule.2.2.1
  refine ⟨low, ?_, r, got, ?_, decode⟩
  · intro i lt
    have inside : a + 1 + i < p.rest.length := by omega
    have found : p.reply (a + 1 + i) = some (p.rest[a + 1 + i].1) := by simp [Prefix.reply, inside]
    have work := paid _ (by omega : 71 ≤ a + 1 + i) (by omega) _ found
    have at_ := schedule.atIndex (i + 1) (by omega)
    rw [show a + (i + 1) = a + 1 + i by omega] at at_
    rw [at_] at work
    exact ⟨_, found, work⟩
  · have work := paid _ lo (by omega) _ got
    have first : Work.bits a = T.foldBits := schedule.atIndex 0 (by omega)
    rwa [first] at work

end Tiers

def TerminalAnswer (reader : Reader Wire) (p : Path E Wire) (last : Replayer) : Prop :=
  reader.nonce (p.wire 506) < responseTries ∧
    ∃ reply, p.reply 506 = some reply ∧
      reply none ∈ workZeros (CodeSlot E) (foldWorkBits 5 (setBits true 64)) ∧
      ∀ i, CodeSlot.kept64 (reply (some (indexL i))) =
        some (challengesOf terminal (Replayer.terminalChallengesIn last 6) i)

theorem TerminalReply.answer {last : Replayer} {reader : Reader Wire} (h : TerminalReply p last)
    (paid : Paid p) (low : reader.nonce (p.wire 506) < responseTries) :
    TerminalAnswer reader p last := by
  obtain ⟨r, got, decode⟩ := h
  have width : Work.bits 506 = foldWorkBits 5 (setBits true 64) := by decide +kernel
  exact ⟨low, r, got, width ▸ paid 506 (by decide) (by decide) r got, decode⟩

attribute [local instance] Circuit.fact_nonSquare_v1
local notation "K" => BodyCodec.E
local instance : Algebra Zq K := inferInstanceAs (Algebra (ZMod Memory.fieldModulus) K)
local instance : Degree2 K := Fresh24.challengeDegreeTwo

variable {r : Early.Registered} (shape : Early.Shape (Early.describe r))
    (s : Supply) (d : ByteWire r → Data K)
    (payload : ByteWire r → (g : Fin 1) → (W22.root.shape g).Payload)
    {path : Path K (ByteWire r)} {folds : Fin 6 → Replayer} {last : Replayer}

local notation "read" => Format.read (W22.Public.format r shape BodyCodec.reader)

theorem Readout.answers (h : Readout path s read d payload folds last)
    (complete : path.rest.length = 507) (paid : Paid path)
    (low : ∀ j : Fin 7, (read).nonce (path.wire (start j)) < responseTries) :
    FoldAnswers shape s d payload path folds ∧ TerminalAnswer read path last := by
  refine ⟨⟨complete, h.tier₀.answer complete paid (low 0) ?_,
    h.tier₁.answer complete paid (low 1) ?_, h.tier₂.answer complete paid (low 2) ?_,
    h.tier₃.answer complete paid (low 3) ?_, h.tier₄.answer complete paid (low 4) ?_,
    h.tier₅.answer complete paid (low 5) ?_⟩, h.terminal.answer paid (low 6)⟩
  all_goals
    dsimp only [Schedule, W22.tier₀, W22.tier₁, W22.tier₂, W22.tier₃, W22.tier₄, W22.tier₅, liftBatch, liftFold,
      Tier.tensored, committedTraceSq]
    decide +kernel

theorem projections {pub : Replay.Public} {proof : ByteArray} {messages : Array Message}
    {full : Array Fq} {z : Array ℤ} (cp : Checkpoints K pub proof messages full z)
    (complete : path.rest.length = 507)
    (nonces : ∀ j : Fin 7, (read).nonce (path.wire (start j)) =
      nonce messages (state pub proof messages (index (start j) - 1)))
    (paid : Paid path)
    (sparse : ∀ j : Fin 7, ∀ reply, path.reply (start j) = some reply →
      ∃ cs, (draws j).decoded reply (samples j cs) ∧ Recorded pub proof messages j cs)
    (fields : ∀ k, 71 ≤ k → k < 507 → FieldDraw.IsField k →
      ∀ reply, path.reply k = some reply → FieldDraw.Decoded pub proof messages k reply) :
    FoldAnswers shape s d payload path (foldState pub proof messages) ∧
      FieldProjections path pub proof messages ∧ TerminalAnswer read path (lastState pub proof messages) := by
  have low (j : Fin 7) : (read).nonce (path.wire (start j)) < responseTries := by
    rw [nonces]
    exact Work.response_lt cp.layout cp.scripted cp.replayed j
  have drawn := drawsAt cp.layout cp.scripted cp.replayed complete sparse
  have replies := drawn.readout s read d payload
  obtain ⟨answers, final⟩ := replies.answers shape s d payload complete paid low
  exact ⟨answers, FieldDraw.projections complete fields, final⟩

end
end ProtogaLattice.Akita.W22.Native.Sparse

#audit_axioms ProtogaLattice.Akita.W22.Native.Sparse.FoldReply.answer
#audit_axioms ProtogaLattice.Akita.W22.Native.Sparse.TerminalReply.answer
#audit_axioms ProtogaLattice.Akita.W22.Native.Sparse.Readout.answers
#audit_axioms ProtogaLattice.Akita.W22.Native.Sparse.projections
