import W22ReceivePresentation
import W22DriveRuns

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 1200000
set_option synthInstance.maxSize 512

namespace ProtogaLattice.Akita.W22.Native

open NightstreamFPrime.Spec.Compression (Game)
open NightstreamFPrime.Spec.Compression.Game (Move)
open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Extract
open NightstreamFPrime.Spec.Compression.Akita.Replay
open NightstreamFPrime.Spec.Checkpoint
open Fresh24
open Exec

attribute [local instance] Circuit.fact_nonSquare_v1
local notation "K" => BodyCodec.E
local instance : Algebra Zq K := inferInstanceAs (Algebra (ZMod Memory.fieldModulus) K)
local instance : Degree2 K := Fresh24.challengeDegreeTwo

noncomputable section

section Answers

variable {Wire Slot Result : Type} [Fintype Slot] {Block : Type} {Ring : Block → Type}
    {Stmt Brk Wit Weak : Type}
    (T : Tier Block Ring Stmt Brk Wit Weak Wire Coord Slot (Option Result) Table)
    (p : Prefix Wire (W24Link.Reply Slot) 507)

structure FoldAnswer (a b : ℕ) (c : (i : Block) → Ring i) : Prop where
  nonce : T.read.nonce (p.wire a) < responseTries
  work : ∀ i < b - (a + 1), ∃ reply, p.reply (a + 1 + i) = some reply ∧
    reply none ∈ workZeros Slot (T.bits.getD i 0)
  decoded : ∃ reply, p.reply a = some reply ∧ reply none ∈ workZeros Slot T.foldBits ∧
    ∀ i, T.decode i (reply (T.block i)) = some (c i)

variable {T p}

theorem FoldAnswer.present {a b : ℕ} {c : (i : Block) → Ring i} {path : List Move}
    (h : FoldAnswer T p a b c)
    (eq : pathOf T.read (T.check (p.wire a) c (fun _ => 0)) (p.wire (a + 1)) 0
      (Factored.inputs ((p.rest.drop (a + 1)).take (b - (a + 1)))) = path) :
    PresentsFold T p a b c path := ⟨h.nonce, h.work, h.decoded, eq⟩

end Answers

variable {r : Early.Registered} (shape : Early.Shape (Early.describe r))
    (s : Supply) (d : ByteWire r → Data K)
    (payload : ByteWire r → (g : Fin 1) → (W22.root.shape g).Payload)
    (p : Path K (ByteWire r)) (pub : Replay.Public) (state : Fin 6 → Replayer) (last : Replayer)

local notation "read" => Format.read (W22.Public.format r shape BodyCodec.reader)

structure FoldAnswers : Prop where
  complete : p.rest.length = 507
  answer₀ : FoldAnswer (tier₀ s read d payload) p 71 123 (fun b => rootChallenge (state 0) b.1 b.2)
  answer₁ : FoldAnswer (tier₁ s read d) p 123 171 (packingChallenge .first (state 1))
  answer₂ : FoldAnswer (tier₂ s read d) p 171 237 (packingChallenge .second (state 2))
  answer₃ : FoldAnswer (tier₃ s read d) p 237 318 (traceChallenge (state 3) 3 trace₃.shape)
  answer₄ : FoldAnswer (tier₄ s read d) p 318 412 (traceChallenge (state 4) 4 trace₄.shape)
  answer₅ : FoldAnswer (tier₅ s read d) p 412 506 (traceChallenge (state 5) 5 trace₅.shape)

def stageMovesAt : Fin 6 → List Move
  | 0 => foldMovesAt K pub state 0
  | 1 => foldMovesAt K pub state 1
  | 2 => joinedMovesAt K pub state last (some .third)
  | 3 => joinedMovesAt K pub state last (some .fourth)
  | 4 => joinedMovesAt K pub state last (some .fifth)
  | 5 => joinedMovesAt K pub state last none

structure StageInputs (l : Fin 6) : Prop where
  draws : DrawsAt p (start l.castSucc + 1) (stageMovesAt pub state last l)
  packs : Packs K 33 3029804899 4 (stageMovesAt pub state last l) 0
  bodies : ∀ j ≤ countDraws (stageMovesAt pub state last l), ∃ nonce,
    (p.wire (start l.castSucc + 1 + j)).2.body =
      BodyCodec.pack ⟨Extract.cellsOf (stageMovesAt pub state last l) j, nonce⟩

variable {s d payload p pub state last}

theorem StageInputs.present {l : Fin 6} (h : StageInputs p pub state last l)
    {α : Type} {game : Game (Option α)} {out : α}
    (count : W24Link.DrawCount.Success game (start l.succ - (start l.castSucc + 1)))
    (run : game.Runs (stageMovesAt pub state last l) (some out)) :
    let k := start l.castSucc + 1
    pathOf read game (p.wire k) 0 (Factored.inputs ((p.rest.drop k).take (start l.succ - k))) =
      stageMovesAt pub state last l := by
  refine presentedBytes shape run h.draws h.packs ?_ h.bodies
  rw [W24Link.CellPath.count_eq]
  exact W24Link.DrawCount.Exact.count count run (by simp)

theorem FoldRuns.presentation
    (runs : FoldRuns s read d payload p pub state last)
    (answers : FoldAnswers shape s d payload p state)
    (inputs : ∀ l, StageInputs p pub state last l) :
    FoldPresentation s read d payload p pub state last where
  complete := answers.complete
  slice₀ := answers.answer₀.present ((inputs 0).present shape (W24Link.DrawCount.fold ..) runs.run₀)
  slice₁ := answers.answer₁.present ((inputs 1).present shape (W24Link.DrawCount.fold ..) runs.run₁)
  slice₂ := answers.answer₂.present ((inputs 2).present shape
    (W24Link.DrawCount.joined (W24Link.DrawCount.fold ..) 19 _) runs.run₂)
  slice₃ := answers.answer₃.present ((inputs 3).present shape
    (W24Link.DrawCount.joined (W24Link.DrawCount.foldSq ..) 17 _) runs.run₃)
  slice₄ := answers.answer₄.present ((inputs 4).present shape
    (W24Link.DrawCount.joined (W24Link.DrawCount.foldSq ..) 16 _) runs.run₄)
  slice₅ := answers.answer₅.present ((inputs 5).present shape
    (W24Link.DrawCount.joined (W24Link.DrawCount.foldSq ..) 16 _) runs.run₅)

variable {proof : ByteArray} {messages : Array Message} {full : Array Fq} {z : Array ℤ}
    {early : List Move}

theorem Checkpoints.stageInputs (cp : Checkpoints K pub proof messages full z)
    (fields : FieldProjections p pub proof messages)
    (bodies : OpeningBodies p early pub proof messages) (l : Fin 6) :
    StageInputs p pub (foldState pub proof messages) (lastState pub proof messages) l := by
  have eq : stageMovesAt pub (foldState pub proof messages) (lastState pub proof messages) l =
      stageMoves pub proof messages K l := by fin_cases l <;> rfl
  constructor <;> rw [eq]
  · apply (readsStage cp l).drawsAt
    rw [stageDraws cp]
    exact fields l
  · exact packsStage cp.layout cp.scripted cp.replayed l
  · intro j bound
    rw [← globalCells_stage cp early l j bound]
    rw [stageDraws cp] at bound
    obtain ⟨lo, lt, hi⟩ := startBounds l
    exact bodies _ (by omega) (by omega)

theorem Checkpoints.foldPresentation (cp : Checkpoints K pub proof messages full z)
    (st : FoldStatements s d payload p pub (foldState pub proof messages))
    (answers : FoldAnswers shape s d payload p (foldState pub proof messages))
    (fields : FieldProjections p pub proof messages)
    (bodies : OpeningBodies p early pub proof messages) :
    FoldPresentation s read d payload p pub (foldState pub proof messages) (lastState pub proof messages) :=
  (cp.foldRuns read st).presentation shape answers (cp.stageInputs fields bodies)

#audit_axioms ProtogaLattice.Akita.W22.Native.FoldAnswer.present
#audit_axioms ProtogaLattice.Akita.W22.Native.StageInputs.present
#audit_axioms ProtogaLattice.Akita.W22.Native.FoldRuns.presentation
#audit_axioms ProtogaLattice.Akita.W22.Native.Checkpoints.stageInputs
#audit_axioms ProtogaLattice.Akita.W22.Native.Checkpoints.foldPresentation

end
end ProtogaLattice.Akita.W22.Native
