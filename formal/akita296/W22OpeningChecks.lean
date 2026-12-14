import W22Timeline
import W22StageTerminal
import W22StageRoot
import W22StageSetup
import W22NativeSetup
import W22DriveChecks
import W22VisibleCuts
import W22SparseAnswers

/-! # W22 public opening checks from the replay checkpoints and coupled replies -/

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 300000
set_option synthInstance.maxSize 512

namespace ProtogaLattice.Akita.W22.Native

open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Extract
open NightstreamFPrime.Spec.Compression.Akita.Replay
open Fresh24.W24Terminal (Last)
open Exec

attribute [local instance] Circuit.fact_nonSquare_v1
local notation "K" => BodyCodec.E
local instance : Algebra Zq K := inferInstanceAs (Algebra (ZMod Memory.fieldModulus) K)
local instance : Degree2 K := Fresh24.challengeDegreeTwo

noncomputable section

variable {r : Early.Registered} (shape : Early.Shape (Early.describe r))
    {s : Supply} {p : Path K (ByteWire r)} {pub : Replay.Public} {proof : ByteArray}
    {ms : Array Message} {full : Array Fq} {z : Array ℤ} {y : Coupling.Y}
    {commitment : ByteArray} {point : Fin 22 → K} {value : K} {hidden : Last}

local notation "fmt" => W22.Public.format r shape BodyCodec.reader

private theorem coupledProjections (cp : Checkpoints K pub proof ms full z)
    (complete : p.rest.length = 507)
    (nonces : ∀ j : Fin 7, BodyCodec.reader.nonce (p.wire (start j)).2.body =
      (Stage.nonce32 pub proof ms (start j)).val)
    (initial : pub.sponge = Timeline.sponge y)
    (reads : ∀ i : Timeline.Stage, ∀ reply, p.reply (Timeline.stage i) = some reply →
      Coupling.Reads i reply (y i)) :
    FoldAnswers shape s (fmt).data (fmt).payload p (foldState pub proof ms) ∧
      FieldProjections p pub proof ms ∧ Sparse.TerminalAnswer (fmt).read p (lastState pub proof ms) := by
  have aligned := Timeline.aligned initial cp.layout cp.scripted cp.replayed
  have accepted (k : ℕ) (lo : 71 ≤ k) (hi : k < 507) (reply : Coupling.Answer K)
      (got : p.reply k = some reply) :
      reply none ∈ workZeros (CodeSlot K) (Work.bits k) ∧
        ∀ c : Coupling.Kind, c.position = k → c.Decoded pub proof ms reply := by
    let i : Timeline.Stage := ⟨k - 71, by omega⟩
    have eq : Timeline.stage i = k := Nat.add_sub_of_le lo
    obtain ⟨paid, decoded⟩ := Coupling.accepted cp.layout cp.scripted cp.replayed
      (reads i reply (by rw [eq]; exact got)) (Timeline.squeezes y aligned i)
    refine ⟨eq ▸ paid, fun c pos => ?_⟩
    rw [Coupling.Kind.position_injective (pos.trans (eq.symm.trans (Coupling.position i).symm))]
    exact decoded
  refine Sparse.projections shape s (fmt).data (fmt).payload cp complete ?_ ?_ ?_ ?_
  · exact fun j => (nonces j).trans (Stage.nonce32_eq cp.layout cp.scripted cp.replayed j)
  · exact fun k lo hi reply got => (accepted k lo hi reply got).1
  · intro j reply got
    have bounds : 71 ≤ start j ∧ start j < 507 := by fin_cases j <;> decide
    exact (accepted _ bounds.1 bounds.2 reply got).2 (.sparse j) rfl
  · intro k lo hi only reply got
    exact (accepted k lo hi reply got).2 (.field k lo hi only) rfl

theorem openingChecks (cp : Checkpoints K pub proof ms full z)
    (setup : pub.setup = SetupRows.fromSupply s)
    (group : pub.groups = #[Fresh24.openingGroup commitment (List.ofFn point) value])
    (complete : p.rest.length = 507)
    (committed : (p.wire 71).2.commitment = Stage.rootPayload commitment)
    (atPoint : (p.wire 71).2.point = point)
    (atValue : (p.wire 71).2.value = value)
    (ev : Stage.TerminalEvidence K pub (lastState pub proof ms) full z hidden)
    (data : ∀ k ≤ 507, (p.wire k).2.data = Stage.pages
      ⟨foldState pub proof ms, lastState pub proof ms,
        Stage.rootRow (List.ofFn point) value, hidden, z⟩ k)
    (bodies : OpeningBodies p [] pub proof ms)
    (nonces : ∀ j : Fin 7, BodyCodec.reader.nonce (p.wire (start j)).2.body =
      (Stage.nonce32 pub proof ms (start j)).val)
    (initial : pub.sponge = Timeline.sponge y)
    (reads : ∀ i : Timeline.Stage, ∀ reply, p.reply (Timeline.stage i) = some reply →
      Coupling.Reads i reply (y i)) :
    Checks s (fmt).read (fmt).data (fmt).payload (fmt).value (fmt).point p := by
  let x : Stage.Source K := ⟨foldState pub proof ms, lastState pub proof ms,
    Stage.rootRow (List.ofFn point) value, hidden, z⟩
  have pages : ∀ k ≤ 507, (fmt).data (p.wire k) = Stage.pages x k := data
  have width : (List.ofFn point).length = 22 := List.length_ofFn
  have root := Stage.rootOfOpeningGroup cp group width (hidden := hidden) committed
  have keys := Stage.keysOfSetup (SetupRows.folds setup)
  have len := Stage.lengthsOfCheckpoints cp
  have st := Stage.statements (p := p) (d := (fmt).data) (payload := (fmt).payload)
    pages keys root cp.toReplayChecks len
  obtain ⟨answers, fields, valid, reply, got, paid, decoded⟩ :=
    coupledProjections shape (s := s) cp complete nonces initial reads
  have presented := cp.foldPresentation shape st answers fields bodies
  have matrix := Stage.matrixOfSetup (SetupRows.terminal setup cp.layout cp.terminalSetup)
  have row := Stage.rootRow_result (List.ofFn point) value width
  refine checks_of_checkpoints cp st presented (Stage.results pages len) (Stage.links pages) ?_ ?_
    (Stage.terminal_checks pages len matrix ev valid got paid decoded)
  · change List.ofFn (p.wire 71).2.point = (p.wire 71).2.data.row₀.coords
    rw [atPoint, data 71 (by decide)]
    exact (congrArg Prod.fst row).symm
  · change (p.wire 71).2.value = (p.wire 71).2.data.row₀.value
    rw [atValue, data 71 (by decide)]
    exact (congrArg Prod.snd row).symm

end
end ProtogaLattice.Akita.W22.Native

#audit_axioms ProtogaLattice.Akita.W22.Native.openingChecks
