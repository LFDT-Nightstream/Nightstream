import W22Receive
import W22NativeReadsSlots

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 800000
set_option synthInstance.maxSize 512

namespace ProtogaLattice.Akita.W22.Native

open NightstreamFPrime.Spec.Compression (Game)
open NightstreamFPrime.Spec.Compression.Game (Move)
open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Extract
open NightstreamFPrime.Spec.Compression.Akita.Replay
open Fresh24
open Fresh24.W24Link (Reply)
open Fresh24.W24Link.FieldCoupling (Draw)
open Exec
attribute [local instance] Circuit.fact_nonSquare_v1

noncomputable section

variable {E Wire α : Type} [Field E] [Fintype E] [Algebra Zq E] [Degree2 E]
    {pub : Replay.Public} {proof : ByteArray} {messages : Array Message}
    {path : List Move} {game : Game α} {result : α} {k : ℕ}

private theorem sample_eq {R C : Type} {a b : Fintype R} [Nonempty C] {f f' : Fintype C} (r : R) :
    @sample R a C f _ r = @sample R b C f' _ r := by
  rw [Subsingleton.elim a b, Subsingleton.elim f f']

private theorem sampled {C : Type} [Fintype C] [Nonempty C] {n : ℕ} {x : C}
    {out : Array Ext} {r : Reply (CodeSlot E)} (draw : Draw n r out)
    (read : W24Link.FieldReadout.value E C n out = some x) :
    sample (Coord → CodeSlot E) C (view r) = x := by
  unfold W24Link.FieldReadout.value at read
  unfold Draw at draw
  split at read
  · rename_i h
    rw [ite_eq_left h] at draw
    split at read
    · rename_i same
      subst C
      simp only [cast_eq, Option.some.injEq] at read
      exact (sample_eq _).trans (draw.trans read)
    · contradiction
  · rename_i h
    rw [ite_eq_right h] at draw
    split at read
    · rename_i same
      subst C
      simp only [cast_eq, Option.some.injEq] at read
      exact (sample_eq _).trans (draw.trans read)
    · contradiction

def FieldProjection (p : Path E Wire) (pub : Replay.Public) (proof : ByteArray)
    (messages : Array Message) (k : ℕ) : Prop :=
  ∃ r out, p.reply k = some r ∧ decodePool (pool pub proof messages k) (width k) = some out ∧
    Draw (width k) r out

theorem ReadPath.drawsAt {p : Path E Wire} (h : ReadPath E pub proof messages k path)
    (project : ∀ j < countDraws path, FieldProjection p pub proof messages (k + j)) :
    DrawsAt p k path := by
  induction path generalizing k with
  | nil => trivial
  | cons move path ih =>
    cases move with
    | recv => exact ih h project
    | draw x =>
      obtain ⟨r, out, found, decoded, draw⟩ := project 0 (Nat.succ_pos _)
      obtain ⟨read, tail⟩ := h
      rw [Nat.add_zero] at decoded
      rw [readValue, decoded, Option.bind_some] at read
      refine ⟨⟨r, found, by intro _ _; exact sampled draw read⟩, ih tail ?_⟩
      intro j lt
      rw [show k + 1 + j = k + (j + 1) by omega]
      exact project (j + 1) (Nat.succ_lt_succ lt)

local instance : Algebra Zq BodyCodec.E := inferInstanceAs (Algebra (ZMod Memory.fieldModulus) BodyCodec.E)
local instance : Degree2 BodyCodec.E := Fresh24.challengeDegreeTwo

abbrev ByteWire (r : Early.Registered) := W22.Public.Wire r BodyCodec.width

variable {r : Early.Registered} {p : Path BodyCodec.E (ByteWire r)}
  (shape : Early.Shape (Early.describe r))

theorem presentedBytes {len : ℕ} (run : game.Runs path result)
    (draws : DrawsAt p k path) (packs : Packs BodyCodec.E 33 3029804899 4 path 0)
    (count : countDraws path = len)
    (bodies : ∀ j ≤ countDraws path, ∃ nonce,
      (p.wire (k + j)).2.body = BodyCodec.pack ⟨Extract.cellsOf path j, nonce⟩) :
    pathOf (W22.Public.format r shape BodyCodec.reader).read game (p.wire k) 0
      (Factored.inputs ((p.rest.drop k).take len)) = path := by
  refine presented run draws packs count ?_
  intro j bound M _ i
  obtain ⟨nonce, eq⟩ := bodies j bound
  change BodyCodec.reader.message M (p.wire (k + j)).2.body i = _
  rw [eq]
  exact BodyCodec.message_pack _ M i

variable {full : Array Fq} {z : Array ℤ}

def FieldProjections (p : Path E Wire) (pub : Replay.Public) (proof : ByteArray)
    (messages : Array Message) : Prop :=
  ∀ (l : Fin 6) (j : ℕ), j < start l.succ - (start l.castSucc + 1) →
    FieldProjection p pub proof messages (start l.castSucc + 1 + j)

def OpeningBodies (p : Path BodyCodec.E (ByteWire r)) (early : List Move)
    (pub : Replay.Public) (proof : ByteArray) (messages : Array Message) : Prop :=
  ∀ k, 72 ≤ k → k ≤ 506 → ∃ nonce,
    (p.wire k).2.body = BodyCodec.pack ⟨globalCells BodyCodec.E early pub proof messages k, nonce⟩

theorem presentedStage {early : List Move}
    (cp : Checkpoints BodyCodec.E pub proof messages full z)
    (fields : FieldProjections p pub proof messages)
    (bodies : OpeningBodies p early pub proof messages)
    (l : Fin 6) (run : game.Runs (stageMoves pub proof messages BodyCodec.E l) result) :
    let k := start l.castSucc + 1
    pathOf (W22.Public.format r shape BodyCodec.reader).read game (p.wire k) 0
      (Factored.inputs ((p.rest.drop k).take (start l.succ - k))) =
      stageMoves pub proof messages BodyCodec.E l := by
  refine presentedBytes shape run ((readsStage cp l).drawsAt ?_)
    (packsStage cp.layout cp.scripted cp.replayed l) (stageDraws cp l) ?_
  · rw [stageDraws cp]
    exact fields l
  · intro j bound
    rw [← globalCells_stage cp early l j bound]
    rw [stageDraws cp] at bound
    obtain ⟨lo, lt, hi⟩ := startBounds l
    exact bodies _ (by omega) (by omega)

#audit_axioms ProtogaLattice.Akita.W22.Native.ReadPath.drawsAt
#audit_axioms ProtogaLattice.Akita.W22.Native.presentedBytes
#audit_axioms ProtogaLattice.Akita.W22.Native.presentedStage

end
end ProtogaLattice.Akita.W22.Native
