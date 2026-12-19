import W22ReplayLayout
import W24ReadMovesFold

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 1800000

namespace ProtogaLattice.Akita.W22.Native

open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Replay
open Replayer
open NightstreamFPrime.Spec.Compression.Game (Move)
open Fresh24.W24Link
open Fresh24.W24Link.Work (state)
open Fresh24.W24Link.FieldReadout (pointKey)

noncomputable section

variable {E : Type} [Field E] [Algebra Zq E] [Degree2 E]
  {pub : Public} {proof : ByteArray} {messages : Array Message} {zMax rice : ℕ}
  {key : Replay.Key} {k n c : ℕ}

private abbrev sk := skeleton (layout22 0 0)

def indices : List ℕ := (sk.zipIdx.filter fun op => isWorkOp op.1).map Prod.snd

def index (stage : ℕ) : ℕ := indices.getD (stage - 71) 0

def start (level : Fin 7) : ℕ := ![71, 123, 171, 237, 318, 412, 506] level

def width : ℕ → ℕ
  | 73 => 23 | 74 => 4
  | 125 => 21 | 126 => 4
  | 173 => 20 | 174 => 4
  | 239 => 18 | 240 => 5
  | 320 => 17 | 321 => 4
  | 414 => 17 | 415 => 4
  | _ => 1

theorem vectorWidths : ∀ l : Fin 6,
    width (start l.castSucc + 2) = (fold22 l).vars ∧
    width (start l.castSucc + 3) = (fold22 l).batch := by decide +kernel

theorem stageCount : indices.length = 436 := by decide +kernel

def pool (pub : Public) (proof : ByteArray) (messages : Array Message) (k : ℕ) :=
  ((state pub proof messages (index k + 1)).sponge.squeeze (poolBytes (2 * width k))).1

def readValue (E : Type) [Field E] [Algebra Zq E] [Degree2 E]
    (pub : Public) (proof : ByteArray) (messages : Array Message) (k : ℕ) (C : Type) : Option C :=
  (decodePool (pool pub proof messages k) (width k)).bind (FieldReadout.value E C (width k))

def ReadPath (E : Type) [Field E] [Algebra Zq E] [Degree2 E]
    (pub : Public) (proof : ByteArray) (messages : Array Message) : ℕ → List Move → Prop
  | _, [] => True
  | k, .recv _ :: path => ReadPath E pub proof messages k path
  | k, @Move.draw C x :: path =>
    readValue E pub proof messages k C = some x ∧ ReadPath E pub proof messages (k+1) path

private def matchDraw (key : Replay.Key) (n : ℕ) : Op → Bool
  | .challenge a b => decide (a = key ∧ b = n)
  | _ => false

def SiteAt (k c : ℕ) (key : Replay.Key) (n : ℕ) : Prop :=
  width k = n ∧ index k + 2 ≤ c ∧ sk[index k + 1]?.any (matchDraw key n) = true

instance (k c : ℕ) (key : Replay.Key) (n : ℕ) : Decidable (SiteAt k c key n) := by
  unfold SiteAt
  infer_instance

/-- Each draw must finish by the operation preceding the next draw, with the last
draw bounded by the checkpoint. The key may occur at every round. -/
def Sequence (k : ℕ) (key : Replay.Key) : ℕ → ℕ → Prop
  | _, 0 => True
  | c, n + 1 => SiteAt (k+n) c key 1 ∧ Sequence k key (index (k+n) + 1) n

instance instSequence (k : ℕ) (key : Replay.Key) : (c n : ℕ) → Decidable (Sequence k key c n)
  | _, 0 => isTrue trivial
  | c, n+1 => by
    rw [Sequence]
    letI := instSequence k key (index (k+n) + 1) n
    infer_instance

def Single (k c : ℕ) (key : Replay.Key) (n : ℕ) : Prop :=
  SiteAt k c key n ∧ drawnCount key (sk.zipIdx.take c) = some n

instance (k c : ℕ) (key : Replay.Key) (n : ℕ) : Decidable (Single k c key n) := by
  unfold Single
  infer_instance

def Scalars (E : Type) [Field E] [Algebra Zq E] [Degree2 E]
    (pub : Public) (proof : ByteArray) (messages : Array Message) : ℕ → List Ext → Prop
  | _, [] => True
  | k, x :: xs => readValue E pub proof messages k E = some x.into ∧
      Scalars E pub proof messages (k+1) xs

local notation "s" => state pub proof messages

theorem Scalars.snoc {xs : List Ext} {x : Ext} (h : Scalars E pub proof messages k xs)
    (last : readValue E pub proof messages (k + xs.length) E = some x.into) :
    Scalars E pub proof messages k (xs ++ [x]) := by
  induction xs generalizing k with
  | nil => exact ⟨last, trivial⟩
  | cons y ys ih =>
    simp only [Scalars] at h
    refine ⟨h.1, ih h.2 ?_⟩
    rw [List.length_cons, show k + (ys.length + 1) = k + 1 + ys.length by omega] at last
    exact last

variable (layout : pub.layout = layout22 zMax rice)
  (scripted : script pub.layout pub.plan = .ok pub.ops)
  (replayed : (replay pub pub.ops proof messages).1 = none)

include layout scripted replayed

theorem SiteAt.record (h : SiteAt k c key n) :
    ∃ out, decodePool (pool pub proof messages k) (width k) = some out ∧ out.size = n ∧
      ((recordedIn (s (index k + 1)) key).toList ++ out.toList).Sublist (recordedIn (s c) key).toList := by
  have erased : pub.ops.toList.map Op.erase = sk := by rw [script_erase (layout ▸ scripted)]; rfl
  obtain ⟨rfl, later, hit⟩ := h
  have foundOp : sk[index k + 1]? = some (.challenge key (width k)) := by
    cases f : sk[index k + 1]? with
    | none => rw [f] at hit; cases hit
    | some a =>
      rw [f] at hit
      cases a with
      | challenge a b =>
        obtain ⟨rfl, rfl⟩ := (show a = key ∧ b = width k from of_decide_eq_true hit)
        rfl
      | _ => cases hit
  rw [← erased, List.getElem?_map, Array.getElem?_toList] at foundOp
  obtain ⟨op, found, eq⟩ := Option.map_eq_some_iff.mp foundOp
  rw [Op.erase_draw rfl eq] at found
  obtain ⟨first, _, cut⟩ := stateBefore_le pub proof messages pub.ops later
    (before_of_replay pub proof messages replayed c)
  obtain ⟨ran, after⟩ := stateBefore_succ pub proof messages pub.ops found first
  obtain ⟨out, decoded, same, _⟩ := step_challenge_values pub proof messages _ _ _ _ ran
  refine ⟨out, decoded, decodePool_size decoded, ?_⟩
  obtain ⟨extra, grown⟩ := (runFrom_grows pub proof messages
    ((pub.ops.zipIdx.toList.take c).drop (index k + 2)) (s (index k + 2))).prefix_ key
  unfold Work.state at grown ⊢
  rw [← cut, after, same, Array.toList_append] at grown
  rw [← grown]
  exact List.sublist_append_left _ _

theorem Single.record (h : Single k c key n) :
    decodePool (pool pub proof messages k) (width k) = some (recordedIn (s c) key) ∧
    (recordedIn (s c) key).size = n := by
  obtain ⟨out, decoded, size, sub⟩ := h.1.record layout scripted replayed
  have erased : pub.ops.toList.map Op.erase = sk := by rw [script_erase (layout ▸ scripted)]; rfl
  have drawn : drawnCount key (pub.ops.zipIdx.toList.take c) = some n := by
    rw [← drawnCount_erase, take_erase erased]
    exact h.2
  have len : (recordedIn (s c) key).size = n := by
    have result := size_drawnCount pub proof messages key _ _ drawn
      (before_of_replay pub proof messages replayed c)
    rw [channelStart_fresh] at result
    simp only [Array.size_empty, Nat.zero_add] at result
    exact result
  have same := ((List.sublist_append_right _ _).trans sub).eq_of_length
    (by rw [Array.length_toList, Array.length_toList, len, size])
  rw [Array.toList_inj.mp same] at decoded
  exact ⟨decoded, len⟩

theorem Sequence.values (E : Type) [Field E] [Algebra Zq E] [Degree2 E]
    (h : Sequence k key c n) :
    ∃ xs, xs.length = n ∧ xs.Sublist (recordedIn (s c) key).toList ∧ Scalars E pub proof messages k xs := by
  induction n generalizing c with
  | zero => exact ⟨[], rfl, List.nil_sublist _, trivial⟩
  | succ n ih =>
    rw [Sequence] at h
    obtain ⟨xs, len, sub, values⟩ := ih h.2
    obtain ⟨out, decoded, size, grown⟩ := h.1.record layout scripted replayed
    have single : out.toList.length = 1 := by rw [Array.length_toList, size]
    obtain ⟨x, eq⟩ := List.length_eq_one_iff.mp single
    rw [eq] at grown
    refine ⟨xs ++ [x], by simp [len], (sub.append_right _).trans grown, values.snoc ?_⟩
    rw [len, readValue, decoded, Option.bind_some, FieldReadout.value, h.1.1]
    have one : out = #[x] := Array.toList_inj.mp eq
    rw [one]
    simp

structure ReadRounds (E : Type) [Field E] [Algebra Zq E] [Degree2 E]
    (pub : Public) (proof : ByteArray) (messages : Array Message)
    (k n : ℕ) (rs : List (List Ext × Ext)) : Prop where
  size : rs.length = n
  values : Scalars E pub proof messages k (rs.map Prod.snd)

local notation "readAt" => readValue E pub proof messages

theorem Single.scalar (h : Single k c key 1) :
    readAt k E = some (firstIn (s c) key).into := by
  obtain ⟨decoded, len⟩ := h.record layout scripted replayed
  rw [readValue, decoded, Option.bind_some, FieldReadout.value, h.1.1]
  have pos : 0 < (recordedIn (s c) key).size := by omega
  simp [firstIn, getElem!_pos, pos]

theorem Single.vector (h : Single k c key n) (big : n ≠ 1) :
    readAt k (Fin n → E) =
      some (listFn n ((recordedIn (s c) key).toList.map Ext.into)) := by
  obtain ⟨decoded, len⟩ := h.record layout scripted replayed
  rw [readValue, decoded, Option.bind_some, FieldReadout.value, h.1.1]
  simp [big, FieldCoupling.vector]

theorem Sequence.rounds (decoded : decode pub.ops proof = .ok (messages, 0)) (seq : Sequence k (pointKey key) c n)
    {d : ℕ} (at_ : roundsAt (pub.ops.zipIdx.toList.take c) key n d = true) :
    ReadRounds E pub proof messages k n (roundsIn (s c) key) := by
  obtain ⟨e, shape⟩ := roundsAt_sound at_
  obtain ⟨len, _, eq⟩ := rounds_facts pub proof messages (channelStart pub)
    (channelStart_fresh pub) rfl _ key n d e shape
    (aligned_take messages _ c 0 (decode_aligned decoded))
    (before_of_replay pub proof messages replayed c)
  change (roundsIn (s c) key).length = n at len
  change (roundsIn (s c) key).map Prod.snd = (recordedIn (s c) (pointKey key)).toList at eq
  obtain ⟨xs, size, sub, values⟩ := seq.values layout scripted replayed E
  rw [← eq] at sub
  exact ⟨len, sub.eq_of_length (by rw [List.length_map, len, size]) ▸ values⟩


#audit_axioms ProtogaLattice.Akita.W22.Native.vectorWidths
#audit_axioms ProtogaLattice.Akita.W22.Native.stageCount
#audit_axioms ProtogaLattice.Akita.W22.Native.Scalars.snoc
#audit_axioms ProtogaLattice.Akita.W22.Native.SiteAt.record
#audit_axioms ProtogaLattice.Akita.W22.Native.Single.record
#audit_axioms ProtogaLattice.Akita.W22.Native.Sequence.values
#audit_axioms ProtogaLattice.Akita.W22.Native.Single.scalar
#audit_axioms ProtogaLattice.Akita.W22.Native.Single.vector
#audit_axioms ProtogaLattice.Akita.W22.Native.Sequence.rounds

end
end ProtogaLattice.Akita.W22.Native
