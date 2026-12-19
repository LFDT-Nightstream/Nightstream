import W24ReadPath
import W24ReplayFoldPacking

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 1800000

namespace ProtogaLattice.Akita.Fresh24.W24Link.FieldReadout

open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Replay
open Replayer
open FieldCoupling (pool width)
open Work (index state)

noncomputable section

variable {E : Type} [Field E] [Algebra Zq E] [Degree2 E]
  {pub : Public} {proof : ByteArray} {messages : Array Message} {zMax rice : ℕ}
  {key : Replay.Key} {k n c : ℕ}

private abbrev sk := skeleton (layout24 0 0)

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

variable (layout : pub.layout = layout24 zMax rice)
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
    rw [len, readValue, decoded, Option.bind_some, value, h.1.1]
    have one : out = #[x] := Array.toList_inj.mp eq
    rw [one]
    simp

#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.FieldReadout.Scalars.snoc
#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.FieldReadout.SiteAt.record
#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.FieldReadout.Single.record
#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.FieldReadout.Sequence.values

end
end ProtogaLattice.Akita.Fresh24.W24Link.FieldReadout
