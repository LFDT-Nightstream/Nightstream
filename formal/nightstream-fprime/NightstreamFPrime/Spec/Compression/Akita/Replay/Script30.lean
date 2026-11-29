import NightstreamFPrime.Spec.Compression.Akita.Replay.StageScript
import NightstreamFPrime.Spec.Compression.Akita.Replay.Skeleton30

/-! The stage script of `layout30` for the two rows of `key30.aks` (Akita revision `d50f700`;
ePrint 2026/1983, revision of 2026-11-23, Section 8.2 `[KECCAK]`, Theorem 10.17 and Lemma 10.47;
`docs/akita-work/w22/key30-plan.md`, phase P2; `Replay/StageScript.lean`,
`Replay/Skeleton30.lean`).

- `stageTable30 r`: the stage table of `layout30 r`: 587 stages, the last block of `t` from the page
  493, and the terminal at the level 7.
- `endFits30 r`: the closed facts of the end of the skeleton: the works of the stages 493 and 586
  are at the indices 1574 and 1874, the stage 586 has one draw, the operation after it and before
  the terminal is not a work and not a draw, and no operation from 1574 writes the digest of the
  last block of `t` and none from 1874 the digest of the last block of `e`.
- `closed30`: `Stages.Closed` for `stageTable30 r`. `table30`: its `Script`.
- `verifierRun_bound30`, `verifierRun_asked30`: for `layout30 r`, `verifierRun` has at most 587
  queries of the sponge and 2 queries of the digest oracle, and for an accepted proof the base of
  each stage is a query. -/

set_option autoImplicit false

namespace NightstreamFPrime.Spec.Compression.Akita.Replay

open NightstreamFPrime.Spec.Compression.Lib
open NightstreamFPrime.Spec.Compression.Akita
open Sponge (split answerOf spongeOf)
open Replayer

/-- The stage table of `layout30 r`: 587 stages, the last block of `t` from the page 493, and the
terminal at the level 7. -/
abbrev stageTable30 (r : Key30.Row) : Stages where
  n := 587
  work k := (workIndices30 r).getD k 0
  bits k := bits30.flatten.getD k 0
  base := layout30 r 0 0
  Fits layout := ∃ zMax rice, layout = layout30 r zMax rice
  tFirst := 493
  depth := 7

/-- The closed facts of the end of the skeleton of `layout30 r`. -/
def endFits30 (r : Key30.Row) : Prop :=
  (workIndices30 r).getD 493 0 = 1574 ∧ (workIndices30 r).getD 586 0 = 1874 ∧
    drawCount30 r 586 = 1 ∧
    (((sk30 r).take 1877).drop (1874 + 1 + 1)).all (fun x => !isWork x.1 && !isDraw x.1) = true ∧
    frees (((sk30 r).take 1877).drop 1574) [⟨6, "terminal_t_last_block_digest", none⟩] [] = true ∧
    frees (((sk30 r).take 1877).drop 1874) [⟨7, "terminal.e_last_block_digest", none⟩] [] = true

instance (r : Key30.Row) : Decidable (endFits30 r) := by
  unfold endFits30
  infer_instance

theorem end30_w26 : endFits30 Key30.w26 := by decide +kernel

theorem end30_w27 : endFits30 Key30.w27 := by decide +kernel

theorem end30_of {r : Key30.Row} (member : r ∈ Key30.rows) : endFits30 r := by
  simp only [Key30.rows, List.mem_cons, List.mem_nil_iff, or_false] at member
  rcases member with rfl | rfl
  · exact end30_w26
  · exact end30_w27

/-- The closed facts of the stage table of `layout30 r` for a row of `key30.aks`. -/
theorem closed30 {r : Key30.Row} (member : r ∈ Key30.rows) : (stageTable30 r).Closed := by
  constructor
  all_goals dsimp only [Stages.sk, Stages.drawCount, stageTable30]
  case positive => decide
  case late => decide
  case shape =>
    intro L ⟨zMax, rice, layout⟩
    subst layout
    exact skeleton30 r zMax rice
  case works =>
    exact eq_map_getD (l := workIndices30 r) (workIndices30_length member)
  case planned =>
    intro L ⟨zMax, rice, layout⟩
    subst layout
    exact (planBits30 member zMax rice).trans (eq_map_getD bits30_length)
  case bits_ne_zero => exact bits30_ne_zero
  case askCount => exact askCount30 member
  case digestCount => exact digestCount30 member
  case free =>
    intro last size
    have size' : 1878 = last + 1 := (skeleton30_length member).symm.trans size
    obtain rfl : 1877 = last := Nat.succ.inj size'
    exact skeleton30_free member
  case quiet =>
    intro k inside
    have fit := skeleton30_quiet member inside
    unfold quietFit30 drawCount30 at fit
    rw [Bool.and_eq_true] at fit
    refine ⟨of_decide_eq_true fit.1, fun x listed => ?_⟩
    have both := List.all_eq_true.mp fit.2 x listed
    rw [Bool.and_eq_true] at both
    exact ⟨by simpa using both.1, by simpa using both.2⟩
  case start =>
    intro x listed
    have both := List.all_eq_true.mp (skeleton30_start member) x listed
    rw [Bool.and_eq_true] at both
    exact ⟨by simpa using both.1, by simpa using both.2⟩
  case quietLast =>
    intro k last top size
    obtain ⟨-, w586, draws, quiet, -, -⟩ := end30_of member
    have size' : 1878 = last + 1 := (skeleton30_length member).symm.trans size
    unfold drawCount30 at draws
    obtain rfl : k = 586 := Nat.succ.inj top
    obtain rfl : 1877 = last := Nat.succ.inj size'
    rw [draws, w586]
    refine ⟨by decide, fun x listed => ?_⟩
    have both := List.all_eq_true.mp quiet x listed
    rw [Bool.and_eq_true] at both
    exact ⟨by simpa using both.1, by simpa using both.2⟩
  case tHeld =>
    intro j last first size
    obtain ⟨w493, -, -, -, held, -⟩ := end30_of member
    have size' : 1878 = last + 1 := (skeleton30_length member).symm.trans size
    obtain rfl : j = 493 := first
    obtain rfl : 1877 = last := Nat.succ.inj size'
    rw [w493]
    exact held
  case eHeld =>
    intro j last top size
    obtain ⟨-, w586, -, -, -, held⟩ := end30_of member
    have size' : 1878 = last + 1 := (skeleton30_length member).symm.trans size
    obtain rfl : j = 586 := Nat.succ.inj top
    obtain rfl : 1877 = last := Nat.succ.inj size'
    rw [w586]
    exact held

/-- The stage script of `layout30 r` for a row of `key30.aks`. -/
def table30 (r : Key30.Row) (member : r ∈ Key30.rows) : Script :=
  (closed30 member).script

section Queries

variable {L B C S D : ℕ} (pub : Public) (proof : ByteArray)
  (fs : Sponge.Base L B C → Sponge.Y S C) (hash : Sponge.Str D → Bytes 32) {r : Key30.Row}
  {zMax rice : ℕ} {messages : Array Message} {rest : ℕ}

/-- For `layout30` of a row of `key30.aks`, the verifier has at most 587 queries of the sponge
and 2 queries of the digest oracle. -/
theorem verifierRun_bound30 (member : r ∈ Key30.rows)
    (layout : pub.layout = layout30 r zMax rice) :
    (verifierRun (L := L) (B := B) (C := C) (S := S) (D := D) pub proof).Bound 587 2 :=
  (table30 r member).verifierRun_bound pub proof ⟨zMax, rice, layout⟩

/-- For an accepted proof of `layout30` of a row of `key30.aks`, the events of the sponge before
the squeeze of the work of each stage `k < 587` are the events of a base, and this base is a
query of the verifier. -/
theorem verifierRun_asked30 (member : r ∈ Key30.rows)
    (layout : pub.layout = layout30 r zMax rice)
    (accepted : verifyProof (pub.withOracles fs hash) proof = .verdict .accept)
    (decoded : decode (pub.withOracles fs hash).sealed.ops proof = .ok (messages, rest)) {k : ℕ}
    (inside : k < 587) :
    ∃ base : Sponge.Base L B C,
      base.events = (stageTable30 r).eventsAt (pub.withOracles fs hash).sealed proof messages k ∧
        Sum.inl base ∈ (verifierRun pub proof).trace fs hash :=
  (table30 r member).verifierRun_asked pub proof fs hash ⟨zMax, rice, layout⟩ accepted decoded
    inside

end Queries

end NightstreamFPrime.Spec.Compression.Akita.Replay
