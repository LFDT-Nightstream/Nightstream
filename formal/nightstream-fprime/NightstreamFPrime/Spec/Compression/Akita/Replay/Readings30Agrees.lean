import NightstreamFPrime.Spec.Compression.Akita.Replay.Readings30
import NightstreamFPrime.Spec.Compression.Akita.Replay.JoinGiven

/-! `Tier.Agrees` for one level of a tower of a row of `key30.aks` from the readings of its
stages (Akita revision `d50f700`; ePrint 2026/1983, revision of 2026-11-23, Section 8.2
`[KECCAK]` and Section 10.3; `docs/akita-work/w22/key30-plan.md`, phase P5;
`Replay/Readings30.lean`, `Replay/Path30.lean`, `Replay/Path30Final.lean`;
`Replay/StageDrawsAgrees.lean` has `Tier.agrees_of_reads` for `key20.aks`).

- `first30_le`: the first stage of the path of each level is at most 493.
- `Tier.agrees_of_reads30`: `Tier.Agrees` for the level `ℓ` of an accepted proof of `layout30 r`,
  from the fold reading of the level and `Stages.FieldReads` at each stage with a field draw. -/

set_option autoImplicit false

namespace NightstreamFPrime.Spec.Compression.Akita.Replay

open NightstreamFPrime.Spec.Compression.Lib NightstreamFPrime.Spec.Compression.Game
open NightstreamFPrime.Spec.Compression (Game)
open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Extract (Tier view Prefix draws)

open Replayer

theorem first30_le : ∀ ℓ : Fin 7, first30 ℓ ≤ 493 := by decide

variable {E : Type} [Field E] [Fintype E] [DecidableEq E] [Algebra Zq E] [Degree2 E]
  {Coord : Type} [Fintype Coord] [DecidableEq Coord] {total : ℕ} {r : Key30.Row}
  {pub : Public} {proof : ByteArray} {messages : Array Message}
  {answer : List Duplex.Event → ℕ → ByteArray}

omit [DecidableEq E] in
/-- `Tier.Agrees` for the level `ℓ` of an accepted proof of `layout30 r` with the work bits of
the stage table and an ideal sponge: when the checks of the level run on the path of the code,
the answer of its fold stage decodes to `c`, and the answer of each stage with a field draw gives
the draw (`Stages.FieldReads`). `started` and `finished`: the stages of the level after its fold
stage are the stages of the draws of its path. -/
theorem Tier.agrees_of_reads30 {Block : Type} {Ring : Block → Type} [∀ b, Zero (Ring b)]
    {Stmt Brk Wit Weak Result Source : Type}
    {T : Tier Block Ring Stmt Brk Wit Weak (Key30.Wire r E) Coord (CodeSlot E) Result Source}
    {c : (b : Block) → Ring b} {source : Source}
    {point : Prefix (Key30.Wire r E) (Option Coord → CodeSlot E) total}
    (member : r ∈ Key30.rows) {zMax rice : ℕ} (layout : pub.layout = layout30 r zMax rice)
    (accepted : runProof pub proof = .verdict .accept) {full : Array Fq}
    (terminalSetup : pub.setupFor pub.layout.terminal.setupCount = some full) {rest : ℕ}
    (decoded : decode pub.ops proof = .ok (messages, rest)) (bits : (stageTable30 r).Bits pub)
    (ideal : pub.sponge.ideal = some answer) (ℓ : Fin 7) (started : T.start + 1 = first30 ℓ)
    (finished : T.finish = first30 ℓ + (draws30 r ℓ).length)
    (long : 587 ≤ point.rest.length) {result : Result}
    (runs : (T.check (point.wire T.start) c source).Runs (path30 r pub proof messages E ℓ)
      result)
    (fold : ∀ reply, point.reply T.start = some reply →
      ∀ b, T.decode b (reply (T.block b)) = some (c b))
    (field : ∀ k < 587, ∀ d : Draw, (stageTable30 r).draw k = some d →
      ∀ reply, point.reply k = some reply →
        (stageTable30 r).FieldReads pub proof messages answer k d reply) :
    Tier.Agrees T c (path30 r pub proof messages E ℓ) source point := by
  obtain ⟨erased, ran⟩ := ran_of_accept30 member layout accepted terminalSetup decoded
  have le := first30_le ℓ
  have inside : T.start < point.rest.length := by omega
  refine ⟨⟨(point.rest[T.start]).1, ?_, fold _ ?_⟩, ?_⟩
  · show (point.rest[T.start]?).map Prod.fst = _
    rw [List.getElem?_eq_getElem inside]
    rfl
  · show (point.rest[T.start]?).map Prod.fst = _
    rw [List.getElem?_eq_getElem inside]
    rfl
  refine Extract.samples_of_draws _ _ _ runs fun j C c' drawn => ?_
  rw [← pathAt30_final E member layout accepted terminalSetup decoded ℓ, draws_pathAt30,
    List.getElem?_map] at drawn
  obtain ⟨d, at_, moved⟩ := Option.map_eq_some_iff.mp drawn
  obtain ⟨values, pooled, same⟩ := draw30_value E member erased bits ℓ at_ (ran _) ideal
  obtain ⟨draw, -, -, below⟩ := draws30_checked member ℓ at_
  have short : j < (draws30 r ℓ).length := (List.getElem?_eq_some_iff.mp at_).1
  have here : first30 ℓ + j < point.rest.length := by omega
  have answered : point.reply (first30 ℓ + j) = some (point.rest[first30 ℓ + j]).1 := by
    show (point.rest[first30 ℓ + j]?).map Prod.fst = _
    rw [List.getElem?_eq_getElem here]
    rfl
  have sampled := field _ below d draw _ answered values pooled
  cases moved
  refine ⟨view (point.rest[first30 ℓ + j]).1, ?_, fun finite nonempty =>
    (sampled finite nonempty).trans same.symm⟩
  rw [List.getElem?_map, List.getElem?_drop, List.getElem?_take_of_lt (by omega), started,
    List.getElem?_eq_getElem here]
  rfl

end NightstreamFPrime.Spec.Compression.Akita.Replay
