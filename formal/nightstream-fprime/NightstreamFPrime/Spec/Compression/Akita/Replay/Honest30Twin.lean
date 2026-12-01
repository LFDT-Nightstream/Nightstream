import NightstreamFPrime.Spec.Compression.Akita.Replay.HonestTwin
import NightstreamFPrime.Spec.Compression.Akita.Replay.Honest30Quiet
import NightstreamFPrime.Spec.Compression.Akita.Replay.Honest30Sends

/-! The plain sum-check rounds of the levels of a row of `key30.aks` on the bytes of given wire
messages, from the honest path of the checks of a level (Akita revision `d50f700`; ePrint
2026/1983, revision of 2026-11-23, Theorem 3.3, Theorem 10.9 and Section 10.3).

- `ranBefore_extend30`: on the bytes `bytesOf30` with `Fit30`, `Responds30`, the work event
  `Worked30` and `PoolsBefore30`, a run with no stop before `limitAt k` has no stop before each
  index `c` up to the first check of `checks30` (or the terminal) from `limitAt k`: the steps
  between are reads, absorbs, works, response nonces and pools.
- `sendsTwin_tier`: `sends_twin` for the checks of a level `T` on the stages of the level, with
  the draws from the answers of the transcript.
- `summed30At_of_sends`: `SumOk` at each plain round of `pathAt30 … ℓ` up to the stage `k`, for a
  transcript whose wire messages up to `k` are `wires`, gives `Summed30At … k ℓ`. -/

set_option autoImplicit false

namespace NightstreamFPrime.Spec.Compression.Akita.Replay

open NightstreamFPrime.Spec.Compression.Lib NightstreamFPrime.Spec.Compression.Game
open NightstreamFPrime.Spec.Compression (Game)
open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Extract (Tier view Prefix)

open Replayer

section Extend

variable {E : Type} [Field E] [Algebra Zq E] [Degree2 E] {r : Key30.Row}

/-- On the bytes `bytesOf30` of the wire messages `wires` with `Fit30`, `Responds30`, the work
event `Worked30` and `PoolsBefore30`, a run with no stop before `limitAt k` has no stop before
`c`, when each check of `checks30` and the terminal from `limitAt k` is at `c` or later. A first
stop before `c` is not at a check (`reject30_mem`), not a mismatch (`replay_matches30`), and not at
a work, a response nonce or a pool. -/
theorem ranBefore_extend30 (member : r ∈ Key30.rows) {pub : Public} {zMax rice : ℕ}
    (layout : pub.layout = layout30 r zMax rice)
    (scripted : script pub.layout pub.plan = .ok pub.ops) {full : Array Fq}
    (terminalSetup : pub.setupFor pub.layout.terminal.setupCount = some full)
    {wires : ℕ → Key30.Wire r E} {work respond : ℕ → ℕ} (fit : Fit30 r pub wires work respond)
    (responds : Responds30 pub respond)
    (worked : Worked30 pub (encodeProof pub.ops
      (Encode.place pub.ops.toList 0 (bytesOf30 r pub wires work respond)).toArray)
      (Encode.place pub.ops.toList 0 (bytesOf30 r pub wires work respond)).toArray)
    (pools : PoolsBefore30 pub (encodeProof pub.ops
      (Encode.place pub.ops.toList 0 (bytesOf30 r pub wires work respond)).toArray)
      (Encode.place pub.ops.toList 0 (bytesOf30 r pub wires work respond)).toArray)
    {k c : ℕ}
    (ran : (runFrom pub (encodeProof pub.ops
      (Encode.place pub.ops.toList 0 (bytesOf30 r pub wires work respond)).toArray)
      (Encode.place pub.ops.toList 0 (bytesOf30 r pub wires work respond)).toArray
      (pub.ops.zipIdx.toList.take (limitAt pub.ops.toList k)) (channelStart pub)).1 = .ok ())
    (quiet : ∀ i ∈ checks30 ++ [1877], limitAt pub.ops.toList k ≤ i → c ≤ i) :
    (runFrom pub (encodeProof pub.ops
      (Encode.place pub.ops.toList 0 (bytesOf30 r pub wires work respond)).toArray)
      (Encode.place pub.ops.toList 0 (bytesOf30 r pub wires work respond)).toArray
      (pub.ops.zipIdx.toList.take c) (channelStart pub)).1 = .ok () := by
  have decoded := decode_encode_place (dataFit_bytesOf30 fit)
  rcases stop : (replay pub pub.ops _ _).1 with _ | st
  · exact runFrom_take_ok pub _ _ _ c _ ((replay_none_iff pub pub.ops _ _).mp stop)
  · obtain ⟨op, at_, before, stepped⟩ := replay_stop_at _ _ _ pub.ops stop
    have late : c ≤ st.op := by
      by_contra early
      by_cases low : st.op < limitAt pub.ops.toList k
      · have upto := runFrom_take_ok pub _ _ _ (st.op + 1) _ ran
        rw [List.take_take, Nat.min_eq_left low] at upto
        rw [(stateBefore_succ pub _ _ pub.ops at_ upto).1] at stepped
        cases stepped
      · rcases st with ⟨i, site⟩ | ⟨i, site⟩ | k'
        · simp only [Stop.op] at at_ before stepped low early
          have grinds := step_noWork _ _ _ i op _ stepped
          cases op with
          | work site' level bits =>
              rw [worked i site' level bits at_ before _ at_] at stepped
              cases stepped
          | challenge key count =>
              rw [pools i _ at_ rfl before _ at_] at stepped
              cases stepped
          | squeeze level group G =>
              rw [pools i _ at_ rfl before _ at_] at stepped
              cases stepped
          | foldNonce level width =>
              rw [step_foldNonce30 fit responds at_ before] at stepped
              cases stepped
          | _ => cases grinds
        · simp only [Stop.op] at at_ before stepped low early
          exact early (quiet i (reject30_mem member layout scripted at_ stepped) (by omega))
        · exact replay_matches30 member layout scripted decoded terminalSetup k' stop
    have cut := runFrom_take_ok pub _ _ _ c _ before
    rwa [List.take_take, Nat.min_eq_left late] at cut

end Extend

section Tier

variable {Block : Type} {Ring : Block → Type}
  {Stmt Brk Wit Weak Wire Coord Slot Source β : Type} [Fintype Coord] [DecidableEq Coord]
  [Fintype Slot] {total : ℕ}
  {T : Tier Block Ring Stmt Brk Wit Weak Wire Coord Slot (Option β) Source}
  {point : Prefix Wire (Option Coord → Slot) total} {c : (b : Block) → Ring b} {source : Source}
  {E : Type} [Field E] {plain : ℕ → ℕ → ℕ → Prop} {path : List Move} {K : ℕ} {result : β}

/-- `sends_twin` for the checks of a level `T` on the stages of the level up to the stage `K`: a
run of the checks on their path on the transcript to a result `some _`, `Follows` of the path of
the code, its messages (`HonestOk`), its draws from the answers of the transcript and `Guards`
give `SumOk` at each plain round up to `K`. -/
theorem sendsTwin_tier (long : T.finish ≤ point.rest.length) (inside : T.start + 1 ≤ K)
    (covered : K < T.finish)
    (follows : Extract.Follows (T.check (point.wire T.start) c source) path (K - (T.start + 1)))
    (runs : (T.check (point.wire T.start) c source).Runs
      (Extract.pathOf T.read (T.check (point.wire T.start) c source) (point.wire (T.start + 1)) 0
        (((point.rest.take T.finish).drop (T.start + 1)).map fun move => (view move.1, move.2)))
      (some result))
    (honest : Sends (HonestOk T.read point.wire E plain) K path (T.start + 1) 0)
    (drawn : ∀ j < K - (T.start + 1), ∀ (C : Type) (c' : C),
      (Extract.draws path)[j]? = some (Move.draw c') →
      ∀ answer, point.reply (T.start + 1 + j) = some answer →
        ∀ (finite : Fintype C) (nonempty : Nonempty C),
          @Extract.sample (Coord → Slot) _ C finite nonempty (view answer) = c')
    (guards : Guards E plain K (T.check (point.wire T.start) c source) path (T.start + 1) 0) :
    Sends (SumOk T.read point.wire E plain) K path (T.start + 1) 0 := by
  refine (sends_twin path _ (T.start + 1) 0 _ result inside follows runs honest
    (fun j below C c' at_ => ?_) guards).1
  have finish : T.finish = T.start + 1 + T.costs.length := rfl
  have early : T.start + 1 + j < point.rest.length := by omega
  have stage : T.start + 1 + j < T.finish := by omega
  refine ⟨(view (point.rest[T.start + 1 + j]'early).1, (point.rest[T.start + 1 + j]'early).2),
    ?_, ?_, fun finite nonempty => drawn j below C c' at_ _ ?_ finite nonempty⟩
  · rw [List.getElem?_map, List.getElem?_drop, List.getElem?_take, ite_eq_left stage,
      List.getElem?_eq_getElem early]
    rfl
  · show (point.rest[T.start + 1 + j]'early).2 =
      ((point.rest[T.start + 1 + j]?).map Prod.snd).getD point.first
    rw [List.getElem?_eq_getElem early]
    rfl
  · show (point.rest[T.start + 1 + j]?).map Prod.fst = _
    rw [List.getElem?_eq_getElem early]
    rfl

end Tier

section Summed

variable {E : Type} [Field E] [Algebra Zq E] [Degree2 E] {r : Key30.Row} {pub : Public}
  {proof : ByteArray} {messages : Array Message} {Coord Slot : Type} {total : ℕ}

/-- `SumOk` at each plain round of `pathAt30 … ℓ` on the last state of the level up to the stage
`k`, on a transcript whose wire messages up to `k` are `wires`, gives `Summed30At … k ℓ`. -/
theorem summed30At_of_sends {point : Prefix (Key30.Wire r E) (Option Coord → Slot) total}
    {wires : ℕ → Key30.Wire r E} {k : ℕ} {ℓ : Fin 7} (early : first30 ℓ ≤ k)
    (wired : ∀ j ≤ k, point.wire j = wires j)
    (sends : Sends (SumOk Extract.Page.read point.wire E (plain30 r ℓ)) k
      (pathAt30 E pub (stateBefore pub proof messages pub.ops (last30 r ℓ)) r ℓ) (first30 ℓ) 0) :
    Summed30At pub proof messages wires k ℓ := by
  intro j below i n m marked found
  have summed := sends.segments j (by omega) i (Move.recv m) found n marked m rfl
  rwa [wired _ (by omega)] at summed

end Summed

end NightstreamFPrime.Spec.Compression.Akita.Replay
