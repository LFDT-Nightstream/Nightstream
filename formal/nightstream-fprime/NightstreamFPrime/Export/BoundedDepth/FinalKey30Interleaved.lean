import NightstreamFPrime.Export.BoundedDepth.FinalKey30Bytes
import NightstreamFPrime.Export.BoundedDepth.CompressionSponge
import NightstreamFPrime.Spec.Compression.Akita.Replay.Members30

/-! The interleaved adversary of the join of the byte verifier of the Akita opening with the final
verifier over `crates/ns-compress/artifacts/key30.aks`, and the term of its session oracle
(`SPEC.md` Algorithm 10; Akita, ePrint 2026/1983, revision of 2026-11-23, Lemma 10.47 with (212);
`decisions/akita-compression.md`, difference (a); `SECURITY_MODEL.md`, `[SPONGE]` under
`[P2-PERM]`, and `[KECCAK]`).

- `Interleaved` is an algorithm with four oracles in any order: the table of the final verifier,
  the session oracle `H`, the Keccak sponge and the digest function. `Interleaved.eval` is its
  output for four tables, and `Interleaved.Bound` bounds its four query counts.
- `sessionArray h` is the session of `ns-compress` for the lanes `h`: the label `sessionLabel`, then
  lanes 0 to 3 as 8 bytes each, little-endian (`crates/ns-compress/src/transcript.rs`, `session`).
  It is the byte form of `Lifecycle.RandomOracle.Sponge.sessionBytes`, which
  `CompressionSponge.session` reads for the lanes of the sponge state after the full prefix
  (`sessionArray_session`). `sessionValues` reads the session value from the events of a sponge key.
- `viewAt` is the input of `H`: the messages before the batching root, and the message of the root
  with `normalWire`, which keeps the statement, the cells and the nonce and drops the other
  fields of the first Akita page; the compression transcript of `ns-compress` does not absorb
  them. `sessionOf one H p` is the session of a stage input for the answer of `H` at its view.
  `viewAt_joinAddress`: a joined key of a stage of the byte verifier has the view of its prefix.
- `sessionGame` is the run of the game with `H` as the digest oracle: the adversary, then the query
  of the verifier to `H` at the view of the stage input of the batching root, then
  `Replay.verifierRun` with this session. `sessionGame_eval`: its output is the verdict of
  `Replay.verifyOpen` in the real experiment.
- `SessionBad` is the pair of bad events of Akita Lemma 10.47 for the session: two inputs of `H`
  with one answer, or the answer of a first query to `H` that is the session of an earlier sponge
  query. `session_bad_le`: their probability is at most
  `(C(Q_P + 1, 2) + (Q_P + 1)·(Q + 587))/q^4`. -/

set_option autoImplicit false

namespace NightstreamFPrime.Export.BoundedDepth.FinalKey30

open NightstreamFPrime.Spec.Compression.Akita.Replay (CodeSlot Public layout30 pubOf30 model30)

open scoped BigOperators
open NightstreamFPrime.Spec NightstreamFPrime.Spec.FieldExtensionRing
open NightstreamFPrime.Spec.Folding.PiCCS.PaperJoint
open NightstreamFPrime.Spec.HyperNova.Construction2
open NightstreamFPrime.Spec.Compression.Production
open NightstreamFPrime.Spec.Compression.Akita NightstreamFPrime.Spec.Compression.Akita.Extract
open NightstreamFPrime.Spec.Checkpoint
open NightstreamFPrime.Spec.RandomOracle (OracleComp)
open NightstreamFPrime.Lifecycle NightstreamFPrime.Lifecycle.BoundedDepth
open NightstreamFPrime.Export.BoundedDepth.FinalVerifier (Mode Claims)
open FinalCommon (laidSetup)

attribute [local instance low] Classical.propDecidable

attribute [local instance] NightstreamFPrime.Export.BoundedDepth.FinalCommon.instAlgebraZqK
  NightstreamFPrime.Export.BoundedDepth.FinalCommon.instDegree2K

section Interleaved

/-- An algorithm with four oracles, in any order: `T` from `Point` to `Reply` (the table of the
final verifier), `H` from `In` to `Sess` (the session oracle), `H_FS` from `Fs` to `Y` (the
sponge) and `H_o` from `Msg` to `Dig` (the digest function). -/
inductive Interleaved (Point Reply In Sess Fs Y Msg Dig Out : Type) : Type where
  | done (out : Out)
  | table (point : Point) (next : Reply → Interleaved Point Reply In Sess Fs Y Msg Dig Out)
  | session (input : In) (next : Sess → Interleaved Point Reply In Sess Fs Y Msg Dig Out)
  | challenge (point : Fs) (next : Y → Interleaved Point Reply In Sess Fs Y Msg Dig Out)
  | digest (message : Msg) (next : Dig → Interleaved Point Reply In Sess Fs Y Msg Dig Out)

variable {Point Reply In Sess Fs Y Msg Dig Out : Type}

namespace Interleaved

/-- The output of the algorithm for the tables `T`, `H`, `fs` and `hash`. -/
def eval (T : Point → Reply) (H : In → Sess) (fs : Fs → Y) (hash : Msg → Dig) :
    Interleaved Point Reply In Sess Fs Y Msg Dig Out → Out
  | done out => out
  | table point next => (next (T point)).eval T H fs hash
  | session input next => (next (H input)).eval T H fs hash
  | challenge point next => (next (fs point)).eval T H fs hash
  | digest message next => (next (hash message)).eval T H fs hash

/-- The algorithm has at most `Q_T` queries to `T`, `Q_P` to `H`, `Q` to `H_FS` and `Q_dig` to
`H_o`. -/
inductive Bound : Interleaved Point Reply In Sess Fs Y Msg Dig Out → ℕ → ℕ → ℕ → ℕ → Prop
  | done (out : Out) (tables sessions queries digests : ℕ) :
      Bound (done out) tables sessions queries digests
  | table (point : Point) (next : Reply → Interleaved Point Reply In Sess Fs Y Msg Dig Out)
      (tables sessions queries digests : ℕ)
      (each : ∀ reply, Bound (next reply) tables sessions queries digests) :
      Bound (table point next) (tables + 1) sessions queries digests
  | session (input : In) (next : Sess → Interleaved Point Reply In Sess Fs Y Msg Dig Out)
      (tables sessions queries digests : ℕ)
      (each : ∀ answer, Bound (next answer) tables sessions queries digests) :
      Bound (session input next) tables (sessions + 1) queries digests
  | challenge (point : Fs) (next : Y → Interleaved Point Reply In Sess Fs Y Msg Dig Out)
      (tables sessions queries digests : ℕ)
      (each : ∀ answer, Bound (next answer) tables sessions queries digests) :
      Bound (challenge point next) tables sessions (queries + 1) digests
  | digest (message : Msg) (next : Dig → Interleaved Point Reply In Sess Fs Y Msg Dig Out)
      (tables sessions queries digests : ℕ)
      (each : ∀ answer, Bound (next answer) tables sessions queries digests) :
      Bound (digest message next) tables sessions queries (digests + 1)

/-- The algorithm with the oracles `H_FS` and `H` only, for the tables `T` and `hash`: `H` is the
digest oracle of this run. -/
def sessionRun (T : Point → Reply) (hash : Msg → Dig) :
    Interleaved Point Reply In Sess Fs Y Msg Dig Out → Digest.Run Fs Y In Sess Out
  | done out => .done out
  | table point next => (next (T point)).sessionRun T hash
  | session input next => .digest input fun answer => (next answer).sessionRun T hash
  | challenge point next => .challenge point fun answer => (next answer).sessionRun T hash
  | digest message next => (next (hash message)).sessionRun T hash

theorem eval_sessionRun (T : Point → Reply) (H : In → Sess) (fs : Fs → Y) (hash : Msg → Dig)
    (A : Interleaved Point Reply In Sess Fs Y Msg Dig Out) :
    (A.sessionRun T hash).eval fs H = A.eval T H fs hash := by
  induction A with
  | done out => rfl
  | table point next induction => exact induction (T point)
  | session input next induction => exact induction (H input)
  | challenge point next induction => exact induction (fs point)
  | digest message next induction => exact induction (hash message)

theorem Bound.sessionRun (T : Point → Reply) (hash : Msg → Dig)
    {A : Interleaved Point Reply In Sess Fs Y Msg Dig Out} {tables sessions queries digests : ℕ}
    (bounded : A.Bound tables sessions queries digests) :
    (A.sessionRun T hash).Bound queries sessions := by
  induction bounded with
  | done out tables sessions queries digests => exact .done _ _ _
  | table point next tables sessions queries digests each induction => exact induction (T point)
  | session input next tables sessions queries digests each induction =>
      exact .digest input _ queries sessions induction
  | challenge point next tables sessions queries digests each induction =>
      exact .challenge point _ queries sessions induction
  | digest message next tables sessions queries digests each induction =>
      exact induction (hash message)

end Interleaved

/-- The run with each digest query answered by `hash`: a run with the oracle `H_FS` only. -/
def withDigests {X Msg' Dig' : Type} (hash : Msg → Dig) :
    Digest.Run Fs Y Msg Dig X → Digest.Run Fs Y Msg' Dig' X
  | .done x => .done x
  | .challenge point next => .challenge point fun answer => withDigests hash (next answer)
  | .digest message next => withDigests hash (next (hash message))

theorem eval_withDigests {X Msg' Dig' : Type} (fs : Fs → Y) (hash : Msg → Dig)
    (other : Msg' → Dig') (run : Digest.Run Fs Y Msg Dig X) :
    (withDigests hash run).eval fs other = run.eval fs hash := by
  induction run with
  | done x => rfl
  | challenge point next induction => exact induction (fs point)
  | digest message next induction => exact induction (hash message)

theorem withDigests_bound {X Msg' Dig' : Type} (hash : Msg → Dig)
    {run : Digest.Run Fs Y Msg Dig X} {queries digests : ℕ}
    (bounded : run.Bound queries digests) :
    (withDigests (Msg' := Msg') (Dig' := Dig') hash run).Bound queries 0 := by
  induction bounded with
  | done x queries digests => exact .done _ _ _
  | challenge point next queries digests each induction =>
      exact .challenge point _ queries 0 induction
  | digest message next queries digests each induction => exact induction (hash message)

/-- A closed instance of the adversary class: one query to each of the four oracles. -/
theorem Interleaved.four_bound (point : Point) (input : In) (key : Fs) (message : Msg) (out : Out) :
    (Interleaved.table point fun _ => .session input fun _ => .challenge key fun _ =>
      .digest message fun _ => .done out :
        Interleaved Point Reply In Sess Fs Y Msg Dig Out).Bound 1 1 1 1 :=
  .table _ _ 0 1 1 1 fun _ => .session _ _ 0 0 1 1 fun _ => .challenge _ _ 0 0 0 1 fun _ =>
    .digest _ _ 0 0 0 0 fun _ => .done _ 0 0 0 0

end Interleaved

section Session

/-- The session bytes of the Akita opening for the lanes `h`: the label `sessionLabel`, then lanes
0 to 3, each as 8 bytes, little-endian (`crates/ns-compress/src/transcript.rs`, `session`). -/
def sessionArray (h : Fin 4 → F) : ByteArray :=
  ⟨((Lifecycle.RandomOracle.Sponge.sessionBytes CompressionSponge.sessionLabel (List.ofFn h)).map
    fun byte => byte.val.toUInt8).toArray⟩

theorem sessionArray_data (h : Fin 4 → F) :
    (sessionArray h).data.toList.map UInt8.toNat =
      (Lifecycle.RandomOracle.Sponge.sessionBytes CompressionSponge.sessionLabel
        (List.ofFn h)).map Fin.val := by
  simp only [sessionArray, List.toList_toArray, List.map_map]
  refine List.map_congr_left fun byte _ => ?_
  simp only [Function.comp_apply, Nat.toUInt8, UInt8.toNat_ofNat']
  exact Nat.mod_eq_of_lt byte.isLt

/-- For a sponge state with four lanes or more, the session bytes of its lanes 0 to 3 are the bytes
of `Lifecycle.RandomOracle.Sponge.sessionBytes`, which `CompressionSponge.session` reads for the
state after the full prefix. -/
theorem sessionArray_lanes {state : List F} (four : 4 ≤ state.length) :
    (sessionArray fun i => state[i.val]'(lt_of_lt_of_le i.isLt four)).data.toList.map
        UInt8.toNat =
      (Lifecycle.RandomOracle.Sponge.sessionBytes CompressionSponge.sessionLabel state).map
        Fin.val := by
  rw [sessionArray_data]
  have lanes : (List.ofFn fun i : Fin 4 => state[i.val]'(lt_of_lt_of_le i.isLt four)) =
      state.take 4 := by
    refine List.ext_getElem (by simp [four]) fun index inside _ => ?_
    rw [List.getElem_ofFn, List.getElem_take]
  unfold Lifecycle.RandomOracle.Sponge.sessionBytes
  rw [lanes, show Poseidon2.digestLen = 4 from rfl, List.take_take, Nat.min_self]

/-- The session bytes for lanes 0 to 3 of the sponge state after the compression transcript of a
run are the bytes of `CompressionSponge.session`, the Lean session of `ns-compress`. -/
theorem sessionArray_session {sizes : CompressionSponge.Sizes} {shape : Compression.Rust.Shape}
    {data : CompressionSponge.Run}
    (four : 4 ≤ (CompressionSponge.finalState sizes shape data).length) :
    (sessionArray fun i => (CompressionSponge.finalState sizes shape data)[i.val]'
        (lt_of_lt_of_le i.isLt four)).data.toList.map UInt8.toNat =
      (CompressionSponge.session sizes shape data).map Fin.val :=
  sessionArray_lanes four

/-- The session bytes fix the lanes. -/
theorem sessionArray_injective : Function.Injective sessionArray := by
  intro h h' same
  have data := congrArg (fun x : ByteArray => x.data.toList.map UInt8.toNat) same
  simp only [sessionArray_data] at data
  have bytes := List.map_injective_iff.mpr Fin.val_injective data
  have lanes := Lifecycle.RandomOracle.Sponge.sessionBytes_injective bytes
  have takeAll : ∀ g : Fin 4 → F, (List.ofFn g).take Poseidon2.digestLen = List.ofFn g :=
    fun g => List.take_of_length_le (by simp [Poseidon2.digestLen])
  rw [takeAll, takeAll] at lanes
  exact List.ofFn_injective lanes

/-- The session bytes have 88 bytes. -/
theorem sessionArray_size (h : Fin 4 → F) : (sessionArray h).size = 88 := by
  have count := congrArg List.length (sessionArray_data h)
  simp only [List.length_map, Array.length_toList, ByteArray.size_data] at count
  rw [count]
  unfold Lifecycle.RandomOracle.Sponge.sessionBytes
  rw [List.length_append, List.length_flatMap]
  have label : CompressionSponge.sessionLabel.length = 56 := by
    unfold CompressionSponge.sessionLabel
    rw [List.length_map]
    rfl
  have each : ∀ word : F, (Lifecycle.RandomOracle.Sponge.le8 word).length = 8 := fun word => by
    simp [Lifecycle.RandomOracle.Sponge.le8]
  simp [label, each, Poseidon2.digestLen]

/-- The session value in the events of a sponge key: the lanes whose session bytes the second
oldest event absorbs (`Replay.sessionEvent`), and no value when it has none. -/
noncomputable def sessionValues (events : List Replay.Duplex.Event) : List (Fin 4 → F) :=
  if found : ∃ h, Replay.sessionEvent events =
      some (.absorb (Replay.bytesMsg (sessionArray h))) then
    [Classical.choose found]
  else []

theorem length_sessionValues (events : List Replay.Duplex.Event) :
    (sessionValues events).length ≤ 1 := by
  unfold sessionValues
  split <;> simp

/-- The session value of events whose second oldest event absorbs the session of `h` is `h`. -/
theorem sessionValues_eq {events : List Replay.Duplex.Event} {h : Fin 4 → F}
    (read : Replay.sessionEvent events = some (.absorb (Replay.bytesMsg (sessionArray h)))) :
    sessionValues events = [h] := by
  have found : ∃ h, Replay.sessionEvent events =
      some (.absorb (Replay.bytesMsg (sessionArray h))) := ⟨h, read⟩
  unfold sessionValues
  rw [dite_eq_left found]
  have small : ∀ g : Fin 4 → F, (sessionArray g).size < 2 ^ 64 := fun g => by
    rw [sessionArray_size]
    norm_num
  have bytes := Replay.Duplex.Event.absorb.inj
    (Option.some.inj ((Classical.choose_spec found).symm.trans read))
  rw [sessionArray_injective (Replay.bytesMsg_inj (small _) (small _) bytes)]

/-- The positions of the session oracle in the queries of a run: the session value of a sponge key,
and none for a query to `H`. -/
noncomputable def sessionPositions {L B C : ℕ} {In' : Type} :
    Replay.Sponge.Base L B C ⊕ In' → List (Fin 4 → F) :=
  Sum.elim (fun base => sessionValues base.events) fun _ => []

theorem sessionPositions_inl {L B C : ℕ} {In' : Type} (point : Replay.Sponge.Base L B C) :
    sessionPositions (In' := In') (.inl point) = sessionValues point.events := by
  unfold sessionPositions
  rw [Sum.elim_inl]

theorem sessionPositions_inr {L B C : ℕ} {In' : Type} (input : In') :
    sessionPositions (L := L) (B := B) (C := C) (.inr input) = [] := by
  unfold sessionPositions
  rw [Sum.elim_inr]

theorem length_sessionPositions {L B C : ℕ} {In' : Type}
    (query : Replay.Sponge.Base L B C ⊕ In') : (sessionPositions query).length ≤ 1 := by
  cases query with
  | inl point =>
      rw [sessionPositions_inl]
      exact length_sessionValues point.events
  | inr input =>
      rw [sessionPositions_inr]
      exact Nat.zero_le 1

/-- The lanes have `q^4` values. -/
theorem card_lanes : Fintype.card (Fin 4 → F) = fieldModulus ^ 4 := by
  rw [Fintype.card_eq_nat_card, Nat.card_fun, Nat.card_eq_fintype_card (α := Fin fieldModulus),
    Nat.card_eq_fintype_card (α := Fin 4), Fintype.card_fin, Fintype.card_fin]

end Session

section View

variable {r : Key30.Row} {E : Type} [CommRing E] [Algebra Zq E] {s t : ℕ}

/-- The note of a wire message with only the statement of the Akita opening: the commitments, the
values and the points of the note, and one fixed value for each other field. The other fields of
the first Akita page are not in the compression transcript of `ns-compress`, so the session does
not read them. -/
noncomputable def normalNote (n : Key30.Note r E) : Key30.Note r E :=
  { (Classical.choice ⟨n⟩ : Key30.Note r E) with
    commit := n.commit
    value := n.value
    point := n.point }

/-- `normalNote` reads only the statement of the note. -/
theorem normalNote_eq {n n' : Key30.Note r E} (commit : n.commit = n'.commit)
    (value : n.value = n'.value) (point : n.point = n'.point) : normalNote n = normalNote n' := by
  unfold normalNote
  rw [commit, value, point]

/-- A wire message with `normalNote` for its data. -/
noncomputable def normalWire (w : Key30.Wire r E) : Key30.Wire r E :=
  ⟨normalNote w.data, w.cells, w.nonce⟩

/-- The input of the session oracle at the stage `s` for the messages of a key: the messages before
the message `s`, and the message `s` with `normalWire`. This is the part of the transcript that the
Poseidon2 sponge of `ns-compress` absorbs before the session (`crates/ns-compress/src/verifier.rs`,
`session`). -/
noncomputable def viewAt (one : 1 ≤ s) (a : Address (Key30.Wire r E) (s + t)) :
    Address (Key30.Wire r E) (s + t) :=
  ⟨a.first, a.rest.take (s - 1) ++ [normalWire ((a.rest[s - 1]?).getD a.first)], by
    have := a.short
    simp only [List.length_append, List.length_take, List.length_singleton]
    omega⟩

/-- The session of a stage input for the session oracle `H`: `sessionArray` of the answer of `H` at
the input `viewAt` of its messages. -/
noncomputable def sessionOf {Reply : Type} (one : 1 ≤ s)
    (H : Address (Key30.Wire r E) (s + t) → Fin 4 → F) (p : Prefix (Key30.Wire r E) Reply (s + t)) :
    ByteArray :=
  sessionArray (H (viewAt one p.address))

/-- The view of a joined key of a stage input `p` is the view of `p`, when the first message of the
key of the byte verifier has the statement of the message `s` of `p`. -/
theorem viewAt_joinAddress (one : 1 ≤ s) {Reply : Type} (p : Prefix (Key30.Wire r E) Reply (s + t))
    (long : s - 1 ≤ p.rest.length) (a : Address (Key30.Wire r E) t)
    (statement : normalNote a.first.data = normalNote (p.wire s).data) :
    viewAt one (joinAddress one (rootMessage s p) p a) = viewAt one p.address := by
  obtain ⟨k, rfl⟩ : ∃ k, s = k + 1 := ⟨s - 1, by omega⟩
  simp only [Nat.add_sub_cancel] at long ⊢
  have front : ((p.rest.take k).map Prod.snd).length = k := by
    rw [List.length_map, List.length_take]
    omega
  refine Address.ext rfl ?_
  show ((p.rest.take k).map Prod.snd ++ rootMessage (k + 1) p a.first :: a.rest).take k ++
      [normalWire
        ((((p.rest.take k).map Prod.snd ++ rootMessage (k + 1) p a.first :: a.rest)[k]?).getD
          p.first)] =
    (p.rest.map Prod.snd).take k ++ [normalWire (((p.rest.map Prod.snd)[k]?).getD p.first)]
  rw [List.take_left' front, ← List.map_take, List.getElem?_append_right (le_of_eq front), front,
    Nat.sub_self, List.getElem?_cons_zero, Option.getD_some]
  congr 2
  have wire : p.wire (k + 1) = ((p.rest.map Prod.snd)[k]?).getD p.first := by
    simp [Prefix.wire]
  rw [← wire]
  show (⟨normalNote a.first.data, (p.wire (k + 1)).cells, (p.wire (k + 1)).nonce⟩ :
      Key30.Wire r E) = ⟨normalNote (p.wire (k + 1)).data, (p.wire (k + 1)).cells,
        (p.wire (k + 1)).nonce⟩
  rw [statement]

end View

section Statement

variable {r : Key30.Row} {E : Type} [Field E] [Algebra Zq E] [Degree2 E] (base : Public)

/-- Each page of the byte verifier for the public input `ofNote30 … note` has the statement of
`note`, so `normalNote` of its data is `normalNote note`. -/
theorem normalNote_stagePage30 (session : ByteArray) (note : Key30.Note r E) (proof : ByteArray)
    (messages : Array Replay.Message) (tLast : ℕ → Rq Key30.terminal.innerDegree)
    (eLast : Rq Key30.terminal.innerDegree) (k : ℕ) :
    normalNote (Replay.stagePage30 (E := E) r (Replay.ofNote30 r base session note) proof messages
      tLast eLast k).data = normalNote note := by
  obtain ⟨commit, value, place⟩ := Replay.stagePage30_statement (E := E) r
    (Replay.ofNote30 r base session note) proof messages tLast eLast k
  refine normalNote_eq (commit.trans Replay.rootCommit30_ofNote30)
    (value.trans Replay.rootValue30_ofNote30) ?_
  funext g i
  have points := List.ofFn_injective (congrFun place g)
  exact (congrFun points i).trans (Replay.rootPoint_ofNote30 g i)

end Statement

section Game

variable {logicalWidth : Nat}
  {publicFits : ringDegree * PaperAlgebra.publicRingColumns ≤
    RingCarrierLayout.carrierWidth logicalWidth}
  {mode : Mode}

variable (setup : FinalVerifier.Setup mode logicalWidth publicFits)
  (shape : Claims logicalWidth publicFits) {r : Key30.Row} (base : Public) {Coord : Type}
  [Fintype Coord] [DecidableEq Coord] {t L B C S D : ℕ}

local notation "s₀" => finalRoot (laidSetup setup shape) shape

local notation "Wire₀" => Key30.Wire r K

local notation "Reply₀" => Option Coord → CodeSlot K

/-- The stage input of the stage `s` of the transcript with the messages `w`. -/
noncomputable abbrev pointOf {Wire Reply : Type} [Nonempty Reply] (s : ℕ) (w : ℕ → Wire)
    (table : Address Wire (s + t) → Reply) : Prefix Wire Reply (s + t) :=
  joinPoint s (.done w) table

/-- The messages of the stage input of the stage `s` do not read the table. -/
theorem pointOf_address {Wire Reply : Type} [Nonempty Reply] (s : ℕ) (w : ℕ → Wire)
    (table other : Address Wire (s + t) → Reply) :
    (pointOf s w table).address = (pointOf s w other).address :=
  (Spec.Compression.Akita.Extract.transcript (s + t) fun _ => True).address_path w table other s

/-- The run of the session game over `key30.aks` for an interleaved adversary `A`, with `H` as its
digest oracle, for the table `table` of the final verifier and the digest function `hash`: `A`,
whose queries to the table are keys of rank below the batching root `s₀`, gives the wires `w` and
the bytes; the verifier asks `H` at `viewAt` of the stage input `p` of `s₀` of the transcript of
`w`, and then runs `Replay.verifierRun` on the bytes for `pubOf30 r base` with this session at
`p`. -/
noncomputable def sessionGame
    (A : Interleaved {a : Address Wire₀ (s₀ + t) // a.rest.length < s₀} Reply₀
      (Address Wire₀ (s₀ + t)) (Fin 4 → F) (Replay.Sponge.Base L B C) (Replay.Sponge.Y S C)
      (Replay.Sponge.Str D) (Replay.Bytes 32) ((ℕ → Wire₀) × ByteArray))
    (table : Address Wire₀ (s₀ + t) → Reply₀) (hash : Replay.Sponge.Str D → Replay.Bytes 32) :
    Digest.Run (Replay.Sponge.Base L B C) (Replay.Sponge.Y S C) (Address Wire₀ (s₀ + t))
      (Fin 4 → F) Replay.Outcome :=
  (A.sessionRun (table ∘ Subtype.val) hash).bind fun out =>
    .digest (viewAt (finalRoot_pos _ _) (pointOf s₀ out.1 table).address) fun h =>
      withDigests hash (Replay.verifierRun
        (pubOf30 r base (fun _ => sessionArray h) s₀ (pointOf s₀ out.1 table)) out.2)

variable (A : Interleaved
    {a : Address (Key30.Wire r K) (finalRoot (laidSetup setup shape) shape + t) //
      a.rest.length < finalRoot (laidSetup setup shape) shape}
    (Option Coord → CodeSlot K)
    (Address (Key30.Wire r K) (finalRoot (laidSetup setup shape) shape + t)) (Fin 4 → F)
    (Replay.Sponge.Base L B C) (Replay.Sponge.Y S C) (Replay.Sponge.Str D) (Replay.Bytes 32)
    ((ℕ → Key30.Wire r K) × ByteArray))

omit [Fintype Coord] [DecidableEq Coord] in
/-- The output of the session game is the verdict of `Replay.verifyOpen` in the real experiment:
for the wires `w` and the bytes of `A` with the four tables, the verifier reads the bytes for
`pubOf30 r base (sessionOf one H) s₀ p` with the sponge of `fs` and the digest function `hash`, with
`p` the stage input of `s₀` of the transcript of `w`. -/
theorem sessionGame_eval (table : Address Wire₀ (s₀ + t) → Reply₀)
    (H : Address Wire₀ (s₀ + t) → Fin 4 → F)
    (fs : Replay.Sponge.Base L B C → Replay.Sponge.Y S C)
    (hash : Replay.Sponge.Str D → Replay.Bytes 32) :
    (sessionGame setup shape base A table hash).eval fs H =
      Replay.verifyOpen
        ((pubOf30 r base (sessionOf (finalRoot_pos _ _) H) s₀
          (pointOf s₀ (A.eval (table ∘ Subtype.val) H fs hash).1 table)).withOracles fs hash)
        (A.eval (table ∘ Subtype.val) H fs hash).2 := by
  unfold sessionGame
  rw [Digest.Run.eval_bind, Interleaved.eval_sessionRun]
  show (withDigests hash (Replay.verifierRun _ _)).eval fs H = _
  rw [eval_withDigests, Replay.verifierRun_eval]
  rfl

/-- The bad events of the session oracle in the session game (Akita Lemma 10.47 for the digest
type of the session, with `H` as the digest oracle): two different inputs of `H` with one answer
(`Digest.Run.Collided`), or the answer of a first query of an input to `H` that is the session
value of an earlier sponge query (`Digest.Run.Guessed` with `sessionPositions`). -/
def SessionBad (table : Address Wire₀ (s₀ + t) → Reply₀)
    (H : Address Wire₀ (s₀ + t) → Fin 4 → F)
    (fs : Replay.Sponge.Base L B C → Replay.Sponge.Y S C)
    (hash : Replay.Sponge.Str D → Replay.Bytes 32) : Prop :=
  Digest.Run.Collided fs H (sessionGame setup shape base A table hash) ∨
    Digest.Run.Guessed fs sessionPositions H (sessionGame setup shape base A table hash)

/-- The session game has at most `Q + 587` sponge queries and `Q_P + 1` queries to `H`, for an
interleaved adversary with at most `Q` sponge queries and `Q_P` queries to `H`. -/
theorem sessionGame_bound (member : r ∈ Key30.rows) {zMax rice : ℕ}
    (layout : base.layout = layout30 r zMax rice) {tables sessions queries digests : ℕ}
    (bounded : A.Bound tables sessions queries digests)
    (table : Address Wire₀ (s₀ + t) → Reply₀) (hash : Replay.Sponge.Str D → Replay.Bytes 32) :
    (sessionGame setup shape base A table hash).Bound (queries + 587) (sessions + 1) := by
  refine (Interleaved.Bound.sessionRun _ hash bounded).bind fun out => ?_
  refine .digest _ _ 587 0 fun h => withDigests_bound (digests := 2) hash ?_
  exact (model30 (E := K) (Coord := Coord) member).verifierRun_bound _ out.2 ⟨zMax, rice, layout⟩

/-- The session term (Akita Lemma 10.47 with (212) for the digest type of the session): for an
interleaved adversary with at most `Q_P` queries to the session oracle `H` and at most `Q` sponge
queries, with a uniform table of the final verifier, a uniform `H`, a uniform table of the sponge
and a uniform digest function, the probability of a bad event of the session oracle is at most
`(C(Q_P + 1, 2) + (Q_P + 1)·(Q + 587))/q^4`. The verifier asks `H` once and the sponge at most 587
times, and each sponge key has at most one session value. -/
theorem session_bad_le (member : r ∈ Key30.rows) {zMax rice : ℕ}
    (layout : base.layout = layout30 r zMax rice) {tables sessions queries digests : ℕ}
    (bounded : A.Bound tables sessions queries digests) :
    𝔼 table : Address Wire₀ (s₀ + t) → Reply₀, 𝔼 H : Address Wire₀ (s₀ + t) → Fin 4 → F,
      𝔼 fs : Replay.Sponge.Base L B C → Replay.Sponge.Y S C,
        𝔼 hash : Replay.Sponge.Str D → Replay.Bytes 32,
          (if SessionBad setup shape base A table H fs hash then (1 : ℝ) else 0) ≤
      (((sessions + 1).choose 2 + (sessions + 1) * (queries + 587) : ℕ) : ℝ) /
        (fieldModulus : ℝ) ^ 4 := by
  have card : (Fintype.card (Fin 4 → F) : ℝ) = (fieldModulus : ℝ) ^ 4 := by
    rw [card_lanes, Nat.cast_pow]
  refine Replay.Simulate.expect_le_const _ _ fun table => ?_
  rw [Finset.expect_comm]
  refine Replay.Simulate.expect_le_const _ _ fun fs => ?_
  rw [Finset.expect_comm]
  refine Replay.Simulate.expect_le_const _ _ fun hash => ?_
  have game := sessionGame_bound setup shape base A member layout bounded table hash
  have few : ∀ H : Address Wire₀ (s₀ + t) → Fin 4 → F,
      (((sessionGame setup shape base A table hash).trace fs H).flatMap
        sessionPositions).length ≤ queries + 587 := fun H =>
    (Digest.Run.positions_le fs sessionPositions
      (fun point => length_sessionPositions (.inl point)) (fun _ => sessionPositions_inr _) game
      H).trans_eq
      (one_mul _)
  have bad := Digest.Run.bad_le fs sessionPositions game few
  rw [card] at bad
  refine le_trans (le_of_eq ?_) bad
  exact Finset.expect_congr rfl fun H _ => Replay.indicator_congr Iff.rfl

end Game

end NightstreamFPrime.Export.BoundedDepth.FinalKey30
