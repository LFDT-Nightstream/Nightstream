import NightstreamFPrime.Spec.Compression.Akita.Replay.SpongeModel
import NightstreamFPrime.Spec.Compression.Akita.Replay.StageDrawsAgrees

/-! The stage maps of the opening of `key20.aks` on the answer type of the finite sponge (Akita
revision `d50f700`; ePrint 2026/1983, revision of 2026-11-23, Section 8.2 `[KECCAK]`, (146) and
Lemma 10.47; `docs/akita-work/w21/design.md`, sections 2 and 5; `Replay/SpongeModel.lean`,
`Replay/StageCoupling.lean`, `Replay/StageDraws.lean`). -/

set_option autoImplicit false

namespace NightstreamFPrime.Spec.Compression.Akita.Replay

open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Extract (view)
open Bytes

open Replayer

section Base

variable {L B C S : ℕ}

/-- The base of a query whose first event is not a squeeze has the events of the query. -/
theorem Sponge.events_of_split {events : List Duplex.Event} {count : ℕ} {base : Sponge.Base L B C}
    {sub : Sponge.Sub S C} (head : ∀ c rest, events ≠ .squeeze c :: rest)
    (found : Sponge.split events count = some (base, sub)) : base.events = events := by
  have parts := (Sponge.split_eq_some.mp found).1
  unfold Sponge.Sub.events at parts
  cases counts : sub.counts with
  | nil =>
      rw [counts] at parts
      exact parts.symm
  | cons c rest =>
      rw [counts] at parts
      exact (head c _ parts).elim

/-- A work check with one bit or more that passes on the answer for events whose first event is
not a squeeze gives a base with these events. -/
theorem Sponge.base_of_worked (fs : Sponge.Base L B C → Sponge.Y S C)
    {events : List Duplex.Event} (head : ∀ c rest, events ≠ .squeeze c :: rest) {bits : ℕ}
    (positive : 1 ≤ bits) (passed : worked (Sponge.answerOf fs events 8) bits = true) :
    ∃ base : Sponge.Base L B C, base.events = events := by
  obtain ⟨base, sub, found⟩ := Sponge.split_of_worked fs positive passed
  exact ⟨base, Sponge.events_of_split head found⟩

end Base

section Fields

variable {E : Type} [Field E] [Algebra Zq E] [Degree2 E]

theorem listFn_into (out : Array Ext) {count i : ℕ} (small : i < out.size) (lt : i < count) :
    listFn count (out.toList.map (Ext.into (E := E))) ⟨i, lt⟩ = (out[i]).into := by
  show (out.toList.map (Ext.into (E := E))).getD i 0 = _
  rw [List.getD_eq_getElem?_getD, List.getElem?_map, Array.getElem?_toList,
    Array.getElem?_eq_getElem small]
  rfl

/-- Two outputs of `decodePool` with the same elements of `E` are equal. -/
theorem decodePool_ext {bytes bytes' : ByteArray} {count : ℕ} {out out' : Array Ext}
    (read : decodePool bytes count = some out) (read' : decodePool bytes' count = some out')
    (same : ∀ i (small : i < out.size) (small' : i < out'.size),
      ((out[i]).into : E) = (out'[i]).into) : out = out' := by
  obtain ⟨size, canonical⟩ := decodePool_canonical read
  obtain ⟨size', canonical'⟩ := decodePool_canonical read'
  refine Array.ext (size.trans size'.symm) fun i small small' => ?_
  exact into_injective (canonical _ (Array.getElem_mem small)).1
    (canonical _ (Array.getElem_mem small)).2 (canonical' _ (Array.getElem_mem small')).1
    (canonical' _ (Array.getElem_mem small')).2 (same i small small')

end Fields

/-- The pairs with one second component are as many as the first components. -/
theorem card_second {R Y : Type} [Fintype R] (y : Y) :
    Nat.card {x : R × Y // x.2 = y} = Fintype.card R :=
  (Nat.card_congr
    { toFun := fun x => x.1.1
      invFun := fun r => ⟨(r, y), rfl⟩
      left_inv := fun x => Subtype.ext (Prod.ext rfl x.2.symm)
      right_inv := fun _ => rfl }).trans Nat.card_eq_fintype_card

section Lifts

variable {E : Type} {Coord : Type} {S C : ℕ}

local notation "Reply" => (Option Coord → CodeSlot E)

/-- The reading of a stage with a field draw `d`, for a table whose entry at a base is
`φ (reply, y)`: when the work of `bits` bits passes on the answer for the events of the base and
`decodePool` gives values on the answer for the squeeze of the work, the work slot of `reply` has
`bits` zero bits and the model reads the challenge `d.read` of the values. -/
def FieldAt [Field E] [Fintype E] [Algebra Zq E] [Degree2 E] [Fintype Coord] [DecidableEq Coord]
    (bits : ℕ) (d : Draw) (φ : Reply × Sponge.Y S C → Sponge.Y S C) : Prop :=
  ∀ {L B : ℕ} (fs : Sponge.Base L B C → Sponge.Y S C) (base : Sponge.Base L B C)
    (reply : Reply) (y : Sponge.Y S C), fs base = φ (reply, y) →
    worked (Sponge.answerOf fs base.events 8) bits = true →
    ∀ values, decodePool (Sponge.answerOf fs (.squeeze 8 :: base.events)
        (poolBytes (2 * d.count))) d.count = some values →
      reply none ∈ Extract.workZeros (CodeSlot E) bits ∧
        ∀ (finite : Fintype (d.Space E)) (nonempty : Nonempty (d.Space E)),
          @Extract.sample (Coord → CodeSlot E) _ (d.Space E) finite nonempty (view reply) =
            d.read E values

/-- The reading of the stage 0: the reading of `FieldAt` for the three values of
`row_coefficients`, in the form of the weights of the batching root. -/
def WeightsAt [Field E] [Fintype E] [Algebra Zq E] [Degree2 E] [Fintype Coord]
    [DecidableEq Coord] (bits : ℕ) (φ : Reply × Sponge.Y S C → Sponge.Y S C) : Prop :=
  ∀ {L B : ℕ} (fs : Sponge.Base L B C → Sponge.Y S C) (base : Sponge.Base L B C)
    (reply : Reply) (y : Sponge.Y S C), fs base = φ (reply, y) →
    worked (Sponge.answerOf fs base.events 8) bits = true →
    ∀ values, decodePool (Sponge.answerOf fs (.squeeze 8 :: base.events) (poolBytes (2 * 3))) 3 =
        some values →
      reply none ∈ Extract.workZeros (CodeSlot E) bits ∧
        ∀ finite : Fintype (Fin 3 → E),
          @Extract.sample (Coord → CodeSlot E) _ (Fin 3 → E) finite _ (view reply) =
            fun g : Fin 3 => ((values.getD g Ext.zero).into : E)

/-- The reading of a fold stage with one group `G`: when the work passes and the sampler of the
code gives the challenges `cs` on the answer for the squeeze of the work, the work slot of `reply`
has `bits` zero bits and the decoder of the model gives `cs` at the slots `block`. -/
def FoldAt [Fintype E] (bits : ℕ) (G : FoldGroup) [NeZero G.degree]
    (block : Fin G.coordinates → Coord) (decode : CodeSlot E → Option (Rq G.degree))
    (φ : Reply × Sponge.Y S C → Sponge.Y S C) : Prop :=
  ∀ {L B : ℕ} (fs : Sponge.Base L B C → Sponge.Y S C) (base : Sponge.Base L B C)
    (reply : Reply) (y : Sponge.Y S C), fs base = φ (reply, y) →
    worked (Sponge.answerOf fs base.events 8) bits = true →
    ∀ cs, sample G (Sponge.answerOf fs (.squeeze 8 :: base.events) G.messageBytes) = some cs →
      reply none ∈ Extract.workZeros (CodeSlot E) bits ∧
        ∀ i : Fin G.coordinates, decode (reply (some (block i))) =
          (cs[(i : ℕ)]?).map (Sparse.ring G.degree)

/-- The lift of the coupling `stage_field` to the answers of a base. -/
theorem exists_fieldMap [Fintype E] [Nonempty E] [Fintype Coord] [DecidableEq Coord] {T : Type}
    [Fintype T] [Nonempty T] {bits : ℕ} (le : bits ≤ 64) (count : ℕ)
    (size : Fintype.card T = fieldModulus ^ (2 * count))
    (fair : ∃ decode : (Coord → CodeSlot E) → T, Extract.Fair decode) (δ : Array Ext → T)
    (injective : ∀ bytes bytes' out out', decodePool bytes count = some out →
      decodePool bytes' count = some out' → δ out = δ out' → out = out')
    (short : 1 ≤ S) (le8 : 8 ≤ C) (fits : poolBytes (2 * count) ≤ C) :
    ∃ φ : Reply × Sponge.Y S C → Sponge.Y S C,
      (∀ y, Nat.card {x // φ x = y} = Fintype.card Reply) ∧
      ∀ {L B : ℕ} (fs : Sponge.Base L B C → Sponge.Y S C) (base : Sponge.Base L B C)
        (reply : Reply) (y : Sponge.Y S C), fs base = φ (reply, y) →
        worked (Sponge.answerOf fs base.events 8) bits = true →
        ∀ out, decodePool (Sponge.answerOf fs (.squeeze 8 :: base.events)
            (poolBytes (2 * count))) count = some out →
          reply none ∈ Extract.workZeros (CodeSlot E) bits ∧
            Extract.sample (Coord → CodeSlot E) T (view reply) = δ out := by
  obtain ⟨φ₀, fibres, reads⟩ :=
    stage_field (Coord := Coord) (E := E) le count size fair δ injective
  refine ⟨Sponge.oneLift short le8 fits φ₀, Sponge.card_oneLift short le8 fits φ₀ fibres, ?_⟩
  intro L B fs base reply y entry passed out decoded
  obtain ⟨work, draw⟩ := Sponge.answerOf_oneLift short le8 fits φ₀ fs base reply y entry
  rw [work] at passed
  rw [draw] at decoded
  exact reads reply _ out passed decoded

/-- A map with the fibres of the size `|Reply|` and the reading `FieldAt` of the draw `d`: the
lift of `stage_field` for the challenge space and the reader of `d`. -/
theorem exists_drawMap [Field E] [Fintype E] [Algebra Zq E] [Degree2 E] [Fintype Coord]
    [DecidableEq Coord] (d : Draw) {bits : ℕ} (le : bits ≤ 64)
    (few : d.count ≤ Fintype.card Coord) (inhabited : Nonempty Coord) (short : 1 ≤ S)
    (le8 : 8 ≤ C) (fits : poolBytes (2 * d.count) ≤ C) :
    ∃ φ : Reply × Sponge.Y S C → Sponge.Y S C,
      (∀ y, Nat.card {x // φ x = y} = Fintype.card Reply) ∧ FieldAt bits d φ := by
  cases d with
  | one key index =>
      obtain ⟨φ, fibres, reads⟩ := exists_fieldMap (E := E) (Coord := Coord) (S := S) (C := C)
        (T := E) le 1 Key20.card_field Extract.exists_fair_field (fun out => (out[0]!).into)
        (fun _ _ out out' read read' same => decodePool_ext (E := E) read read'
          fun i small small' => by
            have size := (decodePool_canonical read).1
            have first : ((out[0]!).into : E) = (out'[0]!).into := same
            obtain rfl : i = 0 := by omega
            rw [getElem!_pos out 0 small, getElem!_pos out' 0 small'] at first
            exact first) short le8 fits
      refine ⟨φ, fibres, fun fs base reply y entry passed values decoded => ?_⟩
      obtain ⟨zero, sampled⟩ := reads fs base reply y entry passed values decoded
      refine ⟨zero, fun finite nonempty => ?_⟩
      obtain rfl : finite = (inferInstance : Fintype E) := Subsingleton.elim _ _
      exact sampled
  | many key count =>
      obtain ⟨φ, fibres, reads⟩ := exists_fieldMap (E := E) (Coord := Coord) (S := S) (C := C)
        (T := Fin count → E) le count
        (by rw [Fintype.card_fun, Fintype.card_fin, Key20.card_field, ← pow_mul])
        (Extract.exists_fair_fields few) (fun out => listFn count (out.toList.map Ext.into))
        (fun _ _ out out' read read' same => decodePool_ext (E := E) read read'
          fun i small small' => by
            have lt : i < count := Nat.lt_of_lt_of_eq small (decodePool_canonical read).1
            have entry : listFn count (out.toList.map (Ext.into (E := E))) ⟨i, lt⟩ =
                listFn count (out'.toList.map (Ext.into (E := E))) ⟨i, lt⟩ :=
              congrFun same ⟨i, lt⟩
            rw [listFn_into out small lt, listFn_into out' small' lt] at entry
            exact entry) short le8 fits
      refine ⟨φ, fibres, fun fs base reply y entry passed values decoded => ?_⟩
      obtain ⟨zero, sampled⟩ := reads fs base reply y entry passed values decoded
      refine ⟨zero, fun finite nonempty => ?_⟩
      obtain rfl : finite = (inferInstance : Fintype (Fin count → E)) := Subsingleton.elim _ _
      exact sampled

/-- The reading of a draw of the first three values of a key is the reading of the weights of the
batching root. -/
theorem FieldAt.weights [Field E] [Fintype E] [Algebra Zq E] [Degree2 E] [Fintype Coord]
    [DecidableEq Coord] {bits : ℕ} {key : Key} {φ : Reply × Sponge.Y S C → Sponge.Y S C}
    (field : FieldAt bits (.many key 3) φ) : WeightsAt bits φ := by
  intro L B fs base reply y entry passed values decoded
  obtain ⟨zero, sampled⟩ := field fs base reply y entry passed values decoded
  refine ⟨zero, fun finite => (sampled finite (inferInstanceAs (Nonempty (Fin 3 → E)))).trans (funext fun g => ?_)⟩
  have small : (g : ℕ) < values.size := by
    rw [decodePool_size decoded]
    exact g.isLt
  refine (listFn_into (E := E) values small g.isLt).trans ?_
  rw [Array.getD_eq_getD_getElem?, Array.getElem?_eq_getElem small]
  rfl

/-- The lift of a `FoldCoupling` to the answers of a base. -/
theorem exists_foldMap [Fintype E] [Fintype Coord] [DecidableEq Coord] {G : FoldGroup}
    [NeZero G.degree] {bits : ℕ} {block : Fin G.coordinates → Coord}
    {decode : CodeSlot E → Option (Rq G.degree)} (coupling : FoldCoupling E G bits block decode)
    (short : 1 ≤ S) (le8 : 8 ≤ C) (fits : G.messageBytes ≤ C) :
    ∃ φ : Reply × Sponge.Y S C → Sponge.Y S C,
      (∀ y, Nat.card {x // φ x = y} = Fintype.card Reply) ∧ FoldAt bits G block decode φ := by
  obtain ⟨φ₀, fibres, reads⟩ := coupling
  refine ⟨Sponge.oneLift short le8 fits φ₀, Sponge.card_oneLift short le8 fits φ₀ fibres, ?_⟩
  intro L B fs base reply y entry passed cs sampled
  obtain ⟨work, draw⟩ := Sponge.answerOf_oneLift short le8 fits φ₀ fs base reply y entry
  rw [work] at passed
  rw [draw] at sampled
  exact reads reply _ cs passed sampled

end Lifts

end NightstreamFPrime.Spec.Compression.Akita.Replay
