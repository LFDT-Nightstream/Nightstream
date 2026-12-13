-- SuperNeo #296, 68b0b0d, formal/nightstream-fprime/NightstreamFPrime/Spec/Compression/Akita/Extract/Page.lean.
import NightstreamFPrime.Spec.Compression.Akita.Extract.CheckComplete
import NightstreamFPrime.Spec.Compression.Akita.Extract.Wire

/-! A type of wire messages for the honest prover of an opening of Akita (ePrint 2026/1983,
revision of 2026-11-23, Figure 4: the messages of the prover), with the conditions `Sends` and
`Carries` of `Extract/Play.lean` and `Extract/CheckComplete.lean`.

- `Cell` has the data of one message of the checks: `width` elements of `E` and a natural number
  up to `cap`. `Cell.message` reads a message of a type from a cell: the number for the type `ℕ`,
  and `unpack` of the elements for each other type.
- `Page` is a wire message: a value of the other data of the proof, and `slots` cells.
  `Page.read` reads message `index` after a draw from cell `index`.
- `Cell.Sendable` states that a message is the message of a cell. `Page.sends` is the condition
  `Sends` for it, and `Page.carries` is the condition `Carries` for each part of the data.
- `Page.finite`: a page is finite when its data and `E` are, with the instances for the claims of
  the levels and the statement of the terminal. `ofFn_getD` reads a list back from a vector. -/

set_option autoImplicit false

namespace NightstreamFPrime.Spec.Compression.Akita.Extract

variable {Data E : Type} {slots width cap : ℕ}

/-- The data of one message of the checks: `width` elements of `E` for an element, a pair or a
round polynomial, and a natural number up to `cap` for the energy of a direct norm check. -/
abbrev Cell (E : Type) (width cap : ℕ) : Type := (Fin width → E) × Fin (cap + 1)

open Classical in
/-- The message of the type `M` of a cell: the number of the cell for the natural numbers and
`unpack` of its elements for each other type. -/
noncomputable def Cell.message (M : Type) [Nonempty M] (cell : Cell E width cap) : M :=
  if natural : M = ℕ then cast natural.symm (cell.2 : ℕ)
  else unpack width E M cell.1

variable (E width cap) in
/-- A message of the checks is the message of a cell. -/
def Cell.Sendable (M : Type) (message : M) : Prop :=
  ∀ inhabited : Nonempty M, ∃ cell : Cell E width cap,
    @Cell.message E width cap M inhabited cell = message

/-- The byte strings that a prover sends for one stage, in their order: at most `count` strings
of at most `bytes` bytes. -/
abbrev Trace (count bytes : ℕ) : Type :=
  {strings : List {string : List (Fin 256) // string.length ≤ bytes} // strings.length ≤ count}

instance Trace.finite (count bytes : ℕ) : Finite (Trace count bytes) :=
  have : Finite {string : List (Fin 256) // string.length ≤ bytes} :=
    (List.finite_length_le (Fin 256) bytes).to_subtype
  (List.finite_length_le {string : List (Fin 256) // string.length ≤ bytes} count).to_subtype

/-- The trace with no string. -/
def Trace.empty (count bytes : ℕ) : Trace count bytes := ⟨[], Nat.zero_le count⟩

/-- Input to Keccak squeezing in Replay.Duplex.squeezed, before reading any output bytes. -/
structure SqueezeInput where
  lanes : Fin 25 → Fin (2 ^ 64)
  cursor : Fin 137
  workNonce : Option (Fin (2 ^ 64))

instance : Finite SqueezeInput :=
  Finite.of_injective (fun s => (s.lanes, s.cursor, s.workNonce)) (by intro a b h; cases a; cases b; simp_all)

/-- W24Link.Timeline.Valid permits the work squeeze and at most two draws per stage. -/
abbrev SqueezeInputs := Fin 3 → Option SqueezeInput

/-- The reader uses the cells and response nonce. The oracle address also binds the
public inputs to the native duplex for this stage. These labels add no proof bytes. -/
structure Page (Data E : Type) (slots width cap : ℕ) where
  data : Data
  cells : Fin slots → Cell E width cap
  nonce : Fin (2 ^ 32)
  requests : SqueezeInputs

/-- The reader of the messages of the checks: message `index` after a draw is the message of the
cell `index`. -/
noncomputable def Page.read : Reader (Page Data E slots width cap) where
  message M _ wire index :=
    if inside : index < slots then (wire.cells ⟨index, inside⟩).message M
    else Classical.arbitrary M
  nonce wire := wire.nonce

theorem ne_nat (M : Type) [Finite M] : M ≠ ℕ := by
  rintro rfl
  exact not_finite ℕ

theorem Cell.sendable_of_onto {M : Type} [Finite M]
    (onto : ∃ map : (Fin width → E) → M, Function.Surjective map) (message : M) :
    Cell.Sendable E width cap M message := fun _ => by
  obtain ⟨vector, sent⟩ := unpack_surjective onto message
  exact ⟨(vector, 0), (dite_eq_right (ne_nat M)).trans sent⟩

/-- The three values sent after the first sum-check of SPEC.md Algorithm 9 fit in one cell. -/
theorem Cell.sendable_values [Finite E] (wide : 3 ≤ width) (values : E × E × E) :
    Cell.Sendable E width cap (E × E × E) values :=
  Cell.sendable_of_onto ⟨fun vector => (vector ⟨0, by omega⟩, vector ⟨1, by omega⟩,
    vector ⟨2, by omega⟩), fun x => ⟨fun i =>
      if (i : ℕ) = 0 then x.1 else if (i : ℕ) = 1 then x.2.1 else x.2.2, rfl⟩⟩ values

/-- The messages of the cells satisfy `Sends`: a cell has each element of `E`, each pair, each
vector of at most `width` elements, and each natural number up to `cap`. -/
theorem Page.sends [Finite E] [Zero E] (two : 2 ≤ width) :
    Sends (Cell.Sendable E width cap) E width cap where
  scalar := Cell.sendable_of_onto ⟨fun vector => vector ⟨0, by omega⟩,
    fun value => ⟨fun _ => value, rfl⟩⟩
  pair := Cell.sendable_of_onto ⟨fun vector => (vector ⟨0, by omega⟩, vector ⟨1, by omega⟩),
    fun value => ⟨fun index => if (index : ℕ) = 0 then value.1 else value.2, rfl⟩⟩
  vector n := fun message short => Cell.sendable_of_onto
    ⟨fun vector index => vector (Fin.castLE short index), fun value =>
      ⟨fun index => if inside : (index : ℕ) < n then value ⟨index, inside⟩ else 0,
        funext fun index => dite_eq_left index.isLt⟩⟩ message
  count message small := fun _ =>
    ⟨(fun _ => 0, ⟨message, Nat.lt_succ_of_le small⟩), dite_eq_left rfl⟩

/-- A wire message can have each value of a part `view` of the data with each list of at most
`slots` messages of the cells. -/
theorem Page.carries [Zero E] {Part : Type} (view : Data → Part)
    (onto : Function.Surjective view) :
    Carries (Cell.Sendable E width cap) slots Page.read
      fun wire : Page Data E slots width cap => view wire.data := by
  intro part sent short each
  obtain ⟨data, rfl⟩ := onto part
  refine ⟨⟨data, fun index => if inside : (index : ℕ) < sent.length then
    (each sent[index] (List.getElem_mem inside) sent[index].inhabited).choose
    else (fun _ => 0, 0), 0, fun _ => none⟩, rfl, (by decide : 0 < responseTries), fun index inside => ?_⟩
  have chosen := (each sent[index] (List.getElem_mem inside) sent[index].inhabited).choose_spec
  refine (dite_eq_left (inside.trans_le short)).trans (Eq.trans ?_ chosen)
  exact congrArg (@Cell.message E width cap sent[index].M sent[index].inhabited)
    (dite_eq_left inside)

instance Page.finite [Finite Data] [Finite E] : Finite (Page Data E slots width cap) :=
  Finite.of_injective (fun page : Page Data E slots width cap =>
    (page.data, page.cells, page.nonce, page.requests)) fun left right same => by
      cases left
      cases right
      simp_all

/-- A list of `n` elements is the list of its first `n` entries. -/
theorem ofFn_getD {list : List E} {n : ℕ} (long : list.length = n) (fallback : E) :
    List.ofFn (fun index : Fin n => list.getD index fallback) = list :=
  List.ext_getElem (by rw [List.length_ofFn, long]) fun _ _ inside => by
    rw [List.getElem_ofFn, List.getD_eq_getElem?_getD, Fin.val_mk, List.getElem?_eq_getElem inside,
      Option.getD_some]

end NightstreamFPrime.Spec.Compression.Akita.Extract

namespace NightstreamFPrime.Spec.Compression.Akita

variable {E : Type}

instance Batch.Claim.finite {G : Type} [Finite G] {B : Batch G} [Finite E] :
    Finite (Batch.Claim B E) :=
  Finite.of_injective (fun claim : Batch.Claim B E =>
    (claim.payload, claim.openPayload, claim.point, claim.weight, claim.value))
    fun left right same => by
      cases left
      cases right
      simp_all

variable [CommRing E] [Module Zq E] [Finite E] {S : Shape}

instance TerminalStatement.finite : Finite (TerminalStatement S E) :=
  have : Finite (E →+* Rq S.innerDegree) := Finite.of_injective _ DFunLike.coe_injective
  have : Finite (Rq S.innerDegree →ₗ[Zq] E) := Finite.of_injective _ DFunLike.coe_injective
  Finite.of_injective (fun statement : TerminalStatement S E =>
    (statement.matrix, statement.state, statement.subfield, statement.block, statement.position,
      statement.functional, statement.scale, statement.value)) fun left right same => by
      cases left
      cases right
      simp_all

instance Extract.TraceClaim.finite {O : OpeningShape S} : Finite (Extract.TraceClaim O E) :=
  have : Finite (E →+* Rq S.innerDegree) := Finite.of_injective _ DFunLike.coe_injective
  have : Finite (Rq S.innerDegree →ₗ[Zq] E) := Finite.of_injective _ DFunLike.coe_injective
  Finite.of_injective (fun claim : Extract.TraceClaim O E =>
    (claim.payload, claim.openPayload, claim.subfield, claim.block, claim.position,
      claim.functional, claim.scale, claim.value)) fun left right same => by
      cases left
      cases right
      simp_all

end NightstreamFPrime.Spec.Compression.Akita
