import NightstreamFPrime.Spec.Compression.Akita.Key30SearchReach

/-! Model completeness of the honest prover with the response nonce search for the data
`noteTower` of a row of `key30.aks` (Akita, ePrint 2026/1983, revision of 2026-11-23,
Theorem 10.9 with Lemma 10.7 and Definition 10.5).

- `noteTower_noted`: the data `noteTower` has the conditions `Search30.Noted` for each first
  message, tables, probe and numbers of the payload of `z`.
- `noteTower_search`: under the event `Admitted30`, the verifier `Tower.accepts` of the data
  `noteTower` accepts the transcript of the prover `honest30`. The prover reads the table of the
  oracle only through the answers before each of its messages (`causal₀` to `causalL`), and its
  nonce of each fold is the first admitted nonce below `responseTries`. -/

set_option autoImplicit false

namespace NightstreamFPrime.Spec.Compression.Akita

open scoped BigOperators
open NightstreamFPrime.Spec.Compression.Lib (mle)

local instance : Fact (Nat.Prime fieldModulus) := ⟨FieldPrime.fieldModulus_natPrime⟩

attribute [local instance low] Classical.propDecidable

namespace Key30

open Extract

variable {E : Type} [Field E] [Fintype E] [DecidableEq E] [Algebra Zq E] [Degree2 E]
  {Coord : Type} [Fintype Coord] [DecidableEq Coord] {total stage : ℕ} {r : Row}
  {member : r ∈ rows} {flat : Table}
  {β : ∀ g, Module.Basis (Fin ((root r).planes g)) Zq E}
  {key : (g : Fin 3) → Key ((root r).shape g)} {openKey : (root r).OpenKey}
  {block : (root r).Block → Coord}
  {β₁ : ∀ g, Module.Basis (Fin ((level₁ r).planes g)) Zq E}
  {key₁ : (g : Fin 2) → Key ((level₁ r).shape g)} {openKey₁ : (level₁ r).OpenKey}
  {block₁ : (level₁ r).Block → Coord}
  {β₂ : Module.Basis (Fin (level₂ r).opening.planes) Zq E} {key₂ : Key (level₂ r).shape}
  {openKey₂ : OpeningKey (level₂ r).opening} {block₂ : Fin (level₂ r).shape.blocks → Coord}
  {β₃ : Module.Basis (Fin (level₃ r).opening.planes) Zq E} {key₃ : Key (level₃ r).shape}
  {openKey₃ : OpeningKey (level₃ r).opening} {block₃ : Fin (level₃ r).shape.blocks → Coord}
  {key₄ : Key level₄.shape} {openKey₄ : OpeningKey level₄.opening}
  {block₄ : Fin level₄.shape.blocks → Coord}
  {key₅ : Key level₅.shape} {openKey₅ : OpeningKey level₅.opening}
  {block₅ : Fin level₅.shape.blocks → Coord}
  {key₆ : Key level₆.shape} {openKey₆ : OpeningKey level₆.opening}
  {block₆ : Fin level₆.shape.blocks → Coord}
  {matrix : Matrix (Fin terminal.innerRank) (Fin terminal.blockLength × Fin terminal.sourceDigits)
    (Rq terminal.innerDegree)}
  {blockL : Fin terminal.blocks → Coord}

local notation "notes" =>
  noteTower member flat β key openKey block β₁ key₁ openKey₁ block₁ β₂ key₂ openKey₂ block₂ β₃
    key₃ openKey₃ block₃ key₄ openKey₄ block₄ key₅ openKey₅ block₅ key₆ openKey₆ block₆ matrix
    blockL total stage

omit [Degree2 E] [Fintype Coord] [DecidableEq Coord] in
/-- The data `noteTower` has the conditions `Search30.Noted`: its readers read the fields of the
data `Note` of a wire message, a wire message can carry each value of these fields, with the
opening payload of the claim of level 1 (`Page.carries` from the data of the first message), the
setup prefix has the commitment and the reference decommitment of `commit`
(`Batch.registered_commit`), and the terminal `terminalOf` reads its statement, its clear
partials and the nonce from the wire messages. -/
theorem noteTower_noted (shared : (notes).Shared) (tables : Fin 3 → Table) (first : Wire r E)
    (probe : Fin 8 → Wire r E → List (Wire r E) → Prop) (params : Replay.Golomb.Params) :
    Search30.Noted (⟨notes, shared, tables, first, probe, params⟩ :
      Search30 r member E Coord total) where
  claim _ _ same := congrArg Note.claim same
  claim₁ _ _ same := congrArg Note.claim₁ same
  claim₂ _ _ same := congrArg Note.claim₂ same
  claim₃ _ _ same := congrArg Note.claim₃ same
  claim₄ _ _ same := congrArg Note.claim₄ same
  claim₅ _ _ same := congrArg Note.claim₅ same
  claim₆ _ _ same := congrArg Note.claim₆ same
  commit₂ _ _ same := congrArg Note.commit₂ same
  commit₃ _ _ same := congrArg Note.commit₃ same
  commit₄ _ _ same := congrArg Note.commit₄ same
  commit₅ _ _ same := congrArg Note.commit₅ same
  commit₆ _ _ same := congrArg Note.commit₆ same
  stateOf _ _ same := congrArg Note.state same
  carriesR := Page.carries Note.claim fun target => ⟨{ first.data with claim := target }, rfl⟩
  carriesO := Page.carries (fun note : Note r E =>
      (note.commit₁, note.commits, note.values, note.points, note.claim₁.openPayload))
    fun target => ⟨{ first.data with
      commit₁ := target.1, commits := target.2.1, values := target.2.2.1,
      points := target.2.2.2.1,
      claim₁ := { first.data.claim₁ with openPayload := target.2.2.2.2 } }, rfl⟩
  carries₁R := Page.carries Note.claim₁ fun target => ⟨{ first.data with claim₁ := target }, rfl⟩
  carries₁ := Page.carries (fun note : Note r E => (note.commit₂, note.claim₂)) fun target =>
    ⟨{ first.data with commit₂ := target.1, claim₂ := target.2 }, rfl⟩
  carries₂ := Page.carries (fun note : Note r E => (note.commit₃, note.claim₃)) fun target =>
    ⟨{ first.data with commit₃ := target.1, claim₃ := target.2 }, rfl⟩
  carries₃ := Page.carries (fun note : Note r E => (note.commit₄, note.claim₄)) fun target =>
    ⟨{ first.data with commit₄ := target.1, claim₄ := target.2 }, rfl⟩
  carries₄ := Page.carries (fun note : Note r E => (note.commit₅, note.claim₅)) fun target =>
    ⟨{ first.data with commit₅ := target.1, claim₅ := target.2 }, rfl⟩
  carries₅ := Page.carries (fun note : Note r E => (note.commit₆, note.claim₆)) fun target =>
    ⟨{ first.data with commit₆ := target.1, claim₆ := target.2 }, rfl⟩
  carries₆ := Page.carries (fun note : Note r E => (note.state, note.statement, note.partials))
    fun target => ⟨{ first.data with
      state := target.1, statement := target.2.1, partials := target.2.2 }, rfl⟩
  carriesL := Page.carries Note.response fun target =>
    ⟨{ first.data with response := target }, rfl⟩
  spotted _ := rfl
  placed _ _ := List.length_ofFn
  registered := Batch.registered_commit (S := (level₁ r).shape 0) honest.2 (key₁ 0) flat
  reads _ := rfl
  clears _ := rfl
  counts _ := rfl

/-- Model completeness of the honest prover with the response nonce search for a row of
`key30.aks` (Akita Theorem 10.9 with Lemma 10.7; it replaces `noteTower_accepts`, whose proof is
a choice over the whole table of the oracle): for the data `noteTower` with `Tower.Shared` and
`Tower.Staged`, each table of the oracle whose work slots have 57 zero work bits, the tables of
the key polynomial, `W` and `V` (0 after `2^30`, `2^vars` and `2^26` cells), a first message
`first` with their commitments and their values at its points, each probe and the numbers
`params` of the payload of `z`: under the event `Admitted30`, the verifier `Tower.accepts`
accepts the transcript of the prover `honest30`. -/
theorem noteTower_search (shared : (notes).Shared) (staged : (notes).Staged shared Page.read 0)
    (table : Address (Wire r E) total → Option Coord → Replay.CodeSlot E)
    (worked : ∀ input, table input none ∈ workZeros (Replay.CodeSlot E) 57)
    {tables : Fin 3 → Table} (live : ∀ g cell, 2 ^ ![30, r.vars, 26] g ≤ cell → tables g cell = 0)
    {first : Wire r E} (committed : first.data.commit = fun g => (commit (key g) (tables g)).1)
    (valued : first.data.value = fun g => mle (first.data.place g) (lifted E (tables g)))
    (probe : Fin 8 → Wire r E → List (Wire r E) → Prop) (params : Replay.Golomb.Params)
    (admitted : Admitted30 ⟨notes, shared, tables, first, probe, params⟩ table) :
    (notes).accepts shared Page.read (((notes).body shared Page.read 0
      ((notes).accepts shared Page.read)).protocol.final
        (.done (honest30 ⟨notes, shared, tables, first, probe, params⟩ table)) table) :=
  search_accepts _ (noteTower_noted shared tables first probe params) staged worked committed
    valued live admitted

end Key30

end NightstreamFPrime.Spec.Compression.Akita
