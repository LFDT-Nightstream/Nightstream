import NightstreamFPrime.Spec.Compression.Akita.Replay.Honest30Work
import NightstreamFPrime.Spec.Compression.Akita.Replay.Honest30Sent
import NightstreamFPrime.Spec.Compression.Akita.Replay.Complete30Works
import NightstreamFPrime.Spec.Compression.Akita.Key30SearchComplete

/-! The model honest prover with the response nonce search on the table `codeTableB30` of a row of
`key30.aks` (Akita revision `d50f700`, `first_jointly_accepted_nonce`; ePrint 2026/1983, revision
of 2026-11-23, Lemma 10.7, Theorem 10.9, Figure 4 and Section 10.3).

- `early_prefixes`, `honest30_prefix`, `honest30_nonces`: under `Admitted30`, the message of
  `honest30` at the end of the prefix of each fold stage is the last message of the prefix, and
  its nonce is the searched nonce of the level.
- `listWire`, `codeProbe30`: the probe of the search at a fold stage: the replay of the bytes of
  the candidate wire messages has no stop from the response nonce of the stage to `limitAt` of the
  stage (the response nonce, the work with the searched work nonce and the squeezes of the fold
  challenges). It reads no earlier check.
- `base30`: the first message with the commitments of the tables, the points, the values and the
  honest claim of the root with the weights 0. `search30`: the inputs of `honest30` on `tower30`
  with `base30`, `codeProbe30` and the numbers of the payload of `z` of `pub`.
- `point30_search`: under `Admitted30` on `codeTableB30`, `Key30.Tower.accepts` of `tower30`
  accepts the transcript `pointB30` of `honest30`.
- `fit30_honest`: `Fit30` for the wire messages of `honest30` with the work nonces `workB30` and
  their response nonces, from the digest condition and `PayloadFit30`.
- `sent30_root`: the opening payload of the claim of the root in the wire message 1 of `honest30`
  is the one of `base30`. `offStepSent`: the step of the offloaded root fold with one more
  condition, the opening payload of the claim of level 1 in its last message (wire message 86):
  `offStep` does not fix it, so `honest30` does not give `Sent30.level₁`. -/

set_option autoImplicit false

namespace NightstreamFPrime.Spec.Compression.Akita

open NightstreamFPrime.Spec.Compression.Lib (mle)

local instance : Fact (Nat.Prime fieldModulus) := ⟨FieldPrime.fieldModulus_natPrime⟩

attribute [local instance low] Classical.propDecidable

namespace Key30

open Extract

variable {E : Type} [Field E] [Fintype E] [DecidableEq E] [Algebra Zq E] [Degree2 E]
  {Coord : Type} [Fintype Coord] [DecidableEq Coord] {total : ℕ} {r : Row} {member : r ∈ rows}
  (I : Search30 r member E Coord total)
  (table : Address (Wire r E) total → Option Coord → Replay.CodeSlot E)

/-- The message of `honest30` at the length of a nonempty prefix of its moves is the last message
of the prefix. -/
theorem honest30_prefix {e : List ((Option Coord → Replay.CodeSlot E) × Wire r E)}
    (pre : e <+: early₉ I table ++ step₁₀ I table) (positive : e ≠ []) :
    honest30 I table e.length = lastWire I.first e := by
  obtain ⟨rest, full⟩ := pre
  obtain ⟨init, last, rfl⟩ := (List.eq_nil_or_concat' e).resolve_left positive
  have shape : early₉ I table ++ step₁₀ I table = init ++ last :: rest := by
    rw [← full, List.append_assoc, List.singleton_append]
  unfold honest30
  rw [ite_eq_right (show ¬(init ++ [last]).length = 0 by simp), shape, lastWire_concat]
  simp

/-- The nonce of the last message of `setLastNonce moves n` is `n` for `n < responseTries`. -/
theorem nonce_setLastNonce {Data F Reply : Type} {slots width cap : ℕ}
    (first : Page Data F slots width cap) {moves : List (Reply × Page Data F slots width cap)}
    {n : ℕ} (small : n < responseTries) (positive : setLastNonce moves n ≠ []) :
    ((lastWire first (setLastNonce moves n)).nonce : ℕ) = n := by
  have nonempty : moves ≠ [] := by
    rintro rfl
    exact positive rfl
  rw [lastWire_setLastNonce first nonempty]
  exact nonceOf_val small

/-- The message of `honest30` at the end of a nonempty prefix `setLastNonce moves n` of its moves
has the nonce `n`, for `n < responseTries`. -/
theorem honest30_nonce_at {moves : List ((Option Coord → Replay.CodeSlot E) × Wire r E)} {n : ℕ}
    (small : n < responseTries) (pre : setLastNonce moves n <+: early₉ I table ++ step₁₀ I table)
    (positive : setLastNonce moves n ≠ []) :
    ((honest30 I table (setLastNonce moves n).length).nonce : ℕ) = n := by
  rw [honest30_prefix I table pre positive]
  exact nonce_setLastNonce I.first small positive

variable {table}

/-- Under `Admitted30`, the prefixes with the searched nonce of the eight fold stages are prefixes
of the moves of `honest30`, and each is nonempty. -/
theorem early_prefixes (noted : I.Noted) (staged : I.o.Staged I.shared Page.read 0)
    (worked : ∀ input, table input none ∈ workZeros (Replay.CodeSlot E) 57)
    (committed : I.o.commit I.first = fun g => (commit (I.o.key g) (I.tables g)).1)
    (valued : I.o.value I.first = fun g => mle (I.o.place I.first g) (lifted E (I.tables g)))
    (live : ∀ g cell, 2 ^ ![30, r.vars, 26] g ≤ cell → I.tables g cell = 0)
    (admitted : Admitted30 I table) :
    (early₁ I table <+: early₉ I table ++ step₁₀ I table ∧ early₁ I table ≠ []) ∧
    (early₃ I table <+: early₉ I table ++ step₁₀ I table ∧ early₃ I table ≠ []) ∧
    (early₄ I table <+: early₉ I table ++ step₁₀ I table ∧ early₄ I table ≠ []) ∧
    (early₅ I table <+: early₉ I table ++ step₁₀ I table ∧ early₅ I table ≠ []) ∧
    (early₆ I table <+: early₉ I table ++ step₁₀ I table ∧ early₆ I table ≠ []) ∧
    (early₇ I table <+: early₉ I table ++ step₁₀ I table ∧ early₇ I table ≠ []) ∧
    (early₈ I table <+: early₉ I table ++ step₁₀ I table ∧ early₈ I table ≠ []) ∧
    (early₉ I table <+: early₉ I table ++ step₁₀ I table ∧ early₉ I table ≠ []) := by
  obtain ⟨-, -, -, -, -, a₁, a₂, -, -⟩ :=
    reach₁ I noted staged worked committed valued live admitted
  obtain ⟨-, -, -, -, -, a₃, -⟩ := reach₂ I noted staged worked committed valued live admitted
  obtain ⟨-, -, -, -, -, a₄, -⟩ := reach₃ I noted staged worked committed valued live admitted
  obtain ⟨-, -, -, -, -, -, -, -, -, a₅, -⟩ :=
    reach₄ I noted staged worked committed valued live admitted
  obtain ⟨-, -, -, -, -, -, -, -, -, a₆⟩ :=
    reach₅ I noted staged worked committed valued live admitted
  obtain ⟨-, -, -, -, -, -, -, -, -, a₇⟩ :=
    reach₆ I noted staged worked committed valued live admitted
  obtain ⟨-, -, -, -, -, -, -, -, -, a₈⟩ :=
    reachL I noted staged worked committed valued live admitted
  have nonempty : ∀ {e : List ((Option Coord → Replay.CodeSlot E) × Wire r E)},
      early₁ I table <+: e → e ≠ [] := fun longer => by
    have bound := longer.length_le
    rw [early₁_length] at bound
    exact List.ne_nil_of_length_pos bound
  have b₃ := a₁.trans a₂
  have b₄ := b₃.trans a₃
  have b₅ := b₄.trans a₄
  have b₆ := b₅.trans a₅
  have b₇ := b₆.trans a₆
  have b₈ := b₇.trans a₇
  have b₉ := b₈.trans a₈
  have f₉ : early₉ I table <+: early₉ I table ++ step₁₀ I table := List.prefix_append _ _
  have f₈ := a₈.trans f₉
  have f₇ := a₇.trans f₈
  have f₆ := a₆.trans f₇
  have f₅ := a₅.trans f₆
  have f₄ := a₄.trans f₅
  have f₃ := a₃.trans f₄
  exact ⟨⟨(a₁.trans a₂).trans f₃, nonempty (List.prefix_refl _)⟩, ⟨f₃, nonempty b₃⟩,
    ⟨f₄, nonempty b₄⟩, ⟨f₅, nonempty b₅⟩, ⟨f₆, nonempty b₆⟩, ⟨f₇, nonempty b₇⟩,
    ⟨f₈, nonempty b₈⟩, ⟨f₉, nonempty b₉⟩⟩

/-- Under `Admitted30`, the message of `honest30` at the end of the prefix of each fold stage has
the searched nonce of the level: `nonce₀` to `nonceL`, each below `responseTries`. -/
theorem honest30_nonces (noted : I.Noted) (staged : I.o.Staged I.shared Page.read 0)
    (worked : ∀ input, table input none ∈ workZeros (Replay.CodeSlot E) 57)
    (committed : I.o.commit I.first = fun g => (commit (I.o.key g) (I.tables g)).1)
    (valued : I.o.value I.first = fun g => mle (I.o.place I.first g) (lifted E (I.tables g)))
    (live : ∀ g cell, 2 ^ ![30, r.vars, 26] g ≤ cell → I.tables g cell = 0)
    (admitted : Admitted30 I table) :
    ((honest30 I table (early₁ I table).length).nonce : ℕ) = nonce₀ I table ∧
    ((honest30 I table (early₃ I table).length).nonce : ℕ) = nonce₁ I table ∧
    ((honest30 I table (early₄ I table).length).nonce : ℕ) = nonce₂ I table ∧
    ((honest30 I table (early₅ I table).length).nonce : ℕ) = nonce₃ I table ∧
    ((honest30 I table (early₆ I table).length).nonce : ℕ) = nonce₄ I table ∧
    ((honest30 I table (early₇ I table).length).nonce : ℕ) = nonce₅ I table ∧
    ((honest30 I table (early₈ I table).length).nonce : ℕ) = nonce₆ I table ∧
    ((honest30 I table (early₉ I table).length).nonce : ℕ) = nonceL I table := by
  obtain ⟨⟨f₁, p₁⟩, ⟨f₃, p₃⟩, ⟨f₄, p₄⟩, ⟨f₅, p₅⟩, ⟨f₆, p₆⟩, ⟨f₇, p₇⟩, ⟨f₈, p₈⟩, ⟨f₉, p₉⟩⟩ :=
    early_prefixes I noted staged worked committed valued live admitted
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · have small : nonce₀ I table < responseTries := firstNonce_lt _
    rw [show early₁ I table = setLastNonce (moves₁ I table) (nonce₀ I table) from
      rfl] at f₁ p₁ ⊢
    generalize moves₁ I table = m at f₁ p₁ ⊢
    generalize nonce₀ I table = n at small f₁ p₁ ⊢
    exact honest30_nonce_at I table small f₁ p₁
  · have small : nonce₁ I table < responseTries := firstNonce_lt _
    rw [show early₃ I table = setLastNonce (moves₃ I table) (nonce₁ I table) from
      rfl] at f₃ p₃ ⊢
    generalize moves₃ I table = m at f₃ p₃ ⊢
    generalize nonce₁ I table = n at small f₃ p₃ ⊢
    exact honest30_nonce_at I table small f₃ p₃
  · have small : nonce₂ I table < responseTries := firstNonce_lt _
    rw [show early₄ I table = setLastNonce (moves₄ I table) (nonce₂ I table) from
      rfl] at f₄ p₄ ⊢
    generalize moves₄ I table = m at f₄ p₄ ⊢
    generalize nonce₂ I table = n at small f₄ p₄ ⊢
    exact honest30_nonce_at I table small f₄ p₄
  · have small : nonce₃ I table < responseTries := firstNonce_lt _
    rw [show early₅ I table = setLastNonce (moves₅ I table) (nonce₃ I table) from
      rfl] at f₅ p₅ ⊢
    generalize moves₅ I table = m at f₅ p₅ ⊢
    generalize nonce₃ I table = n at small f₅ p₅ ⊢
    exact honest30_nonce_at I table small f₅ p₅
  · have small : nonce₄ I table < responseTries := firstNonce_lt _
    rw [show early₆ I table = setLastNonce (moves₆ I table) (nonce₄ I table) from
      rfl] at f₆ p₆ ⊢
    generalize moves₆ I table = m at f₆ p₆ ⊢
    generalize nonce₄ I table = n at small f₆ p₆ ⊢
    exact honest30_nonce_at I table small f₆ p₆
  · have small : nonce₅ I table < responseTries := firstNonce_lt _
    rw [show early₇ I table = setLastNonce (moves₇ I table) (nonce₅ I table) from
      rfl] at f₇ p₇ ⊢
    generalize moves₇ I table = m at f₇ p₇ ⊢
    generalize nonce₅ I table = n at small f₇ p₇ ⊢
    exact honest30_nonce_at I table small f₇ p₇
  · have small : nonce₆ I table < responseTries := firstNonce_lt _
    rw [show early₈ I table = setLastNonce (moves₈ I table) (nonce₆ I table) from
      rfl] at f₈ p₈ ⊢
    generalize moves₈ I table = m at f₈ p₈ ⊢
    generalize nonce₆ I table = n at small f₈ p₈ ⊢
    exact honest30_nonce_at I table small f₈ p₈
  · have small : nonceL I table < responseTries := firstNonce_lt _
    have f : setLastNonce (moves₉ I table) (nonceL I table) <+:
        early₉ I table ++ step₁₀ I table := f₉
    rw [show early₉ I table = setLastNonce (moves₉ I table) (nonceL I table) from
      rfl] at p₉
    rw [show (early₉ I table).length =
      (setLastNonce (moves₉ I table) (nonceL I table)).length from rfl]
    generalize moves₉ I table = m at f p₉ ⊢
    generalize nonceL I table = n at small f p₉ ⊢
    exact honest30_nonce_at I table small f p₉

end Key30

end NightstreamFPrime.Spec.Compression.Akita

namespace NightstreamFPrime.Spec.Compression.Akita.Replay

open NightstreamFPrime.Spec.Compression.Lib (mle)
open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Extract (Address Prefix Page wireAddress workZeros
  lastWire)

open Replayer

/-- The wire messages of a first message and a list of later messages, with the first message
after the last one (`addressWire`). -/
def listWire {Wire : Type} (first : Wire) (later : List Wire) : ℕ → Wire
  | 0 => first
  | j + 1 => (later[j]?).getD first

section Probe

variable (E : Type) [Field E] [Algebra Zq E] [Degree2 E] (r : Key30.Row) (pub : Public)

/-- The probe of the response nonce search of the code at a fold stage: for the candidate wire
messages `first` and `later` (the last one with the candidate nonce) of the stage
`s = later.length`, the replay of their bytes, with the work nonces `workB30` and the response
nonces of the wire messages, has no stop from the state before the response nonce of the stage
(the operation before its work) to `limitAt s`: the response nonce, the work with the searched
work nonce and the squeezes of the fold challenges (`draw_fold_challenges`). It reads no check
before the response nonce. -/
noncomputable def codeProbe30 (_ : Fin 8) (first : Key30.Wire r E)
    (later : List (Key30.Wire r E)) : Prop :=
  (runFrom pub (encodeProof pub.ops (List.toArray (Encode.place pub.ops.toList 0
      (bytesOf30 r pub (listWire first later) (workB30 E r pub (listWire first later))
        fun j => ((listWire first later j).nonce : ℕ)))))
    (List.toArray (Encode.place pub.ops.toList 0
      (bytesOf30 r pub (listWire first later) (workB30 E r pub (listWire first later))
        fun j => ((listWire first later j).nonce : ℕ))))
    ((pub.ops.zipIdx.toList.take (limitAt pub.ops.toList later.length)).drop
      (workAt pub.ops.toList later.length - 1))
    (bytesState30 E r pub (listWire first later) (workB30 E r pub (listWire first later))
      (fun j => ((listWire first later j).nonce : ℕ))
      (workAt pub.ops.toList later.length - 1))).1 = .ok ()

end Probe

section Base

variable {E : Type} [Field E] [Algebra Zq E] [Degree2 E] (r : Key30.Row) (pub : Public)

/-- The opening points of the three claims of the root for the lists `place` of their
coordinates, with the segments of the shapes of the groups (`Key30.points₀`). -/
noncomputable def rootPoints30 (place : Fin 3 → List E) :
    (g : Fin 3) → Point ((Key30.root r).opening g) E := fun g =>
  Point.ofSegments ((Key30.root r).opening g)
    ((((place g).drop (![4, 4, 2] g)).drop 7).drop (![10, r.vars - 19, 9] g))
    ((((place g).drop (![4, 4, 2] g)).drop 7).take (![10, r.vars - 19, 9] g))
    ((place g).take (![4, 4, 2] g)) (((place g).drop (![4, 4, 2] g)).take 7)

/-- The first message of the honest prover: the commitments of the tables under the keys of the
root of `tower30`, the points `places`, the values of the tables at the points, and the honest
claim of the root with the weights 0, whose opening payload does not depend on the weights. The
other data are `noteOf30` on the start state of the channel; the model reads them later. -/
noncomputable def base30 (tables : Fin 3 → Table) (places : Fin 3 → List E) : Key30.Wire r E :=
  ⟨{ noteOf30 (E := E) r pub (channelStart pub) (fun _ => 0) 0 with
      commit := fun g => (commit (rootKey30 r pub g) (tables g)).1
      value := fun g => mle (places g) (lifted E (tables g))
      point := fun g i => (places g).getD i 0
      claim := Batch.honestClaim (fun _ => basis E) (rootKey30 r pub) (rootOpenKey30 r pub) tables
        (rootPoints30 r fun g => List.ofFn fun i : Fin (![30, r.vars, 26] g) => (places g).getD i 0)
        0 }, fun _ => (fun _ => 0, 0), 0⟩

end Base

section Stages

/-- The stage of each response nonce of the skeleton of `layout30 w26` is a fold stage
`starts30` (kernel computation). -/
theorem nonceStages30_w26 : ∀ k < 8, stageAt (skeleton (layout30 Key30.w26 0 0))
    ((nonceIndices30 Key30.w26).getD k 0) = starts30.getD k 0 := by
  decide +kernel

/-- `nonceStages30_w26` for `w27`. -/
theorem nonceStages30_w27 : ∀ k < 8, stageAt (skeleton (layout30 Key30.w27 0 0))
    ((nonceIndices30 Key30.w27).getD k 0) = starts30.getD k 0 := by
  decide +kernel

/-- The stage of the response nonce `k` of the skeleton of `layout30 r` is `starts30.getD k 0`. -/
theorem nonceStages30_of {r : Key30.Row} (member : r ∈ Key30.rows) :
    ∀ k < 8, stageAt (skeleton (layout30 r 0 0)) ((nonceIndices30 r).getD k 0) =
      starts30.getD k 0 := by
  have row : r = Key30.w26 ∨ r = Key30.w27 := by simpa [Key30.rows] using member
  rcases row with rfl | rfl
  · exact nonceStages30_w26
  · exact nonceStages30_w27

/-- The stage of each response nonce of a script of `layout30 r` is a fold stage `starts30`. -/
theorem foldNonce_stages30 {r : Key30.Row} (member : r ∈ Key30.rows) {pub : Public}
    {zMax rice : ℕ} (layout : pub.layout = layout30 r zMax rice)
    (scripted : script pub.layout pub.plan = .ok pub.ops) {c level width : ℕ}
    (at_ : pub.ops[c]? = some (.foldNonce level width)) :
    ∃ ℓ < 8, stageAt pub.ops.toList c = starts30.getD ℓ 0 := by
  have erased := erased30 layout scripted
  obtain ⟨k, below, same⟩ := index30_of erased (p := isFoldNonce) at_ rfl
  have eight : k < 8 := by
    have bound : k < (nonceIndices30 r).length := below
    rwa [nonceIndices30_length member] at bound
  refine ⟨k, eight, ?_⟩
  rw [← stageAt_erase, erased, ← same]
  exact nonceStages30_of member k eight

end Stages

section Search

variable (E : Type) [Field E] [Fintype E] [DecidableEq E] [Algebra Zq E] [Degree2 E]
  {Coord : Type} [Fintype Coord] [DecidableEq Coord] {r : Key30.Row} (member : r ∈ Key30.rows)
  (pub : Public) (block : (Key30.root r).Block → Coord) (block₁ : (Key30.level₁ r).Block → Coord)
  (block₂ : Fin (Key30.level₂ r).shape.blocks → Coord)
  (block₃ : Fin (Key30.level₃ r).shape.blocks → Coord)
  (block₄ : Fin Key30.level₄.shape.blocks → Coord) (block₅ : Fin Key30.level₅.shape.blocks → Coord)
  (block₆ : Fin Key30.level₆.shape.blocks → Coord) (blockL : Fin Key30.terminal.blocks → Coord)
  (total : ℕ)

local notation "towerOf" =>
  tower30 member pub block block₁ block₂ block₃ block₄ block₅ block₆ blockL total 586

/-- The inputs of `honest30` on `tower30`: the tables, the first message `base30`, the probe
`codeProbe30` and the numbers of the payload of `z` of `pub`. -/
noncomputable def search30 (tables : Fin 3 → Table) (places : Fin 3 → List E) :
    Key30.Search30 r member E Coord total :=
  ⟨towerOf, tower30_shared member pub, tables, base30 r pub tables places, codeProbe30 E r pub,
    pub.layout.terminal.params⟩

local notation "searchOf" =>
  search30 E member pub block block₁ block₂ block₃ block₄ block₅ block₆ blockL total

local notation "tableOf" =>
  codeTableB30 E r block block₁ block₂ block₃ block₄ block₅ block₆ blockL pub

variable {tables : Fin 3 → Table} {places : Fin 3 → List E}

omit [Fintype E] [DecidableEq E] [Fintype Coord] [DecidableEq Coord] in
/-- The value condition of the first message `base30` from the lengths of the points. -/
theorem base30_valued (lengths : ∀ g, (places g).length = ![30, r.vars, 26] g) :
    (base30 r pub tables places).data.value =
      fun g => mle ((base30 r pub tables places).data.place g) (lifted E (tables g)) := by
  funext g
  show mle (places g) (lifted E (tables g)) =
    mle (List.ofFn fun i : Fin (![30, r.vars, 26] g) => (places g).getD i 0) (lifted E (tables g))
  rw [Extract.ofFn_getD (lengths g) 0]

/-- Model completeness of `honest30` on `codeTableB30` (Akita Theorem 10.9 with Lemma 10.7): with
injective coordinates, the terminal at a stage of the transcript, the tables with `live`, the
points with `lengths` and the event `Admitted30` for the probe `codeProbe30`, the verifier
`Key30.Tower.accepts` of `tower30` accepts the transcript `pointB30` of `honest30`. -/
theorem point30_search [Nonempty Coord] (injective : Function.Injective block)
    (injective₁ : Function.Injective block₁) (injective₂ : Function.Injective block₂)
    (injective₃ : Function.Injective block₃) (injective₄ : Function.Injective block₄)
    (injective₅ : Function.Injective block₅) (injective₆ : Function.Injective block₆)
    (injectiveL : Function.Injective blockL) (inside : 586 < total)
    (live : ∀ g cell, 2 ^ ![30, r.vars, 26] g ≤ cell → tables g cell = 0)
    (lengths : ∀ g, (places g).length = ![30, r.vars, 26] g)
    (admitted : Key30.Admitted30 (searchOf tables places) (tableOf)) :
    (towerOf).accepts (tower30_shared member pub) Page.read
      (pointB30 E r block block₁ block₂ block₃ block₄ block₅ block₆ blockL pub member total
        (Key30.honest30 (searchOf tables places) (tableOf))) := by
  have drawn := tower30_drawn (E := E) member pub injective injective₁ injective₂ injective₃
    injective₄ injective₅ injective₆ injectiveL inside
  exact Key30.noteTower_search (tower30_shared member pub) ⟨drawn.injective, drawn.injective₁,
    drawn.injective₂, drawn.injective₃, drawn.injective₄, drawn.injective₅, drawn.injective₆,
    drawn.next, drawn.inside, drawn.injectiveL, drawn.decodeL⟩ (tableOf)
    (codeTableB30_none E r block block₁ block₂ block₃ block₄ block₅ block₆ blockL pub) live
    (first := base30 r pub tables places) rfl (base30_valued E pub lengths) (codeProbe30 E r pub)
    pub.layout.terminal.params admitted

omit [Fintype E] [DecidableEq E] [Fintype Coord] [DecidableEq Coord] in
/-- `Fit30` for the wire messages of `honest30` with their work nonces `workB30` and their
response nonces, from the digest condition and `PayloadFit30`. `Fit30.works` and
`Fit30.responds` hold by construction. -/
theorem fit30_honest {wires : ℕ → Key30.Wire r E} (digests : ∀ bytes, (pub.digest bytes).size = 32)
    (payload : PayloadFit30 E r pub wires) :
    Fit30 r pub wires (workB30 E r pub wires) fun j => ((wires j).nonce : ℕ) :=
  fit30_of E r pub (fun _ _ _ _ at_ => workB30_lt E r pub wires at_) digests payload

/-- The search conditions of `search30`: `Search30.Noted` and `Tower.Staged` of `tower30`. -/
theorem search30_noted [Nonempty Coord] (injective : Function.Injective block)
    (injective₁ : Function.Injective block₁) (injective₂ : Function.Injective block₂)
    (injective₃ : Function.Injective block₃) (injective₄ : Function.Injective block₄)
    (injective₅ : Function.Injective block₅) (injective₆ : Function.Injective block₆)
    (injectiveL : Function.Injective blockL) (inside : 586 < total) :
    (searchOf tables places).Noted ∧
      (searchOf tables places).o.Staged (searchOf tables places).shared Page.read 0 := by
  have drawn := tower30_drawn (E := E) member pub injective injective₁ injective₂ injective₃
    injective₄ injective₅ injective₆ injectiveL inside
  exact ⟨Key30.noteTower_noted (tower30_shared member pub) tables (base30 r pub tables places)
    (codeProbe30 E r pub) pub.layout.terminal.params, ⟨drawn.injective, drawn.injective₁,
    drawn.injective₂, drawn.injective₃, drawn.injective₄, drawn.injective₅, drawn.injective₆,
    drawn.next, drawn.inside, drawn.injectiveL, drawn.decodeL⟩⟩

/-- The root part of `Sent30` for `honest30` on `codeTableB30`: under `Admitted30`, the opening
payload of the claim of the root in the wire message 1 is the one of the first message
`base30`. -/
theorem sent30_root [Nonempty Coord] (injective : Function.Injective block)
    (injective₁ : Function.Injective block₁) (injective₂ : Function.Injective block₂)
    (injective₃ : Function.Injective block₃) (injective₄ : Function.Injective block₄)
    (injective₅ : Function.Injective block₅) (injective₆ : Function.Injective block₆)
    (injectiveL : Function.Injective blockL) (inside : 586 < total)
    (live : ∀ g cell, 2 ^ ![30, r.vars, 26] g ≤ cell → tables g cell = 0)
    (lengths : ∀ g, (places g).length = ![30, r.vars, 26] g)
    (admitted : Key30.Admitted30 (searchOf tables places) (tableOf)) :
    (Key30.honest30 (searchOf tables places) (tableOf) 1).data.claim.openPayload =
      (Key30.honest30 (searchOf tables places) (tableOf) 0).data.claim.openPayload := by
  obtain ⟨noted, staged⟩ := search30_noted E member pub block block₁ block₂ block₃ block₄ block₅
    block₆ blockL total (tables := tables) (places := places) injective injective₁ injective₂
    injective₃ injective₄ injective₅ injective₆ injectiveL inside
  have worked : ∀ input : Address (Key30.Wire r E) total, (tableOf) input none ∈
      workZeros (CodeSlot E) 57 :=
    codeTableB30_none E r block block₁ block₂ block₃ block₄ block₅ block₆ blockL pub
  have valued := base30_valued E pub (tables := tables) lengths
  obtain ⟨⟨f₁, p₁⟩, -⟩ := Key30.early_prefixes _ noted staged worked rfl valued live admitted
  obtain ⟨-, -, claimed, -⟩ := Key30.reach₀ _ noted staged worked rfl valued live admitted
  have one := Key30.honest30_prefix (searchOf tables places) (tableOf) f₁ p₁
  rw [Key30.early₁_length] at one
  have zero : Key30.honest30 (searchOf tables places) (tableOf) 0 = base30 r pub tables places :=
    ite_eq_left rfl
  rw [one, zero]
  exact congrArg (fun claim => claim.openPayload) claimed

/-- Under `Admitted30` on `codeTableB30`, the message of `honest30` at each fold stage `starts30` of
`tower30` has the searched nonce of its level, below `responseTries`. -/
theorem honest30_tried [Nonempty Coord] (injective : Function.Injective block)
    (injective₁ : Function.Injective block₁) (injective₂ : Function.Injective block₂)
    (injective₃ : Function.Injective block₃) (injective₄ : Function.Injective block₄)
    (injective₅ : Function.Injective block₅) (injective₆ : Function.Injective block₆)
    (injectiveL : Function.Injective blockL) (inside : 586 < total)
    (live : ∀ g cell, 2 ^ ![30, r.vars, 26] g ≤ cell → tables g cell = 0)
    (lengths : ∀ g, (places g).length = ![30, r.vars, 26] g)
    (admitted : Key30.Admitted30 (searchOf tables places) (tableOf)) :
    ∀ ℓ < 8, ((Key30.honest30 (searchOf tables places) (tableOf) (starts30.getD ℓ 0)).nonce : ℕ) <
      Extract.responseTries := by
  obtain ⟨noted, staged⟩ := search30_noted E member pub block block₁ block₂ block₃ block₄ block₅
    block₆ blockL total (tables := tables) (places := places) injective injective₁ injective₂
    injective₃ injective₄ injective₅ injective₆ injectiveL inside
  have worked : ∀ input : Address (Key30.Wire r E) total, (tableOf) input none ∈
      workZeros (CodeSlot E) 57 :=
    codeTableB30_none E r block block₁ block₂ block₃ block₄ block₅ block₆ blockL pub
  have valued := base30_valued E pub (tables := tables) lengths
  obtain ⟨n₀, n₁, n₂, n₃, n₄, n₅, n₆, nL⟩ :=
    Key30.honest30_nonces _ noted staged worked rfl valued live admitted
  obtain ⟨-, l₃, -⟩ := Key30.reach₁ _ noted staged worked rfl valued live admitted
  obtain ⟨-, l₄, -⟩ := Key30.reach₂ _ noted staged worked rfl valued live admitted
  obtain ⟨-, l₅, -⟩ := Key30.reach₃ _ noted staged worked rfl valued live admitted
  obtain ⟨-, l₆, -⟩ := Key30.reach₄ _ noted staged worked rfl valued live admitted
  obtain ⟨-, l₇, -⟩ := Key30.reach₅ _ noted staged worked rfl valued live admitted
  obtain ⟨-, l₈, -⟩ := Key30.reach₆ _ noted staged worked rfl valued live admitted
  obtain ⟨-, l₉, -⟩ := Key30.reachL _ noted staged worked rfl valued live admitted
  obtain ⟨-, s₁, s₂, s₃, s₄, s₅, s₆, -⟩ :=
    starts30_of (searchOf tables places).o (searchOf tables places).shared
  have e₁ := Key30.early₁_length (searchOf tables places) (table := tableOf)
  have e₃ := l₃.trans s₁
  have e₄ := l₄.trans s₂
  have e₅ := l₅.trans s₃
  have e₆ := l₆.trans s₄
  have e₇ := l₇.trans s₅
  have e₈ := l₈.trans s₆
  have e₉ : (Key30.early₉ (searchOf tables places) (tableOf)).length = 586 := l₉
  intro ℓ below
  match ℓ, below with
  | 0, _ =>
    rw [show starts30.getD 0 0 = (Key30.early₁ (searchOf tables places) (tableOf)).length from
      e₁.symm, n₀]
    exact Extract.firstNonce_lt _
  | 1, _ =>
    rw [show starts30.getD 1 0 = (Key30.early₃ (searchOf tables places) (tableOf)).length from
      e₃.symm, n₁]
    exact Extract.firstNonce_lt _
  | 2, _ =>
    rw [show starts30.getD 2 0 = (Key30.early₄ (searchOf tables places) (tableOf)).length from
      e₄.symm, n₂]
    exact Extract.firstNonce_lt _
  | 3, _ =>
    rw [show starts30.getD 3 0 = (Key30.early₅ (searchOf tables places) (tableOf)).length from
      e₅.symm, n₃]
    exact Extract.firstNonce_lt _
  | 4, _ =>
    rw [show starts30.getD 4 0 = (Key30.early₆ (searchOf tables places) (tableOf)).length from
      e₆.symm, n₄]
    exact Extract.firstNonce_lt _
  | 5, _ =>
    rw [show starts30.getD 5 0 = (Key30.early₇ (searchOf tables places) (tableOf)).length from
      e₇.symm, n₅]
    exact Extract.firstNonce_lt _
  | 6, _ =>
    rw [show starts30.getD 6 0 = (Key30.early₈ (searchOf tables places) (tableOf)).length from
      e₈.symm, n₆]
    exact Extract.firstNonce_lt _
  | 7, _ =>
    rw [show starts30.getD 7 0 = (Key30.early₉ (searchOf tables places) (tableOf)).length from
      e₉.symm, nL]
    exact Extract.firstNonce_lt _
  | _ + 8, outside => exact absurd outside (by omega)

/-- The nonce conjunct of the honest prover: under `Admitted30` on `codeTableB30`, the response
nonces of the wire messages of `honest30` have `Responds30` on a script of `layout30`: each
response nonce is at a fold stage, where `honest30` has the searched nonce below `2^12`. -/
theorem responds30_honest [Nonempty Coord] {zMax rice : ℕ}
    (layout : pub.layout = layout30 r zMax rice)
    (scripted : script pub.layout pub.plan = .ok pub.ops) (injective : Function.Injective block)
    (injective₁ : Function.Injective block₁) (injective₂ : Function.Injective block₂)
    (injective₃ : Function.Injective block₃) (injective₄ : Function.Injective block₄)
    (injective₅ : Function.Injective block₅) (injective₆ : Function.Injective block₆)
    (injectiveL : Function.Injective blockL) (inside : 586 < total)
    (live : ∀ g cell, 2 ^ ![30, r.vars, 26] g ≤ cell → tables g cell = 0)
    (lengths : ∀ g, (places g).length = ![30, r.vars, 26] g)
    (admitted : Key30.Admitted30 (searchOf tables places) (tableOf)) :
    Responds30 pub fun j => ((Key30.honest30 (searchOf tables places) (tableOf) j).nonce : ℕ) := by
  rw [responds30_iff layout scripted]
  intro c level width at_
  obtain ⟨ℓ, below, stage⟩ := foldNonce_stages30 member layout scripted at_
  rw [stage]
  exact honest30_tried E member pub block block₁ block₂ block₃ block₄ block₅ block₆ blockL total
    injective injective₁ injective₂ injective₃ injective₄ injective₅ injective₆ injectiveL inside
    live lengths admitted ℓ below

end Search

section Statement

/-- The field pools of a run: the step of each `.challenge` operation (`decodePool`) has no stop.
The squeezes of the fold challenges at the fold stages are in the probe `codeProbe30`. -/
def PoolsField30 (pub : Public) (proof : ByteArray) (messages : Array Message) : Prop :=
  ∀ c key count, pub.ops[c]? = some (.challenge key count) → StepOk pub proof messages c

/-- The vacuity guard of `PoolsField30`: the run of each accepted proof on its decoded messages
has it. -/
theorem poolsField30_of_accept {pub : Public} {proof : ByteArray}
    (scripted : script pub.layout pub.plan = .ok pub.ops)
    (ends : endsFit pub.ops.zipIdx.toList = true) {full : Array Fq}
    (terminalSetup : pub.setupFor pub.layout.terminal.setupCount = some full)
    (accepted : runProof pub proof = .verdict .accept) {messages : Array Message} {rest : ℕ}
    (decoded : decode pub.ops proof = .ok (messages, rest)) : PoolsField30 pub proof messages :=
  fun c _ _ _ => stepOk_of_accept scripted ends terminalSetup accepted decoded c

/-- The statement (H) `key30_verify_complete_search` of the honest prover with the response nonce
search for a row of `key30.aks` (Akita Theorem 10.9 with Lemma 10.7; not proved here). For the
statement of `pub` with the tables `tables` and the points `places`, under the event `Admitted30`
on `codeTableB30`, the work event `PowFound30` (153) and the field pools `PoolsField30` of the
honest run, a byte budget `zMax` below `2^32`, `Golomb.Fits` of the response of `honest30` and the
opening payload of the claim of level 1 in its wire message 86, the bytes of `honest30` with the
work nonces `workB30` and their response nonces fit the script, and `verifyOpen` accepts them. The
last two conditions are not events: they hold after the two repairs of the response step and of
`offStep` (`offStepSent`). -/
def VerifyCompleteSearch30 : Prop :=
  ∀ {E : Type} [Field E] [Fintype E] [DecidableEq E] [Algebra Zq E] [Degree2 E]
    {Coord : Type} [Fintype Coord] [DecidableEq Coord] [Nonempty Coord] {r : Key30.Row}
    (member : r ∈ Key30.rows) {pub : Public} {zMax rice : ℕ},
    pub.layout = layout30 r zMax rice → pub.shaped = true →
    script pub.layout pub.plan = .ok pub.ops →
    (∃ full, pub.setupFor pub.layout.terminal.setupCount = some full) →
    (∀ ℓ : Fin 7, (pub.setupFor (fold30 r ℓ).setupCount).isSome) →
    (∀ g : Fin 3, ((pub.groups[g.val]?.map (·.point)).getD #[]).size = ![30, r.vars, 26] g) →
    (pub.groups.flatMap (·.value)).size = 3 → Registered30 r pub →
    pub.digest = Keccak.sha3_256 →
    ∀ (block : (Key30.root r).Block → Coord) (block₁ : (Key30.level₁ r).Block → Coord)
      (block₂ : Fin (Key30.level₂ r).shape.blocks → Coord)
      (block₃ : Fin (Key30.level₃ r).shape.blocks → Coord)
      (block₄ : Fin Key30.level₄.shape.blocks → Coord)
      (block₅ : Fin Key30.level₅.shape.blocks → Coord)
      (block₆ : Fin Key30.level₆.shape.blocks → Coord) (blockL : Fin Key30.terminal.blocks → Coord),
    Function.Injective block → Function.Injective block₁ → Function.Injective block₂ →
    Function.Injective block₃ → Function.Injective block₄ → Function.Injective block₅ →
    Function.Injective block₆ → Function.Injective blockL → 28 ≤ Fintype.card Coord →
    ∀ {total : ℕ}, 587 ≤ total → ∀ {tables : Fin 3 → Table} {places : Fin 3 → List E},
    (∀ g cell, 2 ^ ![30, r.vars, 26] g ≤ cell → tables g cell = 0) →
    (∀ g, (places g).length = ![30, r.vars, 26] g) →
    (∀ s : Replayer,
      (noteOf30 (E := E) r pub s (fun _ => 0) 0).commit = (base30 r pub tables places).data.commit ∧
      (noteOf30 (E := E) r pub s (fun _ => 0) 0).value = (base30 r pub tables places).data.value ∧
      (noteOf30 (E := E) r pub s (fun _ => 0) 0).point = (base30 r pub tables places).data.point) →
    Key30.Admitted30
      (search30 E member pub block block₁ block₂ block₃ block₄ block₅ block₆ blockL total tables
        places)
      (codeTableB30 E r block block₁ block₂ block₃ block₄ block₅ block₆ blockL pub) →
    let proof := Key30.honest30
      (search30 E member pub block block₁ block₂ block₃ block₄ block₅ block₆ blockL total tables
        places)
      (codeTableB30 E r block block₁ block₂ block₃ block₄ block₅ block₆ blockL pub)
    let data := bytesOf30 r pub proof (workB30 E r pub proof) fun j => ((proof j).nonce : ℕ)
    PowFound30 pub (encodeProof pub.ops (List.toArray (Encode.place pub.ops.toList 0 data)))
      (List.toArray (Encode.place pub.ops.toList 0 data)) →
    PoolsField30 pub (encodeProof pub.ops (List.toArray (Encode.place pub.ops.toList 0 data)))
      (List.toArray (Encode.place pub.ops.toList 0 data)) →
    zMax < 2 ^ 32 → Golomb.Fits pub.layout.terminal.params (zOf30 r (proof 587).data) = true →
    (proof 87).data.claim₁.openPayload = (proof 86).data.claim₁.openPayload →
    Encode.DataFit pub.ops data ∧
      verifyOpen pub (encodeProof pub.ops (List.toArray (Encode.place pub.ops.toList 0 data))) =
        .verdict .accept

/-- The first conjunct of (H): the bytes of each family of wire messages with the work nonces
`workB30` and their response nonces fit the script, for the default digest and `PayloadFit30`. -/
theorem dataFit_honest {E : Type} [Field E] [Algebra Zq E] [Degree2 E] {r : Key30.Row}
    {pub : Public} {wires : ℕ → Key30.Wire r E} (default : pub.digest = Keccak.sha3_256)
    (payload : PayloadFit30 E r pub wires) :
    Encode.DataFit pub.ops (bytesOf30 r pub wires (workB30 E r pub wires)
      fun j => ((wires j).nonce : ℕ)) :=
  dataFit_bytesOf30 (fit30_of E r pub (fun _ _ _ _ at_ => workB30_lt E r pub wires at_)
    (digests_sha3 default) payload)

end Statement

end NightstreamFPrime.Spec.Compression.Akita.Replay

namespace NightstreamFPrime.Spec.Compression.Akita.Extract

open NightstreamFPrime.Spec.Compression.Lib (mle)

attribute [local instance low] Classical.propDecidable

variable {E : Type} [Field E] [Fintype E] [Algebra Zq E] {Slot : Type} [Fintype Slot]
  [Nonempty Slot] {Wire Coord : Type} [Fintype Coord] [DecidableEq Coord] {total : ℕ}
  (accept : Prefix Wire (Option Coord → Slot) total → Prop)
  (table : Prefix Wire (Option Coord → Slot) total → Option Coord → Slot) (first : Wire)
  (early : List ((Option Coord → Slot) × Wire))

/-- The smallest change of `offStep` that gives `Sent30.level₁` (repair D7): the step of the
offloaded root fold with one more condition, the opening payload `claimPayload` of the claim of
level 1 in its last message (the wire message 86, which the code reads at the stage 86) is the
target `payload₁` of the two points `ρ_S`, `r_2` of the step. For `honest30` the target is the
opening payload of `Batch.stateClaim` of level 1, which does not depend on its weights. -/
noncomputable def offStepSent {Block : Type} {Ring : Block → Type} {Stmt Brk Wit Wk : Type}
    [∀ b, Zero (Ring b)] [Fintype Block] {B : Batch (Fin 2)} {P : Type}
    (T : Tier Block Ring Stmt Brk Wit Wk Wire Coord Slot (Option ((List E × E) × (List E × E)))
      Table)
    (commits : Wire → (g : Fin 2) → (B.shape g).Payload) (values : Wire → Fin 2 → E)
    (places : Wire → Fin 2 → List E) (commit : Wire → (B.shape 1).Payload) (μ ν : ℕ)
    (source flat : Table) (registry : (B.shape 0).Payload) (payload : (B.shape 1).Payload)
    (claimPayload : Wire → P) (payload₁ : List E → List E → P) :
    List ((Option Coord → Slot) × Wire) × List E × List E :=
  pick ([], [], []) fun x => x.2.1.length = μ ∧ x.2.2.length = ν ∧
    OnPath accept table first (early ++ x.1) ∧ (early ++ x.1).length = T.finish ∧
    T.read.nonce (lastWire first (early ++ x.1)) < responseTries ∧
    commits (lastWire first (early ++ x.1)) =
      Batch.pairOf (F := fun g => (B.shape g).Payload) registry payload ∧
    values (lastWire first (early ++ x.1)) =
      ![mle x.2.2 (lifted E flat), mle x.2.1 (lifted E source)] ∧
    places (lastWire first (early ++ x.1)) = ![x.2.2, x.2.1] ∧
    claimPayload (lastWire first (early ++ x.1)) = payload₁ x.2.2 x.2.1 ∧
    ∀ stage : Prefix Wire (Option Coord → Slot) total, stage.first = first →
      (∃ rest, stage.rest = (early ++ x.1) ++ rest) →
      T.Offloaded commits values places registry commit stage

end NightstreamFPrime.Spec.Compression.Akita.Extract
