import NightstreamFPrime.Spec.Compression.Akita.Key30SearchSteps

/-! The prefixes of the model honest prover with the response nonce search for a row of
`key30.aks` through each level (Akita, ePrint 2026/1983, revision of 2026-11-23, Theorem 10.9
with Lemma 10.7, Definition 10.5, Section 9 with (136), Figure 4 and Section 8.2).

- `Search30.Noted`: the conditions of the proof on the readers of the data `I.o`.
- `reach₀` to `reach₆`, `reachL`, `reach₈`: under the event `Admitted30`, the prefix with the
  searched nonce of each level is on the path, its last message has the claim of the next level,
  and the response is admitted at the fold challenges after it. `stepped₂`, `stepped₅`,
  `stepped₆`, `steppedL`: the conditions of the steps 2, 7, 8 and 9. `linked₅`, `linked₆`,
  `linkedL`: the links on each transcript with the prefixes of the levels 5, 6 and of the
  terminal. `reach₈`: the condition of step 10, with the clear response in the message after the
  fold challenges of the terminal.
- `search_accepts`: under `Admitted30`, the verifier `Tower.accepts` accepts the transcript of the
  prover `honest30`.
- `sent₁`: the last message of the offloaded root fold has the opening payload of the claim of
  level 1 of the message at the fold stage of level 1. `responded`: the message after the fold
  challenges of the terminal has the clear response, and under `Admitted30` its centered
  coefficients have `Golomb.Fits`. -/

set_option autoImplicit false

namespace NightstreamFPrime.Spec.Compression.Akita

open scoped BigOperators
open NightstreamFPrime.Spec.Compression.Lib (mle eqAt)

local instance : Fact (Nat.Prime fieldModulus) := ⟨FieldPrime.fieldModulus_natPrime⟩

attribute [local instance low] Classical.propDecidable


namespace Key30

open Extract

variable {E : Type} [Field E] [Fintype E] [DecidableEq E] [Algebra Zq E] [Degree2 E]
  {Coord : Type} [Fintype Coord] [DecidableEq Coord] {total : ℕ} {r : Row} {member : r ∈ rows}
  (I : Search30 r member E Coord total)
  {table : Address (Wire r E) total → Option Coord → Replay.CodeSlot E}

/-- The conditions of the proof of `honest30` on the data `I.o`: the readers of the claims, of
the commitments and of the state read only the data of a wire message, the wire messages can
carry the data of the honest prover (`carriesO`: the data of the last message of the offloaded
root fold with the opening payload of the claim of level 1), the points of the root have 30,
`vars` and 26 coordinates, the setup prefix has the premise of Akita Lemma 9.1, and the terminal
reads its statement, its clear partials and the nonce from the wire messages. The data
`noteTower` has them (`noteTower_noted`). -/
structure Search30.Noted : Prop where
  claim : ∀ w w' : Wire r E, w.data = w'.data → I.o.claim w = I.o.claim w'
  claim₁ : ∀ w w' : Wire r E, w.data = w'.data → I.o.claim₁ w = I.o.claim₁ w'
  claim₂ : ∀ w w' : Wire r E, w.data = w'.data → I.o.claim₂ w = I.o.claim₂ w'
  claim₃ : ∀ w w' : Wire r E, w.data = w'.data → I.o.claim₃ w = I.o.claim₃ w'
  claim₄ : ∀ w w' : Wire r E, w.data = w'.data → I.o.claim₄ w = I.o.claim₄ w'
  claim₅ : ∀ w w' : Wire r E, w.data = w'.data → I.o.claim₅ w = I.o.claim₅ w'
  claim₆ : ∀ w w' : Wire r E, w.data = w'.data → I.o.claim₆ w = I.o.claim₆ w'
  commit₂ : ∀ w w' : Wire r E, w.data = w'.data → I.o.commit₂ w = I.o.commit₂ w'
  commit₃ : ∀ w w' : Wire r E, w.data = w'.data → I.o.commit₃ w = I.o.commit₃ w'
  commit₄ : ∀ w w' : Wire r E, w.data = w'.data → I.o.commit₄ w = I.o.commit₄ w'
  commit₅ : ∀ w w' : Wire r E, w.data = w'.data → I.o.commit₅ w = I.o.commit₅ w'
  commit₆ : ∀ w w' : Wire r E, w.data = w'.data → I.o.commit₆ w = I.o.commit₆ w'
  stateOf : ∀ w w' : Wire r E, w.data = w'.data → I.o.stateOf w = I.o.stateOf w'
  carriesR : Carries (Cell.Sendable E 8 3029804899) 4 Page.read I.o.claim
  carriesO : Carries (Cell.Sendable E 8 3029804899) 4 Page.read fun w : Wire r E =>
    (I.o.commit₁ w, I.o.commits w, I.o.values w, w.data.points, (I.o.claim₁ w).openPayload)
  carries₁R : Carries (Cell.Sendable E 8 3029804899) 4 Page.read I.o.claim₁
  carries₁ : Carries (Cell.Sendable E 8 3029804899) 4 Page.read fun w =>
    (I.o.commit₂ w, I.o.claim₂ w)
  carries₂ : Carries (Cell.Sendable E 8 3029804899) 4 Page.read fun w =>
    (I.o.commit₃ w, I.o.claim₃ w)
  carries₃ : Carries (Cell.Sendable E 8 3029804899) 4 Page.read fun w =>
    (I.o.commit₄ w, I.o.claim₄ w)
  carries₄ : Carries (Cell.Sendable E 8 3029804899) 4 Page.read fun w =>
    (I.o.commit₅ w, I.o.claim₅ w)
  carries₅ : Carries (Cell.Sendable E 8 3029804899) 4 Page.read fun w =>
    (I.o.commit₆ w, I.o.claim₆ w)
  carries₆ : Carries (Cell.Sendable E 8 3029804899) 4 Page.read fun w : Wire r E =>
    (I.o.stateOf w, w.data.statement, w.data.partials)
  carriesL : Carries (Cell.Sendable E 8 3029804899) 4 Page.read I.o.terminal.response
  spotted : ∀ w : Wire r E, I.o.places w = fun g => List.ofFn (w.data.points g)
  placed : ∀ (w : Wire r E) g, (I.o.place w g).length = ![30, r.vars, 26] g
  registered : Batch.Registered (I.o.key₁ 0) I.o.registry I.o.flat I.o.reference
  reads : ∀ point : Prefix (Wire r E) (Option Coord → Replay.CodeSlot E) total,
    I.o.terminal.read point = (point.wire I.o.terminal.start).data.statement
  clears : ∀ point : Prefix (Wire r E) (Option Coord → Replay.CodeSlot E) total,
    I.o.terminal.partials point = (point.wire I.o.terminal.start).data.partials
  counts : ∀ w : Wire r E, I.o.terminal.nonce w = Page.read.nonce w

local notation "code₂" =>
  (Replay.CodeSlot.open Common.open64 Common.open64_fits :
    Replay.CodeSlot E → Option (Rq (OpeningShape.carrierDegree (Common.Level.opening (level₂ r)))))

local notation "code₃" =>
  (Replay.CodeSlot.open Common.open64 Common.open64_fits :
    Replay.CodeSlot E → Option (Rq (OpeningShape.carrierDegree (Common.Level.opening (level₃ r)))))

local notation "code₄" =>
  (Replay.CodeSlot.open Common.open128 Common.open128_fits :
    Replay.CodeSlot E → Option (Rq level₄.shape.innerDegree))

local notation "code₅" =>
  (Replay.CodeSlot.kept64 : Replay.CodeSlot E → Option (Rq level₅.shape.innerDegree))

local notation "code₆" =>
  (Replay.CodeSlot.kept64 : Replay.CodeSlot E → Option (Rq level₆.shape.innerDegree))

local notation "zeroth" =>
  offBatch I.o.β I.o.key I.o.openKey I.o.claim rootVars (And.left (root_sized r member)) 8
    quotientDigits₀ (And.left (And.right (root_sized r member))) rootBatch
    (And.left (And.right (And.right (root_sized r member)))) I.o.block (rootDecode E r) Page.read
    mass (0 + 1) setupVars I.o.flat (Tower.scan I.shared)

local notation "first" =>
  Tier.pinned (liftBatch I.o.β₁ I.o.key₁ I.o.openKey₁ I.o.claim₁ vars₁
    (And.left (level₁_sized r member)) 16 quotientDigits
    (And.left (And.right (level₁_sized r member))) batch₁
    (And.left (And.right (And.right (level₁_sized r member)))) I.o.block₁ (decode₁ E r) Page.read
    mass₁ (Tier.finish zeroth + 1)) (Batch.Pinned 0 I.o.registry I.o.flat)
    (fun ω _ => Batch.pinBreak I.o.key₁ I.o.openKey₁ _ 0 I.o.reference ω)

local notation "second" =>
  liftFold I.o.β₂ I.o.key₂ I.o.openKey₂ I.o.claim₂ (Common.Level.vars (level₂ r))
    (And.left (level₂_sized r member)) quotientDigits
    (And.left (And.right (level₂_sized r member))) (Common.Level.batch (level₂ r))
    (And.left (And.right (And.right (level₂_sized r member)))) I.o.block₂ code₂ Page.read 51
    (Tier.finish first)

local notation "base₃" =>
  liftFold I.o.β₃ I.o.key₃ I.o.openKey₃ I.o.claim₃ (Common.Level.vars (level₃ r))
    (And.left (level₃_sized r member)) quotientDigits
    (And.left (And.right (level₃_sized r member))) (Common.Level.batch (level₃ r))
    (And.left (And.right (And.right (level₃_sized r member)))) I.o.block₃ code₃ Page.read 51
    (Tier.finish second)

local notation "third" => Tier.tensored base₃ (Common.Level.tail (level₃ r))

local notation "base₄" =>
  committedTrace (fold := level₄.fold) I.o.key₄ I.o.openKey₄ I.o.claim₄ level₄.vars
    (And.left level₄_sized) level₄.batch (And.left (And.right level₄_sized)) I.o.block₄ code₄
    Page.read 31 (Tier.finish third)

local notation "fourth" => Tier.tensored base₄ level₄.tail

local notation "base₅" =>
  committedTraceSq (fold := level₅.fold) I.o.key₅ I.o.openKey₅ I.o.claim₅ level₅.vars
    (And.left (tails_sized level₅ (List.mem_cons_self ..))) level₅.batch
    (And.left (And.right (tails_sized level₅ (List.mem_cons_self ..)))) I.o.block₅ code₅
    Page.read 53 (Common.Squared.operator (norm₅ r)) (Common.Squared.limit (norm₅ r))
    (Tier.finish fourth)

local notation "fifth" => Tier.tensored base₅ level₅.tail

local notation "base₆" =>
  committedTraceSq (fold := level₆.fold) I.o.key₆ I.o.openKey₆ I.o.claim₆ level₆.vars
    (And.left (tails_sized level₆ (List.mem_cons_of_mem _ (List.mem_cons_self ..)))) level₆.batch
    (And.left (And.right (tails_sized level₆ (List.mem_cons_of_mem _ (List.mem_cons_self ..)))))
    I.o.block₆ code₆ Page.read 53 norm₆.operator norm₆.limit (Tier.finish fifth)

local notation "sixth" => Tier.tensored base₆ level₆.tail

local notation "accept" => Tower.accepts I.o I.shared Page.read

local notation "quarterL" => (And.right (And.right (And.right quarters)))

local notation "Point30" => Prefix (Wire r E) (Option Coord → Replay.CodeSlot E) total

omit [Fintype Coord] [DecidableEq Coord] in
/-- The stages of the levels are stages of the transcript, and the fold challenge of the terminal
is the stage after the level 6. -/
theorem fins (staged : I.o.Staged I.shared Page.read 0) :
    Tier.finish zeroth ≤ total ∧ Tier.finish first ≤ total ∧ Tier.finish second ≤ total ∧
      Tier.finish third ≤ total ∧ Tier.finish fourth ≤ total ∧ Tier.finish fifth ≤ total ∧
      I.o.terminal.start = Tier.finish sixth ∧ I.o.terminal.start < total := by
  have ends₀ := Tier.finish_eq zeroth
  have ends₁ := Tier.finish_eq first
  have ends₂ := Tier.finish_eq second
  have ends₃ := Tier.finish_eq third
  have ends₄ := Tier.finish_eq fourth
  have ends₅ := Tier.finish_eq fifth
  have ends₆ := Tier.finish_eq sixth
  have starts₁ : Tier.start first = Tier.finish zeroth + 1 := rfl
  have starts₂ : Tier.start second = Tier.finish first := rfl
  have starts₃ : Tier.start third = Tier.finish second := rfl
  have starts₄ : Tier.start fourth = Tier.finish third := rfl
  have starts₅ : Tier.start fifth = Tier.finish fourth := rfl
  have starts₆ : Tier.start sixth = Tier.finish fifth := rfl
  have next : I.o.terminal.start = Tier.finish sixth := staged.next
  have inside : I.o.terminal.start < total := staged.inside
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_, next, inside⟩ <;> omega

omit [Fintype Coord] [DecidableEq Coord] in
/-- With `Tower.Staged`, each slot of the code gives a fold challenge of each level. -/
theorem staged_decodes (staged : I.o.Staged I.shared Page.read 0) (slot : Replay.CodeSlot E) :
    (∀ g, (rootDecode E r g slot).isSome) ∧ (∀ g, (decode₁ E r g slot).isSome) ∧
      (code₂ slot).isSome ∧ (code₃ slot).isSome ∧ (code₄ slot).isSome ∧ (code₅ slot).isSome ∧
      (code₆ slot).isSome ∧ (I.o.terminal.decode slot).isSome := by
  refine ⟨fun _ => Replay.open_isSome _ rfl (by decide) slot,
    fun _ => Replay.open_isSome _ rfl (by decide) slot, Replay.open_isSome _ rfl (by decide) slot,
    Replay.open_isSome _ rfl (by decide) slot, Replay.open_isSome _ rfl (by decide) slot,
    Replay.kept64_isSome slot, Replay.kept64_isSome slot, ?_⟩
  rw [staged.decodeL]
  exact Replay.kept64_isSome slot

/-- Step 1 and the search of the root fold: the prefix `early₁` with the searched nonce is on the
path, its last message has the claim `Batch.honestClaim` of the root fold and a nonce below
`responseTries`, the response is admitted at the fold challenges after it, and each transcript
with it has the link `RootLinked` of the batching root. -/
theorem reach₀ (noted : I.Noted) (staged : I.o.Staged I.shared Page.read 0)
    (worked : ∀ input, table input none ∈ workZeros (Replay.CodeSlot E) 57)
    (committed : I.o.commit I.first = fun g => (commit (I.o.key g) (I.tables g)).1)
    (valued : I.o.value I.first = fun g => mle (I.o.place I.first g) (lifted E (I.tables g)))
    (live : ∀ g cell, 2 ^ ![30, r.vars, 26] g ≤ cell → I.tables g cell = 0)
    (admitted : Admitted30 I table) :
    OnPath accept (onPrefix table) I.first (early₁ I table) ∧
      ((lastWire I.first (early₁ I table)).nonce : ℕ) < responseTries ∧
      I.o.claim (lastWire I.first (early₁ I table)) =
        Batch.honestClaim I.o.β I.o.key I.o.openKey I.tables (points₀ I) (step₁ I table).1 ∧
      admits₀ I (Tier.drawn zeroth (onPrefix table) I.first (early₁ I table)) ∧
      ∀ point : Point30, point.first = I.first → early₁ I table <+: point.rest →
        0 < point.rest.length ∧ RootLinked zeroth 0 I.o.commit I.o.value I.o.place
          ((claimsRoot (Coord := Coord) (Slot := Replay.CodeSlot E) (total := total) 0 Page.read
            I.o.value I.o.place).weights point) point := by
  obtain ⟨fin₀, -⟩ := fins I staged
  have rooted : 0 + 1 ≤ total :=
    (show 0 + 1 ≤ Tier.finish zeroth from
      (Nat.le_add_right _ _).trans_eq (Tier.finish_eq zeroth).symm).trans fin₀
  have pointed := root_points r member
  have segment : ∀ g, ![4, 4, 2] g ≤ (I.o.place I.first g).length ∧
      7 ≤ (I.o.place I.first g).length - ![4, 4, 2] g ∧
      ![10, r.vars - 19, 9] g ≤ (I.o.place I.first g).length - ![4, 4, 2] g - 7 ∧
      (I.o.place I.first g).length - ![4, 4, 2] g - 7 - ![10, r.vars - 19, 9] g =
        ![9, 8, 8] g := fun g => by
    have sum := (pointed g).2.2.2.2
    have length := noted.placed I.first g
    omega
  have placed : ∀ g, I.o.place I.first g = (I.o.place I.first g).take (![4, 4, 2] g) ++
      (((I.o.place I.first g).drop (![4, 4, 2] g)).take 7 ++
        ((((I.o.place I.first g).drop (![4, 4, 2] g)).drop 7).take (![10, r.vars - 19, 9] g) ++
          (((I.o.place I.first g).drop (![4, 4, 2] g)).drop 7).drop
            (![10, r.vars - 19, 9] g))) := fun g => by
    simp only [List.take_append_drop]
  have blocks : ∀ g, ((root r).shape g).blocks ≤ 2 ^ ((((I.o.place I.first g).drop
      (![4, 4, 2] g)).drop 7).drop (![10, r.vars - 19, 9] g)).length := fun g =>
    (pointed g).1.le.trans_eq (congrArg (2 ^ ·) (by
      simp only [List.length_drop]
      exact (segment g).2.2.2.symm))
  have positions : ∀ g, ((root r).shape g).blockLength = 2 ^ ((((I.o.place I.first
      g).drop (![4, 4, 2] g)).drop 7).take (![10, r.vars - 19, 9] g)).length := fun g =>
    (pointed g).2.1.trans (congrArg (2 ^ ·) (by
      simp only [List.length_take, List.length_drop]
      exact (Nat.min_eq_left (segment g).2.2.1).symm))
  have strides : ∀ g, ((root r).opening g).stride =
      2 ^ ((I.o.place I.first g).take (![4, 4, 2] g)).length := fun g =>
    (pointed g).2.2.1.trans (congrArg (2 ^ ·) (by
      simp only [List.length_take]
      exact (Nat.min_eq_left (segment g).1).symm))
  have degrees : ∀ g, (root r).carrierDegree g =
      2 ^ (((I.o.place I.first g).drop (![4, 4, 2] g)).take 7).length := fun g =>
    (pointed g).2.2.2.1.trans (congrArg (2 ^ ·) (by
      simp only [List.length_take, List.length_drop]
      exact (Nat.min_eq_left (segment g).2.1).symm))
  have valued' : I.o.value (lastWire I.first ([] : List ((Option Coord → Replay.CodeSlot E) ×
      Wire r E))) =
      fun g => mle (I.o.place I.first g) (lifted E (I.tables g)) := valued
  obtain ⟨ϑ, w, claimedR, triedR, onR, linkedR⟩ := rootLink (T := zeroth)
    (commit := I.o.commit) (value := I.o.value) (place := I.o.place) noted.carriesR rfl
    (onPrefix table) (fun input => worked input.address)
    (onPath_nil accept (onPrefix table) I.first) rfl rooted
    (fun ϑ => Batch.honestClaim I.o.β I.o.key I.o.openKey I.tables (points₀ I) ϑ)
    (fun _ => committed.symm) (fun _ => rfl)
    (fun ϑ => by
      dsimp only [Batch.honestClaim]
      rw [valued']
      exact Finset.sum_congr rfl fun g _ => congrArg (ϑ g * ·)
        ((honestClaim_value (O := (root r).opening g) (β := I.o.β g) (key := I.o.key g)
          (openKey := I.o.openKey.group g) (honest.1 r member g) (I.tables g) _ _ _ _ (blocks g)
          (positions g) (strides g) (degrees g) (fun cell large =>
            live g cell ((root_cells r member g).symm.trans_le large))).trans
          (by rw [← placed g])))
    (fun _ g => ⟨_, _, _, _, blocks g, positions g, strides g, degrees g, rfl, placed g⟩)
  have spec : RootStepped _ _ _ _ _ _ _ _ _ _ _ (step₁ I table) :=
    rootStep_spec _ _ _ _ ⟨(ϑ, w), claimedR, triedR, onR, linkedR⟩
  obtain ⟨claimed₁, -, on₁, linked₁⟩ := spec
  have positive : moves₁ I table ≠ [] := List.cons_ne_nil _ _
  have small : nonce₀ I table < responseTries := by
    unfold nonce₀
    exact firstNonce_lt _
  obtain ⟨⟨admits, -⟩, -⟩ := firstNonce_spec admitted.1
  refine ⟨on₁.renonce positive _, tried_setLastNonce _ positive small, ?_, admits,
    held_renonce positive _ (fun m point inside => RootLinked.renonce (T := zeroth) (start := 0)
      (read := Page.read) Nat.zero_lt_one noted.claim m point inside)
    fun stage rooted' ⟨rest, shape⟩ => linked₁ stage rooted' ⟨rest, shape.symm⟩⟩
  have claimed' : I.o.claim (step₁ I table).2 =
      Batch.honestClaim I.o.β I.o.key I.o.openKey I.tables (points₀ I) (step₁ I table).1 :=
    claimed₁
  have last : lastWire I.first (moves₁ I table) = (step₁ I table).2 := lastWire_concat _ [] _
  have kept : I.o.claim (lastWire I.first (early₁ I table)) =
      I.o.claim (lastWire I.first (moves₁ I table)) :=
    noted.claim _ _ (data_setLastNonce _ positive _)
  rw [kept, last]
  exact claimed'

/-- Step 2: the messages of `step₂` have the conclusion of `offLink_extra` (with the opening payload
`openPayload₁` of the claim of level 1 in the last message), and the table `w₀` is 0 from the end
of the quotient digits of the root. -/
theorem stepped₂ (noted : I.Noted) (staged : I.o.Staged I.shared Page.read 0)
    (worked : ∀ input, table input none ∈ workZeros (Replay.CodeSlot E) 57)
    (committed : I.o.commit I.first = fun g => (commit (I.o.key g) (I.tables g)).1)
    (valued : I.o.value I.first = fun g => mle (I.o.place I.first g) (lifted E (I.tables g)))
    (live : ∀ g cell, 2 ^ ![30, r.vars, 26] g ≤ cell → I.tables g cell = 0)
    (admitted : Admitted30 I table) :
    OffStepped accept (onPrefix table) I.first (early₁ I table) zeroth I.o.commits I.o.values
        I.o.places I.o.commit₁ rootVars setupVars (witness₀ I table) I.o.flat I.o.registry
        (commitSource (I.o.key₁ 1) fun i =>
          ((level₁ r).shape 1).embed (((level₁ r).shape 1).pack (witness₀ I table) i)).1
        (fun w => (I.o.claim₁ w).openPayload) (openPayload₁ I (witness₀ I table))
        (step₂ I table) ∧
      ∀ x, (root r).quotientRoom quotientDigits₀ ≤ x → witness₀ I table x = 0 := by
  obtain ⟨on₀, tried₀, ready₀, admits₀', -⟩ :=
    reach₀ I noted staged worked committed valued live admitted
  obtain ⟨fin₀, -⟩ := fins I staged
  have decoded := staged_decodes I staged
  have sends : Sends (Cell.Sendable E 8 3029804899) E 8 3029804899 := Page.sends (by decide)
  have len₀ : (early₁ I table).length = Tier.start zeroth := early₁_length I
  have decodes₀ : ∀ (input : Point30) (b : (root r).Block),
      (rootDecode E r b.1 (onPrefix table input (some (I.o.block b)))).isSome :=
    fun _ b => (decoded _).1 b.1
  obtain ⟨zero₀, wins₀⟩ := offLevel_admitted (claim := I.o.claim) (μ := rootVars)
    (cells := And.left (root_sized r member)) (room := And.left (And.right (root_sized r member)))
    (batch := rootBatch) (rowsFit := And.left (And.right (And.right (root_sized r member))))
    (block := I.o.block) (decode := rootDecode E r) (read := Page.read) (mass := mass)
    (start := 0 + 1) (ν := setupVars) (flat := I.o.flat) (scan := Tower.scan I.shared)
    (c := Tier.drawn zeroth (onPrefix table) I.first (early₁ I table)) sends
    (by decide : rangeWidth 8 ≤ 8) (by decide : 4 ≤ 8) (by decide : 2 < 4) (honest.1 r member)
    (fun g => (root_folds r member g).1) (fun g => (root_folds r member g).2) (root_path r member)
    (root_sized r member).2.2.2.2.1 covers.1.1 covers.1.2 ready₀ admits₀'
  have capped₀ : Tier.Capped zeroth := by
    dsimp only [Tier.Capped, offBatch]
    exact ⟨foldWorkBits_le _ _, map_workBits_le _⟩
  obtain ⟨later, r2, ρ, rest⟩ := offLink_extra (T := zeroth) (B := level₁ r)
    (commits := I.o.commits) (values := I.o.values) (places := I.o.places)
    (commit := I.o.commit₁) (spots := fun w : Wire r E => w.data.points)
    (extra := fun w : Wire r E => (I.o.claim₁ w).openPayload) (openPayload₁ I (witness₀ I table))
    noted.spotted noted.carriesO on₀ len₀ fin₀ decodes₀ (fun input => worked input.address)
    capped₀ tried₀ (fun wire challenge table other => offBatch_uniform wire challenge table other)
    offBatch_costs_length (witness₀ I table) I.o.flat wins₀ I.o.registry
    (commitSource (I.o.key₁ 1) fun i =>
      ((level₁ r).shape 1).embed (((level₁ r).shape 1).pack (witness₀ I table) i)).1
  exact ⟨offStep_spec _ _ _ _ ⟨(later, r2, ρ), rest⟩, zero₀⟩

/-- Steps 2 and 3 and the search of level 1: the offloaded root fold, the batching stage of the
two claims of level 1, and the prefix `early₃` with the searched nonce. Each transcript with
`moves₂` has the link `Tier.Offloaded`, and each transcript with `early₃` has the link
`RootLinked` of the batching stage of level 1. -/
theorem reach₁ (noted : I.Noted) (staged : I.o.Staged I.shared Page.read 0)
    (worked : ∀ input, table input none ∈ workZeros (Replay.CodeSlot E) 57)
    (committed : I.o.commit I.first = fun g => (commit (I.o.key g) (I.tables g)).1)
    (valued : I.o.value I.first = fun g => mle (I.o.place I.first g) (lifted E (I.tables g)))
    (live : ∀ g cell, 2 ^ ![30, r.vars, 26] g ≤ cell → I.tables g cell = 0)
    (admitted : Admitted30 I table) :
    OnPath accept (onPrefix table) I.first (early₃ I table) ∧
      (early₃ I table).length = Tier.start first ∧
      ((lastWire I.first (early₃ I table)).nonce : ℕ) < responseTries ∧
      I.o.claim₁ (lastWire I.first (early₃ I table)) =
        Batch.stateClaim I.o.β₁ I.o.openKey₁
          (offState (I.o.key₁ 1) I.o.registry I.o.reference (witness₀ I table)) (points₁ I table)
          (step₃ I table).1 ∧
      admits₁ I (witness₀ I table) (Tier.drawn first (onPrefix table) I.first (early₃ I table)) ∧
      early₁ I table <+: moves₂ I table ∧ moves₂ I table <+: early₃ I table ∧
      (∀ point : Point30, point.first = I.first → moves₂ I table <+: point.rest →
        Tier.Offloaded zeroth I.o.commits I.o.values I.o.places I.o.registry I.o.commit₁ point) ∧
      ∀ point : Point30, point.first = I.first → early₃ I table <+: point.rest →
        Tier.finish zeroth < point.rest.length ∧ RootLinked first (Tier.finish zeroth) I.o.commits
          I.o.values I.o.places ((claimsRoot (Coord := Coord) (Slot := Replay.CodeSlot E)
            (total := total) (Tier.finish zeroth) Page.read I.o.values I.o.places).weights point)
          point := by
  obtain ⟨spec₂, zero₀⟩ := stepped₂ I noted staged worked committed valued live admitted
  obtain ⟨-, fin₁, -, -, -, -, -, -⟩ := fins I staged
  obtain ⟨long₂, longρ, on₂, len₂, -, committed₂, valued₂, placed₂, -, linked₂⟩ := spec₂
  have rooted : Tier.finish zeroth + 1 ≤ total :=
    (show Tier.finish zeroth + 1 ≤ Tier.finish first from
      (Nat.le_add_right _ _).trans_eq (Tier.finish_eq first).symm).trans fin₁
  have points₁' := level₁_points r member
  have fits₀ : ((level₁ r).shape 0).blocks ≤
      2 ^ ((((step₂ I table).2.2.drop 2).drop 7).drop 7).length :=
    (points₁' 0).1.trans_eq (congrArg (2 ^ ·) (by simp only [List.length_drop, longρ]; decide))
  have lengths₀ : ((level₁ r).shape 0).blockLength =
      2 ^ ((((step₂ I table).2.2.drop 2).drop 7).take 7).length :=
    (points₁' 0).2.1.trans (congrArg (2 ^ ·) (by
      simp only [List.length_take, List.length_drop, longρ]; decide))
  have strides₀ : ((level₁ r).opening 0).stride = 2 ^ ((step₂ I table).2.2.take 2).length :=
    (points₁' 0).2.2.1.trans (congrArg (2 ^ ·) (by simp only [List.length_take, longρ]; decide))
  have degrees₀ : (level₁ r).carrierDegree 0 =
      2 ^ (((step₂ I table).2.2.drop 2).take 7).length :=
    (points₁' 0).2.2.2.1.trans (congrArg (2 ^ ·) (by
      simp only [List.length_take, List.length_drop, longρ]; decide))
  have fits₁ : ((level₁ r).shape 1).blocks ≤
      2 ^ ((((step₂ I table).2.1.drop 2).drop 7).drop 11).length :=
    (points₁' 1).1.trans_eq (congrArg (2 ^ ·) (by simp only [List.length_drop, long₂]; decide))
  have lengths₁ : ((level₁ r).shape 1).blockLength =
      2 ^ ((((step₂ I table).2.1.drop 2).drop 7).take 11).length :=
    (points₁' 1).2.1.trans (congrArg (2 ^ ·) (by
      simp only [List.length_take, List.length_drop, long₂]; decide))
  have strides₁ : ((level₁ r).opening 1).stride = 2 ^ ((step₂ I table).2.1.take 2).length :=
    (points₁' 1).2.2.1.trans (congrArg (2 ^ ·) (by simp only [List.length_take, long₂]; decide))
  have degrees₁ : (level₁ r).carrierDegree 1 =
      2 ^ (((step₂ I table).2.1.drop 2).take 7).length :=
    (points₁' 1).2.2.2.1.trans (congrArg (2 ^ ·) (by
      simp only [List.length_take, List.length_drop, long₂]; decide))
  have joined₀ : (step₂ I table).2.2.take 2 ++ (((step₂ I table).2.2.drop 2).take 7 ++
      ((((step₂ I table).2.2.drop 2).drop 7).take 7 ++
        (((step₂ I table).2.2.drop 2).drop 7).drop 7)) = (step₂ I table).2.2 := by
    simp only [List.take_append_drop]
  have joined₁ : (step₂ I table).2.1.take 2 ++ (((step₂ I table).2.1.drop 2).take 7 ++
      ((((step₂ I table).2.1.drop 2).drop 7).take 11 ++
        (((step₂ I table).2.1.drop 2).drop 7).drop 11)) = (step₂ I table).2.1 := by
    simp only [List.take_append_drop]
  have pointsEq : points₁ I table = Batch.pairOf (F := fun g => Point ((level₁ r).opening g) E)
      (Point.ofSegments ((level₁ r).opening 0) ((((step₂ I table).2.2.drop 2).drop 7).drop 7)
        ((((step₂ I table).2.2.drop 2).drop 7).take 7) ((step₂ I table).2.2.take 2)
        (((step₂ I table).2.2.drop 2).take 7))
      (Point.ofSegments ((level₁ r).opening 1) ((((step₂ I table).2.1.drop 2).drop 7).drop 11)
        ((((step₂ I table).2.1.drop 2).drop 7).take 11) ((step₂ I table).2.1.take 2)
        (((step₂ I table).2.1.drop 2).take 7)) := rfl
  obtain ⟨ϑ, w, claimedR, triedR, onR, linkedR⟩ := rootLink (T := first)
    (commit := I.o.commits) (value := I.o.values) (place := I.o.places) noted.carries₁R rfl
    (onPrefix table) (fun input => worked input.address) on₂ len₂ rooted
    (fun ϑ => Batch.stateClaim I.o.β₁ I.o.openKey₁
      (offState (I.o.key₁ 1) I.o.registry I.o.reference (witness₀ I table)) (points₁ I table) ϑ)
    (fun _ => by
      rw [committed₂]
      funext g
      fin_cases g <;> rfl)
    (fun _ => rfl)
    (fun ϑ => by
      show (Batch.stateClaim I.o.β₁ I.o.openKey₁
        (offState (I.o.key₁ 1) I.o.registry I.o.reference (witness₀ I table)) (points₁ I table)
          ϑ).value = _
      rw [pointsEq, stateClaim_offValue (witness := witness₀ I table) noted.registered.opens
        (level₁_bounded r member) fits₀
        lengths₀ strides₀ degrees₀ fits₁ lengths₁ strides₁ degrees₁ (fun cell large =>
          zero₀ cell ((live_cells r member).1.1.trans large)) ϑ, joined₀, joined₁, valued₂]
      simp only [Fin.sum_univ_two, Matrix.cons_val_zero, Matrix.cons_val_one])
    (fun _ g => by
      rw [placed₂, pointsEq]
      fin_cases g
      · exact ⟨_, _, _, _, fits₀, lengths₀, strides₀, degrees₀, rfl, joined₀.symm⟩
      · exact ⟨_, _, _, _, fits₁, lengths₁, strides₁, degrees₁, rfl, joined₁.symm⟩)
  have spec₃ : RootStepped _ _ _ _ _ _ _ _ _ _ _ (step₃ I table) :=
    rootStep_spec _ _ _ _ ⟨(ϑ, w), claimedR, triedR, onR, linkedR⟩
  obtain ⟨claimed₃, -, on₃, linked₃⟩ := spec₃
  have positive : moves₃ I table ≠ [] := by
    unfold moves₃
    simp
  have small : nonce₁ I table < responseTries := by
    unfold nonce₁
    exact firstNonce_lt _
  have len₃ : (moves₃ I table).length = Tier.start first := by
    rw [show moves₃ I table = moves₂ I table ++ _ from rfl, List.length_append,
      List.length_singleton]
    exact congrArg (· + 1) len₂
  have shape₃ : early₃ I table = moves₂ I table ++
      [(answer (onPrefix table) I.first (moves₂ I table),
        { (step₃ I table).2 with nonce := nonceOf (nonce₁ I table) })] :=
    setLastNonce_concat _ _ _
  obtain ⟨⟨admits, -⟩, -⟩ := firstNonce_spec admitted.2.1
  have claimed' : I.o.claim₁ (step₃ I table).2 = Batch.stateClaim I.o.β₁ I.o.openKey₁
      (offState (I.o.key₁ 1) I.o.registry I.o.reference (witness₀ I table)) (points₁ I table)
      (step₃ I table).1 := claimed₃
  have last : lastWire I.first (moves₃ I table) = (step₃ I table).2 := lastWire_concat _ _ _
  have kept : I.o.claim₁ (lastWire I.first (early₃ I table)) =
      I.o.claim₁ (lastWire I.first (moves₃ I table)) :=
    noted.claim₁ _ _ (data_setLastNonce _ positive _)
  refine ⟨on₃.renonce positive _, (setLastNonce_length _ _).trans len₃,
    tried_setLastNonce _ positive small,
    by rw [kept, last]; exact claimed', admits, List.prefix_append _ _,
    by rw [shape₃]; exact List.prefix_append _ _,
    fun point rooted' ⟨rest, shape⟩ => linked₂ point rooted' ⟨rest, shape.symm⟩,
    held_renonce positive _ (fun m point inside => by
      rw [len₃] at inside ⊢
      exact RootLinked.renonce (T := first) (start := Tier.finish zeroth) (read := Page.read)
        (Nat.lt_succ_self _) noted.claim₁ m point inside)
    fun stage rooted' ⟨rest, shape⟩ =>
      linked₃ stage rooted' ⟨rest, shape.symm.trans (List.append_assoc _ _ _)⟩⟩

/-- The checks of level 1, step 4 and the search of level 2: the prefix `early₄` with the searched
nonce, whose last message has the claim `sourceClaim` of level 2 for the table `w₁`, and the link
`Tier.Linked` from level 1 to level 2 on each transcript with it. -/
theorem reach₂ (noted : I.Noted) (staged : I.o.Staged I.shared Page.read 0)
    (worked : ∀ input, table input none ∈ workZeros (Replay.CodeSlot E) 57)
    (committed : I.o.commit I.first = fun g => (commit (I.o.key g) (I.tables g)).1)
    (valued : I.o.value I.first = fun g => mle (I.o.place I.first g) (lifted E (I.tables g)))
    (live : ∀ g cell, 2 ^ ![30, r.vars, 26] g ≤ cell → I.tables g cell = 0)
    (admitted : Admitted30 I table) :
    OnPath accept (onPrefix table) I.first (early₄ I table) ∧
      (early₄ I table).length = Tier.start second ∧
      ((lastWire I.first (early₄ I table)).nonce : ℕ) < responseTries ∧
      I.o.claim₂ (lastWire I.first (early₄ I table)) =
        sourceClaim I.o.β₂ I.o.key₂ I.o.openKey₂
          (fun i => (level₂ r).shape.embed ((level₂ r).shape.pack (witness₁ I table) i))
          (step₄ I table).2 ∧
      admits₂ (witness₁ I table) (Tier.drawn second (onPrefix table) I.first (early₄ I table)) ∧
      early₃ I table <+: early₄ I table ∧
      ∀ point : Point30, point.first = I.first → early₄ I table <+: point.rest →
        Tier.Linked first second I.o.commit₂ point := by
  obtain ⟨on₃, len₃, tried₃, ready₁, admits₁', -⟩ :=
    reach₁ I noted staged worked committed valued live admitted
  obtain ⟨-, fin₁, -, -, -, -, -, -⟩ := fins I staged
  have decoded := staged_decodes I staged
  have sends : Sends (Cell.Sendable E 8 3029804899) E 8 3029804899 := Page.sends (by decide)
  have decodes₁ : ∀ (input : Point30) (b : (level₁ r).Block),
      (decode₁ E r b.1 (onPrefix table input (some (I.o.block₁ b)))).isSome :=
    fun _ b => (decoded _).2.1 b.1
  have capped₁ : Tier.Capped first := by
    dsimp only [Tier.Capped, Tier.pinned, liftBatch]
    exact ⟨foldWorkBits_le _ _, map_workBits_le _⟩
  obtain ⟨zero₁, wins₁⟩ := stateLevel_admitted (claim := I.o.claim₁) (μ := vars₁)
    (cells := And.left (level₁_sized r member)) (base := 16) (digits := quotientDigits)
    (room := And.left (And.right (level₁_sized r member))) (batch := batch₁)
    (rowsFit := And.left (And.right (And.right (level₁_sized r member)))) (block := I.o.block₁)
    (decode := decode₁ E r) (read := Page.read) (mass := mass₁)
    (start := Tier.finish zeroth + 1)
    (c := Tier.drawn first (onPrefix table) I.first (early₃ I table))
    sends (by decide : rangeWidth 16 ≤ 8) (by decide : 4 ≤ 8) (by decide : 0 < 4)
    (fun g => (level₁_openings r member g).1) (fun g => (level₁_openings r member g).2)
    (fun g => (level₁_folds r member g).1) (fun g => (level₁_folds r member g).2)
    (level₁_path r member) (level₁_sized r member).2.2.2.2.1 covers.2.1 covers.2.2
    (offState_opens noted.registered.opens (level₁_bounded r member) (witness₀ I table)) ready₁
    admits₁'
  have point := points r member
  obtain ⟨later, place, rest⟩ := packLink (T := first) (Next := second) (commit' := I.o.commit₂)
    noted.carries₁ on₃ len₃ fin₁ decodes₁ (fun input => worked input.address) capped₁ tried₃
    (fun _ _ table other => foldCheck_bare _ _ _ _ table other) (foldCosts_length E _ _ _ _ _)
    (witness₁ I table) (wins₁.mono fun _ _ _ kept => kept.2) rfl (lifts r member).1.1 I.o.β₂
    point.1.1 point.1.2.1 point.1.2.2.1 point.1.2.2.2.1 point.1.2.2.2.2.1.symm
    fun cell large => zero₁ cell ((live_cells r member).1.2.1.trans large)
  have spec₄ : PackStepped _ _ _ _ _ _ _ _ _ (step₄ I table) :=
    packStep_spec _ _ _ _ ⟨(later, place), rest⟩
  obtain ⟨on₄, len₄, -, claimed₄, linked₄⟩ := spec₄
  have longer : (step₄ I table).1 ≠ [] :=
    ne_nil_of_longer len₄ (by rw [len₃]; exact start_lt_finish first)
  have positive : moves₄ I table ≠ [] := List.append_ne_nil_of_right_ne_nil _ longer
  have small : nonce₂ I table < responseTries := by
    unfold nonce₂
    exact firstNonce_lt _
  have len₄' : (moves₄ I table).length = Tier.start second := len₄
  obtain ⟨⟨admits, -⟩, -⟩ := firstNonce_spec admitted.2.2.1
  have kept : I.o.claim₂ (lastWire I.first (early₄ I table)) =
      I.o.claim₂ (lastWire I.first (moves₄ I table)) :=
    noted.claim₂ _ _ (data_setLastNonce _ positive _)
  refine ⟨on₄.renonce positive _, (setLastNonce_length _ _).trans len₄,
    tried_setLastNonce _ positive small, kept.trans claimed₄, admits, ?_,
    held_renonce positive _ (fun m point _ => by
      rw [len₄']
      exact Tier.Linked.renonce rfl rfl noted.claim₂ noted.commit₂ m point)
    fun stage rooted' ⟨rest, shape⟩ => linked₄ stage rooted' ⟨rest, shape.symm⟩⟩
  rw [show early₄ I table = setLastNonce (early₃ I table ++ (step₄ I table).1) (nonce₂ I table)
    from rfl, setLastNonce_append _ longer]
  exact List.prefix_append _ _

/-- The checks of level 2, step 5 and the search of level 3: the prefix `early₅` with the searched
nonce, whose last message has the claim `sourceClaim` of level 3 for the table `w₂`, and the link
`Tier.Linked` from level 2 to level 3 on each transcript with it. -/
theorem reach₃ (noted : I.Noted) (staged : I.o.Staged I.shared Page.read 0)
    (worked : ∀ input, table input none ∈ workZeros (Replay.CodeSlot E) 57)
    (committed : I.o.commit I.first = fun g => (commit (I.o.key g) (I.tables g)).1)
    (valued : I.o.value I.first = fun g => mle (I.o.place I.first g) (lifted E (I.tables g)))
    (live : ∀ g cell, 2 ^ ![30, r.vars, 26] g ≤ cell → I.tables g cell = 0)
    (admitted : Admitted30 I table) :
    OnPath accept (onPrefix table) I.first (early₅ I table) ∧
      (early₅ I table).length = Tier.start base₃ ∧
      ((lastWire I.first (early₅ I table)).nonce : ℕ) < responseTries ∧
      I.o.claim₃ (lastWire I.first (early₅ I table)) =
        sourceClaim I.o.β₃ I.o.key₃ I.o.openKey₃
          (fun i => (level₃ r).shape.embed ((level₃ r).shape.pack (witness₂ I table) i))
          (step₅ I table).2 ∧
      admits₃ (witness₂ I table) (Tier.drawn base₃ (onPrefix table) I.first (early₅ I table)) ∧
      early₄ I table <+: early₅ I table ∧
      ∀ point : Point30, point.first = I.first → early₅ I table <+: point.rest →
        Tier.Linked second third I.o.commit₃ point := by
  obtain ⟨on₄, len₄, tried₄, ready₂, admits₂', -⟩ :=
    reach₂ I noted staged worked committed valued live admitted
  obtain ⟨-, -, fin₂, -, -, -, -, -⟩ := fins I staged
  have decoded := staged_decodes I staged
  have sends : Sends (Cell.Sendable E 8 3029804899) E 8 3029804899 := Page.sends (by decide)
  have decodes₂ : ∀ (input : Point30) (i : Fin (level₂ r).shape.blocks),
      (code₂ (onPrefix table input (some (I.o.block₂ i)))).isSome :=
    fun _ _ => (decoded _).2.2.1
  have capped₂ : Tier.Capped second := by
    dsimp only [Tier.Capped, liftFold]
    exact ⟨foldWorkBits_le _ _, map_workBits_le _⟩
  have lift := lifts r member
  obtain ⟨zero₂, wins₂⟩ := liftLevel_admitted (claim := I.o.claim₂)
    (μ := Common.Level.vars (level₂ r)) (cells := And.left (level₂_sized r member))
    (digits := quotientDigits) (room := And.left (And.right (level₂_sized r member)))
    (batch := Common.Level.batch (level₂ r))
    (rowsFit := And.left (And.right (And.right (level₂_sized r member)))) (block := I.o.block₂)
    (decode := code₂) (read := Page.read) (weight := 51) (start := Tier.finish first)
    (c := Tier.drawn second (onPrefix table) I.first (early₄ I table)) sends
    (by decide : rangeWidth 16 ≤ 8) (by decide : 4 ≤ 8) (by decide : 0 < 4) lift.1.1 lift.1.2.1
    lift.1.2.2.1 lift.1.2.2.2 covers.2.1 covers.2.2 ready₂ admits₂'
  have point := points r member
  obtain ⟨later, place, rest⟩ := packLink (T := second) (Next := third) (commit' := I.o.commit₃)
    noted.carries₂ on₄ len₄ fin₂ decodes₂ (fun input => worked input.address) capped₂ tried₄
    (fun _ _ table other => foldCheck_bare _ _ _ _ table other) (foldCosts_length E _ _ _ _ _)
    (witness₂ I table) (wins₂.mono fun _ _ _ kept => kept.2) rfl lift.2.1 I.o.β₃
    point.2.1.1 point.2.1.2.1 point.2.1.2.2.1 point.2.1.2.2.2 point.1.2.2.2.2.2.symm
    fun cell large => zero₂ cell ((live_cells r member).1.2.2.trans large)
  have spec₅ : PackStepped _ _ _ _ _ _ _ _ _ (step₅ I table) :=
    packStep_spec _ _ _ _ ⟨(later, place), rest⟩
  obtain ⟨on₅, len₅, -, claimed₅, linked₅⟩ := spec₅
  have longer : (step₅ I table).1 ≠ [] :=
    ne_nil_of_longer len₅ (by rw [len₄]; exact start_lt_finish second)
  have positive : moves₅ I table ≠ [] := List.append_ne_nil_of_right_ne_nil _ longer
  have small : nonce₃ I table < responseTries := by
    unfold nonce₃
    exact firstNonce_lt _
  have len₅' : (moves₅ I table).length = Tier.start third := len₅
  obtain ⟨⟨admits, -⟩, -⟩ := firstNonce_spec admitted.2.2.2.1
  have kept : I.o.claim₃ (lastWire I.first (early₅ I table)) =
      I.o.claim₃ (lastWire I.first (moves₅ I table)) :=
    noted.claim₃ _ _ (data_setLastNonce _ positive _)
  refine ⟨on₅.renonce positive _, (setLastNonce_length _ _).trans len₅,
    tried_setLastNonce _ positive small, kept.trans claimed₅, admits, ?_,
    held_renonce positive _ (fun m point _ => by
      rw [len₅']
      exact Tier.Linked.renonce rfl rfl noted.claim₃ noted.commit₃ m point)
    fun stage rooted' ⟨rest, shape⟩ => linked₅ stage rooted' ⟨rest, shape.symm⟩⟩
  rw [show early₅ I table = setLastNonce (early₄ I table ++ (step₅ I table).1) (nonce₃ I table)
    from rfl, setLastNonce_append _ longer]
  exact List.prefix_append _ _

/-- The checks of level 3, step 6 and the search of level 4: the prefix `early₆` with the searched
nonce, whose last message has the claim `honestTraceClaim` of level 4 for the packed polynomial of
`w₃`, and the link `Tier.TraceLinked` from level 3 to level 4 on each transcript with it. -/
theorem reach₄ (noted : I.Noted) (staged : I.o.Staged I.shared Page.read 0)
    (worked : ∀ input, table input none ∈ workZeros (Replay.CodeSlot E) 57)
    (committed : I.o.commit I.first = fun g => (commit (I.o.key g) (I.tables g)).1)
    (valued : I.o.value I.first = fun g => mle (I.o.place I.first g) (lifted E (I.tables g)))
    (live : ∀ g cell, 2 ^ ![30, r.vars, 26] g ≤ cell → I.tables g cell = 0)
    (admitted : Admitted30 I table) :
    OnPath accept (onPrefix table) I.first (early₆ I table) ∧
      (early₆ I table).length = Tier.start base₄ ∧
      ((lastWire I.first (early₆ I table)).nonce : ℕ) < responseTries ∧
      I.o.claim₄ (lastWire I.first (early₆ I table)) =
        honestTraceClaim (And.left quarters) I.o.key₄ I.o.openKey₄ (packed (witness₃ I table))
          (step₆ I table).2.1 (step₆ I table).2.2.1 (step₆ I table).2.2.2.1
          (step₆ I table).2.2.2.2 ∧
      (step₆ I table).2.2.2.1.length = 6 ∧ (step₆ I table).2.2.1.length = 9 ∧
      3 ≤ (step₆ I table).2.1.length ∧
      (∀ cell, level₄.shape.blocks * (level₄.shape.blockLength * (2 * 32)) ≤ cell →
        (packed (witness₃ I table) cell : E) = 0) ∧
      admits₄ (E := E) (witness₃ I table)
        (Tier.drawn base₄ (onPrefix table) I.first (early₆ I table)) ∧
      early₅ I table <+: early₆ I table ∧
      ∀ point : Point30, point.first = I.first → early₆ I table <+: point.rest →
        Tier.TraceLinked third fourth (And.left quarters) I.o.commit₄ point := by
  obtain ⟨on₅, len₅, tried₅, ready₃, admits₃', -⟩ :=
    reach₃ I noted staged worked committed valued live admitted
  obtain ⟨-, -, -, fin₃, -, -, -, -⟩ := fins I staged
  have decoded := staged_decodes I staged
  have sends : Sends (Cell.Sendable E 8 3029804899) E 8 3029804899 := Page.sends (by decide)
  have decodes₃ : ∀ (input : Point30) (i : Fin (level₃ r).shape.blocks),
      (code₃ (onPrefix table input (some (I.o.block₃ i)))).isSome :=
    fun _ _ => (decoded _).2.2.2.1
  have capped₃ : Tier.Capped base₃ := by
    dsimp only [Tier.Capped, liftFold]
    exact ⟨foldWorkBits_le _ _, map_workBits_le _⟩
  have lift := lifts r member
  have link := links r member
  obtain ⟨zero₃, wins₃⟩ := liftLevel_admitted (claim := I.o.claim₃)
    (μ := Common.Level.vars (level₃ r)) (cells := And.left (level₃_sized r member))
    (digits := quotientDigits) (room := And.left (And.right (level₃_sized r member)))
    (batch := Common.Level.batch (level₃ r))
    (rowsFit := And.left (And.right (And.right (level₃_sized r member)))) (block := I.o.block₃)
    (decode := code₃) (read := Page.read) (weight := 51) (start := Tier.finish second)
    (c := Tier.drawn base₃ (onPrefix table) I.first (early₅ I table)) sends
    (by decide : rangeWidth 16 ≤ 8) (by decide : 4 ≤ 8) (by decide : 0 < 4) lift.2.1 lift.2.2.1
    lift.2.2.2.1 lift.2.2.2.2 covers.2.1 covers.2.2 ready₃ admits₃'
  obtain ⟨later, blockSeg, positionSeg, packSeg, θ, rest⟩ := traceLink (B := base₃)
    (ν := Common.Level.tail (level₃ r)) (Next := fourth) (commit' := I.o.commit₄) noted.carries₃
    sends (by decide : 3 ≤ 8) on₅ len₅ fin₃ decodes₃ (fun input => worked input.address) capped₃
    tried₅ (fun _ _ table other => foldCheck_bare _ _ _ _ table other)
    (foldCosts_length E _ _ _ _ _) (by decide : 1 < 4) (witness₃ I table)
    (wins₃.mono fun _ _ _ kept =>
      ⟨kept.1, kept.2.imp fun _ both => ⟨both.1.trans link.1.1, both.2⟩⟩)
    rfl quarters.1 I.o.key₄ I.o.openKey₄ source₄.pack source₄.length source₄.blocks link.2.1.1
  have spec₆ : TraceStepped _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ (step₆ I table) :=
    traceStep_spec _ _ _ _ ⟨(later, blockSeg, positionSeg, packSeg, θ), rest⟩
  obtain ⟨packs₆, positions₆, blocks₆, on₆, len₆, -, claimed₆, linked₆⟩ := spec₆
  have longer : (step₆ I table).1 ≠ [] :=
    ne_nil_of_longer len₆ (by rw [len₅]; exact start_lt_finish third)
  have positive : moves₆ I table ≠ [] := List.append_ne_nil_of_right_ne_nil _ longer
  have small : nonce₄ I table < responseTries := by
    unfold nonce₄
    exact firstNonce_lt _
  have len₆' : (moves₆ I table).length = Tier.start fourth := len₆
  obtain ⟨⟨admits, -⟩, -⟩ := firstNonce_spec admitted.2.2.2.2.1
  have kept : I.o.claim₄ (lastWire I.first (early₆ I table)) =
      I.o.claim₄ (lastWire I.first (moves₆ I table)) :=
    noted.claim₄ _ _ (data_setLastNonce _ positive _)
  refine ⟨on₆.renonce positive _, (setLastNonce_length _ _).trans len₆,
    tried_setLastNonce _ positive small, kept.trans claimed₆, packs₆, positions₆, blocks₆,
    fun cell large => packed_of_le (E := E) (w := witness₃ I table) zero₃
      (link.2.2.1.trans (Nat.mul_le_mul_left 2 large)), admits, ?_,
    held_renonce positive _ (fun m point _ => by
      rw [len₆']
      exact Tier.TraceLinked.renonce rfl rfl noted.claim₄ noted.commit₄ m point)
    fun stage rooted' ⟨rest, shape⟩ => linked₆ stage rooted' ⟨rest, shape.symm⟩⟩
  rw [show early₆ I table = setLastNonce (early₅ I table ++ (step₆ I table).1) (nonce₄ I table)
    from rfl, setLastNonce_append _ longer]
  exact List.prefix_append _ _

/-- The checks of level 4 and step 7: the messages of `step₇` have the conclusion of `traceLink`,
and the packed polynomial of `w₄` is 0 after the live blocks of level 5. -/
theorem stepped₅ (noted : I.Noted) (staged : I.o.Staged I.shared Page.read 0)
    (worked : ∀ input, table input none ∈ workZeros (Replay.CodeSlot E) 57)
    (committed : I.o.commit I.first = fun g => (commit (I.o.key g) (I.tables g)).1)
    (valued : I.o.value I.first = fun g => mle (I.o.place I.first g) (lifted E (I.tables g)))
    (live : ∀ g cell, 2 ^ ![30, r.vars, 26] g ≤ cell → I.tables g cell = 0)
    (admitted : Admitted30 I table) :
    TraceStepped accept (onPrefix table) I.first (early₆ I table) base₄ level₄.tail fifth
      I.o.commit₅ (And.left (And.right quarters)) I.o.key₅ I.o.openKey₅ 5 9 3 (witness₄ I table)
      (step₇ I table) ∧
    ∀ cell, level₅.shape.blocks * (level₅.shape.blockLength * (2 * 16)) ≤ cell →
      (packed (witness₄ I table) cell : E) = 0 := by
  obtain ⟨on₆, len₆, tried₆, ready₄, packs₆, positions₆, blocks₆, live₄, admits₄', -⟩ :=
    reach₄ I noted staged worked committed valued live admitted
  obtain ⟨-, -, -, -, fin₄, -, -, -⟩ := fins I staged
  have decoded := staged_decodes I staged
  have sends : Sends (Cell.Sendable E 8 3029804899) E 8 3029804899 := Page.sends (by decide)
  have decodes₄ : ∀ (input : Point30) (i : Fin level₄.shape.blocks),
      (code₄ (onPrefix table input (some (I.o.block₄ i)))).isSome :=
    fun _ _ => (decoded _).2.2.2.2.1
  have capped₄ : Tier.Capped base₄ := by
    dsimp only [Tier.Capped, committedTrace]
    exact ⟨foldWorkBits_le _ _, map_workBits_le _⟩
  have link := links r member
  obtain ⟨zero₄, wins₄⟩ := traceLevel_admitted (B := base₄) (admissible := fun _ => True)
    (ν := level₄.tail)
    (fun _ _ _ satisfies _ => (committedTrace_winsAt sends fold₄.range (by decide : 4 ≤ 8)
      fold₄.two fold₄.small (by decide : 0 < 4) satisfies).mono fun _ _ _ kept =>
        ⟨kept.1, kept.2.imp fun _ both => ⟨both.1.trans link.1.2.1, both.2⟩⟩)
    quarters.1 source₄.shape source₄.unit fold₄.radix fold₄.certified fold₄.path fold₄.wide
    (source₄.blocks.trans (Nat.pow_le_pow_right (by decide) blocks₆))
    (source₄.length.trans (congrArg (2 ^ ·) positions₆.symm))
    (source₄.pack.trans (congrArg (2 ^ ·) packs₆.symm)) live₄ ready₄
    (c := Tier.drawn base₄ (onPrefix table) I.first (early₆ I table)) admits₄' trivial
  obtain ⟨later, blockSeg, positionSeg, packSeg, θ, rest⟩ := traceLink (B := base₄)
    (ν := level₄.tail) (Next := fifth) (commit' := I.o.commit₅) noted.carries₄ sends
    (by decide : 3 ≤ 8) on₆ len₆ fin₄ decodes₄ (fun input => worked input.address) capped₄ tried₆
    (fun wire challenge table other => committedTrace_uniform wire challenge table other)
    (foldCosts_length E _ _ _ _ _) (by decide : 1 < 4) (witness₄ I table) wins₄ rfl
    quarters.2.1 I.o.key₅ I.o.openKey₅ source₅.pack source₅.length source₅.blocks link.2.1.2.1
  have found : ∃ x, TraceStepped accept (onPrefix table) I.first (early₆ I table) base₄
      level₄.tail fifth I.o.commit₅ (And.left (And.right quarters)) I.o.key₅ I.o.openKey₅
      5 9 3 (witness₄ I table) x := by
    refine ⟨(later, blockSeg, positionSeg, packSeg, θ), ?_⟩
    unfold TraceStepped
    dsimp only
    exact rest
  exact ⟨traceStep_spec _ _ _ _ found, fun cell large =>
    packed_of_le (E := E) (w := witness₄ I table) zero₄
      (link.2.2.2.1.trans (Nat.mul_le_mul_left 2 large))⟩

theorem small₅ : nonce₅ I table < responseTries := firstNonce_lt _

theorem admitted₅ (admitted : Admitted30 I table) : admits₅ (E := E) (r := r) (witness₄ I table)
    (Tier.drawn base₅ (onPrefix table) I.first (early₇ I table)) :=
  (firstNonce_spec admitted.2.2.2.2.2.1).1.1

/-- The search of level 5: the prefix `early₇` with the searched nonce is on the path, its last
message has the claim `honestTraceClaim` of level 5 for the packed polynomial of `w₄` and a nonce
below `responseTries`, and the response is admitted at the fold challenges after it. -/
theorem reach₅ (noted : I.Noted) (staged : I.o.Staged I.shared Page.read 0)
    (worked : ∀ input, table input none ∈ workZeros (Replay.CodeSlot E) 57)
    (committed : I.o.commit I.first = fun g => (commit (I.o.key g) (I.tables g)).1)
    (valued : I.o.value I.first = fun g => mle (I.o.place I.first g) (lifted E (I.tables g)))
    (live : ∀ g cell, 2 ^ ![30, r.vars, 26] g ≤ cell → I.tables g cell = 0)
    (admitted : Admitted30 I table) :
    OnPath accept (onPrefix table) I.first (early₇ I table) ∧
      (early₇ I table).length = Tier.start base₅ ∧
      ((lastWire I.first (early₇ I table)).nonce : ℕ) < responseTries ∧
      I.o.claim₅ (lastWire I.first (early₇ I table)) =
        honestTraceClaim (And.left (And.right quarters)) I.o.key₅ I.o.openKey₅
          (packed (witness₄ I table)) (step₇ I table).2.1 (step₇ I table).2.2.1
          (step₇ I table).2.2.2.1 (step₇ I table).2.2.2.2 ∧
      (step₇ I table).2.2.2.1.length = 5 ∧ (step₇ I table).2.2.1.length = 9 ∧
      3 ≤ (step₇ I table).2.1.length ∧
      (∀ cell, level₅.shape.blocks * (level₅.shape.blockLength * (2 * 16)) ≤ cell →
        (packed (witness₄ I table) cell : E) = 0) ∧
      admits₅ (E := E) (r := r) (witness₄ I table)
        (Tier.drawn base₅ (onPrefix table) I.first (early₇ I table)) ∧
      early₆ I table <+: early₇ I table := by
  obtain ⟨-, len₆, -⟩ := reach₄ I noted staged worked committed valued live admitted
  obtain ⟨spec₇, live₅⟩ := stepped₅ I noted staged worked committed valued live admitted
  obtain ⟨packs₇, positions₇, blocks₇, on₇, len₇, -, claimed₇, -⟩ := spec₇
  have longer : (step₇ I table).1 ≠ [] :=
    ne_nil_of_longer len₇ (by rw [len₆]; exact start_lt_finish fourth)
  have positive : moves₇ I table ≠ [] := List.append_ne_nil_of_right_ne_nil _ longer
  have kept : I.o.claim₅ (lastWire I.first (early₇ I table)) =
      I.o.claim₅ (lastWire I.first (moves₇ I table)) :=
    noted.claim₅ _ _ (data_setLastNonce _ positive _)
  have grown : early₆ I table <+: early₇ I table := by
    rw [show early₇ I table = setLastNonce (early₆ I table ++ (step₇ I table).1) (nonce₅ I table)
      from rfl, setLastNonce_append _ longer]
    exact List.prefix_append _ _
  have tried : ((lastWire I.first (early₇ I table)).nonce : ℕ) < responseTries := by
    rw [show early₇ I table = setLastNonce (moves₇ I table) (nonce₅ I table) from rfl,
      lastWire_setLastNonce _ positive]
    dsimp only
    rw [nonceOf_val (small₅ I)]
    exact small₅ I
  exact ⟨on₇.renonce positive _, (setLastNonce_length _ _).trans len₇, tried, kept.trans claimed₇,
    packs₇, positions₇, blocks₇, live₅, admitted₅ I admitted, grown⟩

/-- The link `Tier.TraceLinked` from level 4 to level 5 on each transcript with `early₇`. -/
theorem linked₅ (noted : I.Noted) (staged : I.o.Staged I.shared Page.read 0)
    (worked : ∀ input, table input none ∈ workZeros (Replay.CodeSlot E) 57)
    (committed : I.o.commit I.first = fun g => (commit (I.o.key g) (I.tables g)).1)
    (valued : I.o.value I.first = fun g => mle (I.o.place I.first g) (lifted E (I.tables g)))
    (live : ∀ g cell, 2 ^ ![30, r.vars, 26] g ≤ cell → I.tables g cell = 0)
    (admitted : Admitted30 I table) :
    ∀ point : Point30, point.first = I.first → early₇ I table <+: point.rest →
      Tier.TraceLinked fourth fifth (And.left (And.right quarters)) I.o.commit₅ point := by
  obtain ⟨-, len₆, -⟩ := reach₄ I noted staged worked committed valued live admitted
  obtain ⟨spec₇, -⟩ := stepped₅ I noted staged worked committed valued live admitted
  obtain ⟨-, -, -, -, len₇, -, -, linked₇⟩ := spec₇
  have longer : (step₇ I table).1 ≠ [] :=
    ne_nil_of_longer len₇ (by rw [len₆]; exact start_lt_finish fourth)
  have positive : moves₇ I table ≠ [] := List.append_ne_nil_of_right_ne_nil _ longer
  have len₇' : (moves₇ I table).length = Tier.start fifth := len₇
  exact held_renonce positive (nonce₅ I table) (fun m point _ => by
      rw [len₇']
      exact Tier.TraceLinked.renonce rfl rfl noted.claim₅ noted.commit₅ m point)
    fun stage rooted' ⟨rest, shape⟩ => linked₇ stage rooted' ⟨rest, shape.symm⟩

/-- The checks of level 5 and step 8: the messages of `step₈` have the conclusion of `traceLink`,
and the packed polynomial of `w₅` is 0 after the live blocks of level 6. -/
theorem stepped₆ (noted : I.Noted) (staged : I.o.Staged I.shared Page.read 0)
    (worked : ∀ input, table input none ∈ workZeros (Replay.CodeSlot E) 57)
    (committed : I.o.commit I.first = fun g => (commit (I.o.key g) (I.tables g)).1)
    (valued : I.o.value I.first = fun g => mle (I.o.place I.first g) (lifted E (I.tables g)))
    (live : ∀ g cell, 2 ^ ![30, r.vars, 26] g ≤ cell → I.tables g cell = 0)
    (admitted : Admitted30 I table) :
    TraceStepped accept (onPrefix table) I.first (early₇ I table) base₅ level₅.tail sixth
      I.o.commit₆ (And.left (And.right (And.right quarters))) I.o.key₆ I.o.openKey₆ 5 8 3
      (witness₅ I table) (step₈ I table) ∧
    ∀ cell, level₆.shape.blocks * (level₆.shape.blockLength * (2 * 16)) ≤ cell →
      (packed (witness₅ I table) cell : E) = 0 := by
  obtain ⟨on₇, len₇, tried₇, ready₅, packs₇, positions₇, blocks₇, live₅, admits₅', -⟩ :=
    reach₅ I noted staged worked committed valued live admitted
  obtain ⟨-, -, -, -, -, fin₅, -, -⟩ := fins I staged
  have decoded := staged_decodes I staged
  have sends : Sends (Cell.Sendable E 8 3029804899) E 8 3029804899 := Page.sends (by decide)
  have decodes₅ : ∀ (input : Point30) (i : Fin level₅.shape.blocks),
      (code₅ (onPrefix table input (some (I.o.block₅ i)))).isSome :=
    fun _ _ => (decoded _).2.2.2.2.2.1
  have capped₅ : Tier.Capped base₅ := by
    dsimp only [Tier.Capped, committedTraceSq]
    exact ⟨foldWorkBits_le _ _, map_workBits_le _⟩
  have link := links r member
  obtain ⟨zero₅, wins₅⟩ := traceLevel_admitted (B := base₅)
    (admissible := fun z => vecNormSq z ≤ (norm₅ r).limit) (ν := level₅.tail)
    (fun _ _ _ satisfies short => (committedTraceSq_winsAt sends
      (by decide : rangeWidthSq level₅.shape.certifiedBase ≤ 8) (by decide : 4 ≤ 8) fold₅.two
      fold₅.small (by decide : 0 < 4) (norms_sized r member (level₅, (norm₅ r))
        (List.mem_cons_self ..)).1 satisfies short (Key30.capped r member).1).mono
      fun _ _ _ kept => ⟨kept.1, kept.2.imp fun _ both => ⟨both.1.trans link.1.2.2.1, both.2⟩⟩)
    quarters.2.1 source₅.shape source₅.unit fold₅.radix fold₅.certified fold₅.path fold₅.wide
    (source₅.blocks.trans (Nat.pow_le_pow_right (by decide) blocks₇))
    (source₅.length.trans (congrArg (2 ^ ·) positions₇.symm))
    (source₅.pack.trans (congrArg (2 ^ ·) packs₇.symm)) live₅ ready₅
    (c := Tier.drawn base₅ (onPrefix table) I.first (early₇ I table)) admits₅'.1 admits₅'.2
  obtain ⟨later, blockSeg, positionSeg, packSeg, θ, rest⟩ := traceLink (B := base₅)
    (ν := level₅.tail) (Next := sixth) (commit' := I.o.commit₆) noted.carries₅ sends
    (by decide : 3 ≤ 8) on₇ len₇ fin₅ decodes₅ (fun input => worked input.address) capped₅
    (by rw [show Tier.read base₅ = Page.read from rfl, Page.read_nonce]; exact tried₇)
    (fun wire challenge table other => committedTraceSq_uniform wire challenge table other)
    committedTraceSq_costs_length (by decide : 1 < 4) (witness₅ I table) wins₅ rfl
    quarters.2.2.1 I.o.key₆ I.o.openKey₆ source₆.pack source₆.length source₆.blocks
    link.2.1.2.2.1
  have found : ∃ x, TraceStepped accept (onPrefix table) I.first (early₇ I table) base₅
      level₅.tail sixth I.o.commit₆ (And.left (And.right (And.right quarters))) I.o.key₆
      I.o.openKey₆ 5 8 3 (witness₅ I table) x := by
    refine ⟨(later, blockSeg, positionSeg, packSeg, θ), ?_⟩
    unfold TraceStepped
    dsimp only
    exact rest
  exact ⟨traceStep_spec _ _ _ _ found, fun cell large =>
    packed_of_le (E := E) (w := witness₅ I table) zero₅
      (link.2.2.2.2.1.trans (Nat.mul_le_mul_left 2 large))⟩

theorem small₆ : nonce₆ I table < responseTries := firstNonce_lt _

theorem admitted₆ (admitted : Admitted30 I table) : admits₆ (E := E) (witness₅ I table)
    (Tier.drawn base₆ (onPrefix table) I.first (early₈ I table)) :=
  (firstNonce_spec admitted.2.2.2.2.2.2.1).1.1

/-- The search of level 6: the prefix `early₈` with the searched nonce is on the path, its last
message has the claim `honestTraceClaim` of level 6 for the packed polynomial of `w₅` and a nonce
below `responseTries`, and the response is admitted at the fold challenges after it. -/
theorem reach₆ (noted : I.Noted) (staged : I.o.Staged I.shared Page.read 0)
    (worked : ∀ input, table input none ∈ workZeros (Replay.CodeSlot E) 57)
    (committed : I.o.commit I.first = fun g => (commit (I.o.key g) (I.tables g)).1)
    (valued : I.o.value I.first = fun g => mle (I.o.place I.first g) (lifted E (I.tables g)))
    (live : ∀ g cell, 2 ^ ![30, r.vars, 26] g ≤ cell → I.tables g cell = 0)
    (admitted : Admitted30 I table) :
    OnPath accept (onPrefix table) I.first (early₈ I table) ∧
      (early₈ I table).length = Tier.start base₆ ∧
      ((lastWire I.first (early₈ I table)).nonce : ℕ) < responseTries ∧
      I.o.claim₆ (lastWire I.first (early₈ I table)) =
        honestTraceClaim (And.left (And.right (And.right quarters))) I.o.key₆ I.o.openKey₆
          (packed (witness₅ I table)) (step₈ I table).2.1 (step₈ I table).2.2.1
          (step₈ I table).2.2.2.1 (step₈ I table).2.2.2.2 ∧
      (step₈ I table).2.2.2.1.length = 5 ∧ (step₈ I table).2.2.1.length = 8 ∧
      3 ≤ (step₈ I table).2.1.length ∧
      (∀ cell, level₆.shape.blocks * (level₆.shape.blockLength * (2 * 16)) ≤ cell →
        (packed (witness₅ I table) cell : E) = 0) ∧
      admits₆ (E := E) (witness₅ I table)
        (Tier.drawn base₆ (onPrefix table) I.first (early₈ I table)) ∧
      early₇ I table <+: early₈ I table := by
  obtain ⟨-, len₇, -⟩ := reach₅ I noted staged worked committed valued live admitted
  obtain ⟨spec₈, live₆⟩ := stepped₆ I noted staged worked committed valued live admitted
  obtain ⟨packs₈, positions₈, blocks₈, on₈, len₈, -, claimed₈, -⟩ := spec₈
  have longer : (step₈ I table).1 ≠ [] :=
    ne_nil_of_longer len₈ (by rw [len₇]; exact start_lt_finish fifth)
  have positive : moves₈ I table ≠ [] := List.append_ne_nil_of_right_ne_nil _ longer
  have kept : I.o.claim₆ (lastWire I.first (early₈ I table)) =
      I.o.claim₆ (lastWire I.first (moves₈ I table)) :=
    noted.claim₆ _ _ (data_setLastNonce _ positive _)
  have grown : early₇ I table <+: early₈ I table := by
    rw [show early₈ I table = setLastNonce (early₇ I table ++ (step₈ I table).1) (nonce₆ I table)
      from rfl, setLastNonce_append _ longer]
    exact List.prefix_append _ _
  have tried : ((lastWire I.first (early₈ I table)).nonce : ℕ) < responseTries := by
    rw [show early₈ I table = setLastNonce (moves₈ I table) (nonce₆ I table) from rfl,
      lastWire_setLastNonce _ positive]
    dsimp only
    rw [nonceOf_val (small₆ I)]
    exact small₆ I
  exact ⟨on₈.renonce positive _, (setLastNonce_length _ _).trans len₈, tried, kept.trans claimed₈,
    packs₈, positions₈, blocks₈, live₆, admitted₆ I admitted, grown⟩

/-- The link `Tier.TraceLinked` from level 5 to level 6 on each transcript with `early₈`. -/
theorem linked₆ (noted : I.Noted) (staged : I.o.Staged I.shared Page.read 0)
    (worked : ∀ input, table input none ∈ workZeros (Replay.CodeSlot E) 57)
    (committed : I.o.commit I.first = fun g => (commit (I.o.key g) (I.tables g)).1)
    (valued : I.o.value I.first = fun g => mle (I.o.place I.first g) (lifted E (I.tables g)))
    (live : ∀ g cell, 2 ^ ![30, r.vars, 26] g ≤ cell → I.tables g cell = 0)
    (admitted : Admitted30 I table) :
    ∀ point : Point30, point.first = I.first → early₈ I table <+: point.rest →
      Tier.TraceLinked fifth sixth (And.left (And.right (And.right quarters))) I.o.commit₆
        point := by
  obtain ⟨-, len₇, -⟩ := reach₅ I noted staged worked committed valued live admitted
  obtain ⟨spec₈, -⟩ := stepped₆ I noted staged worked committed valued live admitted
  obtain ⟨-, -, -, -, len₈, -, -, linked₈⟩ := spec₈
  have longer : (step₈ I table).1 ≠ [] :=
    ne_nil_of_longer len₈ (by rw [len₇]; exact start_lt_finish fifth)
  have positive : moves₈ I table ≠ [] := List.append_ne_nil_of_right_ne_nil _ longer
  have len₈' : (moves₈ I table).length = Tier.start sixth := len₈
  exact held_renonce positive (nonce₆ I table) (fun m point _ => by
      rw [len₈']
      exact Tier.TraceLinked.renonce rfl rfl noted.claim₆ noted.commit₆ m point)
    fun stage rooted' ⟨rest, shape⟩ => linked₈ stage rooted' ⟨rest, shape.symm⟩

/-- The checks of level 6 and step 9: the messages of `step₉` have the conclusion of
`terminalLink`, and the packed polynomial of `w₆` is 0 after the live blocks of the terminal. -/
theorem steppedL (noted : I.Noted) (staged : I.o.Staged I.shared Page.read 0)
    (worked : ∀ input, table input none ∈ workZeros (Replay.CodeSlot E) 57)
    (committed : I.o.commit I.first = fun g => (commit (I.o.key g) (I.tables g)).1)
    (valued : I.o.value I.first = fun g => mle (I.o.place I.first g) (lifted E (I.tables g)))
    (live : ∀ g cell, 2 ^ ![30, r.vars, 26] g ≤ cell → I.tables g cell = 0)
    (admitted : Admitted30 I table) :
    TerminalStepped accept (onPrefix table) I.first (early₈ I table) base₆ level₆.tail
      I.o.terminal I.o.stateOf (Note.statement ∘ Page.data) (Note.partials ∘ Page.data)
      quarterL 5 8 3 (witness₆ I table) (step₉ I table) ∧
    ∀ cell, terminal.blocks * (terminal.blockLength * (2 * 16)) ≤ cell →
      (packed (witness₆ I table) cell : E) = 0 := by
  obtain ⟨on₈, len₈, tried₈, ready₆, packs₈, positions₈, blocks₈, live₆, admits₆', -⟩ :=
    reach₆ I noted staged worked committed valued live admitted
  obtain ⟨-, -, -, -, -, -, next, inside⟩ := fins I staged
  have decoded := staged_decodes I staged
  have sends : Sends (Cell.Sendable E 8 3029804899) E 8 3029804899 := Page.sends (by decide)
  have decodes₆ : ∀ (input : Point30) (i : Fin level₆.shape.blocks),
      (code₆ (onPrefix table input (some (I.o.block₆ i)))).isSome :=
    fun _ _ => (decoded _).2.2.2.2.2.2.1
  have capped₆ : Tier.Capped base₆ := by
    dsimp only [Tier.Capped, committedTraceSq]
    exact ⟨foldWorkBits_le _ _, map_workBits_le _⟩
  have link := links r member
  obtain ⟨zero₆, wins₆⟩ := traceLevel_admitted (B := base₆)
    (admissible := fun z => vecNormSq z ≤ norm₆.limit) (ν := level₆.tail)
    (fun _ _ _ satisfies short => (committedTraceSq_winsAt sends
      (by decide : rangeWidthSq level₆.shape.certifiedBase ≤ 8) (by decide : 4 ≤ 8) fold₆.two
      fold₆.small (by decide : 0 < 4) (norms_sized r member (level₆, norm₆)
        (List.mem_cons_of_mem _ (List.mem_cons_self ..))).1 satisfies short
      (by decide : norm₆.limit ≤ 3029804899)).mono
      fun _ _ _ kept => ⟨kept.1, kept.2.imp fun _ both => ⟨both.1.trans link.1.2.2.2, both.2⟩⟩)
    quarters.2.2.1 source₆.shape source₆.unit fold₆.radix fold₆.certified fold₆.path fold₆.wide
    (source₆.blocks.trans (Nat.pow_le_pow_right (by decide) blocks₈))
    (source₆.length.trans (congrArg (2 ^ ·) positions₈.symm))
    (source₆.pack.trans (congrArg (2 ^ ·) packs₈.symm)) live₆ ready₆
    (c := Tier.drawn base₆ (onPrefix table) I.first (early₈ I table)) admits₆'.1 admits₆'.2
  obtain ⟨later, blockSeg, positionSeg, packSeg, θ, rest⟩ := terminalLink (B := base₆)
    (ν := level₆.tail) (L := I.o.terminal) (stateOf := I.o.stateOf)
    (statementOf := Note.statement ∘ Page.data) (partialsOf := Note.partials ∘ Page.data)
    noted.carries₆ sends (by decide : 3 ≤ 8) on₈ len₈ (next.symm.le.trans inside.le) decodes₆
    (fun input => worked input.address) capped₆
    (by rw [show Tier.read base₆ = Page.read from rfl, Page.read_nonce]; exact tried₈)
    (fun wire challenge table other => committedTraceSq_uniform wire challenge table other)
    committedTraceSq_costs_length (by decide : 1 < 4) (witness₆ I table) wins₆ next noted.reads
    quarters.2.2.2 sourceTerm.pack sourceTerm.length sourceTerm.blocks link.2.1.2.2.2
  have found : ∃ x, TerminalStepped accept (onPrefix table) I.first (early₈ I table) base₆
      level₆.tail I.o.terminal I.o.stateOf (Note.statement ∘ Page.data)
      (Note.partials ∘ Page.data) quarterL 5 8 3
      (witness₆ I table) x := by
    refine ⟨(later, blockSeg, positionSeg, packSeg, θ), ?_⟩
    unfold TerminalStepped
    dsimp only
    exact rest
  exact ⟨terminalStep_spec _ _ _ _ found, fun cell large =>
    packed_of_le (E := E) (w := witness₆ I table) zero₆
      (link.2.2.2.2.2.trans (Nat.mul_le_mul_left 2 large))⟩

theorem smallL : nonceL I table < responseTries := firstNonce_lt _

theorem admittedL (admitted : Admitted30 I table) :
    admitsL I (witness₆ I table) (fun i => (I.o.terminal.decode
      (answer (onPrefix table) I.first (early₉ I table) (I.o.terminal.slot i))).getD 0) :=
  (firstNonce_spec admitted.2.2.2.2.2.2.2).1.1

/-- The search of the terminal: the prefix `early₉` with the searched nonce is on the path, and its
last message has the statement and the clear partials of the terminal and a nonce below
`responseTries`. -/
theorem reachL (noted : I.Noted) (staged : I.o.Staged I.shared Page.read 0)
    (worked : ∀ input, table input none ∈ workZeros (Replay.CodeSlot E) 57)
    (committed : I.o.commit I.first = fun g => (commit (I.o.key g) (I.tables g)).1)
    (valued : I.o.value I.first = fun g => mle (I.o.place I.first g) (lifted E (I.tables g)))
    (live : ∀ g cell, 2 ^ ![30, r.vars, 26] g ≤ cell → I.tables g cell = 0)
    (admitted : Admitted30 I table) :
    OnPath accept (onPrefix table) I.first (early₉ I table) ∧
      (early₉ I table).length = I.o.terminal.start ∧
      ((lastWire I.first (early₉ I table)).nonce : ℕ) < responseTries ∧
      (Note.statement ∘ Page.data : Wire r E → TerminalStatement terminal E)
        (lastWire I.first (early₉ I table)) =
        TerminalStatement.ofPoint quarterL I.o.terminal.matrix
          (fun i => I.o.terminal.matrix.mulVec
            (traceSource quarterL (packed (witness₆ I table) : ℕ → E) i))
          (step₉ I table).2.1 (step₉ I table).2.2.1 (step₉ I table).2.2.2.1 (step₉ I table).2.2.2.2
          ((step₉ I table).2.2.2.2 * mle ((step₉ I table).2.2.2.1 ++ ((step₉ I table).2.2.1 ++
            (step₉ I table).2.1)) (packed (witness₆ I table))) ∧
      (Note.partials ∘ Page.data : Wire r E → Fin terminal.blocks → Rq terminal.innerDegree)
        (lastWire I.first (early₉ I table)) =
        (fun i => traceContract (subfield (E := E) quarterL).toRingHom
          (fun x' : Fin terminal.blockLength => eqAt (step₉ I table).2.2.1 x')
          (gadget terminal.sourceBase
            (traceSource quarterL (packed (witness₆ I table) : ℕ → E) i))) ∧
      (step₉ I table).2.2.2.1.length = 5 ∧ (step₉ I table).2.2.1.length = 8 ∧
      3 ≤ (step₉ I table).2.1.length ∧
      (∀ cell, terminal.blocks * (terminal.blockLength * (2 * 16)) ≤ cell →
        (packed (witness₆ I table) cell : E) = 0) ∧
      early₈ I table <+: early₉ I table := by
  obtain ⟨-, len₈, -⟩ := reach₆ I noted staged worked committed valued live admitted
  obtain ⟨spec₉, liveL⟩ := steppedL I noted staged worked committed valued live admitted
  obtain ⟨packs₉, positions₉, blocks₉, on₉, len₉, -, stated₉, cleared₉, -⟩ := spec₉
  obtain ⟨-, -, -, -, -, -, next, -⟩ := fins I staged
  have longer : (step₉ I table).1 ≠ [] :=
    ne_nil_of_longer len₉ (by rw [len₈, next]; exact start_lt_finish sixth)
  have positive : moves₉ I table ≠ [] := List.append_ne_nil_of_right_ne_nil _ longer
  have shape : early₉ I table = setLastNonce (moves₉ I table) (nonceL I table) := rfl
  have moved : early₈ I table ++ (step₉ I table).1 = moves₉ I table := rfl
  rw [moved] at stated₉ cleared₉
  have grown : early₈ I table <+: early₉ I table := by
    rw [shape, ← moved, setLastNonce_append _ longer]
    exact List.prefix_append _ _
  have tried : ((lastWire I.first (early₉ I table)).nonce : ℕ) < responseTries := by
    rw [shape, lastWire_setLastNonce _ positive]
    dsimp only
    rw [nonceOf_val (smallL I)]
    exact smallL I
  have stated : (Note.statement ∘ Page.data : Wire r E → TerminalStatement terminal E)
        (lastWire I.first (early₉ I table)) =
      TerminalStatement.ofPoint quarterL I.o.terminal.matrix
        (fun i => I.o.terminal.matrix.mulVec
            (traceSource quarterL (packed (witness₆ I table) : ℕ → E) i))
        (step₉ I table).2.1 (step₉ I table).2.2.1 (step₉ I table).2.2.2.1 (step₉ I table).2.2.2.2
        ((step₉ I table).2.2.2.2 * mle ((step₉ I table).2.2.2.1 ++ ((step₉ I table).2.2.1 ++
          (step₉ I table).2.1)) (packed (witness₆ I table))) := by
    rw [shape]
    clear cleared₉ liveL on₉ grown tried
    generalize moves₉ I table = m at positive stated₉ ⊢
    rw [lastWire_setLastNonce _ positive, comp_data_renonce]
    exact stated₉
  have cleared : (Note.partials ∘ Page.data :
      Wire r E → Fin terminal.blocks → Rq terminal.innerDegree)
        (lastWire I.first (early₉ I table)) =
      (fun i => traceContract (subfield (E := E) quarterL).toRingHom
        (fun x' : Fin terminal.blockLength => eqAt (step₉ I table).2.2.1 x')
        (gadget terminal.sourceBase
            (traceSource quarterL (packed (witness₆ I table) : ℕ → E) i))) := by
    rw [shape]
    clear stated₉ liveL on₉ grown tried stated
    generalize moves₉ I table = m at positive cleared₉ ⊢
    rw [lastWire_setLastNonce _ positive, comp_data_renonce]
    exact cleared₉
  exact ⟨on₉.renonce positive _, (setLastNonce_length _ _).trans len₉, tried, stated, cleared,
    packs₉, positions₉, blocks₉, liveL, grown⟩

/-- The link `Terminal.Linked` from level 6 to the terminal on each transcript with `early₉`. -/
theorem linkedL (noted : I.Noted) (staged : I.o.Staged I.shared Page.read 0)
    (worked : ∀ input, table input none ∈ workZeros (Replay.CodeSlot E) 57)
    (committed : I.o.commit I.first = fun g => (commit (I.o.key g) (I.tables g)).1)
    (valued : I.o.value I.first = fun g => mle (I.o.place I.first g) (lifted E (I.tables g)))
    (live : ∀ g cell, 2 ^ ![30, r.vars, 26] g ≤ cell → I.tables g cell = 0)
    (admitted : Admitted30 I table) :
    ∀ point : Point30, point.first = I.first → early₉ I table <+: point.rest →
      Terminal.Linked sixth I.o.terminal quarterL I.o.stateOf point := by
  obtain ⟨-, len₈, -⟩ := reach₆ I noted staged worked committed valued live admitted
  obtain ⟨spec₉, -⟩ := steppedL I noted staged worked committed valued live admitted
  obtain ⟨-, -, -, -, len₉, -, -, -, linked₉⟩ := spec₉
  obtain ⟨-, -, -, -, -, -, next, -⟩ := fins I staged
  have longer : (step₉ I table).1 ≠ [] :=
    ne_nil_of_longer len₉ (by rw [len₈, next]; exact start_lt_finish sixth)
  have positive : moves₉ I table ≠ [] := List.append_ne_nil_of_right_ne_nil _ longer
  have len₉' : (moves₉ I table).length = I.o.terminal.start := len₉
  exact held_renonce positive (nonceL I table) (fun m point _ => by
      rw [len₉']
      exact Terminal.Linked.renonce (statementOf := Note.statement ∘ Page.data) next noted.reads rfl
        (fun _ _ same => congrArg Note.statement same) noted.stateOf m point)
    fun stage rooted' ⟨rest, shape⟩ => linked₉ stage rooted' ⟨rest, shape.symm⟩

/-- Step 10: the last messages after the fold challenges of the terminal complete the transcript
on the path, the terminal passes its checks on it, and the first of them has the clear response of
the honest prover at the fold challenges of the terminal. -/
theorem reach₈ (noted : I.Noted) (staged : I.o.Staged I.shared Page.read 0)
    (worked : ∀ input, table input none ∈ workZeros (Replay.CodeSlot E) 57)
    (committed : I.o.commit I.first = fun g => (commit (I.o.key g) (I.tables g)).1)
    (valued : I.o.value I.first = fun g => mle (I.o.place I.first g) (lifted E (I.tables g)))
    (live : ∀ g cell, 2 ^ ![30, r.vars, 26] g ≤ cell → I.tables g cell = 0)
    (admitted : Admitted30 I table) :
    LastStepped accept (onPrefix table) I.first (early₉ I table) I.o.terminal
      (traceResponse (fun i => (I.o.terminal.decode
          (answer (onPrefix table) I.first (early₉ I table) (I.o.terminal.slot i))).getD 0)
        (traceSource quarterL (packed (witness₆ I table) : ℕ → E)))
      (step₁₀ I table) := by
  obtain ⟨on₉, len₉, tried₉, stated₉, cleared₉, packs₉, positions₉, blocks₉, liveL, -⟩ :=
    reachL I noted staged worked committed valued live admitted
  obtain ⟨-, -, -, -, -, -, -, inside⟩ := fins I staged
  have decoded := staged_decodes I staged
  have short := (admittedL I admitted).1
  unfold step₁₀
  clear admitted
  generalize early₉ I table = e at on₉ len₉ tried₉ stated₉ cleared₉ short ⊢
  obtain ⟨later, found⟩ := terminal_admitted (statementOf := Note.statement ∘ Page.data)
    (partialsOf := Note.partials ∘ Page.data) noted.carriesL on₉ len₉ inside noted.reads
    noted.clears (fun _ _ => (decoded _).2.2.2.2.2.2.2) (fun input => worked input.address)
    (by rw [noted.counts, Page.read_nonce]; exact tried₉) quarterL sourceTerm.shape
    sourceTerm.unit
    (sourceTerm.blocks.trans (Nat.pow_le_pow_right (by decide) blocks₉))
    (sourceTerm.length.trans (congrArg (2 ^ ·) positions₉.symm))
    (sourceTerm.pack.trans (congrArg (2 ^ ·) packs₉.symm)) liveL stated₉ cleared₉ short
  exact lastStep_spec _ _ _ _ ⟨later, found⟩

/-- Model completeness of the honest prover with the response nonce search (Akita Theorem 10.9
with Lemma 10.7): under the event `Admitted30`, the verifier `Tower.accepts` of the data `I.o`
accepts the transcript of the prover `honest30`. `noted`: the conditions `Search30.Noted` of the
readers of `I.o`. `staged`: the conditions `Tower.Staged`. `worked`: each work slot of the table
has 57 zero work bits. `committed`, `valued`: the first message has the commitments of the tables
and their values at its points. `live`: the tables are 0 after `2^30`, `2^vars` and `2^26`
cells. -/
theorem search_accepts (noted : I.Noted) (staged : I.o.Staged I.shared Page.read 0)
    (worked : ∀ input, table input none ∈ workZeros (Replay.CodeSlot E) 57)
    (committed : I.o.commit I.first = fun g => (commit (I.o.key g) (I.tables g)).1)
    (valued : I.o.value I.first = fun g => mle (I.o.place I.first g) (lifted E (I.tables g)))
    (live : ∀ g cell, 2 ^ ![30, r.vars, 26] g ≤ cell → I.tables g cell = 0)
    (admitted : Admitted30 I table) :
    accept ((I.o.body I.shared Page.read 0 accept).protocol.final (.done (honest30 I table))
      table) := by
  obtain ⟨on, whole, passed, -⟩ := reach₈ I noted staged worked committed valued live admitted
  obtain ⟨-, -, -, -, link₀⟩ := reach₀ I noted staged worked committed valued live admitted
  obtain ⟨-, -, -, -, -, a₁, a₂, off, link₁⟩ :=
    reach₁ I noted staged worked committed valued live admitted
  obtain ⟨-, -, -, -, -, a₃, link₂⟩ := reach₂ I noted staged worked committed valued live admitted
  obtain ⟨-, -, -, -, -, a₄, link₃⟩ := reach₃ I noted staged worked committed valued live admitted
  obtain ⟨-, -, -, -, -, -, -, -, -, a₅, link₄⟩ :=
    reach₄ I noted staged worked committed valued live admitted
  obtain ⟨-, -, -, -, -, -, -, -, -, a₆⟩ :=
    reach₅ I noted staged worked committed valued live admitted
  obtain ⟨-, -, -, -, -, -, -, -, -, a₇⟩ :=
    reach₆ I noted staged worked committed valued live admitted
  obtain ⟨-, -, -, -, -, -, -, -, -, a₈⟩ :=
    reachL I noted staged worked committed valued live admitted
  have link₅ := linked₅ I noted staged worked committed valued live admitted
  have link₆ := linked₆ I noted staged worked committed valued live admitted
  have linkL := linkedL I noted staged worked committed valued live admitted
  obtain ⟨short, here⟩ := on (honest30 I table) (ite_eq_left rfl) fun index inside => by
    show (if index + 1 = 0 then I.first else
      (((early₉ I table ++ step₁₀ I table)[index + 1 - 1]?).map Prod.snd).getD I.first) = _
    rw [ite_eq_right (Nat.succ_ne_zero index), Nat.add_sub_cancel, List.getElem?_eq_getElem inside]
    rfl
  rw [whole] at here
  have f₉ : early₉ I table <+: early₉ I table ++ step₁₀ I table := List.prefix_append _ _
  have f₈ := a₈.trans f₉
  have f₇ := a₇.trans f₈
  have f₆ := a₆.trans f₇
  have f₅ := a₅.trans f₆
  have f₄ := a₄.trans f₅
  have f₃ := a₃.trans f₄
  have f₂ := a₂.trans f₃
  have f₁ := a₁.trans f₂
  show accept ((transcript total accept).final (.done (honest30 I table)) table)
  rw [final_done]
  show accept (pointPath total accept (honest30 I table) (onPrefix table) total)
  rw [here]
  clear here on whole a₁ a₂ a₃ a₄ a₅ a₆ a₇ a₈
  generalize early₉ I table ++ step₁₀ I table = full at short f₁ f₂ f₃ f₄ f₅ f₆ f₇ f₈ f₉ passed ⊢
  unfold Tower.accepts Tower.links offLinks
  exact ⟨link₀ _ rfl f₁, off _ rfl f₂, link₁ _ rfl f₃, link₂ _ rfl f₄, link₃ _ rfl f₅,
    link₄ _ rfl f₆, link₅ _ rfl f₇, link₆ _ rfl f₈, linkL _ rfl f₉, passed _ rfl rfl⟩

/-- The opening payload of the claim of level 1 in the last message of the offloaded root fold
(the wire message 86 of the code) is the one of the claim of level 1 at the fold stage of level 1
(Akita Figure 4, step 3; `Replay.Sent30.level₁`). -/
theorem sent₁ (noted : I.Noted) (staged : I.o.Staged I.shared Page.read 0)
    (worked : ∀ input, table input none ∈ workZeros (Replay.CodeSlot E) 57)
    (committed : I.o.commit I.first = fun g => (commit (I.o.key g) (I.tables g)).1)
    (valued : I.o.value I.first = fun g => mle (I.o.place I.first g) (lifted E (I.tables g)))
    (live : ∀ g cell, 2 ^ ![30, r.vars, 26] g ≤ cell → I.tables g cell = 0)
    (admitted : Admitted30 I table) :
    (I.o.claim₁ (lastWire I.first (moves₂ I table))).openPayload =
      (I.o.claim₁ (lastWire I.first (early₃ I table))).openPayload := by
  obtain ⟨spec₂, -⟩ := stepped₂ I noted staged worked committed valued live admitted
  obtain ⟨-, -, -, claimed, -⟩ := reach₁ I noted staged worked committed valued live admitted
  obtain ⟨-, -, -, -, -, -, -, -, paid, -⟩ := spec₂
  rw [claimed, stateClaim_openPayload]
  exact paid

/-- The message of `honest30` after the fold challenges of the terminal has the clear response of
the honest prover at these fold challenges, and under `Admitted30` the centered coefficients of
this response fit the numbers `I.params` of the payload of `z` (`Golomb.Fits`; Akita
Definition 10.5 at the terminal, `Enc_term`). -/
theorem responded (noted : I.Noted) (staged : I.o.Staged I.shared Page.read 0)
    (worked : ∀ input, table input none ∈ workZeros (Replay.CodeSlot E) 57)
    (committed : I.o.commit I.first = fun g => (commit (I.o.key g) (I.tables g)).1)
    (valued : I.o.value I.first = fun g => mle (I.o.place I.first g) (lifted E (I.tables g)))
    (live : ∀ g cell, 2 ^ ![30, r.vars, 26] g ≤ cell → I.tables g cell = 0)
    (admitted : Admitted30 I table) :
    I.o.terminal.response (honest30 I table ((early₉ I table).length + 1)) =
        traceResponse (fun i => (I.o.terminal.decode
          (answer (onPrefix table) I.first (early₉ I table) (I.o.terminal.slot i))).getD 0)
          (traceSource quarterL (packed (witness₆ I table) : ℕ → E)) ∧
      Replay.Golomb.Fits I.params (zCentered30
        (I.o.terminal.response (honest30 I table ((early₉ I table).length + 1)))) = true := by
  obtain ⟨-, -, -, wire, rest, shape, response⟩ :=
    reach₈ I noted staged worked committed valued live admitted
  have at_ : honest30 I table ((early₉ I table).length + 1) = wire := by
    unfold honest30
    rw [ite_eq_right (Nat.succ_ne_zero _), Nat.add_sub_cancel, shape,
      List.getElem?_append_right (le_refl _), Nat.sub_self]
    rfl
  rw [at_, response]
  exact ⟨rfl, (admittedL I admitted).2⟩

end Key30

end NightstreamFPrime.Spec.Compression.Akita
