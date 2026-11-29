import NightstreamFPrime.Spec.Compression.Akita.Replay.Readings30Tower
import NightstreamFPrime.Spec.Compression.Akita.Replay.Reads30

/-! Theorem (R) of the join for a row of `key30.aks` with the wire messages `stagePage30`: a
transcript whose wire messages are the pages of the proof and whose answers have the readings of
each stage presents the bytes, and the verifier of the tower accepts it (Akita revision
`d50f700`; ePrint 2026/1983, revision of 2026-11-23, Theorem 10.17, Lemma 10.47 and
Section 10.3; `docs/akita-work/w22/key30-plan.md`, phase P5; `Replay/Readings30Tower.lean`,
`Replay/Page30.lean`, `Replay/Reads30.lean`, `Replay/Cells30.lean`;
`Replay/JoinStagePage.lean` has the shared parts).

- `stagePage30_cells`, `stagePage30_nonce`, `stagePage30_root`, `stagePage30_off`,
  `stagePage30_levels`, `stagePage30_state`, `stagePage30_partials`: the parts of a page
  `stagePage30`. `Reads30.congr`, `stagePage30_reads`: the readings of `Key30.Tower.accepts` on
  the pages `stagePage30` of an accepted proof are those of `note30`.
- `codeCells30_stage`, `Tier.shows_of_agrees30`: a level with `Tier.Agrees` shows the challenges
  and the path of the code on wire messages with the cells `codeCells30`.
- `presentsAt30_of_agrees`: theorem (R) for wire messages with the readings `Reads30` in their
  data, a nonce below `responseTries` and the cells `codeCells30`.
- `Readings30.mapWire`: `Readings30` reads a transcript only through its answers.
- `presents30_of_reads_staged`, `accepts30_of_reads_staged`: for an accepted proof of
  `layout30 r` with an ideal sponge, a transcript with the 587 stages, the wire messages
  `stagePage30` and `Readings30` presents the bytes (`Presents30`), and `Key30.Tower.accepts` of
  `tower30` accepts it.
- `exists_readings30_staged`: an accepted proof with the sponge of a table has a transcript with
  these wire messages and `Readings30`. -/

set_option autoImplicit false

namespace NightstreamFPrime.Spec.Compression.Akita.Replay

open NightstreamFPrime.Spec.Compression.Lib NightstreamFPrime.Spec.Compression.Game
open NightstreamFPrime.Spec.Compression (Game)
open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Extract (Tier Presents view Prefix Packs Samples
  countDraws)

open Replayer

section Pages

variable {E : Type} [Field E] [Algebra Zq E] [Degree2 E] (r : Key30.Row)
  (pub : Public) (proof : ByteArray) (messages : Array Message)
  (tLast : ℕ → Rq Key30.terminal.innerDegree) (eLast : Rq Key30.terminal.innerDegree)

theorem stagePage30_cells (k : ℕ) :
    (stagePage30 (E := E) r pub proof messages tLast eLast k).cells =
      cellsAt30 E pub proof messages r k := rfl

theorem stagePage30_nonce (k : ℕ) :
    (stagePage30 (E := E) r pub proof messages tLast eLast k).nonce = 0 := rfl

/-- The readings of the root in the page `k` do not read the last blocks. -/
theorem stagePage30_root (k : ℕ) :
    (stagePage30 (E := E) r pub proof messages tLast eLast k).data.commit =
        (noteAt30 (E := E) r pub proof messages tLast eLast k).commit ∧
      (stagePage30 (E := E) r pub proof messages tLast eLast k).data.value =
        (noteAt30 (E := E) r pub proof messages tLast eLast k).value ∧
      (stagePage30 (E := E) r pub proof messages tLast eLast k).data.point =
        (noteAt30 (E := E) r pub proof messages tLast eLast k).point ∧
      (stagePage30 (E := E) r pub proof messages tLast eLast k).data.claim =
        (noteAt30 (E := E) r pub proof messages tLast eLast k).claim ∧
      (stagePage30 (E := E) r pub proof messages tLast eLast k).data.commit₁ =
        (noteAt30 (E := E) r pub proof messages tLast eLast k).commit₁ :=
  ⟨rfl, rfl, rfl, rfl, rfl⟩

/-- The readings of the two claims of level 1 in the page `k` do not read the last blocks. -/
theorem stagePage30_off (k : ℕ) :
    (stagePage30 (E := E) r pub proof messages tLast eLast k).data.commits =
        (noteAt30 (E := E) r pub proof messages tLast eLast k).commits ∧
      (stagePage30 (E := E) r pub proof messages tLast eLast k).data.values =
        (noteAt30 (E := E) r pub proof messages tLast eLast k).values ∧
      (stagePage30 (E := E) r pub proof messages tLast eLast k).data.points =
        (noteAt30 (E := E) r pub proof messages tLast eLast k).points ∧
      (stagePage30 (E := E) r pub proof messages tLast eLast k).data.claim₁ =
        (noteAt30 (E := E) r pub proof messages tLast eLast k).claim₁ ∧
      (stagePage30 (E := E) r pub proof messages tLast eLast k).data.commit₂ =
        (noteAt30 (E := E) r pub proof messages tLast eLast k).commit₂ :=
  ⟨rfl, rfl, rfl, rfl, rfl⟩

/-- The readings of the levels 2 to 6 and the response of the terminal in the page `k` do not
read the last blocks. -/
theorem stagePage30_levels (k : ℕ) :
    (stagePage30 (E := E) r pub proof messages tLast eLast k).data.claim₂ =
        (noteAt30 (E := E) r pub proof messages tLast eLast k).claim₂ ∧
      (stagePage30 (E := E) r pub proof messages tLast eLast k).data.commit₃ =
        (noteAt30 (E := E) r pub proof messages tLast eLast k).commit₃ ∧
      (stagePage30 (E := E) r pub proof messages tLast eLast k).data.claim₃ =
        (noteAt30 (E := E) r pub proof messages tLast eLast k).claim₃ ∧
      (stagePage30 (E := E) r pub proof messages tLast eLast k).data.commit₄ =
        (noteAt30 (E := E) r pub proof messages tLast eLast k).commit₄ ∧
      (stagePage30 (E := E) r pub proof messages tLast eLast k).data.claim₄ =
        (noteAt30 (E := E) r pub proof messages tLast eLast k).claim₄ ∧
      (stagePage30 (E := E) r pub proof messages tLast eLast k).data.commit₅ =
        (noteAt30 (E := E) r pub proof messages tLast eLast k).commit₅ ∧
      (stagePage30 (E := E) r pub proof messages tLast eLast k).data.claim₅ =
        (noteAt30 (E := E) r pub proof messages tLast eLast k).claim₅ ∧
      (stagePage30 (E := E) r pub proof messages tLast eLast k).data.commit₆ =
        (noteAt30 (E := E) r pub proof messages tLast eLast k).commit₆ ∧
      (stagePage30 (E := E) r pub proof messages tLast eLast k).data.claim₆ =
        (noteAt30 (E := E) r pub proof messages tLast eLast k).claim₆ ∧
      (stagePage30 (E := E) r pub proof messages tLast eLast k).data.response =
        (noteAt30 (E := E) r pub proof messages tLast eLast k).response :=
  ⟨rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl⟩

/-- A page from 493 has the state and the statement of the terminal with the last block of
`t`. -/
theorem stagePage30_state {k : ℕ} (late : 493 ≤ k) :
    (stagePage30 (E := E) r pub proof messages tLast eLast k).data.state =
        (noteAt30 (E := E) r pub proof messages tLast eLast k).state ∧
      (stagePage30 (E := E) r pub proof messages tLast eLast k).data.statement =
        (noteAt30 (E := E) r pub proof messages tLast eLast k).statement := by
  show (noteAt30 (E := E) r pub proof messages (if 493 ≤ k then tLast else fun _ => 0)
      (if 586 ≤ k then eLast else 0) k).state = _ ∧
    (noteAt30 (E := E) r pub proof messages (if 493 ≤ k then tLast else fun _ => 0)
      (if 586 ≤ k then eLast else 0) k).statement = _
  rw [ite_eq_left late]
  exact ⟨rfl, rfl⟩

/-- A page from 586 has the clear partials of the terminal with the last block of `e`. -/
theorem stagePage30_partials {k : ℕ} (late : 586 ≤ k) :
    (stagePage30 (E := E) r pub proof messages tLast eLast k).data.partials =
      (noteAt30 (E := E) r pub proof messages tLast eLast k).partials := by
  show (noteAt30 (E := E) r pub proof messages (if 493 ≤ k then tLast else fun _ => 0)
      (if 586 ≤ k then eLast else 0) k).partials = _
  rw [ite_eq_left late]
  rfl

variable {r}

/-- `Reads30` reads only the notes of the wire messages `k ≤ 587`. -/
theorem Reads30.congr {note note' : ℕ → Key30.Note r E} (same : ∀ k ≤ 587, note' k = note k)
    (reads : Reads30 pub proof messages tLast eLast note) :
    Reads30 pub proof messages tLast eLast note' :=
  ⟨(congrArg Key30.Note.commit (same 0 (by decide))).trans reads.commit,
    (congrArg Key30.Note.value (same 0 (by decide))).trans reads.value,
    (congrArg Key30.Note.point (same 0 (by decide))).trans reads.place,
    (congrArg Key30.Note.claim (same 1 (by decide))).trans reads.claim,
    (congrArg Key30.Note.commit₁ (same 2 (by decide))).trans reads.commit₁,
    (congrArg Key30.Note.commits (same 86 (by decide))).trans reads.commits,
    (congrArg Key30.Note.values (same 86 (by decide))).trans reads.values,
    (congrArg Key30.Note.points (same 86 (by decide))).trans reads.places,
    (congrArg Key30.Note.claim₁ (same 87 (by decide))).trans reads.claim₁,
    (congrArg Key30.Note.commit₂ (same 88 (by decide))).trans reads.commit₂,
    (congrArg Key30.Note.claim₂ (same 166 (by decide))).trans reads.claim₂,
    (congrArg Key30.Note.commit₃ (same 167 (by decide))).trans reads.commit₃,
    (congrArg Key30.Note.claim₃ (same 236 (by decide))).trans reads.claim₃,
    (congrArg Key30.Note.commit₄ (same 237 (by decide))).trans reads.commit₄,
    (congrArg Key30.Note.claim₄ (same 319 (by decide))).trans reads.claim₄,
    (congrArg Key30.Note.commit₅ (same 320 (by decide))).trans reads.commit₅,
    (congrArg Key30.Note.claim₅ (same 398 (by decide))).trans reads.claim₅,
    (congrArg Key30.Note.commit₆ (same 399 (by decide))).trans reads.commit₆,
    (congrArg Key30.Note.claim₆ (same 492 (by decide))).trans reads.claim₆,
    (congrArg Key30.Note.state (same 493 (by decide))).trans reads.state,
    (congrArg Key30.Note.statement (same 586 (by decide))).trans reads.statement,
    (congrArg Key30.Note.partials (same 586 (by decide))).trans reads.partials,
    (congrArg Key30.Note.response (same 587 (by decide))).trans reads.response⟩

/-- The readings of `Key30.Tower.accepts` on the pages `stagePage30` of an accepted proof of
`layout30 r` are those of `note30`: the tower reads the last block of `t` only in the pages 493
and 586, and the last block of `e` only in the page 586. -/
theorem stagePage30_reads (member : r ∈ Key30.rows) {zMax rice : ℕ}
    (layout : pub.layout = layout30 r zMax rice)
    (accepted : runProof pub proof = .verdict .accept) {full : Array Fq}
    (terminalSetup : pub.setupFor pub.layout.terminal.setupCount = some full) {rest : ℕ}
    (decoded : decode pub.ops proof = .ok (messages, rest)) :
    Reads30 pub proof messages tLast eLast fun k =>
      (stagePage30 (E := E) r pub proof messages tLast eLast k).data := by
  have reads := noteAt30_reads (E := E) pub proof messages tLast eLast member layout accepted
    terminalSetup decoded
  have root := stagePage30_root (E := E) r pub proof messages tLast eLast
  have off := stagePage30_off (E := E) r pub proof messages tLast eLast
  have levels := stagePage30_levels (E := E) r pub proof messages tLast eLast
  exact
    { commit := (root 0).1.trans reads.commit
      value := (root 0).2.1.trans reads.value
      place := (root 0).2.2.1.trans reads.place
      claim := (root 1).2.2.2.1.trans reads.claim
      commit₁ := (root 2).2.2.2.2.trans reads.commit₁
      commits := (off 86).1.trans reads.commits
      values := (off 86).2.1.trans reads.values
      places := (off 86).2.2.1.trans reads.places
      claim₁ := (off 87).2.2.2.1.trans reads.claim₁
      commit₂ := (off 88).2.2.2.2.trans reads.commit₂
      claim₂ := (levels 166).1.trans reads.claim₂
      commit₃ := (levels 167).2.1.trans reads.commit₃
      claim₃ := (levels 236).2.2.1.trans reads.claim₃
      commit₄ := (levels 237).2.2.2.1.trans reads.commit₄
      claim₄ := (levels 319).2.2.2.2.1.trans reads.claim₄
      commit₅ := (levels 320).2.2.2.2.2.1.trans reads.commit₅
      claim₅ := (levels 398).2.2.2.2.2.2.1.trans reads.claim₅
      commit₆ := (levels 399).2.2.2.2.2.2.2.1.trans reads.commit₆
      claim₆ := (levels 492).2.2.2.2.2.2.2.2.1.trans reads.claim₆
      state := (stagePage30_state r pub proof messages tLast eLast (k := 493)
        (Nat.le_refl 493)).1.trans reads.state
      statement := (stagePage30_state r pub proof messages tLast eLast (k := 586)
        (by decide)).2.trans reads.statement
      partials := (stagePage30_partials r pub proof messages tLast eLast (k := 586)
        (Nat.le_refl 586)).trans reads.partials
      response := (levels 587).2.2.2.2.2.2.2.2.2.trans reads.response }

/-- The cells of the page `k` of the code at the stage of the draw `j` of the level `ℓ`. -/
theorem codeCells30_stage {k : ℕ} {ℓ : Fin 7} {j : ℕ} (at_ : stageOf30 r k = some (ℓ, j)) :
    codeCells30 E pub proof messages r k =
      Extract.cellsOf (path30 r pub proof messages E ℓ) j := by
  unfold codeCells30
  rw [at_]

end Pages

section Shows

variable {E : Type} [Field E] [Fintype E] [DecidableEq E] [Algebra Zq E] [Degree2 E]
  {Coord : Type} [Fintype Coord] [DecidableEq Coord] {total : ℕ} {r : Key30.Row}
  {pub : Public} {proof : ByteArray} {messages : Array Message}

omit [DecidableEq E] in
/-- A level of a tower of a row of `key30.aks` on `Extract.Page.read` with `Tier.Agrees` on the
path of the code shows the challenges and the path, when the wire messages have the cells
`codeCells30` of an accepted proof of `layout30 r`. `started` and `finished`: the stages of the
level after its fold stage are the stages of the draws of its path. -/
theorem Tier.shows_of_agrees30 {Block : Type} {Ring : Block → Type} [∀ b, Zero (Ring b)]
    {Stmt Brk Wit Weak Result Source : Type}
    {T : Tier Block Ring Stmt Brk Wit Weak (Key30.Wire r E) Coord (CodeSlot E) Result Source}
    (read : T.read = Extract.Page.read) {c : (b : Block) → Ring b} {source : Source}
    {point : Prefix (Key30.Wire r E) (Option Coord → CodeSlot E) total}
    (member : r ∈ Key30.rows) {zMax rice : ℕ} (layout : pub.layout = layout30 r zMax rice)
    (accepted : runProof pub proof = .verdict .accept) {full : Array Fq}
    (terminalSetup : pub.setupFor pub.layout.terminal.setupCount = some full) {rest : ℕ}
    (decoded : decode pub.ops proof = .ok (messages, rest)) (ℓ : Fin 7)
    (started : T.start + 1 = first30 ℓ)
    (finished : T.finish = first30 ℓ + (draws30 r ℓ).length)
    (cells : ∀ k ≤ 587, (point.wire k).cells = codeCells30 E pub proof messages r k)
    (agrees : Tier.Agrees T c (path30 r pub proof messages E ℓ) source point) :
    Tier.Shows T c (path30 r pub proof messages E ℓ) source point := by
  refine Tier.Agrees.shows read rfl finished
    (fits_path30 member layout accepted terminalSetup decoded ℓ) (fun j le => ?_) agrees
  rw [started] at le ⊢
  have bounded : j ≤ (draws30 r ℓ).length := by omega
  have inside : first30 ℓ + j ≤ 587 := by
    have below := (bound30_of member ℓ).1
    omega
  exact (cells _ inside).trans
    (codeCells30_stage pub proof messages (stageOf30_at member ℓ bounded))

end Shows

section At

variable {E : Type} [Field E] [Fintype E] [DecidableEq E] [Algebra Zq E] [Degree2 E]
  {Coord : Type} [Fintype Coord] [DecidableEq Coord] {total : ℕ}
  {r : Key30.Row} {member : r ∈ Key30.rows}
  (o : Key30.Tower r member E (Key30.Wire r E) Coord total) (shared : o.Shared)

local notation "code₂" =>
  (CodeSlot.open Common.open64 Common.open64_fits :
    CodeSlot E → Option (Rq (OpeningShape.carrierDegree (Common.Level.opening (Key30.level₂ r)))))

local notation "code₃" =>
  (CodeSlot.open Common.open64 Common.open64_fits :
    CodeSlot E → Option (Rq (OpeningShape.carrierDegree (Common.Level.opening (Key30.level₃ r)))))

local notation "code₄" =>
  (CodeSlot.open Common.open128 Common.open128_fits :
    CodeSlot E → Option (Rq Key30.level₄.shape.innerDegree))

local notation "code₅" =>
  (CodeSlot.kept64 : CodeSlot E → Option (Rq Key30.level₅.shape.innerDegree))

local notation "code₆" =>
  (CodeSlot.kept64 : CodeSlot E → Option (Rq Key30.level₆.shape.innerDegree))

local notation "zeroth" =>
  Extract.offBatch o.β o.key o.openKey o.claim Key30.rootVars
    (And.left (Key30.root_sized r member)) 8 Key30.quotientDigits₀
    (And.left (And.right (Key30.root_sized r member))) Key30.rootBatch
    (And.left (And.right (And.right (Key30.root_sized r member)))) o.block (Key30.rootDecode E r)
    Extract.Page.read Key30.mass (0 + 1) Key30.setupVars o.flat (Key30.Tower.scan shared)

local notation "first" =>
  Tier.pinned (Extract.liftBatch o.β₁ o.key₁ o.openKey₁ o.claim₁ Key30.vars₁
    (And.left (Key30.level₁_sized r member)) 16 Key30.quotientDigits
    (And.left (And.right (Key30.level₁_sized r member))) Key30.batch₁
    (And.left (And.right (And.right (Key30.level₁_sized r member)))) o.block₁ (Key30.decode₁ E r)
    Extract.Page.read Key30.mass₁ (Tier.finish zeroth + 1)) (Batch.Pinned 0 o.registry o.flat)
    (fun ω _ => Batch.pinBreak o.key₁ o.openKey₁ _ 0 o.reference ω)

local notation "second" =>
  Extract.liftFold o.β₂ o.key₂ o.openKey₂ o.claim₂ (Common.Level.vars (Key30.level₂ r))
    (And.left (Key30.level₂_sized r member)) Key30.quotientDigits
    (And.left (And.right (Key30.level₂_sized r member))) (Common.Level.batch (Key30.level₂ r))
    (And.left (And.right (And.right (Key30.level₂_sized r member)))) o.block₂ code₂
    Extract.Page.read 51 (Tier.finish first)

local notation "third" =>
  Tier.tensored (Extract.liftFold o.β₃ o.key₃ o.openKey₃ o.claim₃
    (Common.Level.vars (Key30.level₃ r)) (And.left (Key30.level₃_sized r member))
    Key30.quotientDigits (And.left (And.right (Key30.level₃_sized r member)))
    (Common.Level.batch (Key30.level₃ r))
    (And.left (And.right (And.right (Key30.level₃_sized r member)))) o.block₃ code₃
    Extract.Page.read 51 (Tier.finish second)) (Common.Level.tail (Key30.level₃ r))

local notation "fourth" =>
  Tier.tensored (Extract.committedTrace (fold := Key30.level₄.fold) o.key₄ o.openKey₄ o.claim₄
    Key30.level₄.vars (And.left Key30.level₄_sized) Key30.level₄.batch
    (And.left (And.right Key30.level₄_sized)) o.block₄ code₄ Extract.Page.read 31
    (Tier.finish third)) Key30.level₄.tail

local notation "fifth" =>
  Tier.tensored (Extract.committedTraceSq (fold := Key30.level₅.fold) o.key₅ o.openKey₅ o.claim₅
    Key30.level₅.vars (And.left (Key30.tails_sized Key30.level₅ (List.mem_cons_self ..)))
    Key30.level₅.batch
    (And.left (And.right (Key30.tails_sized Key30.level₅ (List.mem_cons_self ..)))) o.block₅ code₅
    Extract.Page.read 53 (Common.Squared.operator (Key30.norm₅ r))
    (Common.Squared.limit (Key30.norm₅ r)) (Tier.finish fourth)) Key30.level₅.tail

local notation "sixth" =>
  Tier.tensored (Extract.committedTraceSq (fold := Key30.level₆.fold) o.key₆ o.openKey₆ o.claim₆
    Key30.level₆.vars
    (And.left (Key30.tails_sized Key30.level₆ (List.mem_cons_of_mem _ (List.mem_cons_self ..))))
    Key30.level₆.batch
    (And.left (And.right (Key30.tails_sized Key30.level₆
      (List.mem_cons_of_mem _ (List.mem_cons_self ..)))))
    o.block₆ code₆ Extract.Page.read 53 Key30.norm₆.operator Key30.norm₆.limit
    (Tier.finish fifth)) Key30.level₆.tail

variable (pub : Public) (proof : ByteArray) (messages : Array Message)
  (tLast : ℕ → Rq Key30.terminal.innerDegree) (eLast : Rq Key30.terminal.innerDegree)

/-- Theorem (R) for the tower data `o` of a row of `key30.aks` and wire messages that are given
by their readings: a transcript with the 587 stages, whose wire messages `k ≤ 587` have the
readings `Reads30` in their data, a nonce below `responseTries` and the cells `codeCells30 … k`,
and whose answers have the readings of the code (`AgreesAt30`), presents the bytes of an
accepted proof of `layout30 r`. -/
theorem presentsAt30_of_agrees {zMax rice : ℕ} (layout : pub.layout = layout30 r zMax rice)
    (accepted : runProof pub proof = .verdict .accept) {full : Array Fq}
    (terminalSetup : pub.setupFor pub.layout.terminal.setupCount = some full) {rest : ℕ}
    (decoded : decode pub.ops proof = .ok (messages, rest))
    {point : Prefix (Key30.Wire r E) (Option Coord → CodeSlot E) total}
    (long : 587 ≤ point.rest.length)
    (reads : Reads30 pub proof messages tLast eLast fun k => (point.wire k).data)
    (nonces : ∀ k ≤ 587, ((point.wire k).nonce : ℕ) < Extract.responseTries)
    (cells : ∀ k ≤ 587, (point.wire k).cells = codeCells30 E pub proof messages r k)
    (agrees : AgreesAt30 o shared pub proof messages point) :
    PresentsAt30 o shared pub proof messages tLast eLast point := by
  obtain ⟨scripted, ends, -, -⟩ := verifyProof_script30 member layout accepted
  have ok := stepOk_of_accept scripted ends terminalSetup accepted decoded
  obtain ⟨started₀, -, finished₀, -⟩ := zeroth30_numbers o shared
  obtain ⟨⟨started₁, -, finished₁, -⟩, ⟨started₂, -, finished₂, -⟩, ⟨started₃, -, finished₃, -⟩,
    ⟨started₄, -, finished₄, -⟩, ⟨started₅, -, finished₅, -⟩, started₆, -, finished₆, -⟩ :=
    numbers30 o shared
  have lengths := draws30_length member
  have nonce : ∀ j < 8, ((point.wire (starts30.getD j 0)).nonce : ℕ) < Extract.responseTries ↔
      StepOk pub proof messages ((nonceIndices30 r).getD j 0) := fun j below =>
    iff_of_true (nonces _ ((by decide : ∀ j < 8, starts30.getD j 0 ≤ 587) j below)) (ok _)
  have level₀ : Tier.Shows (zeroth) (challenge30₀ r pub proof messages)
      (path30 r pub proof messages E 0) 0 point :=
    Tier.shows_of_agrees30 rfl member layout accepted terminalSetup decoded 0
      (by rw [started₀]; rfl) (by rw [finished₀, lengths 0]; rfl) cells agrees.level₀
  have level₁ : Tier.Shows (first) (challenge30₁ r pub proof messages)
      (path30 r pub proof messages E 1) 0 point :=
    Tier.shows_of_agrees30 rfl member layout accepted terminalSetup decoded 1
      (by rw [started₁]; rfl) (by rw [finished₁, lengths 1]; rfl) cells agrees.level₁
  have level₂ : Tier.Shows (second) (challengePack30 pub proof messages 2 (Key30.level₂ r))
      (path30 r pub proof messages E 2) 0 point :=
    Tier.shows_of_agrees30 rfl member layout accepted terminalSetup decoded 2
      (by rw [started₂]; rfl) (by rw [finished₂, lengths 2]; rfl) cells agrees.level₂
  have level₃ : Tier.Shows (third) (challengePack30 pub proof messages 3 (Key30.level₃ r))
      (path30 r pub proof messages E 3) 0 point :=
    Tier.shows_of_agrees30 rfl member layout accepted terminalSetup decoded 3
      (by rw [started₃]; rfl) (by rw [finished₃, lengths 3]; rfl) cells agrees.level₃
  have level₄ : Tier.Shows (fourth) (challengeTrace pub proof messages 4 Key30.level₄)
      (path30 r pub proof messages E 4) 0 point :=
    Tier.shows_of_agrees30 rfl member layout accepted terminalSetup decoded 4
      (by rw [started₄]; rfl) (by rw [finished₄, lengths 4]; rfl) cells agrees.level₄
  have level₅ : Tier.Shows (fifth) (challengeTrace pub proof messages 5 Key30.level₅)
      (path30 r pub proof messages E 5) 0 point :=
    Tier.shows_of_agrees30 rfl member layout accepted terminalSetup decoded 5
      (by rw [started₅]; rfl) (by rw [finished₅, lengths 5]; rfl) cells agrees.level₅
  have level₆ : Tier.Shows (sixth) (challengeTrace pub proof messages 6 Key30.level₆)
      (path30 r pub proof messages E 6) 0 point :=
    Tier.shows_of_agrees30 rfl member layout accepted terminalSetup decoded 6
      (by rw [started₆]; rfl) (by rw [finished₆, lengths 6]; rfl) cells agrees.level₆
  exact ⟨long, reads, nonce,
    fun k below reply answered => iff_of_true (agrees.work k below reply answered) (ok _),
    agrees.weights, agrees.weights₁, level₀, level₁, level₂, level₃, level₄, level₅, level₆,
    agrees.terminal⟩

end At

section Readings

variable {E : Type} [Field E] [Fintype E] [Algebra Zq E] [Degree2 E]
  {Coord : Type} [Fintype Coord] [DecidableEq Coord] {total : ℕ} {r : Key30.Row}
  {pub : Public} {proof : ByteArray} {messages : Array Message}
  {answer : List Duplex.Event → ℕ → ByteArray} {blocks : Blocks30 r Coord}

/-- `Readings30` reads a transcript only through its answers: it holds after a change of the
wire messages. -/
theorem Readings30.mapWire (f : ℕ → Key30.Wire r E → Key30.Wire r E)
    {point : Prefix (Key30.Wire r E) (Option Coord → CodeSlot E) total}
    (reads : Readings30 r pub proof messages answer blocks point) :
    Readings30 r pub proof messages answer blocks (Prefix.mapWire f point) :=
  ⟨fun k below reply at_ =>
      reads.work k below reply ((Prefix.mapWire_reply f point k).symm.trans at_),
    fun k below d drawn reply at_ =>
      reads.field k below d drawn reply ((Prefix.mapWire_reply f point k).symm.trans at_),
    fun k here reply at_ =>
      reads.root k here reply ((Prefix.mapWire_reply f point k).symm.trans at_),
    fun k here reply at_ =>
      reads.level₁ k here reply ((Prefix.mapWire_reply f point k).symm.trans at_),
    fun k here reply at_ =>
      reads.level₂ k here reply ((Prefix.mapWire_reply f point k).symm.trans at_),
    fun k here reply at_ =>
      reads.level₃ k here reply ((Prefix.mapWire_reply f point k).symm.trans at_),
    fun k here reply at_ =>
      reads.level₄ k here reply ((Prefix.mapWire_reply f point k).symm.trans at_),
    fun k here reply at_ =>
      reads.level₅ k here reply ((Prefix.mapWire_reply f point k).symm.trans at_),
    fun k here reply at_ =>
      reads.level₆ k here reply ((Prefix.mapWire_reply f point k).symm.trans at_),
    fun k here reply at_ =>
      reads.terminal k here reply ((Prefix.mapWire_reply f point k).symm.trans at_)⟩

end Readings

variable {E : Type} [Field E] [Fintype E] [DecidableEq E] [Algebra Zq E] [Degree2 E]
  {Coord : Type} [Fintype Coord] [DecidableEq Coord] {r : Key30.Row} (member : r ∈ Key30.rows)
  (pub : Public) (proof : ByteArray) (messages : Array Message)
  (tLast : ℕ → Rq Key30.terminal.innerDegree) (eLast : Rq Key30.terminal.innerDegree)
  {blocks : Blocks30 r Coord}

/-- Theorem (R) of the join for a row of `key30.aks` with the wire messages of the model prover
and the readings of each stage: for an accepted proof of `layout30 r` with the ideal sponge
`answer` and each last blocks `tLast`, `eLast` of the terminal, each transcript of `tower30` with
the 587 stages, whose wire message `k ≤ 587` is the page `stagePage30 … k` of the proof and
whose answers have the readings of the code on the answers of the sponge (`Readings30`),
presents the bytes (`Presents30`). The answers are given: the theorem chooses no answer and no
wire message. -/
theorem presents30_of_reads_staged {zMax rice : ℕ} (layout : pub.layout = layout30 r zMax rice)
    (accepted : runProof pub proof = .verdict .accept) {full : Array Fq}
    (terminalSetup : pub.setupFor pub.layout.terminal.setupCount = some full)
    (expanded : ∀ ℓ : Fin 7, (pub.setupFor (fold30 r ℓ).setupCount).isSome) {rest : ℕ}
    (decoded : decode pub.ops proof = .ok (messages, rest))
    (points : ∀ g : Fin 3,
      ((pub.groups[g.val]?.map (·.point)).getD #[]).size = ![30, r.vars, 26] g)
    (values : (pub.groups.flatMap (·.value)).size = 3)
    {answer : List Duplex.Event → ℕ → ByteArray} (ideal : pub.sponge.ideal = some answer)
    {total : ℕ} {point : Prefix (Key30.Wire r E) (Option Coord → CodeSlot E) total}
    (long : 587 ≤ point.rest.length)
    (wires : ∀ k ≤ 587, point.wire k = stagePage30 r pub proof messages tLast eLast k)
    (readings : Readings30 r pub proof messages answer blocks point) :
    Presents30 member pub proof messages tLast eLast blocks.root blocks.level₁ blocks.level₂
      blocks.level₃ blocks.level₄ blocks.level₅ blocks.level₆ blocks.terminal point := by
  have reads : Reads30 pub proof messages tLast eLast fun k => (point.wire k).data :=
    Reads30.congr pub proof messages tLast eLast
      (fun k le => congrArg Extract.Page.data (wires k le))
      (stagePage30_reads pub proof messages tLast eLast member layout accepted terminalSetup
        decoded)
  exact presentsAt30_of_agrees _ (tower30_shared member pub) pub proof messages tLast eLast layout
    accepted terminalSetup decoded long reads
    (fun k le => by
      rw [wires k le, stagePage30_nonce]
      exact (by decide : ((0 : Fin (2 ^ 32)) : ℕ) < Extract.responseTries))
    (fun k le => by
      rw [wires k le, stagePage30_cells]
      exact cellsAt30_eq E member layout accepted terminalSetup decoded k)
    (agreesAt30_of_reads _ (tower30_shared member pub) pub proof messages tLast eLast layout
      accepted terminalSetup expanded decoded points values ideal rfl long reads readings)

/-- `Key30.Tower.accepts` on the transcript of the model prover: for an accepted proof of
`layout30 r` with the ideal sponge `answer` and last blocks `Last30` of the terminal of the code,
the verifier of `tower30` accepts each transcript with the 587 stages, the wire messages
`stagePage30` and `Readings30`. `registered`: the premise of Akita Lemma 9.1 ("correct
preprocessing"). -/
theorem accepts30_of_reads_staged {zMax rice : ℕ} (layout : pub.layout = layout30 r zMax rice)
    (accepted : runProof pub proof = .verdict .accept) {full : Array Fq}
    (terminalSetup : pub.setupFor pub.layout.terminal.setupCount = some full)
    (expanded : ∀ ℓ : Fin 7, (pub.setupFor (fold30 r ℓ).setupCount).isSome) {rest : ℕ}
    (decoded : decode pub.ops proof = .ok (messages, rest))
    (points : ∀ g : Fin 3,
      ((pub.groups[g.val]?.map (·.point)).getD #[]).size = ![30, r.vars, 26] g)
    (values : (pub.groups.flatMap (·.value)).size = 3)
    (registered : Registered30 r pub) (last : Last30 (E := E) pub proof messages tLast eLast)
    {answer : List Duplex.Event → ℕ → ByteArray} (ideal : pub.sponge.ideal = some answer)
    {total : ℕ} {point : Prefix (Key30.Wire r E) (Option Coord → CodeSlot E) total}
    (long : 587 ≤ point.rest.length)
    (wires : ∀ k ≤ 587, point.wire k = stagePage30 r pub proof messages tLast eLast k)
    (readings : Readings30 r pub proof messages answer blocks point) :
    (tower30 member pub blocks.root blocks.level₁ blocks.level₂ blocks.level₃ blocks.level₄
      blocks.level₅ blocks.level₆ blocks.terminal total 586).accepts (tower30_shared member pub)
      Extract.Page.read point :=
  presents30_accepts pub proof messages tLast eLast layout accepted terminalSetup decoded expanded
    points values registered last
    (presents30_of_reads_staged member pub proof messages tLast eLast layout accepted
      terminalSetup expanded decoded points values ideal long wires readings)

include member in
omit [DecidableEq E] in
/-- The hypotheses of `presents30_of_reads_staged` hold for a transcript: for an accepted proof
of `layout30 r` with the sponge of the table `fs`, and each last blocks `tLast`, `eLast` of the
terminal, a transcript of `total ≥ 587` stages has the 587 stages, the wire messages
`stagePage30` and `Readings30`. -/
theorem exists_readings30_staged {L B C S : ℕ} {zMax rice : ℕ}
    (layout : pub.layout = layout30 r zMax rice)
    (accepted : runProof pub proof = .verdict .accept) {full : Array Fq}
    (terminalSetup : pub.setupFor pub.layout.terminal.setupCount = some full) {rest : ℕ}
    (decoded : decode pub.ops proof = .ok (messages, rest))
    (fs : Sponge.Base L B C → Sponge.Y S C)
    (ideal : pub.sponge.ideal = some (Sponge.answerOf fs)) (sizes : drawBytes30 ≤ C)
    (three : 3 ≤ S) (apart : blocks.Apart) {total : ℕ} (inside : 587 ≤ total) :
    ∃ point : Prefix (Key30.Wire r E) (Option Coord → CodeSlot E) total,
      587 ≤ point.rest.length ∧
        (∀ k ≤ 587, point.wire k = stagePage30 r pub proof messages tLast eLast k) ∧
        Readings30 r pub proof messages (Sponge.answerOf fs) blocks point := by
  obtain ⟨point, long, reads⟩ := exists_readings30 (E := E) member layout accepted terminalSetup
    decoded fs ideal sizes three apart (stagePage30 r pub proof messages tLast eLast 0) inside
  exact ⟨Prefix.mapWire (fun k _ => stagePage30 r pub proof messages tLast eLast k) point,
    by rw [Prefix.mapWire_length]; exact long,
    fun k le => Prefix.mapWire_wire _ _ (le.trans long), Readings30.mapWire _ reads⟩

end NightstreamFPrime.Spec.Compression.Akita.Replay
