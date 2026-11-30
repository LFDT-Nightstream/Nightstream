import NightstreamFPrime.Spec.Compression.Akita.Extract.OffLink
import NightstreamFPrime.Spec.Compression.Akita.Extract.LiftComplete
import NightstreamFPrime.Spec.Compression.Akita.Extract.TraceComplete

/-! The honest prover of the checks of one level of Akita with the fit at one fold challenge
vector (ePrint 2026/1983, revision of 2026-11-23, Definition 10.5 and Lemma 10.7, with
Theorem 10.9).

`offLevel_wins`, `stateLevel_wins`, `liftLevel_wins`, `traceLevel_wins` and `terminal_passed`
take the fit conditions for each fold challenge vector of the family. The honest prover with the
response nonce search of Lemma 10.7 has the fit only at the fold challenges of the nonce that it
selects. The theorems of this file have the admission (Definition 10.5) of the response at one
fold challenge vector as a hypothesis:

- `offLevel_admitted`: `Enc` of the response of each group of an offloaded root fold.
- `stateLevel_admitted`: `Enc` of the response of each group of a fold with commitment states.
- `liftLevel_admitted`: `Enc` of the response of a packing fold.
- `traceLevel_admitted`: `Enc` and the condition of the norm route of the response of a trace
  level.
- `terminal_admitted`: the bound of the norm route of the clear response of the terminal at the
  fold challenges of the table of the oracle; the message after these fold challenges has this
  clear response. -/

set_option autoImplicit false

namespace NightstreamFPrime.Spec.Compression.Akita.Extract

open scoped BigOperators
open NightstreamFPrime.Spec.Compression.Lib (mle eqAt)
open NightstreamFPrime.Spec.Checkpoint

local instance : Fact (Nat.Prime fieldModulus) := ⟨FieldPrime.fieldModulus_natPrime⟩

attribute [local instance low] Classical.propDecidable

section Groups

variable {n : ℕ} {B : Batch (Fin n)} {E : Type} [Field E] [Fintype E]
  {Slot : Type} [DecidableEq E] [Algebra Zq E] {Wire Coord : Type}
  {β : ∀ g, Module.Basis (Fin (B.planes g)) Zq E} {key : (g : Fin n) → Key (B.shape g)}
  {openKey : B.OpenKey} {claim : Wire → B.Claim E} {μ : ℕ} {cells : B.cells ≤ 2 ^ μ}
  {base digits : ℕ} {room : B.quotientRoom digits ≤ 2 ^ μ} {batch : ℕ}
  {rowsFit : B.rowCount + 1 ≤ 2 ^ batch} {block : B.Block → Coord}
  {decode : (g : Fin n) → Slot → Option (Rq (B.carrierDegree g))} {read : Reader Wire}
  {mass : Fin n → ℕ} {start ν : ℕ} {flat : Table}
  {scan : ∀ (wire : Wire) (challenge : B.Challenge),
    SetupScan (Batch.liftedReduction β ((claim wire).statement key openKey) challenge μ cells base
      digits room batch rowsFit) ν flat}

/-- `offLevel_wins` with the admission of the responses at the fold challenge vector `c` only:
`encodable` is `Enc` of the response of each group (Akita Definition 10.5). -/
theorem offLevel_admitted {sendable : (M : Type) → M → Prop} {slots width cap : ℕ}
    (sends : Sends sendable E width cap) (range : rangeWidth base ≤ width) (four : 4 ≤ width)
    (space : 2 < slots) (shape : ∀ g, (B.shape g).Honest)
    (radix : ∀ g, Radix (B.fold g).responseBase)
    (certified : ∀ g, (B.fold g).responseBase ≤ (B.shape g).certifiedBase)
    (path : PathFits B.openDegree (1 * B.openRank) B.chain)
    (uniform : ∀ g, (B.shape g).certifiedBase = base) (digit : Radix base)
    (covers : fieldModulus ≤ base ^ digits)
    {table : Fin n → Table} {point : (g : Fin n) → Point (B.opening g) E} {weight : Fin n → E}
    {wire : Wire} (ready : claim wire = Batch.honestClaim β key openKey table point weight)
    {c : (b : B.Block) → Rq (B.carrierDegree b.1)}
    (encodable : ∀ g, Encodable (B.fold g).responseBase (B.fold g).responseDigits
      (response (B.opening g) (fun i => c ⟨g, i⟩) (commit (key g) (table g)).2.source)) :
    (∀ x, B.quotientRoom digits ≤ x →
        batchNext β key openKey μ cells base digits table point weight (fun g i => c ⟨g, i⟩) x =
          0) ∧
      WinsAt sendable slots
        ((offBatch β key openKey claim μ cells base digits room batch rowsFit block decode read
          mass start ν flat scan).check wire c
          (batchNext β key openKey μ cells base digits table point weight fun g i => c ⟨g, i⟩))
        (offloadDraws μ base B.compressed ν) 0 fun result _ _ =>
          ∃ r2 ρ : List E, r2.length = μ ∧ ρ.length = ν ∧
            result = some ((r2, mle r2 (lifted E
              (batchNext β key openKey μ cells base digits table point weight
                fun g i => c ⟨g, i⟩))), (ρ, mle ρ (lifted E flat))) := by
  have satisfies := Batch.honestClaim_satisfies (β := β) (key := key) (openKey := openKey) table
    point weight (fun g i => c ⟨g, i⟩) shape radix certified path encodable
  rw [← ready] at satisfies
  have wins := offBatch_winsAt (fits := cells) (room := room) (batch := batch)
    (rowsFit := rowsFit) (block := block) (decode := decode) (read := read) (mass := mass)
    (start := start) (ν := ν) (flat := flat) (scan := scan) sends range four uniform digit covers
    space satisfies
  rw [ready] at wins
  exact ⟨fun x large => FlatRelation.completion_of_le _
    (Batch.flatRelation_counts β _ _ μ cells digits) _
    ((Batch.flatRelation_quotientEnd β _ _ μ cells digits).trans_le large), wins⟩

/-- `stateLevel_wins` with the admission of the responses at the fold challenge vector `c` only:
`encodable` is `Enc` of the response of each group for its commitment state (Akita
Definition 10.5). -/
theorem stateLevel_admitted {sendable : (M : Type) → M → Prop} {slots width cap : ℕ}
    (sends : Sends sendable E width cap) (range : rangeWidth base ≤ width) (four : 4 ≤ width)
    (positive : 0 < slots)
    (opening : ∀ g, Base (B.shape g).openingBase (B.shape g).openingDigits)
    (bounded : ∀ g, (B.shape g).openingBase ≤ (B.shape g).certifiedBase)
    (radix : ∀ g, Radix (B.fold g).responseBase)
    (certified : ∀ g, (B.fold g).responseBase ≤ (B.shape g).certifiedBase)
    (path : PathFits B.openDegree (1 * B.openRank) B.chain)
    (uniform : ∀ g, (B.shape g).certifiedBase = base) (digit : Radix base)
    (covers : fieldModulus ≤ base ^ digits)
    {state : (g : Fin n) → (B.shape g).Payload × Decommitment (B.shape g)}
    (opens : ∀ g, ∃ table, (state g).2.Opens (key g) (state g).1 table)
    {point : (g : Fin n) → Point (B.opening g) E} {weight : Fin n → E}
    {wire : Wire} (ready : claim wire = Batch.stateClaim β openKey state point weight)
    {c : (b : B.Block) → Rq (B.carrierDegree b.1)}
    (encodable : ∀ g, Encodable (B.fold g).responseBase (B.fold g).responseDigits
      (response (B.opening g) (fun i => c ⟨g, i⟩) (state g).2.source)) :
    (∀ x, B.quotientRoom digits ≤ x →
        stateNext β key openKey μ cells base digits state point weight (fun g i => c ⟨g, i⟩) x =
          0) ∧
      WinsAt sendable slots
        ((liftBatch β key openKey claim μ cells base digits room batch rowsFit block decode read
          mass start).check wire c
          (stateNext β key openKey μ cells base digits state point weight fun g i => c ⟨g, i⟩))
        (foldDraws μ base B.compressed) 0 fun result _ place => place ≤ 1 ∧
          ∃ r2 : List E, r2.length = μ ∧ result = some (r2, mle r2 (lifted E
            (stateNext β key openKey μ cells base digits state point weight
              fun g i => c ⟨g, i⟩))) := by
  have satisfies := Batch.stateClaim_satisfies (β := β) (key := key) (openKey := openKey) state
    point weight (fun g i => c ⟨g, i⟩) opening bounded radix certified path opens encodable
  rw [← ready] at satisfies
  have wins := liftBatch_winsAt (cells := cells) (room := room) (batch := batch)
    (rowsFit := rowsFit) (block := block) (decode := decode) (read := read) (mass := mass)
    (start := start) sends range four uniform digit covers positive satisfies
  rw [ready] at wins
  exact ⟨fun x large => FlatRelation.completion_of_le _
    (Batch.flatRelation_counts β _ _ μ cells digits) _
    ((Batch.flatRelation_quotientEnd β _ _ μ cells digits).trans_le large), wins⟩

end Groups

section Lift

variable {S : Shape} {O : OpeningShape S} {fold : Descriptor} {E : Type} [Field E] [Fintype E]
  [Algebra Zq E] {Slot : Type} [DecidableEq E]
  {β : Module.Basis (Fin O.planes) Zq E} {key : Key S} {openKey : OpeningKey O}
  {Wire Coord : Type} {claim : Wire → Claim O E} {μ : ℕ}
  {cells : O.cells fold ≤ 2 ^ μ} {digits : ℕ} {room : O.quotientRoom fold digits ≤ 2 ^ μ}
  {batch : ℕ} {rowsFit : O.rowCount + 1 ≤ 2 ^ batch} {block : Fin S.blocks → Coord}
  {decode : Slot → Option (Rq O.carrierDegree)} {read : Reader Wire} {weight start : ℕ}

/-- `liftLevel_wins` with the admission of the response at the fold challenge vector `c` only:
`encodable` is `Enc` of the response (Akita Definition 10.5). -/
theorem liftLevel_admitted {sendable : (M : Type) → M → Prop} {slots width cap : ℕ}
    (sends : Sends sendable E width cap) (range : rangeWidth S.certifiedBase ≤ width)
    (four : 4 ≤ width) (positive : 0 < slots) (shape : S.Bounded)
    (radix : Radix fold.responseBase) (certified : fold.responseBase ≤ S.certifiedBase)
    (path : PathFits O.openDegree (1 * O.openRank) O.chain) (base : Radix S.certifiedBase)
    (covers : fieldModulus ≤ S.certifiedBase ^ digits)
    {source : Fin S.blocks → S.Source} {point : Point O E} {wire : Wire}
    (ready : claim wire = sourceClaim β key openKey source point)
    {c : Fin S.blocks → Rq O.carrierDegree}
    (encodable : Encodable fold.responseBase fold.responseDigits (response O c source)) :
    (∀ x, O.quotientRoom fold digits ≤ x →
        liftNext β key openKey fold μ cells digits source point c x = 0) ∧
      WinsAt sendable slots
        ((liftFold β key openKey claim μ cells digits room batch rowsFit block decode read weight
          start).check wire c (liftNext β key openKey fold μ cells digits source point c))
        (foldDraws μ S.certifiedBase (O.compressed fold)) 0 fun result _ place => place ≤ 1 ∧
          ∃ r2 : List E, r2.length = μ ∧ result = some (r2, mle r2
            (lifted E (liftNext β key openKey fold μ cells digits source point c))) := by
  have satisfies := sourceClaim_satisfies (β := β) (key := key) (openKey := openKey)
    (fold := fold) source point c shape radix certified path encodable
  rw [← ready] at satisfies
  have wins := liftFold_winsAt (cells := cells) (room := room) (batch := batch)
    (rowsFit := rowsFit) (block := block) (decode := decode) (read := read) (weight := weight)
    (start := start) sends range four base covers positive satisfies
  rw [ready] at wins
  exact ⟨fun x large => FlatRelation.completion_of_le _
    (flatRelation_counts β _ c μ cells digits) _
    ((flatRelation_quotientEnd β _ c μ cells digits).trans_le large), wins⟩

end Lift

section Trace

variable {S : Shape} {O : OpeningShape S} {fold : Descriptor} {E : Type} [Field E]
  [Algebra Zq E] [Degree2 E] {m : ℕ} {Slot : Type}

/-- `traceLevel_wins` with the admission of the response at the fold challenge vector `c` only:
`encodable` is `Enc` of the response and `admitted` is the condition of the norm route (Akita
Definition 10.5). -/
theorem traceLevel_admitted {Brk Wire Coord : Type}
    {B : Tier (Fin S.blocks) (fun _ => Rq S.innerDegree) (TraceClaim O E) Brk (Witness O fold)
      (Weak O) Wire Coord Slot (Option (List E × E)) Table}
    {key : Key S} {openKey : OpeningKey O} {admissible : S.Source → Prop} {draws ν slots : ℕ}
    {sendable : (M : Type) → M → Prop}
    (level : ∀ (wire : Wire) (c : Fin S.blocks → Rq S.innerDegree) (w : Witness O fold),
      w.TraceSatisfies ((B.claim wire).statement key openKey) c →
      admissible (gadget fold.responseBase w.response) →
      WinsAt sendable slots (B.check wire c w.flat) draws 0 fun result _ place =>
        place ≤ 1 ∧ ∃ r2 : List E, r2.length = ν + 1 ∧
          result = some (r2, mle r2 (lifted E w.flat)))
    (quarter : 4 * m = S.innerDegree) (shape : S.Bounded) (unit : IsUnit ((2 * m : ℕ) : Zq))
    (radix : Radix fold.responseBase) (certified : fold.responseBase ≤ S.certifiedBase)
    (path : PathFits O.openDegree (1 * O.openRank) O.chain)
    (wide : S.innerDegree ≤ O.subcolumns * O.openDegree) {g : ℕ → E}
    {block position pack : List E} (blocks : S.blocks ≤ 2 ^ block.length)
    (length : S.blockLength = 2 ^ position.length) (width : 2 * m = 2 ^ pack.length)
    (live : ∀ cell, S.blocks * (S.blockLength * (2 * m)) ≤ cell → g cell = 0) {θ : E}
    {wire : Wire}
    (ready : B.claim wire = honestTraceClaim quarter key openKey g block position pack θ)
    {c : Fin S.blocks → Rq S.innerDegree}
    (encodable : Encodable fold.responseBase fold.responseDigits
      (traceResponse c (traceSource quarter g)))
    (admitted : admissible (traceResponse c (traceSource quarter g))) :
    (∀ x, O.cells fold ≤ x → traceNext quarter key openKey fold g position c x = 0) ∧
      WinsAt sendable slots (B.check wire c (traceNext quarter key openKey fold g position c))
        draws 0 fun result _ place => place ≤ 1 ∧ ∃ r2 : List E, r2.length = ν + 1 ∧
          result = some (r2, mle r2
            (lifted E (traceNext quarter key openKey fold g position c))) := by
  have satisfies := honestTraceClaim_satisfies (fold := fold) quarter shape unit radix certified
    path wide blocks length width live θ key openKey c encodable
  rw [← ready] at satisfies
  refine ⟨fun x large => Witness.flat_of_le _ large, level wire c _ satisfies ?_⟩
  show admissible (gadget fold.responseBase
    (decompose fold.responseBase (traceResponse c (traceSource quarter g))))
  rw [gadget_decompose_of_encodable radix encodable]
  exact admitted

end Trace

section Last

variable {S : Shape} {E : Type} [Field E]
  {Slot : Type} [Fintype Slot] [Nonempty Slot]
  [Algebra Zq E] [Degree2 E] {Wire Coord : Type}
  {total : ℕ} {accept : Prefix Wire (Option Coord → Slot) total → Prop}
  {table : Prefix Wire (Option Coord → Slot) total → Option Coord → Slot} {route : Route}
  {L : Terminal S E Wire Coord Slot total route} {statementOf : Wire → TerminalStatement S E}
  {partialsOf : Wire → Fin S.blocks → Rq S.innerDegree} {m : ℕ}
  {sendable : (M : Type) → M → Prop} {slots : ℕ}

/-- `terminal_passed` with the bound of the norm route at the fold challenges of the table of the
oracle only: `short` is the bound for the clear response `z = Σ_i c_i·s_i` at the fold challenges
`c_i` that the answer after `early` decodes to (Akita Definition 10.5 at the terminal). The
message after these fold challenges has the response `z` (Akita Figure 4, step 6). -/
theorem terminal_admitted {read : Reader Wire} (carries : Carries sendable slots read L.response)
    {first : Wire} {early : List ((Option Coord → Slot) × Wire)}
    (on : OnPath accept table first early) (starts : early.length = L.start)
    (inside : L.start < total)
    (reads : ∀ point, L.read point = statementOf (point.wire L.start))
    (clears : ∀ point, L.partials point = partialsOf (point.wire L.start))
    (decodes : ∀ input i, (L.decode (table input (L.slot i))).isSome)
    (worked : ∀ input, table input none ∈ workZeros Slot 57)
    (tried : L.nonce (lastWire first early) < responseTries) (quarter : 4 * m = S.innerDegree)
    (shape : S.Bounded) (unit : IsUnit ((2 * m : ℕ) : Zq))
    {g : ℕ → E} {block position pack : List E} (blocks : S.blocks ≤ 2 ^ block.length)
    (length : S.blockLength = 2 ^ position.length) (width : 2 * m = 2 ^ pack.length)
    (live : ∀ cell, S.blocks * (S.blockLength * (2 * m)) ≤ cell → g cell = 0) {θ : E}
    (stated : statementOf (lastWire first early) =
      TerminalStatement.ofPoint quarter L.matrix
        (fun i => L.matrix.mulVec (traceSource quarter g i)) block position pack θ
        (θ * mle (pack ++ (position ++ block)) g))
    (cleared : partialsOf (lastWire first early) =
      fun i => traceContract (subfield (E := E) quarter).toRingHom
        (fun x : Fin S.blockLength => eqAt position x)
        (gadget S.sourceBase (traceSource quarter g i)))
    (short : route.Short L.bound (traceResponse
      (fun i => (L.decode (answer table first early (L.slot i))).getD 0)
      (traceSource quarter g))) :
    ∃ later, OnPath accept table first (early ++ later) ∧ (early ++ later).length = total ∧
      (∀ stage : Prefix Wire (Option Coord → Slot) total, stage.first = first →
        stage.rest = early ++ later → L.Passed stage) ∧
      ∃ wire rest, later = (answer table first early, wire) :: rest ∧
        L.response wire = traceResponse
          (fun i => (L.decode (answer table first early (L.slot i))).getD 0)
          (traceSource quarter g) := by
  obtain ⟨reply, answered⟩ : ∃ reply, reply = answer table first early := ⟨_, rfl⟩
  have room : early.length ≤ total := by omega
  have decoded : ∀ i,
      L.decode (reply (L.slot i)) = some ((L.decode (reply (L.slot i))).getD 0) :=
    fun i => Extract.decoded (by
      rw [answered, answer_eq table first room]
      exact decodes _ i)
  obtain ⟨c, challenged⟩ : ∃ c : Fin S.blocks → Rq S.innerDegree,
      c = fun i => (L.decode (reply (L.slot i))).getD 0 := ⟨_, rfl⟩
  obtain ⟨wire, sent, _, _⟩ := carries (traceResponse c (traceSource quarter g)) []
    (Nat.zero_le _) (by simp)
  have on' := on.snoc (by omega) wire
  rw [← answered] at on'
  obtain ⟨rest, filled, whole⟩ := on'.fill
    (by rw [List.length_append, List.length_singleton]; omega)
  rw [List.append_assoc, List.singleton_append] at filled whole
  refine ⟨(reply, wire) :: rest, filled, whole, fun stage rooted head => ?_, wire, rest,
    by rw [answered], by rw [sent, challenged, answered]⟩
  have replied : stage.reply L.start = some reply := stage.reply_of head starts.symm
  have responded : stage.wire (L.start + 1) = wire :=
    stage.wire_of head (congrArg (· + 1) starts.symm)
  have claimed : (stage.take L.start).wire L.start = lastWire first early := by
    rw [Prefix.wire_take le_rfl, ← starts, ← rooted]
    exact Prefix.wire_length head
  have fold : L.challenge stage = c := by
    funext i
    show ((stage.reply L.start).bind fun reply => L.decode (reply (L.slot i))).getD 0 = c i
    rw [replied, challenged]
    rfl
  have statement : L.statement stage = TerminalStatement.ofPoint quarter L.matrix
      (fun i => L.matrix.mulVec (traceSource quarter g i)) block position pack θ
      (θ * mle (pack ++ (position ++ block)) g) := by
    show ({ L.read (stage.take L.start) with matrix := L.matrix } : TerminalStatement S E) = _
    rw [reads, claimed, stated]
    rfl
  have clear : L.clear stage = fun i => traceContract (subfield (E := E) quarter).toRingHom
      (fun x : Fin S.blockLength => eqAt position x)
      (gadget S.sourceBase (traceSource quarter g i)) := by
    show L.partials (stage.take L.start) = _
    rw [clears, claimed, cleared]
  have zero : reply none ∈ workZeros Slot L.foldBits :=
    Tier.path_worked filled (later := []) (by rw [head, List.append_nil]) worked
      (index := L.start) (by rw [whole]; omega) (foldWorkBits_le _ _) reply replied
  have counted : stage.wire L.start = lastWire first early := by
    rw [← starts, ← rooted]
    exact Prefix.wire_length head
  refine ⟨⟨reply, replied, zero, fun i => Option.isSome_iff_exists.mpr ⟨_, decoded i⟩⟩, ?_, ?_,
    counted ▸ tried⟩
  · rw [statement, clear, fold, responded, sent]
    exact terminal_accepts
      (st := TerminalStatement.ofPoint quarter L.matrix
        (fun i => L.matrix.mulVec (traceSource quarter g i)) block position pack θ
        (θ * mle (pack ++ (position ++ block)) g))
      (traceSource quarter g) c (fun _ => rfl) (congrArg (θ * ·)
        (traceScalar_source quarter shape unit block position pack blocks length width live))
  · rw [responded, sent, challenged, answered]
    exact short

end Last

end NightstreamFPrime.Spec.Compression.Akita.Extract
