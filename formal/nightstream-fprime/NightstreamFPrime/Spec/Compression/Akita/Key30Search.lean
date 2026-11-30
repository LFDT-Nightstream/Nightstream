import NightstreamFPrime.Spec.Compression.Akita.Key30Accept
import NightstreamFPrime.Spec.Compression.Akita.Extract.FitAt
import NightstreamFPrime.Spec.Compression.Akita.Extract.LinkRenonce
import NightstreamFPrime.Spec.Compression.Akita.Replay.EncodeGolomb
import NightstreamFPrime.Spec.Compression.Akita.Replay.HonestBytes

/-! The model honest prover of the opening of a row of `key30.aks` with the response nonce search
of Akita Lemma 10.7 (ePrint 2026/1983, revision of 2026-11-23, Definition 10.5, Lemma 10.7,
Section 5.4, Figure 4 and Theorem 10.9; `first_jointly_accepted_nonce` of
`crates/akita-prover/src/protocol/fold_grind.rs`).

- `pick default P` is a value with `P` when one exists. `rootStep`, `offStep`, `packStep`,
  `traceStep`, `terminalStep` and `lastStep` pick the later messages of the honest prover through
  one level: the conclusions of `rootLink`, `offLink_extra`, `packLink`, `traceLink`,
  `terminalLink` and `terminal_admitted`. Each step reads the table of the oracle only through
  `OnPath` and the answer after its first prefix. `offStep` and `lastStep` also fix the data that
  the code sends and the byte verifier reads: the opening payload of the claim of the next level
  in the last message of the offloaded fold, and the clear response after the fold challenges of
  the terminal (Figure 4, steps 3 and 6).
- `setLastNonce moves n` is `moves` with the nonce `n` in its last wire message, and `okAt` is the
  condition of the search on a nonce: the admission of the response at the fold challenges of the
  table after the prefix with this nonce, and a free condition `probe` on the prefix.
- `Search30` has the inputs of the prover: the data `o` of `Tower`, the tables of the key
  polynomial, `W` and `V`, the first message, `probe` and the numbers of the payload of `z`.
- `admits₀` to `admitsL` are the admission conditions of Definition 10.5 at one fold challenge
  vector: `Enc` of the responses, the norm limits of the levels 5 and 6, and at the terminal the
  norm limit and `Golomb.Fits` of the centered coefficients `zCentered30` (`Enc_term`).
- `step₁` to `step₁₀`, `nonce₀` to `nonceL` and `witness₀` to `witness₆` are the honest prover
  `honest30` in ten steps with eight searches: after the prefix through the message before the
  fold challenges of a level, the nonce of this message is `firstNonce` of `okAt`. Step 2 sends
  `openPayload₁`, the opening payload of the claim of level 1.
- `Admitted30`: at each of the eight fold stages a nonce below `responseTries` has `okAt`. -/

set_option autoImplicit false

namespace NightstreamFPrime.Spec.Compression.Akita

open scoped BigOperators
open NightstreamFPrime.Spec.Compression.Lib (mle eqAt)

local instance : Fact (Nat.Prime fieldModulus) := ⟨FieldPrime.fieldModulus_natPrime⟩

attribute [local instance low] Classical.propDecidable

namespace Extract

section Pick

/-- A value with `P` when one exists, and `default` otherwise. -/
noncomputable def pick {α : Type} (default : α) (P : α → Prop) : α :=
  if found : ∃ x, P x then Classical.choose found else default

theorem pick_spec {α : Type} {default : α} {P : α → Prop} (found : ∃ x, P x) :
    P (pick default P) := by
  unfold pick
  rw [dite_eq_left found]
  exact Classical.choose_spec found

theorem pick_congr {α : Type} {default : α} {P Q : α → Prop} (same : ∀ x, P x ↔ Q x) :
    pick default P = pick default Q := by
  rw [show P = Q from funext fun x => propext (same x)]

end Pick

section Nonce

variable {Data F Reply : Type} {slots width cap : ℕ}

/-- The nonce `n` as a number of 32 bits. -/
def nonceOf (n : ℕ) : Fin (2 ^ 32) := ⟨n % 2 ^ 32, Nat.mod_lt _ (Nat.two_pow_pos 32)⟩

theorem nonceOf_val {n : ℕ} (small : n < responseTries) : (nonceOf n : ℕ) = n :=
  Nat.mod_eq_of_lt (small.trans (by decide))

/-- The moves with the nonce `n` in the last wire message. -/
def setLastNonce (moves : List (Reply × Page Data F slots width cap)) (n : ℕ) :
    List (Reply × Page Data F slots width cap) :=
  moves.dropLast ++
    (moves.getLast?.map fun m => [(m.1, { m.2 with nonce := nonceOf n })]).getD []

theorem setLastNonce_concat (moves : List (Reply × Page Data F slots width cap))
    (move : Reply × Page Data F slots width cap) (n : ℕ) :
    setLastNonce (moves ++ [move]) n = moves ++ [(move.1, { move.2 with nonce := nonceOf n })] := by
  simp [setLastNonce]

/-- The condition of the response nonce search on the nonce `n` of the last message of `before`:
the admission `admits` of the response at the fold challenges `challenge` of the prefix with this
nonce, and the free condition `probe` on the first message and the later messages. -/
def okAt {Challenge : Type}
    (challenge : List (Reply × Page Data F slots width cap) → Challenge)
    (admits : Challenge → Prop)
    (probe : Page Data F slots width cap → List (Page Data F slots width cap) → Prop)
    (first : Page Data F slots width cap) (before : List (Reply × Page Data F slots width cap))
    (n : ℕ) : Prop :=
  admits (challenge (setLastNonce before n)) ∧ probe first ((setLastNonce before n).map Prod.snd)

end Nonce

section Causal

theorem pick_or {α : Type} (default : α) (P : α → Prop) :
    P (pick default P) ∨ pick default P = default := by
  unfold pick
  split
  · exact Or.inl (Classical.choose_spec ‹_›)
  · exact Or.inr rfl

/-- The moves of a step that picks moves of the length `N` have at most `N` moves. -/
theorem pick_length {α β : Type} {P : α → Prop} {default : α} (later : α → List β)
    (early : List β) {N : ℕ} (len : ∀ x, P x → (early ++ later x).length = N)
    (short : (early ++ later default).length ≤ N) :
    (early ++ later (pick default P)).length ≤ N := by
  rcases pick_or default P with found | same
  · exact le_of_eq (len _ found)
  · rw [same]
    exact short

theorem setLastNonce_length {Data F Reply : Type} {slots width cap : ℕ}
    (moves : List (Reply × Page Data F slots width cap)) (n : ℕ) :
    (setLastNonce moves n).length = moves.length := by
  rcases List.eq_nil_or_concat' moves with rfl | ⟨init, last, rfl⟩
  · rfl
  · rw [setLastNonce_concat]
    simp

variable {Wire Reply : Type} [Nonempty Reply] {total : ℕ}
  {accept : Prefix Wire Reply total → Prop} {table table' : Prefix Wire Reply total → Reply}

theorem pointPath_table_congr (proof : ℕ → Wire) : ∀ level,
    (∀ p : Prefix Wire Reply total, p.rest.length < level → table p = table' p) →
      pointPath total accept proof table level = pointPath total accept proof table' level
  | 0, _ => rfl
  | level + 1, agree => by
      have earlier := pointPath_table_congr proof level fun p below =>
        agree p (Nat.lt_succ_of_lt below)
      have short := pointPath_length_le (accept := accept) (table := table) proof level
      show (transcript total accept).step proof (pointPath total accept proof table level)
          (table (pointPath total accept proof table level)) =
        (transcript total accept).step proof (pointPath total accept proof table' level)
          (table' (pointPath total accept proof table' level))
      rw [← earlier, agree _ (Nat.lt_succ_of_le short)]

/-- A prefix is on the path of two tables that agree on the shorter prefixes. -/
theorem OnPath.table_congr {first : Wire} {moves : List (Reply × Wire)}
    (agree : ∀ p : Prefix Wire Reply total, p.rest.length < moves.length → table p = table' p) :
    OnPath accept table first moves ↔ OnPath accept table' first moves := by
  unfold OnPath
  refine forall_congr' fun proof => ?_
  rw [pointPath_table_congr proof moves.length agree]

theorem answer_table_congr {bound : ℕ}
    (agree : ∀ p : Prefix Wire Reply total, p.rest.length < bound → table p = table' p)
    (first : Wire) {moves : List (Reply × Wire)} (short : moves.length < bound) :
    answer table first moves = answer table' first moves := by
  unfold answer
  split_ifs
  · exact agree _ short
  · rfl

end Causal

section Steps

variable {E : Type} [Field E] [Fintype E] [Algebra Zq E] {Slot : Type} [Fintype Slot]
  [Nonempty Slot] {Wire Coord : Type} [Fintype Coord] [DecidableEq Coord] {total : ℕ}
  (accept : Prefix Wire (Option Coord → Slot) total → Prop)
  (table : Prefix Wire (Option Coord → Slot) total → Option Coord → Slot) (first : Wire)
  (early : List ((Option Coord → Slot) × Wire))

/-- The message of the honest prover after a batching root at the stage `start`: the weights and
the message with the claim `target ϑ` of the fold `T` (the conclusion of `rootLink`). -/
noncomputable def rootStep {count : ℕ} {B : Batch (Fin count)}
    {key : (g : Fin count) → Key (B.shape g)} {openKey : B.OpenKey} {mass : Fin count → ℕ}
    {Result Source : Type}
    (T : Tier B.Block (fun b => Rq (B.carrierDegree b.1)) (B.Claim E)
      (B.LevelBreak key openKey fun g => 2 * (2 * mass g) * (B.fold g).sourceBound (B.shape g))
      B.Witness B.Weak Wire Coord Slot Result Source)
    (read : Reader Wire) (start : ℕ) (commit : Wire → (g : Fin count) → (B.shape g).Payload)
    (value : Wire → Fin count → E) (place : Wire → Fin count → List E)
    (target : (Fin count → E) → B.Claim E) : (Fin count → E) × Wire :=
  pick (0, first) fun x => T.claim x.2 = target x.1 ∧ read.nonce x.2 < responseTries ∧
    OnPath accept table first (early ++ [(answer table first early, x.2)]) ∧
    ∀ stage : Prefix Wire (Option Coord → Slot) total, stage.first = first →
      (∃ rest, stage.rest = early ++ (answer table first early, x.2) :: rest) →
      start < stage.rest.length ∧
        RootLinked T start commit value place
          ((claimsRoot (Coord := Coord) (Slot := Slot) (total := total) start read value
            place).weights stage) stage

/-- The later messages of the honest prover through an offloaded level `T` (the conclusion of
`offLink_extra`). The datum `claimPayload` of the last message is `payload₁ ρ r2` for the points
`ρ`, `r2` of the step: for `key30.aks` the opening payload of the claim of level 1, which the code
sends in this message. -/
noncomputable def offStep {Block : Type} {Ring : Block → Type} {Stmt Brk Wit Wk : Type}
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

/-- The later messages of the honest prover through a level `T` whose next level is a packing
level (the conclusion of `packLink`). -/
noncomputable def packStep {Block : Type} {Ring : Block → Type} {Stmt Brk Wit Wk : Type}
    [∀ b, Zero (Ring b)] [Fintype Block] {S' : Shape} {O' : OpeningShape S'} {fold' : Descriptor}
    {Result' Source' : Type} {key' : Key S'} {openKey' : OpeningKey O'} {weight' : ℕ}
    (T : Tier Block Ring Stmt Brk Wit Wk Wire Coord Slot (Option (List E × E)) Table)
    (Next : Tier (Fin S'.blocks) (fun _ => Rq O'.carrierDegree) (Claim O' E)
      (LevelBreak key' openKey' (2 * (2 * weight') * fold'.sourceBound S')) (Witness O' fold')
      (Weak O') Wire Coord Slot Result' Source')
    (commit' : Wire → S'.Payload) (β' : Module.Basis (Fin O'.planes) Zq E) (source : Table) :
    List ((Option Coord → Slot) × Wire) × Point O' E :=
  pick ([], Point.ofSegments O' [] [] [] []) fun x =>
    OnPath accept table first (early ++ x.1) ∧ (early ++ x.1).length = Next.start ∧
    T.read.nonce (lastWire first (early ++ x.1)) < responseTries ∧
    Next.claim (lastWire first (early ++ x.1)) =
      sourceClaim β' key' openKey' (fun i => S'.embed (S'.pack source i)) x.2 ∧
    ∀ stage : Prefix Wire (Option Coord → Slot) total, stage.first = first →
      (∃ rest, stage.rest = (early ++ x.1) ++ rest) → T.Linked Next commit' stage

variable (table' : Prefix Wire (Option Coord → Slot) total → Option Coord → Slot)

theorem rootStep_congr {count : ℕ} {B : Batch (Fin count)}
    {key : (g : Fin count) → Key (B.shape g)} {openKey : B.OpenKey} {mass : Fin count → ℕ}
    {Result Source : Type}
    (T : Tier B.Block (fun b => Rq (B.carrierDegree b.1)) (B.Claim E)
      (B.LevelBreak key openKey fun g => 2 * (2 * mass g) * (B.fold g).sourceBound (B.shape g))
      B.Witness B.Weak Wire Coord Slot Result Source)
    (read : Reader Wire) (start : ℕ) (commit : Wire → (g : Fin count) → (B.shape g).Payload)
    (value : Wire → Fin count → E) (place : Wire → Fin count → List E)
    (target : (Fin count → E) → B.Claim E)
    (agree : ∀ p : Prefix Wire (Option Coord → Slot) total, p.rest.length < early.length + 1 →
      table p = table' p) :
    rootStep accept table first early T read start commit value place target =
      rootStep accept table' first early T read start commit value place target := by
  have answered := answer_table_congr agree first (Nat.lt_succ_self early.length)
  unfold rootStep
  refine pick_congr fun x => ?_
  rw [answered, OnPath.table_congr (table' := table')
    (moves := early ++ [(answer table' first early, x.2)]) fun p below =>
      agree p (by simpa using below)]

omit [Fintype E] in
theorem offStep_congr {Block : Type} {Ring : Block → Type} {Stmt Brk Wit Wk : Type}
    [∀ b, Zero (Ring b)] [Fintype Block] {B : Batch (Fin 2)} {P : Type}
    (T : Tier Block Ring Stmt Brk Wit Wk Wire Coord Slot (Option ((List E × E) × (List E × E)))
      Table)
    (commits : Wire → (g : Fin 2) → (B.shape g).Payload) (values : Wire → Fin 2 → E)
    (places : Wire → Fin 2 → List E) (commit : Wire → (B.shape 1).Payload) (μ ν : ℕ)
    (source flat : Table) (registry : (B.shape 0).Payload) (payload : (B.shape 1).Payload)
    (claimPayload : Wire → P) (payload₁ : List E → List E → P)
    (agree : ∀ p : Prefix Wire (Option Coord → Slot) total, p.rest.length < T.finish →
      table p = table' p) :
    offStep accept table first early T commits values places commit μ ν source flat registry
        payload claimPayload payload₁ =
      offStep accept table' first early T commits values places commit μ ν source flat registry
        payload claimPayload payload₁ := by
  unfold offStep
  refine pick_congr fun x => ⟨fun ⟨l₁, l₂, on, len, rest⟩ => ⟨l₁, l₂, ?_, len, rest⟩,
    fun ⟨l₁, l₂, on, len, rest⟩ => ⟨l₁, l₂, ?_, len, rest⟩⟩
  · exact (OnPath.table_congr fun p below => agree p (len ▸ below)).mp on
  · exact (OnPath.table_congr fun p below => agree p (len ▸ below)).mpr on

omit [Fintype E] in
theorem offStep_length {Block : Type} {Ring : Block → Type} {Stmt Brk Wit Wk : Type}
    [∀ b, Zero (Ring b)] [Fintype Block] {B : Batch (Fin 2)} {P : Type}
    (T : Tier Block Ring Stmt Brk Wit Wk Wire Coord Slot (Option ((List E × E) × (List E × E)))
      Table)
    (commits : Wire → (g : Fin 2) → (B.shape g).Payload) (values : Wire → Fin 2 → E)
    (places : Wire → Fin 2 → List E) (commit : Wire → (B.shape 1).Payload) (μ ν : ℕ)
    (source flat : Table) (registry : (B.shape 0).Payload) (payload : (B.shape 1).Payload)
    (claimPayload : Wire → P) (payload₁ : List E → List E → P)
    (short : early.length ≤ T.finish) :
    (early ++ (offStep accept table first early T commits values places commit μ ν source flat
      registry payload claimPayload payload₁).1).length ≤ T.finish :=
  pick_length Prod.fst early (fun _ found => found.2.2.2.1) (by simpa using short)

omit [Fintype E] in
theorem packStep_congr {Block : Type} {Ring : Block → Type} {Stmt Brk Wit Wk : Type}
    [∀ b, Zero (Ring b)] [Fintype Block] {S' : Shape} {O' : OpeningShape S'} {fold' : Descriptor}
    {Result' Source' : Type} {key' : Key S'} {openKey' : OpeningKey O'} {weight' : ℕ}
    (T : Tier Block Ring Stmt Brk Wit Wk Wire Coord Slot (Option (List E × E)) Table)
    (Next : Tier (Fin S'.blocks) (fun _ => Rq O'.carrierDegree) (Claim O' E)
      (LevelBreak key' openKey' (2 * (2 * weight') * fold'.sourceBound S')) (Witness O' fold')
      (Weak O') Wire Coord Slot Result' Source')
    (commit' : Wire → S'.Payload) (β' : Module.Basis (Fin O'.planes) Zq E) (source : Table)
    (agree : ∀ p : Prefix Wire (Option Coord → Slot) total, p.rest.length < Next.start →
      table p = table' p) :
    packStep accept table first early T Next commit' β' source =
      packStep accept table' first early T Next commit' β' source := by
  unfold packStep
  refine pick_congr fun x => ⟨fun ⟨on, len, rest⟩ => ⟨?_, len, rest⟩,
    fun ⟨on, len, rest⟩ => ⟨?_, len, rest⟩⟩
  · exact (OnPath.table_congr fun p below => agree p (len ▸ below)).mp on
  · exact (OnPath.table_congr fun p below => agree p (len ▸ below)).mpr on

omit [Fintype E] in
theorem packStep_length {Block : Type} {Ring : Block → Type} {Stmt Brk Wit Wk : Type}
    [∀ b, Zero (Ring b)] [Fintype Block] {S' : Shape} {O' : OpeningShape S'} {fold' : Descriptor}
    {Result' Source' : Type} {key' : Key S'} {openKey' : OpeningKey O'} {weight' : ℕ}
    (T : Tier Block Ring Stmt Brk Wit Wk Wire Coord Slot (Option (List E × E)) Table)
    (Next : Tier (Fin S'.blocks) (fun _ => Rq O'.carrierDegree) (Claim O' E)
      (LevelBreak key' openKey' (2 * (2 * weight') * fold'.sourceBound S')) (Witness O' fold')
      (Weak O') Wire Coord Slot Result' Source')
    (commit' : Wire → S'.Payload) (β' : Module.Basis (Fin O'.planes) Zq E) (source : Table)
    (short : early.length ≤ Next.start) :
    (early ++ (packStep accept table first early T Next commit' β' source).1).length ≤
      Next.start :=
  pick_length Prod.fst early (fun _ found => found.2.1) (by simpa using short)

variable [DecidableEq E] [Degree2 E]

/-- The later messages of the honest prover through a level `B` with the tensor reduction whose
next level has evaluation trace (the conclusion of `traceLink`). -/
noncomputable def traceStep {S : Shape} {O : OpeningShape S} {fold : Descriptor}
    {Ring Stmt Brk : Type} [Zero Ring] {S' : Shape} {O' : OpeningShape S'} {fold' : Descriptor}
    {Brk' Result' Source' : Type} {m' : ℕ}
    (B : Tier (Fin S.blocks) (fun _ => Ring) Stmt Brk (Witness O fold) (Weak O) Wire Coord Slot
      (Option (List E × E)) Table) (ν : ℕ)
    (Next : Tier (Fin S'.blocks) (fun _ => Rq S'.innerDegree) (TraceClaim O' E) Brk'
      (Witness O' fold') (Weak O') Wire Coord Slot Result' Source')
    (commit' : Wire → S'.Payload) (quarter' : 4 * m' = S'.innerDegree) (key' : Key S')
    (openKey' : OpeningKey O') (p s k : ℕ) (source : Table) :
    List ((Option Coord → Slot) × Wire) × List E × List E × List E × E :=
  pick ([], [], [], [], 0) fun x =>
    x.2.2.2.1.length = p ∧ x.2.2.1.length = s ∧ k ≤ x.2.1.length ∧
    OnPath accept table first (early ++ x.1) ∧ (early ++ x.1).length = Next.start ∧
    B.read.nonce (lastWire first (early ++ x.1)) < responseTries ∧
    Next.claim (lastWire first (early ++ x.1)) =
      honestTraceClaim quarter' key' openKey' (packed source) x.2.1 x.2.2.1 x.2.2.2.1
        x.2.2.2.2 ∧
    ∀ stage : Prefix Wire (Option Coord → Slot) total, stage.first = first →
      (∃ rest, stage.rest = (early ++ x.1) ++ rest) →
      (B.tensored ν).TraceLinked Next quarter' commit' stage

/-- The later messages of the honest prover through a level `B` with the tensor reduction before
the terminal `L` (the conclusion of `terminalLink`). -/
noncomputable def terminalStep {S : Shape} {O : OpeningShape S} {fold : Descriptor}
    {Ring Stmt Brk : Type} [Zero Ring] {S' : Shape} {m' : ℕ} {route : Route}
    (B : Tier (Fin S.blocks) (fun _ => Ring) Stmt Brk (Witness O fold) (Weak O) Wire Coord Slot
      (Option (List E × E)) Table) (ν : ℕ) (L : Terminal S' E Wire Coord Slot total route)
    (stateOf : Wire → Fin S'.blocks → Fin S'.innerRank → Rq S'.innerDegree)
    (statementOf : Wire → TerminalStatement S' E)
    (partialsOf : Wire → Fin S'.blocks → Rq S'.innerDegree) (quarter' : 4 * m' = S'.innerDegree)
    (p s k : ℕ) (source : Table) :
    List ((Option Coord → Slot) × Wire) × List E × List E × List E × E :=
  pick ([], [], [], [], 0) fun x =>
    x.2.2.2.1.length = p ∧ x.2.2.1.length = s ∧ k ≤ x.2.1.length ∧
    OnPath accept table first (early ++ x.1) ∧ (early ++ x.1).length = L.start ∧
    B.read.nonce (lastWire first (early ++ x.1)) < responseTries ∧
    statementOf (lastWire first (early ++ x.1)) =
      TerminalStatement.ofPoint quarter' L.matrix
        (fun i => L.matrix.mulVec (traceSource quarter' (packed source : ℕ → E) i))
        x.2.1 x.2.2.1 x.2.2.2.1 x.2.2.2.2
        (x.2.2.2.2 * mle (x.2.2.2.1 ++ (x.2.2.1 ++ x.2.1)) (packed source)) ∧
    partialsOf (lastWire first (early ++ x.1)) =
      (fun i => traceContract (subfield (E := E) quarter').toRingHom
        (fun x' : Fin S'.blockLength => eqAt x.2.2.1 x')
        (gadget S'.sourceBase (traceSource quarter' (packed source : ℕ → E) i))) ∧
    ∀ stage : Prefix Wire (Option Coord → Slot) total, stage.first = first →
      (∃ rest, stage.rest = (early ++ x.1) ++ rest) →
      Terminal.Linked (B.tensored ν) L quarter' stateOf stage

/-- The last messages of the honest prover after the fold challenges of the terminal `L`, whose
first message has the response `z` (the conclusion of `terminal_admitted`). -/
noncomputable def lastStep {S : Shape} {route : Route} (L : Terminal S E Wire Coord Slot total
    route) (z : S.Source) :
    List ((Option Coord → Slot) × Wire) :=
  pick [] fun later => OnPath accept table first (early ++ later) ∧
    (early ++ later).length = total ∧
    (∀ stage : Prefix Wire (Option Coord → Slot) total, stage.first = first →
      stage.rest = early ++ later → L.Passed stage) ∧
    ∃ wire rest, later = (answer table first early, wire) :: rest ∧ L.response wire = z

theorem traceStep_congr {S : Shape} {O : OpeningShape S} {fold : Descriptor}
    {Ring Stmt Brk : Type} [Zero Ring] {S' : Shape} {O' : OpeningShape S'} {fold' : Descriptor}
    {Brk' Result' Source' : Type} {m' : ℕ}
    (B : Tier (Fin S.blocks) (fun _ => Ring) Stmt Brk (Witness O fold) (Weak O) Wire Coord Slot
      (Option (List E × E)) Table) (ν : ℕ)
    (Next : Tier (Fin S'.blocks) (fun _ => Rq S'.innerDegree) (TraceClaim O' E) Brk'
      (Witness O' fold') (Weak O') Wire Coord Slot Result' Source')
    (commit' : Wire → S'.Payload) (quarter' : 4 * m' = S'.innerDegree) (key' : Key S')
    (openKey' : OpeningKey O') (p s k : ℕ) (source : Table)
    (agree : ∀ point : Prefix Wire (Option Coord → Slot) total,
      point.rest.length < Next.start → table point = table' point) :
    traceStep accept table first early B ν Next commit' quarter' key' openKey' p s k source =
      traceStep accept table' first early B ν Next commit' quarter' key' openKey' p s k
        source := by
  unfold traceStep
  refine pick_congr fun x => ⟨fun ⟨l₁, l₂, l₃, on, len, rest⟩ => ⟨l₁, l₂, l₃, ?_, len, rest⟩,
    fun ⟨l₁, l₂, l₃, on, len, rest⟩ => ⟨l₁, l₂, l₃, ?_, len, rest⟩⟩
  · exact (OnPath.table_congr fun q below => agree q (len ▸ below)).mp on
  · exact (OnPath.table_congr fun q below => agree q (len ▸ below)).mpr on

theorem traceStep_length {S : Shape} {O : OpeningShape S} {fold : Descriptor}
    {Ring Stmt Brk : Type} [Zero Ring] {S' : Shape} {O' : OpeningShape S'} {fold' : Descriptor}
    {Brk' Result' Source' : Type} {m' : ℕ}
    (B : Tier (Fin S.blocks) (fun _ => Ring) Stmt Brk (Witness O fold) (Weak O) Wire Coord Slot
      (Option (List E × E)) Table) (ν : ℕ)
    (Next : Tier (Fin S'.blocks) (fun _ => Rq S'.innerDegree) (TraceClaim O' E) Brk'
      (Witness O' fold') (Weak O') Wire Coord Slot Result' Source')
    (commit' : Wire → S'.Payload) (quarter' : 4 * m' = S'.innerDegree) (key' : Key S')
    (openKey' : OpeningKey O') (p s k : ℕ) (source : Table) (short : early.length ≤ Next.start) :
    (early ++ (traceStep accept table first early B ν Next commit' quarter' key' openKey' p s k
      source).1).length ≤ Next.start :=
  pick_length Prod.fst early (fun _ found => found.2.2.2.2.1) (by simpa using short)

theorem terminalStep_congr {S : Shape} {O : OpeningShape S} {fold : Descriptor}
    {Ring Stmt Brk : Type} [Zero Ring] {S' : Shape} {m' : ℕ} {route : Route}
    (B : Tier (Fin S.blocks) (fun _ => Ring) Stmt Brk (Witness O fold) (Weak O) Wire Coord Slot
      (Option (List E × E)) Table) (ν : ℕ) (L : Terminal S' E Wire Coord Slot total route)
    (stateOf : Wire → Fin S'.blocks → Fin S'.innerRank → Rq S'.innerDegree)
    (statementOf : Wire → TerminalStatement S' E)
    (partialsOf : Wire → Fin S'.blocks → Rq S'.innerDegree) (quarter' : 4 * m' = S'.innerDegree)
    (p s k : ℕ) (source : Table)
    (agree : ∀ point : Prefix Wire (Option Coord → Slot) total,
      point.rest.length < L.start → table point = table' point) :
    terminalStep accept table first early B ν L stateOf statementOf partialsOf quarter' p s k
        source =
      terminalStep accept table' first early B ν L stateOf statementOf partialsOf quarter' p s k
        source := by
  unfold terminalStep
  refine pick_congr fun x => ⟨fun ⟨l₁, l₂, l₃, on, len, rest⟩ => ⟨l₁, l₂, l₃, ?_, len, rest⟩,
    fun ⟨l₁, l₂, l₃, on, len, rest⟩ => ⟨l₁, l₂, l₃, ?_, len, rest⟩⟩
  · exact (OnPath.table_congr fun q below => agree q (len ▸ below)).mp on
  · exact (OnPath.table_congr fun q below => agree q (len ▸ below)).mpr on

theorem terminalStep_length {S : Shape} {O : OpeningShape S} {fold : Descriptor}
    {Ring Stmt Brk : Type} [Zero Ring] {S' : Shape} {m' : ℕ} {route : Route}
    (B : Tier (Fin S.blocks) (fun _ => Ring) Stmt Brk (Witness O fold) (Weak O) Wire Coord Slot
      (Option (List E × E)) Table) (ν : ℕ) (L : Terminal S' E Wire Coord Slot total route)
    (stateOf : Wire → Fin S'.blocks → Fin S'.innerRank → Rq S'.innerDegree)
    (statementOf : Wire → TerminalStatement S' E)
    (partialsOf : Wire → Fin S'.blocks → Rq S'.innerDegree) (quarter' : 4 * m' = S'.innerDegree)
    (p s k : ℕ) (source : Table) (short : early.length ≤ L.start) :
    (early ++ (terminalStep accept table first early B ν L stateOf statementOf partialsOf quarter'
      p s k source).1).length ≤ L.start :=
  pick_length Prod.fst early (fun _ found => found.2.2.2.2.1) (by simpa using short)

end Steps

end Extract

namespace Key30

open Extract

/-- The centered coefficients of a response `z` of the terminal in the order of `zSource`: the
coefficient `k` of the element `(x, u)` is at `(x·δ + u)·d + k` (the input of the Golomb–Rice
encoder of the payload of `z`). -/
noncomputable def zCentered30 (z : terminal.Source) : Array ℤ :=
  Array.ofFn (n := terminal.blockLength * terminal.sourceDigits * terminal.innerDegree) fun i =>
    let c := i.val / terminal.innerDegree
    if h : c / terminal.sourceDigits < terminal.blockLength ∧
        c % terminal.sourceDigits < terminal.sourceDigits
    then (Replay.coeffOf (z (⟨c / terminal.sourceDigits, h.1⟩,
      ⟨c % terminal.sourceDigits, h.2⟩)) (i.val % terminal.innerDegree)).valMinAbs
    else 0

/-- The inputs of the model honest prover with the response nonce search: the data `o` of the
opening with the split `shared`, the tables of the key polynomial, `W` and `V`, the first
message `first`, the free condition `probe` of the search at each fold stage, and the numbers
`params` of the payload of `z`. -/
structure Search30 (r : Row) (member : r ∈ rows) (E : Type) [Field E] [Fintype E] [DecidableEq E]
    [Algebra Zq E] (Coord : Type) (total : ℕ) where
  o : Tower r member E (Wire r E) Coord total
  shared : o.Shared
  tables : Fin 3 → Table
  first : Wire r E
  probe : Fin 8 → Wire r E → List (Wire r E) → Prop
  params : Replay.Golomb.Params

/-- An instance of `Search30` for each data `o`: the data `Tower.onSetup` with its split, and a
probe that holds for each nonce. -/
noncomputable def Search30.onSetup {r : Row} {member : r ∈ rows} {E : Type} [Field E] [Fintype E]
    [DecidableEq E] [Algebra Zq E] {Coord : Type} {total : ℕ}
    (o : Tower r member E (Wire r E) Coord total) (tables : Fin 3 → Table) (first : Wire r E)
    (params : Replay.Golomb.Params) : Search30 r member E Coord total :=
  ⟨o.onSetup, o.onSetup_shared, tables, first, fun _ _ _ => True, params⟩

variable {E : Type} [Field E] [Fintype E] [DecidableEq E] [Algebra Zq E] [Degree2 E]
  {Coord : Type} [Fintype Coord] [DecidableEq Coord] {total : ℕ} {r : Row} {member : r ∈ rows}
  (I : Search30 r member E Coord total)
  (table : Address (Wire r E) total → Option Coord → Replay.CodeSlot E)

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

/-- The table of the oracle on the transcript prefixes: the answer at the key of the prefix. -/
def onPrefix (table : Address (Wire r E) total → Option Coord → Replay.CodeSlot E) :
    Prefix (Wire r E) (Option Coord → Replay.CodeSlot E) total → Option Coord → Replay.CodeSlot E :=
  fun point => table point.address

section Admits

/-- Akita Definition 10.5 at the root fold: `Enc` of the response of each group for the fold
challenges `c`. -/
def admits₀ (c : (b : (root r).Block) → Rq ((root r).carrierDegree b.1)) : Prop :=
  ∀ g, Encodable ((root r).fold g).responseBase ((root r).fold g).responseDigits
    (response ((root r).opening g) (fun i => c ⟨g, i⟩) (commit (I.o.key g) (I.tables g)).2.source)

/-- Akita Definition 10.5 at level 1: `Enc` of the response of each group for the commitment
states of the setup prefix and of the witness `w₀`. -/
def admits₁ (w₀ : Table) (c : (b : (level₁ r).Block) → Rq ((level₁ r).carrierDegree b.1)) :
    Prop :=
  ∀ g, Encodable ((level₁ r).fold g).responseBase ((level₁ r).fold g).responseDigits
    (response ((level₁ r).opening g) (fun i => c ⟨g, i⟩)
      (offState (I.o.key₁ 1) I.o.registry I.o.reference w₀ g).2.source)

omit [Fintype E] [DecidableEq E] in
/-- Akita Definition 10.5 at level 2: `Enc` of the response for the bounded source of `w₁`. -/
def admits₂ (w₁ : Table) (c : Fin (level₂ r).shape.blocks → Rq (level₂ r).opening.carrierDegree) :
    Prop :=
  Encodable (level₂ r).fold.responseBase (level₂ r).fold.responseDigits
    (response (level₂ r).opening c fun i => (level₂ r).shape.embed ((level₂ r).shape.pack w₁ i))

omit [Fintype E] [DecidableEq E] in
/-- Akita Definition 10.5 at level 3: `Enc` of the response for the bounded source of `w₂`. -/
def admits₃ (w₂ : Table) (c : Fin (level₃ r).shape.blocks → Rq (level₃ r).opening.carrierDegree) :
    Prop :=
  Encodable (level₃ r).fold.responseBase (level₃ r).fold.responseDigits
    (response (level₃ r).opening c fun i => (level₃ r).shape.embed ((level₃ r).shape.pack w₂ i))

/-- Akita Definition 10.5 at level 4: `Enc` of the response for the packed polynomial of `w₃`. -/
def admits₄ (w₃ : Table) (c : Fin level₄.shape.blocks → Rq level₄.shape.innerDegree) : Prop :=
  Encodable level₄.fold.responseBase level₄.fold.responseDigits
    (traceResponse c (traceSource (E := E) (And.left quarters) (packed w₃ : ℕ → E)))

/-- Akita Definition 10.5 at level 5: `Enc` and the norm limit of the Euclidean route. -/
def admits₅ (w₄ : Table) (c : Fin level₅.shape.blocks → Rq level₅.shape.innerDegree) : Prop :=
  Encodable level₅.fold.responseBase level₅.fold.responseDigits
      (traceResponse c (traceSource (E := E) (And.left (And.right quarters)) (packed w₄ : ℕ → E))) ∧
    vecNormSq (traceResponse c (traceSource (E := E) (And.left (And.right quarters))
      (packed w₄ : ℕ → E))) ≤ (norm₅ r).limit

/-- Akita Definition 10.5 at level 6: `Enc` and the norm limit of the Euclidean route. -/
def admits₆ (w₅ : Table) (c : Fin level₆.shape.blocks → Rq level₆.shape.innerDegree) : Prop :=
  Encodable level₆.fold.responseBase level₆.fold.responseDigits
      (traceResponse c (traceSource (E := E) (And.left (And.right (And.right quarters)))
        (packed w₅ : ℕ → E))) ∧
    vecNormSq (traceResponse c (traceSource (E := E) (And.left (And.right (And.right quarters)))
      (packed w₅ : ℕ → E))) ≤ norm₆.limit

/-- Akita Definition 10.5 at the terminal (`Enc_term`): the norm limit `S_max,term` of the clear
response and `Golomb.Fits` of its centered coefficients for the numbers `params`. -/
def admitsL (w₆ : Table) (c : Fin terminal.blocks → Rq terminal.innerDegree) : Prop :=
  vecNormSq (traceResponse c (traceSource (E := E) (And.right (And.right (And.right quarters)))
      (packed w₆ : ℕ → E))) ≤ normTerminal.limit ∧
    Replay.Golomb.Fits I.params (zCentered30 (traceResponse c
      (traceSource (E := E) (And.right (And.right (And.right quarters))) (packed w₆ : ℕ → E)))) =
      true

end Admits

section Prover

/-- The opening point of the group `g` of the root in the first message, with the segments of
the shape of the group. -/
def points₀ (g : Fin 3) : Point ((root r).opening g) E :=
  Point.ofSegments ((root r).opening g)
    ((((I.o.place I.first g).drop (![4, 4, 2] g)).drop 7).drop (![10, r.vars - 19, 9] g))
    ((((I.o.place I.first g).drop (![4, 4, 2] g)).drop 7).take (![10, r.vars - 19, 9] g))
    ((I.o.place I.first g).take (![4, 4, 2] g)) (((I.o.place I.first g).drop (![4, 4, 2] g)).take 7)

/-- Step 1: the message of the claim of the root fold after the weights of the batching root. -/
noncomputable def step₁ : (Fin 3 → E) × Wire r E :=
  rootStep accept (onPrefix table) I.first [] zeroth Page.read 0 I.o.commit I.o.value I.o.place
    fun ϑ => Batch.honestClaim I.o.β I.o.key I.o.openKey I.tables (points₀ I) ϑ

/-- The moves through the message before the fold challenges of the root fold. -/
noncomputable def moves₁ : List ((Option Coord → Replay.CodeSlot E) × Wire r E) :=
  [(answer (onPrefix table) I.first [], (step₁ I table).2)]

/-- The searched nonce of the root fold. -/
noncomputable def nonce₀ : ℕ :=
  firstNonce (okAt (fun moves => Tier.drawn zeroth (onPrefix table) I.first moves) (admits₀ I)
      (I.probe 0)
    I.first (moves₁ I table))

/-- The moves with the searched nonce of the root fold. -/
noncomputable def early₁ : List ((Option Coord → Replay.CodeSlot E) × Wire r E) :=
  setLastNonce (moves₁ I table) (nonce₀ I table)

/-- The table `w₀` of level 1 at the fold challenges of the searched nonce. -/
noncomputable def witness₀ : Table :=
  batchNext I.o.β I.o.key I.o.openKey rootVars (And.left (root_sized r member)) 8 quotientDigits₀
    I.tables (points₀ I) (step₁ I table).1
    fun g i => Tier.drawn zeroth (onPrefix table) I.first (early₁ I table) ⟨g, i⟩

/-- The opening payload of the claim `Batch.stateClaim` of level 1 for the table `w₀` at the points
`ρ_S` and `r_2` with the segments of `points₁`. It does not read the weights. The code sends it in
the last message of the offloaded root fold (the wire message 86). -/
noncomputable def openPayload₁ (w₀ : Table) (ρ r2 : List E) : (level₁ r).Payload :=
  (Batch.stateClaim I.o.β₁ I.o.openKey₁ (offState (I.o.key₁ 1) I.o.registry I.o.reference w₀)
    (Batch.pairOf (F := fun g => Point ((level₁ r).opening g) E)
      (Point.ofSegments ((level₁ r).opening 0) (((ρ.drop 2).drop 7).drop 7)
        (((ρ.drop 2).drop 7).take 7) (ρ.take 2) ((ρ.drop 2).take 7))
      (Point.ofSegments ((level₁ r).opening 1) (((r2.drop 2).drop 7).drop 11)
        (((r2.drop 2).drop 7).take 11) (r2.take 2) ((r2.drop 2).take 7))) 0).openPayload

/-- Step 2: the messages through the root fold and its link to the two claims of level 1. Its last
message (the wire message 86 of the code) has the opening payload `openPayload₁` of the claim of
level 1. -/
noncomputable def step₂ :
    List ((Option Coord → Replay.CodeSlot E) × Wire r E) × List E × List E :=
  offStep accept (onPrefix table) I.first (early₁ I table) zeroth I.o.commits I.o.values
    I.o.places I.o.commit₁ rootVars setupVars (witness₀ I table) I.o.flat I.o.registry
    (commitSource (I.o.key₁ 1) fun i =>
      ((level₁ r).shape 1).embed (((level₁ r).shape 1).pack (witness₀ I table) i)).1
    (fun w => (I.o.claim₁ w).openPayload) (openPayload₁ I (witness₀ I table))

/-- The moves through the message before the batching stage of level 1. -/
noncomputable def moves₂ : List ((Option Coord → Replay.CodeSlot E) × Wire r E) :=
  early₁ I table ++ (step₂ I table).1

/-- The opening points of the two claims of level 1: `ρ_S` and `r_2` with the segments of the
shapes of the groups. -/
noncomputable def points₁ : (g : Fin 2) → Point ((level₁ r).opening g) E :=
  Batch.pairOf (F := fun g => Point ((level₁ r).opening g) E)
    (Point.ofSegments ((level₁ r).opening 0) ((((step₂ I table).2.2.drop 2).drop 7).drop 7)
      ((((step₂ I table).2.2.drop 2).drop 7).take 7) ((step₂ I table).2.2.take 2)
      (((step₂ I table).2.2.drop 2).take 7))
    (Point.ofSegments ((level₁ r).opening 1) ((((step₂ I table).2.1.drop 2).drop 7).drop 11)
      ((((step₂ I table).2.1.drop 2).drop 7).take 11) ((step₂ I table).2.1.take 2)
      (((step₂ I table).2.1.drop 2).take 7))

/-- Step 3: the message of the claim of level 1 after the weights of its batching stage. -/
noncomputable def step₃ : (Fin 2 → E) × Wire r E :=
  rootStep accept (onPrefix table) I.first (moves₂ I table) first Page.read (Tier.finish zeroth)
    I.o.commits I.o.values I.o.places fun ϑ =>
      Batch.stateClaim I.o.β₁ I.o.openKey₁
        (offState (I.o.key₁ 1) I.o.registry I.o.reference (witness₀ I table)) (points₁ I table) ϑ

/-- The moves through the message before the fold challenges of level 1. -/
noncomputable def moves₃ : List ((Option Coord → Replay.CodeSlot E) × Wire r E) :=
  moves₂ I table ++ [(answer (onPrefix table) I.first (moves₂ I table), (step₃ I table).2)]

/-- The searched nonce of level 1. -/
noncomputable def nonce₁ : ℕ :=
  firstNonce (okAt (fun moves => Tier.drawn first (onPrefix table) I.first moves)
    (admits₁ I (witness₀ I table)) (I.probe 1) I.first (moves₃ I table))

/-- The moves with the searched nonce of level 1. -/
noncomputable def early₃ : List ((Option Coord → Replay.CodeSlot E) × Wire r E) :=
  setLastNonce (moves₃ I table) (nonce₁ I table)

/-- The table `w₁` of level 2. -/
noncomputable def witness₁ : Table :=
  stateNext I.o.β₁ I.o.key₁ I.o.openKey₁ vars₁ (And.left (level₁_sized r member)) 16
    quotientDigits (offState (I.o.key₁ 1) I.o.registry I.o.reference (witness₀ I table))
    (points₁ I table) (step₃ I table).1
    fun g i => Tier.drawn first (onPrefix table) I.first (early₃ I table) ⟨g, i⟩

/-- Step 4: the messages through level 1 and its link to level 2. -/
noncomputable def step₄ :
    List ((Option Coord → Replay.CodeSlot E) × Wire r E) × Point (level₂ r).opening E :=
  packStep accept (onPrefix table) I.first (early₃ I table) first second I.o.commit₂ I.o.β₂
    (witness₁ I table)

/-- The moves through the message before the fold challenges of level 2. -/
noncomputable def moves₄ : List ((Option Coord → Replay.CodeSlot E) × Wire r E) :=
  early₃ I table ++ (step₄ I table).1

/-- The searched nonce of level 2. -/
noncomputable def nonce₂ : ℕ :=
  firstNonce (okAt (fun moves => Tier.drawn second (onPrefix table) I.first moves)
    (admits₂ (witness₁ I table)) (I.probe 2) I.first (moves₄ I table))

/-- The moves with the searched nonce of level 2. -/
noncomputable def early₄ : List ((Option Coord → Replay.CodeSlot E) × Wire r E) :=
  setLastNonce (moves₄ I table) (nonce₂ I table)

/-- The table `w₂` of level 3. -/
noncomputable def witness₂ : Table :=
  liftNext I.o.β₂ I.o.key₂ I.o.openKey₂ (level₂ r).fold (level₂ r).vars
    (And.left (level₂_sized r member)) quotientDigits
    (fun i => (level₂ r).shape.embed ((level₂ r).shape.pack (witness₁ I table) i))
    (step₄ I table).2 (Tier.drawn second (onPrefix table) I.first (early₄ I table))

/-- Step 5: the messages through level 2 and its link to level 3. -/
noncomputable def step₅ :
    List ((Option Coord → Replay.CodeSlot E) × Wire r E) × Point (level₃ r).opening E :=
  packStep accept (onPrefix table) I.first (early₄ I table) second third I.o.commit₃ I.o.β₃
    (witness₂ I table)

/-- The moves through the message before the fold challenges of level 3. -/
noncomputable def moves₅ : List ((Option Coord → Replay.CodeSlot E) × Wire r E) :=
  early₄ I table ++ (step₅ I table).1

/-- The searched nonce of level 3. -/
noncomputable def nonce₃ : ℕ :=
  firstNonce (okAt (fun moves => Tier.drawn base₃ (onPrefix table) I.first moves)
    (admits₃ (witness₂ I table)) (I.probe 3) I.first (moves₅ I table))

/-- The moves with the searched nonce of level 3. -/
noncomputable def early₅ : List ((Option Coord → Replay.CodeSlot E) × Wire r E) :=
  setLastNonce (moves₅ I table) (nonce₃ I table)

/-- The table `w₃` of level 4. -/
noncomputable def witness₃ : Table :=
  liftNext I.o.β₃ I.o.key₃ I.o.openKey₃ (level₃ r).fold (level₃ r).vars
    (And.left (level₃_sized r member)) quotientDigits
    (fun i => (level₃ r).shape.embed ((level₃ r).shape.pack (witness₂ I table) i))
    (step₅ I table).2 (Tier.drawn base₃ (onPrefix table) I.first (early₅ I table))

/-- Step 6: the messages through level 3 and its link to level 4. -/
noncomputable def step₆ :
    List ((Option Coord → Replay.CodeSlot E) × Wire r E) × List E × List E × List E × E :=
  traceStep accept (onPrefix table) I.first (early₅ I table) base₃ (Common.Level.tail (level₃
      r)) fourth
    I.o.commit₄ (And.left quarters) I.o.key₄ I.o.openKey₄ 6 9 3 (witness₃ I table)

/-- The moves through the message before the fold challenges of level 4. -/
noncomputable def moves₆ : List ((Option Coord → Replay.CodeSlot E) × Wire r E) :=
  early₅ I table ++ (step₆ I table).1

/-- The searched nonce of level 4. -/
noncomputable def nonce₄ : ℕ :=
  firstNonce (okAt (fun moves => Tier.drawn base₄ (onPrefix table) I.first moves)
    (admits₄ (E := E) (witness₃ I table)) (I.probe 4) I.first (moves₆ I table))

/-- The moves with the searched nonce of level 4. -/
noncomputable def early₆ : List ((Option Coord → Replay.CodeSlot E) × Wire r E) :=
  setLastNonce (moves₆ I table) (nonce₄ I table)

/-- The table `w₄` of level 5. -/
noncomputable def witness₄ : Table :=
  traceNext (And.left quarters) I.o.key₄ I.o.openKey₄ level₄.fold (packed (witness₃ I table))
    (step₆ I table).2.2.1 (Tier.drawn base₄ (onPrefix table) I.first (early₆ I table))

/-- Step 7: the messages through level 4 and its link to level 5. -/
noncomputable def step₇ :
    List ((Option Coord → Replay.CodeSlot E) × Wire r E) × List E × List E × List E × E :=
  traceStep accept (onPrefix table) I.first (early₆ I table) base₄ level₄.tail fifth I.o.commit₅
    (And.left (And.right quarters)) I.o.key₅ I.o.openKey₅ 5 9 3 (witness₄ I table)

/-- The moves through the message before the fold challenges of level 5. -/
noncomputable def moves₇ : List ((Option Coord → Replay.CodeSlot E) × Wire r E) :=
  early₆ I table ++ (step₇ I table).1

/-- The searched nonce of level 5. -/
noncomputable def nonce₅ : ℕ :=
  firstNonce (okAt (fun moves => Tier.drawn base₅ (onPrefix table) I.first moves)
    (admits₅ (E := E) (r := r) (witness₄ I table)) (I.probe 5) I.first (moves₇ I table))

/-- The moves with the searched nonce of level 5. -/
noncomputable def early₇ : List ((Option Coord → Replay.CodeSlot E) × Wire r E) :=
  setLastNonce (moves₇ I table) (nonce₅ I table)

/-- The table `w₅` of level 6. -/
noncomputable def witness₅ : Table :=
  traceNext (And.left (And.right quarters)) I.o.key₅ I.o.openKey₅ level₅.fold
    (packed (witness₄ I table)) (step₇ I table).2.2.1
    (Tier.drawn base₅ (onPrefix table) I.first (early₇ I table))

/-- Step 8: the messages through level 5 and its link to level 6. -/
noncomputable def step₈ :
    List ((Option Coord → Replay.CodeSlot E) × Wire r E) × List E × List E × List E × E :=
  traceStep accept (onPrefix table) I.first (early₇ I table) base₅ level₅.tail sixth I.o.commit₆
    (And.left (And.right (And.right quarters))) I.o.key₆ I.o.openKey₆ 5 8 3 (witness₅ I table)

/-- The moves through the message before the fold challenges of level 6. -/
noncomputable def moves₈ : List ((Option Coord → Replay.CodeSlot E) × Wire r E) :=
  early₇ I table ++ (step₈ I table).1

/-- The searched nonce of level 6. -/
noncomputable def nonce₆ : ℕ :=
  firstNonce (okAt (fun moves => Tier.drawn base₆ (onPrefix table) I.first moves)
    (admits₆ (E := E) (witness₅ I table)) (I.probe 6) I.first (moves₈ I table))

/-- The moves with the searched nonce of level 6. -/
noncomputable def early₈ : List ((Option Coord → Replay.CodeSlot E) × Wire r E) :=
  setLastNonce (moves₈ I table) (nonce₆ I table)

/-- The table `w₆` of the terminal. -/
noncomputable def witness₆ : Table :=
  traceNext (And.left (And.right (And.right quarters))) I.o.key₆ I.o.openKey₆ level₆.fold
    (packed (witness₅ I table)) (step₈ I table).2.2.1
    (Tier.drawn base₆ (onPrefix table) I.first (early₈ I table))

/-- Step 9: the messages through level 6 and its link to the terminal. -/
noncomputable def step₉ :
    List ((Option Coord → Replay.CodeSlot E) × Wire r E) × List E × List E × List E × E :=
  terminalStep accept (onPrefix table) I.first (early₈ I
      table) base₆ level₆.tail I.o.terminal I.o.stateOf
    (Note.statement ∘ Page.data) (Note.partials ∘ Page.data)
    (And.right (And.right (And.right quarters))) 5 8 3 (witness₆ I table)

/-- The moves through the message before the fold challenges of the terminal. -/
noncomputable def moves₉ : List ((Option Coord → Replay.CodeSlot E) × Wire r E) :=
  early₈ I table ++ (step₉ I table).1

/-- The searched nonce of the terminal. -/
noncomputable def nonceL : ℕ :=
  firstNonce (okAt (fun moves i =>
      (I.o.terminal.decode (answer (onPrefix table) I.first moves (I.o.terminal.slot i))).getD 0)
    (admitsL I (witness₆ I table)) (I.probe 7) I.first (moves₉ I table))

/-- The moves with the searched nonce of the terminal. -/
noncomputable def early₉ : List ((Option Coord → Replay.CodeSlot E) × Wire r E) :=
  setLastNonce (moves₉ I table) (nonceL I table)

/-- Step 10: the messages after the fold challenges of the terminal. The first one has the clear
response of the honest prover at these fold challenges. -/
noncomputable def step₁₀ : List ((Option Coord → Replay.CodeSlot E) × Wire r E) :=
  lastStep accept (onPrefix table) I.first (early₉ I table) I.o.terminal
    (traceResponse (fun i => (I.o.terminal.decode
        (answer (onPrefix table) I.first (early₉ I table) (I.o.terminal.slot i))).getD 0)
      (traceSource (And.right (And.right (And.right quarters)))
        (packed (witness₆ I table) : ℕ → E)))

/-- The model honest prover with the response nonce search: message `k` of the moves of the ten
steps. -/
noncomputable def honest30 (k : ℕ) : Wire r E :=
  if k = 0 then I.first else
    (((early₉ I table ++ step₁₀ I table)[k - 1]?).map Prod.snd).getD I.first

/-- The event of Akita (154): at each of the eight fold stages a nonce below `responseTries` has
the condition `okAt` of the search, for the prefix of the honest prover before the stage. -/
def Admitted30 : Prop :=
  (∃ n < responseTries, okAt (fun moves => Tier.drawn zeroth (onPrefix table) I.first moves)
      (admits₀ I)
    (I.probe 0) I.first (moves₁ I table) n) ∧
  (∃ n < responseTries, okAt (fun moves => Tier.drawn first (onPrefix table) I.first moves)
    (admits₁ I (witness₀ I table)) (I.probe 1) I.first (moves₃ I table) n) ∧
  (∃ n < responseTries, okAt (fun moves => Tier.drawn second (onPrefix table) I.first moves)
    (admits₂ (witness₁ I table)) (I.probe 2) I.first (moves₄ I table) n) ∧
  (∃ n < responseTries, okAt (fun moves => Tier.drawn base₃ (onPrefix table) I.first moves)
    (admits₃ (witness₂ I table)) (I.probe 3) I.first (moves₅ I table) n) ∧
  (∃ n < responseTries, okAt (fun moves => Tier.drawn base₄ (onPrefix table) I.first moves)
    (admits₄ (E := E) (witness₃ I table)) (I.probe 4) I.first (moves₆ I table) n) ∧
  (∃ n < responseTries, okAt (fun moves => Tier.drawn base₅ (onPrefix table) I.first moves)
    (admits₅ (E := E) (r := r) (witness₄ I table)) (I.probe 5) I.first (moves₇ I table) n) ∧
  (∃ n < responseTries, okAt (fun moves => Tier.drawn base₆ (onPrefix table) I.first moves)
    (admits₆ (E := E) (witness₅ I table)) (I.probe 6) I.first (moves₈ I table) n) ∧
  (∃ n < responseTries, okAt (fun moves i =>
      (I.o.terminal.decode (answer (onPrefix table) I.first moves (I.o.terminal.slot i))).getD 0)
    (admitsL I (witness₆ I table)) (I.probe 7) I.first (moves₉ I table) n)

end Prover

section Causal

/-- Two tables of the oracle agree on each key with fewer than `N` later messages. -/
def Agree (table table' : Address (Wire r E) total → Option Coord → Replay.CodeSlot E) (N : ℕ) :
    Prop :=
  ∀ a : Address (Wire r E) total, a.rest.length < N → table a = table' a

variable {table} {table' : Address (Wire r E) total → Option Coord → Replay.CodeSlot E}

omit [Fintype E] [DecidableEq E] [Degree2 E] [Fintype Coord] [DecidableEq Coord] in
theorem Agree.mono {N M : ℕ} (agree : Agree table table' N) (le : M ≤ N) :
    Agree table table' M :=
  fun a below => agree a (Nat.lt_of_lt_of_le below le)

omit [Fintype E] [DecidableEq E] [Degree2 E] [Fintype Coord] [DecidableEq Coord] in
theorem Agree.onPrefix {N : ℕ} (agree : Agree table table' N) :
    ∀ p : Prefix (Wire r E) (Option Coord → Replay.CodeSlot E) total, p.rest.length < N →
      onPrefix table p = onPrefix table' p :=
  fun p below => agree p.address (by rw [Prefix.length_address]; exact below)

omit [Fintype E] [DecidableEq E] [Degree2 E] [Fintype Coord] [DecidableEq Coord] in
theorem drawn_congr {Block : Type} {Ring : Block → Type} [∀ b, Zero (Ring b)]
    {Stmt Brk Wit Weak Result Source : Type}
    (T : Tier Block Ring Stmt Brk Wit Weak (Wire r E) Coord (Replay.CodeSlot E) Result Source)
    {N : ℕ} (agree : Agree table table' N) (wire : Wire r E)
    {early : List ((Option Coord → Replay.CodeSlot E) × Wire r E)} (short : early.length < N) :
    Tier.drawn T (onPrefix table) wire early = Tier.drawn T (onPrefix table') wire early := by
  unfold Tier.drawn
  rw [answer_table_congr agree.onPrefix wire short]

omit [Fintype E] [DecidableEq E] [Degree2 E] [Fintype Coord] [DecidableEq Coord] in
theorem start_lt_finish {Block : Type} {Ring : Block → Type}
    {Stmt Brk Wit Weak Result Source : Type}
    (T : Tier Block Ring Stmt Brk Wit Weak (Wire r E) Coord (Replay.CodeSlot E) Result Source) :
    T.start < T.finish :=
  Nat.lt_of_lt_of_le (Nat.lt_succ_self _) (Nat.le_add_right _ _)

theorem early₁_length : (early₁ I table).length = 1 := by
  rw [early₁, setLastNonce_length]
  rfl

theorem moves₃_length : (moves₃ I table).length ≤ Tier.start first := by
  have short : (moves₂ I table).length ≤ Tier.finish zeroth := by
    unfold moves₂
    exact offStep_length _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ (by
      rw [early₁_length]; exact Nat.le_of_lt (start_lt_finish zeroth))
  show (moves₂ I table ++ _).length ≤ Tier.finish zeroth + 1
  rw [List.length_append, List.length_singleton]
  omega

theorem moves₄_length : (moves₄ I table).length ≤ Tier.start second := by
  unfold moves₄
  exact packStep_length _ _ _ _ _ _ _ _ _ (by
    rw [early₃, setLastNonce_length]
    exact (moves₃_length I (table := table)).trans (Nat.le_of_lt (start_lt_finish first)))

theorem moves₅_length : (moves₅ I table).length ≤ Tier.start base₃ := by
  unfold moves₅
  exact packStep_length _ _ _ _ _ _ _ _ _ (by
    rw [early₄, setLastNonce_length]
    exact (moves₄_length I (table := table)).trans (Nat.le_of_lt (start_lt_finish second)))

theorem moves₆_length : (moves₆ I table).length ≤ Tier.start base₄ := by
  unfold moves₆
  exact traceStep_length _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ (by
    rw [early₅, setLastNonce_length]
    exact (moves₅_length I (table := table)).trans (Nat.le_of_lt (start_lt_finish third)))

theorem moves₇_length : (moves₇ I table).length ≤ Tier.start base₅ := by
  unfold moves₇
  exact traceStep_length _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ (by
    rw [early₆, setLastNonce_length]
    exact (moves₆_length I (table := table)).trans (Nat.le_of_lt (start_lt_finish fourth)))

theorem moves₈_length : (moves₈ I table).length ≤ Tier.start base₆ := by
  unfold moves₈
  exact traceStep_length _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ (by
    rw [early₇, setLastNonce_length]
    exact (moves₇_length I (table := table)).trans (Nat.le_of_lt (start_lt_finish fifth)))

theorem moves₉_length (next : I.o.terminal.start = Tier.finish sixth) :
    (moves₉ I table).length ≤ I.o.terminal.start := by
  unfold moves₉
  exact terminalStep_length _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ (by
    rw [early₈, setLastNonce_length, next]
    exact (moves₈_length I (table := table)).trans (Nat.le_of_lt (start_lt_finish sixth)))

/-- Causality of the root fold: the moves before the nonce of the root fold read no answer. -/
theorem causal₀ (agree : Agree table table' (Tier.start zeroth)) :
    moves₁ I table = moves₁ I table' := by
  have stepped : step₁ I table = step₁ I table' := by
    unfold step₁
    exact rootStep_congr _ _ _ _ _ _ _ _ _ _ _ _ fun p below => agree.onPrefix p below
  unfold moves₁
  rw [stepped, answer_table_congr (moves := []) agree.onPrefix I.first Nat.zero_lt_one]

/-- Causality of level 1: the moves before the nonce of level 1 and the table `w₀` read only
the answers before the fold stage of level 1. -/
theorem causal₁ (agree : Agree table table' (Tier.start first)) :
    moves₃ I table = moves₃ I table' ∧ witness₀ I table = witness₀ I table' ∧
      step₂ I table = step₂ I table' ∧ step₁ I table = step₁ I table' ∧
      step₃ I table = step₃ I table' := by
  have one : Tier.start zeroth < Tier.start first :=
    Nat.lt_of_lt_of_le (start_lt_finish zeroth) (Nat.le_succ _)
  have moved := causal₀ I (agree.mono (Nat.le_of_lt one))
  have stepped₁ : step₁ I table = step₁ I table' := by
    unfold step₁
    exact rootStep_congr _ _ _ _ _ _ _ _ _ _ _ _ fun p below =>
      (agree.mono (Nat.le_of_lt one)).onPrefix p below
  have searched : nonce₀ I table = nonce₀ I table' := by
    unfold nonce₀
    rw [moved]
    refine congrArg firstNonce (funext fun n => ?_)
    unfold okAt
    dsimp only
    rw [drawn_congr zeroth agree I.first (early := setLastNonce (moves₁ I table') n) (by
      rw [setLastNonce_length]; exact one)]
  have early : early₁ I table = early₁ I table' := by
    unfold early₁
    rw [moved, searched]
  have witnessed : witness₀ I table = witness₀ I table' := by
    unfold witness₀
    rw [stepped₁, early, drawn_congr zeroth agree I.first (early := early₁ I table') (by
      rw [early₁_length]; exact one)]
  have stepped₂ : step₂ I table = step₂ I table' := by
    unfold step₂
    rw [early, witnessed]
    exact offStep_congr _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ fun p below =>
      (agree.mono (Nat.le_succ _)).onPrefix p below
  have moved₂ : moves₂ I table = moves₂ I table' := by
    unfold moves₂
    rw [early, stepped₂]
  have stepped₃ : step₃ I table = step₃ I table' := by
    unfold step₃ points₁
    rw [moved₂, witnessed, stepped₂]
    have bound : (moves₂ I table').length + 1 ≤ Tier.start first := by
      have := moves₃_length I (table := table')
      rw [moves₃, List.length_append, List.length_singleton] at this
      exact this
    exact rootStep_congr _ _ _ _ _ _ _ _ _ _ _ _ fun p below =>
      (agree.mono bound).onPrefix p below
  refine ⟨?_, witnessed, stepped₂, stepped₁, stepped₃⟩
  unfold moves₃
  rw [moved₂, stepped₃, answer_table_congr (moves := moves₂ I table') agree.onPrefix I.first (by
    have := moves₃_length I (table := table')
    rw [moves₃, List.length_append, List.length_singleton] at this
    omega)]

/-- Causality of level 2: the moves before the nonce of level 2 and the table `w₁` read only the
answers before the fold stage of level 2. -/
theorem causal₂ (agree : Agree table table' (Tier.start second)) :
    moves₄ I table = moves₄ I table' ∧ witness₁ I table = witness₁ I table' ∧
      step₄ I table = step₄ I table' := by
  obtain ⟨moved, witnessed₀, stepped₂, -, stepped₃⟩ := causal₁ I (agree.mono (Nat.le_of_lt
      (start_lt_finish first)))
  have bound : (moves₃ I table').length < (Tier.start second) :=
    Nat.lt_of_le_of_lt (moves₃_length I (table := table')) (start_lt_finish first)
  have searched : nonce₁ I table = nonce₁ I table' := by
    unfold nonce₁
    rw [moved, witnessed₀]
    refine congrArg firstNonce (funext fun n => ?_)
    unfold okAt
    dsimp only
    rw [drawn_congr first agree I.first (early := setLastNonce (moves₃ I table') n)
        (by rw [setLastNonce_length]; exact bound)]
  have early : early₃ I table = early₃ I table' := by
    unfold early₃
    rw [moved, searched]
  have witnessed : witness₁ I table = witness₁ I table' := by
    unfold witness₁ points₁
    rw [witnessed₀, stepped₂, stepped₃, early, drawn_congr first agree I.first (early := early₃ I
        table') (by rw [early₃, setLastNonce_length]; exact bound)]
  have stepped : step₄ I table = step₄ I table' := by
    unfold step₄
    rw [early, witnessed]
    exact packStep_congr _ _ _ _ _ _ _ _ _ _ fun p below => agree.onPrefix p below
  refine ⟨?_, witnessed, stepped⟩
  unfold moves₄
  rw [early, stepped]

/-- Causality of level 3: the moves before the nonce of level 3 and the table `w₂` read only the
answers before the fold stage of level 3. -/
theorem causal₃ (agree : Agree table table' (Tier.start base₃)) :
    moves₅ I table = moves₅ I table' ∧ witness₂ I table = witness₂ I table' ∧
      step₅ I table = step₅ I table' := by
  obtain ⟨moved, witnessed₁, stepped₄⟩ := causal₂ I (agree.mono (Nat.le_of_lt (start_lt_finish
      second)))
  have bound : (moves₄ I table').length < (Tier.start base₃) :=
    Nat.lt_of_le_of_lt (moves₄_length I (table := table')) (start_lt_finish second)
  have searched : nonce₂ I table = nonce₂ I table' := by
    unfold nonce₂
    rw [moved, witnessed₁]
    refine congrArg firstNonce (funext fun n => ?_)
    unfold okAt
    dsimp only
    rw [drawn_congr second agree I.first (early := setLastNonce (moves₄ I table') n)
        (by rw [setLastNonce_length]; exact bound)]
  have early : early₄ I table = early₄ I table' := by
    unfold early₄
    rw [moved, searched]
  have witnessed : witness₂ I table = witness₂ I table' := by
    unfold witness₂
    rw [witnessed₁, stepped₄, early, drawn_congr second agree I.first (early := early₄ I table')
        (by rw [early₄, setLastNonce_length]; exact bound)]
  have stepped : step₅ I table = step₅ I table' := by
    unfold step₅
    rw [early, witnessed]
    exact packStep_congr _ _ _ _ _ _ _ _ _ _ fun p below => agree.onPrefix p below
  refine ⟨?_, witnessed, stepped⟩
  unfold moves₅
  rw [early, stepped]

/-- Causality of level 4: the moves before the nonce of level 4 and the table `w₃` read only the
answers before the fold stage of level 4. -/
theorem causal₄ (agree : Agree table table' (Tier.start base₄)) :
    moves₆ I table = moves₆ I table' ∧ witness₃ I table = witness₃ I table' ∧
      step₆ I table = step₆ I table' := by
  obtain ⟨moved, witnessed₂, stepped₅⟩ := causal₃ I (agree.mono (Nat.le_of_lt (start_lt_finish
      third)))
  have bound : (moves₅ I table').length < (Tier.start base₄) :=
    Nat.lt_of_le_of_lt (moves₅_length I (table := table')) (start_lt_finish third)
  have searched : nonce₃ I table = nonce₃ I table' := by
    unfold nonce₃
    rw [moved, witnessed₂]
    refine congrArg firstNonce (funext fun n => ?_)
    unfold okAt
    dsimp only
    rw [drawn_congr base₃ agree I.first (early := setLastNonce (moves₅ I table') n)
        (by rw [setLastNonce_length]; exact bound)]
  have early : early₅ I table = early₅ I table' := by
    unfold early₅
    rw [moved, searched]
  have witnessed : witness₃ I table = witness₃ I table' := by
    unfold witness₃
    rw [witnessed₂, stepped₅, early, drawn_congr base₃ agree I.first (early := early₅ I table')
        (by rw [early₅, setLastNonce_length]; exact bound)]
  have stepped : step₆ I table = step₆ I table' := by
    unfold step₆
    rw [early, witnessed]
    exact traceStep_congr _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ fun p below => agree.onPrefix p below
  refine ⟨?_, witnessed, stepped⟩
  unfold moves₆
  rw [early, stepped]

/-- Causality of level 5: the moves before the nonce of level 5 and the table `w₄` read only the
answers before the fold stage of level 5. -/
theorem causal₅ (agree : Agree table table' (Tier.start base₅)) :
    moves₇ I table = moves₇ I table' ∧ witness₄ I table = witness₄ I table' ∧
      step₇ I table = step₇ I table' := by
  obtain ⟨moved, witnessed₃, stepped₆⟩ := causal₄ I (agree.mono (Nat.le_of_lt (start_lt_finish
      fourth)))
  have bound : (moves₆ I table').length < (Tier.start base₅) :=
    Nat.lt_of_le_of_lt (moves₆_length I (table := table')) (start_lt_finish fourth)
  have searched : nonce₄ I table = nonce₄ I table' := by
    unfold nonce₄
    rw [moved, witnessed₃]
    refine congrArg firstNonce (funext fun n => ?_)
    unfold okAt
    dsimp only
    rw [drawn_congr base₄ agree I.first (early := setLastNonce (moves₆ I table') n)
        (by rw [setLastNonce_length]; exact bound)]
  have early : early₆ I table = early₆ I table' := by
    unfold early₆
    rw [moved, searched]
  have witnessed : witness₄ I table = witness₄ I table' := by
    unfold witness₄
    rw [witnessed₃, stepped₆, early, drawn_congr base₄ agree I.first (early := early₆ I table')
        (by rw [early₆, setLastNonce_length]; exact bound)]
  have stepped : step₇ I table = step₇ I table' := by
    unfold step₇
    rw [early, witnessed]
    exact traceStep_congr _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ fun p below => agree.onPrefix p below
  refine ⟨?_, witnessed, stepped⟩
  unfold moves₇
  rw [early, stepped]

/-- Causality of level 6: the moves before the nonce of level 6 and the table `w₅` read only the
answers before the fold stage of level 6. -/
theorem causal₆ (agree : Agree table table' (Tier.start base₆)) :
    moves₈ I table = moves₈ I table' ∧ witness₅ I table = witness₅ I table' ∧
      step₈ I table = step₈ I table' := by
  obtain ⟨moved, witnessed₄, stepped₇⟩ := causal₅ I (agree.mono (Nat.le_of_lt (start_lt_finish
      fifth)))
  have bound : (moves₇ I table').length < (Tier.start base₆) :=
    Nat.lt_of_le_of_lt (moves₇_length I (table := table')) (start_lt_finish fifth)
  have searched : nonce₅ I table = nonce₅ I table' := by
    unfold nonce₅
    rw [moved, witnessed₄]
    refine congrArg firstNonce (funext fun n => ?_)
    unfold okAt
    dsimp only
    rw [drawn_congr base₅ agree I.first (early := setLastNonce (moves₇ I table') n)
        (by rw [setLastNonce_length]; exact bound)]
  have early : early₇ I table = early₇ I table' := by
    unfold early₇
    rw [moved, searched]
  have witnessed : witness₅ I table = witness₅ I table' := by
    unfold witness₅
    rw [witnessed₄, stepped₇, early, drawn_congr base₅ agree I.first (early := early₇ I table')
        (by rw [early₇, setLastNonce_length]; exact bound)]
  have stepped : step₈ I table = step₈ I table' := by
    unfold step₈
    rw [early, witnessed]
    exact traceStep_congr _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ fun p below => agree.onPrefix p below
  refine ⟨?_, witnessed, stepped⟩
  unfold moves₈
  rw [early, stepped]

/-- Causality of the terminal: the moves before the nonce of the terminal and the table `w₆` read
only the answers before the fold stage of the terminal. `next`: the fold stage of the terminal is
the stage after the level 6. -/
theorem causalL (next : I.o.terminal.start = Tier.finish sixth)
    (agree : Agree table table' I.o.terminal.start) :
    moves₉ I table = moves₉ I table' ∧ witness₆ I table = witness₆ I table' := by
  obtain ⟨moved, witnessed₅, stepped₈⟩ := causal₆ I (agree.mono (by
    rw [next]
    exact Nat.le_of_lt (start_lt_finish sixth)))
  have bound : (moves₈ I table').length < I.o.terminal.start := by
    rw [next]
    exact Nat.lt_of_le_of_lt (moves₈_length I (table := table')) (start_lt_finish sixth)
  have searched : nonce₆ I table = nonce₆ I table' := by
    unfold nonce₆
    rw [moved, witnessed₅]
    refine congrArg firstNonce (funext fun n => ?_)
    unfold okAt
    dsimp only
    rw [drawn_congr base₆ agree I.first (early := setLastNonce (moves₈ I table') n)
        (by rw [setLastNonce_length]; exact bound)]
  have early : early₈ I table = early₈ I table' := by
    unfold early₈
    rw [moved, searched]
  have witnessed : witness₆ I table = witness₆ I table' := by
    unfold witness₆
    rw [witnessed₅, stepped₈, early, drawn_congr base₆ agree I.first (early := early₈ I table')
        (by rw [early₈, setLastNonce_length]; exact bound)]
  have stepped : step₉ I table = step₉ I table' := by
    unfold step₉
    rw [early, witnessed]
    exact terminalStep_congr _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ fun p below => agree.onPrefix p below
  refine ⟨?_, witnessed⟩
  unfold moves₉
  rw [early, stepped]

end Causal

end Key30

end NightstreamFPrime.Spec.Compression.Akita
