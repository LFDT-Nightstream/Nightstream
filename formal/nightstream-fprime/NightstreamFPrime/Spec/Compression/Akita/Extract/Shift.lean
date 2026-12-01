import NightstreamFPrime.Spec.Compression.Akita.Extract.OffTower

/-! The verifier of the opening with an offloaded root at a later batching stage (Akita,
ePrint 2026/1983, revision of 2026-11-23, Figure 4, Sections 8.2 and 9, and Section 10.3).

The final verifier puts the batching root of the opening after the stages of the compression
argument (SPEC.md Algorithm 10), and the byte verifier of the opening puts it at the stage 0.

- `Prefix.drop s point` is the transcript from the stage `s`: its first message is the message
  before the stage `s`, and its stages are the stages of `point` from `s`.
- `Tier.shift T s` is the level `T` with its stages `s` stages later.
- `Terminal.Shifted L L' s`: the terminal `L'` reads on a transcript what `L` reads on the
  transcript from the stage `s`.
- `offBatch_shift` to `tensoredTraceSq_start`: a level of the opening with its first stage `s`
  stages later is the shift of the level.
- `offLinks_shift`: when `offLinks` with the batching root at the stage `start` accepts the
  transcript from the stage `s`, `offLinks` of the shifted levels with the batching root at the
  stage `s + start` accepts the transcript. Each check of the verifier reads the transcript only
  at the stages of its level and at the messages before and after them. -/

set_option autoImplicit false

namespace NightstreamFPrime.Spec.Compression.Akita.Extract

open scoped BigOperators
open NightstreamFPrime.Spec.Checkpoint

local instance : Fact (Nat.Prime fieldModulus) := ⟨FieldPrime.fieldModulus_natPrime⟩

section Drop

variable {Wire Reply : Type} {stages : ℕ}

/-- The transcript from the stage `s`: the message before the stage `s` and then the answers and
the messages of the stages from `s`. -/
def Prefix.drop (s : ℕ) (point : Prefix Wire Reply stages) : Prefix Wire Reply stages :=
  ⟨point.wire s, point.rest.drop s,
    (List.length_drop ..).trans_le ((Nat.sub_le _ _).trans point.short)⟩

theorem Prefix.length_drop (s : ℕ) (point : Prefix Wire Reply stages) :
    (point.drop s).rest.length = point.rest.length - s :=
  List.length_drop ..

theorem Prefix.reply_drop (s k : ℕ) (point : Prefix Wire Reply stages) :
    (point.drop s).reply k = point.reply (s + k) := by
  simp only [Prefix.reply, Prefix.drop, List.getElem?_drop]

theorem Prefix.wire_drop {s k : ℕ} {point : Prefix Wire Reply stages}
    (inside : k ≤ (point.drop s).rest.length) : (point.drop s).wire k = point.wire (s + k) := by
  rcases k with _ | k
  · rfl
  · rw [Prefix.length_drop] at inside
    have found : point.rest[s + k]? = some (point.rest[s + k]'(by omega)) :=
      List.getElem?_eq_getElem _
    show ((point.rest.drop s)[k]?.map Prod.snd).getD (point.wire s) =
      (point.rest[s + k]?.map Prod.snd).getD point.first
    simp [List.getElem?_drop, found]

theorem Prefix.lt_of_reply {point : Prefix Wire Reply stages} {k : ℕ} {reply : Reply}
    (answered : point.reply k = some reply) : k < point.rest.length := by
  by_contra outside
  have none : point.rest[k]? = none := List.getElem?_eq_none (by omega)
  simp [Prefix.reply, none] at answered

theorem Prefix.moves_drop (point : Prefix Wire Reply stages) (s finish next : ℕ) :
    ((point.drop s).rest.take finish).drop next = (point.rest.take (s + finish)).drop (s + next) := by
  show ((point.rest.drop s).take finish).drop next = _
  rw [List.take_drop, List.drop_drop]

end Drop

section Levels

variable {Block : Type} {Ring : Block → Type}
  {Stmt Brk Wit Weak Wire Coord Slot Result Source : Type} {total : ℕ}

/-- The level `T` with its stages `s` stages later. -/
def Tier.shift (T : Tier Block Ring Stmt Brk Wit Weak Wire Coord Slot Result Source) (s : ℕ) :
    Tier Block Ring Stmt Brk Wit Weak Wire Coord Slot Result Source :=
  { T with start := s + T.start }

theorem Tier.finish_shift (T : Tier Block Ring Stmt Brk Wit Weak Wire Coord Slot Result Source)
    (s : ℕ) : (T.shift s).finish = s + T.finish := by
  show s + T.start + 1 + T.costs.length = s + (T.start + 1 + T.costs.length)
  omega

theorem challengeAt_drop [∀ b, Zero (Ring b)] (decode : (b : Block) → Slot → Option (Ring b))
    (block : Block → Option Coord) (s start : ℕ) (point : Prefix Wire (Option Coord → Slot) total) :
    challengeAt decode block (s + start) point = challengeAt decode block start (point.drop s) := by
  unfold challengeAt
  rw [Prefix.reply_drop]

theorem DecodesAt.shift [Fintype Slot] {decode : (b : Block) → Slot → Option (Ring b)}
    {block : Block → Option Coord} {s start bits : ℕ}
    {point : Prefix Wire (Option Coord → Slot) total}
    (decodes : DecodesAt decode block start bits (point.drop s)) :
    DecodesAt decode block (s + start) bits point := by
  unfold DecodesAt at decodes ⊢
  rw [Prefix.reply_drop] at decodes
  exact decodes

variable [∀ b, Zero (Ring b)]
  (T : Tier Block Ring Stmt Brk Wit Weak Wire Coord Slot Result Source) (s : ℕ)

theorem Tier.challenge_shift (point : Prefix Wire (Option Coord → Slot) total) :
    (T.shift s).challenge point = T.challenge (point.drop s) :=
  challengeAt_drop T.decode T.block s T.start point

variable {T s}

omit [∀ b, Zero (Ring b)] in
theorem Tier.Decodes.shift [Fintype Slot] {point : Prefix Wire (Option Coord → Slot) total}
    (decodes : T.Decodes (point.drop s)) : (T.shift s).Decodes point := by
  unfold Tier.Decodes at decodes ⊢
  obtain ⟨fold, works, tried⟩ := decodes
  have inside : T.start < (point.drop s).rest.length := by
    obtain ⟨reply, answered, -⟩ := fold
    exact Prefix.lt_of_reply answered
  refine ⟨DecodesAt.shift fold, fun index below reply found => works index below reply ?_, ?_⟩
  · rw [Prefix.reply_drop]
    have same : s + (T.start + 1 + index) = s + T.start + 1 + index := by omega
    rw [same]
    exact found
  · rw [Prefix.wire_drop inside.le] at tried
    exact tried

omit [∀ b, Zero (Ring b)] in
theorem Tier.Decodes.inside [Fintype Slot] {point : Prefix Wire (Option Coord → Slot) total}
    (decodes : T.Decodes point) : T.start < point.rest.length := by
  obtain ⟨⟨reply, answered, -⟩, -, -⟩ := decodes
  exact Prefix.lt_of_reply answered

theorem Tier.game_shift [Fintype Slot] [Nonempty Slot] [Fintype Coord] [DecidableEq Coord]
    (source : Source) {point : Prefix Wire (Option Coord → Slot) total}
    (inside : T.start < (point.drop s).rest.length) :
    (T.shift s).game source point = T.game source (point.drop s) := by
  unfold Tier.game
  rw [Prefix.wire_drop inside.le, Prefix.wire_drop inside, Tier.challenge_shift,
    Tier.finish_shift, Prefix.moves_drop]
  rfl

end Levels

section Roots

variable {count : ℕ} {B : Batch (Fin count)} {E : Type} [Field E] [Fintype E] [DecidableEq E]
  [Algebra Zq E] {Wire Coord Slot : Type} {total : ℕ}

omit [DecidableEq E] in
theorem claimsRoot_weights_drop [Fintype Slot] [Nonempty Slot] [Fintype Coord]
    [DecidableEq Coord] (s start : ℕ) (read : Reader Wire) (value : Wire → Fin count → E)
    (place : Wire → Fin count → List E) (point : Prefix Wire (Option Coord → Slot) total) :
    (claimsRoot (Coord := Coord) (Slot := Slot) (total := total) (s + start) read value
      place).weights point =
      (claimsRoot (Coord := Coord) (Slot := Slot) (total := total) start read value
        place).weights (point.drop s) := by
  unfold Root.weights
  rw [Prefix.reply_drop]
  rfl

variable {key : (g : Fin count) → Key (B.shape g)} {openKey : B.OpenKey} {mass : Fin count → ℕ}
  {Result Source : Type} [Fintype Slot]
  {T : Tier B.Block (fun b => Rq (B.carrierDegree b.1)) (B.Claim E)
    (B.LevelBreak key openKey fun g => 2 * (2 * mass g) * (B.fold g).sourceBound (B.shape g))
    B.Witness B.Weak Wire Coord Slot Result Source} {s : ℕ}

omit [Fintype E] [DecidableEq E] [Algebra Zq E] in
theorem RootLinked.shift {start : ℕ} {commit : Wire → (g : Fin count) → (B.shape g).Payload}
    {value : Wire → Fin count → E} {place : Wire → Fin count → List E} {weights : Fin count → E}
    {point : Prefix Wire (Option Coord → Slot) total}
    (long : T.start ≤ (point.drop s).rest.length) (before : start ≤ (point.drop s).rest.length)
    (linked : RootLinked T start commit value place weights (point.drop s)) :
    RootLinked (T.shift s) (s + start) commit value place weights point := by
  unfold RootLinked at linked ⊢
  rw [Prefix.wire_drop long, Prefix.wire_drop before, Prefix.reply_drop] at linked
  exact linked

end Roots

section Links

variable {E : Type} [Field E] [Algebra Zq E] {Wire Coord Slot : Type} {total : ℕ}
  [Fintype Slot] [Nonempty Slot] [Fintype Coord] [DecidableEq Coord] {s : ℕ}
  {point : Prefix Wire (Option Coord → Slot) total}

omit [Field E] [Algebra Zq E] in
theorem Tier.Offloaded.shift {B : Batch (Fin 2)} {Block : Type} {Ring : Block → Type}
    {Stmt Brk Wit Wk : Type} [∀ b, Zero (Ring b)] [Fintype Block]
    {T : Tier Block Ring Stmt Brk Wit Wk Wire Coord Slot (Option ((List E × E) × (List E × E)))
      Table}
    {commits : Wire → (g : Fin 2) → (B.shape g).Payload} {value : Wire → Fin 2 → E}
    {place : Wire → Fin 2 → List E} {registry : (B.shape 0).Payload}
    {commit : Wire → (B.shape 1).Payload}
    (linked : T.Offloaded commits value place registry commit (point.drop s)) :
    (T.shift s).Offloaded commits value place registry commit point := by
  unfold Tier.Offloaded at linked ⊢
  obtain ⟨long, decodes, r2, v, ρ, w, game, places, values, zero, one⟩ := linked
  have inside := decodes.inside
  have ends := Tier.finish_eq T
  rw [Prefix.length_drop] at long
  have atFinish : (point.drop s).wire T.finish = point.wire (s + T.finish) :=
    Prefix.wire_drop (by rw [Prefix.length_drop]; omega)
  have after : (point.drop s).wire (T.start + 1) = point.wire (s + (T.start + 1)) :=
    Prefix.wire_drop (by rw [Prefix.length_drop]; omega)
  rw [atFinish] at places values zero one
  rw [after] at one
  refine ⟨by rw [Tier.finish_shift]; omega, decodes.shift, r2, v, ρ, w, ?_, ?_, ?_, ?_, ?_⟩
  · rw [Tier.game_shift _ inside]
    exact game
  all_goals rw [Tier.finish_shift]
  · exact places
  · exact values
  · exact zero
  · exact one

omit [Algebra Zq E] in
theorem Tier.Linked.shift {S' : Shape} {O' : OpeningShape S'} {fold' : Descriptor} {Block : Type}
    {Ring : Block → Type} {Stmt Brk Wit Wk Result' Source' : Type} [∀ b, Zero (Ring b)]
    [Fintype Block] {key' : Key S'} {openKey' : OpeningKey O'} {weight' : ℕ}
    {T : Tier Block Ring Stmt Brk Wit Wk Wire Coord Slot (Option (List E × E)) Table}
    {N : Tier (Fin S'.blocks) (fun _ => Rq O'.carrierDegree) (Claim O' E)
      (LevelBreak key' openKey' (2 * (2 * weight') * fold'.sourceBound S')) (Witness O' fold')
      (Weak O') Wire Coord Slot Result' Source'}
    {commit : Wire → S'.Payload} (next : N.start = T.finish)
    (linked : T.Linked N commit (point.drop s)) : (T.shift s).Linked (N.shift s) commit point := by
  unfold Tier.Linked at linked ⊢
  obtain ⟨long, decodes, block, position, pack, tail, v, game, blocks, length, stride, degree,
    payload, place, valued⟩ := linked
  have inside := decodes.inside
  have ends := Tier.finish_eq T
  rw [Prefix.length_drop] at long
  have reads : (point.drop s).wire N.start = point.wire (s + N.start) :=
    Prefix.wire_drop (by rw [Prefix.length_drop]; omega)
  have after : (point.drop s).wire (T.start + 1) = point.wire (s + (T.start + 1)) :=
    Prefix.wire_drop (by rw [Prefix.length_drop]; omega)
  rw [reads] at payload place valued
  rw [after] at payload
  refine ⟨by rw [Tier.finish_shift]; omega, decodes.shift, block, position, pack, tail, v, ?_,
    blocks, length, stride, degree, payload, place, valued⟩
  rw [Tier.game_shift _ inside]
  exact game

theorem Tier.TraceLinked.shift [Degree2 E] {S : Shape} {O : OpeningShape S} {fold : Descriptor} {S' : Shape}
    {O' : OpeningShape S'} {fold' : Descriptor} {Ring Stmt Brk Result' Source' Brk' : Type}
    [Zero Ring] {m : ℕ}
    {T : Tier (Fin S.blocks) (fun _ => Ring) Stmt Brk (Witness O fold) (Weak O) Wire Coord Slot
      (Option (List E × E × E)) Table}
    {N : Tier (Fin S'.blocks) (fun _ => Rq S'.innerDegree) (TraceClaim O' E) Brk'
      (Witness O' fold') (Weak O') Wire Coord Slot Result' Source'}
    {quarter : 4 * m = S'.innerDegree} {commit : Wire → S'.Payload} (next : N.start = T.finish)
    (linked : T.TraceLinked N quarter commit (point.drop s)) :
    (T.shift s).TraceLinked (N.shift s) quarter commit point := by
  unfold Tier.TraceLinked at linked ⊢
  obtain ⟨long, decodes, block, position, pack, θ, v, openPayload, game, blocks, length, width,
    claim⟩ := linked
  have inside := decodes.inside
  have ends := Tier.finish_eq T
  rw [Prefix.length_drop] at long
  have reads : (point.drop s).wire N.start = point.wire (s + N.start) :=
    Prefix.wire_drop (by rw [Prefix.length_drop]; omega)
  have after : (point.drop s).wire (T.start + 1) = point.wire (s + (T.start + 1)) :=
    Prefix.wire_drop (by rw [Prefix.length_drop]; omega)
  rw [reads, after] at claim
  refine ⟨by rw [Tier.finish_shift]; omega, decodes.shift, block, position, pack, θ, v,
    openPayload, ?_, blocks, length, width, claim⟩
  rw [Tier.game_shift _ inside]
  exact game

end Links

section Terminal

variable {S : Shape} {E Wire Coord Slot : Type} [CommRing E] [Module Zq E] {total : ℕ}
  {route : Route}

/-- The terminal `L'` reads on a transcript what the terminal `L` reads on the transcript from
the stage `s`: its fold challenge is `s` stages later, it has the matrix, the readers of the
response and of the nonce, the coordinates, the decoder and the bound of `L`, and its statement
and its clear partials are those of `L` on the transcript from `s` when this transcript has the
stage of the fold challenge of `L`. -/
structure Terminal.Shifted (L L' : Terminal S E Wire Coord Slot total route) (s : ℕ) : Prop where
  start : L'.start = s + L.start
  matrix : L'.matrix = L.matrix
  response : L'.response = L.response
  nonce : L'.nonce = L.nonce
  block : L'.block = L.block
  decode : L'.decode = L.decode
  bound : L'.bound = L.bound
  statement : ∀ point : Prefix Wire (Option Coord → Slot) total,
    L.start < (point.drop s).rest.length → L'.statement point = L.statement (point.drop s)
  clear : ∀ point : Prefix Wire (Option Coord → Slot) total,
    L.start < (point.drop s).rest.length → L'.clear point = L.clear (point.drop s)

variable {L L' : Terminal S E Wire Coord Slot total route} {s : ℕ}
  {point : Prefix Wire (Option Coord → Slot) total}

theorem Terminal.Shifted.challenge (shifted : L.Shifted L' s) :
    L'.challenge point = L.challenge (point.drop s) := by
  unfold Terminal.challenge Terminal.slot
  rw [shifted.start, shifted.decode, shifted.block]
  exact challengeAt_drop _ _ s L.start point

theorem Terminal.Passed.shift [Fintype Slot] (shifted : L.Shifted L' s)
    (passed : L.Passed (point.drop s)) : L'.Passed point := by
  obtain ⟨decodes, accepts, short, tried⟩ := passed
  have inside : L.start < (point.drop s).rest.length := by
    obtain ⟨reply, answered, -⟩ := decodes
    exact Prefix.lt_of_reply answered
  have response : (point.drop s).wire (L.start + 1) = point.wire (s + (L.start + 1)) :=
    Prefix.wire_drop inside
  rw [response, ← shifted.statement point inside, ← shifted.clear point inside,
    ← shifted.challenge, ← shifted.response] at accepts
  rw [response, ← shifted.response, ← shifted.bound] at short
  rw [Prefix.wire_drop inside.le, ← shifted.nonce] at tried
  refine ⟨?_, ?_, ?_, ?_⟩
  · unfold Terminal.slot
    rw [shifted.start, shifted.decode, shifted.block]
    exact DecodesAt.shift decodes
  · rw [shifted.start]
    exact accepts
  · rw [shifted.start]
    exact short
  · rw [shifted.start]
    exact tried

end Terminal

section TerminalLink

variable {S : Shape} {E Wire Coord Slot : Type} [Field E] [Algebra Zq E] [Degree2 E] {total : ℕ}
  {route : Route} [Fintype Slot] [Nonempty Slot] [Fintype Coord] [DecidableEq Coord]
  {L L' : Terminal S E Wire Coord Slot total route} {s : ℕ}
  {point : Prefix Wire (Option Coord → Slot) total}

theorem Terminal.Linked.shift {S₀ : Shape} {O₀ : OpeningShape S₀} {fold₀ : Descriptor}
    {Ring Stmt Brk : Type} [Zero Ring] {m : ℕ}
    {T : Tier (Fin S₀.blocks) (fun _ => Ring) Stmt Brk (Witness O₀ fold₀) (Weak O₀) Wire Coord Slot
      (Option (List E × E × E)) Table}
    {quarter : 4 * m = S.innerDegree}
    {stateOf : Wire → Fin S.blocks → Fin S.innerRank → Rq S.innerDegree}
    (shifted : L.Shifted L' s) (inside : L.start < (point.drop s).rest.length)
    (linked : Terminal.Linked T L quarter stateOf (point.drop s)) :
    Terminal.Linked (T.shift s) L' quarter stateOf point := by
  unfold Terminal.Linked at linked ⊢
  obtain ⟨long, decodes, block, position, pack, θ, v, game, blocks, length, width, statement⟩ :=
    linked
  have started := decodes.inside
  have ends := Tier.finish_eq T
  rw [Prefix.length_drop] at long
  have after : (point.drop s).wire (T.start + 1) = point.wire (s + (T.start + 1)) :=
    Prefix.wire_drop (by rw [Prefix.length_drop]; omega)
  rw [after, ← shifted.statement point inside, ← shifted.matrix] at statement
  refine ⟨by rw [Tier.finish_shift]; omega, decodes.shift, block, position, pack, θ, v, ?_,
    blocks, length, width, statement⟩
  rw [Tier.game_shift _ started]
  exact game

end TerminalLink

section Constructors

variable {E : Type} [Field E] [Fintype E] {Slot : Type} [DecidableEq E] [Algebra Zq E]
  {Wire Coord : Type} {s n n' : ℕ}

/-- `offBatch` with the first stage `s + n + 1` is `offBatch` with the first stage `n + 1`, with
the shift `s`. -/
theorem offBatch_shift {count : ℕ} {B : Batch (Fin count)}
    {β : ∀ g, Module.Basis (Fin (B.planes g)) Zq E} {key : (g : Fin count) → Key (B.shape g)}
    {openKey : B.OpenKey} {claim : Wire → B.Claim E} {μ : ℕ} {fits : B.cells ≤ 2 ^ μ}
    {base digits : ℕ} {room : B.quotientRoom digits ≤ 2 ^ μ} {batch : ℕ}
    {rowsFit : B.rowCount + 1 ≤ 2 ^ batch} {block : B.Block → Coord}
    {decode : (g : Fin count) → Slot → Option (Rq (B.carrierDegree g))} {read : Reader Wire}
    {mass : Fin count → ℕ} {ν : ℕ} {flat : Table}
    {scan : ∀ (wire : Wire) (challenge : B.Challenge),
      SetupScan (Batch.liftedReduction β ((claim wire).statement key openKey) challenge μ fits base
        digits room batch rowsFit) ν flat} :
    offBatch β key openKey claim μ fits base digits room batch rowsFit block decode read mass
        (s + n + 1) ν flat scan =
      (offBatch β key openKey claim μ fits base digits room batch rowsFit block decode read mass
        (n + 1) ν flat scan).shift s :=
  rfl

/-- `liftBatch` with the first stage `n' = s + n` and the condition `Pin` is this level with the
first stage `n`, with the shift `s`. -/
theorem pinnedBatch_start {count : ℕ} {B : Batch (Fin count)}
    {β : ∀ g, Module.Basis (Fin (B.planes g)) Zq E} {key : (g : Fin count) → Key (B.shape g)}
    {openKey : B.OpenKey} {claim : Wire → B.Claim E} {μ : ℕ} {fits : B.cells ≤ 2 ^ μ}
    {base digits : ℕ} {room : B.quotientRoom digits ≤ 2 ^ μ} {batch : ℕ}
    {rowsFit : B.rowCount + 1 ≤ 2 ^ batch} {block : B.Block → Coord}
    {decode : (g : Fin count) → Slot → Option (Rq (B.carrierDegree g))} {read : Reader Wire}
    {mass : Fin count → ℕ} {Pin : B.Weak → B.Claim E → Prop}
    {fix : B.Weak → B.Claim E →
      B.LevelBreak key openKey fun g => 2 * (2 * mass g) * (B.fold g).sourceBound (B.shape g)}
    (h : n' = s + n) :
    (liftBatch β key openKey claim μ fits base digits room batch rowsFit block decode read mass
        n').pinned Pin fix =
      ((liftBatch β key openKey claim μ fits base digits room batch rowsFit block decode read mass
        n).pinned Pin fix).shift s := by
  subst h
  rfl

/-- `liftFold` with the first stage `n' = s + n` is `liftFold` with the first stage `n`, with the
shift `s`. -/
theorem liftFold_start {S : Shape} {O : OpeningShape S} {fold : Descriptor}
    {β : Module.Basis (Fin O.planes) Zq E} {key : Key S} {openKey : OpeningKey O}
    {claim : Wire → Claim O E} {μ : ℕ} {fits : O.cells fold ≤ 2 ^ μ} {digits : ℕ}
    {room : O.quotientRoom fold digits ≤ 2 ^ μ} {batch : ℕ} {rowsFit : O.rowCount + 1 ≤ 2 ^ batch}
    {block : Fin S.blocks → Coord} {decode : Slot → Option (Rq O.carrierDegree)}
    {read : Reader Wire} {weight : ℕ} (h : n' = s + n) :
    liftFold β key openKey claim μ fits digits room batch rowsFit block decode read weight n' =
      (liftFold β key openKey claim μ fits digits room batch rowsFit block decode read weight
        n).shift s := by
  subst h
  rfl

/-- `liftFold` with the first stage `n' = s + n` and the tensor reduction is this level with the
first stage `n`, with the shift `s`. -/
theorem tensoredFold_start [Degree2 E] {S : Shape} {O : OpeningShape S} {fold : Descriptor}
    {β : Module.Basis (Fin O.planes) Zq E} {key : Key S} {openKey : OpeningKey O}
    {claim : Wire → Claim O E} {μ : ℕ} {fits : O.cells fold ≤ 2 ^ μ} {digits : ℕ}
    {room : O.quotientRoom fold digits ≤ 2 ^ μ} {batch : ℕ} {rowsFit : O.rowCount + 1 ≤ 2 ^ batch}
    {block : Fin S.blocks → Coord} {decode : Slot → Option (Rq O.carrierDegree)}
    {read : Reader Wire} {weight ν : ℕ} (h : n' = s + n) :
    (liftFold β key openKey claim μ fits digits room batch rowsFit block decode read weight
        n').tensored ν =
      ((liftFold β key openKey claim μ fits digits room batch rowsFit block decode read weight
        n).tensored ν).shift s := by
  subst h
  rfl

/-- `committedTrace` with the first stage `n' = s + n` and the tensor reduction is this level with
the first stage `n`, with the shift `s`. -/
theorem tensoredTrace_start [Degree2 E] {S : Shape} {O : OpeningShape S} {fold : Descriptor}
    {key : Key S} {openKey : OpeningKey O} {claim : Wire → TraceClaim O E} {μ : ℕ}
    {fits : O.cells fold ≤ 2 ^ μ} {batch : ℕ} {rowsFit : O.traceRowCount + 1 ≤ 2 ^ batch}
    {block : Fin S.blocks → Coord} {decode : Slot → Option (Rq S.innerDegree)} {read : Reader Wire}
    {weight ν : ℕ} (h : n' = s + n) :
    (committedTrace (fold := fold) key openKey claim μ fits batch rowsFit block decode read weight
        n').tensored ν =
      ((committedTrace (fold := fold) key openKey claim μ fits batch rowsFit block decode read
        weight n).tensored ν).shift s := by
  subst h
  rfl

/-- `committedTraceSq` with the first stage `n' = s + n` and the tensor reduction is this level
with the first stage `n`, with the shift `s`. -/
theorem tensoredTraceSq_start [Degree2 E] {S : Shape} {O : OpeningShape S} {fold : Descriptor}
    {key : Key S} {openKey : OpeningKey O} {claim : Wire → TraceClaim O E} {μ : ℕ}
    {fits : O.cells fold ≤ 2 ^ μ} {batch : ℕ} {rowsFit : O.traceRowCount + 1 ≤ 2 ^ batch}
    {block : Fin S.blocks → Coord} {decode : Slot → Option (Rq S.innerDegree)} {read : Reader Wire}
    {weight operator limit ν : ℕ} (h : n' = s + n) :
    (committedTraceSq (fold := fold) key openKey claim μ fits batch rowsFit block decode read weight
        operator limit n').tensored ν =
      ((committedTraceSq (fold := fold) key openKey claim μ fits batch rowsFit block decode read
        weight operator limit n).tensored ν).shift s := by
  subst h
  rfl

end Constructors

section Tower

variable {E : Type} [Field E] [Fintype E]
  {Slot : Type} [Fintype Slot] [Nonempty Slot] [FieldSlot Slot E]
  [DecidableEq E] [Algebra Zq E] [Degree2 E]
  {count : ℕ} {B : Batch (Fin count)} {B₁ : Batch (Fin 2)} {S₂ : Shape} {O₂ : OpeningShape S₂}
  {fold₂ : Descriptor} {S₃ : Shape} {O₃ : OpeningShape S₃} {fold₃ : Descriptor} {S₄ : Shape}
  {O₄ : OpeningShape S₄} {fold₄ : Descriptor} {S₅ : Shape} {O₅ : OpeningShape S₅}
  {fold₅ : Descriptor} {S₆ : Shape} {O₆ : OpeningShape S₆} {fold₆ : Descriptor} {S₇ : Shape}
  {Wire Coord : Type} [Fintype Coord] [DecidableEq Coord] {total : ℕ}
  {key : (g : Fin count) → Key (B.shape g)} {openKey : B.OpenKey} {mass : Fin count → ℕ}
  {key₁ : (g : Fin 2) → Key (B₁.shape g)} {openKey₁ : B₁.OpenKey} {mass₁ : Fin 2 → ℕ}
  {key₂ : Key S₂} {openKey₂ : OpeningKey O₂} {weight₂ : ℕ} {key₃ : Key S₃}
  {openKey₃ : OpeningKey O₃} {weight₃ : ℕ} {key₄ : Key S₄} {openKey₄ : OpeningKey O₄}
  {weight₄ : ℕ} {key₅ : Key S₅} {openKey₅ : OpeningKey O₅} {weight₅ : ℕ} {key₆ : Key S₆}
  {openKey₆ : OpeningKey O₆} {weight₆ : ℕ} {route₄ route₅ route₆ routeL : Route}
  {T₀ T₀' : Tier B.Block (fun b => Rq (B.carrierDegree b.1)) (B.Claim E)
    (B.LevelBreak key openKey fun g => 2 * (2 * mass g) * (B.fold g).sourceBound (B.shape g))
    B.Witness B.Weak Wire Coord Slot (Option ((List E × E) × (List E × E))) Table}
  {T₁ T₁' : Tier B₁.Block (fun b => Rq (B₁.carrierDegree b.1)) (B₁.Claim E)
    (B₁.LevelBreak key₁ openKey₁
      fun g => 2 * (2 * mass₁ g) * (B₁.fold g).sourceBound (B₁.shape g))
    B₁.Witness B₁.Weak Wire Coord Slot (Option (List E × E)) Table}
  {T₂ T₂' : Tier (Fin S₂.blocks) (fun _ => Rq O₂.carrierDegree) (Claim O₂ E)
    (LevelBreak key₂ openKey₂ (2 * (2 * weight₂) * fold₂.sourceBound S₂)) (Witness O₂ fold₂)
    (Weak O₂) Wire Coord Slot (Option (List E × E)) Table}
  {T₃ T₃' : Tier (Fin S₃.blocks) (fun _ => Rq O₃.carrierDegree) (Claim O₃ E)
    (LevelBreak key₃ openKey₃ (2 * (2 * weight₃) * fold₃.sourceBound S₃)) (Witness O₃ fold₃)
    (Weak O₃) Wire Coord Slot (Option (List E × E × E)) Table}
  {T₄ T₄' : Tier (Fin S₄.blocks) (fun _ => Rq S₄.innerDegree) (TraceClaim O₄ E)
    (route₄.Break key₄ openKey₄ weight₄ (fold₄.sourceBound S₄)) (Witness O₄ fold₄)
    (Weak O₄) Wire Coord Slot (Option (List E × E × E)) Table}
  {T₅ T₅' : Tier (Fin S₅.blocks) (fun _ => Rq S₅.innerDegree) (TraceClaim O₅ E)
    (route₅.Break key₅ openKey₅ weight₅ (fold₅.sourceBound S₅)) (Witness O₅ fold₅)
    (Weak O₅) Wire Coord Slot (Option (List E × E × E)) Table}
  {T₆ T₆' : Tier (Fin S₆.blocks) (fun _ => Rq S₆.innerDegree) (TraceClaim O₆ E)
    (route₆.Break key₆ openKey₆ weight₆ (fold₆.sourceBound S₆)) (Witness O₆ fold₆)
    (Weak O₆) Wire Coord Slot (Option (List E × E × E)) Table}
  {L L' : Terminal S₇ E Wire Coord Slot total routeL} {m₄ m₅ m₆ m₇ start s : ℕ}
  {read : Reader Wire} {commit : Wire → (g : Fin count) → (B.shape g).Payload}
  {value : Wire → Fin count → E} {place : Wire → Fin count → List E}
  {commits : Wire → (g : Fin 2) → (B₁.shape g).Payload} {values : Wire → Fin 2 → E}
  {places : Wire → Fin 2 → List E}

omit [FieldSlot Slot E] [DecidableEq E] in
/-- The verifier `offLinks` with the batching root at the stage `start` accepts the transcript
from the stage `s`, so `offLinks` of the levels `T₀'` to `T₆'` and the terminal `L'` with the
batching root at the stage `start' = s + start` accepts the transcript (Akita Figure 4,
Sections 8.2 and 9). The levels `T₀'` to `T₆'` are the levels `T₀` to `T₆` with the shift `s`,
the levels `T₀` to `T₆` have the order of `offLinks` (`first` to `next₆`), and `L'` reads what `L`
reads on the transcript from `s` (`Terminal.Shifted`). -/
theorem offLinks_shift {registry : (B₁.shape 0).Payload}
    {commit₁ : Wire → (B₁.shape 1).Payload} {commit₂ : Wire → S₂.Payload}
    {commit₃ : Wire → S₃.Payload} {quarter₄ : 4 * m₄ = S₄.innerDegree}
    {quarter₅ : 4 * m₅ = S₅.innerDegree} {quarter₆ : 4 * m₆ = S₆.innerDegree}
    {quarter₇ : 4 * m₇ = S₇.innerDegree} {commit₄ : Wire → S₄.Payload}
    {commit₅ : Wire → S₅.Payload} {commit₆ : Wire → S₆.Payload}
    {stateOf : Wire → Fin S₇.blocks → Fin S₇.innerRank → Rq S₇.innerDegree}
    {point : Prefix Wire (Option Coord → Slot) total} {start' : ℕ}
    (holds : offLinks T₀ T₁ T₂ T₃ T₄ T₅ T₆ L start read commit value place commits values places
      registry commit₁ commit₂ commit₃ quarter₄ quarter₅ quarter₆ quarter₇ commit₄ commit₅
      commit₆ stateOf (point.drop s))
    (started : start' = s + start)
    (e₀ : T₀' = T₀.shift s) (e₁ : T₁' = T₁.shift s) (e₂ : T₂' = T₂.shift s)
    (e₃ : T₃' = T₃.shift s) (e₄ : T₄' = T₄.shift s) (e₅ : T₅' = T₅.shift s)
    (e₆ : T₆' = T₆.shift s) (first : T₀.start = start + 1) (next₁ : T₁.start = T₀.finish + 1)
    (next₂ : T₂.start = T₁.finish) (next₃ : T₃.start = T₂.finish) (next₄ : T₄.start = T₃.finish)
    (next₅ : T₅.start = T₄.finish) (next₆ : T₆.start = T₅.finish)
    (shifted : L.Shifted L' s) :
    offLinks T₀' T₁' T₂' T₃' T₄' T₅' T₆' L' start' read commit value place commits values
      places registry commit₁ commit₂ commit₃ quarter₄ quarter₅ quarter₆ quarter₇ commit₄ commit₅
      commit₆ stateOf point := by
  subst started e₀ e₁ e₂ e₃ e₄ e₅ e₆
  unfold offLinks at holds ⊢
  obtain ⟨⟨root, rootLinked⟩, offloaded, ⟨batch, batchLinked⟩, linked₁, linked₂, traced₃, traced₄,
    traced₅, terminal, passed⟩ := holds
  have ends₀ := Tier.finish_eq T₀
  have inside : L.start < (point.drop s).rest.length := by
    obtain ⟨reply, answered, -⟩ := passed.decodes
    exact Prefix.lt_of_reply answered
  rw [← claimsRoot_weights_drop] at rootLinked
  rw [← claimsRoot_weights_drop] at batchLinked
  refine ⟨⟨?_, RootLinked.shift (by omega) root.le rootLinked⟩, offloaded.shift,
    ⟨?_, ?_⟩, linked₁.shift next₂, linked₂.shift next₃, traced₃.shift next₄,
    traced₄.shift next₅, traced₅.shift next₆, terminal.shift shifted inside,
    passed.shift shifted⟩
  · rw [Prefix.length_drop] at root
    omega
  · rw [Tier.finish_shift]
    rw [Prefix.length_drop] at batch
    omega
  · rw [Tier.finish_shift]
    exact RootLinked.shift (by omega) batch.le batchLinked

end Tower

end NightstreamFPrime.Spec.Compression.Akita.Extract
