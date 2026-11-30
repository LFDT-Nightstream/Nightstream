import NightstreamFPrime.Spec.Compression.Akita.Key30Search

/-! The conditions of the steps of the model honest prover with the response nonce search for a row
of `key30.aks` (Akita, ePrint 2026/1983, revision of 2026-11-23, Theorem 10.9 with Lemma 10.7,
Section 9 with (136) and Figure 4).

- `setLastNonce_append`, `lastWire_setLastNonce`, `data_setLastNonce`, `tried_setLastNonce`,
  `Page.read_nonce`, `comp_data_renonce`: the search changes only the nonce of the last message.
- `OnPath.renonce`, `held_renonce`: after the search sets the nonce of the last message of a
  prefix, the prefix stays on the path, and a link that `Page.renonce` keeps holds on each
  transcript with the new prefix.
- `offLink_extra`: `offLink` with one more datum of the last message (for `key30.aks` the
  opening payload of the claim of level 1 at the points of the step, which the code sends in this
  message).
- `RootStepped` to `LastStepped` are the conditions with which the steps `rootStep` to `lastStep`
  pick their messages (the conclusions of `rootLink`, `offLink_extra`, `packLink`, `traceLink`,
  `terminalLink` and `terminal_admitted`), and `rootStep_spec` to `lastStep_spec` give them when
  a message with them exists.
- `stateClaim_offValue` and `offState_opens`: the value and the openings of the claims of the two
  groups of level 1 (Akita (136)). `stateClaim_openPayload`: the opening payload of these claims
  does not read the weights. -/

set_option autoImplicit false

namespace NightstreamFPrime.Spec.Compression.Akita

open scoped BigOperators
open NightstreamFPrime.Spec.Compression.Lib (mle eqAt)

local instance : Fact (Nat.Prime fieldModulus) := ⟨FieldPrime.fieldModulus_natPrime⟩

attribute [local instance low] Classical.propDecidable

namespace Extract

section Renonce

variable {Data F Reply : Type} {slots width cap : ℕ}

theorem setLastNonce_append (front : List (Reply × Page Data F slots width cap))
    {moves : List (Reply × Page Data F slots width cap)} (positive : moves ≠ []) (n : ℕ) :
    setLastNonce (front ++ moves) n = front ++ setLastNonce moves n := by
  obtain ⟨init, last, rfl⟩ := (List.eq_nil_or_concat' moves).resolve_left positive
  rw [← List.append_assoc, setLastNonce_concat, setLastNonce_concat, List.append_assoc]

theorem lastWire_setLastNonce (first : Page Data F slots width cap)
    {moves : List (Reply × Page Data F slots width cap)} (positive : moves ≠ []) (n : ℕ) :
    lastWire first (setLastNonce moves n) = { lastWire first moves with nonce := nonceOf n } := by
  obtain ⟨init, last, rfl⟩ := (List.eq_nil_or_concat' moves).resolve_left positive
  rw [setLastNonce_concat, lastWire_concat, lastWire_concat]

theorem data_setLastNonce (first : Page Data F slots width cap)
    {moves : List (Reply × Page Data F slots width cap)} (positive : moves ≠ []) (n : ℕ) :
    (lastWire first (setLastNonce moves n)).data = (lastWire first moves).data := by
  rw [lastWire_setLastNonce first positive]

theorem tried_setLastNonce (first : Page Data F slots width cap)
    {moves : List (Reply × Page Data F slots width cap)} (positive : moves ≠ []) {n : ℕ}
    (small : n < responseTries) :
    ((lastWire first (setLastNonce moves n)).nonce : ℕ) < responseTries := by
  rw [lastWire_setLastNonce first positive]
  show ((nonceOf n : Fin (2 ^ 32)) : ℕ) < responseTries
  rw [nonceOf_val small]
  exact small

theorem Page.read_nonce [Zero F] (w : Page Data F slots width cap) :
    Page.read.nonce w = (w.nonce : ℕ) := rfl

theorem comp_data_renonce {α : Type} (f : Data → α) (w : Page Data F slots width cap)
    (n : Fin (2 ^ 32)) : (f ∘ Page.data) { w with nonce := n } = (f ∘ Page.data) w := rfl

theorem ne_nil_of_longer {early later : List (Reply × Page Data F slots width cap)} {N : ℕ}
    (long : (early ++ later).length = N) (short : early.length < N) : later ≠ [] := by
  rintro rfl
  rw [List.append_nil] at long
  omega

variable [Nonempty Reply] {total : ℕ}
  {accept : Prefix (Page Data F slots width cap) Reply total → Prop}
  {table : Prefix (Page Data F slots width cap) Reply total → Reply}

/-- The prefix with the searched nonce in its last message is on the path of the table. -/
theorem OnPath.renonce {first : Page Data F slots width cap}
    {moves : List (Reply × Page Data F slots width cap)} (on : OnPath accept table first moves)
    (positive : moves ≠ []) (n : ℕ) : OnPath accept table first (setLastNonce moves n) := by
  obtain ⟨init, last, rfl⟩ := (List.eq_nil_or_concat' moves).resolve_left positive
  rw [setLastNonce_concat]
  exact on.setLast _

omit [Nonempty Reply] in
/-- A property that `Page.renonce` at the last message of `moves` keeps, of each transcript with
the prefix `moves`, holds on each transcript with the prefix with the nonce `n` in this
message. -/
theorem held_renonce {first : Page Data F slots width cap}
    {moves : List (Reply × Page Data F slots width cap)} (positive : moves ≠ []) (n : ℕ)
    {holds : Prefix (Page Data F slots width cap) Reply total → Prop}
    (invariant : ∀ (m : Fin (2 ^ 32)) (point : Prefix (Page Data F slots width cap) Reply total),
      moves.length ≤ point.rest.length →
        (holds (Replay.Prefix.mapWire (Page.renonce moves.length m) point) ↔ holds point))
    (held : ∀ stage : Prefix (Page Data F slots width cap) Reply total, stage.first = first →
      moves <+: stage.rest → holds stage) :
    ∀ stage : Prefix (Page Data F slots width cap) Reply total, stage.first = first →
      setLastNonce moves n <+: stage.rest → holds stage := by
  obtain ⟨init, ⟨reply, w⟩, rfl⟩ := (List.eq_nil_or_concat' moves).resolve_left positive
  have long : (init ++ [(reply, w)]).length = init.length + 1 := by simp
  rw [long] at invariant
  rw [setLastNonce_concat]
  rintro stage rooted ⟨rest, shape⟩
  exact extends_renonce (nonceOf n) (fun point inside => invariant w.nonce point inside)
    (fun stage' rooted' ⟨rest', shape'⟩ => held stage' rooted' ⟨rest', shape'.symm⟩) stage rooted
    ⟨rest, shape.symm⟩

end Renonce

section Link

open NightstreamFPrime.Spec.Checkpoint

variable {E : Type} [Field E] [Fintype E]
  {Slot : Type} [Fintype Slot] [Nonempty Slot] [FieldSlot Slot E]
  [DecidableEq E] [Algebra Zq E] {Block : Type}
  {Ring : Block → Type} {Stmt Brk Wit Wk Wire Coord : Type} [∀ b, Zero (Ring b)]
  [Fintype Coord] [DecidableEq Coord] {total : ℕ}
  {accept : Prefix Wire (Option Coord → Slot) total → Prop}
  {table : Prefix Wire (Option Coord → Slot) total → Option Coord → Slot}
  {T : Tier Block Ring Stmt Brk Wit Wk Wire Coord Slot (Option ((List E × E) × (List E × E))) Table}
  {B : Batch (Fin 2)} {commits : Wire → (g : Fin 2) → (B.shape g).Payload}
  {values : Wire → Fin 2 → E} {places : Wire → Fin 2 → List E}
  {commit : Wire → (B.shape 1).Payload} {sendable : (M : Type) → M → Prop} {slots : ℕ}

omit [DecidableEq E] [Fintype E] [FieldSlot Slot E] in
/-- `offLink` with one more datum of the last message: a wire message can carry the datum `extra`
too, and the last message has `want ρ r2` there, for the points `ρ_S`, `r_2` of the two claims of
the next level (the opening payload of the claim of level 1, which the code sends in this
message). -/
theorem offLink_extra {μ ν : ℕ} {spots : Wire → (g : Fin 2) → Fin (![ν, μ] g) → E} {X : Type}
    {extra : Wire → X} (want : List E → List E → X)
    (spotted : ∀ wire, places wire = fun g => List.ofFn (spots wire g))
    (carries : Carries sendable slots T.read fun wire =>
      (commit wire, commits wire, values wire, spots wire, extra wire))
    {first : Wire} {early : List ((Option Coord → Slot) × Wire)}
    (on : OnPath accept table first early) (starts : early.length = T.start)
    (fits : T.finish ≤ total) (decodes : ∀ input b, (T.decode b (table input (T.block b))).isSome)
    (worked : ∀ input, table input none ∈ workZeros Slot 57) (capped : T.Capped)
    (tried : T.read.nonce (lastWire first early) < responseTries)
    (uniform : ∀ wire challenge table other,
      bare (T.check wire challenge table) = bare (T.check wire challenge other))
    {draws : ℕ} (count : T.costs.length = draws) (source flat : Table)
    (wins : WinsAt sendable slots
      (T.check (lastWire first early) (T.drawn table first early) source) draws 0
      fun result _ _ => ∃ r2 ρ : List E, r2.length = μ ∧ ρ.length = ν ∧
        result = some ((r2, mle r2 (lifted E source)), (ρ, mle ρ (lifted E flat))))
    (registry : (B.shape 0).Payload) (payload : (B.shape 1).Payload) :
    ∃ (later : List ((Option Coord → Slot) × Wire)) (r2 ρ : List E), r2.length = μ ∧
      ρ.length = ν ∧ OnPath accept table first (early ++ later) ∧
      (early ++ later).length = T.finish ∧
      T.read.nonce (lastWire first (early ++ later)) < responseTries ∧
      commits (lastWire first (early ++ later)) =
        Batch.pairOf (F := fun g => (B.shape g).Payload) registry payload ∧
      values (lastWire first (early ++ later)) =
        ![mle ρ (lifted E flat), mle r2 (lifted E source)] ∧
      places (lastWire first (early ++ later)) = ![ρ, r2] ∧
      extra (lastWire first (early ++ later)) = want ρ r2 ∧
      ∀ stage : Prefix Wire (Option Coord → Slot) total, stage.first = first →
        (∃ rest, stage.rest = (early ++ later) ++ rest) →
        T.Offloaded commits values places registry commit stage := by
  subst count
  obtain ⟨wire, moves, result, counted, ⟨r2, ρ, long, long', rfl⟩, fresh, on', held, last,
      ended, facts⟩ :=
    Tier.run (T := T) carries on starts fits decodes worked capped tried source wins fun _ game =>
      (payload, Batch.pairOf (F := fun g => (B.shape g).Payload) registry payload,
        match game with
        | .pure (some ((r, v), (σ, s))) =>
            (![s, v], fun g index => (![σ, r] g).getD index 0, want σ r)
        | _ => (0, fun _ _ => 0, want [] []))
  have paid : commit wire = payload := congrArg Prod.fst held
  have committed : commits (lastWire wire moves) =
      Batch.pairOf (F := fun g => (B.shape g).Payload) registry payload :=
    congrArg (fun data => data.2.1) last
  have valued : values (lastWire wire moves) =
      ![mle ρ (lifted E flat), mle r2 (lifted E source)] :=
    congrArg (fun data => data.2.2.1) last
  have spotted' : spots (lastWire wire moves) =
      fun g (index : Fin (![ν, μ] g)) => (![ρ, r2] g).getD index 0 :=
    congrArg (fun data => data.2.2.2.1) last
  have wanted : extra (lastWire wire moves) = want ρ r2 := congrArg (fun data => data.2.2.2.2) last
  have long'' : ∀ g, (![ρ, r2] g).length = ![ν, μ] g := Fin.forall_fin_two.mpr ⟨long', long⟩
  have placed : places (lastWire wire moves) = ![ρ, r2] := by
    rw [spotted, spotted']
    funext g
    refine List.ext_getElem (by rw [List.length_ofFn, long'' g]) fun _ _ inside => ?_
    simp only [List.getElem_ofFn, List.getD_eq_getElem?_getD, List.getElem?_eq_getElem inside,
      Option.getD_some]
  have whole : (early ++ (answer table first early, wire) :: moves).length = T.finish := by
    rw [List.length_append, List.length_cons, counted, starts]
    exact T.finish_eq.symm
  refine ⟨(answer table first early, wire) :: moves, r2, ρ, long, long', on', whole,
    by rw [lastWire_append_cons]; exact fresh, by rw [lastWire_append_cons]; exact committed,
    by rw [lastWire_append_cons]; exact valued, by rw [lastWire_append_cons]; exact placed,
    by rw [lastWire_append_cons]; exact wanted, fun stage rooted extended => ?_⟩
  obtain ⟨long'', decoded, _, opened, closed, game⟩ := facts stage rooted extended
  refine ⟨long'', decoded, r2, _, ρ, _,
    (game _).trans (ended_of_bare T.read (uniform _ _ source fun _ => 0) ended), ?_, ?_, ?_, ?_⟩
  · rw [closed, placed]
  · rw [closed, valued]
  · rw [closed, committed]
    rfl
  · rw [closed, committed, opened, paid]
    rfl

end Link

section Steps

variable {E : Type} [Field E] [Fintype E] [Algebra Zq E] {Slot : Type} [Fintype Slot]
  [Nonempty Slot] {Wire Coord : Type} [Fintype Coord] [DecidableEq Coord] {total : ℕ}
  (accept : Prefix Wire (Option Coord → Slot) total → Prop)
  (table : Prefix Wire (Option Coord → Slot) total → Option Coord → Slot) (first : Wire)
  (early : List ((Option Coord → Slot) × Wire))

/-- The condition with which `rootStep` picks the weights and the message: the conclusion of
`rootLink`. -/
def RootStepped {count : ℕ} {B : Batch (Fin count)}
    {key : (g : Fin count) → Key (B.shape g)} {openKey : B.OpenKey} {mass : Fin count → ℕ}
    {Result Source : Type}
    (T : Tier B.Block (fun b => Rq (B.carrierDegree b.1)) (B.Claim E)
      (B.LevelBreak key openKey fun g => 2 * (2 * mass g) * (B.fold g).sourceBound (B.shape g))
      B.Witness B.Weak Wire Coord Slot Result Source)
    (read : Reader Wire) (start : ℕ) (commit : Wire → (g : Fin count) → (B.shape g).Payload)
    (value : Wire → Fin count → E) (place : Wire → Fin count → List E)
    (target : (Fin count → E) → B.Claim E) (x : (Fin count → E) × Wire) : Prop :=
  T.claim x.2 = target x.1 ∧ read.nonce x.2 < responseTries ∧
    OnPath accept table first (early ++ [(answer table first early, x.2)]) ∧
    ∀ stage : Prefix Wire (Option Coord → Slot) total, stage.first = first →
      (∃ rest, stage.rest = early ++ (answer table first early, x.2) :: rest) →
      start < stage.rest.length ∧
        RootLinked T start commit value place
          ((claimsRoot (Coord := Coord) (Slot := Slot) (total := total) start read value
            place).weights stage) stage

theorem rootStep_spec {count : ℕ} {B : Batch (Fin count)}
    {key : (g : Fin count) → Key (B.shape g)} {openKey : B.OpenKey} {mass : Fin count → ℕ}
    {Result Source : Type}
    {T : Tier B.Block (fun b => Rq (B.carrierDegree b.1)) (B.Claim E)
      (B.LevelBreak key openKey fun g => 2 * (2 * mass g) * (B.fold g).sourceBound (B.shape g))
      B.Witness B.Weak Wire Coord Slot Result Source}
    {read : Reader Wire} {start : ℕ} {commit : Wire → (g : Fin count) → (B.shape g).Payload}
    {value : Wire → Fin count → E} {place : Wire → Fin count → List E}
    {target : (Fin count → E) → B.Claim E}
    (found : ∃ x, RootStepped accept table first early T read start commit value place target x) :
    RootStepped accept table first early T read start commit value place target
      (rootStep accept table first early T read start commit value place target) :=
  pick_spec (P := RootStepped accept table first early T read start commit value place target)
    found

/-- The condition with which `offStep` picks the messages: the conclusion of `offLink_extra`. -/
def OffStepped {Block : Type} {Ring : Block → Type} {Stmt Brk Wit Wk : Type}
    [∀ b, Zero (Ring b)] [Fintype Block] {B : Batch (Fin 2)} {P : Type}
    (T : Tier Block Ring Stmt Brk Wit Wk Wire Coord Slot (Option ((List E × E) × (List E × E)))
      Table)
    (commits : Wire → (g : Fin 2) → (B.shape g).Payload) (values : Wire → Fin 2 → E)
    (places : Wire → Fin 2 → List E) (commit : Wire → (B.shape 1).Payload) (μ ν : ℕ)
    (source flat : Table) (registry : (B.shape 0).Payload) (payload : (B.shape 1).Payload)
    (claimPayload : Wire → P) (payload₁ : List E → List E → P)
    (x : List ((Option Coord → Slot) × Wire) × List E × List E) : Prop :=
  x.2.1.length = μ ∧ x.2.2.length = ν ∧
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

omit [Fintype E] in
theorem offStep_spec {Block : Type} {Ring : Block → Type} {Stmt Brk Wit Wk : Type}
    [∀ b, Zero (Ring b)] [Fintype Block] {B : Batch (Fin 2)} {P : Type}
    {T : Tier Block Ring Stmt Brk Wit Wk Wire Coord Slot (Option ((List E × E) × (List E × E)))
      Table}
    {commits : Wire → (g : Fin 2) → (B.shape g).Payload} {values : Wire → Fin 2 → E}
    {places : Wire → Fin 2 → List E} {commit : Wire → (B.shape 1).Payload} {μ ν : ℕ}
    {source flat : Table} {registry : (B.shape 0).Payload} {payload : (B.shape 1).Payload}
    {claimPayload : Wire → P} {payload₁ : List E → List E → P}
    (found : ∃ x, OffStepped accept table first early T commits values places commit μ ν
      source flat registry payload claimPayload payload₁ x) :
    OffStepped accept table first early T commits values places commit μ ν source flat
      registry payload claimPayload payload₁ (offStep accept table first early T commits
        values places commit μ ν source flat registry payload claimPayload payload₁) :=
  pick_spec (P := OffStepped accept table first early T commits values places commit μ ν
    source flat registry payload claimPayload payload₁) found

/-- The condition with which `packStep` picks the messages: the conclusion of `packLink`. -/
def PackStepped {Block : Type} {Ring : Block → Type} {Stmt Brk Wit Wk : Type}
    [∀ b, Zero (Ring b)] [Fintype Block] {S' : Shape} {O' : OpeningShape S'} {fold' : Descriptor}
    {Result' Source' : Type} {key' : Key S'} {openKey' : OpeningKey O'} {weight' : ℕ}
    (T : Tier Block Ring Stmt Brk Wit Wk Wire Coord Slot (Option (List E × E)) Table)
    (Next : Tier (Fin S'.blocks) (fun _ => Rq O'.carrierDegree) (Claim O' E)
      (LevelBreak key' openKey' (2 * (2 * weight') * fold'.sourceBound S')) (Witness O' fold')
      (Weak O') Wire Coord Slot Result' Source')
    (commit' : Wire → S'.Payload) (β' : Module.Basis (Fin O'.planes) Zq E) (source : Table)
    (x : List ((Option Coord → Slot) × Wire) × Point O' E) : Prop :=
  OnPath accept table first (early ++ x.1) ∧ (early ++ x.1).length = Next.start ∧
    T.read.nonce (lastWire first (early ++ x.1)) < responseTries ∧
    Next.claim (lastWire first (early ++ x.1)) =
      sourceClaim β' key' openKey' (fun i => S'.embed (S'.pack source i)) x.2 ∧
    ∀ stage : Prefix Wire (Option Coord → Slot) total, stage.first = first →
      (∃ rest, stage.rest = (early ++ x.1) ++ rest) → T.Linked Next commit' stage

omit [Fintype E] in
theorem packStep_spec {Block : Type} {Ring : Block → Type} {Stmt Brk Wit Wk : Type}
    [∀ b, Zero (Ring b)] [Fintype Block] {S' : Shape} {O' : OpeningShape S'} {fold' : Descriptor}
    {Result' Source' : Type} {key' : Key S'} {openKey' : OpeningKey O'} {weight' : ℕ}
    {T : Tier Block Ring Stmt Brk Wit Wk Wire Coord Slot (Option (List E × E)) Table}
    {Next : Tier (Fin S'.blocks) (fun _ => Rq O'.carrierDegree) (Claim O' E)
      (LevelBreak key' openKey' (2 * (2 * weight') * fold'.sourceBound S')) (Witness O' fold')
      (Weak O') Wire Coord Slot Result' Source'}
    {commit' : Wire → S'.Payload} {β' : Module.Basis (Fin O'.planes) Zq E} {source : Table}
    (found : ∃ x, PackStepped accept table first early T Next commit' β' source x) :
    PackStepped accept table first early T Next commit' β' source
      (packStep accept table first early T Next commit' β' source) :=
  pick_spec (P := PackStepped accept table first early T Next commit' β' source) found

variable [DecidableEq E] [Degree2 E]

/-- The condition with which `traceStep` picks the messages: the conclusion of `traceLink`. -/
def TraceStepped {S : Shape} {O : OpeningShape S} {fold : Descriptor}
    {Ring Stmt Brk : Type} [Zero Ring] {S' : Shape} {O' : OpeningShape S'} {fold' : Descriptor}
    {Brk' Result' Source' : Type} {m' : ℕ}
    (B : Tier (Fin S.blocks) (fun _ => Ring) Stmt Brk (Witness O fold) (Weak O) Wire Coord Slot
      (Option (List E × E)) Table) (ν : ℕ)
    (Next : Tier (Fin S'.blocks) (fun _ => Rq S'.innerDegree) (TraceClaim O' E) Brk'
      (Witness O' fold') (Weak O') Wire Coord Slot Result' Source')
    (commit' : Wire → S'.Payload) (quarter' : 4 * m' = S'.innerDegree) (key' : Key S')
    (openKey' : OpeningKey O') (p s k : ℕ) (source : Table)
    (x : List ((Option Coord → Slot) × Wire) × List E × List E × List E × E) : Prop :=
  x.2.2.2.1.length = p ∧ x.2.2.1.length = s ∧ k ≤ x.2.1.length ∧
    OnPath accept table first (early ++ x.1) ∧ (early ++ x.1).length = Next.start ∧
    B.read.nonce (lastWire first (early ++ x.1)) < responseTries ∧
    Next.claim (lastWire first (early ++ x.1)) =
      honestTraceClaim quarter' key' openKey' (packed source) x.2.1 x.2.2.1 x.2.2.2.1
        x.2.2.2.2 ∧
    ∀ stage : Prefix Wire (Option Coord → Slot) total, stage.first = first →
      (∃ rest, stage.rest = (early ++ x.1) ++ rest) →
      (B.tensored ν).TraceLinked Next quarter' commit' stage

theorem traceStep_spec {S : Shape} {O : OpeningShape S} {fold : Descriptor}
    {Ring Stmt Brk : Type} [Zero Ring] {S' : Shape} {O' : OpeningShape S'} {fold' : Descriptor}
    {Brk' Result' Source' : Type} {m' : ℕ}
    {B : Tier (Fin S.blocks) (fun _ => Ring) Stmt Brk (Witness O fold) (Weak O) Wire Coord Slot
      (Option (List E × E)) Table} {ν : ℕ}
    {Next : Tier (Fin S'.blocks) (fun _ => Rq S'.innerDegree) (TraceClaim O' E) Brk'
      (Witness O' fold') (Weak O') Wire Coord Slot Result' Source'}
    {commit' : Wire → S'.Payload} {quarter' : 4 * m' = S'.innerDegree} {key' : Key S'}
    {openKey' : OpeningKey O'} {p s k : ℕ} {source : Table}
    (found : ∃ x, TraceStepped accept table first early B ν Next commit' quarter' key' openKey'
      p s k source x) :
    TraceStepped accept table first early B ν Next commit' quarter' key' openKey' p s k source
      (traceStep accept table first early B ν Next commit' quarter' key' openKey' p s k
        source) :=
  pick_spec (P := TraceStepped accept table first early B ν Next commit' quarter' key' openKey'
    p s k source) found

/-- The condition with which `terminalStep` picks the messages: the conclusion of
`terminalLink`. -/
def TerminalStepped {S : Shape} {O : OpeningShape S} {fold : Descriptor}
    {Ring Stmt Brk : Type} [Zero Ring] {S' : Shape} {m' : ℕ} {route : Route}
    (B : Tier (Fin S.blocks) (fun _ => Ring) Stmt Brk (Witness O fold) (Weak O) Wire Coord Slot
      (Option (List E × E)) Table) (ν : ℕ) (L : Terminal S' E Wire Coord Slot total route)
    (stateOf : Wire → Fin S'.blocks → Fin S'.innerRank → Rq S'.innerDegree)
    (statementOf : Wire → TerminalStatement S' E)
    (partialsOf : Wire → Fin S'.blocks → Rq S'.innerDegree) (quarter' : 4 * m' = S'.innerDegree)
    (p s k : ℕ) (source : Table)
    (x : List ((Option Coord → Slot) × Wire) × List E × List E × List E × E) : Prop :=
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

theorem terminalStep_spec {S : Shape} {O : OpeningShape S} {fold : Descriptor}
    {Ring Stmt Brk : Type} [Zero Ring] {S' : Shape} {m' : ℕ} {route : Route}
    {B : Tier (Fin S.blocks) (fun _ => Ring) Stmt Brk (Witness O fold) (Weak O) Wire Coord Slot
      (Option (List E × E)) Table} {ν : ℕ} {L : Terminal S' E Wire Coord Slot total route}
    {stateOf : Wire → Fin S'.blocks → Fin S'.innerRank → Rq S'.innerDegree}
    {statementOf : Wire → TerminalStatement S' E}
    {partialsOf : Wire → Fin S'.blocks → Rq S'.innerDegree} {quarter' : 4 * m' = S'.innerDegree}
    {p s k : ℕ} {source : Table}
    (found : ∃ x, TerminalStepped accept table first early B ν L stateOf statementOf partialsOf
      quarter' p s k source x) :
    TerminalStepped accept table first early B ν L stateOf statementOf partialsOf quarter' p s k
      source (terminalStep accept table first early B ν L stateOf statementOf partialsOf quarter'
        p s k source) :=
  pick_spec (P := TerminalStepped accept table first early B ν L stateOf statementOf partialsOf
    quarter' p s k source) found

/-- The condition with which `lastStep` picks the last messages: the conclusion of
`terminal_admitted`, with the response `z` in the message after the fold challenges of the
terminal `L`. -/
def LastStepped {S : Shape} {route : Route} (L : Terminal S E Wire Coord Slot total route)
    (z : S.Source) (later : List ((Option Coord → Slot) × Wire)) : Prop :=
  OnPath accept table first (early ++ later) ∧ (early ++ later).length = total ∧
    (∀ stage : Prefix Wire (Option Coord → Slot) total, stage.first = first →
      stage.rest = early ++ later → L.Passed stage) ∧
    ∃ wire rest, later = (answer table first early, wire) :: rest ∧ L.response wire = z

omit [Fintype E] [Fintype Coord] [DecidableEq Coord] [DecidableEq E] [Degree2 E] in
theorem lastStep_spec {S : Shape} {route : Route} {L : Terminal S E Wire Coord Slot total route}
    {z : S.Source} (found : ∃ later, LastStepped accept table first early L z later) :
    LastStepped accept table first early L z (lastStep accept table first early L z) :=
  pick_spec (P := LastStepped accept table first early L z) found

end Steps

section Values

variable {E : Type} [Field E] [Fintype E] [DecidableEq E] [Algebra Zq E] {B : Batch (Fin 2)}

omit [Fintype E] [DecidableEq E] in
/-- The value of the claim `Batch.stateClaim` of the two groups of the level 1 of Akita (136) at
points with four segments: `ϑ_0·S̃^♭(ρ_S) + ϑ_1·w̃(r_2)`, for the reference decommitment of the
setup prefix `flat` and the bounded source of the table `witness` (as in
`stateTower_complete`). -/
theorem stateClaim_offValue {β : ∀ g, Module.Basis (Fin (B.planes g)) Zq E} {openKey : B.OpenKey}
    {key₀ : Key (B.shape 0)} {key₁ : Key (B.shape 1)} {registry : (B.shape 0).Payload}
    {reference : Decommitment (B.shape 0)} {flat witness : Table}
    (opens : reference.Opens key₀ registry flat) (bounded : (B.shape 1).Bounded)
    {block₀ position₀ pack₀ tail₀ block₁ position₁ pack₁ tail₁ : List E}
    (blocks₀ : (B.shape 0).blocks ≤ 2 ^ block₀.length)
    (length₀ : (B.shape 0).blockLength = 2 ^ position₀.length)
    (stride₀ : (B.opening 0).stride = 2 ^ pack₀.length)
    (degree₀ : B.carrierDegree 0 = 2 ^ tail₀.length)
    (blocks₁ : (B.shape 1).blocks ≤ 2 ^ block₁.length)
    (length₁ : (B.shape 1).blockLength = 2 ^ position₁.length)
    (stride₁ : (B.opening 1).stride = 2 ^ pack₁.length)
    (degree₁ : B.carrierDegree 1 = 2 ^ tail₁.length)
    (live : ∀ cell, (B.shape 1).blocks * ((B.shape 1).blockLength * (B.shape 1).innerDegree) ≤
      cell → witness cell = 0) (ϑ : Fin 2 → E) :
    (Batch.stateClaim β openKey (offState key₁ registry reference witness)
      (Batch.pairOf (F := fun g => Point (B.opening g) E)
        (Point.ofSegments (B.opening 0) block₀ position₀ pack₀ tail₀)
        (Point.ofSegments (B.opening 1) block₁ position₁ pack₁ tail₁)) ϑ).value =
      ϑ 0 * mle (pack₀ ++ (tail₀ ++ (position₀ ++ block₀))) (lifted E flat) +
        ϑ 1 * mle (pack₁ ++ (tail₁ ++ (position₁ ++ block₁))) (lifted E witness) := by
  have value₀ : Akita.scalar (O := B.opening 0) (β 0)
      (Point.ofSegments (B.opening 0) block₀ position₀ pack₀ tail₀) (fun i t =>
        contract (β 0) (Point.ofSegments (B.opening 0) block₀ position₀ pack₀ tail₀) t
          (gadget (B.shape 0).sourceBase (reference.source i))) =
      mle (pack₀ ++ (tail₀ ++ (position₀ ++ block₀))) (lifted E flat) := by
    rw [scalar_contract_eq_mle (β 0) block₀ position₀ pack₀ tail₀ blocks₀ length₀ stride₀
      degree₀, opens.decodes]
    rfl
  have value₁ := sourceClaim_value (β := β 1) (key := key₁) (openKey := openKey.group 1) bounded
    witness block₁ position₁ pack₁ tail₁ blocks₁ length₁ stride₁ degree₁ live
  dsimp only [Batch.stateClaim]
  rw [Fin.sum_univ_two]
  exact congrArg₂ (· + ·) (congrArg (ϑ 0 * ·) value₀) (congrArg (ϑ 1 * ·) value₁)

omit [Fintype E] [DecidableEq E] in
/-- The commitment states `offState` of the level 1 open their payloads: the reference
decommitment of the setup prefix and the state of `commitSource` (as in
`stateTower_complete`). -/
theorem offState_opens {key : (g : Fin 2) → Key (B.shape g)} {registry : (B.shape 0).Payload}
    {reference : Decommitment (B.shape 0)} {flat : Table}
    (opens : reference.Opens (key 0) registry flat) (bounded : (B.shape 1).Bounded)
    (witness : Table) :
    ∀ g, ∃ table, (offState (key 1) registry reference witness g).2.Opens (key g)
      (offState (key 1) registry reference witness g).1 table := by
  intro g
  fin_cases g
  · exact ⟨flat, opens⟩
  · exact ⟨_, commitSource_opens bounded (key 1) _⟩

omit [Fintype E] [DecidableEq E] in
/-- The opening payload of the claim `Batch.stateClaim` does not read the weights. -/
theorem stateClaim_openPayload {β : ∀ g, Module.Basis (Fin (B.planes g)) Zq E}
    {openKey : B.OpenKey} {state : (g : Fin 2) → (B.shape g).Payload × Decommitment (B.shape g)}
    {point : (g : Fin 2) → Point (B.opening g) E} {weight : Fin 2 → E} :
    (Batch.stateClaim β openKey state point weight).openPayload =
      (Batch.stateClaim β openKey state point 0).openPayload := rfl

end Values

end Extract

end NightstreamFPrime.Spec.Compression.Akita
