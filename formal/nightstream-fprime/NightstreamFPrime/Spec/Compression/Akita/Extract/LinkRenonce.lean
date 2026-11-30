import NightstreamFPrime.Spec.Compression.Akita.Extract.SearchStep

/-! The links of the verifier of the opening of Akita after a change of the nonce of the response
search in one wire message (ePrint 2026/1983, revision of 2026-11-23, Lemma 10.7, Figure 4 and
Section 5.4).

The honest prover with the response nonce search sets the nonce of the wire message before the
fold challenges of a level after the transcript prefix of the earlier levels is fixed. The links
of the earlier levels hold on each transcript with the prefix before this change, and they read
the wire messages only through their data and the messages of the checks.

- `Root.weights_mapWire`, `RootLinked.mapWire`, `Tier.TraceLinked.mapWire` and
  `Terminal.Linked.mapWire`: the links are the same after a change `Replay.Prefix.mapWire f` of
  the wire messages that keeps what they read. The link `Tier.Offloaded` needs no such theorem:
  its prefix ends before the batching stage of the next level, not at a fold stage.
- `Page.renonce s n` sets the nonce `n` in the wire message `s` and changes no other wire message.
  `renonce_rest`: its transcript is the transcript with the other nonce in the message `s`.
- `RootLinked.renonce` to `Terminal.Linked.renonce`: the links of a level are the same after
  `Page.renonce` at the fold stage of the next level, when the readers read only the data.
- `extends_renonce`: a property that `Page.renonce` keeps, of each transcript with a prefix, holds
  for each transcript with the prefix with another nonce in its last message. -/

set_option autoImplicit false

namespace NightstreamFPrime.Spec.Compression.Akita.Extract

open scoped BigOperators
open NightstreamFPrime.Spec.Compression.Lib (mle)

attribute [local instance low] Classical.propDecidable

section Roots

variable {count : ℕ} {E Wire Coord Slot : Type} {total : ℕ}

theorem Root.weights_mapWire {Cand : Type} [Field E] [Fintype E] [DecidableEq E]
    [Fintype Coord] [DecidableEq Coord] [Fintype Slot] [Nonempty Slot]
    (R : Root E Wire Coord Slot Cand count total) (f : ℕ → Wire → Wire)
    (point : Prefix Wire (Option Coord → Slot) total) :
    R.weights (Replay.Prefix.mapWire f point) = R.weights point := by
  unfold Root.weights
  rw [Replay.Prefix.mapWire_reply]

/-- The link `RootLinked` of a batching root at the stage `start` is the same after a change of
the wire messages that keeps the claim of the fold `T` and the commitments, the values and the
points of the message before the stage `start`. -/
theorem RootLinked.mapWire {B : Batch (Fin count)} [Field E] [Fintype Slot]
    {key : (g : Fin count) → Key (B.shape g)} {openKey : B.OpenKey} {mass : Fin count → ℕ}
    {Result Source : Type}
    {T : Tier B.Block (fun b => Rq (B.carrierDegree b.1)) (B.Claim E)
      (B.LevelBreak key openKey fun g => 2 * (2 * mass g) * (B.fold g).sourceBound (B.shape g))
      B.Witness B.Weak Wire Coord Slot Result Source}
    {start : ℕ} {commit : Wire → (g : Fin count) → (B.shape g).Payload}
    {value : Wire → Fin count → E} {place : Wire → Fin count → List E} {weights : Fin count → E}
    (f : ℕ → Wire → Wire) {point : Prefix Wire (Option Coord → Slot) total}
    (inside : T.start ≤ point.rest.length) (before : start ≤ point.rest.length)
    (claim : T.claim (f T.start (point.wire T.start)) = T.claim (point.wire T.start))
    (commits : commit (f start (point.wire start)) = commit (point.wire start))
    (values : value (f start (point.wire start)) = value (point.wire start))
    (places : place (f start (point.wire start)) = place (point.wire start)) :
    RootLinked T start commit value place weights (Replay.Prefix.mapWire f point) ↔
      RootLinked T start commit value place weights point := by
  unfold RootLinked
  rw [Replay.Prefix.mapWire_wire f point inside, claim, Replay.Prefix.mapWire_wire f point before,
    commits, values, places, Replay.Prefix.mapWire_reply]

end Roots

section Links

variable {E : Type} [Field E] {Wire Coord Slot : Type} {total : ℕ}
  [Fintype Slot] [Fintype Coord] [DecidableEq Coord]

/-- The link `Tier.TraceLinked` from a level `T` to a trace level `N` is the same after a change
of the wire messages that keeps the messages of the checks of `T`, the checks and the nonce of `T`
at its fold stage, the claim of `N` and the commitment `commit` after the fold stage of `T`. -/
theorem Tier.TraceLinked.mapWire [Algebra Zq E] [Degree2 E] {S : Shape} {O : OpeningShape S}
    {fold : Descriptor} {S' : Shape} {O' : OpeningShape S'} {fold' : Descriptor}
    {Ring Stmt Brk Result' Source' Brk' : Type} [Zero Ring] {m : ℕ}
    {T : Tier (Fin S.blocks) (fun _ => Ring) Stmt Brk (Witness O fold) (Weak O) Wire Coord Slot
      (Option (List E × E × E)) Table}
    {N : Tier (Fin S'.blocks) (fun _ => Rq S'.innerDegree) (TraceClaim O' E) Brk'
      (Witness O' fold') (Weak O') Wire Coord Slot Result' Source'}
    {quarter : 4 * m = S'.innerDegree} {commit : Wire → S'.Payload} (next : N.start = T.finish)
    (f : ℕ → Wire → Wire) {point : Prefix Wire (Option Coord → Slot) total}
    (reads : ∀ k w, Replay.SameRead T.read (f k w) w)
    (check : T.check (f T.start (point.wire T.start)) = T.check (point.wire T.start))
    (nonce : T.read.nonce (f T.start (point.wire T.start)) = T.read.nonce (point.wire T.start))
    (claim : N.claim (f N.start (point.wire N.start)) = N.claim (point.wire N.start))
    (paid : commit (f (T.start + 1) (point.wire (T.start + 1))) =
      commit (point.wire (T.start + 1))) :
    T.TraceLinked N quarter commit (Replay.Prefix.mapWire f point) ↔
      T.TraceLinked N quarter commit point := by
  unfold Tier.TraceLinked
  rw [Replay.Prefix.mapWire_length]
  by_cases long : T.finish ≤ point.rest.length
  · have started : T.start + 1 ≤ point.rest.length :=
      (show T.start + 1 ≤ T.finish from Nat.le_add_right _ _).trans long
    have inside : N.start ≤ point.rest.length := by
      rw [next]
      exact long
    rw [T.decodes_mapWire f (Nat.le_of_succ_le started) nonce,
      T.game_mapWire _ f started check reads, Replay.Prefix.mapWire_wire f point inside, claim,
      Replay.Prefix.mapWire_wire f point started, paid]
  · exact ⟨fun linked => absurd linked.1 long, fun linked => absurd linked.1 long⟩

/-- The link `Terminal.Linked` from a level `T` to the terminal `L` is the same after a change of
the wire messages that keeps the messages of the checks of `T`, the checks and the nonce of `T` at
its fold stage, the statement of the message before the fold stage of `L`, and the state after
the fold stage of `T`. `reads`: the terminal reads its statement from the message before its fold
stage. -/
theorem Terminal.Linked.mapWire [Algebra Zq E] [Degree2 E] {S : Shape} {O : OpeningShape S}
    {fold : Descriptor} {S' : Shape} {Ring Stmt Brk : Type} [Zero Ring] {m : ℕ} {route : Route}
    {T : Tier (Fin S.blocks) (fun _ => Ring) Stmt Brk (Witness O fold) (Weak O) Wire Coord Slot
      (Option (List E × E × E)) Table}
    {L : Terminal S' E Wire Coord Slot total route} {quarter : 4 * m = S'.innerDegree}
    {stateOf : Wire → Fin S'.blocks → Fin S'.innerRank → Rq S'.innerDegree}
    {statementOf : Wire → TerminalStatement S' E} (next : L.start = T.finish)
    (reads : ∀ point, L.read point = statementOf (point.wire L.start))
    (f : ℕ → Wire → Wire) {point : Prefix Wire (Option Coord → Slot) total}
    (same : ∀ k w, Replay.SameRead T.read (f k w) w)
    (check : T.check (f T.start (point.wire T.start)) = T.check (point.wire T.start))
    (nonce : T.read.nonce (f T.start (point.wire T.start)) = T.read.nonce (point.wire T.start))
    (stated : statementOf (f L.start (point.wire L.start)) = statementOf (point.wire L.start))
    (kept : stateOf (f (T.start + 1) (point.wire (T.start + 1))) =
      stateOf (point.wire (T.start + 1))) :
    Terminal.Linked T L quarter stateOf (Replay.Prefix.mapWire f point) ↔
      Terminal.Linked T L quarter stateOf point := by
  unfold Terminal.Linked
  rw [Replay.Prefix.mapWire_length]
  by_cases long : T.finish ≤ point.rest.length
  · have started : T.start + 1 ≤ point.rest.length :=
      (show T.start + 1 ≤ T.finish from Nat.le_add_right _ _).trans long
    have inside : L.start ≤ point.rest.length := by
      rw [next]
      exact long
    have statement : L.statement (Replay.Prefix.mapWire f point) = L.statement point := by
      unfold Terminal.statement
      rw [reads, reads, Prefix.wire_take le_rfl, Prefix.wire_take le_rfl,
        Replay.Prefix.mapWire_wire f point inside, stated]
    rw [T.decodes_mapWire f (Nat.le_of_succ_le started) nonce,
      T.game_mapWire _ f started check same, statement,
      Replay.Prefix.mapWire_wire f point started, kept]
  · exact ⟨fun linked => absurd linked.1 long, fun linked => absurd linked.1 long⟩

end Links

section Renonce

variable {Data F : Type} {slots width cap : ℕ}

/-- The wire messages with the nonce `n` in the wire message `s` and no other change. -/
def Page.renonce (s : ℕ) (n : Fin (2 ^ 32)) (k : ℕ) (w : Page Data F slots width cap) :
    Page Data F slots width cap :=
  if k = s then { w with nonce := n } else w

theorem Page.renonce_data (s : ℕ) (n : Fin (2 ^ 32)) (k : ℕ) (w : Page Data F slots width cap) :
    (Page.renonce s n k w).data = w.data := by
  unfold Page.renonce
  split <;> rfl

theorem Page.renonce_of_ne {s k : ℕ} (n : Fin (2 ^ 32)) (w : Page Data F slots width cap)
    (other : k ≠ s) : Page.renonce s n k w = w :=
  ite_eq_right other

theorem Page.renonce_self (s : ℕ) (n : Fin (2 ^ 32)) (w : Page Data F slots width cap) :
    Page.renonce s n s w = { w with nonce := n } :=
  ite_eq_left rfl

theorem Page.sameRead_renonce [Zero F] (s : ℕ) (n : Fin (2 ^ 32)) (k : ℕ)
    (w : Page Data F slots width cap) : Replay.SameRead Page.read (Page.renonce s n k w) w :=
  Replay.sameRead_page (by
    unfold Page.renonce
    split <;> rfl)

theorem Prefix.mapWire_rest {Wire Reply : Type} {total : ℕ} (f : ℕ → Wire → Wire)
    (point : Prefix Wire Reply total) :
    (Replay.Prefix.mapWire f point).rest =
      point.rest.zipIdx.map fun x => (x.1.1, f (x.2 + 1) x.1.2) :=
  rfl

/-- The transcript after `Page.renonce` at the message after `moves`: the same moves with the
nonce `n` in this message. -/
theorem renonce_rest {Reply : Type} {total : ℕ}
    {point : Prefix (Page Data F slots width cap) Reply total}
    {moves rest : List (Reply × Page Data F slots width cap)} {reply : Reply}
    {w : Page Data F slots width cap} (n : Fin (2 ^ 32))
    (shape : point.rest = moves ++ (reply, w) :: rest) :
    (Replay.Prefix.mapWire (Page.renonce (moves.length + 1) n) point).rest =
      moves ++ (reply, { w with nonce := n }) :: rest := by
  rw [Prefix.mapWire_rest, shape]
  refine List.ext_getElem? fun i => ?_
  rw [List.getElem?_map, List.getElem?_zipIdx, Option.map_map]
  rcases Nat.lt_trichotomy i moves.length with below | rfl | above
  · rw [List.getElem?_append_left below, List.getElem?_append_left below]
    cases moves[i]? with
    | none => rfl
    | some x =>
        show some (x.1, Page.renonce (moves.length + 1) n (0 + i + 1) x.2) = some x
        rw [Page.renonce_of_ne (s := moves.length + 1) (k := 0 + i + 1) n _ (by omega)]
  · rw [List.getElem?_append_right (le_refl _), List.getElem?_append_right (le_refl _),
      Nat.sub_self, List.getElem?_cons_zero, List.getElem?_cons_zero]
    show some (reply, Page.renonce (moves.length + 1) n (0 + moves.length + 1) w) = _
    rw [Nat.zero_add, Page.renonce_self]
  · obtain ⟨j, rfl⟩ : ∃ j, i = moves.length + (j + 1) := ⟨i - moves.length - 1, by omega⟩
    rw [List.getElem?_append_right (by omega : moves.length ≤ moves.length + (j + 1)),
      List.getElem?_append_right (by omega : moves.length ≤ moves.length + (j + 1)),
      Nat.add_sub_cancel_left, List.getElem?_cons_succ, List.getElem?_cons_succ]
    cases rest[j]? with
    | none => rfl
    | some x =>
        show some (x.1, Page.renonce (moves.length + 1) n (0 + (moves.length + (j + 1)) + 1)
          x.2) = some x
        rw [Page.renonce_of_ne (s := moves.length + 1) (k := 0 + (moves.length + (j + 1)) + 1)
          n _ (by omega)]

/-- A property that `Page.renonce` keeps holds for each transcript with a prefix whose last
message has another nonce, when it holds for each transcript with the prefix. -/
theorem extends_renonce {Reply : Type} {total : ℕ} {first : Page Data F slots width cap}
    {moves : List (Reply × Page Data F slots width cap)} {reply : Reply}
    {w : Page Data F slots width cap} (n : Fin (2 ^ 32))
    {holds : Prefix (Page Data F slots width cap) Reply total → Prop}
    (invariant : ∀ point : Prefix (Page Data F slots width cap) Reply total,
      moves.length + 1 ≤ point.rest.length →
      (holds (Replay.Prefix.mapWire (Page.renonce (moves.length + 1) w.nonce) point) ↔
        holds point))
    (held : ∀ stage : Prefix (Page Data F slots width cap) Reply total, stage.first = first →
      (∃ rest, stage.rest = (moves ++ [(reply, w)]) ++ rest) → holds stage) :
    ∀ stage : Prefix (Page Data F slots width cap) Reply total, stage.first = first →
      (∃ rest, stage.rest = (moves ++ [(reply, { w with nonce := n })]) ++ rest) →
        holds stage := by
  intro stage rooted ⟨rest, shape⟩
  rw [List.append_assoc, List.singleton_append] at shape
  refine (invariant stage (by rw [shape]; simp)).mp (held _ ?_ ⟨rest, ?_⟩)
  · show Page.renonce (moves.length + 1) w.nonce 0 stage.first = first
    rw [Page.renonce_of_ne _ _ (Nat.succ_ne_zero _).symm, rooted]
  · rw [renonce_rest w.nonce shape, List.append_assoc, List.singleton_append]

end Renonce

section Renonced

variable {Data F E : Type} [Zero F] [Field E] {slots width cap : ℕ} {Coord Slot : Type}
  {total : ℕ} [Fintype Slot] [Fintype Coord] [DecidableEq Coord]

local notation "Wire" => Page Data F slots width cap

omit [Zero F] in
/-- `RootLinked.mapWire` with the length of the transcript for `Page.renonce` at the fold stage
of the root fold `T`, when the claim of `T` reads only the data of a wire message. -/
theorem RootLinked.renonce {count : ℕ} {B : Batch (Fin count)} [Fintype E] [DecidableEq E]
    [Algebra Zq E] [Nonempty Slot] {key : (g : Fin count) → Key (B.shape g)} {openKey : B.OpenKey}
    {mass : Fin count → ℕ} {Result Source : Type}
    {T : Tier B.Block (fun b => Rq (B.carrierDegree b.1)) (B.Claim E)
      (B.LevelBreak key openKey fun g => 2 * (2 * mass g) * (B.fold g).sourceBound (B.shape g))
      B.Witness B.Weak Wire Coord Slot Result Source}
    {start : ℕ} {read : Reader Wire} {commit : Wire → (g : Fin count) → (B.shape g).Payload}
    {value : Wire → Fin count → E} {place : Wire → Fin count → List E} (before : start < T.start)
    (claimed : ∀ w w' : Wire, w.data = w'.data → T.claim w = T.claim w') (n : Fin (2 ^ 32))
    (point : Prefix Wire (Option Coord → Slot) total) (inside : T.start ≤ point.rest.length) :
    (start < (Replay.Prefix.mapWire (Page.renonce T.start n) point).rest.length ∧
      RootLinked T start commit value place
        ((claimsRoot (Coord := Coord) (Slot := Slot) (total := total) start read value
          place).weights (Replay.Prefix.mapWire (Page.renonce T.start n) point))
        (Replay.Prefix.mapWire (Page.renonce T.start n) point)) ↔
    (start < point.rest.length ∧
      RootLinked T start commit value place
        ((claimsRoot (Coord := Coord) (Slot := Slot) (total := total) start read value
          place).weights point) point) := by
  have other : start ≠ T.start := Nat.ne_of_lt before
  rw [Replay.Prefix.mapWire_length, Root.weights_mapWire,
    RootLinked.mapWire _ inside (Nat.le_of_lt (Nat.lt_of_lt_of_le before inside))
      (claimed _ _ (Page.renonce_data ..)) (by rw [Page.renonce_of_ne _ _ other])
      (by rw [Page.renonce_of_ne _ _ other]) (by rw [Page.renonce_of_ne _ _ other])]

/-- `Tier.Linked.mapWire` for `Page.renonce` at the fold stage of the next level `N`, when the
claim of `N` and the commitment read only the data of a wire message. -/
theorem Tier.Linked.renonce {S' : Shape} {O' : OpeningShape S'}
    {fold' : Descriptor} {Block : Type} {Ring : Block → Type}
    {Stmt Brk Wit Wk Result' Source' : Type}
    [∀ b, Zero (Ring b)] [Fintype Block] {key' : Key S'} {openKey' : OpeningKey O'} {weight' : ℕ}
    {T : Tier Block Ring Stmt Brk Wit Wk Wire Coord Slot (Option (List E × E)) Table}
    {N : Tier (Fin S'.blocks) (fun _ => Rq O'.carrierDegree) (Claim O' E)
      (LevelBreak key' openKey' (2 * (2 * weight') * fold'.sourceBound S')) (Witness O' fold')
      (Weak O') Wire Coord Slot Result' Source'}
    {commit : Wire → S'.Payload} (next : N.start = T.finish) (reader : T.read = Page.read)
    (claimed : ∀ w w' : Wire, w.data = w'.data → N.claim w = N.claim w')
    (paid : ∀ w w' : Wire, w.data = w'.data → commit w = commit w') (n : Fin (2 ^ 32))
    (point : Prefix Wire (Option Coord → Slot) total) :
    T.Linked N commit (Replay.Prefix.mapWire (Page.renonce N.start n) point) ↔
      T.Linked N commit point := by
  have below : T.start ≠ N.start := by
    rw [next]
    exact Nat.ne_of_lt (Nat.lt_of_lt_of_le (Nat.lt_succ_self _) (Nat.le_add_right _ _))
  refine Tier.Linked.mapWire next (Page.renonce N.start n)
    (fun k w => by rw [reader]; exact Page.sameRead_renonce N.start n k w)
    (by rw [Page.renonce_of_ne _ _ below]) (by rw [Page.renonce_of_ne _ _ below])
    (claimed _ _ (Page.renonce_data ..)) (paid _ _ (Page.renonce_data ..))

/-- `Tier.TraceLinked.mapWire` for `Page.renonce` at the fold stage of the next level `N`, when
the claim of `N` and the commitment read only the data of a wire message. -/
theorem Tier.TraceLinked.renonce [Algebra Zq E] [Degree2 E] {S : Shape} {O : OpeningShape S}
    {fold : Descriptor} {S' : Shape} {O' : OpeningShape S'} {fold' : Descriptor}
    {Ring Stmt Brk Result' Source' Brk' : Type} [Zero Ring] {m : ℕ}
    {T : Tier (Fin S.blocks) (fun _ => Ring) Stmt Brk (Witness O fold) (Weak O) Wire Coord Slot
      (Option (List E × E × E)) Table}
    {N : Tier (Fin S'.blocks) (fun _ => Rq S'.innerDegree) (TraceClaim O' E) Brk'
      (Witness O' fold') (Weak O') Wire Coord Slot Result' Source'}
    {quarter : 4 * m = S'.innerDegree} {commit : Wire → S'.Payload} (next : N.start = T.finish)
    (reader : T.read = Page.read)
    (claimed : ∀ w w' : Wire, w.data = w'.data → N.claim w = N.claim w')
    (paid : ∀ w w' : Wire, w.data = w'.data → commit w = commit w') (n : Fin (2 ^ 32))
    (point : Prefix Wire (Option Coord → Slot) total) :
    T.TraceLinked N quarter commit (Replay.Prefix.mapWire (Page.renonce N.start n) point) ↔
      T.TraceLinked N quarter commit point := by
  have below : T.start ≠ N.start := by
    rw [next]
    exact Nat.ne_of_lt (Nat.lt_of_lt_of_le (Nat.lt_succ_self _) (Nat.le_add_right _ _))
  refine Tier.TraceLinked.mapWire next (Page.renonce N.start n)
    (fun k w => by rw [reader]; exact Page.sameRead_renonce N.start n k w)
    (by rw [Page.renonce_of_ne _ _ below]) (by rw [Page.renonce_of_ne _ _ below])
    (claimed _ _ (Page.renonce_data ..)) (paid _ _ (Page.renonce_data ..))

/-- `Terminal.Linked.mapWire` for `Page.renonce` at the fold stage of the terminal, when the
statement and the state read only the data of a wire message. -/
theorem Terminal.Linked.renonce [Algebra Zq E] [Degree2 E] {S : Shape} {O : OpeningShape S}
    {fold : Descriptor} {S' : Shape} {Ring Stmt Brk : Type} [Zero Ring] {m : ℕ} {route : Route}
    {T : Tier (Fin S.blocks) (fun _ => Ring) Stmt Brk (Witness O fold) (Weak O) Wire Coord Slot
      (Option (List E × E × E)) Table}
    {L : Terminal S' E Wire Coord Slot total route} {quarter : 4 * m = S'.innerDegree}
    {stateOf : Wire → Fin S'.blocks → Fin S'.innerRank → Rq S'.innerDegree}
    {statementOf : Wire → TerminalStatement S' E} (next : L.start = T.finish)
    (reads : ∀ point, L.read point = statementOf (point.wire L.start))
    (reader : T.read = Page.read)
    (stated : ∀ w w' : Wire, w.data = w'.data → statementOf w = statementOf w')
    (kept : ∀ w w' : Wire, w.data = w'.data → stateOf w = stateOf w') (n : Fin (2 ^ 32))
    (point : Prefix Wire (Option Coord → Slot) total) :
    Terminal.Linked T L quarter stateOf (Replay.Prefix.mapWire (Page.renonce L.start n) point) ↔
      Terminal.Linked T L quarter stateOf point := by
  have below : T.start ≠ L.start := by
    rw [next]
    exact Nat.ne_of_lt (Nat.lt_of_lt_of_le (Nat.lt_succ_self _) (Nat.le_add_right _ _))
  refine Terminal.Linked.mapWire next reads (Page.renonce L.start n)
    (fun k w => by rw [reader]; exact Page.sameRead_renonce L.start n k w)
    (by rw [Page.renonce_of_ne _ _ below]) (by rw [Page.renonce_of_ne _ _ below])
    (stated _ _ (Page.renonce_data ..)) (kept _ _ (Page.renonce_data ..))

end Renonced

end NightstreamFPrime.Spec.Compression.Akita.Extract
