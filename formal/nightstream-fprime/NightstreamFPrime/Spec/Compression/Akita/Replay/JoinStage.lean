import NightstreamFPrime.Spec.Compression.Akita.Replay.StageTrace

/-! The `Note` of each wire message of the model from the state of the replay before the work of
its stage, for `key20.aks` (Akita revision `d50f700`; ePrint 2026/1983, revision of 2026-11-23,
Figure 4).

- `Prefix.mapWire f point` is the transcript with each wire message `k` replaced by `f k` of it.
  `SameRead read w w'`: the reader gives the same messages of the checks for `w` and `w'`.
  `pathOf_congr` and `Tier.Shows.mapWire`: a level shows the same challenges and path after a
  change of the wire messages that keeps the messages of the checks and the checks of the level. -/

set_option autoImplicit false

namespace NightstreamFPrime.Spec.Compression.Akita.Replay

open NightstreamFPrime.Spec.Compression.Lib NightstreamFPrime.Spec.Compression.Game
open NightstreamFPrime.Spec.Compression (Game)
open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Extract (Tier Presents view Prefix)

open Replayer

section Skeleton

/-- The keys that `traceClaimIn` reads at the level `level`. -/
def traceKeys (level : ℕ) : List Key :=
  [⟨level, "fused.point", none⟩, ⟨level + 1, "tensor.sumcheck.point", none⟩,
    ⟨level + 1, "tensor.eta", none⟩, ⟨level, "next_witness", none⟩,
    ⟨level + 1, "opening_payload", none⟩, ⟨level + 1, "tensor.final_claims", none⟩]

/-- The operation squeezes challenges from the sponge. -/
def isDraw : Op → Bool
  | .challenge .. | .squeeze .. => true
  | _ => false

end Skeleton

section Congr

variable {E : Type} [Field E] [Algebra Zq E] [Degree2 E] (pub : Public) {s s' : Replayer}

/-- `traceClaimIn` is a function of the recorded values and field messages of `traceKeys`. -/
theorem traceClaimIn_congr {level : ℕ} (L' : Key20.Level) {m : ℕ}
    (quarter : 4 * m = L'.shape.innerDegree)
    (same : ∀ k ∈ traceKeys level,
      recordedIn s' k = recordedIn s k ∧ s'.fields.get? k = s.fields.get? k) :
    traceClaimIn (E := E) s' level L' quarter = traceClaimIn s level L' quarter := by
  have point := (same ⟨level, "fused.point", none⟩ (by simp [traceKeys])).1
  have tensor := (same ⟨level + 1, "tensor.sumcheck.point", none⟩ (by simp [traceKeys])).1
  have eta := (same ⟨level + 1, "tensor.eta", none⟩ (by simp [traceKeys])).1
  have witness := (same ⟨level, "next_witness", none⟩ (by simp [traceKeys])).2
  have payload := (same ⟨level + 1, "opening_payload", none⟩ (by simp [traceKeys])).2
  have final := (same ⟨level + 1, "tensor.final_claims", none⟩ (by simp [traceKeys])).1
  simp only [traceClaimIn, firstIn, point, tensor, eta, witness, payload, final]

/-- The payload of `traceClaimIn` is a function of `next_witness` of its level. -/
theorem traceClaimIn_payload {level : ℕ} (L' : Key20.Level) {m : ℕ}
    (quarter : 4 * m = L'.shape.innerDegree)
    (witness : s'.fields.get? ⟨level, "next_witness", none⟩ =
      s.fields.get? ⟨level, "next_witness", none⟩) :
    (traceClaimIn (E := E) s' level L' quarter).payload =
      (traceClaimIn (E := E) s level L' quarter).payload := by
  simp only [traceClaimIn, Extract.TraceClaim.ofPoint, witness]

/-- The state `(t_i)_i` of the terminal is a function of the field message `terminal_t`. -/
theorem stateIn_congr (tLast : ℕ → Rq Key20.terminal.innerDegree)
    (sent : s'.fields.get? ⟨5, "terminal_t", none⟩ = s.fields.get? ⟨5, "terminal_t", none⟩) :
    stateOf Key20.terminal (terminalMessagesIn s' 6) tLast =
      stateOf Key20.terminal (terminalMessagesIn s 6) tLast := by
  have same : (terminalMessagesIn s' 6).t = (terminalMessagesIn s 6).t :=
    congrArg (fun found => found.getD #[]) sent
  unfold stateOf
  rw [same]

/-- The partials `(e_i)_i` of the terminal are a function of the field message `terminal.e`. -/
theorem partialsIn_congr (eLast : Rq Key20.terminal.innerDegree)
    (sent : s'.fields.get? ⟨6, "terminal.e", none⟩ = s.fields.get? ⟨6, "terminal.e", none⟩) :
    partialsOf Key20.terminal (terminalMessagesIn s' 6) eLast =
      partialsOf Key20.terminal (terminalMessagesIn s 6) eLast := by
  have same : (terminalMessagesIn s' 6).e = (terminalMessagesIn s 6).e :=
    congrArg (fun found => found.getD #[]) sent
  unfold partialsOf
  rw [same]

end Congr

section MapWire

variable {Wire Reply : Type} {total : ℕ}

/-- The transcript with each wire message `k` replaced by `f k` of it. -/
def Prefix.mapWire (f : ℕ → Wire → Wire) (point : Prefix Wire Reply total) :
    Prefix Wire Reply total :=
  ⟨f 0 point.first, point.rest.zipIdx.map fun x => (x.1.1, f (x.2 + 1) x.1.2), by
    rw [List.length_map, List.length_zipIdx]
    exact point.short⟩

theorem Prefix.mapWire_length (f : ℕ → Wire → Wire) (point : Prefix Wire Reply total) :
    (Prefix.mapWire f point).rest.length = point.rest.length := by
  show (point.rest.zipIdx.map _).length = _
  rw [List.length_map, List.length_zipIdx]

theorem Prefix.mapWire_reply (f : ℕ → Wire → Wire) (point : Prefix Wire Reply total) (k : ℕ) :
    (Prefix.mapWire f point).reply k = point.reply k := by
  show ((point.rest.zipIdx.map _)[k]?).map Prod.fst = (point.rest[k]?).map Prod.fst
  rw [List.getElem?_map, List.getElem?_zipIdx]
  cases point.rest[k]? <;> rfl

theorem Prefix.mapWire_wire (f : ℕ → Wire → Wire) (point : Prefix Wire Reply total) {k : ℕ}
    (inside : k ≤ point.rest.length) : (Prefix.mapWire f point).wire k = f k (point.wire k) := by
  rcases k with _ | k
  · rfl
  · have found : point.rest[k]? = some point.rest[k] := List.getElem?_eq_getElem inside
    show (((point.rest.zipIdx.map _)[k]?).map Prod.snd).getD _ =
      f (k + 1) (((point.rest[k]?).map Prod.snd).getD point.first)
    rw [List.getElem?_map, List.getElem?_zipIdx, found]
    simp

/-- A list is related entry by entry to its image under a map of its entries with their
indices. -/
theorem forall₂_zipIdx_map {α β : Type} {R : β → α → Prop} (g : α × ℕ → β)
    (each : ∀ x i, R (g (x, i)) x) : ∀ (l : List α) (n : ℕ), List.Forall₂ R ((l.zipIdx n).map g) l
  | [], _ => .nil
  | x :: l, n => .cons (each x n) (forall₂_zipIdx_map g each l (n + 1))

/-- The reader gives the same messages of the checks for the wire messages `w` and `w'`. -/
def SameRead (read : Extract.Reader Wire) (w w' : Wire) : Prop :=
  ∀ (M : Type) [Nonempty M] (i : ℕ), read.message M w i = read.message M w' i

/-- The path of a game on a transcript segment is the same for wire messages with the same
messages of the checks and the same answers. -/
theorem pathOf_congr {α : Type} [Fintype Reply] (read : Extract.Reader Wire) (game : Game α) :
    ∀ (wire wire' : Wire) (index : ℕ) (moves moves' : List (Reply × Wire)),
      SameRead read wire wire' →
      List.Forall₂ (fun a b => a.1 = b.1 ∧ SameRead read a.2 b.2) moves moves' →
      Extract.pathOf read game wire index moves = Extract.pathOf read game wire' index moves' := by
  induction game with
  | pure a => exact fun _ _ _ _ _ _ _ => rfl
  | draw C bad next induction =>
      intro wire wire' index moves moves' first rest
      cases rest with
      | nil => rfl
      | @cons a b l l' head tail =>
          show Move.draw (Extract.sample Reply C a.1) ::
              Extract.pathOf read (next (Extract.sample Reply C a.1)) a.2 0 l =
            Move.draw (Extract.sample Reply C b.1) ::
              Extract.pathOf read (next (Extract.sample Reply C b.1)) b.2 0 l'
          rw [head.1]
          exact congrArg _ (induction _ _ _ _ _ _ head.2 tail)
  | recv M next induction =>
      intro wire wire' index moves moves' first rest
      show Move.recv (read.message M wire index) ::
          Extract.pathOf read (next (read.message M wire index)) wire (index + 1) moves =
        Move.recv (read.message M wire' index) ::
          Extract.pathOf read (next (read.message M wire' index)) wire' (index + 1) moves'
      rw [first M index]
      exact congrArg _ (induction _ _ _ _ _ _ first rest)

/-- Wire messages with the same cells have the same messages of the checks. -/
theorem sameRead_page {Data F : Type} {slots width cap : ℕ} [Zero F]
    {w w' : Extract.Page Data F slots width cap} (cells : w.cells = w'.cells) :
    SameRead Extract.Page.read w w' := by
  intro M _ i
  show (if inside : i < slots then (w.cells ⟨i, inside⟩).message M else Classical.arbitrary M) =
    (if inside : i < slots then (w'.cells ⟨i, inside⟩).message M else Classical.arbitrary M)
  rw [cells]

end MapWire

section Shows

variable {Block : Type} {Ring : Block → Type} [∀ b, Zero (Ring b)]
  {Stmt Brk Wit Weak Wire Coord Slot Result Source : Type} [Fintype Coord] [DecidableEq Coord]
  [Fintype Slot] [Nonempty Slot] {total : ℕ}

omit [Nonempty Slot] in
/-- A level shows the same challenges and path on the transcript with the wire messages `f k`,
when `f` keeps the messages of the checks and the checks of the level at its fold stage. -/
theorem Tier.Shows.mapWire {T : Tier Block Ring Stmt Brk Wit Weak Wire Coord Slot Result Source}
    {c : (b : Block) → Ring b} {path : List Move} {source : Source}
    {point : Prefix Wire (Option Coord → Slot) total} (f : ℕ → Wire → Wire)
    (long : T.finish ≤ point.rest.length)
    (check : T.check (f T.start (point.wire T.start)) = T.check (point.wire T.start))
    (reads : ∀ k w, SameRead T.read (f k w) w) (shows : Tier.Shows T c path source point) :
    Tier.Shows T c path source (Prefix.mapWire f point) := by
  obtain ⟨⟨reply, answered, decoded⟩, presented⟩ := shows
  have started : T.start + 1 ≤ point.rest.length :=
    (show T.start + 1 ≤ T.finish from Nat.le_add_right _ _).trans long
  have challenge : T.challenge (Prefix.mapWire f point) = T.challenge point := by
    funext b
    unfold Tier.challenge Extract.challengeAt
    rw [Prefix.mapWire_reply]
  refine ⟨⟨reply, (Prefix.mapWire_reply f point _).trans answered, decoded⟩, ?_⟩
  show Extract.pathOf T.read
    (T.check ((Prefix.mapWire f point).wire T.start) (T.challenge (Prefix.mapWire f point)) source)
    ((Prefix.mapWire f point).wire (T.start + 1)) 0
    ((((Prefix.mapWire f point).rest.take T.finish).drop (T.start + 1)).map
      fun move => (view move.1, move.2)) = path
  rw [challenge, Prefix.mapWire_wire f point (Nat.le_of_succ_le started),
    Prefix.mapWire_wire f point started, check]
  refine (pathOf_congr T.read _ _ _ 0 _ _ (reads _ _) ?_).trans presented
  refine List.forall₂_map_left_iff.mpr (List.forall₂_map_right_iff.mpr ?_)
  refine List.Forall₂.imp (fun a b same => ⟨congrArg view same.1, same.2⟩)
    (List.forall₂_drop _ (List.forall₂_take _ (forall₂_zipIdx_map
      (R := fun a b => a.1 = b.1 ∧ SameRead T.read a.2 b.2) _
      (fun x i => ⟨rfl, reads _ _⟩) point.rest 0)))

end Shows

end NightstreamFPrime.Spec.Compression.Akita.Replay
