import NightstreamFPrime.Spec.Compression.Akita.Extract.Honest
import NightstreamFPrime.Spec.Compression.Akita.Extract.Recursion
import NightstreamFPrime.Spec.Compression.Akita.Replay.JoinStage

/-! One step of the response nonce search of the honest prover of Akita (ePrint 2026/1983,
revision of 2026-11-23, Lemma 10.7 and Section 5.4; `first_jointly_accepted_nonce` of
`crates/akita-prover/src/protocol/fold_grind.rs`).

- `firstNonce ok` is the first nonce `n = 0, 1, …, responseTries − 1` with `ok n`, and 0 when no
  such nonce exists. `firstNonce_lt`: it is below `responseTries`. `firstNonce_spec`: when a
  nonce below `responseTries` has `ok`, `firstNonce ok` has `ok` and no smaller nonce has it.
  `firstNonce_congr`: it reads `ok` only below `responseTries`.
- `OnPath.init` and `OnPath.setLast`: a prefix on the path of the table stays on the path after a
  change of its last wire message.
- `settle_congr`, `position_congr`: a game reads a wire message only through the messages of the
  checks.
- `Tier.game_mapWire`, `Tier.decodes_mapWire` and `Tier.Linked.mapWire`: the game of the checks,
  the acceptance of the work slots and the link `Tier.Linked` are the same after a change
  `Replay.Prefix.mapWire f` of the wire messages that keeps the messages of the checks, the checks
  and the nonce at the fold stage, the claim of the next level and the commitment. -/

set_option autoImplicit false

namespace NightstreamFPrime.Spec.Compression.Akita.Extract

open NightstreamFPrime.Spec.Compression (Game)

attribute [local instance low] Classical.propDecidable

section Search

/-- The nonce of the response search of the honest prover: the first nonce
`n = 0, 1, …, responseTries − 1` with `ok n` (Akita Lemma 10.7; `first_jointly_accepted_nonce` of
the Akita code), and 0 when no nonce below `responseTries` has `ok`. -/
noncomputable def firstNonce (ok : ℕ → Prop) : ℕ :=
  if found : ∃ n, n < responseTries ∧ ok n then Nat.find found else 0

theorem firstNonce_lt (ok : ℕ → Prop) : firstNonce ok < responseTries := by
  unfold firstNonce
  split
  · rename_i found
    exact (Nat.find_spec found).1
  · exact show 0 < 2 ^ 12 from Nat.two_pow_pos 12

theorem firstNonce_spec {ok : ℕ → Prop} (found : ∃ n < responseTries, ok n) :
    ok (firstNonce ok) ∧ ∀ m < firstNonce ok, ¬ ok m := by
  unfold firstNonce
  rw [dite_eq_left found]
  exact ⟨(Nat.find_spec found).2, fun m below holds =>
    Nat.find_min found below ⟨below.trans (Nat.find_spec found).1, holds⟩⟩

theorem firstNonce_of_none {ok : ℕ → Prop} (none : ¬ ∃ n < responseTries, ok n) :
    firstNonce ok = 0 :=
  dite_eq_right none

theorem firstNonce_congr {ok ok' : ℕ → Prop} (same : ∀ n < responseTries, ok n ↔ ok' n) :
    firstNonce ok = firstNonce ok' := by
  by_cases found : ∃ n < responseTries, ok n
  · have found' : ∃ n < responseTries, ok' n :=
      let ⟨n, below, holds⟩ := found
      ⟨n, below, (same n below).mp holds⟩
    obtain ⟨holds, least⟩ := firstNonce_spec found
    obtain ⟨holds', least'⟩ := firstNonce_spec found'
    exact Nat.le_antisymm (Nat.not_lt.mp fun below => least _ below
      ((same _ (firstNonce_lt ok')).mpr holds')) (Nat.not_lt.mp fun below => least' _ below
      ((same _ (firstNonce_lt ok)).mp holds))
  · have none' : ¬ ∃ n < responseTries, ok' n := fun ⟨n, below, holds⟩ =>
      found ⟨n, below, (same n below).mpr holds⟩
    rw [firstNonce_of_none found, firstNonce_of_none none']

end Search

section Path

variable {Wire Reply : Type} [Nonempty Reply] {total : ℕ}
  {accept : Prefix Wire Reply total → Prop} {table : Prefix Wire Reply total → Reply}

theorem pointPath_length_le (proof : ℕ → Wire) :
    ∀ level, (pointPath total accept proof table level).rest.length ≤ level
  | 0 => le_of_eq rfl
  | level + 1 => by
      have earlier := pointPath_length_le proof level
      show ((transcript total accept).step proof (pointPath total accept proof table level)
        (table (pointPath total accept proof table level))).rest.length ≤ level + 1
      by_cases room : (pointPath total accept proof table level).rest.length < total
      · rw [transcript_step proof _ _ room]
        simp only [Prefix.snoc, List.length_append, List.length_singleton]
        omega
      · have stay : (transcript total accept).step proof (pointPath total accept proof table level)
            (table (pointPath total accept proof table level)) =
              pointPath total accept proof table level := dite_eq_right room
        rw [stay]
        omega

theorem pointPath_congr {proof other : ℕ → Wire} :
    ∀ level, (∀ k ≤ level, proof k = other k) →
      pointPath total accept proof table level = pointPath total accept other table level
  | 0, same => by
      show (⟨proof 0, [], Nat.zero_le _⟩ : Prefix Wire Reply total) = ⟨other 0, [], Nat.zero_le _⟩
      rw [same 0 le_rfl]
  | level + 1, same => by
      have earlier := pointPath_congr level fun k below => same k (Nat.le_succ_of_le below)
      have short := pointPath_length_le (accept := accept) (table := table) other level
      show (transcript total accept).step proof (pointPath total accept proof table level)
          (table (pointPath total accept proof table level)) =
        (transcript total accept).step other (pointPath total accept other table level)
          (table (pointPath total accept other table level))
      rw [earlier]
      by_cases room : (pointPath total accept other table level).rest.length < total
      · rw [transcript_step proof _ _ room, transcript_step other _ _ room]
        have last : proof ((pointPath total accept other table level).rest.length + 1) =
            other ((pointPath total accept other table level).rest.length + 1) :=
          same _ (Nat.succ_le_succ short)
        rw [last]
      · have stay : ∀ proof' : ℕ → Wire, (transcript total accept).step proof'
            (pointPath total accept other table level)
            (table (pointPath total accept other table level)) =
              pointPath total accept other table level := fun _ => dite_eq_right room
        rw [stay, stay]

/-- A prefix on the path of the table without its last move is on the path, and the answer of
the last move is the answer of the table. -/
theorem OnPath.init {first : Wire} {moves : List (Reply × Wire)} {move : Reply × Wire}
    (on : OnPath accept table first (moves ++ [move])) :
    OnPath accept table first moves ∧ move.1 = answer table first moves ∧
      moves.length < total := by
  have key : ∀ proof : ℕ → Wire, proof 0 = first →
      (∀ index (inside : index < moves.length), proof (index + 1) = moves[index].2) →
      ∃ room : moves.length < total,
        pointPath total accept proof table moves.length = ⟨first, moves, room.le⟩ ∧
          move.1 = table ⟨first, moves, room.le⟩ := by
    intro proof zero later
    obtain ⟨extended, extendedOf⟩ : ∃ extended : ℕ → Wire,
        extended = Function.update proof (moves.length + 1) move.2 := ⟨_, rfl⟩
    have agree : ∀ k ≤ moves.length, extended k = proof k := fun k below => by
      rw [extendedOf, Function.update_of_ne (by omega)]
    obtain ⟨short, here⟩ := on extended (by rw [agree 0 (Nat.zero_le _), zero])
      fun index inside => by
        have bound : index < moves.length + 1 := by simpa using inside
        rcases Nat.lt_succ_iff_lt_or_eq.mp bound with below | rfl
        · rw [agree (index + 1) below, later index below, List.getElem_append_left below]
        · rw [extendedOf, Function.update_self]
          simp only [List.getElem_concat_length]
    have grown : (moves ++ [move]).length = moves.length + 1 := by simp
    have whole := (congrArg (pointPath total accept extended table) grown).symm.trans here
    have same := pointPath_congr (accept := accept) (table := table) moves.length agree
    have length := pointPath_length_le (accept := accept) (table := table) extended moves.length
    change (transcript total accept).step extended
      (pointPath total accept extended table moves.length)
      (table (pointPath total accept extended table moves.length)) = _ at whole
    by_cases room : (pointPath total accept extended table moves.length).rest.length < total
    · rw [transcript_step extended _ _ room] at whole
      have rest := congrArg Prefix.rest whole
      have head := congrArg Prefix.first whole
      simp only [Prefix.snoc] at rest head
      obtain ⟨before, last⟩ := List.append_inj' rest rfl
      have found : pointPath total accept extended table moves.length =
          ⟨first, moves, by rw [← before]; exact room.le⟩ := Prefix.ext head before
      rw [before] at room
      refine ⟨room, same.symm.trans found, ?_⟩
      rw [← (List.singleton_inj.mp last), ← found]
    · have stay : (transcript total accept).step extended
          (pointPath total accept extended table moves.length)
          (table (pointPath total accept extended table moves.length)) =
            pointPath total accept extended table moves.length := dite_eq_right room
      rw [stay] at whole
      have long := congrArg (fun point : Prefix Wire Reply total => point.rest.length) whole
      simp only [List.length_append, List.length_singleton] at long
      omega
  obtain ⟨room, -, answered⟩ := key (fun k => if k = 0 then first else
      ((moves[k - 1]?).map Prod.snd).getD first) rfl fun index inside => by
    simp [List.getElem?_eq_getElem inside]
  refine ⟨fun proof zero later => ?_, by rw [answered, answer_eq table first room.le], room⟩
  obtain ⟨room', here, -⟩ := key proof zero later
  exact ⟨room'.le, here⟩

/-- A prefix on the path of the table stays on the path after a change of its last wire
message. -/
theorem OnPath.setLast {first : Wire} {moves : List (Reply × Wire)} {move : Reply × Wire}
    (on : OnPath accept table first (moves ++ [move])) (wire : Wire) :
    OnPath accept table first (moves ++ [(move.1, wire)]) := by
  obtain ⟨on', answered, room⟩ := on.init
  rw [answered]
  exact on'.snoc room wire

end Path

section Congr

variable {Wire Reply α : Type} [Fintype Reply] (read : Reader Wire)

/-- A game reads a wire message only through its messages of the checks. -/
theorem settle_congr {wire wire' : Wire} (same : Replay.SameRead read wire wire')
    (game : Game α) (index : ℕ) : settle read wire game index = settle read wire' game index := by
  induction game generalizing index with
  | pure result => rfl
  | draw C bad next _ => rfl
  | recv M next induction =>
      show settle read wire (next (read.message M wire index)) (index + 1) =
        settle read wire' (next (read.message M wire' index)) (index + 1)
      rw [same M index]
      exact induction _ _

/-- The game after a transcript prefix is the same for wire messages with the same messages of
the checks and the same answers. -/
theorem position_congr (start : Game α) {first first' : Wire}
    (same : Replay.SameRead read first first') {moves moves' : List (Reply × Wire)}
    (each : List.Forall₂ (fun a b => a.1 = b.1 ∧ Replay.SameRead read a.2 b.2) moves moves') :
    position read start first moves = position read start first' moves' := by
  unfold position
  rw [settle_congr read same]
  generalize settle read first' start 0 = game
  induction each generalizing game with
  | nil => rfl
  | cons head _ induction =>
      simp only [List.foldl_cons]
      rw [head.1, settle_congr read head.2]
      exact induction _

end Congr

section Levels

variable {Block : Type} {Ring : Block → Type}
  {Stmt Brk Wit Weak Wire Coord Slot Result Source : Type} [∀ b, Zero (Ring b)] {total : ℕ}
  (T : Tier Block Ring Stmt Brk Wit Weak Wire Coord Slot Result Source)

theorem Tier.challenge_mapWire (f : ℕ → Wire → Wire)
    (point : Prefix Wire (Option Coord → Slot) total) :
    T.challenge (Replay.Prefix.mapWire f point) = T.challenge point := by
  funext b
  unfold Tier.challenge challengeAt
  rw [Replay.Prefix.mapWire_reply]

omit [∀ b, Zero (Ring b)] in
/-- The verifier accepts the work slots and the fold challenges of a level after a change of the
wire messages that keeps the nonce at the fold stage. -/
theorem Tier.decodes_mapWire [Fintype Slot] (f : ℕ → Wire → Wire)
    {point : Prefix Wire (Option Coord → Slot) total} (long : T.start ≤ point.rest.length)
    (nonce : T.read.nonce (f T.start (point.wire T.start)) = T.read.nonce (point.wire T.start)) :
    T.Decodes (Replay.Prefix.mapWire f point) ↔ T.Decodes point := by
  unfold Tier.Decodes DecodesAt
  simp only [Replay.Prefix.mapWire_reply, Replay.Prefix.mapWire_wire f point long, nonce]

/-- The game of the checks of a level is the same after a change of the wire messages that keeps
the messages of the checks and the checks at the fold stage. -/
theorem Tier.game_mapWire [Fintype Slot] [Fintype Coord] [DecidableEq Coord]
    (source : Source) (f : ℕ → Wire → Wire) {point : Prefix Wire (Option Coord → Slot) total}
    (long : T.start + 1 ≤ point.rest.length)
    (check : T.check (f T.start (point.wire T.start)) = T.check (point.wire T.start))
    (reads : ∀ k w, Replay.SameRead T.read (f k w) w) :
    T.game source (Replay.Prefix.mapWire f point) = T.game source point := by
  unfold Tier.game
  rw [T.challenge_mapWire, Replay.Prefix.mapWire_wire f point (Nat.le_of_succ_le long),
    Replay.Prefix.mapWire_wire f point long, check]
  refine position_congr T.read _ (reads _ _) ?_
  refine List.forall₂_map_left_iff.mpr (List.forall₂_map_right_iff.mpr ?_)
  refine List.Forall₂.imp (fun a b same => ⟨congrArg view same.1, same.2⟩)
    (List.forall₂_drop _ (List.forall₂_take _ (Replay.forall₂_zipIdx_map
      (R := fun a b => a.1 = b.1 ∧ Replay.SameRead T.read a.2 b.2) _
      (fun x i => ⟨rfl, reads _ _⟩) point.rest 0)))

end Levels

section Link

variable {E : Type} [Field E] [Algebra Zq E] {Wire Coord Slot : Type} {total : ℕ}
  [Fintype Slot] [Fintype Coord] [DecidableEq Coord]

omit [Algebra Zq E] in
/-- The link `Tier.Linked` from a level `T` to a packing level `N` is the same after a change of
the wire messages that keeps the messages of the checks of `T`, the checks and the nonce of `T`
at its fold stage, the claim of `N` and the commitment `commit` after the fold stage of `T`. -/
theorem Tier.Linked.mapWire {S' : Shape} {O' : OpeningShape S'} {fold' : Descriptor}
    {Block : Type} {Ring : Block → Type} {Stmt Brk Wit Wk Result' Source' : Type}
    [∀ b, Zero (Ring b)] [Fintype Block] {key' : Key S'} {openKey' : OpeningKey O'} {weight' : ℕ}
    {T : Tier Block Ring Stmt Brk Wit Wk Wire Coord Slot (Option (List E × E)) Table}
    {N : Tier (Fin S'.blocks) (fun _ => Rq O'.carrierDegree) (Claim O' E)
      (LevelBreak key' openKey' (2 * (2 * weight') * fold'.sourceBound S')) (Witness O' fold')
      (Weak O') Wire Coord Slot Result' Source'}
    {commit : Wire → S'.Payload} (next : N.start = T.finish) (f : ℕ → Wire → Wire)
    {point : Prefix Wire (Option Coord → Slot) total}
    (reads : ∀ k w, Replay.SameRead T.read (f k w) w)
    (check : T.check (f T.start (point.wire T.start)) = T.check (point.wire T.start))
    (nonce : T.read.nonce (f T.start (point.wire T.start)) = T.read.nonce (point.wire T.start))
    (claim : N.claim (f N.start (point.wire N.start)) = N.claim (point.wire N.start))
    (paid : commit (f (T.start + 1) (point.wire (T.start + 1))) =
      commit (point.wire (T.start + 1))) :
    T.Linked N commit (Replay.Prefix.mapWire f point) ↔ T.Linked N commit point := by
  unfold Tier.Linked
  rw [Replay.Prefix.mapWire_length]
  by_cases long : T.finish ≤ point.rest.length
  · have started : T.start + 1 ≤ point.rest.length :=
      (show T.start + 1 ≤ T.finish from Nat.le_add_right _ _).trans long
    have inside : N.start ≤ point.rest.length := by
      rw [next]
      exact long
    rw [T.decodes_mapWire f (Nat.le_of_succ_le started) nonce,
      T.game_mapWire _ f started check reads,
      Replay.Prefix.mapWire_wire f point inside, claim,
      Replay.Prefix.mapWire_wire f point started, paid]
  · exact ⟨fun linked => absurd linked.1 long, fun linked => absurd linked.1 long⟩

end Link

end NightstreamFPrime.Spec.Compression.Akita.Extract
