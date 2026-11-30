import NightstreamFPrime.Spec.Compression.Akita.Replay.Join30Exists
import NightstreamFPrime.Spec.Compression.Akita.Replay.Output30
import NightstreamFPrime.Spec.Compression.Akita.Replay.Vector30
import NightstreamFPrime.Spec.Compression.Akita.Replay.Readback
import NightstreamFPrime.Spec.Compression.Akita.Extract.Shift

/-! The public input of the byte verifier of a row of `key30.aks` from a wire message of the model,
and the transcripts of the model that present the bytes of a proof from another first message
(Akita revision `d50f700`, `akita-types/src/proof/commitment.rs`; ePrint 2026/1983, revision of
2026-11-23, Section 10.3; SPEC.md Algorithm 10).

- `Ext.ofE` is the element of `Ext` with the coordinates of an element of `E`
  (`Ext.into_ofE`). `wordBytes` is the bytes `le64` of words, and `commitmentRows` reads the words
  back after a header (`commitmentRows_wordBytes`).
- `ofNote30 r base session note` is the public input `base` with the session `session` and the
  three groups of the note: the commitment bytes `commitBytes30` (the header of the group of
  `base` and the words of the payload), the point and the value. `pubOf30` is `ofNote30` for the
  message before the stage `s` of a transcript, with the session as a function of the
  transcript. The root of the tower reads back the commitments, the values and the points of the
  note (`note30_ofNote30`), and the shape of the statement holds (`points_ofNote30`,
  `values_ofNote30`). `tower30_ofNote30`: the tower data of the replay reads only the setup of
  the public input.
- `Prefix.graft point₀ s q` has the stages of `point₀` before `s` and then the stages of `q`.
  `Prefix.take_graft`, `Prefix.drop_graft`.
- `presentsAt30_restart`: a transcript with the first 587 stages of a transcript that presents
  the bytes of a proof, and a first message with the commitments, the values and the points of
  `note30`, presents the bytes. -/

set_option autoImplicit false

namespace NightstreamFPrime.Spec.Compression.Akita.Replay

open NightstreamFPrime.Spec.Compression.Lib NightstreamFPrime.Spec.Compression.Game
open NightstreamFPrime.Spec.Compression (Game)
open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Extract (Tier Presents view Prefix)

open Replayer

section Encode

local instance : Fact (Nat.Prime fieldModulus) := ⟨FieldPrime.fieldModulus_natPrime⟩

variable {E : Type} [CommRing E] [Algebra Zq E] [Degree2 E]

/-- The element of `Ext` with the coordinates of `e` in the basis `(1, u)`, as canonical
words. -/
noncomputable def Ext.ofE (e : E) : Ext :=
  ⟨Fq.ofNat (Degree2.coords e).re.val, Fq.ofNat (Degree2.coords e).im.val⟩

theorem Ext.into_ofE (e : E) : (Ext.ofE e).into = e := by
  have coords : (Ext.ofE e).toE = Degree2.coords e := by
    show (⟨(Fq.ofNat (Degree2.coords e).re.val).toZq,
      (Fq.ofNat (Degree2.coords e).im.val).toZq⟩ : Quadratic) = _
    rw [Fq.toZq_ofNat, Fq.toZq_ofNat, ZMod.natCast_zmod_val, ZMod.natCast_zmod_val]
  unfold Ext.into
  rw [coords]
  exact AlgEquiv.symm_apply_apply _ e

/-- The bytes of words: the 8 bytes `le64` of each word. -/
def wordBytes (words : Array Fq) : ByteArray :=
  ⟨(words.toList.flatMap fun w => (le64 w.word.toNat).data.toList).toArray⟩

theorem length_le64s (l : List Fq) :
    (l.flatMap fun w => (le64 w.word.toNat).data.toList).length = 8 * l.length := by
  induction l with
  | nil => rfl
  | cons w l ih =>
    rw [List.flatMap_cons, List.length_append, ih, List.length_cons]
    simp [le64]
    omega

/-- `commitmentRows` reads back the words after a header. -/
theorem commitmentRows_wordBytes (header : ByteArray) (words : Array Fq) :
    commitmentRows (header ++ wordBytes words) words.size = words := by
  have size : (header ++ wordBytes words).size = header.size + 8 * words.size := by
    rw [ByteArray.size_append]
    show header.size + (words.toList.flatMap _).toArray.size = _
    rw [List.size_toArray, length_le64s, Array.length_toList]
  unfold commitmentRows
  refine Array.ext (by simp) fun j inside _ => ?_
  rw [Array.size_map, Array.size_range] at inside
  rw [Array.getElem_map, Array.getElem_range, size, Nat.add_sub_cancel]
  have below : j < words.toList.length := by rwa [Array.length_toList]
  have decomp : words.toList.flatMap (fun w => (le64 w.word.toNat).data.toList) =
      (words.toList.take j).flatMap (fun w => (le64 w.word.toNat).data.toList) ++
        ((le64 words[j].word.toNat).data.toList ++
          (words.toList.drop (j + 1)).flatMap fun w => (le64 w.word.toNat).data.toList) := by
    conv_lhs => rw [← List.take_append_drop j words.toList, List.drop_eq_getElem_cons below]
    rw [List.flatMap_append, List.flatMap_cons, Array.getElem_toList]
  have split : (header ++ wordBytes words).data =
      (header.data ++ ((words.toList.take j).flatMap fun w =>
        (le64 w.word.toNat).data.toList).toArray) ++ (le64 words[j].word.toNat).data ++
        ((words.toList.drop (j + 1)).flatMap fun w => (le64 w.word.toNat).data.toList).toArray := by
    apply Array.toList_inj.mp
    rw [ByteArray.data_append]
    show (header.data ++ (words.toList.flatMap _).toArray).toList = _
    simp [decomp]
  have front : (header.data ++ ((words.toList.take j).flatMap fun w =>
      (le64 w.word.toNat).data.toList).toArray).size = header.size + 8 * j := by
    rw [Array.size_append, ByteArray.size_data, List.size_toArray, length_le64s, List.length_take]
    omega
  have word := word_of_data words[j].word.toNat_lt split
  rw [front] at word
  rw [word]
  simp only [Nat.toUInt64, UInt64.ofNat_toNat]

/-- The words of a payload have the count of the words of its run of the public rows. -/
theorem pathRun_words : ∀ (chain : Option ChainShape) (d count : ℕ) [NeZero d] (image second : ℕ)
    (source : RhsSource) (rows : Payload d count chain),
    (pathRun chain image second d count source).degree *
        (pathRun chain image second d count source).count =
      (payloadWords chain d count rows).size
  | none, _, _, _, _, _, _, _ => by simp [pathRun, payloadWords, wordsOf, Nat.mul_comm]
  | some _, _, _, _, _, _, _, _ => by simp [pathRun, payloadWords, wordsOf, Nat.mul_comm]

end Encode

section Public

variable {E : Type} [Field E] [Algebra Zq E] [Degree2 E] (r : Key30.Row) (base : Public)

/-- The commitment bytes of a payload of the group `g` of the root: the profile header of the
group of `base` and then the words of the payload. -/
noncomputable def commitBytes30 (g : Fin 3) (payload : ((Key30.root r).shape g).Payload) :
    ByteArray :=
  ((base.root[g.val]?.map (·.header)).getD .empty) ++
    wordBytes (payloadWords ((Key30.root r).shape g).chain _ _ payload)

/-- The group `g` of the public statement for a note: the commitment bytes, the point and the
value. -/
noncomputable def statement30 (note : Key30.Note r E) (g : Fin 3) : Statement :=
  ⟨commitBytes30 r base g (note.commit g), Array.ofFn fun i => Ext.ofE (note.point g i),
    #[Ext.ofE (note.value g)]⟩

/-- The public input `base` with the session `session` and the three groups of the note: the
layout, the plan, the seed, the setup and the commitment rows of the setup are those of
`base`. -/
noncomputable def ofNote30 (session : ByteArray) (note : Key30.Note r E) : Public :=
  { base with
    session := session
    groups := #[statement30 r base note 0, statement30 r base note 1, statement30 r base note 2] }

/-- The public input of the byte verifier for a transcript of the model: `ofNote30` for the data
of the message before the stage `s` and the session `session` of the transcript. -/
noncomputable def pubOf30 {Reply : Type} {total : ℕ}
    (session : Prefix (Key30.Wire r E) Reply total → ByteArray) (s : ℕ)
    (point : Prefix (Key30.Wire r E) Reply total) : Public :=
  ofNote30 r base (session point) (point.wire s).data

variable {r base} {session : ByteArray} {note : Key30.Note r E}

theorem ofNote30_group (g : Fin 3) :
    (ofNote30 r base session note).groups[g.val]? = some (statement30 r base note g) := by
  fin_cases g <;> rfl

/-- The commitments of the root of the public input `ofNote30` are those of the note. -/
theorem rootCommit30_ofNote30 : rootCommit30 r (ofNote30 r base session note) = note.commit := by
  funext g
  have count : (groupRun (fun k => (Key30.root r).shape (groupOrder 3 k)) (Key30.root r).openRank
      (Key30.root r).chain (fun k => .root (groupOrder 3 k).val) ((groupOrder 3).symm g)).degree *
      (groupRun (fun k => (Key30.root r).shape (groupOrder 3 k)) (Key30.root r).openRank
        (Key30.root r).chain (fun k => .root (groupOrder 3 k).val)
        ((groupOrder 3).symm g)).count =
      (payloadWords ((Key30.root r).shape g).chain _ _ (note.commit g)).size := by
    unfold groupRun
    simp only [Equiv.apply_symm_apply]
    exact pathRun_words _ _ _ _ _ _ (note.commit g)
  dsimp only [rootCommit30]
  rw [ofNote30_group, Option.map_some, Option.getD_some, count]
  show payloadOf _ _ _ (commitmentRows (commitBytes30 r base g (note.commit g)) _) = _
  rw [commitBytes30, commitmentRows_wordBytes, payloadOf_words]

/-- The values of the root of the public input `ofNote30` are those of the note. -/
theorem rootValue30_ofNote30 : rootValue30 (E := E) (ofNote30 r base session note) = note.value := by
  funext g
  fin_cases g <;> exact Ext.into_ofE _

/-- The points of the root of the public input `ofNote30` are those of the note. -/
theorem rootPoint_ofNote30 (g : Fin 3) (i : Fin (![30, r.vars, 26] g)) :
    (((rootPoint (ofNote30 r base session note) g).getD i Ext.zero).into : E) = note.point g i := by
  unfold rootPoint
  rw [ofNote30_group, Option.map_some, Option.getD_some]
  show (((Array.ofFn fun i => Ext.ofE (note.point g i)).toList.getD i Ext.zero).into : E) = _
  rw [Array.toList_ofFn, List.getD_eq_getElem _ _ (by rw [List.length_ofFn]; exact i.isLt),
    List.getElem_ofFn]
  exact Ext.into_ofE _

/-- The note of the replay of the public input `ofNote30` has the commitments, the values and the
points of the note at its first message. -/
theorem note30_ofNote30 (proof : ByteArray) (messages : Array Message)
    (tLast : ℕ → Rq Key30.terminal.innerDegree) (eLast : Rq Key30.terminal.innerDegree) :
    (note30 (E := E) r (ofNote30 r base session note) proof messages tLast eLast).commit =
        note.commit ∧
      (note30 (E := E) r (ofNote30 r base session note) proof messages tLast eLast).value =
        note.value ∧
      (note30 (E := E) r (ofNote30 r base session note) proof messages tLast eLast).point =
        note.point :=
  ⟨rootCommit30_ofNote30, rootValue30_ofNote30, funext fun g => funext fun i =>
    rootPoint_ofNote30 g i⟩

/-- The points of the public input `ofNote30` have the lengths `30`, `vars` and `26` of the row. -/
theorem points_ofNote30 (g : Fin 3) :
    (((ofNote30 r base session note).groups[g.val]?.map (·.point)).getD #[]).size =
      ![30, r.vars, 26] g := by
  rw [ofNote30_group, Option.map_some, Option.getD_some]
  exact Array.size_ofFn

/-- The public input `ofNote30` has one value for each group. -/
theorem values_ofNote30 : ((ofNote30 r base session note).groups.flatMap (·.value)).size = 3 := rfl

variable (member : r ∈ Key30.rows) {Coord : Type} (block : (Key30.root r).Block → Coord)
  (block₁ : (Key30.level₁ r).Block → Coord) (block₂ : Fin (Key30.level₂ r).shape.blocks → Coord)
  (block₃ : Fin (Key30.level₃ r).shape.blocks → Coord)
  (block₄ : Fin Key30.level₄.shape.blocks → Coord) (block₅ : Fin Key30.level₅.shape.blocks → Coord)
  (block₆ : Fin Key30.level₆.shape.blocks → Coord) (blockL : Fin Key30.terminal.blocks → Coord)
  (total stage : ℕ)

/-- The tower data `tower30` of the replay reads only the setup of the public input: it is the
same for `ofNote30 r base session note` and for `base`. -/
theorem tower30_ofNote30 [Fintype E] [DecidableEq E] :
    tower30 (E := E) member (ofNote30 r base session note) block block₁ block₂ block₃ block₄
        block₅ block₆ blockL total stage =
      tower30 member base block block₁ block₂ block₃ block₄ block₅ block₆ blockL total stage :=
  rfl

end Public

section Graft

variable {Wire Reply : Type} {total : ℕ}

/-- The transcript with the stages of `point₀` before the stage `s` and then the stages of `q`,
cut at `total` stages. -/
def _root_.NightstreamFPrime.Spec.Compression.Akita.Extract.Prefix.graft
    (point₀ : Prefix Wire Reply total) (s : ℕ) (q : Prefix Wire Reply total) :
    Prefix Wire Reply total :=
  ⟨point₀.first, point₀.rest.take s ++ q.rest.take (total - s), by
    rw [List.length_append, List.length_take, List.length_take]
    have := point₀.short
    omega⟩

variable {point₀ : Prefix Wire Reply total} {s : ℕ} (q : Prefix Wire Reply total)

theorem Prefix.take_graft (long : s ≤ point₀.rest.length) :
    (point₀.graft s q).take s = point₀.take s :=
  Prefix.ext rfl (by
    show (point₀.rest.take s ++ q.rest.take (total - s)).take s = point₀.rest.take s
    rw [List.take_append_of_le_length (by rw [List.length_take]; omega), List.take_take,
      Nat.min_self])

theorem Prefix.drop_graft (long : s ≤ point₀.rest.length) :
    ((point₀.graft s q).drop s).first = point₀.wire s ∧
      ((point₀.graft s q).drop s).rest = q.rest.take (total - s) := by
  refine ⟨?_, ?_⟩
  · show (point₀.graft s q).wire s = point₀.wire s
    rw [← Prefix.wire_take (le_refl s), Prefix.take_graft q long, Prefix.wire_take (le_refl s)]
  · show (point₀.rest.take s ++ q.rest.take (total - s)).drop s = _
    rw [List.drop_append_of_le_length (by rw [List.length_take]; omega),
      List.drop_eq_nil_of_le (by rw [List.length_take]; omega), List.nil_append]

end Graft

section Agree

variable {Wire Reply : Type} {total : ℕ} {point point' : Prefix Wire Reply total} {n : ℕ}

theorem Prefix.reply_agree (agree : point'.rest.take n = point.rest.take n) {k : ℕ}
    (below : k < n) : point'.reply k = point.reply k := by
  have same := congrArg (·[k]?) agree
  simp only [List.getElem?_take, below, ite_true] at same
  simp only [Prefix.reply, same]

theorem Prefix.wire_agree (agree : point'.rest.take n = point.rest.take n) {k : ℕ} (after : 1 ≤ k)
    (inside : k ≤ n) (long : k ≤ point.rest.length) : point'.wire k = point.wire k := by
  obtain ⟨j, rfl⟩ : ∃ j, k = j + 1 := ⟨k - 1, by omega⟩
  have same := congrArg (·[j]?) agree
  simp only [List.getElem?_take, show j < n by omega, ite_true] at same
  have found : point.rest[j]? = some (point.rest[j]'(by omega)) := List.getElem?_eq_getElem _
  show (point'.rest[j]?.map Prod.snd).getD point'.first =
    (point.rest[j]?.map Prod.snd).getD point.first
  rw [same, found]
  rfl

theorem Root.weights_agree {E Coord Slot Cand : Type} [Field E] [Fintype E] [DecidableEq E]
    [Fintype Slot] [Nonempty Slot] [Fintype Coord] [DecidableEq Coord] {count : ℕ}
    (R : Extract.Root E Wire Coord Slot Cand count total)
    {point point' : Prefix Wire (Option Coord → Slot) total}
    (same : point'.reply R.start = point.reply R.start) : R.weights point' = R.weights point := by
  unfold Extract.Root.weights
  rw [same]

variable {Block : Type} {Ring : Block → Type} [∀ b, Zero (Ring b)]
  {Stmt Brk Wit Weak Coord Slot Result Source : Type} [Fintype Coord] [DecidableEq Coord]
  [Fintype Slot] [Nonempty Slot]

omit [Nonempty Slot] in
/-- `Tier.Shows` reads a transcript only at the stages of the level and at the messages from the
stage of its fold challenges, so a transcript with the same first `n` stages shows it. -/
theorem Tier.Shows.agree {T : Tier Block Ring Stmt Brk Wit Weak Wire Coord Slot Result Source}
    {c : (b : Block) → Ring b} {path : List Move} {source : Source}
    {point point' : Prefix Wire (Option Coord → Slot) total}
    (shows : Tier.Shows T c path source point) (agree : point'.rest.take n = point.rest.take n)
    (finish : T.finish ≤ n) (long : n ≤ point.rest.length) (after : 1 ≤ T.start) :
    Tier.Shows T c path source point' := by
  have ends := Tier.finish_eq T
  have reply : point'.reply T.start = point.reply T.start := Prefix.reply_agree agree (by omega)
  have challenge : T.challenge point' = T.challenge point := by
    unfold Tier.challenge Extract.challengeAt
    rw [reply]
  have atStart : point'.wire T.start = point.wire T.start :=
    Prefix.wire_agree agree after (by omega) (by omega)
  have atNext : point'.wire (T.start + 1) = point.wire (T.start + 1) :=
    Prefix.wire_agree agree (by omega) (by omega) (by omega)
  have moves : point'.rest.take T.finish = point.rest.take T.finish := by
    have cut := congrArg (List.take T.finish) agree
    rwa [List.take_take, List.take_take, Nat.min_eq_left finish] at cut
  unfold Tier.Shows at shows ⊢
  rw [reply, atStart, atNext, moves, challenge]
  exact shows

end Agree

section Restart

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

omit [Fintype Coord] [DecidableEq Coord] in
/-- The stages after the levels of a tower of a row with the batching root at the stage 0: 86,
166, 236, 319, 398, 492 and 586. -/
theorem finishes30 :
    Tier.finish zeroth = 86 ∧ Tier.finish first = 166 ∧ Tier.finish second = 236 ∧
      Tier.finish third = 319 ∧ Tier.finish fourth = 398 ∧ Tier.finish fifth = 492 ∧
      Tier.finish sixth = 586 := by
  obtain ⟨-, s₁, s₂, s₃, s₄, s₅, s₆, f₆⟩ := starts30_of o shared
  have e₁ : Tier.start first = Tier.finish zeroth + 1 := rfl
  have e₂ : Tier.start second = Tier.finish first := rfl
  have e₃ : Tier.start third = Tier.finish second := rfl
  have e₄ : Tier.start fourth = Tier.finish third := rfl
  have e₅ : Tier.start fifth = Tier.finish fourth := rfl
  have e₆ : Tier.start sixth = Tier.finish fifth := rfl
  omega

theorem starts30_inside : ∀ j < 8, 1 ≤ starts30.getD j 0 ∧ starts30.getD j 0 ≤ 587 := by decide

variable (pub : Public) (proof : ByteArray) (messages : Array Message)
  (tLast : ℕ → Rq Key30.terminal.innerDegree) (eLast : Rq Key30.terminal.innerDegree)

/-- A transcript `point'` with the first 587 stages of a transcript `point` that presents the bytes
of a proof (`PresentsAt30`), and whose first message has the commitments, the values and the
points of `note30`, presents the bytes. `stage`: the fold challenges of the terminal are at a stage
of the 587 stages. -/
theorem presentsAt30_restart {point point' : Prefix (Key30.Wire r E) (Option Coord → CodeSlot E)
      total}
    (presents : PresentsAt30 o shared pub proof messages tLast eLast point)
    (agree : point'.rest.take 587 = point.rest.take 587) (long : 587 ≤ point'.rest.length)
    (commit : (point'.wire 0).data.commit = (note30 (E := E) r pub proof messages tLast eLast).commit)
    (value : (point'.wire 0).data.value = (note30 (E := E) r pub proof messages tLast eLast).value)
    (place : (point'.wire 0).data.point = (note30 (E := E) r pub proof messages tLast eLast).point)
    (stage : o.terminal.start < 587) :
    PresentsAt30 o shared pub proof messages tLast eLast point' := by
  obtain ⟨f₀, f₁, f₂, f₃, f₄, f₅, f₆⟩ := finishes30 o shared
  obtain ⟨s₀, s₁, s₂, s₃, s₄, s₅, s₆, -⟩ := starts30_of o shared
  have wired : ∀ k, 1 ≤ k → k ≤ 587 → point'.wire k = point.wire k := fun k after inside =>
    Prefix.wire_agree agree after inside (inside.trans presents.long)
  have replied : ∀ k, k < 587 → point'.reply k = point.reply k := fun k below =>
    Prefix.reply_agree agree below
  have note : ∀ k, 1 ≤ k → k ≤ 587 → (point'.wire k).data = (point.wire k).data :=
    fun k after inside => congrArg Extract.Page.data (wired k after inside)
  have reads := presents.reads
  refine ⟨long, ⟨commit, value, place, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_,
    ?_, ?_, ?_, ?_, ?_⟩, fun j below => ?_, fun k below reply answered => ?_, ?_, ?_, ?_, ?_,
    ?_, ?_, ?_, ?_, ?_, ?_⟩
  · exact (congrArg Key30.Note.claim (note 1 (by decide) (by decide))).trans reads.claim
  · exact (congrArg Key30.Note.commit₁ (note 2 (by decide) (by decide))).trans reads.commit₁
  · exact (congrArg Key30.Note.commits (note 86 (by decide) (by decide))).trans reads.commits
  · exact (congrArg Key30.Note.values (note 86 (by decide) (by decide))).trans reads.values
  · exact (congrArg Key30.Note.points (note 86 (by decide) (by decide))).trans reads.places
  · exact (congrArg Key30.Note.claim₁ (note 87 (by decide) (by decide))).trans reads.claim₁
  · exact (congrArg Key30.Note.commit₂ (note 88 (by decide) (by decide))).trans reads.commit₂
  · exact (congrArg Key30.Note.claim₂ (note 166 (by decide) (by decide))).trans reads.claim₂
  · exact (congrArg Key30.Note.commit₃ (note 167 (by decide) (by decide))).trans reads.commit₃
  · exact (congrArg Key30.Note.claim₃ (note 236 (by decide) (by decide))).trans reads.claim₃
  · exact (congrArg Key30.Note.commit₄ (note 237 (by decide) (by decide))).trans reads.commit₄
  · exact (congrArg Key30.Note.claim₄ (note 319 (by decide) (by decide))).trans reads.claim₄
  · exact (congrArg Key30.Note.commit₅ (note 320 (by decide) (by decide))).trans reads.commit₅
  · exact (congrArg Key30.Note.claim₅ (note 398 (by decide) (by decide))).trans reads.claim₅
  · exact (congrArg Key30.Note.commit₆ (note 399 (by decide) (by decide))).trans reads.commit₆
  · exact (congrArg Key30.Note.claim₆ (note 492 (by decide) (by decide))).trans reads.claim₆
  · exact (congrArg Key30.Note.state (note 493 (by decide) (by decide))).trans reads.state
  · exact (congrArg Key30.Note.statement (note 586 (by decide) (by decide))).trans
      reads.statement
  · exact (congrArg Key30.Note.partials (note 586 (by decide) (by decide))).trans reads.partials
  · exact (congrArg Key30.Note.response (note 587 (by decide) (by decide))).trans reads.response
  · obtain ⟨after, inside⟩ := starts30_inside j below
    rw [wired _ after inside]
    exact presents.nonce j below
  · rw [replied k below] at answered
    exact presents.work k below reply answered
  · exact (Root.weights_agree _ (replied 0 (by decide))).trans presents.weights
  · exact (Root.weights_agree _ (replied (Tier.finish zeroth) (by omega))).trans presents.weights₁
  · exact Tier.Shows.agree presents.level₀ agree (by omega) presents.long (by omega)
  · exact Tier.Shows.agree presents.level₁ agree (by omega) presents.long (by omega)
  · exact Tier.Shows.agree presents.level₂ agree (by omega) presents.long (by omega)
  · exact Tier.Shows.agree presents.level₃ agree (by omega) presents.long (by omega)
  · exact Tier.Shows.agree presents.level₄ agree (by omega) presents.long (by omega)
  · exact Tier.Shows.agree presents.level₅ agree (by omega) presents.long (by omega)
  · exact Tier.Shows.agree presents.level₆ agree (by omega) presents.long (by omega)
  · obtain ⟨reply, answered, decoded⟩ := presents.terminal
    exact ⟨reply, (replied _ stage).trans answered, decoded⟩

end Restart

end NightstreamFPrime.Spec.Compression.Akita.Replay
