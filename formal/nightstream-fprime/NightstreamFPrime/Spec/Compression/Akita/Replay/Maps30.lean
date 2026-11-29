import NightstreamFPrime.Spec.Compression.Akita.Replay.Draws30Key
import NightstreamFPrime.Spec.Compression.Akita.Replay.StageMaps

/-! The stage maps of the opening of the two rows of `key30.aks` on the answer type of the finite
sponge (Akita revision `d50f700`; ePrint 2026/1983, revision of 2026-11-23, Section 8.2
`[KECCAK]`, (136), (146) and Lemma 10.47; `docs/akita-work/w22/key30-plan.md`, phase P5;
`Replay/StageMaps.lean` has the shared parts).

- `Stages.draw T k` is the field draw of the stage `k` as a `Draw`: one value at the position
  `offset`, or the first values of a key.
- `FoldsAt` is the reading of a fold stage with a family of groups, one squeeze for each group.
  `exists_foldsMap`: the lift of a `FoldsCoupling` has this reading and fibres of the size
  `|Reply|`.
- `Coupled30 r … k φ` is the reading of the stage `k`: the field draw of the stage (the weights of
  the stages 0 and 86 and each draw of a path), the three groups of the root at the stage 1, the
  two groups of the level 1 at the stage 87, and the group of each level 2 to 6 and of the
  terminal at its fold stage.
- `phi30 r … k` is the stage map of the stage `k`: `card_phi30` gives its fibres and
  `phi30_coupled` its reading, for a table with strings of 8256 bytes or more and three squeezes
  or more after an absorb. -/

set_option autoImplicit false

namespace NightstreamFPrime.Spec.Compression.Akita.Replay

open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Extract (view)
open Bytes

open Replayer

namespace Stages

variable (T : Stages)

/-- The field draw of the stage `k` as a draw of a path: the value at the position `offset k` of
the key for a draw of one value, and the first values of the key for a draw of more values. -/
def draw (k : ℕ) : Option Draw :=
  (T.fieldDraw k).map fun x => if x.2 = 1 then .one x.1 (T.offset k) else .many x.1 x.2

variable {T} {k : ℕ}

theorem draw_field {d : Draw} (at_ : T.draw k = some d) :
    T.fieldDraw k = some (d.key, d.count) := by
  obtain ⟨x, field, rfl⟩ := Option.map_eq_some_iff.mp at_
  rw [field]
  by_cases one : x.2 = 1
  · rw [ite_eq_left one]
    exact congrArg some (Prod.ext rfl one)
  · rw [ite_eq_right one]
    rfl

theorem draw_none (field : T.fieldDraw k = none) : T.draw k = none := by
  unfold draw
  rw [field]
  rfl

theorem draw_many {key : Key} {count : ℕ} (field : T.fieldDraw k = some (key, count))
    (more : count ≠ 1) : T.draw k = some (.many key count) := by
  unfold draw
  rw [field, Option.map_some, ite_eq_right more]

end Stages

section Lifts

variable {E : Type} {Coord : Type} {S C : ℕ}

local notation "Reply" => (Option Coord → CodeSlot E)

/-- The reading of a fold stage with the groups `G`, one squeeze for each group: when the work
passes and the sampler of the code gives the challenges `cs g` of each group on the answer for
the squeezes of the groups before `g` and of the work, the work slot of `reply` has `bits` zero
bits and the decoders of the model give `cs`. -/
def FoldsAt [Fintype E] {n : ℕ} (bits : ℕ) (G : Fin n → FoldGroup) [∀ i, NeZero (G i).degree]
    (block : ∀ i, Fin (G i).coordinates → Coord)
    (decode : ∀ i, CodeSlot E → Option (Rq (G i).degree))
    (φ : Reply × Sponge.Y S C → Sponge.Y S C) : Prop :=
  ∀ {L B : ℕ} (fs : Sponge.Base L B C → Sponge.Y S C) (base : Sponge.Base L B C)
    (reply : Reply) (y : Sponge.Y S C), fs base = φ (reply, y) →
    worked (Sponge.answerOf fs base.events 8) bits = true →
    ∀ cs : Fin n → List Sparse,
      (∀ g : Fin n, sample (G g) (Sponge.answerOf fs
        ((Sponge.before (fun i => (G i).messageBytes) g).map Duplex.Event.squeeze ++
          .squeeze 8 :: base.events) (G g).messageBytes) = some (cs g)) →
      reply none ∈ Extract.workZeros (CodeSlot E) bits ∧
        ∀ (g : Fin n) (i : Fin (G g).coordinates), decode g (reply (some (block g i))) =
          ((cs g)[(i : ℕ)]?).map (Sparse.ring (G g).degree)

/-- The lift of a `FoldsCoupling` to the answers of a base. -/
theorem exists_foldsMap [Fintype E] [Fintype Coord] [DecidableEq Coord] {n : ℕ}
    {G : Fin n → FoldGroup} [∀ i, NeZero (G i).degree] {bits : ℕ}
    {block : ∀ i, Fin (G i).coordinates → Coord}
    {decode : ∀ i, CodeSlot E → Option (Rq (G i).degree)}
    (coupling : FoldsCoupling E G bits block decode) (short : n ≤ S) (le8 : 8 ≤ C)
    (fits : ∀ g, (G g).messageBytes ≤ C) :
    ∃ φ : Reply × Sponge.Y S C → Sponge.Y S C,
      (∀ y, Nat.card {x // φ x = y} = Fintype.card Reply) ∧ FoldsAt bits G block decode φ := by
  obtain ⟨φ₀, fibres, reads⟩ := coupling
  refine ⟨Sponge.stageLift (fun g => (G g).messageBytes) short le8 fits φ₀,
    Sponge.card_stageLift _ short le8 fits φ₀ fibres, ?_⟩
  intro L B fs base reply y entry passed cs sampled
  obtain ⟨work, draws⟩ := Sponge.answerOf_stageLift
    (fun g => (G g).messageBytes) short le8 fits φ₀ fs base reply y entry
  rw [work] at passed
  refine reads reply _ cs passed fun g => ?_
  have drawn := sampled g
  rw [draws g] at drawn
  exact drawn

end Lifts

section Keys

/-- Each work bit count of the opening of `key30.aks` is at most 64. -/
theorem bits30_le_64 (k : ℕ) : bits30.flatten.getD k 0 ≤ 64 := by
  rcases Nat.lt_or_ge k bits30.flatten.length with below | above
  · rw [List.getD_eq_getElem?_getD, List.getElem?_eq_getElem below]
    exact (bits30_le_word _ (List.getElem_mem below)).trans (by decide)
  · rw [List.getD_eq_getElem?_getD, List.getElem?_eq_none above]
    exact Nat.zero_le _

/-- The message of each fold group of the opening of a row of `key30.aks` has at most
`drawBytes30` bytes. -/
def bytesFit30 (r : Key30.Row) : Prop :=
  (∀ g, (rootGroup30 r g).messageBytes ≤ drawBytes30) ∧
    (∀ g, (levelGroup30 r g).messageBytes ≤ drawBytes30) ∧
    FoldGroup.messageBytes ⟨(Key30.level₂ r).shape.blocks, 128, 64, 31, 10, false⟩ ≤
      drawBytes30 ∧
    FoldGroup.messageBytes ⟨(Key30.level₃ r).shape.blocks, 128, 64, 31, 10, false⟩ ≤
      drawBytes30 ∧
    FoldGroup.messageBytes ⟨Key30.level₄.shape.blocks, 128, 128, 31, 0, false⟩ ≤ drawBytes30 ∧
    FoldGroup.messageBytes ⟨Key30.level₅.shape.blocks, 64, 64, 31, 11, true⟩ ≤ drawBytes30 ∧
    FoldGroup.messageBytes ⟨Key30.level₆.shape.blocks, 64, 64, 31, 11, true⟩ ≤ drawBytes30 ∧
    FoldGroup.messageBytes ⟨Key30.terminal.blocks, 64, 64, 31, 11, true⟩ ≤ drawBytes30

instance (r : Key30.Row) : Decidable (bytesFit30 r) := by
  unfold bytesFit30
  infer_instance

theorem foldBytes30_w26 : bytesFit30 Key30.w26 := by decide +kernel

theorem foldBytes30_w27 : bytesFit30 Key30.w27 := by decide +kernel

theorem foldBytes30_le {r : Key30.Row} (member : r ∈ Key30.rows) : bytesFit30 r := by
  simp only [Key30.rows, List.mem_cons, List.mem_nil_iff, or_false] at member
  rcases member with rfl | rfl
  · exact foldBytes30_w26
  · exact foldBytes30_w27

variable {r : Key30.Row}

/-- The draw of a stage of the skeleton of `layout30` has at most 28 values. -/
theorem draw30_le (member : r ∈ Key30.rows) {k : ℕ} (inside : k < 587) {d : Draw}
    (at_ : (stageTable30 r).draw k = some d) : d.count ≤ 28 :=
  fieldDraw30_count member inside (Stages.draw_field at_)

/-- A fold stage of the skeleton of `layout30` has no field draw. -/
theorem draw30_fold (member : r ∈ Key30.rows) {k : ℕ} (inside : k < 587)
    (fold : k ∈ foldStages30) : (stageTable30 r).draw k = none :=
  Stages.draw_none ((fieldDraw30_none_iff member inside).mpr fold)

/-- The draws of the stages 0 and 86 are the weights of the root and of the level 1. -/
theorem draw30_weights (member : r ∈ Key30.rows) {k₀ k₁ : ℕ} (root : k₀ = 0) (level : k₁ = 86) :
    (stageTable30 r).draw k₀ = some (.many ⟨0, "row_coefficients", none⟩ 3) ∧
      (stageTable30 r).draw k₁ = some (.many ⟨1, "row_coefficients", none⟩ 2) :=
  ⟨Stages.draw_many (weights30_root member root).1 (by decide),
    Stages.draw_many (weights30_level1 member level).1 (by decide)⟩

end Keys

section Maps

variable {E : Type} [Field E] [Fintype E] [Algebra Zq E] [Degree2 E]
  {Coord : Type} [Fintype Coord] [DecidableEq Coord] {S C : ℕ} (r : Key30.Row)
  (block : (Key30.root r).Block → Coord) (block₁ : (Key30.level₁ r).Block → Coord)
  (block₂ : Fin (Key30.level₂ r).shape.blocks → Coord)
  (block₃ : Fin (Key30.level₃ r).shape.blocks → Coord)
  (block₄ : Fin Key30.level₄.shape.blocks → Coord)
  (block₅ : Fin Key30.level₅.shape.blocks → Coord)
  (block₆ : Fin Key30.level₆.shape.blocks → Coord) (blockL : Fin Key30.terminal.blocks → Coord)

local notation "Reply" => (Option Coord → CodeSlot E)

local notation "open64" =>
  (CodeSlot.open Common.open64 Common.open64_fits : CodeSlot E → Option (Rq 64))

local notation "open128" =>
  (CodeSlot.open Common.open128 Common.open128_fits : CodeSlot E → Option (Rq 128))

local notation "kept64" => (CodeSlot.kept64 : CodeSlot E → Option (Rq 64))

local notation "bitsAt" k => bits30.flatten.getD k 0

/-- The reading of the stage `k` of the opening of a row of `key30.aks` under the map `φ`: the
field draw of the stage, the fold challenges of the three groups of the root and of the two
groups of the level 1, and the fold challenges of each level 2 to 6 and of the terminal at the
fold stages. -/
structure Coupled30 (k : ℕ) (φ : Reply × Sponge.Y S C → Sponge.Y S C) : Prop where
  field : ∀ d : Draw, (stageTable30 r).draw k = some d → FieldAt (bitsAt k) d φ
  root : k = 1 → FoldsAt (bitsAt k) (rootGroup30 r) (fun g i => block ⟨g, i⟩)
    (fun _ => open128) φ
  level₁ : k = 87 → FoldsAt (bitsAt k) (levelGroup30 r) (fun g i => block₁ ⟨g, i⟩)
    (fun _ => open128) φ
  level₂ : k = 166 →
    FoldAt (bitsAt k) ⟨(Key30.level₂ r).shape.blocks, 128, 64, 31, 10, false⟩ block₂ open64 φ
  level₃ : k = 236 →
    FoldAt (bitsAt k) ⟨(Key30.level₃ r).shape.blocks, 128, 64, 31, 10, false⟩ block₃ open64 φ
  level₄ : k = 319 →
    FoldAt (bitsAt k) ⟨Key30.level₄.shape.blocks, 128, 128, 31, 0, false⟩ block₄ open128 φ
  level₅ : k = 398 →
    FoldAt (bitsAt k) ⟨Key30.level₅.shape.blocks, 64, 64, 31, 11, true⟩ block₅ kept64 φ
  level₆ : k = 492 →
    FoldAt (bitsAt k) ⟨Key30.level₆.shape.blocks, 64, 64, 31, 11, true⟩ block₆ kept64 φ
  terminal : k = 586 →
    FoldAt (bitsAt k) ⟨Key30.terminal.blocks, 64, 64, 31, 11, true⟩ blockL kept64 φ

/-- The conditions of the reading of a stage map: a row of `key30.aks`, strings of `drawBytes30`
bytes or more, three squeezes or more after an absorb, injective block maps and 28 coordinates or
more. -/
structure Sized30 (S C : ℕ) : Prop where
  member : r ∈ Key30.rows
  sizes : drawBytes30 ≤ C
  three : 3 ≤ S
  injective : Function.Injective block
  injective₁ : Function.Injective block₁
  injective₂ : Function.Injective block₂
  injective₃ : Function.Injective block₃
  injective₄ : Function.Injective block₄
  injective₅ : Function.Injective block₅
  injective₆ : Function.Injective block₆
  injectiveL : Function.Injective blockL
  slots : 28 ≤ Fintype.card Coord

/-- A stage with one number is not a stage with a different number. -/
theorem stage_off {P : Prop} {k a b : ℕ} (here : k = a) (differ : a ≠ b) : k = b → P :=
  fun h => absurd (here.symm.trans h) differ

local macro "other" here:ident : term => `(stage_off $here (by decide))

/-- Each stage has a map with the fibres of the size `|Reply|`. With `Sized30`, the map of a stage
`k < 587` has the reading `Coupled30` of the stage. -/
theorem exists_stage30 (k : ℕ) :
    ∃ φ : Reply × Sponge.Y S C → Sponge.Y S C,
      (∀ y, Nat.card {x // φ x = y} = Fintype.card Reply) ∧
      (Sized30 r block block₁ block₂ block₃ block₄ block₅ block₆ blockL S C → k < 587 →
        Coupled30 r block block₁ block₂ block₃ block₄ block₅ block₆ blockL k φ) := by
  by_cases given : Sized30 r block block₁ block₂ block₃ block₄ block₅ block₆ blockL S C ∧ k < 587
  swap
  · exact ⟨Prod.snd, card_second, fun sized inside => (given ⟨sized, inside⟩).elim⟩
  obtain ⟨⟨member, sizes, three, injective, injective₁, injective₂, injective₃, injective₄,
    injective₅, injective₆, injectiveL, slots⟩, inside⟩ := given
  suffices found : ∃ φ : Reply × Sponge.Y S C → Sponge.Y S C,
      (∀ y, Nat.card {x // φ x = y} = Fintype.card Reply) ∧
        Coupled30 r block block₁ block₂ block₃ block₄ block₅ block₆ blockL k φ by
    obtain ⟨φ, fibres, coupled⟩ := found
    exact ⟨φ, fibres, fun _ _ => coupled⟩
  have le := bits30_le_64 k
  have le8 : 8 ≤ C := Nat.le_trans (by decide) sizes
  have one : 1 ≤ S := Nat.le_trans (by decide) three
  have two : 2 ≤ S := Nat.le_trans (by decide) three
  have inhabited : Nonempty Coord := ⟨blockL ⟨0, by decide⟩⟩
  obtain ⟨bytes, bytes₁, bytes₂, bytes₃, bytes₄, bytes₅, bytes₆, bytesL⟩ := foldBytes30_le member
  by_cases here : k = 1
  · obtain ⟨φ, fibres, folds⟩ := exists_foldsMap (S := S) (C := C)
      (stage_folds_open (E := E) (fun g => ((Key30.root r).shape g).blocks)
        (fun g => ((Key30.root r).shape g).innerDegree) (fun _ : Fin 3 => Common.open128)
        (fun _ => Common.open128_fits) (fun _ => rfl) (fun _ => by decide) le
        (fun g i => block ⟨g, i⟩) (fun x x' same => injective same)) three le8
      fun g => Nat.le_trans (bytes g) sizes
    exact ⟨φ, fibres,
      { field := fun d at_ => absurd ((draw30_fold member inside
          (by rw [here]; decide)).symm.trans at_) (by simp)
        root := fun _ => folds, level₁ := other here, level₂ := other here, level₃ := other here
        level₄ := other here, level₅ := other here, level₆ := other here, terminal := other here }⟩
  by_cases here : k = 87
  · obtain ⟨φ, fibres, folds⟩ := exists_foldsMap (S := S) (C := C)
      (stage_folds_open (E := E) (fun g => ((Key30.level₁ r).shape g).blocks)
        (fun g => ((Key30.level₁ r).shape g).innerDegree) (fun _ : Fin 2 => Common.open128)
        (fun _ => Common.open128_fits) (fun _ => rfl) (fun _ => by decide) le
        (fun g i => block₁ ⟨g, i⟩) (fun x x' same => injective₁ same)) two le8
      fun g => Nat.le_trans (bytes₁ g) sizes
    exact ⟨φ, fibres,
      { field := fun d at_ => absurd ((draw30_fold member inside
          (by rw [here]; decide)).symm.trans at_) (by simp)
        root := other here, level₁ := fun _ => folds, level₂ := other here, level₃ := other here
        level₄ := other here, level₅ := other here, level₆ := other here, terminal := other here }⟩
  by_cases here : k = 166
  · obtain ⟨φ, fibres, fold⟩ := exists_foldMap (S := S) (C := C)
      (stage_fold_open (E := E) (Key30.level₂ r).shape.blocks 128 (G := Common.open64)
        Common.open64_fits rfl (by decide) le block₂ injective₂) one le8
      (Nat.le_trans bytes₂ sizes)
    exact ⟨φ, fibres,
      { field := fun d at_ => absurd ((draw30_fold member inside
          (by rw [here]; decide)).symm.trans at_) (by simp)
        root := other here, level₁ := other here, level₂ := fun _ => fold, level₃ := other here
        level₄ := other here, level₅ := other here, level₆ := other here, terminal := other here }⟩
  by_cases here : k = 236
  · obtain ⟨φ, fibres, fold⟩ := exists_foldMap (S := S) (C := C)
      (stage_fold_open (E := E) (Key30.level₃ r).shape.blocks 128 (G := Common.open64)
        Common.open64_fits rfl (by decide) le block₃ injective₃) one le8
      (Nat.le_trans bytes₃ sizes)
    exact ⟨φ, fibres,
      { field := fun d at_ => absurd ((draw30_fold member inside
          (by rw [here]; decide)).symm.trans at_) (by simp)
        root := other here, level₁ := other here, level₂ := other here, level₃ := fun _ => fold
        level₄ := other here, level₅ := other here, level₆ := other here, terminal := other here }⟩
  by_cases here : k = 319
  · obtain ⟨φ, fibres, fold⟩ := exists_foldMap (S := S) (C := C)
      (stage_fold_open (E := E) Key30.level₄.shape.blocks 128 (G := Common.open128)
        Common.open128_fits rfl (by decide) le block₄ injective₄) one le8
      (Nat.le_trans bytes₄ sizes)
    exact ⟨φ, fibres,
      { field := fun d at_ => absurd ((draw30_fold member inside
          (by rw [here]; decide)).symm.trans at_) (by simp)
        root := other here, level₁ := other here, level₂ := other here, level₃ := other here
        level₄ := fun _ => fold, level₅ := other here, level₆ := other here
        terminal := other here }⟩
  by_cases here : k = 398
  · obtain ⟨φ, fibres, fold⟩ := exists_foldMap (S := S) (C := C)
      (stage_fold_kept64 (E := E) Key30.level₅.shape.blocks 64 le block₅ injective₅) one le8
      (Nat.le_trans bytes₅ sizes)
    exact ⟨φ, fibres,
      { field := fun d at_ => absurd ((draw30_fold member inside
          (by rw [here]; decide)).symm.trans at_) (by simp)
        root := other here, level₁ := other here, level₂ := other here, level₃ := other here
        level₄ := other here
        level₅ := fun _ => fold, level₆ := other here, terminal := other here }⟩
  by_cases here : k = 492
  · obtain ⟨φ, fibres, fold⟩ := exists_foldMap (S := S) (C := C)
      (stage_fold_kept64 (E := E) Key30.level₆.shape.blocks 64 le block₆ injective₆) one le8
      (Nat.le_trans bytes₆ sizes)
    exact ⟨φ, fibres,
      { field := fun d at_ => absurd ((draw30_fold member inside
          (by rw [here]; decide)).symm.trans at_) (by simp)
        root := other here, level₁ := other here, level₂ := other here, level₃ := other here
        level₄ := other here
        level₅ := other here, level₆ := fun _ => fold, terminal := other here }⟩
  by_cases here : k = 586
  · obtain ⟨φ, fibres, fold⟩ := exists_foldMap (S := S) (C := C)
      (stage_fold_kept64 (E := E) Key30.terminal.blocks 64 le blockL injectiveL) one le8
      (Nat.le_trans bytesL sizes)
    exact ⟨φ, fibres,
      { field := fun d at_ => absurd ((draw30_fold member inside
          (by rw [here]; decide)).symm.trans at_) (by simp)
        root := other here, level₁ := other here, level₂ := other here, level₃ := other here
        level₄ := other here
        level₅ := other here, level₆ := other here, terminal := fun _ => fold }⟩
  rename_i k1 k87 k166 k236 k319 k398 k492
  by_cases drawn : ∃ d : Draw, (stageTable30 r).draw k = some d
  · obtain ⟨d₀, at₀⟩ := drawn
    have few := draw30_le member inside at₀
    obtain ⟨φ, fibres, field⟩ := exists_drawMap (E := E) (Coord := Coord) (S := S) (C := C) d₀
      le (Nat.le_trans few slots) inhabited one le8
      (Nat.le_trans (poolBytes30_le ⟨d₀.count, Nat.lt_succ_of_le few⟩) sizes)
    exact ⟨φ, fibres,
      { field := fun d at_ => by
          obtain rfl : d₀ = d := Option.some.inj (at₀.symm.trans at_)
          exact field
        root := fun h => absurd h k1, level₁ := fun h => absurd h k87
        level₂ := fun h => absurd h k166, level₃ := fun h => absurd h k236
        level₄ := fun h => absurd h k319, level₅ := fun h => absurd h k398
        level₆ := fun h => absurd h k492, terminal := fun h => absurd h here }⟩
  · exact ⟨Prod.snd, card_second,
      { field := fun d at_ => (drawn ⟨d, at_⟩).elim
        root := fun h => absurd h k1, level₁ := fun h => absurd h k87
        level₂ := fun h => absurd h k166, level₃ := fun h => absurd h k236
        level₄ := fun h => absurd h k319, level₅ := fun h => absurd h k398
        level₆ := fun h => absurd h k492, terminal := fun h => absurd h here }⟩

/-- The stage map of the stage `k` of the opening of a row of `key30.aks` on the answers of a
base of the sponge: a map of `exists_stage30` for `k < 587`, and the second projection for the
other `k`. -/
noncomputable def phi30 (k : ℕ) : Reply × Sponge.Y S C → Sponge.Y S C :=
  if k < 587 then
    Classical.choose (exists_stage30 (E := E) (S := S) (C := C) r block block₁ block₂ block₃
      block₄ block₅ block₆ blockL k)
  else Prod.snd

/-- The stage map of a stage `k ≥ 587` is the second projection. -/
theorem phi30_last {k : ℕ} (outside : 587 ≤ k) :
    (phi30 r block block₁ block₂ block₃ block₄ block₅ block₆ blockL k :
      Reply × Sponge.Y S C → Sponge.Y S C) = Prod.snd :=
  ite_eq_right (Nat.not_lt.mpr outside)

/-- Each fibre of a stage map has `|Reply|` elements. -/
theorem card_phi30 (k : ℕ) (y : Sponge.Y S C) :
    Nat.card {x : Reply × Sponge.Y S C //
        phi30 r block block₁ block₂ block₃ block₄ block₅ block₆ blockL k x = y} =
      Fintype.card Reply := by
  by_cases inside : k < 587
  · have chosen : (phi30 r block block₁ block₂ block₃ block₄ block₅ block₆ blockL k :
        Reply × Sponge.Y S C → Sponge.Y S C) = Classical.choose (exists_stage30 (E := E)
          (S := S) (C := C) r block block₁ block₂ block₃ block₄ block₅ block₆ blockL k) :=
      ite_eq_left inside
    rw [chosen]
    exact (Classical.choose_spec (exists_stage30 (E := E) (S := S) (C := C) r block block₁ block₂
      block₃ block₄ block₅ block₆ blockL k)).1 y
  · rw [phi30_last r block block₁ block₂ block₃ block₄ block₅ block₆ blockL
      (Nat.le_of_not_lt inside)]
    exact card_second y

variable {r block block₁ block₂ block₃ block₄ block₅ block₆ blockL}

/-- The stage map of a stage `k < 587` has the reading `Coupled30` of the stage, with
`Sized30`. -/
theorem phi30_coupled (sized : Sized30 r block block₁ block₂ block₃ block₄ block₅ block₆ blockL
    S C) {k : ℕ} (inside : k < 587) :
    Coupled30 r block block₁ block₂ block₃ block₄ block₅ block₆ blockL k
      (phi30 r block block₁ block₂ block₃ block₄ block₅ block₆ blockL k :
        Reply × Sponge.Y S C → Sponge.Y S C) := by
  have chosen : (phi30 r block block₁ block₂ block₃ block₄ block₅ block₆ blockL k :
      Reply × Sponge.Y S C → Sponge.Y S C) = Classical.choose (exists_stage30 (E := E)
        (S := S) (C := C) r block block₁ block₂ block₃ block₄ block₅ block₆ blockL k) :=
    ite_eq_left inside
  rw [chosen]
  exact (Classical.choose_spec (exists_stage30 (E := E) (S := S) (C := C) r block block₁ block₂
    block₃ block₄ block₅ block₆ blockL k)).2 sized inside

end Maps

section Guard

/-- `Sized30` has an instance: the row `w26`, strings of `drawBytes30` bytes, three squeezes, and
the coordinates of a disjoint union of 28 slots and the blocks of each level. -/
theorem sized30_guard :
    Sized30 (Coord := Fin 28 ⊕ (Key30.root Key30.w26).Block ⊕ (Key30.level₁ Key30.w26).Block ⊕
        Fin (Key30.level₂ Key30.w26).shape.blocks ⊕ Fin (Key30.level₃ Key30.w26).shape.blocks ⊕
        Fin Key30.level₄.shape.blocks ⊕ Fin Key30.level₅.shape.blocks ⊕
        Fin Key30.level₆.shape.blocks ⊕ Fin Key30.terminal.blocks)
      Key30.w26 (fun b => .inr (.inl b)) (fun b => .inr (.inr (.inl b)))
      (fun b => .inr (.inr (.inr (.inl b)))) (fun b => .inr (.inr (.inr (.inr (.inl b)))))
      (fun b => .inr (.inr (.inr (.inr (.inr (.inl b))))))
      (fun b => .inr (.inr (.inr (.inr (.inr (.inr (.inl b)))))))
      (fun b => .inr (.inr (.inr (.inr (.inr (.inr (.inr (.inl b))))))))
      (fun b => .inr (.inr (.inr (.inr (.inr (.inr (.inr (.inr b)))))))) 3 drawBytes30 where
  member := List.mem_cons_self
  sizes := Nat.le_refl _
  three := Nat.le_refl _
  injective := fun _ _ same => by cases same; rfl
  injective₁ := fun _ _ same => by cases same; rfl
  injective₂ := fun _ _ same => by cases same; rfl
  injective₃ := fun _ _ same => by cases same; rfl
  injective₄ := fun _ _ same => by cases same; rfl
  injective₅ := fun _ _ same => by cases same; rfl
  injective₆ := fun _ _ same => by cases same; rfl
  injectiveL := fun _ _ same => by cases same; rfl
  slots := by
    rw [Fintype.card_sum, Fintype.card_fin]
    exact Nat.le_add_right _ _

end Guard

end NightstreamFPrime.Spec.Compression.Akita.Replay
