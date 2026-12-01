import NightstreamFPrime.Spec.Compression.Akita.Replay.HonestReject
import NightstreamFPrime.Spec.Compression.Akita.Replay.Honest30Terminal

/-! A first stop at the range check of the root fold of the replay of the bytes of given wire
messages of a row of `key30.aks` is impossible (Akita revision `d50f700`, `verify_fold` of
`fold/mod.rs`; ePrint 2026/1983, revision of 2026-11-23, Figure 6 and Section 7.3; the reject form
of `range_game_at`).

- `range30₀Fits`: the closed facts of the range check `range.leaf.end` of the root at 109: the
  check and the shape of the range proof before it, the read of `range.image` at 108 in the stage
  33 with its slot of `sends30`, the values `α`, `τ_0`, `τ_1`, `range.image` and the rounds of
  the leaf stage kept up to the last state of the root, no product stage, and 28 variables.
- `back30At`: the form of `back30` for a run with no stop up to and with the reading operation of
  the slot. `sample30At`: the form of `samples30` for one draw, with a run with no stop before
  `limitAt` of its stage only.
- `pathAt30_root_split`: the path `pathAt30` of the root is the path of the draws `α`, `τ_0`,
  `τ_1` and of the leaf stage, and then the path after the range proof.
- `range30₀_passes`: on a transcript of `tower30` that `Key30.Tower.accepts` accepts, whose wire
  messages up to 33 are `wires` and whose answers before 33 are `reply30` on the replay, the step
  of the range check 109 passes after a run with no stop before it. At a reject, `rangeRun` has no
  result on the state before 109, so the checks of the root end in `none` on the draws and the
  range proof of the code (`offloadCheck_range_none`). This path is `Same 30` as `pathAt30` on the
  last state of the root, and its draw 30 (stage 32) and its message after it (`range.image` of
  the wire message 33, read at 108) are those of the transcript. `Tier.game_of_extends` with
  `showsUpto30₀` at the stage 32 then gives the game of the root `pure none`, and the link of the
  root in `accepts` needs `some`. -/

set_option autoImplicit false

namespace NightstreamFPrime.Spec.Compression.Akita.Replay

open NightstreamFPrime.Spec.Compression.Lib NightstreamFPrime.Spec.Compression.Game
open NightstreamFPrime.Spec.Compression (Game)
open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Extract (Tier view Prefix)

open Replayer

attribute [local irreducible] Extract.Follows

/-- The operation `c` of `ops` reads the elements of `key`. -/
def extsAt (ops : List Op) (c : ℕ) (key : Key) : Bool :=
  match ops[c]? with
  | some (Op.exts k _) => decide (k = key)
  | _ => false

theorem extsAt_sound {ops : List Op} {c : ℕ} {key : Key} (at_ : extsAt ops c key = true) :
    ∃ count, ops[c]? = some (.exts key count) := by
  unfold extsAt at at_
  split at at_
  next k count found =>
    rw [of_decide_eq_true at_] at found
    exact ⟨count, found⟩
  next => cases at_

/-- The closed facts of the range check `range.leaf.end` of the root of `layout30 r` at 109. -/
def range30₀Fits (r : Key30.Row) : Prop :=
  ((skeleton (layout30 r 0 0))[109]?).any (isRangeCheck 0 (fold30 r 0)) = true ∧
    rangeShape ((sk30 r).take 109) 0 (fold30 r 0) = true ∧
    extsAt (skeleton (layout30 r 0 0)) 108 ⟨0, "range.image", none⟩ = true ∧
    stageAt (skeleton (layout30 r 0 0)) 108 = 33 ∧
    heldOn (layout30 r 0 0) 109 (last30 r 0)
      [⟨0, "alpha", none⟩, ⟨0, "tau0", none⟩, ⟨0, "tau1", none⟩, ⟨0, "range.image", none⟩] =
      true ∧
    roundsOn (layout30 r 0 0) ⟨0, "range.leaf", none⟩ (fold30 r 0).vars 109 (last30 r 0) = true ∧
    (productStages (fold30 r 0).logBasis).map (·.1) = [] ∧ (fold30 r 0).vars = 28 ∧
    (⟨33, 0, ⟨0, "range.image", none⟩, 1, .single⟩ : Slot) ∈ sends30 r 0 ∧
    writer30 r ⟨0, "range.image", none⟩ = 108

theorem range30₀Fits_w26 : range30₀Fits Key30.w26 := by
  unfold range30₀Fits
  decide +kernel

theorem range30₀Fits_w27 : range30₀Fits Key30.w27 := by
  unfold range30₀Fits
  decide +kernel

theorem range30₀Fits_of {r : Key30.Row} (member : r ∈ Key30.rows) : range30₀Fits r := by
  simp only [Key30.rows, List.mem_cons, List.mem_nil_iff, or_false] at member
  rcases member with rfl | rfl
  · exact range30₀Fits_w26
  · exact range30₀Fits_w27

section Back

variable {E : Type} [Field E] [Algebra Zq E] [Degree2 E] {r : Key30.Row} {pub : Public}
  {zMax rice : ℕ} (layout : pub.layout = layout30 r zMax rice)
  (scripted : script pub.layout pub.plan = .ok pub.ops) {wires : ℕ → Key30.Wire r E}
  {work respond : ℕ → ℕ} (fit : Fit30 r pub wires work respond)

local notation "placedProof" =>
  encodeProof pub.ops (List.toArray (Encode.place pub.ops.toList 0
    (bytesOf30 r pub wires work respond)))

local notation "placedMsgs" =>
  List.toArray (Encode.place pub.ops.toList 0 (bytesOf30 r pub wires work respond))

include layout scripted fit

/-- The form of `back30` for a run with no stop up to and with the reading operation of the
slot (`writer30`), in place of a run with no stop before `limitAt K`: the slot has `Slot.Back` on
the last state of the level, also when the run stops after its reading operation. -/
theorem back30At {K : ℕ} {wire : ℕ → Key30.Wire r E}
    (wired : ∀ j ≤ K, wire j = wires j) {ℓ : Fin 7} {x : Slot} (listed : x ∈ sends30 r ℓ)
    (checked : slotFits30 r ℓ x = true)
    (ran : Prod.fst (runFrom pub placedProof placedMsgs
      (pub.ops.zipIdx.toList.take (writer30 r x.key + 1)) (channelStart pub)) = Except.ok ()) :
    x.Back Extract.Page.read wire E (plain30 r ℓ)
      (stateBefore pub placedProof placedMsgs pub.ops (last30 r ℓ)) K := by
  obtain ⟨stage, index, key, count, kind⟩ := x
  intro k i hk hi le
  dsimp only at hk hi
  subst hk hi
  have erased := erased30 layout scripted
  simp only [slotFits30, Bool.and_eq_true, decide_eq_true_eq] at checked
  generalize writer30 r key = c at checked ran
  obtain ⟨⟨⟨⟨⟨opFit, staged⟩, indexed⟩, small⟩, fresh⟩, held⟩ := checked
  have stageOf : stageAt pub.ops.toList c = k := by
    rw [← stageAt_erase, erased]
    exact staged
  have free := frees_writes (joined_frees_take erased c [key] [] fresh) List.mem_cons_self
  unfold heldOn at held
  obtain ⟨before, free'⟩ := Bool.and_eq_true_iff.mp held
  have kept := stateBefore_held pub placedProof placedMsgs pub.ops (of_decide_eq_true before)
    (frees_writes (joined_frees erased (last30 r ℓ) (c + 1) [key] [] free') List.mem_cons_self)
  rw [wired k le]
  unfold opFits30 at opFit
  split at opFit
  next key₀ count₀ found =>
    simp only [Bool.and_eq_true, decide_eq_true_eq] at opFit
    obtain ⟨⟨⟨⟨⟨same, counted⟩, positive⟩, paired⟩, notInteger⟩, kinded⟩ := opFit
    subst key₀ count₀
    have mapped : (pub.ops.toList.map Op.erase)[c]? = some (.exts key count) := by
      rw [erased]
      exact found
    rw [List.getElem?_map, Array.getElem?_toList] at mapped
    obtain ⟨op, at_, erasedOp⟩ := Option.map_eq_some_iff.mp mapped
    obtain rfl : op = .exts key count := erase_exts erasedOp
    have ran' := ran
    have stored := recorded_bytesOf30 fit at_ ran'
    rw [stageOf, recorded_fresh pub placedProof placedMsgs pub.ops free, Array.empty_append]
      at stored
    have recorded := kept.1.trans stored
    have kindOf : extKind pub.layout.folds key = kind := by
      rw [layout, folds30]
      exact kinded
    have rows : (exts30 r pub (wires k) key count).toList.map (Ext.into (E := E)) =
        (List.range count).map (rowOf kind (cellAt30 r (wires k) i) count) := by
      rw [into_exts30, extRow30_kind, kindOf, indexed]
    have first : ((firstIn (stateBefore pub placedProof placedMsgs pub.ops (last30 r ℓ))
        key).into : E) = rowOf kind (cellAt30 r (wires k) i) count 0 := by
      unfold firstIn
      rw [recorded, exts30, Array.getElem?_eq_getElem (by rw [Array.size_ofFn]; omega),
        Array.getElem_ofFn, Option.getD_some, into_extOf, extRow30_kind, kindOf, indexed]
    cases kind with
    | listed =>
        show Extract.Page.read.message (Fin count → E) (wires k) i =
          listFn count ((recordedIn (stateBefore pub placedProof placedMsgs pub.ops (last30 r ℓ))
            key).toList.map (Ext.into (E := E)))
        rw [recorded, rows, read_cellAt30 _ small, listFn_map_range]
        funext j
        show _ = (if h : (j : ℕ) < count then
          (cellAt30 r (wires k) i).message (Fin count → E) ⟨j, h⟩ else 0)
        rw [dite_eq_left j.isLt]
    | plain =>
        show plain30 r ℓ k i count ∧
          plainCells ((recordedIn (stateBefore pub placedProof placedMsgs pub.ops (last30 r ℓ))
            key).toList.map (Ext.into (E := E)))
            (Extract.Page.read.message (Fin (count + 1) → E) (wires k) i)
        refine ⟨⟨_, listed, rfl, rfl, rfl, rfl⟩, ?_⟩
        rw [recorded, rows, read_cellAt30 _ small]
        exact plainCells_row positive _
    | single =>
        show Extract.Page.read.message E (wires k) i =
          ((firstIn (stateBefore pub placedProof placedMsgs pub.ops (last30 r ℓ)) key).into : E)
        rw [first, read_cellAt30 _ small]
        rfl
    | pair =>
        show Extract.Page.read.message (E × E) (wires k) i =
          ((((recordedIn (stateBefore pub placedProof placedMsgs pub.ops (last30 r ℓ)) key).getD 0
            Ext.zero).into : E),
          (((recordedIn (stateBefore pub placedProof placedMsgs pub.ops (last30 r ℓ)) key).getD 1
            Ext.zero).into : E))
        rw [recorded, into_exts30_getD (wires k) key (j := 0) (by omega),
          into_exts30_getD (wires k) key (j := 1) (paired rfl), extRow30_kind, kindOf, indexed,
          read_cellAt30 _ small]
        rfl
    | left =>
        show (Extract.Page.read.message (E × E) (wires k) i).1 =
          ((firstIn (stateBefore pub placedProof placedMsgs pub.ops (last30 r ℓ)) key).into : E)
        rw [first, read_cellAt30 _ small]
        rfl
    | right =>
        show (Extract.Page.read.message (E × E) (wires k) i).2 =
          ((firstIn (stateBefore pub placedProof placedMsgs pub.ops (last30 r ℓ)) key).into : E)
        rw [first, read_cellAt30 _ small]
        rfl
    | integer => exact absurd rfl notInteger
  next key₀ found =>
    simp only [Bool.and_eq_true, decide_eq_true_eq] at opFit
    obtain ⟨same, integral⟩ := opFit
    subst key₀ integral
    have mapped : (pub.ops.toList.map Op.erase)[c]? = some (.integer key) := by
      rw [erased]
      exact found
    rw [List.getElem?_map, Array.getElem?_toList] at mapped
    obtain ⟨op, at_, erasedOp⟩ := Option.map_eq_some_iff.mp mapped
    obtain rfl : op = .integer key := erase_integer erasedOp
    have ran' := ran
    have cored := congrArg Core.integers (core_bytesOf30 fit at_ rfl ran')
    have entry := congrFun cored key
    simp only [core, store, datum30, Function.update_self] at entry
    rw [stageOf, indexed] at entry
    show Extract.Page.read.message ℕ (wires k) i =
      ((stateBefore pub placedProof placedMsgs pub.ops (last30 r ℓ)).integers.get? key).getD 0
    rw [kept.2.2.1, entry, Option.getD_some, read_cellAt30 _ small, cell_message_nat]
  next => cases opFit

end Back

section Split

variable (E : Type) [Field E] [Algebra Zq E] [Degree2 E] {r : Key30.Row} (pub : Public)

/-- The path of the draws `α`, `τ_0`, `τ_1` of the root and of the leaf stage of its range proof
from the recorded values of `s`. -/
noncomputable def rootRun30 (s : Replayer) (r : Key30.Row) : List Move :=
  Move.draw ((firstIn s ⟨0, "alpha", none⟩).into : E) ::
    Move.draw (listFn (fold30 r 0).vars
      ((recordedIn s ⟨0, "tau0", none⟩).toList.map Ext.into) : Fin (fold30 r 0).vars → E) ::
    Move.draw (listFn (fold30 r 0).batch
      ((recordedIn s ⟨0, "tau1", none⟩).toList.map Ext.into) : Fin (fold30 r 0).batch → E) ::
    leafPath (Ext.into (E := E)) (rangeLeaf 8)
      (roundsFrom s ⟨0, "range.leaf", none⟩ (fold30 r 0).vars)
      (firstIn s ⟨0, "range.image", none⟩)

/-- The path `pathAt30` of the root on a state: the draws `α`, `τ_0`, `τ_1`, the leaf stage of the
range proof (the root has no product stage), and then the path after the range proof. -/
theorem pathAt30_root_split (member : r ∈ Key30.rows) (s : Replayer) :
    pathAt30 E pub s r 0 = rootRun30 E s r ++
      closingAt E pub s 0 (fold30 r 0) (fold30 r 0).compressed (fold30 r 0).vars
        ((after30 r 0).path E s 0) := by
  obtain ⟨-, -, -, -, -, -, stages, -⟩ := range30₀Fits_of member
  have fields := key30Root_fields member (layout30_fold r 0 0 0)
  unfold pathAt30 pathAt
  rw [stages, fields.2.2.2.2.2.1]
  have based : 2 ^ (fold30 r 0).logBasis = 8 := by
    rw [fields.2.2.2.1]
    rfl
  simp only [List.zipIdx_nil, List.map_nil]
  show _ :: _ :: _ :: (leafPath (Ext.into (E := E)) (rangeLeaf (2 ^ (fold30 r 0).logBasis))
    (roundsFrom s ⟨0, "range.leaf", none⟩ (fold30 r 0).vars)
    (firstIn s ⟨0, "range.image", none⟩) ++ _) = _
  rw [based]
  rfl

end Split

section Root

variable {E : Type} [Field E] [Fintype E] [DecidableEq E] [Algebra Zq E] [Degree2 E]
  {r : Key30.Row} (member : r ∈ Key30.rows) {pub : Public} {zMax rice : ℕ}
  (layout : pub.layout = layout30 r zMax rice) (scripted : script pub.layout pub.plan = .ok pub.ops)
  {wires : ℕ → Key30.Wire r E} {work respond : ℕ → ℕ} (fit : Fit30 r pub wires work respond)
  {Coord : Type} [Fintype Coord] [DecidableEq Coord]
  (block : (Key30.root r).Block → Coord) (block₁ : (Key30.level₁ r).Block → Coord)
  (block₂ : Fin (Key30.level₂ r).shape.blocks → Coord)
  (block₃ : Fin (Key30.level₃ r).shape.blocks → Coord)
  (block₄ : Fin Key30.level₄.shape.blocks → Coord) (block₅ : Fin Key30.level₅.shape.blocks → Coord)
  (block₆ : Fin Key30.level₆.shape.blocks → Coord) (blockL : Fin Key30.terminal.blocks → Coord)
  {total : ℕ} {point : Prefix (Key30.Wire r E) (Option Coord → CodeSlot E) total}

local notation "placedProof" =>
  encodeProof pub.ops (List.toArray (Encode.place pub.ops.toList 0
    (bytesOf30 r pub wires work respond)))

local notation "placedMsgs" =>
  List.toArray (Encode.place pub.ops.toList 0 (bytesOf30 r pub wires work respond))

local notation "tower" =>
  tower30 (E := E) member pub block block₁ block₂ block₃ block₄ block₅ block₆ blockL total 586

local notation "zeroth" =>
  Extract.offBatch (Key30.Tower.β tower) (Key30.Tower.key tower) (Key30.Tower.openKey tower)
    (Key30.Tower.claim tower) Key30.rootVars (And.left (Key30.root_sized r member)) 8
    Key30.quotientDigits₀ (And.left (And.right (Key30.root_sized r member))) Key30.rootBatch
    (And.left (And.right (And.right (Key30.root_sized r member)))) (Key30.Tower.block tower)
    (Key30.rootDecode E r) Extract.Page.read Key30.mass (0 + 1) Key30.setupVars
    (Key30.Tower.flat tower) (Key30.Tower.scan (tower30_shared member pub))

local notation "lastState" =>
  stateBefore pub placedProof placedMsgs pub.ops (last30 r 0)

local notation "replyAt" k =>
  reply30 E r block block₁ block₂ block₃ block₄ block₅ block₆ blockL k
    (stateBefore pub placedProof placedMsgs pub.ops (limitAt pub.ops.toList k))

local notation "ranTo" k =>
  Prod.fst (runFrom pub placedProof placedMsgs
    (pub.ops.zipIdx.toList.take (limitAt pub.ops.toList k)) (channelStart pub)) = Except.ok ()

include member layout scripted

omit [DecidableEq E] in
/-- The form of `samples30` for one draw: the draw `j` of `pathAt30` of the level `ℓ` on its last
state is `sample` of the view of the answer of the stage `first30 ℓ + j`, when this answer is
`reply30` on the replay and the run has no stop before `limitAt` of this stage. -/
theorem sample30At (slots : 28 ≤ Fintype.card Coord) {ℓ : Fin 7} {j : ℕ}
    (early : first30 ℓ + j < 587)
    (answered : point.reply (first30 ℓ + j) = some (replyAt (first30 ℓ + j)))
    (ran : ranTo (first30 ℓ + j)) {C : Type} {c : C}
    (at_ : (Extract.draws (pathAt30 E pub (stateBefore pub placedProof placedMsgs pub.ops
      (last30 r ℓ)) r ℓ))[j]? = some (Move.draw c))
    {reply : Option Coord → CodeSlot E} (found : point.reply (first30 ℓ + j) = some reply)
    (finite : Fintype C) (nonempty : Nonempty C) :
    @Extract.sample (Coord → CodeSlot E) _ C finite nonempty (view reply) = c := by
  rw [draws_pathAt30, List.getElem?_map] at at_
  obtain ⟨d, drawn, same⟩ := Option.map_eq_some_iff.mp at_
  injection same with types values
  subst types
  obtain rfl := eq_of_heq values
  have counted : j < (draws30 r ℓ).length := (List.getElem?_eq_some_iff.mp drawn).1
  have stage : stage30 (first30 ℓ + j) = .draw ℓ j := by
    have kind := stage30_draw (first30 ℓ + j) early ℓ (by have := starts30_first ℓ; omega)
      (by have := first30_ends ℓ; have := draws30_length member ℓ; omega)
    rwa [Nat.add_sub_cancel_left] at kind
  obtain ⟨reply', found', sampled⟩ := reads30_draw member layout scripted block block₁ block₂
    block₃ block₄ block₅ block₆ blockL slots early stage drawn answered ran
    (limitAt30_draws member layout scripted ℓ counted)
  obtain rfl : reply' = reply := Option.some.inj (found'.symm.trans found)
  rw [Subsingleton.elim finite (spaceFintype E d)]
  exact sampled

include fit

/-- A first stop at the range check `range.leaf.end` of the root (109) is impossible: on the bytes
`bytesOf30` of the wire messages `wires` and a transcript of `tower30` that `Key30.Tower.accepts`
accepts, whose wire messages up to 33 are `wires` and whose answers before 33 are `reply30` on the
replay, the step at 109 passes after a run with no stop before it. Named hypothesis: the plain
rounds in the first-stop form `SummedBefore30`, used at the stage 32. -/
theorem range30₀_passes (slots : 28 ≤ Fintype.card Coord) (injective : Function.Injective block)
    (long : 587 ≤ point.rest.length) (wired : ∀ j ≤ 33, point.wire j = wires j)
    (answered : ∀ j < 33, point.reply j = some (replyAt j))
    (summed : SummedBefore30 pub placedProof placedMsgs wires)
    (accepts : (tower).accepts (tower30_shared member pub) Extract.Page.read point) :
    StepsPass30 pub placedProof placedMsgs [109] := by
  intro i inside before
  obtain rfl : i = 109 := List.mem_singleton.mp inside
  intro op at_
  have erased := erased30 layout scripted
  obtain ⟨checkAt, shapeAt, imageAt, imageStage, heldAt, roundsAt', stages, vars28, listed,
    writer⟩ := range30₀Fits_of member
  have fields := key30Root_fields member (layout30_fold r zMax rice 0)
  have fold := key30Root_fold member (layout30_fold r zMax rice 0)
  cases skAt : (skeleton (layout30 r 0 0))[109]? with
  | none =>
      rw [skAt] at checkAt
      cases checkAt
  | some skOp =>
  rw [skAt] at checkAt
  obtain ⟨key, rfl⟩ := isRangeCheck_sound (F := fold30 r 0) checkAt
  have opAt := erased_check erased skAt
  rw [opAt] at at_
  cases at_
  have shape : rangeShape (pub.ops.zipIdx.toList.take 109) 0 (fold30 r 0) = true := by
    rw [← rangeShape_erase, take_erase erased]
    exact shapeAt
  have decoded := decode_encode_place (dataFit_bytesOf30 fit)
  have arities : (productStages (fold30 r 0).logBasis).map (·.1) =
      rangeArities (2 ^ (fold30 r 0).logBasis) := by
    rw [fields.2.2.2.1]
    rfl
  have leafEq : leafDegree (fold30 r 0).logBasis = rangeLeaf (2 ^ (fold30 r 0).logBasis) := by
    rw [fields.2.2.2.1]
    rfl
  obtain ⟨stepEq, -⟩ := range_game_at pub placedProof (degree2_extHom (E := E))
    (fun a b => same_degree2 (E := E) a b) decoded before shape rfl fields.2.2.2.2.2.1 arities
    leafEq key (fun _ => False) 0
  rw [stepEq]
  split
  · rfl
  rename_i failed
  exfalso
  have none_ := Option.not_isSome_iff_eq_none.mp failed
  have based : 2 ^ (fold30 r 0).logBasis = 8 := by
    rw [fields.2.2.2.1]
    rfl
  have kept := held_after (pub := pub) (proof := placedProof) (messages := placedMsgs) erased heldAt
  have tau0Eq := (kept ⟨0, "tau0", none⟩ (List.mem_cons_of_mem _ List.mem_cons_self)).1
  have imageEq := (kept ⟨0, "range.image", none⟩ (List.mem_cons_of_mem _ (List.mem_cons_of_mem _
    (List.mem_cons_of_mem _ List.mem_cons_self)))).1
  have rounds := rounds_after (pub := pub) (proof := placedProof) (messages := placedMsgs) erased
    roundsAt' before
  have st := range_state pub placedProof placedMsgs (channelStart pub) (channelStart_fresh pub)
    (channelStart_empty pub) _ 0 (fold30 r 0) shape
    (aligned_take placedMsgs _ 109 _ (decode_aligned decoded)) before
  obtain ⟨-, lengths₀⟩ := st.leaf fields.2.2.2.2.2.1
  have ran : rangeRun 8 [] (roundsFrom lastState ⟨0, "range.leaf", none⟩ (fold30 r 0).vars)
      (firstIn lastState ⟨0, "range.image", none⟩)
      ((recordedIn lastState ⟨0, "tau0", none⟩).toList.rotate
        ((recordedIn lastState ⟨0, "tau0", none⟩).toList.length - (fold30 r 0).low)) = none := by
    rw [← rounds]
    unfold firstIn
    rw [imageEq, tau0Eq, Array.length_toList]
    rw [stages, based] at none_
    exact none_
  have runs : ((zeroth).check (point.wire 1) (challenge30₀ r pub placedProof placedMsgs) 0).Runs
      (rootRun30 E lastState r) none :=
    offloadCheck_range_none _ 8 _ _ _ _ _ _ fields.1.symm fields.2.1.symm fold.low.symm _ _ _ []
      _ _ (by rw [Array.length_toList, tau0Eq]; exact st.vars) rfl
      (fun _ inside => absurd inside List.not_mem_nil) (length_roundsFrom _ _ _)
      (fun x inside => by
        rw [← rounds] at inside
        rw [← based, ← leafEq]
        exact lengths₀ x inside) ran
  have split := pathAt30_root_split E pub member lastState
  have counted : Extract.countDraws (rootRun30 E lastState r) = 31 := by
    show Extract.countDraws (leafPath (Ext.into (E := E)) (rangeLeaf 8)
      (roundsFrom lastState ⟨0, "range.leaf", none⟩ (fold30 r 0).vars)
      (firstIn lastState ⟨0, "range.image", none⟩)) + 1 + 1 + 1 = 31
    rw [leafPath_draws, length_roundsFrom, vars28]
  have same30 : Extract.Same 30 (rootRun30 E lastState r) (pathAt30 E pub lastState r 0) := by
    rw [split]
    exact (Extract.upto_append_of_lt _ _ (by rw [counted]; decide)).symm
  obtain ⟨count₁₀₈, at₁₀₈⟩ := extsAt_sound imageAt
  have mapped : (pub.ops.toList.map Op.erase)[108]? =
      some (.exts ⟨0, "range.image", none⟩ count₁₀₈) := by
    rw [erased]
    exact at₁₀₈
  rw [List.getElem?_map, Array.getElem?_toList] at mapped
  obtain ⟨op₁₀₈, opAt₁₀₈, erasedOp⟩ := Option.map_eq_some_iff.mp mapped
  obtain rfl := erase_exts erasedOp
  have stage₁₀₈ : stageAt pub.ops.toList 108 = 33 := by
    rw [← stageAt_erase, erased]
    exact imageStage
  have ran32 : ranTo 32 := by
    have le := limitAt_le pub.ops.toList 32 (c := 108)
      (by rw [Array.getElem?_toList]; exact opAt₁₀₈) rfl (by rw [stage₁₀₈]; decide)
    have cut := runFrom_take_ok pub _ _ _ (limitAt pub.ops.toList 32) _ before
    rwa [List.take_take, Nat.min_eq_left (by omega)] at cut
  have upto := showsUpto30₀ member layout scripted block block₁ block₂ block₃ block₄ block₅
    block₆ blockL slots injective long (k := 32) (by decide) (by decide)
    (fun j lt => answered j (by omega)) ran32
    (Extract.Follows.of_same (Extract.follows_of_runs runs (32 - 2)) same30)
    (sent30 member layout scripted fit ran32 (wire := point.wire) (fun j le => wired j (by omega))
      0 (summed 32 ran32 0 (by decide)) (by decide))
  obtain ⟨start, -, finish, -⟩ := zeroth30_numbers (tower) (tower30_shared member pub)
  have checked := sendsChecked30_of member 0
  unfold sendsChecked30 at checked
  rw [Bool.and_eq_true] at checked
  have back := back30At layout scripted fit (K := 33) (wire := point.wire) wired listed
    (List.all_eq_true.mp checked.2 _ listed) (by rw [writer]; exact before)
  have gameNone := Tier.game_of_extends (T := zeroth)
    (c := challenge30₀ r pub placedProof placedMsgs) (path := pathAt30 E pub lastState r 0)
    (source := 0) (point := point) (n := 30) (run := rootRun30 E lastState r) (result := none)
    upto (by rw [finish]; omega) (by rw [start]; exact runs) same30
    (Nat.le_of_eq counted) (fun C c' at_ => ⟨by rw [start, finish]; decide,
      fun answer found finite nonempty => by
        rw [start] at found
        have atEnd : (Extract.draws (pathAt30 E pub lastState r 0))[30]? = some (Move.draw c') := by
          rw [split, Extract.draws_append, List.getElem?_append_left (by
            rw [← Extract.countDraws_eq_length, counted]; decide)]
          exact at_
        exact sample30At member layout scripted block block₁ block₂ block₃ block₄ block₅ block₆
          blockL slots (ℓ := 0) (j := 30) (by decide) (answered 32 (by decide)) ran32 atEnd found
          finite nonempty⟩)
    (fun i M m at_ nonempty => by
      have seg := segments_leafPath (Ext.into (E := E))
        (Ext.into (E := E) (firstIn lastState ⟨0, "alpha", none⟩))
        (listFn (Fold.vars (fold30 r 0))
          (List.map Ext.into (Array.toList (recordedIn lastState ⟨0, "tau0", none⟩))) :
            Fin (Fold.vars (fold30 r 0)) → E)
        (listFn (Fold.batch (fold30 r 0))
          (List.map Ext.into (Array.toList (recordedIn lastState ⟨0, "tau1", none⟩))) :
            Fin (Fold.batch (fold30 r 0)) → E) (rangeLeaf 8)
        (roundsFrom lastState ⟨0, "range.leaf", none⟩ (fold30 r 0).vars)
        (firstIn lastState ⟨0, "range.image", none⟩)
      have len : (roundsFrom lastState ⟨0, "range.leaf", none⟩ (fold30 r 0).vars).length = 28 := by
        rw [length_roundsFrom, vars28]
      rw [len] at seg
      have at' : (Extract.segments (rootRun30 E lastState r) (28 + 3))[i]? = some (Move.recv m) :=
        at_
      unfold rootRun30 at at'
      rw [seg] at at'
      clear at_
      rw [start]
      cases i with
      | zero =>
          rw [List.getElem?_cons_zero] at at'
          cases at'
          exact back 33 0 rfl rfl le_rfl
      | succ i =>
          rw [List.getElem?_cons_succ, List.getElem?_nil] at at'
          cases at')
  obtain ⟨-, ⟨-, -, r2, v, ρ, sv, gameEq, -⟩, -⟩ := accepts
  have contradiction := gameNone.symm.trans gameEq
  cases contradiction

end Root

end NightstreamFPrime.Spec.Compression.Akita.Replay
