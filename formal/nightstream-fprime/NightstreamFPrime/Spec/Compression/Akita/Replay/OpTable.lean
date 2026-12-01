import NightstreamFPrime.Spec.Compression.Akita.Replay.ShapeErase

/-! The index of the operations of a script: the writes of each key, the ends of the sum-checks and
the works (Akita revision `d50f700`; `Replay/RunStep.lean`, `Replay/RunMessages.lean`,
`Replay/ShapeErase.lean`).

- `siteCode` gives each site a number, and `siteCode_inj` says that two sites with one number are
  one site.
- `OpTable.of ops`: for each level and site the writes of its keys in order (`WriteEntry`), the ends
  of the sum-checks (`EndEntry`) and the indices of the works. `entries_of` and `any_ended`: the
  writes and the ends of a key between two indices.
- `frees_table`, `drawnCount_table`, `extsCount_table`, `roundsAt_table` and `endsFit_table`: the
  checks of a script between two indices are checks of its index.
- `levelShapedPass` is `levelShaped` on the index of the skeleton, and `levelShaped_table` its use.
  Each `…Pass` is a check of `Replay/ShapeErase.lean` on the index. -/

set_option autoImplicit false

namespace NightstreamFPrime.Spec.Compression.Akita.Replay

open Replayer

section Codes

/-- A number for a list of bytes. -/
def byteCode : List UInt8 → ℕ
  | [] => 0
  | b :: l => b.toNat + 1 + 257 * byteCode l

theorem byteCode_inj : ∀ {l l' : List UInt8}, byteCode l = byteCode l' → l = l'
  | [], [], _ => rfl
  | [], b :: l, same => by
      simp only [byteCode] at same
      omega
  | b :: l, [], same => by
      simp only [byteCode] at same
      omega
  | b :: l, b' :: l', same => by
      have small := b.toNat_lt
      have small' := b'.toNat_lt
      simp only [byteCode] at same
      have first : b = b' := UInt8.toNat_inj.mp (by omega)
      rw [first, byteCode_inj (l := l) (l' := l') (by omega)]

/-- A number for a site. -/
def siteCode (s : String) : ℕ := byteCode s.toByteArray.data.toList

theorem siteCode_inj {s t : String} : siteCode s = siteCode t ↔ s = t := by
  refine ⟨fun same => ?_, fun same => same ▸ rfl⟩
  exact String.toByteArray_inj.mp (ByteArray.ext (Array.toList_inj.mp (byteCode_inj same)))

/-- A number for the index of a key. -/
def indexCode : Option ℕ → ℕ
  | none => 0
  | some i => i + 1

theorem indexCode_inj : ∀ {i j : Option ℕ}, indexCode i = indexCode j ↔ i = j
  | none, none => by simp [indexCode]
  | none, some _ => by simp [indexCode]
  | some _, none => by simp [indexCode]
  | some _, some _ => by simp [indexCode]

theorem Key.eq_iff_codes {k k' : Key} : k = k' ↔ k.level = k'.level ∧
    siteCode k.site = siteCode k'.site ∧ indexCode k.index = indexCode k'.index := by
  rw [siteCode_inj, indexCode_inj]
  cases k
  cases k'
  exact Key.mk.injEq .. ▸ Iff.rfl

end Codes

namespace OpTable

variable {β : Type}

/-- The list of `a` in an association list. -/
def find (a : ℕ) : List (ℕ × List β) → List β
  | [] => []
  | x :: t => bif Nat.beq x.1 a then x.2 else find a t

/-- `f` applied to the list of `a` in an association list. -/
def put (a : ℕ) (f : List β → List β) : List (ℕ × List β) → List (ℕ × List β)
  | [] => [(a, f [])]
  | x :: t => bif Nat.beq x.1 a then (x.1, f x.2) :: t else x :: put a f t

theorem cond_beq {γ : Type} (a b : ℕ) (x y : γ) :
    (bif Nat.beq a b then x else y) = if a = b then x else y := by
  by_cases same : a = b
  · rw [ite_eq_left same, same, Nat.beq_refl]
    rfl
  · have differ : Nat.beq a b = false := by
      rw [← Bool.not_eq_true, Nat.beq_eq]
      exact same
    rw [ite_eq_right same, differ]
    rfl

theorem find_put (a b : ℕ) (f : List β → List β) :
    ∀ t : List (ℕ × List β), find b (put a f t) = if a = b then f (find a t) else find b t
  | [] => by
      simp only [put, find, cond_beq]
  | x :: t => by
      simp only [put, cond_beq, find]
      by_cases here : x.1 = a
      · simp only [ite_eq_left here, find, cond_beq]
        by_cases same : a = b
        · rw [ite_eq_left (here.trans same), ite_eq_left same]
        · rw [ite_eq_right (fun h => same (here.symm.trans h)), ite_eq_right same,
            ite_eq_right (fun h => same (here.symm.trans h))]
      · simp only [ite_eq_right here, find, cond_beq, find_put a b f t]
        by_cases there : x.1 = b
        · rw [ite_eq_left there, ite_eq_left there,
            ite_eq_right (fun h => here (there.trans h.symm))]
        · rw [ite_eq_right there, ite_eq_right there]

end OpTable

/-- A write of a key: the index of the operation, its kind (`Op.kind`) and its count. -/
structure WriteEntry where
  at_ : ℕ
  kind : ℕ
  count : ℕ
deriving DecidableEq, Lean.ToExpr

/-- The end of a sum-check: the index of the operation, the key of the sum-check, its rounds, the
key of the point before and the site of its point. -/
structure EndEntry where
  at_ : ℕ
  level : ℕ
  site : ℕ
  index : ℕ
  rounds : ℕ
  before : Option (ℕ × ℕ × ℕ)
  point : ℕ
deriving DecidableEq, Lean.ToExpr

/-- The index of the operations of a script: for each level and site code the writes of its keys
with the codes of their indices, the ends of the sum-checks and the indices of the works. -/
structure OpTable where
  writes : List (ℕ × List (ℕ × List (ℕ × WriteEntry)))
  ends : List EndEntry
  works : List ℕ
deriving DecidableEq, Lean.ToExpr

/-- The kind of an operation: 1 for a squeeze of challenges, 2 for elements of `E`, 3 for a work, 4
for an integer and 0 for each other operation. -/
def Op.kind : Op → ℕ
  | .challenge .. => 1
  | .exts .. => 2
  | .work .. => 3
  | .integer _ => 4
  | _ => 0

/-- The count of an operation in an `WriteEntry`. -/
def Op.count : Op → ℕ
  | .challenge _ count | .exts _ count => count
  | _ => 0

/-- The write of `key` at an operation. -/
def entryAt (key : Key) (x : Op × ℕ) : Option WriteEntry :=
  if key ∈ x.1.writes then some ⟨x.2, x.1.kind, x.1.count⟩ else none

/-- The end of a sum-check at an operation. -/
def endAt (x : Op × ℕ) : Option EndEntry :=
  match x.1 with
  | .ended key rounds before => some ⟨x.2, key.level, siteCode key.site, indexCode key.index,
      rounds, before.key?.map fun k => (k.level, siteCode k.site, indexCode k.index),
      siteCode (key.site ++ ".point")⟩
  | _ => none

namespace OpTable

/-- The writes of a list of operations. -/
def writesOf (l : List (Op × ℕ)) : List (ℕ × List (ℕ × List (ℕ × WriteEntry))) :=
  l.foldr (fun x t => x.1.writes.foldr (fun k t => put k.level (put (siteCode k.site)
    ((indexCode k.index, ⟨x.2, x.1.kind, x.1.count⟩) :: ·)) t) t) []

/-- The index of the operations of a script. -/
def of (ops : List Op) : OpTable where
  writes := writesOf ops.zipIdx
  ends := ops.zipIdx.filterMap endAt
  works := (ops.zipIdx.filter fun x => Nat.beq x.1.kind 3).map (·.2)

/-- The entries of an index code between two indices. -/
def pick (i d c : ℕ) : List (ℕ × WriteEntry) → List WriteEntry
  | [] => []
  | x :: l => bif Nat.beq x.1 i && (Nat.ble d x.2.at_ && Nat.blt x.2.at_ c) then x.2 :: pick i d c l
      else pick i d c l

/-- The writes of the key with the codes `level`, `site` and `index` from the index `d` to the
index `c`. -/
def entriesAt (t : OpTable) (level site index d c : ℕ) : List WriteEntry :=
  pick index d c (find site (find level t.writes))

/-- The writes of `key` from the index `d` to the index `c`. -/
def entries (t : OpTable) (key : Key) (d c : ℕ) : List WriteEntry :=
  t.entriesAt key.level (siteCode key.site) (indexCode key.index) d c

/-- The end of the sum-check `key` is at the entry and from the index `d` to the index `c`. -/
def ended (key : Key) (d c : ℕ) (e : EndEntry) : Bool :=
  Nat.beq e.level key.level && (Nat.beq e.site (siteCode key.site) &&
    (Nat.beq e.index (indexCode key.index) && (Nat.ble d e.at_ && Nat.blt e.at_ c)))

/-- `drawnCount` of the writes of a key. -/
def drawn : List WriteEntry → Option ℕ
  | [] => some 0
  | e :: l => bif Nat.beq e.kind 1 then (drawn l).map (e.count + ·) else none

/-- `extsCount` of the writes of a key. -/
def sent : List WriteEntry → Option ℕ
  | [] => some 0
  | e :: l => bif Nat.beq e.kind 2 then (sent l).map (e.count + ·) else none

/-- `frees` of the operations from the index `d` to the index `c`. -/
def frees (t : OpTable) (d c : ℕ) (K R : List Key) : Bool :=
  (K.all fun k => (t.entries k d c).isEmpty) && R.all fun k => !t.ends.any (ended k d c)

/-- The shape of the sum-check `key` with `n` rounds of `d` elements and its end at `e`, in the
operations before the index `c` (`roundsShape`). -/
def shaped (t : OpTable) (c : ℕ) (key : Key) (n d e : ℕ) : Bool :=
  t.frees 0 e [] [key] &&
    (drawn (t.entries ⟨key.level, key.site ++ ".point", none⟩ 0 e) == some n &&
    (((List.range n).all fun r =>
      sent (t.entries ⟨key.level, key.site ++ ".round", some r⟩ 0 e) == some d) &&
    t.frees e c [⟨key.level, key.site ++ ".point", none⟩] []))

/-- `roundsAt` of the operations before the index `c`. -/
def rounds (t : OpTable) (c : ℕ) (key : Key) (n d : ℕ) : Bool :=
  t.ends.any fun e => ended key 0 c e && (Nat.beq e.rounds n && t.shaped c key n d e.at_)

/-- `endFits` at the end of a sum-check. -/
def endFits (t : OpTable) (e : EndEntry) : Bool :=
  match e.before with
  | none => true
  | some (level, site, index) =>
    match drawn (t.entriesAt level site index 0 e.at_),
      drawn (t.entriesAt e.level e.point 0 0 e.at_) with
    | some p, some q => 0 < p && p == min e.rounds q
    | _, _ => false

end OpTable

section Slices

variable {α : Type}

theorem take_zipIdx : ∀ (l : List α) (n c : ℕ),
    (l.zipIdx n).take c = (l.zipIdx n).filter fun x => decide (x.2 < n + c)
  | [], n, c => by simp
  | a :: l, n, 0 => by
      symm
      rw [List.take_zero, List.filter_eq_nil_iff]
      intro x inside
      have late := List.le_snd_of_mem_zipIdx inside
      simp only [decide_eq_true_eq]
      omega
  | a :: l, n, c + 1 => by
      rw [List.zipIdx_cons, List.take_succ_cons, List.filter_cons_of_pos (by simp),
        take_zipIdx l (n + 1) c]
      congr 2
      funext x
      congr 2
      omega

theorem drop_zipIdx : ∀ (l : List α) (n d : ℕ),
    (l.zipIdx n).drop d = (l.zipIdx n).filter fun x => decide (n + d ≤ x.2)
  | [], n, d => by simp
  | a :: l, n, 0 => by
      symm
      rw [List.drop_zero, List.filter_eq_self]
      intro x inside
      have late := List.le_snd_of_mem_zipIdx inside
      simp only [decide_eq_true_eq]
      omega
  | a :: l, n, d + 1 => by
      rw [List.zipIdx_cons, List.drop_succ_cons, List.filter_cons_of_neg (by simp),
        drop_zipIdx l (n + 1) d]
      congr 1
      funext x
      congr 2
      omega

/-- The operations of a script between two indices, by their indices. -/
theorem slice_zipIdx (l : List α) (d c : ℕ) :
    (l.zipIdx.take c).drop d = l.zipIdx.filter fun x => decide (d ≤ x.2) && decide (x.2 < c) := by
  rw [List.drop_take, drop_zipIdx, Nat.zero_add]
  have again : l.zipIdx.filter (fun x => decide (d ≤ x.2)) = (l.drop d).zipIdx d := by
    rw [show (fun x : α × ℕ => decide (d ≤ x.2)) = fun x => decide (0 + d ≤ x.2) by
      simp only [Nat.zero_add], ← drop_zipIdx]
    refine List.ext_getElem? fun i => ?_
    rw [List.getElem?_drop, List.getElem?_zipIdx, List.getElem?_zipIdx, List.getElem?_drop]
    simp
  rw [again, take_zipIdx, ← again, List.filter_filter]
  refine List.filter_congr fun x _ => ?_
  by_cases late : d ≤ x.2
  · simp only [late, decide_true, Bool.true_and, Bool.and_true, decide_eq_decide]
    omega
  · simp [late]

end Slices

section Writes

theorem isEndOf_iff {key : Key} {n : ℕ} {op : Op} :
    isEndOf key n op = true ↔ ∃ before, op = .ended key n before :=
  ⟨isEndOf_sound, fun ⟨_, same⟩ => by rw [same]; simp [isEndOf]⟩

theorem Op.writes_le (op : Op) : op.writes = [] ∨ ∃ k, op.writes = [k] := by
  cases op <;> first | exact Or.inl rfl | exact Or.inr ⟨_, rfl⟩

namespace OpTable

/-- The entries of `key` in the writes of a list of operations. -/
theorem find_writesOf (key : Key) (l : List (Op × ℕ)) :
    ((find (siteCode key.site) (find key.level (OpTable.writesOf l))).filter fun x =>
        decide (x.1 = indexCode key.index)).map (·.2) = l.filterMap (entryAt key) := by
  induction l with
  | nil => rfl
  | cons x l ih =>
      have whole : OpTable.writesOf (x :: l) = x.1.writes.foldr (fun k t => put k.level
          (put (siteCode k.site) ((indexCode k.index, ⟨x.2, x.1.kind, x.1.count⟩) :: ·)) t)
        (OpTable.writesOf l) := rfl
      rw [List.filterMap_cons, whole]
      obtain none_ | ⟨k, one⟩ := x.1.writes_le
      · rw [none_, show entryAt key x = none by unfold entryAt; rw [none_]; rfl]
        exact ih
      · rw [one, List.foldr_cons, List.foldr_nil, find_put]
        by_cases same : k = key
        · subst same
          rw [ite_eq_left rfl, find_put, ite_eq_left rfl, List.filter_cons_of_pos (by simp),
            List.map_cons, ih,
            show entryAt k x = some ⟨x.2, x.1.kind, x.1.count⟩ by
              unfold entryAt
              rw [one]
              exact ite_eq_left List.mem_cons_self]
        · rw [show entryAt key x = none by
            unfold entryAt
            rw [one]
            exact ite_eq_right fun inside => same (List.mem_singleton.mp inside).symm]
          by_cases level : k.level = key.level
          · rw [ite_eq_left level, find_put]
            by_cases site : siteCode k.site = siteCode key.site
            · rw [ite_eq_left site, List.filter_cons_of_neg, site, level]
              · exact ih
              · intro index
                exact same (Key.eq_iff_codes.mpr ⟨level, site, of_decide_eq_true index⟩)
            · rw [ite_eq_right site, level]
              exact ih
          · rw [ite_eq_right level]
            exact ih

theorem pick_eq (i d c : ℕ) : ∀ l : List (ℕ × WriteEntry), pick i d c l =
    ((l.filter fun x => decide (x.1 = i)).map (·.2)).filter fun e =>
      decide (d ≤ e.at_) && decide (e.at_ < c)
  | [] => rfl
  | x :: l => by
      have beq : Nat.beq x.1 i = decide (x.1 = i) := by
        rw [Bool.eq_iff_iff, Nat.beq_eq, decide_eq_true_eq]
      have ble : Nat.ble d x.2.at_ = decide (d ≤ x.2.at_) := by
        rw [Bool.eq_iff_iff, Nat.ble_eq, decide_eq_true_eq]
      have blt : Nat.blt x.2.at_ c = decide (x.2.at_ < c) := by
        rw [Bool.eq_iff_iff, Nat.blt_eq, decide_eq_true_eq]
      rw [pick, pick_eq i d c l, beq, ble, blt]
      by_cases here : x.1 = i
      · by_cases inside : d ≤ x.2.at_ ∧ x.2.at_ < c
        · simp [here, inside.1, inside.2]
        · by_cases late : d ≤ x.2.at_
          · have early : ¬x.2.at_ < c := fun h => inside ⟨late, h⟩
            simp [here, late, early]
          · simp [here, late]
      · simp [here]

/-- The entries of a script between two indices are the writes of the key there. -/
theorem entries_of (ops : List Op) (key : Key) (d c : ℕ) :
    (of ops).entries key d c = ((ops.zipIdx.take c).drop d).filterMap (entryAt key) := by
  unfold entries entriesAt of
  rw [pick_eq, find_writesOf, slice_zipIdx, List.filter_filterMap, List.filterMap_filter]
  refine List.filterMap_congr fun x _ => ?_
  unfold entryAt
  split
  · simp only [Option.filter]
  · simp

theorem ended_eq (key : Key) (d c : ℕ) (e : EndEntry) : ended key d c e =
    (decide (e.level = key.level ∧ e.site = siteCode key.site ∧ e.index = indexCode key.index) &&
      (decide (d ≤ e.at_) && decide (e.at_ < c))) := by
  rw [Bool.eq_iff_iff]
  simp only [ended, Bool.and_eq_true, Nat.beq_eq, Nat.ble_eq, Nat.blt_eq, decide_eq_true_eq,
    and_assoc]

/-- The end of a sum-check of the script is in the table. -/
theorem mem_ends {ops : List Op} {e : EndEntry} : e ∈ (of ops).ends ↔ ∃ key rounds before,
    ops[e.at_]? = some (.ended key rounds before) ∧
      endAt (.ended key rounds before, e.at_) = some e := by
  show e ∈ ops.zipIdx.filterMap endAt ↔ _
  rw [List.mem_filterMap]
  constructor
  · rintro ⟨⟨op, j⟩, inside, at_⟩
    have place := List.mem_zipIdx_iff_getElem?.mp inside
    cases op with
    | ended key rounds before =>
        have same := at_
        simp only [endAt, Option.some.injEq] at same
        subst same
        exact ⟨key, rounds, before, place, rfl⟩
    | _ => cases at_
  · rintro ⟨key, rounds, before, place, at_⟩
    exact ⟨(.ended key rounds before, e.at_), List.mem_zipIdx_iff_getElem?.mpr place, at_⟩

/-- An end of `key` between two indices is an entry of the table. -/
theorem any_ended (ops : List Op) (key : Key) (d c : ℕ) :
    (of ops).ends.any (ended key d c) =
      ((ops.zipIdx.take c).drop d).any fun x => decide (key ∈ x.1.ends) := by
  rw [Bool.eq_iff_iff, List.any_eq_true, List.any_eq_true, slice_zipIdx]
  constructor
  · rintro ⟨e, inside, hit⟩
    obtain ⟨k, rounds, before, place, at_⟩ := mem_ends.mp inside
    rw [ended_eq, Bool.and_eq_true, Bool.and_eq_true] at hit
    obtain ⟨named, late, early⟩ := hit
    simp only [endAt, Option.some.injEq] at at_
    have named := of_decide_eq_true named
    rw [← at_] at named
    have same : k = key := Key.eq_iff_codes.mpr named
    refine ⟨(.ended k rounds before, e.at_), List.mem_filter.mpr
      ⟨List.mem_zipIdx_iff_getElem?.mpr place, ?_⟩, decide_eq_true ?_⟩
    · rw [Bool.and_eq_true]
      exact ⟨late, early⟩
    · rw [← same]
      exact List.mem_cons_self
  · rintro ⟨⟨op, j⟩, inside, hit⟩
    obtain ⟨inside, between⟩ := List.mem_filter.mp inside
    have place := List.mem_zipIdx_iff_getElem?.mp inside
    have hit := of_decide_eq_true hit
    cases op with
    | ended k rounds before =>
        have same : key = k := List.mem_singleton.mp hit
        subst same
        refine ⟨⟨j, key.level, siteCode key.site, indexCode key.index, rounds, _, _⟩,
          mem_ends.mpr ⟨key, rounds, before, place, rfl⟩, ?_⟩
        rw [ended_eq, Bool.and_eq_true]
        exact ⟨decide_eq_true ⟨rfl, rfl, rfl⟩, between⟩
    | _ => cases hit

/-- `frees` of the operations of a script between two indices is a check of its table. -/
theorem frees_table (ops : List Op) (d c : ℕ) (K R : List Key) :
    Replay.frees ((ops.zipIdx.take c).drop d) K R = (of ops).frees d c K R := by
  unfold Replay.frees frees
  simp only [any_ended, entries_of]
  rw [Bool.eq_iff_iff, decide_eq_true_eq, Bool.and_eq_true, List.all_eq_true, List.all_eq_true]
  constructor
  · intro free
    refine ⟨fun k inside => ?_, fun k inside => ?_⟩
    · rw [List.isEmpty_iff, List.filterMap_eq_nil_iff]
      intro x listed
      exact ite_eq_right fun writes => (free x listed).1 k writes inside
    · rw [Bool.not_eq_true', List.any_eq_false]
      intro x listed ends
      exact (free x listed).2 k (of_decide_eq_true ends) inside
  · rintro ⟨free, endless⟩ x listed
    refine ⟨fun k writes inside => ?_, fun k ends inside => ?_⟩
    · have none_ := List.filterMap_eq_nil_iff.mp (List.isEmpty_iff.mp (free k inside)) x listed
      unfold entryAt at none_
      rw [ite_eq_left writes] at none_
      cases none_
    · have none_ := List.any_eq_false.mp (Bool.not_eq_true' _ ▸ endless k inside) x listed
      exact none_ (decide_eq_true ends)

theorem frees_take_table (ops : List Op) (c : ℕ) (K R : List Key) :
    Replay.frees (ops.zipIdx.take c) K R = (of ops).frees 0 c K R :=
  frees_table ops 0 c K R

theorem drawsInto_eq (key : Key) (op : Op) : op.drawsInto key =
    if key ∈ op.writes then (if op.kind = 1 then some op.count else none) else some 0 := by
  cases op with
  | challenge k n =>
      simp only [Op.drawsInto, Op.writes, Op.kind, Op.count, List.mem_singleton, ite_true]
      exact if_congr ⟨Eq.symm, Eq.symm⟩ rfl rfl
  | _ => exact if_congr Iff.rfl rfl rfl

theorem extsInto_eq (key : Key) (op : Op) : op.extsInto key =
    if key ∈ op.writes then (if op.kind = 2 then some op.count else none) else some 0 := by
  cases op with
  | exts k n =>
      simp only [Op.extsInto, Op.writes, Op.kind, Op.count, List.mem_singleton, ite_true]
      exact if_congr ⟨Eq.symm, Eq.symm⟩ rfl rfl
  | _ => exact if_congr Iff.rfl rfl rfl

theorem bind_zero (o : Option ℕ) : ((some 0).bind fun c => o.map (c + ·)) = o := by
  cases o <;> simp

theorem drawnCount_entries (key : Key) : ∀ l : List (Op × ℕ),
    drawnCount key l = drawn (l.filterMap (entryAt key))
  | [] => rfl
  | x :: l => by
      rw [drawnCount, drawnCount_entries key l, drawsInto_eq, List.filterMap_cons]
      unfold entryAt
      by_cases inside : key ∈ x.1.writes
      · rw [ite_eq_left inside, ite_eq_left inside, drawn, cond_beq]
        by_cases kind : x.1.kind = 1
        · rw [ite_eq_left kind, ite_eq_left kind]
          rfl
        · rw [ite_eq_right kind, ite_eq_right kind]
          rfl
      · rw [ite_eq_right inside, ite_eq_right inside, bind_zero]

theorem extsCount_entries (key : Key) : ∀ l : List (Op × ℕ),
    extsCount key l = sent (l.filterMap (entryAt key))
  | [] => rfl
  | x :: l => by
      rw [extsCount, extsCount_entries key l, extsInto_eq, List.filterMap_cons]
      unfold entryAt
      by_cases inside : key ∈ x.1.writes
      · rw [ite_eq_left inside, ite_eq_left inside, sent, cond_beq]
        by_cases kind : x.1.kind = 2
        · rw [ite_eq_left kind, ite_eq_left kind]
          rfl
        · rw [ite_eq_right kind, ite_eq_right kind]
          rfl
      · rw [ite_eq_right inside, ite_eq_right inside, bind_zero]

/-- `drawnCount` of the operations of a script before an index is a count of its table. -/
theorem drawnCount_table (ops : List Op) (key : Key) (c : ℕ) :
    drawnCount key (ops.zipIdx.take c) = drawn ((of ops).entries key 0 c) := by
  rw [entries_of, List.drop_zero, drawnCount_entries]

/-- `extsCount` of the operations of a script before an index is a count of its table. -/
theorem extsCount_table (ops : List Op) (key : Key) (c : ℕ) :
    extsCount key (ops.zipIdx.take c) = sent ((of ops).entries key 0 c) := by
  rw [entries_of, List.drop_zero, extsCount_entries]

/-- `roundsShape` of the operations of a script before the index `c`. -/
theorem roundsShape_table (ops : List Op) {c : ℕ} (key : Key) (n d : ℕ) {e : ℕ} (inside : e < c) :
    roundsShape (ops.zipIdx.take c) key n d e =
      ((ops[e]?.any fun op => isEndOf key n op) && (of ops).shaped c key n d e) := by
  unfold roundsShape shaped
  rw [List.take_take, Nat.min_eq_left (Nat.le_of_lt inside), frees_take_table, frees_table,
    drawnCount_table]
  simp only [extsCount_table, Bool.and_assoc]
  congr 1
  rw [List.getElem?_take, ite_eq_left inside, List.getElem?_zipIdx, Option.any_map]

/-- `roundsAt` of the operations of a script before the index `c` is a check of its table. -/
theorem roundsAt_table (ops : List Op) (c : ℕ) (key : Key) (n d : ℕ) :
    roundsAt (ops.zipIdx.take c) key n d = (of ops).rounds c key n d := by
  rw [Bool.eq_iff_iff]
  unfold roundsAt rounds
  rw [Option.any_eq_true, List.any_eq_true]
  constructor
  · rintro ⟨e, found, shape⟩
    obtain ⟨inside, hit, -⟩ := List.findIdx?_eq_some_iff_getElem.mp found
    have below : e < c := by
      have le := List.length_take_le c ops.zipIdx
      omega
    rw [roundsShape_table ops key n d below, Bool.and_eq_true, Option.any_eq_true] at shape
    obtain ⟨⟨op, at_, isEnd⟩, shape⟩ := shape
    obtain ⟨before, rfl⟩ := isEndOf_iff.mp isEnd
    refine ⟨⟨e, key.level, siteCode key.site, indexCode key.index, n, _, _⟩,
      mem_ends.mpr ⟨key, n, before, at_, rfl⟩, ?_⟩
    rw [ended_eq]
    simpa only [Bool.and_eq_true, decide_eq_true_eq, Nat.beq_eq, and_self, true_and, and_true,
      Nat.zero_le] using And.intro below shape
  · rintro ⟨e, inside, hit⟩
    obtain ⟨k, n', before, place, at_⟩ := mem_ends.mp inside
    rw [ended_eq] at hit
    simp only [Bool.and_eq_true, decide_eq_true_eq, Nat.beq_eq] at hit
    obtain ⟨⟨named, -, below⟩, count, shape⟩ := hit
    simp only [endAt, Option.some.injEq] at at_
    rw [← at_] at named count
    obtain rfl : k = key := Key.eq_iff_codes.mpr named
    obtain rfl : n' = n := count
    refine ⟨e.at_, ?_, ?_⟩
    · rw [List.findIdx?_eq_some_iff_getElem]
      have long : e.at_ < (ops.zipIdx.take c).length := by
        have short := (List.getElem?_eq_some_iff.mp place).1
        rw [List.length_take, List.length_zipIdx]
        omega
      have here : (ops.zipIdx.take c)[e.at_]? = some (.ended k n' before, e.at_) := by
        rw [List.getElem?_take, ite_eq_left below, List.getElem?_zipIdx, place]
        simp
      refine ⟨long, ?_, fun j early => ?_⟩
      · have same := (List.getElem?_eq_some_iff.mp here).2
        rw [same]
        simp [isEndOf]
      · have free := (Bool.and_eq_true_iff.mp shape).1
        rw [← frees_take_table] at free
        unfold Replay.frees at free
        have quiet := of_decide_eq_true free (ops.zipIdx.take c)[j] ?_
        · intro ends
          obtain ⟨b, same⟩ := isEndOf_iff.mp ends
          exact quiet.2 k (by rw [same]; exact List.mem_cons_self) List.mem_cons_self
        · rw [List.getElem_take]
          exact List.mem_take_iff_getElem.mpr ⟨j, by
            have short := (List.getElem?_eq_some_iff.mp place).1
            rw [List.length_zipIdx]
            omega, rfl⟩
    · rw [roundsShape_table ops k n' d below, Bool.and_eq_true, Option.any_eq_true]
      exact ⟨⟨_, place, isEndOf_iff.mpr ⟨before, rfl⟩⟩, shape⟩

/-- `endsFit` of a script is a check of the ends of its table. -/
theorem endsFit_table (ops : List Op) :
    endsFit ops.zipIdx = (of ops).ends.all (of ops).endFits := by
  have drawnAt : ∀ (k : Key) (c : ℕ), drawnCount k (ops.zipIdx.take c) =
      drawn ((of ops).entriesAt k.level (siteCode k.site) (indexCode k.index) 0 c) :=
    fun k c => drawnCount_table ops k c
  have fits : ∀ (key : Key) (n : ℕ) (before : Before) (j : ℕ),
      Replay.endFits (ops.zipIdx.take j) (.ended key n before) = (of ops).endFits
        ⟨j, key.level, siteCode key.site, indexCode key.index, n,
          before.key?.map fun k => (k.level, siteCode k.site, indexCode k.index),
          siteCode (key.site ++ ".point")⟩ := by
    intro key n before j
    unfold Replay.endFits OpTable.endFits
    simp only [drawnAt]
    cases before.key? <;> rfl
  rw [Bool.eq_iff_iff]
  unfold endsFit
  rw [List.all_eq_true, List.all_eq_true]
  constructor
  · intro each e inside
    obtain ⟨key, n, before, place, at_⟩ := mem_ends.mp inside
    have here : ops.zipIdx[e.at_]? = some (.ended key n before, e.at_) := by
      rw [List.getElem?_zipIdx, place]
      simp
    have long := (List.getElem?_eq_some_iff.mp here).1
    have checked := each e.at_ (List.mem_range.mpr long)
    rw [here, Option.map_some, Option.getD_some, fits] at checked
    simp only [endAt, Option.some.injEq] at at_
    rw [at_] at checked
    exact checked
  · intro each j inside
    cases found : ops.zipIdx[j]? with
    | none => rfl
    | some x =>
        obtain ⟨op, i⟩ := x
        have place := found
        rw [List.getElem?_zipIdx] at place
        obtain ⟨op', there, same⟩ := Option.map_eq_some_iff.mp place
        simp only [Nat.zero_add, Prod.mk.injEq] at same
        obtain ⟨rfl, rfl⟩ := same
        rw [Option.map_some, Option.getD_some]
        cases op' with
        | ended key n before =>
            show Replay.endFits (ops.zipIdx.take j) (.ended key n before) = true
            rw [fits]
            exact each _ (mem_ends.mpr ⟨key, n, before, there, rfl⟩)
        | _ => rfl

end OpTable

end Writes

section Shapes

/-- `foldShapeAt` of the operations `pre` before the index `c` of a script with the table `t`. -/
def foldShapePass (t : OpTable) (pre : List (Op × ℕ)) (c level : ℕ) (F : Fold) : Bool :=
  match pre.findIdx? (fun x => isRangeCheck level F x.1),
    pre.findIdx? (fun x => isFusedClaim level F x.1),
    pre.findIdx? (fun x => isPlainEnd ⟨level, "fused", none⟩ F.vars x.1) with
  | some r, some a, some e => Nat.blt r a && (Nat.blt a e && (
      t.frees r c (rangeKeys level F) (rangeRounds level F) && (
      t.frees a c (stage2Keys level) [] && (
      t.frees 0 a [⟨level, "fused.claim", none⟩] [] && (
      t.frees (a + 1) c [⟨level, "fused.claim", none⟩] [] && (
      t.frees 0 e [⟨level, "fused.output", none⟩] [⟨level, "fused", none⟩] && (
      t.frees (e + 1) c [⟨level, "fused.point", none⟩, ⟨level, "fused.output", none⟩] [] &&
      OpTable.drawn (t.entries ⟨level, "fused.point", none⟩ 0 e) == some F.vars)))))))
  | _, _, _ => false

theorem findIdx?_any {α : Type} {p : α → Bool} {l : List α} {i : ℕ}
    (found : l.findIdx? p = some i) : i < l.length ∧ l[i]?.any p = true := by
  obtain ⟨inside, hit, -⟩ := List.findIdx?_eq_some_iff_getElem.mp found
  refine ⟨inside, ?_⟩
  rw [List.getElem?_eq_getElem inside]
  exact hit

theorem foldShapeAt_table {ops : List Op} {c level : ℕ} {F : Fold}
    (checked : foldShapePass (.of ops) (ops.zipIdx.take c) c level F = true) :
    foldShapeAt (ops.zipIdx.take c) level F = true := by
  unfold foldShapePass at checked
  unfold foldShapeAt
  split at checked
  · rename_i r a e range claim fused
    rw [range, claim, fused]
    obtain ⟨_, atRange⟩ := findIdx?_any range
    obtain ⟨_, atClaim⟩ := findIdx?_any claim
    obtain ⟨inside, atFused⟩ := findIdx?_any fused
    have below : e ≤ c := by
      have le := List.length_take_le c ops.zipIdx
      omega
    simp only [Bool.and_eq_true, Nat.blt_eq] at checked
    obtain ⟨lt, lt', f₁, f₂, f₃, f₄, f₅, f₆, count⟩ := checked
    show foldShape (ops.zipIdx.take c) level F r a e = true
    unfold foldShape
    rw [atRange, atClaim, atFused, List.take_take, List.take_take,
      Nat.min_eq_left (show a ≤ c by omega), Nat.min_eq_left below]
    simp only [OpTable.frees_table, OpTable.frees_take_table, OpTable.drawnCount_table,
      Bool.and_eq_true, decide_eq_true_eq]
    exact ⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨lt, lt'⟩, trivial⟩, trivial⟩, trivial⟩, f₁⟩, f₂⟩, f₃⟩, f₄⟩, f₅⟩, f₆⟩, count⟩
  · cases checked

/-- `rangeShape` of the operations before the index `c` of a script with the table `t`. -/
def rangeShapePass (t : OpTable) (c level : ℕ) (F : Fold) : Bool :=
  OpTable.drawn (t.entries ⟨level, "tau0", none⟩ 0 c) == some F.vars && (
    (((productStages F.logBasis).map (·.1)).zipIdx.all fun x =>
      t.rounds c ⟨level, s!"range.{x.2}", none⟩ F.vars x.1) &&
    if F.euclidean then
      t.rounds c ⟨level, "norm.sumcheck", none⟩ F.vars (leafDegree F.logBasis + 1)
    else t.rounds c ⟨level, "range.leaf", none⟩ F.vars (leafDegree F.logBasis))

theorem rangeShape_table (ops : List Op) (c level : ℕ) (F : Fold) :
    rangeShape (ops.zipIdx.take c) level F = rangeShapePass (.of ops) c level F := by
  simp only [rangeShape, rangeShapePass, OpTable.drawnCount_table, OpTable.roundsAt_table,
    Bool.and_assoc]

/-- `gameShape` of the operations before the index `c` of a script with the table `t`. -/
def gameShapePass (t : OpTable) (c level : ℕ) (F : Fold) : Bool :=
  rangeShapePass t c level F && (
    OpTable.drawn (t.entries ⟨level, "tau1", none⟩ 0 c) == some F.batch && (
    t.rounds c ⟨level, "fused", none⟩ F.vars 3 &&
    (!F.euclidean ||
      OpTable.sent (t.entries ⟨level, "norm.virtual_evaluations", none⟩ 0 c) == some 1)))

theorem gameShape_table {ops : List Op} {c level : ℕ} {F : Fold}
    (checked : gameShapePass (.of ops) c level F = true) :
    gameShape (ops.zipIdx.take c) level F = true := by
  unfold gameShapePass at checked
  rw [← rangeShape_table, Bool.and_eq_true, Bool.and_eq_true, Bool.and_eq_true] at checked
  obtain ⟨range, batch, fused, virtual⟩ := checked
  unfold rangeShape at range
  simp only [Bool.and_eq_true] at range
  obtain ⟨⟨vars, stages⟩, last⟩ := range
  simp only [gameShape, OpTable.drawnCount_table ops ⟨level, "tau1", none⟩, batch, vars, stages,
    OpTable.roundsAt_table ops c ⟨level, "fused", none⟩, fused, Bool.true_and]
  by_cases route : F.euclidean = true
  · rw [ite_eq_left route] at last ⊢
    rw [last, OpTable.extsCount_table]
    simpa [route] using virtual
  · rw [ite_eq_right route] at last ⊢
    exact last

/-- `offloadShapeAt` of the operations `pre` before the index `c` of a script with the table `t`. -/
def offloadShapePass (t : OpTable) (pre : List (Op × ℕ)) (c level : ℕ) (F : Fold)
    (plan : SetupPlan) : Bool :=
  foldShapePass t pre c level F && (!F.euclidean &&
    match pre.findIdx? (fun x => isSetupClaim level x.1),
      pre.findIdx? (fun x => isStage3End level plan x.1) with
    | some b, some s => t.frees 0 b [⟨level, "stage3.claim", none⟩] [] && (
        t.frees (b + 1) c [⟨level, "stage3.claim", none⟩] [] && (
        t.frees b c [⟨level, "stage3.setup_claim", none⟩] [] &&
        t.frees s c (stage3Keys level) [⟨level, "stage3", none⟩]))
    | _, _ => false)

theorem offloadShapeAt_table {ops : List Op} {c level : ℕ} {F : Fold} {plan : SetupPlan}
    (checked : offloadShapePass (.of ops) (ops.zipIdx.take c) c level F plan = true) :
    offloadShapeAt (ops.zipIdx.take c) level F plan = true := by
  unfold offloadShapePass at checked
  rw [Bool.and_eq_true, Bool.and_eq_true] at checked
  obtain ⟨fold, route, rest⟩ := checked
  have shape := foldShapeAt_table fold
  unfold foldShapeAt at shape
  unfold offloadShapeAt
  split at shape
  · rename_i r a e range claim fused
    split at rest
    · rename_i b s setup last
      rw [range, claim, fused, setup, last]
      obtain ⟨inside, atSetup⟩ := findIdx?_any setup
      obtain ⟨_, atLast⟩ := findIdx?_any last
      have below : b ≤ c := by
        have le := List.length_take_le c ops.zipIdx
        omega
      simp only [Bool.and_eq_true] at rest
      obtain ⟨f₁, f₂, f₃, f₄⟩ := rest
      show offloadShape (ops.zipIdx.take c) level F plan r a e b s = true
      unfold offloadShape
      rw [shape, atSetup, atLast, List.take_take, Nat.min_eq_left below]
      simp only [OpTable.frees_table, OpTable.frees_take_table, Bool.and_eq_true]
      exact ⟨⟨⟨⟨⟨⟨⟨trivial, route⟩, trivial⟩, trivial⟩, f₁⟩, f₂⟩, f₃⟩, f₄⟩
    · cases rest
  · cases shape

/-- `tensorShapeAt` of a script with the operations `l` and the table `t`. -/
def tensorShapePass (t : OpTable) (l : List (Op × ℕ)) (level count : ℕ) : Bool :=
  match l.findIdx? (fun x => isTensorEnd level count x.1) with
  | some c => t.rounds c ⟨level, "tensor.sumcheck", none⟩ count 2
  | none => false

theorem tensorShapeAt_table (ops : List Op) (level count : ℕ) :
    tensorShapeAt ops.zipIdx level count = tensorShapePass (.of ops) ops.zipIdx level count := by
  unfold tensorShapeAt tensorShapePass
  cases ops.zipIdx.findIdx? fun x => isTensorEnd level count x.1 with
  | none => rfl
  | some c => exact OpTable.roundsAt_table ..

/-- `rangeShapeAt` of a script with the operations `l` and the table `t`. -/
def lastRangePass (t : OpTable) (l : List (Op × ℕ)) (level : ℕ) (F : Fold) : Bool :=
  match l.findIdx? (fun x => isRangeCheck level F x.1) with
  | some c => rangeShapePass t c level F
  | none => false

theorem rangeShapeAt_table (ops : List Op) (level : ℕ) (F : Fold) :
    rangeShapeAt ops.zipIdx level F = lastRangePass (.of ops) ops.zipIdx level F := by
  unfold rangeShapeAt lastRangePass
  cases ops.zipIdx.findIdx? fun x => isRangeCheck level F x.1 with
  | none => rfl
  | some c => exact rangeShape_table ..

/-- `levelShaped` of a layout whose skeleton has the table `t`, with the `fused.end` of the level at
the index `c`. -/
def levelShapedPass (t : OpTable) (L : Layout) (ℓ c : ℕ) : Bool :=
  match L.folds[ℓ]? with
  | none => false
  | some F =>
      Nat.beq (fusedIndex L ℓ) c && (
      foldShapePass t ((skeleton L).zipIdx.take c) c ℓ F && (
      gameShapePass t c ℓ F && (
      drawnShape ((skeleton L).zipIdx.take c) ℓ F.groups && (
      lastRangePass t (skeleton L).zipIdx ℓ F && (
      (match F.trace with
        | some (n, _) => tensorShapePass t (skeleton L).zipIdx ℓ n
        | none => true) &&
      match F.stage3, F.setup with
      | some ν, some plan =>
          offloadShapePass t ((skeleton L).zipIdx.take c) c ℓ F plan &&
            t.rounds c ⟨ℓ, "stage3", none⟩ ν 2
      | _, _ => true)))))

theorem levelShaped_table {t : OpTable} {L : Layout} {ℓ : ℕ} (c : ℕ)
    (table : OpTable.of (skeleton L) = t) (checked : levelShapedPass t L ℓ c = true) :
    levelShaped L ℓ = true := by
  subst table
  unfold levelShapedPass at checked
  unfold levelShaped
  split at checked
  · cases checked
  · rename_i F fold
    rw [fold]
    simp only [Bool.and_eq_true, Nat.beq_eq] at checked
    obtain ⟨at_, shape, game, drawn, range, tensor, offload⟩ := checked
    simp only [Bool.and_eq_true, at_]
    refine ⟨⟨⟨⟨⟨foldShapeAt_table shape, gameShape_table game⟩, drawn⟩,
      (rangeShapeAt_table _ _ _).trans range⟩, ?_⟩, ?_⟩
    · split
      · rename_i n d trace
        rw [trace] at tensor
        exact (tensorShapeAt_table _ _ _).trans tensor
      · rfl
    · split
      · rename_i ν plan stage setup
        rw [stage, setup] at offload
        simp only [Bool.and_eq_true] at offload
        rw [offloadShapeAt_table offload.1, OpTable.roundsAt_table, offload.2]
        rfl
      · rfl

end Shapes

end NightstreamFPrime.Spec.Compression.Akita.Replay
