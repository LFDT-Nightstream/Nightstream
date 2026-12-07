import ProtogaLattice.Implementation.Transcript.Hash.Poseidon2
import ProtogaLattice.Foundations.Ring.Rq.Native
import Mathlib.Tactic.Ring
import Mathlib.Data.List.GetD
import Mathlib.Tactic.IntervalCases

/-!
# Poseidon2 over `2^64 − 59` on machine words

Lean stores a natural number of `2^63` or more as a big integer, so `Poseidon2.permute` over v1's
field allocates for most of its sums and products: `leanprof sample` on DR-008's sponge put 79% of
its time in `Fin.add` and `Fin.mul` and the GMP routines under them (DR-018, Phase 6b). This module
computes the same permutation on `UInt64`, and `permute_eq_permuteFast` (`@[csimp]`) makes compiled
code use it for v1's prime and width. Nothing a theorem states changes: `permute` keeps its
definition, and the replacement is proved equal to it.

* The arithmetic is `Foundations.Ring.Rq.Native`'s: `addmod` and `mulmod` modulo `P = 2^64 − 59`, on canonical
  words (`addmod_toNat`, `mulmod_toNat`).
* `pow`, `m4`, `sum`, `external`, `internal`, `round`, `permute`: `Poseidon2`'s on lists of words,
  with these operations. Each commutes with the map from `Fin P` to words (`permute_map`).
* `W16`, `external16`, `internal16`, `round16`, `permute16`: the same steps on 16 words held in one
  structure, whose fields Lean stores unboxed, so a round allocates one object. Each is the list
  step on the state's list (`permute16_toList`). The round constants and the diagonal are words
  computed once for v1 (`tablesOf_eq`).
* `permuteFast`: `permute16` when the modulus is `P` and the state has 16 elements, as v1's
  does, and `permute` otherwise.
-/

namespace ProtogaLattice.Exec.Poseidon2.Fast

instance : NeZero Native.P := ⟨by decide⟩

/-! ## The permutation on words -/

/-- An element's value as a word. -/
def toWord {q : Nat} (x : Fin q) : UInt64 :=
  x.val.toUInt64

/-- A word's residue modulo `q`. -/
def ofWord (q : Nat) [NeZero q] (w : UInt64) : Fin q :=
  Fin.ofNat q w.toNat

/-- A natural number's residue modulo `p`, as a word. The round constants are already below `p`,
so the comparison spares a big-integer remainder. -/
def cw (c : Nat) : UInt64 :=
  if c < Native.P then c.toUInt64 else (c % Native.P).toUInt64

/-- `x^n` by squaring, as `Poseidon2.pow`. -/
def pow (x : UInt64) : Nat → UInt64
  | 0 => 1
  | n + 1 =>
    let y := pow (Native.mulmod x x) ((n + 1) / 2)
    if (n + 1) % 2 = 0 then y else Native.mulmod y x
termination_by n => n
decreasing_by omega

/-- `Poseidon2.m4`. -/
def m4 : List UInt64 → List UInt64
  | [x0, x1, x2, x3] =>
    [Native.addmod (Native.addmod (Native.addmod (Native.mulmod 2 x0) (Native.mulmod 3 x1)) x2) x3, Native.addmod (Native.addmod (Native.addmod x0 (Native.mulmod 2 x1)) (Native.mulmod 3 x2)) x3,
      Native.addmod (Native.addmod (Native.addmod x0 x1) (Native.mulmod 2 x2)) (Native.mulmod 3 x3), Native.addmod (Native.addmod (Native.addmod (Native.mulmod 3 x0) x1) x2) (Native.mulmod 2 x3)]
  | other => other

/-- `Poseidon2.sum`. -/
def sum (xs : List UInt64) : UInt64 :=
  xs.foldl Native.addmod 0

/-- `Poseidon2.external`. -/
def external (s : List UInt64) : List UInt64 :=
  let blocks := (List.range (s.length / 4)).map fun b => m4 ((s.drop (4 * b)).take 4)
  let sums := (List.range 4).map fun i => sum (blocks.map fun blk => blk.getD i 0)
  blocks.flatMap fun blk => (List.range 4).map fun i => Native.addmod (blk.getD i 0) (sums.getD i 0)

/-- `Poseidon2.internal`. -/
def internal (diagonal : List Nat) (s : List UInt64) : List UInt64 :=
  let total := sum s
  (List.range s.length).map fun i => Native.addmod total (Native.mulmod (cw (diagonal.getD i 0)) (s.getD i 0))

/-- `Poseidon2.round`. -/
def round (P : Params) (r : Nat) (s : List UInt64) : List UInt64 :=
  let consts := P.roundConstants.getD r []
  if r < P.fullRounds / 2 ∨ P.fullRounds / 2 + P.partialRounds ≤ r then
    external ((List.range s.length).map fun i =>
      pow (Native.addmod (s.getD i 0) (cw (consts.getD i 0))) P.alpha)
  else
    internal P.diagonal ((List.range s.length).map fun i =>
      if i = 0 then pow (Native.addmod (s.getD 0 0) (cw (consts.getD 0 0))) P.alpha else s.getD i 0)

/-- `Poseidon2.permute`. -/
def permute (P : Params) (s : List UInt64) : List UInt64 :=
  (List.range (P.fullRounds + P.partialRounds)).foldl (fun s r => round P r s) (external s)

/-! ## The word map commutes with each step -/

theorem toNat_toWord (x : Fin Native.P) : (toWord x).toNat = x.val := by
  have := x.isLt
  unfold toWord Native.P at *
  simp only [Nat.toUInt64_eq, UInt64.toNat_ofNat']
  omega

theorem toWord_add (x y : Fin Native.P) : toWord (x + y) = Native.addmod (toWord x) (toWord y) := by
  apply UInt64.toNat_inj.mp
  rw [Native.addmod_toNat _ _ (by rw [toNat_toWord]; exact x.isLt) (by rw [toNat_toWord]; exact y.isLt),
    toNat_toWord, toNat_toWord, toNat_toWord, Fin.val_add]

theorem toWord_mul (x y : Fin Native.P) : toWord (x * y) = Native.mulmod (toWord x) (toWord y) := by
  apply UInt64.toNat_inj.mp
  rw [Native.mulmod_toNat, toNat_toWord, toNat_toWord, toNat_toWord, Fin.val_mul]

theorem toWord_ofNat (c : Nat) : toWord (Fin.ofNat Native.P c) = cw c := by
  unfold cw
  split_ifs with h
  · show (Fin.ofNat Native.P c).val.toUInt64 = c.toUInt64
    rw [Fin.val_ofNat, Nat.mod_eq_of_lt h]
  · rfl

theorem cw_zero : cw 0 = 0 := rfl

theorem getD_map_cw (l : List Nat) (i : Nat) : (l.map cw).getD i 0 = cw (l.getD i 0) := by
  rw [← cw_zero, List.getD_map]

theorem toWord_zero : toWord (0 : Fin Native.P) = 0 := rfl

theorem toWord_two : toWord (2 : Fin Native.P) = 2 := rfl

theorem toWord_three : toWord (3 : Fin Native.P) = 3 := rfl

theorem ofWord_toWord {q : Nat} [NeZero q] (hq : q = Native.P) (x : Fin q) : ofWord q (toWord x) = x := by
  subst hq
  apply Fin.ext
  rw [ofWord, Fin.val_ofNat, toNat_toWord, Nat.mod_eq_of_lt x.isLt]

theorem pow_toWord (n : Nat) : ∀ x : Fin Native.P, toWord (Poseidon2.pow x n) = pow (toWord x) n := by
  induction n using Nat.strong_induction_on with
  | _ n ih =>
    intro x
    cases n with
    | zero => rw [Poseidon2.pow, pow]; rfl
    | succ n =>
      rw [Poseidon2.pow, pow]
      have h := ih ((n + 1) / 2) (by omega) (x * x)
      rw [toWord_mul] at h
      split_ifs
      · exact h
      · rw [toWord_mul, h]

theorem m4_map (l : List (Fin Native.P)) : (Poseidon2.m4 l).map toWord = m4 (l.map toWord) := by
  match l with
  | [x0, x1, x2, x3] =>
    simp only [Poseidon2.m4, m4, List.map_cons, List.map_nil, toWord_add, toWord_mul, toWord_two,
      toWord_three]
  | [] => rfl
  | [_] => rfl
  | [_, _] => rfl
  | [_, _, _] => rfl
  | _ :: _ :: _ :: _ :: _ :: _ => rfl

theorem sum_map (l : List (Fin Native.P)) : toWord (Poseidon2.sum l) = sum (l.map toWord) := by
  unfold Poseidon2.sum sum
  suffices ∀ acc, toWord (l.foldl (· + ·) acc) = (l.map toWord).foldl Native.addmod (toWord acc) from
    (this 0).trans (by rw [toWord_zero])
  induction l with
  | nil => intro acc; rfl
  | cons x l ih => intro acc; rw [List.foldl_cons, ih, toWord_add]; rfl

theorem getD_map (l : List (Fin Native.P)) (i : Nat) : (l.map toWord).getD i 0 = toWord (l.getD i 0) := by
  rw [← toWord_zero, List.getD_map]

theorem external_map (s : List (Fin Native.P)) :
    (Poseidon2.external s).map toWord = external (s.map toWord) := by
  unfold Poseidon2.external external
  dsimp only
  have hb : ((List.range (s.length / 4)).map fun b => Poseidon2.m4 ((s.drop (4 * b)).take 4)).map
      (List.map toWord) = (List.range ((s.map toWord).length / 4)).map fun b =>
        m4 (((s.map toWord).drop (4 * b)).take 4) := by
    rw [List.length_map, List.map_map]
    exact List.map_congr_left fun b _ => by
      simp only [Function.comp_apply, m4_map, List.map_take, List.map_drop]
  rw [← hb]
  generalize (List.range (s.length / 4)).map (fun b => Poseidon2.m4 ((s.drop (4 * b)).take 4)) = B
  have hs : ((List.range 4).map fun i => Poseidon2.sum (B.map fun blk => blk.getD i 0)).map toWord =
      (List.range 4).map fun i => sum ((B.map (List.map toWord)).map fun blk => blk.getD i 0) := by
    rw [List.map_map]
    exact List.map_congr_left fun i _ => by
      rw [Function.comp_apply, sum_map, List.map_map, List.map_map]
      exact congrArg sum (List.map_congr_left fun blk _ => (getD_map blk i).symm)
  rw [← hs, List.map_flatMap, List.flatMap_map]
  congr 1
  funext blk
  rw [List.map_map]
  exact List.map_congr_left fun i _ => by
    rw [Function.comp_apply, toWord_add, getD_map, getD_map]

theorem internal_map (d : List Nat) (s : List (Fin Native.P)) :
    (Poseidon2.internal d s).map toWord = internal d (s.map toWord) := by
  simp only [Poseidon2.internal, internal, List.length_map, List.map_map, Function.comp_def,
    getD_map, ← sum_map, toWord_add, toWord_mul, toWord_ofNat]

theorem round_map (P : Params) (r : Nat) (s : List (Fin Native.P)) :
    (Poseidon2.round P r s).map toWord = round P r (s.map toWord) := by
  unfold Poseidon2.round round
  dsimp only
  split_ifs
  · rw [external_map]
    simp only [List.length_map, List.map_map, Function.comp_def, getD_map, ← toWord_ofNat,
      ← toWord_add, ← pow_toWord]
  · rw [internal_map]
    simp only [List.length_map, List.map_map, Function.comp_def]
    congr 1
    refine List.map_congr_left fun i _ => ?_
    split_ifs
    · rw [getD_map, ← toWord_ofNat, ← toWord_add, ← pow_toWord]
    · rw [getD_map]

/-- The permutation commutes with the word map. -/
theorem permute_map (P : Params) (s : List (Fin Native.P)) :
    (Poseidon2.permute P s).map toWord = permute P (s.map toWord) := by
  unfold Poseidon2.permute permute
  rw [← external_map]
  generalize Poseidon2.external s = s0
  induction (List.range (P.fullRounds + P.partialRounds)) generalizing s0 with
  | nil => rfl
  | cons r rs ih => rw [List.foldl_cons, List.foldl_cons, ← round_map, ih]

/-! ## Sixteen words in one structure -/

/-- Sixteen words, the state of Poseidon2 v1, as one structure's fields. -/
structure W16 where
  (x0 x1 x2 x3 x4 x5 x6 x7 x8 x9 x10 x11 x12 x13 x14 x15 : UInt64)

/-- The state as a list. -/
def W16.toList (w : W16) : List UInt64 :=
  [w.x0, w.x1, w.x2, w.x3, w.x4, w.x5, w.x6, w.x7,
    w.x8, w.x9, w.x10, w.x11, w.x12, w.x13, w.x14, w.x15]

/-- A list's first 16 words, `0` past its end. -/
def W16.ofList (l : List UInt64) : W16 :=
  ⟨l.getD 0 0, l.getD 1 0, l.getD 2 0, l.getD 3 0, l.getD 4 0, l.getD 5 0,
    l.getD 6 0, l.getD 7 0, l.getD 8 0, l.getD 9 0, l.getD 10 0, l.getD 11 0,
    l.getD 12 0, l.getD 13 0, l.getD 14 0, l.getD 15 0⟩

/-- A state of 16 elements as words, in one pass. -/
def W16.ofFins {q : Nat} (s : List (Fin q)) : W16 :=
  match s with
  | [a0, a1, a2, a3, a4, a5, a6, a7, a8, a9, a10, a11, a12, a13, a14, a15] =>
    ⟨toWord a0, toWord a1, toWord a2, toWord a3, toWord a4, toWord a5,
      toWord a6, toWord a7, toWord a8, toWord a9, toWord a10, toWord a11,
      toWord a12, toWord a13, toWord a14, toWord a15⟩
  | _ => W16.ofList (s.map toWord)

/-- Four words. -/
structure W4 where
  (y0 y1 y2 y3 : UInt64)

/-- `m4` on four words. -/
@[inline] def m4w (x0 x1 x2 x3 : UInt64) : W4 :=
  ⟨Native.addmod (Native.addmod (Native.addmod (Native.mulmod 2 x0) (Native.mulmod 3 x1)) x2) x3, Native.addmod (Native.addmod (Native.addmod x0 (Native.mulmod 2 x1)) (Native.mulmod 3 x2)) x3,
    Native.addmod (Native.addmod (Native.addmod x0 x1) (Native.mulmod 2 x2)) (Native.mulmod 3 x3), Native.addmod (Native.addmod (Native.addmod (Native.mulmod 3 x0) x1) x2) (Native.mulmod 2 x3)⟩

/-- `external` on 16 words. -/
def external16 (w : W16) : W16 :=
  let b0 := m4w w.x0 w.x1 w.x2 w.x3
  let b1 := m4w w.x4 w.x5 w.x6 w.x7
  let b2 := m4w w.x8 w.x9 w.x10 w.x11
  let b3 := m4w w.x12 w.x13 w.x14 w.x15
  let t0 := Native.addmod (Native.addmod (Native.addmod (Native.addmod 0 b0.y0) b1.y0) b2.y0) b3.y0
  let t1 := Native.addmod (Native.addmod (Native.addmod (Native.addmod 0 b0.y1) b1.y1) b2.y1) b3.y1
  let t2 := Native.addmod (Native.addmod (Native.addmod (Native.addmod 0 b0.y2) b1.y2) b2.y2) b3.y2
  let t3 := Native.addmod (Native.addmod (Native.addmod (Native.addmod 0 b0.y3) b1.y3) b2.y3) b3.y3
  ⟨Native.addmod b0.y0 t0, Native.addmod b0.y1 t1, Native.addmod b0.y2 t2, Native.addmod b0.y3 t3,
    Native.addmod b1.y0 t0, Native.addmod b1.y1 t1, Native.addmod b1.y2 t2, Native.addmod b1.y3 t3,
    Native.addmod b2.y0 t0, Native.addmod b2.y1 t1, Native.addmod b2.y2 t2, Native.addmod b2.y3 t3,
    Native.addmod b3.y0 t0, Native.addmod b3.y1 t1, Native.addmod b3.y2 t2, Native.addmod b3.y3 t3⟩

/-- `sum` on 16 words. -/
def sum16 (w : W16) : UInt64 :=
  let a := Native.addmod (Native.addmod (Native.addmod (Native.addmod 0 w.x0) w.x1) w.x2) w.x3
  let a := Native.addmod (Native.addmod (Native.addmod (Native.addmod a w.x4) w.x5) w.x6) w.x7
  let a := Native.addmod (Native.addmod (Native.addmod (Native.addmod a w.x8) w.x9) w.x10) w.x11
  Native.addmod (Native.addmod (Native.addmod (Native.addmod a w.x12) w.x13) w.x14) w.x15

/-- `internal` on 16 words, with the diagonal's words `d`. -/
def internal16 (d w : W16) : W16 :=
  let total := sum16 w
  ⟨Native.addmod total (Native.mulmod d.x0 w.x0), Native.addmod total (Native.mulmod d.x1 w.x1), Native.addmod total (Native.mulmod d.x2 w.x2),
    Native.addmod total (Native.mulmod d.x3 w.x3), Native.addmod total (Native.mulmod d.x4 w.x4), Native.addmod total (Native.mulmod d.x5 w.x5),
    Native.addmod total (Native.mulmod d.x6 w.x6), Native.addmod total (Native.mulmod d.x7 w.x7), Native.addmod total (Native.mulmod d.x8 w.x8),
    Native.addmod total (Native.mulmod d.x9 w.x9), Native.addmod total (Native.mulmod d.x10 w.x10), Native.addmod total (Native.mulmod d.x11 w.x11),
    Native.addmod total (Native.mulmod d.x12 w.x12), Native.addmod total (Native.mulmod d.x13 w.x13), Native.addmod total (Native.mulmod d.x14 w.x14),
    Native.addmod total (Native.mulmod d.x15 w.x15)⟩

/-- The round constants' words, a state per round. -/
def constants16 (P : Params) : Array W16 :=
  (P.roundConstants.map fun l => W16.ofList (l.map cw)).toArray

/-- `round` on 16 words, with the round constants' words `rc` and the diagonal's words `d`. -/
def round16 (P : Params) (rc : Array W16) (d : W16) (r : Nat) (w : W16) : W16 :=
  let c := rc.getD r (W16.ofList [])
  if r < P.fullRounds / 2 ∨ P.fullRounds / 2 + P.partialRounds ≤ r then
    external16
      ⟨pow (Native.addmod w.x0 c.x0) P.alpha, pow (Native.addmod w.x1 c.x1) P.alpha, pow (Native.addmod w.x2 c.x2) P.alpha,
        pow (Native.addmod w.x3 c.x3) P.alpha, pow (Native.addmod w.x4 c.x4) P.alpha, pow (Native.addmod w.x5 c.x5) P.alpha,
        pow (Native.addmod w.x6 c.x6) P.alpha, pow (Native.addmod w.x7 c.x7) P.alpha, pow (Native.addmod w.x8 c.x8) P.alpha,
        pow (Native.addmod w.x9 c.x9) P.alpha, pow (Native.addmod w.x10 c.x10) P.alpha, pow (Native.addmod w.x11 c.x11) P.alpha,
        pow (Native.addmod w.x12 c.x12) P.alpha, pow (Native.addmod w.x13 c.x13) P.alpha, pow (Native.addmod w.x14 c.x14) P.alpha,
        pow (Native.addmod w.x15 c.x15) P.alpha⟩
  else
    internal16 d { w with x0 := pow (Native.addmod w.x0 c.x0) P.alpha }

/-- `P`'s round constants and diagonal as words. -/
def tables (P : Params) : Array W16 × W16 :=
  (constants16 P, W16.ofList (P.diagonal.map cw))

/-- v1's tables, computed once. -/
def v1Tables : Array W16 × W16 :=
  tables Poseidon2.v1

deriving instance DecidableEq for Params

/-- `tables P`, read from `v1Tables` when `P` is v1's object, so the sponge's permutations do not
rebuild them. -/
def tablesOf (P : Params) : Array W16 × W16 :=
  @dite _ (P = Poseidon2.v1) (withPtrEqDecEq withPtrEq (fun _ _ _ _ => rfl) P Poseidon2.v1 fun _ => inferInstance)
    (fun _ => v1Tables) (fun _ => tables P)

/-- `permute` on 16 words. -/
def permute16 (P : Params) (w : W16) : W16 :=
  let T := tablesOf P
  (List.range (P.fullRounds + P.partialRounds)).foldl (fun s r => round16 P T.1 T.2 r s)
    (external16 w)

/-! ## Each step on 16 words is the list step -/

theorem toList_ofList (l : List UInt64) (h : l.length = 16) : (W16.ofList l).toList = l := by
  apply List.ext_getElem (by simp [W16.toList, h])
  intro i h1 h2
  simp only [W16.toList, List.length_cons, List.length_nil] at h1
  simp only [W16.ofList, W16.toList, List.getD_eq_getElem?_getD]
  interval_cases i <;> simp [List.getElem?_eq_getElem h2]

theorem external16_toList (w : W16) : (external16 w).toList = external w.toList := by
  simp only [external16, m4w, external, W16.toList, List.length_cons, List.length_nil,
    Nat.reduceAdd, Nat.reduceDiv, Nat.reduceMul, List.range_succ, List.range_zero, List.nil_append,
    List.cons_append, List.map_cons, List.map_nil, List.drop_succ_cons, List.drop_zero,
    List.take_succ_cons, List.take_zero, m4, List.getD_cons_zero, List.getD_cons_succ,
    List.flatMap_cons, List.flatMap_nil, List.append_nil, sum, List.foldl_cons, List.foldl_nil]

theorem internal16_toList (D : List Nat) (w : W16) :
    (internal16 (W16.ofList (D.map cw)) w).toList = internal D w.toList := by
  simp only [internal16, sum16, W16.ofList, internal, getD_map_cw, W16.toList, List.length_cons,
    List.length_nil, Nat.reduceAdd, List.range_succ, List.range_zero, List.nil_append,
    List.cons_append, List.map_cons, List.map_nil, List.getD_cons_zero, List.getD_cons_succ, sum,
    List.foldl_cons, List.foldl_nil]

theorem toArray_getD {α : Type} (l : List α) (i : Nat) (d : α) :
    l.toArray.getD i d = l.getD i d := by
  simp [List.getD_eq_getElem?_getD]

theorem getD_constants16 (P : Params) (r : Nat) :
    (constants16 P).getD r (W16.ofList []) = W16.ofList ((P.roundConstants.getD r []).map cw) := by
  rw [constants16, toArray_getD]
  exact List.getD_map (fun l => W16.ofList (l.map cw)) (l := P.roundConstants) (d := []) (n := r)

theorem round16_toList (P : Params) (r : Nat) (w : W16) :
    (round16 P (constants16 P) (W16.ofList (P.diagonal.map cw)) r w).toList =
      round P r w.toList := by
  unfold round16 round
  simp only [getD_constants16]
  generalize P.roundConstants.getD r [] = L
  split_ifs
  · rw [external16_toList]
    congr 1
    simp only [W16.ofList, getD_map_cw]
    simp [W16.toList, List.range_succ]
  · rw [internal16_toList]
    congr 1
    simp only [W16.ofList, getD_map_cw]
    simp [W16.toList, List.range_succ]

theorem tablesOf_eq (P : Params) : tablesOf P = tables P := by
  unfold tablesOf
  split
  · subst P
    rfl
  · rfl

theorem ofFins_eq {q : Nat} (s : List (Fin q)) : W16.ofFins s = W16.ofList (s.map toWord) := by
  unfold W16.ofFins
  split <;> rfl

/-- The permutation on 16 words is the permutation on the state's list. -/
theorem permute16_toList (P : Params) (w : W16) : (permute16 P w).toList = permute P w.toList := by
  unfold permute16 permute
  rw [tablesOf_eq]
  dsimp only [tables]
  rw [← external16_toList]
  generalize external16 w = w0
  induction (List.range (P.fullRounds + P.partialRounds)) generalizing w0 with
  | nil => rfl
  | cons r rs ih => rw [List.foldl_cons, List.foldl_cons, ← round16_toList, ih]

/-! ## The replacement -/

/-- `Poseidon2.permute`, on 16 words when the modulus is `2^64 − 59` and the state has 16
elements. -/
def permuteFast {q : Nat} [NeZero q] (P : Params) (s : List (Fin q)) : List (Fin q) :=
  if q = Native.P ∧ s.length = 16 then (permute16 P (W16.ofFins s)).toList.map (ofWord q)
  else Poseidon2.permute P s

/-- Compiled code computes `Poseidon2.permute` as `permuteFast`, the same function. -/
@[csimp] theorem permute_eq_permuteFast : @Poseidon2.permute = @permuteFast := by
  funext q _ P s
  unfold permuteFast
  split_ifs with h
  · obtain ⟨hq, hl⟩ := h
    subst hq
    rw [ofFins_eq, permute16_toList, toList_ofList _ (by rw [List.length_map, hl]), ← permute_map,
      List.map_map]
    conv_lhs => rw [← List.map_id (Poseidon2.permute P s)]
    exact List.map_congr_left fun x _ => (ofWord_toWord rfl x).symm
  · rfl

end ProtogaLattice.Exec.Poseidon2.Fast
