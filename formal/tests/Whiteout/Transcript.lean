import tests.Whiteout.Blake3
import tests.Whiteout.Envelope

/-! # Sampling and prefix agreement in the masked transcript -/

namespace Whiteout
open ProtogaLattice.Exec ProtogaLattice.Exec.IVC.Lane CompressedArgument

structure Trace where
  wasm : Draw E 21
  interleaving : Draw E 20
  omega : E
  mu : E
  rho : Fin 22 → E
  digest : ByteArray

namespace Transcript

private def encode (data : ByteArray) := (wordBytes 8 data.size).toByteArray ++ data

private def protocol :=
  encode "Nightstream/experimental/Whiteout/create/21-20-22/ab-c+s7/v1".toUTF8

/-- The cut comes from trusted setup. Each ordered run contains the adapter's base-field words. -/
def statement (cut : UInt32) (key : ByteArray) (runs : List (List CompressedPrefix.Field)) :
    ByteArray :=
  let start := protocol ++ encode (wordBytes 4 cut.toNat).toByteArray ++ encode key
  Blake3.hash (runs.foldl (fun s row =>
    s ++ encode (row.flatMap fun x => wordBytes 8 x.val).toByteArray) start)

def accepted (words : List (List UInt8)) :=
  words.filterMap (decodeCoeff ProtogaLattice.Params.v1Modulus)

private def pairs (n : Nat) (xs : List CompressedPrefix.Field) : Option (Chunk n) :=
  if h : 2*n ≤ xs.length then
    some fun i => ⟨xs[2*i.val]'(by omega), xs[2*i.val+1]'(by omega)⟩
  else none

/-- Use consecutive accepted coordinates, real first. Fail if the finite tape runs out. -/
def sample (n : Nat) (words : List (List UInt8)) : Option (Chunk n) :=
  pairs n (accepted words)

theorem sample_exhausted (n : Nat) (words : List (List UInt8)) :
    sample n words = none ↔ (accepted words).length < 2*n := by
  unfold sample pairs
  split <;> simp_all

theorem sample_iff {n : Nat} (words : List (List UInt8)) (x : Chunk n) :
    sample n words = some x ↔ 2*n ≤ (accepted words).length ∧
      ∀ i : Fin n, (accepted words)[2*i.val]? = some (x i).re ∧
        (accepted words)[2*i.val+1]? = some (x i).im := by
  unfold sample pairs
  rw [Option.dite_none_right_eq_some]
  constructor
  · rintro ⟨h, eq⟩
    cases Option.some.inj eq
    exact ⟨h, fun i => ⟨List.getElem?_eq_getElem (by omega),
      List.getElem?_eq_getElem (by omega)⟩⟩
  · rintro ⟨h, eq⟩
    refine ⟨h, congrArg some ?_⟩
    funext i
    obtain ⟨re, im⟩ := eq i
    rw [List.getElem?_eq_getElem (by omega)] at re im
    rw [Option.some.inj re, Option.some.inj im]

theorem sample_append {n : Nat} {words : List (List UInt8)} {x : Chunk n}
    (ok : sample n words = some x) (more : List (List UInt8)) :
    sample n (words ++ more) = some x := by
  unfold sample accepted at *
  rw [List.filterMap_append]
  unfold pairs at *
  obtain ⟨h, e⟩ := Option.dite_none_right_eq_some.mp ok
  cases Option.some.inj e
  apply Option.dite_none_right_eq_some.mpr
  refine ⟨by simp only [List.length_append]; omega, ?_⟩
  apply congrArg some
  funext i
  rw [List.getElem_append_left (by omega), List.getElem_append_left (by omega)]

def xofWords (data : ByteArray) (count : Nat) : List (List UInt8) :=
  let bytes := Blake3.xof data (8*count)
  List.ofFn fun i : Fin count => (bytes.extract (8*i.val) (8*i.val+8)).toList

theorem sample_xof_extend {data : ByteArray} {n count : Nat} {x : Chunk n}
    (ok : sample n (xofWords data count) = some x) (extra : Nat) :
    sample n (xofWords data (count + extra)) = some x := by
  unfold xofWords at *
  dsimp only at *
  rw [List.ofFn_add]
  apply sample_append
  refine Eq.trans ?_ ok
  apply congrArg (sample n)
  apply congrArg List.ofFn
  funext i
  rw [← Blake3.xof_prefix data (show 8*count ≤ 8*(count+extra) by omega),
    ByteArray.extract_extract]
  simp only [Fin.val_castLE, Nat.zero_add, Nat.min_eq_left (show 8*i.val+8 ≤ 8*count by omega)]

private def absorb (s : ByteArray) (label : String) (msg : List E) (n : Nat) : ByteArray :=
  s ++ encode label.toUTF8 ++ (wordBytes 8 msg.length ++ msg.flatMap encodeFq2 ++
    wordBytes 8 n).toByteArray

private def draw (label : String) (msg : List E) (n : Nat) :
    StateT ByteArray Option (Chunk n) := fun s => do
  let next := absorb s label msg n
  let xs ← sample n (xofWords next (2*n + 16))
  return (xs, next)

private def points {width : Nat} (label : String) :
    {n : Nat} → (Fin n → Chunk width) → StateT ByteArray Option (Chunk n)
  | 0, _ => fun s => some (Fin.elim0, s)
  | n+1, msg => fun s => do
    let (x, s) ← (draw label (List.ofFn (msg 0)) 1).run s
    let (xs, s) ← (points label (fun i : Fin n => msg i.succ)).run s
    return (Fin.cons (x 0) xs, s)

private def batch {n : Nat} (msg : Fin n → Tail E) :
    StateT ByteArray Option (Draw E n) := fun s => do
  let (initial, s) ← (draw "start" [] (n + 2)).run s
  let (point, s) ← (points "fresh" msg).run s
  return (⟨fun i => initial ⟨i.val, by omega⟩, initial ⟨n, by omega⟩,
    initial ⟨n+1, by omega⟩, point⟩, s)

private def flatten {n width : Nat} (rows : Fin n → Chunk width) : List E :=
  (List.ofFn rows).flatMap List.ofFn

/-- Replay the masked application transcript from a 32-byte statement and raw commitment bytes.
The caller supplies the exact bincode pad commitment. Each draw permits 16 rejected words.
Returns `none` for an invalid length or exhaustion. This does not verify the opening. -/
def replay (domain commitment padCommitment : ByteArray) (v : Values E) (z : Fin 3 → Aux E) :
    Option Trace := do
  guard (domain.size = 32 ∧ commitment.size ≤ 4096 ∧ padCommitment.size ≤ 256 * 1024)
  let start := protocol ++ encode domain ++ encode commitment ++ encode padCommitment
  let (wasm, s) ← (batch v.wasm).run start
  let (interleaving, s) ← (batch v.interleaving).run s
  let (named, s) ← (draw "named" (flatten v.named) 2).run s
  let (rho, s) ← (points "main" v.quadratic).run s
  let digest := Blake3.hash (absorb s "aux" (flatten z) 0)
  return ⟨wasm, interleaving, named 0, named 1, rho, digest⟩

theorem evaluation_independent (domain commitment padCommitment : ByteArray) (v : Values E)
    (z : Fin 3 → Aux E) (y : E) :
    replay domain commitment padCommitment {v with evaluation := y} z =
      replay domain commitment padCommitment v z := rfl

theorem replay_digest_size {domain commitment padCommitment : ByteArray} {v : Values E}
    {z : Fin 3 → Aux E} {t : Trace} (ok : replay domain commitment padCommitment v z = some t) :
    t.digest.size = 32 := by
  unfold replay at ok
  obtain ⟨_, _, ok⟩ := Option.bind_eq_some_iff.mp ok
  obtain ⟨⟨_, _⟩, _, ok⟩ := Option.bind_eq_some_iff.mp ok
  obtain ⟨⟨_, _⟩, _, ok⟩ := Option.bind_eq_some_iff.mp ok
  obtain ⟨⟨_, _⟩, _, ok⟩ := Option.bind_eq_some_iff.mp ok
  obtain ⟨⟨_, _⟩, _, ok⟩ := Option.bind_eq_some_iff.mp ok
  cases Option.some.inj ok
  exact Blake3.hash_size _

/-- Recompute the statement and replay all masked messages in logical slot order. -/
def fromSlots (cut : UInt32) (key : ByteArray) (runs : List (List CompressedPrefix.Field))
    (commitment padCommitment : ByteArray) (s : Slots E) : Option Trace :=
  replay (statement cut key runs) commitment padCommitment (decode s) (decodeAux s)

private theorem points_prefix {width n : Nat} {label : String} {s u v : ByteArray}
    {f g : Fin n → Chunk width} {p q : Chunk n}
    (a : (points label f).run s = some (p, u))
    (b : (points label g).run s = some (q, v))
    (i : Fin n) (same : ∀ j ≤ i, f j = g j) : p i = q i := by
  induction n generalizing s with
  | zero => exact i.elim0
  | succ n ih =>
    simp only [StateT.run, points] at a b
    obtain ⟨⟨x, r⟩, ax, a⟩ := Option.bind_eq_some_iff.mp a
    obtain ⟨⟨y, t⟩, by', b⟩ := Option.bind_eq_some_iff.mp b
    rw [same 0 (Fin.zero_le _)] at ax
    cases Option.some.inj (ax.symm.trans by')
    obtain ⟨⟨xs, r'⟩, axs, a⟩ := Option.bind_eq_some_iff.mp a
    obtain ⟨⟨ys, t'⟩, bys, b⟩ := Option.bind_eq_some_iff.mp b
    cases Option.some.inj a
    cases Option.some.inj b
    cases i using Fin.cases with
    | zero => rfl
    | succ i =>
      simp only [Fin.cons_succ]
      exact ih axs bys i (fun j hj => same j.succ (Fin.succ_le_succ_iff.mpr hj))

def SameStart {n : Nat} (x y : Draw E n) :=
  x.alpha = y.alpha ∧ x.gamma = y.gamma ∧ x.beta = y.beta

private theorem batch_prefix {n : Nat} {s u v : ByteArray}
    {f g : Fin n → Tail E} {p q : Draw E n}
    (a : (batch f).run s = some (p, u))
    (b : (batch g).run s = some (q, v)) :
    SameStart p q ∧ ∀ i, (∀ j ≤ i, f j = g j) → p.point i = q.point i := by
  simp only [batch, StateT.run] at a b
  obtain ⟨⟨x, r⟩, ax, a⟩ := Option.bind_eq_some_iff.mp a
  obtain ⟨⟨y, t⟩, by', b⟩ := Option.bind_eq_some_iff.mp b
  cases Option.some.inj (ax.symm.trans by')
  obtain ⟨⟨xs, r'⟩, axs, a⟩ := Option.bind_eq_some_iff.mp a
  obtain ⟨⟨ys, t'⟩, bys, b⟩ := Option.bind_eq_some_iff.mp b
  cases Option.some.inj a
  cases Option.some.inj b
  exact ⟨⟨rfl, rfl, rfl⟩, points_prefix axs bys⟩

def Agree (a b : Slots E) (count : Nat) := ∀ i : Fin 359, i.val < count → a i = b i

structure Causal (a b : Slots E) (x y : Trace) : Prop where
  wasmStart : SameStart x.wasm y.wasm
  wasmPoint : ∀ i, Agree a b (7 * (i.val + 1)) → x.wasm.point i = y.wasm.point i
  interleavingStart : Agree a b 147 → SameStart x.interleaving y.interleaving
  interleavingPoint : ∀ i, Agree a b (147 + 7 * (i.val + 1)) →
    x.interleaving.point i = y.interleaving.point i
  named : Agree a b 302 → x.omega = y.omega ∧ x.mu = y.mu
  main : ∀ i, Agree a b (302 + 2 * (i.val + 1)) → x.rho i = y.rho i
  digest : Agree a b 358 → x.digest = y.digest

private theorem Agree.shorten {a b : Slots E} {m n : Nat} (h : Agree a b n)
    (le : m ≤ n) : Agree a b m :=
  fun i hi => h i (lt_of_lt_of_le hi le)

theorem fromSlots_causal {cut : UInt32} {key commitment padCommitment : ByteArray}
    {runs : List (List CompressedPrefix.Field)} {a b : Slots E} {x y : Trace}
    (left : fromSlots cut key runs commitment padCommitment a = some x)
    (right : fromSlots cut key runs commitment padCommitment b = some y) :
    Causal a b x y := by
  unfold fromSlots replay at left right
  obtain ⟨_, _, left⟩ := Option.bind_eq_some_iff.mp left
  obtain ⟨_, _, right⟩ := Option.bind_eq_some_iff.mp right
  obtain ⟨⟨wa, sa⟩, ha, left⟩ := Option.bind_eq_some_iff.mp left
  obtain ⟨⟨wb, sb⟩, hb, right⟩ := Option.bind_eq_some_iff.mp right
  obtain ⟨⟨ia, ta⟩, iaOk, left⟩ := Option.bind_eq_some_iff.mp left
  obtain ⟨⟨ib, tb⟩, ibOk, right⟩ := Option.bind_eq_some_iff.mp right
  obtain ⟨⟨na, ua⟩, naOk, left⟩ := Option.bind_eq_some_iff.mp left
  obtain ⟨⟨nb, ub⟩, nbOk, right⟩ := Option.bind_eq_some_iff.mp right
  obtain ⟨⟨ra, va⟩, raOk, left⟩ := Option.bind_eq_some_iff.mp left
  obtain ⟨⟨rb, vb⟩, rbOk, right⟩ := Option.bind_eq_some_iff.mp right
  cases Option.some.inj left
  cases Option.some.inj right
  have wasmState (h : Agree a b 147) : sa = sb := by
    have eq : (decode a).wasm = (decode b).wasm := by
      funext i j
      apply h
      dsimp only
      omega
    rw [eq] at ha
    exact (Prod.mk.inj (Option.some.inj (ha.symm.trans hb))).2
  have interState (h : Agree a b 287) : ta = tb := by
    have eq : (decode a).interleaving = (decode b).interleaving := by
      funext i j
      apply h
      dsimp only
      omega
    rw [eq, wasmState (h.shorten (by decide))] at iaOk
    exact (Prod.mk.inj (Option.some.inj (iaOk.symm.trans ibOk))).2
  have namedState (h : Agree a b 302) : na = nb ∧ ua = ub := by
    have eq : (decode a).named = (decode b).named := by
      funext i j
      apply h
      dsimp only
      omega
    rw [eq, interState (h.shorten (by decide))] at naOk
    exact Prod.mk.inj (Option.some.inj (naOk.symm.trans nbOk))
  refine ⟨(batch_prefix ha hb).1, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · intro i h
    apply (batch_prefix ha hb).2 i
    intro j hj
    funext k
    apply h
    dsimp only
    omega
  · intro h
    rw [wasmState h] at iaOk
    exact (batch_prefix iaOk ibOk).1
  · intro i h
    rw [wasmState (h.shorten (by omega))] at iaOk
    apply (batch_prefix iaOk ibOk).2 i
    intro j hj
    funext k
    apply h
    dsimp only
    omega
  · intro h
    exact ⟨congrFun (namedState h).1 0, congrFun (namedState h).1 1⟩
  · intro i h
    rw [(namedState (h.shorten (by omega))).2] at raOk
    apply points_prefix raOk rbOk i
    intro j hj
    funext k
    apply h
    dsimp only
    omega
  · intro h
    have eq : (decode a).quadratic = (decode b).quadratic := by
      funext i j
      apply h
      dsimp only
      omega
    have auxEq : decodeAux a = decodeAux b := by
      funext i j
      apply h
      dsimp only
      omega
    rw [eq, (namedState (h.shorten (by decide))).2] at raOk
    have valEq := (Prod.mk.inj (Option.some.inj (raOk.symm.trans rbOk))).2
    rw [valEq, auxEq]

end Transcript
end Whiteout
