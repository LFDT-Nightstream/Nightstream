import Mathlib.Data.ZMod.Basic
import Mathlib.Data.Fin.Tuple.Basic
import Mathlib.Data.List.OfFn

/-!
# Fixed-width bit codes of messages that may hold tables

Decision record: `paper/decisions/DR-049-canonical-codes-and-machine-composition.md`, section 1.

A message of a table game can be a function on `ℕ`, which has no injective code
(`Restorer.not_injective_of_tables`). A `BitCode` writes every value in a fixed number of bits
and reads the values of a declared size back: the size is a predicate `Sized`, and the read
inverts the write on it. A table is written as its first `n` cells and read back as zero past
them, so its sized values are the tables that are zero from cell `n` on.

* `BitCode`, `BitCode.read`, `BitCode.read_encode_append`: the code, and its read from the
  front of a string.
* `BitCode.unit`, `BitCode.bool`, `BitCode.nat`, `BitCode.zmod`, `BitCode.fin`, `BitCode.prod`,
  `BitCode.option`, `BitCode.vec`, `BitCode.table`, `BitCode.retractOn`: the codes of the
  finite structure of a message.
-/

namespace ProtogaLattice.Compression.Game

/-- **A code of fixed width.** `encode` writes every value in `width` bits, and `decode` reads
the values that are `Sized` back. Nothing is asked of `decode` on other strings, and two values
that are not `Sized` may share a code. -/
structure BitCode (M : Type) where
  width : ℕ
  encode : M → List Bool
  decode : List Bool → Option M
  Sized : M → Prop
  length_encode : ∀ m, (encode m).length = width
  decode_encode : ∀ m, Sized m → decode (encode m) = some m

namespace BitCode

variable {M N A : Type}

/-- The value at the front of a string, with the rest of the string. -/
def read (c : BitCode M) (bits : List Bool) : Option (M × List Bool) :=
  if c.width ≤ bits.length then
    (c.decode (bits.take c.width)).map fun m => (m, bits.drop c.width)
  else none

theorem read_encode_append (c : BitCode M) {m : M} (sized : c.Sized m) (rest : List Bool) :
    c.read (c.encode m ++ rest) = some (m, rest) := by
  have len := c.length_encode m
  unfold read
  have fits : c.width ≤ (c.encode m ++ rest).length := by rw [List.length_append, len]; omega
  rw [ite_eq_left_of_eq_true (h := eq_true fits), List.take_left' len, List.drop_left' len,
    c.decode_encode m sized]
  rfl

/-- A sized value is the only sized value with its code. -/
theorem encode_injective (c : BitCode M) {m m' : M} (sized : c.Sized m) (sized' : c.Sized m')
    (same : c.encode m = c.encode m') : m = m' :=
  Option.some.inj ((c.decode_encode m sized).symm.trans
    ((congrArg c.decode same).trans (c.decode_encode m' sized')))

def unit : BitCode Unit :=
  ⟨0, fun _ => [], fun _ => some (), fun _ => True, fun _ => rfl, fun _ _ => rfl⟩

def bool : BitCode Bool :=
  ⟨1, fun b => [b], fun bits => bits.head?, fun _ => True, fun _ => rfl, fun _ _ => rfl⟩

/-- **The code of a type through a map into a coded type**, read back by `back` on the values
of `S`. -/
def retractOn (c : BitCode N) (into : M → N) (back : N → M) (S : M → Prop)
    (left : ∀ m, S m → back (into m) = m) : BitCode M where
  width := c.width
  encode m := c.encode (into m)
  decode bits := (c.decode bits).map back
  Sized m := S m ∧ c.Sized (into m)
  length_encode m := c.length_encode (into m)
  decode_encode m sized := by
    rw [c.decode_encode _ sized.2, Option.map_some, left m sized.1]

/-- The number that a list of bits writes, lowest bit first. -/
def bitsNat : List Bool → ℕ
  | [] => 0
  | b :: bs => b.toNat + 2 * bitsNat bs

theorem bitsNat_testBit (w n : ℕ) :
    bitsNat (List.ofFn fun i : Fin w => n.testBit i) = n % 2 ^ w := by
  induction w generalizing n with
  | zero => simp [bitsNat, Nat.mod_one]
  | succ w ih =>
    rw [List.ofFn_succ, bitsNat]
    have tail : (fun i : Fin w => n.testBit (i.succ : Fin (w + 1))) =
        fun i : Fin w => (n / 2).testBit i := by
      funext i
      rw [Fin.val_succ, Nat.testBit_add_one]
    rw [tail, ih, pow_succ', Nat.mod_mul]
    have low : (n.testBit ((0 : Fin (w + 1)) : ℕ)).toNat = n % 2 := by
      rw [Fin.val_zero, Nat.testBit_zero]
      rcases Nat.mod_two_eq_zero_or_one n with h | h <;> simp [h]
    rw [low]

/-- **A number in `w` bits**, lowest first. The numbers below `2^w` are read back. -/
def nat (w : ℕ) : BitCode ℕ where
  width := w
  encode n := List.ofFn fun i : Fin w => n.testBit i
  decode bits := some (bitsNat bits)
  Sized n := n < 2 ^ w
  length_encode _ := List.length_ofFn
  decode_encode n sized := by rw [bitsNat_testBit, Nat.mod_eq_of_lt sized]

/-- **An element of `ℤ_q` in `w` bits**, for `q ≤ 2^w`: its least residue. Every element is
read back. -/
def zmod (q w : ℕ) [NeZero q] (fits : q ≤ 2 ^ w) : BitCode (ZMod q) where
  width := w
  encode x := (nat w).encode x.val
  decode bits := some (bitsNat bits : ℕ)
  Sized _ := True
  length_encode x := (nat w).length_encode x.val
  decode_encode x _ := by
    show some ((bitsNat ((nat w).encode x.val) : ℕ) : ZMod q) = some x
    have read := (nat w).decode_encode x.val ((ZMod.val_lt x).trans_le fits)
    rw [Option.some.inj read, ZMod.natCast_zmod_val]

/-- **A number below `q` in `w` bits**, for `q ≤ 2^w`. Every one is read back. -/
def fin (q w : ℕ) (fits : q ≤ 2 ^ w) : BitCode (Fin q) where
  width := w
  encode x := (nat w).encode x.val
  decode bits := if h : bitsNat bits < q then some ⟨bitsNat bits, h⟩ else none
  Sized _ := True
  length_encode x := (nat w).length_encode x.val
  decode_encode x _ := by
    have read : bitsNat ((nat w).encode x.val) = x.val :=
      Option.some.inj ((nat w).decode_encode x.val (x.isLt.trans_le fits))
    have below : bitsNat ((nat w).encode x.val) < q := read.symm ▸ x.isLt
    simp only [below, ↓reduceDIte]
    exact congrArg some (Fin.ext read)

/-- **A pair**: the first value's bits, then the second's. -/
def prod (a : BitCode M) (b : BitCode N) : BitCode (M × N) where
  width := a.width + b.width
  encode p := a.encode p.1 ++ b.encode p.2
  decode bits := (a.decode (bits.take a.width)).bind fun x =>
    (b.decode (bits.drop a.width)).map fun y => (x, y)
  Sized p := a.Sized p.1 ∧ b.Sized p.2
  length_encode p := by rw [List.length_append, a.length_encode, b.length_encode]
  decode_encode p sized := by
    rw [List.take_left' (a.length_encode p.1), List.drop_left' (a.length_encode p.1),
      a.decode_encode _ sized.1, Option.bind_some, b.decode_encode _ sized.2]
    rfl

/-- **An optional value**: a bit, then the value's bits, or as many zeros. -/
def option (c : BitCode M) : BitCode (Option M) where
  width := 1 + c.width
  encode
    | none => false :: List.replicate c.width false
    | some m => true :: c.encode m
  decode
    | [] => none
    | false :: _ => some none
    | true :: rest => (c.decode rest).map some
  Sized
    | none => True
    | some m => c.Sized m
  length_encode m := by
    cases m with
    | none => simp [Nat.add_comm]
    | some m => simp [c.length_encode, Nat.add_comm]
  decode_encode m sized := by
    cases m with
    | none => rfl
    | some m =>
      show (c.decode (c.encode m)).map some = some (some m)
      rw [c.decode_encode m sized]
      rfl

/-- The values of a vector of `n` coded values, read one after another. -/
def vecDecode (c : BitCode A) : (n : ℕ) → List Bool → Option (Fin n → A)
  | 0, _ => some Fin.elim0
  | n + 1, bits => (c.decode (bits.take c.width)).bind fun a =>
      (vecDecode c n (bits.drop c.width)).map fun f => Fin.cons a f

/-- **A vector of `n` values**: each value's bits in order. -/
def vec (c : BitCode A) (n : ℕ) : BitCode (Fin n → A) where
  width := n * c.width
  encode f := (List.ofFn f).flatMap c.encode
  decode := vecDecode c n
  Sized f := ∀ i, c.Sized (f i)
  length_encode f := by
    induction n with
    | zero => simp
    | succ n ih =>
      rw [List.ofFn_succ, List.flatMap_cons, List.length_append, c.length_encode,
        ih fun i => f i.succ, Nat.succ_mul, Nat.add_comm]
  decode_encode f sized := by
    induction n with
    | zero =>
      show some Fin.elim0 = some f
      congr 1
      funext i
      exact i.elim0
    | succ n ih =>
      rw [List.ofFn_succ, List.flatMap_cons]
      show (c.decode (List.take c.width _)).bind _ = _
      rw [List.take_left' (c.length_encode _), List.drop_left' (c.length_encode _),
        c.decode_encode _ (sized 0), Option.bind_some, ih (fun i => f i.succ) fun i => sized i.succ,
        Option.map_some]
      exact congrArg some (Fin.cons_self_tail f)

/-- A vector as a table, `zero` past its end. -/
def tableOf (zero : A) {n : ℕ} (f : Fin n → A) (i : ℕ) : A :=
  if h : i < n then f ⟨i, h⟩ else zero

/-- **A table at the declared size `n`**: its first `n` cells. It is read back as `zero` past
them, so the tables read back are those that are `zero` from cell `n` on. -/
def table (c : BitCode A) (zero : A) (n : ℕ) : BitCode (ℕ → A) :=
  (vec c n).retractOn (fun W i => W i) (tableOf zero) (fun W => ∀ i, n ≤ i → W i = zero)
    fun W past => by
      funext i
      unfold tableOf
      split_ifs with h
      · rfl
      · exact (past i (Nat.le_of_not_lt h)).symm

@[simp] theorem table_width (c : BitCode A) (zero : A) (n : ℕ) : (table c zero n).width = n * c.width :=
  rfl

/-- **Two tables that agree on the first `n` cells have one code**: the code reads nothing
past the declared size. -/
theorem table_encode_congr (c : BitCode A) (zero : A) (n : ℕ) {W W' : ℕ → A}
    (same : ∀ i < n, W i = W' i) : (table c zero n).encode W = (table c zero n).encode W' := by
  show (vec c n).encode _ = (vec c n).encode _
  congr 1
  funext i
  exact same i i.isLt

@[simp] theorem unit_width : unit.width = 0 := rfl

@[simp] theorem bool_width : bool.width = 1 := rfl

@[simp] theorem nat_width (w : ℕ) : (nat w).width = w := rfl

@[simp] theorem zmod_width (q w : ℕ) [NeZero q] (fits : q ≤ 2 ^ w) : (zmod q w fits).width = w :=
  rfl

@[simp] theorem fin_width (q w : ℕ) (fits : q ≤ 2 ^ w) : (fin q w fits).width = w := rfl

@[simp] theorem prod_width (a : BitCode M) (b : BitCode N) :
    (prod a b).width = a.width + b.width := rfl

@[simp] theorem option_width (c : BitCode M) : (option c).width = 1 + c.width := rfl

@[simp] theorem vec_width (c : BitCode A) (n : ℕ) : (vec c n).width = n * c.width := rfl

@[simp] theorem retractOn_width (c : BitCode N) (into : M → N) (back : N → M) (S : M → Prop)
    (left : ∀ m, S m → back (into m) = m) : (retractOn c into back S left).width = c.width := rfl

@[simp] theorem unit_sized (u : Unit) : unit.Sized u ↔ True := Iff.rfl

@[simp] theorem bool_sized (b : Bool) : bool.Sized b ↔ True := Iff.rfl

@[simp] theorem nat_sized (w n : ℕ) : (nat w).Sized n ↔ n < 2 ^ w := Iff.rfl

@[simp] theorem zmod_sized (q w : ℕ) [NeZero q] (fits : q ≤ 2 ^ w) (x : ZMod q) :
    (zmod q w fits).Sized x ↔ True := Iff.rfl

@[simp] theorem fin_sized (q w : ℕ) (fits : q ≤ 2 ^ w) (x : Fin q) :
    (fin q w fits).Sized x ↔ True := Iff.rfl

@[simp] theorem prod_sized (a : BitCode M) (b : BitCode N) (p : M × N) :
    (prod a b).Sized p ↔ a.Sized p.1 ∧ b.Sized p.2 := Iff.rfl

@[simp] theorem option_sized (c : BitCode M) (o : Option M) :
    (option c).Sized o ↔ ∀ m, o = some m → c.Sized m := by
  cases o with
  | none => exact ⟨fun _ _ h => absurd h (Option.some_ne_none _).symm, fun _ => trivial⟩
  | some m => exact ⟨fun sized _ h => Option.some.inj h ▸ sized, fun h => h m rfl⟩

@[simp] theorem vec_sized (c : BitCode A) (n : ℕ) (f : Fin n → A) :
    (vec c n).Sized f ↔ ∀ i, c.Sized (f i) := Iff.rfl

@[simp] theorem retractOn_sized (c : BitCode N) (into : M → N) (back : N → M) (S : M → Prop)
    (left : ∀ m, S m → back (into m) = m) (m : M) :
    (retractOn c into back S left).Sized m ↔ S m ∧ c.Sized (into m) := Iff.rfl

/-- **The sized tables** are those with sized cells below `n` and `zero` from cell `n` on. -/
@[simp] theorem table_sized (c : BitCode A) (zero : A) (n : ℕ) (W : ℕ → A) :
    (table c zero n).Sized W ↔ (∀ i, n ≤ i → W i = zero) ∧ ∀ i : Fin n, c.Sized (W i) := Iff.rfl

end BitCode

end ProtogaLattice.Compression.Game
