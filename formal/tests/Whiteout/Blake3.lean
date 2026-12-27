import Std

/-! # Output lengths and prefix consistency of the BLAKE3 implementation -/

namespace Whiteout.Blake3

private abbrev CV := Vector UInt32 8
private abbrev Block := Vector UInt32 16

private def iv : CV :=
  #v[0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a,
     0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19]

private def permutation : Vector (Fin 16) 16 :=
  #v[2, 6, 3, 10, 7, 0, 4, 13, 1, 11, 12, 5, 9, 14, 15, 8]

private def rotate (x n : UInt32) := (x >>> n) ||| (x <<< (32 - n))

private def mix (s : Block) (a b c d : Fin 16) (x y : UInt32) : Block :=
  let u := s[a] + s[b] + x
  let z := rotate (s[d] ^^^ u) 16
  let w := s[c] + z
  let v := rotate (s[b] ^^^ w) 12
  let u := u + v + y
  let z := rotate (z ^^^ u) 8
  let w := w + z
  let v := rotate (v ^^^ w) 7
  (((s.set a.val u).set b.val v).set c.val w).set d.val z

private def round (s m : Block) : Block :=
  let s := mix s 0 4 8 12 m[0] m[1]
  let s := mix s 1 5 9 13 m[2] m[3]
  let s := mix s 2 6 10 14 m[4] m[5]
  let s := mix s 3 7 11 15 m[6] m[7]
  let s := mix s 0 5 10 15 m[8] m[9]
  let s := mix s 1 6 11 12 m[10] m[11]
  let s := mix s 2 7 8 13 m[12] m[13]
  mix s 3 4 9 14 m[14] m[15]

private structure Output where
  cv : CV
  block : Block
  counter : Nat
  size : Nat
  flags : UInt32

private def compress (o : Output) : Block := Id.run do
  let mut s : Block := o.cv ++ iv.take 4 ++
    #v[o.counter.toUInt32, (o.counter >>> 32).toUInt32, o.size.toUInt32, o.flags]
  let mut m := o.block
  for _ in [:7] do
    s := round s m
    m := permutation.map m.get
  let low : CV := Vector.ofFn fun i => s[i] ^^^ s[i.val + 8]
  let high : CV := Vector.ofFn fun i => s[i.val + 8] ^^^ o.cv[i]
  return low ++ high

private def chaining (o : Output) : CV := (compress o).take 8

private def paddedByte (data : ByteArray) (i : Nat) : UInt32 :=
  if h : i < data.size then data[i].toUInt32 else 0

private def readBlock (data : ByteArray) (offset : Nat) : Block :=
  Vector.ofFn fun i =>
    let j := offset + i.val * 4
    paddedByte data j ||| (paddedByte data (j+1) <<< 8) |||
      (paddedByte data (j+2) <<< 16) ||| (paddedByte data (j+3) <<< 24)

private def chunk (data : ByteArray) (index : Nat) : Output := Id.run do
  let start := 1024 * index
  let size := min 1024 (data.size - start)
  let last := (size - 1) / 64
  let mut cv := iv
  for i in [:last] do
    cv := chaining ⟨cv, readBlock data (start + 64*i), index, 64, if i = 0 then 1 else 0⟩
  return ⟨cv, readBlock data (start + 64*last), index, size - 64*last, if last = 0 then 3 else 2⟩

private def subtree (data : ByteArray) (start extraChunks : Nat) : Output :=
  if h : extraChunks = 0 then chunk data start
  else
    let left := 2 ^ extraChunks.log2
    let l := subtree data start (left - 1)
    let r := subtree data (start + left) (extraChunks - left)
    ⟨iv, chaining l ++ chaining r, 0, 64, 4⟩
termination_by extraChunks
decreasing_by
  all_goals
    have := Nat.log2_self_le h
    have := Nat.two_pow_pos extraChunks.log2
    omega

/-- First `n` bytes of the unkeyed BLAKE3 output stream. -/
def xof (data : ByteArray) (n : Nat) : ByteArray :=
  let root := subtree data 0 ((data.size - 1) / 1024)
  let blocks : Vector Block ((n + 63) / 64) := Vector.ofFn fun i =>
    compress {root with counter := i.val, flags := root.flags ||| 8}
  let bytes : Vector UInt8 n := Vector.ofFn fun i =>
    let block := blocks[i.val / 64]'(by omega)
    let word := block[(i.val % 64) / 4]'(by omega)
    (word >>> (8 * (i.val % 4)).toUInt32).toUInt8
  ⟨bytes.toArray⟩

theorem xof_size (data : ByteArray) (n : Nat) : (xof data n).size = n := by
  unfold xof
  exact Vector.size_toArray _

theorem xof_prefix (data : ByteArray) {n m : Nat} (le : n ≤ m) :
    (xof data m).extract 0 n = xof data n := by
  apply ByteArray.ext
  apply Array.ext
  · change ((xof data m).extract 0 n).size = (xof data n).size
    simp [xof_size, Nat.min_eq_left le]
  · intro i h g
    simp only [ByteArray.data_extract, Array.getElem_extract, Nat.zero_add]
    unfold xof
    simp only [Vector.getElem_toArray, Vector.getElem_ofFn]

/-- Unkeyed 32-byte BLAKE3 digest. -/
def hash (data : ByteArray) := xof data 32

theorem hash_size (data : ByteArray) : (hash data).size = 32 := xof_size _ _

end Whiteout.Blake3
