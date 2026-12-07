import NightstreamFPrime.Spec.Compression.Akita.Replay.TerminalSetup
open NightstreamFPrime.Spec.Compression.Akita.Replay

namespace Checkpoint

abbrev Lanes := Array UInt64
abbrev Cursor := Lanes × ByteArray

def absorb (input : ByteArray) : Lanes := Id.run do
  let padded := input ++ ByteArray.mk (Array.replicate (136 - input.size % 136) 0)
  let padded := padded.set! input.size (padded.get! input.size ^^^ 0x1f)
  let padded := padded.set! (padded.size - 1) (padded.get! (padded.size - 1) ^^^ 0x80)
  let mut lanes := Keccak.zeroLanes
  for block in [0:padded.size / 136] do
    for i in [0:136] do
      lanes := Keccak.xorByte lanes i (padded.get! (block * 136 + i))
    lanes := Keccak.permute lanes
  return lanes

def step (s : Cursor) (i : Nat) : Cursor :=
  let next := if i ≠ 0 ∧ i % 136 = 0 then Keccak.permute s.1 else s.1
  (next, s.2.push (Keccak.getByte next (i % 136)))

def emit (i n : Nat) (s : Cursor) : Cursor := (List.range' i n).foldl step s

theorem emit_add (i n k : Nat) (s : Cursor) :
    emit i (n+k) s = emit (i+n) k (emit i n s) := by
  unfold emit
  rw [← List.range'_append_1, List.foldl_append]

theorem hash_emit (input : ByteArray) (n : Nat) :
    Setup.shake256 input n = (emit 0 n (absorb input, ByteArray.empty)).2 := by
  let f (i : Nat) (s : Cursor) : Id (ForInStep Cursor) :=
    if i ≠ 0 ∧ i % 136 = 0 then
      .yield (Keccak.permute s.1, s.2.push (Keccak.getByte (Keccak.permute s.1) (i % 136)))
    else .yield (s.1, s.2.push (Keccak.getByte s.1 (i % 136)))
  have hf : f = fun i s => pure (.yield (step s i)) := by
    funext i s
    simp only [f, step]
    split <;> rfl
  change (Id.run (forIn [:n] (absorb input, ByteArray.emptyWithCapacity n) f)).2 = _
  rw [hf, Std.Legacy.Range.forIn_eq_forIn_range', List.forIn_pure_yield_eq_foldl]
  have empty : ByteArray.emptyWithCapacity n = ByteArray.empty := rfl
  simp [Std.Legacy.Range.size, emit, empty]


def prepend (before : ByteArray) (s : Cursor) : Cursor := (s.1, before ++ s.2)

theorem prepend_emit (i n : Nat) (s : Cursor) (p : ByteArray) :
    emit i n (prepend p s) = prepend p (emit i n s) := by
  unfold emit
  induction List.range' i n generalizing s with
  | nil => rfl
  | cons a xs ih =>
    simp only [List.foldl_cons]
    rw [← ih]
    congr 1
    dsimp only [step, prepend]
    refine Prod.ext ?_ ?_
    · rfl
    apply ByteArray.ext
    simp only [ByteArray.data_push, ByteArray.data_append, Array.push_eq_append, Array.append_assoc]

theorem emit_blocks {i n m j : Nat} {a b c : Lanes} {x y : ByteArray}
    (p : emit i n (a, ByteArray.empty) = (b, x))
    (q : emit (i+n) m (b, ByteArray.empty) = (c,y))
    (h : j=n+m) : emit i j (a,ByteArray.empty) = (c, x ++ y) := by
  rw [h, emit_add, p]
  have h' := prepend_emit (i+n) m (b,ByteArray.empty) x
  rw [q] at h'
  simpa [prepend] using h'

end Checkpoint
