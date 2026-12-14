import W22AuthorizedLayout

set_option autoImplicit false

namespace ProtogaLattice.Akita.Automatic.Authorized

open Exec Circuit

private def u32 (bs : ByteArray) (i : ℕ) (h : i + 4 ≤ bs.size) : ℕ :=
  bs[i].toNat + 256 * (bs[i+1].toNat + 256 * (bs[i+2].toNat + 256 * bs[i+3].toNat))

private def readForm (bs : ByteArray) (columns start : ℕ) :
    Except String (Lin Params.v1Modulus × ℕ) := do
  let count ← if h : start + 4 ≤ bs.size then pure (u32 bs start h)
    else throw s!"missing count at byte {start}"
  let mut pos := start + 4
  let mut next := 0
  let mut constant : Fin Params.v1Modulus := 0
  let mut terms := []
  for _ in [:count] do
    let (col, n) ← if h : pos + 12 ≤ bs.size then
        pure (u32 bs pos (by omega), u32 bs (pos + 4) (by omega) + 4294967296 * u32 bs (pos + 8) h)
      else throw s!"incomplete term at byte {pos}"
    unless next ≤ col ∧ col < columns do throw s!"invalid column at byte {pos}"
    let coeff : Fin Params.v1Modulus ← if hn : 0 < n ∧ n < Params.v1Modulus then
        pure ⟨n, hn.2⟩
      else throw s!"invalid coefficient at byte {pos + 4}"
    if col = 0 then constant := coeff else terms := (col, coeff) :: terms
    next := col + 1
    pos := pos + 12
  return (⟨constant, terms.reverse⟩, pos)

private def readRows {α : Type} (emit : Row Params.v1Modulus → Except String α)
    (columns rows : ℕ) (bytes : ByteArray) : Except String (List α) := do
  let mut pos := 0
  let mut result := []
  for _ in [:rows] do
    let (a, i) ← readForm bytes columns pos
    let (b, j) ← readForm bytes columns i
    let (c, k) ← readForm bytes columns j
    let (s, l) ← readForm bytes columns k
    result := (← emit ⟨a, b, c, s⟩) :: result
    pos := l
  unless pos = bytes.size do throw s!"trailing bytes at byte {pos}"
  return result.reverse

def decodeRows (columns rows : ℕ) (bytes : ByteArray) :
    Except String (List (Row Params.v1Modulus)) :=
  readRows .ok columns rows bytes

def decodeNative (s : Shape) (bytes : ByteArray) :
    Except String (Block Params.v1Modulus 4) := do
  return ⟨s.own, ← decodeRows (1 + 4 + 4 + s.own) s.rows bytes⟩

def appWord (s : Shape) (i : ℕ) : Except String Memory.Expr := do
  let start := s.inputs + s.width
  if i < start then return .var i
  let some (slot, k) := Memory.slotAt start (Memory.Words.opWords s.source) s.source.bOps i
    | throw s!"invalid operation slot at word {i}"
  unless k < 3 + s.source.addrWidth + 64 do throw s!"private timestamp at word {i}"
  return .var (start + slot.val * Memory.Words.opWords s.geometry + k)

private def appForm (word : ℕ → Except String Memory.Expr) (f : Lin Params.v1Modulus) :
    Except String Memory.Expr :=
  f.terms.foldlM (fun acc t => do
    return acc + .mul (.const t.2) (← word (t.1 - 1))) (.const f.const)

private def power (x : Memory.Expr) : ℕ → Memory.Expr
  | 0 => 1
  | n + 1 => power x n * x

private def appRow (word : ℕ → Except String Memory.Expr) (r : Row Params.v1Modulus) :
    Except String Memory.Expr := do
  let form := appForm word
  return (← form r.a) * (← form r.b) - (← form r.c) + power (← form r.s) 7

def decodeApp (columns rows : ℕ) (bytes : ByteArray) : Except String (List Memory.Expr) :=
  readRows (appRow fun i => .ok (.var i)) columns rows bytes

deriving instance DecidableEq for Shape

def decodeAppRows (s : Shape) (rows : ℕ) (bytes : ByteArray) : Except String (List Memory.Expr) :=
  let columns := 1 + s.inputs + s.width + s.source.bOps * Memory.Words.opWords s.source
  readRows (appRow (appWord s)) columns rows bytes

def decodeAppFor (s : Shape) (bytes : ByteArray) : Except String (List Memory.Expr) := do
  let rows ← if s = wasm then pure 881344 else if s = interleaver then pure 81824
    else throw "unrecognized authorized application"
  decodeAppRows s rows bytes

end ProtogaLattice.Akita.Automatic.Authorized
