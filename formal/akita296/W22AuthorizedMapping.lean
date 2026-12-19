import W22AuthorizedLayout
import W22NativeRows

set_option autoImplicit false

namespace ProtogaLattice.Akita.Automatic.Authorized

open Exec Memory Memory.Joint NativeRows

/-- Row and column cursors in crates/pgl-starstream/live/rows.json. -/
structure Phases where
  firstPrivateEnd : ℕ
  operations : ℕ
  firstPrior : ℕ
  firstAppRow : ℕ
  appRows : ℕ

namespace Shape

variable (s : Shape)

def phases : Phases :=
  if s.width = 47 then ⟨897345, 6500, 899745, 248510, 881344⟩
  else ⟨468733, 182826, 520483, 473170, 81824⟩

def appShape : AppShape := ⟨s.width, s.inputs - s.width⟩

def program (rows : List Expr) : Program := ⟨s.appShape, s.inputs, rows⟩

def wordBits : ℕ := s.geometry.ramSize * 32
def stride : ℕ := Words.opWords s.geometry
def lastRamRow (cursor : Phases := s.phases) : ℕ := cursor.operations + s.geometry.bOps * (s.stride + 7) - 1
def sourceRow (cursor : Phases := s.phases) : ℕ := (s.lastRamRow cursor) + s.wordBits + s.geometry.ramSize * s.geometry.wTs
def switchColumn : ℕ := 9 + s.bits + s.width + s.inputs

def compactColumn (i : ℕ) (cursor : Phases := s.phases) : Expr :=
  let base := 9 + s.bits
  let ports := AppView.slotStart s.appShape
  let prior := ports + s.geometry.bOps * s.stride
  let first := prior + s.geometry.bOps
  let last := first + s.wordBits
  let network := last + s.wordBits + s.geometry.ramSize * s.geometry.wTs
  if i < s.width then .var (base + i)
  else if i < 2 * s.width then .var (base + s.appShape.aux + i)
  else if i < ports then .var (base + i - s.width)
  else if i < prior then
    let pos := i - ports
    let bit := Expr.var (9 + s.wordBits + pos)
    if pos % s.stride = 0 then 1 - bit else bit
  else if i < first then
    if i = prior then 0 else .var (cursor.firstPrior + (i - prior - 1))
  else if i < last then .var (9 + (i - first))
  else if i < network then .var (9 + s.wordBits + s.geometry.bOps * s.stride + (i - last))
  else .var (s.switchColumn + (i - network))

def columns (cursor : Phases := s.phases) : Array Expr := Array.ofFn fun i : Fin (cursor.firstPrivateEnd - 9 +
    s.geometry.bOps) => s.compactColumn i cursor

def localEquations (cursor : Phases := s.phases) : Array Combination := Id.run do
  let mut out := Array.emptyWithCapacity ((s.sourceRow cursor) + cursor.appRows)
  for j in [:s.wordBits] do
    out := out.push [(j, 1)]
  for j in [(s.lastRamRow cursor):(s.sourceRow cursor)] do
    out := out.push [(j, 1)]
  for slot in [:s.geometry.bOps] do
    let row := cursor.operations + slot * (s.stride + 7)
    out := out.push (if slot = 0 then [] else [(row - 1, 0 - 1)])
    for j in [row:row + s.stride + 6] do
      out := out.push [(j, 1)]
  for j in [:cursor.appRows] do
    out := out.push [(cursor.firstAppRow + j, 1)]
  return out

end Shape

theorem cursors :
    wasm.stride = 101 ∧ interleaver.stride = 97 ∧
    wasm.lastRamRow = 182755 ∧ interleaver.lastRamRow = 234409 ∧
    wasm.sourceRow = 188259 ∧ interleaver.sourceRow = 402345 ∧
    wasm.switchColumn = 849888 ∧ interleaver.switchColumn = 414684 := by decide

end ProtogaLattice.Akita.Automatic.Authorized

#audit_axioms ProtogaLattice.Akita.Automatic.Authorized.cursors
