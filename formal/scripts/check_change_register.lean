import K30ChangeRegisterWire
import Lean.Data.Json

/-! # Check the DR-039 registration against all twelve public frame triples -/

open ProtogaLattice.Exec.IVC.Lane.Change
open ProtogaLattice.Akita.K30.Change
open Register

private def values (root : Root) : Array ℕ := (List.ofFn fun i => (root i).val).toArray

private def altered (i : Fin 4) (ep : Endpoint) : Endpoint :=
  let index := if i = 3 then 0 else 22
  let changed := ep.app.set index (ep.app.getD index 0 + 1)
  ⟨ep.ram, changed, ep.ramFits, by simpa [changed] using ep.appFits⟩

private def rejectChanges (g : Fin 4 → Layout) (last : Ends) : IO Unit := do
  let xs := Ledger.lanes (fixed g) last
  for j in List.finRange 3 do
    let spend := ![a, b, c] j
    let runs := fun i => xs i j
    if check {spend with paid := 11} runs then
      throw (IO.userError "accepted altered payment")
    for i in List.finRange 4 do
      let changed := {runs i with terminal := altered i (runs i).terminal}
      if check spend (Function.update runs i changed) then
        throw (IO.userError s!"accepted altered communication root at lane {i}, spend {j}")
      if check spend (Function.update runs i {runs i with tx := issued.tx}) then
        throw (IO.userError s!"accepted altered transaction ID at lane {i}, spend {j}")

def main : IO Unit := do
  let dir : System.FilePath := "../vectors/starstream/change"
  let wasm ← IO.FS.readBinFile (dir / "coin.wasm")
  let wires ← (List.range 4).mapM fun i => do
    return (← IO.FS.readBinFile (dir / s!"tx{i}.bin")).data.toList
  let layouts ← IO.FS.readBinFile (dir / "layouts.cbor")
  let claims ← IO.FS.readBinFile (dir / "openings.cbor")
  let some (g, last) := read wasm wires layouts claims | throw (IO.userError "rejected DR-039 registration")
  let alteredFirst := child issue 91
  let relinked := child alteredFirst 81
  if (read wasm [issue, alteredFirst, relinked, child relinked 71] layouts claims).isSome then
    throw (IO.userError "accepted extra change after recomputing all input IDs")
  if authentic wasm wires.reverse || authentic (wasm.push 0) wires then
    throw (IO.userError "accepted reordered transactions or an altered program")
  if (openings (claims.push 0)).isSome || (openings (claims.set! 3 2)).isSome then
    throw (IO.userError "accepted opening suffix or two-step claim")
  rejectChanges g last
  let frames ← IO.ofExcept (Lean.Json.parse (← IO.FS.readFile (dir / "frames.json")))
  let triples ← IO.ofExcept (Lean.fromJson? (α := Array (Array (Array (Array ℕ)))) frames)
  unless triples.size = 4 do throw (IO.userError "expected four lanes")
  let registered := fixed g
  let xs := Ledger.lanes registered last
  for i in List.finRange 4 do
    IO.eprintln s!"Checking lane {i}"
    unless triples[i.val]!.size = 3 do throw (IO.userError "expected three spends")
    let mut prior := Vector.ofFn (0 : Root)
    for j in List.finRange 3 do
      let step := (xs i j).frame (g i)
      let first := Vector.ofFn step.initial
      let last := Vector.ofFn step.terminal
      let f : Frame := ⟨step.tx, first.get, last.get⟩
      prior := Vector.ofFn (advance prior.get f)
      unless (triples[i.val]!)[j.val]! == #[values f.initial, values f.terminal, values prior.get] do
        throw (IO.userError s!"wrong roots at lane {i}, spend {j}: {values f.initial}, {values f.terminal}")
  IO.println "Matched all 12 DR-039 initial roots, terminal roots and history updates"
