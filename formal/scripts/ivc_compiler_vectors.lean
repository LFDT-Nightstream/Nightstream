import ProtogaLattice.Proofs.Compiler.Source
import ProtogaLattice.Proofs.Compiler.Lane.Block
import ProtogaLattice.Implementation.Transcript.FiatShamir.Seeded
import ProtogaLattice.Implementation.Nebula.Circuit.BlockCells
import ProtogaLattice.Implementation.Export.Vectors.Common

/-! # HyperNova Definition 12 lane blocks and their placement on a small lane cube -/

set_option autoImplicit false
set_option relaxedAutoImplicit false
set_option warningAsError true

open Lean (Json toJson)
open ProtogaLattice ProtogaLattice.Exec ProtogaLattice.Exec.IVC.CompilerModel
open ProtogaLattice.Export.Fs (appJson felts)

namespace IvcCompilerVectors

local notation "Q" => Params.v1Modulus
abbrev App := FqCCS Q 8 16 4

def wordsJson (ws : List ℕ) := toJson (ws.map toString)

def programs : List (String × Program) :=
  [("constant_add", ⟨0, [.constant 9, .add 4 0], ![5, 1, 2, 3]⟩),
   ("mul_advice", ⟨1, [.mul 0 4], ![5, 4, 2, 3]⟩),
   ("polynomial", ⟨1, [.mul 0 4, .add 5 5, .constant 7, .add 6 7], ![8, 6, 5, 0]⟩),
   ("shift", ⟨0, [], ![1, 2, 3, 0]⟩)]

def failures (cs : App) (z : Fin 16 → F) : List ℕ :=
  ((List.finRange 8).filter fun r => cs.rowValC z r != 0).map Fin.val

def execution (p : Source) (cs : App) (x : State) (a : F) : IO Json := do
  let w : Fin p.val.advice → F := fun _ => a
  let some ys := p.val.eval x w | throw <| IO.userError "evaluation failed"
  let y : State := fun i => ys.getD i.val 0
  let t : Trace := ⟨p, x, y, w⟩
  let B := LaneBlockCompiler.block p.val
  let ω := LaneBlockCompiler.write t
  let z := fun i : Fin 16 => B.env x ω i.val
  let sat := cs.satC z
  unless sat && ys == List.ofFn (B.step x ω) && List.ofFn (LaneBlockCompiler.extract p.val ω) ==
      List.ofFn w do throw <| IO.userError "invalid compiled witness"
  let mut rejects := #[]
  for i in List.finRange 16 do
    let c := i.val
    let kind := if c == 0 then "constant" else if c < 9 then "output"
      else if c < 9 + p.val.advice then "advice" else "gate"
    if (c == 0 && (cs.mats 2).any (fun cell => cell.col.val == 0)) ||
        (5 ≤ c && c < B.width) then
      let changed := Function.update z i (z i + 1)
      let accepted := cs.satC changed
      let failed := failures cs changed
      if accepted || failed.isEmpty then throw <| IO.userError s!"accepted mutation at {c}"
      rejects := rejects.push <| Json.mkObj [("kind", toJson kind), ("column", toJson c),
        ("assignment", felts (List.ofFn changed)), ("sat", toJson accepted),
        ("failing_rows", toJson failed)]
  return .mkObj [("inputs", felts (List.ofFn x)), ("advice", felts (List.ofFn w)),
    ("outputs", felts ys), ("assignment", felts (List.ofFn z)), ("sat", toJson sat),
    ("failing_rows", toJson (failures cs z)), ("rejects", .arr rejects)]

def package (cs : App) : FqCCS Q 8192 128 4 where
  mats := ![[⟨0, 1, 1⟩], [], [], []]
  terms := cs.terms
  w := cs.w

def programCase (name : String) (program : Program) : IO Json := do
  let some p := Program.readSource program.words | throw <| IO.userError name
  unless p.val.words == program.words do throw <| IO.userError s!"{name} source readback"
  let B := LaneBlockCompiler.block p.val
  unless B.width ≤ 16 && B.rows.length ≤ 8 do throw <| IO.userError s!"{name} size"
  let cs : App := Circuit.compile 8 16 4 B.rows
  let words := ccsWords cs
  let some decoded := (decodeCCS words : Option App) | throw <| IO.userError s!"{name} decode"
  unless ccsWords decoded == words do throw <| IO.userError s!"{name} readback"
  let .obj app := appJson (ℓn := 3) (ℓz := 4) cs | throw <| IO.userError "expected CCS object"
  let ccs := Json.obj ((app.insert "state_width" (toJson cs.w)).insert "ccs_words" (wordsJson words))
  let cells := Memory.MemoryApp.blockCells B
  unless (List.finRange 4).all (fun l =>
      cells.mats l == (cs.mats l).map Memory.MemoryApp.cellTriple) do
    throw <| IO.userError s!"{name} padding changed cells"
  let assembled := Circuit.assembleCells 4 26 1 41 (package cs) cells
  let first ← execution p cs ![3, 4, 5, 6] 7
  let second ← execution p cs ![-2, 0, 17, -1] 11
  return .mkObj [("name", toJson name), ("source_words", wordsJson p.val.words),
    ("advice_count", toJson p.val.advice), ("gate_count", toJson p.val.gates.length),
    ("rows_len", toJson B.rows.length), ("cols", toJson B.width), ("own_cols", toJson B.k),
    ("ccs", ccs), ("steps", .arr #[first, second]),
    ("package_words", wordsJson (ccsWords (package cs))),
    ("assembled_words", wordsJson (ccsWords assembled))]

def rejectSources : IO (List Json) := do
  let ws := (Program.mk 0 [.add 0 1] ![4, 1, 2, 3]).words
  let cases := [("truncated", ws.dropLast), ("trailing", ws ++ [0]),
    ("forward_wire", ws.set 4 4), ("unknown_opcode", ws.set 2 3),
    ("output_wire", ws.set 5 5), ("constant_range", [0, 1, 0, Q, 4, 1, 2, 3])]
  cases.mapM fun (name, bad) => do
    unless (Program.readSource bad).isNone do throw <| IO.userError name
    return Json.mkObj [("name", toJson name), ("source_words", wordsJson bad)]

def rejectCCS : IO (List Json) := do
  let some (_, p) := programs.head? | throw <| IO.userError "missing program"
  let ws := ccsWords (Circuit.compile 8 16 4 (LaneBlockCompiler.block p).rows)
  let cases := [("truncated", ws.dropLast.dropLast), ("trailing", ws ++ [1]),
    ("term_count", ws.set 3 64), ("matrix_index", ws.set 6 4), ("zero_width", ws.dropLast ++ [0])]
  cases.mapM fun (name, bad) => do
    unless (decodeCCS bad : Option App).isNone do throw <| IO.userError name
    return Json.mkObj [("name", toJson name), ("ccs_words", wordsJson bad)]

def file : IO Json := do
  let cases ← programs.mapM fun (name, p) => programCase name p
  let sources ← rejectSources
  let ccs ← rejectCCS
  return .mkObj [("schema", "pgl-vectors/ivc_compiler/v1"), ("q", toJson (toString Q)),
    ("program_cases", toJson cases), ("source_reject_cases", toJson sources),
    ("ccs_reject_cases", toJson ccs), ("theorems", toJson [
      "ProtogaLattice.Tests.ExecCompiler.compilerCompatibilityBridge",
      "ProtogaLattice.Exec.IVC.CompilerModel.Program.readSource_canonical",
      "ProtogaLattice.Exec.IVC.CompilerModel.LaneBlockCompiler.write_complete",
      "ProtogaLattice.Exec.IVC.CompilerModel.LaneBlockCompiler.extract_sound",
      "ProtogaLattice.Exec.Circuit.satC_compile_iff",
      "ProtogaLattice.Exec.decodeCCS_ccsWords",
      "ProtogaLattice.Exec.Memory.MemoryApp.blockCells_wellFormed",
      "ProtogaLattice.Exec.Circuit.v1_laneAssembleCells"])]

end IvcCompilerVectors

def main : IO Unit := do
  let dir : System.FilePath := "../vectors/ivc_compiler"
  let data ← IvcCompilerVectors.file
  IO.FS.createDirAll dir
  IO.FS.writeFile (dir / "compiler.json") (data.pretty ++ "\n")
