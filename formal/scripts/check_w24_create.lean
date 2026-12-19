import W24CreateVerifier

set_option autoImplicit false

open ProtogaLattice.Akita.Fresh24.Transaction
open ProtogaLattice.Exec.Memory (F)

-- crates/pgl-starstream/src/transaction.rs, tests::create (Starstream tx0).
private def tx : Create where
  script := ![1975140930, 2088363901, 79327803, 1773094589, 684867953, 1590808268, 592558146, 1202656320]
  arguments := fun _ => 0
  storage := ![8318236051848862923, 11986524597562318731, 18107866486715515387, 3639939225684761970]
  methods := [
    ![1557739727, 2635951004, 1304438097, 4115506497, 1290741623, 374423547, 738067110, 324800805],
    ![4281551606, 293716872, 2995166582, 4150825319, 2815077325, 3138175689, 973777489, 394750544]]

private def roots : Roots where
  coordinator := ![5318943673827943977, 14534405942167268039, 18144991381837721833, 6192123786568040248]
  utxo := ![12319345373322584725, 14092653026316691040, 5915400900505381597, 17680289261229485099]

private def expectedIO : Root :=
  ![1949553539171908592, 3517964313710846793, 5506975286413913019, 7338948543060587224]

private def wasmFinal (root : Root) : List F :=
  ((List.replicate 22 0).set 3 1) ++ List.ofFn root ++ List.replicate 21 0

private def endpoints (io : Root) : Endpoints :=
  let wasm := List.replicate 47 0
  let start := (((List.replicate 32 0).set 5 1).set 7 1).set 30 1
  let finish := (List.ofFn io ++ List.replicate 28 0).set 4 2
  { initial := ![wasm, wasm, start]
    final := ![wasmFinal roots.coordinator, wasmFinal roots.utxo, finish] }

private def reference := endpoints expectedIO

private def changeInitial (run : Fin 3) (f : List F → List F) : Endpoints :=
  { reference with initial := Function.update reference.initial run (f (reference.initial run)) }

private def changeFinal (run : Fin 3) (f : List F → List F) : Endpoints :=
  { reference with final := Function.update reference.final run (f (reference.final run)) }

private def reject (label : String) (e : Endpoints) : IO Unit := do
  if check tx e then throw (IO.userError s!"create accepted {label}")

def main : IO Unit := do
  unless check tx reference do throw (IO.userError "create rejected Starstream tx0")
  for (name, changed) in [
      ("script", { tx with script := Function.update tx.script 7 0 }),
      ("arguments", { tx with arguments := Function.update tx.arguments 0 1 }),
      ("storage", { tx with storage := Function.update tx.storage 3 0 }),
      ("method order", { tx with methods := tx.methods.reverse })] do
    if check changed reference then throw (IO.userError s!"create ignored trusted {name}")
    reject s!"IO recomputed with changed {name}" (endpoints (commitment changed roots))
  for (name, changed) in [
      ("coordinator", { roots with coordinator := Function.update roots.coordinator 0 0 }),
      ("UTXO", { roots with utxo := Function.update roots.utxo 3 0 })] do
    reject s!"IO recomputed with changed {name} root" (endpoints (commitment tx changed))
  for run in List.finRange 3 do
    reject s!"run {run} short initial" (changeInitial run List.dropLast)
    reject s!"run {run} long initial" (changeInitial run (· ++ [0]))
    reject s!"run {run} short final" (changeFinal run List.dropLast)
    reject s!"run {run} long final" (changeFinal run (· ++ [0]))
  for run in [0, 1] do
    for i in [0, 1, 2, 3, 14, 26, 29, 30] do
      reject s!"WASM {run} terminal column {i}" (changeFinal run (·.set i (if i == 3 then 0 else 1)))
    reject s!"WASM {run} nonbinary activation flag" (changeFinal run (·.set 3 2))
    for i in [22:26] do
      reject s!"WASM {run} changed root column {i}" (changeFinal run (·.set i 0))
  for i in [:32] do
    let flipped := if i ∈ [5, 7, 30] then 0 else 1
    reject s!"interleaving initial column {i}" (changeInitial 2 (·.set i flipped))
  for i in [:4] do
    reject s!"interleaving IO column {i}" (changeFinal 2 (·.set i 0))
  reject "unfinished phase" (changeFinal 2 (·.set 4 1))
  reject "nonempty instance stack" (changeFinal 2 (·.set 12 1))
  reject "nonempty call stack" (changeFinal 2 (·.set 28 1))
  reject "UTXO turn" (changeFinal 2 (·.set 10 1))
  reject "turn outside u32" (changeFinal 2 (·.set 10 4294967296))
  unless check tx (changeFinal 2 (·.set 10 4294967294)) do
    throw (IO.userError "create rejected largest packed coordinator")
