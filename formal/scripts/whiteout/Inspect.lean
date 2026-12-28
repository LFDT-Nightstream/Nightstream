import tests.Whiteout
open Lean Elab Command

run_cmd do
  let env ← getEnv
  let units := env.header.moduleNames.filter fun n => n.getPrefix == `tests.Whiteout
  unless units.size > 0 do throwError "No Whiteout modules"
  let mut count : Nat := 0
  for unit in units do
    let some i := env.header.moduleNames.idxOf? unit | throwError "Missing {unit}"
    for n in env.header.moduleData[i]!.constNames do
      let _ ← ProtogaLattice.Tests.AxiomAudit.check n
      count := count + 1
  logInfo m!"Audited {count} declarations across {units.size} Whiteout modules"
