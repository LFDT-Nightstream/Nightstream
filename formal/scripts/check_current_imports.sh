#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
{
  printf 'import %s\n' "$@"
  cat <<'LEAN'
open Lean Elab Command in
run_cmd do
  let modules := (← getEnv).header.moduleNames
  let retired := modules.filter fun name =>
    ["WholeRun", "MemoryRunVectors", "RunCreate", "RunFrame", "ExecMemoryRun",
      "ExecMemoryClose", "ExecMemorySpans"].any fun s => name.toString.contains s
  unless retired.isEmpty do throwError "Historical imports: {retired}"
  let extra := modules.filter fun name =>
    name.getRoot == `NightstreamFPrime ||
    [`ProtogaLattice.Compression.Checkpoint.Runs,
     `ProtogaLattice.Compression.Akita.Extract.Honest,
     `ProtogaLattice.Compression.Akita.Replay.Recording,
     `ProtogaLattice.Compression.Akita.Replay.RangeStages].contains name
  unless extra.isEmpty do throwError "Unexpected proof dependencies {extra}"
  logInfo m!"Checked {modules.size} imported modules"
LEAN
} | lake env lean -DwarningAsError=true --stdin
