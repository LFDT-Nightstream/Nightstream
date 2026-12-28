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
  logInfo m!"Checked {modules.size} imported modules"
LEAN
} | lake env lean -DwarningAsError=true --stdin
