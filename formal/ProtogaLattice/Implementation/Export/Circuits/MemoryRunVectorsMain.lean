import ProtogaLattice.Implementation.Export.Circuits.MemoryRunVectors

/-!
# `lake exe pgl-memory-run`

With no argument, emits `vectors/memory_run/` (`Implementation.Export.Circuits.MemoryRunVectors`)
into `../vectors/memory_run`; `python3 vectors/memory_run_check.py --pack` then compresses the
binary files. It writes nothing if a step of the first plan's run leaves its carry's state, or a row
of a block fails on the run. With `step NAME WIDTH DIR STEPS`, such as `step small 47 DIR 1`, it
emits that geometry's step block of that many steps with the free application of that many state
words into the directory, with `close NAME WIDTH DIR` its close block, and with
`segment-close NAME WIDTH DIR` DR-038's segment close block.
-/

def main (args : List String) : IO UInt32 :=
  ProtogaLattice.Export.MemoryRun.run' args
