import ProtogaLattice.Implementation.Export.Circuits.MemoryRunVectors

/-!
# `lake exe pgl-memory-run`

With no argument, writes the first plan's run to `../vectors/memory_run`.
It writes nothing if a step leaves its carry's state or a row of a block fails on the run.
With `step NAME WIDTH DIR STEPS`, such as `step small 47 DIR 1`, it
emits that geometry's step block of that many steps with the free application of that many state
words into the directory, and with `close NAME WIDTH DIR` its close block.
-/

def main (args : List String) : IO UInt32 :=
  ProtogaLattice.Export.MemoryRun.run' args
