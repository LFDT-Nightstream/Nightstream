import ProtogaLattice.Implementation.Export.Circuits.MemoryPackageVectors

/-!
# `lake exe pgl-memory-package`

With no argument, emits `vectors/memory_package/` (`Implementation.Export.Circuits.MemoryPackageVectors`) into
`../vectors/memory_package`; `python3 vectors/memory_package_check.py --pack` then compresses the
binary files. It writes nothing if the golden segment's invocations are rejected or a row of the
block fails on a step. With a geometry's name, a width and a directory, such as
`small 47 DIR`, it emits that geometry's block of a segment's steps with the free application of
that many state words into the directory, and with a step count after them, such as
`medium 47 DIR 1`, the block of that many steps.
-/

def main (args : List String) : IO UInt32 :=
  ProtogaLattice.Export.MemoryPackage.run' args
