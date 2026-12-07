import ProtogaLattice.Implementation.Export.Circuits.LanePackageVectors

/-!
# `pgl-lane-package`

`lake exe pgl-lane-package` emits v1 into `../vectors/lane_package`. With `--compact` it emits
the compact circuit into `../vectors/lane_package_v2`. Both packages include the reference block
and a golden assignment checked against the assembled rows. Run `vectors/lane_package_check.py
--pack` with the same version flag to compress and independently check the package.
-/

def main (args : List String) : IO UInt32 :=
  ProtogaLattice.Export.LanePackage.run args
