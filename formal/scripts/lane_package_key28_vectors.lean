import ProtogaLattice.Implementation.Export.Circuits.LanePackageKey28Vectors

def main : IO UInt32 :=
  ProtogaLattice.Export.LanePackageKey28.emit (ℓz := 17) (by decide) "../vectors/lane_package_key28"
