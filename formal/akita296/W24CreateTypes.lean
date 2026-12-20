import ProtogaLattice.Implementation.Nebula.Circuit.Basic

set_option autoImplicit false

namespace ProtogaLattice.Akita.Fresh24.Transaction

open Exec.Memory (F)

abbrev Root := Fin 4 → F

abbrev Method := Fin 8 → UInt32

/-- The trusted statement for a create with no inputs, one output at UTXO 0
and one coordinator at Coord(1). See `pgl-starstream/src/transaction.rs`. -/
structure Create where
  script : Method
  arguments : Root
  storage : Root
  methods : List Method

structure Roots where
  coordinator : Root
  utxo : Root

/-- The run order of `ThreeRunCreate` is coordinator, UTXO, interleaving. -/
structure Endpoints where
  initial : Fin 3 → List F
  final : Fin 3 → List F

end ProtogaLattice.Akita.Fresh24.Transaction
