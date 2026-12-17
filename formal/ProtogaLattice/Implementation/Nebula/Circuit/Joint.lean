import ProtogaLattice.Implementation.Nebula.Circuit.Basic
import ProtogaLattice.Spec.Nebula.Memory.Plan

/-!
# Joint application and memory state digest

DR-038. The four state words bind the geometry, the immutable ROM digest, the current
RAM and the application state. The two capacity words separate domains and lengths.
-/

namespace ProtogaLattice.Exec.Memory.Joint

def digest (domain : ℕ) (xs : List F) : List F :=
  let iv := List.replicate Poseidon2.rate 0 ++ [natWord domain, natWord xs.length, 0, 0]
  (Transcript.absorb iv xs).take 4

def root (slots aux : ℕ) (rom ram : List ℕ) (app : List F) : List F :=
  let shape := [rom.length, ram.length, slots, app.length, aux].map natWord
  let program := digest 0x50474c52414d02 (rom.map natWord)
  digest 0x50474c52414d03 (shape ++ program ++ ram.map natWord ++ app)

def boundary (p : Protocols.Memory.Geometry) (aux : ℕ) {a : ℕ}
    (x : (Fin a → F) × (Fin p.cells → ℕ)) : Fin 4 → F :=
  let cells := List.ofFn x.2
  let words := root p.bOps aux (cells.take p.romSize) (cells.drop p.romSize) (List.ofFn x.1)
  fun i => words.getD i.val 0

end ProtogaLattice.Exec.Memory.Joint
