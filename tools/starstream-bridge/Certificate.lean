import Batteries.Tactic.OpenPrivate
import Native
import Normalizer
import StarstreamCircuit

open ProtogaLattice ProtogaLattice.Exec.Circuit StarstreamCircuit PGLApplication

namespace JointBridge

open private groups from Native
open private normalizeRow rename allColumns from Normalizer

private abbrev R := Row Params.v1Modulus
private def links := circuit.continuity.flatMap ContinuityGroup.links
private def complete := groups.flatMap fun g => g.1 ++ g.2
private def kept := groups.flatMap Prod.fst
private def omitted := groups.flatMap Prod.snd
private def inputs := (groups.filter fun g => !g.2.isEmpty).flatMap Prod.fst

private def inputBit (c : Nat) : Option Nat :=
  if c < 3032 then none
  else if c < 3064 then some (c - 32)
  else if (4346 ≤ c && c < 4354) || (4362 ≤ c && c < 4370) then some (c - 8)
  else if 4836 ≤ c && c < 4838 then some (c - 2)
  else if 4870 ≤ c && c < 5030 && (c - 4870) % 64 < 32 then some (c - 32)
  else if 5070 ≤ c && c < 5422 && (c - 5070) % 64 < 32 then some (c - 32)
  else none

private def inputColumn (c : Nat) := (inputBit c).getD (c - 1)
private def stable (c : Nat) := decide (0 < c ∧ c < 6318 ∧ inputBit c = none)
private def movable (c : Nat) :=
  decide (0 < c ∧ c < 6318 ∧ (inputBit c ≠ none ∨ (c, c - 1) ∈ links))

set_option maxHeartbeats 50000000
set_option maxRecDepth 16384

private theorem kept_eq : groups.all (fun g => g.1.all (allColumns stable)) = true := by rfl

private theorem omitted_eq : omitted.all (allColumns movable) = true := by rfl

private theorem inputs_eq : omitted.map (rename inputColumn) = inputs := by rfl

private theorem source_eq :
    (circuit.constraints.map fun t => normalizeRow t.row) = complete := by rfl

end JointBridge
