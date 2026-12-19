import Fresh24SuffixMoves
import Fresh24Tensor

namespace ProtogaLattice.Akita.Fresh24.NativeSuffix
open NightstreamFPrime.Spec.Compression.Akita.Replay
open Replayer

variable {α : Type}

def foldOutput (point setupOpening witness opening : Word α) : Word α :=
  .aggregate 176 none [point, setupOpening, witness, opening]

def foldStep (params input output : Word α) : Word α :=
  .aggregate 167 none [params, input, output]

def afterFold (m : Locals α) (step result : Word α) : Word α :=
  (execute (update (update m 18 (.ref step)) 59 (.aggregate 78 (some 0) [result])) suffixMoves) 5

def successor (point opening witness len setupOpening : Word α) : Word α :=
  .aggregate 179 none [point, opening, witness, .aggregate 14 (some 0) [], len, setupOpening]

theorem carry (m : Locals α) (params input output point setupOpening witness opening : Word α) :
    afterFold m (foldStep params input output) (foldOutput point setupOpening witness opening) =
      successor point opening witness output setupOpening := by rfl

theorem rewind_point {p q : Word α} (changed : p ≠ q)
    (m : Locals α) (params input output setupOpening witness opening : Word α) :
    (afterFold m (foldStep params input output) (foldOutput p setupOpening witness opening)).field 0 ≠
      (afterFold m (foldStep params input output) (foldOutput q setupOpening witness opening)).field 0 := by
  exact changed

theorem tensor_inputs (stage : ProtogaLattice.Akita.Fresh24.TraceStage)
    {ops : Array Op} {plan : Array Run} {zMax rice : Nat}
    (sc : script (ProtogaLattice.Akita.Fresh24.layout24 zMax rice) plan = .ok ops)
    (s : Replayer) (m : Locals (Array Ext)) (params input output setupOpening witness : Word (Array Ext)) :
    let ℓ := stage.previous.val
    let pkey : Key := ⟨ℓ, "fused.point", none⟩
    let ekey : Key := ⟨ℓ, "witness_evaluation", none⟩
    let point : Word (Array Ext) := .value (recordedIn s pkey)
    let opening : Word (Array Ext) := .value #[firstIn s ekey]
    let next := afterFold m (foldStep params input output) (foldOutput point setupOpening witness opening)
    next.field 0 = point ∧ next.field 1 = opening ∧
      ∃ i n : Nat, ops[i]? = some (.check ⟨ℓ + 1, "tensor.end", none⟩ (.tensor (ℓ + 1) n pkey ekey)) := by
  dsimp only
  refine ⟨rfl, rfl, stage.tensorIndex, stage.rounds, ?_⟩
  exact (ProtogaLattice.Akita.Fresh24.tensorFrame sc stage).at_

#audit_axioms ProtogaLattice.Akita.Fresh24.NativeSuffix.carry
#audit_axioms ProtogaLattice.Akita.Fresh24.NativeSuffix.rewind_point
#audit_axioms ProtogaLattice.Akita.Fresh24.NativeSuffix.tensor_inputs
end ProtogaLattice.Akita.Fresh24.NativeSuffix
