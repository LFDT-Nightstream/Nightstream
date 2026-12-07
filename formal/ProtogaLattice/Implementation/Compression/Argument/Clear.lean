import ProtogaLattice.Implementation.Compression.Argument.Fresh

/-!
# Witnesses for the registered runs in a decoded kind-15 argument

DR-028 §7 and `compress/verifier.rs::verify`. The registered runs determine the Ajtai
commitments and running points. Fresh points come from the replay. The file supplies the named values and sum-check messages.
-/

namespace ProtogaLattice.Exec.IVC.Lane.CompressedArgument

open Circuit Compression.Game Compression.Verifier Compress Compress.Lane
open CompressSetup
attribute [local instance] fact_nonSquare_v1

variable {e k : ℕ} (h8 : 4+4<2^e) (seed : List UInt8) (B : Fin k → Block Params.v1Modulus 4)
  (spans : Fin k → List Span)
variable (S : CompressSetup (v1Runs h8 seed B spans)) (runs : Runs (v1Runs h8 seed B spans)) {valid : Bytes → Bool} (a : Argument (stepsOf runs) valid)

structure Replay where
  fresh : Fin k → FreshDraws
  freshValue : Fin k → E
  aggregate : AggregateDraws a (S.argParams (stepsOf runs))
  mainValue : E
  keyFinal : E

variable (path : Replay h8 seed B spans S runs a)

def Replay.freshOutput (c : Fin k) := (path.fresh c).output (path.freshValue c)

local notation "out" => path.freshOutput h8 seed B spans S runs a

noncomputable def Replay.statement : Statement (S.argParams (stepsOf runs)) :=
  a.statement rfl fun i =>
    let c := claimAt (stepsOf runs) i
    ⟨fun row lane => if h : row < 17 then cells (claimCm runs c ⟨row,h⟩) lane else 0,
     fun _ => 0, List.ofFn (claimPoint runs out c)⟩

local notation "st" => path.statement h8 seed B spans S runs a
local notation "vf" => S.vf (stepsOf runs)

structure Passing (four : S.lookups = 4) : Prop where
  freshRounds : ∀ c, checkRounds (a.fresh c) (path.fresh c).rho 0 = some (path.freshValue c)
  named : Checks runs out st
  aggregate : CheckedAggregate a path.aggregate vf four st path.mainValue path.keyFinal

structure Outside (two : (S.vf (stepsOf runs)).columnVars = 2) (W V : Table) : Prop where
  fresh : ∀ c, FreshAvoids h8 seed B spans S runs W a c (path.fresh c)
  aggregate : AvoidsBadDraws a path.aggregate vf two st W V

/-- The witnesses are the running and fresh slices of the same opened witness table. -/
theorem clear (four : S.lookups = 4) (two : (S.vf (stepsOf runs)).columnVars = 2)
    (wf : WellFormed (S.argParams (stepsOf runs))) (small : ∀ i, 2^((S.layout (stepsOf runs)).witness i).vars < Params.v1Modulus)
    (rows : 17 ≤ 2^S.rowVars) (fits : ∀ i, ((S.layout (stepsOf runs)).witness i).vars - 6 ≤ (S.layout (stepsOf runs)).keyBlockVars)
    (pre : ∀ c, (runs c).Pre) (key : Bytes) (W V : Table)
    (pass : Passing h8 seed B spans S runs a path four)
    (opened : OpenedAt a path.aggregate vf key W V)
    (outside : Outside h8 seed B spans S runs a path two W V) : S.Clear ⟨runs,out,st,W⟩ := by
  have relation := aggregate_relation a path.aggregate vf four two wf
    (countsNonzero_params _ _ _ _ _ _ _ _ small) (matrixSpec_laneVerifier _ _ _ _ _ _ _ _ _ _)
    rows fits st W V key path.mainValue path.keyFinal pass.aggregate opened outside.aggregate
  apply clear_of_layout wf pre relation pass.named
  · intro c
    exact fresh_tables_zero h8 seed B spans S runs W a c (path.fresh c) (path.freshValue c) (pass.freshRounds c) (outside.fresh c)
  · intro c
    exact List.length_ofFn

end ProtogaLattice.Exec.IVC.Lane.CompressedArgument
