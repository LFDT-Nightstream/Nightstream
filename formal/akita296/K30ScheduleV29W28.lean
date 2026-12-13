import K30Schedule
import K30TowerV29W28

set_option autoImplicit false

namespace NightstreamFPrime.Spec.Compression.Akita.K30V29W28

open K30Schedule

def schedule : Row :=
  let pack : Group := ⟨false, .packing, .coefficient⟩
  let setup : Group := ⟨true, .packing, .coefficient⟩
  let euclid : Group := ⟨false, .trace, .euclidean⟩
  ⟨[⟨[pack, pack, pack], true, .quotientLift, 1, 536870912, 235169792⟩,
    ⟨[setup, pack], true, .quotientLift, 1, 235169792, 19263488⟩,
    ⟨[pack], true, .quotientLift, 1, 19263488, 2561408⟩,
    ⟨[euclid], true, .quotientFree, 1, 2561408, 453120⟩,
    ⟨[euclid], true, .quotientFree, 1, 453120, 227712⟩,
    ⟨[euclid], false, .quotientFree, 1, 227712, 109888⟩,
    ⟨[euclid], false, .quotientFree, 1, 109888, 77120⟩], 77120⟩

theorem scheduleConditions :
    schedule.Compressed ∧ schedule.RingChecks ∧ schedule.Interface ∧
    schedule.Chained ∧ ¬schedule.Methods := by decide

def witnessBound : ℕ := 27380416308

theorem witnessCovered : (root.fold 1).innerBound (root.shape 1) ≤ witnessBound := by decide

def rootNumbers : Numbers :=
  let (groups, dims) := batch root (family 0) quotientDigits₀ rootVars rootBatch
  (groups.modify 1 (fun fields => fields.dropLast ++ [witnessBound]), dims)

def expectedTower : List Numbers :=
  [rootNumbers,
   batch level₁ (family 1) quotientDigits vars₁ batch₁,
   packing level₂ (family 2 0) quotientDigits,
   traceLevel level₃ (family 3 0) norm₃,
   traceLevel level₄ (family 4 0) norm₄,
   traceLevel level₅ (family 5 0) norm₅,
   traceLevel level₆ (family 6 0) norm₆]

#eval check (include_str "../../crates/protogalattice/artifacts/key30_v29.aks")
  1 2 setupVars schedule expectedTower (AkitaSchedules.terminalNumbers (family 7 0) terminal normTerminal)

#audit_axioms NightstreamFPrime.Spec.Compression.Akita.K30V29W28.scheduleConditions
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.K30V29W28.witnessCovered

end NightstreamFPrime.Spec.Compression.Akita.K30V29W28
