import K30Schedule
import K30TowerV29W29

set_option autoImplicit false

namespace NightstreamFPrime.Spec.Compression.Akita.K30V29W29

open K30Schedule

def schedule : Row :=
  let pack : Group := ⟨false, .packing, .coefficient⟩
  let setup : Group := ⟨true, .packing, .coefficient⟩
  let euclid : Group := ⟨false, .trace, .euclidean⟩
  ⟨[⟨[pack, pack, pack], true, .quotientLift, 1, 536870912, 254044160⟩,
    ⟨[setup, pack], true, .quotientLift, 1, 254044160, 19567616⟩,
    ⟨[pack], true, .quotientLift, 1, 19567616, 2581120⟩,
    ⟨[euclid], true, .quotientFree, 1, 2581120, 453120⟩,
    ⟨[euclid], true, .quotientFree, 1, 453120, 227712⟩,
    ⟨[euclid], false, .quotientFree, 1, 227712, 109888⟩,
    ⟨[euclid], false, .quotientFree, 1, 109888, 77120⟩], 77120⟩

theorem scheduleConditions :
    schedule.Compressed ∧ schedule.RingChecks ∧ schedule.Interface ∧
    schedule.Chained ∧ ¬schedule.Methods := by decide

def expectedTower : List Numbers :=
  [batch root (family 0) quotientDigits₀ rootVars rootBatch,
   batch level₁ (family 1) quotientDigits vars₁ batch₁,
   packing level₂ (family 2 0) quotientDigits,
   traceLevel level₃ (family 3 0) norm₃,
   traceLevel level₄ (family 4 0) norm₄,
   traceLevel level₅ (family 5 0) norm₅,
   traceLevel level₆ (family 6 0) norm₆]

#eval check (include_str "../../crates/protogalattice/artifacts/key30_v29.aks")
  0 2 setupVars schedule expectedTower (AkitaSchedules.terminalNumbers (family 7 0) terminal normTerminal)

#audit_axioms NightstreamFPrime.Spec.Compression.Akita.K30V29W29.scheduleConditions

end NightstreamFPrime.Spec.Compression.Akita.K30V29W29
