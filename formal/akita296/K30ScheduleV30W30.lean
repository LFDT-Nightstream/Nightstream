import K30Schedule
import K30TowerV30W30

set_option autoImplicit false

namespace NightstreamFPrime.Spec.Compression.Akita.K30V30W30

open K30Schedule

def schedule : Row :=
  let pack : Group := ⟨false, .packing, .coefficient⟩
  let setup : Group := ⟨true, .packing, .coefficient⟩
  let coeff : Group := ⟨false, .trace, .coefficient⟩
  let euclid : Group := ⟨false, .trace, .euclidean⟩
  ⟨[⟨[pack, pack, pack], true, .quotientLift, 1, 1073741824, 285665280⟩,
    ⟨[setup, pack], true, .quotientLift, 1, 285665280, 15733248⟩,
    ⟨[coeff], true, .quotientFree, 1, 15733248, 1560576⟩,
    ⟨[coeff], true, .quotientFree, 1, 1560576, 516096⟩,
    ⟨[coeff], true, .quotientFree, 1, 516096, 222208⟩,
    ⟨[euclid], false, .quotientFree, 1, 222208, 109888⟩,
    ⟨[euclid], false, .quotientFree, 1, 109888, 77120⟩], 77120⟩

theorem scheduleConditions :
    schedule.Compressed ∧ schedule.RingChecks ∧ schedule.Interface ∧
    schedule.Chained ∧ schedule.Methods := by decide

def expectedTower : List Numbers :=
  [batch root (family 0) quotientDigits₀ rootVars rootBatch,
   batch level₁ (family 1) quotientDigits vars₁ batch₁,
   traceLevel level₂ (family 2 0) none,
   traceLevel level₃ (family 3 0) none,
   traceLevel level₄ (family 4 0) none,
   traceLevel level₅ (family 5 0) norm₅,
   traceLevel level₆ (family 6 0) norm₆]

#eval check (include_str "../../crates/protogalattice/artifacts/key30_v30.aks")
  0 2 setupVars schedule expectedTower (AkitaSchedules.terminalNumbers (family 7 0) terminal normTerminal)
  15728640

#audit_axioms NightstreamFPrime.Spec.Compression.Akita.K30V30W30.scheduleConditions

end NightstreamFPrime.Spec.Compression.Akita.K30V30W30
