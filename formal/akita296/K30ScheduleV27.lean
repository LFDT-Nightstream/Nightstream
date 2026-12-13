import K30Schedule
import K30TowerV27

set_option autoImplicit false

namespace NightstreamFPrime.Spec.Compression.Akita.K30V27

open K30Schedule

def schedule : Row :=
  let pack : Group := ⟨false, .packing, .coefficient⟩
  let setup : Group := ⟨true, .packing, .coefficient⟩
  ⟨[⟨[pack, pack, pack], true, .quotientLift, 1, 2 ^ 27, 152578048⟩,
    ⟨[setup, pack], true, .quotientLift, 1, 152578048, 11211264⟩,
    ⟨[pack], true, .quotientLift, 1, 11211264, 1448960⟩,
    ⟨[pack], true, .quotientLift, 1, 1448960, 523264⟩] ++ key30Tail 523264, 77120⟩

theorem scheduleConditions :
    schedule.Compressed ∧ schedule.RingChecks ∧ schedule.Interface ∧
    schedule.Chained ∧ ¬schedule.Methods := by decide

def expectedTower : List Numbers :=
  [batch root (family 0) quotientDigits₀ rootVars rootBatch,
   batch level₁ (family 1) quotientDigits vars₁ batch₁,
   packing level₂ (family 2 0) quotientDigits,
   packing level₃ (family 3 0) quotientDigits,
   traceLevel level₄ (family 4 0) none,
   traceLevel level₅ (family 5 0) norm₅,
   traceLevel level₆ (family 6 0) norm₆]

#eval check (include_str "../../crates/protogalattice/artifacts/key30_v27.aks")
  0 1 setupVars schedule expectedTower (AkitaSchedules.terminalNumbers (family 7 0) terminal normTerminal)

#audit_axioms NightstreamFPrime.Spec.Compression.Akita.K30V27.scheduleConditions

end NightstreamFPrime.Spec.Compression.Akita.K30V27
