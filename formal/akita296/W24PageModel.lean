import NightstreamFPrime.Spec.Compression.Akita.Setup
import NightstreamFPrime.Spec.Compression.Akita.Replay.TerminalSetup

/-! Akita §4.3 and Shake256PagedV1. Each page has 64 extra trials.
An incomplete page aborts the complete setup. -/

set_option autoImplicit false

namespace ProtogaLattice.Akita.Fresh24.Pages
open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.AjtaiSetupV1.Rejection

abbrev Blocks := Fin 256 → Fin 4160 → Word

def Good (b : Blocks) : Prop := ∀ j, ¬StreamFallback 4096 (b j)

def vector (b : Blocks) (i : Fin (2 ^ 20)) : Zq :=
  Setup.expand (b ⟨i.val / 4096, by omega⟩) (⟨i.val % 4096, by omega⟩ : Fin 4096)

theorem layout :
    Replay.Setup.pageSize = 4096 ∧ 256 * 4096 = 2 ^ 20 ∧ 4096 + 64 = 4160 :=
  ⟨rfl, rfl, rfl⟩

end ProtogaLattice.Akita.Fresh24.Pages
