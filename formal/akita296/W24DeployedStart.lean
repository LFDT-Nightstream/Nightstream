import W24CreateLedgers
import W24MediumRegistration

set_option autoImplicit false
set_option maxRecDepth 16384
set_option maxHeartbeats 600000

namespace ProtogaLattice.Akita.Fresh24.Transaction.Wire.Deployed

open Exec.Memory (F context carryVector readDigest)
open Exec.IVC.HeterogeneousCreate (Run)

def pinnedRoot (l : Ledger) (i : Fin 3) : Root :=
  readDigest (l.start i).initialCarry 38 (by decide)

def startWords (n : ℕ) (d : Root) : Fin 42 → F :=
  carryVector ⟨0, n, 0, 0, ⟨1, 1, 1, 1⟩, (d, d), ⟨d, d, d⟩, d⟩

def CarryLayout (l : Ledger) : Prop :=
  ∀ i j, (l.start i).initialCarry j = startWords (l.start i).segmentSteps (pinnedRoot l i) j

theorem small_carry : CarryLayout small := by
  unfold CarryLayout
  decide +kernel

theorem medium_carry : CarryLayout medium := by
  unfold CarryLayout
  decide +kernel

variable {l : Ledger} {i : Fin 3} {cols : ℕ} {r : Run cols}

theorem start_words (layout : CarryLayout l) (segment : r.plan.n = (l.start i).segmentSteps)
    (root : (context r.plan).initRoot = pinnedRoot l i) :
    (l.start i).initialCarry = r.startWords := by
  rw [funext (layout i), ← segment, ← root]
  rfl

theorem start_matches (seed : List UInt8) (layout : CarryLayout l)
    (width : r.app.width = (l.start i).width) (steps : r.n = (l.start i).blockSteps)
    (segment : r.plan.n = (l.start i).segmentSteps)
    (maximum : r.plan.sMax = (l.start i).maxSegments)
    (root : (context r.plan).initRoot = pinnedRoot l i) :
    Medium.Matches l seed i r := by
  unfold Medium.Matches Run.wireStart
  rw [← start_words layout segment root, width, steps, segment, maximum]

#audit_axioms ProtogaLattice.Akita.Fresh24.Transaction.Wire.Deployed.small_carry
#audit_axioms ProtogaLattice.Akita.Fresh24.Transaction.Wire.Deployed.medium_carry
#audit_axioms ProtogaLattice.Akita.Fresh24.Transaction.Wire.Deployed.start_words
#audit_axioms ProtogaLattice.Akita.Fresh24.Transaction.Wire.Deployed.start_matches

end ProtogaLattice.Akita.Fresh24.Transaction.Wire.Deployed
