import K30Extraction
import K30SetupV27

set_option autoImplicit false
set_option maxRecDepth 16384
set_option maxHeartbeats 3000000

namespace ProtogaLattice.Akita.K30.V27

open NightstreamFPrime.Spec (fieldModulus)
open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Extract
open NightstreamFPrime.Spec.Checkpoint
open K30V27

noncomputable section

def loss (E : Type) [Fintype E] : ℝ :=
  1623431 / (4096 * Fintype.card E) + ((1793 : ℕ) : ℝ) * (4 / (fieldModulus : ℝ) ^ 2)

variable {E : Type} [Field E] [Fintype E] [DecidableEq E] [Algebra Zq E] [Degree2 E]
  {Wire Coord : Type} [Fintype Coord] [DecidableEq Coord] [Nonempty Coord] {total : ℕ}
  (s : Supply) (o : Tower E Wire Coord total) (read : Reader Wire) (start : ℕ)
  {accept : Prefix Wire (Option Coord → Replay.CodeSlot E) total → Prop}

def engine (drawn : (pin s o).Drawn (shared s o) read start) (slots : 28 ≤ Fintype.card Coord)
    (linked : ∀ point, accept point → (pin s o).links (shared s o) read start point) :
    Opening.Engine schedule s start o.commit o.value o.place accept (loss E) 1802 1007717588140032 :=
  let c := (pin s o).body (shared s o) read start accept
  let proof := Tower.suffix drawn slots linked
  ⟨_, _, _, c, c.chargeFrom start, by
    obtain ⟨_, h, -⟩ := proof
    rw [h.errorSum]
    exact h, rfl, drawn.fits, by
    obtain ⟨_, h, bound⟩ := proof
    rw [h.errorSum]
    exact bound⟩

def standalone (drawn : (pin s o).Drawn (shared s o) read start)
    (slots : 28 ≤ Fintype.card Coord) :=
  engine s o read start drawn slots (accept := (pin s o).links (shared s o) read start) (fun _ h => h)

end
end ProtogaLattice.Akita.K30.V27

#audit_axioms ProtogaLattice.Akita.K30.V27.engine
#audit_axioms ProtogaLattice.Akita.K30.V27.standalone
