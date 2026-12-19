import W24SamplerCostLaw
import W24OpeningLimit

set_option autoImplicit false
set_option maxRecDepth 8192
namespace ProtogaLattice.Akita.Fresh24.W24
open NightstreamFPrime.Spec.Compression.Akita
open ProtogaLattice.Exec
attribute [local instance] Circuit.fact_nonSquare_v1
attribute [local instance low] Classical.propDecidable
local notation "E" => Fq2 Memory.fieldModulus 2

namespace Priced

theorem sampler_cost {Wire Coord Seed : Type} [Fintype Coord] [DecidableEq Coord] {total : ℕ}
    (q : ℕ) (family : ∀ s, Experiment Wire Coord total s)
    (program : SetupVector → Seed → Prover Wire Coord total)
    (s : SetupVector) (seed : Seed) (limit : q ≤ 2 ^ 21) :
    Sampler.Costed (cap q) (query q family program s seed) :=
  Sampler.limited _ _ (fits q limit).2

theorem application_cost :
    cap 66103 = 4219544172187962375958298624 ∧
    cap 66103 * Sampler.wordBits < 2 ^ 112 ∧ cap 66103 * Sampler.slotBits < 2 ^ 101 ∧
    Sampler.unitBound (cap 66103) < 2 ^ 184 := by decide

end Priced

namespace Opening
open W24Link (Coord Path)

theorem Engine.sampler_cost {Wire : Type} {s : SetupVector} {f : Format Wire}
    {accept : Path E Wire → Prop} (x : Engine f s accept) (prover : Prover Wire Coord 568)
    (q : ℕ) (limit : q ≤ 2 ^ 21) : Sampler.Costed (cap q) (x.limited prover q) :=
  Sampler.limited _ _ (fits limit).2

theorem standalone_cost :
    cap (2 ^ 21) = 2105920670724191316600205443072 ∧
    cap (2 ^ 21) * Sampler.wordBits < 2 ^ 121 ∧ cap (2 ^ 21) * Sampler.slotBits < 2 ^ 110 ∧
    Sampler.unitBound (cap (2 ^ 21)) < 2 ^ 202 := by decide

end Opening
end ProtogaLattice.Akita.Fresh24.W24

#audit_axioms ProtogaLattice.Akita.Fresh24.W24.Priced.sampler_cost
#audit_axioms ProtogaLattice.Akita.Fresh24.W24.Priced.application_cost
#audit_axioms ProtogaLattice.Akita.Fresh24.W24.Opening.Engine.sampler_cost
#audit_axioms ProtogaLattice.Akita.Fresh24.W24.Opening.standalone_cost
