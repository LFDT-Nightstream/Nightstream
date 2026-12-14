import W24HistoryLength
import W24HistorySecurity

set_option autoImplicit false
set_option maxRecDepth 16384
set_option synthInstance.maxSize 512
set_option maxHeartbeats 800000

namespace ProtogaLattice.Akita.Fresh24.History

open scoped Matrix
open ProtogaLattice.Exec
open IVC.DirectFresh.ThreeRunCreate (WholeRunClaims)
open Starstream.HistoryLoss (budget time)
open NightstreamFPrime.Spec.Compression.Akita
attribute [local instance] Circuit.fact_nonSquare_v1
attribute [local instance low] Classical.propDecidable
attribute [local irreducible] Circuit.CompactLane.rowsOf Circuit.CompactLane.slotOn Circuit.CompactLane.slotFC

noncomputable section

def PublicInputs (fixture : WholeRunClaims) (n : ℕ) := Fin n → IVC.CompactLane.Direct.ThreeRun.Input fixture

section
attribute [local irreducible] PublicInputs

structure Small (Id : Type) (n : ℕ) where
  fixture : WholeRunClaims
  shape : Profile.Fixture.RegisteredShape fixture
  caps : (Template.ofFixture fixture shape).Caps
  claims : Id → Wire (Template.ofFixture fixture shape) n
  input : Id → PublicInputs fixture n
  schedule : SlotId Id n → Factored.Small.Ideal.Schedule
  session : SlotId Id n → List UInt8 → DirectBytes.Draws → Fin 4 → Zq

end

namespace Small

variable {Id Seed : Type} {n : ℕ} [Nonempty Id] (data : Small Id n)

include data in
theorem lengths : 1 ≤ n ∧ n ≤ 8 := (data.claims (Classical.arbitrary Id)).admissible data.caps

def policy : Policy Id n where
  length_le := data.lengths.2.trans (by decide)
  registry id := registerFixture data.fixture data.shape (data.claims id) (data.input id)
  schedule := data.schedule
  session := data.session

theorem contents (id : Id) :
    let r := data.policy.registry id
    r.profile = Profile.direct data.fixture ∧ r.z = (data.claims id).z ∧ r.input = data.input id ∧
      r.profile.directCols = ![3508900, 3508900, 1716566] :=
  ⟨rfl, rfl, rfl, (data.claims id).direct_columns (data.input id)⟩

variable (a : Producer Id Seed n) (setup : W24.SetupVector)

theorem query_counts (seed : Seed) : (run data.policy a setup seed).Bound 5567 1039 := by
  have cap := data.lengths.2
  exact (check_counts data.policy _ (a.limit setup seed)).mono (by omega) (by omega)

theorem measured_ten [NeZero n] [Finite Id] [Fintype Seed] [Nonempty Seed]
    (stream : W24.Lazy.StreamFees) (fees : W24.SolverFees)
    (pin : Factored.Small.Sealed.Pinned setup) :
    let cfg := data.policy
    let r := cfg.config.registry
    let p := reduction cfg a
    (∀ i j, Starstream.AtSetup.kernelSuccess r (p i) (budget n stream) fees setup j ≤ 1 / 2 ^ 23) →
    (∀ i, Starstream.AtSetup.game r (p i) (budget n stream) setup (Starstream.HasHit r) ≤ 1 / 2 ^ 19) →
    Global.game cfg.registry p stream setup (Global.StateWin cfg.registry) ≤ 1 / 2 ^ 13 →
    Global.game cfg.registry p stream setup (Global.ChainWin cfg.registry) ≤ 1 / 2 ^ 13 →
    Global.game cfg.registry p stream setup (Global.RoundWin cfg.registry) ≤ 1 / 2 ^ 13 →
    (1 ≤ n ∧ n ≤ 8) ∧
    (∀ seed, (run cfg a setup seed).Bound 5567 1039) ∧
    W24.Priced.cap (W24.HistoryCost.index n) ≤ 2093548973739879191834394624 ∧
    W24.HistoryCost.fuel n ≤ 16748391789919033534675156992 ∧
    (falseAcceptance cfg a setup ≤ missedRecovery cfg a setup ∧
      missedRecovery cfg a setup ≤ 1 / 2 ^ 200 + 465 / 2 ^ 20 ∧
      missedRecovery cfg a setup < 1 / 2 ^ 10 ∧ falseAcceptance cfg a setup < 1 / 2 ^ 10) ∧
    (∀ i coins, (Starstream.reporter r (p i) (budget n stream) setup coins).cost ≤ time n stream) ∧
    (∀ i j matrix coins, (Starstream.solver r (p i) (budget n stream) fees j matrix coins).cost ≤
      fees.embed j + 1 + (fees.report j + 1 + time n stream)) ∧
    ∀ coins, (Global.reporter cfg.registry p stream setup coins).cost ≤ W24.HistoryObserver.time stream n := by
  intro cfg r p msis lane state chain round
  obtain ⟨⟨cover, bound, strict, sound⟩, costs⟩ :=
    work_factor pin cfg a stream fees msis lane state chain round
  have loss := bound.trans (Starstream.HistoryLoss.ceiling_mono data.lengths.2)
  rw [Starstream.HistoryLoss.ceiling_eight] at loss
  have unit := W24.HistoryCost.cap_mono (W24.HistoryCost.index_mono data.lengths.2)
  have joint := W24.HistoryCost.fuel_mono data.lengths.2
  exact ⟨data.lengths, data.query_counts a setup, unit.trans W24.HistoryCost.small.1.le,
    joint.trans W24.HistoryCost.small.2.le, ⟨cover, loss, strict, sound⟩, costs⟩

end Small
end
end ProtogaLattice.Akita.Fresh24.History

#audit_axioms ProtogaLattice.Akita.Fresh24.History.Small.lengths
#audit_axioms ProtogaLattice.Akita.Fresh24.History.Small.contents
#audit_axioms ProtogaLattice.Akita.Fresh24.History.Small.query_counts
#audit_axioms ProtogaLattice.Akita.Fresh24.History.Small.measured_ten
