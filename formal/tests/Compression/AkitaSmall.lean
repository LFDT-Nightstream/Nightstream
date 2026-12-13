import ProtogaLattice.Claims.Compression.AkitaSmall
import W24SetupLaw
import W24PageExpand
import W24FactoredCompleteSupport
import tests.Meta.AxiomAudit

/-! # Akita Theorem 10.45 and DR-034 Small proof boundaries -/

namespace ProtogaLattice.Tests.AkitaSmall

open ProtogaLattice.Akita.Fresh24
open Starstream (Oracle matrixSuccess game probability MissExecution)
open Starstream.Work (budget)
open Factored.Small (Attack chance program FalseSubmission)
open scoped BigOperators
attribute [local instance] Exec.Circuit.fact_nonSquare_v1
attribute [local instance low] Classical.propDecidable
set_option maxRecDepth 16384

/-- The same setup, tape and oracle fix the kind-17 body and the typed Akita suffix. -/
def CompactTen : Prop :=
  ∀ {Id Seed : Type} [Finite Id] [Fintype Seed] [Nonempty Seed] (registry : Id → Compact.Statement)
    (attack : Attack Id Seed) (stream : W24.Lazy.StreamFees) (fees : W24.SolverFees),
    (∀ s seed, (attack s seed).QueryBound 1023) →
    (∀ i : W24.Index, matrixSuccess registry (program attack) (budget stream) fees i ≤ 1 / 2 ^ 18) →
    game registry (program attack) (budget stream) (Compact.lane registry) ≤ 1 / 2 ^ 13 →
    game registry (program attack) (budget stream) (Compact.state registry) ≤ 1 / 2 ^ 13 →
    game registry (program attack) (budget stream) (Compact.chain registry) ≤ 1 / 2 ^ 13 →
    game registry (program attack) (budget stream) (Compact.eta registry) ≤ 1 / 2 ^ 13 →
    chance attack (FalseSubmission registry) ≤ probability (MissExecution registry (program attack)) ∧
    probability (MissExecution registry (program attack)) ≤ 189 / 2 ^ 18 ∧
    chance attack (FalseSubmission registry) < 1 / 2 ^ 10

theorem compactTen : CompactTen :=
  fun registry attack stream fees =>
    Claims.AkitaSmall.factored_ten registry attack (budget stream) fees

/-- Sealed DR-034 recovery uses one fixed setup and matching ideal transcript fields. -/
def SealedTen : Prop :=
  ∀ {Id Seed : Type} [Finite Id] [Fintype Seed] [Nonempty Seed] (registry : Id → Compact.Statement)
    (attack : Attack Id Seed) (fees : W24.SolverFees) (s : W24.SetupVector) (stream : W24.Lazy.StreamFees),
    Starstream.Work.Registration (program attack) →
    (∀ i : W24.Index, Starstream.AtSetup.matrixSuccess registry (program attack)
      (budget stream) fees s i ≤ 1 / 2 ^ 18) →
    Starstream.AtSetup.game registry (program attack) (budget stream) s (Compact.lane registry) ≤ 1 / 2 ^ 13 →
    Starstream.AtSetup.game registry (program attack) (budget stream) s (Compact.state registry) ≤ 1 / 2 ^ 13 →
    Starstream.AtSetup.game registry (program attack) (budget stream) s (Compact.chain registry) ≤ 1 / 2 ^ 13 →
    Starstream.AtSetup.game registry (program attack) (budget stream) s (Compact.eta registry) ≤ 1 / 2 ^ 13 →
    Factored.Small.Sealed.falseAcceptance registry attack s ≤ Factored.Small.Sealed.missedRecovery registry attack s ∧
    Factored.Small.Sealed.missedRecovery registry attack s ≤ 189 / 2 ^ 18 ∧
    Factored.Small.Sealed.falseAcceptance registry attack s < 1 / 2 ^ 10

theorem sealedTen : SealedTen :=
  fun registry attack fees s stream => Claims.AkitaSmall.sealed_ten registry attack fees s stream

/-- Removing the side output preserves every query and the original proof pages for any oracle. -/
def Projection : Prop :=
  ∀ {Id : Type} (p : Factored.Small.Prover Id) (t : Oracle Id),
    (Factored.Small.project p).queries t = p.queries t ∧
    (Factored.Small.project p).run t = (p.run t).pages

theorem projection : Projection :=
  fun p t => ⟨Factored.Small.project_queries p t, Factored.Small.project_output p t⟩

/-- Under independent uniform words, every successful flat setup has the same weight. -/
def PageLaw : Prop :=
  (0 < Pages.success ∧ Pages.success ≤ 1) ∧
    ∀ score : Pages.Output → ℝ,
      (𝔼 b : Pages.Blocks, if Pages.Good b then score (Pages.vector b) else 0) =
        Pages.success * 𝔼 s, score s

theorem pageLaw : PageLaw := ⟨Pages.success_range, Pages.law⟩

end ProtogaLattice.Tests.AkitaSmall

#audit_axioms ProtogaLattice.Tests.AkitaSmall.sealedTen
#audit_axioms ProtogaLattice.Tests.AkitaSmall.compactTen
#audit_axioms ProtogaLattice.Tests.AkitaSmall.projection
#audit_axioms ProtogaLattice.Tests.AkitaSmall.pageLaw
#audit_axioms ProtogaLattice.Akita.Fresh24.Factored.Small.opening_of_recovery
#audit_axioms ProtogaLattice.Akita.Fresh24.Factored.Small.rejects_changed_input
#audit_axioms ProtogaLattice.Akita.Fresh24.Factored.Argument.positive_opening
#audit_axioms ProtogaLattice.Akita.Fresh24.Pages.replay_iff
