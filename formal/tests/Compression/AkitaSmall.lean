import W24LinkedDigest
import W24LinkedSupport
import W24ShortSupport
import ProtogaLattice.Claims.Compression.AkitaSmall
import W24SetupLaw
import W24PageExpand
import W24FactoredCompleteSupport
import tests.Meta.AxiomAudit

/-! # Akita Theorem 10.45 and DR-034 Small proof boundaries -/

namespace ProtogaLattice.Tests.AkitaSmall

open ProtogaLattice.Akita.Fresh24
open Starstream (Oracle matrixSuccess game probability MissExecution)
open Starstream.Work (budget time)
open Factored.Small (Attack chance program FalseSubmission)
open scoped BigOperators
attribute [local instance] Exec.Circuit.fact_nonSquare_v1
attribute [local instance low] Classical.propDecidable
set_option maxRecDepth 16384
set_option synthInstance.maxSize 512
set_option maxHeartbeats 1200000

/-- Two linked WASM pairs and an interleaving run share one kind-17
opening. The reduction uses independent challenge and digest oracles. -/
def LinkedPacketTen : Prop :=
  ∀ {Id Seed : Type} [Finite Id] [Fintype Seed] [Nonempty Id] [Nonempty Seed] (fees : W24.SolverFees)
    (cfg : Pieces.V2.Linked.Verifier.Protocol Id) (a : Pieces.V2.Linked.Verifier.Producer Id Seed)
    (s : W24.SetupVector) (stream : W24.Lazy.StreamFees),
    Factored.Small.Sealed.Pinned s →
    let r := cfg.registry
    let p := Pieces.V2.Linked.Verifier.reduction cfg a
    (∀ i : W24.Index, Starstream.AtSetup.matrixSuccess r p (Factored.Small.Ideal.extended stream) fees s i ≤ 1 / 2 ^ 18) →
    Starstream.AtSetup.game r p (Factored.Small.Ideal.extended stream) s (Pieces.V2.lane r) ≤ 1 / 2 ^ 13 →
    Starstream.AtSetup.game r p (Factored.Small.Ideal.extended stream) s (Pieces.V2.state r) ≤ 1 / 2 ^ 13 →
    Starstream.AtSetup.game r p (Factored.Small.Ideal.extended stream) s (Pieces.V2.chain r) ≤ 1 / 2 ^ 13 →
    Starstream.AtSetup.game r p (Factored.Small.Ideal.extended stream) s (Pieces.V2.eta r) ≤ 1 / 2 ^ 13 →
    Pieces.V2.Linked.Verifier.falseAcceptance cfg a s ≤ Pieces.V2.Linked.Verifier.missedRecovery cfg a s ∧
    Pieces.V2.Linked.Verifier.missedRecovery cfg a s ≤ 1 / 2 ^ 200 + 189 / 2 ^ 18 ∧
    Pieces.V2.Linked.Verifier.falseAcceptance cfg a s < 1 / 2 ^ 10 ∧
    (∀ coins, (Starstream.reporter r p (Factored.Small.Ideal.extended stream) s coins).cost ≤ Factored.Small.Ideal.extendedTime stream) ∧
    ∀ i matrix coins, (Starstream.solver r p (Factored.Small.Ideal.extended stream) fees i matrix coins).cost ≤
      fees.embed i + 1 + (fees.report i + 1 + Factored.Small.Ideal.extendedTime stream)

theorem linkedPacketTen : LinkedPacketTen :=
  fun fees cfg a s stream => Claims.AkitaSmall.linked_packet_ten fees cfg a s stream

/-- The original kind-17 verifier uses independent challenge and terminal
digest oracles. The loss includes collisions and unrecorded inputs from
Akita Lemma 10.47. -/
def ShortTen : Prop :=
  ∀ {Id Seed : Type} [Finite Id] [Fintype Seed] [Nonempty Id] [Nonempty Seed] (fees : W24.SolverFees)
    (cfg : Factored.Small.Ideal.Protocol Id) (a : Factored.Small.Ideal.Short.Producer Id Seed)
    (s : W24.SetupVector) (stream : W24.Lazy.StreamFees),
    Factored.Small.Sealed.Pinned s →
    let r := cfg.registry
    let p := Factored.Small.Ideal.Short.reduction cfg a
    (∀ i : W24.Index, Starstream.AtSetup.matrixSuccess r p (Factored.Small.Ideal.extended stream) fees s i ≤ 1 / 2 ^ 18) →
    Starstream.AtSetup.game r p (Factored.Small.Ideal.extended stream) s (Compact.lane r) ≤ 1 / 2 ^ 13 →
    Starstream.AtSetup.game r p (Factored.Small.Ideal.extended stream) s (Compact.state r) ≤ 1 / 2 ^ 13 →
    Starstream.AtSetup.game r p (Factored.Small.Ideal.extended stream) s (Compact.chain r) ≤ 1 / 2 ^ 13 →
    Starstream.AtSetup.game r p (Factored.Small.Ideal.extended stream) s (Compact.eta r) ≤ 1 / 2 ^ 13 →
    Factored.Small.Ideal.Short.falseAcceptance cfg a s ≤ Factored.Small.Ideal.Short.missedRecovery cfg a s ∧
    Factored.Small.Ideal.Short.missedRecovery cfg a s ≤ 1 / 2 ^ 200 + 189 / 2 ^ 18 ∧
    Factored.Small.Ideal.Short.falseAcceptance cfg a s < 1 / 2 ^ 10 ∧
    (∀ coins, (Starstream.reporter r p (Factored.Small.Ideal.extended stream) s coins).cost ≤ Factored.Small.Ideal.extendedTime stream) ∧
    ∀ i matrix coins, (Starstream.solver r p (Factored.Small.Ideal.extended stream) fees i matrix coins).cost ≤
      fees.embed i + 1 + (fees.report i + 1 + Factored.Small.Ideal.extendedTime stream)

theorem shortTen : ShortTen :=
  fun fees cfg a s stream => Claims.AkitaSmall.short_ten fees cfg a s stream

/-- The verifier reconstructs the pages from a kind-17 body and two disclosed
terminal hash inputs using 568 ideal queries (DR-037). -/
def EnvelopeTen : Prop :=
  ∀ {Id Seed : Type} [Finite Id] [Fintype Seed] [Nonempty Seed] (fees : W24.SolverFees)
    (cfg : Factored.Small.Ideal.Protocol Id) (a : Factored.Small.Ideal.Raw.Producer Id Seed)
    (s : W24.SetupVector) (stream : W24.Lazy.StreamFees),
    Factored.Small.Sealed.Pinned s →
    let r := cfg.registry
    let p := Factored.Small.Ideal.Raw.reduction cfg a
    (∀ i : W24.Index, Starstream.AtSetup.matrixSuccess r p (Factored.Small.Ideal.extended stream) fees s i ≤ 1 / 2 ^ 18) →
    Starstream.AtSetup.game r p (Factored.Small.Ideal.extended stream) s (Compact.lane r) ≤ 1 / 2 ^ 13 →
    Starstream.AtSetup.game r p (Factored.Small.Ideal.extended stream) s (Compact.state r) ≤ 1 / 2 ^ 13 →
    Starstream.AtSetup.game r p (Factored.Small.Ideal.extended stream) s (Compact.chain r) ≤ 1 / 2 ^ 13 →
    Starstream.AtSetup.game r p (Factored.Small.Ideal.extended stream) s (Compact.eta r) ≤ 1 / 2 ^ 13 →
    Factored.Small.Ideal.Raw.falseAcceptance cfg a s ≤ Factored.Small.Ideal.Raw.missedRecovery cfg a s ∧
    Factored.Small.Ideal.Raw.missedRecovery cfg a s ≤ 189 / 2 ^ 18 ∧
    Factored.Small.Ideal.Raw.falseAcceptance cfg a s < 1 / 2 ^ 10 ∧
    (∀ coins, (Starstream.reporter r p (Factored.Small.Ideal.extended stream) s coins).cost ≤ Factored.Small.Ideal.extendedTime stream) ∧
    ∀ i matrix coins, (Starstream.solver r p (Factored.Small.Ideal.extended stream) fees i matrix coins).cost ≤
      fees.embed i + 1 + (fees.report i + 1 + Factored.Small.Ideal.extendedTime stream)

theorem envelopeTen : EnvelopeTen :=
  fun fees cfg a s stream => Claims.AkitaSmall.envelope_ten fees cfg a s stream

/-- One adaptive program submits the kind-17 proof and pages to the ideal W24 verifier at the certified setup. -/
def IdealTen : Prop :=
  ∀ {Id Seed : Type} [Finite Id] [Fintype Seed] [Nonempty Seed] (fees : W24.SolverFees)
    (cfg : Factored.Small.Ideal.Protocol Id) (a : Factored.Small.Ideal.Adversary Id Seed)
    (s : W24.SetupVector) (stream : W24.Lazy.StreamFees),
    Factored.Small.Sealed.Pinned s →
    let r := cfg.registry
    let p := program (Factored.Small.Ideal.compiled a)
    (∀ i : W24.Index, Starstream.AtSetup.matrixSuccess r p (budget stream) fees s i ≤ 1 / 2 ^ 18) →
    Starstream.AtSetup.game r p (budget stream) s (Compact.lane r) ≤ 1 / 2 ^ 13 →
    Starstream.AtSetup.game r p (budget stream) s (Compact.state r) ≤ 1 / 2 ^ 13 →
    Starstream.AtSetup.game r p (budget stream) s (Compact.chain r) ≤ 1 / 2 ^ 13 →
    Starstream.AtSetup.game r p (budget stream) s (Compact.eta r) ≤ 1 / 2 ^ 13 →
    Factored.Small.Ideal.falseAcceptance cfg a s ≤ Factored.Small.Ideal.missedRecovery cfg a s ∧
    Factored.Small.Ideal.missedRecovery cfg a s ≤ 189 / 2 ^ 18 ∧
    Factored.Small.Ideal.falseAcceptance cfg a s < 1 / 2 ^ 10 ∧
    (∀ coins, (Starstream.reporter r p (budget stream) s coins).cost ≤ time stream) ∧
    ∀ i matrix coins, (Starstream.solver r p (budget stream) fees i matrix coins).cost ≤
      fees.embed i + 1 + (fees.report i + 1 + time stream)

theorem idealTen : IdealTen :=
  fun fees cfg a s stream => Claims.AkitaSmall.ideal_ten fees cfg a s stream

/-- Two linked pairs of WASM pieces and one interleaving piece use one typed W24 opening. -/
def LinkedTen : Prop :=
  ∀ {Id Seed : Type} [Finite Id] [Fintype Seed] [Nonempty Seed] (prover : Starstream.Program Id Seed)
    (fees : W24.SolverFees) (r : Id → Pieces.V2.Registered) (s : W24.SetupVector) (stream : W24.Lazy.StreamFees),
    Starstream.Work.Registration prover →
    (∀ i : W24.Index, Starstream.AtSetup.matrixSuccess r prover (budget stream) fees s i ≤ 1 / 2 ^ 18) →
    Starstream.AtSetup.game r prover (budget stream) s (Pieces.V2.lane r) ≤ 1 / 2 ^ 13 →
    Starstream.AtSetup.game r prover (budget stream) s (Pieces.V2.state r) ≤ 1 / 2 ^ 13 →
    Starstream.AtSetup.game r prover (budget stream) s (Pieces.V2.chain r) ≤ 1 / 2 ^ 13 →
    Starstream.AtSetup.game r prover (budget stream) s (Pieces.V2.eta r) ≤ 1 / 2 ^ 13 →
    Starstream.AtSetup.falseAcceptance r prover s ≤ Starstream.AtSetup.miss r prover s ∧
    Starstream.AtSetup.miss r prover s ≤ 189 / 2 ^ 18 ∧
    Starstream.AtSetup.falseAcceptance r prover s < 1 / 2 ^ 10

theorem linkedTen : LinkedTen :=
  fun prover fees r s stream => Claims.AkitaSmall.linked_ten prover fees r s stream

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

#audit_axioms ProtogaLattice.Akita.Fresh24.Factored.Small.Ideal.Short.acceptance_pos
#audit_axioms ProtogaLattice.Akita.Fresh24.Factored.Small.Ideal.Short.verify_sha_iff
#audit_axioms ProtogaLattice.Akita.Fresh24.Pieces.V2.Linked.Verifier.acceptance_pos
#audit_axioms ProtogaLattice.Akita.Fresh24.Pieces.V2.Linked.Verifier.Result.verify_sha_iff
#audit_axioms ProtogaLattice.Akita.Fresh24.Pieces.V2.Linked.Verifier.Result.original_header

#audit_axioms ProtogaLattice.Tests.AkitaSmall.linkedPacketTen
#audit_axioms ProtogaLattice.Tests.AkitaSmall.shortTen
#audit_axioms ProtogaLattice.Tests.AkitaSmall.envelopeTen
#audit_axioms ProtogaLattice.Tests.AkitaSmall.idealTen
#audit_axioms ProtogaLattice.Tests.AkitaSmall.linkedTen
#audit_axioms ProtogaLattice.Tests.AkitaSmall.sealedTen
#audit_axioms ProtogaLattice.Tests.AkitaSmall.compactTen
#audit_axioms ProtogaLattice.Tests.AkitaSmall.projection
#audit_axioms ProtogaLattice.Tests.AkitaSmall.pageLaw
#audit_axioms ProtogaLattice.Akita.Fresh24.Factored.Small.opening_of_recovery
#audit_axioms ProtogaLattice.Akita.Fresh24.Factored.Small.rejects_changed_input
#audit_axioms ProtogaLattice.Akita.Fresh24.Factored.Argument.positive_opening
#audit_axioms ProtogaLattice.Akita.Fresh24.Pages.replay_iff
