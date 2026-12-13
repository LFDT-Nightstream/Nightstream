import W24LinkedSecurity
import W24ShortSecurity
import W24EnvelopeSecurity
import W24PieceSecurity

/-! # Akita Theorem 10.45 for the DR-034 Small Starstream verifier -/

namespace ProtogaLattice.Claims.AkitaSmall

open ProtogaLattice.Akita.Fresh24
open Starstream (Program Budget Limited matrixSuccess game probability
  falseAcceptance MissExecution Accept Success)
open Starstream.Work (budget time)
open Factored.Small (Attack chance FalseSubmission program)
attribute [local instance] Exec.Circuit.fact_nonSquare_v1

attribute [local instance low] Classical.propDecidable
set_option maxRecDepth 16384
set_option synthInstance.maxSize 512
set_option maxHeartbeats 1200000

variable {Id Seed : Type} [Finite Id] [Fintype Seed] [Nonempty Seed]
    (registry : Id → Compact.Statement) (attack : Attack Id Seed)
    (prover : Program Id Seed) (prices : Budget) (fees : W24.SolverFees)

/-- Two linked WASM pairs and an interleaving run share one kind-17
opening. The reduction uses independent challenge and digest oracles. -/
theorem linked_packet_ten [Nonempty Id] (cfg : Pieces.V2.Linked.Verifier.Protocol Id)
    (a : Pieces.V2.Linked.Verifier.Producer Id Seed)
    (s : W24.SetupVector) (stream : W24.Lazy.StreamFees)
    (pin : Factored.Small.Sealed.Pinned s) :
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
      fees.embed i + 1 + (fees.report i + 1 + Factored.Small.Ideal.extendedTime stream) :=
  Pieces.V2.Linked.Verifier.work_factor pin cfg a stream fees

/-- The original kind-17 verifier uses independent challenge and terminal
digest oracles. The loss includes collisions and unrecorded inputs from
Akita Lemma 10.47. -/
theorem short_ten [Nonempty Id] (cfg : Factored.Small.Ideal.Protocol Id)
    (a : Factored.Small.Ideal.Short.Producer Id Seed)
    (s : W24.SetupVector) (stream : W24.Lazy.StreamFees)
    (pin : Factored.Small.Sealed.Pinned s) :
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
      fees.embed i + 1 + (fees.report i + 1 + Factored.Small.Ideal.extendedTime stream) :=
  Factored.Small.Ideal.Short.work_factor pin cfg a stream fees

/-- The verifier reconstructs the pages from a kind-17 body and two disclosed
terminal hash inputs using 568 ideal queries (DR-037). -/
theorem envelope_ten (cfg : Factored.Small.Ideal.Protocol Id)
    (a : Factored.Small.Ideal.Raw.Producer Id Seed)
    (s : W24.SetupVector) (stream : W24.Lazy.StreamFees)
    (pin : Factored.Small.Sealed.Pinned s) :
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
      fees.embed i + 1 + (fees.report i + 1 + Factored.Small.Ideal.extendedTime stream) :=
  Factored.Small.Ideal.Raw.work_factor pin cfg a stream fees

/-- Under Akita Theorem 10.45's independent full-prefix challenges, the original
adversary submits the sealed proof and the public pages used to address it.
The fixed setup and the declared work charges apply to all reductions. -/
theorem ideal_ten (cfg : Factored.Small.Ideal.Protocol Id)
    (a : Factored.Small.Ideal.Adversary Id Seed)
    (s : W24.SetupVector) (stream : W24.Lazy.StreamFees)
    (pin : Factored.Small.Sealed.Pinned s) :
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
      fees.embed i + 1 + (fees.report i + 1 + time stream) :=
  Factored.Small.Ideal.work_factor pin cfg a stream fees

/-- One typed W24 opening covers two consecutive coordinator pieces,
two consecutive UTXO pieces and one interleaving piece (DR-034). -/
theorem linked_ten (r : Id → Pieces.V2.Registered) (s : W24.SetupVector) (stream : W24.Lazy.StreamFees)
    (work : Starstream.Work.Registration prover)
    (msis : ∀ i : W24.Index, Starstream.AtSetup.matrixSuccess r prover (budget stream) fees s i ≤ 1 / 2 ^ 18)
    (lane : Starstream.AtSetup.game r prover (budget stream) s (Pieces.V2.lane r) ≤ 1 / 2 ^ 13)
    (state : Starstream.AtSetup.game r prover (budget stream) s (Pieces.V2.state r) ≤ 1 / 2 ^ 13)
    (chain : Starstream.AtSetup.game r prover (budget stream) s (Pieces.V2.chain r) ≤ 1 / 2 ^ 13)
    (eta : Starstream.AtSetup.game r prover (budget stream) s (Pieces.V2.eta r) ≤ 1 / 2 ^ 13) :
    Starstream.AtSetup.falseAcceptance r prover s ≤ Starstream.AtSetup.miss r prover s ∧
    Starstream.AtSetup.miss r prover s ≤ 189 / 2 ^ 18 ∧
    Starstream.AtSetup.falseAcceptance r prover s < 1 / 2 ^ 10 :=
  Pieces.V2.ten_bit r prover s stream fees work msis lane state chain eta

/-- DR-034 kind 17 with sealed replay and matching ideal transcript fields.
The solver and packet hypotheses concern this setup, including its other matrix views. -/
theorem sealed_ten (s : W24.SetupVector) (stream : W24.Lazy.StreamFees)
    (work : Starstream.Work.Registration (program attack))
    (msis : ∀ i : W24.Index, Starstream.AtSetup.matrixSuccess registry (program attack) (budget stream) fees s i ≤ 1 / 2 ^ 18)
    (lane : Starstream.AtSetup.game registry (program attack) (budget stream) s (Compact.lane registry) ≤ 1 / 2 ^ 13)
    (state : Starstream.AtSetup.game registry (program attack) (budget stream) s (Compact.state registry) ≤ 1 / 2 ^ 13)
    (chain : Starstream.AtSetup.game registry (program attack) (budget stream) s (Compact.chain registry) ≤ 1 / 2 ^ 13)
    (eta : Starstream.AtSetup.game registry (program attack) (budget stream) s (Compact.eta registry) ≤ 1 / 2 ^ 13) :
    Factored.Small.Sealed.falseAcceptance registry attack s ≤ Factored.Small.Sealed.missedRecovery registry attack s ∧
    Factored.Small.Sealed.missedRecovery registry attack s ≤ 189 / 2 ^ 18 ∧
    Factored.Small.Sealed.falseAcceptance registry attack s < 1 / 2 ^ 10 :=
  Factored.Small.Sealed.ten_bit registry attack s stream fees work msis lane state chain eta

/-- DR-034 kind 17 with DR-035 compact rows and a clear typed Akita suffix.
The submitted bytes supply the application, commitment and value. The proof
charges the projected prover on the original oracle table. -/
theorem factored_ten
    (bound : ∀ s seed, (attack s seed).QueryBound prices.queries)
    (msis : ∀ i : W24.Index, matrixSuccess registry (program attack) prices fees i ≤ 1 / 2 ^ 18)
    (lane : game registry (program attack) prices (Compact.lane registry) ≤ 1 / 2 ^ 13)
    (state : game registry (program attack) prices (Compact.state registry) ≤ 1 / 2 ^ 13)
    (chain : game registry (program attack) prices (Compact.chain registry) ≤ 1 / 2 ^ 13)
    (eta : game registry (program attack) prices (Compact.eta registry) ≤ 1 / 2 ^ 13) :
    chance attack (FalseSubmission registry) ≤ probability (MissExecution registry (program attack)) ∧
    probability (MissExecution registry (program attack)) ≤ 189 / 2 ^ 18 ∧
    chance attack (FalseSubmission registry) < 1 / 2 ^ 10 :=
  Factored.Small.ten_bit registry attack prices fees bound msis lane state chain eta

/-- Original false acceptance and joint failure to recover all three compact executions.
The matrix, hash and Nebula assumptions refer to the stopped reductions at the supplied prices. -/
theorem compact_ten
    (limited : Limited prover prices.queries)
    (msis : ∀ i : W24.Index, matrixSuccess registry prover prices fees i ≤ 1 / 2 ^ 18)
    (lane : game registry prover prices (Compact.lane registry) ≤ 1 / 2 ^ 13)
    (state : game registry prover prices (Compact.state registry) ≤ 1 / 2 ^ 13)
    (chain : game registry prover prices (Compact.chain registry) ≤ 1 / 2 ^ 13)
    (eta : game registry prover prices (Compact.eta registry) ≤ 1 / 2 ^ 13) :
    falseAcceptance registry prover ≤ probability (MissExecution registry prover) ∧
    probability (MissExecution registry prover) ≤ 189 / 2 ^ 18 ∧
    falseAcceptance registry prover < 1 / 2 ^ 10 :=
  Compact.ten_bit registry prover prices fees limited msis lane state chain eta

/-- The compact reduction at 1,023 queries with its reporter and solver limits.
The work registration charges declared costs for preparation, input, advice and local computation. -/
theorem compact_work (stream : W24.Lazy.StreamFees)
    (work : Starstream.Work.Registration prover)
    (msis : ∀ i : W24.Index, matrixSuccess registry prover (budget stream) fees i ≤ 1 / 2 ^ 18)
    (lane : game registry prover (budget stream) (Compact.lane registry) ≤ 1 / 2 ^ 13)
    (state : game registry prover (budget stream) (Compact.state registry) ≤ 1 / 2 ^ 13)
    (chain : game registry prover (budget stream) (Compact.chain registry) ≤ 1 / 2 ^ 13)
    (eta : game registry prover (budget stream) (Compact.eta registry) ≤ 1 / 2 ^ 13) :
    falseAcceptance registry prover < 1 / 2 ^ 10 ∧
    probability (Accept registry prover) - 189 / 2 ^ 18 ≤ probability (Success registry prover) ∧
    (∀ s coins, (Starstream.reporter registry prover (budget stream) s coins).cost ≤ time stream) ∧
    ∀ i matrix coins, (Starstream.solver registry prover (budget stream) fees i matrix coins).cost ≤
      fees.embed i + 1 + (fees.report i + 1 + time stream) :=
  Compact.work_factor registry prover fees stream work msis lane state chain eta

end ProtogaLattice.Claims.AkitaSmall
