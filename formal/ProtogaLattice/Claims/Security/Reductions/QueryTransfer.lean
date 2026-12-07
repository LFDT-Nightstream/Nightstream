import ProtogaLattice.Claims.Security.Open.Security
import ProtogaLattice.Proofs.Compression.Akita.Root.OracleComparison

/-! # Sampling and query transfer -/

namespace ProtogaLattice.Claims.Security

open ProtogaLattice.Protocols.IVC

open ProtogaLattice.Exec.IVC.AdaptiveFoldGame

open ProtogaLattice.Exec.Circuit ProtogaLattice.Exec.IVC.Lane

attribute [local instance] fact_nonSquare_v1

open Exec.IVC.InteractiveGame
open scoped BigOperators

open ProtogaLattice.Exec.IVC.Lane ProtogaLattice.Exec.Circuit ProtogaLattice.Compression.Game

open Exec.IVC CompressedOneStepLoss CompressedArgument CompressedVerifiedFile

/-- Conditional on successful decoding, the eight uniform u64 candidates produce the
uniform distribution on triples of extension-field coefficients. -/
theorem kind15_pool_distribution (s : Finset AkitaPoolCount.Weights) :
    ((AkitaPoolCount.received s).card : ℝ) / (AkitaPoolCount.received Finset.univ).card =
      Compression.Lib.density s :=
  AkitaPoolCount.conditional_law s

/-- Probability that fewer than six of eight independent uniform u64 words are canonical. -/
theorem kind15_pool_rejection :
    AkitaPoolCount.rejectionRate < 1 / ((2^168 : ℕ) : ℝ) :=
  AkitaPoolCount.rejection_density

/-- With a discrepancy fixed for each input, at most Q/(4 q²) of the comparison game's
runs find a nonzero discrepancy that passes grinding and cancels. Each fresh key draws nine
independent words. Repeated keys receive their earlier answer. -/
theorem kind15_uniform_queries (predict : Bytes → AkitaPoolCount.Weights)
    (ask : AkitaRootQueries.History → Option Bytes) (q : ℕ) (s : Strategy AkitaRootQueries.History) :
    prob s (AkitaRootQueries.queries predict ask q []) (fun log => ¬ AkitaRootQueries.Clean predict log) ≤
      q * (1 / (4 * (Params.v1Modulus : ℝ)^2)) :=
  AkitaRootQueries.any_query predict ask q s

/-- Arithmetic threshold at which the root cancellation allowance exceeds a probability of 2⁻¹⁰⁰. -/
theorem kind15_query_budget_100 (queries : ℕ) :
    (queries : ℝ) * (1 / (4 * (Params.v1Modulus : ℝ)^2)) ≤ 1 / 2^100 ↔ queries < 2^30 :=
  AkitaRootQueries.budget_100 queries

/-- One-step transfer for budgeted provers given a coupling to at most q adaptive Akita
queries. Unmatched 72-byte replies and changed discrepancies are charged on incorrect
openings. The other terms cover physical partials, outer draws and state-hash collisions. -/
theorem kind15_query_transfer {e k : ℕ} (K : Registry e k) (remaining : AkitaReplayedRoot.RemainingVerifier)
    (fixed : K.verifyOpening = AkitaRootVerifier.verify (AkitaReplayedRoot.checkDraw remaining))
    (c : Fin k) (seed : Fin 32 → UInt8) (registered : K.seed = List.ofFn seed)
    (fits : V1LaneFits K.h8 (K.blocks c) (K.spans c))
    (covered : (K.blocks c).FitsSpans (K.spans c)) (one : (K.statements c).steps = 1)
    (wf : Compression.Verifier.WellFormed (K.setup.argParams (CompressedPrefix.Statement.steps ∘ K.statements)))
    (small : ∀ i, 2 ^ ((K.setup.layout (CompressedPrefix.Statement.steps ∘ K.statements)).witness i).vars < Params.v1Modulus)
    (size : ∀ i, ((K.setup.layout (CompressedPrefix.Statement.steps ∘ K.statements)).witness i).vars - 6 ≤
      (K.setup.layout (CompressedPrefix.Statement.steps ∘ K.statements)).keyBlockVars)
    (budget : MachineProfile) (queries q : ℕ) (missing unmatched changed replay collision ε : ℝ)
    (events : AkitaQueryTransfer.EventBounds K c budget q missing unmatched changed replay collision)
    (total : missing + (unmatched + changed + q * (1 / (4 * (Params.v1Modulus : ℝ)^2))) + replay + collision ≤ ε) :
    OpenSecurity.compressed_opening_transfer K.h8 seed K.blocks K.spans
      (CompressedOneStepTransfer.setupAt K registered) (CompressedOneStepTransfer.verifyAt K registered) c budget queries ε :=
  AkitaQueryTransfer.transfer K remaining fixed c seed registered fits covered one wf small size budget queries q
    missing unmatched changed replay collision ε events total

/-- One-step transfer for a supplied plan with q root queries and at most one final root query derived from its submission.
The sponge hypothesis bounds the excess probability of cancellation on the deployed replies. -/
theorem kind15_sponge_transfer {e k : ℕ} (K : Registry e k) (remaining : AkitaReplayedRoot.RemainingVerifier)
    (fixed : K.verifyOpening = AkitaRootVerifier.verify (AkitaReplayedRoot.checkDraw remaining))
    (c : Fin k) (seed : Fin 32 → UInt8) (registered : K.seed = List.ofFn seed)
    (fits : V1LaneFits K.h8 (K.blocks c) (K.spans c))
    (covered : (K.blocks c).FitsSpans (K.spans c)) (one : (K.statements c).steps = 1)
    (wf : Compression.Verifier.WellFormed (K.setup.argParams (CompressedPrefix.Statement.steps ∘ K.statements)))
    (small : ∀ i, 2 ^ ((K.setup.layout (CompressedPrefix.Statement.steps ∘ K.statements)).witness i).vars < Params.v1Modulus)
    (size : ∀ i, ((K.setup.layout (CompressedPrefix.Statement.steps ∘ K.statements)).witness i).vars - 6 ≤
      (K.setup.layout (CompressedPrefix.Statement.steps ∘ K.statements)).keyBlockVars)
    (budget : MachineProfile) (queries q : ℕ) (missing changed sponge replay collision ε : ℝ)
    (events : AkitaRootOracleComparison.EventBounds K c budget q missing changed sponge replay collision)
    (total : missing + (changed + ((q+1 : ℕ) * (1 / (4 * (Params.v1Modulus : ℝ)^2)) + sponge)) + replay + collision ≤ ε) :
    OpenSecurity.compressed_opening_transfer K.h8 seed K.blocks K.spans
      (CompressedOneStepTransfer.setupAt K registered) (CompressedOneStepTransfer.verifyAt K registered) c budget queries ε :=
  AkitaRootOracleComparison.transfer K remaining fixed c seed registered fits covered one wf small size budget queries q
    missing changed sponge replay collision ε events total

/-- For any selected set of accepted files, at most q/2⁵⁷⁶ of its probability can be
covered by exact deployed replies in the ideal query log. Choosing incorrect openings
gives a lower bound on the unmatched term in the one-step transfer. -/
theorem kind15_query_match_limit {e k : ℕ} (K : Registry e k) (remaining : AkitaReplayedRoot.RemainingVerifier)
    (fixed : K.verifyOpening = AkitaRootVerifier.verify (AkitaReplayedRoot.checkDraw remaining))
    {Coins : Type} [Fintype Coins] (raw : Coins → List Bool) (selected : Coins → File K.statements → Prop)
    (q : ℕ) (joint : AkitaQueryTransfer.Coupling Coins q) :
    chance (fun t => K.OnAccepted (raw t) (selected t)) ≤
      (𝔼 p, chance (fun t => K.OnAccepted (raw (joint.coins p t)) fun f =>
        selected (joint.coins p t) f ∧ AkitaQueryCoverage.Unmatched K f (joint.log p t))) + q / ((2^576 : ℕ) : ℝ) :=
  AkitaQueryMatchLimit.coupled_limit K remaining fixed raw selected q joint

end ProtogaLattice.Claims.Security
