import ProtogaLattice.Proofs.Compression.Akita.Query.Coverage

/-!
# One-step compressed-opening transfer with a coupled Akita query log

DR-028 §7. The table and physical-partial sources depend on the admitted machine's coins
and accepted file. The coupling can use extra coins to sample the ideal log.
-/

namespace ProtogaLattice.Exec.IVC.Lane.AkitaQueryTransfer

open Circuit CompressedArgument CompressedVerifiedFile CompressedOneStepLoss Protocols.IVC
open Compression.Game AdaptiveFoldGame AkitaRootVerifier AkitaRootQueries AkitaPoolCount
attribute [local instance] fact_nonSquare_v1
attribute [local irreducible] Duplex.hash LaneIVC.pp deriveKey AkitaReplayedRoot.draw AkitaRootVerifier.read

open scoped BigOperators

/-- A plan fixes the adaptive query chooser and discrepancy predictor before any replies.
The joint sample projects to the machine's uniform coins and has the memoized query law
conditional on each plan. -/
structure Coupling (Coins : Type) [Fintype Coins] (q : ℕ) where
  Plan : Type
  [plans : Fintype Plan]
  [inhabitedPlans : Nonempty Plan]
  Sample : Type
  [samples : Fintype Sample]
  coins : Plan → Sample → Coins
  log : Plan → Sample → History
  predict : Plan → Bytes → Weights
  ask : Plan → History → Option Bytes
  strategy : Plan → Strategy History
  coins_law : ∀ event : Coins → Prop, (𝔼 p, chance (fun t => event (coins p t))) = chance event
  log_law : ∀ p (event : History → Prop), chance (fun t => event (log p t)) =
    prob (strategy p) (AkitaRootQueries.queries (predict p) (ask p) q []) event

attribute [instance] Coupling.plans Coupling.inhabitedPlans Coupling.samples

variable {e k : ℕ} (K : Registry e k)
local notation "ns" => (CompressedPrefix.Statement.steps ∘ K.statements)

def EventBounds (c : Fin k) (budget : MachineProfile) (q : ℕ)
    (missing unmatched changed replay collision : ℝ) : Prop :=
  ∀ (bits : ℕ → ℕ) (A : Run bits), budget.Admits bits A →
    let x := seedBits K.seed
    let Coins := Fin (bits x.length) → Bool
    ∃ (tables : Coins → File K.statements → Table × Table)
      (source : Coins → File K.statements → AkitaRootHistoryLoss.Source) (joint : Coupling Coins q),
      chance (fun t => K.OnAccepted (A x t) fun f =>
        AkitaRootHistoryLoss.Missing K f (tables t f).1 (tables t f).2 (source t f)) ≤ missing ∧
      (𝔼 p, chance (fun t => K.OnAccepted (A x (joint.coins p t)) fun f =>
        ¬ K.OpeningsAgree f (tables (joint.coins p t) f).1 (tables (joint.coins p t) f).2 ∧
        AkitaQueryCoverage.Unmatched K f (joint.log p t))) ≤ unmatched ∧
      (𝔼 p, chance (fun t => K.OnAccepted (A x (joint.coins p t)) fun f =>
        ¬ K.OpeningsAgree f (tables (joint.coins p t) f).1 (tables (joint.coins p t) f).2 ∧
        AkitaQueryCoverage.Changed K f (joint.predict p) (tables (joint.coins p t) f).1 (tables (joint.coins p t) f).2)) ≤ changed ∧
      chance (fun t => K.OnAccepted (A x t) fun f =>
        AkitaRootHistoryLoss.BadReplay K f (tables t f).1 (tables t f).2) ≤ replay ∧
      chance (fun t => K.OnAccepted (A x t) fun f =>
        AkitaRootHistoryLoss.Collision K c f (tables t f).1 (tables t f).2) ≤ collision

theorem transfer (remaining : AkitaReplayedRoot.RemainingVerifier)
    (fixed : K.verifyOpening = verify (AkitaReplayedRoot.checkDraw remaining))
    (c : Fin k) (seed : Fin 32 → UInt8) (registered : K.seed = List.ofFn seed)
    (fits : V1LaneFits K.h8 (K.blocks c) (K.spans c))
    (covered : (K.blocks c).FitsSpans (K.spans c)) (one : (K.statements c).steps = 1)
    (wf : Compression.Verifier.WellFormed (K.setup.argParams ns))
    (small : ∀ i, 2 ^ ((K.setup.layout ns).witness i).vars < Params.v1Modulus)
    (size : ∀ i, ((K.setup.layout ns).witness i).vars - 6 ≤ (K.setup.layout ns).keyBlockVars)
    (budget : MachineProfile) (queries q : ℕ) (missing unmatched changed replay collision ε : ℝ)
    (events : EventBounds K c budget q missing unmatched changed replay collision)
    (total : missing + (unmatched + changed + q * (1 / (4 * (Params.v1Modulus : ℝ)^2))) + replay + collision ≤ ε) :
    ∀ (bits : ℕ → ℕ) (A : Run bits), budget.Admits bits A →
      ∃ st : Strategy (Result (v1Runs K.h8 (List.ofFn seed) K.blocks K.spans)),
        chance (fun t => verifiedFalseHistory K.h8 (List.ofFn seed) K.blocks K.spans (CompressedOneStepTransfer.verifyAt K registered) c
          (A (seedBits (List.ofFn seed)) t)) ≤ prob st (restore (CompressedOneStepTransfer.setupAt K registered).game queries []) (FalseHistory c) + ε := by
  apply AkitaRootHistoryLoss.transfer K remaining fixed c seed registered fits covered one wf small size
    budget queries missing _ replay collision ε _ total
  intro bits A admitted
  obtain ⟨tables,source,joint,failed,miss,change,replayed,collisions⟩ := events bits A admitted
  refine ⟨tables,source,failed,?_,replayed,collisions⟩
  let raw := A (seedBits K.seed)
  let cancel := fun t => K.OnAccepted (raw t) fun f =>
    AkitaRootHistoryLoss.Cancelled K f (tables t f).1 (tables t f).2 (source t f)
  change chance cancel ≤ _
  rw [← joint.coins_law cancel]
  have averaged := Finset.expect_le_expect (s := Finset.univ) fun p _ =>
    AkitaQueryCoverage.cancellation_bound K (joint.predict p) (joint.ask p) q (joint.strategy p)
      (raw ∘ joint.coins p) (tables ∘ joint.coins p) (source ∘ joint.coins p) (joint.log p) (joint.log_law p)
  rw [Finset.expect_add_distrib,Finset.expect_add_distrib,Fintype.expect_const] at averaged
  exact averaged.trans (add_le_add_left (add_le_add miss change) _)

end ProtogaLattice.Exec.IVC.Lane.AkitaQueryTransfer
