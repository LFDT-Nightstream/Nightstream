import ProtogaLattice.Proofs.Security.Oracle.RetryCost
import ProtogaLattice.Proofs.Folding.Lane.Extraction.Interactive.CompactBound

/-!
# Extractor retry cost and success

ACK21 capped search counts a retry as one call. Time per call and
the success density of any concrete fold extractor are separate obligations.
-/

namespace ProtogaLattice.Claims.Retry

open Finset Fintype ProtogaLattice.RoK

/-- For uniform first-stage coins and independent uniform retries, a minimum of b successful
retry choices on each unresolved win bounds its expected additional queries by |X| / b.
The unconditional bound weights this cost by the first-stage win frequency. -/
theorem expected_queries {α β : Type*} (W : α → Prop) [DecidablePred W]
    (cost : α → ℕ) (good : α → Prop) [DecidablePred good]
    (hit : α → β → Prop) [∀ a, DecidablePred (hit a)] (coins : Finset α)
    (choices : Finset β) (M b : ℕ) (hcoins : coins.Nonempty) (hchoices : choices.Nonempty)
    (hb : 0 < b) (density : ∀ a ∈ coins, W a → ¬ good a → b ≤ #{x ∈ choices | hit a x}) :
    ((∑ z ∈ coins ×ˢ piFinset (fun _ : Fin M => choices), extractCost W cost good hit z : ℕ) : ℚ) /
        (coins.card * (choices.card : ℚ) ^ M) ≤
      ((∑ a ∈ coins, cost a : ℕ) : ℚ) / coins.card +
        ((#{a ∈ coins | W a} : ℚ) / coins.card) * (choices.card / (b : ℚ)) :=
  mean_extractCost_le W cost good hit coins choices M b hcoins hchoices hb density

/-- ACK21 capped search: on winning first-stage tapes with at least b successful retry choices,
at most the indicated number of length-M retry sequences miss every such choice. -/
theorem capped_success {α β : Type*} (W good : α → Prop) [DecidablePred W] [DecidablePred good]
    (hit : α → β → Prop) [∀ a, DecidablePred (hit a)] (coins : Finset α)
    (choices : Finset β) (M b : ℕ) [DecidablePred (ExtractWins W good hit (M := M))]
    (density : ∀ a ∈ coins, W a → ¬ good a → b ≤ #{x ∈ choices | hit a x}) :
    #{a ∈ coins | W a} * #choices ^ M ≤
      #{z ∈ coins ×ˢ piFinset (fun _ : Fin M => choices) | ExtractWins W good hit z} +
      #{a ∈ coins | W a} * (#choices - b) ^ M :=
  card_extractWins_ge W good hit coins choices M b density

open ProtogaLattice.Protocols.IVC ProtogaLattice.Exec.IVC.InteractiveGame
  ProtogaLattice.Exec.IVC.InteractiveGame.CompactBound in
/-- Table-free public-coin fold extraction over `ShortScan`: any uniform `CompactDriver`
family eliminates `TapeTable`'s exponential finite-control blowup (`play.control + driverControl`)
for `interactive_fold` and achieves the proved `29,772`-call experiment-averaged expected
runtime `experimentTimePoly` over `(y ∈ paths, b ∈ Coins)` with loss below `2^-119`. -/
theorem interactive_fold_compact (wire : Wire) (choose play : MachineProfile)
    (driverControl : ℕ) (perCall overhead : Polynomial ℕ)
    (driver : ∀ (bits : ℕ → ℕ) (A : Prover bits), A.admitted wire choose play →
      CompactDriver wire choose play A driverControl perCall overhead) :
    interactive_fold wire choose play
      (worstCaseProfile wire play driverControl perCall overhead) ShortExtraction.loss ∧
    ExperimentInteractiveFold wire choose play (play.control + driverControl)
      (experimentTimePoly wire play perCall overhead) ShortExtraction.loss ∧
    ShortExtraction.loss < 1 / 2 ^ 119 :=
  CompactBound.interactive_fold_compact wire choose play driverControl perCall overhead driver

end ProtogaLattice.Claims.Retry
