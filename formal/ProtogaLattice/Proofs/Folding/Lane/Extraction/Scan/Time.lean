import ProtogaLattice.Proofs.Folding.Lane.Extraction.Interactive.ReplayTime
import ProtogaLattice.Proofs.Folding.Lane.Extraction.Scan.Trace

/-!
# Per-input and mean transition bounds for the interactive extractor's prover calls
-/

namespace ProtogaLattice.Exec.IVC.InteractiveGame.Replay

open Protocols.IVC AdaptiveFoldGame RoK ShortScan ShortExtraction Finset Fintype

open scoped BigOperators

attribute [local irreducible] paths Params.nega64ChallengeSet

def maxCalls := 1+5^64+121*2^122

theorem columns_le (seed : List UInt8) (s : Statement seed) (pr : Strategy) (y : Path) :
    columnProbes seed s pr y ≤ 1+5^64 := by
  classical
  unfold columnProbes
  split
  · split
    · unfold Cycle.queries gameCost
      apply Nat.add_le_add_left
      split
      · calc
          _ ≤ (Finset.univ : Finset (Fin Params.nega64ChallengeSet.C.card)).card := Finset.card_filter_le ..
          _ = 5^64 := by rw [Finset.card_univ,Fintype.card_fin,Cycle.count]
      · exact Nat.zero_le _
    · omega
  · omega

noncomputable def traceFor {bits : ℕ → ℕ} (A : Prover bits) (seed : List UInt8)
    (r : Fin (bits (seedBits seed).length) → Bool) (y : ↥paths) (b : Coins) :=
  typedQueries (transcript (A.strategy seed r)) seed (A.statement seed r) y b

theorem trace_cap {bits : ℕ → ℕ} (A : Prover bits) (seed : List UInt8)
    (r : Fin (bits (seedBits seed).length) → Bool) (y : ↥paths) (b : Coins) :
    (traceFor A seed r y b).length ≤ maxCalls := by
  rw [traceFor,typedQueries_length,agrees]
  exact Nat.add_le_add (columns_le ..) (probes_le_cap ..)

theorem trace_mean {bits : ℕ → ℕ} (A : Prover bits) (seed : List UInt8)
    (r : Fin (bits (seedBits seed).length) → Bool) :
    (𝔼 y : ↥paths, 𝔼 b : Coins, ((traceFor A seed r y b).length : ℝ)) ≤ 29772 := by
  simpa only [traceFor,typedQueries_length,Nat.cast_add] using mean_calls seed (A.statement seed r) (A.strategy seed r)

theorem time_mean {Y B : Type} [Fintype Y] [Nonempty Y] [Fintype B] [Nonempty B]
    (cost calls : Y → B → ℕ) (unit : ℕ) (per : ∀ y b, cost y b ≤ calls y b * unit)
    (mean : (𝔼 y : Y, 𝔼 b : B, (calls y b : ℝ)) ≤ 29772) :
    (𝔼 y : Y, 𝔼 b : B, (cost y b : ℝ)) ≤ 29772 * unit := by
  calc
    _ ≤ 𝔼 y : Y, 𝔼 b : B, (calls y b : ℝ) * unit := expect_le_expect fun y _ =>
      expect_le_expect fun b _ => by exact_mod_cast per y b
    _ = (𝔼 y : Y, 𝔼 b : B, (calls y b : ℝ)) * unit := by simp_rw [← Finset.expect_mul]
    _ ≤ _ := mul_le_mul_of_nonneg_right mean (Nat.cast_nonneg _)

noncomputable def transitions {bits : ℕ → ℕ} (wire : Wire) (A : Prover bits) {play : MachineProfile}
    {replay : Run (fun _ => 0)} (cert : ExpectedTime play.time (fun _ => 0) replay)
    (seed : List UInt8) (r : Fin (bits (seedBits seed).length) → Bool) (y : ↥paths) (b : Coins) : ℕ :=
  ((traceFor A seed r y b).map fun q => cert.steps (input (bits:=bits) wire seed r q.val) Fin.elim0).sum

/-- Only transitions inside the admitted prover's replay machine are counted. A per-input
bound holds even with the public path and extractor coins fixed. The smaller coefficient
uses the original experiment's distribution over both. -/
def ScanTime (wire : Wire) (choose play : MachineProfile) : Prop :=
  ∀ (bits : ℕ → ℕ) (A : Prover bits), A.admitted wire choose play →
    ∃ (replay : Run (fun _ => 0)) (cert : ExpectedTime play.time (fun _ => 0) replay),
      controlSize cert.machine.tm ≤ play.control ∧ ∀ seed r (reference : Path),
        let unit := (replayBudget (pathWidth wire) play).eval (input (bits:=bits) wire seed r reference).length
        (∀ y b, (∀ q ∈ traceFor A seed r y b, read (bits:=bits) wire replay seed r q.val = some (transcript (A.strategy seed r) q.val)) ∧
          transitions wire A (play:=play) cert seed r y b ≤ maxCalls * unit) ∧
        (𝔼 y : ↥paths, 𝔼 b : Coins, (transitions wire A (play:=play) cert seed r y b : ℝ)) ≤ 29772 * unit

theorem scan_time (wire : Wire) (choose play : MachineProfile) : ScanTime wire choose play := by
  intro bits A admitted
  obtain ⟨replay,cert,control,run⟩ := bounded_replays wire A choose play admitted
  refine ⟨replay,cert,control,fun seed r reference => ?_⟩
  have per (y : ↥paths) (b : Coins) := run seed r reference (traceFor A seed r y b)
  constructor
  · intro y b
    exact ⟨(per y b).1,(per y b).2.trans (Nat.mul_le_mul_right _ (trace_cap A seed r y b))⟩
  · have : Nonempty ↥paths := paths_nonempty.to_subtype
    exact time_mean _ _ _ (fun y b => (per y b).2) (trace_mean A seed r)

end ProtogaLattice.Exec.IVC.InteractiveGame.Replay
