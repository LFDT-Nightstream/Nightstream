import ProtogaLattice.Proofs.IVC.Verifier.ClearFile.CachedSubmission

/-! # Cached replay under a single work limit with separately priced reporters -/

namespace ProtogaLattice.Exec.IVC.AdaptiveFoldGame.Kind14Work.Cached
open Protocols.IVC Kind14History CheckpointChosenApplication CheckpointChosenTape
  CheckpointReplayCache Finset Fintype
open scoped Classical BigOperators
attribute [local instance] Circuit.fact_nonSquare_v1
local notation "pinned" => CheckpointDeployedWorld.world

variable (Q L : ℕ) {a : ℕ → ℕ} {A : Run a} (src : ReplaySource A)
local notation "budget" => seven Q single
local notation "raw" => boundedSource budget src

noncomputable def meanExcess : ℝ := 𝔼 z : Seed, 𝔼 t : Tape a, excess L z (raw z t)

noncomputable def frequency (br : Branch) : ℝ :=
  𝔼 z : Seed, 𝔼 t : Tape a, rate L z (raw z t) br

theorem seeded_bound :
    (evidenceChance 32 A falseFile : ℝ) ≤ overrun budget src + 5/3 *
      (meanExcess Q L src + frequency Q L src .state + frequency Q L src .accumulator +
        frequency Q L src .kernel) := by
  apply (cutoff_loss budget src).trans
  apply add_le_add le_rfl
  have accounted : (3/5:ℝ) * cappedChance budget src ≤
      meanExcess Q L src + frequency Q L src .state + frequency Q L src .accumulator +
        frequency Q L src .kernel := by
    unfold cappedChance meanExcess frequency
    simp only [Finset.mul_expect,←expect_add_distrib]
    exact expect_le_expect fun z _ => expect_le_expect fun t _ =>
      file_bound Q L z (raw z t) (capped_bound _ _)
  linarith only [accounted]

noncomputable def bytesAt (br : Branch) (t : Tape a) (h : Coins) : Report :=
  fun z => output L z (raw z t) h br

noncomputable def disagreement (br : Branch) (impl : Tape a → Coins → Report) : ℝ :=
  𝔼 z : Seed, 𝔼 t : Tape a, 𝔼 h : Coins, if impl t h z ≠ bytesAt Q L src br t h z then 1 else 0

def Realized (br : Branch) (price : ℕ) (error : ℝ) : Prop :=
  ∃ impl : Tape a → Coins → Report, (∀ t h, Writes price (impl t h)) ∧
    disagreement Q L src br impl ≤ error

theorem frequency_le (br : Branch) (price : ℕ) (error δ : ℝ)
    (realized : Realized Q L src br price error) (hard : Hard (test br) price δ) :
    frequency Q L src br ≤ error + δ := by
  obtain ⟨impl,admitted,miss⟩ := realized
  apply le_trans _ (add_le_add miss (fixed_tapes impl (test br) admitted hard))
  unfold frequency rate disagreement
  simp only [←expect_add_distrib]
  refine expect_le_expect fun z _ => expect_le_expect fun t _ => expect_le_expect fun h _ => ?_
  by_cases eq : impl t h z = bytesAt Q L src br t h z
  · rw [ite_eq_right (not_not.mpr eq),zero_add,eq]
    exact le_rfl
  · rw [ite_eq_left eq]
    split <;> split <;> norm_num

def reporterPrice (p : ReporterPrices) (br : Branch) : ℕ :=
  match br with
  | .state => p.state (calls Q L .state)
  | .accumulator => p.accumulator (calls Q L .accumulator)
  | .kernel => p.kernel (calls Q L .kernel)

def Sources (w : ℕ) (p : ReporterPrices) (δ : ℝ) (err : Branch → ℝ) : Prop :=
  ∀ profile : MachineProfile, fitsPrice w profile →
    ∀ (bits : ℕ → ℕ) (run : Run bits), TabulatedControl.Admits profile bits run →
    ∃ source : ReplaySource run, overrun budget source + 5/3 * meanExcess Q L source ≤ δ ∧
      ∀ br, Realized Q L source br (reporterPrice Q L p br) (err br)

noncomputable def total (err hardness : Branch → ℝ) : ℝ :=
  err .state + hardness .state + (err .accumulator + hardness .accumulator) +
    (err .kernel + hardness .kernel)

theorem work (w : ℕ) (p : ReporterPrices) (target : ℚ) (δ : ℝ) (err hardness : Branch → ℝ)
    (sources : Sources Q L w p δ err)
    (hard : ∀ br, Hard (test br) (reporterPrice Q L p br) (hardness br))
    (small : δ + 5/3 * total err hardness < target) :
    ((w+1 : ℕ) : ℕ∞) ≤ tableWorkFactor target := by
  apply le_iInf
  rintro ⟨i,profile,bits,run,fit,admitted,success⟩
  suffices w+1 ≤ i by exact_mod_cast this
  by_contra! short
  obtain ⟨source,loss,machines⟩ :=
    sources profile (fit.trans (Nat.le_of_lt_succ short)) bits run admitted
  have rates (br : Branch) := frequency_le Q L source br _ _ _ (machines br) (hard br)
  have hit : (target : ℝ) ≤ evidenceChance 32 run falseFile := by exact_mod_cast success
  unfold total at small
  linarith only [hit,loss,seeded_bound Q L source,rates .state,rates .accumulator,rates .kernel,small]

end ProtogaLattice.Exec.IVC.AdaptiveFoldGame.Kind14Work.Cached
