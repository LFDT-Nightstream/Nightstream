import NightstreamFPrime.Export.BoundedDepth.SharedTranscript
import NightstreamFPrime.Lifecycle.BoundedDepth.RandomOracle.LightQueryPrice
import tests.ReverseWorkBudget
import tests.AxiomsFoldGate
import tests.AxiomsHashEncodings

namespace WasmClassicalBudget

open NightstreamFPrime.Spec
open NightstreamFPrime.Tests.WasmHashWork

private def adversaryWork : ℕ := 2 ^ 128
private def runWork : ℕ := calls + adversaryWork

-- Claims.Fold.light_knowledge_error_numeric, including the two hash-finder cutoffs.
private def cutoffNumerator : ℕ := 7 * calls + 124

def bindingCharge (stages runs priceBits : ℕ) : ℚ :=
  stages * ((cutoffNumerator : ℚ) / runs + (runs * runWork : ℕ) / (2 : ℚ)^priceBits)

private theorem cutoff_lower (runs : ℚ) (positive : 0 < runs) (price : ℚ) (priced : 0 < price) :
    4 * (cutoffNumerator : ℚ) * runWork / price ≤
      ((cutoffNumerator : ℚ) / runs + runs * runWork / price)^2 := by
  have h := sq_nonneg ((cutoffNumerator : ℚ) / runs - runs * runWork / price)
  field_simp [ne_of_gt positive, ne_of_gt priced] at h ⊢
  nlinarith

private theorem cutoff_exceeds (r price : ℚ) (positive : 0 < r) (priced : 0 < price)
    (lower : (1 : ℚ) / 4 < 30^2 * (4 * (cutoffNumerator : ℚ) * runWork / price)) :
    1 / 2 < 30 * ((cutoffNumerator : ℚ) / r + r * runWork / price) := by
  have bound := cutoff_lower r positive price priced
  have nonneg : 0 ≤ (cutoffNumerator : ℚ) / r + r * runWork / price := by positivity
  nlinarith

example (r : ℕ) (positive : 0 < r) : 1 / 2 < bindingCharge 30 r 273 := by
  unfold bindingCharge
  push_cast
  apply cutoff_exceeds _ _ (by exact_mod_cast positive) (by positivity)
  rw [show (2 : ℚ)^273 = 2^136 * 2^137 from pow_add 2 136 137]
  norm_num [cutoffNumerator, runWork, adversaryWork, calls]

-- RandomOracleSetup.light_msisAdvantage_le_solver, restricted to the kernel finder.
theorem rank18_kernel_charge (runs : ℚ) (positive : 0 < runs) :
    2^57 < (3 * 2^127 + 61) / runs + runs * 2^127 / 2^140 := by
  by_cases small : runs ≤ 2^70
  · have cutoff : (2 : ℚ)^57 < (3 * 2^127 + 61) / runs := by
      rw [lt_div_iff₀ positive]
      linarith
    linarith [show 0 ≤ runs * 2^127 / 2^140 by positivity]
  · have solver : (2 : ℚ)^57 < runs * 2^127 / 2^140 := by linarith
    linarith [show 0 ≤ (3 * 2^127 + 61) / runs by positivity]

example : 25/4 < Sponge.duplexError (2^127) := by
  norm_num [Sponge.duplexError, Poseidon2.width, Poseidon2.rate, fieldModulus]

private def sameSamplerCheck (p : Nebula.Geometry) : Except String String := do
  let queries := 2^127
  let order := fieldModulus^2
  let bad := 2*p.maxTuples
  let root := (queries+1)*bad
  let lastQueries := order / (2*bad) - 1
  let orderedPairs := 2*queries*bad^2
  unless 2*(lastQueries+1)*bad < order && order ≤ 2*(lastQueries+2)*bad &&
      root / order == p.maxTuples && order*p.maxTuples < root do
    throw "deployed memory root charge changed"
  unless 4*queries*orderedPairs > order^2 do throw "two reachable records unexpectedly suffice"
  return s!"memory root charge floor={root / order}, last eta call budget log2floor={lastQueries.log2}, two-record disagreement bound bits={((order^2) / orderedPairs).log2}"

-- FirstBadChance.first_unresolved_le and FirstBadChance.stage_reads.
theorem retry_floor {sum depth budget runs : ℕ} (pos : 0 < budget)
    (fits : ((3*sum+61*depth : ℕ) : ℚ)/budget + (depth:ℚ)/(runs+1) < 1/2) :
    (2*(3*sum+61*depth)+1 ≤ budget) ∧ 2*depth ≤ runs := by
  let a := 3*sum+61*depth
  have ha : 0 ≤ (a:ℚ)/budget := by positivity
  have hb : 0 ≤ (depth:ℚ)/(runs+1) := by positivity
  change (a:ℚ)/budget + (depth:ℚ)/(runs+1) < 1/2 at fits
  have ltA := (div_lt_iff₀ (by exact_mod_cast pos : 0 < (budget:ℚ))).mp (by linarith : (a:ℚ)/budget < 1/2)
  have ltB := (div_lt_iff₀ (by positivity : 0 < (runs:ℚ)+1)).mp (by linarith : (depth:ℚ)/(runs+1) < 1/2)
  have h : 2*a < budget := by exact_mod_cast (by linarith : 2*(a:ℚ) < budget)
  have k : 2*depth < runs+1 := by exact_mod_cast (by linarith : 2*(depth:ℚ) < runs+1)
  exact ⟨h,Nat.le_of_lt_succ k⟩

theorem quadratic_statistical_floor {q : ℕ} (allowed : 2^127 ≤ q) :
    287 < NightstreamFPrime.Lifecycle.BoundedDepth.RandomOracle.LightKnowledge.statisticalError q := by
  unfold NightstreamFPrime.Lifecycle.BoundedDepth.RandomOracle.LightKnowledge.statisticalError
  have ratio : 287 < (((2^127:ℕ)+1:ℕ):ℝ) * (574/(fieldModulus:ℝ)^2) := by norm_num [fieldModulus]
  have monotone : (((2^127:ℕ)+1:ℕ):ℝ) ≤ ((q+1:ℕ):ℝ) := by exact_mod_cast Nat.add_le_add_right allowed 1
  have sampler := NightstreamFPrime.Lifecycle.RandomOracle.Fork.sampleError_nonnegative
  have extra : 0 ≤ ((q+1:ℕ):ℝ) * NightstreamFPrime.Lifecycle.RandomOracle.Fork.sampleError :=
    mul_nonneg (by positivity) sampler
  linarith [mul_le_mul_of_nonneg_right monotone (by positivity : 0 ≤ 574/(fieldModulus:ℝ)^2)]

private def firstBadCheck (size : Nebula.WasmSize) : Except String String := do
  let depth := size.geometry.n * size.geometry.sMax
  let live := depth - 1
  let seed := 2^127
  let cap j := NightstreamFPrime.Lifecycle.BoundedDepth.RandomOracle.LightReverseClock.nestedFreshCap j 6 seed
  let sum := ((List.range live).map cap).sum
  let minBudget := 2*(3*sum+61*live)+1
  let clock := (1+2*live*minBudget)*sum
  let memory := 2*(cap depth+1)+1+WasmReverseWork.pairChainCalls size.geometry 12 4
  let expected := match size with
    | .micro => (205,420,212)
    | .small | .medium | .large => (188,386,195)
  unless ((cap (live-1)).log2,clock.log2,memory.log2) == expected &&
      minBudget > adversaryWork && clock + memory > adversaryWork &&
      (seed+1)*Folding.Light.ErrorBudget.testNumerator (Folding.Light.ErrorBudget.shape NightstreamFPrime.Lifecycle.cubeVariables) 8/fieldModulus^2 == 287 do throw "first invalid fold work bound changed"
  let probes := 6
  let auditReads := (1+probes)*sum + (34+probes)*live
  let shared := auditReads + memory
  let numerator := Folding.Light.ErrorBudget.testNumerator (Folding.Light.ErrorBudget.shape NightstreamFPrime.Lifecycle.cubeVariables) 8
  let peak := NightstreamFPrime.Lifecycle.BoundedDepth.RandomOracle.LightQueryPrice.maxAddressWeight
  let last := ((fieldModulus^2-1)/(2*live)-numerator)/peak
  let twiceCharge reads := 2*live*(peak*reads+numerator)
  unless twiceCharge last < fieldModulus^2 && fieldModulus^2 ≤ twiceCharge (last+1) &&
      (peak*seed+numerator)/fieldModulus^2 == 163 && last.log2 == (if size == .micro then 113 else 114) && shared.log2 == expected.2.2 &&
      shared > adversaryWork && (shared+(clock-sum)).log2 == expected.2.1 do throw "shared transcript work bound changed"
  let seededReads := shared + probes*sum
  let seededWithSearches := seededReads + (clock-sum)
  unless (seededReads.log2, seededWithSearches.log2) == (expected.2.2, expected.2.1) do
    throw "seeded fork replay charge changed"
  return s!"first invalid fold: last prefix cap log2floor={(cap (live-1)).log2}, cutoff-compatible fold read cap log2floor≥{clock.log2}, two memory histories plus chains log2floor={memory.log2}, six audit probes plus memory log2floor={shared.log2}, equal per-stage fresh query cap for PiCCS alone={last}\nseeded fork: {live} stages, recomputed shared base per probe reads={seededReads}, with binding searches={seededWithSearches}"

def check (akita : ℚ) : Except String (List String) := do
  let q : ℚ := fieldModulus
  let mut report := []
  for (label, size) in [("Micro", Nebula.WasmSize.micro), ("Small", .small), ("Medium", .medium), ("Large", .large)] do
    let p := size.geometry
    let stages := p.sMax * p.n
    let active := stages - 1
    report := s!"{label}: {← firstBadCheck size}" :: report
    let tries := 6
    let foldReads := 2^127
    let cost := fun (q : Nat) => active * (q + 34 + tries * (1 + q))
    let maxQueries := (foldReads - active*(34+tries)) / (active*(tries+1))
    unless 2^(tries-1) ≤ 2*active && 2*active < 2^tries &&
        cost maxQueries ≤ foldReads && foldReads < cost (maxQueries+1) do
      throw s!"{label}: second-fold retry or read threshold changed"
    report := s!"{label}: conditional half-hit rate, {active} active stages, six-word miss sum {active}/64, max per-stage prover queries at 2^127 fold reads={maxQueries}" :: report
    let fold := (WasmExtensionBudget.statisticalCount size 4 calls : ℚ) / WasmExtensionBudget.denominator
    let memory := ((calls + 1) * p.sMax * p.maxTuples ^ 3 : ℕ) / q^3
    let setup := (stages * 31 * 2^28 : ℕ) / (2 : ℚ)^1155
    let hash := separateFinderCharge stages 1 1 5 5 calls
    let rankMixing := (calls * (31 - 18) : ℕ) / q^4
    let subtotal := akita + fold + rankMixing + memory + setup
    let total := subtotal + hash + bindingCharge stages (2^138) 274
    let transfers := ((3*stages+3+25*(stages+1)+1) * calls^2 : ℕ) / q^5
    let fourOutputs := subtotal + jointBirthday ((calls+2)/2) 4 + transfers + bindingCharge stages (2^144) 286
    unless 0 < akita && akita < 34990/1000000 && total < 475/1000 && fourOutputs < 1/2 do
      throw s!"{label}: combined classical allocation exceeded"
    if stages == 30 then
      let direct := fun (runs : ℕ) => subtotal + hash + (stages * runs * runWork : ℕ) / (2 : ℚ)^140
      unless direct 31 < 1/2 && 1/2 ≤ direct 32 do throw "rank-18 full-run allowance changed"
    unless 1/2 < subtotal + separateFinderCharge stages 1 1 5 4 calls do
      throw s!"{label}: separate four-word collision finders should exhaust the budget"
    unless 1 < (((adversaryWork^2 + 1) * p.sMax * p.maxTuples^3 : ℕ) / q^3) do
      throw s!"{label}: squared-work replay count should exhaust the memory allocation"
    report := s!"{label}: {← sameSamplerCheck p}" :: report
    report := (← WasmReverseWork.check label size akita) :: report
    report := s!"{label}: external stage caps only, five-word ceil(ppm)={Rat.ceil (total*1000000)}, joint four-word ceil(ppm)={Rat.ceil (fourOutputs*1000000)}" :: report
  return report.reverse

end WasmClassicalBudget

#audit_axioms WasmClassicalBudget.rank18_kernel_charge

#audit_axioms WasmClassicalBudget.retry_floor
#audit_axioms WasmClassicalBudget.quadratic_statistical_floor
