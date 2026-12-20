import W24CreateCertified

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 640000
set_option synthInstance.maxSize 512

namespace ProtogaLattice.Akita.Fresh24

open Factored.Small.Ideal
open scoped BigOperators
attribute [local instance] Exec.Circuit.fact_nonSquare_v1
attribute [local instance low] Classical.propDecidable

namespace Starstream

variable {Id Seed A : Type} [Finite Id] [SystemRows A] [Execution A]
  (registry : Id → A) (p : Program Id Seed) (s : W24.SetupVector) (stream : W24.Lazy.StreamFees)

local notation "X" => experiment registry s
local notation "Cells" => W24.Lazy.CellsOf X (2 ^ 47)
local notation "Slot" => NightstreamFPrime.Spec.Compression.Akita.Replay.CodeSlot
  (Exec.Fq2 Exec.Memory.fieldModulus 2)

/-- Akita Theorem 10.45. For each fixed setup and compiled prover seed the ideal
experiment counts prover executions and slot requests, including repeat reads.
The stopped reporter charges the supplied transition fees on every raw tape.
These are model bounds and give no physical runtime guarantee. -/
structure ReplayCost : Prop where
  queries : ∀ seed, (p s seed).QueryBound 66103
  expected_runs : ∀ seed,
    (𝔼 coins : W24.Coins (Message Id) W24Link.Coord 568 (2 ^ 47),
      ((X).runs (p s seed) coins : ℝ)) ≤ 29944620804767176
  expected_requests : ∀ seed,
    (𝔼 σ : Cells → Slot,
      (((W24.Lazy.request X (p s seed) (2 ^ 47)).queries σ).length : ℝ)) ≤ 257540537853269187985736
  request_tail : ∀ seed,
    (𝔼 σ : Cells → Slot,
      if W24.Priced.cap 66103 < ((W24.Lazy.request X (p s seed) (2 ^ 47)).queries σ).length
      then (1 : ℝ) else 0) ≤ 1 / 2 ^ 14
  cap : W24.Priced.cap (extended stream).queries = 4219544172187962375958298624
  fits_tape : W24.Priced.cap (extended stream).queries ≤ 2 ^ 110
  stopped_requests : ∀ seed, (W24.Priced.query (extended stream).queries (experiment registry)
    p s seed).QueryBound 4219544172187962375958298624
  truncation : ∀ seed (σ : Cells → Slot),
    (W24.Priced.query (extended stream).queries (experiment registry) p s seed).run σ =
      if ((W24.Lazy.request X (p s seed) (2 ^ 47)).queries σ).length ≤ 4219544172187962375958298624
      then some (W24.Lazy.observe X (p s seed) (W24.Lazy.experiments X (2 ^ 47) σ))
      else none
  reporter_cost : ∀ coins, (reporter registry p (extended stream) s coins).cost ≤ extendedTime stream

private theorem tail {Ω : Type} [Fintype Ω] (count : Ω → ℕ)
    (h : (𝔼 σ, (count σ : ℝ)) ≤ 257540537853269187985736) :
    (𝔼 σ, if W24.Priced.cap 66103 < count σ then (1 : ℝ) else 0) ≤ 1 / 2 ^ 14 := by
  have cap : W24.Priced.cap 66103 = 4219544172187962375958298624 := by decide
  rw [cap]
  refine le_trans ?_ ((div_le_div_of_nonneg_right h
    (by norm_num : (0 : ℝ) ≤ 4219544172187962375958298624)).trans (by norm_num))
  rw [Finset.expect_div]
  refine Finset.expect_le_expect fun σ _ => ?_
  split
  · rename_i late
    rw [le_div_iff₀ (by norm_num), one_mul]
    exact_mod_cast late.le
  · positivity

theorem replay_cost (bounded : ∀ seed, (p s seed).QueryBound 66103) :
    ReplayCost registry p s stream := by
  have requests (seed : Seed) :
      (𝔼 σ : Cells → Slot,
        (((W24.Lazy.request X (p s seed) (2 ^ 47)).queries σ).length : ℝ)) ≤ 257540537853269187985736 := by
    refine (W24.Lazy.requests_le X _ (bounded seed) _).trans ?_
    norm_num [W24.Lazy.volume, Fintype.card_option, W24Link.Coord]
  refine ⟨bounded, ?_, requests, fun seed => tail _ (requests seed), (extendedCap stream).1,
    (W24.Priced.fits _ (extended stream).upper).2, ?_, ?_, ?_⟩
  · intro seed
    refine ((X).runs_le _ (bounded seed) _).trans ?_
    norm_num
  · intro seed
    rw [← (extendedCap stream).1]
    exact W24.Lazy.limit_bound _ _
  · intro seed σ
    rw [W24.Priced.query, W24.Lazy.limit_result, (extendedCap stream).1,
      (W24.Lazy.reads X _ (bounded seed) σ).1]
  · intro coins
    exact (reporter_cost registry p (extended stream) s coins).trans (extended_time stream).le

end Starstream

namespace Transaction.Wire

open Starstream.Work.Bytes (compile)

theorem replay_cost {l : Ledger} {Seed : Type} [Fintype Seed]
    (base : Registration l) (a : Producer l Seed)
    (s : W24.SetupVector) (stream : W24.Lazy.StreamFees) :
    let r := Native.bindSession base
    letI : Nonempty (Entry l) := ⟨r.ready.fallback⟩
    let typed := compile Short.encoding (adapt r a)
    let p := Short.reduction r.protocol typed
    Starstream.ReplayCost r.protocol.registry p s stream := by
  intro r
  let : Nonempty (Entry l) := ⟨r.ready.fallback⟩
  intro typed p
  exact Starstream.replay_cost _ p s stream ((Short.meter r.protocol typed).limited s)

end Transaction.Wire
end ProtogaLattice.Akita.Fresh24

#audit_axioms ProtogaLattice.Akita.Fresh24.Starstream.replay_cost
#audit_axioms ProtogaLattice.Akita.Fresh24.Transaction.Wire.replay_cost
