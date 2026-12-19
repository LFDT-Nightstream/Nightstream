import W24AuxiliaryFreshCost
import W24MediumReplayCost
import W24SamplerCost

set_option autoImplicit false
set_option maxRecDepth 16384
set_option synthInstance.maxSize 512
set_option maxHeartbeats 900000

namespace ProtogaLattice.Akita.Fresh24.Auxiliary

open Factored.Small.Ideal
open Short (encoding)
open Starstream.Work.Bytes (compile)
open Pieces.V2.Linked
open scoped BigOperators
attribute [local instance] Exec.Circuit.fact_nonSquare_v1
attribute [local instance low] Classical.propDecidable

noncomputable section

variable {Id Seed : Type} [Finite Id] [Nonempty Id] [Fintype Seed]

namespace Small

variable (cfg : Protocol Id) (a : Short.ByteProducer Id Seed) (s : W24.SetupVector)
  (stream : W24.Lazy.StreamFees)

local notation "X" => Starstream.experiment cfg.registry s
local notation "P" => Short.reduction cfg (compile encoding a)

structure Resources : Prop where
  replay : Starstream.ReplayCost cfg.registry P s stream
  sampler : ∀ c, W24.Sampler.Costed (W24.Priced.cap 66103)
    (W24.Priced.query 66103 (Starstream.experiment cfg.registry) P s c)
  realization : ∀ c coins, Extraction X (P s c) (b := 2 ^ 47) coins
    (invocation cfg a s c.1.1.1) (shared a c)
  lookups : ∀ c : Coins a,
    (𝔼 coins : Starstream.Coins Id (2 ^ 47),
      (((execute (invocation cfg a s c.1.1.1) (checkpoint X coins)).queries (shared a c)).length : ℝ)) ≤
      1979489158299134169480
  reads : ∀ c : Coins a,
    (𝔼 coins : Starstream.Coins Id (2 ^ 47), (pairedReads
      ((execute (invocation cfg a s c.1.1.1) (checkpoint X coins)).queries (shared a c)) : ℝ)) ≤
      29944620804767176 * 132208
  draws : ∀ seed, (𝔼 coins : Starstream.Coins Id (2 ^ 47), fresh (fun z => (pairedReads z.1 : ℝ))
    (collect (sparse (invocation cfg a s seed) (checkpoint X coins)) [])) ≤ 29944620804767176 * 132208
  law : ∀ (coins : Starstream.Coins Id (2 ^ 47)) (score : (Starstream.Transcript Id ×
      Option ((X).Inner ⊕ W24.Break s)) → ℝ),
    (𝔼 seed : Seed, fresh score (sparse (invocation cfg a s seed) (checkpoint X coins))) =
    𝔼 c : Coins a, score ((X).create.row.checkpoint.protocol.final (P s c) coins.1,
      (X).output (P s c) coins)

theorem resources : Resources cfg a s stream :=
  ⟨Starstream.replay_cost _ P s stream ((Short.meter cfg (compile encoding a)).limited s),
   fun c => W24.Priced.sampler_cost 66103 _ P s c (by decide),
   extraction cfg a s, fun c => expected_slots cfg a s c _, fun c => expected_reads cfg a s c _,
   fun seed => expected_fresh cfg a s seed _, sampling cfg a s⟩

end Small

namespace Medium

variable (cfg : Verifier.Protocol Id) (a : Verifier.ByteProducer Id Seed) (s : W24.SetupVector)
  (stream : W24.Lazy.StreamFees)

local notation "X" => Starstream.experiment cfg.registry s
local notation "P" => Verifier.reduction cfg (compile encoding a)

structure Resources : Prop where
  replay : Starstream.ReplayCost cfg.registry P s stream
  sampler : ∀ c, W24.Sampler.Costed (W24.Priced.cap 66103)
    (W24.Priced.query 66103 (Starstream.experiment cfg.registry) P s c)
  realization : ∀ c coins, Extraction X (P s c) (b := 2 ^ 47) coins
    (invocation cfg a s c.1.1.1) (shared a c)
  reads : ∀ c : Coins a,
    (𝔼 coins : Starstream.Coins Id (2 ^ 47),
      (((execute (invocation cfg a s c.1.1.1) (checkpoint X coins)).queries (shared a c)).length : ℝ)) ≤
      1979489158299134169480
  draws : ∀ seed, (𝔼 coins : Starstream.Coins Id (2 ^ 47), fresh (fun z => (z.1.length : ℝ))
    (collect (sparse (invocation cfg a s seed) (checkpoint X coins)) [])) ≤ 1979489158299134169480
  law : ∀ (coins : Starstream.Coins Id (2 ^ 47)) (score : (Starstream.Transcript Id ×
      Option ((X).Inner ⊕ W24.Break s)) → ℝ),
    (𝔼 seed : Seed, fresh score (sparse (invocation cfg a s seed) (checkpoint X coins))) =
    𝔼 c : Coins a, score ((X).create.row.checkpoint.protocol.final (P s c) coins.1,
      (X).output (P s c) coins)

theorem resources : Resources cfg a s stream :=
  ⟨Starstream.replay_cost _ P s stream (Verifier.limited cfg (compile encoding a) s),
   fun c => W24.Priced.sampler_cost 66103 _ P s c (by decide),
   extraction cfg a s, fun c => expected_reads cfg a s c _,
   fun seed => expected_fresh cfg a s seed _, sampling cfg a s⟩

end Medium
end
end ProtogaLattice.Akita.Fresh24.Auxiliary

#audit_axioms ProtogaLattice.Akita.Fresh24.Auxiliary.Small.resources
#audit_axioms ProtogaLattice.Akita.Fresh24.Auxiliary.Medium.resources
