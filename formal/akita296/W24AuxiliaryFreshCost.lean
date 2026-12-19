import W24AuxiliaryDraws
import W24AuxiliarySampling
import W24AuxiliaryCost

set_option autoImplicit false
set_option maxRecDepth 16384
set_option synthInstance.maxSize 512
set_option maxHeartbeats 600000

namespace ProtogaLattice.Akita.Fresh24.Auxiliary

open Adaptive (Table Run)
open Factored.Small.Ideal
open Short (encoding)
open Starstream.Work.Bytes (support)
open Pieces.V2.Linked
open scoped BigOperators
attribute [local instance] Exec.Circuit.fact_nonSquare_v1
attribute [local instance low] Classical.propDecidable

noncomputable section

variable {K O Ω C : Type} {V : K → Type} [DecidableEq K]
  [Fintype Ω] [Nonempty Ω] [Fintype C] [∀ k, Fintype (V k)] [∀ k, Nonempty (V k)]

theorem fresh_cost (draw : Ω → Table V) (count : List K → ℕ)
    (mono : ∀ {xs ys}, List.Sublist xs ys → count xs ≤ count ys)
    {allow : K → Prop} (law : ∀ k, allow k → Refreshable draw k)
    (p : C → Run K V O) (h : ∀ c, Supported allow (p c))
    (limit : ℝ) (bound : ∀ ω, (𝔼 c, (count ((p c).queries (draw ω)) : ℝ)) ≤ limit) :
    (𝔼 c, fresh (fun z => (count z.1 : ℝ)) (collect (memo (p c) []) [])) ≤ limit := by
  simp_rw [fun c => fresh_draws draw (fun z => (count z.1 : ℝ)) law _ (h c)]
  rw [Finset.expect_comm]
  refine le_trans ?_ (Finset.expect_const (Finset.univ_nonempty (α := Ω)) limit).le
  refine Finset.expect_le_expect fun ω _ => le_trans ?_ (bound ω)
  refine Finset.expect_le_expect fun c _ => ?_
  exact_mod_cast mono (memo_sublist (p c) [] (draw ω) (by simp [Valid, lookup]))

variable {Id Seed : Type} [Nonempty Id] [Finite Id] [Fintype Seed]

namespace Small

theorem expected_fresh (cfg : Protocol Id) (a : Short.ByteProducer Id Seed)
    (s : W24.SetupVector) (seed : Seed) (b : ℕ) :
    let x := Starstream.experiment cfg.registry s
    (𝔼 coins : Starstream.Coins Id b, fresh (fun z => (pairedReads z.1 : ℝ))
      (collect (sparse (invocation cfg a s seed) (checkpoint x coins)) [])) ≤
      29944620804767176 * 132208 := by
  intro x
  refine fresh_cost (Ω := Randomness a) (source encoding (support encoding a)) pairedReads ?_
    (source_refresh encoding _) (fun coins => execute (invocation cfg a s seed) (checkpoint x coins))
    (fun _ => supported cfg a s seed _) _ (fun ω => expected_reads cfg a s (couple a (seed, ω)) b)
  intro xs ys sub
  exact Nat.add_le_add sub.length_le (sub.filterMap Slot.address).length_le

end Small

namespace Medium

theorem expected_fresh (cfg : Verifier.Protocol Id) (a : Verifier.ByteProducer Id Seed)
    (s : W24.SetupVector) (seed : Seed) (b : ℕ) :
    let x := Starstream.experiment cfg.registry s
    (𝔼 coins : Starstream.Coins Id b, fresh (fun z => (z.1.length : ℝ))
      (collect (sparse (invocation cfg a s seed) (checkpoint x coins)) [])) ≤
      1979489158299134169480 := by
  intro x
  exact fresh_cost (Ω := Randomness a) (source encoding (support encoding a)) List.length
    (fun h => h.length_le) (source_refresh encoding _)
    (fun coins => execute (invocation cfg a s seed) (checkpoint x coins))
    (fun _ => supported cfg a s seed _) _ (fun ω => expected_reads cfg a s (couple a (seed, ω)) b)

end Medium
end
end ProtogaLattice.Akita.Fresh24.Auxiliary

#audit_axioms ProtogaLattice.Akita.Fresh24.Auxiliary.fresh_cost
#audit_axioms ProtogaLattice.Akita.Fresh24.Auxiliary.Small.expected_fresh
#audit_axioms ProtogaLattice.Akita.Fresh24.Auxiliary.Medium.expected_fresh
