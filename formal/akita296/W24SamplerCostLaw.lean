import W24SamplerCostCache

set_option autoImplicit false
set_option maxRecDepth 8192
namespace ProtogaLattice.Akita.Fresh24.W24.Sampler
open NightstreamFPrime.Spec.Compression.Akita.Replay
open NightstreamFPrime.Spec.RandomOracle (OracleComp)
open ProtogaLattice.Exec
open scoped BigOperators
attribute [local instance] Circuit.fact_nonSquare_v1
local notation "E" => Fq2 Memory.fieldModulus 2
local notation "Slot" => CodeSlot E

noncomputable section

open NightstreamFPrime.Spec.Checkpoint (expect_pair)
variable {K X : Type} [DecidableEq K] {fuel n : ℕ} {q : OracleComp K Slot X}

def run (q : OracleComp K Slot X) (coins : Fin fuel → Coins) : Trace X :=
  walk q [] fuel (fun i => word (coins i))

private theorem prefix_law {A B : Type} [Fintype A] [Fintype B] [Nonempty B]
    (bits : A ≃ B) (fits : fuel ≤ n) (f : (Fin fuel → B) → ℝ) :
    (𝔼 a : Fin fuel → A, f (fun i => bits (a i))) =
      𝔼 b : Fin n → B, f (fun i => b (i.castLE fits)) := by
  obtain ⟨m,rfl⟩ := Nat.exists_eq_add_of_le fits
  let e := (((Equiv.refl (Fin fuel)).arrowCongr bits).prodCongr
    (Equiv.refl (Fin m → B))).trans (Fin.appendEquiv fuel m)
  let g := fun b : Fin (fuel + m) → B => f (fun i => b (i.castLE fits))
  refine Eq.trans ?_ (Fintype.expect_equiv e (fun p => g (e p)) g (fun _ => rfl))
  rw [expect_pair]
  refine Finset.expect_congr rfl fun a _ => ?_
  rw [← Finset.expect_const (Finset.univ_nonempty (α := Fin m → B))
    (f (fun i => bits (a i)))]
  refine Finset.expect_congr rfl fun tail _ => congrArg f ?_
  funext i
  change bits (a i) = Fin.append (fun j => bits (a j)) tail (Fin.castAdd m i)
  rw [Fin.append_left]

theorem uniform (bounded : q.QueryBound fuel) (fits : fuel ≤ n)
    (fee : ℕ) (score : Option X → ℝ) :
    (𝔼 coins : Fin fuel → Coins, score (run q coins).result) =
      𝔼 tape : Fin n → Raw.Word,
        score (Raw.lookup Raw.slot fee q (fun _ => none) n tape).result := by
  refine Eq.trans (prefix_law word fits (fun t => score (walk q [] fuel t).result)) ?_
  exact Finset.expect_congr rfl (fun tape _ => congrArg score (walk_result bounded fee tape fits))

theorem bit_bounds {t : Trace X} (b : Bounds t 0 fuel n) :
    t.words * wordBits ≤ fuel * wordBits ∧ t.entries * slotBits ≤ fuel * slotBits := by
  have h := b.draws.trans b.requests
  exact ⟨Nat.mul_le_mul_right _ h, Nat.mul_le_mul_right _
    ((show t.entries ≤ t.words by simpa using b.cache).trans h)⟩


def Trace.units (t : Trace X) :=
  t.requests + t.words * wordBits + t.entries * slotBits +
    t.comparisons + t.limbs + t.checks64 + t.checks128

def unitBound (fuel : ℕ) :=
  fuel + fuel * wordBits + fuel * slotBits + fuel * fuel + 8 * fuel + 4096 * fuel + 4096 * fuel

theorem units_le {t : Trace X} (b : Bounds t 0 fuel n) : t.units ≤ unitBound fuel := by
  have draws := b.draws.trans b.requests
  obtain ⟨raw, cache⟩ := bit_bounds b
  have search := b.search
  rw [Nat.zero_add] at search
  exact Nat.add_le_add (Nat.add_le_add (Nat.add_le_add
    (Nat.add_le_add (Nat.add_le_add (Nat.add_le_add b.requests raw) cache) search)
      (b.limbs.trans (Nat.mul_le_mul_left _ draws)))
      (b.checks64.trans (Nat.mul_le_mul_left _ draws)))
      (b.checks128.trans (Nat.mul_le_mul_left _ draws))

structure Costed (fuel : ℕ) (q : OracleComp K Slot X) : Prop where
  fits : fuel ≤ 2 ^ 110
  path : ∀ fee (tape : Fin (2 ^ 110) → Raw.Word),
    (walk q [] fuel (fun i => tape (i.castLE fits))).result =
      (Raw.lookup Raw.slot fee q (fun _ => none) (2 ^ 110) tape).result
  law : ∀ fee (score : Option X → ℝ),
    (𝔼 coins : Fin fuel → Coins, score (run q coins).result) =
      𝔼 tape : Fin (2 ^ 110) → Raw.Word,
        score (Raw.lookup Raw.slot fee q (fun _ => none) (2 ^ 110) tape).result
  cost : ∀ coins : Fin fuel → Coins, Bounds (run q coins) 0 fuel fuel

theorem limited (fuel : ℕ) (q : OracleComp K Slot X) (fits : fuel ≤ 2 ^ 110) :
    Costed fuel (Lazy.limit fuel q) :=
  let b := Lazy.limit_bound fuel q
  ⟨fits, fun fee tape => walk_result b fee tape fits, uniform b fits,
    fun coins => walk_bounds b [] (fun i => word (coins i))⟩
end
end ProtogaLattice.Akita.Fresh24.W24.Sampler

#audit_axioms ProtogaLattice.Akita.Fresh24.W24.Sampler.uniform
#audit_axioms ProtogaLattice.Akita.Fresh24.W24.Sampler.bit_bounds
#audit_axioms ProtogaLattice.Akita.Fresh24.W24.Sampler.units_le
#audit_axioms ProtogaLattice.Akita.Fresh24.W24.Sampler.limited
