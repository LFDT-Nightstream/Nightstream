import ProtogaLattice.Proofs.Accumulation.Hash.RoundSound
import tests.Meta.AxiomAudit
import tests.V1.AccumulationJoin

/-!
# The degree of the first sum-check's rounds at v1

Paper: ePrint 2025/753, Construction 6.3: a round of the first sum-check has degree at most
`1 + max {log n + 1, log M + d}`. Each `def … : Prop` states one claim, and the `theorem` after it
proves it from the library.

* `V1FirstRoundDegree`: at the system of polynomial equations of each step circuit of `v1Steps`
  (`tests.V1.TwoSlotClosed`), which has `2^25` equations of degree at most `7`
  (`V1StepSystemDegree`), and words on `{0,1}^ν` with `ν ≤ 30`, the bound is `33`: every true
  round of the first sum-check is a polynomial function of degree at most `33`, its round
  polynomial has degree at most `33`, and a prover's round function of degree at most `33` that
  differs from it has the true value at no more than `33` challenges.
* `V1FirstRoundNumbers`: the bound as a number. At `2^25` equations it is `33` for every
  `ν ≤ 30`, so at v1's words on `{0,1}^23`. At `2^21` equations and `ν ≤ 25` it would be `29`.
-/

namespace ProtogaLattice.Tests.AccumulationRounds

open Finset ProtogaLattice.Protocols ProtogaLattice.Protocols.IVC ProtogaLattice.Protocols.TwoSlot
  ProtogaLattice.Protocols.HashAccumulation ProtogaLattice.Exec ProtogaLattice.Exec.IVC
  ProtogaLattice.Exec.Circuit ProtogaLattice.Tests.TwoSlotIVC ProtogaLattice.Tests.TwoSlotClosed
  ProtogaLattice.Tests.AccumulationJoin

attribute [local instance] fact_nonSquare_v1

local notation "Q" => Params.v1Modulus

/-- `1 + max (ν + 1) (m + 7)` at v1's `m = 6 + 19` is `33` for `ν ≤ 30`, so at v1's `ν = 23`,
and at `m ≤ 21`, `ν ≤ 25` it is at most `29`. -/
def V1FirstRoundNumbers : Prop :=
  (∀ ν ≤ 30, firstDegree ν (6 + 19) 7 = 33) ∧ firstDegree 23 (6 + 19) 7 = 33 ∧
    ∀ ν ≤ 25, ∀ m ≤ 21, firstDegree ν m 7 ≤ 29

theorem v1FirstRoundNumbers : V1FirstRoundNumbers := by
  refine ⟨fun ν hν => ?_, rfl, fun ν hν m hm => ?_⟩ <;> unfold firstDegree <;> omega

/-- At v1 with `K` children, for the light and the refresh kind, a challenge field `E` over v1's
field and words on `{0,1}^ν` with `ν ≤ 30`: every true round of the first sum-check on the step
circuit's system is a polynomial function of degree at most `33`, its round polynomial has degree
at most `33`, and the bad set of a round against a prover's round function of degree at most `33`
has at most `33` challenges. -/
def V1FirstRoundDegree (K : ℕ) (hK : K + 1 < 2 ^ 32) : Prop :=
  ∀ {ℓz : ℕ} (h8 : 4 + 4 < 2 ^ ℓz) (seed : List UInt8)
    (circuits : Slots (LaneStepCircuit Q 64 6 19 ℓz 4)) (B : Block Q 4)
    (lays : Slots (LaneLayoutC ℓz (2 ^ 19) 64)) (words : Slots (List ℕ)) (kind : CircuitKind)
    {E : Type} [Field E] [Fintype E] [Algebra (ZMod Q) E] {ν lam : ℕ}, ν ≤ 30 →
    let S := ((v1Steps h8 K hK seed circuits B lays words).cs kind).toSystem
    ∀ (τ : Fin lam → E) (ω : E) (cs : (Fin lam → Bool) → Claim E (6 + 19) _ ν)
      (Ws : (Fin lam → Bool) → AccWitness E (2 ^ ℓz) ν) (pre : List E),
      PolyFn 33 (fun c => firstPartial S τ ω cs Ws (pre ++ [c])) ∧
        (firstRound S τ ω cs Ws pre).natDegree ≤ 33 ∧
        ∀ p : E → E, PolyFn 33 p →
          #(agreeSet p fun c => firstPartial S τ ω cs Ws (pre ++ [c])) ≤ 33

theorem v1FirstRoundDegree (K : ℕ) (hK : K + 1 < 2 ^ 32) : V1FirstRoundDegree K hK :=
  fun h8 seed circuits B lays words kind E _ _ _ ν lam hν => by
    intro S τ ω cs Ws pre
    have hd : S.degree ≤ 7 := (v1StepSystemDegree K hK h8 seed circuits B lays words kind).2
    have h33 : firstDegree ν (6 + 19) 7 = 33 := v1FirstRoundNumbers.1 ν hν
    refine ⟨?_, ?_, fun p hp => ?_⟩
    · exact h33 ▸ firstPartial_polyFn S τ ω cs Ws hd pre
    · exact h33 ▸ firstRound_natDegree_le S τ ω cs Ws hd pre
    · exact h33 ▸ card_firstPartial_agreeSet_le S ω τ cs Ws pre hd (h33 ▸ hp)

end ProtogaLattice.Tests.AccumulationRounds

#audit_axioms ProtogaLattice.Tests.AccumulationRounds.v1FirstRoundNumbers
#audit_axioms ProtogaLattice.Tests.AccumulationRounds.v1FirstRoundDegree
