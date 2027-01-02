import ProtogaLattice.Proofs.Accumulation.Hash.Sound.Bound
import ProtogaLattice.Proofs.Accumulation.Hash.Compiled.Sound

/-! # Hash accumulation step: knowledge soundness as a game and compiled over one permutation -/

namespace ProtogaLattice.Claims.TwoAccumulator

open Finset Equiv ProtogaLattice.RoK ProtogaLattice.RoK.Code ProtogaLattice.RoK.HashTree
  ProtogaLattice.Protocols.HashAccumulation ProtogaLattice.Exec ProtogaLattice.Compression
  ProtogaLattice.Compression.Game

/-- ePrint 2025/753, Theorems 9.1 and B.4, within unique decoding. State-restoration knowledge
soundness of one step of hash-based accumulation, as an interactive game. It takes a code that is
the extension to `K` of a code `C₀` over `F`, read on the cube, of distance `d` with
`2 · radius < d`, a corrector `ec` of its erasures, a system of degree at most the declared one,
and mutual correlated agreement of the pair generator at the radius with error `err`. Against
every prover that asks for at most `n` challenges and then names a path of `stepGame`, the
probability that the path ends in an outcome without `Extracts` is at most `n · stepError P err`.
`Extracts` is conditional: for every word within the radius of the new word of which the new
claim holds, `stepExtract` returns fresh witnesses over `F` that satisfy the system and old
accumulator witnesses of which the old claims hold, each within the radius of its word.
`stepExtract` decodes in the coordinates `coords` of `K` over `F`, which may be any, and makes no
classical choice. The corrector `ec` is a parameter, and no claim bounds its cost. The
game is public-coin: the prover sends its words whole and each challenge is a uniform draw. No
hash enters. -/
theorem accumulation_step_sound {F K : Type} [Field F] [Field K] [Algebra F K] [Fintype K]
    [DecidableEq K] [DecidableEq F] {m κ k ν lam l₁ l₂ s t ρ d : ℕ}
    (P : StepParams F K m κ k ν lam l₁ l₂ s t ρ) (C₀ : Code.LinearCode F k (2 ^ ν)) {e : ℕ}
    (coords : K ≃ₗ[F] (Fin e → F))
    (hcode : P.code = (C₀.extend K).onCube) (hd : HasDist (Set.range P.code.encode) d)
    (he : 2 * P.radius < d)
    {ec : ((Fin ν → Bool) → Option K) → Option ((Fin ν → Bool) → K)}
    (hec : IsErasureCorrector (Set.range P.code.encode) d ec)
    (hdeg : P.system.degree ≤ P.degree) {err : ℚ} (herr : 0 ≤ err)
    (hmca : MutualCorrelatedAgreement (Set.range P.code.encode) (pairGen (F := K)) P.radius err)
    (st : Strategy (Option (Option (Outcome F K m κ ν lam l₁ l₂ t ρ)))) (n : ℕ) :
    prob st (restore (stepGame P) n [])
        (fun r => ¬ ∀ res, r = some res → ∀ o, res = some o → Extracts P C₀ coords ec o) ≤
      n * stepError P err :=
  Protocols.HashAccumulation.step_restore_sound P C₀ coords hcode hd he hec hdeg herr hmca st n

/-- ePrint 2025/753, Theorem 10.3 at Definition 10.2. Knowledge soundness of the compiled,
non-interactive accumulation step, counted over the permutations of the sponge's states. The
transcript and both trees call the one permutation. It takes the coding hypotheses of
`accumulation_step_sound`, a positive rate and mid squeeze, a positive digest of each tree that
fits the rate with a node's children, and values that name positions, distinct and below `|F|`.
Every adversary of at most `N` forward and backward queries fails on at most a
`soundError r err (N + verifyCalls r)` share of the permutations. It fails on a permutation when
the verifier accepts its statement, new accumulator and proof and the outcome they name on the
trace of the adversary followed by the verifier does not have `Extracts`. The error is not a
constant: it grows with the queries. -/
theorem compiled_step_sound {F K : Type} [Field F] [Field K] [Algebra F K] [DecidableEq F]
    [Fintype F] [Fintype K] [DecidableEq K] {r c m κ k ν lam l₂ s t ρ d : ℕ}
    {Z : CompiledStep F K c m κ k ν lam l₂ s t ρ} {C₀ : Code.LinearCode F k (2 ^ ν)}
    {ec : ((Fin ν → Bool) → Option K) → Option ((Fin ν → Bool) → K)} {err : ℚ}
    (hcode : Z.step.code = (C₀.extend K).onCube)
    (hdist : HasDist (Set.range Z.step.code.encode) d) (he : 2 * Z.step.radius < d)
    (hec : IsErasureCorrector (Set.range Z.step.code.encode) d ec)
    (hdeg : Z.step.system.degree ≤ Z.step.degree) (herr : 0 ≤ err)
    (hmca : MutualCorrelatedAgreement (Set.range Z.step.code.encode) (pairGen (F := K))
      Z.step.radius err)
    (hr : 0 < r) (hmid : 0 < Z.midSize)
    (hfd : 0 < Z.fresh.digest) (hfr : Z.fresh.digest ≤ r)
    (hfa : Z.fresh.arity * Z.fresh.digest ≤ r)
    (had : 0 < Z.acc.digest) (har : Z.acc.digest ≤ r) (haa : Z.acc.arity * Z.acc.digest ≤ r)
    (hval : Function.Injective Z.val) (hlt : ∀ x, Z.val x < Fintype.card F) :
    Z.SoundWithin C₀ ec r fun N => ((Z.soundError r err (N + Z.verifyCalls r) : ℚ) : ℝ) :=
  CompiledStep.compiled_sound hcode hdist he hec hdeg herr hmca hr hmid hfd hfr hfa had har haa
    hval hlt

/-- The error of `compiled_step_sound` is linear in the queries up to a budget `B`. At `N ≤ B`
queries, with `B` at most the rates, at least two capacities, digests within the rate, the three
numbers `stageBound` at densities at most `δh`, `δr` and `δm`, and room for each squeeze's
blocks, `soundError` is at most `N · soundRate` at `B`. The bound is work over advantage: it is a
rate for each query, and the rate depends on the budget. -/
theorem compiled_step_error_linear {F K : Type} [Field F] [Field K] [Algebra F K] [Fintype F]
    [Fintype K] {r c m κ k ν lam l₂ s t ρ : ℕ} (Z : CompiledStep F K c m κ k ν lam l₂ s t ρ)
    {err : ℚ} {N B : ℕ} (hN : N ≤ B) (hB : B ≤ Fintype.card F ^ r)
    (hC : 2 ≤ Fintype.card F ^ c) (hr : 0 < r) (hfr : Z.fresh.digest ≤ r)
    (har : Z.acc.digest ≤ r) {δh δr δm : ℚ}
    (hδh : (Z.stageBound err Z.headSize : ℚ) ≤ δh * (Fintype.card F : ℚ) ^ Z.headSize)
    (hδr : (Z.stageBound err Z.acc.width : ℚ) ≤ δr * (Fintype.card F : ℚ) ^ Z.acc.width)
    (hδm : (Z.stageBound err Z.midSize : ℚ) ≤ δm * (Fintype.card F : ℚ) ^ Z.midSize)
    (hhead : squeezeBlocks r Z.headSize * (B + squeezeBlocks r Z.headSize) <
      Fintype.card F ^ r * Fintype.card F ^ c)
    (hround : squeezeBlocks r Z.acc.width * (B + squeezeBlocks r Z.acc.width) <
      Fintype.card F ^ r * Fintype.card F ^ c)
    (hmid : squeezeBlocks r Z.midSize * (B + squeezeBlocks r Z.midSize) <
      Fintype.card F ^ r * Fintype.card F ^ c) :
    Z.soundError r err N ≤ N * Z.soundRate r δh δr δm B :=
  CompiledStep.soundError_le_mul Z hN hB hC hr hfr har hδh hδr hδm hhead hround hmid

end ProtogaLattice.Claims.TwoAccumulator
