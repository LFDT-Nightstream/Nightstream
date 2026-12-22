import ProtogaLattice.Proofs.FPrime.ChallengeBind

/-! # Bounded nonce search, challenge binding and replay -/

namespace ProtogaLattice.Claims.FPrime

open Params (v1Modulus)
open Math Exec Exec.Circuit Exec.IVC SamplerContract

theorem boxQ15Accept_27_card_ge : (35 / 100 : ℝ) * 5 ^ 64 ≤ ((boxQ15Accept 27).card : ℝ) :=
  Exec.boxQ15Accept_27_card_ge

theorem boxQ15Accept_26_card_ge : (6 / 100 : ℝ) * 5 ^ 64 ≤ ((boxQ15Accept 26).card : ℝ) :=
  Exec.boxQ15Accept_26_card_ge

theorem uniform_t27_nonce8_honest_failure_lt :
    (nonceMissCount (boxQ15ChallengeSet 27 (by decide)).C (2 ^ 8) : ℝ) /
      (Nat.card (Fin (2 ^ 8) → Fin 5 → Fin v1Modulus) : ℝ) < 1 / ((2 ^ 128 : ℕ) : ℝ) :=
  Exec.uniform_t27_nonce8_honest_failure_lt

theorem uniform_t26_nonce11_honest_failure_lt :
    (nonceMissCount (boxQ15ChallengeSet 26 (by decide)).C (2 ^ 11) : ℝ) /
      (Nat.card (Fin (2 ^ 11) → Fin 5 → Fin v1Modulus) : ℝ) < 1 / ((2 ^ 128 : ℕ) : ℝ) :=
  Exec.uniform_t26_nonce11_honest_failure_lt

theorem bounded_nonce_grinding_static_le (B : Finset (NegaQ v1Modulus 64)) (M : ℕ) :
    (nonceHitCount B M : ℝ) / (Nat.card (Fin M → Fin 5 → Fin v1Modulus) : ℝ) ≤
      M * ((1 + 1 / 2 ^ 171) * B.card / 5 ^ 64) :=
  Exec.bounded_nonce_grinding_static_le B M

theorem bounded_nonce_grinding_adaptive_le {Tr α : Type*} [Fintype Tr] [DecidableEq Tr] (b : ℕ)
    (Bad : Tr → Finset (NegaQ v1Modulus 64)) (K : ℕ) (hK : ∀ τ, (Bad τ).card ≤ K)
    (A : RoK.OracleComp (Tr × Fin (2 ^ b)) (Fin 5 → Fin v1Modulus) α) (Qn : ℕ) (hQ : A.QueryBound Qn) :
    (Nat.card {O : Tr × Fin (2 ^ b) → Fin 5 → Fin v1Modulus //
        A.Escapes (fun t _ => badDraws (Bad t.1)) O} : ℝ) /
      (Nat.card (Tr × Fin (2 ^ b) → Fin 5 → Fin v1Modulus) : ℝ) ≤
      Qn * ((1 + 1 / 2 ^ 171) * K / 5 ^ 64) :=
  Exec.bounded_nonce_grinding_adaptive_le b Bad K hK A Qn hQ

theorem bounded_nonce_grinding_bits :
    (∀ b : ℕ, b ≤ 20 → ((2 ^ b : ℕ) : ℝ) * ((1 + 1 / 2 ^ 171) * ((1 : ℕ) : ℝ) / 5 ^ 64) ≤
      1 / ((2 ^ 128 : ℕ) : ℝ)) ∧
    ((2 ^ 8 : ℕ) : ℝ) * ((1 + 1 / 2 ^ 171) * ((1 : ℕ) : ℝ) / 5 ^ 64) ≤
      1 / ((2 ^ 140 : ℕ) : ℝ) :=
  Exec.bounded_nonce_grinding_bits

theorem bounded_nonce_four_sequential :
    4 * (2 : ℝ) ^ 8 * (1 + 1 / 2 ^ 171) / 5 ^ 64 ≤ 1 / 2 ^ 138 ∧
    ∀ b : ℕ, b ≤ 20 → 4 * (2 : ℝ) ^ b * (1 + 1 / 2 ^ 171) / 5 ^ 64 ≤ 1 / 2 ^ 126 :=
  Exec.bounded_nonce_four_sequential

theorem fprime_challenge_bind_sound (tag : Fin v1Modulus × Fin v1Modulus)
    (ts : List (Lin v1Modulus)) (nonce : Lin v1Modulus)
    (b : ℕ) (hb : 2 ^ b < v1Modulus) (T : ℕ) (hT : 1 ≤ T) (numDigits aux : ℕ)
    (hBq : q15ThresholdSq T < v1Modulus) (hfit : 2 ^ 45 + 3 ^ numDigits < v1Modulus) (n : ℕ) (env : Env v1Modulus)
    (hts : ∀ x ∈ ts, x.DependsBelow n) (hnonce : nonce.DependsBelow n)
    (hrows : RowsHold env (rows ((challengeBindFC tag ts nonce b hb).main.ops n)))
    (hspec : RowsHold env
      (spectral32Rows (challengeCol tag ts nonce b hb n) aux numDigits (q15ThresholdSq T))) :
    (nonce.eval env).val < 2 ^ b ∧
    RqC.ofFn (fun i : Fin 64 => env (challengeCol tag ts nonce b hb n + i.val)) =
      challengeOfDraw (challengeWords tag (ts.map (·.eval env)) (nonce.eval env)) ∧
    boundChallenge tag (ts.map (·.eval env)) (nonce.eval env) ∈ (boxQ15ChallengeSet T hT).C ∧
    exactL2NormModel.opNorm (boundChallenge tag (ts.map (·.eval env)) (nonce.eval env)) ≤ T :=
  Exec.Circuit.fprime_challenge_bind_sound tag ts nonce b hb T hT numDigits aux hBq hfit n env
    hts hnonce hrows hspec

theorem fprime_challenge_bind_complete (tag : Fin v1Modulus × Fin v1Modulus)
    (ts : List (Lin v1Modulus)) (nonce : Lin v1Modulus)
    (b : ℕ) (hb : 2 ^ b < v1Modulus) (T : ℕ) (hT : 1 ≤ T) (aux : ℕ)
    (hB3 : q15ThresholdSq T < 3 ^ 25) (n : ℕ) (env : Env v1Modulus)
    (hts : ∀ x ∈ ts, x.DependsBelow n) (hnonce : nonce.DependsBelow n)
    (hν : (nonce.eval env).val < 2 ^ b)
    (haux : (challengeBindFC tag ts nonce b hb).main.next n ≤ aux)
    (hacc : boundChallenge tag (ts.map (·.eval env)) (nonce.eval env) ∈
      (boxQ15ChallengeSet T hT).C) :
    let ops := (challengeBindFC tag ts nonce b hb).main.ops n
    let extra := (spectralBatch (challengeCol tag ts nonce b hb n) (q15ThresholdSq T)).ops aux
    AgreesOutside env (fill ops env) n (width ops) ∧
      RowsHold (fill extra (fill ops env)) (rows ops ++ rows extra) :=
  Exec.Circuit.fprime_challenge_bind_complete tag ts nonce b hb T hT aux hB3 n env hts hnonce hν haux hacc

theorem v2SamplerT27B8_transition :
  ∀ {r M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t : ℕ} [Fact (NonSquare v1Modulus r)]
    (X : LaneIVC v1Modulus r 64 M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t) (aux : v2SamplerT27B8.Advice (Lin v1Modulus))
    (k : ℕ) (hk : 2 ^ k + 1 < v1Modulus), X.sponge = Duplex.v1 → 1 ≤ t → X.L = 2 ^ k →
    ∀ (inp : LaneFInput X) (m : ℕ) (env : Env v1Modulus), (v2SamplerT27B8.fPrimeFC X aux k hk inp).Spec m env →
    ∀ ω : Fin X.ww → Fin v1Modulus, X.valid (inp.eval env ω).zi ω →
    X.F (inp.eval env ω).zi ω = (fun j => (inp.zNext j).eval env) →
    let advice := v2SamplerT27B8.readAdvice aux env
    (v2SamplerT27B8.scheme X advice).Transition (inp.eval env ω)
      (((v2SamplerT27B8.fPrimeFC X aux k hk inp).main.output m).eval env) ∧
    ReplayBound 27 (v2SamplerT27B8.replay (r := r) (ℓ₀ := ℓ₀) (ℓ₁ := ℓ₁) (ℓ₂ := ℓ₂)
      advice (v2SamplerT27B8.requests X advice (inp.stmt.eval r env) (inp.π.eval r env))) :=
  Exec.Circuit.v2SamplerT27B8_transition

theorem v2SamplerT21B9_transition :
  ∀ {r M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t : ℕ} [Fact (NonSquare v1Modulus r)]
    (X : LaneIVC v1Modulus r 64 M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t) (aux : v2SamplerT21B9.Advice (Lin v1Modulus))
    (k : ℕ) (hk : 2 ^ k + 1 < v1Modulus), X.sponge = Duplex.v1 → 1 ≤ t → X.L = 2 ^ k →
    ∀ (inp : LaneFInput X) (m : ℕ) (env : Env v1Modulus), (v2SamplerT21B9.fPrimeFC X aux k hk inp).Spec m env →
    ∀ ω : Fin X.ww → Fin v1Modulus, X.valid (inp.eval env ω).zi ω →
    X.F (inp.eval env ω).zi ω = (fun j => (inp.zNext j).eval env) →
    let advice := v2SamplerT21B9.readAdvice aux env
    (v2SamplerT21B9.scheme X advice).Transition (inp.eval env ω)
      (((v2SamplerT21B9.fPrimeFC X aux k hk inp).main.output m).eval env) ∧
    ReplayBound 21 (v2SamplerT21B9.replay (r := r) (ℓ₀ := ℓ₀) (ℓ₁ := ℓ₁) (ℓ₂ := ℓ₂)
      advice (v2SamplerT21B9.requests X advice (inp.stmt.eval r env) (inp.π.eval r env))) :=
  Exec.Circuit.v2SamplerT21B9_transition

end ProtogaLattice.Claims.FPrime
