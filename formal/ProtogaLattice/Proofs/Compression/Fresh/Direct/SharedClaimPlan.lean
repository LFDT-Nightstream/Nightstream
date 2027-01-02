import ProtogaLattice.Proofs.Compression.Fresh.Direct.SharedClaimComplete
import ProtogaLattice.Proofs.Compression.Game.Plan

/-!
# The honest prover's messages in the one sum-check for a direct batch and a side claim

Decision record: `paper/decisions/DR-050-final-composition.md`, section 9.

`sharedGame_complete` says that the prover has a message at each move. Here the messages
are named. The round message is a function `send` of the challenges and the point so far,
with the proof that it decodes to the true round polynomial. The named values are a
function `name` of the point. The plans below are those of `Game.Plan`, built by the steps
of the proofs of `codedSumcheck_complete`, `compactMainGame_complete` and
`sharedGame_complete`.

* `RoundCodec.derivedSend`, `RoundCodec.derived_decode_send`: **the message of a round
  polynomial in the encoding that leaves out the linear coefficient** is its other
  coefficients.
* `codedSumcheckPlan`: the plan of the encoded sum-check on a true claim.
* `compactMainPlan`: the plan of the scalar main sum-check on true named values.
* `sharedPlan`: **the plan of the game on a table that clears the batch.**
* `derived_decode_rounds`: the message of each true round polynomial of the batch and the
  side claim, in the encoding that leaves out the linear coefficient.
-/

namespace ProtogaLattice.Compression.Game

open ProtogaLattice.Compression.Lib Polynomial

variable {K : Type} [Field K]

/-- **The message of a round polynomial** in the encoding that leaves out the linear
coefficient: its coefficients other than the linear one. -/
noncomputable def RoundCodec.derivedSend (d : ℕ) (p : K[X]) : (RoundCodec.derived (K := K) d).Msg :=
  fun i => p.coeff (Fin.succAbove (1 : Fin (d + 2)) i)

/-- **The message of a polynomial of the degree with the claimed sum decodes to it.** -/
theorem RoundCodec.derived_decode_send (d : ℕ) (point : List K) {claim : K} {p : K[X]}
    (degree : p.natDegree ≤ d + 1) (sums : p.eval 0 + p.eval 1 = claim) :
    (RoundCodec.derived d).decode point claim (RoundCodec.derivedSend d p) = p := by
  change coeffPoly _ = p
  have full : derivedCoeffs d claim (fun i => p.coeff (Fin.succAbove (1 : Fin (d + 2)) i)) =
      fun i : Fin (d + 2) => p.coeff i := by
    have total := coeffPoly_check (fun i : Fin (d + 2) => p.coeff i)
    rw [coeffPoly_coeff p degree, sums, Fin.sum_univ_succAbove _ 1, Fin.sum_univ_succ] at total
    funext i
    refine Fin.succAboveCases 1 ?_ (fun j => ?_) i
    · simp only [derivedCoeffs, Fin.insertNth_apply_same]
      have first : (Fin.succAbove (1 : Fin (d + 2)) (0 : Fin (d + 1)) : ℕ) = 0 := rfl
      simp only [first] at total ⊢
      have zero : ((0 : Fin (d + 2)) : ℕ) = 0 := rfl
      have one : ((1 : Fin (d + 2)) : ℕ) = 1 := rfl
      rw [zero, one] at total
      rw [one, total]
      ring
    · simp only [derivedCoeffs, Fin.insertNth_apply_succAbove]
  unfold RoundCodec.derivedSend
  rw [full]
  exact coeffPoly_coeff p degree

variable [Fintype K] [DecidableEq K]

/-- **The plan of the encoded sum-check on a true claim**: at each round the prover sends
`send` of the point so far, which decodes to the true round polynomial. -/
noncomputable def codedSumcheckPlan {d n : ℕ} (codec : RoundCodec K d) {truth : List K → K}
    {round : List K → K[X]} (model : RoundTruth d n truth round) (send : List K → codec.Msg)
    (encodes : ∀ point : List K, point.length < n →
      codec.decode point (truth point) (send point) = round point)
    (remaining : ℕ) (point : List K) (room : point.length + remaining = n) :
    Plan (codedSumcheck codec round remaining point (truth point)) fun res =>
      res.2 = truth res.1 ∧ res.1.length = n := by
  induction remaining generalizing point with
  | zero => exact Plan.done ⟨rfl, by simpa using room⟩
  | succ r ih =>
    have short : point.length < n := by omega
    refine Plan.send (send point) fun c => ?_
    dsimp only
    rw [encodes point short, model.binds point c short]
    exact ih _ (by simp; omega)

end ProtogaLattice.Compression.Game

namespace ProtogaLattice.Exec.IVC.DirectFresh

open Finset Polynomial ProtogaLattice.Math ProtogaLattice.Compression
  ProtogaLattice.Compression.Lib ProtogaLattice.Compression.Game

section CompactMain

variable {E : Type} [Field E] [Fintype E] [DecidableEq E]

/-- **The plan of the scalar main sum-check with two elements a round, on true named
values**: at each round the prover sends the true round polynomial of the product of the
table and the combined weights, without its linear coefficient. -/
noncomputable def compactMainPlan {wVars k eCount : ℕ} {W : ℕ → E}
    {G : Fin k → Fin eCount → ℕ → E} {v : Fin k → Fin eCount → E}
    (named : ∀ c e, v c e = cubeSum wVars fun x => W x * G c e x) :
    Plan (compactMainGame wVars k eCount W G v) fun ok => ok = true := by
  intro ω μ
  dsimp only
  have truth := combRound_truth wVars 2
    (Fin.cases W (fun _ => combinedG G ω μ) : Fin 2 → ℕ → E) productComb productComb_degree
  have start : combinedClaim v ω μ = combTruth wVars
      (Fin.cases W (fun _ => combinedG G ω μ) : Fin 2 → ℕ → E) productComb [] := by
    rw [product_truth_nil]
    change _ = cubeSum wVars fun x => W x * combinedG G ω μ x
    rw [cubeSum_linear_comb]
    unfold combinedClaim
    simp only [named]
  have decodes : ∀ point : List E, point.length < wVars →
      (RoundCodec.derived 1).decode point
        (combTruth wVars (Fin.cases W (fun _ => combinedG G ω μ) : Fin 2 → ℕ → E) productComb
          point)
        (RoundCodec.derivedSend 1 (combRound wVars
          (Fin.cases W (fun _ => combinedG G ω μ) : Fin 2 → ℕ → E) productComb point)) =
      combRound wVars (Fin.cases W (fun _ => combinedG G ω μ) : Fin 2 → ℕ → E) productComb
        point :=
    fun point short => RoundCodec.derived_decode_send 1 point (truth.degree point short)
      (truth.halves point short)
  have rounds := codedSumcheckPlan (RoundCodec.derived 1) truth _ decodes wVars [] (by simp)
  rw [← start] at rounds
  refine rounds.bind _ ?_
  rintro ⟨p, claim⟩ ⟨final, length⟩
  have opened := product_truth_final p
    (Fin.cases W (fun _ => combinedG G ω μ) : Fin 2 → ℕ → E)
  rw [length] at opened
  have same : claim = mle p W * mle p (combinedG G ω μ) := final.trans opened
  exact Plan.done (decide_eq_true same)

end CompactMain

section Shared

variable {E : Type} [Field E] [Fintype E] [DecidableEq E] {k eqs : ℕ}
  {B : DirectBatch E k eqs} {A : Fin k → Fin eqs → ℕ → ℕ → E} {W : ℕ → E} {w : ℕ}

/-- **The plan of the game on a table that clears the batch.** The prover sends `send` at
each round of the one sum-check, which decodes to the true round polynomial of the batch
and the side claim, then the named message `name` of the point, which holds the table's
true named values, then the rounds of `compactMainPlan`. The conditions are those of
`sharedGame_complete`, with the two messages as functions. -/
noncomputable def sharedPlan {D : ℕ} {codec : (Fin B.n → E) → RoundCodec E D} {S : SideClaim E}
    {G : List E → Fin k → Fin eqs → ℕ → E} {finish : List E → (Fin k → Fin eqs → E) → E}
    {Named : Type} [Nonempty Named] {named : Named → Fin k → Fin eqs → E}
    (degree : B.Degree) (fits : B.d ≤ D) (side : RoundTruth D S.rounds S.truth S.round)
    (short : S.rounds ≤ B.n)
    (lanes : ∀ ρ j e x, G ρ (B.run j) e x = mle ρ (fun i => A (B.run j) e i x))
    (ends : ∀ ρ : List E, ρ.length = B.n →
      S.truth (ρ.take S.rounds) = finish ρ fun c e => cubeSum w fun x => W x * G ρ c e x)
    (cleared : ∀ j, (∀ i < 2 ^ B.n, B.residual (B.lane j) (B.columns w W A) i = 0) ∧
      ∀ i < 2 ^ B.n, B.residual (B.ccs j) (B.columns w W A) i = 0)
    (claimed : S.claim = S.truth [])
    (send : ∀ α : Fin B.n → E, E → E → E → List E → (codec α).Msg)
    (encodes : ∀ α γ β mix (point : List E), point.length < B.n →
      (codec α).decode point (B.truth (B.columns w W A) α γ β point +
          mix * padTruth S.rounds B.n S.truth point) (send α γ β mix point) =
        B.rounds (B.columns w W A) α γ β point +
          C mix * padRound S.rounds B.n S.truth S.round point)
    (name : List E → Named)
    (names : ∀ ρ : List E, named (name ρ) = fun c e => cubeSum w fun x => W x * G ρ c e x) :
    Plan (sharedGame B A W w codec S G finish Named named) fun ok => ok = true := by
  intro α γ β mix
  have ht := B.roundTruth (B.columns w W A) degree
  have truthAll := ((ht.roundTruth α γ β).mono fits).add
    ((roundTruth_pad (n := B.n) side).const_mul mix)
  have vanishes (T : ℕ → E) (hT : ∀ i < 2 ^ B.n, T i = 0) : mle (List.ofFn α) T = 0 := by
    rw [mle_congr (u := fun _ => 0) _ fun i hi => hT i (by simpa using hi), mle_const]
  have zero : B.truth (B.columns w W A) α γ β [] = 0 := by
    rw [ht.start]
    refine Finset.sum_eq_zero fun j _ => ?_
    rw [vanishes _ (cleared j).1, vanishes _ (cleared j).2]
    ring
  have start : mix * (2 ^ (B.n - S.rounds) * S.claim) =
      B.truth (B.columns w W A) α γ β [] + mix * padTruth S.rounds B.n S.truth [] := by
    rw [zero, padTruth_nil, claimed, zero_add]
  have rounds := codedSumcheckPlan (codec α) truthAll (send α γ β mix) (encodes α γ β mix)
    B.n [] (by simp)
  rw [← start] at rounds
  refine rounds.bind _ ?_
  rintro ⟨ρ, claim⟩ ⟨final, ρlen⟩
  have held := names ρ
  have v : ∀ c e, cubeSum w (fun x => W x * G ρ c e x) = named (name ρ) c e :=
    fun c e => by rw [held]
  refine Plan.send (name ρ) ?_
  have fresh : terminal B (α, γ, β, ρ, claim) (named (name ρ)) =
      B.truth (B.columns w W A) α γ β ρ := by
    classical
    unfold terminal DirectBatch.truth
    have last := combTruth_final (B.tables (B.columns w W A) α) (B.combination γ β) ρ
    rw [ρlen] at last
    rw [last]
    apply congrArg (fun z => MvPolynomial.eval z _)
    funext s
    cases s with
    | none => exact (mle_eqAt _ _ (ρlen.trans List.length_ofFn.symm)).symm
    | some p =>
      rcases p with ⟨j, _ | e⟩
      · change mle _ _ + 0 = mle _ (fun i => _ + (0 : E))
        simp
      · change mle _ _ + named (name ρ) _ e =
          mle _ (fun i => _ + cubeSum w (fun x => W x * A _ e i x))
        rw [mle_add, mle_weighted, ← v (B.run j) e]
        simp only [lanes]
  have sideEnd : finish ρ (named (name ρ)) = padTruth S.rounds B.n S.truth ρ := by
    rw [padTruth_full _ short ρlen, ends ρ ρlen]
    rw [held]
  have passes : claim = terminal B (α, γ, β, ρ, claim) (named (name ρ)) +
      mix * finish ρ (named (name ρ)) := by
    rw [fresh, sideEnd]
    exact final
  dsimp only
  rw [ite_eq_left passes]
  exact compactMainPlan fun c e => (v c e).symm

omit [Fintype E] [DecidableEq E] in
/-- **The message of each true round polynomial of the batch and the side claim**, in the
encoding that leaves out the linear coefficient, decodes to it. -/
theorem derived_decode_rounds {d : ℕ} {S : SideClaim E} (degree : B.Degree)
    (fits : B.d ≤ d + 1) (side : RoundTruth (d + 1) S.rounds S.truth S.round)
    (T : Fin B.members × Option (Fin eqs) → ℕ → E) (α : Fin B.n → E) (γ β mix : E)
    (point : List E) (inside : point.length < B.n) :
    (RoundCodec.derived d).decode point (B.truth T α γ β point +
        mix * padTruth S.rounds B.n S.truth point)
      (RoundCodec.derivedSend d (B.rounds T α γ β point +
        C mix * padRound S.rounds B.n S.truth S.round point)) =
      B.rounds T α γ β point + C mix * padRound S.rounds B.n S.truth S.round point := by
  have truthAll := (((B.roundTruth T degree).roundTruth α γ β).mono fits).add
    ((roundTruth_pad (n := B.n) side).const_mul mix)
  exact RoundCodec.derived_decode_send d point (truthAll.degree point inside)
    (truthAll.halves point inside)

end Shared

end ProtogaLattice.Exec.IVC.DirectFresh
