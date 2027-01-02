import ProtogaLattice.Proofs.Compression.Fresh.Direct.SharedClaim
import ProtogaLattice.Proofs.Compression.Fresh.Direct.Complete

/-!
# Completeness of the one sum-check for a direct batch and a side claim

Decision record: `paper/decisions/DR-045-direct-close-compression.md`, section 9. The soundness
of `DirectFresh.sharedGame` is `sharedGame_avoids`. Here is the converse for the game's run, in
the style of `jointGame_complete`: on a table that clears the batch, with a true side claim, the
prover has a message at each move with which the verifier accepts at every challenge. No
challenge fails the honest prover.

The round messages are encoded, so the honest prover needs a message for each true round
polynomial. `RoundCodec.derived` has one for every polynomial of the degree. `RoundCodec.quotient`
has one for a multiple of the round's equality factor whose cofactor has one degree less, which
the batch's true rounds are when there is no side claim.

* `codedSumcheck_complete`: the true round polynomials, encoded, bring a true claim to the true
  final value at a point of all the coordinates.
* `compactMainGame_complete`: on true named values the scalar main sum-check with two elements
  a round accepts.
* `sharedGame_complete`, `sharedGame_complete_prob`: **the game accepts a table that clears the
  batch**, with probability 1 under the strategy `ensuring`.
* `derived_encodes_rounds`: the encoding that leaves out the linear coefficient loses no round.
* `DirectBatch.cofactor`, `DirectBatch.rounds_eq_factor`, `DirectBatch.cofactor_natDegree`:
  **the batch's true round polynomial is its equality factor times a cofactor of one degree
  less.**
* `DirectBatch.inner`, `DirectBatch.inner_degree`: the batch's combination without its equality
  factor.
* `quotient_encodes_rounds`: the quotient encoding loses no round of a batch with no side
  claim.
-/

namespace ProtogaLattice.Compression.Game

open ProtogaLattice.Compression.Lib Polynomial

variable {K : Type} [Field K] [Fintype K] [DecidableEq K]

/-- **The encoded sum-check on a true claim.** When each true round polynomial has a message,
the prover sends it, every challenge is accepted, and the run ends in the true value at a point
of `n` coordinates. -/
theorem codedSumcheck_complete {d n : ℕ} (codec : RoundCodec K d) {truth : List K → K}
    {round : List K → K[X]} (model : RoundTruth d n truth round)
    (encodes : ∀ point : List K, point.length < n →
      ∃ m, codec.decode point (truth point) m = round point)
    (remaining : ℕ) (point : List K) (room : point.length + remaining = n) :
    CanEnsure (codedSumcheck codec round remaining point (truth point)) fun res =>
      res.2 = truth res.1 ∧ res.1.length = n := by
  induction remaining generalizing point with
  | zero => exact ⟨rfl, by simpa using room⟩
  | succ r ih =>
    have short : point.length < n := by omega
    obtain ⟨m, sent⟩ := encodes point short
    refine ⟨m, fun c => ?_⟩
    dsimp only
    rw [sent, model.binds point c short]
    exact ih _ (by simp; omega)

end ProtogaLattice.Compression.Game

namespace ProtogaLattice.Exec.IVC.DirectFresh

open Finset Polynomial ProtogaLattice.Math ProtogaLattice.Compression
  ProtogaLattice.Compression.Lib ProtogaLattice.Compression.Game

section CompactMain

variable {E : Type} [Field E] [Fintype E] [DecidableEq E]

/-- **The scalar main sum-check with two elements a round, on true named values.** When each
named value is its weighted sum of the table, the batched claim is the true sum at every `ω`
and `μ`, each true round polynomial has a message that leaves out its linear coefficient, and
the final value is the product that the verifier compares it with. -/
theorem compactMainGame_complete {wVars k eCount : ℕ} {W : ℕ → E}
    {G : Fin k → Fin eCount → ℕ → E} {v : Fin k → Fin eCount → E}
    (named : ∀ c e, v c e = cubeSum wVars fun x => W x * G c e x) :
    CanEnsure (compactMainGame wVars k eCount W G v) fun ok => ok = true := by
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
  have rounds := codedSumcheck_complete (RoundCodec.derived 1) truth
    (fun point short => RoundCodec.derived_encodes 1 point (truth.degree point short)
      (truth.halves point short)) wVars [] (by simp)
  rw [← start] at rounds
  refine rounds.bind _ ?_
  rintro ⟨p, claim⟩ ⟨final, length⟩
  have opened := product_truth_final p
    (Fin.cases W (fun _ => combinedG G ω μ) : Fin 2 → ℕ → E)
  rw [length] at opened
  have same : claim = mle p W * mle p (combinedG G ω μ) := final.trans opened
  exact decide_eq_true same

end CompactMain

section Shared

variable {E : Type} [Field E] [Fintype E] [DecidableEq E] {k eqs : ℕ}
  {B : DirectBatch E k eqs} {A : Fin k → Fin eqs → ℕ → ℕ → E} {W : ℕ → E} {w : ℕ}

/-- **The game accepts a table that clears the batch.** When every residual of the batch
vanishes on its rows and the side claim is true, the prover's true round polynomials, each in
its encoding, and its true named values bring the verifier to accept at every challenge: the
one sum-check ends in the true final value, the terminal check passes on the true named values,
and the scalar main sum-check ends in the opening of the table. It is the converse of
`sharedGame_avoids` for the game's run, and no challenge fails the honest prover.

`encodes` asks that the encoding has a message for each true round polynomial, and `names` that
the named message can hold the true values at each point. -/
theorem sharedGame_complete {D : ℕ} {codec : (Fin B.n → E) → RoundCodec E D} {S : SideClaim E}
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
    (encodes : ∀ α γ β mix (point : List E), point.length < B.n →
      ∃ m, (codec α).decode point (B.truth (B.columns w W A) α γ β point +
          mix * padTruth S.rounds B.n S.truth point) m =
        B.rounds (B.columns w W A) α γ β point +
          C mix * padRound S.rounds B.n S.truth S.round point)
    (names : ∀ ρ : List E, ∃ m, named m = fun c e => cubeSum w fun x => W x * G ρ c e x) :
    CanEnsure (sharedGame B A W w codec S G finish Named named) fun ok => ok = true := by
  classical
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
  have rounds := codedSumcheck_complete (codec α) truthAll (encodes α γ β mix) B.n [] (by simp)
  rw [← start] at rounds
  refine rounds.bind _ ?_
  rintro ⟨ρ, claim⟩ ⟨final, ρlen⟩
  obtain ⟨m, held⟩ := names ρ
  have v : ∀ c e, cubeSum w (fun x => W x * G ρ c e x) = named m c e := fun c e => by rw [held]
  refine ⟨m, ?_⟩
  have fresh : terminal B (α, γ, β, ρ, claim) (named m) =
      B.truth (B.columns w W A) α γ β ρ := by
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
      · change mle _ _ + named m _ e =
          mle _ (fun i => _ + cubeSum w (fun x => W x * A _ e i x))
        rw [mle_add, mle_weighted, ← v (B.run j) e]
        simp only [lanes]
  have sideEnd : finish ρ (named m) = padTruth S.rounds B.n S.truth ρ := by
    rw [padTruth_full _ short ρlen, ends ρ ρlen]
    rw [held]
  have passes : claim = terminal B (α, γ, β, ρ, claim) (named m) + mix * finish ρ (named m) := by
    rw [fresh, sideEnd]
    exact final
  dsimp only
  rw [ite_eq_left passes]
  exact compactMainGame_complete fun c e => (v c e).symm

/-- **The game accepts a table that clears the batch with probability 1**, under the strategy
`ensuring`. -/
theorem sharedGame_complete_prob {D : ℕ} {codec : (Fin B.n → E) → RoundCodec E D}
    {S : SideClaim E} {G : List E → Fin k → Fin eqs → ℕ → E}
    {finish : List E → (Fin k → Fin eqs → E) → E}
    {Named : Type} [Nonempty Named] {named : Named → Fin k → Fin eqs → E}
    (degree : B.Degree) (fits : B.d ≤ D) (side : RoundTruth D S.rounds S.truth S.round)
    (short : S.rounds ≤ B.n)
    (lanes : ∀ ρ j e x, G ρ (B.run j) e x = mle ρ (fun i => A (B.run j) e i x))
    (ends : ∀ ρ : List E, ρ.length = B.n →
      S.truth (ρ.take S.rounds) = finish ρ fun c e => cubeSum w fun x => W x * G ρ c e x)
    (cleared : ∀ j, (∀ i < 2 ^ B.n, B.residual (B.lane j) (B.columns w W A) i = 0) ∧
      ∀ i < 2 ^ B.n, B.residual (B.ccs j) (B.columns w W A) i = 0)
    (claimed : S.claim = S.truth [])
    (encodes : ∀ α γ β mix (point : List E), point.length < B.n →
      ∃ m, (codec α).decode point (B.truth (B.columns w W A) α γ β point +
          mix * padTruth S.rounds B.n S.truth point) m =
        B.rounds (B.columns w W A) α γ β point +
          C mix * padRound S.rounds B.n S.truth S.round point)
    (names : ∀ ρ : List E, ∃ m, named m = fun c e => cubeSum w fun x => W x * G ρ c e x) :
    prob (ensuring fun ok => ok = true) (sharedGame B A W w codec S G finish Named named)
      (fun ok => ok = true) = 1 :=
  (sharedGame_complete degree fits side short lanes ends cleared claimed encodes names).prob_one

omit [Fintype E] [DecidableEq E] in
/-- **The encoding that leaves out the linear coefficient loses no round**: at the degree
`d + 1` it has a message for every true round polynomial of the batch and the side claim. -/
theorem derived_encodes_rounds {d : ℕ} {S : SideClaim E} (degree : B.Degree)
    (fits : B.d ≤ d + 1) (side : RoundTruth (d + 1) S.rounds S.truth S.round)
    (T : Fin B.members × Option (Fin eqs) → ℕ → E) (α : Fin B.n → E) (γ β mix : E)
    (point : List E) (inside : point.length < B.n) :
    ∃ m, (RoundCodec.derived d).decode point (B.truth T α γ β point +
        mix * padTruth S.rounds B.n S.truth point) m =
      B.rounds T α γ β point + C mix * padRound S.rounds B.n S.truth S.round point := by
  have truthAll := (((B.roundTruth T degree).roundTruth α γ β).mono fits).add
    ((roundTruth_pad (n := B.n) side).const_mul mix)
  exact RoundCodec.derived_encodes d point (truthAll.degree point inside)
    (truthAll.halves point inside)

namespace DirectBatch

variable (B : DirectBatch E k eqs)

/-- The batch's combination without its equality factor: the members' polynomials under the
powers of `β`, with `γ` between a member's two. -/
noncomputable def inner (γ β : E) : MvPolynomial (Option (Fin B.members × Option (Fin eqs))) E :=
  ∑ j : Fin B.members, MvPolynomial.C (β ^ (j : ℕ)) *
    (MvPolynomial.rename some (B.lane j) + MvPolynomial.C γ * MvPolynomial.rename some (B.ccs j))

omit [Fintype E] [DecidableEq E] in
theorem inner_degree {d : ℕ}
    (members : ∀ j, (B.lane j).totalDegree ≤ d ∧ (B.ccs j).totalDegree ≤ d) (γ β : E) :
    (B.inner γ β).totalDegree ≤ d := by
  refine MvPolynomial.totalDegree_finsetSum_le fun i _ => ?_
  refine (MvPolynomial.totalDegree_mul _ _).trans ?_
  rw [MvPolynomial.totalDegree_C, zero_add]
  refine (MvPolynomial.totalDegree_add _ _).trans (max_le ?_ ?_)
  · exact (MvPolynomial.totalDegree_rename_le _ _).trans (members i).1
  · refine (MvPolynomial.totalDegree_mul _ _).trans ?_
    rw [MvPolynomial.totalDegree_C, zero_add]
    exact (MvPolynomial.totalDegree_rename_le _ _).trans (members i).2

/-- **The cofactor of a round's equality factor**: the round polynomial of the members'
polynomials alone, weighted by the equality factors of the other coordinates. -/
noncomputable def cofactor (T : Fin B.members × Option (Fin eqs) → ℕ → E) (α : Fin B.n → E)
    (γ β : E) (pre suffix point : List E) : E[X] :=
  cubeSum (B.n - point.length - 1) fun i => C (eqEval pre point * eqAt suffix i) *
    MvPolynomial.aeval (fun s => lineAt (Lib.fold point (B.tables T α s)) i) (B.inner γ β)

omit [Fintype E] [DecidableEq E] in
/-- **The batch's true round polynomial is its equality factor times the cofactor.** -/
theorem rounds_eq_factor (T : Fin B.members × Option (Fin eqs) → ℕ → E) (α : Fin B.n → E)
    (γ β a : E) (point pre suffix : List E) (split : List.ofFn α = pre ++ a :: suffix)
    (len : pre.length = point.length) :
    B.rounds T α γ β point =
      (C (1 - a) + C (2 * a - 1) * X) * B.cofactor T α γ β pre suffix point := by
  classical
  unfold rounds combRound combination cofactor inner
  simp only [map_mul, MvPolynomial.aeval_X, tables, Option.elim_none, split]
  simp_rw [lineAt_equality pre suffix point a len, mul_assoc]
  rw [cubeSum_mul_left]
  refine congrArg _ (congrArg _ (funext fun i => ?_))
  rw [map_mul, mul_assoc]

omit [Fintype E] [DecidableEq E] in
/-- **The cofactor has one degree less than the round**: at most the degree of the members'
polynomials. -/
theorem cofactor_natDegree {d : ℕ}
    (members : ∀ j, (B.lane j).totalDegree ≤ d ∧ (B.ccs j).totalDegree ≤ d)
    (T : Fin B.members × Option (Fin eqs) → ℕ → E) (α : Fin B.n → E) (γ β : E)
    (pre suffix point : List E) : (B.cofactor T α γ β pre suffix point).natDegree ≤ d :=
  natDegree_cubeSum_le _ _ _ fun _ => (natDegree_C_mul_le _ _).trans
    ((natDegree_aeval_le _ _ fun _ => lineAt_natDegree _ _).trans (B.inner_degree members γ β))

end DirectBatch

omit [Fintype E] [DecidableEq E] in
/-- **The quotient encoding loses no round of a batch with no side claim.** With the equality
point `α` as the encoding's factors, each true round polynomial of the batch is its equality
factor times a cofactor of the members' degree, so it has a message of that many elements. -/
theorem quotient_encodes_rounds {d : ℕ} {S : SideClaim E}
    (members : ∀ j, (B.lane j).totalDegree ≤ d ∧ (B.ccs j).totalDegree ≤ d)
    (size : B.d = d + 1) (absent : ∀ point, S.truth point = 0)
    (silent : ∀ point, S.round point = 0)
    (T : Fin B.members × Option (Fin eqs) → ℕ → E) (α : Fin B.n → E) (γ β mix : E)
    (point : List E) (inside : point.length < B.n) :
    ∃ m, (RoundCodec.quotient (fun i => (List.ofFn α).getD i 0) d).decode point
        (B.truth T α γ β point + mix * padTruth S.rounds B.n S.truth point) m =
      B.rounds T α γ β point + C mix * padRound S.rounds B.n S.truth S.round point := by
  have degree : B.Degree := fun γ' β' => by
    rw [size]
    refine (MvPolynomial.totalDegree_mul _ _).trans ?_
    rw [MvPolynomial.totalDegree_X, add_comm]
    exact Nat.add_le_add_right (B.inner_degree members γ' β') 1
  have truth := (B.roundTruth T degree).roundTruth α γ β
  have noTruth : padTruth S.rounds B.n S.truth point = 0 := by
    unfold padTruth
    rw [absent, mul_zero]
  have noRound : padRound S.rounds B.n S.truth S.round point = 0 := by
    unfold padRound
    split_ifs
    · rw [silent, mul_zero]
    · rw [absent, mul_zero, map_zero]
  rw [noTruth, noRound, mul_zero, mul_zero, add_zero, add_zero]
  have inList : point.length < (List.ofFn α).length := by rw [List.length_ofFn]; exact inside
  have split : List.ofFn α = (List.ofFn α).take point.length ++
      (List.ofFn α).getD point.length 0 :: (List.ofFn α).drop (point.length + 1) := by
    rw [List.getD_eq_getElem _ _ inList, List.getElem_cons_drop, List.take_append_drop]
  refine RoundCodec.quotient_encodes _ d point
    (B.rounds_eq_factor T α γ β _ point _ _ split (by rw [List.length_take]; omega))
    (B.cofactor_natDegree members T α γ β _ _ point) (truth.halves point inside)

end Shared

end ProtogaLattice.Exec.IVC.DirectFresh
