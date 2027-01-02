import ProtogaLattice.Proofs.Compression.Verifier.Complete
import ProtogaLattice.Proofs.Compression.Verifier.Sound
import ProtogaLattice.Proofs.Compression.Game.CompletenessError

/-!
# Completeness of the compression verifier as a game

Decision record: `paper/decisions/DR-028-akita-compression.md`, section 5.
`Proofs.Compression.Verifier.Complete` is completeness at the level of the claims: the honest
sums and the honest values pass each check. Here is the statement about the run of
`Verifier.game`: the prover has a message at each move with which the verifier accepts, except
at two kinds of challenge that leave the honest prover without a proof.

* A lookup challenge `τ_k` that is a table value has no inverse `1/(τ_k − w)` (`tauDegenerate`).
* A challenge with `1 + ω^(2^i) = 0` has no row point for the key (`omegaDegenerate`).

The verifier rejects at both, so the completeness error is the two densities and not zero.

* `honestInverses`, `honestInverses_spec`: the table `V` of the honest inverses.
* `tauDegenerate`, `omegaDegenerate`, `completenessError`: the failing challenges and their
  densities.
* `game_complete`: **the certificate**: for a witness that satisfies `Relation` with honest
  counts, the game reaches acceptance of the statement and the table off the failing sets.
* `game_complete_prob`: some prover strategy is accepted with probability at least
  `1 − completenessError`.
-/

namespace ProtogaLattice.Compression.Verifier

open Finset ProtogaLattice.Compression.Lib ProtogaLattice.Compression.Algebra
open ProtogaLattice.Compression.Game Polynomial

variable {F K : Type} [Field F] [Fintype F] [DecidableEq F] [Field K] [Fintype K] [DecidableEq K]
  [Algebra F K]

local notation "ι" => algebraMap F K

variable (P : Params F K)

/-- The table `V` of the honest inverses: cell `k · 2^span + x` holds `1/(τ_k − W x)`. -/
noncomputable def honestInverses (W : ℕ → F) (τ : Fin P.lookups → F) : ℕ → F := fun x =>
  if h : x / 2 ^ P.spanVars < P.lookups then 1 / (τ ⟨_, h⟩ - W (x % 2 ^ P.spanVars)) else 0

omit [Fintype F] [DecidableEq F] [Field K] [Fintype K] [DecidableEq K] [Algebra F K] in
theorem honestInverses_spec (wf : WellFormed P) (W : ℕ → F) (τ : Fin P.lookups → F) :
    HonestInverses P W (honestInverses P W τ) τ := by
  intro c table k y cell
  have inside : (P.shape c).witness.offset + y < 2 ^ P.spanVars :=
    lt_of_lt_of_le (Nat.add_lt_add_left cell _) (wf.span_fit c table).1
  have pos : 0 < 2 ^ P.spanVars := Nat.pow_pos two_pos
  have block : ((k : ℕ) * 2 ^ P.spanVars + (P.shape c).witness.offset + y) / 2 ^ P.spanVars =
      k := by
    rw [Nat.add_assoc, Nat.mul_comm, Nat.mul_add_div pos, Nat.div_eq_of_lt inside, add_zero]
  have cellOf : ((k : ℕ) * 2 ^ P.spanVars + (P.shape c).witness.offset + y) % 2 ^ P.spanVars =
      (P.shape c).witness.offset + y := by
    rw [Nat.add_assoc, Nat.mul_comm, Nat.mul_add_mod, Nat.mod_eq_of_lt inside]
  unfold inverseOf honestInverses
  rw [dite_eq_left (by rw [block]; exact k.isLt)]
  simp only [block, cellOf, Fin.eta]

open Classical in
/-- The lookup challenges with a table value among them: the honest prover has no inverse. -/
noncomputable def tauDegenerate : Finset (Fin P.lookups → F) :=
  univ.filter fun τ => ∃ c, (P.shape c).lookup = true ∧ ∃ k, ∃ v < 2 * (P.shape c).bound + 1,
    τ k = tableValue (P.shape c).bound v

open Classical in
/-- The challenges whose `ω` has no row point. -/
noncomputable def omegaDegenerate : Finset (Challenges P) :=
  univ.filter fun ch => ∃ i < P.rowVars, 1 + ch.omega ^ 2 ^ i = 0

/-- **The completeness error of the verifier**: the densities of the lookup challenges with a
table value and of the challenges without a row point. -/
noncomputable def completenessError : ℝ :=
  ((tauDegenerate P).card : ℝ) / Fintype.card (Fin P.lookups → F) +
    ((omegaDegenerate P).card : ℝ) / Fintype.card (Challenges P)

variable {P}

/-- **Completeness of the verifier's game.** Take a statement and a table `W` that satisfy
`Relation`, with honest counts in `W`. The prover names them, answers the lookup challenge with
the honest inverses, sends the true round polynomials of both sum-checks, the true values at
the first point and the true key value. Off the lookup challenges with a table value and the
challenges without a row point, the verifier accepts the statement and `W` at every
challenge. -/
theorem game_complete (vf : VerifierData P) (wf : WellFormed P) (matrix : MatrixSpec vf)
    (rows : P.rows ≤ 2 ^ P.rowVars)
    (key_fits : ∀ c, (P.shape c).witness.vars - P.laneVars ≤ P.keyBlockVars)
    (distinct : TablesDistinct P) (st : Statement P) (W : ℕ → F) (shaped : Shaped P st)
    (relation : Relation P st W) (counts : HonestCounts P W) :
    (game vf).EnsuresOff (fun r => r = some (st, W)) (completenessError P) := by
  classical
  refine ⟨st, W, tauDegenerate P, ((omegaDegenerate P).card : ℝ) / Fintype.card (Challenges P),
    by positivity, le_refl _, fun τ τ_out => ?_⟩
  have τ_ok : ∀ c, (P.shape c).lookup = true → ∀ k, ∀ v < 2 * (P.shape c).bound + 1,
      τ k ≠ tableValue (P.shape c).bound v := fun c table k v lt same =>
    τ_out (mem_filter.mpr ⟨mem_univ _, c, table, k, v, lt, same⟩)
  refine ⟨honestInverses P W τ, omegaDegenerate P, 0, le_refl _, by simp, fun ch ch_out => ?_⟩
  have regular : ∀ i < P.rowVars, 1 + ch.omega ^ 2 ^ i ≠ 0 := fun i lt zero =>
    ch_out (mem_filter.mpr ⟨mem_univ _, i, lt, zero⟩)
  refine CanEnsure.ensuresOff ?_
  have main_truth := combRound_truth P.witnessVars 3
    (mainTables P st W (honestInverses P W τ) τ ch) mainComb mainComb_degree
  have first := sumcheck_complete main_truth P.witnessVars [] (by simp)
  rw [main_truth_nil, honest_sum st W _ τ ch wf relation counts (honestInverses_spec P wf W τ)
    distinct τ_ok] at first
  refine first.bind _ ?_
  rintro _ ⟨ρ, rfl, ρ_length⟩
  refine ⟨(mle ρ (fun x => ι (W x)), columnAt P (honestInverses P W τ) ρ, keyTrue P ch ρ),
    fun col => ?_⟩
  have key_truth := combRound_truth (P.laneVars + P.keyBlockVars) 2 (keyTables ch ρ) productComb
    productComb_degree
  have block_fits (c : Fin P.claims) : (uses P ch ρ c).blocks ≤ 2 ^ P.keyBlockVars :=
    (shaped.blocks_le c).trans (Nat.pow_le_pow_right two_pos (key_fits c))
  have truth_nil : combTruth (P.laneVars + P.keyBlockVars) (keyTables ch ρ) productComb [] =
      keyTrue P ch ρ := by
    rw [product_truth_nil, cubeSum_eq_sum_range, show 2 ^ (P.laneVars + P.keyBlockVars) =
      P.lanes * 2 ^ P.keyBlockVars by rw [pow_add]; rfl]
    exact key_sum P.lanes P.keyBlockVars _ _ _ block_fits (pow_pos two_pos _)
  have second := sumcheck_complete key_truth (P.laneVars + P.keyBlockVars) [] (by simp)
  rw [truth_nil] at second
  refine second.bind _ ?_
  rintro _ ⟨kp, rfl, kp_length⟩
  refine ⟨mle (kp ++ rowPoint P.rowVars ch.omega)
    (keyTable P.lanes P.keyBlockVars P.rows fun i j h => ι (P.key i j h)), ?_⟩
  have key_final := product_truth_final kp (keyTables ch ρ)
  rw [kp_length] at key_final
  have accepts : Accepts vf st W (honestInverses P W τ) τ ch ρ
      (combTruth P.witnessVars (mainTables P st W (honestInverses P W τ) τ ch) mainComb ρ)
      (mle ρ (fun x => ι (W x)), columnAt P (honestInverses P W τ) ρ, keyTrue P ch ρ) col kp
      (combTruth (P.laneVars + P.keyBlockVars) (keyTables ch ρ) productComb kp)
      (mle (kp ++ rowPoint P.rowVars ch.omega)
        (keyTable P.lanes P.keyBlockVars P.rows fun i j h => ι (P.key i j h))) :=
    ⟨shaped, τ_ok, regular,
      key_final.trans (key_check_honest ch ρ kp wf st shaped ρ_length kp_length rows regular
        key_fits),
      main_check_honest vf st W _ τ ch ρ wf shaped ρ_length matrix, rfl, rfl,
      (mle_V_opening _ ρ wf ρ_length _ _).symm⟩
  change (if Accepts vf st W (honestInverses P W τ) τ ch ρ _ _ col kp _ _ then some (st, W)
    else none) = some (st, W)
  rw [ite_eq_left accepts]

/-- **Some prover strategy is accepted with probability at least `1 − completenessError`.** -/
theorem game_complete_prob (vf : VerifierData P) (wf : WellFormed P) (matrix : MatrixSpec vf)
    (rows : P.rows ≤ 2 ^ P.rowVars)
    (key_fits : ∀ c, (P.shape c).witness.vars - P.laneVars ≤ P.keyBlockVars)
    (distinct : TablesDistinct P) (st : Statement P) (W : ℕ → F) (shaped : Shaped P st)
    (relation : Relation P st W) (counts : HonestCounts P W) :
    ∃ strategy : Strategy (Option (Statement P × (ℕ → F))),
      1 - completenessError P ≤ prob strategy (game vf) fun r => r = some (st, W) :=
  (game_complete vf wf matrix rows key_fits distinct st W shaped relation counts).exists_strategy

end ProtogaLattice.Compression.Verifier
