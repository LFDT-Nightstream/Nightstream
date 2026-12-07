import tests.Meta.AxiomAudit
import tests.Meta.NonVacuity
import tests.V1.Nega64

/-!
# Non-vacuity of Corollary 1's soundness target

`StepSound` (`tests/V1/Corollary1.lean`) is Corollary 1's special soundness for one step: a
folding range proof on the fresh input, then DR-001's fold on `(f, f_RP)`. As in
`tests/Meta/NonVacuity.lean`, `StepSoundNonVacuous` lists every hypothesis of `StepSound` on a
fixed instance and asserts that some prover satisfies all of them. The `example` after it feeds
them to `stepSound`, so that a hypothesis copied wrongly fails the build.

The instance is the toy of `tests/Meta/NonVacuity.lean`: `ZMod 11` with the centred absolute value
(`toyNorm`), `C = S = {−1, 0, 1}` with `T = 1` (`toyC`), `A = I` (`κ = m = 1`), the row
`f(w) = w² − w`, `k = 1` and `d = 2`. The range proof is the simplest sound one, `sendRP`: the
prover sends its witness `P`, the verifier checks `A P = t` and `‖P‖ ≤ B`, and the output is
`x_RP = P` with the row `x_RP − w`. That row forces every opening to equal `P`, so `sendRP` is
complete and sound for every norm model and every `B_ext` and `ϱ` (`sendRP_complete`,
`sendRP_sound`). The fold then runs on two rows, so `t = 1`.

The accumulator is `t_0 = 2` with `x_0 = 2`, `u = 1`, `β = 0` and `e = f(2) = 2`, of bound
`γ_0 = 2`. The fresh commitment is `t_1 = 1`, whose opening `1` satisfies `f` and has norm
`B = 1`. The output bound is `γ = γ_0 + kTB = 3`, so `B_ext = 2γ = 6` and `ϱ = 2T = 2`. The
honest prover of `StepComplete` passes at every challenge, which covers the whole grid.

`StepHonestRun` is the general form: for every complete range proof (`RPComplete`) and every
valid input, the honest prover of `StepComplete` satisfies `StepSoundFor`'s hypothesis on the
transcripts at every path and every `δ, α ∈ S`, `c ∈ S^k`, with output bound `γ + kTB`. It covers
`StepNC`, the same claim with DR-003's range proof over `R_q`: that range proof is complete
(`negaNCFoldingRangeProof`), so `StepHonestRun` applies to it (`stepHonestRun_nc`). `StepNC` is covered
there on every instance, not on a fixed one, since a fixed instance would need a ring `R_q` and
the field `E`.
-/

namespace ProtogaLattice.Tests.StepNonVacuity

open MvPolynomial Finset ProtogaLattice.Math ProtogaLattice.Relations
open ProtogaLattice.Tests.Corollary1 ProtogaLattice.Tests.Nega64
open ProtogaLattice.Tests.Counterexamples (toyNorm toyC)
open ProtogaLattice.Tests.NonVacuity (toy_card)
open scoped Matrix

/-! ## The range proof that sends the witness -/

section SendRP

variable {R : Type} [CommRing R] {κ m n : ℕ}

/-- `sendRP`'s rows `x_RP,i − w_i`. -/
noncomputable def sendFRP : Fin m → MvPolynomial (Fin m ⊕ Fin m) R :=
  fun i => X (Sum.inl i) - X (Sum.inr i)

/-- `sendRP`'s verifier: the prover's message `P` opens `t` and has norm at most `B`. -/
def sendAccepts (N : NormModel R) (A : Matrix (Fin κ) (Fin m) R) (B : ℕ) (cm : Fin κ → R)
    (P : Fin m → R) (_ : Unit) : Prop :=
  A *ᵥ P = cm ∧ ∀ i, N.norm (P i) ≤ B

/-- `sendRP`'s output, `x_RP = P`. -/
def sendXRP (_ : Fin κ → R) (P : Fin m → R) (_ : Unit) : Fin m → R := P

theorem eval_sendFRP (x w : Fin m → R) (i : Fin m) :
    eval (Sum.elim x w) (sendFRP i : MvPolynomial (Fin m ⊕ Fin m) R) = x i - w i := by
  simp [sendFRP]

theorem totalDegree_sendFRP (i : Fin m) :
    (sendFRP i : MvPolynomial (Fin m ⊕ Fin m) R).totalDegree ≤ 1 :=
  (totalDegree_sub _ _).trans (max_le (MvPolynomial.totalDegree_X_le _) (MvPolynomial.totalDegree_X_le _))

theorem eval_append_inr (f : Fin n → MvPolynomial (Fin m) R) (x w : Fin m → R) (i : Fin n) :
    eval (Sum.elim x w) (Fin.append (fun i => rename Sum.inr (f i)) (sendFRP (R := R))
      (Fin.castAdd m i)) = eval w (f i) := by
  rw [Fin.append_left, eval_rename]
  rfl

theorem eval_append_send (f : Fin n → MvPolynomial (Fin m) R) (x w : Fin m → R) (i : Fin m) :
    eval (Sum.elim x w) (Fin.append (fun i => rename Sum.inr (f i)) (sendFRP (R := R))
      (Fin.natAdd n i)) = x i - w i := by
  rw [Fin.append_right, eval_sendFRP]

/-- `sendRP` is complete: the honest prover sends `w`. -/
theorem sendRP_complete (N : NormModel R) (A : Matrix (Fin κ) (Fin m) R)
    (f : Fin n → MvPolynomial (Fin m) R) (B : ℕ) :
    RPComplete N A f sendFRP B (sendAccepts N A B) sendXRP (fun _ w => w) := by
  intro cm w hA hn hf ρ
  refine ⟨⟨hA, hn⟩, N.opNorm_one_le, hA, by simpa using hn, fun i => ?_⟩
  refine Fin.addCases (fun i => ?_) (fun i => ?_) i
  · rw [eval_append_inr]
    exact hf i
  · rw [eval_append_send]
    exact sub_self _

/-- `sendRP` is sound for every `B_ext` and `ϱ`: the row `x_RP − w` makes the opening `P`. -/
theorem sendRP_sound (N : NormModel R) (A : Matrix (Fin κ) (Fin m) R)
    (f : Fin n → MvPolynomial (Fin m) R) (B Bext ϱ : ℕ) :
    RPSound N A f sendFRP B Bext ϱ Set.univ (sendAccepts N A B) sendXRP := by
  intro cm P wbar s h
  obtain ⟨⟨-, hP⟩, -, hA, -, hrows⟩ := h () (Set.mem_univ _)
  have hw : wbar = P := funext fun i => by
    have := hrows (Fin.natAdd n i)
    rw [eval_append_send] at this
    exact (sub_eq_zero.mp this).symm
  refine ⟨hA, fun i => hw ▸ hP i, fun i => ?_⟩
  have := hrows (Fin.castAdd m i)
  rwa [eval_append_inr] at this

end SendRP

/-! ## The honest prover meets the soundness hypothesis -/

/-- For every range proof that is complete in the sense of `RPComplete`, with `deg f_RP,i ≤ d`,
`deg f_i ≤ d` and `S ⊆ C`: for every valid accumulator `((t_0, x_0, u, β, e); w_0)` of bound `γ`
and every fresh input `(t_j; w_j) ∈ Ξ_{f,n,B}`, the honest prover of `StepCompleteFor` (range
proof messages `honest t_j w_j`, `F(δ)`, `G(ρ, δ, α)` and `w* = w_0 + ∑_j c_j w_j`) satisfies
`StepSoundFor`'s hypothesis on the transcripts with output bound `γ + kTB`, at every path tuple
and every `δ, α ∈ S`, `c ∈ S^k`. -/
def StepHonestRun : Prop :=
  ∀ (R : Type) [CommRing R] (N : NormModel R) (Ch : ChallengeSet N) (S : Finset R)
    (κ m n mRP nRP t k d γ B : ℕ) (A : Matrix (Fin κ) (Fin m) R)
    (f : Fin n → MvPolynomial (Fin m) R) (fRP : Fin nRP → MvPolynomial (Fin mRP ⊕ Fin m) R)
    (Path Prover : Type) (accepts : (Fin κ → R) → Prover → Path → Prop)
    (xRP : (Fin κ → R) → Prover → Path → Fin mRP → R)
    (honest : (Fin κ → R) → (Fin m → R) → Prover),
    RPComplete N A f fRP B accepts xRP honest → (∀ i, (fRP i).totalDegree ≤ d) →
    (∀ i, (f i).totalDegree ≤ d) → S ⊆ Ch.C →
    let pw : (Fin t → R) → ℕ → R := fun β i => ∏ l : Fin t, if i.testBit l then β l else 1
    let fc : Fin (n + nRP) → MvPolynomial (Fin mRP ⊕ Fin m) R :=
      Fin.append (fun i => rename Sum.inr (f i)) fRP
    let fh : Fin (n + nRP) → MvPolynomial (Option (Fin mRP ⊕ Fin m)) R := fun i =>
      ∑ l ∈ range (d + 1), X none ^ (d - l) * rename some (homogeneousComponent l (fc i))
    ∀ (cms : Fin (k + 1) → Fin κ → R) (x0 : Fin mRP → R) (u : R) (β : Fin t → R) (e : R)
      (ws : Fin (k + 1) → Fin m → R),
      (∀ j, A *ᵥ ws j = cms j) → (∀ i, N.norm (ws 0 i) ≤ γ) →
      ∑ i : Fin (n + nRP), pw β i * eval (Option.elim' u (Sum.elim x0 (ws 0))) (fh i) = e →
      (∀ j : Fin k, (∀ i, N.norm (ws j.succ i) ≤ B) ∧ ∀ i, eval (ws j.succ) (f i) = 0) →
      let rp : Fin k → Prover := fun j => honest (cms j.succ) (ws j.succ)
      let Fp : R → Polynomial R := fun δ => ∑ i : Fin (n + nRP),
        (∏ l : Fin t, if (i : ℕ).testBit l then
          Polynomial.C (β l) + Polynomial.X * Polynomial.C (δ ^ 2 ^ (l : ℕ)) else 1) *
        Polynomial.C (eval (Option.elim' u (Sum.elim x0 (ws 0))) (fh i))
      let F : (Fin k → Path) → R → Fin t → R := fun _ δ i => (Fp δ).coeff ((i : ℕ) + 1)
      let G : (Fin k → Path) → R → R → MvPolynomial (Fin k) R := fun ρ δ α =>
        aeval (Option.elim' (C u + ∑ j : Fin k, X j) fun v =>
            C (Sum.elim x0 (ws 0) v) +
              ∑ j : Fin k, X j * C (Sum.elim (xRP (cms j.succ) (rp j) (ρ j)) (ws j.succ) v))
          (∑ i : Fin (n + nRP), C (pw (fun l => β l + α * δ ^ 2 ^ (l : ℕ)) i) * fh i) -
          C ((Fp δ).eval α)
      let w : (Fin k → Path) → R → R → (Fin k → R) → Fin m → R :=
        fun _ _ _ c => ws 0 + ∑ j, c j • ws j.succ
      ∀ ρ : Fin k → Path, ∀ δ ∈ S, ∀ α ∈ S, ∀ c : Fin k → R, (∀ j, c j ∈ S) →
        (∀ j, accepts (cms j.succ) (rp j) (ρ j)) ∧
          (G ρ δ α).totalDegree ≤ d ∧ (G ρ δ α).coeff 0 = 0 ∧
          (∀ j, (G ρ δ α).coeff (Finsupp.single j d) = 0) ∧
          A *ᵥ w ρ δ α c = cms 0 + ∑ j, c j • cms j.succ ∧
          (∀ i, N.norm (w ρ δ α c i) ≤ γ + k * Ch.T * B) ∧
          ∑ i : Fin (n + nRP), pw (fun l => β l + α * δ ^ 2 ^ (l : ℕ)) i *
              eval (Option.elim' (u + ∑ j, c j)
                (Sum.elim (x0 + ∑ j, c j • xRP (cms j.succ) (rp j) (ρ j)) (w ρ δ α c))) (fh i) =
            e + ∑ i : Fin t, F ρ δ i * α ^ ((i : ℕ) + 1) + eval c (G ρ δ α)

theorem stepHonestRun : StepHonestRun := by
  intro R _ N Ch S κ m n mRP nRP t k d γ B A f fRP Path Prover accepts xRP honest hRP hdegRP hdeg
    hSC pw fc fh cms x0 u β e ws hA hn0 he hfresh rp Fp F G w ρ δ _ α _ c hc
  exact stepComplete.{0, 0} R N Ch κ m n mRP nRP t k d γ B A f fRP Path Prover accepts xRP honest
    hRP hdegRP hdeg cms x0 u β e ws hA hn0 he hfresh ρ δ α c fun j => hSC (hc j)

/-- DR-003's range proof over v1's ring meets `StepHonestRun`'s range-proof hypothesis, so
`StepHonestRun` covers `StepNC`'s soundness claim: `RPComplete` holds for `ncAcceptsNega`,
`ncXRPNega` and `ncHonestNega` with fresh bound `b − 1`, for a layout of `M ≥ D` slots
(`ncRPNega_complete`), and `deg f_RP ≤ ℓ₁ + 1` (`totalDegree_ncFRP_le`). -/
theorem stepHonestRun_nc (q D : ℕ) [Fact q.Prime] [NeZero D]
    (hmon : (Polynomial.X ^ D + 1 : Polynomial (ZMod q)).Monic)
    (E : Type) [Field E] [Algebra (ZMod q) E] (ν : ℕ) (bE : Module.Basis (Fin ν) (ZMod q) E)
    (SE : Finset E) (ℓ₀ ℓ₁ n' M b κ n : ℕ) (idx : (Fin ℓ₀ → Bool) ≃ Fin M)
    (pos : (Fin ℓ₁ → Bool) ≃ Fin n') (A : Matrix (Fin κ) (Fin n') (PolyN (ZMod q) D))
    (f : Fin n → MvPolynomial (Fin n') (PolyN (ZMod q) D)) (hM : D ≤ M) (hb : 1 ≤ b) :
    RPComplete (negaNorm q D) A f (ncFRPNega q D bE ℓ₁ pos) (b - 1)
        (ncAcceptsNega q D hmon bE ℓ₀ ℓ₁ b idx) (ncXRPNega q D bE ℓ₀ ℓ₁)
        (ncHonestNega q D hmon bE ℓ₀ ℓ₁ b idx pos) ∧
      ∀ a, (ncFRPNega q D bE ℓ₁ pos a).totalDegree ≤ ℓ₁ + 1 :=
  ⟨ncRPNega_complete hmon bE SE idx pos A f hM hb, Protocols.totalDegree_ncFRP_le bE pos⟩

/-! ## The instance -/

/-- The fresh row `f(w) = w² − w`. -/
noncomputable def stepF : Fin 1 → MvPolynomial (Fin 1) (ZMod 11) := fun _ => X 0 ^ 2 - X 0

theorem stepF_totalDegree (i : Fin 1) : (stepF i).totalDegree ≤ 2 :=
  (totalDegree_sub _ _).trans
    (max_le ((totalDegree_pow _ _).trans (by have := MvPolynomial.totalDegree_X_le (R := ZMod 11) (0 : Fin 1); omega))
      ((MvPolynomial.totalDegree_X_le _).trans (by omega)))

theorem eval_stepF (w : Fin 1 → ZMod 11) (i : Fin 1) : eval w (stepF i) = w 0 ^ 2 - w 0 := by
  simp [stepF]

/-- `StepSound`'s hypotheses on the toy instance with `sendRP`: some prover passes every check at
every challenge of the grid. -/
def StepSoundNonVacuous : Prop :=
  let S : Finset (ZMod 11) := {-1, 0, 1}
  let A : Matrix (Fin 1) (Fin 1) (ZMod 11) := 1
  let accepts : (Fin 1 → ZMod 11) → (Fin 1 → ZMod 11) → Unit → Prop := sendAccepts toyNorm A 1
  let xRP : (Fin 1 → ZMod 11) → (Fin 1 → ZMod 11) → Unit → Fin 1 → ZMod 11 := sendXRP
  let cms : Fin 2 → Fin 1 → ZMod 11 := ![![2], ![1]]
  let x0 : Fin 1 → ZMod 11 := ![2]
  let u : ZMod 11 := 1
  let β : Fin 1 → ZMod 11 := ![0]
  let e : ZMod 11 := 2
  let pw : (Fin 1 → ZMod 11) → ℕ → ZMod 11 :=
    fun β i => ∏ l : Fin 1, if i.testBit l then β l else 1
  let fc : Fin (1 + 1) → MvPolynomial (Fin 1 ⊕ Fin 1) (ZMod 11) :=
    Fin.append (fun i => rename Sum.inr (stepF i)) sendFRP
  let fh : Fin (1 + 1) → MvPolynomial (Option (Fin 1 ⊕ Fin 1)) (ZMod 11) := fun i =>
    ∑ l ∈ range (2 + 1), X none ^ (2 - l) * rename some (homogeneousComponent l (fc i))
  RPSound toyNorm A stepF sendFRP 1 6 2 Set.univ accepts xRP ∧
    (∀ i, (sendFRP i : MvPolynomial (Fin 1 ⊕ Fin 1) (ZMod 11)).totalDegree ≤ 2) ∧
    2 * 3 ≤ 6 ∧ 2 * toyC.T ≤ 2 ∧ S ⊆ toyC.C ∧ 1 ≤ 2 ∧ 2 < S.card ∧ 2 ^ 1 - 1 < S.card ∧
    1 + 1 ≤ 2 ^ 1 ∧ (∀ i, (stepF i).totalDegree ≤ 2) ∧
    ∃ (rp : Fin 1 → Fin 1 → ZMod 11) (F : (Fin 1 → Unit) → ZMod 11 → Fin 1 → ZMod 11)
      (G : (Fin 1 → Unit) → ZMod 11 → ZMod 11 → MvPolynomial (Fin 1) (ZMod 11))
      (w : (Fin 1 → Unit) → ZMod 11 → ZMod 11 → (Fin 1 → ZMod 11) → Fin 1 → ZMod 11),
      ∀ ρ : Fin 1 → Unit, (∀ j, ρ j ∈ (Set.univ : Set Unit)) → ∀ δ ∈ S, ∀ α ∈ S,
        ∀ c : Fin 1 → ZMod 11, (∀ j, c j ∈ S) →
          (∀ j, accepts (cms j.succ) (rp j) (ρ j)) ∧
            (G ρ δ α).totalDegree ≤ 2 ∧ (G ρ δ α).coeff 0 = 0 ∧
            (∀ j, (G ρ δ α).coeff (Finsupp.single j 2) = 0) ∧
            A *ᵥ w ρ δ α c = cms 0 + ∑ j, c j • cms j.succ ∧
            (∀ i, toyNorm.norm (w ρ δ α c i) ≤ 3) ∧
            ∑ i : Fin (1 + 1), pw (fun l => β l + α * δ ^ 2 ^ (l : ℕ)) i *
                eval (Option.elim' (u + ∑ j, c j)
                  (Sum.elim (x0 + ∑ j, c j • xRP (cms j.succ) (rp j) (ρ j)) (w ρ δ α c))) (fh i) =
              e + ∑ i : Fin 1, F ρ δ i * α ^ ((i : ℕ) + 1) + eval c (G ρ δ α)

/-- The accumulator equation of the instance: `pow_0(β) f^h(1, 2) + pow_1(β) f_RP^h(1, 2, 2)`
is `f(2) + 0 = 2`. -/
theorem step_hacc :
    ∑ i : Fin (1 + 1), (∏ l : Fin 1, if (i : ℕ).testBit l then (![0] : Fin 1 → ZMod 11) l else 1) *
      eval (Option.elim' 1 (Sum.elim ![2] ![2]))
        (∑ l ∈ range (2 + 1), X none ^ (2 - l) * rename some (homogeneousComponent l
          (Fin.append (fun i => rename Sum.inr (stepF i)) (sendFRP (R := ZMod 11)) i))) = 2 := by
  have hdeg : ∀ i, (Fin.append (fun i => rename Sum.inr (stepF i)) (sendFRP (R := ZMod 11))
      i).totalDegree ≤ 2 := fun i => Fin.addCases
    (fun i => by rw [Fin.append_left]; exact (totalDegree_rename_le _ _).trans (stepF_totalDegree i))
    (fun i => by rw [Fin.append_right]; exact (totalDegree_sendFRP i).trans (by omega)) i
  have hh : ∀ i, eval (Option.elim' 1 (Sum.elim ![2] ![2]))
      (∑ l ∈ range (2 + 1), X none ^ (2 - l) * rename some (homogeneousComponent l
        (Fin.append (fun i => rename Sum.inr (stepF i)) (sendFRP (R := ZMod 11)) i))) =
      eval (Sum.elim ![2] ![2]) (Fin.append (fun i => rename Sum.inr (stepF i))
        (sendFRP (R := ZMod 11)) i) := fun i => eval_homogenize_one (hdeg i) _
  simp only [hh, Fin.sum_univ_add, Fin.sum_univ_one, eval_append_inr, eval_append_send, eval_stepF]
  decide

theorem stepSoundNonVacuous : StepSoundNonVacuous := by
  unfold StepSoundNonVacuous
  intro S A accepts xRP cms x0 u β e pw fc fh
  have hc := stepComplete.{0, 0} (ZMod 11) toyNorm toyC 1 1 1 1 1 1 1 2 2 1 A stepF sendFRP Unit
    (Fin 1 → ZMod 11) accepts xRP (fun _ w => w) (sendRP_complete _ _ _ _)
    (fun i => (totalDegree_sendFRP i).trans (by omega)) stepF_totalDegree cms x0 u β e cms
    (fun _ => Matrix.one_mulVec _) (fun i => by fin_cases i; decide) step_hacc
    (fun j => by
      fin_cases j
      exact ⟨fun i => by fin_cases i; decide, fun i => by rw [eval_stepF]; decide⟩)
  let Fp : ZMod 11 → Polynomial (ZMod 11) := fun δ => ∑ i : Fin (1 + 1),
    (∏ l : Fin 1, if (i : ℕ).testBit l then
      Polynomial.C (β l) + Polynomial.X * Polynomial.C (δ ^ 2 ^ (l : ℕ)) else 1) *
    Polynomial.C (eval (Option.elim' u (Sum.elim x0 (cms 0))) (fh i))
  refine ⟨sendRP_sound _ _ _ _ _ _, fun i => (totalDegree_sendFRP i).trans (by omega), le_rfl,
    le_rfl, subset_refl _, by omega, by simp [S, toy_card], by simp [S, toy_card], le_rfl,
    stepF_totalDegree, fun j => cms j.succ, fun _ δ i => (Fp δ).coeff ((i : ℕ) + 1),
    fun ρ δ α => aeval (Option.elim' (C u + ∑ j : Fin 1, X j) fun v =>
        C (Sum.elim x0 (cms 0) v) +
          ∑ j : Fin 1, X j * C (Sum.elim (xRP (cms j.succ) (cms j.succ) (ρ j)) (cms j.succ) v))
      (∑ i : Fin (1 + 1), C (pw (fun l => β l + α * δ ^ 2 ^ (l : ℕ)) i) * fh i) -
        C ((Fp δ).eval α),
    fun _ _ _ c => cms 0 + ∑ j, c j • cms j.succ, fun ρ _ δ _ α _ c hcS => ?_⟩
  obtain ⟨h1, h2, h3, h4, h5, h6, h7⟩ := hc ρ δ α c hcS
  exact ⟨h1, h2, h3, h4, h5, fun i => (h6 i).trans (by decide), h7⟩

example (h : StepSoundNonVacuous) : True := by
  obtain ⟨hRP, hdegRP, hBext, hϱ, hSC, hd, hcard, hcardt, hn, hdeg, rp, F, G, w, hacc⟩ := h
  exact (fun _ => trivial) (stepSound.{0, 0} (ZMod 11) toyNorm toyC {-1, 0, 1} 1 1 1 1 1 1 1 2 3 1
    6 2 1 stepF sendFRP Unit (Fin 1 → ZMod 11) Set.univ (sendAccepts toyNorm 1 1) sendXRP hRP
    hdegRP hBext hϱ hSC hd hcard hcardt hn hdeg ![![2], ![1]] ![2] 1 ![0] 2 rp F G w hacc)

#audit_axioms ProtogaLattice.Tests.StepNonVacuity.sendRP_complete
#audit_axioms ProtogaLattice.Tests.StepNonVacuity.sendRP_sound
#audit_axioms ProtogaLattice.Tests.StepNonVacuity.stepHonestRun
#audit_axioms ProtogaLattice.Tests.StepNonVacuity.stepHonestRun_nc
#audit_axioms ProtogaLattice.Tests.StepNonVacuity.step_hacc
#audit_axioms ProtogaLattice.Tests.StepNonVacuity.stepSoundNonVacuous

end ProtogaLattice.Tests.StepNonVacuity

#audit_axioms ProtogaLattice.Tests.StepNonVacuity.eval_append_inr

#audit_axioms ProtogaLattice.Tests.StepNonVacuity.eval_append_send

#audit_axioms ProtogaLattice.Tests.StepNonVacuity.eval_sendFRP

#audit_axioms ProtogaLattice.Tests.StepNonVacuity.eval_stepF

#audit_axioms ProtogaLattice.Tests.StepNonVacuity.stepF_totalDegree

#audit_axioms ProtogaLattice.Tests.StepNonVacuity.totalDegree_sendFRP
