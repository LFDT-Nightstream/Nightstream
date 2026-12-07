import ProtogaLattice.Implementation.Circuits.Lane.Transcript
import ProtogaLattice.Implementation.Circuits.Stack.Transcript
import ProtogaLattice.Implementation.Folding.Stack.Computation.StepSpec
import ProtogaLattice.Implementation.Folding.Lane.Computation.StepSpec

/-!
# The step on the lane cube: its verifier as a formal circuit

Decision record: `paper/decisions/DR-030-hybrid-encoding.md`, unit H4, as DR-027's
`Circuit.StackVerifier`. It checks the fold of the fresh instance into the input accumulator in
generator form with the executable verifier on the lane cube, `laneFsVerify` on DR-008's hashes
(`laneHash`), and outputs the folded accumulator in generator form. The circuit is the transcript
(`Implementation.Circuits.Lane.Transcript`), the check enabled by `e` (`Implementation.Circuits.Lane.Final`) and DR-001's fold on the
two stacked rows, over v1's prime for a ring of `N ≤ 64` coefficients, v1's at `N = 64`.

* `laneFoldFC`: `foldFC` at the whole point `ρ`, its result read as an accumulator on the lane cube
  with `λ⃗` and the output's multipliers `(μ'_0, K')`. `laneFoldFC_sound`: its values are
  `laneOut`'s fold.
* `laneVerifierFC_sound`: with `e ≠ 0` and the fold index below the cap `L`, its rows give
  `laneFsVerify`'s acceptance on the statement and the proof's encoding, with the result as
  `laneOut` and the next fold index.
* `laneVerifierFC_complete`: when `e = 0`, or `laneFsVerify` accepts, the prover's assignment
  satisfies every row and changes only the circuit's columns. `laneVerifierFC_complete_honest`:
  on the honest prover's proof (`laneFsProof` of `laneHonestClaimsC`), from
  `laneFsVerify_honest`, for witnesses in the relations it assumes.
* `laneVerifierFC_assumptions`: the result depends only on the circuit's columns and earlier
  ones.
-/

namespace ProtogaLattice.Exec.Circuit

variable (gates : SamplerGates)

open ProtogaLattice.Math ProtogaLattice.Relations ProtogaLattice.RoK ProtogaLattice.Protocols

/-! ## The fold -/

section Fold

variable {q : ℕ} [NeZero q] {N : ℕ} [Fact q.Prime] [NeZero N] (hq : 2 * N < q)
  {κ ℓ₀ ℓ₁ s ℓ₂ t : ℕ}

/-- `laneOut`'s fold in generator form: DR-001's folded instance at `d = 1` on
`pointFoldInput t cm₀ cm₁ u₀ Ŷ₀ Ŷ₁ σ` at `(δ, α, c)` with `F` and no `g`, the carried point `ρ`,
`λ⃗`, and the output's multipliers `μ0` and `K`. -/
def laneFoldFC (cm₀ cm₁ : Fin κ → RLin q N) (u₀ : RLin q N) (Y₀ Y₁ : Fin 2 → RLin q N)
    (σ δ α c : RLin q N) (F : Fin t → RLin q N) (ρ : Fin (ℓ₀ + ℓ₁) → ELin q)
    (lam : Fin ℓ₂ → ELin q) (μ0 : ELin q) (K : Fin s → Fin N → ELin q) :
    FormalCircuit q (LaneAccC (RLin q N) (ELin q) κ ℓ₀ ℓ₁ s ℓ₂ t N) :=
  (foldFC hq cm₀ cm₁ u₀ Y₀ Y₁ σ δ α c F ρ).mapOut fun o =>
    ⟨o.cm, o.r, lam, μ0, K, o.Y, o.β, o.e, o.u⟩

/-- The fold's values are DR-001's folded instance at `d = 1`, with the carried point, `λ⃗` and the
multipliers, as `laneOut` reads them. -/
theorem laneFoldFC_sound (r : ℕ) [Fact (NonSquare q r)] (cm₀ cm₁ : Fin κ → RLin q N)
    (u₀ : RLin q N) (Y₀ Y₁ : Fin 2 → RLin q N) (σ δ α c : RLin q N) (F : Fin t → RLin q N)
    (ρ : Fin (ℓ₀ + ℓ₁) → ELin q) (lam : Fin ℓ₂ → ELin q) (μ0 : ELin q)
    (K : Fin s → Fin N → ELin q) (m : ℕ) (env : Env q)
    (h : (laneFoldFC hq cm₀ cm₁ u₀ Y₀ Y₁ σ δ α c F ρ lam μ0 K).Spec m env) :
    let o := execVerifier 1 (Protocols.pointFoldInput t (fun i => (cm₀ i).eval env)
      (fun i => (cm₁ i).eval env) (u₀.eval env) (fun i => (Y₀ i).eval env)
      (fun i => (Y₁ i).eval env) (σ.eval env)) (δ.eval env) (α.eval env)
      (fun i => (F i).eval env) Fin.elim0 (c.eval env)
    laneAccEval r ((laneFoldFC hq cm₀ cm₁ u₀ Y₀ Y₁ σ δ α c F ρ lam μ0 K).main.output m) env =
      ⟨o.cm, fun j => (ρ j).eval env, fun j => (lam j).eval env, μ0.eval env,
        fun l k => (K l k).eval env, o.x, o.β, o.e, o.u⟩ := by
  intro o
  have hf := foldFC_sound hq r cm₀ cm₁ u₀ Y₀ Y₁ σ δ α c F ρ m env h
  simp only [accEval, Protocols.pointInst, Protocols.PointAccInst.mk.injEq] at hf
  obtain ⟨hcm, hr, hY, hβ, he, hu⟩ := hf
  simp only [laneFoldFC, FormalCircuit.mapOut_output, laneAccEval]
  rw [hcm, hr, hY, hβ, he, hu]

omit [Fact q.Prime] [NeZero N] in
theorem LaneAccDepends.of_fold {o : Protocols.PointAccInst (RLin q N) (ELin q) κ (ℓ₀ + ℓ₁) 2 t}
    {lam : Fin ℓ₂ → ELin q} {μ0 : ELin q} {K : Fin s → Fin N → ELin q} {m : ℕ}
    (ho : AccDepends o m) (hlam : ∀ j, (lam j).DependsBelow m) (hμ : μ0.DependsBelow m)
    (hK : ∀ l k, (K l k).DependsBelow m) :
    LaneAccDepends (⟨o.cm, o.r, lam, μ0, K, o.Y, o.β, o.e, o.u⟩ :
      LaneAccC (RLin q N) (ELin q) κ ℓ₀ ℓ₁ s ℓ₂ t N) m :=
  ⟨ho.1, ho.2.1, hlam, hμ, hK, ho.2.2.1, ho.2.2.2.1, ho.2.2.2.2.1, ho.2.2.2.2.2⟩

theorem laneFoldFC_assumptions {cm₀ cm₁ : Fin κ → RLin q N} {u₀ : RLin q N}
    {Y₀ Y₁ : Fin 2 → RLin q N} {σ δ α c : RLin q N} {F : Fin t → RLin q N}
    {ρ : Fin (ℓ₀ + ℓ₁) → ELin q} {lam : Fin ℓ₂ → ELin q} {μ0 : ELin q}
    {K : Fin s → Fin N → ELin q} {m : ℕ}
    (hcm₀ : ∀ i, (cm₀ i).DependsBelow m) (hcm₁ : ∀ i, (cm₁ i).DependsBelow m)
    (hu₀ : u₀.DependsBelow m) (hY₀ : ∀ i, (Y₀ i).DependsBelow m) (hY₁ : ∀ i, (Y₁ i).DependsBelow m)
    (hσ : σ.DependsBelow m) (hδ : δ.DependsBelow m) (hα : α.DependsBelow m) (hc : c.DependsBelow m)
    (hF : ∀ i, (F i).DependsBelow m) (hρ : ∀ j, (ρ j).DependsBelow m)
    (hlam : ∀ j, (lam j).DependsBelow m) (hμ : μ0.DependsBelow m)
    (hK : ∀ l k, (K l k).DependsBelow m) :
    (laneFoldFC hq cm₀ cm₁ u₀ Y₀ Y₁ σ δ α c F ρ lam μ0 K).Assumptions m ∧
      LaneAccDepends ((laneFoldFC hq cm₀ cm₁ u₀ Y₀ Y₁ σ δ α c F ρ lam μ0 K).main.output m)
        ((laneFoldFC hq cm₀ cm₁ u₀ Y₀ Y₁ σ δ α c F ρ lam μ0 K).main.next m) := by
  obtain ⟨hA, hD⟩ := foldFC_assumptions hq hcm₀ hcm₁ hu₀ hY₀ hY₁ hσ hδ hα hc hF hρ
  have hle := (foldFC hq cm₀ cm₁ u₀ Y₀ Y₁ σ δ α c F ρ).le_next m
  refine ⟨hA, ?_⟩
  rw [laneFoldFC, FormalCircuit.mapOut_output, FormalCircuit.mapOut_next]
  exact LaneAccDepends.of_fold hD (fun j => (hlam j).mono hle) (hμ.mono hle)
    fun l k => (hK l k).mono hle

theorem laneFoldFC_noPre (cm₀ cm₁ : Fin κ → RLin q N) (u₀ : RLin q N) (Y₀ Y₁ : Fin 2 → RLin q N)
    (σ δ α c : RLin q N) (F : Fin t → RLin q N) (ρ : Fin (ℓ₀ + ℓ₁) → ELin q)
    (lam : Fin ℓ₂ → ELin q) (μ0 : ELin q) (K : Fin s → Fin N → ELin q) :
    (laneFoldFC hq cm₀ cm₁ u₀ Y₀ Y₁ σ δ α c F ρ lam μ0 K).NoPre :=
  foldFC_noPre hq cm₀ cm₁ u₀ Y₀ Y₁ σ δ α c F ρ

end Fold

local notation "Q" => Params.v1Modulus

/-! ## Agreement below the start -/

section Forms

variable (r : ℕ) {N κ ℓ₀ ℓ₁ s ℓ₂ t w : ℕ}

theorem LLaneStatement.eval_agree {x : LLaneStatement Q N κ ℓ₀ ℓ₁ s ℓ₂ t w} {m : ℕ}
    (hx : x.DependsBelow m) {E env : Env Q} (h : ∀ i < m, E i = env i) :
    x.eval r E = x.eval r env := by
  obtain ⟨hpp, hidx, ha, hfr, hst⟩ := hx
  simp only [LLaneStatement.eval, hidx _ _ h, fun j => (hpp j) _ _ h, fun j => (hst j) _ _ h,
    fun i => rLin_eval_agree (hfr i) h, laneAccEval_agree r ha h]

theorem LLaneStatement.DependsBelow.mono {x : LLaneStatement Q N κ ℓ₀ ℓ₁ s ℓ₂ t w} {m m' : ℕ}
    (hx : x.DependsBelow m) (hm : m ≤ m') : x.DependsBelow m' :=
  ⟨fun j => (hx.1 j).mono hm, hx.2.1.mono hm, hx.2.2.1.mono hm, fun i => (hx.2.2.2.1 i).mono hm,
    fun j => (hx.2.2.2.2 j).mono hm⟩

end Forms

/-! ## The verifier -/

section Verifier

variable (r : ℕ) [Fact (NonSquare Q r)] {N ℓ₀ ℓ₁ ℓz M s ℓ₂ κ t : ℕ} [NeZero N]
  (idx : (Fin ℓ₀ → Bool) ≃ Fin M) (bits : Fin (s + 2) ↪ (Fin ℓ₂ → Bool)) (params : List ℕ)
  (b : ℕ) (cs : FqCCS Q (2 ^ (ℓ₀ + ℓ₁)) (2 ^ ℓz) s)

/-- DR-008's hashes of the step on the lane cube on `cs`, with its tag and its accumulator
digest. -/
abbrev laneStepHash : LaneHash Q r N κ ℓ₀ ℓ₁ s ℓ₂ t :=
  laneHash Duplex.v1 params N κ ℓ₀ ℓ₁ (mergedKh b cs.degree) s ℓ₂ t cs.w

/-- The step's verifier on the lane cube, enabled by `e`, from the input accumulator's digest
`dig`: the transcript, the check, then DR-001's fold on the two stacked rows at the whole point
`ρ`. Its result is the folded accumulator in generator form. -/
def laneVerifierFC (hN : N ≤ 64) (e : Lin Q) (x : LLaneStatement Q N κ ℓ₀ ℓ₁ s ℓ₂ t cs.w)
    (dig : List (Lin Q))
    (π : LStackProof Q N ℓ₀ ℓ₁ (mergedKh b cs.degree) (mergedKh b cs.degree) (s + 2) t) :
    FormalCircuit Q (LaneAccC (RLin Q N) (ELin Q) κ ℓ₀ ℓ₁ s ℓ₂ t N) :=
  (laneTranscriptFC gates params hN x dig π).andThen fun ch =>
  (laneCheckFC r (v1_twoN_lt hN) idx bits b cs e x.state x.acc ch.α ch.βlo ch.γ ch.ρ ch.lam π.msgs π.v1
    π.v0 π.Y1 π.Y0).andThen fun μK =>
  laneFoldFC (v1_twoN_lt hN) x.acc.cm x.fresh x.acc.u π.Y0 π.Y1 ch.σ ch.δ ch.αF ch.c π.F ch.ρ ch.lam
    μK.1 μK.2

/-- With `e ≠ 0` and the fold index below `L`, the verifier's rows give `laneFsVerify`'s
acceptance of the proof's encoding, with the result as the folded accumulator in generator form
and the next fold index. -/
theorem laneVerifierFC_sound_digest (hN : N ≤ 64) (e : Lin Q)
    (x : LLaneStatement Q N κ ℓ₀ ℓ₁ s ℓ₂ t cs.w) (dig : List (Lin Q))
    (π : LStackProof Q N ℓ₀ ℓ₁ (mergedKh b cs.degree) (mergedKh b cs.degree) (s + 2) t)
    (hℓ : ℓ₀ + ℓ₁ < 2 ^ 32) (hℓ₂ : ℓ₂ < 2 ^ 32) (ht : 1 ≤ t) (L m : ℕ) (env : Env Q)
    (h : (laneVerifierFC gates r idx bits params b cs hN e x dig π).Spec m env)
    (digest : LaneAccC (RqC Q N) (Fq2 Q r) κ ℓ₀ ℓ₁ s ℓ₂ t N → List UInt8)
    (hdig : digest (laneAccEval r x.acc env) = Duplex.bytesOfElems (dig.map (·.eval env)))
    (hen : e.eval env ≠ 0) (hL : (x.index.eval env).val < L) :
    laneFsVerify { laneStepHash (N := N) (ℓ₀ := ℓ₀) (κ := κ) (t := t) (ℓ₂ := ℓ₂) r params b cs with digest } cs b L idx bits (x.eval r env)
        (encodeStackProof (π.eval r env)) =
      some
        (laneAccEval r ((laneVerifierFC gates r idx bits params b cs hN e x dig π).main.output m) env,
          (x.index.eval env).val + 1) := by
  unfold laneVerifierFC at h ⊢
  have hc := laneTranscriptFC_sound_digest gates params r hN hℓ hℓ₂ x dig π m env h.1 digest hdig
  have h2 := h.2
  rw [FormalCircuit.andThen_output, FormalCircuit.andThen_output]
  generalize (laneTranscriptFC gates params hN x dig π).main.output m = ch at hc h2 ⊢
  generalize (laneTranscriptFC gates params hN x dig π).main.next m = m₁ at h2 ⊢
  obtain ⟨hh, hμ, hK⟩ := laneCheckFC_sound r (v1_twoN_lt hN) idx bits ht b cs e x.state x.acc ch.α
    ch.βlo ch.γ ch.ρ ch.lam π.msgs π.v1 π.v0 π.Y1 π.Y0 m₁ env h2.1 hen
  have hf := laneFoldFC_sound (v1_twoN_lt hN) r _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ env h2.2
  generalize (laneCheckFC r (v1_twoN_lt hN) idx bits b cs e x.state x.acc ch.α ch.βlo ch.γ ch.ρ ch.lam
    π.msgs π.v1 π.v0 π.Y1 π.Y0).main.output m₁ = μK at hμ hK hf ⊢
  have hms : (π.eval r env).msgs = fun i => (π.msgs i).map (·.eval env) :=
    funext fun i => (LStackProof.map_msgs r π env i).symm
  rw [laneFsVerify_eq_some_iff_holds]
  refine ⟨hL, π.eval r env, decodeStackProof_encodeStackProof modulus_le_pow64 _, ?_, ?_⟩
  · rw [← hc, hms]
    exact hh
  · rw [hf, ← hc, show (fun l k => ((μK.2 l k).eval env : Fq2 Q r)) = laneWtKC idx
      (laneToLinC idx bits (laneAccEval r x.acc env)) (fun j => (ch.βlo j).eval env)
      (fun j => (ch.ρ j).eval env) from funext₂ hK, hμ]
    rfl

theorem laneVerifierFC_sound (hN : N ≤ 64) (e : Lin Q)
    (x : LLaneStatement Q N κ ℓ₀ ℓ₁ s ℓ₂ t cs.w) (dig : List (Lin Q))
    (π : LStackProof Q N ℓ₀ ℓ₁ (mergedKh b cs.degree) (mergedKh b cs.degree) (s + 2) t)
    (hℓ : ℓ₀ + ℓ₁ < 2 ^ 32) (hℓ₂ : ℓ₂ < 2 ^ 32) (ht : 1 ≤ t) (L m : ℕ) (env : Env Q)
    (h : (laneVerifierFC gates r idx bits params b cs hN e x dig π).Spec m env)
    (hdig : dig.map (·.eval env) = laneAccDigest r params (laneAccEval r x.acc env))
    (hen : e.eval env ≠ 0) (hL : (x.index.eval env).val < L) :
    laneFsVerify (laneStepHash (N := N) (ℓ₀ := ℓ₀) r params b cs) cs b L idx bits (x.eval r env)
        (encodeStackProof (π.eval r env)) =
      some
        (laneAccEval r ((laneVerifierFC gates r idx bits params b cs hN e x dig π).main.output m) env,
          (x.index.eval env).val + 1) := by
  apply laneVerifierFC_sound_digest gates r idx bits params b cs hN e x dig π hℓ hℓ₂ ht L m env h
    (laneStepHash (N := N) (ℓ₀ := ℓ₀) r params b cs).digest _ hen hL
  rw [hdig, laneAccDigest, ← elemsOfBytes_bytesOfElems modulus_le_pow64 (laneAccElems r _),
    ← laneAccBytes_eq]
  rfl

/-- The verifier's assumptions hold for inputs that depend only on the columns below its start,
and its result depends only on the columns below its end. -/
theorem laneVerifierFC_assumptions (hN : N ≤ 64) {e : Lin Q}
    {x : LLaneStatement Q N κ ℓ₀ ℓ₁ s ℓ₂ t cs.w} {dig : List (Lin Q)}
    {π : LStackProof Q N ℓ₀ ℓ₁ (mergedKh b cs.degree) (mergedKh b cs.degree) (s + 2) t} {m : ℕ}
    (hx : x.DependsBelow m) (hdig : ∀ f ∈ dig, f.DependsBelow m) (hπ : π.DependsBelow m)
    (hen : e.DependsBelow m) :
    (laneVerifierFC gates r idx bits params b cs hN e x dig π).Assumptions m ∧
      LaneAccDepends ((laneVerifierFC gates r idx bits params b cs hN e x dig π).main.output m)
        ((laneVerifierFC gates r idx bits params b cs hN e x dig π).main.next m) := by
  have hms := LStackProof.msgs_depends hπ
  have htr := laneTranscriptFC_assumptions gates params hN hx hdig hπ
  obtain ⟨_, _, ha, hfr, hst⟩ := hx
  obtain ⟨_, _, hv1, hv0, hY1, hY0, hF⟩ := hπ
  unfold laneVerifierFC
  refine FormalCircuit.andThen_assume (D₂ := fun o k => LaneAccDepends o k)
    (D₁ := fun ch k => LStackChallenges.DependsBelow ch k) htr fun ch m₁ hm₁ hch => ?_
  obtain ⟨hα, hβlo, hγ, hρ, hlam, hσ, hδ, hαF, hc⟩ := hch
  have hck := laneCheckFC_assumptions r (v1_twoN_lt hN) idx bits b cs (fun i => (hst i).mono hm₁)
    (ha.mono hm₁) hα hβlo hγ hρ hlam (fun i a h => (hms i a h).mono hm₁)
    (fun k => (hv1 k).mono hm₁) (fun k => (hv0 k).mono hm₁) (fun c => (hY1 c).mono hm₁)
    (fun c => (hY0 c).mono hm₁) (hen.mono hm₁)
  refine FormalCircuit.andThen_assume (D₂ := fun o k => LaneAccDepends o k)
    (D₁ := fun (μK : ELin Q × (Fin s → Fin N → ELin Q)) k =>
      μK.1.DependsBelow k ∧ (∀ l j, (μK.2 l j).DependsBelow k) ∧ m₁ ≤ k)
    ⟨hck.1, hck.2.1, hck.2.2, FormalCircuit.le_next _ _⟩ fun μK m₂ _ hμK => ?_
  obtain ⟨hμ, hK, hle⟩ := hμK
  obtain ⟨hcm, -, -, -, -, -, -, -, hu⟩ := ha
  exact laneFoldFC_assumptions (v1_twoN_lt hN) (fun i => (hcm i).mono (by omega))
    (fun i => (hfr i).mono (by omega)) (hu.mono (by omega)) (fun c => (hY0 c).mono (by omega))
    (fun c => (hY1 c).mono (by omega)) (hσ.mono hle) (hδ.mono hle) (hαF.mono hle) (hc.mono hle)
    (fun i => (hF i).mono (by omega)) (fun j => (hρ j).mono hle) (fun j => (hlam j).mono hle) hμ
    hK

/-- The verifier's precondition holds when the check is off or `laneFsVerify` accepts the proof's
encoding, with the digest's forms holding the digest. -/
theorem laneVerifierFC_pre_digest (hN : N ≤ 64) (hℓ : ℓ₀ + ℓ₁ < 2 ^ 32) (hℓ₂ : ℓ₂ < 2 ^ 32)
    (ht : 1 ≤ t) (L : ℕ) {e : Lin Q} {x : LLaneStatement Q N κ ℓ₀ ℓ₁ s ℓ₂ t cs.w}
    {dig : List (Lin Q)}
    {π : LStackProof Q N ℓ₀ ℓ₁ (mergedKh b cs.degree) (mergedKh b cs.degree) (s + 2) t} {m : ℕ}
    (hx : x.DependsBelow m) (hdigD : ∀ f ∈ dig, f.DependsBelow m) (hπ : π.DependsBelow m)
    (hen : e.DependsBelow m) (env : Env Q)
    (digest : LaneAccC (RqC Q N) (Fq2 Q r) κ ℓ₀ ℓ₁ s ℓ₂ t N → List UInt8)
    (hdig : digest (laneAccEval r x.acc env) = Duplex.bytesOfElems (dig.map (·.eval env)))
    (hacc : e.eval env = 0 ∨ ∃ out, laneFsVerify { laneStepHash (N := N) (ℓ₀ := ℓ₀) (κ := κ) (t := t) (ℓ₂ := ℓ₂) r params b cs with digest }
      cs b L idx bits (x.eval r env) (encodeStackProof (π.eval r env)) = some out) :
    (laneVerifierFC gates r idx bits params b cs hN e x dig π).Pre m env := by
  have hms := LStackProof.msgs_depends hπ
  have htA := laneTranscriptFC_assumptions gates params hN hx hdigD hπ
  have hm₁ := (laneTranscriptFC gates params hN x dig π).le_next m
  obtain ⟨hag, hrows⟩ := (laneTranscriptFC gates params hN x dig π).complete m env htA.1
    (laneTranscriptFC_noPre gates params hN x dig π m env)
  have hb : ∀ i < m, fill ((laneTranscriptFC gates params hN x dig π).main.ops m) env i = env i :=
    fun i hi => hag i (Or.inl hi)
  have hdigE : digest (laneAccEval r x.acc (fill ((laneTranscriptFC gates params hN x dig π).main.ops m) env)) =
      Duplex.bytesOfElems (dig.map (·.eval (fill ((laneTranscriptFC gates params hN x dig π).main.ops m) env))) := by
    rw [laneAccEval_agree r hx.2.2.1 hb, hdig]
    exact congrArg Duplex.bytesOfElems (List.map_congr_left fun f hf => (hdigD f hf _ _ hb).symm)
  have hc := laneTranscriptFC_sound_digest gates params r hN hℓ hℓ₂ x dig π m _
    ((laneTranscriptFC gates params hN x dig π).sound m _ htA.1 hrows) digest hdigE
  unfold laneVerifierFC
  refine ⟨laneTranscriptFC_noPre gates params hN x dig π m env, ?_,
    (laneFoldFC_noPre (v1_twoN_lt hN) _ _ _ _ _ _ _ _ _ _ _ _ _ _) _ _⟩
  generalize (laneTranscriptFC gates params hN x dig π).main.output m = ch at hc htA ⊢
  generalize fill ((laneTranscriptFC gates params hN x dig π).main.ops m) env = E at hb hc ⊢
  generalize (laneTranscriptFC gates params hN x dig π).main.next m = m₁ at hm₁ htA ⊢
  have hacc' : e.eval E = 0 ∨ laneHolds idx bits b cs (fun i => (x.state i).eval E)
      (laneAccEval r x.acc E) (fun j => (ch.α j).eval E) (fun j => (ch.βlo j).eval E)
      (ch.γ.eval E) (fun j => (ch.ρ j).eval E) (fun j => (ch.lam j).eval E)
      (fun i => (π.msgs i).map (·.eval E)) (fun k => (π.v1 k).eval E)
      (fun k => (π.v0 k).eval E) (fun c => (π.Y1 c).eval E) (fun c => (π.Y0 c).eval E) =
        true := by
    rcases hacc with h0 | ⟨out, hout⟩
    · exact Or.inl ((hen _ _ hb).trans h0)
    · obtain ⟨_, π', hdec, hmh, _⟩ := (laneFsVerify_eq_some_iff_holds _ _ _ _ _ _ _ _ _).mp hout
      rw [decodeStackProof_encodeStackProof modulus_le_pow64, Option.some.injEq] at hdec
      subst hdec
      rw [← LLaneStatement.eval_agree r hx hb, ← LStackProof.eval_agree r hπ hb, ← hc,
        show (π.eval r E).msgs = fun i => (π.msgs i).map (·.eval E) from
          funext fun i => (LStackProof.map_msgs r π E i).symm] at hmh
      exact Or.inr hmh
  obtain ⟨_, _, ha, hfr, hst⟩ := hx
  obtain ⟨_, _, hv1, hv0, hY1, hY0, hF⟩ := hπ
  obtain ⟨hα, hβlo, hγ, hρ, hlam, _⟩ := htA.2
  exact laneCheckFC_pre r (v1_twoN_lt hN) idx bits ht b cs (fun i => (hst i).mono hm₁) (ha.mono hm₁) hα
    hβlo hγ hρ hlam (fun i a ha => (hms i a ha).mono hm₁) (fun k => (hv1 k).mono hm₁)
    (fun k => (hv0 k).mono hm₁) (fun c => (hY1 c).mono hm₁) (fun c => (hY0 c).mono hm₁)
    (hen.mono hm₁) E hacc'

theorem laneVerifierFC_pre (hN : N ≤ 64) (hℓ : ℓ₀ + ℓ₁ < 2 ^ 32) (hℓ₂ : ℓ₂ < 2 ^ 32)
    (ht : 1 ≤ t) (L : ℕ) {e : Lin Q} {x : LLaneStatement Q N κ ℓ₀ ℓ₁ s ℓ₂ t cs.w}
    {dig : List (Lin Q)}
    {π : LStackProof Q N ℓ₀ ℓ₁ (mergedKh b cs.degree) (mergedKh b cs.degree) (s + 2) t} {m : ℕ}
    (hx : x.DependsBelow m) (hdigD : ∀ f ∈ dig, f.DependsBelow m) (hπ : π.DependsBelow m)
    (hen : e.DependsBelow m) (env : Env Q)
    (hdig : dig.map (·.eval env) = laneAccDigest r params (laneAccEval r x.acc env))
    (hacc : e.eval env = 0 ∨ ∃ out, laneFsVerify (laneStepHash (N := N) (ℓ₀ := ℓ₀) r params b cs)
      cs b L idx bits (x.eval r env) (encodeStackProof (π.eval r env)) = some out) :
    (laneVerifierFC gates r idx bits params b cs hN e x dig π).Pre m env := by
  apply laneVerifierFC_pre_digest gates r idx bits params b cs hN hℓ hℓ₂ ht L hx hdigD hπ hen env
    (laneStepHash (N := N) (ℓ₀ := ℓ₀) r params b cs).digest _ hacc
  rw [hdig, laneAccDigest, ← elemsOfBytes_bytesOfElems modulus_le_pow64 (laneAccElems r _),
    ← laneAccBytes_eq]
  rfl

/-- The verifier's prover satisfies every row, and changes only the verifier's columns, when the
check is off or `laneFsVerify` accepts the proof's encoding. -/
theorem laneVerifierFC_complete (hN : N ≤ 64) (hℓ : ℓ₀ + ℓ₁ < 2 ^ 32) (hℓ₂ : ℓ₂ < 2 ^ 32)
    (ht : 1 ≤ t) (L : ℕ) {e : Lin Q} {x : LLaneStatement Q N κ ℓ₀ ℓ₁ s ℓ₂ t cs.w}
    {dig : List (Lin Q)}
    {π : LStackProof Q N ℓ₀ ℓ₁ (mergedKh b cs.degree) (mergedKh b cs.degree) (s + 2) t} {m : ℕ}
    (hx : x.DependsBelow m) (hdigD : ∀ f ∈ dig, f.DependsBelow m) (hπ : π.DependsBelow m)
    (hen : e.DependsBelow m) (env : Env Q)
    (hdig : dig.map (·.eval env) = laneAccDigest r params (laneAccEval r x.acc env))
    (hacc : e.eval env = 0 ∨ ∃ out, laneFsVerify (laneStepHash (N := N) (ℓ₀ := ℓ₀) r params b cs)
      cs b L idx bits (x.eval r env) (encodeStackProof (π.eval r env)) = some out) :
    AgreesOutside env (fill ((laneVerifierFC gates r idx bits params b cs hN e x dig π).main.ops m) env)
        m (width ((laneVerifierFC gates r idx bits params b cs hN e x dig π).main.ops m)) ∧
      RowsHold (fill ((laneVerifierFC gates r idx bits params b cs hN e x dig π).main.ops m) env)
        (rows ((laneVerifierFC gates r idx bits params b cs hN e x dig π).main.ops m)) :=
  (laneVerifierFC gates r idx bits params b cs hN e x dig π).complete m env
    (laneVerifierFC_assumptions gates r idx bits params b cs hN hx hdigD hπ hen).1
    (laneVerifierFC_pre gates r idx bits params b cs hN hℓ hℓ₂ ht L hx hdigD hπ hen env hdig hacc)

/-- The verifier's prover satisfies every row, and changes only the verifier's columns, on the
honest prover's proof: for a fresh witness `w_1` in `CCSFreshRelLane` with bound `b − 1` at the
statement's public state, an accumulator witness `w_0` in `LaneAccRel`, a layout `lay` and a
challenge set that holds every challenge the sampler draws, when the proof's forms hold
`laneFsProof` of `laneHonestClaimsC` and the fold index is below `L` (`laneFsVerify_honest`). -/
theorem laneVerifierFC_complete_honest (hN : N ≤ 64) (hM : N ≤ M) (hℓ : ℓ₀ + ℓ₁ < 2 ^ 32)
    (hℓ₂ : ℓ₂ < 2 ^ 32) (ht : 1 ≤ t) (hb : 1 ≤ b) (Ch : ChallengeSet (negaNorm Q N))
    (hC : ∀ c ∈ Math.negaChallenges Q N 2, c ∈ Ch.C) (lay : LaneLayoutC ℓz (2 ^ ℓ₁) N)
    (A : Matrix (Fin κ) (Fin (2 ^ ℓ₁)) (NegaQ Q N)) (L : ℕ) {e : Lin Q}
    {x : LLaneStatement Q N κ ℓ₀ ℓ₁ s ℓ₂ t cs.w} {dig : List (Lin Q)}
    {π : LStackProof Q N ℓ₀ ℓ₁ (mergedKh b cs.degree) (mergedKh b cs.degree) (s + 2) t} {m : ℕ}
    (hx : x.DependsBelow m) (hdigD : ∀ f ∈ dig, f.DependsBelow m) (hπ : π.DependsBelow m)
    (hen : e.DependsBelow m) (env : Env Q)
    (hdig : dig.map (·.eval env) = laneAccDigest r params (laneAccEval r x.acc env))
    (hL : (x.index.eval env).val < L) (w0 w1 : Fin (2 ^ ℓ₁) → RqC Q N) {γ : ℕ}
    (hw1 : CCSFreshRelLane (negaCoeffRep Q N) (negaNorm Q N) A (lay.span.toLayout Q) cs.toSpec
      cs.pubSet (cs.pubVals (x.eval r env).state) (b - 1)
      (fun i => RqC.toRq ((x.eval r env).fresh i)) fun i => RqC.toRq (w1 i))
    (hw0 : LaneAccRel (Fq2.basis : Module.Basis (Fin 2) (ZMod Q) (Fq2 Q r)) (negaRingTwist Q N)
      (binEquiv ℓ₁) (lay.span.toLayout Q) (negaNorm Q N) A (cs.toSpec.priv cs.pubSet) γ
      (toLaneAcc idx bits (x.eval r env).acc) fun i => RqC.toRq (w0 i))
    (hπv : π.eval r env = laneFsProof (laneStepHash (N := N) (ℓ₀ := ℓ₀) r params b cs) b
      cs.degree idx bits (x.eval r env)
      (laneHonestClaimsC b lay idx bits cs (x.eval r env).state (x.eval r env).acc w0 w1)) :
    AgreesOutside env (fill ((laneVerifierFC gates r idx bits params b cs hN e x dig π).main.ops m) env)
        m (width ((laneVerifierFC gates r idx bits params b cs hN e x dig π).main.ops m)) ∧
      RowsHold (fill ((laneVerifierFC gates r idx bits params b cs hN e x dig π).main.ops m) env)
        (rows ((laneVerifierFC gates r idx bits params b cs hN e x dig π).main.ops m)) := by
  have hon := (laneFsVerify_honest modulus_le_pow64 (by rw [Params.v1Modulus]; omega) hM hb Ch hC
    (laneStepHash (N := N) (ℓ₀ := ℓ₀) r params b cs) cs L lay idx bits A (x.eval r env) hL w0 w1
    hw1 hw0).1
  unfold laneFsProve at hon
  rw [← hπv] at hon
  exact laneVerifierFC_complete gates r idx bits params b cs hN hℓ hℓ₂ ht L hx hdigD hπ hen env hdig
    (Or.inr ⟨_, hon⟩)

end Verifier

end ProtogaLattice.Exec.Circuit
