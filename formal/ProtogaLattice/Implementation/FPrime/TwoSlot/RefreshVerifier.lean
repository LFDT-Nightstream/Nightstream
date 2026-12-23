import ProtogaLattice.Implementation.FPrime.TwoSlot.RefreshTranscript
import ProtogaLattice.Implementation.FPrime.TwoSlot.RefreshFold

/-!
# The refresh step on the lane cube: its verifier as a formal circuit

Decision record: `paper/decisions/DR-020-refresh.md`, sections 2 to 4, as the light step's
`Implementation.Circuits.Lane.Verifier`. It checks the refresh of the input accumulator into `K`
children folded with the fresh instance, with the executable verifier `laneRefreshFsVerify` on
DR-008's refresh hashes (`laneRefreshHash`), and outputs the folded accumulator in generator form.
The circuit is the recombination check enabled by `e` (`recombCheckFC`), the transcript
(`laneRefreshTranscriptFC`), the check enabled by `e` (`laneRefreshCheckFC`) and the fold of the
`K + 1` instances (`refreshFoldFC`), over v1's prime for a ring of `N ≤ 64` coefficients.

* `laneRefreshVerifierFC_sound`: with `e ≠ 0` and the fold index below the cap `L`, its rows give
  `laneRefreshFsVerify`'s acceptance on the statement and the proof's encoding, with the result as
  `laneRefreshOut` and the next fold index.
* `laneRefreshVerifierFC_assumptions`: the result depends only on the circuit's columns and
  earlier ones.
* `laneRefreshVerifierFC_pre`, `laneRefreshVerifierFC_complete`: when `e = 0`, or
  `laneRefreshFsVerify` accepts, the precondition holds, and the prover's assignment satisfies
  every row and changes only the circuit's columns.
-/

namespace ProtogaLattice.Exec.Circuit

variable (gates : SamplerGates)

open ProtogaLattice.Math ProtogaLattice.Relations ProtogaLattice.RoK ProtogaLattice.Protocols

local notation "Q" => Params.v1Modulus

section Verifier

variable (r : ℕ) [Fact (NonSquare Q r)] {N ℓ₀ ℓ₁ ℓz M s ℓ₂ κ t : ℕ} [NeZero N]
  (idx : (Fin ℓ₀ → Bool) ≃ Fin M) (bits : Fin (s + 2) ↪ (Fin ℓ₂ → Bool)) (params : List ℕ)
  (b : ℕ) (cs : FqCCS Q (2 ^ (ℓ₀ + ℓ₁)) (2 ^ ℓz) s) (K : ℕ)

/-- DR-008's hashes of the refresh step with `K` children on `cs`, with its tag and the light
step's accumulator digest. -/
abbrev laneRefreshStepHash : LaneHash Q r N κ ℓ₀ ℓ₁ s ℓ₂ t :=
  laneRefreshHash Duplex.v1 params N κ ℓ₀ ℓ₁ (mergedKh b cs.degree) s ℓ₂ t cs.w K

/-- The refresh step's verifier on the lane cube at the radix `d`, enabled by `e`, from the input
accumulator's digest `dig`: the recombination check, the transcript, the check, then the fold of
the fresh instance and the `K` children. Its result is the folded accumulator in generator
form. -/
def laneRefreshVerifierFC (hN : N ≤ 64) (d : ℕ) (e : Lin Q)
    (x : LLaneStatement Q N κ ℓ₀ ℓ₁ s ℓ₂ t cs.w) (dig : List (Lin Q))
    (π : LRefreshProof Q N κ ℓ₀ ℓ₁ (mergedKh b cs.degree) (s + 2) t K) :
    FormalCircuit Q (LaneAccC (RLin Q N) (ELin Q) κ ℓ₀ ℓ₁ s ℓ₂ t N) :=
  (recombCheckFC e d π.cms x.acc.cm).andThen fun _ =>
  (laneRefreshTranscriptFC gates params hN x dig π).andThen fun ch =>
  (laneRefreshCheckFC r (v1_twoN_lt hN) idx bits d b cs e x.state x.acc ch.α ch.βlo ch.θ ch.γ ch.ρ
    ch.lam π.msgs π.vf π.vc π.Yf π.Yc).andThen fun μK =>
  refreshFoldFC (v1_twoN_lt hN) x.fresh π.cms x.acc.u π.Yf π.Yc ch.σ ch.δ ch.αF ch.c π.F ch.ρ
    ch.lam μK.1 μK.2

/-- With `e ≠ 0` and the fold index below `L`, the verifier's rows give `laneRefreshFsVerify`'s
acceptance of the proof's encoding, with the result as the folded accumulator in generator form
and the next fold index. -/
theorem laneRefreshVerifierFC_sound (hN : N ≤ 64) (d : ℕ) (e : Lin Q)
    (x : LLaneStatement Q N κ ℓ₀ ℓ₁ s ℓ₂ t cs.w) (dig : List (Lin Q))
    (π : LRefreshProof Q N κ ℓ₀ ℓ₁ (mergedKh b cs.degree) (s + 2) t K)
    (hℓ : ℓ₀ + ℓ₁ < 2 ^ 32) (hℓ₂ : ℓ₂ < 2 ^ 32) (hK : K + 1 < 2 ^ 32) (ht : 1 ≤ t) (L m : ℕ)
    (env : Env Q)
    (h : (laneRefreshVerifierFC gates r idx bits params b cs K hN d e x dig π).Spec m env)
    (hdig : dig.map (·.eval env) = laneAccDigest r params (laneAccEval r x.acc env))
    (hen : e.eval env ≠ 0) (hL : (x.index.eval env).val < L) :
    laneRefreshFsVerify (laneRefreshStepHash (N := N) (ℓ₀ := ℓ₀) (κ := κ) (t := t) (ℓ₂ := ℓ₂) r
        params b cs K) cs d K b L idx bits (x.eval r env)
        (encodeLaneRefreshProof (π.eval r env)) =
      some (laneAccEval r
          ((laneRefreshVerifierFC gates r idx bits params b cs K hN d e x dig π).main.output m) env,
        (x.index.eval env).val + 1) := by
  unfold laneRefreshVerifierFC at h ⊢
  have hrec := recombCheckFC_sound e d π.cms x.acc.cm m env h.1 hen
  have h1 := h.2
  rw [FormalCircuit.andThen_output, FormalCircuit.andThen_output, FormalCircuit.andThen_output]
  generalize (recombCheckFC e d π.cms x.acc.cm).main.next m = m₀ at h1 ⊢
  have hc := laneRefreshTranscriptFC_sound gates params r hN hℓ hℓ₂ hK x dig π m₀ env h1.1 hdig
  have h2 := h1.2
  generalize (laneRefreshTranscriptFC gates params hN x dig π).main.output m₀ = ch at hc h2 ⊢
  generalize (laneRefreshTranscriptFC gates params hN x dig π).main.next m₀ = m₁ at h2 ⊢
  obtain ⟨hh, hμ, hKw⟩ := laneRefreshCheckFC_sound r (v1_twoN_lt hN) idx bits ht d b cs e x.state
    x.acc ch.α ch.βlo ch.θ ch.γ ch.ρ ch.lam π.msgs π.vf π.vc π.Yf π.Yc m₁ env h2.1 hen
  have hf := refreshFoldFC_sound (v1_twoN_lt hN) r _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ env h2.2
  generalize (laneRefreshCheckFC r (v1_twoN_lt hN) idx bits d b cs e x.state x.acc ch.α ch.βlo ch.θ
    ch.γ ch.ρ ch.lam π.msgs π.vf π.vc π.Yf π.Yc).main.output m₁ = μK at hμ hKw hf ⊢
  have hms : (π.eval r env).msgs = fun i => (π.msgs i).map (·.eval env) :=
    funext fun i => (LRefreshProof.map_msgs r π env i).symm
  rw [laneRefreshFsVerify_eq_some_iff_holds]
  refine ⟨hL, π.eval r env, decodeLaneRefreshProof_encodeLaneRefreshProof modulus_le_pow64 _, hrec,
    ?_, ?_⟩
  · rw [← hc, hms]
    exact hh
  · rw [hf, ← hc, show (fun l k => ((μK.2 l k).eval env : Fq2 Q r)) = laneWtKC idx
      (laneToLinC idx bits (laneAccEval r x.acc env)) (fun j => (ch.βlo j).eval env)
      (fun j => (ch.ρ j).eval env) from funext₂ hKw, hμ]
    rfl

/-- The verifier's assumptions hold for inputs that depend only on the columns below its start,
and its result depends only on the columns below its end. -/
theorem laneRefreshVerifierFC_assumptions (hN : N ≤ 64) (d : ℕ) {e : Lin Q}
    {x : LLaneStatement Q N κ ℓ₀ ℓ₁ s ℓ₂ t cs.w} {dig : List (Lin Q)}
    {π : LRefreshProof Q N κ ℓ₀ ℓ₁ (mergedKh b cs.degree) (s + 2) t K} {m : ℕ}
    (hx : x.DependsBelow m) (hdig : ∀ f ∈ dig, f.DependsBelow m) (hπ : π.DependsBelow m)
    (hen : e.DependsBelow m) :
    (laneRefreshVerifierFC gates r idx bits params b cs K hN d e x dig π).Assumptions m ∧
      LaneAccDepends
        ((laneRefreshVerifierFC gates r idx bits params b cs K hN d e x dig π).main.output m)
        ((laneRefreshVerifierFC gates r idx bits params b cs K hN d e x dig π).main.next m) := by
  have hms := LRefreshProof.msgs_depends hπ
  unfold laneRefreshVerifierFC
  refine FormalCircuit.andThen_assume (D₂ := fun o k => LaneAccDepends o k)
    (D₁ := fun _ k => m ≤ k)
    ⟨recombCheckFC_assumptions hen hπ.1 hx.2.2.1.1, FormalCircuit.le_next _ _⟩
    fun _ m₀ _ hm₀ => ?_
  have htr := laneRefreshTranscriptFC_assumptions gates params hN (hx.mono hm₀)
    (fun f hf => (hdig f hf).mono hm₀) (hπ.mono hm₀)
  obtain ⟨_, _, ha, hfr, hst⟩ := hx
  obtain ⟨hcms, _, _, hvf, hvc, hYf, hYc, hF⟩ := hπ
  refine FormalCircuit.andThen_assume (D₂ := fun o k => LaneAccDepends o k)
    (D₁ := fun ch k => LRefreshChallenges.DependsBelow ch k ∧ m₀ ≤ k)
    ⟨htr.1, htr.2, FormalCircuit.le_next _ _⟩ fun ch m₁ _ hch => ?_
  obtain ⟨⟨hα, hβlo, hθ, hγ, hρ, hlam, hσ, hδ, hαF, hc⟩, hm₁'⟩ := hch
  have hm₁ : m ≤ m₁ := hm₀.trans hm₁'
  have hck := laneRefreshCheckFC_assumptions r (v1_twoN_lt hN) idx bits d b cs
    (fun i => (hst i).mono hm₁) (ha.mono hm₁) hα hβlo hθ hγ hρ hlam
    (fun i a h => (hms i a h).mono hm₁) (fun k => (hvf k).mono hm₁)
    (fun j k => (hvc j k).mono hm₁) (fun c => (hYf c).mono hm₁) (fun j c => (hYc j c).mono hm₁)
    (hen.mono hm₁)
  refine FormalCircuit.andThen_assume (D₂ := fun o k => LaneAccDepends o k)
    (D₁ := fun (μK : ELin Q × (Fin s → Fin N → ELin Q)) k =>
      μK.1.DependsBelow k ∧ (∀ l j, (μK.2 l j).DependsBelow k) ∧ m₁ ≤ k)
    ⟨hck.1, hck.2.1, hck.2.2, FormalCircuit.le_next _ _⟩ fun μK m₂ _ hμK => ?_
  obtain ⟨hμ, hKw, hle⟩ := hμK
  have hm₂ : m ≤ m₂ := hm₁.trans hle
  exact refreshFoldFC_assumptions (v1_twoN_lt hN) (fun i => (hfr i).mono hm₂)
    (fun j i => (hcms j i).mono hm₂) (ha.2.2.2.2.2.2.2.2.mono hm₂) (fun c => (hYf c).mono hm₂)
    (fun j c => (hYc j c).mono hm₂) (hσ.mono hle) (hδ.mono hle) (hαF.mono hle)
    (fun i => (hc i).mono hle) (fun i => (hF i).mono hm₂) (fun j => (hρ j).mono hle)
    (fun j => (hlam j).mono hle) hμ hKw

/-- The verifier's precondition holds when the check is off or `laneRefreshFsVerify` accepts the
proof's encoding, with the digest's forms holding the digest. -/
theorem laneRefreshVerifierFC_pre (hN : N ≤ 64) (hℓ : ℓ₀ + ℓ₁ < 2 ^ 32) (hℓ₂ : ℓ₂ < 2 ^ 32)
    (hK : K + 1 < 2 ^ 32) (ht : 1 ≤ t) (d L : ℕ) {e : Lin Q}
    {x : LLaneStatement Q N κ ℓ₀ ℓ₁ s ℓ₂ t cs.w} {dig : List (Lin Q)}
    {π : LRefreshProof Q N κ ℓ₀ ℓ₁ (mergedKh b cs.degree) (s + 2) t K} {m : ℕ}
    (hx : x.DependsBelow m) (hdigD : ∀ f ∈ dig, f.DependsBelow m) (hπ : π.DependsBelow m)
    (hen : e.DependsBelow m) (env : Env Q)
    (hdig : dig.map (·.eval env) = laneAccDigest r params (laneAccEval r x.acc env))
    (hacc : e.eval env = 0 ∨ ∃ out, laneRefreshFsVerify
      (laneRefreshStepHash (N := N) (ℓ₀ := ℓ₀) (κ := κ) (t := t) (ℓ₂ := ℓ₂) r params b cs K) cs d K
      b L idx bits (x.eval r env) (encodeLaneRefreshProof (π.eval r env)) = some out) :
    (laneRefreshVerifierFC gates r idx bits params b cs K hN d e x dig π).Pre m env := by
  have hms := LRefreshProof.msgs_depends hπ
  have hacc' : e.eval env = 0 ∨ (recomb d (π.eval r env).cms = (x.eval r env).acc.cm ∧
      laneRefreshHolds idx bits d b cs (x.eval r env).state (x.eval r env).acc
        (laneRefreshChallenges (laneRefreshStepHash (N := N) (ℓ₀ := ℓ₀) (κ := κ) (t := t)
          (ℓ₂ := ℓ₂) r params b cs K) (x.eval r env) (π.eval r env)).α
        (laneRefreshChallenges (laneRefreshStepHash (N := N) (ℓ₀ := ℓ₀) (κ := κ) (t := t)
          (ℓ₂ := ℓ₂) r params b cs K) (x.eval r env) (π.eval r env)).βlo
        (laneRefreshChallenges (laneRefreshStepHash (N := N) (ℓ₀ := ℓ₀) (κ := κ) (t := t)
          (ℓ₂ := ℓ₂) r params b cs K) (x.eval r env) (π.eval r env)).θ
        (laneRefreshChallenges (laneRefreshStepHash (N := N) (ℓ₀ := ℓ₀) (κ := κ) (t := t)
          (ℓ₂ := ℓ₂) r params b cs K) (x.eval r env) (π.eval r env)).γ
        (laneRefreshChallenges (laneRefreshStepHash (N := N) (ℓ₀ := ℓ₀) (κ := κ) (t := t)
          (ℓ₂ := ℓ₂) r params b cs K) (x.eval r env) (π.eval r env)).ρ
        (laneRefreshChallenges (laneRefreshStepHash (N := N) (ℓ₀ := ℓ₀) (κ := κ) (t := t)
          (ℓ₂ := ℓ₂) r params b cs K) (x.eval r env) (π.eval r env)).lam
        (π.eval r env).msgs (π.eval r env).vf (π.eval r env).vc (π.eval r env).Yf
        (π.eval r env).Yc = true) := by
    refine hacc.imp_right ?_
    rintro ⟨out, hout⟩
    obtain ⟨_, π', hdec, hrec, hmh, _⟩ :=
      (laneRefreshFsVerify_eq_some_iff_holds _ _ _ _ _ _ _ _ _ _ _).mp hout
    rw [decodeLaneRefreshProof_encodeLaneRefreshProof modulus_le_pow64, Option.some.injEq] at hdec
    subst hdec
    exact ⟨hrec, hmh⟩
  have hm₀ := (recombCheckFC e d π.cms x.acc.cm).le_next m
  unfold laneRefreshVerifierFC
  refine FormalCircuit.andThen_pre_of (recombCheckFC_assumptions hen hπ.1 hx.2.2.1.1)
    (recombCheckFC_pre m env (hacc'.imp_right fun h => h.1)) fun E₀ _ hag₀ => ?_
  generalize (recombCheckFC e d π.cms x.acc.cm).main.next m = m₀ at hm₀ ⊢
  have htA := laneRefreshTranscriptFC_assumptions gates params hN (hx.mono hm₀)
    (fun f hf => (hdigD f hf).mono hm₀) (hπ.mono hm₀)
  have hm₁ := (laneRefreshTranscriptFC gates params hN x dig π).le_next m₀
  refine FormalCircuit.andThen_pre_of htA.1
    (laneRefreshTranscriptFC_noPre gates params hN x dig π m₀ E₀) fun E hsT hagT => ?_
  have hb : ∀ i < m, E i = env i := fun i hi =>
    (hagT i (Nat.lt_of_lt_of_le hi hm₀)).trans (hag₀ i hi)
  have hdigE : dig.map (·.eval E) = laneAccDigest r params (laneAccEval r x.acc E) := by
    rw [laneAccEval_agree r hx.2.2.1 hb, ← hdig]
    exact List.map_congr_left fun f hf => hdigD f hf _ _ hb
  have hc := laneRefreshTranscriptFC_sound gates params r hN hℓ hℓ₂ hK x dig π m₀ E hsT hdigE
  have htD := htA.2
  generalize (laneRefreshTranscriptFC gates params hN x dig π).main.output m₀ = ch at hc htD ⊢
  generalize (laneRefreshTranscriptFC gates params hN x dig π).main.next m₀ = m₁ at hm₁ htD ⊢
  refine ⟨?_, refreshFoldFC_noPre (v1_twoN_lt hN) _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _⟩
  have hle : m ≤ m₁ := hm₀.trans hm₁
  have hh : e.eval E = 0 ∨ laneRefreshHolds idx bits d b cs (fun i => (x.state i).eval E)
      (laneAccEval r x.acc E) (fun j => (ch.α j).eval E) (fun j => (ch.βlo j).eval E)
      (ch.θ.eval E) (ch.γ.eval E) (fun j => (ch.ρ j).eval E) (fun j => (ch.lam j).eval E)
      (fun i => (π.msgs i).map (·.eval E)) (fun k => (π.vf k).eval E)
      (fun j k => (π.vc j k).eval E) (fun c => (π.Yf c).eval E)
      (fun j c => (π.Yc j c).eval E) = true := by
    rcases hacc' with h0 | ⟨-, hmh⟩
    · exact Or.inl ((hen _ _ hb).trans h0)
    · rw [← LLaneStatement.eval_agree r hx hb, ← LRefreshProof.eval_agree r hπ hb, ← hc,
        show (π.eval r E).msgs = fun i => (π.msgs i).map (·.eval E) from
          funext fun i => (LRefreshProof.map_msgs r π E i).symm] at hmh
      exact Or.inr hmh
  obtain ⟨_, _, ha, hfr, hst⟩ := hx
  obtain ⟨hcms, _, _, hvf, hvc, hYf, hYc, hF⟩ := hπ
  obtain ⟨hα, hβlo, hθ, hγ, hρ, hlam, _⟩ := htD
  exact laneRefreshCheckFC_pre r (v1_twoN_lt hN) idx bits ht d b cs (fun i => (hst i).mono hle)
    (ha.mono hle) hα hβlo hθ hγ hρ hlam (fun i a ha => (hms i a ha).mono hle)
    (fun k => (hvf k).mono hle) (fun j k => (hvc j k).mono hle) (fun c => (hYf c).mono hle)
    (fun j c => (hYc j c).mono hle) (hen.mono hle) E hh

/-- The verifier's prover satisfies every row, and changes only the verifier's columns, when the
check is off or `laneRefreshFsVerify` accepts the proof's encoding. -/
theorem laneRefreshVerifierFC_complete (hN : N ≤ 64) (hℓ : ℓ₀ + ℓ₁ < 2 ^ 32) (hℓ₂ : ℓ₂ < 2 ^ 32)
    (hK : K + 1 < 2 ^ 32) (ht : 1 ≤ t) (d L : ℕ) {e : Lin Q}
    {x : LLaneStatement Q N κ ℓ₀ ℓ₁ s ℓ₂ t cs.w} {dig : List (Lin Q)}
    {π : LRefreshProof Q N κ ℓ₀ ℓ₁ (mergedKh b cs.degree) (s + 2) t K} {m : ℕ}
    (hx : x.DependsBelow m) (hdigD : ∀ f ∈ dig, f.DependsBelow m) (hπ : π.DependsBelow m)
    (hen : e.DependsBelow m) (env : Env Q)
    (hdig : dig.map (·.eval env) = laneAccDigest r params (laneAccEval r x.acc env))
    (hacc : e.eval env = 0 ∨ ∃ out, laneRefreshFsVerify
      (laneRefreshStepHash (N := N) (ℓ₀ := ℓ₀) (κ := κ) (t := t) (ℓ₂ := ℓ₂) r params b cs K) cs d K
      b L idx bits (x.eval r env) (encodeLaneRefreshProof (π.eval r env)) = some out) :
    AgreesOutside env
        (fill ((laneRefreshVerifierFC gates r idx bits params b cs K hN d e x dig π).main.ops m)
          env) m
        (width ((laneRefreshVerifierFC gates r idx bits params b cs K hN d e x dig π).main.ops
          m)) ∧
      RowsHold
        (fill ((laneRefreshVerifierFC gates r idx bits params b cs K hN d e x dig π).main.ops m)
          env)
        (rows ((laneRefreshVerifierFC gates r idx bits params b cs K hN d e x dig π).main.ops
          m)) :=
  (laneRefreshVerifierFC gates r idx bits params b cs K hN d e x dig π).complete m env
    (laneRefreshVerifierFC_assumptions gates r idx bits params b cs K hN d hx hdigD hπ hen).1
    (laneRefreshVerifierFC_pre gates r idx bits params b cs K hN hℓ hℓ₂ hK ht d L hx hdigD hπ hen
      env hdig hacc)

end Verifier

end ProtogaLattice.Exec.Circuit
