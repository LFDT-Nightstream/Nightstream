import ProtogaLattice.Implementation.Circuits.Stack.Transcript
import ProtogaLattice.Implementation.Circuits.Lane.Final
import ProtogaLattice.Implementation.Folding.Lane.Computation.Step

/-!
# DR-030's step's transcript on the lane cube, as a formal circuit

Decision record: `paper/decisions/DR-030-hybrid-encoding.md`, unit H4, as DR-027's
`Implementation.Circuits.Stack.Transcript`. The step absorbs the statement, requests `α`, `β_lo` and `γ`, runs the
`ℓ₀ + ℓ₁` rounds of `max(2b, deg + 1)` elements of `E`, absorbs the values, requests `λ⃗`, absorbs
the claims, requests `σ` and `δ`, absorbs `F`, and requests `α_f` and `c`, DR-027's operations
(`stackOps`) with every round of the same length. The proof's forms are DR-027's (`LStackProof`
with `kl = kh`).

* `laneChallenges_eq_ops`: `laneChallenges` on DR-008's hashes (`laneHash`) is `stackChallengesOf`
  the requests' elements.
* `LLaneStatement`: the statement as forms, with the accumulator in generator form
  `(cm, r, λ⃗, μ_0, K, Ŷ, β, e, u)`. Its payloads' forms evaluate to its payloads' elements
  (`map_laneStmtForms`).
* `laneAccDigestFC`: the accumulator digest, DR-008's sponge under the digest's tag on the
  accumulator's forms (`laneAccForms`), equal to `laneAccDigest` on the values.
* `laneTranscriptFC`: from the digest's forms, the step's operations from its tag, then the four
  challenges of `C`. Its rows give `laneChallenges` on DR-008's hashes of the inputs' values
  (`laneTranscriptFC_sound`), it needs nothing of the assignment it starts from
  (`laneTranscriptFC_noPre`), and its challenges depend only on its own columns and earlier ones
  (`laneTranscriptFC_assumptions`).
-/

namespace ProtogaLattice.Exec.Circuit

variable (gates : SamplerGates)

open ProtogaLattice.Exec

variable {q : ℕ} [NeZero q] [Fact (Odd q)]

/-! ## The step's operations on values -/

omit [Fact (Odd q)] in
theorem laneChallenges_eq_ops_of_oracle {r N κ ℓ₀ ℓ₁ kh s ℓ₂ t w J : ℕ} (hq : q ≤ 2 ^ 64)
    (tag : Fin q × Fin q) (hℓ : ℓ₀ + ℓ₁ < 2 ^ 32) (hℓ₂ : ℓ₂ < 2 ^ 32)
    (xof : LaneHash q r N κ ℓ₀ ℓ₁ s ℓ₂ t) (oracle : xof.toFS.oracle = Duplex.oracle Duplex.v1 tag)
    (st : LaneStatement q r N κ ℓ₀ ℓ₁ s ℓ₂ t w) (π : StackProof q r N ℓ₀ ℓ₁ kh kh J t) :
    laneChallenges xof st π =
      stackChallengesOf ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ (opsV (Duplex.init tag)
        (stackOps ((laneStatementAbsorbs xof.digest st).map fun x => Duplex.elemsOfBytes x.2)
          (π.roundBytes.map Duplex.elemsOfBytes) (Duplex.elemsOfBytes π.valueBytes)
          (Duplex.elemsOfBytes π.claimBytes) (Duplex.elemsOfBytes (RqC.encodeVec π.F)) ℓ₀
          (ℓ₀ + ℓ₁) ℓ₂)).1 := by
  set L := laneStatementAbsorbs xof.digest st
  have h0 : (Duplex.run Duplex.v1 tag (laneStatementTranscript xof.digest st)).1 =
        (opsV (Duplex.init tag) (L.map fun x => .absorb (Duplex.elemsOfBytes x.2))).2 := by
    rw [laneStatementTranscript, run_foldl_absorb]
    rfl
  have hE : ∀ k : ℕ, k < 2 ^ 32 → Duplex.requested (kindE :: wordBytes 4 k) = 2 * k :=
    fun k hk => requested_eq kindE hk
  have hC : Duplex.requested (kindC :: wordBytes 4 1) = 5 := requested_eq kindC (by norm_num)
  rw [opsV_stackOps, List.map_map]
  unfold laneChallenges
  simp only [oracle, squeeze_oracle]
  have hlen : (opsV (squeezeVs (squeezeVs (squeezeVs (opsV (Duplex.init tag)
      (L.map fun x => .absorb (Duplex.elemsOfBytes x.2))).2 (2 * (ℓ₀ + ℓ₁))).2 (2 * ℓ₀)).2 2).2
      ((π.roundBytes.map Duplex.elemsOfBytes).flatMap fun m => [.absorb m, .squeeze 2])).1.length =
        ℓ₀ + ℓ₁ := by
    rw [length_opsV_rounds, List.length_map, StackProof.roundBytes, List.length_append,
      List.length_ofFn, List.length_ofFn]
  simp only [run_squeeze', run_absorb', h0, hE _ hℓ, hE _ (show ℓ₀ < 2 ^ 32 by omega),
    hE 1 (by norm_num), hE _ hℓ₂, hC]
  rw [(scRounds_oracle (r := r) tag hq π.roundBytes _).1]
  simp only [(scRounds_oracle (r := r) tag hq π.roundBytes _).2, run_squeeze', h0, hE _ hℓ,
    hE _ (show ℓ₀ < 2 ^ 32 by omega), hE 1 (by norm_num), List.flatMap_map,
    Function.comp_def] at hlen ⊢
  simp only [stackChallengesOf, StackChallenges.mk.injEq]
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · rw [sampleEs_pairE hq _ _ (length_squeezeVs _ _)]
    rfl
  · rw [sampleEs_pairE hq _ _ (length_squeezeVs _ _)]
    rfl
  · rw [sampleE_take hq _ (length_squeezeVs _ _)]
    rfl
  · funext i
    rw [getD_outs_mid _ _ _ _ _ _ (by rw [hlen]; exact i.isLt), ← pairE_nil, List.getD_map]
  · rw [sampleEs_pairE hq _ _ (length_squeezeVs _ _),
      show 3 + (ℓ₀ + ℓ₁) = 0 + 3 + (ℓ₀ + ℓ₁) by omega, getD_outs_tail _ _ _ _ _ _ hlen]
    rfl
  · rw [sampleChallenge_take_elems hq _ (length_squeezeVs _ _),
      show 4 + (ℓ₀ + ℓ₁) = 1 + 3 + (ℓ₀ + ℓ₁) by omega, getD_outs_tail _ _ _ _ _ _ hlen]
    rfl
  · rw [sampleChallenge_take_elems hq _ (length_squeezeVs _ _),
      show 5 + (ℓ₀ + ℓ₁) = 2 + 3 + (ℓ₀ + ℓ₁) by omega, getD_outs_tail _ _ _ _ _ _ hlen]
    rfl
  · rw [sampleChallenge_take_elems hq _ (length_squeezeVs _ _),
      show 6 + (ℓ₀ + ℓ₁) = 3 + 3 + (ℓ₀ + ℓ₁) by omega, getD_outs_tail _ _ _ _ _ _ hlen]
    rfl
  · rw [sampleChallenge_take_elems hq _ (length_squeezeVs _ _),
      show 7 + (ℓ₀ + ℓ₁) = 4 + 3 + (ℓ₀ + ℓ₁) by omega, getD_outs_tail _ _ _ _ _ _ hlen]
    rfl


omit [Fact (Odd q)] in
theorem laneChallenges_eq_ops {r N κ ℓ₀ ℓ₁ kh s ℓ₂ t w J : ℕ} (hq : q ≤ 2 ^ 64)
    (params : List ℕ) (hℓ : ℓ₀ + ℓ₁ < 2 ^ 32) (hℓ₂ : ℓ₂ < 2 ^ 32)
    (digest : LaneAccC (RqC q N) (Fq2 q r) κ ℓ₀ ℓ₁ s ℓ₂ t N → List UInt8)
    (st : LaneStatement q r N κ ℓ₀ ℓ₁ s ℓ₂ t w) (π : StackProof q r N ℓ₀ ℓ₁ kh kh J t) :
    laneChallenges { laneHash (q := q) (r := r) Duplex.v1 params N κ ℓ₀ ℓ₁ kh s ℓ₂ t w with digest } st π =
      stackChallengesOf ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ (opsV (Duplex.init (Duplex.tag domainLabel params
          (stackStepPattern N κ ℓ₀ ℓ₁ kh kh (s + 2) ℓ₂ t w)))
        (stackOps ((laneStatementAbsorbs digest st).map fun x => Duplex.elemsOfBytes x.2)
          (π.roundBytes.map Duplex.elemsOfBytes) (Duplex.elemsOfBytes π.valueBytes)
          (Duplex.elemsOfBytes π.claimBytes) (Duplex.elemsOfBytes (RqC.encodeVec π.F)) ℓ₀
          (ℓ₀ + ℓ₁) ℓ₂)).1 := by
  exact laneChallenges_eq_ops_of_oracle hq _ hℓ hℓ₂ _ rfl st π

/-! ## The statement and the accumulator as forms -/

section Forms

variable (r : ℕ) {N κ ℓ₀ ℓ₁ s ℓ₂ t kh J w : ℕ}

/-- The statement on the lane cube as forms: `pp`'s 4 elements, the fold index, the accumulator in
generator form, the fresh commitment and the public state. -/
structure LLaneStatement (q N κ ℓ₀ ℓ₁ s ℓ₂ t w : ℕ) where
  pp : Fin 4 → Lin q
  index : Lin q
  acc : LaneAccC (RLin q N) (ELin q) κ ℓ₀ ℓ₁ s ℓ₂ t N
  fresh : Fin κ → RLin q N
  state : Fin (w + w) → Lin q

/-- The statement's value at `env`: `pp` as its elements' 8-byte words, and the fold index as its
value's number. -/
def LLaneStatement.eval (x : LLaneStatement q N κ ℓ₀ ℓ₁ s ℓ₂ t w) (env : Env q) :
    LaneStatement q r N κ ℓ₀ ℓ₁ s ℓ₂ t w :=
  ⟨Duplex.bytesOfElems (List.ofFn fun j => (x.pp j).eval env), (x.index.eval env).val,
    laneAccEval r x.acc env, fun i => (x.fresh i).eval env, fun j => (x.state j).eval env⟩

/-- Every form of the statement depends only on the columns below `m`. -/
def LLaneStatement.DependsBelow (x : LLaneStatement q N κ ℓ₀ ℓ₁ s ℓ₂ t w) (m : ℕ) : Prop :=
  (∀ j, (x.pp j).DependsBelow m) ∧ x.index.DependsBelow m ∧ LaneAccDepends x.acc m ∧
    (∀ i, (x.fresh i).DependsBelow m) ∧ ∀ j, (x.state j).DependsBelow m

/-- The accumulator's forms in `laneAccBytes`'s order: `cm`, `r`, `λ⃗`, `μ_0`, `K`, `Ŷ`, `β`, `e`,
`u`. -/
def laneAccForms (a : LaneAccC (RLin q N) (ELin q) κ ℓ₀ ℓ₁ s ℓ₂ t N) : List (Lin q) :=
  vecForms a.cm ++ (List.ofFn a.r).flatMap eForms ++ (List.ofFn a.lam).flatMap eForms ++
    eForms a.μ0 ++ (List.ofFn a.K).flatMap (fun Kl => (List.ofFn Kl).flatMap eForms) ++
    vecForms a.Y ++ vecForms a.β ++ rForms a.e ++ rForms a.u

/-- The accumulator's elements in `laneAccBytes`'s order. -/
def laneAccElems (a : LaneAccC (RqC q N) (Fq2 q r) κ ℓ₀ ℓ₁ s ℓ₂ t N) : List (Fin q) :=
  vecElems a.cm ++ (List.ofFn a.r).flatMap eElems ++ (List.ofFn a.lam).flatMap eElems ++
    eElems a.μ0 ++ (List.ofFn a.K).flatMap (fun Kl => (List.ofFn Kl).flatMap eElems) ++
    vecElems a.Y ++ vecElems a.β ++ rElems a.e ++ rElems a.u

omit [NeZero q] [Fact (Odd q)] in
theorem laneAccBytes_eq (a : LaneAccC (RqC q N) (Fq2 q r) κ ℓ₀ ℓ₁ s ℓ₂ t N) :
    laneAccBytes a = Duplex.bytesOfElems (laneAccElems r a) := by
  have he : (encodeFq2 : Fq2 q r → List UInt8) = fun x => Duplex.bytesOfElems (eElems x) :=
    funext encodeFq2_eq
  have hK : encodeFn (fun x : Fq2 q r => Duplex.bytesOfElems (eElems x)) N =
      fun Kl => Duplex.bytesOfElems ((List.ofFn Kl).flatMap eElems) :=
    funext fun Kl => encodeFn_bytesOfElems _ _ Kl
  rw [laneAccBytes, laneAccElems, encodeVec_eq, encodeVec_eq, encodeVec_eq, encode_eq, encode_eq,
    he, hK]
  simp only [encodeFn_bytesOfElems, bytesOfElems_append]

omit [Fact (Odd q)] in
theorem map_laneAccForms (env : Env q) (a : LaneAccC (RLin q N) (ELin q) κ ℓ₀ ℓ₁ s ℓ₂ t N) :
    (laneAccForms a).map (·.eval env) = laneAccElems r (laneAccEval r a env) := by
  have hK : (List.ofFn a.K).flatMap (fun Kl => (List.ofFn fun j => ((Kl j).eval env : Fq2 q r)).flatMap
      eElems) = (List.ofFn fun j t => ((a.K j t).eval env : Fq2 q r)).flatMap
        (fun Kl => (List.ofFn Kl).flatMap eElems) := by
    rw [show (List.ofFn fun j t => ((a.K j t).eval env : Fq2 q r)) =
      (List.ofFn a.K).map (fun Kl t => ((Kl t).eval env : Fq2 q r)) by rw [List.map_ofFn]; rfl,
      List.flatMap_map]
  have hμ : (eForms a.μ0).map (·.eval env) = eElems (a.μ0.eval env : Fq2 q r) := rfl
  simp only [laneAccForms, laneAccElems, laneAccEval, List.map_append, map_vecForms,
    map_rForms, map_flatMap_eForms (r := r), List.map_flatMap, hK, hμ]

/-- DR-008's stacked accumulator digest on values: the sponge under the accumulator digest's tag on the
accumulator's elements, squeezing 4. `stackHash`'s digest is its 8-byte words. -/
def laneAccDigest (params : List ℕ) (a : LaneAccC (RqC q N) (Fq2 q r) κ ℓ₀ ℓ₁ s ℓ₂ t N) :
    List (Fin q) :=
  Duplex.hash Duplex.v1 (Duplex.tag accDomainLabel params (laneAccPattern N κ ℓ₀ ℓ₁ s ℓ₂ t))
    (laneAccElems r a) 4

/-- The statement's payloads as forms, with the digest's forms `dig`: `pp`, the fold index, the
digest, the fresh commitment and, when `w > 0`, the public state. -/
def laneStmtForms (x : LLaneStatement q N κ ℓ₀ ℓ₁ s ℓ₂ t w) (dig : List (Lin q)) :
    List (List (Lin q)) :=
  [List.ofFn x.pp, [x.index], dig, vecForms x.fresh] ++ if w = 0 then [] else [List.ofFn x.state]


omit [Fact (Odd q)] in
theorem map_laneStmtForms (hq : q ≤ 2 ^ 64) (x : LLaneStatement q N κ ℓ₀ ℓ₁ s ℓ₂ t w)
    (dig : List (Lin q)) (env : Env q)
    (digest : LaneAccC (RqC q N) (Fq2 q r) κ ℓ₀ ℓ₁ s ℓ₂ t N → List UInt8)
    (hdg : digest (laneAccEval r x.acc env) = Duplex.bytesOfElems (dig.map (·.eval env))) :
    (laneStmtForms x dig).map (·.map (·.eval env)) =
      (laneStatementAbsorbs digest (x.eval r env)).map fun y => Duplex.elemsOfBytes y.2 := by
  have hidx : wordBytes 8 (x.index.eval env).val = Duplex.bytesOfElems [x.index.eval env] := by
    simp [Duplex.bytesOfElems]
  by_cases hw : w = 0
  · subst hw
    simp only [laneStmtForms, laneStatementAbsorbs, LLaneStatement.eval, ↓reduceIte,
      List.append_nil, List.map_cons, List.map_nil, hidx, hdg, encodeVec_eq,
      elemsOfBytes_bytesOfElems hq, map_vecForms, List.map_ofFn, Function.comp_def]
  · simp only [laneStmtForms, laneStatementAbsorbs, LLaneStatement.eval, hw, ↓reduceIte,
      List.map_append, List.map_cons, List.map_nil, hidx, hdg, encodeVec_eq,
      elemsOfBytes_bytesOfElems hq, map_vecForms, List.map_ofFn, Function.comp_def,
      encodeFn_wordBytes]


end Forms

/-! ## The transcript as a circuit -/

local notation "Q" => Params.v1Modulus

section Transcript

variable {N κ ℓ₀ ℓ₁ s ℓ₂ t kh J w : ℕ} (params : List ℕ)

/-- The accumulator digest as a circuit: DR-008's sponge under the accumulator digest's tag on
the accumulator's forms in generator form. -/
def laneAccDigestFC (a : LaneAccC (RLin Q N) (ELin Q) κ ℓ₀ ℓ₁ s ℓ₂ t N) :
    FormalCircuit Q (List (Lin Q)) :=
  hashFC (rootForms (Duplex.tag accDomainLabel params (laneAccPattern N κ ℓ₀ ℓ₁ s ℓ₂ t)))
    (laneAccForms a) 4

theorem laneAccDigestFC_sound (r : ℕ) (a : LaneAccC (RLin Q N) (ELin Q) κ ℓ₀ ℓ₁ s ℓ₂ t N)
    (m : ℕ) (env : Env Q) (h : (laneAccDigestFC params a).Spec m env) :
    ((laneAccDigestFC params a).main.output m).map (·.eval env) =
      laneAccDigest r params (laneAccEval r a env) := by
  rw [laneAccDigestFC, hashFC_sound _ _ 4 m env h, map_laneAccForms]
  rfl

theorem laneAccDigestFC_noPre (a : LaneAccC (RLin Q N) (ELin Q) κ ℓ₀ ℓ₁ s ℓ₂ t N) :
    (laneAccDigestFC params a).NoPre :=
  hashFC_pre _ _ 4

theorem laneAccForms_depends {a : LaneAccC (RLin Q N) (ELin Q) κ ℓ₀ ℓ₁ s ℓ₂ t N} {m : ℕ}
    (h : LaneAccDepends a m) : ∀ f ∈ laneAccForms a, f.DependsBelow m := by
  obtain ⟨hcm, hr, hlam, hμ, hK, hY, hβ, he, hu⟩ := h
  intro f hf
  simp only [laneAccForms, List.mem_append] at hf
  rcases hf with (((((((hf | hf) | hf) | hf) | hf) | hf) | hf) | hf) | hf
  · exact vecFormsN_depends hcm f hf
  · exact eFormsList_depends hr f hf
  · exact eFormsList_depends hlam f hf
  · simp only [eForms, List.mem_cons, List.not_mem_nil, or_false] at hf
    rcases hf with rfl | rfl
    · exact hμ.1
    · exact hμ.2
  · obtain ⟨Kl, hKl, hf⟩ := List.mem_flatMap.mp hf
    obtain ⟨j, rfl⟩ := List.mem_ofFn.mp hKl
    exact eFormsList_depends (hK j) f hf
  · exact vecFormsN_depends hY f hf
  · exact vecFormsN_depends hβ f hf
  · obtain ⟨j, rfl⟩ := List.mem_ofFn.mp hf
    exact he j
  · obtain ⟨j, rfl⟩ := List.mem_ofFn.mp hf
    exact hu j

theorem laneAccDigestFC_assumptions {a : LaneAccC (RLin Q N) (ELin Q) κ ℓ₀ ℓ₁ s ℓ₂ t N} {m : ℕ}
    (ha : LaneAccDepends a m) :
    (laneAccDigestFC params a).Assumptions m ∧
      ∀ f ∈ (laneAccDigestFC params a).main.output m,
        f.DependsBelow ((laneAccDigestFC params a).main.next m) :=
  ⟨hashFC_assumptions _ _ 4 m (laneAccForms_depends ha),
    hashFC_depends _ _ 4 m (laneAccForms_depends ha)⟩

/-- The step's transcript from the accumulator digest's forms `dig`: the step's
sponge operations from its tag, then the four challenges of `C`. Its result is the challenges, the
elements of `E` as pairs of requested forms. -/
def laneTranscriptFC (hN : N ≤ 64) (x : LLaneStatement Q N κ ℓ₀ ℓ₁ s ℓ₂ t w) (dig : List (Lin Q))
    (π : LStackProof Q N ℓ₀ ℓ₁ kh kh J t) :
    FormalCircuit Q (LStackChallenges Q N ℓ₀ (ℓ₀ + ℓ₁) ℓ₂) :=
  (opsFC (RoK.Duplex.init (rootForms (Duplex.tag domainLabel params
      (stackStepPattern N κ ℓ₀ ℓ₁ kh kh (s + 2) ℓ₂ t w))))
    (stackOps (laneStmtForms x dig) (stackMsgForms π) (stackValueForms π) (stackClaimForms π)
      (vecForms π.F) ℓ₀ (ℓ₀ + ℓ₁) ℓ₂)).andThen fun o =>
  (chalNFC gates hN (o.1.getD (4 + (ℓ₀ + ℓ₁)) [])).andThen fun σ =>
  (chalNFC gates hN (o.1.getD (5 + (ℓ₀ + ℓ₁)) [])).andThen fun δ =>
  (chalNFC gates hN (o.1.getD (6 + (ℓ₀ + ℓ₁)) [])).andThen fun αF =>
  (chalNFC gates hN (o.1.getD (7 + (ℓ₀ + ℓ₁)) [])).mapOut fun c =>
    ⟨fun i => pairL (o.1.getD 0 []) i, fun i => pairL (o.1.getD 1 []) i, pairL (o.1.getD 2 []) 0,
      fun i => pairL (o.1.getD (3 + i) []) 0, fun i => pairL (o.1.getD (3 + (ℓ₀ + ℓ₁)) []) i,
      σ, δ, αF, c⟩

/-- The transcript's rows give `stackChallenges` on DR-008's hashes, of the statement's and the
proof's values. -/
theorem laneTranscriptFC_sound_digest (r : ℕ) (hN : N ≤ 64) (hℓ : ℓ₀ + ℓ₁ < 2 ^ 32)
    (hℓ₂ : ℓ₂ < 2 ^ 32) (x : LLaneStatement Q N κ ℓ₀ ℓ₁ s ℓ₂ t w) (dig : List (Lin Q))
    (π : LStackProof Q N ℓ₀ ℓ₁ kh kh J t) (m : ℕ) (env : Env Q)
    (h : (laneTranscriptFC gates params hN x dig π).Spec m env)
    (digest : LaneAccC (RqC Q N) (Fq2 Q r) κ ℓ₀ ℓ₁ s ℓ₂ t N → List UInt8)
    (hdig : digest (laneAccEval r x.acc env) = Duplex.bytesOfElems (dig.map (·.eval env))) :
    ((laneTranscriptFC gates params hN x dig π).main.output m).eval r env =
      laneChallenges { laneHash (q := Q) (r := r) Duplex.v1 params N κ ℓ₀ ℓ₁ kh s ℓ₂ t w with digest } (x.eval r env)
        (π.eval r env) := by
  rw [laneChallenges_eq_ops modulus_le_pow64 params hℓ hℓ₂]
  unfold laneTranscriptFC at h ⊢
  obtain ⟨ho, hσ, hδ, hαF, hc⟩ := h
  have hops := opsFC_sound _ _ _ env ho
  rw [map_stackOps, map_laneStmtForms r modulus_le_pow64 x _ env digest hdig,
    map_stackMsgForms r modulus_le_pow64 π env, map_stackValueForms r modulus_le_pow64 π env,
    map_stackClaimForms r modulus_le_pow64 π env, map_stackFForms r modulus_le_pow64 π env,
    evalState_init] at hops
  have hout := congrArg Prod.fst hops
  dsimp only at hout
  have hσv := chalNFC_sound gates hN _ _ env hσ
  have hδv := chalNFC_sound gates hN _ _ env hδ
  have hαFv := chalNFC_sound gates hN _ _ env hαF
  have hcv := chalNFC_sound gates hN _ _ env hc
  simp only [FormalCircuit.andThen_output, FormalCircuit.mapOut_output] at hσv hδv hαFv hcv ⊢
  rw [getD_map_lists, hout] at hσv hδv hαFv hcv
  simp only [LStackChallenges.eval, stackChallengesOf, StackChallenges.mk.injEq, eval_pairL,
    getD_map_lists, hout]
  exact ⟨True.intro, True.intro, True.intro, True.intro, True.intro, hσv, hδv, hαFv, hcv⟩

theorem laneTranscriptFC_sound (r : ℕ) (hN : N ≤ 64) (hℓ : ℓ₀ + ℓ₁ < 2 ^ 32)
    (hℓ₂ : ℓ₂ < 2 ^ 32) (x : LLaneStatement Q N κ ℓ₀ ℓ₁ s ℓ₂ t w) (dig : List (Lin Q))
    (π : LStackProof Q N ℓ₀ ℓ₁ kh kh J t) (m : ℕ) (env : Env Q)
    (h : (laneTranscriptFC gates params hN x dig π).Spec m env)
    (hdig : dig.map (·.eval env) = laneAccDigest r params (laneAccEval r x.acc env)) :
    ((laneTranscriptFC gates params hN x dig π).main.output m).eval r env =
      laneChallenges (laneHash Duplex.v1 params N κ ℓ₀ ℓ₁ kh s ℓ₂ t w) (x.eval r env)
        (π.eval r env) := by
  apply laneTranscriptFC_sound_digest gates params r hN hℓ hℓ₂ x dig π m env h
    (laneHash Duplex.v1 params N κ ℓ₀ ℓ₁ kh s ℓ₂ t w).digest
  rw [hdig, laneAccDigest, ← elemsOfBytes_bytesOfElems modulus_le_pow64 (laneAccElems r _),
    ← laneAccBytes_eq]
  rfl

/-- The transcript's assumptions hold for a statement and a proof whose forms depend only on the
columns below its start, and its challenges depend only on the columns below its end. -/
theorem laneTranscriptFC_assumptions (hN : N ≤ 64) {x : LLaneStatement Q N κ ℓ₀ ℓ₁ s ℓ₂ t w}
    {dig : List (Lin Q)} {π : LStackProof Q N ℓ₀ ℓ₁ kh kh J t} {m : ℕ} (hx : x.DependsBelow m)
    (hdig : ∀ f ∈ dig, f.DependsBelow m) (hπ : π.DependsBelow m) :
    (laneTranscriptFC gates params hN x dig π).Assumptions m ∧
      ((laneTranscriptFC gates params hN x dig π).main.output m).DependsBelow
        ((laneTranscriptFC gates params hN x dig π).main.next m) := by
  obtain ⟨hpp, hidx, _, hfr, hst⟩ := hx
  obtain ⟨hlo, hhi, hv1, hv0, hY1, hY0, hF⟩ := hπ
  unfold laneTranscriptFC
  have hops : OpsDepend (stackOps (laneStmtForms x dig) (stackMsgForms π) (stackValueForms π)
      (stackClaimForms π) (vecForms π.F) ℓ₀ (ℓ₀ + ℓ₁) ℓ₂) m := by
    refine stackOps_depend (fun l hl f hf => ?_) (fun l hl f hf => ?_) (fun f hf => ?_)
      (fun f hf => ?_) (vecFormsN_depends hF)
    · simp only [laneStmtForms, List.mem_append, List.mem_cons, List.not_mem_nil,
        or_false] at hl
      rcases hl with (rfl | rfl | rfl | rfl) | hl
      · obtain ⟨j, rfl⟩ := List.mem_ofFn.mp hf
        exact hpp j
      · rcases List.mem_singleton.mp hf with rfl
        exact hidx
      · exact hdig f hf
      · exact vecFormsN_depends hfr f hf
      · split at hl
        · exact absurd hl List.not_mem_nil
        · rcases List.mem_singleton.mp hl with rfl
          obtain ⟨j, rfl⟩ := List.mem_ofFn.mp hf
          exact hst j
    · simp only [stackMsgForms, List.mem_append, List.mem_ofFn] at hl
      rcases hl with ⟨j, rfl⟩ | ⟨j, rfl⟩
      · exact eFormsList_depends (hlo j) f hf
      · exact eFormsList_depends (hhi j) f hf
    · rcases List.mem_append.mp hf with hf | hf
      · exact eFormsList_depends hv1 f hf
      · exact eFormsList_depends hv0 f hf
    · rcases List.mem_append.mp hf with hf | hf
      · exact vecFormsN_depends hY1 f hf
      · exact vecFormsN_depends hY0 f hf
  refine FormalCircuit.andThen_assume (D₁ := fun o k => OutDepends o k)
    (opsFC_assumptions _ _ m (init_depends _ m) hops) fun o m₂ hm₂ ho => ?_
  have hy : ∀ k k', m₂ ≤ k' → ∀ y ∈ o.1.getD k [], y.DependsBelow k' := fun k k' hk y hy =>
    (getD_lists_depends ho.1 k y hy).mono hk
  refine FormalCircuit.andThen_assume (D₁ := fun σ k => RLin.DependsBelow σ k)
    (chalNFC_assumptions gates hN (hy _ m₂ le_rfl)) fun σ m₃ hm₃ hσ => ?_
  refine FormalCircuit.andThen_assume
    (D₁ := fun δ k => RLin.DependsBelow δ k ∧ RLin.DependsBelow σ k)
    ⟨(chalNFC_assumptions gates hN (hy _ m₃ hm₃)).1, (chalNFC_assumptions gates hN (hy _ m₃ hm₃)).2,
      hσ.mono (FormalCircuit.le_next _ m₃)⟩ fun δ m₄ hm₄ hδ => ?_
  refine FormalCircuit.andThen_assume
    (D₁ := fun αF k => RLin.DependsBelow αF k ∧ RLin.DependsBelow δ k ∧ RLin.DependsBelow σ k)
    ⟨(chalNFC_assumptions gates hN (hy _ m₄ (by omega))).1,
      (chalNFC_assumptions gates hN (hy _ m₄ (by omega))).2,
      hδ.1.mono (FormalCircuit.le_next _ m₄), hδ.2.mono (FormalCircuit.le_next _ m₄)⟩
    fun αF m₅ hm₅ hαF => ?_
  obtain ⟨ha, hc⟩ := chalNFC_assumptions gates hN (hy (7 + (ℓ₀ + ℓ₁)) m₅ (by omega))
  have hle := FormalCircuit.le_next (chalNFC gates hN (o.1.getD (7 + (ℓ₀ + ℓ₁)) [])) m₅
  rw [FormalCircuit.mapOut_next, FormalCircuit.mapOut_output]
  refine ⟨ha, fun i => pairL_depends (hy 0 _ (by omega)) i,
    fun i => pairL_depends (hy 1 _ (by omega)) i, pairL_depends (hy 2 _ (by omega)) 0,
    fun i => pairL_depends (hy _ _ (by omega)) 0, fun i => pairL_depends (hy _ _ (by omega)) i,
    hαF.2.2.mono hle, hαF.2.1.mono hle, hαF.1.mono hle, hc⟩

theorem laneTranscriptFC_noPre (hN : N ≤ 64) (x : LLaneStatement Q N κ ℓ₀ ℓ₁ s ℓ₂ t w)
    (dig : List (Lin Q)) (π : LStackProof Q N ℓ₀ ℓ₁ kh kh J t) :
    (laneTranscriptFC gates params hN x dig π).NoPre := by
  unfold laneTranscriptFC
  refine FormalCircuit.andThen_noPre (opsFC_noPre _ _) fun o => ?_
  refine FormalCircuit.andThen_noPre (chalNFC_noPre gates hN _) fun _ => ?_
  refine FormalCircuit.andThen_noPre (chalNFC_noPre gates hN _) fun _ => ?_
  refine FormalCircuit.andThen_noPre (chalNFC_noPre gates hN _) fun _ => ?_
  exact fun m env => chalNFC_noPre gates hN (o.1.getD (7 + (ℓ₀ + ℓ₁)) []) m env

end Transcript

end ProtogaLattice.Exec.Circuit
