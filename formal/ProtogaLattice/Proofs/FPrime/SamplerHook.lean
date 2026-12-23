import ProtogaLattice.Spec.FPrime.SamplerContract
import ProtogaLattice.Proofs.FPrime.Transition

/-!
# DR-023 sampler instances and the lane F′ transition for a supplied sampler
-/

namespace ProtogaLattice.Exec.Circuit

open ProtogaLattice.Math ProtogaLattice.Relations ProtogaLattice.Exec.IVC

local notation "Q" => Params.v1Modulus

theorem v1_challenge_norm (C : Finset (NegaQ Q 64)) (eq : C = negaChallenges Q 64 2)
    (x : NegaQ Q 64) (hx : x ∈ C) :
    exactL2OpNorm x ≤ 128 := by
  rw [eq, mem_negaChallenges_iff (by decide)] at hx
  rw [← negaOfIntCoeffs_valMinAbs x]
  apply exactL2OpNorm_le_of_spectral _ (64 * 2)
  apply spectral_exact_norm_le_bound _ 2
  intro j
  have := hx j
  omega

noncomputable def v1SpectralChallenges : ChallengeSet exactL2NormModel where
  C := Params.nega64ChallengeSet.C
  T := 128
  isUnit_sub := Params.nega64ChallengeSet.isUnit_sub
  opNorm_le := v1_challenge_norm _ Params.nega64ChallengeSet_C

private theorem draw_mem_challenges {q N : ℕ} [NeZero q] [NeZero N] [Fact (1 < q)]
    (hq : 5 ≤ q) (C : Finset (NegaQ q N)) (hC : C = negaChallenges q N 2)
    (xs : Fin 5 → Fin q) : RqC.toRq (challengeOfDraw xs) ∈ C := by
  rw [hC]
  exact toRq_challengeOfDraw_mem hq xs

private def samplerWithBox (ch : ChallengeSet exactL2NormModel)
    (box : ch.C = negaChallenges Q 64 2) (gates : SamplerGates) : SamplerContract where
  auxWidth := 0
  gadget ys _ := chalNFC gates le_rfl ys
  sample bytes _ := sampleChallenge Q 64 bytes
  honest _ _ := True
  challenges := ch
  sound ys _ m env h := by
    dsimp only
    rw [chalNFC_sound gates le_rfl ys m env h]
    refine ⟨(sampleChallenge_elems modulus_le_pow64 _).symm, ?_⟩
    exact draw_mem_challenges (by decide : 5 ≤ Q) ch.C box _
  dependencies _ _ _ hy _ := chalNFC_assumptions gates le_rfl hy
  pre ys _ m env _ := chalNFC_noPre gates le_rfl ys m env

noncomputable def v1SamplerWithGates := samplerWithBox v1SpectralChallenges Params.nega64ChallengeSet_C

noncomputable def v1SamplerContract := v1SamplerWithGates .seventhPower

theorem v1SamplerContract_bound : v1SamplerContract.opNormBound = 128 := rfl

theorem v1SamplerContract_no_aux : v1SamplerContract.auxWidth = 0 := rfl

theorem v1SamplerContract_sound (ys : List (Lin Q)) (m : ℕ) (env : Env Q)
    (h : (chalNFC .seventhPower le_rfl ys).Spec m env) :
    let c := ((chalNFC .seventhPower le_rfl ys).main.output m).eval env
    c = sampleChallenge Q 64 (drawBytes (ys.map (·.eval env))) ∧ exactL2OpNorm (RqC.toRq c) ≤ 128 :=
  v1SamplerContract.sound_bound ys Fin.elim0 m env h

theorem v1SamplerContract_complete (ys : List (Lin Q)) (m : ℕ) (env : Env Q)
    (hy : ∀ y ∈ ys, y.DependsBelow m) :
    let ops := (chalNFC .seventhPower le_rfl ys).main.ops m
    AgreesOutside env (fill ops env) m (width ops) ∧ RowsHold (fill ops env) (rows ops) :=
  v1SamplerContract.complete ys Fin.elim0 m env hy (fun j => Fin.elim0 j) trivial

def boundedStackStepPattern (width D κ ℓ₀ ℓ₁ kl kh J ℓ₂ t w : ℕ) : List Exec.Op :=
  let pat := stackStepPattern D κ ℓ₀ ℓ₁ kl kh J ℓ₂ t w
  if width = 0 then pat else pat.flatMap fun op =>
    if op.label = labelBytes "fold/sigma" then [op, Duplex.absorbPattern "fold/sigma_nonce" width]
    else if op.label = labelBytes "fold/delta" then [op, Duplex.absorbPattern "fold/delta_nonce" width]
    else if op.label = labelBytes "fold/alpha" then [op, Duplex.absorbPattern "fold/alpha_nonce" width]
    else [op]

def boundedStackOps {α : Type} {width : ℕ} (a : Fin 4 → Fin width → α)
    (stmt msgs : List (List α)) (values claims F : List α) (ℓ₀ ℓ ℓ₂ : ℕ) :
    List (RoK.SpongeOp α) :=
  if width = 0 then stackOps stmt msgs values claims F ℓ₀ ℓ ℓ₂ else
    stmt.map .absorb ++ [.squeeze (2 * ℓ), .squeeze (2 * ℓ₀), .squeeze 2] ++
      msgs.flatMap (fun m => [.absorb m, .squeeze 2]) ++
      [.absorb values, .squeeze (2 * ℓ₂), .absorb claims,
       .squeeze 5, .absorb (List.ofFn (a 0)), .squeeze 5, .absorb (List.ofFn (a 1)),
       .absorb F, .squeeze 5, .absorb (List.ofFn (a 2)), .squeeze 5]

namespace SamplerContract

variable (S : SamplerContract) {r M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t : ℕ}
  (X : LaneIVC Q r 64 M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t)

abbrev Advice (A : Type) := Fin 4 → Fin S.auxWidth → A

def readAdvice (aux : S.Advice (Lin Q)) (env : Env Q) : S.Advice (Fin Q) :=
  fun i j => (aux i j).eval env

theorem map_boundedStackOps (env : Env Q) (a : S.Advice (Lin Q)) (stmt msgs : List (List (Lin Q)))
    (values claims F : List (Lin Q)) (ℓ₀ ℓ ℓ₂ : ℕ) :
    (boundedStackOps a stmt msgs values claims F ℓ₀ ℓ ℓ₂).map (opEval env) =
      boundedStackOps (S.readAdvice a env) (stmt.map (·.map (·.eval env))) (msgs.map (·.map (·.eval env)))
        (values.map (·.eval env)) (claims.map (·.eval env)) (F.map (·.eval env)) ℓ₀ ℓ ℓ₂ := by
  unfold boundedStackOps
  split
  · exact map_stackOps _ _ _ _ _ _ _ _ _
  simp [opEval, List.map_flatMap, List.flatMap_map, Function.comp_def, List.map_ofFn]
  exact ⟨rfl, rfl, rfl⟩

def requestsWith {width : ℕ} (aux : Fin 4 → Fin width → Fin Q) (x : LaneStatement Q r 64 κ ℓ₀ ℓ₁ s ℓ₂ t X.dk.cs.w) (π : X.types.Proof) :
    List (List (Fin Q)) :=
  let kh := mergedKh X.b X.dk.cs.degree
  let digest := fun a => Duplex.bytesOfElems (laneAccDigest r X.params
    (a : LaneAccC (RqC Q 64) (Fq2 Q r) κ ℓ₀ ℓ₁ s ℓ₂ t 64))
  (opsV (Duplex.init (Duplex.tag domainLabel X.params
      (boundedStackStepPattern width 64 κ ℓ₀ ℓ₁ kh kh (s + 2) ℓ₂ t X.dk.cs.w)))
    (boundedStackOps aux ((laneStatementAbsorbs digest x).map fun y => Duplex.elemsOfBytes y.2)
      (π.roundBytes.map Duplex.elemsOfBytes) (Duplex.elemsOfBytes π.valueBytes)
      (Duplex.elemsOfBytes π.claimBytes) (Duplex.elemsOfBytes (RqC.encodeVec π.F)) ℓ₀
      (ℓ₀ + ℓ₁) ℓ₂)).1

def requests (aux : S.Advice (Fin Q)) := requestsWith X aux

def replay (aux : S.Advice (Fin Q)) (outs : List (List (Fin Q))) :
    StackChallenges Q r 64 ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ :=
  { stackChallengesOf (N := 64) ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ outs with
    σ := S.sample (drawBytes (outs.getD (4 + (ℓ₀ + ℓ₁)) [])) (aux 0)
    δ := S.sample (drawBytes (outs.getD (5 + (ℓ₀ + ℓ₁)) [])) (aux 1)
    αF := S.sample (drawBytes (outs.getD (6 + (ℓ₀ + ℓ₁)) [])) (aux 2)
    c := S.sample (drawBytes (outs.getD (7 + (ℓ₀ + ℓ₁)) [])) (aux 3) }

theorem replay_v1 (gates : SamplerGates) (aux : (v1SamplerWithGates gates).Advice (Fin Q))
    (outs : List (List (Fin Q))) :
    (v1SamplerWithGates gates).replay (r := r) (ℓ₀ := ℓ₀) (ℓ₁ := ℓ₁) (ℓ₂ := ℓ₂) aux outs =
      stackChallengesOf ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ outs := by
  simp only [replay, stackChallengesOf, v1SamplerWithGates, samplerWithBox, drawBytes,
    Duplex.bytesOfElems, sampleChallenge_elems modulus_le_pow64]

local notation "Stmt" => LLaneStatement Q 64 κ ℓ₀ ℓ₁ s ℓ₂ t X.dk.cs.w
local notation "ProofForms" => LStackProof Q 64 ℓ₀ ℓ₁ (mergedKh X.b X.dk.cs.degree)
  (mergedKh X.b X.dk.cs.degree) (s + 2) t
local notation "Acc" => LaneAccC (RLin Q 64) (ELin Q) κ ℓ₀ ℓ₁ s ℓ₂ t 64

def sampledTranscriptFC (aux : S.Advice (Lin Q)) (x : Stmt) (dig : List (Lin Q)) (π : ProofForms) :
    FormalCircuit Q (LStackChallenges Q 64 ℓ₀ (ℓ₀ + ℓ₁) ℓ₂) :=
  let kh := mergedKh X.b X.dk.cs.degree
  (opsFC (RoK.Duplex.init (rootForms (Duplex.tag domainLabel X.params
      (boundedStackStepPattern S.auxWidth 64 κ ℓ₀ ℓ₁ kh kh (s + 2) ℓ₂ t X.dk.cs.w))))
    (boundedStackOps aux (laneStmtForms x dig) (stackMsgForms π) (stackValueForms π) (stackClaimForms π)
      (vecForms π.F) ℓ₀ (ℓ₀ + ℓ₁) ℓ₂)).andThen fun o =>
  (S.gadget (o.1.getD (4 + (ℓ₀ + ℓ₁)) []) (aux 0)).andThen fun σ =>
  (S.gadget (o.1.getD (5 + (ℓ₀ + ℓ₁)) []) (aux 1)).andThen fun δ =>
  (S.gadget (o.1.getD (6 + (ℓ₀ + ℓ₁)) []) (aux 2)).andThen fun αF =>
  (S.gadget (o.1.getD (7 + (ℓ₀ + ℓ₁)) []) (aux 3)).mapOut fun c =>
    ⟨fun i => pairL (o.1.getD 0 []) i, fun i => pairL (o.1.getD 1 []) i, pairL (o.1.getD 2 []) 0,
      fun i => pairL (o.1.getD (3 + i) []) 0, fun i => pairL (o.1.getD (3 + (ℓ₀ + ℓ₁)) []) i,
      σ, δ, αF, c⟩

theorem sampledTranscriptFC_v1 (gates : SamplerGates) (aux : (v1SamplerWithGates gates).Advice (Lin Q))
    (x : Stmt) (dig : List (Lin Q)) (π : ProofForms) :
    (v1SamplerWithGates gates).sampledTranscriptFC X aux x dig π =
      laneTranscriptFC gates X.params le_rfl x dig π := rfl

theorem sampledTranscriptFC_sound (aux : S.Advice (Lin Q)) (x : Stmt) (dig : List (Lin Q)) (π : ProofForms)
    (m : ℕ) (env : Env Q) (h : (S.sampledTranscriptFC X aux x dig π).Spec m env)
    (hdig : dig.map (·.eval env) = laneAccDigest r X.params (laneAccEval r x.acc env)) :
    ((S.sampledTranscriptFC X aux x dig π).main.output m).eval r env =
      S.replay (S.readAdvice aux env) (S.requests X (S.readAdvice aux env) (x.eval r env) (π.eval r env)) := by
  unfold sampledTranscriptFC at h ⊢
  dsimp only at h ⊢
  obtain ⟨ho, hσ, hδ, hαF, hc⟩ := h
  have hops := opsFC_sound _ _ _ env ho
  rw [S.map_boundedStackOps, map_laneStmtForms r modulus_le_pow64 x _ env
      (fun a => Duplex.bytesOfElems (laneAccDigest r X.params a)) (by rw [hdig]),
    map_stackMsgForms r modulus_le_pow64 π env, map_stackValueForms r modulus_le_pow64 π env,
    map_stackClaimForms r modulus_le_pow64 π env, map_stackFForms r modulus_le_pow64 π env,
    evalState_init] at hops
  have hout := congrArg Prod.fst hops
  dsimp only at hout
  have hσv := (S.sound _ _ _ env hσ).1
  have hδv := (S.sound _ _ _ env hδ).1
  have hαFv := (S.sound _ _ _ env hαF).1
  have hcv := (S.sound _ _ _ env hc).1
  rw [getD_map_lists, hout] at hσv hδv hαFv hcv
  simp only [FormalCircuit.andThen_output, FormalCircuit.mapOut_output, LStackChallenges.eval,
    replay, stackChallengesOf, StackChallenges.mk.injEq, eval_pairL, getD_map_lists, hout, requests, requestsWith]
  exact ⟨True.intro, True.intro, True.intro, True.intro, True.intro, hσv, hδv, hαFv, hcv⟩

variable [Fact (NonSquare Q r)]

def sampledVerifierFC (aux : S.Advice (Lin Q)) (e : Lin Q) (x : Stmt) (dig : List (Lin Q)) (π : ProofForms) :
    FormalCircuit Q Acc :=
  (S.sampledTranscriptFC X aux x dig π).andThen fun ch =>
  (laneCheckFC r (v1_twoN_lt le_rfl) X.idx X.bits X.b X.dk.cs e x.state x.acc ch.α ch.βlo ch.γ
    ch.ρ ch.lam π.msgs π.v1 π.v0 π.Y1 π.Y0).andThen fun μK =>
  laneFoldFC (v1_twoN_lt le_rfl) x.acc.cm x.fresh x.acc.u π.Y0 π.Y1 ch.σ ch.δ ch.αF ch.c π.F
    ch.ρ ch.lam μK.1 μK.2

def verify (aux : S.Advice (Fin Q)) (x : LaneStatement Q r 64 κ ℓ₀ ℓ₁ s ℓ₂ t X.dk.cs.w)
    (π : X.types.Proof) : Option X.types.Running :=
  let ch : StackChallenges Q r 64 ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ := S.replay aux (S.requests X aux x π)
  if x.index < X.L ∧ laneHolds X.idx X.bits X.b X.dk.cs x.state x.acc ch.α ch.βlo ch.γ
      ch.ρ ch.lam π.msgs π.v1 π.v0 π.Y1 π.Y0 = true then
    some (laneOut X.idx X.bits x ch π)
  else none

noncomputable def scheme (aux : S.Advice (Fin Q)) : Protocols.IVC.Scheme X.types :=
  { X.scheme with
    verify := fun key i U u π =>
      S.verify X aux ⟨Duplex.bytesOfElems (List.ofFn key), i, U, u.1, u.2⟩ π }

omit [Fact (NonSquare Q r)] in
theorem replay_requests_v1 (gates : SamplerGates) (aux : (v1SamplerWithGates gates).Advice (Fin Q))
    (hX : X.sponge = Duplex.v1) (hℓ : ℓ₀ + ℓ₁ < 2 ^ 32) (hℓ₂ : ℓ₂ < 2 ^ 32)
    (x : LaneStatement Q r 64 κ ℓ₀ ℓ₁ s ℓ₂ t X.dk.cs.w) (π : X.types.Proof) :
    (v1SamplerWithGates gates).replay aux ((v1SamplerWithGates gates).requests X aux x π) = laneChallenges X.xof x π := by
  rw [replay_v1, laneXof_eq X hX]
  have digest : (laneStepHash (N := 64) (ℓ₀ := ℓ₀) (κ := κ) (t := t) (ℓ₂ := ℓ₂) r X.params X.b X.dk.cs).digest =
      fun a => Duplex.bytesOfElems (laneAccDigest r X.params a) := by
    funext a
    rw [laneAccDigest, ← elemsOfBytes_bytesOfElems modulus_le_pow64 (laneAccElems r a),
      ← laneAccBytes_eq]
    rfl
  unfold requests requestsWith
  rw [← digest]
  exact (laneChallenges_eq_ops modulus_le_pow64 X.params hℓ hℓ₂ _ x π).symm

theorem verify_v1 (gates : SamplerGates) (aux : (v1SamplerWithGates gates).Advice (Fin Q))
    (hX : X.sponge = Duplex.v1) (hℓ : ℓ₀ + ℓ₁ < 2 ^ 32) (hℓ₂ : ℓ₂ < 2 ^ 32) :
    ((v1SamplerWithGates gates).scheme X aux).verify = X.scheme.verify := by
  funext key i U u π
  apply Option.ext
  intro v
  have checked := X.scheme_verify_eq_some_iff_holds modulus_le_pow64 key i U u π v
  dsimp only at checked
  rw [checked]
  change (v1SamplerWithGates gates).verify X aux
    ⟨Duplex.bytesOfElems (List.ofFn key), i, U, u.1, u.2⟩ π = some v ↔ _
  unfold verify
  rw [replay_requests_v1 X gates aux hX hℓ hℓ₂]
  dsimp only
  split
  · rename_i ok
    exact ⟨fun h => ⟨ok.1, ok.2, (Option.some.inj h).symm⟩, fun h => congrArg some h.2.2.symm⟩
  · rename_i rejected
    exact ⟨(fun h => nomatch h), fun h => (rejected ⟨h.1, h.2.1⟩).elim⟩

set_option maxRecDepth 20000 in
theorem sampledVerifierFC_sound (aux : S.Advice (Lin Q)) (e : Lin Q) (x : Stmt) (dig : List (Lin Q))
    (π : ProofForms) (ht : 1 ≤ t) (m : ℕ) (env : Env Q)
    (h : (S.sampledVerifierFC X aux e x dig π).Spec m env)
    (hdig : dig.map (·.eval env) = laneAccDigest r X.params (laneAccEval r x.acc env))
    (hen : e.eval env ≠ 0) (hL : (x.index.eval env).val < X.L) :
    S.verify X (S.readAdvice aux env) (x.eval r env) (π.eval r env) =
      some (laneAccEval r ((S.sampledVerifierFC X aux e x dig π).main.output m) env) := by
  unfold sampledVerifierFC at h ⊢
  have hc := S.sampledTranscriptFC_sound X aux x dig π m env h.1 hdig
  rw [FormalCircuit.andThen_spec] at h
  have h2 := h.2
  rw [FormalCircuit.andThen_spec] at h2
  rw [FormalCircuit.andThen_output, FormalCircuit.andThen_output]
  generalize (S.sampledTranscriptFC X aux x dig π).main.output m = ch at hc h2 ⊢
  generalize (S.sampledTranscriptFC X aux x dig π).main.next m = m₁ at h2 ⊢
  obtain ⟨hh, hμ, hK⟩ := laneCheckFC_sound r (v1_twoN_lt le_rfl) X.idx X.bits ht X.b X.dk.cs
    e x.state x.acc ch.α ch.βlo ch.γ ch.ρ ch.lam π.msgs π.v1 π.v0 π.Y1 π.Y0 m₁ env h2.1 hen
  have hf := laneFoldFC_sound (v1_twoN_lt le_rfl) r _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ env h2.2
  generalize (laneCheckFC r (v1_twoN_lt le_rfl) X.idx X.bits X.b X.dk.cs e x.state x.acc
    ch.α ch.βlo ch.γ ch.ρ ch.lam π.msgs π.v1 π.v0 π.Y1 π.Y0).main.output m₁ = μK at hμ hK hf ⊢
  have hms : (π.eval r env).msgs = fun i => (π.msgs i).map (·.eval env) :=
    funext fun i => (LStackProof.map_msgs r π env i).symm
  unfold verify
  rw [← hc]
  dsimp only
  split
  case isFalse rejected => exact (rejected ⟨hL, by rw [hms]; exact hh⟩).elim
  rw [hf,
    show (fun l k => ((μK.2 l k).eval env : Fq2 Q r)) =
      laneWtKC X.idx (laneToLinC X.idx X.bits (laneAccEval r x.acc env)) (fun j => (ch.βlo j).eval env)
        (fun j => (ch.ρ j).eval env) from funext₂ hK, hμ]
  rfl

def foldStepFC (aux : S.Advice (Lin Q)) (inp : LaneFInput X) (zf : Lin Q) :
    FormalCircuit Q (List (Lin Q) × Acc) :=
  (laneAccDigestFC X.params inp.U).andThen fun dig =>
  (S.sampledVerifierFC X aux (Lin.ofConst 1 - zf) inp.stmt dig inp.π).andThen fun V =>
  (laneAccScaleFC (Lin.ofConst 1 - zf) V).mapOut fun U' => (dig, U')

def fPrimeFC (aux : S.Advice (Lin Q)) (k : ℕ) (hk : 2 ^ k + 1 < Q) (inp : LaneFInput X) :
    FormalCircuit Q (LaneFOutput X) :=
  (iterGuardFC k hk inp.iter).andThen fun zf =>
  (S.foldStepFC X aux inp zf).andThen fun f =>
  laneHashesFC X inp zf f.1 f.2

theorem fPrimeFC_v1 (aux : (v1SamplerWithGates .products).Advice (Lin Q))
    (k : ℕ) (hk : 2 ^ k + 1 < Q) (inp : LaneFInput X) :
    (v1SamplerWithGates .products).fPrimeFC X aux k hk inp = laneFPrimeFC X le_rfl k hk inp := rfl

theorem foldStepFC_sound (aux : S.Advice (Lin Q)) (ht : 1 ≤ t) (inp : LaneFInput X) (zf : Lin Q)
    {m : ℕ} {env : Env Q} (h : (S.foldStepFC X aux inp zf).Spec m env) :
    ((S.foldStepFC X aux inp zf).main.output m).1.map (·.eval env) =
        laneAccDigest r X.params (laneAccEval r inp.U env) ∧
      (zf.eval env = 1 →
        laneAccEval r ((S.foldStepFC X aux inp zf).main.output m).2 env = laneInitAcc) ∧
      (zf.eval env = 0 → (inp.stmt.index.eval env).val < X.L →
        S.verify X (S.readAdvice aux env) (inp.stmt.eval r env) (inp.π.eval r env) =
          some (laneAccEval r ((S.foldStepFC X aux inp zf).main.output m).2 env)) := by
  unfold foldStepFC at h ⊢
  obtain ⟨h1, h2, h3⟩ := h
  have hdig := laneAccDigestFC_sound X.params r inp.U m env h1
  simp only [FormalCircuit.andThen_output, FormalCircuit.mapOut_output]
  clear h1
  generalize (laneAccDigestFC X.params inp.U).main.output m = dig at *
  generalize (laneAccDigestFC X.params inp.U).main.next m = m₁ at *
  have hU' := laneAccScaleFC_sound (r := r) _ _ h3
  refine ⟨hdig, fun h1 => ?_, fun h0 hL => ?_⟩
  · rw [hU', Lin.eval_sub, Lin.eval_ofConst, h1, sub_self, laneAccScale_zero]
  · have he1 : (Lin.ofConst 1 - zf).eval env = 1 := by
      rw [Lin.eval_sub, Lin.eval_ofConst, h0, sub_zero]
    rw [hU', he1, laneAccScale_one]
    exact S.sampledVerifierFC_sound X aux (Lin.ofConst 1 - zf) inp.stmt dig inp.π ht m₁ env h2 hdig
      (by rw [he1]; exact one_ne_zero_Q) hL

set_option maxHeartbeats 1600000 in
theorem transition (aux : S.Advice (Lin Q)) (k : ℕ) (hk : 2 ^ k + 1 < Q)
    (hX : X.sponge = Duplex.v1) (ht : 1 ≤ t) (hL : X.L = 2 ^ k) (inp : LaneFInput X) (m : ℕ)
    (env : Env Q) (h : (S.fPrimeFC X aux k hk inp).Spec m env) (ω : Fin X.ww → Fin Q)
    (hω : X.valid (inp.eval env ω).zi ω)
    (hF : X.F (inp.eval env ω).zi ω = fun j => (inp.zNext j).eval env) :
    (S.scheme X (S.readAdvice aux env)).Transition (inp.eval env ω)
        (((S.fPrimeFC X aux k hk inp).main.output m).eval env) ∧
      (fun j => (inp.sIn j).eval env) = X.stateHash (inp.eval env ω).prior ∧
      (fun j => (inp.sOut j).eval env) =
        (((S.fPrimeFC X aux k hk inp).main.output m).eval env).x ∧
      (inp.eval env ω).iteration + 1 < Q := by
  unfold fPrimeFC at h ⊢
  obtain ⟨hA, hB, hC⟩ := h
  obtain ⟨hz, hrng⟩ := iterGuardFC_sound k hk inp.iter hA
  simp only [FormalCircuit.andThen_output]
  generalize (iterGuardFC k hk inp.iter).main.output m = zf at *
  generalize (iterGuardFC k hk inp.iter).main.next m = m₁ at *
  have hsucc : (inp.iter.eval env).val + 1 < Q := by
    have := Nat.one_le_two_pow (n := k)
    by_cases hi0 : inp.iter.eval env = 0
    · rw [hi0, Fin.val_zero]
      omega
    · have := hrng hi0
      omega
  obtain ⟨hdig, hbase, hstep⟩ := S.foldStepFC_sound X aux ht inp zf hB
  generalize (S.foldStepFC X aux inp zf).main.output m₁ = f at *
  generalize (S.foldStepFC X aux inp zf).main.next m₁ = m₂ at *
  obtain ⟨hsIn, hzz, hxu, hxo, hsOut, hzN, hUN⟩ :=
    laneHashesFC_sound X hX inp zf f.1 f.2 hsucc hdig hC
  generalize (laneHashesFC X inp zf f.1 f.2).main.output m₂ = o at *
  obtain ⟨oz, oU, ox⟩ := o
  simp only at hzN hUN
  subst hzN hUN
  refine ⟨⟨hω, hF.symm, hxo, ?_⟩, hsIn, hsOut, hsucc⟩
  by_cases hi0 : inp.iter.eval env = 0
  · rw [ite_eq_left hi0] at hz
    exact Or.inl ⟨by show (inp.iter.eval env).val = 0; rw [hi0]; rfl,
      hzz (by rw [hz]; exact one_ne_zero_Q), hbase hz⟩
  · rw [ite_eq_right hi0] at hz
    have hidx : (inp.stmt.index.eval env).val = (inp.iter.eval env).val - 1 := by
      show ((inp.iter - Lin.ofConst 1).eval env).val = _
      rw [Lin.eval_sub, Lin.eval_ofConst, val_sub_one_Q hi0]
    have hver := hstep hz (by rw [hidx, hL]; exact hrng hi0)
    rw [inp.stmt_eval env hi0] at hver
    refine Or.inr ⟨Nat.pos_of_ne_zero fun h => hi0 (Fin.ext h), ?_,
      hver⟩
    exact hxu (by rw [Lin.eval_sub, Lin.eval_ofConst, hz, sub_zero]; exact one_ne_zero_Q)

end SamplerContract
end ProtogaLattice.Exec.Circuit
