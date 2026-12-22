import ProtogaLattice.Proofs.FPrime.SamplerDependencies

/-! # Completeness of the augmented circuit with per-request sampler advice -/

namespace ProtogaLattice.Exec.Circuit.SamplerContract

open ProtogaLattice.Exec.IVC ProtogaLattice.Relations
local notation "Q" => Params.v1Modulus

variable (S : SamplerContract) {r M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t : ℕ}
  (X : LaneIVC Q r 64 M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t) (a : S.Advice (Lin Q))

def HonestRequests (offset : ℕ) (outs : List (List (Fin Q))) (advice : S.Advice (Fin Q)) : Prop :=
  ∀ i : Fin 4, S.honest (drawBytes (outs.getD (offset + i.val) [])) (advice i)

theorem read_agree {m : ℕ} (ha : S.AuxBelow a m) {e e' : Env Q}
    (he : ∀ j < m, e j = e' j) : S.readAdvice a e = S.readAdvice a e' :=
  funext₂ fun i j => ha i j _ _ he

set_option maxRecDepth 20000 in
set_option maxHeartbeats 1000000 in
theorem transcript_pre
    {x : LLaneStatement Q 64 κ ℓ₀ ℓ₁ s ℓ₂ t X.dk.cs.w}
    {dig : List (Lin Q)}
    {π : LStackProof Q 64 ℓ₀ ℓ₁ (mergedKh X.b X.dk.cs.degree) (mergedKh X.b X.dk.cs.degree) (s + 2) t}
    {m : ℕ} (ha : S.AuxBelow a m) (hx : x.DependsBelow m)
    (hd : ∀ f ∈ dig, f.DependsBelow m) (hπ : π.DependsBelow m) (env : Env Q)
    (hdig : dig.map (·.eval env) = laneAccDigest r X.params (laneAccEval r x.acc env))
    (hon : S.HonestRequests (4 + (ℓ₀ + ℓ₁)) (S.requests X (S.readAdvice a env) (x.eval r env) (π.eval r env))
      (S.readAdvice a env)) :
    (S.sampledTranscriptFC X a x dig π).Pre m env := by
  let kh := mergedKh X.b X.dk.cs.degree
  let tag := Duplex.tag (q := Q) domainLabel X.params
    (boundedStackStepPattern S.auxWidth 64 κ ℓ₀ ℓ₁ kh kh (s + 2) ℓ₂ t X.dk.cs.w)
  have h := opsFC_assumptions _ _ m (init_depends tag m) (S.absorbs_depend X a ha hx hd hπ)
  unfold sampledTranscriptFC
  dsimp only
  refine FormalCircuit.andThen_pre_of h.1 (opsFC_noPre _ _ _ _) fun E ho hag => ?_
  have hdig' : dig.map (·.eval E) = laneAccDigest r X.params (laneAccEval r x.acc E) := by
    rw [List.map_congr_left fun f hf => hd f hf _ _ hag, hdig, laneAccEval_agree r hx.2.2.1 hag]
  have hops := opsFC_sound _ _ _ E ho
  rw [S.map_boundedStackOps, S.read_agree a ha hag, map_laneStmtForms r modulus_le_pow64 x _ E
      (fun b => Duplex.bytesOfElems (laneAccDigest r X.params b)) (by rw [hdig']),
    map_stackMsgForms r modulus_le_pow64 π E, map_stackValueForms r modulus_le_pow64 π E,
    map_stackClaimForms r modulus_le_pow64 π E, map_stackFForms r modulus_le_pow64 π E,
    evalState_init, LLaneStatement.eval_agree r hx hag, LStackProof.eval_agree r hπ hag] at hops
  have hout := congrArg Prod.fst hops
  dsimp only at hout
  have hdout := h.2
  clear h ho hops
  have hn := FormalCircuit.le_next (opsFC (RoK.Duplex.init (rootForms tag))
    (boundedStackOps a (laneStmtForms x dig) (stackMsgForms π) (stackValueForms π) (stackClaimForms π)
      (vecForms π.F) ℓ₀ (ℓ₀ + ℓ₁) ℓ₂)) m
  unfold tag kh at hn hdout
  generalize (opsFC (q := Q) _ _).main.output m = o at *
  generalize (opsFC (q := Q) _ _).main.next m = n at *
  have hy := fun k => getD_lists_depends hdout.1 k
  have hpre : ∀ i : Fin 4, ∀ k, k = 4 + (ℓ₀ + ℓ₁) + i.val →
      ∀ n' (e : Env Q), (∀ j < n, e j = E j) → (S.gadget (o.1.getD k []) (a i)).Pre n' e := by
    intro i k hk n' e he
    apply S.pre
    rw [List.map_congr_left fun f hf => hy k f hf _ _ he, getD_map_lists, hout, hk]
    have hea : (fun j => (a i j).eval e) = S.readAdvice a env i :=
      funext fun j => ha i j _ _ (agree_trans (agree_le he hn) hag)
    rw [hea]
    exact hon i
  have hg : ∀ i : Fin 4, ∀ k n', n ≤ n' → (S.gadget (o.1.getD k []) (a i)).Assumptions n' :=
    fun i k n' hl => (S.dependencies _ _ _ (fun f hf => (hy k f hf).mono hl)
      (ha.mono (hn.trans hl) i)).1
  refine FormalCircuit.andThen_pre_of (hg 0 _ _ le_rfl)
    (hpre 0 _ (by simp) _ _ (fun _ _ => rfl)) fun e₁ _ h₁ => ?_
  refine FormalCircuit.andThen_pre_of (hg 1 _ _ (by le_nexts))
    (hpre 1 _ (by simp; omega) _ _ h₁) fun e₂ _ h₂ => ?_
  have he₂ := agree_trans (agree_le h₂ (by le_nexts)) h₁
  refine FormalCircuit.andThen_pre_of (hg 2 _ _ (by le_nexts))
    (hpre 2 _ (by simp; omega) _ _ he₂) fun e₃ _ h₃ => ?_
  exact hpre 3 _ (by simp; omega) _ _ (agree_trans (agree_le h₃ (by le_nexts)) he₂)

variable [Fact (NonSquare Q r)]

set_option maxRecDepth 20000 in
set_option maxHeartbeats 1000000 in
theorem verifier_pre (ht : 1 ≤ t) {e : Lin Q}
    {x : LLaneStatement Q 64 κ ℓ₀ ℓ₁ s ℓ₂ t X.dk.cs.w} {dig : List (Lin Q)}
    {π : LStackProof Q 64 ℓ₀ ℓ₁ (mergedKh X.b X.dk.cs.degree) (mergedKh X.b X.dk.cs.degree) (s + 2) t}
    {m : ℕ} (had : S.AuxBelow a m)
    (hx : x.DependsBelow m) (hdigD : ∀ f ∈ dig, f.DependsBelow m) (hπ : π.DependsBelow m)
    (hen : e.DependsBelow m) (env : Env Q)
    (hdig : dig.map (·.eval env) = laneAccDigest r X.params (laneAccEval r x.acc env))
    (hon : S.HonestRequests (4 + (ℓ₀ + ℓ₁)) (S.requests X (S.readAdvice a env) (x.eval r env) (π.eval r env))
      (S.readAdvice a env))
    (hacc : e.eval env = 0 ∨ ∃ out,
      S.verify X (S.readAdvice a env) (x.eval r env) (π.eval r env) = some out) :
    (S.sampledVerifierFC X a e x dig π).Pre m env := by
  have hms := LStackProof.msgs_depends hπ
  have htA := S.transcript_depends X a had hx hdigD hπ
  have hm₁ := (S.sampledTranscriptFC X a x dig π).le_next m
  unfold sampledVerifierFC
  refine FormalCircuit.andThen_pre_of htA.1
    (S.transcript_pre X a had hx hdigD hπ env hdig hon) fun E hs hb => ?_
  have hdigE : dig.map (·.eval E) = laneAccDigest r X.params (laneAccEval r x.acc E) := by
    rw [List.map_congr_left fun f hf => hdigD f hf _ _ hb, hdig, laneAccEval_agree r hx.2.2.1 hb]
  have hc := S.sampledTranscriptFC_sound X a x dig π m E hs hdigE
  refine ⟨?_, (laneFoldFC_noPre (v1_twoN_lt le_rfl) _ _ _ _ _ _ _ _ _ _ _ _ _ _) _ _⟩
  generalize (S.sampledTranscriptFC X a x dig π).main.output m = ch at hc htA ⊢
  generalize (S.sampledTranscriptFC X a x dig π).main.next m = m₁ at hm₁ htA ⊢
  have hacc' : e.eval E = 0 ∨ laneHolds X.idx X.bits X.b X.dk.cs (fun i => (x.state i).eval E)
      (laneAccEval r x.acc E) (fun j => (ch.α j).eval E) (fun j => (ch.βlo j).eval E)
      (ch.γ.eval E) (fun j => (ch.ρ j).eval E) (fun j => (ch.lam j).eval E)
      (fun i => (π.msgs i).map (·.eval E)) (fun k => (π.v1 k).eval E)
      (fun k => (π.v0 k).eval E) (fun c => (π.Y1 c).eval E) (fun c => (π.Y0 c).eval E) =
        true := by
    rcases hacc with h0 | ⟨out, hout⟩
    · exact Or.inl ((hen _ _ hb).trans h0)
    · unfold verify at hout
      dsimp only at hout
      split at hout
      swap
      · contradiction
      rename_i accepted
      have hmh := accepted.2
      rw [← LLaneStatement.eval_agree r hx hb, ← LStackProof.eval_agree r hπ hb,
        ← S.read_agree a had hb, ← hc,
        show (π.eval r E).msgs = fun i => (π.msgs i).map (·.eval E) from
          funext fun i => (LStackProof.map_msgs r π E i).symm] at hmh
      exact Or.inr hmh
  obtain ⟨_, _, ha, hfr, hst⟩ := hx
  obtain ⟨_, _, hv1, hv0, hY1, hY0, hF⟩ := hπ
  obtain ⟨hα, hβlo, hγ, hρ, hlam, _⟩ := htA.2
  exact laneCheckFC_pre r (v1_twoN_lt le_rfl) X.idx X.bits ht X.b X.dk.cs (fun i => (hst i).mono hm₁) (ha.mono hm₁) hα
    hβlo hγ hρ hlam (fun i a ha => (hms i a ha).mono hm₁) (fun k => (hv1 k).mono hm₁)
    (fun k => (hv0 k).mono hm₁) (fun c => (hY1 c).mono hm₁) (fun c => (hY0 c).mono hm₁)
    (hen.mono hm₁) E hacc'

def HonestInput (inp : LaneFInput X) (env : Env Q) : Prop :=
  S.HonestRequests (4 + (ℓ₀ + ℓ₁)) (S.requests X (S.readAdvice a env) (inp.stmt.eval r env) (inp.π.eval r env))
    (S.readAdvice a env)

set_option maxRecDepth 20000 in
theorem fold_pre (ht : 1 ≤ t) {inp : LaneFInput X} {zf : Lin Q} {m : ℕ}
    (ha : S.AuxBelow a m) (hinp : inp.DependsBelow m) (hzfD : zf.DependsBelow m) (env : Env Q)
    (hon : S.HonestInput X a inp env)
    (hcase : zf.eval env = 1 ∨ ∃ o, S.verify X (S.readAdvice a env)
      (inp.stmt.eval r env) (inp.π.eval r env) = some o) :
    (S.foldStepFC X a inp zf).Pre m env := by
  have hA := (S.fold_depends X a ha hinp hzfD).1
  have hxD := LaneFInput.stmt_depends hinp
  have hπD := hinp.2.2.2.2.2.2.2.2.1
  obtain ⟨-, hdD⟩ := laneAccDigestFC_assumptions X.params hinp.2.2.2.2.2.1
  unfold foldStepFC at hA ⊢
  refine FormalCircuit.andThen_pre_of hA.1 (laneAccDigestFC_noPre X.params _ m env)
    fun E₁ hs₁ hag₁ => ?_
  have hA₁ := hA.2
  have hdig := laneAccDigestFC_sound X.params r inp.U m E₁ hs₁
  have hm₁ := (laneAccDigestFC X.params inp.U).le_next m
  clear hA hs₁
  generalize (laneAccDigestFC X.params inp.U).main.output m = dig at *
  generalize (laneAccDigestFC X.params inp.U).main.next m = m₁ at *
  refine FormalCircuit.andThen_pre_of hA₁.1 (S.verifier_pre X a ht (ha.mono hm₁)
    (LaneFInput.stmt_depends (hinp.mono hm₁)) hdD (hπD.mono hm₁)
    ((Lin.dependsBelow_ofConst _ _).sub (hzfD.mono hm₁)) E₁ hdig ?_ ?_) fun E₂ _ _ => ?_
  · rw [S.read_agree a ha hag₁, LLaneStatement.eval_agree r hxD hag₁, LStackProof.eval_agree r hπD hag₁]
    exact hon
  · rw [Lin.eval_sub, Lin.eval_ofConst, hzfD _ _ hag₁, LLaneStatement.eval_agree r hxD hag₁,
      LStackProof.eval_agree r hπD hag₁, S.read_agree a ha hag₁]
    rcases hcase with h1 | h
    · exact Or.inl (by rw [h1, sub_self])
    · exact Or.inr h
  · exact laneAccScaleFC_noPre _ _ _ _

set_option maxRecDepth 20000 in
set_option maxHeartbeats 1600000 in
theorem fPrime_pre (k : ℕ) (hk : 2 ^ k + 1 < Q) (hX : X.sponge = Duplex.v1)
    (ht : 1 ≤ t) (hL : X.L = 2 ^ k) {inp : LaneFInput X} {m : ℕ}
    (ha : S.AuxBelow a m) (hinp : inp.DependsBelow m) (env : Env Q) (out : Protocols.IVC.Output X.types)
    (ω : Fin X.ww → Fin Q) (hon : S.HonestInput X a inp env)
    (htr : (S.scheme X (S.readAdvice a env)).Transition (inp.eval env ω) out)
    (hzN : (fun j => (inp.zNext j).eval env) = out.zNext)
    (hsIn : (fun j => (inp.sIn j).eval env) = X.stateHash (inp.eval env ω).prior)
    (hsOut : (fun j => (inp.sOut j).eval env) = out.x) :
    (S.fPrimeFC X a k hk inp).Pre m env := by
  obtain ⟨-, -, hxx, hcase⟩ := htr
  have hver : inp.iter.eval env ≠ 0 →
      S.verify X (S.readAdvice a env) (inp.stmt.eval r env) (inp.π.eval r env) =
        some out.runningNext := fun hi0 => by
    rcases hcase with ⟨h0, -⟩ | ⟨-, -, hv⟩
    · exact absurd (Fin.ext h0) hi0
    · rw [inp.stmt_eval env hi0]
      exact hv
  have hrange : inp.iter.eval env ≠ 0 → (inp.iter.eval env).val - 1 < 2 ^ k := fun hi0 => by
    have hv := hver hi0
    unfold verify at hv
    dsimp only at hv
    split at hv
    · rename_i ok
      have h := ok.1
      rw [inp.stmt_eval env hi0, hL] at h
      exact h
    · contradiction
  have hsucc : (inp.iter.eval env).val + 1 < Q := by
    have := Nat.one_le_two_pow (n := k)
    by_cases hi0 : inp.iter.eval env = 0
    · rw [hi0, Fin.val_zero]
      omega
    · have := hrange hi0
      omega
  have hA := (S.fPrime_depends X a k hk ha hinp).1
  have hinp' := hinp
  obtain ⟨hkeyD, hitD, hz0D, hziD, hznD, -, -, hxuD, hπD, hsID, hsOD⟩ := hinp
  have hxD := LaneFInput.stmt_depends hinp'
  unfold fPrimeFC at hA ⊢
  simp only [FormalCircuit.andThen_assumptions] at hA
  refine FormalCircuit.andThen_pre_of hA.1 (iterGuardFC_pre k hk hitD env hrange)
    fun E₁ hs₁ hag₁ => ?_
  obtain ⟨hz₁, -⟩ := iterGuardFC_sound k hk inp.iter hs₁
  rw [hitD _ _ hag₁] at hz₁
  have hgD := (iterGuardFC_assumptions k hk hitD).2
  have hm₁ := (iterGuardFC k hk inp.iter).le_next m
  clear hs₁
  generalize (iterGuardFC k hk inp.iter).main.output m = zf at *
  generalize (iterGuardFC k hk inp.iter).main.next m = m₁ at *
  refine FormalCircuit.andThen_pre_of hA.2.1 (S.fold_pre X a ht (ha.mono hm₁)
    (hinp'.mono hm₁) hgD E₁ ?_ ?_) fun E₂ hs₂ hag₂ => ?_
  · unfold HonestInput
    rw [S.read_agree a ha hag₁, LLaneStatement.eval_agree r hxD hag₁, LStackProof.eval_agree r hπD hag₁]
    exact hon
  · by_cases hi0 : inp.iter.eval env = 0
    · exact Or.inl (by rw [hz₁, ite_eq_left hi0])
    · exact Or.inr ⟨_, by
        rw [LLaneStatement.eval_agree r hxD hag₁, LStackProof.eval_agree r hπD hag₁, S.read_agree a ha hag₁]
        exact hver hi0⟩
  have hE₂ : ∀ i < m, E₂ i = env i := agree_trans (agree_le hag₂ hm₁) hag₁
  have hzf₂ : zf.eval E₂ = if inp.iter.eval env = 0 then 1 else 0 := (hgD _ _ hag₂).trans hz₁
  obtain ⟨hdig, hbase, hstep⟩ := S.foldStepFC_sound X a ht inp zf hs₂
  obtain ⟨-, hfd, hfU⟩ := S.fold_depends X a (ha.mono hm₁) (hinp'.mono hm₁) hgD
  have hA₂ := hA.2.2
  have hm₂ := (S.foldStepFC X a inp zf).le_next m₁
  clear hs₂ hA
  generalize (S.foldStepFC X a inp zf).main.output m₁ = f at *
  generalize (S.foldStepFC X a inp zf).main.next m₁ = m₂ at *
  have hU' : laneAccEval r f.2 E₂ = out.runningNext := by
    by_cases hi0 : inp.iter.eval env = 0
    · rw [hbase (by rw [hzf₂, ite_eq_left hi0])]
      rcases hcase with ⟨-, -, hdef⟩ | ⟨hpos, -⟩
      · exact hdef.symm
      · exact absurd hpos (by show ¬ 0 < (inp.iter.eval env).val; rw [hi0]; exact lt_irrefl 0)
    · have hidx : (inp.stmt.index.eval E₂).val < X.L := by
        show ((inp.iter - Lin.ofConst 1).eval E₂).val < X.L
        rw [Lin.eval_sub, Lin.eval_ofConst, hitD _ _ hE₂, val_sub_one_Q hi0, hL]
        exact hrange hi0
      have hv := hstep (by rw [hzf₂, ite_eq_right hi0]) hidx
      rw [LLaneStatement.eval_agree r hxD hE₂, LStackProof.eval_agree r hπD hE₂, S.read_agree a ha hE₂, hver hi0] at hv
      exact (Option.some.inj hv).symm
  have hout : (S.scheme X (S.readAdvice a env)).hash ((inp.eval env ω).next out) = X.stateHash ((inp.eval env ω).next out) :=
    rfl
  have hprior : (inp.eval env ω).prior = inp.prior env := rfl
  refine laneHashesFC_pre X hX (hinp'.mono (by omega)) (hgD.mono (by omega)) hfd hfU E₂
    (by rw [hitD _ _ hE₂]; exact hsucc) hdig
    (fun h1 j => ?_) (fun h0 j => ?_) (fun j => ?_) (fun j => ?_)
  · rw [hziD j _ _ hE₂, hz0D j _ _ hE₂]
    rcases hcase with ⟨-, hzz, -⟩ | ⟨hpos, -⟩
    · exact congrFun hzz j
    · rw [hzf₂] at h1
      have hi0 : inp.iter.eval env = 0 := by
        by_contra hne
        exact h1 (ite_eq_right hne)
      exact absurd hpos (by show ¬ 0 < (inp.iter.eval env).val; rw [hi0]; exact lt_irrefl 0)
  · rw [hxuD _ _ _ hE₂, LaneFInput.prior_agree hinp' hE₂]
    rcases hcase with ⟨h00, -⟩ | ⟨-, hprev, -⟩
    · rw [Lin.eval_sub, Lin.eval_ofConst, hzf₂, ite_eq_left (Fin.ext h00), sub_self] at h0
      exact absurd rfl h0
    · have hprev' : (fun j => (inp.xu (Fin.natAdd X.dk.cs.w j)).eval env) =
          X.stateHash (inp.prior env) := by
        rw [← hprior]
        exact hprev
      exact congrFun hprev' j
  · rw [hsID j _ _ hE₂, LaneFInput.prior_agree hinp' hE₂, ← hprior]
    exact congrFun hsIn j
  · rw [hsOD j _ _ hE₂, congrFun hsOut j, hxx, hout]
    simp only [fun j => hkeyD j _ _ hE₂, hitD _ _ hE₂, fun j => hz0D j _ _ hE₂,
      fun j => hznD j _ _ hE₂, hU', hzN]
    rfl

end ProtogaLattice.Exec.Circuit.SamplerContract
