import ProtogaLattice.Proofs.FPrime.Key28Circuit

/-! # Column dependencies for a supplied sampler -/

namespace ProtogaLattice.Exec.Circuit.SamplerContract

open ProtogaLattice.Exec.IVC ProtogaLattice.Relations
local notation "Q" => Params.v1Modulus

variable (S : SamplerContract) {r M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t : ℕ}
  (X : LaneIVC Q r 64 M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t)

def AuxBelow (a : S.Advice (Lin Q)) (m : ℕ) := ∀ i j, (a i j).DependsBelow m

theorem AuxBelow.mono {S : SamplerContract} {a : S.Advice (Lin Q)} {m n : ℕ}
    (ha : S.AuxBelow a m) (le : m ≤ n) : S.AuxBelow a n :=
  fun i j => (ha i j).mono le

variable (a : S.Advice (Lin Q))

set_option maxRecDepth 20000 in
theorem boundedStackOps_depend {stmt msgs : List (List (Lin Q))} {values claims F : List (Lin Q)}
    {lo rounds last m : ℕ} (ha : S.AuxBelow a m)
    (hs : ∀ l ∈ stmt, ∀ x ∈ l, x.DependsBelow m)
    (hm : ∀ l ∈ msgs, ∀ x ∈ l, x.DependsBelow m) (hv : ∀ x ∈ values, x.DependsBelow m)
    (hc : ∀ x ∈ claims, x.DependsBelow m) (hF : ∀ x ∈ F, x.DependsBelow m) :
    OpsDepend (boundedStackOps a stmt msgs values claims F lo rounds last) m := by
  unfold boundedStackOps
  split
  · exact stackOps_depend hs hm hv hc hF
  intro xs hxs x hx
  have old := stackOps_depend (ℓ₀ := lo) (ℓ := rounds) (ℓ₂ := last) hs hm hv hc hF
  simp only [List.mem_append, List.mem_cons, List.not_mem_nil, or_false] at hxs
  rcases hxs with h | h
  · exact old xs (List.mem_append_left _ (by simpa only [List.mem_append, List.mem_cons,
      List.not_mem_nil, or_false] using h)) x hx
  rcases h with h | h | h | h | h | h | h | h | h | h | h <;> cases h
  · exact hv x hx
  · exact hc x hx
  · obtain ⟨j, rfl⟩ := List.mem_ofFn.mp hx
    exact ha 0 j
  · obtain ⟨j, rfl⟩ := List.mem_ofFn.mp hx
    exact ha 1 j
  · exact hF x hx
  · obtain ⟨j, rfl⟩ := List.mem_ofFn.mp hx
    exact ha 2 j

set_option maxRecDepth 20000 in
theorem absorbs_depend
    {x : LLaneStatement Q 64 κ ℓ₀ ℓ₁ s ℓ₂ t X.dk.cs.w}
    {dig : List (Lin Q)}
    {π : LStackProof Q 64 ℓ₀ ℓ₁ (mergedKh X.b X.dk.cs.degree) (mergedKh X.b X.dk.cs.degree) (s + 2) t}
    {m : ℕ} (ha : S.AuxBelow a m) (hx : x.DependsBelow m)
    (hdig : ∀ f ∈ dig, f.DependsBelow m) (hπ : π.DependsBelow m) :
    OpsDepend (boundedStackOps a (laneStmtForms x dig) (stackMsgForms π) (stackValueForms π)
      (stackClaimForms π) (vecForms π.F) ℓ₀ (ℓ₀ + ℓ₁) ℓ₂) m := by
  obtain ⟨hpp, hidx, _, hfr, hst⟩ := hx
  obtain ⟨hlo, hhi, hv1, hv0, hY1, hY0, hF⟩ := hπ
  refine S.boundedStackOps_depend a ha (fun l hl f hf => ?_) (fun l hl f hf => ?_) (fun f hf => ?_)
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

set_option maxRecDepth 20000 in
theorem transcript_depends
    {x : LLaneStatement Q 64 κ ℓ₀ ℓ₁ s ℓ₂ t X.dk.cs.w}
    {dig : List (Lin Q)}
    {π : LStackProof Q 64 ℓ₀ ℓ₁ (mergedKh X.b X.dk.cs.degree) (mergedKh X.b X.dk.cs.degree) (s + 2) t}
    {m : ℕ} (ha : S.AuxBelow a m) (hx : x.DependsBelow m)
    (hdig : ∀ f ∈ dig, f.DependsBelow m) (hπ : π.DependsBelow m) :
    (S.sampledTranscriptFC X a x dig π).Assumptions m ∧
      ((S.sampledTranscriptFC X a x dig π).main.output m).DependsBelow
        ((S.sampledTranscriptFC X a x dig π).main.next m) := by
  have hops := S.absorbs_depend X a ha hx hdig hπ
  unfold sampledTranscriptFC
  refine FormalCircuit.andThen_assume (D₁ := fun o k => OutDepends o k)
    (opsFC_assumptions _ _ m (init_depends _ m) hops) fun o m₂ hm₂ ho => ?_
  have hy : ∀ k k', m₂ ≤ k' → ∀ y ∈ o.1.getD k [], y.DependsBelow k' := fun k k' hk y hy =>
    (getD_lists_depends ho.1 k y hy).mono hk
  refine FormalCircuit.andThen_assume (D₁ := fun σ k => RLin.DependsBelow σ k)
    (S.dependencies _ (a 0) m₂ (hy _ m₂ le_rfl) (ha.mono (by omega) 0)) fun σ m₃ hm₃ hσ => ?_
  refine FormalCircuit.andThen_assume
    (D₁ := fun δ k => RLin.DependsBelow δ k ∧ RLin.DependsBelow σ k)
    ⟨(S.dependencies _ (a 1) m₃ (hy _ m₃ hm₃) (ha.mono (by omega) 1)).1, (S.dependencies _ (a 1) m₃ (hy _ m₃ hm₃) (ha.mono (by omega) 1)).2,
      hσ.mono (FormalCircuit.le_next _ m₃)⟩ fun δ m₄ hm₄ hδ => ?_
  refine FormalCircuit.andThen_assume
    (D₁ := fun αF k => RLin.DependsBelow αF k ∧ RLin.DependsBelow δ k ∧ RLin.DependsBelow σ k)
    ⟨(S.dependencies _ (a 2) m₄ (hy _ m₄ (by omega)) (ha.mono (by omega) 2)).1,
      (S.dependencies _ (a 2) m₄ (hy _ m₄ (by omega)) (ha.mono (by omega) 2)).2,
      hδ.1.mono (FormalCircuit.le_next _ m₄), hδ.2.mono (FormalCircuit.le_next _ m₄)⟩
    fun αF m₅ hm₅ hαF => ?_
  obtain ⟨ha, hc⟩ := S.dependencies _ (a 3) m₅ (hy (7 + (ℓ₀ + ℓ₁)) m₅ (by omega)) (ha.mono (by omega) 3)
  have hle := FormalCircuit.le_next (S.gadget (o.1.getD (7 + (ℓ₀ + ℓ₁)) []) (a 3)) m₅
  rw [FormalCircuit.mapOut_next, FormalCircuit.mapOut_output]
  refine ⟨ha, fun i => pairL_depends (hy 0 _ (by omega)) i,
    fun i => pairL_depends (hy 1 _ (by omega)) i, pairL_depends (hy 2 _ (by omega)) 0,
    fun i => pairL_depends (hy _ _ (by omega)) 0, fun i => pairL_depends (hy _ _ (by omega)) i,
    hαF.2.2.mono hle, hαF.2.1.mono hle, hαF.1.mono hle, hc⟩

variable [Fact (NonSquare Q r)]

set_option maxRecDepth 20000 in
theorem verifier_depends {e : Lin Q}
    {x : LLaneStatement Q 64 κ ℓ₀ ℓ₁ s ℓ₂ t X.dk.cs.w} {dig : List (Lin Q)}
    {π : LStackProof Q 64 ℓ₀ ℓ₁ (mergedKh X.b X.dk.cs.degree) (mergedKh X.b X.dk.cs.degree) (s + 2) t}
    {m : ℕ} (had : S.AuxBelow a m)
    (hx : x.DependsBelow m) (hdig : ∀ f ∈ dig, f.DependsBelow m) (hπ : π.DependsBelow m)
    (hen : e.DependsBelow m) :
    (S.sampledVerifierFC X a e x dig π).Assumptions m ∧
      LaneAccDepends ((S.sampledVerifierFC X a e x dig π).main.output m)
        ((S.sampledVerifierFC X a e x dig π).main.next m) := by
  have hms := LStackProof.msgs_depends hπ
  have htr := S.transcript_depends X a had hx hdig hπ
  obtain ⟨_, _, ha, hfr, hst⟩ := hx
  obtain ⟨_, _, hv1, hv0, hY1, hY0, hF⟩ := hπ
  unfold sampledVerifierFC
  refine FormalCircuit.andThen_assume (D₂ := fun o k => LaneAccDepends o k)
    (D₁ := fun ch k => LStackChallenges.DependsBelow ch k) htr fun ch m₁ hm₁ hch => ?_
  obtain ⟨hα, hβlo, hγ, hρ, hlam, hσ, hδ, hαF, hc⟩ := hch
  have hck := laneCheckFC_assumptions r (v1_twoN_lt le_rfl) X.idx X.bits X.b X.dk.cs (fun i => (hst i).mono hm₁)
    (ha.mono hm₁) hα hβlo hγ hρ hlam (fun i a h => (hms i a h).mono hm₁)
    (fun k => (hv1 k).mono hm₁) (fun k => (hv0 k).mono hm₁) (fun c => (hY1 c).mono hm₁)
    (fun c => (hY0 c).mono hm₁) (hen.mono hm₁)
  refine FormalCircuit.andThen_assume (D₂ := fun o k => LaneAccDepends o k)
    (D₁ := fun (μK : ELin Q × (Fin s → Fin 64 → ELin Q)) k =>
      μK.1.DependsBelow k ∧ (∀ l j, (μK.2 l j).DependsBelow k) ∧ m₁ ≤ k)
    ⟨hck.1, hck.2.1, hck.2.2, FormalCircuit.le_next _ _⟩ fun μK m₂ _ hμK => ?_
  obtain ⟨hμ, hK, hle⟩ := hμK
  obtain ⟨hcm, -, -, -, -, -, -, -, hu⟩ := ha
  exact laneFoldFC_assumptions (v1_twoN_lt le_rfl) (fun i => (hcm i).mono (by omega))
    (fun i => (hfr i).mono (by omega)) (hu.mono (by omega)) (fun c => (hY0 c).mono (by omega))
    (fun c => (hY1 c).mono (by omega)) (hσ.mono hle) (hδ.mono hle) (hαF.mono hle) (hc.mono hle)
    (fun i => (hF i).mono (by omega)) (fun j => (hρ j).mono hle) (fun j => (hlam j).mono hle) hμ
    hK

set_option maxRecDepth 20000 in
theorem fold_depends {inp : LaneFInput X} {zf : Lin Q} {m : ℕ}
    (had : S.AuxBelow a m) (h : inp.DependsBelow m) (hzf : zf.DependsBelow m) :
    (S.foldStepFC X a inp zf).Assumptions m ∧
      (∀ f ∈ ((S.foldStepFC X a inp zf).main.output m).1,
        f.DependsBelow ((S.foldStepFC X a inp zf).main.next m)) ∧
      LaneAccDepends ((S.foldStepFC X a inp zf).main.output m).2
        ((S.foldStepFC X a inp zf).main.next m) := by
  have he : ∀ n, m ≤ n → (Lin.ofConst 1 - zf).DependsBelow n :=
    fun n hn => (Lin.dependsBelow_ofConst _ _).sub (hzf.mono hn)
  obtain ⟨hdA, hdD⟩ := laneAccDigestFC_assumptions X.params h.2.2.2.2.2.1
  have hm₁ := (laneAccDigestFC X.params inp.U).le_next m
  obtain ⟨hvA, hvD⟩ := S.verifier_depends X a (had.mono hm₁)
    (LaneFInput.stmt_depends (h.mono hm₁)) hdD (h.2.2.2.2.2.2.2.2.1.mono hm₁) (he _ hm₁)
  obtain ⟨hsA, hsD⟩ := laneAccScaleFC_assumptions (he _ (by le_nexts)) hvD
  unfold foldStepFC
  refine ⟨⟨hdA, hvA, hsA⟩, ?_, ?_⟩
  · simp only [FormalCircuit.andThen_output, FormalCircuit.andThen_next,
      FormalCircuit.mapOut_output, FormalCircuit.mapOut_next]
    exact lists_depends_mono hdD (by le_nexts)
  · simp only [FormalCircuit.andThen_output, FormalCircuit.andThen_next,
      FormalCircuit.mapOut_output, FormalCircuit.mapOut_next]
    exact hsD

set_option maxRecDepth 20000 in
theorem fPrime_depends (k : ℕ) (hk : 2 ^ k + 1 < Q) {inp : LaneFInput X} {m : ℕ}
    (had : S.AuxBelow a m) (h : inp.DependsBelow m) :
    (S.fPrimeFC X a k hk inp).Assumptions m ∧
      ((S.fPrimeFC X a k hk inp).main.output m).DependsBelow
        ((S.fPrimeFC X a k hk inp).main.next m) := by
  obtain ⟨hgA, hgD⟩ := iterGuardFC_assumptions k hk h.2.1
  obtain ⟨hfA, hfd, hfU⟩ := S.fold_depends X a (had.mono (by le_nexts)) (h.mono (by le_nexts)) hgD
  obtain ⟨hhA, hhD⟩ := laneHashesFC_assumptions X (h.mono (by le_nexts))
    (hgD.mono (by le_nexts)) hfd hfU
  unfold fPrimeFC
  simp only [FormalCircuit.andThen_assumptions, FormalCircuit.andThen_output,
    FormalCircuit.andThen_next]
  exact ⟨⟨hgA, hfA, hhA⟩, hhD⟩

end ProtogaLattice.Exec.Circuit.SamplerContract
