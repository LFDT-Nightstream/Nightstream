import ProtogaLattice.Implementation.Circuits.Gadgets.CompactFPrime

/-!
# Witness completeness for the compact fold circuit
-/

namespace ProtogaLattice.Exec.Circuit.CompactLane

open FormalCircuit IVC
open Exec.CompactLane (Compact project lift)
open IVC.CompactLane (compactTypes compactScheme compactStateHash compactStateTag)
local notation "Q" => Params.v1Modulus
set_option maxHeartbeats 2000000
set_option maxRecDepth 20000

variable {r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t : ℕ} [Fact (NonSquare Q r)] [NeZero N]
variable {X : LaneIVC Q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t}
local notation "Acc" => Compact (RLin Q N) (ELin Q) κ ℓ₀ ℓ₁ s ℓ₂ t N
local notation "Native" => Compact (RqC Q N) (Fq2 Q r) κ ℓ₀ ℓ₁ s ℓ₂ t N

omit [Fact (NonSquare Q r)] [NeZero N] in
theorem statement_depends {inp : Input X} {m : ℕ} (h : inputDepends inp m) :
    (statement X inp).DependsBelow m :=
  ⟨h.1, h.2.1.sub (Lin.dependsBelow_ofConst _ _), h.2.2.2.2.2.1, h.2.2.2.2.2.2.1,
    h.2.2.2.2.2.2.2.1⟩

omit [Fact (NonSquare Q r)] [NeZero N] in
theorem inputDepends.mono {inp : Input X} {m m' : ℕ} (h : inputDepends inp m)
    (hm : m ≤ m') : inputDepends inp m' :=
  ⟨fun j => (h.1 j).mono hm, h.2.1.mono hm, fun j => (h.2.2.1 j).mono hm,
    fun j => (h.2.2.2.1 j).mono hm, fun j => (h.2.2.2.2.1 j).mono hm, LaneAccDepends.mono h.2.2.2.2.2.1 hm,
    fun i => (h.2.2.2.2.2.2.1 i).mono hm, fun j => (h.2.2.2.2.2.2.2.1 j).mono hm,
    h.2.2.2.2.2.2.2.2.1.mono hm, fun j => (h.2.2.2.2.2.2.2.2.2.1 j).mono hm,
    fun j => (h.2.2.2.2.2.2.2.2.2.2 j).mono hm⟩

omit [NeZero N] in
theorem evalCompact_agree (r : ℕ) {a : Acc} {m : ℕ} (h : DependsBelow a m) {E env : Env Q}
    (hag : ∀ i < m, E i = env i) : evalCompact r a E = evalCompact r a env := by
  obtain ⟨hc, hr, hl, hμ, hK, _, hβ, he, hu⟩ := h
  simp only [evalCompact, Compact.mk.injEq]
  exact ⟨funext fun i => rLin_eval_agree (hc i) hag, funext fun i => eLin_eval_agree r (hr i) hag,
    funext fun i => eLin_eval_agree r (hl i) hag, eLin_eval_agree r hμ hag,
    funext₂ fun i j => eLin_eval_agree r (hK i j) hag, funext fun i => rLin_eval_agree (hβ i) hag,
    rLin_eval_agree he hag, rLin_eval_agree hu hag⟩

omit [Fact (NonSquare Q r)] [NeZero N] in
theorem prior_agree {inp : Input X} {m : ℕ} (h : inputDepends inp m)
    {E env : Env Q} (hag : ∀ i < m, E i = env i) : prior X inp E = prior X inp env := by
  obtain ⟨hkey, hit, hz0, hzi, -, hU, -⟩ := h
  simp only [prior, fun j => hkey j _ _ hag, hit _ _ hag, fun j => hz0 j _ _ hag,
    fun j => hzi j _ _ hag, evalCompact_agree r hU hag]

variable (X)

omit [Fact (NonSquare Q r)] in
theorem selectedDigest_assumptions {en : Lin Q} {v : Acc} {m : ℕ}
    (he : en.DependsBelow m) (hv : DependsBelow v m) :
    (selectedDigest X en v).Assumptions m ∧ ∀ f ∈ (selectedDigest X en v).main.output m,
      f.DependsBelow ((selectedDigest X en v).main.next m) := by
  obtain ⟨ha, hd⟩ := compactDigestFC_assumptions X.params hv
  unfold selectedDigest
  have he' := he.mono ((compactDigestFC X.params v).le_next m)
  let ds := (compactDigestFC X.params v).main.output m
  let base := nativeDigest X.params (initial : Native)
  have H := forFC_assumptions (0 : Lin Q)
    (fun j : Fin 4 => selectCircuit en (ds.getD j 0) (Lin.ofConst (base.getD j 0)))
    (fun x m => Lin.DependsBelow x m) (fun _ _ _ hd hm => hd.mono hm) Lin.dependsBelow_zero
    (n := (compactDigestFC X.params v).main.next m)
    (fun j m' hm => ⟨⟨he'.mono hm, (Lin.getD_depends hd j).mono hm, Lin.dependsBelow_ofConst _ _⟩,
      Lin.dependsBelow_var (Nat.lt_succ_self m')⟩)
  refine ⟨⟨ha, H.1⟩, ?_⟩
  simp only [andThen_output, andThen_next, mapOut_next, mapOut_output, List.mem_ofFn, forall_exists_index]
  rintro _ i rfl
  exact H.2 i

omit [Fact (NonSquare Q r)] in
theorem selectedDigest_noPre (en : Lin Q) (v : Acc) : (selectedDigest X en v).NoPre := by
  unfold selectedDigest
  refine andThen_noPre (compactDigestFC_noPre _ _) (fun ds => ?_)
  let base := nativeDigest X.params (initial : Native)
  exact forFC_noPre (0 : Lin Q)
    (fun j : Fin 4 => selectCircuit en (ds.getD j 0) (Lin.ofConst (base.getD j 0)))
    fun _ _ _ => trivial

variable (hN : N ≤ 64) (ht : 0 < t) (k : ℕ) (hk : 2^k + 1 < Q)

theorem foldFC_assumptions {inp : Input X} {zf : Lin Q} {m : ℕ}
    (h : inputDepends inp m) (hzf : zf.DependsBelow m) :
    (foldFC X hN ht inp zf).Assumptions m ∧
      (∀ f ∈ ((foldFC X hN ht inp zf).main.output m).1,
        f.DependsBelow ((foldFC X hN ht inp zf).main.next m)) ∧
      DependsBelow ((foldFC X hN ht inp zf).main.output m).2
        ((foldFC X hN ht inp zf).main.next m) := by
  have he : ∀ n, m ≤ n → (Lin.ofConst 1 - zf).DependsBelow n :=
    fun n hn => (Lin.dependsBelow_ofConst _ _).sub (hzf.mono hn)
  obtain ⟨hdA, hdD⟩ := compactDigestFC_assumptions X.params h.2.2.2.2.2.1
  have hm₁ := (compactDigestFC X.params inp.U).le_next m
  obtain ⟨hvA, hvD⟩ := laneVerifierFC_assumptions .seventhPower r X.idx X.bits X.params X.b X.dk.cs hN
    (statement_depends (inputDepends.mono h hm₁)) hdD (h.2.2.2.2.2.2.2.2.1.mono hm₁) (he _ hm₁)
  obtain ⟨hpA, hpD⟩ := projectFC_assumptions (v1_twoN_lt hN) ht hvD
  unfold foldFC
  refine ⟨⟨hdA, hvA, hpA⟩, ?_, ?_⟩
  · simp only [FormalCircuit.andThen_output, FormalCircuit.andThen_next,
      FormalCircuit.mapOut_output, FormalCircuit.mapOut_next]
    exact lists_depends_mono hdD (by le_nexts)
  · simp only [FormalCircuit.andThen_output, FormalCircuit.andThen_next,
      FormalCircuit.mapOut_output, FormalCircuit.mapOut_next]
    exact hpD

omit [Fact (NonSquare Q r)] in
theorem hashesFC_assumptions {inp : Input X} {zf : Lin Q} {dig : List (Lin Q)}
    {U' : Acc} {m : ℕ} (h : inputDepends inp m)
    (hzf : zf.DependsBelow m) (hdig : ∀ f ∈ dig, f.DependsBelow m) (hU' : DependsBelow U' m) :
    (hashesFC X inp zf dig U').Assumptions m ∧
      outputDepends ((hashesFC X inp zf dig U').main.output m)
        ((hashesFC X inp zf dig U').main.next m) := by
  obtain ⟨hkey, hit, hz0, hzi, hzn, -, -, hxu, -, hsI, hsO⟩ := h
  have he : ∀ n, m ≤ n → (Lin.ofConst 1 - zf).DependsBelow n :=
    fun n hn => (Lin.dependsBelow_ofConst _ _).sub (hzf.mono hn)
  have hHash : ∀ n (i : Lin Q) (z : Fin X.zw → Lin Q) (d : List (Lin Q)), m ≤ n →
      i.DependsBelow n → (∀ j, (z j).DependsBelow n) → (∀ f ∈ d, f.DependsBelow n) →
      (hashFC (rootForms (compactStateTag X)) (stateForms inp.key i inp.z0 z d) X.dk.cs.w).Assumptions
        n ∧
      ∀ f ∈ (hashFC (rootForms (compactStateTag X)) (stateForms inp.key i inp.z0 z d)
          X.dk.cs.w).main.output n,
        f.DependsBelow
          ((hashFC (rootForms (compactStateTag X)) (stateForms inp.key i inp.z0 z d)
            X.dk.cs.w).main.next n) :=
    fun n i z d hn hi hz hd =>
      have hsf := stateForms_depends (fun j => (hkey j).mono hn) hi
        (fun j => (hz0 j).mono hn) hz hd
      ⟨hashFC_assumptions _ _ _ n hsf, hashFC_depends _ _ _ n hsf⟩
  have hhi := hHash m inp.iter inp.zi dig le_rfl hit hzi hdig
  have hm₁ := (hashFC (rootForms (compactStateTag X)) (stateForms inp.key inp.iter inp.z0 inp.zi dig)
    X.dk.cs.w).le_next m
  obtain ⟨hdA, hdD⟩ := selectedDigest_assumptions X (by exact (Lin.dependsBelow_ofConst 1 _).sub (hzf.mono hm₁)) (LaneAccDepends.mono hU' hm₁)
  have hm₂ := (selectedDigest X (Lin.ofConst 1 - zf) U').le_next
    ((hashFC (rootForms (compactStateTag X)) (stateForms inp.key inp.iter inp.z0 inp.zi dig)
      X.dk.cs.w).main.next m)
  have hxo := hHash _ (inp.iter + Lin.ofConst 1) inp.zNext _ (le_trans hm₁ hm₂)
    ((hit.add (Lin.dependsBelow_ofConst _ _)).mono (le_trans hm₁ hm₂))
    (fun j => (hzn j).mono (le_trans hm₁ hm₂)) hdD
  unfold hashesFC
  refine ⟨⟨hhi.1, hdA, hxo.1,
    condEqs_assumptions (hzf.mono (by le_nexts)) (fun j => (hzi j).mono (by le_nexts))
      (fun j => (hz0 j).mono (by le_nexts)),
    condEqs_assumptions (he _ (by le_nexts)) (fun j => (hxu _).mono (by le_nexts))
      (getD_depends_fin (lists_depends_mono hhi.2 (by le_nexts))),
    eqs_assumptions (fun j => (hsI j).mono (by le_nexts))
      (getD_depends_fin (lists_depends_mono hhi.2 (by le_nexts))),
    eqs_assumptions (fun j => (hsO j).mono (by le_nexts))
      (getD_depends_fin (lists_depends_mono hxo.2 (by le_nexts)))⟩, ?_⟩
  simp only [FormalCircuit.andThen_output, FormalCircuit.andThen_next, FormalCircuit.mapOut_output,
    FormalCircuit.mapOut_next]
  exact ⟨fun j => (hzn j).mono (by le_nexts), LaneAccDepends.mono hU' (by le_nexts),
    fun j => Lin.getD_depends (lists_depends_mono hxo.2 (by le_nexts)) j⟩

theorem slotFC_assumptions {inp : Input X} {m : ℕ} (h : inputDepends inp m) :
    (slotFC X hN ht k hk inp).Assumptions m ∧
      outputDepends ((slotFC X hN ht k hk inp).main.output m)
        ((slotFC X hN ht k hk inp).main.next m) := by
  obtain ⟨hgA, hgD⟩ := iterGuardFC_assumptions k hk h.2.1
  obtain ⟨hfA, hfd, hfU⟩ := foldFC_assumptions X hN ht (inputDepends.mono h (by le_nexts)) hgD
  obtain ⟨hhA, hhD⟩ := hashesFC_assumptions X (inputDepends.mono h (by le_nexts))
    (hgD.mono (by le_nexts)) hfd hfU
  unfold slotFC
  simp only [FormalCircuit.andThen_assumptions, FormalCircuit.andThen_output,
    FormalCircuit.andThen_next]
  exact ⟨⟨hgA, hfA, hhA⟩, hhD⟩

theorem foldFC_pre (hX : X.sponge = Duplex.v1) (hℓ : ℓ₀ + ℓ₁ < 2 ^ 32)
    (hℓ₂ : ℓ₂ < 2 ^ 32) {inp : Input X} {zf : Lin Q} {m : ℕ}
    (hinp : inputDepends inp m) (hzfD : zf.DependsBelow m) (env : Env Q)
    (hcase : zf.eval env = 1 ∨ ∃ o, laneFsVerify {X.xof with digest := Duplex.bytesOfElems ∘ nativeDigest X.params ∘ project} X.dk.cs X.b X.L X.idx X.bits
      ((statement X inp).eval r env) (encodeStackProof (inp.π.eval r env)) = some o) :
    (foldFC X hN ht inp zf).Pre m env := by
  have hA := (foldFC_assumptions X hN ht hinp hzfD).1
  have hxD := statement_depends hinp
  have hπD := hinp.2.2.2.2.2.2.2.2.1
  obtain ⟨-, hdD⟩ := compactDigestFC_assumptions X.params hinp.2.2.2.2.2.1
  unfold foldFC at hA ⊢
  refine FormalCircuit.andThen_pre_of hA.1 (compactDigestFC_noPre X.params _ m env)
    fun E₁ hs₁ hag₁ => ?_
  have hA₁ := hA.2
  have hdig := digest_matches X.params inp.U r m E₁ hs₁
  have hm₁ := (compactDigestFC X.params inp.U).le_next m
  clear hA hs₁
  generalize (compactDigestFC X.params inp.U).main.output m = dig at *
  generalize (compactDigestFC X.params inp.U).main.next m = m₁ at *
  refine andThen_pre_of hA₁.1 ?_ (fun E _ _ => ?_)
  case refine_2 =>
    let v := laneVerifierFC .seventhPower r X.idx X.bits X.params X.b X.dk.cs hN (Lin.ofConst 1 - zf)
      (statement X inp) dig inp.π
    exact projectFC_noPre (v1_twoN_lt hN) ht (v.main.output m₁) (v.main.next m₁) E
  apply laneVerifierFC_pre_digest .seventhPower r X.idx X.bits X.params X.b
    X.dk.cs hN hℓ hℓ₂ ht X.L (statement_depends (inputDepends.mono hinp hm₁)) hdD (hπD.mono hm₁)
    ((Lin.dependsBelow_ofConst _ _).sub (hzfD.mono hm₁)) E₁ (Duplex.bytesOfElems ∘ nativeDigest X.params ∘ project) (by
      rw [hdig]; simp [statement, eval_liftForms, Exec.CompactLane.project_lift])
  · rw [Lin.eval_sub, Lin.eval_ofConst, hzfD _ _ hag₁, LLaneStatement.eval_agree r hxD hag₁,
      LStackProof.eval_agree r hπD hag₁, ← laneXof_eq X hX]
    rcases hcase with h1 | ⟨o, ho⟩
    · exact Or.inl (by rw [h1, sub_self])
    · exact Or.inr ⟨o, ho⟩

omit [Fact (NonSquare Q r)] in
theorem hashesFC_pre {inp : Input X} {zf : Lin Q}
    {dig : List (Lin Q)} {U' : Acc} {m : ℕ}
    (hinp : inputDepends inp m) (hzfD : zf.DependsBelow m) (hdigD : ∀ f ∈ dig, f.DependsBelow m)
    (hU'D : DependsBelow U' m) (env : Env Q) (hsucc : (inp.iter.eval env).val + 1 < Q)
    (hdig : dig.map (·.eval env) = nativeDigest X.params (evalCompact r inp.U env))
    (hbit : (Lin.ofConst 1 - zf).eval env = 0 ∨ (Lin.ofConst 1 - zf).eval env = 1)
    (hzz : zf.eval env ≠ 0 → ∀ j, (inp.zi j).eval env = (inp.z0 j).eval env)
    (hxu : (Lin.ofConst 1 - zf).eval env ≠ 0 →
      ∀ j, (inp.xu (Fin.natAdd X.dk.cs.w j)).eval env = compactStateHash X (prior X inp env) j)
    (hsIn : ∀ j, (inp.sIn j).eval env = compactStateHash X (prior X inp env) j)
    (hsOut : ∀ j, (inp.sOut j).eval env = compactStateHash X ⟨fun j => (inp.key j).eval env,
      (inp.iter.eval env).val + 1, fun j => (inp.z0 j).eval env, fun j => (inp.zNext j).eval env,
      running ((Lin.ofConst 1 - zf).eval env) (evalCompact r U' env)⟩ j) :
    (hashesFC X inp zf dig U').Pre m env := by
  have hA := (hashesFC_assumptions X hinp hzfD hdigD hU'D).1
  have hinp' := hinp
  obtain ⟨hkey, hit, hz0, hzi, hzn, hUD, -, hxuD, -, hsI, hsO⟩ := hinp
  unfold hashesFC at hA ⊢

  refine FormalCircuit.andThen_pre_of hA.1 (hashFC_pre _ _ _ m env) fun E₁ hs₁ hag₁ => ?_
  have hA₁ := hA.2
  have hsfD := stateForms_depends hkey hit hz0 hzi hdigD
  have hhiD := hashFC_depends (compactStateTag X) (stateForms inp.key inp.iter inp.z0 inp.zi dig)
    X.dk.cs.w m hsfD
  have hdig₁ : dig.map (·.eval E₁) = nativeDigest X.params (evalCompact r inp.U E₁) := by
    rw [List.map_congr_left fun f hf => hdigD f hf _ _ hag₁, hdig, evalCompact_agree r hUD hag₁]
  have hhiv := stateForms_eq X inp.key inp.iter inp.z0 inp.zi dig _
    (evalCompact r inp.U E₁) E₁ (hashFC_sound _ _ _ _ E₁ hs₁) hdig₁
  rw [show (⟨fun j => (inp.key j).eval E₁, (inp.iter.eval E₁).val, fun j => (inp.z0 j).eval E₁,
      fun j => (inp.zi j).eval E₁, evalCompact r inp.U E₁⟩ : Protocols.IVC.HashInput (compactTypes X)) =
      prior X inp E₁ from rfl, prior_agree hinp' hag₁] at hhiv
  have hm₁ := (hashFC (rootForms (compactStateTag X)) (stateForms inp.key inp.iter inp.z0 inp.zi dig)
    X.dk.cs.w).le_next m
  clear hA hs₁
  generalize (hashFC (rootForms (compactStateTag X)) (stateForms inp.key inp.iter inp.z0 inp.zi dig)
    X.dk.cs.w).main.output m = hi at *
  generalize (hashFC (rootForms (compactStateTag X)) (stateForms inp.key inp.iter inp.z0 inp.zi dig)
    X.dk.cs.w).main.next m = m₁ at *

  refine FormalCircuit.andThen_pre_of hA₁.1 (selectedDigest_noPre X (Lin.ofConst 1 - zf) U' m₁ E₁)
    fun E₂ hs₂ hag₂ => ?_
  have hA₂ := hA₁.2
  have hE₂ : ∀ i < m, E₂ i = env i := agree_trans (agree_le hag₂ hm₁) hag₁
  have he' := (Lin.dependsBelow_ofConst 1 _).sub hzfD
  have hb' := he' _ _ hE₂
  have hdn := selectedDigest_sound X (Lin.ofConst 1 - zf) U' (by rw [hb']; exact hbit) hs₂
  rw [hb', evalCompact_agree r hU'D hE₂] at hdn
  obtain ⟨-, hdnD⟩ := selectedDigest_assumptions X (he'.mono hm₁) (LaneAccDepends.mono hU'D hm₁)
  have hm₂ := (selectedDigest X (Lin.ofConst 1 - zf) U').le_next m₁
  clear hA₁ hs₂
  generalize (selectedDigest X (Lin.ofConst 1 - zf) U').main.output m₁ = dig' at *
  generalize (selectedDigest X (Lin.ofConst 1 - zf) U').main.next m₁ = m₂ at *

  refine FormalCircuit.andThen_pre_of hA₂.1 (hashFC_pre _ _ _ m₂ E₂) fun E₃ hs₃ hag₃ => ?_
  have hA₃ := hA₂.2
  have hE₃ : ∀ i < m, E₃ i = env i := agree_trans (agree_le hag₃ (by omega)) hE₂
  have hsf' := stateForms_depends (fun j => (hkey j).mono (show m ≤ m₂ by omega))
    ((hit.add (Lin.dependsBelow_ofConst 1 _)).mono (show m ≤ m₂ by omega))
    (fun j => (hz0 j).mono (show m ≤ m₂ by omega)) (fun j => (hzn j).mono (show m ≤ m₂ by omega))
    hdnD
  have hxoD := hashFC_depends (compactStateTag X) (stateForms inp.key (inp.iter + Lin.ofConst 1) inp.z0
    inp.zNext dig') X.dk.cs.w m₂ hsf'
  have hiter1 : ((inp.iter + Lin.ofConst 1).eval E₃).val = (inp.iter.eval env).val + 1 := by
    rw [Lin.eval_add, Lin.eval_ofConst, hit _ _ hE₃, ← ofNat_val_succ, Fin.val_ofNat,
      Nat.mod_eq_of_lt hsucc]
  have hdn₃ : dig'.map (·.eval E₃) = nativeDigest X.params (running ((Lin.ofConst 1 - zf).eval env) (evalCompact r U' env)) := by
    rw [List.map_congr_left fun f hf => hdnD f hf _ _ hag₃, hdn]
  generalize hRunning : running ((Lin.ofConst 1 - zf).eval env) (evalCompact r U' env) = Run at hdn₃
  have hxov := stateForms_eq X inp.key (inp.iter + Lin.ofConst 1) inp.z0 inp.zNext dig' _
    Run E₃ (hashFC_sound _ _ _ _ E₃ hs₃) hdn₃
  rw [← hRunning] at hxov
  rw [hiter1, show (fun j => (inp.key j).eval E₃) = fun j => (inp.key j).eval env from
    funext fun j => hkey j _ _ hE₃, show (fun j => (inp.z0 j).eval E₃) =
    fun j => (inp.z0 j).eval env from funext fun j => hz0 j _ _ hE₃,
    show (fun j => (inp.zNext j).eval E₃) = fun j => (inp.zNext j).eval env from
    funext fun j => hzn j _ _ hE₃] at hxov
  have hm₃ := (hashFC (rootForms (compactStateTag X)) (stateForms inp.key (inp.iter + Lin.ofConst 1)
    inp.z0 inp.zNext dig') X.dk.cs.w).le_next m₂
  clear hA₂ hs₃
  generalize (hashFC (rootForms (compactStateTag X)) (stateForms inp.key (inp.iter + Lin.ofConst 1)
    inp.z0 inp.zNext dig') X.dk.cs.w).main.output m₂ = xo at *
  generalize (hashFC (rootForms (compactStateTag X)) (stateForms inp.key (inp.iter + Lin.ofConst 1)
    inp.z0 inp.zNext dig') X.dk.cs.w).main.next m₂ = m₃ at *
  have h31 : ∀ i < m₁, E₃ i = E₁ i := agree_trans (agree_le hag₃ (by omega)) hag₂

  refine FormalCircuit.andThen_pre_of hA₃.1 (forFC_pre_rows () _ (fun _ _ => rfl) fun j _ => ?_)
    fun E₄ _ hag₄ => ?_
  · show zf.eval E₃ = 0 ∨ (inp.zi j).eval E₃ = (inp.z0 j).eval E₃
    rw [hzfD _ _ hE₃, hzi j _ _ hE₃, hz0 j _ _ hE₃]
    by_cases h0 : zf.eval env = 0
    · exact Or.inl h0
    · exact Or.inr (hzz h0 j)
  have hA₄ := hA₃.2
  have hm₄ := (forFC () fun j : Fin X.zw => condEqCircuit zf (inp.zi j) (inp.z0 j)).le_next m₃
  clear hA₃
  generalize (forFC () fun j : Fin X.zw => condEqCircuit zf (inp.zi j) (inp.z0 j)).main.next m₃ =
    m₄ at *
  have hE₄ : ∀ i < m, E₄ i = env i := agree_trans (agree_le hag₄ (by omega)) hE₃
  have h41 : ∀ i < m₁, E₄ i = E₁ i := agree_trans (agree_le hag₄ (by omega)) h31

  refine FormalCircuit.andThen_pre_of hA₄.1 (forFC_pre_rows () _ (fun _ _ => rfl) fun j _ => ?_)
    fun E₅ _ hag₅ => ?_
  · show (Lin.ofConst 1 - zf).eval E₄ = 0 ∨
      (inp.xu (Fin.natAdd X.dk.cs.w j)).eval E₄ = (hi.getD j 0).eval E₄
    rw [Lin.getD_depends hhiD j _ _ h41, congrFun hhiv j, hxuD _ _ _ hE₄,
      ((Lin.dependsBelow_ofConst _ _).sub hzfD) _ _ hE₄]
    by_cases h0 : (Lin.ofConst 1 - zf).eval env = 0
    · exact Or.inl h0
    · exact Or.inr (hxu h0 j)
  have hA₅ := hA₄.2
  have hm₅ := (forFC () fun j : Fin X.dk.cs.w => condEqCircuit (Lin.ofConst 1 - zf)
    (inp.xu (Fin.natAdd X.dk.cs.w j)) (hi.getD j 0)).le_next m₄
  clear hA₄
  generalize (forFC () fun j : Fin X.dk.cs.w => condEqCircuit (Lin.ofConst 1 - zf)
    (inp.xu (Fin.natAdd X.dk.cs.w j)) (hi.getD j 0)).main.next m₄ = m₅ at *
  have hE₅ : ∀ i < m, E₅ i = env i := agree_trans (agree_le hag₅ (by omega)) hE₄
  have h51 : ∀ i < m₁, E₅ i = E₁ i := agree_trans (agree_le hag₅ (by omega)) h41

  refine FormalCircuit.andThen_pre_of hA₅.1 (forFC_pre_rows () _ (fun _ _ => rfl) fun j _ => ?_)
    fun E₆ _ hag₆ => ?_
  · show (inp.sIn j).eval E₅ = (hi.getD j 0).eval E₅
    rw [hsI j _ _ hE₅, Lin.getD_depends hhiD j _ _ h51, congrFun hhiv j]
    exact hsIn j
  have hE₆ : ∀ i < m, E₆ i = env i := agree_trans (agree_le hag₆ (by omega)) hE₅
  have h63 : ∀ i < m₃, E₆ i = E₃ i :=
    agree_trans (agree_le hag₆ (by omega)) (agree_trans (agree_le hag₅ (by omega)) hag₄)

  exact forFC_pre_rows () _ (fun _ _ => rfl) fun j _ => by
    show (inp.sOut j).eval E₆ = (xo.getD j 0).eval E₆
    rw [hsO j _ _ hE₆, Lin.getD_depends hxoD j _ _ h63, congrFun hxov j]
    exact hsOut j

theorem slotFC_pre (hX : X.sponge = Duplex.v1) (hℓ : ℓ₀ + ℓ₁ < 2 ^ 32)
    (hℓ₂ : ℓ₂ < 2 ^ 32) (hL : X.L = 2 ^ k) {inp : Input X} {m : ℕ}
    (hinp : inputDepends inp m) (env : Env Q) (out : Protocols.IVC.Output (compactTypes X))
    (ω : Fin X.ww → Fin Q) (htr : (compactScheme X).Transition (evalInput X inp env ω) out)
    (hzN : (fun j => (inp.zNext j).eval env) = out.zNext)
    (hsIn : (fun j => (inp.sIn j).eval env) = compactStateHash X (evalInput X inp env ω).prior)
    (hsOut : (fun j => (inp.sOut j).eval env) = out.x) :
    (slotFC X hN ht k hk inp).Pre m env := by
  obtain ⟨-, -, hxx, hcase⟩ := htr
  let digest := Duplex.bytesOfElems ∘ nativeDigest X.params ∘ project (q := Q) (r := r)
    (N := N) (κ := κ) (ℓ₀ := ℓ₀) (ℓ₁ := ℓ₁) (s := s) (ℓ₂ := ℓ₂) (t := t)
  have hver (hi0 : inp.iter.eval env ≠ 0) :
      ∃ o, laneFsVerify {X.xof with digest} X.dk.cs X.b X.L X.idx X.bits ((statement X inp).eval r env)
        (encodeStackProof (inp.π.eval r env)) = some o := by
    rcases hcase with ⟨h0, -⟩ | ⟨-, -, hv⟩
    · exact absurd (Fin.ext h0) hi0
    · change Option.map _ (laneFsVerify {X.xof with digest} _ _ _ _ _ _ _) = some _ at hv
      obtain ⟨p, hp, _⟩ := Option.map_eq_some_iff.mp hv
      exact ⟨p, by simpa [statement, LLaneStatement.eval, evalInput, eval_liftForms, Lin.eval_sub,
        Lin.eval_ofConst, val_sub_one_Q hi0] using hp⟩
  have hrange : inp.iter.eval env ≠ 0 → (inp.iter.eval env).val - 1 < 2 ^ k := fun hi0 => by
    obtain ⟨_, ho⟩ := hver hi0
    have hbound := ((laneFsVerify_eq_some_iff_holds _ _ _ _ _ _ _ _ _).mp ho).1
    simpa [statement, LLaneStatement.eval, Lin.eval_sub, Lin.eval_ofConst, val_sub_one_Q hi0, hL] using hbound
  have hsucc : (inp.iter.eval env).val + 1 < Q := by
    have := Nat.one_le_two_pow (n := k)
    by_cases hi0 : inp.iter.eval env = 0
    · rw [hi0, Fin.val_zero]
      omega
    · have := hrange hi0
      omega
  have hA := (slotFC_assumptions X hN ht k hk hinp).1
  have hinp' := hinp
  obtain ⟨hkeyD, hitD, hz0D, hziD, hznD, -, -, hxuD, hπD, hsID, hsOD⟩ := hinp
  have hxD := statement_depends hinp'
  unfold slotFC at hA ⊢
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

  refine FormalCircuit.andThen_pre_of hA.2.1 (foldFC_pre X hN ht hX hℓ hℓ₂
    (inputDepends.mono hinp' hm₁) hgD E₁ ?_) fun E₂ hs₂ hag₂ => ?_
  · by_cases hi0 : inp.iter.eval env = 0
    · exact Or.inl (by rw [hz₁, ite_eq_left hi0])
    · apply Or.inr
      rw [LLaneStatement.eval_agree r hxD hag₁, LStackProof.eval_agree r hπD hag₁]
      exact hver hi0
  have hE₂ : ∀ i < m, E₂ i = env i := agree_trans (agree_le hag₂ hm₁) hag₁
  have hzf₂ : zf.eval E₂ = if inp.iter.eval env = 0 then 1 else 0 := (hgD _ _ hag₂).trans hz₁
  obtain ⟨hdig, hstep⟩ := foldFC_sound X hN ht hX hℓ hℓ₂ inp zf hs₂
  obtain ⟨-, hfd, hfU⟩ := foldFC_assumptions X hN ht (inputDepends.mono hinp' hm₁) hgD
  have hA₂ := hA.2.2
  have hm₂ := (foldFC X hN ht inp zf).le_next m₁
  clear hs₂ hA
  generalize (foldFC X hN ht inp zf).main.output m₁ = f at *
  generalize (foldFC X hN ht inp zf).main.next m₁ = m₂ at *

  have hU' : running ((Lin.ofConst 1 - zf).eval E₂) (evalCompact r f.2 E₂) = out.runningNext := by
    by_cases hi0 : inp.iter.eval env = 0
    · rw [Lin.eval_sub, Lin.eval_ofConst, hzf₂, ite_eq_left hi0, sub_self, running, ite_eq_left rfl]
      rcases hcase with ⟨-, -, hdef⟩ | ⟨hpos, -⟩
      · exact hdef.symm
      · exact absurd hpos (by show ¬ 0 < (inp.iter.eval env).val; rw [hi0]; exact lt_irrefl 0)
    · have hit : inp.iter.eval E₂ ≠ 0 := (hitD _ _ hE₂) ▸ hi0
      have hv := hstep (by rw [hzf₂, ite_eq_right hi0]) hit (by rw [hitD _ _ hE₂, hL]; exact hrange hi0)
      have henv : evalInput X inp E₂ ω = evalInput X inp env ω := by
        simp only [evalInput, fun j => hkeyD j _ _ hE₂, hitD _ _ hE₂, fun j => hz0D j _ _ hE₂,
          fun j => hziD j _ _ hE₂, evalCompact_agree r hinp'.2.2.2.2.2.1 hE₂,
          fun j => rLin_eval_agree (hinp'.2.2.2.2.2.2.1 j) hE₂, fun j => hxuD j _ _ hE₂, LStackProof.eval_agree r hπD hE₂]
      change (compactScheme X).verify (evalInput X inp E₂ ω).key ((evalInput X inp E₂ ω).iteration - 1)
        (evalInput X inp E₂ ω).running (evalInput X inp E₂ ω).fresh (evalInput X inp E₂ ω).proof = _ at hv
      rw [henv] at hv
      rcases hcase with ⟨h0, -⟩ | ⟨_, _, hw⟩
      · exact absurd (Fin.ext h0) hi0
      · rw [hw] at hv
        rw [Lin.eval_sub, Lin.eval_ofConst, hzf₂, ite_eq_right hi0, sub_zero, running, ite_eq_right one_ne_zero_Q]
        exact (Option.some.inj hv).symm
  have hout : (compactScheme X).hash ((evalInput X inp env ω).next out) = compactStateHash X ((evalInput X inp env ω).next out) :=
    rfl
  have hprior : (evalInput X inp env ω).prior = prior X inp env := rfl
  refine hashesFC_pre X (inputDepends.mono hinp' (by omega)) (hgD.mono (by omega)) hfd hfU E₂
    (by rw [hitD _ _ hE₂]; exact hsucc) hdig
    (by rw [Lin.eval_sub, Lin.eval_ofConst, hzf₂]; split <;> simp)
    (fun h1 j => ?_) (fun h0 j => ?_) (fun j => ?_) (fun j => ?_)
  · rw [hziD j _ _ hE₂, hz0D j _ _ hE₂]
    rcases hcase with ⟨-, hzz, -⟩ | ⟨hpos, -⟩
    · exact congrFun hzz j
    · rw [hzf₂] at h1
      have hi0 : inp.iter.eval env = 0 := by
        by_contra hne
        exact h1 (ite_eq_right hne)
      exact absurd hpos (by show ¬ 0 < (inp.iter.eval env).val; rw [hi0]; exact lt_irrefl 0)
  · rw [hxuD _ _ _ hE₂, prior_agree hinp' hE₂]
    rcases hcase with ⟨h00, -⟩ | ⟨-, hprev, -⟩
    · rw [Lin.eval_sub, Lin.eval_ofConst, hzf₂, ite_eq_left (Fin.ext h00), sub_self] at h0
      exact absurd rfl h0
    · have hprev' : (fun j => (inp.xu (Fin.natAdd X.dk.cs.w j)).eval env) =
          compactStateHash X (prior X inp env) := by
        rw [← hprior]
        exact hprev
      exact congrFun hprev' j
  · rw [hsID j _ _ hE₂, prior_agree hinp' hE₂, ← hprior]
    exact congrFun hsIn j
  · rw [hsOD j _ _ hE₂, congrFun hsOut j, hxx, hout]
    simp only [fun j => hkeyD j _ _ hE₂, hitD _ _ hE₂, fun j => hz0D j _ _ hE₂,
      fun j => hznD j _ _ hE₂, hU', hzN]
    rfl

theorem slotFC_complete (hX : X.sponge = Duplex.v1) (hℓ : ℓ₀ + ℓ₁ < 2 ^ 32)
    (hℓ₂ : ℓ₂ < 2 ^ 32) (hL : X.L = 2 ^ k) {inp : Input X} {m : ℕ}
    (hinp : inputDepends inp m) (env : Env Q) (out : Protocols.IVC.Output (compactTypes X))
    (ω : Fin X.ww → Fin Q) (htr : (compactScheme X).Transition (evalInput X inp env ω) out)
    (hzN : (fun j => (inp.zNext j).eval env) = out.zNext)
    (hsIn : (fun j => (inp.sIn j).eval env) = compactStateHash X (evalInput X inp env ω).prior)
    (hsOut : (fun j => (inp.sOut j).eval env) = out.x) :
    AgreesOutside env (fill ((slotFC X hN ht k hk inp).main.ops m) env) m
        (width ((slotFC X hN ht k hk inp).main.ops m)) ∧
      RowsHold (fill ((slotFC X hN ht k hk inp).main.ops m) env)
        (rows ((slotFC X hN ht k hk inp).main.ops m)) :=
  (slotFC X hN ht k hk inp).complete m env (slotFC_assumptions X hN ht k hk hinp).1
    (slotFC_pre X hN ht k hk hX hℓ hℓ₂ hL hinp env out ω htr hzN hsIn hsOut)

end ProtogaLattice.Exec.Circuit.CompactLane
