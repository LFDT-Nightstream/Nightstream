import ProtogaLattice.Proofs.FPrime.TwoSlot.RStepGadgets

/-!
# The precondition of variant R's step circuit

Decision record: `paper/decisions/DR-041-refresh-certificate.md`, section 7 (variant R). The
prover's assignment satisfies the rows of `rStepFC` when the two-slot circuit's conditions hold,
both side states are well formed, the kind's update fills its columns (`SideGadget.Fills`), and
the two public states are DR-008's hashes with the side states before and after the step.

* `wfFC_pre`: a well-formed side state passes its check.
* `SideGadget.Fills`: a kind's update has its precondition and, when enabled, the side state
  `mv` as its result, at every assignment that agrees with `env` below `m`.
* `rSideFC_pre`, `rStepFC_pre`: the preconditions of the side state's rows and of the step
  circuit.
-/

namespace ProtogaLattice.Exec.Circuit.TwoSlotStep

open ProtogaLattice.Relations ProtogaLattice.Protocols.TwoSlot ProtogaLattice.Exec.IVC
open ProtogaLattice.Protocols.HashAccumulation

local notation "Q" => Params.v1Modulus

/-! ## The side state -/

theorem wfFC_pre {v : Fin 13 → Lin Q} {m : ℕ} {env : Env Q} (hv : ∀ j, (v j).DependsBelow m)
    (h : SideWf fun j => (v j).eval env) : (wfFC v).Pre m env := by
  unfold wfFC
  refine FormalCircuit.andThen_pre_of (bitCircuit_assumptions (hv _)) h.1 fun E _ hag => ?_
  refine forFC_pre_rows ()
    (fun j : Fin 4 => condEqCircuit (Lin.ofConst 1 - sideFlag v) (sideHacc v j) 0)
    (fun _ _ => rfl) fun j _ => ?_
  show (Lin.ofConst 1 - sideFlag v).eval E = 0 ∨ (sideHacc v j).eval E = (0 : Lin Q).eval E
  have hf : (sideFlag v).eval E = (sideFlag v).eval env := hv _ _ _ hag
  have hh : (sideHacc v j).eval E = (sideHacc v j).eval env := hv _ _ _ hag
  rw [Lin.eval_sub, Lin.eval_ofConst, Lin.eval_zero, hf, hh]
  rcases h.2 j with h1 | h0
  · exact Or.inl (by rw [show (sideFlag v).eval env = 1 from h1, sub_self])
  · exact Or.inr h0

/-- **A kind's update fills its columns** from `env` below `m`: at every assignment that agrees
with `env` below `m`, with the bit `pv`, the enabling `ev`, the selected side state `selv` and
the appended pending digest `pav`, the update has its precondition from any later start, and
when `ev = 1` its rows give the side state `mv`. -/
def SideGadget.Fills (M : SideGadget) (F : M.Form) (m : ℕ) (env : Env Q) (pv ev : Fin Q)
    (selv : Fin 13 → Fin Q) (pav : Fin 4 → Fin Q) (mv : Fin 13 → Fin Q) : Prop :=
  ∀ (p e : Lin Q) (sel : Fin 13 → Lin Q) (pa : Fin 4 → Lin Q) (m' : ℕ) (E : Env Q),
    (∀ i < m, E i = env i) → p.eval E = pv → e.eval E = ev →
    (fun j => (sel j).eval E) = selv → (fun j => (pa j).eval E) = pav →
    (m ≤ m' → p.DependsBelow m' → e.DependsBelow m' → (∀ j, (sel j).DependsBelow m') →
        (∀ j, (pa j).DependsBelow m') → (M.fc F p e sel pa).Pre m' E) ∧
      (ev = 1 → (M.fc F p e sel pa).Spec m' E →
        (fun j => (((M.fc F p e sel pa).main.output m').1 j).eval E) = mv)

theorem SideGadget.Fills.mono {M : SideGadget} {F : M.Form} {m m₁ : ℕ} {env E₁ : Env Q}
    {pv ev : Fin Q} {selv : Fin 13 → Fin Q} {pav : Fin 4 → Fin Q} {mv : Fin 13 → Fin Q}
    (h : M.Fills F m env pv ev selv pav mv) (hm : m ≤ m₁) (hag : ∀ i < m, E₁ i = env i) :
    M.Fills F m₁ E₁ pv ev selv pav mv := fun p e sel pa m' E hE hp he hsel hpa =>
  ⟨fun hm' => (h p e sel pa m' E (agree_trans (agree_le hE hm) hag) hp he hsel hpa).1
      (le_trans hm hm'),
    (h p e sel pa m' E (agree_trans (agree_le hE hm) hag) hp he hsel hpa).2⟩

/-- **The precondition of the side state's rows**: both side states are well formed and the
kind's update fills its columns from the selected side state `selv` and the appended pending
digest `pav`. -/
theorem rSideFC_pre {n : ℕ} {T : RConsts} {M : SideGadget} {p e : Lin Q} {xu : Fin n → Lin Q}
    {sL sR : Fin 13 → Lin Q} {F : M.Form} {m : ℕ} {env : Env Q} {selv mv : Fin 13 → Fin Q}
    {pav : Fin 4 → Fin Q} (hp : p.DependsBelow m) (he : e.DependsBelow m)
    (hxu : ∀ j, (xu j).DependsBelow m) (hL : ∀ j, (sL j).DependsBelow m)
    (hR : ∀ j, (sR j).DependsBelow m) (hF : M.Depends F m)
    (wL : SideWf fun j => (sL j).eval env) (wR : SideWf fun j => (sR j).eval env)
    (hselv : ∀ j, selv j = (sL j).eval env + p.eval env * ((sR j).eval env - (sL j).eval env))
    (hpav : pav = Duplex.digestOf (Duplex.hash Duplex.v1 T.pend
      (1 :: (List.ofFn (sidePend selv) ++ List.ofFn fun j => (xu j).eval env)) 4))
    (hM : M.Fills F m env (p.eval env) (e.eval env) selv pav mv) :
    (rSideFC T M p e xu sL sR F).Pre m env := by
  have hA := (rSideFC_assume (T := T) hp he hxu hL hR hF).1
  unfold rSideFC at hA ⊢
  refine FormalCircuit.andThen_pre_of hA.1 (wfFC_pre hL wL) fun E₁ _ hag₁ => ?_
  have hA₁ := hA.2
  have hm₁ := (wfFC sL).le_next m
  clear hA
  generalize (wfFC sL).main.next m = m₁ at *
  refine FormalCircuit.andThen_pre_of hA₁.1 (wfFC_pre (fun j => (hR j).mono hm₁) (by
    rw [show (fun j => (sR j).eval E₁) = fun j => (sR j).eval env from
      funext fun j => hR j _ _ hag₁]
    exact wR)) fun E₂ _ hag₂ => ?_
  have hA₂ := hA₁.2
  have hm₂ := le_trans hm₁ ((wfFC sR).le_next m₁)
  have hE₂ : ∀ i < m, E₂ i = env i := agree_trans (agree_le hag₂ hm₁) hag₁
  clear hA₁ hag₂ hag₁ hm₁
  generalize (wfFC sR).main.next m₁ = m₂ at *
  refine FormalCircuit.andThen_pre_of hA₂.1 (pickFC_noPre _ _ _ _ _) fun E₃ hs₃ hag₃ => ?_
  have hsel := pickFC_sound _ _ _ hs₃
  have a3 := (pickFC_assumptions (hp.mono hm₂) (fun j => (hL j).mono hm₂)
    fun j => (hR j).mono hm₂).2
  have hA₃ := hA₂.2
  have hm₃ := le_trans hm₂ ((pickFC p sL sR).le_next m₂)
  have hE₃ : ∀ i < m, E₃ i = env i := agree_trans (agree_le hag₃ hm₂) hE₂
  clear hA₂ hs₃ hag₃ hE₂ hm₂
  generalize (pickFC p sL sR).main.output m₂ = sel at *
  generalize (pickFC p sL sR).main.next m₂ = m₃ at *
  refine FormalCircuit.andThen_pre_of hA₃.1 (digestFC_noPre _ _ _ _) fun E₄ hs₄ hag₄ => ?_
  have hpa := digestFC_sound _ _ hs₄
  have a4 := (digestFC_assume (tag := T.pend)
    (xs := Lin.ofConst 1 :: (List.ofFn (sidePend sel) ++ List.ofFn xu)) (n := m₃) fun f hf => by
      rcases List.mem_cons.mp hf with rfl | hf
      · exact Lin.dependsBelow_ofConst _ _
      · rcases List.mem_append.mp hf with hf | hf
        · obtain ⟨j, rfl⟩ := List.mem_ofFn.mp hf
          exact a3 _
        · obtain ⟨j, rfl⟩ := List.mem_ofFn.mp hf
          exact (hxu j).mono hm₃).2
  have hA₄ := hA₃.2
  have hm₄' := (digestFC T.pend
    (Lin.ofConst 1 :: (List.ofFn (sidePend sel) ++ List.ofFn xu))).le_next m₃
  have hE₄ : ∀ i < m, E₄ i = env i := agree_trans (agree_le hag₄ hm₃) hE₃
  have hselE : (fun j => (sel j).eval E₄) = selv := funext fun j => by
    rw [a3 j _ _ hag₄, hsel j, hL j _ _ hE₃, hR j _ _ hE₃, hp _ _ hE₃]
    exact (hselv j).symm
  clear hA₃ hs₄
  generalize (digestFC T.pend
    (Lin.ofConst 1 :: (List.ofFn (sidePend sel) ++ List.ofFn xu))).main.output m₃ = pa at *
  generalize (digestFC T.pend
    (Lin.ofConst 1 :: (List.ofFn (sidePend sel) ++ List.ofFn xu))).main.next m₃ = m₄ at *
  have hpaE : (fun j => (pa j).eval E₄) = pav := by
    rw [hpa, hpav, ← hselE, show (fun j => (xu j).eval env) = fun j => (xu j).eval E₄ from
      funext fun j => (hxu j _ _ hE₄).symm]
    simp only [List.map_cons, List.map_append, List.map_ofFn, Lin.eval_ofConst]
    rfl
  have hm₄ := le_trans hm₃ hm₄'
  refine FormalCircuit.andThen_pre_of hA₄.1
    ((hM p e sel pa m₄ E₄ hE₄ (hp _ _ hE₄) (he _ _ hE₄) hselE hpaE).1 hm₄ (hp.mono hm₄)
      (he.mono hm₄) (fun j => (a3 j).mono hm₄') a4) fun E₅ _ _ => ?_
  refine ⟨pickFC_noPre _ _ _ _ _, ?_⟩
  refine ⟨pickFC_noPre _ _ _ _ _, ?_⟩
  refine ⟨pickFC_noPre _ _ _ _ _, ?_⟩
  exact pickFC_noPre e (constForms (sideInit T .refresh)) _ _ _

/-! ## The step circuit -/

variable {r : ℕ} [Fact (NonSquare Q r)] {N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t : ℕ} [NeZero N]
  (X : LaneTwoSlotIVC Q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t) {kind : CircuitKind} (G : FoldGadget X kind)

set_option maxHeartbeats 1600000 in
set_option maxRecDepth 20000 in
/-- **The precondition of variant R's step circuit** holds for `i + 1 < q`, a bit `prev` and
well-formed side states when `z_i = z_0` at `i = 0`; at `i ≠ 0` the schedule selects the
circuit's kind at the selected depth, the scheme's fold accepts and `u_i`'s output state is
`h_i`; the kind's update fills its columns, with the side state `mv` as its result at `i ≠ 0`;
and the public states are `h_i` and the hash of the state the step leaves, with the side states
before and after the step. -/
theorem rStepFC_pre (hX : X.sponge = Duplex.v1) {T : RConsts} {M : SideGadget} {inp : In G}
    {sL sR : Fin 13 → Lin Q} {F : M.Form} {m : ℕ} (hinp : inp.DependsBelow m)
    (hL : ∀ j, (sL j).DependsBelow m) (hR : ∀ j, (sR j).DependsBelow m) (hF : M.Depends F m)
    (env : Env Q) {selv mv : Fin 13 → Fin Q} {pav : Fin 4 → Fin Q}
    (hsucc : (inp.iter.eval env).val + 1 < Q)
    (hbit : inp.prev.eval env = 0 ∨ inp.prev.eval env = 1)
    (hzz : inp.iter.eval env = 0 → ∀ j, (inp.zi j).eval env = (inp.z0 j).eval env)
    (wL : SideWf fun j => (sL j).eval env) (wR : SideWf fun j => (sR j).eval env)
    (hselv : ∀ j, selv j =
      (sL j).eval env + inp.prev.eval env * ((sR j).eval env - (sL j).eval env))
    (hpav : pav = Duplex.digestOf (Duplex.hash Duplex.v1 T.pend
      (1 :: (List.ofFn (sidePend selv) ++ List.ofFn fun j => (inp.xu j).eval env)) 4))
    (hM : M.Fills F m env (inp.prev.eval env) (if inp.iter.eval env = 0 then 0 else 1) selv pav
      mv)
    (hstep : inp.iter.eval env ≠ 0 → G.Depth (inp.depth.eval env).val ∧
      (∃ o, inp.folded env = some o) ∧
      ∀ j : Fin X.w, (inp.xu (Fin.natAdd X.w j)).eval env =
        rHashVal X T.state (inp.prior env)
          (sideElems (fun j => (sL j).eval env) fun j => (sR j).eval env) j)
    (hsIn : ∀ j, (inp.sIn j).eval env = rHashVal X T.state (inp.prior env)
      (sideElems (fun j => (sL j).eval env) fun j => (sR j).eval env) j)
    (hsOut : ∀ j, (inp.sOut j).eval env =
      rHashVal X T.state (inp.next env (inp.accNext env))
        (sideElems
          (fun j => sideInit T .light j + (if inp.iter.eval env = 0 then 0 else 1) *
            (mv j + inp.prev.eval env * ((sL j).eval env - mv j) - sideInit T .light j))
          fun j => sideInit T .refresh j + (if inp.iter.eval env = 0 then 0 else 1) *
            ((sR j).eval env + inp.prev.eval env * (mv j - (sR j).eval env) -
              sideInit T .refresh j)) j) :
    (rStepFC X G T M inp sL sR F).Pre m env := by
  have hA := (rStepFC_assume X G (T := T) hinp hL hR hF).1
  obtain ⟨-, hzD⟩ := guardsFC_assumptions X G hinp
  have hinp' := hinp
  obtain ⟨-, hit, hz0, hzi, hzn, hpD, hdD₀, -, haD, hrD, -, hxuD, -, hsI, hsO⟩ := hinp'
  unfold rStepFC at hA ⊢
  refine FormalCircuit.andThen_pre_of hA.1
    (guardsFC_pre X G hinp env hsucc hbit fun h => (hstep h).1) fun E₁ hs₁ hag₁ => ?_
  obtain ⟨hz₁, -, -, -⟩ := guardsFC_sound X G inp hs₁
  rw [hit _ _ hag₁] at hz₁
  have hA₁ := hA.2
  have hm₁ := (guardsFC X G inp).le_next m
  clear hA hs₁
  generalize (guardsFC X G inp).main.output m = zf at *
  generalize (guardsFC X G inp).main.next m = m₁ at *
  have hinp₁ := hinp.mono hm₁
  have hag := StepIn.agree hinp hag₁
  have hbit₁ : inp.prev.eval E₁ = 0 ∨ inp.prev.eval E₁ = 1 := by
    rw [hpD _ _ hag₁]
    exact hbit
  obtain ⟨-, hdD, hdD', hUD⟩ := foldFC_assumptions X G hinp₁ hzD
  refine FormalCircuit.andThen_pre_of hA₁.1 (foldFC_pre X G hinp₁ hzD E₁ hbit₁ ?_)
    fun E₂ hs₂ hag₂ => ?_
  · by_cases hi0 : inp.iter.eval env = 0
    · exact Or.inl (by rw [hz₁, ite_eq_left hi0])
    · obtain ⟨o, ho⟩ := (hstep hi0).2.1
      exact Or.inr ⟨o, by rw [hag.2.2.2.2.1]; exact ho⟩
  have hE₂ : ∀ i < m, E₂ i = env i := agree_trans (agree_le hag₂ hm₁) hag₁
  have hbit₂ : inp.prev.eval E₂ = 0 ∨ inp.prev.eval E₂ = 1 := by
    rw [hpD _ _ hE₂]
    exact hbit
  obtain ⟨hdig, hdig', hbase, hfold⟩ := foldFC_sound X G inp zf hs₂ hbit₂
  have hz₂ : zf.eval E₂ = if inp.iter.eval env = 0 then 1 else 0 := (hzD _ _ hag₂).trans hz₁
  have hA₂ := hA₁.2
  have hm₂ := (foldFC X G inp zf).le_next m₁
  clear hA₁ hs₂
  generalize (foldFC X G inp zf).main.output m₁ = f at *
  generalize (foldFC X G inp zf).main.next m₁ = m₂ at *
  have h₁₂ := le_trans hm₁ hm₂
  have hinp₂ := hinp.mono h₁₂
  have heD : (Lin.ofConst 1 - zf).DependsBelow m₂ :=
    (Lin.dependsBelow_ofConst _ _).sub (hzD.mono hm₂)
  have heE₂ : (Lin.ofConst 1 - zf).eval E₂ = if inp.iter.eval env = 0 then 0 else 1 := by
    rw [Lin.eval_sub, Lin.eval_ofConst, hz₂]
    by_cases h0 : inp.iter.eval env = 0
    · rw [ite_eq_left h0, ite_eq_left h0, sub_self]
    · rw [ite_eq_right h0, ite_eq_right h0, sub_zero]
  have a3 := (rSideFC_assume (T := T) (M := M) (F := F) hinp₂.2.2.2.2.2.1 heD
    hinp₂.2.2.2.2.2.2.2.2.2.2.2.1 (fun j => (hL j).mono h₁₂) (fun j => (hR j).mono h₁₂)
    (M.mono _ _ _ hF h₁₂)).2
  refine FormalCircuit.andThen_pre_of hA₂.1
    (rSideFC_pre (mv := mv) (selv := selv) (pav := pav) hinp₂.2.2.2.2.2.1 heD
      hinp₂.2.2.2.2.2.2.2.2.2.2.2.1 (fun j => (hL j).mono h₁₂) (fun j => (hR j).mono h₁₂)
      (M.mono _ _ _ hF h₁₂)
      (by
        rw [show (fun j => (sL j).eval E₂) = fun j => (sL j).eval env from
          funext fun j => hL j _ _ hE₂]
        exact wL)
      (by
        rw [show (fun j => (sR j).eval E₂) = fun j => (sR j).eval env from
          funext fun j => hR j _ _ hE₂]
        exact wR)
      (fun j => by
        rw [hL j _ _ hE₂, hR j _ _ hE₂, hpD _ _ hE₂]
        exact hselv j)
      (by
        rw [show (fun j => (inp.xu j).eval E₂) = fun j => (inp.xu j).eval env from
          funext fun j => hxuD j _ _ hE₂]
        exact hpav)
      (by
        rw [hpD _ _ hE₂, heE₂]
        exact hM.mono h₁₂ hE₂)) fun E₃ hs₃ hag₃ => ?_
  obtain ⟨-, -, sel, pa, m', hsel, hpa, hmid, -, hoL, hoR⟩ :=
    rSideFC_sound T M inp.prev (Lin.ofConst 1 - zf) inp.xu sL sR F hs₃
  have hE₃ : ∀ i < m, E₃ i = env i := agree_trans (agree_le hag₃ h₁₂) hE₂
  have hpE₃ := hpD _ _ hE₃
  have heE₃ : (Lin.ofConst 1 - zf).eval E₃ = if inp.iter.eval env = 0 then 0 else 1 :=
    (heD _ _ hag₃).trans heE₂
  have hselE₃ : (fun j => (sel j).eval E₃) = selv := funext fun j => by
    rw [hsel j, hL j _ _ hE₃, hR j _ _ hE₃, hpE₃]
    exact (hselv j).symm
  have hpaE₃ : (fun j => (pa j).eval E₃) = pav := by
    rw [hpa, hpav, ← hselE₃, show (fun j => (inp.xu j).eval env) = fun j => (inp.xu j).eval E₃
      from funext fun j => (hxuD j _ _ hE₃).symm]
    rfl
  have hmv : inp.iter.eval env ≠ 0 → ∀ j,
      (((M.fc F inp.prev (Lin.ofConst 1 - zf) sel pa).main.output m').1 j).eval E₃ = mv j :=
    fun h0 j => congrFun ((hM _ _ _ _ m' E₃ hE₃ hpE₃ heE₃ hselE₃ hpaE₃).2 (ite_eq_right h0)
      hmid) j
  have hoLv : ∀ j, (((rSideFC T M inp.prev (Lin.ofConst 1 - zf) inp.xu sL sR F).main.output
        m₂).1 j).eval E₃ = sideInit T .light j + (if inp.iter.eval env = 0 then 0 else 1) *
      (mv j + inp.prev.eval env * ((sL j).eval env - mv j) - sideInit T .light j) := fun j => by
    rw [hoL j, heE₃, hpE₃, hL j _ _ hE₃]
    by_cases h0 : inp.iter.eval env = 0
    · rw [ite_eq_left h0, zero_mul, zero_mul]
    · rw [hmv h0 j]
  have hoRv : ∀ j, (((rSideFC T M inp.prev (Lin.ofConst 1 - zf) inp.xu sL sR F).main.output
        m₂).2.1 j).eval E₃ = sideInit T .refresh j + (if inp.iter.eval env = 0 then 0 else 1) *
      ((sR j).eval env + inp.prev.eval env * (mv j - (sR j).eval env) -
        sideInit T .refresh j) := fun j => by
    rw [hoR j, heE₃, hpE₃, hR j _ _ hE₃]
    by_cases h0 : inp.iter.eval env = 0
    · rw [ite_eq_left h0, zero_mul, zero_mul]
    · rw [hmv h0 j]
  have hA₃ := hA₂.2
  have hm₃ := (rSideFC T M inp.prev (Lin.ofConst 1 - zf) inp.xu sL sR F).le_next m₂
  clear hA₂ hs₃ hoL hoR hmid hmv hsel hpa
  generalize (rSideFC T M inp.prev (Lin.ofConst 1 - zf) inp.xu sL sR F).main.output m₂ = sd at *
  generalize (rSideFC T M inp.prev (Lin.ofConst 1 - zf) inp.xu sL sR F).main.next m₂ = m₃ at *
  obtain ⟨hsd1, hsd2, -⟩ := a3
  have h₁₃ := le_trans h₁₂ hm₃
  obtain ⟨-, hhiD, hxoD⟩ := rHashCoreFC_assume X G (tag := T.state) (hinp.mono h₁₃)
    (hzD.mono (le_trans hm₂ hm₃)) (lists_depends_mono hdD hm₃) (lists_depends_mono hdD' hm₃)
    (hUD.mono hm₃) (sideElems_depends (fun j => (hL j).mono h₁₃) fun j => (hR j).mono h₁₃)
    (sideElems_depends hsd1 hsd2)
  refine FormalCircuit.andThen_pre_of hA₃.1
    (rHashCoreFC_noPre X G T.state inp zf f.1 f.2.1 f.2.2 _ _ m₃ E₃) fun E₄ hs₄ hag₄ => ?_
  have hE₄ : ∀ i < m, E₄ i = env i := agree_trans (agree_le hag₄ h₁₃) hE₃
  have hag4 := StepIn.agree hinp hE₄
  have hag2 := StepIn.agree hinp hE₂
  have hz₄ : zf.eval E₄ = if inp.iter.eval env = 0 then 1 else 0 :=
    (hzD _ _ (agree_le hag₄ (le_trans hm₂ hm₃))).trans ((hzD _ _ (agree_le hag₃ hm₂)).trans hz₂)
  have hU₄ : laneAccEval r f.2.2 E₄ = laneAccEval r f.2.2 E₂ :=
    (laneAccEval_agree r (hUD.mono hm₃) hag₄).trans (laneAccEval_agree r hUD hag₃)
  have hacc : laneAccEval r f.2.2 E₄ = inp.accNext env := by
    unfold StepIn.accNext
    by_cases hi0 : inp.iter.eval env = 0
    · rw [ite_eq_left hi0, hU₄, hbase (by rw [hz₂, ite_eq_left hi0])]
    · have hD : G.Depth (inp.depth.eval E₂).val := by
        rw [hdD₀ _ _ hE₂]
        exact (hstep hi0).1
      have hf := hfold (by rw [hz₂, ite_eq_right hi0]) hD
      rw [hag2.2.2.2.2.1] at hf
      rw [ite_eq_right hi0, hf, hU₄]
      rfl
  have hdig₄ : f.1.map (·.eval E₄) = laneAccDigest r X.params (laneAccEval r inp.acc E₄) := by
    rw [List.map_congr_left fun g hg => (hdD g hg _ _ (agree_le hag₄ hm₃)).trans
      (hdD g hg _ _ hag₃), hdig, laneAccEval_agree r haD hE₂, laneAccEval_agree r haD hE₄]
  have hdig₄' : f.2.1.map (·.eval E₄) =
      laneAccDigest r X.params (laneAccEval r inp.rest E₄) := by
    rw [List.map_congr_left fun g hg => (hdD' g hg _ _ (agree_le hag₄ hm₃)).trans
      (hdD' g hg _ _ hag₃), hdig', laneAccEval_agree r hrD hE₂, laneAccEval_agree r hrD hE₄]
  obtain ⟨hhi, hxo⟩ := rHashCoreFC_sound X G hX T.state inp zf f.1 f.2.1 f.2.2 _ _ hs₄
    (by rw [hpD _ _ hE₄]; exact hbit) (by rw [hit _ _ hE₄]; exact hz₄) hdig₄ hdig₄'
    (fun h0 => by
      rw [hit _ _ hE₄] at h0
      rw [hU₄]
      exact hbase (by rw [hz₂, ite_eq_left h0]))
    (fun h0 => by
      rw [hit _ _ hE₄] at h0
      rw [hdD₀ _ _ hE₄]
      exact (hstep h0).1)
  have hnx : ∀ a, inp.next E₄ a = inp.next env a := fun a => by
    simp only [StepIn.next, hag4.1, hit _ _ hE₄, hag4.2.2.2.2.2, fun j => hz0 j _ _ hE₄,
      fun j => hzn j _ _ hE₄]
  rw [map_sideElems, hag4.2.2.1,
    show (fun j => (sL j).eval E₄) = fun j => (sL j).eval env from funext fun j => hL j _ _ hE₄,
    show (fun j => (sR j).eval E₄) = fun j => (sR j).eval env from funext fun j => hR j _ _ hE₄]
    at hhi
  rw [map_sideElems, hnx, hacc,
    show (fun j => (sd.1 j).eval E₄) = _ from
      funext fun j => (hsd1 j _ _ hag₄).trans (hoLv j),
    show (fun j => (sd.2.1 j).eval E₄) = _ from
      funext fun j => (hsd2 j _ _ hag₄).trans (hoRv j)] at hxo
  have hm₄ := (rHashCoreFC X G T.state inp zf f.1 f.2.1 f.2.2 (sideElems sL sR)
    (sideElems sd.1 sd.2.1)).le_next m₃
  clear hA₃ hs₄
  generalize (rHashCoreFC X G T.state inp zf f.1 f.2.1 f.2.2 (sideElems sL sR)
    (sideElems sd.1 sd.2.1)).main.output m₃ = hx at *
  generalize (rHashCoreFC X G T.state inp zf f.1 f.2.1 f.2.2 (sideElems sL sR)
    (sideElems sd.1 sd.2.1)).main.next m₃ = m₄ at *
  exact checksFC_pre X G (hinp.mono (le_trans h₁₃ hm₄))
    (hzD.mono (le_trans hm₂ (le_trans hm₃ hm₄))) hhiD hxoD E₄
    (fun hne j => by
      rw [hzi j _ _ hE₄, hz0 j _ _ hE₄]
      exact hzz (by_contra fun hi0 => hne (by rw [hz₄, ite_eq_right hi0])) j)
    (fun hne j => by
      have hi0 : inp.iter.eval env ≠ 0 := fun h0 =>
        hne (by rw [Lin.eval_sub, Lin.eval_ofConst, hz₄, ite_eq_left h0, sub_self])
      rw [hxuD _ _ _ hE₄]
      exact ((hstep hi0).2.2 j).trans (congrFun hhi j).symm)
    (fun j => by
      rw [hsI j _ _ hE₄]
      exact (hsIn j).trans (congrFun hhi j).symm)
    (fun j => by
      rw [hsO j _ _ hE₄]
      exact (hsOut j).trans (congrFun hxo j).symm)

end ProtogaLattice.Exec.Circuit.TwoSlotStep
