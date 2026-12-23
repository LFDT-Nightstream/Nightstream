import ProtogaLattice.Implementation.FPrime.TwoSlot.RefreshCheck
import ProtogaLattice.Implementation.Circuits.Lane.Verifier

/-!
# The refresh step's fold of `K + 1` instances, as a formal circuit

Decision record: `paper/decisions/DR-020-refresh.md`, section 4, as the light step's
`laneFoldFC` in `Implementation.Circuits.Lane.Verifier`. The refresh verifier's output
`laneRefreshOut` is the fold of the fresh instance and the `K` children at `(δ, α_f, c)` onto the
zero accumulator: `∑_i c_i cm_i`, `∑_i c_i Ŷ_i`, `β_l = σ^{2^l} + α_f δ^{2^l}`,
`e = ∑_i F_i α_f^{i+1}` and `∑_i c_i u_i` at the slacks `refreshSlacks u`.

* `ringDotFC`: `∑_i c_i x_i` in `R_q`, one product per term (`ringDotFC_sound`).
* `refreshSlackFC`: `∑_i c_i u_i` at the slacks `(1, u, 0, …, 0)`, which is `c_0 + c_1 u`: one
  product when there is a child and none otherwise (`refreshSlackFC_sound`).
* `refreshFoldFC`: the folded accumulator in generator form, with the carried point `ρ`, `λ⃗` and
  the output's multipliers `(μ_0, K)`. `refreshFoldFC_sound`: its values are `laneRefreshOut`'s
  fields. `refreshFoldFC_assumptions`, `refreshFoldFC_noPre`.
-/

namespace ProtogaLattice.Exec.Circuit

open Fin.CommRing ProtogaLattice.Exec ProtogaLattice.Relations ProtogaLattice.RoK
  ProtogaLattice.Protocols

/-- The fold's slack at `refreshSlacks u = (1, u, 0, …, 0)` is `c_0 + c_1 u`, and `c_0` with no
child. -/
theorem sum_refreshSlacks {R : Type*} [CommRing R] {K : ℕ} (c : Fin (K + 1) → R) (u : R) :
    ∑ i, c i * refreshSlacks u i = c 0 + if h : 0 < K then c ⟨1, by omega⟩ * u else 0 := by
  rw [Fin.sum_univ_succ, refreshSlacks, Fin.cons_zero, mul_one]
  congr 1
  simp only [Fin.cons_succ]
  by_cases h : 0 < K
  · simp only [h, ↓reduceDIte]
    rw [Finset.sum_eq_single (⟨0, h⟩ : Fin K)]
    · simp only [childSlack, ↓reduceIte]
      rfl
    · intro j _ hj
      have hj' : (j : ℕ) ≠ 0 := fun h0 => hj (Fin.ext h0)
      simp only [childSlack, hj', ↓reduceIte, mul_zero]
    · exact fun h' => absurd (Finset.mem_univ _) h'
  · simp only [h, ↓reduceDIte]
    obtain rfl : K = 0 := by omega
    rfl

variable {q : ℕ} [NeZero q] {N : ℕ} [Fact q.Prime] [NeZero N] (hq : 2 * N < q)
  {κ ℓ₀ ℓ₁ s ℓ₂ t K k : ℕ}

/-! ## A sum of products in the ring -/

/-- `∑_i c_i x_i` in `R_q`: one product per term. -/
def ringDotFC (c x : Fin k → RLin q N) : FormalCircuit q (RLin q N) :=
  (listFC (List.ofFn fun i : Fin k => ringMulCircuit hq (c i) (x i))).mapOut RLin.sum

theorem ringDotFC_sound (c x : Fin k → RLin q N) (m : ℕ) (env : Env q)
    (h : (ringDotFC hq c x).Spec m env) :
    ((ringDotFC hq c x).main.output m).eval env = ∑ i, (c i).eval env * (x i).eval env := by
  have hl := listFC_sound (fun v : RLin q N => v.eval env)
    (List.ofFn fun i : Fin k => ringMulCircuit hq (c i) (x i))
    (List.ofFn fun i : Fin k => (c i).eval env * (x i).eval env) (by simp) m env
    (fun j hj m' hs => by
      simp only [List.getElem_ofFn] at hs ⊢
      exact hs) h
  rw [ringDotFC, FormalCircuit.mapOut_output, RLin.eval_sum, hl, List.sum_ofFn]

theorem ringDotFC_assumptions {c x : Fin k → RLin q N} {m : ℕ} (hc : ∀ i, (c i).DependsBelow m)
    (hx : ∀ i, (x i).DependsBelow m) :
    (ringDotFC hq c x).Assumptions m ∧
      ((ringDotFC hq c x).main.output m).DependsBelow ((ringDotFC hq c x).main.next m) := by
  obtain ⟨hA, hD⟩ := listFC_assumptions (fun p k => RLin.DependsBelow p k)
    (fun (_ : RLin q N) _ _ h hm => h.mono hm)
    (List.ofFn fun i : Fin k => ringMulCircuit hq (c i) (x i)) m fun cc hcc k hk => by
      obtain ⟨i, rfl⟩ := List.mem_ofFn.mp hcc
      exact ringMulCircuit_assume hq ((hc i).mono hk) ((hx i).mono hk)
  refine ⟨hA, ?_⟩
  rw [ringDotFC, FormalCircuit.mapOut_output, FormalCircuit.mapOut_next]
  exact RLin.dependsBelow_sum _ hD

theorem ringDotFC_noPre (c x : Fin k → RLin q N) : (ringDotFC hq c x).NoPre :=
  fun m env => listFC_pre _ m env fun cc hcc _ _ => by
    obtain ⟨i, rfl⟩ := List.mem_ofFn.mp hcc
    trivial

/-! ## The slack -/

/-- `∑_i c_i u_i` at the slacks `refreshSlacks u`: `c_0 + c_1 u`, one product, or `c_0` with no
child. -/
def refreshSlackFC (c : Fin (K + 1) → RLin q N) (u : RLin q N) : FormalCircuit q (RLin q N) :=
  if h : 0 < K then (ringMulCircuit hq (c ⟨1, by omega⟩) u).mapOut (RLin.add (c 0))
  else FormalCircuit.pureFC (c 0)

theorem refreshSlackFC_sound (c : Fin (K + 1) → RLin q N) (u : RLin q N) (m : ℕ) (env : Env q)
    (h : (refreshSlackFC hq c u).Spec m env) :
    ((refreshSlackFC hq c u).main.output m).eval env =
      ∑ i, (c i).eval env * refreshSlacks (u.eval env) i := by
  rw [sum_refreshSlacks]
  by_cases hK : 0 < K
  · simp only [refreshSlackFC, hK, ↓reduceDIte] at h ⊢
    exact (RLin.eval_add _ _ env).trans (congrArg ((c 0).eval env + ·) h)
  · simp only [refreshSlackFC, hK, ↓reduceDIte, add_zero]
    rfl

theorem refreshSlackFC_assumptions {c : Fin (K + 1) → RLin q N} {u : RLin q N} {m : ℕ}
    (hc : ∀ i, (c i).DependsBelow m) (hu : u.DependsBelow m) :
    (refreshSlackFC hq c u).Assumptions m ∧
      ((refreshSlackFC hq c u).main.output m).DependsBelow
        ((refreshSlackFC hq c u).main.next m) := by
  by_cases hK : 0 < K
  · simp only [refreshSlackFC, hK, ↓reduceDIte]
    obtain ⟨hA, hD⟩ := ringMulCircuit_assume hq (hc ⟨1, by omega⟩) hu
    refine ⟨hA, ?_⟩
    rw [FormalCircuit.mapOut_output, FormalCircuit.mapOut_next]
    exact ((hc 0).mono (FormalCircuit.le_next _ _)).add hD
  · simp only [refreshSlackFC, hK, ↓reduceDIte]
    exact ⟨trivial, hc 0⟩

theorem refreshSlackFC_noPre (c : Fin (K + 1) → RLin q N) (u : RLin q N) :
    (refreshSlackFC hq c u).NoPre := by
  intro m env
  by_cases hK : 0 < K
  · simp only [refreshSlackFC, hK, ↓reduceDIte]
    trivial
  · simp only [refreshSlackFC, hK, ↓reduceDIte]
    trivial

/-! ## The fold -/

/-- `laneRefreshOut`'s fold in generator form: the fresh instance `(fresh, Ŷ_f)` and the children
`(cms_j, Ŷ_j)` folded at `(δ, α, c)` with `F`, the slacks `refreshSlacks u`, the carried point `ρ`,
`λ⃗`, and the output's multipliers `μ0` and `Kw`. -/
def refreshFoldFC (fresh : Fin κ → RLin q N) (cms : Fin K → Fin κ → RLin q N) (u : RLin q N)
    (Yf : Fin 2 → RLin q N) (Yc : Fin K → Fin 2 → RLin q N) (σ δ α : RLin q N)
    (c : Fin (K + 1) → RLin q N) (F : Fin t → RLin q N) (ρ : Fin (ℓ₀ + ℓ₁) → ELin q)
    (lam : Fin ℓ₂ → ELin q) (μ0 : ELin q) (Kw : Fin s → Fin N → ELin q) :
    FormalCircuit q (LaneAccC (RLin q N) (ELin q) κ ℓ₀ ℓ₁ s ℓ₂ t N) :=
  (listFC (List.ofFn fun a : Fin κ => ringDotFC hq c fun i =>
    (Fin.cons fresh cms : Fin (K + 1) → Fin κ → RLin q N) i a)).andThen fun cm =>
  (listFC (List.ofFn fun a : Fin 2 => ringDotFC hq c fun i =>
    (Fin.cons Yf Yc : Fin (K + 1) → Fin 2 → RLin q N) i a)).andThen fun Y =>
  (refreshSlackFC hq c u).andThen fun u' =>
  (foldFC hq (κ := 0) (n := 0) Fin.elim0 Fin.elim0 RLin.zero Fin.elim0 Fin.elim0 σ δ α RLin.zero F
    ρ).mapOut fun o =>
    ⟨fun a => cm.getD a RLin.zero, ρ, lam, μ0, Kw, fun a => Y.getD a RLin.zero, o.β, o.e, u'⟩

omit [Fact q.Prime] [NeZero N] in
theorem eval_cons_rlin {n : ℕ} (x : Fin n → RLin q N) (xs : Fin K → Fin n → RLin q N)
    (env : Env q) (i : Fin (K + 1)) (a : Fin n) :
    ((Fin.cons x xs : Fin (K + 1) → Fin n → RLin q N) i a).eval env =
      (Fin.cons (fun a => (x a).eval env) (fun j a => (xs j a).eval env) :
        Fin (K + 1) → Fin n → RqC q N) i a := by
  refine Fin.cases ?_ (fun j => ?_) i
  · rw [Fin.cons_zero, Fin.cons_zero]
  · rw [Fin.cons_succ, Fin.cons_succ]

/-- The fold's values are `laneRefreshOut`'s fields on the forms' values. -/
theorem refreshFoldFC_sound (r : ℕ) [Fact (NonSquare q r)] (fresh : Fin κ → RLin q N)
    (cms : Fin K → Fin κ → RLin q N) (u : RLin q N) (Yf : Fin 2 → RLin q N)
    (Yc : Fin K → Fin 2 → RLin q N) (σ δ α : RLin q N) (c : Fin (K + 1) → RLin q N)
    (F : Fin t → RLin q N) (ρ : Fin (ℓ₀ + ℓ₁) → ELin q) (lam : Fin ℓ₂ → ELin q) (μ0 : ELin q)
    (Kw : Fin s → Fin N → ELin q) (m : ℕ) (env : Env q)
    (h : (refreshFoldFC hq fresh cms u Yf Yc σ δ α c F ρ lam μ0 Kw).Spec m env) :
    laneAccEval r ((refreshFoldFC hq fresh cms u Yf Yc σ δ α c F ρ lam μ0 Kw).main.output m) env =
      ⟨∑ i, (c i).eval env • (Fin.cons (fun a => (fresh a).eval env)
          (fun j a => (cms j a).eval env) : Fin (K + 1) → Fin κ → RqC q N) i,
        fun j => (ρ j).eval env, fun j => (lam j).eval env, μ0.eval env,
        fun l k => (Kw l k).eval env,
        ∑ i, (c i).eval env • (Fin.cons (fun a => (Yf a).eval env)
          (fun j a => (Yc j a).eval env) : Fin (K + 1) → Fin 2 → RqC q N) i,
        fun l => σ.eval env ^ 2 ^ (l : ℕ) + α.eval env * δ.eval env ^ 2 ^ (l : ℕ),
        ∑ i : Fin t, (F i).eval env * α.eval env ^ ((i : ℕ) + 1),
        ∑ i, (c i).eval env * refreshSlacks (u.eval env) i⟩ := by
  unfold refreshFoldFC at h ⊢
  refine FormalCircuit.andThen_value (Q := fun o => laneAccEval r o env = _)
    (P := fun cm : List (RLin q N) => cm.map (·.eval env) =
      List.ofFn fun a : Fin κ => ∑ i, (c i).eval env *
        ((Fin.cons fresh cms : Fin (K + 1) → Fin κ → RLin q N) i a).eval env)
    (fun m hm => listFC_sound (fun v : RLin q N => v.eval env) _ _ (by simp) m env
      (fun j hj m' hs => by
        simp only [List.getElem_ofFn] at hs ⊢
        exact ringDotFC_sound hq _ _ m' env hs) hm) (fun cm m₁ hcm h => ?_) h
  refine FormalCircuit.andThen_value (Q := fun o => laneAccEval r o env = _)
    (P := fun Y : List (RLin q N) => Y.map (·.eval env) =
      List.ofFn fun a : Fin 2 => ∑ i, (c i).eval env *
        ((Fin.cons Yf Yc : Fin (K + 1) → Fin 2 → RLin q N) i a).eval env)
    (fun m hm => listFC_sound (fun v : RLin q N => v.eval env) _ _ (by simp) m env
      (fun j hj m' hs => by
        simp only [List.getElem_ofFn] at hs ⊢
        exact ringDotFC_sound hq _ _ m' env hs) hm) (fun Y m₂ hY h => ?_) h
  refine FormalCircuit.andThen_value (Q := fun o => laneAccEval r o env = _)
    (P := fun u' : RLin q N => u'.eval env = ∑ i, (c i).eval env * refreshSlacks (u.eval env) i)
    (fun m hm => refreshSlackFC_sound hq c u m env hm) (fun u' m₃ hu' h => ?_) h
  have hf := foldFC_sound hq r (κ := 0) (n := 0) Fin.elim0 Fin.elim0 RLin.zero Fin.elim0 Fin.elim0
    σ δ α RLin.zero F ρ m₃ env h
  simp only [accEval, Protocols.pointInst, execVerifier, Protocols.pointFoldInput,
    Protocols.sigmaVec, Protocols.PointAccInst.mk.injEq] at hf
  obtain ⟨-, -, -, hβ, he, -⟩ := hf
  rw [FormalCircuit.mapOut_output]
  simp only [laneAccEval]
  rw [hβ, he, hu']
  congr 1
  · funext a
    rw [eval_getD_rlin hcm _ a (by rw [List.length_ofFn]; exact a.isLt), List.getElem_ofFn,
      Finset.sum_apply]
    refine Finset.sum_congr rfl fun i _ => ?_
    rw [Pi.smul_apply, smul_eq_mul, eval_cons_rlin]
  · funext a
    rw [eval_getD_rlin hY _ a (by rw [List.length_ofFn]; exact a.isLt), List.getElem_ofFn,
      Finset.sum_apply]
    refine Finset.sum_congr rfl fun i _ => ?_
    rw [Pi.smul_apply, smul_eq_mul, eval_cons_rlin]
  · have hg : ∑ a : Fin (1 - 1), (Fin.elim0 a : RqC q N) * (RLin.zero : RLin q N).eval env ^
        ((a : ℕ) + 1) = 0 := Finset.sum_eq_zero fun a _ => a.elim0
    rw [hg, add_zero, zero_add]

theorem refreshFoldFC_assumptions {fresh : Fin κ → RLin q N} {cms : Fin K → Fin κ → RLin q N}
    {u : RLin q N} {Yf : Fin 2 → RLin q N} {Yc : Fin K → Fin 2 → RLin q N} {σ δ α : RLin q N}
    {c : Fin (K + 1) → RLin q N} {F : Fin t → RLin q N} {ρ : Fin (ℓ₀ + ℓ₁) → ELin q}
    {lam : Fin ℓ₂ → ELin q} {μ0 : ELin q} {Kw : Fin s → Fin N → ELin q} {m : ℕ}
    (hfresh : ∀ a, (fresh a).DependsBelow m) (hcms : ∀ j a, (cms j a).DependsBelow m)
    (hu : u.DependsBelow m) (hYf : ∀ a, (Yf a).DependsBelow m)
    (hYc : ∀ j a, (Yc j a).DependsBelow m) (hσ : σ.DependsBelow m) (hδ : δ.DependsBelow m)
    (hα : α.DependsBelow m) (hc : ∀ i, (c i).DependsBelow m) (hF : ∀ i, (F i).DependsBelow m)
    (hρ : ∀ j, (ρ j).DependsBelow m) (hlam : ∀ j, (lam j).DependsBelow m)
    (hμ : μ0.DependsBelow m) (hK : ∀ l k, (Kw l k).DependsBelow m) :
    (refreshFoldFC hq fresh cms u Yf Yc σ δ α c F ρ lam μ0 Kw).Assumptions m ∧
      LaneAccDepends ((refreshFoldFC hq fresh cms u Yf Yc σ δ α c F ρ lam μ0 Kw).main.output m)
        ((refreshFoldFC hq fresh cms u Yf Yc σ δ α c F ρ lam μ0 Kw).main.next m) := by
  have hL : ∀ (a : RLin q N) (m₀ m₁ : ℕ), a.DependsBelow m₀ → m₀ ≤ m₁ → a.DependsBelow m₁ :=
    fun _ _ _ h hm => h.mono hm
  have hcons : ∀ {n : ℕ} {x : Fin n → RLin q N} {xs : Fin K → Fin n → RLin q N},
      (∀ a, (x a).DependsBelow m) → (∀ j a, (xs j a).DependsBelow m) → ∀ i a,
        ((Fin.cons x xs : Fin (K + 1) → Fin n → RLin q N) i a).DependsBelow m := by
    intro n x xs hx hxs i a
    refine Fin.cases ?_ (fun j => ?_) i
    · rw [Fin.cons_zero]
      exact hx a
    · rw [Fin.cons_succ]
      exact hxs j a
  unfold refreshFoldFC
  refine FormalCircuit.andThen_assume (D₂ := fun o k => LaneAccDepends o k)
    (D₁ := fun L k => ∀ p ∈ L, RLin.DependsBelow p k)
    (listFC_assumptions (fun p k => RLin.DependsBelow p k) hL _ m fun cc hcc k hk => by
      obtain ⟨a, rfl⟩ := List.mem_ofFn.mp hcc
      exact ringDotFC_assumptions hq (fun i => (hc i).mono hk)
        fun i => (hcons hfresh hcms i a).mono hk) fun cm m₁ hm₁ hcm => ?_
  refine FormalCircuit.andThen_assume (D₂ := fun o k => LaneAccDepends o k)
    (D₁ := fun L k => ∀ p ∈ L, RLin.DependsBelow p k)
    (listFC_assumptions (fun p k => RLin.DependsBelow p k) hL _ m₁ fun cc hcc k hk => by
      obtain ⟨a, rfl⟩ := List.mem_ofFn.mp hcc
      exact ringDotFC_assumptions hq (fun i => (hc i).mono (by omega))
        fun i => (hcons hYf hYc i a).mono (by omega)) fun Y m₂ hm₂ hY => ?_
  refine FormalCircuit.andThen_assume (D₂ := fun o k => LaneAccDepends o k)
    (D₁ := fun (u' : RLin q N) k => u'.DependsBelow k)
    (refreshSlackFC_assumptions hq (fun i => (hc i).mono (by omega)) (hu.mono (by omega)))
    fun u' m₃ hm₃ hu' => ?_
  obtain ⟨hA, hD⟩ := foldFC_assumptions hq (κ := 0) (n := 0) (cm₀ := Fin.elim0)
    (cm₁ := Fin.elim0) (u₀ := RLin.zero) (Y₀ := Fin.elim0) (Y₁ := Fin.elim0) (c := RLin.zero)
    (m := m₃) (fun i => i.elim0) (fun i => i.elim0) (RLin.dependsBelow_zero _) (fun i => i.elim0)
    (fun i => i.elim0) (hσ.mono (by omega)) (hδ.mono (by omega)) (hα.mono (by omega))
    (RLin.dependsBelow_zero _) (fun i => (hF i).mono (by omega)) fun j => (hρ j).mono (by omega)
  have hle := (foldFC hq (κ := 0) (n := 0) Fin.elim0 Fin.elim0 RLin.zero Fin.elim0 Fin.elim0 σ δ α
    RLin.zero F ρ).le_next m₃
  refine ⟨hA, ?_⟩
  rw [FormalCircuit.mapOut_output, FormalCircuit.mapOut_next]
  exact ⟨fun a => (RLin.getD_zero_depends hcm a).mono (by omega), hD.2.1,
    fun j => (hlam j).mono (by omega), hμ.mono (by omega), fun l k => (hK l k).mono (by omega),
    fun a => (RLin.getD_zero_depends hY a).mono (by omega), hD.2.2.2.1, hD.2.2.2.2.1,
    hu'.mono hle⟩

theorem refreshFoldFC_noPre (fresh : Fin κ → RLin q N) (cms : Fin K → Fin κ → RLin q N)
    (u : RLin q N) (Yf : Fin 2 → RLin q N) (Yc : Fin K → Fin 2 → RLin q N) (σ δ α : RLin q N)
    (c : Fin (K + 1) → RLin q N) (F : Fin t → RLin q N) (ρ : Fin (ℓ₀ + ℓ₁) → ELin q)
    (lam : Fin ℓ₂ → ELin q) (μ0 : ELin q) (Kw : Fin s → Fin N → ELin q) :
    (refreshFoldFC hq fresh cms u Yf Yc σ δ α c F ρ lam μ0 Kw).NoPre := by
  have hl : ∀ {n : ℕ} (f : Fin n → FormalCircuit q (RLin q N)), (∀ i, (f i).NoPre) →
      (listFC (List.ofFn f)).NoPre := fun f hf m env => listFC_pre _ m env fun cc hcc => by
    obtain ⟨i, rfl⟩ := List.mem_ofFn.mp hcc
    exact hf i
  unfold refreshFoldFC
  exact FormalCircuit.andThen_noPre (hl _ fun _ => ringDotFC_noPre hq _ _) fun _ =>
    FormalCircuit.andThen_noPre (hl _ fun _ => ringDotFC_noPre hq _ _) fun _ =>
    FormalCircuit.andThen_noPre (refreshSlackFC_noPre hq c u) fun _ =>
    foldFC_noPre hq _ _ _ _ _ _ _ _ _ _ _

end ProtogaLattice.Exec.Circuit
