import ProtogaLattice.Implementation.Circuits.Rows.FinalParts
import ProtogaLattice.Implementation.Transcript.FiatShamir.StepParts

/-!
# DR-001's fold at `d = 1` as a formal circuit

Decision records: `paper/decisions/DR-018-recursive-verifier.md`, Phase 3e, and
`paper/decisions/DR-027-stacked-claims.md`, unit A5, which moved it here from `Circuit.Fold` so
that the stacked fold (`Circuit.StackFold`) builds on it without the merged step. The verifier's
output is DR-001's folded instance at `d = 1` (`Implementation.Folding.SlackFold.Computation.Basic`'s `execVerifier`) on the input
`pointFoldInput`, with the carried point: `cm + c cm'`, `x + c x'`, `β_l = σ^{2^l} + α δ^{2^l}`,
`e = Σ_i F_i α^{i+1}` and `u + c`. Every operation is a product in `R_q` (`Implementation.Circuits.Gadgets.RingMul`) or
linear.

* `sqChainFC t x`: `x^{2^l}` for `l < t`, `t − 1` squarings.
* `powChainFC a t cur`: `cur · a^i` for `i < t`, `t − 1` products.
* `foldFC`: the folded instance, `κ + n` products by `c`, two squaring chains, `t` products
  `α δ^{2^l}`, the powers of `α` and `t` products `F_i α^{i+1}`: 49 at v1. `foldFC_sound`: its
  values are `pointInst (execVerifier 1 (pointFoldInput …) δ α F 0 c) r`.
* `AccDepends`: every form of an accumulator of forms depends only on the columns below `m`
  (`foldFC_assumptions`).
-/

namespace ProtogaLattice.Exec.Circuit

open Fin.CommRing

variable {q : ℕ} [NeZero q] {μ : ℕ} [Fact q.Prime] [NeZero μ] (hq : 2 * μ < q)

/-! ## Powers -/

/-- `x^{2^l}` for `l < t`: `t − 1` squarings. -/
def sqChainFC : ℕ → RLin q μ → FormalCircuit q (List (RLin q μ))
  | 0, _ => FormalCircuit.pureFC []
  | 1, x => FormalCircuit.pureFC [x]
  | t + 2, x => (ringMulCircuit hq x x).andThen fun x2 => (sqChainFC (t + 1) x2).mapOut (x :: ·)

theorem sqChainFC_sound : ∀ (t : ℕ) (x : RLin q μ) (n : ℕ) (env : Env q),
    (sqChainFC hq t x).Spec n env →
      ((sqChainFC hq t x).main.output n).map (·.eval env) =
        List.ofFn fun l : Fin t => x.eval env ^ 2 ^ (l : ℕ)
  | 0, _, _, _, _ => rfl
  | 1, x, _, env, _ => by
    show [x.eval env] = [x.eval env ^ 2 ^ 0]
    rw [pow_zero, pow_one]
  | t + 2, x, n, env, h => by
    rw [sqChainFC] at h ⊢
    obtain ⟨hx2, hrest⟩ := (FormalCircuit.andThen_spec _ _ n env).mp h
    have hx2' : ((ringMulCircuit hq x x).main.output n).eval env = x.eval env * x.eval env := hx2
    rw [FormalCircuit.andThen_output, FormalCircuit.mapOut_output, List.map_cons,
      sqChainFC_sound (t + 1) _ _ env hrest, hx2']
    conv_rhs => rw [List.ofFn_succ]
    rw [Fin.val_zero, pow_zero, pow_one]
    congr 1
    refine List.ofFn_inj.mpr (funext fun l => ?_)
    rw [Fin.val_succ, pow_succ, pow_mul, sq, mul_pow]

theorem sqChainFC_assumptions : ∀ (t : ℕ) (x : RLin q μ) (n : ℕ), x.DependsBelow n →
    (sqChainFC hq t x).Assumptions n ∧
      ∀ p ∈ (sqChainFC hq t x).main.output n, p.DependsBelow ((sqChainFC hq t x).main.next n)
  | 0, _, _, _ => ⟨trivial, fun _ h => absurd h List.not_mem_nil⟩
  | 1, x, _, hx => ⟨trivial, fun p hp => by
      rw [List.mem_singleton.mp hp]
      exact hx⟩
  | t + 2, x, n, hx => by
    obtain ⟨hA, hD⟩ := ringMulCircuit_assume hq hx hx
    have hle := (ringMulCircuit hq x x).le_next n
    obtain ⟨hA', hD'⟩ := sqChainFC_assumptions (t + 1) _ _ hD
    rw [sqChainFC]
    refine ⟨⟨hA, hA'⟩, ?_⟩
    rw [FormalCircuit.andThen_output, FormalCircuit.andThen_next, FormalCircuit.mapOut_output,
      FormalCircuit.mapOut_next]
    intro p hp
    rcases List.mem_cons.mp hp with rfl | hp
    · exact hx.mono (hle.trans ((sqChainFC hq (t + 1) _).le_next _))
    · exact hD' p hp

/-- `cur · a^i` for `i < t`: `t − 1` products. -/
def powChainFC (a : RLin q μ) : ℕ → RLin q μ → FormalCircuit q (List (RLin q μ))
  | 0, _ => FormalCircuit.pureFC []
  | 1, cur => FormalCircuit.pureFC [cur]
  | t + 2, cur => (ringMulCircuit hq cur a).andThen fun nxt => (powChainFC a (t + 1) nxt).mapOut (cur :: ·)

theorem powChainFC_sound (a : RLin q μ) : ∀ (t : ℕ) (cur : RLin q μ) (n : ℕ) (env : Env q),
    (powChainFC hq a t cur).Spec n env →
      ((powChainFC hq a t cur).main.output n).map (·.eval env) =
        List.ofFn fun i : Fin t => cur.eval env * a.eval env ^ (i : ℕ)
  | 0, _, _, _, _ => rfl
  | 1, cur, _, env, _ => by
    show [cur.eval env] = [cur.eval env * a.eval env ^ 0]
    rw [pow_zero, mul_one]
  | t + 2, cur, n, env, h => by
    rw [powChainFC] at h ⊢
    obtain ⟨hn, hrest⟩ := (FormalCircuit.andThen_spec _ _ n env).mp h
    have hn' : ((ringMulCircuit hq cur a).main.output n).eval env = cur.eval env * a.eval env := hn
    rw [FormalCircuit.andThen_output, FormalCircuit.mapOut_output, List.map_cons,
      powChainFC_sound a (t + 1) _ _ env hrest, hn']
    conv_rhs => rw [List.ofFn_succ]
    rw [Fin.val_zero, pow_zero, mul_one]
    congr 1
    refine List.ofFn_inj.mpr (funext fun i => ?_)
    rw [Fin.val_succ, pow_succ', mul_assoc]

theorem powChainFC_assumptions (a : RLin q μ) : ∀ (t : ℕ) (cur : RLin q μ) (n : ℕ),
    a.DependsBelow n → cur.DependsBelow n →
      (powChainFC hq a t cur).Assumptions n ∧
        ∀ p ∈ (powChainFC hq a t cur).main.output n,
          p.DependsBelow ((powChainFC hq a t cur).main.next n)
  | 0, _, _, _, _ => ⟨trivial, fun _ h => absurd h List.not_mem_nil⟩
  | 1, cur, _, _, hc => ⟨trivial, fun p hp => by
      rw [List.mem_singleton.mp hp]
      exact hc⟩
  | t + 2, cur, n, ha, hc => by
    obtain ⟨hA, hD⟩ := ringMulCircuit_assume hq hc ha
    have hle := (ringMulCircuit hq cur a).le_next n
    obtain ⟨hA', hD'⟩ := powChainFC_assumptions a (t + 1) _ _ (ha.mono hle) hD
    rw [powChainFC]
    refine ⟨⟨hA, hA'⟩, ?_⟩
    rw [FormalCircuit.andThen_output, FormalCircuit.andThen_next, FormalCircuit.mapOut_output,
      FormalCircuit.mapOut_next]
    intro p hp
    rcases List.mem_cons.mp hp with rfl | hp
    · exact hc.mono (hle.trans ((powChainFC hq a (t + 1) _).le_next _))
    · exact hD' p hp

/-! ## The fold -/

variable {κ n t ℓ₁ : ℕ}

/-- DR-001's folded instance at `d = 1` on `pointFoldInput t cm₀ cm₁ u₀ Y₀ Y₁ σ` at `(δ, α, c)`,
with `F`, no `g`, and the carried point `rh`: `cm₀ + c cm₁`, `Y₀ + c Y₁`,
`β_l = σ^{2^l} + α δ^{2^l}`, `e = Σ_i F_i α^{i+1}` and `u₀ + c`. -/
def foldFC (cm₀ cm₁ : Fin κ → RLin q μ) (u₀ : RLin q μ) (Y₀ Y₁ : Fin n → RLin q μ)
    (σ δ α c : RLin q μ) (F : Fin t → RLin q μ) (rh : Fin ℓ₁ → ELin q) :
    FormalCircuit q (Protocols.PointAccInst (RLin q μ) (ELin q) κ ℓ₁ n t) :=
  (listFC (List.ofFn fun i : Fin κ => ringMulCircuit hq c (cm₁ i))).andThen fun ccm =>
  (listFC (List.ofFn fun i : Fin n => ringMulCircuit hq c (Y₁ i))).andThen fun cY =>
  (sqChainFC hq t σ).andThen fun Sσ =>
  (sqChainFC hq t δ).andThen fun Sδ =>
  (listFC (List.ofFn fun l : Fin t => ringMulCircuit hq α (Sδ.getD l RLin.one))).andThen fun αδ =>
  (powChainFC hq α t α).andThen fun Pα =>
  (listFC (List.ofFn fun i : Fin t => ringMulCircuit hq (F i) (Pα.getD i RLin.one))).mapOut fun Fα =>
    ⟨fun i => RLin.add (cm₀ i) (ccm.getD i RLin.zero), rh,
      fun i => RLin.add (Y₀ i) (cY.getD i RLin.zero),
      fun l => RLin.add (Sσ.getD l RLin.zero) (αδ.getD l RLin.zero), RLin.sum Fα, RLin.add u₀ c⟩

omit [Fact q.Prime] [NeZero μ] in
theorem eval_getD_rlin {L : List (RLin q μ)} {l : List (RqC q μ)} {env : Env q}
    (h : L.map (·.eval env) = l) (d : RLin q μ) (i : ℕ) (hi : i < l.length) :
    (L.getD i d).eval env = l[i] := by
  have hL : i < L.length := by rw [← List.length_map (f := fun v : RLin q μ => v.eval env), h]; exact hi
  rw [List.getD_eq_getElem _ _ hL, getElem_of_map_eq h i hL]

/-- The fold's values are DR-001's folded instance at `d = 1`, `pointInst (execVerifier …)`, with
the carried point. -/
theorem foldFC_sound (r : ℕ) [Fact (NonSquare q r)] (cm₀ cm₁ : Fin κ → RLin q μ) (u₀ : RLin q μ)
    (Y₀ Y₁ : Fin n → RLin q μ) (σ δ α c : RLin q μ) (F : Fin t → RLin q μ) (rh : Fin ℓ₁ → ELin q)
    (m : ℕ) (env : Env q) (h : (foldFC hq cm₀ cm₁ u₀ Y₀ Y₁ σ δ α c F rh).Spec m env) :
    accEval r ((foldFC hq cm₀ cm₁ u₀ Y₀ Y₁ σ δ α c F rh).main.output m) env =
      Protocols.pointInst (execVerifier 1 (Protocols.pointFoldInput t (fun i => (cm₀ i).eval env)
        (fun i => (cm₁ i).eval env) (u₀.eval env) (fun i => (Y₀ i).eval env)
        (fun i => (Y₁ i).eval env) (σ.eval env)) (δ.eval env) (α.eval env)
        (fun i => (F i).eval env) Fin.elim0 (c.eval env)) fun j => ((rh j).eval env : Fq2 q r) := by
  unfold foldFC at h ⊢
  refine FormalCircuit.andThen_value (Q := fun o => accEval r o env = _)
    (P := fun ccm : List (RLin q μ) => ccm.map (·.eval env) =
      List.ofFn fun i : Fin κ => c.eval env * (cm₁ i).eval env)
    (fun m hm => listFC_sound (fun v : RLin q μ => v.eval env) _ _ (by simp) m env
      (fun j hj m' hs => by
        simp only [List.getElem_ofFn] at hs ⊢
        exact hs) hm) (fun ccm m₁ hccm h => ?_) h
  refine FormalCircuit.andThen_value (Q := fun o => accEval r o env = _)
    (P := fun cY : List (RLin q μ) => cY.map (·.eval env) =
      List.ofFn fun i : Fin n => c.eval env * (Y₁ i).eval env)
    (fun m hm => listFC_sound (fun v : RLin q μ => v.eval env) _ _ (by simp) m env
      (fun j hj m' hs => by
        simp only [List.getElem_ofFn] at hs ⊢
        exact hs) hm) (fun cY m₂ hcY h => ?_) h
  refine FormalCircuit.andThen_value (Q := fun o => accEval r o env = _)
    (P := fun S : List (RLin q μ) => S.map (·.eval env) =
      List.ofFn fun l : Fin t => σ.eval env ^ 2 ^ (l : ℕ))
    (fun m hm => sqChainFC_sound hq t σ m env hm) (fun Sσ m₃ hSσ h => ?_) h
  refine FormalCircuit.andThen_value (Q := fun o => accEval r o env = _)
    (P := fun S : List (RLin q μ) => S.map (·.eval env) =
      List.ofFn fun l : Fin t => δ.eval env ^ 2 ^ (l : ℕ))
    (fun m hm => sqChainFC_sound hq t δ m env hm) (fun Sδ m₄ hSδ h => ?_) h
  refine FormalCircuit.andThen_value (Q := fun o => accEval r o env = _)
    (P := fun αδ : List (RLin q μ) => αδ.map (·.eval env) =
      List.ofFn fun l : Fin t => α.eval env * δ.eval env ^ 2 ^ (l : ℕ))
    (fun m hm => listFC_sound (fun v : RLin q μ => v.eval env) _ _ (by simp) m env
      (fun j hj m' hs => by
        simp only [List.getElem_ofFn] at hs ⊢
        have e := eval_getD_rlin hSδ RLin.one j (by simpa using hj)
        simp only [List.getElem_ofFn] at e
        rw [← e]
        exact hs) hm) (fun αδ m₅ hαδ h => ?_) h
  refine FormalCircuit.andThen_value (Q := fun o => accEval r o env = _)
    (P := fun P : List (RLin q μ) => P.map (·.eval env) =
      List.ofFn fun i : Fin t => α.eval env * α.eval env ^ (i : ℕ))
    (fun m hm => powChainFC_sound hq α t α m env hm) (fun Pα m₆ hPα h => ?_) h
  have hFα := listFC_sound (fun v : RLin q μ => v.eval env)
    (List.ofFn fun i : Fin t => ringMulCircuit hq (F i) (Pα.getD i RLin.one))
    (List.ofFn fun i : Fin t => (F i).eval env * (α.eval env * α.eval env ^ (i : ℕ))) (by simp) _ env
      (fun j hj m' hs => by
        simp only [List.getElem_ofFn] at hs ⊢
        have e := eval_getD_rlin hPα RLin.one j (by simpa using hj)
        simp only [List.getElem_ofFn] at e
        rw [← e]
        exact hs) h
  rw [FormalCircuit.mapOut_output]
  simp only [accEval, Protocols.pointInst, execVerifier, Protocols.pointFoldInput,
    Protocols.sigmaVec]
  congr 1
  · funext i
    rw [RLin.eval_add, eval_getD_rlin hccm _ i (by simp), List.getElem_ofFn, Pi.add_apply,
      Pi.smul_apply, smul_eq_mul]
  · funext i
    rw [RLin.eval_add, eval_getD_rlin hcY _ i (by simp), List.getElem_ofFn, Pi.add_apply,
      Pi.smul_apply, smul_eq_mul]
  · funext l
    rw [RLin.eval_add, eval_getD_rlin hSσ _ l (by simp), eval_getD_rlin hαδ _ l (by simp),
      List.getElem_ofFn, List.getElem_ofFn]
  · have hg : ∑ a : Fin (1 - 1), (Fin.elim0 a : RqC q μ) * c.eval env ^ ((a : ℕ) + 1) = 0 :=
      Finset.sum_eq_zero fun a _ => a.elim0
    rw [RLin.eval_sum, hFα, List.sum_ofFn, hg, add_zero, zero_add]
    refine Finset.sum_congr rfl fun i _ => ?_
    rw [pow_succ']
  · rw [RLin.eval_add]

theorem sqChainFC_pre : ∀ (t : ℕ) (x : RLin q μ) (k : ℕ) (env : Env q), (sqChainFC hq t x).Pre k env
  | 0, _, _, _ => trivial
  | 1, _, _, _ => trivial
  | t + 2, x, k, env => by
    rw [sqChainFC]
    exact ⟨trivial, sqChainFC_pre (t + 1) _ _ _⟩

theorem powChainFC_pre (a : RLin q μ) : ∀ (t : ℕ) (cur : RLin q μ) (k : ℕ) (env : Env q),
    (powChainFC hq a t cur).Pre k env
  | 0, _, _, _ => trivial
  | 1, _, _, _ => trivial
  | t + 2, cur, k, env => by
    rw [powChainFC]
    exact ⟨trivial, powChainFC_pre a (t + 1) _ _ _⟩

/-- Every form of an accumulator of forms depends only on the columns below `m`. -/
def AccDepends (inst : Protocols.PointAccInst (RLin q μ) (ELin q) κ ℓ₁ n t) (m : ℕ) : Prop :=
  (∀ i, (inst.cm i).DependsBelow m) ∧ (∀ j, (inst.r j).DependsBelow m) ∧
    (∀ i, (inst.Y i).DependsBelow m) ∧ (∀ l, (inst.β l).DependsBelow m) ∧
      inst.e.DependsBelow m ∧ inst.u.DependsBelow m

omit [Fact q.Prime] [NeZero μ] in
theorem RLin.getD_zero_depends {P : List (RLin q μ)} {m : ℕ} (h : ∀ p ∈ P, p.DependsBelow m)
    (i : ℕ) : (P.getD i RLin.zero).DependsBelow m := by
  by_cases hi : i < P.length
  · rw [List.getD_eq_getElem _ _ hi]
    exact h _ (List.getElem_mem hi)
  · rw [List.getD_eq_default _ _ (by omega)]
    exact RLin.dependsBelow_zero m

theorem foldFC_assumptions {cm₀ cm₁ : Fin κ → RLin q μ} {u₀ : RLin q μ} {Y₀ Y₁ : Fin n → RLin q μ}
    {σ δ α c : RLin q μ} {F : Fin t → RLin q μ} {rh : Fin ℓ₁ → ELin q} {m : ℕ}
    (hcm₀ : ∀ i, (cm₀ i).DependsBelow m) (hcm₁ : ∀ i, (cm₁ i).DependsBelow m)
    (hu₀ : u₀.DependsBelow m) (hY₀ : ∀ i, (Y₀ i).DependsBelow m) (hY₁ : ∀ i, (Y₁ i).DependsBelow m)
    (hσ : σ.DependsBelow m) (hδ : δ.DependsBelow m) (hα : α.DependsBelow m) (hc : c.DependsBelow m)
    (hF : ∀ i, (F i).DependsBelow m) (hrh : ∀ j, (rh j).DependsBelow m) :
    (foldFC hq cm₀ cm₁ u₀ Y₀ Y₁ σ δ α c F rh).Assumptions m ∧
      AccDepends ((foldFC hq cm₀ cm₁ u₀ Y₀ Y₁ σ δ α c F rh).main.output m)
        ((foldFC hq cm₀ cm₁ u₀ Y₀ Y₁ σ δ α c F rh).main.next m) := by
  have hL : ∀ (a : RLin q μ) (m₀ m₁ : ℕ), a.DependsBelow m₀ → m₀ ≤ m₁ → a.DependsBelow m₁ :=
    fun _ _ _ h hm => h.mono hm
  unfold foldFC
  refine FormalCircuit.andThen_assume (D₂ := AccDepends)
    (D₁ := fun L k => ∀ p ∈ L, RLin.DependsBelow p k)
    (listFC_assumptions (fun p k => RLin.DependsBelow p k) hL _ m fun cc hcc k hk => by
      obtain ⟨i, rfl⟩ := List.mem_ofFn.mp hcc
      exact ringMulCircuit_assume hq (hc.mono hk) ((hcm₁ i).mono hk)) fun ccm m₁ hm₁ hccm => ?_
  refine FormalCircuit.andThen_assume (D₂ := AccDepends)
    (D₁ := fun L k => ∀ p ∈ L, RLin.DependsBelow p k)
    (listFC_assumptions (fun p k => RLin.DependsBelow p k) hL _ m₁ fun cc hcc k hk => by
      obtain ⟨i, rfl⟩ := List.mem_ofFn.mp hcc
      exact ringMulCircuit_assume hq (hc.mono (by omega)) ((hY₁ i).mono (by omega)))
    fun cY m₂ hm₂ hcY => ?_
  refine FormalCircuit.andThen_assume (D₂ := AccDepends)
    (D₁ := fun L k => ∀ p ∈ L, RLin.DependsBelow p k)
    (sqChainFC_assumptions hq t σ m₂ (hσ.mono (by omega))) fun Sσ m₃ hm₃ hSσ => ?_
  refine FormalCircuit.andThen_assume (D₂ := AccDepends)
    (D₁ := fun L k => ∀ p ∈ L, RLin.DependsBelow p k)
    (sqChainFC_assumptions hq t δ m₃ (hδ.mono (by omega))) fun Sδ m₄ hm₄ hSδ => ?_
  refine FormalCircuit.andThen_assume (D₂ := AccDepends)
    (D₁ := fun L k => ∀ p ∈ L, RLin.DependsBelow p k)
    (listFC_assumptions (fun p k => RLin.DependsBelow p k) hL _ m₄ fun cc hcc k hk => by
      obtain ⟨l, rfl⟩ := List.mem_ofFn.mp hcc
      exact ringMulCircuit_assume hq (hα.mono (by omega)) ((RLin.getD_depends hSδ l).mono hk))
    fun αδ m₅ hm₅ hαδ => ?_
  refine FormalCircuit.andThen_assume (D₂ := AccDepends)
    (D₁ := fun L k => ∀ p ∈ L, RLin.DependsBelow p k)
    (powChainFC_assumptions hq α t α m₅ (hα.mono (by omega)) (hα.mono (by omega)))
    fun Pα m₆ hm₆ hPα => ?_
  obtain ⟨hA, hD⟩ := listFC_assumptions (fun p k => RLin.DependsBelow p k) hL
    (List.ofFn fun i : Fin t => ringMulCircuit hq (F i) (Pα.getD i RLin.one)) m₆ fun cc hcc k hk => by
      obtain ⟨i, rfl⟩ := List.mem_ofFn.mp hcc
      exact ringMulCircuit_assume hq ((hF i).mono (by omega)) ((RLin.getD_depends hPα i).mono hk)
  have hle := (listFC (List.ofFn fun i : Fin t =>
    ringMulCircuit hq (F i) (Pα.getD i RLin.one))).le_next m₆
  refine ⟨hA, ?_⟩
  rw [FormalCircuit.mapOut_output, FormalCircuit.mapOut_next]
  refine ⟨fun i => ((hcm₀ i).mono (by omega)).add ((RLin.getD_zero_depends hccm i).mono (by omega)),
    fun j => (hrh j).mono (by omega),
    fun i => ((hY₀ i).mono (by omega)).add ((RLin.getD_zero_depends hcY i).mono (by omega)),
    fun l => ((RLin.getD_zero_depends hSσ l).mono (by omega)).add
      ((RLin.getD_zero_depends hαδ l).mono (by omega)),
    RLin.dependsBelow_sum _ hD, (hu₀.mono (by omega)).add (hc.mono (by omega))⟩

theorem foldFC_noPre (cm₀ cm₁ : Fin κ → RLin q μ) (u₀ : RLin q μ) (Y₀ Y₁ : Fin n → RLin q μ)
    (σ δ α c : RLin q μ) (F : Fin t → RLin q μ) (rh : Fin ℓ₁ → ELin q) :
    (foldFC hq cm₀ cm₁ u₀ Y₀ Y₁ σ δ α c F rh).NoPre := by
  have hring : ∀ x y : RLin q μ, (ringMulCircuit hq x y).NoPre := fun _ _ _ _ => trivial
  have hlist : ∀ cs : List (FormalCircuit q (RLin q μ)), (∀ c ∈ cs, c.NoPre) → (listFC cs).NoPre :=
    fun cs h k env => listFC_pre cs k env fun c hc => h c hc
  have hsq : ∀ t' x, (sqChainFC hq t' x).NoPre := fun t' x k env => sqChainFC_pre hq t' x k env
  have hpow : ∀ t' cur, (powChainFC hq α t' cur).NoPre := fun t' cur k env =>
    powChainFC_pre hq α t' cur k env
  have hl : ∀ {k : ℕ} (f : Fin k → FormalCircuit q (RLin q μ)), (∀ i, (f i).NoPre) →
      (listFC (List.ofFn f)).NoPre := fun f hf => hlist _ fun c hc => by
    obtain ⟨i, rfl⟩ := List.mem_ofFn.mp hc
    exact hf i
  unfold foldFC
  refine FormalCircuit.andThen_noPre (hl _ fun _ => hring _ _) fun _ =>
    FormalCircuit.andThen_noPre (hl _ fun _ => hring _ _) fun _ =>
    FormalCircuit.andThen_noPre (hsq _ _) fun _ =>
    FormalCircuit.andThen_noPre (hsq _ _) fun _ =>
    FormalCircuit.andThen_noPre (hl _ fun _ => hring _ _) fun _ =>
    FormalCircuit.andThen_noPre (hpow _ _) fun _ => fun k env => hl _ (fun _ => hring _ _) k env

end ProtogaLattice.Exec.Circuit
