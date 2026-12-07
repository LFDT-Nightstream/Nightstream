
import ProtogaLattice.Implementation.Circuits.Lane.Weights
import ProtogaLattice.Implementation.Circuits.Stack.Final
import ProtogaLattice.Implementation.Circuits.Gadgets.LanePublic

/-!
# DR-030's checks over `E` on the lane cube, as a formal circuit

Decision record: `paper/decisions/DR-030-hybrid-encoding.md`, unit H4, as DR-027's
`Implementation.Circuits.Stack.Final`. The verifier on the lane cube runs the sum-check's claims from `γ² v_acc`
of the input accumulator's linear equation through the round messages, compares the last with the
final check on the values, and checks `λ⃗` for both instances, `Implementation.Folding.Lane.Computation.Verifier`'s `laneHolds`.
It also computes the output's multipliers `(μ'_0, K')`.

* `laneFinalVFC`: `laneFinalVC`, DR-027's `finalVFC` with the public values at the whole point `r'`,
  for a CCS whose rows are the lanes (`laneFinalVFC_sound`, `laneFinalVFC_complete`).
* `LaneAccDepends`: every form of an accumulator in generator form depends only on the columns
  below a point (`laneAccEval_agree`).
* `laneValuesFC`: the `eq` tables over `r'_lo` and `β_lo`, the `pow` table of `β` and `γ²`; `v_acc`
  (`laneVAccFC`); the round chain; the final check on the values (`laneFinalVFC`); the input's
  weights `ω` (`laneOmegaFC`); the output's `μ'_0` (`accWtFC` at `l = 0`) and `K'` (`laneWtKFC`);
  and the `eq` table over `λ⃗` (`laneValuesFC_sound`).
* `laneCheckFC`: the values, then, enabled by `e`, the last claim equal to the final value and the
  check of `λ⃗` for each instance. Its result is `(μ'_0, K')`. `laneCheckFC_sound`: with `e ≠ 0` its
  rows give `laneHolds` on the inputs' values. `laneCheckFC_complete`: when `e = 0` or `laneHolds`
  accepts the inputs' values, the prover's assignment satisfies every row and changes only the
  check's columns.
-/

namespace ProtogaLattice.Exec.Circuit

variable {q : ℕ} [NeZero q] [Fact (Odd q)] (r : ℕ)

/-! ## The final value -/

section FinalValues

variable {ℓ₀ ℓ₁ ℓz s : ℕ}

/-- `laneFinalVC`, DR-030's final check on the values `v_1` of the fresh input's readings and `v_0`
of the accumulator's, from `γ²`: `eq(r', α)(NC(v_{1,0}) + γ Σ_j c_j ∏_{l ∈ S_j} (v_{1,l} +
P_l(r'))) + γ² v_0`, DR-027's `finalVFC` with the public values at the whole point `r'`, for a CCS
whose rows are the lanes. -/
def laneFinalVFC (b : ℕ) (cs : FqCCS q (2 ^ (ℓ₀ + ℓ₁)) (2 ^ ℓz) s) (Tρ : List (ELin q)) (x : Fin (cs.w + cs.w) → Lin q)
    (α ρ : Fin (ℓ₀ + ℓ₁) → ELin q) (γ γ2 : ELin q) (v1 : Fin (s + 1) → ELin q) (v0 : ELin q) :
    FormalCircuit q (ELin q) :=
  (ncFC r b (v1 0)).andThen fun nc =>
  (listFC (List.ofFn fun l : Fin s => lanePubFC r Tρ x ρ ((cs.mats l).filter fun c => cs.isPub c.col))).andThen
    fun pv =>
  (termsFC r (fun l => (v1 l.succ).add (pv.getD l ELin.zero)) cs.terms).andThen fun comb =>
  (eMulCircuit r γ comb).andThen fun gc =>
  (eqFC r (List.ofFn fun j => (α j, ρ j))).andThen fun e =>
  (eMulCircuit r e (nc.add gc)).andThen fun f₁ =>
  (eMulCircuit r γ2 v0).mapOut f₁.add

/-- With `γ2` at `γ²`, the rows give `finalVC` on the inputs' values. -/
theorem laneFinalVFC_sound [Fact q.Prime] [Fact (NonSquare q r)] (b : ℕ)
    (cs : FqCCS q (2 ^ (ℓ₀ + ℓ₁)) (2 ^ ℓz) s) (Tρ : List (ELin q)) (x : Fin (cs.w + cs.w) → Lin q)
    (α ρ : Fin (ℓ₀ + ℓ₁) → ELin q) (γ γ2 : ELin q) (v1 : Fin (s + 1) → ELin q) (v0 : ELin q)
    (n : ℕ) (env : Env q) (hγ2 : (γ2.eval env : Fq2 q r) = γ.eval env ^ 2)
    (hTρ : Tρ.map (fun a => (a.eval env : Fq2 q r)) =
      (eqVec fun j : Fin ℓ₀ => (ρ (Fin.castAdd ℓ₁ j)).eval env).toList)
    (h : (laneFinalVFC r b cs Tρ x α ρ γ γ2 v1 v0).Spec n env) :
    (((laneFinalVFC r b cs Tρ x α ρ γ γ2 v1 v0).main.output n).eval env : Fq2 q r) =
      laneFinalVC b cs (fun i => (x i).eval env) (fun j => (α j).eval env) (γ.eval env)
        (fun j => (ρ j).eval env) (fun l => (v1 l).eval env) (v0.eval env) := by
  unfold laneFinalVFC at h ⊢
  refine andThen_eval r (fun nc : ELin q => (nc.eval env : Fq2 q r) =
      Protocols.ncTheta b 1 fun _ : Fin 1 => ((v1 0).eval env : Fq2 q r))
    (fun m hm => ncFC_sound r b (v1 0) m env hm) (fun nc m hnc h => ?_) h
  refine andThen_eval r (fun pv : List (ELin q) => pv.map (fun p => (p.eval env : Fq2 q r)) =
      List.ofFn fun l : Fin s =>
        pubValC cs (fun i => (x i).eval env) (fun j => (ρ j).eval env) l)
    (fun m hm => listFC_sound (fun p : ELin q => (p.eval env : Fq2 q r)) _ _ (by simp) m env
      (fun j hj m' hs => by
        simp only [List.getElem_ofFn] at hs ⊢
        exact lanePubFC_sound r cs Tρ x ρ _ hTρ hs) hm)
    (fun pv m hpv h => ?_) h
  have hpvl : pv.length = s := by
    rw [← List.length_map (f := fun p : ELin q => (p.eval env : Fq2 q r)), hpv, List.length_ofFn]
  refine andThen_eval r (fun comb : ELin q => (comb.eval env : Fq2 q r) = combineC cs fun l =>
      (v1 l.succ).eval env +
        pubValC cs (fun i => (x i).eval env) (fun j => (ρ j).eval env) l)
    (fun m hm => by
      rw [combine_sound r cs _ m env hm]
      congr 1
      funext l
      rw [ELin.eval_add, eval_getD_of_map r env hpv l (by rw [hpvl]; exact l.isLt),
        List.getElem_ofFn])
    (fun comb m hcomb h => ?_) h
  refine andThen_eval r (fun gc : ELin q => (gc.eval env : Fq2 q r) = γ.eval env * comb.eval env)
    (fun m hm => by
      show (((eMul r γ comb).output m).eval env : Fq2 q r) = γ.eval env * comb.eval env
      exact hm) (fun gc m hgc h => ?_) h
  refine andThen_eval r (fun e : ELin q => (e.eval env : Fq2 q r) =
      Protocols.eqVal (fun j => (α j).eval env) (fun j => (ρ j).eval env))
    (fun m hm => eq_sound r α ρ m env hm) (fun e m he h => ?_) h
  refine andThen_eval r (fun f₁ : ELin q => (f₁.eval env : Fq2 q r) =
      e.eval env * (nc.add gc).eval env)
    (fun m hm => by
      show (((eMul r e (nc.add gc)).output m).eval env : Fq2 q r) =
        e.eval env * (nc.add gc).eval env
      exact hm) (fun f₁ m hf₁ h => ?_) h
  have hf₂ : (((eMulCircuit r γ2 v0).main.output m).eval env : Fq2 q r) =
      γ2.eval env * v0.eval env := h
  rw [FormalCircuit.mapOut_output, ELin.eval_add, hf₁, hf₂, ELin.eval_add, he, hnc, hgc, hcomb,
    hγ2]
  rfl

theorem laneFinalVFC_assumptions (b : ℕ) (cs : FqCCS q (2 ^ (ℓ₀ + ℓ₁)) (2 ^ ℓz) s)
    {Tρ : List (ELin q)} {x : Fin (cs.w + cs.w) → Lin q} {α ρ : Fin (ℓ₀ + ℓ₁) → ELin q} {γ γ2 : ELin q}
    {v1 : Fin (s + 1) → ELin q} {v0 : ELin q} {n : ℕ} (hTρ : ∀ a ∈ Tρ, a.DependsBelow n)
    (hx : ∀ i, (x i).DependsBelow n)
    (hα : ∀ j, (α j).DependsBelow n) (hρ : ∀ j, (ρ j).DependsBelow n) (hγ : γ.DependsBelow n)
    (hγ2 : γ2.DependsBelow n) (hv1 : ∀ l, (v1 l).DependsBelow n) (hv0 : v0.DependsBelow n) :
    (laneFinalVFC r b cs Tρ x α ρ γ γ2 v1 v0).Assumptions n ∧
      ((laneFinalVFC r b cs Tρ x α ρ γ γ2 v1 v0).main.output n).DependsBelow
        ((laneFinalVFC r b cs Tρ x α ρ γ γ2 v1 v0).main.next n) := by
  unfold laneFinalVFC
  refine FormalCircuit.andThen_assume (D₁ := fun o m => ELin.DependsBelow o m)
    (ncFC_assumptions r b (hv1 0)) fun nc m₁ hm₁ hnc => ?_
  refine FormalCircuit.andThen_assume (D₁ := fun pv m => ∀ p ∈ pv, ELin.DependsBelow p m)
    (listFC_assumptions (fun o m => ELin.DependsBelow o m) (fun _ _ _ h hm => h.mono hm) _ m₁
      fun c hc m₂ hm₂ => ?_) fun pv m₂ hm₂ hpv => ?_
  · obtain ⟨l, rfl⟩ := List.mem_ofFn.mp hc
    exact lanePubFC_assumptions r Tρ x ρ _ (fun a ha => (hTρ a ha).mono (by omega))
      (fun i => (hx i).mono (by omega)) fun j => (hρ j).mono (by omega)
  refine FormalCircuit.andThen_assume (D₁ := fun o m => ELin.DependsBelow o m)
    (termsFC_assumptions r _ cs.terms m₂ fun l =>
      ((hv1 l.succ).mono (by omega)).add (getD_depends hpv l)) fun comb m₃ hm₃ hcomb => ?_
  refine FormalCircuit.andThen_assume (D₁ := fun o m => ELin.DependsBelow o m)
    (eMulCircuit_assume r (hγ.mono (by omega)) hcomb) fun gc m₄ hm₄ hgc => ?_
  refine FormalCircuit.andThen_assume (D₁ := fun o m => ELin.DependsBelow o m)
    (eqFC_assumptions r _ m₄ fun p hp => by
      obtain ⟨j, rfl⟩ := List.mem_ofFn.mp hp
      exact ⟨(hα j).mono (by omega), (hρ j).mono (by omega)⟩) fun e m₅ hm₅ he => ?_
  refine FormalCircuit.andThen_assume (D₁ := fun o m => ELin.DependsBelow o m)
    (eMulCircuit_assume r he ((hnc.mono (by omega)).add (hgc.mono hm₅))) fun f₁ m₆ hm₆ hf₁ => ?_
  refine ⟨⟨hγ2.mono (by omega), hv0.mono (by omega)⟩, ?_⟩
  rw [FormalCircuit.mapOut_output, FormalCircuit.mapOut_next, eMulCircuit_next]
  exact (hf₁.mono (by omega)).add (eMul_output_depends r γ2 v0 m₆)

theorem laneFinalVFC_noPre (b : ℕ) (cs : FqCCS q (2 ^ (ℓ₀ + ℓ₁)) (2 ^ ℓz) s) (Tρ : List (ELin q)) (x : Fin (cs.w + cs.w) → Lin q)
    (α ρ : Fin (ℓ₀ + ℓ₁) → ELin q) (γ γ2 : ELin q) (v1 : Fin (s + 1) → ELin q) (v0 : ELin q) :
    (laneFinalVFC r b cs Tρ x α ρ γ γ2 v1 v0).NoPre := by
  unfold laneFinalVFC
  refine FormalCircuit.andThen_noPre (fun m env => prodFC_pre r _ m env) fun _ => ?_
  refine FormalCircuit.andThen_noPre (listFC_noPre_ofFn _ fun _ m env =>
    lanePubFC_noPre r Tρ x ρ _ m env) fun _ => ?_
  refine FormalCircuit.andThen_noPre (fun m env => termsFC_pre r _ _ m env) fun _ => ?_
  refine FormalCircuit.andThen_noPre (eMulCircuit_noPre r _ _) fun _ => ?_
  refine FormalCircuit.andThen_noPre (fun m env => eqFC_pre r _ m env) fun _ => ?_
  refine FormalCircuit.andThen_noPre (eMulCircuit_noPre r _ _) fun _ => ?_
  exact fun m env => eMulCircuit_noPre r γ2 v0 m env

/-- The final check's prover makes every row hold, and changes only its own columns. -/
theorem laneFinalVFC_complete (b : ℕ) (cs : FqCCS q (2 ^ (ℓ₀ + ℓ₁)) (2 ^ ℓz) s)
    {Tρ : List (ELin q)} {x : Fin (cs.w + cs.w) → Lin q} {α ρ : Fin (ℓ₀ + ℓ₁) → ELin q} {γ γ2 : ELin q}
    {v1 : Fin (s + 1) → ELin q} {v0 : ELin q} {n : ℕ} (hTρ : ∀ a ∈ Tρ, a.DependsBelow n)
    (hx : ∀ i, (x i).DependsBelow n)
    (hα : ∀ j, (α j).DependsBelow n) (hρ : ∀ j, (ρ j).DependsBelow n) (hγ : γ.DependsBelow n)
    (hγ2 : γ2.DependsBelow n) (hv1 : ∀ l, (v1 l).DependsBelow n) (hv0 : v0.DependsBelow n)
    (env : Env q) :
    AgreesOutside env (fill ((laneFinalVFC r b cs Tρ x α ρ γ γ2 v1 v0).main.ops n) env) n
        (width ((laneFinalVFC r b cs Tρ x α ρ γ γ2 v1 v0).main.ops n)) ∧
      RowsHold (fill ((laneFinalVFC r b cs Tρ x α ρ γ γ2 v1 v0).main.ops n) env)
        (rows ((laneFinalVFC r b cs Tρ x α ρ γ γ2 v1 v0).main.ops n)) :=
  (laneFinalVFC r b cs Tρ x α ρ γ γ2 v1 v0).complete n env
    (laneFinalVFC_assumptions r b cs hTρ hx hα hρ hγ hγ2 hv1 hv0).1
    (laneFinalVFC_noPre r b cs Tρ x α ρ γ γ2 v1 v0 n env)

end FinalValues

/-! ## Accumulators of forms in generator form -/

section Depends

variable {N κ ℓ₀ ℓ₁ s ℓ₂ t : ℕ}

omit [Fact (Odd q)] in
/-- Every form of an accumulator in generator form depends only on the columns below `m`. -/
def LaneAccDepends (a : LaneAccC (RLin q N) (ELin q) κ ℓ₀ ℓ₁ s ℓ₂ t N) (m : ℕ) : Prop :=
  (∀ i, (a.cm i).DependsBelow m) ∧ (∀ j, (a.r j).DependsBelow m) ∧
    (∀ j, (a.lam j).DependsBelow m) ∧ a.μ0.DependsBelow m ∧
    (∀ j t, (a.K j t).DependsBelow m) ∧ (∀ c, (a.Y c).DependsBelow m) ∧
    (∀ l, (a.β l).DependsBelow m) ∧ a.e.DependsBelow m ∧ a.u.DependsBelow m

omit [Fact (Odd q)] in
theorem LaneAccDepends.mono {a : LaneAccC (RLin q N) (ELin q) κ ℓ₀ ℓ₁ s ℓ₂ t N} {m m' : ℕ}
    (h : LaneAccDepends a m) (hm : m ≤ m') : LaneAccDepends a m' :=
  ⟨fun i => (h.1 i).mono hm, fun j => (h.2.1 j).mono hm, fun j => (h.2.2.1 j).mono hm,
    h.2.2.2.1.mono hm, fun j t => (h.2.2.2.2.1 j t).mono hm,
    fun c => (h.2.2.2.2.2.1 c).mono hm, fun l => (h.2.2.2.2.2.2.1 l).mono hm,
    h.2.2.2.2.2.2.2.1.mono hm, h.2.2.2.2.2.2.2.2.mono hm⟩

omit [Fact (Odd q)] in
theorem laneAccEval_agree {a : LaneAccC (RLin q N) (ELin q) κ ℓ₀ ℓ₁ s ℓ₂ t N} {m : ℕ}
    (ha : LaneAccDepends a m) {E env : Env q} (h : ∀ i < m, E i = env i) :
    laneAccEval r a E = laneAccEval r a env := by
  obtain ⟨hcm, hr, hlam, hμ, hK, hY, hβ, he, hu⟩ := ha
  simp only [laneAccEval, fun i => rLin_eval_agree (hcm i) h, fun j => eLin_eval_agree r (hr j) h,
    fun j => eLin_eval_agree r (hlam j) h, eLin_eval_agree r hμ h,
    fun j t => eLin_eval_agree r (hK j t) h, fun c => rLin_eval_agree (hY c) h,
    fun l => rLin_eval_agree (hβ l) h, rLin_eval_agree he h, rLin_eval_agree hu h]

end Depends

/-- `(0 + 1) · 2 ≤ (s + 1) · 2`: the witness claim's two weights come first. -/
theorem laneW0_le (s : ℕ) : (0 + 1) * 2 ≤ (s + 1) * 2 := by omega

/-! ## The values -/

section Values

variable {N κ ℓ₀ ℓ₁ ℓz s ℓ₂ t M : ℕ} [Fact q.Prime] [NeZero N] (hq : 2 * N < q)
  (idx : (Fin ℓ₀ → Bool) ≃ Fin M) (bits : Fin (s + 2) ↪ (Fin ℓ₂ → Bool))

/-- DR-030's verifier's values over `E`, for the input accumulator `a` in generator form: the `eq`
tables over `r'_lo` and `β_lo`, the `pow` table of `β` and `γ²` once; the last claim from
`γ² v_acc` through the rounds' messages `ms` at the challenges `ρ`; the final check on the values
`v_1` and `v_0`; the output's multipliers `μ'_0` (DR-027's `accWtFC` at `l = 0`) and `K'`
(`laneWtKFC`) from the input's weights `ω`; and the `eq` table over `λ⃗`. -/
def laneValuesFC [Fact (NonSquare q r)] (b : ℕ) (cs : FqCCS q (2 ^ (ℓ₀ + ℓ₁)) (2 ^ ℓz) s)
    (x : Fin (cs.w + cs.w) → Lin q) (a : LaneAccC (RLin q N) (ELin q) κ ℓ₀ ℓ₁ s ℓ₂ t N)
    (α : Fin (ℓ₀ + ℓ₁) → ELin q) (βlo : Fin ℓ₀ → ELin q) (γ : ELin q) (ρ : Fin (ℓ₀ + ℓ₁) → ELin q)
    (lam : Fin ℓ₂ → ELin q) (ms : Fin (ℓ₀ + ℓ₁) → List (ELin q)) (v1 v0 : Fin (s + 2) → ELin q) :
    FormalCircuit q (ELin q × ELin q × (ELin q × (Fin s → Fin N → ELin q)) × List (ELin q)) :=
  (eqVecFC r ℓ₀ fun j => ρ (Fin.castAdd ℓ₁ j)).andThen fun Tρ =>
  (eqVecFC r ℓ₀ βlo).andThen fun Tβ =>
  (powTabFC hq t a.β).andThen fun P =>
  (eMulCircuit r γ γ).andThen fun g2 =>
  (laneVAccFC hq idx Tβ a P).andThen fun va =>
  (eMulCircuit r g2 va).andThen fun c₀ =>
  (chainFC r c₀ (List.ofFn fun i => (ms i, ρ i))).andThen fun claim =>
  (laneFinalVFC r b cs Tρ x α ρ γ g2 (fun l => v1 l.castSucc) (v0 (Fin.last _))).andThen fun fin =>
  (laneOmegaFC r hq idx bits a P).andThen fun ω =>
  (accWtFC (s := 0) r hq idx Tρ Tβ (fun i => ω (Fin.castLE (laneW0_le s) i))
    (fun j => a.r (Fin.natAdd ℓ₀ j)) ρ).andThen fun μ =>
  (laneWtKFC r hq idx Tβ ω a.r ρ).andThen fun K' =>
  (eqVecFC r ℓ₂ lam).mapOut fun Tlam => (claim, fin, (μ 0, K'), Tlam)

/-- With `t ≥ 1`, the values are the executable verifier's: the last claim from `γ² v_acc` of the
input's linear equation, `laneFinalVC` on the values, the output's multipliers `laneWt0C` and
`laneWtKC`, and `eqVec λ⃗`. -/
theorem laneValuesFC_sound [Fact (NonSquare q r)] (ht : 1 ≤ t) (b : ℕ)
    (cs : FqCCS q (2 ^ (ℓ₀ + ℓ₁)) (2 ^ ℓz) s) (x : Fin (cs.w + cs.w) → Lin q)
    (a : LaneAccC (RLin q N) (ELin q) κ ℓ₀ ℓ₁ s ℓ₂ t N) (α : Fin (ℓ₀ + ℓ₁) → ELin q)
    (βlo : Fin ℓ₀ → ELin q) (γ : ELin q) (ρ : Fin (ℓ₀ + ℓ₁) → ELin q) (lam : Fin ℓ₂ → ELin q)
    (ms : Fin (ℓ₀ + ℓ₁) → List (ELin q)) (v1 v0 : Fin (s + 2) → ELin q) (n : ℕ) (env : Env q)
    (h : (laneValuesFC r hq idx bits b cs x a α βlo γ ρ lam ms v1 v0).Spec n env) :
    (((laneValuesFC r hq idx bits b cs x a α βlo γ ρ lam ms v1 v0).main.output n).1.eval env :
        Fq2 q r) =
      roundClaim (fun i => (ms i).map (·.eval env)) (fun j => (ρ j).eval env)
        ((γ.eval env : Fq2 q r) ^ 2 * vAccLC idx (fun j => (βlo j).eval env)
          (laneToLinC idx bits (laneAccEval r a env)).c0) (ℓ₀ + ℓ₁) le_rfl ∧
    (((laneValuesFC r hq idx bits b cs x a α βlo γ ρ lam ms v1 v0).main.output n).2.1.eval env :
        Fq2 q r) =
      laneFinalVC b cs (fun i => (x i).eval env) (fun j => (α j).eval env) (γ.eval env)
        (fun j => (ρ j).eval env) (fun l => (v1 l.castSucc).eval env) ((v0 (Fin.last _)).eval env) ∧
    (((laneValuesFC r hq idx bits b cs x a α βlo γ ρ lam ms v1 v0).main.output n).2.2.1.1.eval
        env : Fq2 q r) =
      laneWt0C idx (laneToLinC idx bits (laneAccEval r a env)) (fun j => (βlo j).eval env)
        (fun j => (ρ j).eval env) ∧
    (∀ l t, ((((laneValuesFC r hq idx bits b cs x a α βlo γ ρ lam ms v1 v0).main.output n).2.2.1.2
        l t).eval env : Fq2 q r) =
      laneWtKC idx (laneToLinC idx bits (laneAccEval r a env)) (fun j => (βlo j).eval env)
        (fun j => (ρ j).eval env) l t) ∧
    ((laneValuesFC r hq idx bits b cs x a α βlo γ ρ lam ms v1 v0).main.output n).2.2.2.map
        (fun p => (p.eval env : Fq2 q r)) =
      (eqVec fun j => ((lam j).eval env : Fq2 q r)).toList := by
  unfold laneValuesFC at h ⊢
  obtain ⟨hTρ, hTβ, hP, hg2, hva, hc₀, hclaim, hfin, hω, hμ, hK, hTlam⟩ := h
  have hTρv := eqVecFC_sound r ℓ₀ _ _ env hTρ
  have hTβv := eqVecFC_sound r ℓ₀ βlo _ env hTβ
  have hPv := powTabFC_sound hq t a.β _ env hP
  have hγ2 := (eMulCircuit_sound r hg2).trans (sq _).symm
  have hvav := laneVAccFC_sound r hq ht idx bits _ a _ (fun j => (βlo j).eval env) _ env hTβv hPv
    hva
  have hc₀v := eMulCircuit_sound r hc₀
  have hclaimv := chain_sound r ms ρ _ _ env hclaim
  have hfinv := laneFinalVFC_sound r b cs _ x α ρ γ _ _ _ _ env hγ2 hTρv hfin
  have hωv := laneOmegaFC_sound r hq ht idx bits a _ _ env hPv hω
  have hμv := accWtFC_sound (s := 0) r hq idx _ _ _ _ ρ
    ⟨fun j => (laneToLinC idx bits (laneAccEval r a env)).r (Fin.natAdd ℓ₀ j),
      fun i => (laneToLinC idx bits (laneAccEval r a env)).ω (Fin.castLE (laneW0_le s) i), 0, 0⟩
    _ _ env hTρv hTβv (fun i => hωv _) (fun _ => rfl) hμ 0
  rw [← laneWt0C_eq_accWtC] at hμv
  have hKv := laneWtKFC_sound r hq idx _ _ a.r ρ (laneToLinC idx bits (laneAccEval r a env)) _ _
    env hTβv hωv (fun _ => rfl) hK
  have hTlamv := eqVecFC_sound r ℓ₂ lam _ env hTlam
  simp only [FormalCircuit.andThen_output, FormalCircuit.mapOut_output]
  refine ⟨?_, hfinv, hμv, hKv, hTlamv⟩
  rw [hclaimv, hc₀v, hγ2, hvav]

omit [Fact (Odd q)] [Fact q.Prime] [NeZero N] in
/-- The values' forms depend only on the columns below `m`. -/
def LaneValuesDepend
    (v : ELin q × ELin q × (ELin q × (Fin s → Fin N → ELin q)) × List (ELin q)) (m : ℕ) : Prop :=
  v.1.DependsBelow m ∧ v.2.1.DependsBelow m ∧ v.2.2.1.1.DependsBelow m ∧
    (∀ l t, (v.2.2.1.2 l t).DependsBelow m) ∧ ∀ p ∈ v.2.2.2, p.DependsBelow m

theorem laneValuesFC_assumptions [Fact (NonSquare q r)] (b : ℕ)
    (cs : FqCCS q (2 ^ (ℓ₀ + ℓ₁)) (2 ^ ℓz) s) {x : Fin (cs.w + cs.w) → Lin q}
    {a : LaneAccC (RLin q N) (ELin q) κ ℓ₀ ℓ₁ s ℓ₂ t N} {α : Fin (ℓ₀ + ℓ₁) → ELin q}
    {βlo : Fin ℓ₀ → ELin q} {γ : ELin q} {ρ : Fin (ℓ₀ + ℓ₁) → ELin q} {lam : Fin ℓ₂ → ELin q}
    {ms : Fin (ℓ₀ + ℓ₁) → List (ELin q)} {v1 v0 : Fin (s + 2) → ELin q} {n : ℕ}
    (hx : ∀ i, (x i).DependsBelow n) (ha : LaneAccDepends a n) (hα : ∀ j, (α j).DependsBelow n)
    (hβlo : ∀ j, (βlo j).DependsBelow n) (hγ : γ.DependsBelow n) (hρ : ∀ j, (ρ j).DependsBelow n)
    (hlam : ∀ j, (lam j).DependsBelow n) (hms : ∀ i, ∀ c ∈ ms i, c.DependsBelow n)
    (hv1 : ∀ k, (v1 k).DependsBelow n) (hv0 : ∀ k, (v0 k).DependsBelow n) :
    (laneValuesFC r hq idx bits b cs x a α βlo γ ρ lam ms v1 v0).Assumptions n ∧
      LaneValuesDepend
        ((laneValuesFC r hq idx bits b cs x a α βlo γ ρ lam ms v1 v0).main.output n)
        ((laneValuesFC r hq idx bits b cs x a α βlo γ ρ lam ms v1 v0).main.next n) := by
  obtain ⟨_, hr, hlamA, hμA, hKA, hY, hβ, he, _⟩ := ha
  unfold laneValuesFC
  refine FormalCircuit.andThen_assume (D₂ := LaneValuesDepend)
    (D₁ := fun T m => ∀ p ∈ T, ELin.DependsBelow p m)
    (eqVecFC_assumptions r ℓ₀ _ n fun j => hρ (Fin.castAdd ℓ₁ j)) fun Tρ m₁ hm₁ hTρ => ?_
  refine FormalCircuit.andThen_assume (D₂ := LaneValuesDepend)
    (D₁ := fun T m => ∀ p ∈ T, ELin.DependsBelow p m)
    (eqVecFC_assumptions r ℓ₀ _ m₁ fun j => (hβlo j).mono hm₁) fun Tβ m₂ hm₂ hTβ => ?_
  refine FormalCircuit.andThen_assume (D₂ := LaneValuesDepend)
    (D₁ := fun P m => ∀ p ∈ P, RLin.DependsBelow p m)
    (powTabFC_assumptions hq t _ m₂ fun l => (hβ l).mono (by omega)) fun P m₃ hm₃ hP => ?_
  refine FormalCircuit.andThen_assume (D₂ := LaneValuesDepend)
    (D₁ := fun o m => ELin.DependsBelow o m)
    (eMulCircuit_assume r (hγ.mono (by omega)) (hγ.mono (by omega))) fun g2 m₄ hm₄ hg2 => ?_
  refine FormalCircuit.andThen_assume (D₂ := LaneValuesDepend)
    (D₁ := fun o m => ELin.DependsBelow o m)
    (laneVAccFC_assumptions hq idx (fun p hp => (hTβ p hp).mono (by omega)) (he.mono (by omega))
      (fun c => (hY c).mono (by omega)) fun p hp => (hP p hp).mono hm₄) fun va m₅ hm₅ hva => ?_
  refine FormalCircuit.andThen_assume (D₂ := LaneValuesDepend)
    (D₁ := fun o m => ELin.DependsBelow o m)
    (eMulCircuit_assume r (hg2.mono hm₅) hva) fun c₀ m₆ hm₆ hc₀ => ?_
  refine FormalCircuit.andThen_assume (D₂ := LaneValuesDepend)
    (D₁ := fun o m => ELin.DependsBelow o m)
    (chainFC_assumptions r _ c₀ m₆ hc₀ fun pr hpr => by
      obtain ⟨i, rfl⟩ := List.mem_ofFn.mp hpr
      exact ⟨fun c hc => (hms i c hc).mono (by omega), (hρ i).mono (by omega)⟩)
    fun claim m₇ hm₇ hclaim => ?_
  refine FormalCircuit.andThen_assume (D₂ := LaneValuesDepend)
    (D₁ := fun o m => ELin.DependsBelow o m ∧ ELin.DependsBelow claim m)
    ⟨(laneFinalVFC_assumptions r b cs (fun p hp => (hTρ p hp).mono (by omega)) (fun i => (hx i).mono (by omega))
      (fun j => (hα j).mono (by omega)) (fun j => (hρ j).mono (by omega)) (hγ.mono (by omega))
      (hg2.mono (by omega))
      (fun l => (hv1 _).mono (by omega)) ((hv0 _).mono (by omega))).1,
      (laneFinalVFC_assumptions r b cs (fun p hp => (hTρ p hp).mono (by omega)) (fun i => (hx i).mono (by omega))
        (fun j => (hα j).mono (by omega)) (fun j => (hρ j).mono (by omega)) (hγ.mono (by omega))
        (hg2.mono (by omega)) (fun l => (hv1 _).mono (by omega)) ((hv0 _).mono (by omega))).2,
      hclaim.mono (FormalCircuit.le_next _ _)⟩ fun fin m₈ hm₈ hfin => ?_
  refine FormalCircuit.andThen_assume (D₂ := LaneValuesDepend)
    (D₁ := fun (ω : Fin ((s + 1) * 2) → RLin q N) m =>
      (∀ i, RLin.DependsBelow (ω i) m) ∧ ELin.DependsBelow fin m ∧ ELin.DependsBelow claim m)
    ⟨(laneOmegaFC_assumptions r hq idx bits (fun j => (hr j).mono (by omega))
      (fun j => (hlamA j).mono (by omega)) (hμA.mono (by omega))
      (fun j t => (hKA j t).mono (by omega))
      fun p hp => (hP p hp).mono (by omega)).1,
      (laneOmegaFC_assumptions r hq idx bits (fun j => (hr j).mono (by omega))
        (fun j => (hlamA j).mono (by omega)) (hμA.mono (by omega))
        (fun j t => (hKA j t).mono (by omega))
        fun p hp => (hP p hp).mono (by omega)).2,
      hfin.1.mono (FormalCircuit.le_next _ _), hfin.2.mono (FormalCircuit.le_next _ _)⟩
    fun ω m₉ hm₉ hω => ?_
  refine FormalCircuit.andThen_assume (D₂ := LaneValuesDepend)
    (D₁ := fun (μ : Fin (0 + 1) → ELin q) m =>
      (∀ l, ELin.DependsBelow (μ l) m) ∧ (∀ i, RLin.DependsBelow (ω i) m) ∧
        ELin.DependsBelow fin m ∧ ELin.DependsBelow claim m)
    ⟨(accWtFC_assumptions (s := 0) r hq idx (fun p hp => (hTρ p hp).mono (by omega))
      (fun p hp => (hTβ p hp).mono (by omega)) (fun i => hω.1 _)
      (fun j => (hr _).mono (by omega)) fun j => (hρ j).mono (by omega)).1,
      (accWtFC_assumptions (s := 0) r hq idx (fun p hp => (hTρ p hp).mono (by omega))
        (fun p hp => (hTβ p hp).mono (by omega)) (fun i => hω.1 _)
        (fun j => (hr _).mono (by omega)) fun j => (hρ j).mono (by omega)).2,
      fun i => (hω.1 i).mono (FormalCircuit.le_next _ _),
      hω.2.1.mono (FormalCircuit.le_next _ _), hω.2.2.mono (FormalCircuit.le_next _ _)⟩
    fun μ m₁₀ hm₁₀ hμ => ?_
  refine FormalCircuit.andThen_assume (D₂ := LaneValuesDepend)
    (D₁ := fun (K' : Fin s → Fin N → ELin q) m =>
      (∀ l t, ELin.DependsBelow (K' l t) m) ∧ ELin.DependsBelow (μ 0) m ∧
        ELin.DependsBelow fin m ∧ ELin.DependsBelow claim m)
    ⟨(laneWtKFC_assumptions r hq idx (fun p hp => (hTβ p hp).mono (by omega)) hμ.2.1
      (fun j => (hr j).mono (by omega)) fun j => (hρ j).mono (by omega)).1,
      (laneWtKFC_assumptions r hq idx (fun p hp => (hTβ p hp).mono (by omega)) hμ.2.1
        (fun j => (hr j).mono (by omega)) fun j => (hρ j).mono (by omega)).2,
      (hμ.1 0).mono (FormalCircuit.le_next _ _), hμ.2.2.1.mono (FormalCircuit.le_next _ _),
      hμ.2.2.2.mono (FormalCircuit.le_next _ _)⟩
    fun K' m₁₁ hm₁₁ hK => ?_
  obtain ⟨hA, hT⟩ := eqVecFC_assumptions r ℓ₂ lam m₁₁ fun j => (hlam j).mono (by omega)
  have hle := (eqVecFC r ℓ₂ lam).le_next m₁₁
  refine ⟨hA, ?_⟩
  rw [FormalCircuit.mapOut_output, FormalCircuit.mapOut_next]
  exact ⟨hK.2.2.2.mono hle, hK.2.2.1.mono hle, hK.2.1.mono hle, fun l t => (hK.1 l t).mono hle,
    hT⟩

theorem laneValuesFC_noPre [Fact (NonSquare q r)] (b : ℕ) (cs : FqCCS q (2 ^ (ℓ₀ + ℓ₁)) (2 ^ ℓz) s)
    (x : Fin (cs.w + cs.w) → Lin q) (a : LaneAccC (RLin q N) (ELin q) κ ℓ₀ ℓ₁ s ℓ₂ t N)
    (α : Fin (ℓ₀ + ℓ₁) → ELin q) (βlo : Fin ℓ₀ → ELin q) (γ : ELin q) (ρ : Fin (ℓ₀ + ℓ₁) → ELin q)
    (lam : Fin ℓ₂ → ELin q) (ms : Fin (ℓ₀ + ℓ₁) → List (ELin q)) (v1 v0 : Fin (s + 2) → ELin q) :
    (laneValuesFC r hq idx bits b cs x a α βlo γ ρ lam ms v1 v0).NoPre := by
  unfold laneValuesFC
  refine FormalCircuit.andThen_noPre (fun m env => eqVecFC_pre r _ _ m env) fun _ => ?_
  refine FormalCircuit.andThen_noPre (fun m env => eqVecFC_pre r _ _ m env) fun _ => ?_
  refine FormalCircuit.andThen_noPre (fun m env => powTabFC_pre hq _ _ m env) fun _ => ?_
  refine FormalCircuit.andThen_noPre (eMulCircuit_noPre r _ _) fun _ => ?_
  refine FormalCircuit.andThen_noPre (laneVAccFC_noPre hq idx _ _ _) fun _ => ?_
  refine FormalCircuit.andThen_noPre (eMulCircuit_noPre r _ _) fun _ => ?_
  refine FormalCircuit.andThen_noPre (fun m env => chainFC_pre r _ _ m env) fun _ => ?_
  refine FormalCircuit.andThen_noPre (laneFinalVFC_noPre r b cs _ x α ρ γ _ _ _) fun _ => ?_
  refine FormalCircuit.andThen_noPre (laneOmegaFC_noPre r hq idx bits a _) fun _ => ?_
  refine FormalCircuit.andThen_noPre (accWtFC_noPre (s := 0) r hq idx _ _ _ _ _) fun _ => ?_
  refine FormalCircuit.andThen_noPre (laneWtKFC_noPre r hq idx _ _ _ _) fun _ => ?_
  exact fun m env => eqVecFC_pre r _ _ m env

/-! ## The check -/

/-- DR-030's verifier's check, `laneHolds`, enabled by `e`: its values, then `e = 0` or the last
claim equal to the final value, and the check of `λ⃗` on `(v_1, Ŷ_1)` and on `(v_0, Ŷ_0)`. Its
result is the output's multipliers `(μ'_0, K')`. -/
def laneCheckFC [Fact (NonSquare q r)] (b : ℕ) (cs : FqCCS q (2 ^ (ℓ₀ + ℓ₁)) (2 ^ ℓz) s) (e : Lin q)
    (x : Fin (cs.w + cs.w) → Lin q) (a : LaneAccC (RLin q N) (ELin q) κ ℓ₀ ℓ₁ s ℓ₂ t N)
    (α : Fin (ℓ₀ + ℓ₁) → ELin q) (βlo : Fin ℓ₀ → ELin q) (γ : ELin q) (ρ : Fin (ℓ₀ + ℓ₁) → ELin q)
    (lam : Fin ℓ₂ → ELin q) (ms : Fin (ℓ₀ + ℓ₁) → List (ELin q)) (v1 v0 : Fin (s + 2) → ELin q)
    (Y1 Y0 : Fin 2 → RLin q N) : FormalCircuit q (ELin q × (Fin s → Fin N → ELin q)) :=
  (laneValuesFC r hq idx bits b cs x a α βlo γ ρ lam ms v1 v0).andThen fun v =>
  (condEqECircuit e v.1 v.2.1).andThen fun _ =>
  (lamCheckFC r bits v.2.2.2 e v1 Y1).andThen fun _ =>
  (lamCheckFC r bits v.2.2.2 e v0 Y0).mapOut fun _ => v.2.2.1

/-- With `e ≠ 0` and `t ≥ 1`, the check's rows give `laneHolds` on the inputs' values, and its
result is the output's multipliers `laneWt0C` and `laneWtKC` of the input's linear equation. -/
theorem laneCheckFC_sound [Fact (NonSquare q r)] (ht : 1 ≤ t) (b : ℕ)
    (cs : FqCCS q (2 ^ (ℓ₀ + ℓ₁)) (2 ^ ℓz) s) (e : Lin q) (x : Fin (cs.w + cs.w) → Lin q)
    (a : LaneAccC (RLin q N) (ELin q) κ ℓ₀ ℓ₁ s ℓ₂ t N) (α : Fin (ℓ₀ + ℓ₁) → ELin q)
    (βlo : Fin ℓ₀ → ELin q) (γ : ELin q) (ρ : Fin (ℓ₀ + ℓ₁) → ELin q) (lam : Fin ℓ₂ → ELin q)
    (ms : Fin (ℓ₀ + ℓ₁) → List (ELin q)) (v1 v0 : Fin (s + 2) → ELin q) (Y1 Y0 : Fin 2 → RLin q N)
    (n : ℕ) (env : Env q)
    (h : (laneCheckFC r hq idx bits b cs e x a α βlo γ ρ lam ms v1 v0 Y1 Y0).Spec n env)
    (hen : e.eval env ≠ 0) :
    laneHolds idx bits b cs (fun i => (x i).eval env) (laneAccEval r a env)
        (fun j => (α j).eval env) (fun j => (βlo j).eval env) (γ.eval env)
        (fun j => (ρ j).eval env) (fun j => (lam j).eval env) (fun i => (ms i).map (·.eval env))
        (fun k => (v1 k).eval env) (fun k => (v0 k).eval env) (fun c => (Y1 c).eval env)
        (fun c => (Y0 c).eval env) = true ∧
      (((laneCheckFC r hq idx bits b cs e x a α βlo γ ρ lam ms v1 v0 Y1 Y0).main.output n).1.eval
          env : Fq2 q r) =
        laneWt0C idx (laneToLinC idx bits (laneAccEval r a env)) (fun j => (βlo j).eval env)
          (fun j => (ρ j).eval env) ∧
      ∀ l t, (((laneCheckFC r hq idx bits b cs e x a α βlo γ ρ lam ms v1 v0 Y1 Y0).main.output n
        |>.2 l t).eval env : Fq2 q r) =
        laneWtKC idx (laneToLinC idx bits (laneAccEval r a env)) (fun j => (βlo j).eval env)
          (fun j => (ρ j).eval env) l t := by
  unfold laneCheckFC at h ⊢
  obtain ⟨hv, hc, h1, h0⟩ := h
  obtain ⟨hclaim, hfin, hμ, hK, hT⟩ :=
    laneValuesFC_sound r hq idx bits ht b cs x a α βlo γ ρ lam ms v1 v0 n env hv
  have heq := condEqECircuit_spec r hc hen
  have hl1 := lamCheckFC_sound r bits _ e v1 Y1 _ _ env hT h1 hen
  have hl0 := lamCheckFC_sound r bits _ e v0 Y0 _ _ env hT h0 hen
  refine ⟨?_, hμ, hK⟩
  rw [laneHolds, Bool.and_eq_true, Bool.and_eq_true, decide_eq_true_iff, decide_eq_true_iff,
    decide_eq_true_iff]
  exact ⟨⟨hclaim.symm.trans (heq.trans hfin), hl1⟩, hl0⟩

theorem laneCheckFC_assumptions [Fact (NonSquare q r)] (b : ℕ)
    (cs : FqCCS q (2 ^ (ℓ₀ + ℓ₁)) (2 ^ ℓz) s) {e : Lin q} {x : Fin (cs.w + cs.w) → Lin q}
    {a : LaneAccC (RLin q N) (ELin q) κ ℓ₀ ℓ₁ s ℓ₂ t N} {α : Fin (ℓ₀ + ℓ₁) → ELin q}
    {βlo : Fin ℓ₀ → ELin q} {γ : ELin q} {ρ : Fin (ℓ₀ + ℓ₁) → ELin q} {lam : Fin ℓ₂ → ELin q}
    {ms : Fin (ℓ₀ + ℓ₁) → List (ELin q)} {v1 v0 : Fin (s + 2) → ELin q} {Y1 Y0 : Fin 2 → RLin q N}
    {n : ℕ} (hx : ∀ i, (x i).DependsBelow n) (ha : LaneAccDepends a n)
    (hα : ∀ j, (α j).DependsBelow n) (hβlo : ∀ j, (βlo j).DependsBelow n) (hγ : γ.DependsBelow n)
    (hρ : ∀ j, (ρ j).DependsBelow n) (hlam : ∀ j, (lam j).DependsBelow n)
    (hms : ∀ i, ∀ c ∈ ms i, c.DependsBelow n) (hv1 : ∀ k, (v1 k).DependsBelow n)
    (hv0 : ∀ k, (v0 k).DependsBelow n) (hY1 : ∀ c, (Y1 c).DependsBelow n)
    (hY0 : ∀ c, (Y0 c).DependsBelow n) (hen : e.DependsBelow n) :
    (laneCheckFC r hq idx bits b cs e x a α βlo γ ρ lam ms v1 v0 Y1 Y0).Assumptions n ∧
      ((laneCheckFC r hq idx bits b cs e x a α βlo γ ρ lam ms v1 v0 Y1 Y0).main.output n).1.DependsBelow
          ((laneCheckFC r hq idx bits b cs e x a α βlo γ ρ lam ms v1 v0 Y1 Y0).main.next n) ∧
      ∀ l t, (((laneCheckFC r hq idx bits b cs e x a α βlo γ ρ lam ms v1 v0 Y1 Y0).main.output n).2
        l t).DependsBelow
          ((laneCheckFC r hq idx bits b cs e x a α βlo γ ρ lam ms v1 v0 Y1 Y0).main.next n) := by
  unfold laneCheckFC
  refine FormalCircuit.andThen_assume
    (D₂ := fun (μK : ELin q × (Fin s → Fin N → ELin q)) k =>
      μK.1.DependsBelow k ∧ ∀ l t, (μK.2 l t).DependsBelow k) (D₁ := LaneValuesDepend)
    (laneValuesFC_assumptions r hq idx bits b cs hx ha hα hβlo hγ hρ hlam hms hv1 hv0)
    fun v m hm hD => ?_
  refine FormalCircuit.andThen_assume
    (D₂ := fun (μK : ELin q × (Fin s → Fin N → ELin q)) k =>
      μK.1.DependsBelow k ∧ ∀ l t, (μK.2 l t).DependsBelow k) (D₁ := fun _ k => m ≤ k)
    ⟨⟨condEqCircuit_assumptions (hen.mono hm) hD.1.1 hD.2.1.1,
      condEqCircuit_assumptions (hen.mono hm) hD.1.2 hD.2.1.2⟩, le_rfl⟩ fun _ m₁ _ h1 => ?_
  refine FormalCircuit.andThen_assume
    (D₂ := fun (μK : ELin q × (Fin s → Fin N → ELin q)) k =>
      μK.1.DependsBelow k ∧ ∀ l t, (μK.2 l t).DependsBelow k) (D₁ := fun _ k => m ≤ k)
    ⟨lamCheckFC_assumptions r (fun p hp => (hD.2.2.2.2 p hp).mono h1)
      (fun k => (hv1 k).mono (hm.trans h1)) (fun c i => (hY1 c i).mono (hm.trans h1))
      (hen.mono (hm.trans h1)), h1.trans (FormalCircuit.le_next _ _)⟩ fun _ m₂ _ h2 => ?_
  refine ⟨lamCheckFC_assumptions r (fun p hp => (hD.2.2.2.2 p hp).mono h2)
    (fun k => (hv0 k).mono (hm.trans h2)) (fun c i => (hY0 c i).mono (hm.trans h2))
    (hen.mono (hm.trans h2)), ?_, fun l t => ?_⟩
  · rw [FormalCircuit.mapOut_next, FormalCircuit.mapOut_output]
    exact hD.2.2.1.mono (h2.trans (FormalCircuit.le_next _ _))
  · rw [FormalCircuit.mapOut_next, FormalCircuit.mapOut_output]
    exact (hD.2.2.2.1 l t).mono (h2.trans (FormalCircuit.le_next _ _))

/-- The check's precondition holds when it is off, or when `laneHolds` accepts the inputs' values:
the values' prover changes no input, so the last claim equals the final value and each instance's
claim its values' stack on its assignment. -/
theorem laneCheckFC_pre [Fact (NonSquare q r)] (ht : 1 ≤ t) (b : ℕ)
    (cs : FqCCS q (2 ^ (ℓ₀ + ℓ₁)) (2 ^ ℓz) s) {e : Lin q} {x : Fin (cs.w + cs.w) → Lin q}
    {a : LaneAccC (RLin q N) (ELin q) κ ℓ₀ ℓ₁ s ℓ₂ t N} {α : Fin (ℓ₀ + ℓ₁) → ELin q}
    {βlo : Fin ℓ₀ → ELin q} {γ : ELin q} {ρ : Fin (ℓ₀ + ℓ₁) → ELin q} {lam : Fin ℓ₂ → ELin q}
    {ms : Fin (ℓ₀ + ℓ₁) → List (ELin q)} {v1 v0 : Fin (s + 2) → ELin q} {Y1 Y0 : Fin 2 → RLin q N}
    {n : ℕ} (hx : ∀ i, (x i).DependsBelow n) (ha : LaneAccDepends a n)
    (hα : ∀ j, (α j).DependsBelow n) (hβlo : ∀ j, (βlo j).DependsBelow n) (hγ : γ.DependsBelow n)
    (hρ : ∀ j, (ρ j).DependsBelow n) (hlam : ∀ j, (lam j).DependsBelow n)
    (hms : ∀ i, ∀ c ∈ ms i, c.DependsBelow n) (hv1 : ∀ k, (v1 k).DependsBelow n)
    (hv0 : ∀ k, (v0 k).DependsBelow n) (hY1 : ∀ c, (Y1 c).DependsBelow n)
    (hY0 : ∀ c, (Y0 c).DependsBelow n) (hen : e.DependsBelow n) (env : Env q)
    (hh : e.eval env = 0 ∨ laneHolds idx bits b cs (fun i => (x i).eval env) (laneAccEval r a env)
        (fun j => (α j).eval env) (fun j => (βlo j).eval env) (γ.eval env)
        (fun j => (ρ j).eval env) (fun j => (lam j).eval env) (fun i => (ms i).map (·.eval env))
        (fun k => (v1 k).eval env) (fun k => (v0 k).eval env) (fun c => (Y1 c).eval env)
        (fun c => (Y0 c).eval env) = true) :
    (laneCheckFC r hq idx bits b cs e x a α βlo γ ρ lam ms v1 v0 Y1 Y0).Pre n env := by
  obtain ⟨hAV, hD⟩ := laneValuesFC_assumptions r hq idx bits b cs hx ha hα hβlo hγ hρ hlam hms
    hv1 hv0
  have hpre := laneValuesFC_noPre r hq idx bits b cs x a α βlo γ ρ lam ms v1 v0
  have hle := (laneValuesFC r hq idx bits b cs x a α βlo γ ρ lam ms v1 v0).le_next n
  obtain ⟨hag, hrows⟩ := (laneValuesFC r hq idx bits b cs x a α βlo γ ρ lam ms v1 v0).complete n
    env hAV (hpre n env)
  have hv := laneValuesFC_sound r hq idx bits ht b cs x a α βlo γ ρ lam ms v1 v0 n _
    ((laneValuesFC r hq idx bits b cs x a α βlo γ ρ lam ms v1 v0).sound n _ hAV hrows)
  unfold laneCheckFC
  refine ⟨hpre n env, ?_⟩
  generalize fill ((laneValuesFC r hq idx bits b cs x a α βlo γ ρ lam ms v1 v0).main.ops n) env =
    E at hag hv ⊢
  generalize (laneValuesFC r hq idx bits b cs x a α βlo γ ρ lam ms v1 v0).main.output n = v
    at hD hv ⊢
  generalize (laneValuesFC r hq idx bits b cs x a α βlo γ ρ lam ms v1 v0).main.next n = m
    at hD hle ⊢
  obtain ⟨hclaim, hfin, -, -, hT⟩ := hv
  have hb : ∀ i < n, E i = env i := fun i hi => hag i (Or.inl hi)
  have hL : ∀ f : Lin q, f.DependsBelow n → f.eval E = f.eval env := fun f hf => hf _ _ hb
  have hEl : ∀ y : ELin q, y.DependsBelow n → (y.eval E : Fq2 q r) = y.eval env :=
    fun y hy => eLin_eval_agree r hy hb
  have hRl : ∀ y : RLin q N, y.DependsBelow n → y.eval E = y.eval env :=
    fun y hy => rLin_eval_agree hy hb
  have hhE : e.eval E = 0 ∨ laneHolds idx bits b cs (fun i => (x i).eval E) (laneAccEval r a E)
      (fun j => (α j).eval E) (fun j => (βlo j).eval E) (γ.eval E) (fun j => (ρ j).eval E)
      (fun j => (lam j).eval E) (fun i => (ms i).map (·.eval E)) (fun k => (v1 k).eval E)
      (fun k => (v0 k).eval E) (fun c => (Y1 c).eval E) (fun c => (Y0 c).eval E) = true := by
    have hmsE : (fun i => (ms i).map fun c : ELin q => (c.eval E : Fq2 q r)) =
        fun i => (ms i).map fun c : ELin q => (c.eval env : Fq2 q r) :=
      funext fun i => List.map_congr_left fun c hc => hEl c (hms i c hc)
    simp only [laneAccEval_agree r ha hb, hL e hen, fun i => hL _ (hx i), fun j => hEl _ (hα j),
      fun j => hEl _ (hβlo j), hEl _ hγ, fun j => hEl _ (hρ j), fun j => hEl _ (hlam j),
      fun k => hEl _ (hv1 k), fun k => hEl _ (hv0 k), fun c => hRl _ (hY1 c),
      fun c => hRl _ (hY0 c), hmsE]
    exact hh
  have hc1 : e.eval E = 0 ∨ (ctRC fun c => (Y1 c).eval E : Fq2 q r) =
      ∑ k, Protocols.eqVal (fun j => ((lam j).eval E : Fq2 q r)) (RoK.cube (bits k)) *
        (v1 k).eval E := by
    refine hhE.imp_right fun hs => ?_
    rw [laneHolds, Bool.and_eq_true, Bool.and_eq_true, decide_eq_true_iff] at hs
    exact decide_eq_true_iff.mp hs.1.2
  have hm₁ := (lamCheckFC_assumptions r (bits := bits) (T := v.2.2.2) (e := e) (v := v1)
    (Y := Y1) (n := m) hD.2.2.2.2 (fun k => (hv1 k).mono hle) (fun c i => (hY1 c i).mono hle)
    (hen.mono hle))
  have hpre₁ := lamCheckFC_pre r (bits := bits) (lam := fun j => (lam j).eval E) hD.2.2.2.2
    (fun k => (hv1 k).mono hle) (fun c i => (hY1 c i).mono hle) (hen.mono hle) E hT hc1
  refine ⟨⟨?_, ?_⟩, hpre₁, ?_⟩
  · rcases hhE with h0 | hs
    · exact Or.inl h0
    · rw [laneHolds, Bool.and_eq_true, Bool.and_eq_true, decide_eq_true_iff] at hs
      have heq := hclaim.trans (hs.1.1.trans hfin.symm)
      exact Or.inr (congrArg Fq2.re heq)
  · rcases hhE with h0 | hs
    · exact Or.inl h0
    · rw [laneHolds, Bool.and_eq_true, Bool.and_eq_true, decide_eq_true_iff] at hs
      have heq := hclaim.trans (hs.1.1.trans hfin.symm)
      exact Or.inr (congrArg Fq2.im heq)
  · obtain ⟨hag₁, -⟩ := (lamCheckFC r bits v.2.2.2 e v1 Y1).complete m E hm₁ hpre₁
    have hle₁ := (lamCheckFC r bits v.2.2.2 e v1 Y1).le_next m
    show (lamCheckFC r bits v.2.2.2 e v0 Y0).Pre ((lamCheckFC r bits v.2.2.2 e v1 Y1).main.next m)
      (fill ((lamCheckFC r bits v.2.2.2 e v1 Y1).main.ops m) E)
    generalize fill ((lamCheckFC r bits v.2.2.2 e v1 Y1).main.ops m) E = E₂ at hag₁ ⊢
    have hb₂ : ∀ i < m, E₂ i = E i := fun i hi => hag₁ i (Or.inl hi)
    have hT₂ : v.2.2.2.map (fun p => (p.eval E₂ : Fq2 q r)) =
        (eqVec fun j => ((lam j).eval E : Fq2 q r)).toList := by
      rw [← hT]
      exact List.map_congr_left fun p hp => eLin_eval_agree r (hD.2.2.2.2 p hp) hb₂
    have hc0 : e.eval E₂ = 0 ∨ (ctRC fun c => (Y0 c).eval E₂ : Fq2 q r) =
        ∑ k, Protocols.eqVal (fun j => ((lam j).eval E : Fq2 q r)) (RoK.cube (bits k)) *
          (v0 k).eval E₂ := by
      rw [show e.eval E₂ = e.eval E from (hen.mono hle) _ _ hb₂,
        show (fun c => (Y0 c).eval E₂) = fun c => (Y0 c).eval E from
          funext fun c => rLin_eval_agree ((hY0 c).mono hle) hb₂]
      simp only [fun k => eLin_eval_agree r ((hv0 k).mono hle) hb₂]
      refine hhE.imp_right fun hs => ?_
      rw [laneHolds, Bool.and_eq_true, Bool.and_eq_true] at hs
      exact decide_eq_true_iff.mp hs.2
    exact lamCheckFC_pre r (bits := bits) (lam := fun j => (lam j).eval E)
      (fun p hp => (hD.2.2.2.2 p hp).mono hle₁) (fun k => (hv0 k).mono (hle.trans hle₁))
      (fun c i => (hY0 c i).mono (hle.trans hle₁)) (hen.mono (hle.trans hle₁)) E₂ hT₂ hc0

/-- The check's prover makes every row hold, and changes only its own columns, when the check is off
or `laneHolds` accepts the inputs' values. -/
theorem laneCheckFC_complete [Fact (NonSquare q r)] (ht : 1 ≤ t) (b : ℕ)
    (cs : FqCCS q (2 ^ (ℓ₀ + ℓ₁)) (2 ^ ℓz) s) {e : Lin q} {x : Fin (cs.w + cs.w) → Lin q}
    {a : LaneAccC (RLin q N) (ELin q) κ ℓ₀ ℓ₁ s ℓ₂ t N} {α : Fin (ℓ₀ + ℓ₁) → ELin q}
    {βlo : Fin ℓ₀ → ELin q} {γ : ELin q} {ρ : Fin (ℓ₀ + ℓ₁) → ELin q} {lam : Fin ℓ₂ → ELin q}
    {ms : Fin (ℓ₀ + ℓ₁) → List (ELin q)} {v1 v0 : Fin (s + 2) → ELin q} {Y1 Y0 : Fin 2 → RLin q N}
    {n : ℕ} (hx : ∀ i, (x i).DependsBelow n) (ha : LaneAccDepends a n)
    (hα : ∀ j, (α j).DependsBelow n) (hβlo : ∀ j, (βlo j).DependsBelow n) (hγ : γ.DependsBelow n)
    (hρ : ∀ j, (ρ j).DependsBelow n) (hlam : ∀ j, (lam j).DependsBelow n)
    (hms : ∀ i, ∀ c ∈ ms i, c.DependsBelow n) (hv1 : ∀ k, (v1 k).DependsBelow n)
    (hv0 : ∀ k, (v0 k).DependsBelow n) (hY1 : ∀ c, (Y1 c).DependsBelow n)
    (hY0 : ∀ c, (Y0 c).DependsBelow n) (hen : e.DependsBelow n) (env : Env q)
    (hh : e.eval env = 0 ∨ laneHolds idx bits b cs (fun i => (x i).eval env) (laneAccEval r a env)
        (fun j => (α j).eval env) (fun j => (βlo j).eval env) (γ.eval env)
        (fun j => (ρ j).eval env) (fun j => (lam j).eval env) (fun i => (ms i).map (·.eval env))
        (fun k => (v1 k).eval env) (fun k => (v0 k).eval env) (fun c => (Y1 c).eval env)
        (fun c => (Y0 c).eval env) = true) :
    AgreesOutside env
        (fill ((laneCheckFC r hq idx bits b cs e x a α βlo γ ρ lam ms v1 v0 Y1 Y0).main.ops n) env)
        n
        (width ((laneCheckFC r hq idx bits b cs e x a α βlo γ ρ lam ms v1 v0 Y1 Y0).main.ops n)) ∧
      RowsHold
        (fill ((laneCheckFC r hq idx bits b cs e x a α βlo γ ρ lam ms v1 v0 Y1 Y0).main.ops n) env)
        (rows ((laneCheckFC r hq idx bits b cs e x a α βlo γ ρ lam ms v1 v0 Y1 Y0).main.ops n)) :=
  (laneCheckFC r hq idx bits b cs e x a α βlo γ ρ lam ms v1 v0 Y1 Y0).complete n env
    (laneCheckFC_assumptions r hq idx bits b cs hx ha hα hβlo hγ hρ hlam hms hv1 hv0 hY1 hY0
      hen).1
    (laneCheckFC_pre r hq idx bits ht b cs hx ha hα hβlo hγ hρ hlam hms hv1 hv0 hY1 hY0 hen env hh)

end Values

end ProtogaLattice.Exec.Circuit
