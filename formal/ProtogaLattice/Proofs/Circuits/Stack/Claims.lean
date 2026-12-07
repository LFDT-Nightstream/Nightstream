import ProtogaLattice.Implementation.Circuits.Rows.FinalParts
import ProtogaLattice.Implementation.Folding.Stack.Computation.Reads

/-!
# DR-027's check of `λ⃗` as a formal circuit

Decision record: `paper/decisions/DR-027-stacked-claims.md`, sections 2 and 5, unit A7, with
DR-018's Phase 3e. `F'` on the lane cube checks each instance's stacked claim with it
(`Implementation.Circuits.Lane.Final`).

* `ctRL`, `lamWtL`, `lamPairs`, `eqLoL`: `ctRC`, the weights `eq(λ⃗, bits(k))`, the pairs the check
  sums and `ê(x)` on forms, with no row.
* `lamCheckFC`: the check of `λ⃗` for one instance, enabled by `e`:
  `ctRC(Ŷ) = Σ_k eq(λ⃗, bits(k)) v_k` coordinate by coordinate (`lamCheckFC_sound`,
  `lamCheckFC_assumptions`, `lamCheckFC_pre`).
-/

namespace ProtogaLattice.Exec.Circuit

variable {q : ℕ} [NeZero q] (r : ℕ)

/-! ## Forms with no row -/

section Forms

variable {ℓ ℓ₀ J M N s : ℕ}

/-- `ctRC(Ŷ) = ct(Ŷ_0) + ct(Ŷ_1) u` of a claim by its two ring elements: their constant
coefficients. -/
def ctRL [NeZero N] (Y : Fin 2 → RLin q N) : ELin q :=
  ⟨Y 0 0, Y 1 0⟩

theorem eval_ctRL [NeZero N] (Y : Fin 2 → RLin q N) (env : Env q) :
    ((ctRL Y).eval env : Fq2 q r) = ctRC fun a => (Y a).eval env := by
  simp only [ctRL, ELin.eval, ctRC, liftCoeff, RLin.eval, RqC.coeff_ofFn]

theorem ctRL_depends [NeZero N] {Y : Fin 2 → RLin q N} {n : ℕ}
    (hY : ∀ a t, (Y a t).DependsBelow n) : (ctRL Y).DependsBelow n :=
  ⟨hY 0 0, hY 1 0⟩

/-- `eq(λ⃗, bits(k))`: entry `bits(k)` of the `eq` table `T` over `λ⃗`, in the binary order. -/
def lamWtL (bits : Fin J ↪ (Fin ℓ → Bool)) (T : List (ELin q)) (k : Fin J) : ELin q :=
  T.getD (binEquiv ℓ (bits k)) ELin.zero

theorem eval_lamWtL [Fact q.Prime] [Fact (NonSquare q r)] (bits : Fin J ↪ (Fin ℓ → Bool))
    {T : List (ELin q)} {lam : Fin ℓ → Fq2 q r} {env : Env q}
    (hT : T.map (fun p => (p.eval env : Fq2 q r)) = (eqVec lam).toList) (k : Fin J) :
    ((lamWtL bits T k).eval env : Fq2 q r) = Protocols.eqVal lam (RoK.cube (bits k)) := by
  rw [lamWtL, eval_tabEntry r hT, Protocols.eqVal_comm]

theorem lamWtL_depends (bits : Fin J ↪ (Fin ℓ → Bool)) {T : List (ELin q)} {n : ℕ}
    (hT : ∀ p ∈ T, p.DependsBelow n) (k : Fin J) : (lamWtL bits T k).DependsBelow n :=
  getD_depends hT _

/-- The pairs `(eq(λ⃗, bits(k)), v_k)` of the readings' values. -/
def lamPairs (bits : Fin J ↪ (Fin ℓ → Bool)) (T : List (ELin q)) (v : Fin J → ELin q) :
    List (ELin q × ELin q) :=
  List.ofFn fun k => (lamWtL bits T k, v k)

theorem lamPairs_depends (bits : Fin J ↪ (Fin ℓ → Bool)) {T : List (ELin q)}
    {v : Fin J → ELin q} {n : ℕ} (hT : ∀ p ∈ T, p.DependsBelow n) (hv : ∀ k, (v k).DependsBelow n) :
    ∀ p ∈ lamPairs bits T v, p.1.DependsBelow n ∧ p.2.DependsBelow n := by
  intro p hp
  obtain ⟨k, rfl⟩ := List.mem_ofFn.mp hp
  exact ⟨lamWtL_depends bits hT k, hv k⟩

/-- `ê(r'_lo)` at coefficient `t`, `eqLoC`: entry `idx⁻¹ t` of the `eq` table `T` over `r'_lo` at
a slot `t < M`, `0` past the slots. -/
def eqLoL (idx : (Fin ℓ₀ → Bool) ≃ Fin M) (T : List (ELin q)) (t : Fin N) : ELin q :=
  if h : t.val < M then T.getD (binEquiv ℓ₀ (idx.symm ⟨t, h⟩)) ELin.zero else ELin.zero

theorem eval_eqLoL [Fact q.Prime] [Fact (NonSquare q r)] (idx : (Fin ℓ₀ → Bool) ≃ Fin M)
    {T : List (ELin q)} {rlo : Fin ℓ₀ → Fq2 q r} {env : Env q}
    (hT : T.map (fun p => (p.eval env : Fq2 q r)) = (eqVec rlo).toList) (t : Fin N) :
    ((eqLoL idx T t).eval env : Fq2 q r) = eqLoC idx rlo t := by
  unfold eqLoL eqLoC
  split_ifs
  · exact eval_tabEntry r hT _
  · exact ELin.eval_zero env

theorem eqLoL_depends (idx : (Fin ℓ₀ → Bool) ≃ Fin M) {T : List (ELin q)} {n : ℕ}
    (hT : ∀ p ∈ T, p.DependsBelow n) (t : Fin N) : (eqLoL idx T t).DependsBelow n := by
  unfold eqLoL
  split
  · exact getD_depends hT _
  · exact ELin.dependsBelow_zero n

end Forms

variable [Fact (Odd q)]

/-! ## The check of `λ⃗` -/

section Lam

variable {ℓ J N : ℕ}

/-- DR-027's check of `λ⃗` for one instance, enabled by `e`: `Σ_k eq(λ⃗, bits(k)) v_k` from the
`eq` table `T` over `λ⃗`, one product per reading, then `e = 0` or `ctRC(Ŷ)` equal to it in two
rows. -/
def lamCheckFC [Fact q.Prime] [NeZero N] (bits : Fin J ↪ (Fin ℓ → Bool)) (T : List (ELin q))
    (e : Lin q) (v : Fin J → ELin q) (Y : Fin 2 → RLin q N) : FormalCircuit q Unit :=
  (dotFC r (lamPairs bits T v)).andThen fun d => condEqECircuit e (ctRL Y) d

/-- Over a table that evaluates to `eqVec λ⃗`, the check's rows, enabled, give
`ctRC(Ŷ) = Σ_k eq(λ⃗, bits(k)) v_k`. -/
theorem lamCheckFC_sound [Fact q.Prime] [Fact (NonSquare q r)] [NeZero N]
    (bits : Fin J ↪ (Fin ℓ → Bool)) (T : List (ELin q)) (e : Lin q) (v : Fin J → ELin q)
    (Y : Fin 2 → RLin q N) (lam : Fin ℓ → Fq2 q r) (n : ℕ) (env : Env q)
    (hT : T.map (fun p => (p.eval env : Fq2 q r)) = (eqVec lam).toList)
    (h : (lamCheckFC r bits T e v Y).Spec n env) (he : e.eval env ≠ 0) :
    (ctRC fun a => (Y a).eval env : Fq2 q r) =
      ∑ k, Protocols.eqVal lam (RoK.cube (bits k)) * (v k).eval env := by
  rw [← eval_ctRL r Y env, condEqECircuit_spec r h.2 he, dotFC_sound r _ n env h.1, lamPairs,
    List.map_ofFn, List.sum_ofFn]
  exact Finset.sum_congr rfl fun k _ => by rw [Function.comp_apply, eval_lamWtL r bits hT]

theorem lamCheckFC_assumptions [Fact q.Prime] [NeZero N] {bits : Fin J ↪ (Fin ℓ → Bool)}
    {T : List (ELin q)} {e : Lin q} {v : Fin J → ELin q} {Y : Fin 2 → RLin q N} {n : ℕ}
    (hT : ∀ p ∈ T, p.DependsBelow n) (hv : ∀ k, (v k).DependsBelow n)
    (hY : ∀ a t, (Y a t).DependsBelow n) (he : e.DependsBelow n) :
    (lamCheckFC r bits T e v Y).Assumptions n := by
  obtain ⟨hA, hD⟩ := dotFC_assumptions r (lamPairs bits T v) n (lamPairs_depends bits hT hv)
  have hle := (dotFC r (lamPairs bits T v)).le_next n
  have hct := (ctRL_depends hY).mono hle
  exact ⟨hA, condEqCircuit_assumptions (he.mono hle) hct.1 hD.1,
    condEqCircuit_assumptions (he.mono hle) hct.2 hD.2⟩

/-- The check's precondition holds when it is off, or when `ctRC(Ŷ) = Σ_k eq(λ⃗, bits(k)) v_k`
on the inputs' values: the sum's prover changes no input. -/
theorem lamCheckFC_pre [Fact q.Prime] [Fact (NonSquare q r)] [NeZero N]
    {bits : Fin J ↪ (Fin ℓ → Bool)} {T : List (ELin q)} {e : Lin q} {v : Fin J → ELin q}
    {Y : Fin 2 → RLin q N} {lam : Fin ℓ → Fq2 q r} {n : ℕ} (hTd : ∀ p ∈ T, p.DependsBelow n)
    (hv : ∀ k, (v k).DependsBelow n) (hY : ∀ a t, (Y a t).DependsBelow n)
    (he : e.DependsBelow n) (env : Env q)
    (hT : T.map (fun p => (p.eval env : Fq2 q r)) = (eqVec lam).toList)
    (hh : e.eval env = 0 ∨ (ctRC fun a => (Y a).eval env : Fq2 q r) =
      ∑ k, Protocols.eqVal lam (RoK.cube (bits k)) * (v k).eval env) :
    (lamCheckFC r bits T e v Y).Pre n env := by
  have hA := (dotFC_assumptions r (lamPairs bits T v) n (lamPairs_depends bits hTd hv)).1
  have hpre := dotFC_pre r (lamPairs bits T v) n env
  refine ⟨hpre, ?_⟩
  obtain ⟨hag, hrows⟩ := (dotFC r (lamPairs bits T v)).complete n env hA hpre
  have hd := dotFC_sound (r := r) _ n _ ((dotFC r (lamPairs bits T v)).sound n _ hA hrows)
  generalize fill ((dotFC r (lamPairs bits T v)).main.ops n) env = E at hag hd
  have hb : ∀ i < n, E i = env i := fun i hi => hag i (Or.inl hi)
  have hL : ∀ f : Lin q, f.DependsBelow n → f.eval E = f.eval env := fun f hf => hf _ _ hb
  have hEl : ∀ x : ELin q, x.DependsBelow n → (x.eval E : Fq2 q r) = x.eval env := fun x hx => by
    rw [ELin.eval, ELin.eval, hL _ hx.1, hL _ hx.2]
  rcases hh with h0 | hh
  · have h0' : e.eval E = 0 := (hL e he).trans h0
    exact ⟨Or.inl h0', Or.inl h0'⟩
  have heq : ((ctRL Y).eval E : Fq2 q r) =
      ((dotFC r (lamPairs bits T v)).main.output n).eval E := by
    rw [hd, hEl _ (ctRL_depends hY), eval_ctRL, hh, lamPairs, List.map_ofFn, List.sum_ofFn]
    exact Finset.sum_congr rfl fun k _ => by
      rw [Function.comp_apply, hEl _ (lamWtL_depends bits hTd k), hEl _ (hv k),
        eval_lamWtL r bits hT]
  exact ⟨Or.inr (congrArg Fq2.re heq), Or.inr (congrArg Fq2.im heq)⟩

end Lam

end ProtogaLattice.Exec.Circuit
