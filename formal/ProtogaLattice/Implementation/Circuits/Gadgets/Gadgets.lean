import ProtogaLattice.Implementation.Circuits.Rows.TranscriptParts

/-!
# One circuit per index, and scaling by a bit

Decision records: `paper/decisions/DR-018-recursive-verifier.md`, Phases 4c-ii and 9b, and
`paper/decisions/DR-027-stacked-claims.md`, unit B1, which moved them here from `Circuit.Select`
so that a step circuit builds on them without the two slots. The gadgets `F'` repeats over the
coordinates of a vector, and the facts about forms that its proofs use at every stage.

* `forFC`: one circuit per index of `Fin k`, the results as a function.
* `ofNat_val_succ`, `val_one_Q`, `one_ne_zero_Q`: `1` and the successor in `F_q`, moved here from
  `Circuit.FPrime` with the stacked `F'` (`Implementation.FPrime.Stack.Transition`).
* `rScaleFC e y`, `eScaleFC e x`: `e · y` on every coefficient of a ring element and `e · x` on both
  coordinates of an element of `E`, one row each (`selectZero_spec`); `vecScaleFC` and
  `eVecScaleFC` on vectors of them.
* `condEqs_assumptions`, `eqs_assumptions`, `le_nexts` and the `mono` and `agree` lemmas: where a
  stage's forms depend, and their values on assignments that agree below a column.
-/

namespace ProtogaLattice.Exec.Circuit

open ProtogaLattice.Relations

local notation "Q" => Params.v1Modulus

section For

variable {q : ℕ} [NeZero q] {α : Type} {k : ℕ}

/-- One circuit per index of `Fin k`, in order, the results as a function with `d` past the end. -/
def forFC (d : α) (f : Fin k → FormalCircuit q α) : FormalCircuit q (Fin k → α) :=
  (listFC (List.ofFn f)).mapOut fun l i => l.getD i d

theorem forFC_sound {β : Type} (d : α) (f : Fin k → FormalCircuit q α) (g : α → β) (v : Fin k → β)
    {n : ℕ} {env : Env q} (hv : ∀ i m, (f i).Spec m env → g ((f i).main.output m) = v i)
    (h : (forFC d f).Spec n env) (i : Fin k) : g ((forFC d f).main.output n i) = v i := by
  have hl := listFC_sound g (List.ofFn f) (List.ofFn v) (by simp) n env (fun j hj m hs => by
    simp only [List.getElem_ofFn] at hs ⊢
    exact hv _ m hs) h
  have hlen : ((listFC (List.ofFn f)).main.output n).length = k := by
    rw [listFC_length, List.length_ofFn]
  rw [forFC, FormalCircuit.mapOut_output, List.getD_eq_getElem _ _ (by rw [hlen]; exact i.isLt)]
  have := congrArg (·[i.val]?) hl
  simp only [List.getElem?_map, List.getElem?_ofFn, List.getElem?_eq_getElem
    (show i.val < ((listFC (List.ofFn f)).main.output n).length by rw [hlen]; exact i.isLt),
    Option.map_some] at this
  simpa using this

theorem forFC_assumptions (d : α) (f : Fin k → FormalCircuit q α) (D : α → ℕ → Prop)
    (hDm : ∀ a m m', D a m → m ≤ m' → D a m') (hd : ∀ m, D d m) {n : ℕ}
    (hf : ∀ i m, n ≤ m → (f i).Assumptions m ∧ D ((f i).main.output m) ((f i).main.next m)) :
    (forFC d f).Assumptions n ∧ ∀ i, D ((forFC d f).main.output n i) ((forFC d f).main.next n) := by
  obtain ⟨ha, hD⟩ := listFC_assumptions D hDm (List.ofFn f) n fun c hc m hm => by
    obtain ⟨i, rfl⟩ := List.mem_ofFn.mp hc
    exact hf i m hm
  refine ⟨ha, fun i => ?_⟩
  rw [forFC, FormalCircuit.mapOut_output, FormalCircuit.mapOut_next]
  by_cases hi : i.val < ((listFC (List.ofFn f)).main.output n).length
  · rw [List.getD_eq_getElem _ _ hi]
    exact hD _ (List.getElem_mem hi)
  · rw [List.getD_eq_default _ _ (by omega)]
    exact hd _

theorem listFC_spec : ∀ (cs : List (FormalCircuit q α)) {n : ℕ} {env : Env q},
    (listFC cs).Spec n env → ∀ c ∈ cs, ∃ m, c.Spec m env
  | [], _, _, _, c, hc => absurd hc List.not_mem_nil
  | c' :: cs, n, env, h, c, hc => by
    rw [listFC] at h
    obtain ⟨h₁, h₂⟩ := (FormalCircuit.andThen_spec _ _ n env).mp h
    rcases List.mem_cons.mp hc with rfl | hc
    · exact ⟨n, h₁⟩
    · exact listFC_spec cs h₂ c hc

/-- Every index's circuit means its meaning, at its own start. -/
theorem forFC_spec (d : α) (f : Fin k → FormalCircuit q α) {n : ℕ} {env : Env q}
    (h : (forFC d f).Spec n env) (i : Fin k) : ∃ m, (f i).Spec m env :=
  listFC_spec (List.ofFn f) h (f i) (List.mem_ofFn.mpr ⟨i, rfl⟩)

theorem listFC_pre_rows : ∀ (cs : List (FormalCircuit q α)) (n : ℕ) (env : Env q),
    (∀ c ∈ cs, ∀ m, fill (c.main.ops m) env = env) → (∀ c ∈ cs, ∀ m, c.Pre m env) →
      (listFC cs).Pre n env
  | [], _, _, _, _ => trivial
  | c :: cs, n, env, hf, hp => by
    rw [listFC]
    refine ⟨hp c (List.mem_cons_self ..) n, ?_⟩
    rw [hf c (List.mem_cons_self ..) n]
    exact listFC_pre_rows cs _ env (fun c' hc' => hf c' (List.mem_cons_of_mem _ hc'))
      fun c' hc' => hp c' (List.mem_cons_of_mem _ hc')

/-- One circuit per index whose steps are rows only: its precondition at `env` is every index's. -/
theorem forFC_pre_rows (d : α) (f : Fin k → FormalCircuit q α) {n : ℕ} {env : Env q}
    (hf : ∀ i m, fill ((f i).main.ops m) env = env) (hp : ∀ i m, (f i).Pre m env) :
    (forFC d f).Pre n env :=
  listFC_pre_rows (List.ofFn f) n env (fun c hc m => by
    obtain ⟨i, rfl⟩ := List.mem_ofFn.mp hc
    exact hf i m) fun c hc m => by
    obtain ⟨i, rfl⟩ := List.mem_ofFn.mp hc
    exact hp i m

omit [NeZero q] in
theorem agree_le {E E' : Env q} {n n' : ℕ} (h : ∀ i < n, E i = E' i) (hn : n' ≤ n) :
    ∀ i < n', E i = E' i := fun i hi => h i (by omega)

omit [NeZero q] in
theorem agree_trans {E E' E'' : Env q} {n : ℕ} (h : ∀ i < n, E i = E' i)
    (h' : ∀ i < n, E' i = E'' i) : ∀ i < n, E i = E'' i := fun i hi => (h i hi).trans (h' i hi)

theorem forFC_noPre (d : α) (f : Fin k → FormalCircuit q α) (hf : ∀ i, (f i).NoPre) :
    (forFC d f).NoPre := fun m env =>
  listFC_noPre_ofFn f hf m env

end For

/-! ## One and the successor in `F_q` -/

theorem ofNat_val_succ (a : Fin Q) : Fin.ofNat Q (a.val + 1) = a + 1 := by
  ext
  simp [Fin.val_add, Nat.add_mod]

theorem val_one_Q : (1 : Fin Q).val = 1 := by
  rw [Fin.val_one']
  exact Nat.mod_eq_of_lt (by rw [Params.v1Modulus]; norm_num)

theorem one_ne_zero_Q : (1 : Fin Q) ≠ 0 := fun h =>
  absurd (congrArg Fin.val h) (by rw [val_one_Q, Fin.val_zero]; omega)

/-! ## Scaling by an element -/

section Scale

/-- `c · x` on every coefficient of a ring element. -/
def RqC.scale {q m : ℕ} [NeZero q] (c : Fin q) (x : RqC q m) : RqC q m :=
  RqC.ofFn fun j => c * x.coeff j

/-- `c · x` on both coordinates of an element of `E`. -/
def Fq2.scale {q r : ℕ} [NeZero q] (c : Fin q) (x : Fq2 q r) : Fq2 q r :=
  ⟨c * x.re, c * x.im⟩

theorem RqC.scale_one {q m : ℕ} [NeZero q] (x : RqC q m) : RqC.scale 1 x = x := by
  simp only [RqC.scale, one_mul, RqC.ofFn_coeff]

theorem RqC.scale_zero {q m : ℕ} [NeZero q] (x : RqC q m) : RqC.scale 0 x = 0 := by
  simp only [RqC.scale, zero_mul]
  rfl

end Scale

/-! ## The scaling circuits -/

section ScaleCircuit

variable {r κ ℓ₁ n t : ℕ}

/-- The selection of `v` over `0` by `e` is `e · v`. -/
theorem selectZero_spec {q : ℕ} [NeZero q] {e v : Lin q} {m : ℕ} {env : Env q} (h : (selectCircuit e v 0).Spec m env) :
    ((selectCircuit e v 0).main.output m).eval env = e.eval env * v.eval env := by
  show ((select e v 0).output m).eval env = _
  rw [h, Lin.eval_zero, zero_add, sub_zero]

theorem selectZero_assumptions {q : ℕ} [NeZero q] {e v : Lin q} {m : ℕ} (he : e.DependsBelow m)
    (hv : v.DependsBelow m) :
    (selectCircuit e v 0).Assumptions m ∧
      ((selectCircuit e v 0).main.output m).DependsBelow ((selectCircuit e v 0).main.next m) :=
  ⟨⟨he, hv, Lin.dependsBelow_zero m⟩, Lin.dependsBelow_var (Nat.lt_succ_self m)⟩

/-- `e · y` on every coefficient of a ring element, one row each. -/
def rScaleFC (e : Lin Q) (y : RLin Q 64) : FormalCircuit Q (RLin Q 64) :=
  forFC 0 fun j : Fin 64 => selectCircuit e (y j) 0

theorem rScaleFC_sound (e : Lin Q) (y : RLin Q 64) {m : ℕ} {env : Env Q}
    (h : (rScaleFC e y).Spec m env) :
    ((rScaleFC e y).main.output m).eval env = RqC.scale (e.eval env) (y.eval env) := by
  have hj := forFC_sound 0 _ (·.eval env) (fun j => e.eval env * (y j).eval env)
    (fun _ _ hs => selectZero_spec hs) h
  rw [RLin.eval, RqC.scale]
  refine congrArg RqC.ofFn (funext fun j => ?_)
  rw [rScaleFC, hj j, RLin.eval, RqC.coeff_ofFn]

theorem rScaleFC_assumptions {e : Lin Q} {y : RLin Q 64} {m : ℕ} (he : e.DependsBelow m)
    (hy : y.DependsBelow m) :
    (rScaleFC e y).Assumptions m ∧
      RLin.DependsBelow ((rScaleFC e y).main.output m) ((rScaleFC e y).main.next m) :=
  forFC_assumptions 0 _ (fun a m => Lin.DependsBelow a m) (fun _ _ _ h hm => h.mono hm)
    Lin.dependsBelow_zero fun j _ hm => selectZero_assumptions (he.mono hm) ((hy j).mono hm)

theorem rScaleFC_noPre (e : Lin Q) (y : RLin Q 64) : (rScaleFC e y).NoPre :=
  forFC_noPre 0 _ fun _ _ _ => trivial

/-- `e · x` on both coordinates of an element of `E`, two rows. -/
def eScaleFC {q : ℕ} [NeZero q] (e : Lin q) (x : ELin q) : FormalCircuit q (ELin q) :=
  (selectCircuit e x.re 0).andThen fun a => (selectCircuit e x.im 0).mapOut fun b => ⟨a, b⟩

theorem eScaleFC_sound {q : ℕ} [NeZero q] (e : Lin q) (x : ELin q) {m : ℕ} {env : Env q}
    (h : (eScaleFC e x).Spec m env) :
    (((eScaleFC e x).main.output m).eval env : Fq2 q r) = Fq2.scale (e.eval env) (x.eval env) := by
  obtain ⟨h₁, h₂⟩ := h
  have e₁ := selectZero_spec h₁
  have e₂ := selectZero_spec h₂
  simp only [eScaleFC, FormalCircuit.andThen_output, FormalCircuit.mapOut_output, ELin.eval,
    Fq2.scale]
  rw [e₁, e₂]

theorem eScaleFC_assumptions {q : ℕ} [NeZero q] {e : Lin q} {x : ELin q} {m : ℕ} (he : e.DependsBelow m)
    (hx : x.DependsBelow m) :
    (eScaleFC e x).Assumptions m ∧
      ((eScaleFC e x).main.output m).DependsBelow ((eScaleFC e x).main.next m) := by
  obtain ⟨ha, hd⟩ := selectZero_assumptions he hx.1
  have hle := (selectCircuit e x.re 0).le_next m
  obtain ⟨hb, hd'⟩ := selectZero_assumptions (he.mono hle) (hx.2.mono hle)
  exact ⟨⟨ha, hb⟩, hd.mono ((selectCircuit e x.im 0).le_next _), hd'⟩

theorem eScaleFC_noPre {q : ℕ} [NeZero q] (e : Lin q) (x : ELin q) : (eScaleFC e x).NoPre :=
  FormalCircuit.andThen_noPre (fun _ _ => trivial) fun _ _ _ => trivial

/-- `e · v` on a vector of ring elements. -/
def vecScaleFC {k : ℕ} (e : Lin Q) (v : Fin k → RLin Q 64) : FormalCircuit Q (Fin k → RLin Q 64) :=
  forFC RLin.zero fun i => rScaleFC e (v i)

/-- `e · v` on a vector of elements of `E`. -/
def eVecScaleFC {k : ℕ} (e : Lin Q) (v : Fin k → ELin Q) : FormalCircuit Q (Fin k → ELin Q) :=
  forFC ELin.zero fun i => eScaleFC e (v i)

theorem vecScaleFC_assumptions {k : ℕ} {e : Lin Q} {v : Fin k → RLin Q 64} {m : ℕ}
    (he : e.DependsBelow m) (hv : ∀ i, (v i).DependsBelow m) :
    (vecScaleFC e v).Assumptions m ∧
      ∀ i, ((vecScaleFC e v).main.output m i).DependsBelow ((vecScaleFC e v).main.next m) :=
  forFC_assumptions RLin.zero _ (fun a m => RLin.DependsBelow a m) (fun _ _ _ h hm => h.mono hm)
    RLin.dependsBelow_zero fun i _ hm => rScaleFC_assumptions (he.mono hm) ((hv i).mono hm)

theorem eVecScaleFC_assumptions {k : ℕ} {e : Lin Q} {v : Fin k → ELin Q} {m : ℕ}
    (he : e.DependsBelow m) (hv : ∀ i, (v i).DependsBelow m) :
    (eVecScaleFC e v).Assumptions m ∧
      ∀ i, ((eVecScaleFC e v).main.output m i).DependsBelow ((eVecScaleFC e v).main.next m) :=
  forFC_assumptions ELin.zero _ (fun a m => ELin.DependsBelow a m) (fun _ _ _ h hm => h.mono hm)
    ELin.dependsBelow_zero fun i _ hm => eScaleFC_assumptions (he.mono hm) ((hv i).mono hm)

end ScaleCircuit

/-! ## Where forms depend -/

section Depends

variable {r κ ℓ₁ s t : ℕ}

theorem lists_depends_mono {L : List (Lin Q)} {n n' : ℕ} (h : ∀ f ∈ L, f.DependsBelow n)
    (hn : n ≤ n') : ∀ f ∈ L, f.DependsBelow n' := fun f hf => (h f hf).mono hn


theorem condEqs_assumptions {w : ℕ} {b : Lin Q} {x y : Fin w → Lin Q} {n : ℕ}
    (hb : b.DependsBelow n) (hx : ∀ j, (x j).DependsBelow n) (hy : ∀ j, (y j).DependsBelow n) :
    (forFC () fun j => condEqCircuit b (x j) (y j)).Assumptions n :=
  (forFC_assumptions () (fun j => condEqCircuit b (x j) (y j)) (fun _ _ => True) (fun _ _ _ _ _ => trivial) (fun _ => trivial)
    fun j _ hm =>
      ⟨condEqCircuit_assumptions (hb.mono hm) ((hx j).mono hm) ((hy j).mono hm), trivial⟩).1

theorem eqs_assumptions {w : ℕ} {x y : Fin w → Lin Q} {n : ℕ} (hx : ∀ j, (x j).DependsBelow n)
    (hy : ∀ j, (y j).DependsBelow n) : (forFC () fun j => eqCircuit (x j) (y j)).Assumptions n :=
  (forFC_assumptions () (fun j => eqCircuit (x j) (y j)) (fun _ _ => True) (fun _ _ _ _ _ => trivial) (fun _ => trivial)
    fun j _ hm => ⟨eqCircuit_assumptions ((hx j).mono hm) ((hy j).mono hm), trivial⟩).1

theorem getD_depends_fin {w : ℕ} {L : List (Lin Q)} {n : ℕ} (h : ∀ f ∈ L, f.DependsBelow n) :
    ∀ j : Fin w, (L.getD j 0).DependsBelow n := fun j => Lin.getD_depends h j

/-- `n ≤ e` where `e` is `n` behind a chain of circuits' ends, one `le_next` at a time, without
unfolding any circuit. -/
macro "le_nexts" : tactic =>
  `(tactic| repeat (first | with_reducible exact le_rfl |
    with_reducible refine le_trans ?_ (FormalCircuit.le_next _ _)))

end Depends

end ProtogaLattice.Exec.Circuit
