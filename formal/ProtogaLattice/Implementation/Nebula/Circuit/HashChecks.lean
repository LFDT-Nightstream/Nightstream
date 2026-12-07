import ProtogaLattice.Implementation.Nebula.Circuit.Compile
import ProtogaLattice.Implementation.Nebula.Circuit.SpongeCircuit

/-!
# The memory circuit's hash checks

Decision records: `paper/decisions/DR-029-starstream-prover.md`, unit S3, and
`paper/decisions/DR-033-superneo-configuration.md`, item 2. SuperNeo's memory
circuit checks two state digests, three record chains and the challenge transcript against witness
words (`Lifecycle/Nebula/MemoryCircuit.lean` at `4630ccf`, `hashChecks`). Here each check is one
formal circuit over the polynomials of its blocks.

* `exprsCircuit wire es`, `blocksCircuit wire bs`: polynomials as forms (`exprCircuit`), in order.
* `digestCheck wire bs target`: the framed blocks `bs` absorbed from the zero state, and their
  digest's four lanes equal to the forms `target`. Its rows give `digestOfBlocks` of the blocks'
  values equal to the targets' values (`digestCheck_sound`), and when that holds the prover's
  assignment makes its rows hold (`digestCheck_pre`).
* `etaCheck wire bs target`: the blocks absorbed, then DR-033's three lane-0 reads with a
  permutation between each two, read `k` equal to the form `target k` (`etaCheck_sound`,
  `etaCheck_pre`).
-/

namespace ProtogaLattice.Exec.Memory

open Circuit

local notation "Q" => fieldModulus

variable (wire : ℕ → Lin Q)

/-- The wires depend only on the columns below `n`. -/
def WiresBelow (n : ℕ) : Prop := ∀ i, (wire i).DependsBelow n

theorem WiresBelow.mono {wire : ℕ → Lin Q} {n m : ℕ} (h : WiresBelow wire n) (le : n ≤ m) :
    WiresBelow wire m := fun i => (h i).mono le

theorem wireValues_agree {wire : ℕ → Lin Q} {n : ℕ} (hw : WiresBelow wire n) {env env' : Circuit.Env Q}
    (agree : ∀ i < n, env' i = env i) : wireValues wire env' = wireValues wire env :=
  funext fun i => (hw i) _ _ agree

/-! ### Polynomials as forms -/

/-- Polynomials as forms, in order. -/
def exprsCircuit (es : List Expr) : FormalCircuit Q (List (Lin Q)) :=
  listFC (es.map (exprCircuit wire))

theorem exprsCircuit_sound (es : List Expr) {n : ℕ} {env : Circuit.Env Q}
    (h : (exprsCircuit wire es).Spec n env) :
    wordValues env ((exprsCircuit wire es).main.output n) = es.map (Expr.eval (wireValues wire env)) :=
  listFC_sound (fun x : Lin Q => x.eval env) (es.map (exprCircuit wire))
    (es.map (Expr.eval (wireValues wire env)))
    (by simp) n env (fun j hj m hs => by
      simp only [List.getElem_map] at hs ⊢
      exact exprCircuit_sound wire _ m env hs) h

theorem exprsCircuit_assumptions (es : List Expr) {n : ℕ} (hw : WiresBelow wire n) :
    (exprsCircuit wire es).Assumptions n ∧
      ∀ x ∈ (exprsCircuit wire es).main.output n, x.DependsBelow ((exprsCircuit wire es).main.next n) :=
  listFC_assumptions (fun (x : Lin Q) m => x.DependsBelow m) (fun _ _ _ h le => h.mono le)
    (es.map (exprCircuit wire)) n fun c hc m hm => by
    obtain ⟨e, -, rfl⟩ := List.mem_map.mp hc
    exact exprCircuit_assumptions wire e m (hw.mono hm)

theorem exprsCircuit_noPre (es : List Expr) : (exprsCircuit wire es).NoPre := fun n env =>
  listFC_pre _ n env fun c hc m env' => by
    obtain ⟨e, -, rfl⟩ := List.mem_map.mp hc
    exact exprCircuit_noPre wire e m env'

/-- Blocks of polynomials as blocks of forms. -/
def blocksCircuit (bs : List (List Expr)) : FormalCircuit Q (List (List (Lin Q))) :=
  listFC (bs.map (exprsCircuit wire))

/-- Blocks of polynomials at the wires' values. -/
def blockValues (env : Circuit.Env Q) (bs : List (List Expr)) : List (List F) :=
  bs.map (List.map (Expr.eval (wireValues wire env)))

theorem blockValues_agree {n : ℕ} (hw : WiresBelow wire n) {env env' : Circuit.Env Q}
    (agree : ∀ i < n, env' i = env i) (bs : List (List Expr)) :
    blockValues wire env' bs = blockValues wire env bs := by
  rw [blockValues, blockValues, wireValues_agree hw agree]

theorem blocksCircuit_sound (bs : List (List Expr)) {n : ℕ} {env : Circuit.Env Q}
    (h : (blocksCircuit wire bs).Spec n env) :
    ((blocksCircuit wire bs).main.output n).map (wordValues env) = blockValues wire env bs :=
  listFC_sound (wordValues env) (bs.map (exprsCircuit wire)) (blockValues wire env bs)
    (by simp [blockValues]) n env
    (fun j hj m hs => by
      simp only [List.getElem_map, blockValues] at hs ⊢
      exact exprsCircuit_sound wire _ hs) h

theorem blocksCircuit_assumptions (bs : List (List Expr)) {n : ℕ} (hw : WiresBelow wire n) :
    (blocksCircuit wire bs).Assumptions n ∧
      ∀ b ∈ (blocksCircuit wire bs).main.output n, ∀ x ∈ b,
        x.DependsBelow ((blocksCircuit wire bs).main.next n) :=
  listFC_assumptions (fun (b : List (Lin Q)) m => ∀ x ∈ b, x.DependsBelow m)
    (fun _ _ _ h le x hx => (h x hx).mono le) (bs.map (exprsCircuit wire)) n fun c hc m hm => by
      obtain ⟨b, -, rfl⟩ := List.mem_map.mp hc
      exact exprsCircuit_assumptions wire b (hw.mono hm)

theorem blocksCircuit_noPre (bs : List (List Expr)) : (blocksCircuit wire bs).NoPre := fun n env =>
  listFC_pre _ n env fun c hc m env' => by
    obtain ⟨b, -, rfl⟩ := List.mem_map.mp hc
    exact exprsCircuit_noPre wire b m env'

/-! ### Lanes of a state -/

theorem stateValues_rate (env : Circuit.Env Q) (st : LBlock Q) (k : Fin Poseidon2.rate) :
    (stateValues env st).getD k.val 0 = (st.1 k).eval env := by
  have := k.isLt
  rw [stateValues, List.getD_eq_getElem _ _ (by simp [Duplex.ofBlock]; simp [Poseidon2.rate] at this; omega)]
  simp only [Duplex.ofBlock, List.getElem_ofFn, evalBlock]
  rw [dite_eq_left (by simpa [Duplex.rate, Poseidon2.rate] using this)]
  rfl

/-- The lane `k < 4` of a state's rate, as a rate index. -/
def lane (k : Fin 4) : Fin Poseidon2.rate := ⟨k.val, by simp [Poseidon2.rate]; omega⟩

/-! ### Asserts -/

theorem isZeroCircuit_spec {x : Lin Q} {n : ℕ} {env : Circuit.Env Q} :
    (isZeroCircuit x).Spec n env ↔ x.eval env = 0 := Iff.rfl

theorem isZeroCircuit_pre {x : Lin Q} {n : ℕ} {env : Circuit.Env Q} :
    (isZeroCircuit x).Pre n env ↔ x.eval env = 0 := Iff.rfl

theorem isZeroCircuit_fill (x : Lin Q) (n : ℕ) (env : Circuit.Env Q) :
    fill ((isZeroCircuit x).main.ops n) env = env := rfl

theorem isZeroCircuit_assumptions {x : Lin Q} {n : ℕ} :
    (isZeroCircuit x).Assumptions n ↔ x.DependsBelow n := Iff.rfl

/-! ### Digests -/

/-- The four asserts `st.1 k = target k`. -/
def lanesCheck (st : LBlock Q) (target : Fin 4 → Lin Q) : FormalCircuit Q (Fin 4 → Unit) :=
  forFC () fun k => isZeroCircuit (st.1 (lane k) - target k)

/-- The framed blocks `bs` absorbed from the zero state, their digest's four lanes equal to
`target`. -/
def digestCheck (bs : List (List Expr)) (target : Fin 4 → Lin Q) : FormalCircuit Q Unit :=
  ((blocksCircuit wire bs).andThen fun forms => (absorbedCircuit forms).andThen fun st =>
    lanesCheck st target).mapOut fun _ => ()

theorem digestCheck_sound (bs : List (List Expr)) (target : Fin 4 → Lin Q) {n : ℕ} {env : Circuit.Env Q}
    (h : (digestCheck wire bs target).Spec n env) :
    squeezeDigest (absorbed (blockValues wire env bs)) = fun k => (target k).eval env := by
  have h' : ((blocksCircuit wire bs).andThen fun forms => (absorbedCircuit forms).andThen fun st =>
      lanesCheck st target).Spec n env := h
  obtain ⟨hb, hrest⟩ := (FormalCircuit.andThen_spec _ _ n env).mp h'
  obtain ⟨habs, hl⟩ := (FormalCircuit.andThen_spec _ _ _ env).mp hrest
  have absorbedValues := absorbedCircuit_sound _ habs
  rw [blocksCircuit_sound wire bs hb] at absorbedValues
  funext k
  obtain ⟨m, hm⟩ := forFC_spec () _ hl k
  have zero := isZeroCircuit_spec.mp hm
  rw [Lin.eval_sub, sub_eq_zero] at zero
  rw [← zero, ← stateValues_rate, absorbedValues]
  rfl

/-- The state `digestCheck` at `n` absorbs the blocks `bs` into: its four lanes are the digest. -/
def digestState (bs : List (List Expr)) (n : ℕ) : LBlock Q :=
  (absorbedCircuit ((blocksCircuit wire bs).main.output n)).main.output
    ((blocksCircuit wire bs).main.next n)

/-- When `digestCheck` holds, each lane of its state is its target's value. -/
theorem digestCheck_lanes (bs : List (List Expr)) (target : Fin 4 → Lin Q) {n : ℕ}
    {env : Circuit.Env Q} (h : (digestCheck wire bs target).Spec n env) (k : Fin 4) :
    ((digestState wire bs n).1 (lane k)).eval env = (target k).eval env := by
  have h' : ((blocksCircuit wire bs).andThen fun forms => (absorbedCircuit forms).andThen fun st =>
      lanesCheck st target).Spec n env := h
  obtain ⟨-, hrest⟩ := (FormalCircuit.andThen_spec _ _ n env).mp h'
  obtain ⟨-, hl⟩ := (FormalCircuit.andThen_spec _ _ _ env).mp hrest
  obtain ⟨m, hm⟩ := forFC_spec () _ hl k
  have zero := isZeroCircuit_spec.mp hm
  rw [Lin.eval_sub, sub_eq_zero] at zero
  exact zero

theorem digestCheck_assumptions (bs : List (List Expr)) (target : Fin 4 → Lin Q) {n : ℕ}
    (hw : WiresBelow wire n) (ht : ∀ k, (target k).DependsBelow n) :
    (digestCheck wire bs target).Assumptions n := by
  have hb := blocksCircuit_assumptions wire bs hw
  have ha := absorbedCircuit_assumptions _ hb.2
  refine ⟨hb.1, ha.1, (forFC_assumptions () _ (fun _ _ => True) (fun _ _ _ _ _ => trivial)
    (fun _ => trivial) fun k m hm => ⟨?_, trivial⟩).1⟩
  have h₁ := (blocksCircuit wire bs).le_next n
  have h₂ := (absorbedCircuit ((blocksCircuit wire bs).main.output n)).le_next
    ((blocksCircuit wire bs).main.next n)
  exact isZeroCircuit_assumptions.mpr
    ((((blockBelow_iff.mp ha.2).1 (lane k)).mono hm).sub ((ht k).mono (by omega)))

/-- When the blocks' digest is the targets' values, the prover's assignment makes the rows hold. -/
theorem digestCheck_pre (bs : List (List Expr)) (target : Fin 4 → Lin Q) {n : ℕ} {env : Circuit.Env Q}
    (hw : WiresBelow wire n) (ht : ∀ k, (target k).DependsBelow n)
    (hold : squeezeDigest (absorbed (blockValues wire env bs)) = fun k => (target k).eval env) :
    (digestCheck wire bs target).Pre n env := by
  show ((blocksCircuit wire bs).andThen fun forms => (absorbedCircuit forms).andThen fun st =>
    lanesCheck st target).Pre n env
  have hb := blocksCircuit_assumptions wire bs hw
  refine FormalCircuit.andThen_pre_of hb.1 (blocksCircuit_noPre wire bs n env)
    fun env₁ hs₁ agree₁ => ?_
  have ha := absorbedCircuit_assumptions _ hb.2
  refine FormalCircuit.andThen_pre_of ha.1 (absorbChunks_noPre _ _ _ env₁) fun env₂ hs₂ agree₂ => ?_
  refine forFC_pre_rows () _ (fun _ _ => isZeroCircuit_fill _ _ _) fun k m =>
    isZeroCircuit_pre.mpr ?_
  have h₁ := (blocksCircuit wire bs).le_next n
  have forms : ((blocksCircuit wire bs).main.output n).map (wordValues env₂) =
      blockValues wire env bs := by
    rw [← blockValues_agree wire hw agree₁, ← blocksCircuit_sound wire bs hs₁]
    apply List.map_congr_left
    intro b hbm
    apply List.map_congr_left
    intro x hx
    exact (hb.2 b hbm x hx) _ _ agree₂
  have values := absorbedCircuit_sound _ hs₂
  rw [forms] at values
  have targetSame : (target k).eval env₂ = (target k).eval env :=
    (ht k) _ _ fun i hi => (agree₂ i (by omega)).trans (agree₁ i hi)
  rw [Lin.eval_sub, sub_eq_zero, targetSame, ← stateValues_rate, values]
  exact congrFun hold k

/-! ### The challenge transcript -/

/-- The three asserts `reads[k] = target k`. -/
def readsCheck (reads : List (Lin Q)) (target : Fin 3 → Lin Q) : FormalCircuit Q (Fin 3 → Unit) :=
  forFC () fun k => isZeroCircuit (reads.getD k 0 - target k)

theorem readsCheck_assumptions {reads : List (Lin Q)} {target : Fin 3 → Lin Q} {m : ℕ}
    (hr : ∀ x ∈ reads, x.DependsBelow m) (ht : ∀ k, (target k).DependsBelow m) :
    (readsCheck reads target).Assumptions m := by
  refine (forFC_assumptions () _ (fun _ _ => True) (fun _ _ _ _ _ => trivial)
    (fun _ => trivial) fun k m' hm => ⟨?_, trivial⟩).1
  refine isZeroCircuit_assumptions.mpr (Lin.DependsBelow.sub ?_ ((ht k).mono hm))
  by_cases hk : k.val < reads.length
  · rw [List.getD_eq_getElem _ _ hk]
    exact (hr _ (List.getElem_mem hk)).mono hm
  · rw [List.getD_eq_default _ _ (by omega)]
    exact Lin.dependsBelow_zero m'

/-- The framed blocks `bs` absorbed from the zero state, then three lane-0 reads with a
permutation between each two, read `k` equal to `target k`. -/
def etaCheck (bs : List (List Expr)) (target : Fin 3 → Lin Q) : FormalCircuit Q Unit :=
  ((blocksCircuit wire bs).andThen fun forms => (absorbedCircuit forms).andThen fun st =>
    (squeezeCircuit st 3).andThen fun reads => readsCheck reads target).mapOut fun _ => ()

theorem laneReads_length (s : Poseidon2.State) : ∀ k, (laneReads s k).length = k
  | 0 => rfl
  | 1 => rfl
  | k + 2 => by rw [laneReads, List.length_cons, laneReads_length _ (k + 1)]

theorem getD_wordValues (env : Circuit.Env Q) (xs : List (Lin Q)) (k : ℕ) :
    (xs.getD k 0).eval env = (wordValues env xs).getD k 0 :=
  (Poseidon2.getD_map_zero (e := fun f : Lin Q => f.eval env) (Lin.eval_zero env) _ _).symm

theorem etaCheck_sound (bs : List (List Expr)) (target : Fin 3 → Lin Q) {n : ℕ} {env : Circuit.Env Q}
    (h : (etaCheck wire bs target).Spec n env) :
    ∀ k : Fin 3, (laneReads (absorbed (blockValues wire env bs)) 3).getD k 0 = (target k).eval env := by
  have h' : ((blocksCircuit wire bs).andThen fun forms => (absorbedCircuit forms).andThen fun st =>
      (squeezeCircuit st 3).andThen fun reads => readsCheck reads target).Spec n env := h
  obtain ⟨hb, hrest⟩ := (FormalCircuit.andThen_spec _ _ n env).mp h'
  obtain ⟨habs, hrest⟩ := (FormalCircuit.andThen_spec _ _ _ env).mp hrest
  obtain ⟨hsq, hr⟩ := (FormalCircuit.andThen_spec _ _ _ env).mp hrest
  have absorbedValues := absorbedCircuit_sound _ habs
  rw [blocksCircuit_sound wire bs hb] at absorbedValues
  have reads := squeezeCircuit_sound 3 _ _ env hsq
  rw [absorbedValues] at reads
  intro k
  obtain ⟨m, hm⟩ := forFC_spec () _ hr k
  have zero := isZeroCircuit_spec.mp hm
  rw [Lin.eval_sub, sub_eq_zero, getD_wordValues, reads] at zero
  exact zero

theorem etaCheck_assumptions (bs : List (List Expr)) (target : Fin 3 → Lin Q) {n : ℕ}
    (hw : WiresBelow wire n) (ht : ∀ k, (target k).DependsBelow n) :
    (etaCheck wire bs target).Assumptions n := by
  have hb := blocksCircuit_assumptions wire bs hw
  have ha := absorbedCircuit_assumptions _ hb.2
  have hs := squeezeCircuit_assumptions 3 _ _ ha.2
  have h₁ := (blocksCircuit wire bs).le_next n
  have h₂ := (absorbedCircuit ((blocksCircuit wire bs).main.output n)).le_next
    ((blocksCircuit wire bs).main.next n)
  have h₃ := (squeezeCircuit ((absorbedCircuit ((blocksCircuit wire bs).main.output n)).main.output
    ((blocksCircuit wire bs).main.next n)) 3).le_next
      ((absorbedCircuit ((blocksCircuit wire bs).main.output n)).main.next
        ((blocksCircuit wire bs).main.next n))
  exact ⟨hb.1, ha.1, hs.1, readsCheck_assumptions hs.2 fun k => (ht k).mono (by omega)⟩

theorem etaCheck_pre (bs : List (List Expr)) (target : Fin 3 → Lin Q) {n : ℕ} {env : Circuit.Env Q}
    (hw : WiresBelow wire n) (ht : ∀ k, (target k).DependsBelow n)
    (hold : ∀ k : Fin 3,
      (laneReads (absorbed (blockValues wire env bs)) 3).getD k 0 = (target k).eval env) :
    (etaCheck wire bs target).Pre n env := by
  show ((blocksCircuit wire bs).andThen fun forms => (absorbedCircuit forms).andThen fun st =>
    (squeezeCircuit st 3).andThen fun reads => readsCheck reads target).Pre n env
  have hb := blocksCircuit_assumptions wire bs hw
  refine FormalCircuit.andThen_pre_of hb.1 (blocksCircuit_noPre wire bs n env)
    fun env₁ hs₁ agree₁ => ?_
  have ha := absorbedCircuit_assumptions _ hb.2
  refine FormalCircuit.andThen_pre_of ha.1 (absorbChunks_noPre _ _ _ env₁) fun env₂ hs₂ agree₂ => ?_
  have hs := squeezeCircuit_assumptions 3 _ _ ha.2
  refine FormalCircuit.andThen_pre_of hs.1 (squeezeCircuit_noPre 3 _ _ env₂)
    fun env₃ hs₃ agree₃ => ?_
  refine forFC_pre_rows () _ (fun _ _ => isZeroCircuit_fill _ _ _) fun k m =>
    isZeroCircuit_pre.mpr ?_
  have h₁ := (blocksCircuit wire bs).le_next n
  have h₂ := (absorbedCircuit ((blocksCircuit wire bs).main.output n)).le_next
    ((blocksCircuit wire bs).main.next n)
  have forms : ((blocksCircuit wire bs).main.output n).map (wordValues env₂) =
      blockValues wire env bs := by
    rw [← blockValues_agree wire hw agree₁, ← blocksCircuit_sound wire bs hs₁]
    apply List.map_congr_left
    intro b hbm
    apply List.map_congr_left
    intro x hx
    exact (hb.2 b hbm x hx) _ _ agree₂
  have values := absorbedCircuit_sound _ hs₂
  rw [forms] at values
  have stateSame : stateValues env₃ ((absorbedCircuit ((blocksCircuit wire bs).main.output n)).main.output
      ((blocksCircuit wire bs).main.next n)) = stateValues env₂ ((absorbedCircuit
        ((blocksCircuit wire bs).main.output n)).main.output ((blocksCircuit wire bs).main.next n)) := by
    simp only [stateValues, evalBlock]
    obtain ⟨hr, hc⟩ := blockBelow_iff.mp ha.2
    congr 2
    · funext i
      exact (hr i) _ _ agree₃
    · funext j
      exact (hc j) _ _ agree₃
  have reads := squeezeCircuit_sound 3 _ _ env₃ hs₃
  rw [stateSame, values] at reads
  have targetSame : (target k).eval env₃ = (target k).eval env :=
    (ht k) _ _ fun i hi => ((agree₃ i (by omega)).trans (agree₂ i (by omega))).trans (agree₁ i hi)
  rw [Lin.eval_sub, sub_eq_zero, targetSame, getD_wordValues, reads]
  exact hold k

end ProtogaLattice.Exec.Memory
