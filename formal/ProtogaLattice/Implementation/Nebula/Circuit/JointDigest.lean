import ProtogaLattice.Implementation.Nebula.Circuit.HashChecks
import ProtogaLattice.Implementation.Nebula.Circuit.Joint

/-!
# Domain-separated opening checks for the joint state

DR-038. The ROM and boundary hashes put the domain and word count in the capacity.
-/

namespace ProtogaLattice.Exec.Memory.Joint

open Circuit

local notation "Q" => fieldModulus

def initial (domain size : ℕ) : List F :=
  List.replicate Poseidon2.rate 0 ++ [natWord domain, natWord size, 0, 0]

def initialForms (domain size : ℕ) : LBlock Q :=
  let iv := Duplex.toBlock (initial domain size)
  (fun i => .ofConst (iv.1 i), fun i => .ofConst (iv.2 i))

theorem initial_eval (domain size : ℕ) (env : Circuit.Env Q) :
    stateValues env (initialForms domain size) = initial domain size := by
  rw [stateValues]
  have he : evalBlock env (initialForms domain size) = Duplex.toBlock (initial domain size) := by
    ext <;> simp [evalBlock, initialForms, Lin.eval_ofConst]
  rw [he, ofBlock_toBlock rfl]

theorem absorb_length (domain : ℕ) (es : List F) :
    (Transcript.absorb (initial domain es.length) es).length = 16 := by
  rw [absorb_eq]
  suffices ∀ (cs : List (Fin Poseidon2.rate → F)) (st : List F), st.length = 16 →
      (cs.foldl (fun s c => Poseidon2.absorbBlock s (List.ofFn c)) st).length = 16 from
    this _ _ rfl
  intro cs
  induction cs with
  | nil => exact fun _ h => h
  | cons c cs ih =>
    intro st _
    apply ih
    simp only [Poseidon2.absorbBlock, Poseidon2.permute]
    rw [Exec.Poseidon2.length_permute Exec.Poseidon2.v1 (by simp [Poseidon2.width])]
    simp [Poseidon2.width]

theorem digest_length (domain : ℕ) (es : List F) : (digest domain es).length = 4 := by
  change ((Transcript.absorb (initial domain es.length) es).take 4).length = 4
  rw [List.length_take, absorb_length]
  rfl

theorem digest_getD (domain : ℕ) (es : List F) (k : Fin 4) :
    (digest domain es).getD k.val 0 =
      (Transcript.absorb (initial domain es.length) es).getD k.val 0 := by
  rw [List.getD_eq_getElem _ _ (by rw [digest_length]; exact k.isLt),
    List.getD_eq_getElem _ _ (by rw [absorb_length]; omega)]
  exact List.getElem_take

def absorbJoint (domain : ℕ) (xs : List (Lin Q)) : FormalCircuit Q (LBlock Q) :=
  absorbChunks (initialForms domain xs.length) (formChunks xs)

theorem absorbJoint_sound (domain : ℕ) (xs : List (Lin Q)) {n : ℕ} {env : Circuit.Env Q}
    (h : (absorbJoint domain xs).Spec n env) :
    stateValues env ((absorbJoint domain xs).main.output n) =
      Transcript.absorb (initial domain (wordValues env xs).length) (wordValues env xs) := by
  rw [absorbJoint, absorbChunks_sound _ _ n env h, formChunks_values, initial_eval, absorb_eq]
  simp only [wordValues, List.length_map]

theorem absorbJoint_assumptions (domain : ℕ) (xs : List (Lin Q)) {n : ℕ}
    (hx : ∀ x ∈ xs, x.DependsBelow n) :
    (absorbJoint domain xs).Assumptions n ∧
      BlockBelow ((absorbJoint domain xs).main.output n) ((absorbJoint domain xs).main.next n) := by
  refine absorbChunks_assumptions _ _ n (blockBelow_iff.mpr
    ⟨fun _ => Lin.dependsBelow_ofConst _ _, fun _ => Lin.dependsBelow_ofConst _ _⟩) ?_
  intro c hc i
  obtain ⟨k, -, rfl⟩ := List.mem_map.mp hc
  simp only [formPad]
  by_cases hi : i.val < ((xs.drop (k * Poseidon2.rate)).take Poseidon2.rate).length
  · rw [List.getD_eq_getElem _ _ hi]
    exact hx _ (List.mem_of_mem_drop (List.mem_of_mem_take (List.getElem_mem hi)))
  · rw [List.getD_eq_default _ _ (by omega)]
    exact Lin.dependsBelow_zero n

variable (wire : ℕ → Lin Q) (domain : ℕ) (es : List Expr) (target : Fin 4 → Lin Q)
  {n : ℕ} {env : Circuit.Env Q}

def jointDigestCheck : FormalCircuit Q Unit :=
  ((exprsCircuit wire es).andThen fun xs => (absorbJoint domain xs).andThen fun st =>
    lanesCheck st target).mapOut fun _ => ()

theorem jointDigestCheck_sound (h : (jointDigestCheck wire domain es target).Spec n env) :
    (fun k : Fin 4 => (digest domain (es.map (Expr.eval (wireValues wire env)))).getD k.val 0) =
      fun k => (target k).eval env := by
  have spec : ((exprsCircuit wire es).andThen fun xs => (absorbJoint domain xs).andThen fun st =>
      lanesCheck st target).Spec n env := h
  obtain ⟨words, tail⟩ := (FormalCircuit.andThen_spec _ _ n env).mp spec
  obtain ⟨absorbed, check⟩ := (FormalCircuit.andThen_spec _ _ _ env).mp tail
  have values := absorbJoint_sound _ _ absorbed
  rw [exprsCircuit_sound wire es words] at values
  funext k
  obtain ⟨m, hm⟩ := forFC_spec () _ check k
  have zero := isZeroCircuit_spec.mp hm
  rw [Lin.eval_sub, sub_eq_zero] at zero
  rw [← zero, ← stateValues_rate, values, digest_getD]
  rfl

theorem jointDigestCheck_assumptions (hw : WiresBelow wire n)
    (ht : ∀ k, (target k).DependsBelow n) :
    (jointDigestCheck wire domain es target).Assumptions n := by
  have hb := exprsCircuit_assumptions wire es hw
  have ha := absorbJoint_assumptions domain _ hb.2
  refine ⟨hb.1, ha.1, (forFC_assumptions () _ (fun _ _ => True) (fun _ _ _ _ _ => trivial)
    (fun _ => trivial) fun k m hm => ⟨?_, trivial⟩).1⟩
  have h₁ := (exprsCircuit wire es).le_next n
  have h₂ := (absorbJoint domain ((exprsCircuit wire es).main.output n)).le_next
    ((exprsCircuit wire es).main.next n)
  exact isZeroCircuit_assumptions.mpr
    ((((blockBelow_iff.mp ha.2).1 (lane k)).mono hm).sub ((ht k).mono (by omega)))

theorem jointDigestCheck_pre (hw : WiresBelow wire n) (ht : ∀ k, (target k).DependsBelow n)
    (hold : (fun k : Fin 4 =>
      (digest domain (es.map (Expr.eval (wireValues wire env)))).getD k.val 0) =
      fun k => (target k).eval env) : (jointDigestCheck wire domain es target).Pre n env := by
  show ((exprsCircuit wire es).andThen fun xs => (absorbJoint domain xs).andThen fun st =>
    lanesCheck st target).Pre n env
  have hb := exprsCircuit_assumptions wire es hw
  refine FormalCircuit.andThen_pre_of hb.1 (exprsCircuit_noPre wire es n env)
    fun env₁ hs₁ agree₁ => ?_
  have ha := absorbJoint_assumptions domain _ hb.2
  refine FormalCircuit.andThen_pre_of ha.1 (absorbChunks_noPre _ _ _ env₁) fun env₂ hs₂ agree₂ => ?_
  refine forFC_pre_rows () _ (fun _ _ => isZeroCircuit_fill _ _ _) fun k m =>
    isZeroCircuit_pre.mpr ?_
  have h₁ := (exprsCircuit wire es).le_next n
  have forms : wordValues env₂ ((exprsCircuit wire es).main.output n) =
      es.map (Expr.eval (wireValues wire env)) := by
    rw [← wireValues_agree hw agree₁, ← exprsCircuit_sound wire es hs₁]
    exact List.map_congr_left fun x hx => (hb.2 x hx) _ _ agree₂
  have values := absorbJoint_sound domain _ hs₂
  rw [forms] at values
  have same : (target k).eval env₂ = (target k).eval env :=
    (ht k) _ _ fun i hi => (agree₂ i (by omega)).trans (agree₁ i hi)
  rw [Lin.eval_sub, sub_eq_zero, same, ← stateValues_rate, values]
  exact (digest_getD domain _ k).symm.trans (congrFun hold k)

end ProtogaLattice.Exec.Memory.Joint
