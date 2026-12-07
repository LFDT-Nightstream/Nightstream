
import ProtogaLattice.Implementation.Circuits.Rows.TranscriptParts
import ProtogaLattice.Implementation.Circuits.Rows.FoldParts
import ProtogaLattice.Implementation.Circuits.Stack.Final
import ProtogaLattice.Implementation.Folding.Stack.Computation.Step
import ProtogaLattice.Implementation.Circuits.Gadgets.CompactSampler

/-!
# The step's transcript pieces as formal circuits

Decision record: `paper/decisions/DR-027-stacked-claims.md`, section 7 and the review's first risk,
unit A8b, with DR-018's Phase 4a, whose light transcript (`Circuit.Transcript`) this mirrors. The
step absorbs the statement, requests `α`, `β_lo` and `γ`, runs the rounds, absorbs the values,
requests `λ⃗`, absorbs the claims, requests `σ` and `δ`, absorbs `F`, and requests `α_f` and `c`
(`stackStepPattern`). The transcript on the lane cube (`Implementation.Circuits.Lane.Transcript`) is built from
these pieces; DR-030's unit H6e deleted the stacked transcript on the position cube.

* `stackOps`: the step's sponge operations. Which run, and how many elements each reads, depends
  only on the dimensions; `stackChallengesOf` reads the challenges from the requests' elements.
* `LStackProof`, `LStackChallenges`: the proof and the challenges as forms, for a ring of `N ≤ 64`
  coefficients. Each payload's forms evaluate to the payload's elements (`map_stackMsgForms`,
  `map_stackValueForms`, `map_stackClaimForms`, `map_stackFForms`), and depend only on the columns
  below a point when the forms do (`LStackProof.msgs_depends`, `LStackProof.eval_agree`).
* `chalNFC`: a challenge of `C` in `N ≤ 64` coefficients, the first `N` of `Implementation.Circuits.Gadgets.Sampler`'s 64,
  which are DR-023's (`coeff_challengeOfDraw_castLE`).
* `v1_twoN_lt`: `2N < q` at v1's prime for `N ≤ 64`.
-/

namespace ProtogaLattice.Exec.Circuit

open ProtogaLattice.Relations

variable {q : ℕ} [NeZero q]

/-! ## The stacked step's operations on values -/

/-- The stacked step's operations: absorb the statement's payloads; request `α`, `β_lo` and `γ`,
`2ℓ`, `2ℓ₀` and `2` elements; absorb each round's message, then request its challenge; absorb the
values; request `λ⃗`, `2ℓ₂` elements; absorb the claims; request `σ` and `δ`, five elements each;
absorb `F`; request `α_f` and `c`. -/
def stackOps {α : Type} (stmt msgs : List (List α)) (values claims F : List α) (ℓ₀ ℓ ℓ₂ : ℕ) :
    List (RoK.SpongeOp α) :=
  stmt.map .absorb ++ [.squeeze (2 * ℓ), .squeeze (2 * ℓ₀), .squeeze 2] ++
    msgs.flatMap (fun m => [.absorb m, .squeeze 2]) ++
    [.absorb values, .squeeze (2 * ℓ₂), .absorb claims, .squeeze 5, .squeeze 5, .absorb F,
      .squeeze 5, .squeeze 5]

/-- The requests of `stackOps`, stage by stage. -/
theorem opsV_stackOps (st : Duplex.State q) (stmt msgs : List (List (Fin q)))
    (values claims F : List (Fin q)) (ℓ₀ ℓ ℓ₂ : ℕ) :
    (opsV st (stackOps stmt msgs values claims F ℓ₀ ℓ ℓ₂)).1 =
      let a := squeezeVs (opsV st (stmt.map .absorb)).2 (2 * ℓ)
      let b := squeezeVs a.2 (2 * ℓ₀)
      let g := squeezeVs b.2 2
      let R := opsV g.2 (msgs.flatMap fun m => [.absorb m, .squeeze 2])
      let lam := squeezeVs (absorbS R.2 values) (2 * ℓ₂)
      let σ := squeezeVs (absorbS lam.2 claims) 5
      let δ := squeezeVs σ.2 5
      let αF := squeezeVs (absorbS δ.2 F) 5
      [a.1, b.1, g.1] ++ R.1 ++ [lam.1, σ.1, δ.1, αF.1, (squeezeVs αF.2 5).1] := by
  rw [stackOps, opsV_append, opsV_append, opsV_append, opsV_absorbs]
  rfl

/-- The stacked step's challenges from the requests' elements `outs` of `stackOps` with `ℓ`
rounds: `λ⃗` from the request after the rounds. -/
def stackChallengesOf {r N : ℕ} (ℓ₀ ℓ ℓ₂ : ℕ) (outs : List (List (Fin q))) :
    StackChallenges q r N ℓ₀ ℓ ℓ₂ where
  α i := pairE (outs.getD 0 []) i
  βlo i := pairE (outs.getD 1 []) i
  γ := pairE (outs.getD 2 []) 0
  ρ i := pairE (outs.getD (3 + i) []) 0
  lam i := pairE (outs.getD (3 + ℓ) []) i
  σ := challengeOfDraw fun k => (outs.getD (4 + ℓ) []).getD k 0
  δ := challengeOfDraw fun k => (outs.getD (5 + ℓ) []).getD k 0
  αF := challengeOfDraw fun k => (outs.getD (6 + ℓ) []).getD k 0
  c := challengeOfDraw fun k => (outs.getD (7 + ℓ) []).getD k 0

/-- A challenge of `C` in `N` coefficients from five requested elements. -/
theorem sampleChallenge_take_elems {N : ℕ} (hq : q ≤ 2 ^ 64) (ys : List (Fin q))
    (h : ys.length = 5) :
    sampleChallenge q N ((Duplex.bytesOfElems ys).take (8 * 5)) =
      challengeOfDraw fun k => ys.getD k 0 := by
  rw [List.take_of_length_le (by rw [length_bytesOfElems]; omega)]
  have hys : ys = List.ofFn fun k : Fin 5 => ys.getD k 0 := by
    apply List.ext_getElem (by simp [h])
    intro i h₁ h₂
    rw [List.getElem_ofFn, List.getD_eq_getElem _ _ h₁]
  have := sampleChallenge_elems (N := N) hq fun k : Fin 5 => ys.getD k 0
  rw [← hys] at this
  exact this

/-! ## The statement, the proof and the challenges as forms -/

section Forms

variable (r : ℕ) {N κ ℓ₀ ℓ₁ s ℓ₂ t kl kh J w : ℕ}

/-- The stacked proof as forms: the rounds' messages, the values `v_1` and `v_0`, the claims `Ŷ_1`
and `Ŷ_0`, and `F`. -/
structure LStackProof (q N ℓ₀ ℓ₁ kl kh J t : ℕ) where
  lo : Fin ℓ₀ → Fin kl → ELin q
  hi : Fin ℓ₁ → Fin kh → ELin q
  v1 : Fin J → ELin q
  v0 : Fin J → ELin q
  Y1 : Fin 2 → RLin q N
  Y0 : Fin 2 → RLin q N
  F : Fin t → RLin q N

/-- The proof's value at `env`. -/
def LStackProof.eval (π : LStackProof q N ℓ₀ ℓ₁ kl kh J t) (env : Env q) :
    StackProof q r N ℓ₀ ℓ₁ kl kh J t :=
  ⟨fun j k => (π.lo j k).eval env, fun j k => (π.hi j k).eval env, fun k => (π.v1 k).eval env,
    fun k => (π.v0 k).eval env, fun c => (π.Y1 c).eval env, fun c => (π.Y0 c).eval env,
    fun i => (π.F i).eval env⟩

/-- Every form of the proof depends only on the columns below `m`. -/
def LStackProof.DependsBelow (π : LStackProof q N ℓ₀ ℓ₁ kl kh J t) (m : ℕ) : Prop :=
  (∀ j k, (π.lo j k).DependsBelow m) ∧ (∀ j k, (π.hi j k).DependsBelow m) ∧
    (∀ k, (π.v1 k).DependsBelow m) ∧ (∀ k, (π.v0 k).DependsBelow m) ∧
    (∀ c, (π.Y1 c).DependsBelow m) ∧ (∀ c, (π.Y0 c).DependsBelow m) ∧
    ∀ i, (π.F i).DependsBelow m

/-- The round messages as forms, the coefficient rounds first, as `StackProof.msgs` lists them. -/
def LStackProof.msgs (π : LStackProof q N ℓ₀ ℓ₁ kl kh J t) : Fin (ℓ₀ + ℓ₁) → List (ELin q) :=
  Fin.append (fun j => List.ofFn (π.lo j)) fun j => List.ofFn (π.hi j)

theorem LStackProof.map_msgs (π : LStackProof q N ℓ₀ ℓ₁ kl kh J t) (env : Env q)
    (i : Fin (ℓ₀ + ℓ₁)) : (π.msgs i).map (·.eval env) = (π.eval r env).msgs i := by
  refine Fin.addCases (fun j => ?_) (fun j => ?_) i
  · simp only [LStackProof.msgs, StackProof.msgs, Fin.append_left, LStackProof.eval,
      List.map_ofFn]
    rfl
  · simp only [LStackProof.msgs, StackProof.msgs, Fin.append_right, LStackProof.eval,
      List.map_ofFn]
    rfl

/-- The stacked step's challenges as forms. -/
structure LStackChallenges (q N ℓ₀ ℓ ℓ₂ : ℕ) where
  α : Fin ℓ → ELin q
  βlo : Fin ℓ₀ → ELin q
  γ : ELin q
  ρ : Fin ℓ → ELin q
  lam : Fin ℓ₂ → ELin q
  σ : RLin q N
  δ : RLin q N
  αF : RLin q N
  c : RLin q N

/-- The challenges' values at `env`. -/
def LStackChallenges.eval {ℓ : ℕ} (ch : LStackChallenges q N ℓ₀ ℓ ℓ₂) (env : Env q) :
    StackChallenges q r N ℓ₀ ℓ ℓ₂ :=
  ⟨fun i => (ch.α i).eval env, fun i => (ch.βlo i).eval env, ch.γ.eval env,
    fun i => (ch.ρ i).eval env, fun i => (ch.lam i).eval env, ch.σ.eval env, ch.δ.eval env,
    ch.αF.eval env, ch.c.eval env⟩

/-- Every form of the challenges depends only on the columns below `m`. -/
def LStackChallenges.DependsBelow {ℓ : ℕ} (ch : LStackChallenges q N ℓ₀ ℓ ℓ₂) (m : ℕ) : Prop :=
  (∀ i, (ch.α i).DependsBelow m) ∧ (∀ i, (ch.βlo i).DependsBelow m) ∧ ch.γ.DependsBelow m ∧
    (∀ i, (ch.ρ i).DependsBelow m) ∧ (∀ i, (ch.lam i).DependsBelow m) ∧ ch.σ.DependsBelow m ∧
    ch.δ.DependsBelow m ∧ ch.αF.DependsBelow m ∧ ch.c.DependsBelow m

theorem map_flatMap_eForms {k : ℕ} (env : Env q) (v : Fin k → ELin q) :
    ((List.ofFn v).flatMap eForms).map (·.eval env) =
      (List.ofFn fun j => ((v j).eval env : Fq2 q r)).flatMap eElems := by
  rw [show (List.ofFn fun j => ((v j).eval env : Fq2 q r)) = (List.ofFn v).map (ELin.eval · env)
    by rw [List.map_ofFn]; rfl, List.flatMap_map, List.map_flatMap]
  rfl

/-- The rounds' messages as forms: each element of `E` as its two coordinates. -/
def stackMsgForms (π : LStackProof q N ℓ₀ ℓ₁ kl kh J t) : List (List (Lin q)) :=
  List.ofFn (fun j => (List.ofFn (π.lo j)).flatMap eForms) ++
    List.ofFn fun j => (List.ofFn (π.hi j)).flatMap eForms

/-- The values as forms: `v_1`, then `v_0`. -/
def stackValueForms (π : LStackProof q N ℓ₀ ℓ₁ kl kh J t) : List (Lin q) :=
  (List.ofFn π.v1).flatMap eForms ++ (List.ofFn π.v0).flatMap eForms

/-- The claims as forms: `Ŷ_1`, then `Ŷ_0`. -/
def stackClaimForms (π : LStackProof q N ℓ₀ ℓ₁ kl kh J t) : List (Lin q) :=
  vecForms π.Y1 ++ vecForms π.Y0

variable (params : List ℕ)

theorem map_stackMsgForms (hq : q ≤ 2 ^ 64) (π : LStackProof q N ℓ₀ ℓ₁ kl kh J t) (env : Env q) :
    (stackMsgForms π).map (·.map (·.eval env)) =
      (π.eval r env).roundBytes.map Duplex.elemsOfBytes := by
  simp only [stackMsgForms, StackProof.roundBytes, LStackProof.eval, List.map_append,
    List.map_ofFn, Function.comp_def, encodeRound_eq, elemsOfBytes_bytesOfElems hq,
    map_flatMap_eForms (r := r)]

theorem map_stackValueForms (hq : q ≤ 2 ^ 64) (π : LStackProof q N ℓ₀ ℓ₁ kl kh J t)
    (env : Env q) :
    (stackValueForms π).map (·.eval env) = Duplex.elemsOfBytes (π.eval r env).valueBytes := by
  rw [stackValueForms, StackProof.valueBytes, encodeRound_eq, encodeRound_eq,
    ← bytesOfElems_append, elemsOfBytes_bytesOfElems hq, List.map_append,
    map_flatMap_eForms (r := r), map_flatMap_eForms (r := r)]
  rfl

theorem map_stackClaimForms (hq : q ≤ 2 ^ 64) (π : LStackProof q N ℓ₀ ℓ₁ kl kh J t)
    (env : Env q) :
    (stackClaimForms π).map (·.eval env) = Duplex.elemsOfBytes (π.eval r env).claimBytes := by
  rw [stackClaimForms, StackProof.claimBytes, encodeVec_eq, encodeVec_eq, ← bytesOfElems_append,
    elemsOfBytes_bytesOfElems hq, List.map_append, map_vecForms, map_vecForms]
  rfl

theorem map_stackFForms (hq : q ≤ 2 ^ 64) (π : LStackProof q N ℓ₀ ℓ₁ kl kh J t) (env : Env q) :
    (vecForms π.F).map (·.eval env) = Duplex.elemsOfBytes (RqC.encodeVec (π.eval r env).F) := by
  rw [encodeVec_eq, elemsOfBytes_bytesOfElems hq, map_vecForms]
  rfl

theorem map_stackOps (env : Env q) (stmt msgs : List (List (Lin q)))
    (values claims F : List (Lin q)) (ℓ₀ ℓ ℓ₂ : ℕ) :
    (stackOps stmt msgs values claims F ℓ₀ ℓ ℓ₂).map (opEval env) =
      stackOps (stmt.map (·.map (·.eval env))) (msgs.map (·.map (·.eval env)))
        (values.map (·.eval env)) (claims.map (·.eval env)) (F.map (·.eval env)) ℓ₀ ℓ ℓ₂ := by
  simp [stackOps, opEval, List.map_flatMap, List.flatMap_map, Function.comp_def]

theorem stackOps_depend {stmt msgs : List (List (Lin q))} {values claims F : List (Lin q)}
    {ℓ₀ ℓ ℓ₂ n : ℕ} (hs : ∀ l ∈ stmt, ∀ x ∈ l, x.DependsBelow n)
    (hm : ∀ l ∈ msgs, ∀ x ∈ l, x.DependsBelow n) (hv : ∀ x ∈ values, x.DependsBelow n)
    (hc : ∀ x ∈ claims, x.DependsBelow n) (hF : ∀ x ∈ F, x.DependsBelow n) :
    OpsDepend (stackOps stmt msgs values claims F ℓ₀ ℓ ℓ₂) n := by
  intro xs hxs x hx
  simp only [stackOps, List.mem_append, List.mem_map, List.mem_flatMap, List.mem_cons,
    List.not_mem_nil, or_false] at hxs
  rcases hxs with ((⟨l, hl, he⟩ | h) | ⟨m, hm', h⟩) | h
  · cases he
    exact hs xs hl x hx
  · rcases h with h | h | h <;> cases h
  · rcases h with h | h
    · cases h
      exact hm xs hm' x hx
    · cases h
  · rcases h with h | h | h | h | h | h | h | h <;> cases h
    · exact hv x hx
    · exact hc x hx
    · exact hF x hx

end Forms

/-! ## A challenge of `C` in `N ≤ 64` coefficients -/

local notation "Q" => Params.v1Modulus

/-- Digit `h` of `n mod b^k` in base `b`, for `h < k`, is digit `h` of `n`. -/
theorem digit_mod_pow (b n h k : ℕ) (hk : h < k) : n % b ^ k / b ^ h % b = n / b ^ h % b := by
  rw [show b ^ k = b ^ h * b ^ (k - h) by rw [← pow_add]; congr 1; omega,
    Nat.mod_mul_right_div_self, Nat.mod_mod_of_dvd _ (dvd_pow_self b (by omega))]

/-- DR-023's challenge in `N ≤ 64` coefficients is the first `N` of the challenge in 64: each
coefficient is a digit of the draw below `5^N`. -/
theorem coeff_challengeOfDraw_castLE {N : ℕ} (hN : N ≤ 64) (xs : Fin 5 → Fin q) (i : Fin N) :
    (challengeOfDraw (N := N) xs).coeff i =
      (challengeOfDraw (N := 64) xs).coeff (Fin.castLE hN i) := by
  simp only [challengeOfDraw, RqC.coeff_ofFn, Fin.val_castLE]
  rw [digit_mod_pow _ _ _ _ i.isLt, digit_mod_pow _ _ _ _ (by omega : i.val < 64)]

inductive SamplerGates where
  | products
  | seventhPower

namespace SamplerGates

def cols : SamplerGates → ℕ
  | .products => 838
  | .seventhPower => 616

def rows : SamplerGates → ℕ
  | .products => 850
  | .seventhPower => 628

def draw (gates : SamplerGates) (xs : Fin 5 → Lin Q) : FormalCircuit Q (Fin 64 → Lin Q) :=
  match gates with
  | .products => drawFC xs
  | .seventhPower => CompactSampler.drawFC xs

theorem sound (gates : SamplerGates) (xs : Fin 5 → Lin Q) (n : ℕ) (env : Env Q)
    (h : (gates.draw xs).Spec n env) : RqC.ofFn (fun i => ((gates.draw xs).main.output n i).eval env)
      = challengeOfDraw fun k => (xs k).eval env := by
  cases gates
  · exact drawFC_sound xs n env h
  · exact CompactSampler.drawFC_sound xs n env h

theorem assumptions (gates : SamplerGates) {xs : Fin 5 → Lin Q} {n : ℕ}
    (hx : ∀ k, (xs k).DependsBelow n) : (gates.draw xs).Assumptions n ∧
      ∀ i, ((gates.draw xs).main.output n i).DependsBelow ((gates.draw xs).main.next n) := by
  cases gates
  · exact drawFC_assumptions hx
  · exact CompactSampler.drawFC_assumptions hx

theorem noPre (gates : SamplerGates) (xs : Fin 5 → Lin Q) : (gates.draw xs).NoPre := by
  cases gates <;> exact fun _ _ => trivial

end SamplerGates

variable (gates : SamplerGates)

/-- A challenge of `C` in `N ≤ 64` coefficients from the squeezed forms `ys`: the sampler's first
`N` coefficients. -/
def chalNFC {N : ℕ} (hN : N ≤ 64) (ys : List (Lin Q)) : FormalCircuit Q (RLin Q N) :=
  (gates.draw fun k => ys.getD k 0).mapOut fun c i => c (Fin.castLE hN i)

theorem chalNFC_sound {N : ℕ} (hN : N ≤ 64) (ys : List (Lin Q)) (n : ℕ) (env : Env Q)
    (h : (chalNFC gates hN ys).Spec n env) :
    ((chalNFC gates hN ys).main.output n).eval env =
      challengeOfDraw fun k : Fin 5 => (ys.map fun y : Lin Q => y.eval env).getD k 0 := by
  have hd := gates.sound (fun k => ys.getD k 0) n env h
  refine RqC.ext_coeff fun i => ?_
  rw [coeff_challengeOfDraw_castLE hN]
  simp only [getD_map_eval]
  rw [← hd, RLin.eval, RqC.coeff_ofFn, RqC.coeff_ofFn]
  rfl

theorem chalNFC_assumptions {N : ℕ} (hN : N ≤ 64) {ys : List (Lin Q)} {n : ℕ}
    (hy : ∀ y ∈ ys, y.DependsBelow n) :
    (chalNFC gates hN ys).Assumptions n ∧
      RLin.DependsBelow ((chalNFC gates hN ys).main.output n) ((chalNFC gates hN ys).main.next n) :=
  ⟨(gates.assumptions (xs := fun k => ys.getD k 0) fun k => Lin.getD_depends hy k).1,
    fun _ => (gates.assumptions (xs := fun k => ys.getD k 0) fun k => Lin.getD_depends hy k).2 _⟩

theorem chalNFC_noPre {N : ℕ} (hN : N ≤ 64) (ys : List (Lin Q)) : (chalNFC gates hN ys).NoPre :=
  gates.noPre (fun k => ys.getD k 0)

/-! ## The transcript as a circuit -/

section Transcript

variable {N κ ℓ₀ ℓ₁ s ℓ₂ t kl kh J w : ℕ} (params : List ℕ)

theorem vecFormsN_depends {k : ℕ} {v : Fin k → RLin Q N} {m : ℕ}
    (h : ∀ i, (v i).DependsBelow m) : ∀ f ∈ vecForms v, f.DependsBelow m := by
  intro f hf
  obtain ⟨y, hy, hf⟩ := List.mem_flatMap.mp hf
  obtain ⟨i, rfl⟩ := List.mem_ofFn.mp hy
  obtain ⟨j, rfl⟩ := List.mem_ofFn.mp hf
  exact h i j

end Transcript

/-- `2N < q` at v1's prime for a ring of at most `64` coefficients. -/
theorem v1_twoN_lt {N : ℕ} (hN : N ≤ 64) : 2 * N < Q := by
  rw [Params.v1Modulus]
  omega

/-! ## Agreement below the start -/

section Forms

variable (r : ℕ) {N κ ℓ₀ ℓ₁ s ℓ₂ t kl kh J w : ℕ}

theorem LStackProof.msgs_depends {π : LStackProof Q N ℓ₀ ℓ₁ kl kh J t} {m : ℕ}
    (hπ : π.DependsBelow m) : ∀ i, ∀ a ∈ π.msgs i, a.DependsBelow m := by
  intro i
  refine Fin.addCases (fun j a ha => ?_) (fun j a ha => ?_) i
  · rw [LStackProof.msgs, Fin.append_left] at ha
    obtain ⟨k, rfl⟩ := List.mem_ofFn.mp ha
    exact hπ.1 j k
  · rw [LStackProof.msgs, Fin.append_right] at ha
    obtain ⟨k, rfl⟩ := List.mem_ofFn.mp ha
    exact hπ.2.1 j k

theorem LStackProof.eval_agree {π : LStackProof Q N ℓ₀ ℓ₁ kl kh J t} {m : ℕ}
    (hπ : π.DependsBelow m) {E env : Env Q} (h : ∀ i < m, E i = env i) :
    π.eval r E = π.eval r env := by
  obtain ⟨hlo, hhi, hv1, hv0, hY1, hY0, hF⟩ := hπ
  simp only [LStackProof.eval, fun j k => eLin_eval_agree r (hlo j k) h,
    fun j k => eLin_eval_agree r (hhi j k) h, fun k => eLin_eval_agree r (hv1 k) h,
    fun k => eLin_eval_agree r (hv0 k) h, fun c => rLin_eval_agree (hY1 c) h,
    fun c => rLin_eval_agree (hY0 c) h, fun i => rLin_eval_agree (hF i) h]

end Forms

end ProtogaLattice.Exec.Circuit
