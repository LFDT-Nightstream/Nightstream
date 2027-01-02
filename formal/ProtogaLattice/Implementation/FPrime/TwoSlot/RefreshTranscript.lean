import ProtogaLattice.Implementation.Circuits.Lane.Transcript
import ProtogaLattice.Implementation.Folding.Lane.Computation.RefreshStepSpec

/-!
# The refresh step's transcript on the lane cube, as a formal circuit

Decision records: `paper/decisions/DR-020-refresh.md`, sections 2, 3 and 5, on DR-008's transcript,
as the light step's `Implementation.Circuits.Lane.Transcript`. The refresh step absorbs the
statement and the `K` children's commitments, requests `α`, `β_lo`, `θ` and `γ`, runs the
`ℓ₀ + ℓ₁` rounds, absorbs the values, requests `λ⃗`, absorbs the claims, requests `σ` and `δ`,
absorbs `F`, and requests `α_f` and the `K + 1` challenges `c` (`laneRefreshStepPattern`).

* `refreshOps`: the refresh step's sponge operations. `refreshChallengesOf` reads the challenges
  from the requests' elements, and `laneRefreshChallenges_eq_ops` says that
  `laneRefreshChallenges` on DR-008's hashes (`laneRefreshHash`) is that reading.
* `LRefreshProof`, `LRefreshChallenges`: the proof and the challenges as forms. Each payload's
  forms evaluate to the payload's elements (`map_refreshChildForms`, `map_refreshMsgForms`,
  `map_refreshValueForms`, `map_refreshClaimForms`).
* `laneRefreshTranscriptFC`: from the digest's forms, the step's operations from its tag, then the
  `3 + (K + 1)` challenges of `C`. Its rows give `laneRefreshChallenges` of the inputs' values
  (`laneRefreshTranscriptFC_sound`), it needs nothing of the assignment it starts from
  (`laneRefreshTranscriptFC_noPre`), and its challenges depend only on its own columns and earlier
  ones (`laneRefreshTranscriptFC_assumptions`).
-/

namespace ProtogaLattice.Exec.Circuit

variable (gates : SamplerGates)

open ProtogaLattice.Exec ProtogaLattice.Relations

variable {q : ℕ} [NeZero q]

/-! ## The refresh step's operations on values -/

/-- The refresh step's operations: absorb the statement's payloads and the children's
commitments; request `α`, `β_lo`, `θ` and `γ`, `2ℓ`, `2ℓ₀`, `2` and `2` elements; absorb each
round's message, then request its challenge; absorb the values; request `λ⃗`, `2ℓ₂` elements;
absorb the claims; request `σ` and `δ`, five elements each; absorb `F`; request `α_f`, five
elements, and `c`, five for each of its `K + 1` coordinates. -/
def refreshOps {α : Type} (stmt msgs : List (List α)) (children values claims F : List α)
    (ℓ₀ ℓ ℓ₂ K : ℕ) : List (RoK.SpongeOp α) :=
  stmt.map .absorb ++
    [.absorb children, .squeeze (2 * ℓ), .squeeze (2 * ℓ₀), .squeeze 2, .squeeze 2] ++
    msgs.flatMap (fun m => [.absorb m, .squeeze 2]) ++
    [.absorb values, .squeeze (2 * ℓ₂), .absorb claims, .squeeze 5, .squeeze 5, .absorb F,
      .squeeze 5, .squeeze (5 * (K + 1))]

/-- The requests of `refreshOps`, stage by stage. -/
theorem opsV_refreshOps (st : Duplex.State q) (stmt msgs : List (List (Fin q)))
    (children values claims F : List (Fin q)) (ℓ₀ ℓ ℓ₂ K : ℕ) :
    (opsV st (refreshOps stmt msgs children values claims F ℓ₀ ℓ ℓ₂ K)).1 =
      let a := squeezeVs (absorbS (opsV st (stmt.map .absorb)).2 children) (2 * ℓ)
      let b := squeezeVs a.2 (2 * ℓ₀)
      let th := squeezeVs b.2 2
      let g := squeezeVs th.2 2
      let R := opsV g.2 (msgs.flatMap fun m => [.absorb m, .squeeze 2])
      let lam := squeezeVs (absorbS R.2 values) (2 * ℓ₂)
      let σ := squeezeVs (absorbS lam.2 claims) 5
      let δ := squeezeVs σ.2 5
      let αF := squeezeVs (absorbS δ.2 F) 5
      [a.1, b.1, th.1, g.1] ++ R.1 ++
        [lam.1, σ.1, δ.1, αF.1, (squeezeVs αF.2 (5 * (K + 1))).1] := by
  rw [refreshOps, opsV_append, opsV_append, opsV_append, opsV_absorbs]
  rfl

/-- The refresh step's challenges from the requests' elements `outs` of `refreshOps` with `ℓ`
rounds: `λ⃗` from the request after the rounds, and coordinate `i` of `c` from its own five
elements of the last request. -/
def refreshChallengesOf {r N : ℕ} (ℓ₀ ℓ ℓ₂ K : ℕ) (outs : List (List (Fin q))) :
    LaneRefreshChallenges q r N ℓ₀ ℓ ℓ₂ K where
  α i := pairE (outs.getD 0 []) i
  βlo i := pairE (outs.getD 1 []) i
  θ := pairE (outs.getD 2 []) 0
  γ := pairE (outs.getD 3 []) 0
  ρ i := pairE (outs.getD (4 + i) []) 0
  lam i := pairE (outs.getD (4 + ℓ) []) i
  σ := challengeOfDraw fun k => (outs.getD (5 + ℓ) []).getD k 0
  δ := challengeOfDraw fun k => (outs.getD (6 + ℓ) []).getD k 0
  αF := challengeOfDraw fun k => (outs.getD (7 + ℓ) []).getD k 0
  c i := challengeOfDraw fun k => ((outs.getD (8 + ℓ) []).drop (5 * i)).getD k 0

/-- `n` challenges of `C` from `5 n` requested elements, each from its own five. -/
theorem sampleChallenges_take_elems {N : ℕ} (hq : q ≤ 2 ^ 64) (n : ℕ) (ys : List (Fin q))
    (h : ys.length = 5 * n) :
    sampleChallenges q N n ((Duplex.bytesOfElems ys).take (8 * 5 * n)) =
      fun i : Fin n => challengeOfDraw fun k : Fin 5 => (ys.drop (5 * i)).getD k 0 := by
  rw [List.take_of_length_le (by rw [length_bytesOfElems]; omega)]
  funext i
  have hlen : ((ys.drop (5 * i)).take 5).length = 5 := by
    rw [List.length_take, List.length_drop]
    have := i.isLt
    omega
  have hk : ∀ k : Fin 5, ((ys.drop (5 * i)).take 5).getD k 0 = (ys.drop (5 * i)).getD k 0 := by
    intro k
    simp [List.getD_eq_getElem?_getD, k.isLt]
  rw [sampleChallenges, show 8 * 5 * i.val = 8 * (5 * i.val) by ring, drop_bytesOfElems,
    take_bytesOfElems, ← List.take_of_length_le (l := Duplex.bytesOfElems _) (i := 8 * 5)
      (by rw [length_bytesOfElems, hlen]),
    sampleChallenge_take_elems hq _ hlen]
  simp only [hk]

theorem getD_refreshOuts_mid {α : Type} (a b th g : α) (R T : List α) (d : α) {i : ℕ}
    (h : i < R.length) : ([a, b, th, g] ++ R ++ T).getD (4 + i) d = R.getD i d := by
  rw [List.getD_append _ _ _ _ (by simp; omega), List.getD_append_right _ _ _ _ (by simp)]
  simp

theorem getD_refreshOuts_tail {α : Type} (a b th g : α) (R T : List α) (d : α) {k : ℕ}
    (h : R.length = k) (j : ℕ) : ([a, b, th, g] ++ R ++ T).getD (j + 4 + k) d = T.getD j d := by
  rw [List.getD_append_right _ _ _ _ (by simp; omega)]
  simp only [List.length_append, List.length_cons, List.length_nil, h]
  congr 1
  omega

theorem laneRefreshChallenges_eq_ops {r N κ ℓ₀ ℓ₁ kh s ℓ₂ t w J K : ℕ} (hq : q ≤ 2 ^ 64)
    (params : List ℕ) (hℓ : ℓ₀ + ℓ₁ < 2 ^ 32) (hℓ₂ : ℓ₂ < 2 ^ 32) (hK : K + 1 < 2 ^ 32)
    (digest : LaneAccC (RqC q N) (Fq2 q r) κ ℓ₀ ℓ₁ s ℓ₂ t N → List UInt8)
    (st : LaneStatement q r N κ ℓ₀ ℓ₁ s ℓ₂ t w)
    (π : LaneRefreshProof q r N κ ℓ₀ ℓ₁ kh J t K) :
    laneRefreshChallenges
        { laneRefreshHash (q := q) (r := r) Duplex.v1 params N κ ℓ₀ ℓ₁ kh s ℓ₂ t w K with digest }
        st π =
      refreshChallengesOf ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ K (opsV (Duplex.init (Duplex.tag refreshDomainLabel params
          (laneRefreshStepPattern N κ ℓ₀ ℓ₁ kh (s + 2) ℓ₂ t w K)))
        (refreshOps ((laneStatementAbsorbs digest st).map fun x => Duplex.elemsOfBytes x.2)
          (π.roundBytes.map Duplex.elemsOfBytes) (Duplex.elemsOfBytes π.childBytes)
          (Duplex.elemsOfBytes π.valueBytes) (Duplex.elemsOfBytes π.claimBytes)
          (Duplex.elemsOfBytes (RqC.encodeVec π.F)) ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ K)).1 := by
  set tag := Duplex.tag (q := q) refreshDomainLabel params
    (laneRefreshStepPattern N κ ℓ₀ ℓ₁ kh (s + 2) ℓ₂ t w K)
  set L := laneStatementAbsorbs digest st
  have h0 : (Duplex.run Duplex.v1 tag (laneStatementTranscript digest st)).1 =
        (opsV (Duplex.init tag) (L.map fun x => .absorb (Duplex.elemsOfBytes x.2))).2 := by
    rw [laneStatementTranscript, run_foldl_absorb]
    rfl
  have hE : ∀ k : ℕ, k < 2 ^ 32 → Duplex.requested (kindE :: wordBytes 4 k) = 2 * k :=
    fun k hk => requested_eq kindE hk
  have hC : ∀ k : ℕ, k < 2 ^ 32 → Duplex.requested (kindC :: wordBytes 4 k) = 5 * k :=
    fun k hk => requested_eq kindC hk
  rw [opsV_refreshOps, List.map_map]
  unfold laneRefreshChallenges
  simp only [show ({ laneRefreshHash (q := q) (r := r) Duplex.v1 params N κ ℓ₀ ℓ₁ kh s ℓ₂ t w K
      with digest } : LaneHash q r N κ ℓ₀ ℓ₁ s ℓ₂ t).toFS.oracle = Duplex.oracle Duplex.v1 tag
      from rfl, squeeze_oracle]
  have hlen : (opsV (squeezeVs (squeezeVs (squeezeVs (squeezeVs (absorbS (opsV (Duplex.init tag)
      (L.map fun x => .absorb (Duplex.elemsOfBytes x.2))).2 (Duplex.elemsOfBytes π.childBytes))
      (2 * (ℓ₀ + ℓ₁))).2 (2 * ℓ₀)).2 2).2 2).2
      ((π.roundBytes.map Duplex.elemsOfBytes).flatMap fun m => [.absorb m, .squeeze 2])).1.length =
        ℓ₀ + ℓ₁ := by
    rw [length_opsV_rounds, List.length_map, LaneRefreshProof.roundBytes, List.length_append,
      List.length_ofFn, List.length_ofFn]
  simp only [run_squeeze', run_absorb', h0, hE _ hℓ, hE _ (show ℓ₀ < 2 ^ 32 by omega),
    hE 1 (by norm_num), hE _ hℓ₂, hC 1 (by norm_num), hC _ hK]
  rw [(scRounds_oracle (r := r) tag hq π.roundBytes _).1]
  simp only [(scRounds_oracle (r := r) tag hq π.roundBytes _).2, run_squeeze', run_absorb', h0,
    hE _ hℓ, hE _ (show ℓ₀ < 2 ^ 32 by omega), hE 1 (by norm_num), List.flatMap_map,
    Function.comp_def, Nat.mul_one] at hlen ⊢
  simp only [refreshChallengesOf, LaneRefreshChallenges.mk.injEq]
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · rw [sampleEs_pairE hq _ _ (length_squeezeVs _ _)]
    rfl
  · rw [sampleEs_pairE hq _ _ (length_squeezeVs _ _)]
    rfl
  · rw [sampleE_take hq _ (length_squeezeVs _ _)]
    rfl
  · rw [sampleE_take hq _ (length_squeezeVs _ _)]
    rfl
  · funext i
    rw [getD_refreshOuts_mid _ _ _ _ _ _ _ (by rw [hlen]; exact i.isLt), ← pairE_nil,
      List.getD_map]
  · rw [sampleEs_pairE hq _ _ (length_squeezeVs _ _),
      show 4 + (ℓ₀ + ℓ₁) = 0 + 4 + (ℓ₀ + ℓ₁) by omega, getD_refreshOuts_tail _ _ _ _ _ _ _ hlen]
    rfl
  · rw [sampleChallenge_take_elems hq _ (length_squeezeVs _ _),
      show 5 + (ℓ₀ + ℓ₁) = 1 + 4 + (ℓ₀ + ℓ₁) by omega, getD_refreshOuts_tail _ _ _ _ _ _ _ hlen]
    rfl
  · rw [sampleChallenge_take_elems hq _ (length_squeezeVs _ _),
      show 6 + (ℓ₀ + ℓ₁) = 2 + 4 + (ℓ₀ + ℓ₁) by omega, getD_refreshOuts_tail _ _ _ _ _ _ _ hlen]
    rfl
  · rw [sampleChallenge_take_elems hq _ (length_squeezeVs _ _),
      show 7 + (ℓ₀ + ℓ₁) = 3 + 4 + (ℓ₀ + ℓ₁) by omega, getD_refreshOuts_tail _ _ _ _ _ _ _ hlen]
    rfl
  · rw [sampleChallenges_take_elems hq _ _ (length_squeezeVs _ _),
      show 8 + (ℓ₀ + ℓ₁) = 4 + 4 + (ℓ₀ + ℓ₁) by omega, getD_refreshOuts_tail _ _ _ _ _ _ _ hlen]
    rfl

/-! ## The proof and the challenges as forms -/

section Forms

variable (r : ℕ) {N κ ℓ₀ ℓ₁ s ℓ₂ t kh J w K : ℕ}

/-- The refresh proof as forms: the children's commitments, the rounds' messages, the fresh
input's values and each child's, their claims, and `F`. -/
structure LRefreshProof (q N κ ℓ₀ ℓ₁ kh J t K : ℕ) where
  cms : Fin K → Fin κ → RLin q N
  lo : Fin ℓ₀ → Fin kh → ELin q
  hi : Fin ℓ₁ → Fin kh → ELin q
  vf : Fin J → ELin q
  vc : Fin K → Fin J → ELin q
  Yf : Fin 2 → RLin q N
  Yc : Fin K → Fin 2 → RLin q N
  F : Fin t → RLin q N

/-- The proof's value at `env`. -/
def LRefreshProof.eval (π : LRefreshProof q N κ ℓ₀ ℓ₁ kh J t K) (env : Env q) :
    LaneRefreshProof q r N κ ℓ₀ ℓ₁ kh J t K :=
  ⟨fun j i => (π.cms j i).eval env, fun j k => (π.lo j k).eval env,
    fun j k => (π.hi j k).eval env, fun k => (π.vf k).eval env,
    fun j k => (π.vc j k).eval env, fun c => (π.Yf c).eval env, fun j c => (π.Yc j c).eval env,
    fun i => (π.F i).eval env⟩

/-- Every form of the proof depends only on the columns below `m`. -/
def LRefreshProof.DependsBelow (π : LRefreshProof q N κ ℓ₀ ℓ₁ kh J t K) (m : ℕ) : Prop :=
  (∀ j i, (π.cms j i).DependsBelow m) ∧ (∀ j k, (π.lo j k).DependsBelow m) ∧
    (∀ j k, (π.hi j k).DependsBelow m) ∧ (∀ k, (π.vf k).DependsBelow m) ∧
    (∀ j k, (π.vc j k).DependsBelow m) ∧ (∀ c, (π.Yf c).DependsBelow m) ∧
    (∀ j c, (π.Yc j c).DependsBelow m) ∧ ∀ i, (π.F i).DependsBelow m

/-- The round messages as forms, the coefficient rounds first, as `LaneRefreshProof.msgs` lists
them. -/
def LRefreshProof.msgs (π : LRefreshProof q N κ ℓ₀ ℓ₁ kh J t K) :
    Fin (ℓ₀ + ℓ₁) → List (ELin q) :=
  Fin.append (fun j => List.ofFn (π.lo j)) fun j => List.ofFn (π.hi j)

theorem LRefreshProof.map_msgs (π : LRefreshProof q N κ ℓ₀ ℓ₁ kh J t K) (env : Env q)
    (i : Fin (ℓ₀ + ℓ₁)) : (π.msgs i).map (·.eval env) = (π.eval r env).msgs i := by
  refine Fin.addCases (fun j => ?_) (fun j => ?_) i
  · simp only [LRefreshProof.msgs, LaneRefreshProof.msgs, Fin.append_left, LRefreshProof.eval,
      List.map_ofFn]
    rfl
  · simp only [LRefreshProof.msgs, LaneRefreshProof.msgs, Fin.append_right, LRefreshProof.eval,
      List.map_ofFn]
    rfl

/-- The refresh step's challenges as forms. -/
structure LRefreshChallenges (q N ℓ₀ ℓ ℓ₂ K : ℕ) where
  α : Fin ℓ → ELin q
  βlo : Fin ℓ₀ → ELin q
  θ : ELin q
  γ : ELin q
  ρ : Fin ℓ → ELin q
  lam : Fin ℓ₂ → ELin q
  σ : RLin q N
  δ : RLin q N
  αF : RLin q N
  c : Fin (K + 1) → RLin q N

/-- The challenges' values at `env`. -/
def LRefreshChallenges.eval {ℓ : ℕ} (ch : LRefreshChallenges q N ℓ₀ ℓ ℓ₂ K) (env : Env q) :
    LaneRefreshChallenges q r N ℓ₀ ℓ ℓ₂ K :=
  ⟨fun i => (ch.α i).eval env, fun i => (ch.βlo i).eval env, ch.θ.eval env, ch.γ.eval env,
    fun i => (ch.ρ i).eval env, fun i => (ch.lam i).eval env, ch.σ.eval env, ch.δ.eval env,
    ch.αF.eval env, fun i => (ch.c i).eval env⟩

/-- Every form of the challenges depends only on the columns below `m`. -/
def LRefreshChallenges.DependsBelow {ℓ : ℕ} (ch : LRefreshChallenges q N ℓ₀ ℓ ℓ₂ K) (m : ℕ) :
    Prop :=
  (∀ i, (ch.α i).DependsBelow m) ∧ (∀ i, (ch.βlo i).DependsBelow m) ∧ ch.θ.DependsBelow m ∧
    ch.γ.DependsBelow m ∧ (∀ i, (ch.ρ i).DependsBelow m) ∧ (∀ i, (ch.lam i).DependsBelow m) ∧
    ch.σ.DependsBelow m ∧ ch.δ.DependsBelow m ∧ ch.αF.DependsBelow m ∧
    ∀ i, (ch.c i).DependsBelow m

/-- The children's commitments as forms, child `0` first. -/
def refreshChildForms (π : LRefreshProof q N κ ℓ₀ ℓ₁ kh J t K) : List (Lin q) :=
  (List.ofFn π.cms).flatMap vecForms

/-- The rounds' messages as forms: each element of `E` as its two coordinates. -/
def refreshMsgForms (π : LRefreshProof q N κ ℓ₀ ℓ₁ kh J t K) : List (List (Lin q)) :=
  List.ofFn (fun j => (List.ofFn (π.lo j)).flatMap eForms) ++
    List.ofFn fun j => (List.ofFn (π.hi j)).flatMap eForms

/-- The values as forms: the fresh input's, then each child's. -/
def refreshValueForms (π : LRefreshProof q N κ ℓ₀ ℓ₁ kh J t K) : List (Lin q) :=
  (List.ofFn π.vf).flatMap eForms ++
    (List.ofFn π.vc).flatMap fun v => (List.ofFn v).flatMap eForms

/-- The claims as forms: the fresh input's, then each child's. -/
def refreshClaimForms (π : LRefreshProof q N κ ℓ₀ ℓ₁ kh J t K) : List (Lin q) :=
  vecForms π.Yf ++ (List.ofFn π.Yc).flatMap vecForms

theorem map_flatMap_vecForms {k m n : ℕ} (env : Env q) (v : Fin k → Fin m → RLin q n) :
    ((List.ofFn v).flatMap vecForms).map (·.eval env) =
      (List.ofFn fun j i => (v j i).eval env).flatMap vecElems := by
  rw [show (List.ofFn fun j i => (v j i).eval env) =
    (List.ofFn v).map (fun vj i => (vj i).eval env) by rw [List.map_ofFn]; rfl,
    List.flatMap_map, List.map_flatMap]
  simp only [map_vecForms]

theorem map_flatMap_eFormsList {k m : ℕ} (env : Env q) (v : Fin k → Fin m → ELin q) :
    ((List.ofFn v).flatMap fun vj => (List.ofFn vj).flatMap eForms).map (·.eval env) =
      (List.ofFn fun j i => ((v j i).eval env : Fq2 q r)).flatMap
        fun vj => (List.ofFn vj).flatMap eElems := by
  rw [show (List.ofFn fun j i => ((v j i).eval env : Fq2 q r)) =
    (List.ofFn v).map (fun vj i => ((vj i).eval env : Fq2 q r)) by rw [List.map_ofFn]; rfl,
    List.flatMap_map, List.map_flatMap]
  simp only [map_flatMap_eForms (r := r)]

theorem map_refreshChildForms (hq : q ≤ 2 ^ 64) (π : LRefreshProof q N κ ℓ₀ ℓ₁ kh J t K)
    (env : Env q) :
    (refreshChildForms π).map (·.eval env) = Duplex.elemsOfBytes (π.eval r env).childBytes := by
  rw [refreshChildForms, LaneRefreshProof.childBytes,
    show (RqC.encodeVec : (Fin κ → RqC q N) → List UInt8) =
      fun v => Duplex.bytesOfElems (vecElems v) from funext encodeVec_eq,
    encodeFn_bytesOfElems, elemsOfBytes_bytesOfElems hq, map_flatMap_vecForms]
  rfl

theorem map_refreshMsgForms (hq : q ≤ 2 ^ 64) (π : LRefreshProof q N κ ℓ₀ ℓ₁ kh J t K)
    (env : Env q) :
    (refreshMsgForms π).map (·.map (·.eval env)) =
      (π.eval r env).roundBytes.map Duplex.elemsOfBytes := by
  simp only [refreshMsgForms, LaneRefreshProof.roundBytes, LRefreshProof.eval, List.map_append,
    List.map_ofFn, Function.comp_def, encodeRound_eq, elemsOfBytes_bytesOfElems hq,
    map_flatMap_eForms (r := r)]

theorem map_refreshValueForms (hq : q ≤ 2 ^ 64) (π : LRefreshProof q N κ ℓ₀ ℓ₁ kh J t K)
    (env : Env q) :
    (refreshValueForms π).map (·.eval env) = Duplex.elemsOfBytes (π.eval r env).valueBytes := by
  rw [refreshValueForms, LaneRefreshProof.valueBytes, encodeRound_eq,
    show (encodeRound : (Fin J → Fq2 q r) → List UInt8) =
      fun v => Duplex.bytesOfElems ((List.ofFn v).flatMap eElems) from funext encodeRound_eq,
    encodeFn_bytesOfElems, ← bytesOfElems_append, elemsOfBytes_bytesOfElems hq, List.map_append,
    map_flatMap_eForms (r := r), map_flatMap_eFormsList (r := r)]
  rfl

theorem map_refreshClaimForms (hq : q ≤ 2 ^ 64) (π : LRefreshProof q N κ ℓ₀ ℓ₁ kh J t K)
    (env : Env q) :
    (refreshClaimForms π).map (·.eval env) = Duplex.elemsOfBytes (π.eval r env).claimBytes := by
  rw [refreshClaimForms, LaneRefreshProof.claimBytes, encodeVec_eq,
    show (RqC.encodeVec : (Fin 2 → RqC q N) → List UInt8) =
      fun v => Duplex.bytesOfElems (vecElems v) from funext encodeVec_eq,
    encodeFn_bytesOfElems, ← bytesOfElems_append, elemsOfBytes_bytesOfElems hq, List.map_append,
    map_vecForms, map_flatMap_vecForms]
  rfl

theorem map_refreshFForms (hq : q ≤ 2 ^ 64) (π : LRefreshProof q N κ ℓ₀ ℓ₁ kh J t K)
    (env : Env q) :
    (vecForms π.F).map (·.eval env) = Duplex.elemsOfBytes (RqC.encodeVec (π.eval r env).F) := by
  rw [encodeVec_eq, elemsOfBytes_bytesOfElems hq, map_vecForms]
  rfl

theorem map_refreshOps (env : Env q) (stmt msgs : List (List (Lin q)))
    (children values claims F : List (Lin q)) (ℓ₀ ℓ ℓ₂ K : ℕ) :
    (refreshOps stmt msgs children values claims F ℓ₀ ℓ ℓ₂ K).map (opEval env) =
      refreshOps (stmt.map (·.map (·.eval env))) (msgs.map (·.map (·.eval env)))
        (children.map (·.eval env)) (values.map (·.eval env)) (claims.map (·.eval env))
        (F.map (·.eval env)) ℓ₀ ℓ ℓ₂ K := by
  simp [refreshOps, opEval, List.map_flatMap, List.flatMap_map, Function.comp_def]

theorem refreshOps_depend {stmt msgs : List (List (Lin q))}
    {children values claims F : List (Lin q)} {ℓ₀ ℓ ℓ₂ K n : ℕ}
    (hs : ∀ l ∈ stmt, ∀ x ∈ l, x.DependsBelow n) (hm : ∀ l ∈ msgs, ∀ x ∈ l, x.DependsBelow n)
    (hch : ∀ x ∈ children, x.DependsBelow n) (hv : ∀ x ∈ values, x.DependsBelow n)
    (hc : ∀ x ∈ claims, x.DependsBelow n) (hF : ∀ x ∈ F, x.DependsBelow n) :
    OpsDepend (refreshOps stmt msgs children values claims F ℓ₀ ℓ ℓ₂ K) n := by
  intro xs hxs x hx
  simp only [refreshOps, List.mem_append, List.mem_map, List.mem_flatMap, List.mem_cons,
    List.not_mem_nil, or_false] at hxs
  rcases hxs with ((⟨l, hl, he⟩ | h) | ⟨m, hm', h⟩) | h
  · cases he
    exact hs xs hl x hx
  · rcases h with h | h | h | h | h <;> cases h
    exact hch x hx
  · rcases h with h | h
    · cases h
      exact hm xs hm' x hx
    · cases h
  · rcases h with h | h | h | h | h | h | h | h <;> cases h
    · exact hv x hx
    · exact hc x hx
    · exact hF x hx

end Forms

/-! ## The transcript as a circuit -/

local notation "Q" => Params.v1Modulus

section Transcript

variable {N κ ℓ₀ ℓ₁ s ℓ₂ t kh J w K : ℕ} (params : List ℕ)

/-- The refresh step's transcript from the accumulator digest's forms `dig`: the step's sponge
operations from its tag, then `σ`, `δ`, `α_f` and the `K + 1` challenges `c`. Its result is the
challenges, the elements of `E` as pairs of requested forms. -/
def laneRefreshTranscriptFC (hN : N ≤ 64) (x : LLaneStatement Q N κ ℓ₀ ℓ₁ s ℓ₂ t w)
    (dig : List (Lin Q)) (π : LRefreshProof Q N κ ℓ₀ ℓ₁ kh J t K) :
    FormalCircuit Q (LRefreshChallenges Q N ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ K) :=
  (opsFC (RoK.Duplex.init (rootForms (Duplex.tag refreshDomainLabel params
      (laneRefreshStepPattern N κ ℓ₀ ℓ₁ kh (s + 2) ℓ₂ t w K))))
    (refreshOps (laneStmtForms x dig) (refreshMsgForms π) (refreshChildForms π)
      (refreshValueForms π) (refreshClaimForms π) (vecForms π.F) ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ K)).andThen
    fun o =>
  (chalNFC gates hN (o.1.getD (5 + (ℓ₀ + ℓ₁)) [])).andThen fun σ =>
  (chalNFC gates hN (o.1.getD (6 + (ℓ₀ + ℓ₁)) [])).andThen fun δ =>
  (chalNFC gates hN (o.1.getD (7 + (ℓ₀ + ℓ₁)) [])).andThen fun αF =>
  (forFC RLin.zero fun i : Fin (K + 1) =>
    chalNFC gates hN ((o.1.getD (8 + (ℓ₀ + ℓ₁)) []).drop (5 * i))).mapOut fun c =>
    ⟨fun i => pairL (o.1.getD 0 []) i, fun i => pairL (o.1.getD 1 []) i, pairL (o.1.getD 2 []) 0,
      pairL (o.1.getD 3 []) 0, fun i => pairL (o.1.getD (4 + i) []) 0,
      fun i => pairL (o.1.getD (4 + (ℓ₀ + ℓ₁)) []) i, σ, δ, αF, c⟩

/-- The transcript's rows give `laneRefreshChallenges` on DR-008's refresh hashes with the digest
`digest`, of the statement's and the proof's values. -/
theorem laneRefreshTranscriptFC_sound_digest (r : ℕ) (hN : N ≤ 64) (hℓ : ℓ₀ + ℓ₁ < 2 ^ 32)
    (hℓ₂ : ℓ₂ < 2 ^ 32) (hK : K + 1 < 2 ^ 32) (x : LLaneStatement Q N κ ℓ₀ ℓ₁ s ℓ₂ t w)
    (dig : List (Lin Q)) (π : LRefreshProof Q N κ ℓ₀ ℓ₁ kh J t K) (m : ℕ) (env : Env Q)
    (h : (laneRefreshTranscriptFC gates params hN x dig π).Spec m env)
    (digest : LaneAccC (RqC Q N) (Fq2 Q r) κ ℓ₀ ℓ₁ s ℓ₂ t N → List UInt8)
    (hdig : digest (laneAccEval r x.acc env) = Duplex.bytesOfElems (dig.map (·.eval env))) :
    ((laneRefreshTranscriptFC gates params hN x dig π).main.output m).eval r env =
      laneRefreshChallenges
        { laneRefreshHash (q := Q) (r := r) Duplex.v1 params N κ ℓ₀ ℓ₁ kh s ℓ₂ t w K with digest }
        (x.eval r env) (π.eval r env) := by
  rw [laneRefreshChallenges_eq_ops modulus_le_pow64 params hℓ hℓ₂ hK]
  unfold laneRefreshTranscriptFC at h ⊢
  obtain ⟨ho, hσ, hδ, hαF, hc⟩ := h
  have hops := opsFC_sound _ _ _ env ho
  rw [map_refreshOps, map_laneStmtForms r modulus_le_pow64 x _ env digest hdig,
    map_refreshMsgForms r modulus_le_pow64 π env, map_refreshChildForms r modulus_le_pow64 π env,
    map_refreshValueForms r modulus_le_pow64 π env,
    map_refreshClaimForms r modulus_le_pow64 π env, map_refreshFForms r modulus_le_pow64 π env,
    evalState_init] at hops
  have hout := congrArg Prod.fst hops
  dsimp only at hout
  have hσv := chalNFC_sound gates hN _ _ env hσ
  have hδv := chalNFC_sound gates hN _ _ env hδ
  have hαFv := chalNFC_sound gates hN _ _ env hαF
  have hcv := forFC_sound RLin.zero _ (fun c : RLin Q N => c.eval env)
    (fun i : Fin (K + 1) => challengeOfDraw fun k : Fin 5 =>
      ((((opsFC _ _).main.output m).1.getD (8 + (ℓ₀ + ℓ₁)) []).drop (5 * i) |>.map
        fun y : Lin Q => y.eval env).getD k 0)
    (fun i m' hs => chalNFC_sound gates hN _ m' env hs) hc
  simp only [FormalCircuit.andThen_output, FormalCircuit.mapOut_output] at hσv hδv hαFv hcv ⊢
  simp only [List.map_drop] at hcv
  rw [getD_map_lists, hout] at hσv hδv hαFv
  simp only [getD_map_lists, hout] at hcv
  simp only [LRefreshChallenges.eval, refreshChallengesOf, LaneRefreshChallenges.mk.injEq,
    eval_pairL, getD_map_lists, hout]
  exact ⟨True.intro, True.intro, True.intro, True.intro, True.intro, True.intro, hσv, hδv, hαFv,
    funext hcv⟩

theorem laneRefreshTranscriptFC_sound (r : ℕ) (hN : N ≤ 64) (hℓ : ℓ₀ + ℓ₁ < 2 ^ 32)
    (hℓ₂ : ℓ₂ < 2 ^ 32) (hK : K + 1 < 2 ^ 32) (x : LLaneStatement Q N κ ℓ₀ ℓ₁ s ℓ₂ t w)
    (dig : List (Lin Q)) (π : LRefreshProof Q N κ ℓ₀ ℓ₁ kh J t K) (m : ℕ) (env : Env Q)
    (h : (laneRefreshTranscriptFC gates params hN x dig π).Spec m env)
    (hdig : dig.map (·.eval env) = laneAccDigest r params (laneAccEval r x.acc env)) :
    ((laneRefreshTranscriptFC gates params hN x dig π).main.output m).eval r env =
      laneRefreshChallenges (laneRefreshHash Duplex.v1 params N κ ℓ₀ ℓ₁ kh s ℓ₂ t w K)
        (x.eval r env) (π.eval r env) := by
  apply laneRefreshTranscriptFC_sound_digest gates params r hN hℓ hℓ₂ hK x dig π m env h
    (laneRefreshHash Duplex.v1 params N κ ℓ₀ ℓ₁ kh s ℓ₂ t w K).digest
  rw [hdig, laneAccDigest, ← elemsOfBytes_bytesOfElems modulus_le_pow64 (laneAccElems r _),
    ← laneAccBytes_eq]
  rfl

theorem LRefreshProof.msgs_depends {π : LRefreshProof Q N κ ℓ₀ ℓ₁ kh J t K} {m : ℕ}
    (hπ : π.DependsBelow m) : ∀ i, ∀ a ∈ π.msgs i, a.DependsBelow m := by
  intro i
  refine Fin.addCases (fun j a ha => ?_) (fun j a ha => ?_) i
  · rw [LRefreshProof.msgs, Fin.append_left] at ha
    obtain ⟨k, rfl⟩ := List.mem_ofFn.mp ha
    exact hπ.2.1 j k
  · rw [LRefreshProof.msgs, Fin.append_right] at ha
    obtain ⟨k, rfl⟩ := List.mem_ofFn.mp ha
    exact hπ.2.2.1 j k

theorem LRefreshProof.eval_agree (r : ℕ) {π : LRefreshProof Q N κ ℓ₀ ℓ₁ kh J t K} {m : ℕ}
    (hπ : π.DependsBelow m) {E env : Env Q} (h : ∀ i < m, E i = env i) :
    π.eval r E = π.eval r env := by
  obtain ⟨hcms, hlo, hhi, hvf, hvc, hYf, hYc, hF⟩ := hπ
  simp only [LRefreshProof.eval, fun j i => rLin_eval_agree (hcms j i) h,
    fun j k => eLin_eval_agree r (hlo j k) h, fun j k => eLin_eval_agree r (hhi j k) h,
    fun k => eLin_eval_agree r (hvf k) h, fun j k => eLin_eval_agree r (hvc j k) h,
    fun c => rLin_eval_agree (hYf c) h, fun j c => rLin_eval_agree (hYc j c) h,
    fun i => rLin_eval_agree (hF i) h]

theorem LRefreshProof.DependsBelow.mono {π : LRefreshProof Q N κ ℓ₀ ℓ₁ kh J t K} {m m' : ℕ}
    (hπ : π.DependsBelow m) (hm : m ≤ m') : π.DependsBelow m' :=
  ⟨fun j i => (hπ.1 j i).mono hm, fun j k => (hπ.2.1 j k).mono hm,
    fun j k => (hπ.2.2.1 j k).mono hm, fun k => (hπ.2.2.2.1 k).mono hm,
    fun j k => (hπ.2.2.2.2.1 j k).mono hm, fun c => (hπ.2.2.2.2.2.1 c).mono hm,
    fun j c => (hπ.2.2.2.2.2.2.1 j c).mono hm, fun i => (hπ.2.2.2.2.2.2.2 i).mono hm⟩

/-- The transcript's assumptions hold for a statement and a proof whose forms depend only on the
columns below its start, and its challenges depend only on the columns below its end. -/
theorem laneRefreshTranscriptFC_assumptions (hN : N ≤ 64)
    {x : LLaneStatement Q N κ ℓ₀ ℓ₁ s ℓ₂ t w} {dig : List (Lin Q)}
    {π : LRefreshProof Q N κ ℓ₀ ℓ₁ kh J t K} {m : ℕ} (hx : x.DependsBelow m)
    (hdig : ∀ f ∈ dig, f.DependsBelow m) (hπ : π.DependsBelow m) :
    (laneRefreshTranscriptFC gates params hN x dig π).Assumptions m ∧
      ((laneRefreshTranscriptFC gates params hN x dig π).main.output m).DependsBelow
        ((laneRefreshTranscriptFC gates params hN x dig π).main.next m) := by
  obtain ⟨hpp, hidx, _, hfr, hst⟩ := hx
  obtain ⟨hcms, hlo, hhi, hvf, hvc, hYf, hYc, hF⟩ := hπ
  unfold laneRefreshTranscriptFC
  have hops : OpsDepend (refreshOps (laneStmtForms x dig) (refreshMsgForms π)
      (refreshChildForms π) (refreshValueForms π) (refreshClaimForms π) (vecForms π.F) ℓ₀
      (ℓ₀ + ℓ₁) ℓ₂ K) m := by
    refine refreshOps_depend (fun l hl f hf => ?_) (fun l hl f hf => ?_) (fun f hf => ?_)
      (fun f hf => ?_) (fun f hf => ?_) (vecFormsN_depends hF)
    · simp only [laneStmtForms, List.mem_append, List.mem_cons, List.not_mem_nil,
        or_false] at hl
      rcases hl with (rfl | rfl | rfl | rfl) | hl
      · obtain ⟨j, rfl⟩ := List.mem_ofFn.mp hf
        exact hpp j
      · rcases List.mem_singleton.mp hf with rfl
        exact hidx
      · exact hdig f hf
      · exact vecFormsN_depends hfr f hf
      · split at hl
        · exact absurd hl List.not_mem_nil
        · rcases List.mem_singleton.mp hl with rfl
          obtain ⟨j, rfl⟩ := List.mem_ofFn.mp hf
          exact hst j
    · simp only [refreshMsgForms, List.mem_append, List.mem_ofFn] at hl
      rcases hl with ⟨j, rfl⟩ | ⟨j, rfl⟩
      · exact eFormsList_depends (hlo j) f hf
      · exact eFormsList_depends (hhi j) f hf
    · obtain ⟨v, hv, hf⟩ := List.mem_flatMap.mp hf
      obtain ⟨j, rfl⟩ := List.mem_ofFn.mp hv
      exact vecFormsN_depends (hcms j) f hf
    · rcases List.mem_append.mp hf with hf | hf
      · exact eFormsList_depends hvf f hf
      · obtain ⟨v, hv, hf⟩ := List.mem_flatMap.mp hf
        obtain ⟨j, rfl⟩ := List.mem_ofFn.mp hv
        exact eFormsList_depends (hvc j) f hf
    · rcases List.mem_append.mp hf with hf | hf
      · exact vecFormsN_depends hYf f hf
      · obtain ⟨v, hv, hf⟩ := List.mem_flatMap.mp hf
        obtain ⟨j, rfl⟩ := List.mem_ofFn.mp hv
        exact vecFormsN_depends (hYc j) f hf
  refine FormalCircuit.andThen_assume (D₁ := fun o k => OutDepends o k)
    (opsFC_assumptions _ _ m (init_depends _ m) hops) fun o m₂ hm₂ ho => ?_
  have hy : ∀ k k', m₂ ≤ k' → ∀ y ∈ o.1.getD k [], y.DependsBelow k' := fun k k' hk y hy =>
    (getD_lists_depends ho.1 k y hy).mono hk
  refine FormalCircuit.andThen_assume (D₁ := fun σ k => RLin.DependsBelow σ k)
    (chalNFC_assumptions gates hN (hy _ m₂ le_rfl)) fun σ m₃ hm₃ hσ => ?_
  refine FormalCircuit.andThen_assume
    (D₁ := fun δ k => RLin.DependsBelow δ k ∧ RLin.DependsBelow σ k)
    ⟨(chalNFC_assumptions gates hN (hy _ m₃ hm₃)).1, (chalNFC_assumptions gates hN (hy _ m₃ hm₃)).2,
      hσ.mono (FormalCircuit.le_next _ m₃)⟩ fun δ m₄ hm₄ hδ => ?_
  refine FormalCircuit.andThen_assume
    (D₁ := fun αF k => RLin.DependsBelow αF k ∧ RLin.DependsBelow δ k ∧ RLin.DependsBelow σ k)
    ⟨(chalNFC_assumptions gates hN (hy _ m₄ (by omega))).1,
      (chalNFC_assumptions gates hN (hy _ m₄ (by omega))).2,
      hδ.1.mono (FormalCircuit.le_next _ m₄), hδ.2.mono (FormalCircuit.le_next _ m₄)⟩
    fun αF m₅ hm₅ hαF => ?_
  obtain ⟨ha, hc⟩ := forFC_assumptions RLin.zero
    (fun i : Fin (K + 1) => chalNFC gates hN ((o.1.getD (8 + (ℓ₀ + ℓ₁)) []).drop (5 * i)))
    (fun c k => RLin.DependsBelow c k) (fun _ _ _ h hm => h.mono hm) RLin.dependsBelow_zero
    (n := m₅) fun i k hk => chalNFC_assumptions gates hN fun y hy' =>
      hy (8 + (ℓ₀ + ℓ₁)) k (by omega) y (List.mem_of_mem_drop hy')
  have hle := FormalCircuit.le_next (forFC RLin.zero fun i : Fin (K + 1) =>
    chalNFC gates hN ((o.1.getD (8 + (ℓ₀ + ℓ₁)) []).drop (5 * i))) m₅
  rw [FormalCircuit.mapOut_next, FormalCircuit.mapOut_output]
  refine ⟨ha, fun i => pairL_depends (hy 0 _ (by omega)) i,
    fun i => pairL_depends (hy 1 _ (by omega)) i, pairL_depends (hy 2 _ (by omega)) 0,
    pairL_depends (hy 3 _ (by omega)) 0, fun i => pairL_depends (hy _ _ (by omega)) 0,
    fun i => pairL_depends (hy _ _ (by omega)) i, hαF.2.2.mono hle, hαF.2.1.mono hle,
    hαF.1.mono hle, hc⟩

theorem laneRefreshTranscriptFC_noPre (hN : N ≤ 64) (x : LLaneStatement Q N κ ℓ₀ ℓ₁ s ℓ₂ t w)
    (dig : List (Lin Q)) (π : LRefreshProof Q N κ ℓ₀ ℓ₁ kh J t K) :
    (laneRefreshTranscriptFC gates params hN x dig π).NoPre := by
  unfold laneRefreshTranscriptFC
  refine FormalCircuit.andThen_noPre (opsFC_noPre _ _) fun o => ?_
  refine FormalCircuit.andThen_noPre (chalNFC_noPre gates hN _) fun _ => ?_
  refine FormalCircuit.andThen_noPre (chalNFC_noPre gates hN _) fun _ => ?_
  refine FormalCircuit.andThen_noPre (chalNFC_noPre gates hN _) fun _ => ?_
  exact forFC_noPre RLin.zero _ fun i => chalNFC_noPre gates hN _

end Transcript

end ProtogaLattice.Exec.Circuit
