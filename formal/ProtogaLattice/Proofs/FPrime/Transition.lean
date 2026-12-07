import ProtogaLattice.Implementation.FPrime.Transition

/-!
# Soundness and completeness of the lane F′ circuit

* `laneFPrimeFC_sound`: its rows give `Transition` on the inputs' values with any witness `ω` that
  is valid at `z_i` and whose step is the input `z_{i+1}`, with `h_i` and `x` as its public states
  and `i + 1 < q`: what `LaneIVC.FPrimeSound` asks of a layout's reading.
* `laneFPrimeFC_assumptions`, `laneFPrimeFC_pre`, `laneFPrimeFC_complete`: inputs that depend on
  earlier columns and take the transition, with `z_{i+1}` as the input and the public states `h_i`
  and `x`, fill to an assignment on which every row holds: what `LaneIVC.FPrimeComplete` asks of a
  layout's writing.
-/

namespace ProtogaLattice.Exec.Circuit

open ProtogaLattice.Relations

local notation "Q" => Params.v1Modulus

section Scale

variable {q r N κ ℓ₀ ℓ₁ s ℓ₂ t : ℕ} [NeZero q]

theorem laneAccScale_one (A : LaneAccC (RqC q N) (Fq2 q r) κ ℓ₀ ℓ₁ s ℓ₂ t N) :
    laneAccScale 1 A = A := by
  simp only [laneAccScale, RqC.scale_one, Fq2.scale, one_mul]

theorem laneAccScale_zero [Fact q.Prime] (A : LaneAccC (RqC q N) (Fq2 q r) κ ℓ₀ ℓ₁ s ℓ₂ t N) :
    laneAccScale 0 A = laneInitAcc := by
  simp only [laneAccScale, RqC.scale_zero, Fq2.scale, zero_mul]
  rfl

end Scale

section ScaleCircuit

variable {r N κ ℓ₀ ℓ₁ s ℓ₂ t : ℕ}

theorem eMatScaleFC_sound {k n : ℕ} (e : Lin Q) (v : Fin k → Fin n → ELin Q) {m : ℕ}
    {env : Env Q} (h : (eMatScaleFC e v).Spec m env)
    (i : Fin k) (j : Fin n) :
    (((eMatScaleFC e v).main.output m i j).eval env : Fq2 Q r) =
      Fq2.scale (e.eval env) ((v i j).eval env) :=
  congrFun (forFC_sound (fun _ => ELin.zero) _
    (fun (x : Fin n → ELin Q) (j : Fin n) => (x j).eval env)
    (fun i (j : Fin n) => (Fq2.scale (e.eval env) ((v i j).eval env) : Fq2 Q r))
    (fun i _ hs => funext (eVecScaleFC_sound e (v i) hs)) h i) j

theorem eMatScaleFC_assumptions {k n : ℕ} {e : Lin Q} {v : Fin k → Fin n → ELin Q} {m : ℕ}
    (he : e.DependsBelow m) (hv : ∀ i j, (v i j).DependsBelow m) :
    (eMatScaleFC e v).Assumptions m ∧
      ∀ i j, ((eMatScaleFC e v).main.output m i j).DependsBelow ((eMatScaleFC e v).main.next m) :=
  forFC_assumptions (fun _ => ELin.zero) _ (fun a m => ∀ j, ELin.DependsBelow (a j) m)
    (fun _ _ _ h hm j => (h j).mono hm) (fun m _ => ELin.dependsBelow_zero m) fun i _ hm =>
      eVecScaleFC_assumptions (he.mono hm) fun j => (hv i j).mono hm

theorem eMatScaleFC_noPre {k n : ℕ} (e : Lin Q) (v : Fin k → Fin n → ELin Q) :
    (eMatScaleFC e v).NoPre :=
  forFC_noPre _ _ fun i => eVecScaleFC_noPre e (v i)

theorem laneAccScaleFC_sound (e : Lin Q) (V : LaneAccC (RLin Q N) (ELin Q) κ ℓ₀ ℓ₁ s ℓ₂ t N)
    {m : ℕ} {env : Env Q} (h : (laneAccScaleFC e V).Spec m env) :
    laneAccEval r ((laneAccScaleFC e V).main.output m) env =
      laneAccScale (e.eval env) (laneAccEval r V env) := by
  unfold laneAccScaleFC at h ⊢
  obtain ⟨h₁, h₂, h₃, h₄, h₅, h₆, h₇, h₈, h₉⟩ := h
  simp only [FormalCircuit.andThen_output, FormalCircuit.mapOut_output, laneAccEval,
    laneAccScale, LaneAccC.mk.injEq]
  exact ⟨funext (vecScaleNFC_sound e V.cm h₁), funext (eVecScaleFC_sound e V.r h₂),
    funext (eVecScaleFC_sound e V.lam h₃), eScaleFC_sound e V.μ0 h₄,
    funext fun l => funext (eMatScaleFC_sound e V.K h₅ l), funext (vecScaleNFC_sound e V.Y h₆),
    funext (vecScaleNFC_sound e V.β h₇), rScaleNFC_sound e V.e h₈,
    rScaleNFC_sound e V.u h₉⟩

set_option maxRecDepth 20000 in
theorem laneAccScaleFC_assumptions {e : Lin Q}
    {V : LaneAccC (RLin Q N) (ELin Q) κ ℓ₀ ℓ₁ s ℓ₂ t N} {m : ℕ} (he : e.DependsBelow m)
    (hV : LaneAccDepends V m) :
    (laneAccScaleFC e V).Assumptions m ∧
      LaneAccDepends ((laneAccScaleFC e V).main.output m) ((laneAccScaleFC e V).main.next m) := by
  obtain ⟨hcm, hr, hlam, hμ, hK, hY, hβ, hee, hu⟩ := hV
  have hv : ∀ {k : ℕ} (v : Fin k → RLin Q N) (n : ℕ), m ≤ n → (∀ i, (v i).DependsBelow m) →
      (vecScaleNFC e v).Assumptions n ∧
        ∀ i, ((vecScaleNFC e v).main.output n i).DependsBelow ((vecScaleNFC e v).main.next n) :=
    fun v n hn hv => vecScaleNFC_assumptions (he.mono hn) fun i => (hv i).mono hn
  have hev : ∀ {k : ℕ} (v : Fin k → ELin Q) (n : ℕ), m ≤ n → (∀ i, (v i).DependsBelow m) →
      (eVecScaleFC e v).Assumptions n ∧
        ∀ i, ((eVecScaleFC e v).main.output n i).DependsBelow ((eVecScaleFC e v).main.next n) :=
    fun v n hn hv => eVecScaleFC_assumptions (he.mono hn) fun i => (hv i).mono hn
  have hes : ∀ (x : ELin Q) (n : ℕ), m ≤ n → x.DependsBelow m →
      (eScaleFC e x).Assumptions n ∧
        ((eScaleFC e x).main.output n).DependsBelow ((eScaleFC e x).main.next n) :=
    fun x n hn hx => eScaleFC_assumptions (he.mono hn) (hx.mono hn)
  have hem : ∀ (n : ℕ), m ≤ n →
      (eMatScaleFC e V.K).Assumptions n ∧
        ∀ i j, ((eMatScaleFC e V.K).main.output n i j).DependsBelow
          ((eMatScaleFC e V.K).main.next n) :=
    fun n hn => eMatScaleFC_assumptions (he.mono hn) fun i j => (hK i j).mono hn
  have hrs : ∀ (y : RLin Q N) (n : ℕ), m ≤ n → y.DependsBelow m →
      (rScaleNFC e y).Assumptions n ∧
        RLin.DependsBelow ((rScaleNFC e y).main.output n) ((rScaleNFC e y).main.next n) :=
    fun y n hn hy => rScaleNFC_assumptions (he.mono hn) (hy.mono hn)
  unfold laneAccScaleFC
  refine ⟨⟨(hv _ _ (by le_nexts) hcm).1, (hev _ _ (by le_nexts) hr).1,
    (hev _ _ (by le_nexts) hlam).1, (hes _ _ (by le_nexts) hμ).1, (hem _ (by le_nexts)).1,
    (hv _ _ (by le_nexts) hY).1, (hv _ _ (by le_nexts) hβ).1, (hrs _ _ (by le_nexts) hee).1,
    (hrs _ _ (by le_nexts) hu).1⟩, ?_⟩
  simp only [FormalCircuit.andThen_output, FormalCircuit.andThen_next, FormalCircuit.mapOut_output,
    FormalCircuit.mapOut_next]
  exact ⟨fun i => ((hv _ _ (by le_nexts) hcm).2 i).mono (by le_nexts),
    fun j => ((hev _ _ (by le_nexts) hr).2 j).mono (by le_nexts),
    fun j => ((hev _ _ (by le_nexts) hlam).2 j).mono (by le_nexts),
    (hes _ _ (by le_nexts) hμ).2.mono (by le_nexts),
    fun i j => ((hem _ (by le_nexts)).2 i j).mono (by le_nexts),
    fun c => ((hv _ _ (by le_nexts) hY).2 c).mono (by le_nexts),
    fun l => ((hv _ _ (by le_nexts) hβ).2 l).mono (by le_nexts),
    (hrs _ _ (by le_nexts) hee).2.mono (by le_nexts), (hrs _ _ (by le_nexts) hu).2⟩

theorem laneAccScaleFC_noPre (e : Lin Q) (V : LaneAccC (RLin Q N) (ELin Q) κ ℓ₀ ℓ₁ s ℓ₂ t N) :
    (laneAccScaleFC e V).NoPre := by
  unfold laneAccScaleFC
  refine FormalCircuit.andThen_noPre (vecScaleNFC_noPre _ _) fun _ => ?_
  refine FormalCircuit.andThen_noPre (eVecScaleFC_noPre _ _) fun _ => ?_
  refine FormalCircuit.andThen_noPre (eVecScaleFC_noPre _ _) fun _ => ?_
  refine FormalCircuit.andThen_noPre (eScaleFC_noPre _ _) fun _ => ?_
  refine FormalCircuit.andThen_noPre (eMatScaleFC_noPre _ _) fun _ => ?_
  refine FormalCircuit.andThen_noPre (vecScaleNFC_noPre _ _) fun _ => ?_
  refine FormalCircuit.andThen_noPre (vecScaleNFC_noPre _ _) fun _ => ?_
  exact FormalCircuit.andThen_noPre (rScaleNFC_noPre e _) fun _ => rScaleNFC_noPre e _

end ScaleCircuit

section FPrime

open ProtogaLattice.Exec.IVC

variable {r : ℕ} [Fact (NonSquare Q r)] {N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t : ℕ} [NeZero N]

variable (X : LaneIVC Q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t)

variable {X}

omit [Fact (NonSquare Q r)] [NeZero N] in
theorem LaneFInput.stmt_depends {inp : LaneFInput X} {m : ℕ} (h : inp.DependsBelow m) :
    inp.stmt.DependsBelow m :=
  ⟨h.1, h.2.1.sub (Lin.dependsBelow_ofConst _ _), h.2.2.2.2.2.1, h.2.2.2.2.2.2.1,
    h.2.2.2.2.2.2.2.1⟩

omit [Fact (NonSquare Q r)] [NeZero N] in
/-- For `i ≠ 0`, the statement's value is the one `NIFS.V` checks at fold index `i − 1`. -/
theorem LaneFInput.stmt_eval (inp : LaneFInput X) (env : Env Q) (hi0 : inp.iter.eval env ≠ 0) :
    inp.stmt.eval r env =
      ⟨Duplex.bytesOfElems (List.ofFn fun j => (inp.key j).eval env), (inp.iter.eval env).val - 1,
        laneAccEval r inp.U env, fun i => (inp.cm i).eval env, fun j => (inp.xu j).eval env⟩ := by
  simp only [LaneFInput.stmt, LLaneStatement.eval, Lin.eval_sub, Lin.eval_ofConst,
    val_sub_one_Q hi0]

omit [Fact (NonSquare Q r)] [NeZero N] in
theorem LaneFInput.DependsBelow.mono {inp : LaneFInput X} {m m' : ℕ} (h : inp.DependsBelow m)
    (hm : m ≤ m') : inp.DependsBelow m' :=
  ⟨fun j => (h.1 j).mono hm, h.2.1.mono hm, fun j => (h.2.2.1 j).mono hm,
    fun j => (h.2.2.2.1 j).mono hm, fun j => (h.2.2.2.2.1 j).mono hm, h.2.2.2.2.2.1.mono hm,
    fun i => (h.2.2.2.2.2.2.1 i).mono hm, fun j => (h.2.2.2.2.2.2.2.1 j).mono hm,
    h.2.2.2.2.2.2.2.2.1.mono hm, fun j => (h.2.2.2.2.2.2.2.2.2.1 j).mono hm,
    fun j => (h.2.2.2.2.2.2.2.2.2.2 j).mono hm⟩

omit [Fact (NonSquare Q r)] [NeZero N] in
/-- `h_i`'s preimage depends only on the columns below the inputs' end. -/
theorem LaneFInput.prior_agree {inp : LaneFInput X} {m : ℕ} (h : inp.DependsBelow m)
    {E env : Env Q} (hag : ∀ i < m, E i = env i) : inp.prior E = inp.prior env := by
  obtain ⟨hkey, hit, hz0, hzi, -, hU, -⟩ := h
  simp only [LaneFInput.prior, fun j => hkey j _ _ hag, hit _ _ hag, fun j => hz0 j _ _ hag,
    fun j => hzi j _ _ hag, laneAccEval_agree r hU hag]

variable (X)

omit [Fact (NonSquare Q r)] [NeZero N] in
/-- On DR-008's sponge, the elements of `F'`'s lane accumulator digest are `laneAccDigest`. -/
theorem laneXof_digest (hX : X.sponge = Duplex.v1) (a : X.types.Running) :
    Duplex.elemsOfBytes (X.xof.digest a) = laneAccDigest r X.params a := by
  show Duplex.elemsOfBytes (Duplex.bytesOfElems (Duplex.hash X.sponge _
    (Duplex.elemsOfBytes (laneAccBytes a)) 4)) = _
  rw [hX, laneAccBytes_eq, elemsOfBytes_bytesOfElems modulus_le_pow64,
    elemsOfBytes_bytesOfElems modulus_le_pow64]
  rfl

omit [Fact (NonSquare Q r)] [NeZero N] in
/-- On DR-008's sponge, `F'`'s hashes are the lane step's on `F'`'s CCS. -/
theorem laneXof_eq (hX : X.sponge = Duplex.v1) :
    X.xof = laneStepHash (N := N) (ℓ₀ := ℓ₀) r X.params X.b X.dk.cs := by
  show laneHash X.sponge _ _ _ _ _ _ _ _ _ _ = _
  rw [hX]

omit [Fact (NonSquare Q r)] [NeZero N] in
/-- The state hash on forms: with the digest's forms holding `U`'s lane digest, the hash of
`stateForms` is `X.stateHash` of the values, the iteration as its value's number. -/
theorem laneStateHash_forms (hX : X.sponge = Duplex.v1) (key : Fin 4 → Lin Q) (i : Lin Q)
    (z0 z : Fin X.zw → Lin Q) (dig out : List (Lin Q)) (U : X.types.Running) (env : Env Q)
    (hout : out.map (·.eval env) =
      Duplex.hash Duplex.v1 X.stateTag ((stateForms key i z0 z dig).map (·.eval env))
        X.dk.cs.w)
    (hdig : dig.map (·.eval env) = laneAccDigest r X.params U) :
    (fun j : Fin X.dk.cs.w => (out.getD j 0).eval env) =
      X.stateHash ⟨fun j => (key j).eval env, (i.eval env).val, fun j => (z0 j).eval env,
        fun j => (z j).eval env, U⟩ := by
  funext j
  rw [← getD_map_eval, hout, LaneIVC.stateHash, LaneIVC.stateElems, hX]
  simp only [laneXof_digest X hX, ← hdig, Fin.ofNat_val_eq_self, stateForms,
    List.map_append, List.map_ofFn, List.map_cons, List.map_nil, Function.comp_def]

variable (hN : N ≤ 64) (k : ℕ) (hk : 2 ^ k + 1 < Q)

/-! ### Soundness -/

/-- The lane fold's rows: the digest's forms hold `U_i`'s lane digest; when
`zf = 1`, `U_{i+1} = laneInitAcc`; when `zf = 0` and the fold index `i − 1` is below `L`,
`laneFsVerify` on `F'`'s hashes accepts the fold of `u_i` into `U_i` at fold index `i − 1` and
outputs `U_{i+1}` and the next fold index. -/
theorem laneFoldStepFC_sound (hX : X.sponge = Duplex.v1) (hℓ : ℓ₀ + ℓ₁ < 2 ^ 32)
    (hℓ₂ : ℓ₂ < 2 ^ 32) (ht : 1 ≤ t) (inp : LaneFInput X) (zf : Lin Q) {m : ℕ} {env : Env Q}
    (h : (laneFoldStepFC X hN inp zf).Spec m env) :
    ((laneFoldStepFC X hN inp zf).main.output m).1.map (·.eval env) =
        laneAccDigest r X.params (laneAccEval r inp.U env) ∧
      (zf.eval env = 1 →
        laneAccEval r ((laneFoldStepFC X hN inp zf).main.output m).2 env = laneInitAcc) ∧
      (zf.eval env = 0 → (inp.stmt.index.eval env).val < X.L →
        laneFsVerify X.xof X.dk.cs X.b X.L X.idx X.bits (inp.stmt.eval r env)
            (encodeStackProof (inp.π.eval r env)) =
          some (laneAccEval r ((laneFoldStepFC X hN inp zf).main.output m).2 env,
            (inp.stmt.index.eval env).val + 1)) := by
  unfold laneFoldStepFC at h ⊢
  obtain ⟨h1, h2, h3⟩ := h
  have hdig := laneAccDigestFC_sound X.params r inp.U m env h1
  simp only [FormalCircuit.andThen_output, FormalCircuit.mapOut_output]
  clear h1
  generalize (laneAccDigestFC X.params inp.U).main.output m = dig at *
  generalize (laneAccDigestFC X.params inp.U).main.next m = m₁ at *
  generalize hV : (laneVerifierFC .products r X.idx X.bits X.params X.b X.dk.cs hN (Lin.ofConst 1 - zf)
    inp.stmt dig inp.π).main.output m₁ = V at *
  have hU' := laneAccScaleFC_sound (r := r) _ _ h3
  refine ⟨hdig, fun h1 => ?_, fun h0 hL => ?_⟩
  · rw [hU', Lin.eval_sub, Lin.eval_ofConst, h1, sub_self, laneAccScale_zero]
  · have he1 : (Lin.ofConst 1 - zf).eval env = 1 := by
      rw [Lin.eval_sub, Lin.eval_ofConst, h0, sub_zero]
    have hv := laneVerifierFC_sound .products r X.idx X.bits X.params X.b X.dk.cs hN (Lin.ofConst 1 - zf)
      inp.stmt dig inp.π hℓ hℓ₂ ht X.L m₁ env h2 hdig (by rw [he1]; exact one_ne_zero_Q) hL
    rw [hV] at hv
    rw [hU', he1, laneAccScale_one, laneXof_eq X hX]
    exact hv

omit [Fact (NonSquare Q r)] [NeZero N] in
/-- The state hashes' rows, with `i + 1 < q` and the forms `dig` holding `U_i`'s lane digest:
`s_in` is `h_i`; `z_i = z_0` when `zf ≠ 0`; `u_i`'s output state is `h_i` when `1 − zf ≠ 0`; `x`
hashes `i + 1`, `z_0`, `z_{i+1}` and `U_{i+1}`'s digest; `s_out` is `x`; and the outputs are
`z_{i+1}`, `U_{i+1}` and `x`. -/
theorem laneHashesFC_sound (hX : X.sponge = Duplex.v1) (inp : LaneFInput X) (zf : Lin Q)
    (dig : List (Lin Q)) (U' : LaneAccC (RLin Q N) (ELin Q) κ ℓ₀ ℓ₁ s ℓ₂ t N) {m : ℕ}
    {env : Env Q} (hsucc : (inp.iter.eval env).val + 1 < Q)
    (hdig : dig.map (·.eval env) = laneAccDigest r X.params (laneAccEval r inp.U env))
    (h : (laneHashesFC X inp zf dig U').Spec m env) :
    (fun j => (inp.sIn j).eval env) = X.stateHash (inp.prior env) ∧
      (zf.eval env ≠ 0 → (fun j => (inp.zi j).eval env) = fun j => (inp.z0 j).eval env) ∧
      ((Lin.ofConst 1 - zf).eval env ≠ 0 →
        (fun j => (inp.xu (Fin.natAdd X.dk.cs.w j)).eval env) = X.stateHash (inp.prior env)) ∧
      (fun j => (((laneHashesFC X inp zf dig U').main.output m).x j).eval env) =
        X.stateHash ⟨fun j => (inp.key j).eval env, (inp.iter.eval env).val + 1,
          fun j => (inp.z0 j).eval env, fun j => (inp.zNext j).eval env, laneAccEval r U' env⟩ ∧
      (fun j => (inp.sOut j).eval env) =
        (fun j => (((laneHashesFC X inp zf dig U').main.output m).x j).eval env) ∧
      ((laneHashesFC X inp zf dig U').main.output m).zNext = inp.zNext ∧
      ((laneHashesFC X inp zf dig U').main.output m).U = U' := by
  unfold laneHashesFC at h ⊢
  obtain ⟨h1, h2, h3, h4, h5, h6, h7⟩ := h
  have hhi := hashFC_sound _ _ _ _ env h1
  simp only [FormalCircuit.andThen_output, FormalCircuit.mapOut_output]
  clear h1
  generalize (hashFC (rootForms X.stateTag) (stateForms inp.key inp.iter inp.z0 inp.zi dig)
    X.dk.cs.w).main.output m = hi at *
  generalize (hashFC (rootForms X.stateTag) (stateForms inp.key inp.iter inp.z0 inp.zi dig)
    X.dk.cs.w).main.next m = m₁ at *
  have hdig' := laneAccDigestFC_sound X.params r U' m₁ env h2
  clear h2
  generalize (laneAccDigestFC X.params U').main.output m₁ = dig' at *
  generalize (laneAccDigestFC X.params U').main.next m₁ = m₂ at *
  have hxo := hashFC_sound _ _ _ _ env h3
  clear h3
  generalize (hashFC (rootForms X.stateTag) (stateForms inp.key (inp.iter + Lin.ofConst 1)
    inp.z0 inp.zNext dig') X.dk.cs.w).main.output m₂ = xo at *
  have hb1 := forFC_spec () _ h4
  have hb2 := forFC_spec () _ h5
  have hs1 := forFC_spec () _ h6
  have hs2 := forFC_spec () _ h7
  clear h4 h5 h6 h7
  have hiter1 : ((inp.iter + Lin.ofConst 1).eval env).val = (inp.iter.eval env).val + 1 := by
    rw [Lin.eval_add, Lin.eval_ofConst, ← ofNat_val_succ, Fin.val_ofNat, Nat.mod_eq_of_lt hsucc]
  have hhiv := laneStateHash_forms X hX inp.key inp.iter inp.z0 inp.zi dig hi
    (laneAccEval r inp.U env) env hhi hdig
  have hxov := laneStateHash_forms X hX inp.key (inp.iter + Lin.ofConst 1) inp.z0 inp.zNext dig'
    xo (laneAccEval r U' env) env hxo hdig'
  rw [hiter1] at hxov
  refine ⟨funext fun j => ?_, fun hz => funext fun j => ?_, fun hz => funext fun j => ?_, hxov,
    funext fun j => ?_, trivial, trivial⟩
  · obtain ⟨_, hj⟩ := hs1 j
    rw [show (inp.sIn j).eval env = (hi.getD j 0).eval env from hj]
    exact congrFun hhiv j
  · obtain ⟨_, hj⟩ := hb1 j
    exact Or.resolve_left hj hz
  · obtain ⟨_, hj⟩ := hb2 j
    rw [Or.resolve_left hj hz]
    exact congrFun hhiv j
  · obtain ⟨_, hj⟩ := hs2 j
    exact hj

set_option maxHeartbeats 1600000 in
/-- `F'`'s rows give the augmented transition on the inputs' values with every witness `ω` that is
valid at `z_i` and whose step is the input `z_{i+1}`, with the public input state `h_i`, the public
output state `x`, and an iteration `i` with `i + 1 < q`, for the guard's `2^k = L`. -/
theorem laneFPrimeFC_sound (hX : X.sponge = Duplex.v1) (hℓ : ℓ₀ + ℓ₁ < 2 ^ 32)
    (hℓ₂ : ℓ₂ < 2 ^ 32) (ht : 1 ≤ t) (hL : X.L = 2 ^ k) (inp : LaneFInput X) (m : ℕ)
    (env : Env Q) (h : (laneFPrimeFC X hN k hk inp).Spec m env) (ω : Fin X.ww → Fin Q)
    (hω : X.valid (inp.eval env ω).zi ω)
    (hF : X.F (inp.eval env ω).zi ω = fun j => (inp.zNext j).eval env) :
    X.scheme.Transition (inp.eval env ω)
        (((laneFPrimeFC X hN k hk inp).main.output m).eval env) ∧
      (fun j => (inp.sIn j).eval env) = X.stateHash (inp.eval env ω).prior ∧
      (fun j => (inp.sOut j).eval env) =
        (((laneFPrimeFC X hN k hk inp).main.output m).eval env).x ∧
      (inp.eval env ω).iteration + 1 < Q := by
  unfold laneFPrimeFC at h ⊢
  obtain ⟨hA, hB, hC⟩ := h
  obtain ⟨hz, hrng⟩ := iterGuardFC_sound k hk inp.iter hA
  simp only [FormalCircuit.andThen_output]
  generalize (iterGuardFC k hk inp.iter).main.output m = zf at *
  generalize (iterGuardFC k hk inp.iter).main.next m = m₁ at *
  have hsucc : (inp.iter.eval env).val + 1 < Q := by
    have := Nat.one_le_two_pow (n := k)
    by_cases hi0 : inp.iter.eval env = 0
    · rw [hi0, Fin.val_zero]
      omega
    · have := hrng hi0
      omega
  obtain ⟨hdig, hbase, hstep⟩ := laneFoldStepFC_sound X hN hX hℓ hℓ₂ ht inp zf hB
  generalize (laneFoldStepFC X hN inp zf).main.output m₁ = f at *
  generalize (laneFoldStepFC X hN inp zf).main.next m₁ = m₂ at *
  obtain ⟨hsIn, hzz, hxu, hxo, hsOut, hzN, hUN⟩ :=
    laneHashesFC_sound X hX inp zf f.1 f.2 hsucc hdig hC
  generalize (laneHashesFC X inp zf f.1 f.2).main.output m₂ = o at *
  obtain ⟨oz, oU, ox⟩ := o
  simp only at hzN hUN
  subst hzN hUN
  refine ⟨⟨hω, hF.symm, hxo, ?_⟩, hsIn, hsOut, hsucc⟩
  by_cases hi0 : inp.iter.eval env = 0
  · rw [ite_eq_left hi0] at hz
    exact Or.inl ⟨by show (inp.iter.eval env).val = 0; rw [hi0]; rfl,
      hzz (by rw [hz]; exact one_ne_zero_Q), hbase hz⟩
  · rw [ite_eq_right hi0] at hz
    have hidx : (inp.stmt.index.eval env).val = (inp.iter.eval env).val - 1 := by
      show ((inp.iter - Lin.ofConst 1).eval env).val = _
      rw [Lin.eval_sub, Lin.eval_ofConst, val_sub_one_Q hi0]
    have hver := hstep hz (by rw [hidx, hL]; exact hrng hi0)
    rw [inp.stmt_eval env hi0, hidx] at hver
    have hout : X.scheme.out (inp.eval env ω).fresh =
        fun j => (inp.xu (Fin.natAdd X.dk.cs.w j)).eval env := rfl
    have hhash : X.scheme.hash (inp.eval env ω).prior = X.stateHash (inp.eval env ω).prior := rfl
    have hprior : (inp.eval env ω).prior = inp.prior env := rfl
    refine Or.inr ⟨Nat.pos_of_ne_zero fun h => hi0 (Fin.ext h), ?_,
      (X.scheme_verify_eq_some_iff _ _ _ _ _ _).mpr hver⟩
    rw [hout, hhash, hprior]
    exact hxu (by rw [Lin.eval_sub, Lin.eval_ofConst, hz, sub_zero]; exact one_ne_zero_Q)

/-! ### Where `F'`'s forms depend -/

set_option maxRecDepth 20000 in
/-- The lane fold's assumptions hold for forms that depend only on the columns below its start,
and its results depend only on the columns below its end. -/
theorem laneFoldStepFC_assumptions {inp : LaneFInput X} {zf : Lin Q} {m : ℕ}
    (h : inp.DependsBelow m) (hzf : zf.DependsBelow m) :
    (laneFoldStepFC X hN inp zf).Assumptions m ∧
      (∀ f ∈ ((laneFoldStepFC X hN inp zf).main.output m).1,
        f.DependsBelow ((laneFoldStepFC X hN inp zf).main.next m)) ∧
      LaneAccDepends ((laneFoldStepFC X hN inp zf).main.output m).2
        ((laneFoldStepFC X hN inp zf).main.next m) := by
  have he : ∀ n, m ≤ n → (Lin.ofConst 1 - zf).DependsBelow n :=
    fun n hn => (Lin.dependsBelow_ofConst _ _).sub (hzf.mono hn)
  obtain ⟨hdA, hdD⟩ := laneAccDigestFC_assumptions X.params h.2.2.2.2.2.1
  have hm₁ := (laneAccDigestFC X.params inp.U).le_next m
  obtain ⟨hvA, hvD⟩ := laneVerifierFC_assumptions .products r X.idx X.bits X.params X.b X.dk.cs hN
    (LaneFInput.stmt_depends (h.mono hm₁)) hdD (h.2.2.2.2.2.2.2.2.1.mono hm₁) (he _ hm₁)
  obtain ⟨hsA, hsD⟩ := laneAccScaleFC_assumptions (he _ (by le_nexts)) hvD
  unfold laneFoldStepFC
  refine ⟨⟨hdA, hvA, hsA⟩, ?_, ?_⟩
  · simp only [FormalCircuit.andThen_output, FormalCircuit.andThen_next,
      FormalCircuit.mapOut_output, FormalCircuit.mapOut_next]
    exact lists_depends_mono hdD (by le_nexts)
  · simp only [FormalCircuit.andThen_output, FormalCircuit.andThen_next,
      FormalCircuit.mapOut_output, FormalCircuit.mapOut_next]
    exact hsD

omit [Fact (NonSquare Q r)] [NeZero N] in
set_option maxRecDepth 20000 in
/-- The state hashes' assumptions hold for forms that depend only on the columns below their start,
and their outputs depend only on the columns below their end. -/
theorem laneHashesFC_assumptions {inp : LaneFInput X} {zf : Lin Q} {dig : List (Lin Q)}
    {U' : LaneAccC (RLin Q N) (ELin Q) κ ℓ₀ ℓ₁ s ℓ₂ t N} {m : ℕ} (h : inp.DependsBelow m)
    (hzf : zf.DependsBelow m) (hdig : ∀ f ∈ dig, f.DependsBelow m) (hU' : LaneAccDepends U' m) :
    (laneHashesFC X inp zf dig U').Assumptions m ∧
      ((laneHashesFC X inp zf dig U').main.output m).DependsBelow
        ((laneHashesFC X inp zf dig U').main.next m) := by
  obtain ⟨hkey, hit, hz0, hzi, hzn, -, -, hxu, -, hsI, hsO⟩ := h
  have he : ∀ n, m ≤ n → (Lin.ofConst 1 - zf).DependsBelow n :=
    fun n hn => (Lin.dependsBelow_ofConst _ _).sub (hzf.mono hn)
  have hHash : ∀ n (i : Lin Q) (z : Fin X.zw → Lin Q) (d : List (Lin Q)), m ≤ n →
      i.DependsBelow n → (∀ j, (z j).DependsBelow n) → (∀ f ∈ d, f.DependsBelow n) →
      (hashFC (rootForms X.stateTag) (stateForms inp.key i inp.z0 z d) X.dk.cs.w).Assumptions
        n ∧
      ∀ f ∈ (hashFC (rootForms X.stateTag) (stateForms inp.key i inp.z0 z d)
          X.dk.cs.w).main.output n,
        f.DependsBelow
          ((hashFC (rootForms X.stateTag) (stateForms inp.key i inp.z0 z d)
            X.dk.cs.w).main.next n) :=
    fun n i z d hn hi hz hd =>
      have hsf := stateForms_depends (fun j => (hkey j).mono hn) hi
        (fun j => (hz0 j).mono hn) hz hd
      ⟨hashFC_assumptions _ _ _ n hsf, hashFC_depends _ _ _ n hsf⟩
  have hhi := hHash m inp.iter inp.zi dig le_rfl hit hzi hdig
  have hm₁ := (hashFC (rootForms X.stateTag) (stateForms inp.key inp.iter inp.z0 inp.zi dig)
    X.dk.cs.w).le_next m
  obtain ⟨hdA, hdD⟩ := laneAccDigestFC_assumptions X.params (hU'.mono hm₁)
  have hm₂ := (laneAccDigestFC X.params U').le_next
    ((hashFC (rootForms X.stateTag) (stateForms inp.key inp.iter inp.z0 inp.zi dig)
      X.dk.cs.w).main.next m)
  have hxo := hHash _ (inp.iter + Lin.ofConst 1) inp.zNext _ (le_trans hm₁ hm₂)
    ((hit.add (Lin.dependsBelow_ofConst _ _)).mono (le_trans hm₁ hm₂))
    (fun j => (hzn j).mono (le_trans hm₁ hm₂)) hdD
  unfold laneHashesFC
  refine ⟨⟨hhi.1, hdA, hxo.1,
    condEqs_assumptions (hzf.mono (by le_nexts)) (fun j => (hzi j).mono (by le_nexts))
      (fun j => (hz0 j).mono (by le_nexts)),
    condEqs_assumptions (he _ (by le_nexts)) (fun j => (hxu _).mono (by le_nexts))
      (getD_depends_fin (lists_depends_mono hhi.2 (by le_nexts))),
    eqs_assumptions (fun j => (hsI j).mono (by le_nexts))
      (getD_depends_fin (lists_depends_mono hhi.2 (by le_nexts))),
    eqs_assumptions (fun j => (hsO j).mono (by le_nexts))
      (getD_depends_fin (lists_depends_mono hxo.2 (by le_nexts)))⟩, ?_⟩
  simp only [FormalCircuit.andThen_output, FormalCircuit.andThen_next, FormalCircuit.mapOut_output,
    FormalCircuit.mapOut_next]
  exact ⟨fun j => (hzn j).mono (by le_nexts), hU'.mono (by le_nexts),
    fun j => Lin.getD_depends (lists_depends_mono hxo.2 (by le_nexts)) j⟩

set_option maxRecDepth 20000 in
/-- `F'`'s assumptions hold for inputs that depend only on the columns below its start, and its
outputs depend only on the columns below its end. -/
theorem laneFPrimeFC_assumptions {inp : LaneFInput X} {m : ℕ} (h : inp.DependsBelow m) :
    (laneFPrimeFC X hN k hk inp).Assumptions m ∧
      ((laneFPrimeFC X hN k hk inp).main.output m).DependsBelow
        ((laneFPrimeFC X hN k hk inp).main.next m) := by
  obtain ⟨hgA, hgD⟩ := iterGuardFC_assumptions k hk h.2.1
  obtain ⟨hfA, hfd, hfU⟩ := laneFoldStepFC_assumptions X hN (h.mono (by le_nexts)) hgD
  obtain ⟨hhA, hhD⟩ := laneHashesFC_assumptions X (h.mono (by le_nexts))
    (hgD.mono (by le_nexts)) hfd hfU
  unfold laneFPrimeFC
  simp only [FormalCircuit.andThen_assumptions, FormalCircuit.andThen_output,
    FormalCircuit.andThen_next]
  exact ⟨⟨hgA, hfA, hhA⟩, hhD⟩

/-! ### Completeness -/

set_option maxRecDepth 20000 in
/-- The lane fold's precondition holds when `zf = 1`, or when `laneFsVerify` on `F'`'s hashes
accepts the fold of `u_i` into `U_i` at fold index `i − 1`. -/
theorem laneFoldStepFC_pre (hX : X.sponge = Duplex.v1) (hℓ : ℓ₀ + ℓ₁ < 2 ^ 32)
    (hℓ₂ : ℓ₂ < 2 ^ 32) (ht : 1 ≤ t) {inp : LaneFInput X} {zf : Lin Q} {m : ℕ}
    (hinp : inp.DependsBelow m) (hzfD : zf.DependsBelow m) (env : Env Q)
    (hcase : zf.eval env = 1 ∨ ∃ o, laneFsVerify X.xof X.dk.cs X.b X.L X.idx X.bits
      (inp.stmt.eval r env) (encodeStackProof (inp.π.eval r env)) = some o) :
    (laneFoldStepFC X hN inp zf).Pre m env := by
  have hA := (laneFoldStepFC_assumptions X hN hinp hzfD).1
  have hxD := LaneFInput.stmt_depends hinp
  have hπD := hinp.2.2.2.2.2.2.2.2.1
  obtain ⟨-, hdD⟩ := laneAccDigestFC_assumptions X.params hinp.2.2.2.2.2.1
  unfold laneFoldStepFC at hA ⊢
  refine FormalCircuit.andThen_pre_of hA.1 (laneAccDigestFC_noPre X.params _ m env)
    fun E₁ hs₁ hag₁ => ?_
  have hA₁ := hA.2
  have hdig := laneAccDigestFC_sound X.params r inp.U m E₁ hs₁
  have hm₁ := (laneAccDigestFC X.params inp.U).le_next m
  clear hA hs₁
  generalize (laneAccDigestFC X.params inp.U).main.output m = dig at *
  generalize (laneAccDigestFC X.params inp.U).main.next m = m₁ at *
  refine FormalCircuit.andThen_pre_of hA₁.1 (laneVerifierFC_pre .products r X.idx X.bits X.params X.b
    X.dk.cs hN hℓ hℓ₂ ht X.L (LaneFInput.stmt_depends (hinp.mono hm₁)) hdD (hπD.mono hm₁)
    ((Lin.dependsBelow_ofConst _ _).sub (hzfD.mono hm₁)) E₁ hdig ?_) fun E₂ _ _ => ?_
  · rw [Lin.eval_sub, Lin.eval_ofConst, hzfD _ _ hag₁, LLaneStatement.eval_agree r hxD hag₁,
      LStackProof.eval_agree r hπD hag₁, ← laneXof_eq X hX]
    rcases hcase with h1 | ⟨o, ho⟩
    · exact Or.inl (by rw [h1, sub_self])
    · exact Or.inr ⟨o, ho⟩
  · exact laneAccScaleFC_noPre _ _ _ _

omit [Fact (NonSquare Q r)] [NeZero N] in
set_option maxRecDepth 20000 in
/-- The state hashes' precondition holds, for `i + 1 < q` and the forms `dig` holding `U_i`'s
lane digest, when `z_i = z_0` for `zf ≠ 0`, `u_i`'s output state is `h_i` for `1 − zf ≠ 0`,
`s_in` is `h_i`, and `s_out` is the hash of `i + 1`, `z_0`, `z_{i+1}` and `U_{i+1}`. -/
theorem laneHashesFC_pre (hX : X.sponge = Duplex.v1) {inp : LaneFInput X} {zf : Lin Q}
    {dig : List (Lin Q)} {U' : LaneAccC (RLin Q N) (ELin Q) κ ℓ₀ ℓ₁ s ℓ₂ t N} {m : ℕ}
    (hinp : inp.DependsBelow m) (hzfD : zf.DependsBelow m) (hdigD : ∀ f ∈ dig, f.DependsBelow m)
    (hU'D : LaneAccDepends U' m) (env : Env Q) (hsucc : (inp.iter.eval env).val + 1 < Q)
    (hdig : dig.map (·.eval env) = laneAccDigest r X.params (laneAccEval r inp.U env))
    (hzz : zf.eval env ≠ 0 → ∀ j, (inp.zi j).eval env = (inp.z0 j).eval env)
    (hxu : (Lin.ofConst 1 - zf).eval env ≠ 0 →
      ∀ j, (inp.xu (Fin.natAdd X.dk.cs.w j)).eval env = X.stateHash (inp.prior env) j)
    (hsIn : ∀ j, (inp.sIn j).eval env = X.stateHash (inp.prior env) j)
    (hsOut : ∀ j, (inp.sOut j).eval env = X.stateHash ⟨fun j => (inp.key j).eval env,
      (inp.iter.eval env).val + 1, fun j => (inp.z0 j).eval env, fun j => (inp.zNext j).eval env,
      laneAccEval r U' env⟩ j) :
    (laneHashesFC X inp zf dig U').Pre m env := by
  have hA := (laneHashesFC_assumptions X hinp hzfD hdigD hU'D).1
  have hinp' := hinp
  obtain ⟨hkey, hit, hz0, hzi, hzn, hUD, -, hxuD, -, hsI, hsO⟩ := hinp
  unfold laneHashesFC at hA ⊢
  -- `h_i`
  refine FormalCircuit.andThen_pre_of hA.1 (hashFC_pre _ _ _ m env) fun E₁ hs₁ hag₁ => ?_
  have hA₁ := hA.2
  have hsfD := stateForms_depends hkey hit hz0 hzi hdigD
  have hhiD := hashFC_depends X.stateTag (stateForms inp.key inp.iter inp.z0 inp.zi dig)
    X.dk.cs.w m hsfD
  have hdig₁ : dig.map (·.eval E₁) = laneAccDigest r X.params (laneAccEval r inp.U E₁) := by
    rw [List.map_congr_left fun f hf => hdigD f hf _ _ hag₁, hdig, laneAccEval_agree r hUD hag₁]
  have hhiv := laneStateHash_forms X hX inp.key inp.iter inp.z0 inp.zi dig _
    (laneAccEval r inp.U E₁) E₁ (hashFC_sound _ _ _ _ E₁ hs₁) hdig₁
  rw [show (⟨fun j => (inp.key j).eval E₁, (inp.iter.eval E₁).val, fun j => (inp.z0 j).eval E₁,
      fun j => (inp.zi j).eval E₁, laneAccEval r inp.U E₁⟩ : Protocols.IVC.HashInput X.types) =
      inp.prior E₁ from rfl, LaneFInput.prior_agree hinp' hag₁] at hhiv
  have hm₁ := (hashFC (rootForms X.stateTag) (stateForms inp.key inp.iter inp.z0 inp.zi dig)
    X.dk.cs.w).le_next m
  clear hA hs₁
  generalize (hashFC (rootForms X.stateTag) (stateForms inp.key inp.iter inp.z0 inp.zi dig)
    X.dk.cs.w).main.output m = hi at *
  generalize (hashFC (rootForms X.stateTag) (stateForms inp.key inp.iter inp.z0 inp.zi dig)
    X.dk.cs.w).main.next m = m₁ at *
  -- `U_{i+1}`'s digest
  refine FormalCircuit.andThen_pre_of hA₁.1 (laneAccDigestFC_noPre X.params U' m₁ E₁)
    fun E₂ hs₂ hag₂ => ?_
  have hA₂ := hA₁.2
  have hE₂ : ∀ i < m, E₂ i = env i := agree_trans (agree_le hag₂ hm₁) hag₁
  have hdn := laneAccDigestFC_sound X.params r U' m₁ E₂ hs₂
  rw [laneAccEval_agree r hU'D hE₂] at hdn
  obtain ⟨-, hdnD⟩ := laneAccDigestFC_assumptions X.params (hU'D.mono hm₁)
  have hm₂ := (laneAccDigestFC X.params U').le_next m₁
  clear hA₁ hs₂
  generalize (laneAccDigestFC X.params U').main.output m₁ = dig' at *
  generalize (laneAccDigestFC X.params U').main.next m₁ = m₂ at *
  -- `x`
  refine FormalCircuit.andThen_pre_of hA₂.1 (hashFC_pre _ _ _ m₂ E₂) fun E₃ hs₃ hag₃ => ?_
  have hA₃ := hA₂.2
  have hE₃ : ∀ i < m, E₃ i = env i := agree_trans (agree_le hag₃ (by omega)) hE₂
  have hsf' := stateForms_depends (fun j => (hkey j).mono (show m ≤ m₂ by omega))
    ((hit.add (Lin.dependsBelow_ofConst 1 _)).mono (show m ≤ m₂ by omega))
    (fun j => (hz0 j).mono (show m ≤ m₂ by omega)) (fun j => (hzn j).mono (show m ≤ m₂ by omega))
    hdnD
  have hxoD := hashFC_depends X.stateTag (stateForms inp.key (inp.iter + Lin.ofConst 1) inp.z0
    inp.zNext dig') X.dk.cs.w m₂ hsf'
  have hiter1 : ((inp.iter + Lin.ofConst 1).eval E₃).val = (inp.iter.eval env).val + 1 := by
    rw [Lin.eval_add, Lin.eval_ofConst, hit _ _ hE₃, ← ofNat_val_succ, Fin.val_ofNat,
      Nat.mod_eq_of_lt hsucc]
  have hdn₃ : dig'.map (·.eval E₃) = laneAccDigest r X.params (laneAccEval r U' env) := by
    rw [List.map_congr_left fun f hf => hdnD f hf _ _ hag₃, hdn]
  have hxov := laneStateHash_forms X hX inp.key (inp.iter + Lin.ofConst 1) inp.z0 inp.zNext dig' _
    (laneAccEval r U' env) E₃ (hashFC_sound _ _ _ _ E₃ hs₃) hdn₃
  rw [hiter1, show (fun j => (inp.key j).eval E₃) = fun j => (inp.key j).eval env from
    funext fun j => hkey j _ _ hE₃, show (fun j => (inp.z0 j).eval E₃) =
    fun j => (inp.z0 j).eval env from funext fun j => hz0 j _ _ hE₃,
    show (fun j => (inp.zNext j).eval E₃) = fun j => (inp.zNext j).eval env from
    funext fun j => hzn j _ _ hE₃] at hxov
  have hm₃ := (hashFC (rootForms X.stateTag) (stateForms inp.key (inp.iter + Lin.ofConst 1)
    inp.z0 inp.zNext dig') X.dk.cs.w).le_next m₂
  clear hA₂ hs₃
  generalize (hashFC (rootForms X.stateTag) (stateForms inp.key (inp.iter + Lin.ofConst 1)
    inp.z0 inp.zNext dig') X.dk.cs.w).main.output m₂ = xo at *
  generalize (hashFC (rootForms X.stateTag) (stateForms inp.key (inp.iter + Lin.ofConst 1)
    inp.z0 inp.zNext dig') X.dk.cs.w).main.next m₂ = m₃ at *
  have h31 : ∀ i < m₁, E₃ i = E₁ i := agree_trans (agree_le hag₃ (by omega)) hag₂
  -- `z_i = z_0` when `zf ≠ 0`
  refine FormalCircuit.andThen_pre_of hA₃.1 (forFC_pre_rows () _ (fun _ _ => rfl) fun j _ => ?_)
    fun E₄ _ hag₄ => ?_
  · show zf.eval E₃ = 0 ∨ (inp.zi j).eval E₃ = (inp.z0 j).eval E₃
    rw [hzfD _ _ hE₃, hzi j _ _ hE₃, hz0 j _ _ hE₃]
    by_cases h0 : zf.eval env = 0
    · exact Or.inl h0
    · exact Or.inr (hzz h0 j)
  have hA₄ := hA₃.2
  have hm₄ := (forFC () fun j : Fin X.zw => condEqCircuit zf (inp.zi j) (inp.z0 j)).le_next m₃
  clear hA₃
  generalize (forFC () fun j : Fin X.zw => condEqCircuit zf (inp.zi j) (inp.z0 j)).main.next m₃ =
    m₄ at *
  have hE₄ : ∀ i < m, E₄ i = env i := agree_trans (agree_le hag₄ (by omega)) hE₃
  have h41 : ∀ i < m₁, E₄ i = E₁ i := agree_trans (agree_le hag₄ (by omega)) h31
  -- `u_i`'s output state `h_i` when `1 − zf ≠ 0`
  refine FormalCircuit.andThen_pre_of hA₄.1 (forFC_pre_rows () _ (fun _ _ => rfl) fun j _ => ?_)
    fun E₅ _ hag₅ => ?_
  · show (Lin.ofConst 1 - zf).eval E₄ = 0 ∨
      (inp.xu (Fin.natAdd X.dk.cs.w j)).eval E₄ = (hi.getD j 0).eval E₄
    rw [Lin.getD_depends hhiD j _ _ h41, congrFun hhiv j, hxuD _ _ _ hE₄,
      ((Lin.dependsBelow_ofConst _ _).sub hzfD) _ _ hE₄]
    by_cases h0 : (Lin.ofConst 1 - zf).eval env = 0
    · exact Or.inl h0
    · exact Or.inr (hxu h0 j)
  have hA₅ := hA₄.2
  have hm₅ := (forFC () fun j : Fin X.dk.cs.w => condEqCircuit (Lin.ofConst 1 - zf)
    (inp.xu (Fin.natAdd X.dk.cs.w j)) (hi.getD j 0)).le_next m₄
  clear hA₄
  generalize (forFC () fun j : Fin X.dk.cs.w => condEqCircuit (Lin.ofConst 1 - zf)
    (inp.xu (Fin.natAdd X.dk.cs.w j)) (hi.getD j 0)).main.next m₄ = m₅ at *
  have hE₅ : ∀ i < m, E₅ i = env i := agree_trans (agree_le hag₅ (by omega)) hE₄
  have h51 : ∀ i < m₁, E₅ i = E₁ i := agree_trans (agree_le hag₅ (by omega)) h41
  -- `s_in = h_i`
  refine FormalCircuit.andThen_pre_of hA₅.1 (forFC_pre_rows () _ (fun _ _ => rfl) fun j _ => ?_)
    fun E₆ _ hag₆ => ?_
  · show (inp.sIn j).eval E₅ = (hi.getD j 0).eval E₅
    rw [hsI j _ _ hE₅, Lin.getD_depends hhiD j _ _ h51, congrFun hhiv j]
    exact hsIn j
  have hE₆ : ∀ i < m, E₆ i = env i := agree_trans (agree_le hag₆ (by omega)) hE₅
  have h63 : ∀ i < m₃, E₆ i = E₃ i :=
    agree_trans (agree_le hag₆ (by omega)) (agree_trans (agree_le hag₅ (by omega)) hag₄)
  -- `s_out = x`
  exact forFC_pre_rows () _ (fun _ _ => rfl) fun j _ => by
    show (inp.sOut j).eval E₆ = (xo.getD j 0).eval E₆
    rw [hsO j _ _ hE₆, Lin.getD_depends hxoD j _ _ h63, congrFun hxov j]
    exact hsOut j

set_option maxHeartbeats 1600000 in
set_option maxRecDepth 20000 in
/-- `F'`'s precondition holds when the augmented transition holds on the inputs' values with some
witness, with `z_{i+1}` the input's and the public states `h_i` and `x`, for the guard's
`2^k = L`. -/
theorem laneFPrimeFC_pre (hX : X.sponge = Duplex.v1) (hℓ : ℓ₀ + ℓ₁ < 2 ^ 32)
    (hℓ₂ : ℓ₂ < 2 ^ 32) (ht : 1 ≤ t) (hL : X.L = 2 ^ k) {inp : LaneFInput X} {m : ℕ}
    (hinp : inp.DependsBelow m) (env : Env Q) (out : Protocols.IVC.Output X.types)
    (ω : Fin X.ww → Fin Q) (htr : X.scheme.Transition (inp.eval env ω) out)
    (hzN : (fun j => (inp.zNext j).eval env) = out.zNext)
    (hsIn : (fun j => (inp.sIn j).eval env) = X.stateHash (inp.eval env ω).prior)
    (hsOut : (fun j => (inp.sOut j).eval env) = out.x) :
    (laneFPrimeFC X hN k hk inp).Pre m env := by
  obtain ⟨-, -, hxx, hcase⟩ := htr
  have hver : inp.iter.eval env ≠ 0 →
      laneFsVerify X.xof X.dk.cs X.b X.L X.idx X.bits (inp.stmt.eval r env)
        (encodeStackProof (inp.π.eval r env)) =
          some (out.runningNext, (inp.iter.eval env).val - 1 + 1) := fun hi0 => by
    rcases hcase with ⟨h0, -⟩ | ⟨-, -, hv⟩
    · exact absurd (Fin.ext h0) hi0
    · have h := (X.scheme_verify_eq_some_iff _ _ _ _ _ _).mp hv
      rw [inp.stmt_eval env hi0]
      exact h
  have hrange : inp.iter.eval env ≠ 0 → (inp.iter.eval env).val - 1 < 2 ^ k := fun hi0 => by
    have := ((laneFsVerify_eq_some_iff_holds _ _ _ _ _ _ _ _ _).mp (hver hi0)).1
    rw [inp.stmt_eval env hi0, hL] at this
    exact this
  have hsucc : (inp.iter.eval env).val + 1 < Q := by
    have := Nat.one_le_two_pow (n := k)
    by_cases hi0 : inp.iter.eval env = 0
    · rw [hi0, Fin.val_zero]
      omega
    · have := hrange hi0
      omega
  have hA := (laneFPrimeFC_assumptions X hN k hk hinp).1
  have hinp' := hinp
  obtain ⟨hkeyD, hitD, hz0D, hziD, hznD, -, -, hxuD, hπD, hsID, hsOD⟩ := hinp
  have hxD := LaneFInput.stmt_depends hinp'
  unfold laneFPrimeFC at hA ⊢
  simp only [FormalCircuit.andThen_assumptions] at hA
  -- the guard
  refine FormalCircuit.andThen_pre_of hA.1 (iterGuardFC_pre k hk hitD env hrange)
    fun E₁ hs₁ hag₁ => ?_
  obtain ⟨hz₁, -⟩ := iterGuardFC_sound k hk inp.iter hs₁
  rw [hitD _ _ hag₁] at hz₁
  have hgD := (iterGuardFC_assumptions k hk hitD).2
  have hm₁ := (iterGuardFC k hk inp.iter).le_next m
  clear hs₁
  generalize (iterGuardFC k hk inp.iter).main.output m = zf at *
  generalize (iterGuardFC k hk inp.iter).main.next m = m₁ at *
  -- the fold
  refine FormalCircuit.andThen_pre_of hA.2.1 (laneFoldStepFC_pre X hN hX hℓ hℓ₂ ht
    (hinp'.mono hm₁) hgD E₁ ?_) fun E₂ hs₂ hag₂ => ?_
  · by_cases hi0 : inp.iter.eval env = 0
    · exact Or.inl (by rw [hz₁, ite_eq_left hi0])
    · exact Or.inr ⟨_, by
        rw [LLaneStatement.eval_agree r hxD hag₁, LStackProof.eval_agree r hπD hag₁]
        exact hver hi0⟩
  have hE₂ : ∀ i < m, E₂ i = env i := agree_trans (agree_le hag₂ hm₁) hag₁
  have hzf₂ : zf.eval E₂ = if inp.iter.eval env = 0 then 1 else 0 := (hgD _ _ hag₂).trans hz₁
  obtain ⟨hdig, hbase, hstep⟩ := laneFoldStepFC_sound X hN hX hℓ hℓ₂ ht inp zf hs₂
  obtain ⟨-, hfd, hfU⟩ := laneFoldStepFC_assumptions X hN (hinp'.mono hm₁) hgD
  have hA₂ := hA.2.2
  have hm₂ := (laneFoldStepFC X hN inp zf).le_next m₁
  clear hs₂ hA
  generalize (laneFoldStepFC X hN inp zf).main.output m₁ = f at *
  generalize (laneFoldStepFC X hN inp zf).main.next m₁ = m₂ at *
  -- `U_{i+1}`'s value is the transition's
  have hU' : laneAccEval r f.2 E₂ = out.runningNext := by
    by_cases hi0 : inp.iter.eval env = 0
    · rw [hbase (by rw [hzf₂, ite_eq_left hi0])]
      rcases hcase with ⟨-, -, hdef⟩ | ⟨hpos, -⟩
      · exact hdef.symm
      · exact absurd hpos (by show ¬ 0 < (inp.iter.eval env).val; rw [hi0]; exact lt_irrefl 0)
    · have hidx : (inp.stmt.index.eval E₂).val < X.L := by
        show ((inp.iter - Lin.ofConst 1).eval E₂).val < X.L
        rw [Lin.eval_sub, Lin.eval_ofConst, hitD _ _ hE₂, val_sub_one_Q hi0, hL]
        exact hrange hi0
      have hv := hstep (by rw [hzf₂, ite_eq_right hi0]) hidx
      rw [LLaneStatement.eval_agree r hxD hE₂, LStackProof.eval_agree r hπD hE₂, hver hi0] at hv
      exact (congrArg Prod.fst (Option.some.inj hv)).symm
  have hout : X.scheme.hash ((inp.eval env ω).next out) = X.stateHash ((inp.eval env ω).next out) :=
    rfl
  have hprior : (inp.eval env ω).prior = inp.prior env := rfl
  refine laneHashesFC_pre X hX (hinp'.mono (by omega)) (hgD.mono (by omega)) hfd hfU E₂
    (by rw [hitD _ _ hE₂]; exact hsucc) hdig
    (fun h1 j => ?_) (fun h0 j => ?_) (fun j => ?_) (fun j => ?_)
  · rw [hziD j _ _ hE₂, hz0D j _ _ hE₂]
    rcases hcase with ⟨-, hzz, -⟩ | ⟨hpos, -⟩
    · exact congrFun hzz j
    · rw [hzf₂] at h1
      have hi0 : inp.iter.eval env = 0 := by
        by_contra hne
        exact h1 (ite_eq_right hne)
      exact absurd hpos (by show ¬ 0 < (inp.iter.eval env).val; rw [hi0]; exact lt_irrefl 0)
  · rw [hxuD _ _ _ hE₂, LaneFInput.prior_agree hinp' hE₂]
    rcases hcase with ⟨h00, -⟩ | ⟨-, hprev, -⟩
    · rw [Lin.eval_sub, Lin.eval_ofConst, hzf₂, ite_eq_left (Fin.ext h00), sub_self] at h0
      exact absurd rfl h0
    · have hprev' : (fun j => (inp.xu (Fin.natAdd X.dk.cs.w j)).eval env) =
          X.stateHash (inp.prior env) := by
        rw [← hprior]
        exact hprev
      exact congrFun hprev' j
  · rw [hsID j _ _ hE₂, LaneFInput.prior_agree hinp' hE₂, ← hprior]
    exact congrFun hsIn j
  · rw [hsOD j _ _ hE₂, congrFun hsOut j, hxx, hout]
    simp only [fun j => hkeyD j _ _ hE₂, hitD _ _ hE₂, fun j => hz0D j _ _ hE₂,
      fun j => hznD j _ _ hE₂, hU', hzN]
    rfl

/-- `F'` is complete: on inputs whose values take the augmented transition with some witness, with
`z_{i+1}` the input's and the public states `h_i` and `x`, filling its witnesses makes its rows
hold and changes no column outside its own, for the guard's `2^k = L`. -/
theorem laneFPrimeFC_complete (hX : X.sponge = Duplex.v1) (hℓ : ℓ₀ + ℓ₁ < 2 ^ 32)
    (hℓ₂ : ℓ₂ < 2 ^ 32) (ht : 1 ≤ t) (hL : X.L = 2 ^ k) {inp : LaneFInput X} {m : ℕ}
    (hinp : inp.DependsBelow m) (env : Env Q) (out : Protocols.IVC.Output X.types)
    (ω : Fin X.ww → Fin Q) (htr : X.scheme.Transition (inp.eval env ω) out)
    (hzN : (fun j => (inp.zNext j).eval env) = out.zNext)
    (hsIn : (fun j => (inp.sIn j).eval env) = X.stateHash (inp.eval env ω).prior)
    (hsOut : (fun j => (inp.sOut j).eval env) = out.x) :
    AgreesOutside env (fill ((laneFPrimeFC X hN k hk inp).main.ops m) env) m
        (width ((laneFPrimeFC X hN k hk inp).main.ops m)) ∧
      RowsHold (fill ((laneFPrimeFC X hN k hk inp).main.ops m) env)
        (rows ((laneFPrimeFC X hN k hk inp).main.ops m)) :=
  (laneFPrimeFC X hN k hk inp).complete m env (laneFPrimeFC_assumptions X hN k hk hinp).1
    (laneFPrimeFC_pre X hN k hk hX hℓ hℓ₂ ht hL hinp env out ω htr hzN hsIn hsOut)

end FPrime

end ProtogaLattice.Exec.Circuit
