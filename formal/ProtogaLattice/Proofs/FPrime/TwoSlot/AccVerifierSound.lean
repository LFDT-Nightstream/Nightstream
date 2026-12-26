import ProtogaLattice.Proofs.FPrime.TwoSlot.AccVerifierMath
import ProtogaLattice.Proofs.FPrime.TwoSlot.AccVerifierRead

/-!
# Soundness of the compiled verifier's circuit

Roadmap of variant R, unit U5b. Where the rows of `accVerifierFC` hold, the specification's
compiled verifier accepts, on Poseidon2, the statement, the new accumulator's instance and the
proof that the input forms name at the assignment.

* `AccFits Z η₀`: what the circuit asks of the step. Its coordinates are the tower's, a position
  is `ZMod.val`, `η₀` is the dummy claim's `η`, a position has at most 64 bits, and each tree has
  a leaf for each position and fewer than `q` leaves.
* `canon_bits`: the canonical bits of a squeezed element are the bits of the shift query that the
  specification reads from it.
* `accQueryFC_sound`: one query's rows give both trees' `VerifiesOn` at the shift query's digits
  and the query's bits.
* `accVerifierFC_sound`: from the circuit's meaning, `CompiledStep.AcceptsOn (Duplex.poseidonZ q)`.
  `accVerifierFC_verify`: `(Z.verify …).run (Duplex.poseidonZ q) = true`.
* `AccVerifierIn.DependsBelow`, `accVerifierFC_assume`: the circuit assumes only that its input
  forms depend on the columns below its start.
* `accVerifier_rows_sound`, `accVerifier_rows_verify`: the same from `RowsHold`.
-/

namespace ProtogaLattice.Exec.Circuit

open FormalCircuit RoK RoK.Code RoK.HashTree Protocols Protocols.HashAccumulation

local notation "Q" => Params.v1Modulus

attribute [local instance] fact_five_lt_v1

/-! ## The bits of a position -/

theorem sum_bits_wsum {n : ℕ} {env : Env Q} : ∀ k : ℕ,
    (∀ i < k, env (n + i) = 0 ∨ env (n + i) = 1) →
      ∑ c : Fin k, (if env (n + c) = 1 then 2 ^ (c : ℕ) else 0) = wsum (2 ^ ·) env n k
  | 0, _ => by simp [wsum]
  | k + 1, h => by
    rw [Fin.sum_univ_castSucc, wsum_succ, ← sum_bits_wsum k fun i hi => h i (by omega)]
    congr 1
    show (if env (n + k) = 1 then 2 ^ k else 0) = 2 ^ k * (env (n + k)).val
    rcases h k (Nat.lt_succ_self k) with h0 | h1
    · rw [h0, ite_eq_right one_ne_zero_Q.symm, Fin.val_zero, mul_zero]
    · rw [h1, ite_eq_left rfl, val_one_Q, mul_one]

/-- **The canonical bits of a squeezed element are the bits of its shift query**: the point of
the cube that `CompiledStep.decodeMid` reads from the element, with `val = ZMod.val`. -/
theorem canon_bits {x : Lin Q} {n ν : ℕ} {env : Env Q} (hν : ν ≤ 64) (hc : CanonSpec x n env)
    (c : Fin ν) :
    env (n + c) =
      if (binEquiv ν).symm (IndexDraw.position ZMod.val (2 ^ ν) (x.zval env)) c then 1 else 0 := by
  have hb : ∀ i < ν, env (n + i) = 0 ∨ env (n + i) = 1 := fun i hi => hc.1 i (by omega)
  have hx : (x.eval env).val % 2 ^ ν = wsum (2 ^ ·) env n ν := by
    have hsplit := wsum_pow_add env n ν (64 - ν)
    rw [show ν + (64 - ν) = 64 by omega, ← hc.2] at hsplit
    rw [hsplit, Nat.add_mul_mod_self_left,
      Nat.mod_eq_of_lt (wsum_lt_pow ν fun i hi => val_le_one (hb i hi))]
  have hpos : binEquiv ν (fun c : Fin ν => decide (env (n + c) = 1)) =
      IndexDraw.position ZMod.val (2 ^ ν) (x.zval env) := by
    refine Fin.ext ?_
    rw [val_binEquiv]
    show _ = (x.zval env).val % 2 ^ ν
    rw [Lin.zval, val_toZ, hx, ← sum_bits_wsum ν hb]
    exact Finset.sum_congr rfl fun c _ => by simp
  rw [← hpos, Equiv.symm_apply_apply]
  rcases hb c c.isLt with h0 | h1
  · simp [h0, one_ne_zero_Q.symm]
  · simp [h1]

variable {r m κ k ν lam l₂ s t ρ : ℕ} [Fact (NonSquare Q r)] [Fact (TowerNonSquare Q r)]
  {Z : CompiledStep (ZMod Q) (Fq4 Q r) 4 m κ k ν lam l₂ s t ρ}

/-! ## One query -/

/-- **One query's rows open both trees at the shift query and name its bits**: with `p` the
point that the specification reads from the squeezed element `x`, the fresh row and each old
accumulator's row verify on Poseidon2 along the digits of `p`, and the query's result is the
first of the columns that hold the bits of `p`. -/
theorem accQueryFC_sound (A : AccArities Z) (I : AccVerifierIn Z) (x : Lin Q) (j : Fin t)
    {n : ℕ} {env : Env Q} (hν : ν ≤ 64) (hf : Z.fresh.arity ^ Z.freshHeight < Q)
    (ha : Z.acc.arity ^ Z.accHeight < Q) (hs : (accQueryFC A I x j).Spec n env) :
    Z.fresh.VerifiesOn (Duplex.poseidonZ Q) (fun i => (I.freshRoot i).zval env)
        (fun i => (I.freshLeaf j i).zval env)
        (zOpen env (digits Z.fresh.arity Z.freshHeight (binEquiv ν ((binEquiv ν).symm
          (IndexDraw.position ZMod.val (2 ^ ν) (x.zval env))))) (List.ofFn (I.freshKids j))) ∧
      (∀ i, Z.acc.VerifiesOn (Duplex.poseidonZ Q) (fun c => ((I.olds i).root c).zval env)
        (fun c => (I.oldLeaf j i c).zval env)
        (zOpen env (digits Z.acc.arity Z.accHeight (binEquiv ν ((binEquiv ν).symm
          (IndexDraw.position ZMod.val (2 ^ ν) (x.zval env))))) (List.ofFn (I.oldKids j i)))) ∧
      ∀ c : Fin ν, env ((accQueryFC A I x j).main.output n + c) =
        if (binEquiv ν).symm (IndexDraw.position ZMod.val (2 ^ ν) (x.zval env)) c then 1 else 0 := by
  obtain ⟨hopen, hdig, hpaths⟩ := hs
  have hcanon : CanonSpec x n env := hopen.1.1
  refine ⟨(openFC_sound Z.fresh A.fresh_pos A.fresh_two x ν Z.freshHeight I.freshRoot
    (I.freshLeaf j) (List.ofFn (I.freshKids j)) hν hf List.length_ofFn hopen).1, fun i => ?_,
    fun c => canon_bits hν hcanon c⟩
  obtain ⟨pos, hot, -, hpos⟩ := digitsFC_sound Z.acc.arity A.acc_pos A.acc_two Z.accHeight
    (weighted (2 ^ ·) n ν) _ env ha hdig
  rw [low_bits_val x ν hν hcanon, positionFC_draw] at hpos
  obtain ⟨m', hp⟩ := forFC_spec () _ hpaths i
  have hlen : ((digitsFC Z.acc.arity A.acc_pos A.acc_two Z.accHeight
      (weighted (2 ^ ·) n ν)).main.output
        ((openFC Z.fresh A.fresh_pos A.fresh_two x ν Z.freshHeight I.freshRoot (I.freshLeaf j)
          (List.ofFn (I.freshKids j))).main.next n)).length = (List.ofFn (I.oldKids j i)).length := by
    rw [digitsFC_length, List.length_ofFn]
  have hv := pathFC_sound Z.acc (oneHot_zip (List.ofFn (I.oldKids j i)) hlen hot) hp
  rwa [zPath_zip env _ _ _ hlen, hpos] at hv

/-! ## The circuit's meaning -/

variable (Z) in
/-- **What the circuit asks of the step**: its coordinates are the tower's, a position is
`ZMod.val` of the squeezed element, `η₀` is the dummy claim's `η`, a position has at most 64
bits, and each tree has a leaf for each position and fewer than `q` leaves. -/
structure AccFits (η₀ : Fq4 Q r) : Prop where
  coords : TowerCoords Z
  val : Z.val = ZMod.val
  eta : η₀ = (dummyClaim Z.step.system : Claim (Fq4 Q r) m κ ν).η
  bits : ν ≤ 64
  fresh_lt : Z.fresh.arity ^ Z.freshHeight < Q
  acc_lt : Z.acc.arity ^ Z.accHeight < Q
  fresh_leaves : 2 ^ ν ≤ Z.fresh.arity ^ Z.freshHeight
  acc_leaves : 2 ^ ν ≤ Z.acc.arity ^ Z.accHeight

omit [Fact (NonSquare Q r)] [Fact (TowerNonSquare Q r)] in
theorem KLin.eval_const (c : Fq4 Q r) (env : Env Q) : ((KLin.const c).eval env : Fq4 Q r) = c := by
  simp only [KLin.const, KLin.eval, ELin.eval, Lin.eval_ofConst]

theorem eval_getD_eqTab {n : ℕ} {tab : List (KLin Q)} {γ : Fin n → Fq4 Q r} {env : Env Q}
    (h : tab.map (fun e => (e.eval env : Fq4 Q r)) = eqTab n γ) (i : ℕ) :
    ((tab.getD i KLin.zero).eval env : Fq4 Q r) = (eqTab n γ).getD i 0 := by
  rw [← h, ← getD_map' (fun e : KLin Q => (e.eval env : Fq4 Q r)), KLin.eval_zero]

theorem length_zOpen_digits {a d ν h : ℕ} (env : Env Q) (hl : 2 ^ ν ≤ a ^ h) (p : Fin ν → Bool)
    (kids : Fin h → Fin a → Fin d → Lin Q) :
    (zOpen env (digits a h (binEquiv ν p)) (List.ofFn kids)).length = h ∧
      (zOpen env (digits a h (binEquiv ν p)) (List.ofFn kids)).map Prod.fst =
        digits a h (binEquiv ν p) := by
  have hd : (digits a h (binEquiv ν p)).length = h :=
    length_digits h _ (lt_of_lt_of_le (binEquiv ν p).isLt hl)
  refine ⟨?_, List.map_fst_zip (by rw [List.length_map, List.length_ofFn, hd])⟩
  rw [zOpen, List.length_zip, List.length_map, List.length_ofFn, hd, Nat.min_self]

/-- **The circuit's names read what the input names.** At squeezes whose values give the
specification's challenges, tables of `eq` at the squeezes' `γ`, `τ` and `ξ`, and columns that
hold the shift queries' bits, the forms of the decision's names have the values `AccReads` asks. -/
theorem accReads_of {η₀ : Fq4 Q r} (H : AccFits Z η₀) (I : AccVerifierIn Z) (env : Env Q)
    (outs : List (List (Lin Q))) (bits : Fin t → ℕ) (tg tt tx : List (KLin Q))
    (hch : Z.challengesOf (outs.map (·.map (·.zval env))) =
      Z.challengesOn (Duplex.poseidonZ Q) (I.statement env) (I.newInst env) (I.proof env))
    (hg : tg.map (fun e => (e.eval env : Fq4 Q r)) =
      eqTab lam fun i => ((AccSqueezes.γ (Z := Z) ⟨outs⟩ i).eval env : Fq4 Q r))
    (ht : tt.map (fun e => (e.eval env : Fq4 Q r)) =
      eqTab lam fun i => ((AccSqueezes.τ (Z := Z) ⟨outs⟩ i).eval env : Fq4 Q r))
    (hx : tx.map (fun e => (e.eval env : Fq4 Q r)) =
      eqTab ρ fun i => ((AccSqueezes.ξ (Z := Z) ⟨outs⟩ i).eval env : Fq4 Q r))
    (hbits : ∀ j (c : Fin ν), env (bits j + c) = if I.shift env j c then 1 else 0) :
    AccReads Z (I.statement env) (I.newInst env) (I.proof env)
      (Z.challengesOn (Duplex.poseidonZ Q) (I.statement env) (I.newInst env) (I.proof env))
      (fun i => (accCtxK I η₀ ⟨outs⟩ tg tt tx i).eval env)
      (fun s => (accCtxF I bits s).eval env) where
  one := KLin.eval_one env
  eta0 := (KLin.eval_const η₀ env).trans H.eta
  oα _ _ := rfl
  oμ _ := rfl
  oτ _ _ := rfl
  ox _ _ := rfl
  oη _ := rfl
  nα _ := rfl
  nμ := rfl
  nτ _ := rfl
  nx _ := rfl
  nη := rfl
  μs _ := rfl
  first _ _ := rfl
  ν₀ := rfl
  second _ _ := rfl
  sym _ _ := H.coords.eval_kOfFn _ env
  τs j c := (H.coords.eval_τs _ env j c).trans (by rw [hch])
  τ i := (H.coords.eval_τ _ env i).trans (by rw [hch])
  ω := (H.coords.eval_ω _ env).trans (by rw [hch])
  γ i := (H.coords.eval_γ _ env i).trans (by rw [hch])
  ξ i := (H.coords.eval_ξ _ env i).trans (by rw [hch])
  α c := (H.coords.eval_α _ env c).trans (by rw [hch])
  eγ i := by
    rw [← hch, ← funext (H.coords.eval_γ ⟨outs⟩ env)]
    exact eval_getD_eqTab hg i
  eτ i := by
    rw [← hch, ← funext (H.coords.eval_τ ⟨outs⟩ env)]
    exact eval_getD_eqTab ht i
  eξ i := by
    rw [← hch, ← funext (H.coords.eval_ξ ⟨outs⟩ env)]
    exact eval_getD_eqTab hx i
  pub _ _ := rfl
  leaf _ _ := rfl
  bit j c := (Lin.eval_var _ _).trans (hbits j c)

/-- **Soundness of the compiled verifier's circuit.** Where its rows' meaning holds and the
capacity's forms hold the step's tag, the specification's compiled verifier accepts on Poseidon2
the statement, the new accumulator's instance and the proof that the input names at the
assignment. -/
theorem accVerifierFC_sound (A : AccArities Z) {η₀ : Fq4 Q r} (H : AccFits Z η₀)
    (I : AccVerifierIn Z) {cap : Fin 4 → Lin Q} {n : ℕ} {env : Env Q}
    (hcap : (fun j => (cap j).zval env) = Z.tag) (hs : (accVerifierFC cap A η₀ I).Spec n env) :
    Z.AcceptsOn (Duplex.poseidonZ Q) (I.statement env) (I.newInst env) (I.proof env) := by
  obtain ⟨hpre, hzero⟩ := hs
  rw [accPreFC, andThen_output, andThen_output, andThen_output, andThen_output,
    andThen_output] at hzero
  obtain ⟨hT, hQ, hTg, hTt, hTx, hD⟩ := hpre
  have hrun := transcriptFC_run cap I.ops n env hT
  rw [hcap, H.coords.map_ops I env (I.shift env)] at hrun
  have hch : Z.challengesOf (((transcriptFC cap I.ops).main.output n).map
      (·.map (·.zval env))) =
        Z.challengesOn (Duplex.poseidonZ Q) (I.statement env) (I.newInst env) (I.proof env) := by
    rw [hrun]
    exact CompiledStep.challengesOf_squeezesM Z _ _ _ _
  have hshift : ∀ j, I.shift env j = (binEquiv ν).symm (IndexDraw.position ZMod.val (2 ^ ν)
      ((AccSqueezes.shift (Z := Z) ⟨(transcriptFC cap I.ops).main.output n⟩ j).zval
        env)) := fun j => by
    rw [← H.val, ← AccSqueezes.shift_eq, hch]
    rfl
  have hbits := forFC_sound 0 _ (fun (b : ℕ) (c : Fin ν) => env (b + c))
    (fun j c => if I.shift env j c then (1 : Fin Q) else 0)
    (fun j m' hm' => funext fun c => by
      rw [hshift j]
      exact (accQueryFC_sound A I _ j H.bits H.fresh_lt H.acc_lt hm').2.2 c) hQ
  have R := accReads_of H I env _ _ _ _ _ hch (eqTabFC_sound r _ _ _ env hTg)
    (eqTabFC_sound r _ _ _ env hTt) (eqTabFC_sound r _ _ _ env hTx)
    fun j c => congrFun (hbits j) c
  obtain ⟨hclaim, hacc⟩ := R.accChecks_zero_iff.mp (diffs_zero r _ _ _ hD hzero)
  refine ⟨⟨fun j => (length_zOpen_digits env H.fresh_leaves _ _).1,
    fun j i => (length_zOpen_digits env H.acc_leaves _ _).1⟩, fun j => ?_, fun j i => ?_,
    fun j => (length_zOpen_digits env H.fresh_leaves _ _).2,
    fun j i => (length_zOpen_digits env H.acc_leaves _ _).2, hclaim, hacc⟩
  · obtain ⟨m', hm'⟩ := forFC_spec 0 _ hQ j
    have h := (accQueryFC_sound A I _ j H.bits H.fresh_lt H.acc_lt hm').1
    rwa [← hshift j] at h
  · obtain ⟨m', hm'⟩ := forFC_spec 0 _ hQ j
    have h := (accQueryFC_sound A I _ j H.bits H.fresh_lt H.acc_lt hm').2.1 i
    rwa [← hshift j] at h

/-- **The specification's verifier returns `true`** on Poseidon2 at what the input names, where
the circuit's meaning holds. -/
theorem accVerifierFC_verify (A : AccArities Z) {η₀ : Fq4 Q r} (H : AccFits Z η₀)
    (I : AccVerifierIn Z) {cap : Fin 4 → Lin Q} {n : ℕ} {env : Env Q}
    (hcap : (fun j => (cap j).zval env) = Z.tag) (hs : (accVerifierFC cap A η₀ I).Spec n env) :
    (Z.verify (r := 12) (I.statement env) (I.newInst env) (I.proof env)).run
      (Duplex.poseidonZ Q) = true :=
  (CompiledStep.verify_run Z _ _ _ _).mpr (accVerifierFC_sound A H I hcap hs)

/-! ## The circuit's assumptions -/

/-- Every form of the claim depends only on the columns below `n`. -/
def AccClaimForms.DependsBelow (c : AccClaimForms m κ ν) (n : ℕ) : Prop :=
  (∀ i, (c.α i).DependsBelow n) ∧ c.μ.DependsBelow n ∧ (∀ i, (c.τ i).DependsBelow n) ∧
    (∀ i, (c.x i).DependsBelow n) ∧ c.η.DependsBelow n

/-- Every form of the instance depends only on the columns below `n`. -/
def AccInstForms.DependsBelow {d : ℕ} (a : AccInstForms d m κ ν) (n : ℕ) : Prop :=
  (∀ i, (a.root i).DependsBelow n) ∧ a.claim.DependsBelow n

/-- **Every form of the input depends only on the columns below `n`.** -/
structure AccVerifierIn.DependsBelow (I : AccVerifierIn Z) (n : ℕ) : Prop where
  xs : ∀ j c, (I.xs j c).DependsBelow n
  freshRoot : ∀ i, (I.freshRoot i).DependsBelow n
  olds : ∀ i, (I.olds i).DependsBelow n
  new : I.new.DependsBelow n
  μs : ∀ j, (I.μs j).DependsBelow n
  first : ∀ j d, (I.first j d).DependsBelow n
  ν₀ : I.ν₀.DependsBelow n
  second : ∀ j d, (I.second j d).DependsBelow n
  freshLeaf : ∀ j i, (I.freshLeaf j i).DependsBelow n
  freshKids : ∀ j l a d, (I.freshKids j l a d).DependsBelow n
  oldLeaf : ∀ j i c, (I.oldLeaf j i c).DependsBelow n
  oldKids : ∀ j i l a d, (I.oldKids j i l a d).DependsBelow n

theorem AccClaimForms.DependsBelow.mono {c : AccClaimForms m κ ν} {n n' : ℕ}
    (h : c.DependsBelow n) (hn : n ≤ n') : c.DependsBelow n' :=
  ⟨fun i => (h.1 i).mono hn, h.2.1.mono hn, fun i => (h.2.2.1 i).mono hn,
    fun i => (h.2.2.2.1 i).mono hn, h.2.2.2.2.mono hn⟩

theorem AccVerifierIn.DependsBelow.mono {I : AccVerifierIn Z} {n n' : ℕ}
    (h : I.DependsBelow n) (hn : n ≤ n') : I.DependsBelow n' where
  xs j c := (h.xs j c).mono hn
  freshRoot i := (h.freshRoot i).mono hn
  olds i := ⟨fun c => ((h.olds i).1 c).mono hn, (h.olds i).2.mono hn⟩
  new := ⟨fun c => (h.new.1 c).mono hn, h.new.2.mono hn⟩
  μs j := (h.μs j).mono hn
  first j d := (h.first j d).mono hn
  ν₀ := h.ν₀.mono hn
  second j d := (h.second j d).mono hn
  freshLeaf j i := (h.freshLeaf j i).mono hn
  freshKids j l a d := (h.freshKids j l a d).mono hn
  oldLeaf j i c := (h.oldLeaf j i c).mono hn
  oldKids j i l a d := (h.oldKids j i l a d).mono hn

theorem mem_coords_depends {x : KLin Q} {n : ℕ} (hx : x.DependsBelow n) {f : Lin Q}
    (hf : f ∈ x.coords) : f.DependsBelow n := by
  simp only [KLin.coords, List.mem_cons, List.not_mem_nil, or_false] at hf
  rcases hf with rfl | rfl | rfl | rfl
  exacts [hx.1.1, hx.1.2, hx.2.1, hx.2.2]

theorem mem_kVecForms_depends {k' n : ℕ} {v : Fin k' → KLin Q} (hv : ∀ i, (v i).DependsBelow n)
    {f : Lin Q} (hf : f ∈ kVecForms v) : f.DependsBelow n := by
  obtain ⟨x, hx, hfx⟩ := List.mem_flatMap.mp hf
  obtain ⟨i, rfl⟩ := List.mem_ofFn.mp hx
  exact mem_coords_depends (hv i) hfx

theorem AccClaimForms.DependsBelow.mem_enc {c : AccClaimForms m κ ν} {n : ℕ}
    (h : c.DependsBelow n) {f : Lin Q} (hf : f ∈ c.enc) : f.DependsBelow n := by
  simp only [AccClaimForms.enc, List.mem_append] at hf
  rcases hf with (((hf | hf) | hf) | hf) | hf
  exacts [mem_kVecForms_depends h.1 hf, mem_coords_depends h.2.1 hf,
    mem_kVecForms_depends h.2.2.1 hf, mem_kVecForms_depends h.2.2.2.1 hf,
    mem_coords_depends h.2.2.2.2 hf]

theorem mem_roundOpsOf {F : Type*} {w : ℕ} {msgs : List (List F)} {xs : List F}
    (h : SpongeOp.absorb xs ∈ roundOpsOf w msgs) : xs ∈ msgs := by
  obtain ⟨msg, hmsg, hx⟩ := List.mem_flatMap.mp h
  simp only [List.mem_cons, SpongeOp.absorb.injEq, reduceCtorEq, List.not_mem_nil, or_false] at hx
  exact hx ▸ hmsg

/-- The transcript absorbs only forms that depend on the columns below `n`. -/
theorem AccVerifierIn.DependsBelow.ops {I : AccVerifierIn Z} {n : ℕ} (h : I.DependsBelow n) :
    OpsDepend I.ops n := by
  intro xs hxs f hf
  simp only [AccVerifierIn.ops, List.mem_append, List.mem_cons, SpongeOp.absorb.injEq,
    reduceCtorEq, List.not_mem_nil, or_false] at hxs
  rcases hxs with ((rfl | hxs) | rfl) | hxs
  · rcases List.mem_append.mp hf with hf | hf
    · simp only [AccVerifierIn.encStatement, List.mem_append, List.mem_flatMap,
        List.mem_ofFn] at hf
      rcases hf with (⟨_, ⟨j, rfl⟩, c, rfl⟩ | ⟨i, rfl⟩) | ⟨_, ⟨i, rfl⟩, hf⟩
      · exact h.xs j c
      · exact h.freshRoot i
      · rcases hf with ⟨c, rfl⟩ | hf
        · exact (h.olds i).1 c
        · exact (h.olds i).2.mem_enc hf
    · exact mem_kVecForms_depends h.μs hf
  · obtain ⟨v, hv, rfl⟩ := List.mem_map.mp (mem_roundOpsOf hxs)
    obtain ⟨j, rfl⟩ := List.mem_ofFn.mp hv
    exact mem_kVecForms_depends (h.first j) hf
  · simp only [List.mem_append, List.mem_ofFn] at hf
    rcases hf with (⟨c, rfl⟩ | hf) | hf
    exacts [h.new.1 c, mem_coords_depends h.ν₀ hf, mem_coords_depends h.new.2.2.2.2.2 hf]
  · obtain ⟨v, hv, rfl⟩ := List.mem_map.mp (mem_roundOpsOf hxs)
    obtain ⟨j, rfl⟩ := List.mem_ofFn.mp hv
    exact mem_kVecForms_depends (h.second j) hf

theorem kAtForms_depends {l : List (Lin Q)} {n : ℕ} (hl : ∀ f ∈ l, f.DependsBelow n) (i : ℕ) :
    (kAtForms l i).DependsBelow n :=
  ⟨⟨Lin.getD_depends hl _, Lin.getD_depends hl _⟩, ⟨Lin.getD_depends hl _, Lin.getD_depends hl _⟩⟩

theorem getD_nil_depends {outs : List (List (Lin Q))} {n : ℕ}
    (ho : ∀ l ∈ outs, ∀ f ∈ l, f.DependsBelow n) (i : ℕ) :
    ∀ f ∈ outs.getD i [], f.DependsBelow n := by
  rw [List.getD_eq_getElem?_getD]
  rcases h : outs[i]? with _ | l
  · exact fun f hf => absurd hf List.not_mem_nil
  · exact ho l (List.mem_of_getElem? h)

theorem getD_table_depends {tab : List (KLin Q)} {n : ℕ} (ht : ∀ e ∈ tab, e.DependsBelow n)
    (i : ℕ) : (tab.getD i KLin.zero).DependsBelow n := by
  rw [List.getD_eq_getElem?_getD]
  rcases h : tab[i]? with _ | e
  · exact KLin.dependsBelow_zero n
  · exact ht e (List.mem_of_getElem? h)

theorem kOfFn_depends {w n : ℕ} {f : Fin w → Lin Q} (hf : ∀ i, (f i).DependsBelow n) :
    (kOfFn f).DependsBelow n := by
  refine ⟨⟨?_, ?_⟩, ⟨?_, ?_⟩⟩ <;> simp only [kOfFn] <;> split <;>
    first | exact hf _ | exact Lin.dependsBelow_zero n

/-- The forms of the decision's names depend only on the columns below `n`, for an input, the
squeezes, the tables and the bits' columns below `n`. -/
theorem accCtx_depends {I : AccVerifierIn Z} {n : ℕ} (hν : ν ≤ 64) (hI : I.DependsBelow n)
    (η₀ : Fq4 Q r) {outs : List (List (Lin Q))} (ho : ∀ l ∈ outs, ∀ f ∈ l, f.DependsBelow n)
    {bits : Fin t → ℕ} (hb : ∀ j, bits j + 64 ≤ n) {tg tt tx : List (KLin Q)}
    (hg : ∀ e ∈ tg, e.DependsBelow n) (ht : ∀ e ∈ tt, e.DependsBelow n)
    (hx : ∀ e ∈ tx, e.DependsBelow n) :
    (∀ i, (accCtxK I η₀ ⟨outs⟩ tg tt tx i).DependsBelow n) ∧
      ∀ s, (accCtxF I bits s).DependsBelow n := by
  refine ⟨fun i => ?_, fun s => ?_⟩
  · cases i with
    | one => exact KLin.dependsBelow_one n
    | eta0 => exact ⟨⟨Lin.dependsBelow_ofConst _ n, Lin.dependsBelow_ofConst _ n⟩,
        ⟨Lin.dependsBelow_ofConst _ n, Lin.dependsBelow_ofConst _ n⟩⟩
    | oα i c => exact (hI.olds i).2.1 c
    | oμ i => exact (hI.olds i).2.2.1
    | oτ i c => exact (hI.olds i).2.2.2.1 c
    | ox i c => exact (hI.olds i).2.2.2.2.1 c
    | oη i => exact (hI.olds i).2.2.2.2.2
    | nα c => exact hI.new.2.1 c
    | nμ => exact hI.new.2.2.1
    | nτ c => exact hI.new.2.2.2.1 c
    | nx c => exact hI.new.2.2.2.2.1 c
    | nη => exact hI.new.2.2.2.2.2
    | μs j => exact hI.μs j
    | first j d => exact hI.first j d
    | ν₀ => exact hI.ν₀
    | second j d => exact hI.second j d
    | sym j i => exact kOfFn_depends (hI.oldLeaf j i)
    | τs j c => exact kAtForms_depends (getD_nil_depends ho _) _
    | τ i => exact kAtForms_depends (getD_nil_depends ho _) _
    | ω => exact kAtForms_depends (getD_nil_depends ho _) _
    | γ i => exact kAtForms_depends (getD_nil_depends ho _) _
    | ξ i =>
      have h : ∀ f ∈ (outs.getD (1 + lam) []).drop t, f.DependsBelow n :=
        fun f hf => getD_nil_depends ho _ f (List.mem_of_mem_drop hf)
      exact kAtForms_depends h _
    | α c => exact kAtForms_depends (getD_nil_depends ho _) _
    | eγ i => exact getD_table_depends hg i
    | eτ i => exact getD_table_depends ht i
    | eξ i => exact getD_table_depends hx i
  · cases s with
    | pub j c => exact hI.xs j c
    | leaf j i => exact hI.freshLeaf j i
    | bit j c =>
      have := hb j
      exact Lin.dependsBelow_var (by omega)

/-- One circuit per index: its assumptions from each index's at every later start, and a
property of each result that later starts keep. -/
theorem forFC_assume {α : Type} {k' : ℕ} (d : α) (f : Fin k' → FormalCircuit Q α)
    (D : α → ℕ → Prop) (hDm : ∀ a m m', D a m → m ≤ m' → D a m') {n : ℕ}
    (hf : ∀ i m, n ≤ m → (f i).Assumptions m ∧ D ((f i).main.output m) ((f i).main.next m)) :
    (forFC d f).Assumptions n ∧ ∀ i, D ((forFC d f).main.output n i) ((forFC d f).main.next n) := by
  obtain ⟨ha, hD⟩ := listFC_assumptions D hDm (List.ofFn f) n fun c hc m hm => by
    obtain ⟨i, rfl⟩ := List.mem_ofFn.mp hc
    exact hf i m hm
  refine ⟨ha, fun i => ?_⟩
  rw [forFC, mapOut_output, mapOut_next, List.getD_eq_getElem _ _ (by
    rw [listFC_length, List.length_ofFn]; exact i.isLt)]
  exact hD _ (List.getElem_mem _)

/-- One query assumes only that its element and its input depend on the columns below its
start, and its bits' columns are below its end. -/
theorem accQueryFC_assume (A : AccArities Z) {I : AccVerifierIn Z} {x : Lin Q} (j : Fin t)
    {n : ℕ} (hν : ν ≤ 64) (hx : x.DependsBelow n) (hI : I.DependsBelow n) :
    (accQueryFC A I x j).Assumptions n ∧
      (accQueryFC A I x j).main.output n + 64 ≤ (accQueryFC A I x j).main.next n := by
  have hopen := openFC_assume Z.fresh A.fresh_pos A.fresh_two x ν Z.freshHeight I.freshRoot
    (I.freshLeaf j) (List.ofFn (I.freshKids j)) hν hx hI.freshRoot (hI.freshLeaf j)
    fun k' hk' a d => by
      obtain ⟨l, rfl⟩ := List.mem_ofFn.mp hk'
      exact hI.freshKids j l a d
  have hnext := (openFC_sized Z.fresh A.fresh_pos A.fresh_two x ν Z.freshHeight I.freshRoot
    (I.freshLeaf j) (List.ofFn (I.freshKids j)) List.length_ofFn).next n
  have hle : n + 66 ≤ (openFC Z.fresh A.fresh_pos A.fresh_two x ν Z.freshHeight I.freshRoot
      (I.freshLeaf j) (List.ofFn (I.freshKids j))).main.next n := by
    rw [hnext]
    omega
  have hrest := andThen_assume (n := (openFC Z.fresh A.fresh_pos A.fresh_two x ν Z.freshHeight
      I.freshRoot (I.freshLeaf j) (List.ofFn (I.freshKids j))).main.next n) (c₁ := digitsFC Z.acc.arity A.acc_pos A.acc_two Z.accHeight
      (weighted (2 ^ ·) n ν))
    (c₂ := fun es => forFC () fun i =>
      pathFC Z.acc (I.olds i).root (I.oldLeaf j i) (es.zip (List.ofFn (I.oldKids j i))))
    (D₁ := fun (es : List (Fin Z.acc.arity → Lin Q)) m' => ∀ e ∈ es, ∀ a, (e a).DependsBelow m')
    (D₂ := fun _ _ => True)
    (digitsFC_assume Z.acc.arity A.acc_pos A.acc_two Z.accHeight
      ((dependsBelow_weighted (q := Q) (2 ^ ·) n ν).mono (by omega)))
    fun es m' hm' hes => ⟨(forFC_assume () _ (fun _ _ => True) (fun _ _ _ _ _ => trivial)
      fun i m'' hm'' => ⟨pathFC_assume Z.acc
        (fun c => ((hI.olds i).1 c).mono (by omega))
        (fun c => (hI.oldLeaf j i c).mono (by omega))
        (fun st hst => by
          obtain ⟨he, hk'⟩ := List.of_mem_zip hst
          obtain ⟨l, hl⟩ := List.mem_ofFn.mp hk'
          exact ⟨fun a => (hes _ he a).mono hm'',
            fun a d => hl ▸ (hI.oldKids j i l a d).mono (by omega)⟩), trivial⟩).1, trivial⟩
  refine ⟨⟨hopen, hrest.1⟩, ?_⟩
  show n + 64 ≤ _
  have := FormalCircuit.le_next ((digitsFC Z.acc.arity A.acc_pos A.acc_two Z.accHeight
      (weighted (2 ^ ·) n ν)).andThen fun es => forFC () fun i =>
      pathFC Z.acc (I.olds i).root (I.oldLeaf j i) (es.zip (List.ofFn (I.oldKids j i))))
    ((openFC Z.fresh A.fresh_pos A.fresh_two x ν Z.freshHeight I.freshRoot
      (I.freshLeaf j) (List.ofFn (I.freshKids j))).main.next n)
  exact le_trans (by omega) this

theorem accPreFC_assume (A : AccArities Z) (η₀ : Fq4 Q r) {I : AccVerifierIn Z}
    {cap : Fin 4 → Lin Q} {n : ℕ} (hν : ν ≤ 64) (hI : I.DependsBelow n)
    (hcap : ∀ j, (cap j).DependsBelow n) :
    (accPreFC cap A η₀ I).Assumptions n ∧
      ∀ d ∈ (accPreFC cap A η₀ I).main.output n,
        d.DependsBelow ((accPreFC cap A η₀ I).main.next n) := by
  unfold accPreFC
  refine andThen_assume (D₂ := fun (ds : List (KLin Q)) m' => ∀ d ∈ ds, d.DependsBelow m')
    (D₁ := fun (outs : List (List (Lin Q))) m' => ∀ l ∈ outs, ∀ f ∈ l, f.DependsBelow m')
    (transcriptFC_assume hcap hI.ops) fun outs m₁ h₁ ho => ?_
  refine andThen_assume (D₂ := fun (ds : List (KLin Q)) m' => ∀ d ∈ ds, d.DependsBelow m')
    (D₁ := fun (bits : Fin t → ℕ) m' => ∀ j, bits j + 64 ≤ m')
    (forFC_assume 0 _ (fun (b : ℕ) m' => b + 64 ≤ m') (fun _ _ _ h hm => h.trans hm)
      fun j m' hm' => accQueryFC_assume A j hν
        (Lin.getD_depends (fun f hf => (getD_nil_depends ho _ f hf).mono hm') _)
        (hI.mono (h₁.trans hm'))) fun bits m₂ h₂ hb => ?_
  have ho₂ : ∀ l ∈ outs, ∀ f ∈ l, f.DependsBelow m₂ := fun l hl f hf => (ho l hl f hf).mono h₂
  refine andThen_assume (D₂ := fun (ds : List (KLin Q)) m' => ∀ d ∈ ds, d.DependsBelow m')
    (D₁ := fun (tab : List (KLin Q)) m' => ∀ e ∈ tab, e.DependsBelow m')
    (eqTabFC_assume r lam _ m₂ fun i => kAtForms_depends (getD_nil_depends ho₂ _) _)
    fun tg m₃ h₃ hg => ?_
  refine andThen_assume (D₂ := fun (ds : List (KLin Q)) m' => ∀ d ∈ ds, d.DependsBelow m')
    (D₁ := fun (tab : List (KLin Q)) m' => ∀ e ∈ tab, e.DependsBelow m')
    (eqTabFC_assume r lam _ m₃ fun i =>
      (kAtForms_depends (getD_nil_depends ho₂ _) _).mono h₃) fun tt m₄ h₄ ht => ?_
  refine andThen_assume (D₂ := fun (ds : List (KLin Q)) m' => ∀ d ∈ ds, d.DependsBelow m')
    (D₁ := fun (tab : List (KLin Q)) m' => ∀ e ∈ tab, e.DependsBelow m')
    (eqTabFC_assume r ρ _ m₄ fun i => (kAtForms_depends
      (fun f hf => getD_nil_depends ho₂ _ f (List.mem_of_mem_drop hf)) _).mono (h₃.trans h₄))
    fun tx m₅ h₅ hx => ?_
  obtain ⟨hK, hF⟩ := accCtx_depends hν (hI.mono (h₁.trans (h₂.trans (h₃.trans (h₄.trans h₅)))))
    η₀ (fun l hl f hf => (ho₂ l hl f hf).mono (h₃.trans (h₄.trans h₅)))
    (fun j => (hb j).trans (h₃.trans (h₄.trans h₅)))
    (fun e he => (hg e he).mono (h₄.trans h₅)) (fun e he => (ht e he).mono h₅) hx
  exact diffsFC_assume r _ _ _ hK hF

/-- **The circuit assumes only that its input and its capacity's forms depend on the columns
below its start.** -/
theorem accVerifierFC_assume (A : AccArities Z) (η₀ : Fq4 Q r) {I : AccVerifierIn Z}
    {cap : Fin 4 → Lin Q} {n : ℕ} (hν : ν ≤ 64) (hI : I.DependsBelow n)
    (hcap : ∀ j, (cap j).DependsBelow n) : (accVerifierFC cap A η₀ I).Assumptions n :=
  have h := accPreFC_assume A η₀ hν hI hcap
  ⟨h.1, zerosFC_assume h.2⟩

/-- **Soundness from the rows.** For an input and a capacity that depend only on the columns
below the circuit's start, an assignment at which the circuit's rows hold and the capacity is
the step's tag names a statement, a new accumulator's instance and a proof that the
specification's compiled verifier accepts on Poseidon2. -/
theorem accVerifier_rows_sound (A : AccArities Z) {η₀ : Fq4 Q r} (H : AccFits Z η₀)
    {I : AccVerifierIn Z} {cap : Fin 4 → Lin Q} {n : ℕ} {env : Env Q} (hI : I.DependsBelow n)
    (hcapD : ∀ j, (cap j).DependsBelow n) (hcap : (fun j => (cap j).zval env) = Z.tag)
    (hrows : RowsHold env (rows ((accVerifierFC cap A η₀ I).main.ops n))) :
    Z.AcceptsOn (Duplex.poseidonZ Q) (I.statement env) (I.newInst env) (I.proof env) :=
  accVerifierFC_sound A H I hcap
    ((accVerifierFC cap A η₀ I).sound n env (accVerifierFC_assume A η₀ H.bits hI hcapD) hrows)

/-- **The rows make the specification's verifier return `true`** on Poseidon2. -/
theorem accVerifier_rows_verify (A : AccArities Z) {η₀ : Fq4 Q r} (H : AccFits Z η₀)
    {I : AccVerifierIn Z} {cap : Fin 4 → Lin Q} {n : ℕ} {env : Env Q} (hI : I.DependsBelow n)
    (hcapD : ∀ j, (cap j).DependsBelow n) (hcap : (fun j => (cap j).zval env) = Z.tag)
    (hrows : RowsHold env (rows ((accVerifierFC cap A η₀ I).main.ops n))) :
    (Z.verify (r := 12) (I.statement env) (I.newInst env) (I.proof env)).run
      (Duplex.poseidonZ Q) = true :=
  (CompiledStep.verify_run Z _ _ _ _).mpr (accVerifier_rows_sound A H hI hcapD hcap hrows)

end ProtogaLattice.Exec.Circuit
