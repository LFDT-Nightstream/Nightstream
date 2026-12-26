import ProtogaLattice.Proofs.FPrime.TwoSlot.AccVerifierSound

/-!
# Completeness of the compiled verifier's circuit

Roadmap of variant R, unit U5c. For a statement, a new accumulator's instance and a proof that
the specification's compiled verifier accepts on Poseidon2, the prover's assignment
`fill ((accVerifierFC cap A η₀ I).main.ops n) env` satisfies the rows of `accVerifierFC` and agrees
with `env` outside the circuit's columns, for input forms that name them at `env`.

* `forFC_pre_of`: the precondition of one circuit per index from each index's at every later
  start and every assignment that agrees below the start.
* `AccVerifierIn.DependsBelow.reads`: assignments that agree below `n` name the same statement,
  instance and proof.
* `accQueryFC_pre`, `accPreFC_pre`, `accVerifierFC_pre`: the preconditions from `AcceptsOn`.
* `accVerifierFC_complete`: the rows hold at the prover's assignment, from `AcceptsOn` of what
  the input names. `accVerifierFC_complete_sized`: the same with the closed count of columns.
* `AccVerifierIn.Names`, `AccVerifierIn.Names.proof_eq`: forms that name a statement, an
  instance and the parts of an accepted proof name that proof.
* `accVerifier_complete`: completeness for any accepted statement, instance and proof that the
  input names.
* `AccVerifierIn.const`, `accVerifier_complete_const`: the constant input names any statement,
  instance and shaped proof, so every accepted triple has a satisfying assignment.
-/

namespace ProtogaLattice.Exec.Circuit

open FormalCircuit RoK RoK.Code RoK.HashTree Protocols Protocols.HashAccumulation

local notation "Q" => Params.v1Modulus

attribute [local instance] fact_five_lt_v1

/-! ## Lists of circuits -/

/-- A list of circuits in turn: its precondition from each circuit's assumptions and
precondition at every later start and every assignment that agrees with `env` below the start. -/
theorem listFC_pre_of {α : Type} : ∀ (cs : List (FormalCircuit Q α)) (n : ℕ) (env : Env Q),
    (∀ c ∈ cs, ∀ m, n ≤ m → ∀ env' : Env Q, (∀ a < n, env' a = env a) →
      c.Assumptions m ∧ c.Pre m env') → (listFC cs).Pre n env
  | [], _, _, _ => trivial
  | c :: cs, n, env, h => by
    obtain ⟨hA, hP⟩ := h c (List.mem_cons_self ..) n le_rfl env fun _ _ => rfl
    have hc := c.complete n env hA hP
    rw [listFC]
    refine ⟨hP, ?_⟩
    exact listFC_pre_of cs _ _ fun c' hc' m hm env' hag =>
      h c' (List.mem_cons_of_mem _ hc') m ((c.le_next n).trans hm) env' fun a ha =>
        (hag a (lt_of_lt_of_le ha (c.le_next n))).trans (hc.1 a (Or.inl ha))

/-- One circuit per index: its precondition from each index's assumptions and precondition at
every later start and every assignment that agrees with `env` below the start. -/
theorem forFC_pre_of {α : Type} {k' : ℕ} (d : α) (f : Fin k' → FormalCircuit Q α) {n : ℕ}
    {env : Env Q}
    (h : ∀ i m, n ≤ m → ∀ env' : Env Q, (∀ a < n, env' a = env a) →
      (f i).Assumptions m ∧ (f i).Pre m env') : (forFC d f).Pre n env :=
  listFC_pre_of (List.ofFn f) n env fun c hc m hm env' hag => by
    obtain ⟨i, rfl⟩ := List.mem_ofFn.mp hc
    exact h i m hm env' hag

variable {r m κ k ν lam l₂ s t ρ : ℕ} [Fact (NonSquare Q r)] [Fact (TowerNonSquare Q r)]
  {Z : CompiledStep (ZMod Q) (Fq4 Q r) 4 m κ k ν lam l₂ s t ρ}

/-! ## Assignments that agree below the input -/

omit [Fact (NonSquare Q r)] [Fact (TowerNonSquare Q r)] in
theorem KLin.DependsBelow.eval_eq {x : KLin Q} {n : ℕ} (h : x.DependsBelow n) {env env' : Env Q}
    (hag : ∀ a < n, env' a = env a) : (x.eval env' : Fq4 Q r) = x.eval env := by
  simp only [KLin.eval, ELin.eval, h.1.1 env' env hag, h.1.2 env' env hag, h.2.1 env' env hag,
    h.2.2 env' env hag]

omit [Fact (NonSquare Q r)] [Fact (TowerNonSquare Q r)] in
theorem AccClaimForms.DependsBelow.read_eq {c : AccClaimForms m κ ν} {n : ℕ}
    (h : c.DependsBelow n) {env env' : Env Q} (hag : ∀ a < n, env' a = env a) :
    (c.read env' : Claim (Fq4 Q r) m κ ν) = c.read env := by
  simp only [AccClaimForms.read, Claim.mk.injEq]
  exact ⟨funext fun i => (h.1 i).eval_eq hag, h.2.1.eval_eq hag,
    funext fun i => (h.2.2.1 i).eval_eq hag, funext fun i => (h.2.2.2.1 i).eval_eq hag,
    h.2.2.2.2.eval_eq hag⟩

/-- **Assignments that agree below the input name the same statement, instance and proof.** -/
theorem AccVerifierIn.DependsBelow.reads {I : AccVerifierIn Z} {n : ℕ} (hI : I.DependsBelow n)
    {env env' : Env Q} (hag : ∀ a < n, env' a = env a) :
    I.statement env' = I.statement env ∧ I.newInst env' = I.newInst env ∧
      ∀ sh, I.proofAt env' sh = I.proofAt env sh := by
  have hz : ∀ {f : Lin Q}, f.DependsBelow n → f.zval env' = f.zval env :=
    fun h => congrArg toZ (h env' env hag)
  refine ⟨?_, ?_, fun sh => ?_⟩
  · simp only [AccVerifierIn.statement, CompiledStep.Statement.mk.injEq]
    refine ⟨funext fun j => funext fun c => hz (hI.xs j c), funext fun i => hz (hI.freshRoot i),
      funext fun i => ?_⟩
    simp only [AccInstForms.read, AccInstance.mk.injEq]
    exact ⟨funext fun c => hz ((hI.olds i).1 c), (hI.olds i).2.read_eq hag⟩
  · simp only [AccVerifierIn.newInst, AccInstForms.read, AccInstance.mk.injEq]
    exact ⟨funext fun c => hz (hI.new.1 c), hI.new.2.read_eq hag⟩
  · simp only [AccVerifierIn.proofAt, CompiledStep.Proof.mk.injEq]
    refine ⟨funext fun j => (hI.μs j).eval_eq hag,
      funext fun j => funext fun d => (hI.first j d).eval_eq hag, hI.ν₀.eval_eq hag,
      funext fun j => funext fun d => (hI.second j d).eval_eq hag, funext fun j => ?_,
      funext fun j => funext fun i => ?_⟩
    · exact Prod.ext (funext fun i => hz (hI.freshLeaf j i)) (zOpen_congr hag _ fun k' hk' a d => by
        obtain ⟨l, rfl⟩ := List.mem_ofFn.mp hk'
        exact hI.freshKids j l a d)
    · exact Prod.ext (funext fun c => hz (hI.oldLeaf j i c)) (zOpen_congr hag _ fun k' hk' a d => by
        obtain ⟨l, rfl⟩ := List.mem_ofFn.mp hk'
        exact hI.oldKids j i l a d)

theorem AccVerifierIn.DependsBelow.shift_eq {I : AccVerifierIn Z} {n : ℕ} (hI : I.DependsBelow n)
    {env env' : Env Q} (hag : ∀ a < n, env' a = env a) : I.shift env' = I.shift env := by
  obtain ⟨h₁, h₂, h₃⟩ := hI.reads hag
  rw [AccVerifierIn.shift, AccVerifierIn.shift, h₁, h₂, h₃]

theorem AccVerifierIn.DependsBelow.proof_eq {I : AccVerifierIn Z} {n : ℕ} (hI : I.DependsBelow n)
    {env env' : Env Q} (hag : ∀ a < n, env' a = env a) : I.proof env' = I.proof env := by
  rw [AccVerifierIn.proof, AccVerifierIn.proof, hI.shift_eq hag, (hI.reads hag).2.2]

/-- Acceptance of what the input names passes to an assignment that agrees below the input. -/
theorem AccVerifierIn.DependsBelow.accepts {I : AccVerifierIn Z} {n : ℕ} (hI : I.DependsBelow n)
    {env env' : Env Q} (hag : ∀ a < n, env' a = env a)
    (h : Z.AcceptsOn (Duplex.poseidonZ Q) (I.statement env) (I.newInst env) (I.proof env)) :
    Z.AcceptsOn (Duplex.poseidonZ Q) (I.statement env') (I.newInst env') (I.proof env') := by
  rw [(hI.reads hag).1, (hI.reads hag).2.1, hI.proof_eq hag]
  exact h

/-! ## The transcript's challenges -/

omit [Fact (NonSquare Q r)] [Fact (TowerNonSquare Q r)] in
/-- A capacity that depends only on the columns below `n` has one value at assignments that
agree there. -/
theorem zval_cap_agrees {cap : Fin 4 → Lin Q} {n : ℕ} (hcap : ∀ j, (cap j).DependsBelow n)
    {env env' : Env Q} (hag : ∀ a < n, env' a = env a) :
    (fun j => (cap j).zval env') = fun j => (cap j).zval env :=
  funext fun j => congrArg toZ (hcap j env' env hag)

/-- The squeezes of the transcript's circuit give the specification's challenges, where the
capacity's forms hold the step's tag. -/
theorem challenges_of_transcript {η₀ : Fq4 Q r} (H : AccFits Z η₀) (I : AccVerifierIn Z)
    {cap : Fin 4 → Lin Q} {n : ℕ} {env : Env Q} (hcap : (fun j => (cap j).zval env) = Z.tag)
    (hT : (transcriptFC cap I.ops).Spec n env) :
    Z.challengesOf (((transcriptFC cap I.ops).main.output n).map
      (·.map (·.zval env))) =
        Z.challengesOn (Duplex.poseidonZ Q) (I.statement env) (I.newInst env) (I.proof env) := by
  have hrun := transcriptFC_run cap I.ops n env hT
  rw [hcap, H.coords.map_ops I env (I.shift env)] at hrun
  rw [hrun]
  exact CompiledStep.challengesOf_squeezesM Z _ _ _ _

/-- The transcript's shift query is the position that the specification reads. -/
theorem shift_of_transcript {η₀ : Fq4 Q r} (H : AccFits Z η₀) (I : AccVerifierIn Z)
    {cap : Fin 4 → Lin Q} {n : ℕ} {env : Env Q} (hcap : (fun j => (cap j).zval env) = Z.tag)
    (hT : (transcriptFC cap I.ops).Spec n env) (j : Fin t) :
    I.shift env j = (binEquiv ν).symm (IndexDraw.position ZMod.val (2 ^ ν)
      ((AccSqueezes.shift (Z := Z) ⟨(transcriptFC cap I.ops).main.output n⟩ j).zval
        env)) := by
  rw [← H.val, ← AccSqueezes.shift_eq, challenges_of_transcript H I hcap hT]
  rfl

/-! ## One query -/

/-- The old accumulators' paths of one query: their precondition from the openings at the digits
of the position `v` that the form `p` holds. -/
theorem accOldPaths_pre (A : AccArities Z) (hlt : Z.acc.arity ^ Z.accHeight < Q)
    {I : AccVerifierIn Z} (j : Fin t) {n N : ℕ} {env env₁ : Env Q} {p : Lin Q} {v : ℕ}
    (hn : n ≤ N) (hp : p.DependsBelow N) (hI : I.DependsBelow n)
    (hag₁ : ∀ a < n, env₁ a = env a) (hv : (p.eval env₁).val = v)
    (hvlt : v < Z.acc.arity ^ Z.accHeight)
    (ho : ∀ i, Z.acc.VerifiesOn (Duplex.poseidonZ Q) (fun c => ((I.olds i).root c).zval env)
      (fun c => (I.oldLeaf j i c).zval env)
      (zOpen env (digits Z.acc.arity Z.accHeight v) (List.ofFn (I.oldKids j i)))) :
    ((digitsFC Z.acc.arity A.acc_pos A.acc_two Z.accHeight p).andThen fun es =>
      forFC () fun i => pathFC Z.acc (I.olds i).root (I.oldLeaf j i)
        (es.zip (List.ofFn (I.oldKids j i)))).Pre N env₁ := by
  obtain ⟨hdA, hdD⟩ := digitsFC_assume Z.acc.arity A.acc_pos A.acc_two Z.accHeight hp
  refine FormalCircuit.andThen_pre_of hdA
    (digitsFC_pre Z.acc.arity A.acc_pos A.acc_two Z.accHeight hp (by rw [hv]; exact hvlt))
    fun env₂ hs₂ hag₂ => ?_
  obtain ⟨pos, hot, -, hpos⟩ := digitsFC_sound Z.acc.arity A.acc_pos A.acc_two Z.accHeight
    p N env₂ hlt hs₂
  rw [hp env₂ env₁ hag₂, hv] at hpos
  have hle₂ := (digitsFC Z.acc.arity A.acc_pos A.acc_two Z.accHeight p).le_next N
  refine forFC_pre_of () _ fun i m' hm' env₃ hag₃ => ?_
  have hag : ∀ a < n, env₃ a = env a := fun a ha =>
    ((hag₃ a (by omega)).trans (hag₂ a (by omega))).trans (hag₁ a ha)
  have hkids : ∀ k' ∈ List.ofFn (I.oldKids j i), ∀ a d, (k' a d).DependsBelow n :=
    fun k' hk' a d => by
      obtain ⟨l, rfl⟩ := List.mem_ofFn.mp hk'
      exact hI.oldKids j i l a d
  have hlen : ((digitsFC Z.acc.arity A.acc_pos A.acc_two Z.accHeight p).main.output N).length =
      (List.ofFn (I.oldKids j i)).length := by
    rw [digitsFC_length, List.length_ofFn]
  have hpd : PathDepends (((digitsFC Z.acc.arity A.acc_pos A.acc_two Z.accHeight p).main.output
      N).zip (List.ofFn (I.oldKids j i)))
      ((digitsFC Z.acc.arity A.acc_pos A.acc_two Z.accHeight p).main.next N) := fun st hst =>
    ⟨fun a => hdD _ (List.of_mem_zip hst).1 a,
      fun a d => (hkids _ (List.of_mem_zip hst).2 a d).mono (by omega)⟩
  obtain ⟨hot₃, hpath₃⟩ := path_congr hag₃ hpd (oneHot_zip _ hlen hot)
  have hr : ∀ c, ((I.olds i).root c).DependsBelow m' := fun c => ((hI.olds i).1 c).mono (by omega)
  have hl : ∀ c, (I.oldLeaf j i c).DependsBelow m' := fun c => (hI.oldLeaf j i c).mono (by omega)
  have hpd' : PathDepends (((digitsFC Z.acc.arity A.acc_pos A.acc_two Z.accHeight p).main.output
      N).zip (List.ofFn (I.oldKids j i))) m' := fun st hst =>
    ⟨fun a => ((hpd st hst).1 a).mono hm', fun a d => ((hpd st hst).2 a d).mono hm'⟩
  refine ⟨pathFC_assume Z.acc hr hl hpd', pathFC_pre Z.acc env₃ hr hl hpd' hot₃ ?_⟩
  rw [hpath₃, zPath_zip env₂ _ _ _ hlen, hpos,
    zOpen_congr (fun a ha => (hag₂ a (by omega)).trans (hag₁ a ha)) _ hkids,
    show (fun c => ((I.olds i).root c).zval env₃) = fun c => ((I.olds i).root c).zval env from
      funext fun c => congrArg toZ ((hI.olds i).1 c env₃ env hag),
    show (fun c => (I.oldLeaf j i c).zval env₃) = fun c => (I.oldLeaf j i c).zval env from
      funext fun c => congrArg toZ (hI.oldLeaf j i c env₃ env hag)]
  exact ho i

/-- **One query's precondition**: the fresh row and each old accumulator's row verify on
Poseidon2 along the digits of the position that the squeezed element `x` names. -/
theorem accQueryFC_pre (A : AccArities Z) {η₀ : Fq4 Q r} (H : AccFits Z η₀) {I : AccVerifierIn Z}
    {x : Lin Q} (j : Fin t) {n : ℕ} {env : Env Q} (hx : x.DependsBelow n) (hI : I.DependsBelow n)
    (hf : Z.fresh.VerifiesOn (Duplex.poseidonZ Q) (fun i => (I.freshRoot i).zval env)
      (fun i => (I.freshLeaf j i).zval env)
      (zOpen env (digits Z.fresh.arity Z.freshHeight ((x.eval env).val % 2 ^ ν))
        (List.ofFn (I.freshKids j))))
    (ho : ∀ i, Z.acc.VerifiesOn (Duplex.poseidonZ Q) (fun c => ((I.olds i).root c).zval env)
      (fun c => (I.oldLeaf j i c).zval env)
      (zOpen env (digits Z.acc.arity Z.accHeight ((x.eval env).val % 2 ^ ν))
        (List.ofFn (I.oldKids j i)))) :
    (accQueryFC A I x j).Pre n env := by
  have hν := H.bits
  have hkf : ∀ k' ∈ List.ofFn (I.freshKids j), ∀ a d, (k' a d).DependsBelow n :=
    fun k' hk' a d => by
      obtain ⟨l, rfl⟩ := List.mem_ofFn.mp hk'
      exact hI.freshKids j l a d
  obtain ⟨hAp, hD⟩ := positionFC_assume x ν Z.fresh.arity Z.freshHeight A.fresh_pos A.fresh_two
    hν hx
  have hle := (positionFC x ν Z.fresh.arity Z.freshHeight A.fresh_pos A.fresh_two).le_next n
  have hopenA := openFC_assume Z.fresh A.fresh_pos A.fresh_two x ν Z.freshHeight I.freshRoot
    (I.freshLeaf j) (List.ofFn (I.freshKids j)) hν hx hI.freshRoot (hI.freshLeaf j) hkf
  have hopenP : (openFC Z.fresh A.fresh_pos A.fresh_two x ν Z.freshHeight I.freshRoot
      (I.freshLeaf j) (List.ofFn (I.freshKids j))).Pre n env :=
    FormalCircuit.andThen_pre_of hAp (positionFC_pre x ν Z.fresh.arity Z.freshHeight A.fresh_pos
      A.fresh_two env hν H.fresh_leaves hx) fun env' hspec hag => by
      obtain ⟨pos, hot, rfl⟩ := positionFC_sound x ν Z.fresh.arity Z.freshHeight A.fresh_pos
        A.fresh_two hν H.fresh_lt hspec
      have hlen : ((positionFC x ν Z.fresh.arity Z.freshHeight A.fresh_pos
          A.fresh_two).main.output n).length = (List.ofFn (I.freshKids j)).length := by
        rw [positionFC_length, List.length_ofFn]
      refine pathFC_pre Z.fresh env' (fun k' => (hI.freshRoot k').mono hle)
        (fun i => (hI.freshLeaf j i).mono hle) (fun st hst =>
          ⟨hD st.1 (List.of_mem_zip hst).1,
            fun a c => (hkf st.2 (List.of_mem_zip hst).2 a c).mono hle⟩)
        (oneHot_zip _ hlen hot) ?_
      rw [zPath_zip env' _ _ _ hlen, zOpen_congr hag _ hkf, hx env' env hag,
        show (fun k' => (I.freshRoot k').zval env') = fun k' => (I.freshRoot k').zval env from
          funext fun k' => congrArg toZ (hI.freshRoot k' env' env hag),
        show (fun i => (I.freshLeaf j i).zval env') = fun i => (I.freshLeaf j i).zval env from
          funext fun i => congrArg toZ (hI.freshLeaf j i env' env hag)]
      exact hf
  have hnext := (openFC_sized Z.fresh A.fresh_pos A.fresh_two x ν Z.freshHeight I.freshRoot
    (I.freshLeaf j) (List.ofFn (I.freshKids j)) List.length_ofFn).next n
  show ((openFC Z.fresh A.fresh_pos A.fresh_two x ν Z.freshHeight I.freshRoot (I.freshLeaf j)
      (List.ofFn (I.freshKids j))).andThen fun _ =>
    (digitsFC Z.acc.arity A.acc_pos A.acc_two Z.accHeight (weighted (2 ^ ·) n ν)).andThen
      fun es => forFC () fun i =>
        pathFC Z.acc (I.olds i).root (I.oldLeaf j i) (es.zip (List.ofFn (I.oldKids j i)))).Pre
    n env
  refine FormalCircuit.andThen_pre_of hopenA hopenP fun env₁ hs₁ hag₁ => ?_
  have hcanon : CanonSpec x n env₁ := hs₁.1.1
  exact accOldPaths_pre A H.acc_lt j (by rw [hnext]; omega)
    ((dependsBelow_weighted (q := Q) (2 ^ ·) n ν).mono (by rw [hnext]; omega)) hI hag₁
    (by rw [low_bits_val x ν hν hcanon, hx env₁ env hag₁])
    (lt_of_lt_of_le (Nat.mod_lt _ (Nat.two_pow_pos ν)) H.acc_leaves) ho

/-! ## The circuit's precondition -/

/-- **The precondition of the circuit before its zero rows**, from acceptance of what the input
names, for a capacity below the start that holds the step's tag. -/
theorem accPreFC_pre (A : AccArities Z) {η₀ : Fq4 Q r} (H : AccFits Z η₀) {I : AccVerifierIn Z}
    {cap : Fin 4 → Lin Q} {n : ℕ} {env : Env Q} (hI : I.DependsBelow n)
    (hcapD : ∀ j, (cap j).DependsBelow n) (hcap : (fun j => (cap j).zval env) = Z.tag)
    (hacc : Z.AcceptsOn (Duplex.poseidonZ Q) (I.statement env) (I.newInst env) (I.proof env)) :
    (accPreFC cap A η₀ I).Pre n env := by
  obtain ⟨hTA, hTD⟩ := transcriptFC_assume hcapD hI.ops
  unfold accPreFC
  refine FormalCircuit.andThen_pre_of hTA (transcriptFC_noPre _ _ n env) fun env₁ hT hag₁ => ?_
  have hle₁ := (transcriptFC cap I.ops).le_next n
  have hq : ∀ (j : Fin t) m', (transcriptFC cap I.ops).main.next n ≤ m' →
      ∀ env' : Env Q, (∀ a < (transcriptFC cap I.ops).main.next n,
        env' a = env₁ a) →
        (accQueryFC A I (AccSqueezes.shift (Z := Z)
          ⟨(transcriptFC cap I.ops).main.output n⟩ j) j).Assumptions m' ∧
        (accQueryFC A I (AccSqueezes.shift (Z := Z)
          ⟨(transcriptFC cap I.ops).main.output n⟩ j) j).Pre m' env' := by
    intro j m' hm' env' hag'
    have hxd : (AccSqueezes.shift (Z := Z)
        ⟨(transcriptFC cap I.ops).main.output n⟩ j).DependsBelow
          ((transcriptFC cap I.ops).main.next n) :=
      Lin.getD_depends (fun f hf => getD_nil_depends hTD _ f hf) _
    have hag : ∀ a < n, env' a = env a := fun a ha => (hag' a (by omega)).trans (hag₁ a ha)
    have hacc' := hI.accepts hag hacc
    have hsh : I.shift env' j = (binEquiv ν).symm (IndexDraw.position ZMod.val (2 ^ ν)
        ((AccSqueezes.shift (Z := Z) ⟨(transcriptFC cap I.ops).main.output n⟩
          j).zval env')) := by
      rw [show I.shift env' = I.shift env₁ from
        (hI.shift_eq hag).trans (hI.shift_eq hag₁).symm,
        shift_of_transcript H I ((zval_cap_agrees hcapD hag₁).trans hcap) hT j,
        show Lin.zval _ env' = Lin.zval _ env₁ from congrArg toZ (hxd env' env₁ hag')]
    refine ⟨(accQueryFC_assume A j H.bits (hxd.mono hm') (hI.mono (hle₁.trans hm'))).1,
      accQueryFC_pre A H j (hxd.mono hm') (hI.mono (hle₁.trans hm')) ?_ fun i => ?_⟩
    · rw [positionFC_draw, ← hsh]
      exact hacc'.2.1 j
    · rw [positionFC_draw, ← hsh]
      exact hacc'.2.2.1 j i
  refine FormalCircuit.andThen_pre_of
    (forFC_assume 0 _ (fun (_ : ℕ) _ => True) (fun _ _ _ _ _ => trivial)
      fun j m' hm' => ⟨(hq j m' hm' env₁ fun _ _ => rfl).1, trivial⟩).1
    (forFC_pre_of 0 _ fun j m' hm' env' hag' => hq j m' hm' env' hag') fun env₂ _ _ => ?_
  exact andThen_noPre (eqTabFC_noPre r lam _) (fun tg =>
    andThen_noPre (eqTabFC_noPre r lam _) fun tt =>
      andThen_noPre (eqTabFC_noPre r ρ _) fun tx => diffsFC_noPre r _ _ _) _ _

/-- **Acceptance makes every formula of the decision vanish**: at an assignment with the meaning
of the circuit before its zero rows, each result that the zero rows read is `0`. -/
theorem accPreFC_zero (A : AccArities Z) {η₀ : Fq4 Q r} (H : AccFits Z η₀) (I : AccVerifierIn Z)
    {cap : Fin 4 → Lin Q} {n : ℕ} {env : Env Q} (hcap : (fun j => (cap j).zval env) = Z.tag)
    (hpre : (accPreFC cap A η₀ I).Spec n env)
    (hacc : Z.AcceptsOn (Duplex.poseidonZ Q) (I.statement env) (I.newInst env) (I.proof env)) :
    ∀ d ∈ (accPreFC cap A η₀ I).main.output n, (d.eval env : Fq4 Q r) = 0 := by
  intro d hd
  rw [accPreFC, andThen_output, andThen_output, andThen_output, andThen_output,
    andThen_output] at hd
  obtain ⟨hT, hQ, hTg, hTt, hTx, hD⟩ := hpre
  have hch := challenges_of_transcript H I hcap hT
  have hbits := forFC_sound 0 _ (fun (b : ℕ) (c : Fin ν) => env (b + c))
    (fun j c => if I.shift env j c then (1 : Fin Q) else 0)
    (fun j m' hm' => funext fun c => by
      rw [shift_of_transcript H I hcap hT j]
      exact (accQueryFC_sound A I _ j H.bits H.fresh_lt H.acc_lt hm').2.2 c) hQ
  have R := accReads_of H I env _ _ _ _ _ hch (eqTabFC_sound r _ _ _ env hTg)
    (eqTabFC_sound r _ _ _ env hTt) (eqTabFC_sound r _ _ _ env hTx)
    fun j c => congrFun (hbits j) c
  have hz := R.accChecks_zero_iff.mpr ⟨hacc.2.2.2.2.2.1, hacc.2.2.2.2.2.2⟩
  have hmem := List.mem_map_of_mem (f := fun d : KLin Q => (d.eval env : Fq4 Q r)) hd
  rw [diffsFC_sound r _ _ _ hD] at hmem
  obtain ⟨e, he, hed⟩ := List.mem_map.mp hmem
  rw [← hed]
  exact hz e he

/-- **The circuit's precondition**, from acceptance of what the input names, for a capacity
below the start that holds the step's tag. -/
theorem accVerifierFC_pre (A : AccArities Z) {η₀ : Fq4 Q r} (H : AccFits Z η₀)
    {I : AccVerifierIn Z} {cap : Fin 4 → Lin Q} {n : ℕ} {env : Env Q} (hI : I.DependsBelow n)
    (hcapD : ∀ j, (cap j).DependsBelow n) (hcap : (fun j => (cap j).zval env) = Z.tag)
    (hacc : Z.AcceptsOn (Duplex.poseidonZ Q) (I.statement env) (I.newInst env) (I.proof env)) :
    (accVerifierFC cap A η₀ I).Pre n env :=
  FormalCircuit.andThen_pre_of (accPreFC_assume A η₀ H.bits hI hcapD).1
    (accPreFC_pre A H hI hcapD hcap hacc)
    fun _ hs hag => zerosFC_pre (r := r) (accPreFC_zero A H I
      ((zval_cap_agrees hcapD hag).trans hcap) hs (hI.accepts hag hacc))

/-! ## Completeness -/

/-- **Completeness of the compiled verifier's circuit.** For an input that depends only on the
columns below the start and names, at `env`, a statement, a new accumulator's instance and a
proof that the specification's compiled verifier accepts on Poseidon2, and a capacity below the
start that holds the step's tag at `env`, the prover's assignment agrees with `env` outside the
circuit's columns and satisfies the circuit's rows. -/
theorem accVerifierFC_complete (A : AccArities Z) {η₀ : Fq4 Q r} (H : AccFits Z η₀)
    {I : AccVerifierIn Z} {cap : Fin 4 → Lin Q} {n : ℕ} {env : Env Q} (hI : I.DependsBelow n)
    (hcapD : ∀ j, (cap j).DependsBelow n) (hcap : (fun j => (cap j).zval env) = Z.tag)
    (hacc : Z.AcceptsOn (Duplex.poseidonZ Q) (I.statement env) (I.newInst env) (I.proof env)) :
    AgreesOutside env (fill ((accVerifierFC cap A η₀ I).main.ops n) env) n
        (width ((accVerifierFC cap A η₀ I).main.ops n)) ∧
      RowsHold (fill ((accVerifierFC cap A η₀ I).main.ops n) env)
        (rows ((accVerifierFC cap A η₀ I).main.ops n)) :=
  (accVerifierFC cap A η₀ I).complete n env (accVerifierFC_assume A η₀ H.bits hI hcapD)
    (accVerifierFC_pre A H hI hcapD hcap hacc)

/-- **Completeness with the closed count**: the prover's assignment changes only the
`accVerifierColumns` columns from the start. -/
theorem accVerifierFC_complete_sized (A : AccArities Z) {η₀ : Fq4 Q r} (H : AccFits Z η₀)
    {I : AccVerifierIn Z} {cap : Fin 4 → Lin Q} {n : ℕ} {env : Env Q} (hw : Z.acc.width = 4)
    (hmid : 0 < Z.midSize) (hI : I.DependsBelow n)
    (hcapD : ∀ j, (cap j).DependsBelow n) (hcap : (fun j => (cap j).zval env) = Z.tag)
    (hacc : Z.AcceptsOn (Duplex.poseidonZ Q) (I.statement env) (I.newInst env) (I.proof env)) :
    AgreesOutside env (fill ((accVerifierFC cap A η₀ I).main.ops n) env) n (accVerifierColumns Z) ∧
      RowsHold (fill ((accVerifierFC cap A η₀ I).main.ops n) env)
        (rows ((accVerifierFC cap A η₀ I).main.ops n)) := by
  have h := accVerifierFC_complete A H hI hcapD hcap hacc
  rwa [(accVerifierFC_sized cap A η₀ I hw hmid n).1] at h

/-! ## Any accepted statement, instance and proof -/

/-- **The input names `x`, `new` and the parts of `π` at `env`**: the statement, the new
accumulator's instance, the messages, the opened rows and the children of every node on the
opened paths. -/
structure AccVerifierIn.Names (I : AccVerifierIn Z) (env : Env Q) (x : Z.Statement)
    (new : AccInstance Z.acc.Digest (Fq4 Q r) m κ ν) (π : Z.Proof) : Prop where
  statement : I.statement env = x
  newInst : I.newInst env = new
  μs : ∀ j, (I.μs j).eval env = π.μs j
  first : ∀ j d, (I.first j d).eval env = π.first j d
  ν₀ : I.ν₀.eval env = π.ν₀
  second : ∀ j d, (I.second j d).eval env = π.second j d
  freshLeaf : ∀ j i, (I.freshLeaf j i).zval env = (π.freshOpen j).1 i
  freshKids : ∀ j, (List.ofFn (I.freshKids j)).map (fun k' a c => (k' a c).zval env) =
    (π.freshOpen j).2.map Prod.snd
  oldLeaf : ∀ j i c, (I.oldLeaf j i c).zval env = (π.oldOpen j i).1 c
  oldKids : ∀ j i, (List.ofFn (I.oldKids j i)).map (fun k' a c => (k' a c).zval env) =
    (π.oldOpen j i).2.map Prod.snd

omit [Fact (NonSquare Q r)] [Fact (TowerNonSquare Q r)] in
theorem zip_fst_snd {α β : Type*} : ∀ l : List (α × β), (l.map Prod.fst).zip (l.map Prod.snd) = l
  | [] => rfl
  | a :: l => by rw [List.map_cons, List.map_cons, List.zip_cons_cons, zip_fst_snd l]

/-- The challenges depend on the proof only through its messages. -/
theorem challengesOn_messages (x : Z.Statement) (new : AccInstance Z.acc.Digest (Fq4 Q r) m κ ν)
    {π π' : Z.Proof} (h₁ : π.μs = π'.μs) (h₂ : π.first = π'.first) (h₃ : π.ν₀ = π'.ν₀)
    (h₄ : π.second = π'.second) :
    Z.challengesOn (Duplex.poseidonZ Q) x new π = Z.challengesOn (Duplex.poseidonZ Q) x new π' := by
  unfold CompiledStep.challengesOn
  rw [h₁, h₂, h₃, h₄]

/-- **Forms that name the parts of an accepted proof name that proof**: its paths are the paths
to the shift queries of its own transcript. -/
theorem AccVerifierIn.Names.proof_eq {I : AccVerifierIn Z} {env : Env Q} {x : Z.Statement}
    {new : AccInstance Z.acc.Digest (Fq4 Q r) m κ ν} {π : Z.Proof} (hN : I.Names env x new π)
    (hacc : Z.AcceptsOn (Duplex.poseidonZ Q) x new π) : I.proof env = π := by
  obtain ⟨hx, hnew, hμ, hfirst, hν₀, hsecond, hfl, hfk, hol, hok⟩ := hN
  subst hx hnew
  have hsh : I.shift env = (Z.challengesOn (Duplex.poseidonZ Q) (I.statement env)
      (I.newInst env) π).2.shift := by
    rw [AccVerifierIn.shift, challengesOn_messages (I.statement env) (I.newInst env)
      (π := I.proofAt env fun _ _ => false) (π' := π) (funext hμ)
      (funext fun j => funext fun d => hfirst j d) hν₀ (funext fun j => funext fun d => hsecond j d)]
  obtain ⟨-, -, -, hd₁, hd₂, -, -⟩ := hacc
  obtain ⟨μs, first, ν₀, second, freshOpen, oldOpen⟩ := π
  simp only [AccVerifierIn.proof, AccVerifierIn.proofAt, CompiledStep.Proof.mk.injEq]
  refine ⟨funext hμ, funext fun j => funext fun d => hfirst j d, hν₀,
    funext fun j => funext fun d => hsecond j d, funext fun j => ?_,
    funext fun j => funext fun i => ?_⟩
  · refine Prod.ext (funext (hfl j)) ?_
    show zOpen env _ _ = _
    rw [zOpen, hfk j, hsh, ← hd₁ j]
    exact zip_fst_snd _
  · refine Prod.ext (funext (hol j i)) ?_
    show zOpen env _ _ = _
    rw [zOpen, hok j i, hsh, ← hd₂ j i]
    exact zip_fst_snd _

/-- **Completeness for any accepted statement, instance and proof.** For an input that depends
only on the columns below the start and names at `env` a statement, a new accumulator's instance
and the parts of a proof that the specification's compiled verifier accepts on Poseidon2, the
prover's assignment agrees with `env` outside the circuit's `accVerifierColumns` columns and
satisfies the circuit's rows. -/
theorem accVerifier_complete (A : AccArities Z) {η₀ : Fq4 Q r} (H : AccFits Z η₀)
    {I : AccVerifierIn Z} {cap : Fin 4 → Lin Q} {n : ℕ} {env : Env Q} (hw : Z.acc.width = 4)
    (hmid : 0 < Z.midSize) (hI : I.DependsBelow n)
    (hcapD : ∀ j, (cap j).DependsBelow n) (hcap : (fun j => (cap j).zval env) = Z.tag) {x : Z.Statement} {new : AccInstance Z.acc.Digest (Fq4 Q r) m κ ν}
    {π : Z.Proof} (hN : I.Names env x new π)
    (hacc : Z.AcceptsOn (Duplex.poseidonZ Q) x new π) :
    AgreesOutside env (fill ((accVerifierFC cap A η₀ I).main.ops n) env) n (accVerifierColumns Z) ∧
      RowsHold (fill ((accVerifierFC cap A η₀ I).main.ops n) env)
        (rows ((accVerifierFC cap A η₀ I).main.ops n)) :=
  accVerifierFC_complete_sized A H hw hmid hI hcapD hcap (by
    rw [hN.statement, hN.newInst, hN.proof_eq hacc]
    exact hacc)

/-! ## An input that names any statement, instance and proof -/

/-- The constant form with the value `z`. -/
def constZ (z : ZMod Q) : Lin Q :=
  Lin.ofConst ⟨z.val, ZMod.val_lt z⟩

theorem zval_constZ (z : ZMod Q) (env : Env Q) : (constZ z).zval env = z := by
  rw [Lin.zval, constZ, Lin.eval_ofConst, toZ_eq_val]
  exact ZMod.natCast_zmod_val z

omit [Fact (NonSquare Q r)] [Fact (TowerNonSquare Q r)] in
theorem KLin.dependsBelow_const (c : Fq4 Q r) (n : ℕ) : (KLin.const c).DependsBelow n :=
  ⟨⟨Lin.dependsBelow_ofConst _ n, Lin.dependsBelow_ofConst _ n⟩,
    ⟨Lin.dependsBelow_ofConst _ n, Lin.dependsBelow_ofConst _ n⟩⟩

/-- The constant forms of a claim. -/
def AccClaimForms.const (c : Claim (Fq4 Q r) m κ ν) : AccClaimForms m κ ν :=
  ⟨fun i => KLin.const (c.α i), KLin.const c.μ, fun i => KLin.const (c.τ i),
    fun i => KLin.const (c.x i), KLin.const c.η⟩

omit [Fact (NonSquare Q r)] [Fact (TowerNonSquare Q r)] in
theorem AccClaimForms.read_const (c : Claim (Fq4 Q r) m κ ν) (env : Env Q) :
    (AccClaimForms.const c).read env = c := by
  simp only [AccClaimForms.read, AccClaimForms.const, KLin.eval_const]

omit [Fact (NonSquare Q r)] [Fact (TowerNonSquare Q r)] in
theorem AccClaimForms.dependsBelow_const (c : Claim (Fq4 Q r) m κ ν) (n : ℕ) :
    (AccClaimForms.const c).DependsBelow n :=
  ⟨fun _ => KLin.dependsBelow_const _ n, KLin.dependsBelow_const _ n,
    fun _ => KLin.dependsBelow_const _ n, fun _ => KLin.dependsBelow_const _ n,
    KLin.dependsBelow_const _ n⟩

/-- **The constant input of a statement, an instance and a proof**: every form is the constant
of the value it names, and the children at each level are those of the proof's path. -/
def AccVerifierIn.const (x : Z.Statement) (new : AccInstance Z.acc.Digest (Fq4 Q r) m κ ν)
    (π : Z.Proof) : AccVerifierIn Z where
  xs j c := constZ (x.xs j c)
  freshRoot i := constZ (x.freshRoot i)
  olds i := ⟨fun c => constZ ((x.olds i).root c), AccClaimForms.const (x.olds i).claim⟩
  new := ⟨fun c => constZ (new.root c), AccClaimForms.const new.claim⟩
  μs j := KLin.const (π.μs j)
  first j d := KLin.const (π.first j d)
  ν₀ := KLin.const π.ν₀
  second j d := KLin.const (π.second j d)
  freshLeaf j i := constZ ((π.freshOpen j).1 i)
  freshKids j l a d := constZ ((((π.freshOpen j).2.map Prod.snd).getD l fun _ _ => 0) a d)
  oldLeaf j i c := constZ ((π.oldOpen j i).1 c)
  oldKids j i l a d := constZ ((((π.oldOpen j i).2.map Prod.snd).getD l fun _ _ => 0) a d)

theorem map_ofFn_constZ {a d h : ℕ} (L : List (Fin a → Fin d → ZMod Q)) (hL : L.length = h)
    (env : Env Q) :
    (List.ofFn fun (l : Fin h) (i : Fin a) (c : Fin d) =>
      constZ ((L.getD l fun _ _ => 0) i c)).map (fun k' i c => (k' i c).zval env) = L := by
  subst hL
  refine List.ext_getElem (by simp) fun n h₁ h₂ => ?_
  simp only [List.getElem_map, List.getElem_ofFn]
  funext i c
  rw [zval_constZ, List.getD_eq_getElem _ _ h₂]

/-- The constant input depends on no column. -/
theorem AccVerifierIn.const_depends (x : Z.Statement)
    (new : AccInstance Z.acc.Digest (Fq4 Q r) m κ ν) (π : Z.Proof) (n : ℕ) :
    (AccVerifierIn.const x new π).DependsBelow n where
  xs _ _ := Lin.dependsBelow_ofConst _ n
  freshRoot _ := Lin.dependsBelow_ofConst _ n
  olds _ := ⟨fun _ => Lin.dependsBelow_ofConst _ n, AccClaimForms.dependsBelow_const _ n⟩
  new := ⟨fun _ => Lin.dependsBelow_ofConst _ n, AccClaimForms.dependsBelow_const _ n⟩
  μs _ := KLin.dependsBelow_const _ n
  first _ _ := KLin.dependsBelow_const _ n
  ν₀ := KLin.dependsBelow_const _ n
  second _ _ := KLin.dependsBelow_const _ n
  freshLeaf _ _ := Lin.dependsBelow_ofConst _ n
  freshKids _ _ _ _ := Lin.dependsBelow_ofConst _ n
  oldLeaf _ _ _ := Lin.dependsBelow_ofConst _ n
  oldKids _ _ _ _ _ := Lin.dependsBelow_ofConst _ n

/-- **The constant input names its statement, instance and shaped proof** at every assignment. -/
theorem AccVerifierIn.const_names (x : Z.Statement)
    (new : AccInstance Z.acc.Digest (Fq4 Q r) m κ ν) {π : Z.Proof}
    (hπ : CompiledStep.Proof.Shaped Z π) (env : Env Q) :
    (AccVerifierIn.const x new π).Names env x new π where
  statement := by
    obtain ⟨xs, freshRoot, olds⟩ := x
    simp only [AccVerifierIn.statement, AccVerifierIn.const, AccInstForms.read, zval_constZ,
      AccClaimForms.read_const]
  newInst := by
    simp only [AccVerifierIn.newInst, AccVerifierIn.const, AccInstForms.read, zval_constZ,
      AccClaimForms.read_const]
  μs _ := KLin.eval_const _ env
  first _ _ := KLin.eval_const _ env
  ν₀ := KLin.eval_const _ env
  second _ _ := KLin.eval_const _ env
  freshLeaf _ _ := zval_constZ _ env
  freshKids j := map_ofFn_constZ _ (by rw [List.length_map]; exact hπ.1 j) env
  oldLeaf _ _ _ := zval_constZ _ env
  oldKids j i := map_ofFn_constZ _ (by rw [List.length_map]; exact hπ.2 j i) env

/-- **Every accepted statement, instance and proof has an input and a satisfying assignment.**
For any statement, new accumulator's instance and proof that the specification's compiled
verifier accepts on Poseidon2, from any assignment and any start the prover's assignment of the
circuit on the constant input satisfies the circuit's rows, and changes only the circuit's
`accVerifierColumns` columns. -/
theorem accVerifier_complete_const (A : AccArities Z) {η₀ : Fq4 Q r} (H : AccFits Z η₀)
    (hw : Z.acc.width = 4) (hmid : 0 < Z.midSize) {x : Z.Statement}
    {new : AccInstance Z.acc.Digest (Fq4 Q r) m κ ν} {π : Z.Proof}
    (hacc : Z.AcceptsOn (Duplex.poseidonZ Q) x new π) (n : ℕ) (env : Env Q) :
    AgreesOutside env
        (fill ((accVerifierFC (capForms Z.tag) A η₀ (AccVerifierIn.const x new π)).main.ops n) env) n
        (accVerifierColumns Z) ∧
      RowsHold (fill ((accVerifierFC (capForms Z.tag) A η₀ (AccVerifierIn.const x new π)).main.ops n) env)
        (rows ((accVerifierFC (capForms Z.tag) A η₀ (AccVerifierIn.const x new π)).main.ops n)) :=
  accVerifier_complete A H hw hmid (AccVerifierIn.const_depends x new π n)
    (fun j => capForms_depends Z.tag n j) (zval_capForms env Z.tag)
    (AccVerifierIn.const_names x new hacc.1 env) hacc

end ProtogaLattice.Exec.Circuit
