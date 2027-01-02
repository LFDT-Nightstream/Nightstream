import ProtogaLattice.Proofs.FPrime.TwoSlot.RStepPre

/-!
# The two kinds' updates fill their columns

Decision record: `paper/decisions/DR-041-refresh-certificate.md`, section 7 (variant R). The
light update has no column, and the refresh update fills its columns from a certificate that
the specification's compiled verifier accepts on Poseidon2 (`SideGadget.Fills`).

* `lightSide_fills`: the light update fills its columns.
* `refreshCoreFC_pre`, `refreshMidFC_pre`: the precondition of the refresh update without a
  check, from its two checks on values and the precondition of the rows that come last, and of
  the deployed one, from an accepted certificate that the input names.
* `kVals`, `claimVals`, `instVals`, `certVals`: a certificate's values on its columns.
* `certOf_names`: columns that hold `certVals` name the certificate.
* `certStmt`, `refreshMv`: the statement of a certificate on values, and the side state that the
  refresh update leaves.
* `refreshSide_fills`: **the refresh update fills its columns from an accepted certificate**
  whose statement passes the two checks when the update is enabled.
-/

namespace ProtogaLattice.Exec.Circuit.TwoSlotStep

open ProtogaLattice.Relations ProtogaLattice.Protocols.TwoSlot ProtogaLattice.Exec.IVC
open ProtogaLattice.Protocols.HashAccumulation

local notation "Q" => Params.v1Modulus

/-! ## The light update -/

theorem lightSide_fills (m : ℕ) (env : Env Q) (pv ev : Fin Q) (selv : Fin 13 → Fin Q)
    (pav : Fin 4 → Fin Q) :
    lightSide.Fills () m env pv ev selv pav
      (sideOf pav (sideFlag selv) (sideHacc selv) (sideExp selv)) := by
  intro p e sel pa m' E _ _ _ hsel hpa
  refine ⟨fun _ _ _ _ _ => trivial, fun _ _ => ?_⟩
  subst hsel hpa
  show (fun j => ((sideOf pa (sideFlag sel) (sideHacc sel) (sideExp sel)) j).eval E) =
    sideOf _ _ _ _
  funext j
  unfold sideOf
  split_ifs <;> rfl

/-! ## The refresh update -/

section Refresh

attribute [local instance] fact_five_lt_v1

variable {r : ℕ} [Fact (NonSquare Q r)] [Fact (TowerNonSquare Q r)]
  {m' κ' k' ν lam l₂ sp tq ρ : ℕ}
  {Z : CompiledStep (ZMod Q) (Fq4 Q r) 4 m' κ' k' ν lam l₂ sp tq ρ}

omit [Fact (NonSquare Q r)] [Fact (TowerNonSquare Q r)] in
set_option maxHeartbeats 1600000 in
set_option maxRecDepth 20000 in
/-- **The precondition of the refresh update without a check**: when `e ≠ 0` the chain digest of
the public inputs is `pa`, when `e` and the selected flag are not `0` the digest of the old
accumulator's elements is the selected accumulator digest, and `V` has its assumptions and its
precondition from every later start at every assignment that agrees below `m`. -/
theorem refreshCoreFC_pre {w κ' d m' ν : ℕ} (T : RConsts) {xs : Fin w → Fin κ' → Lin Q}
    {old new : AccInstForms d m' κ' ν} {V : FormalCircuit Q Unit} {p e : Lin Q}
    {sel : Fin 13 → Lin Q} {pa : Fin 4 → Lin Q} {m : ℕ} {env : Env Q}
    (hxs : ∀ j c, (xs j c).DependsBelow m) (hold : old.DependsBelow m)
    (hnew : new.DependsBelow m) (hVA : ∀ k, m ≤ k → V.Assumptions k) (hp : p.DependsBelow m)
    (he : e.DependsBelow m) (hsel : ∀ j, (sel j).DependsBelow m)
    (hpa : ∀ j, (pa j).DependsBelow m)
    (h1 : e.eval env = 0 ∨ chainVal T.pend T.pnone
      (List.ofFn fun j => List.ofFn fun c => (xs j c).eval env) = fun j => (pa j).eval env)
    (h2 : e.eval env * (sideFlag sel).eval env = 0 ∨
      Duplex.digestOf (Duplex.hash Duplex.v1 T.acc
        ((List.ofFn old.root ++ old.claim.enc).map (·.eval env)) 4) =
        fun j => (sideHacc sel j).eval env)
    (hV : ∀ k E, m ≤ k → (∀ i < m, E i = env i) → V.Pre k E) :
    (refreshCoreFC T xs old new V p e sel pa).Pre m env := by
  have hA := (refreshCoreFC_assume T hxs hold hnew hVA hp he hsel hpa).1
  have hfl : (sideFlag sel).DependsBelow m := hsel _
  have hha : ∀ j, (sideHacc sel j).DependsBelow m := fun j => hsel _
  unfold refreshCoreFC at hA ⊢
  have a1 := (chainFC_assume T.pend ((List.ofFn xs).map List.ofFn) (constForms T.pnone) m
    (fun j => Lin.dependsBelow_ofConst _ _) fun x hx f hf => by
      obtain ⟨y, hy, rfl⟩ := List.mem_map.mp hx
      obtain ⟨j, rfl⟩ := List.mem_ofFn.mp hy
      obtain ⟨c, rfl⟩ := List.mem_ofFn.mp hf
      exact hxs j c).2
  refine FormalCircuit.andThen_pre_of hA.1 (chainFC_noPre _ _ _ _ _) fun E₁ hs₁ hag₁ => ?_
  have e1 := chainFC_sound _ _ _ hs₁
  have hA₁ := hA.2
  have hm₁ := (chainFC T.pend (constForms T.pnone) ((List.ofFn xs).map List.ofFn)).le_next m
  clear hA hs₁
  generalize (chainFC T.pend (constForms T.pnone)
    ((List.ofFn xs).map List.ofFn)).main.output m = cd at *
  generalize (chainFC T.pend (constForms T.pnone)
    ((List.ofFn xs).map List.ofFn)).main.next m = m₁ at *
  have hcd₁ : (fun j => (cd j).eval E₁) = chainVal T.pend T.pnone
      (List.ofFn fun j => List.ofFn fun c => (xs j c).eval env) := by
    rw [e1, show (fun j => List.ofFn fun c => (xs j c).eval env) =
      fun j => List.ofFn fun c => (xs j c).eval E₁ from
        funext fun j => congrArg List.ofFn (funext fun c => (hxs j c _ _ hag₁).symm)]
    simp only [constForms, Lin.eval_ofConst, List.map_ofFn, Function.comp_def]
  have a2 := (digestFC_assume (tag := T.acc)
    (xs := List.ofFn old.root ++ old.claim.enc) (n := m₁)
    (accInst_depends (accInst_depends_mono hold hm₁))).2
  refine FormalCircuit.andThen_pre_of hA₁.1 (digestFC_noPre _ _ _ _) fun E₂ hs₂ hag₂ => ?_
  have e2 := digestFC_sound _ _ hs₂
  have hA₂ := hA₁.2
  have hm₂ := (digestFC T.acc (List.ofFn old.root ++ old.claim.enc)).le_next m₁
  have hE₂ : ∀ i < m, E₂ i = env i := agree_trans (agree_le hag₂ hm₁) hag₁
  clear hA₁ hs₂
  generalize (digestFC T.acc (List.ofFn old.root ++ old.claim.enc)).main.output m₁ = ho at *
  generalize (digestFC T.acc (List.ofFn old.root ++ old.claim.enc)).main.next m₁ = m₂ at *
  have hho₂ : (fun j => (ho j).eval E₂) = Duplex.digestOf (Duplex.hash Duplex.v1 T.acc
      ((List.ofFn old.root ++ old.claim.enc).map (·.eval env)) 4) := by
    rw [e2, List.map_congr_left fun f hf => accInst_depends hold f hf _ _ hE₂]
  refine FormalCircuit.andThen_pre_of hA₂.1 (digestFC_noPre _ _ _ _) fun E₃ _ hag₃ => ?_
  have hA₃ := hA₂.2
  have hm₃ := (digestFC T.acc (List.ofFn new.root ++ new.claim.enc)).le_next m₂
  clear hA₂
  generalize (digestFC T.acc (List.ofFn new.root ++ new.claim.enc)).main.output m₂ = hn at *
  generalize (digestFC T.acc (List.ofFn new.root ++ new.claim.enc)).main.next m₂ = m₃ at *
  refine FormalCircuit.andThen_pre_of hA₃.1 (digestFC_noPre _ _ _ _) fun E₄ _ hag₄ => ?_
  have hA₄ := hA₃.2
  have hm₄ := (digestFC T.exp (Lin.ofConst 1 :: p :: (List.ofFn (sideExp sel) ++
    (List.ofFn cd ++ (List.ofFn ho ++ List.ofFn hn))))).le_next m₃
  clear hA₃
  generalize (digestFC T.exp (Lin.ofConst 1 :: p :: (List.ofFn (sideExp sel) ++
    (List.ofFn cd ++ (List.ofFn ho ++ List.ofFn hn))))).main.output m₃ = ex at *
  generalize (digestFC T.exp (Lin.ofConst 1 :: p :: (List.ofFn (sideExp sel) ++
    (List.ofFn cd ++ (List.ofFn ho ++ List.ofFn hn))))).main.next m₃ = m₄ at *
  have hE₄₂ : ∀ i < m₂, E₄ i = E₂ i := agree_trans (agree_le hag₄ hm₃) hag₃
  have hE₄₁ : ∀ i < m₁, E₄ i = E₁ i := agree_trans (agree_le hE₄₂ hm₂) hag₂
  have hE₄ : ∀ i < m, E₄ i = env i := agree_trans (agree_le hE₄₁ hm₁) hag₁
  refine FormalCircuit.andThen_pre_of hA₄.1 (forFC_pre_rows ()
    (fun j : Fin 4 => condEqCircuit e (cd j) (pa j)) (fun _ _ => rfl) fun j _ => ?_)
    fun E₅ _ hag₅ => ?_
  · show e.eval E₄ = 0 ∨ (cd j).eval E₄ = (pa j).eval E₄
    rw [he _ _ hE₄, a1 j _ _ hE₄₁, hpa j _ _ hE₄]
    rcases h1 with h0 | h0
    · exact Or.inl h0
    · exact Or.inr ((congrFun hcd₁ j).trans (congrFun h0 j))
  have hA₅ := hA₄.2
  have hm₅ := (forFC () fun j : Fin 4 => condEqCircuit e (cd j) (pa j)).le_next m₄
  clear hA₄
  generalize (forFC () fun j : Fin 4 => condEqCircuit e (cd j) (pa j)).main.next m₄ = m₅ at *
  have h₀₅ : m ≤ m₅ := le_trans hm₁ (le_trans hm₂ (le_trans hm₃ (le_trans hm₄ hm₅)))
  have a6 := (select_assumptions (he.mono h₀₅) (hfl.mono h₀₅) (Lin.dependsBelow_zero m₅)).2
  refine FormalCircuit.andThen_pre_of hA₅.1 trivial fun E₆ hs₆ hag₆ => ?_
  have e6 : ((selectCircuit e (sideFlag sel) 0).main.output m₅).eval E₆ =
      (0 : Lin Q).eval E₆ + e.eval E₆ * ((sideFlag sel).eval E₆ - (0 : Lin Q).eval E₆) := hs₆
  have hA₆ := hA₅.2
  have hm₆ := (selectCircuit e (sideFlag sel) 0).le_next m₅
  clear hA₅ hs₆
  generalize (selectCircuit e (sideFlag sel) 0).main.output m₅ = ef at *
  generalize (selectCircuit e (sideFlag sel) 0).main.next m₅ = m₆ at *
  have hE₆₄ : ∀ i < m₄, E₆ i = E₄ i := agree_trans (agree_le hag₆ hm₅) hag₅
  have hE₆₂ : ∀ i < m₂, E₆ i = E₂ i := agree_trans (agree_le hE₆₄ (le_trans hm₃ hm₄)) hE₄₂
  have hE₆ : ∀ i < m, E₆ i = env i :=
    agree_trans (agree_le hE₆₄ (le_trans hm₁ (le_trans hm₂ (le_trans hm₃ hm₄)))) hE₄
  refine FormalCircuit.andThen_pre_of hA₆.1 (forFC_pre_rows ()
    (fun j : Fin 4 => condEqCircuit ef (ho j) (sideHacc sel j)) (fun _ _ => rfl) fun j _ => ?_)
    fun E₇ _ hag₇ => ?_
  · show ef.eval E₆ = 0 ∨ (ho j).eval E₆ = (sideHacc sel j).eval E₆
    rw [e6, Lin.eval_zero, sub_zero, zero_add, he _ _ hE₆, hfl _ _ hE₆, a2 j _ _ hE₆₂,
      hha j _ _ hE₆]
    rcases h2 with h0 | h0
    · exact Or.inl h0
    · exact Or.inr ((congrFun hho₂ j).trans (congrFun h0 j))
  have hm₇ := (forFC () fun j : Fin 4 =>
    condEqCircuit ef (ho j) (sideHacc sel j)).le_next m₆
  have h₀₇ := le_trans h₀₅ (le_trans hm₆ hm₇)
  have hE₇ : ∀ i < m, E₇ i = env i :=
    agree_trans (agree_le hag₇ (le_trans h₀₅ hm₆)) hE₆
  exact hV _ _ h₀₇ hE₇

/-- **The precondition of the refresh update**: when `e ≠ 0` the chain digest of the
certificate's public inputs is `pa`, when `e` and the selected flag are not `0` the digest of
the certificate's old accumulator is the selected accumulator digest, and the compiled verifier
at the tag `τ` of the bit `p` (`kindTag`) accepts the certificate that the input names. -/
theorem refreshMidFC_pre (T : RConsts) (A : AccArities Z) {η₀ : Fq4 Q r} (H : AccFits Z η₀)
    (hold : 0 < l₂) {I : AccVerifierIn Z} {p e : Lin Q} {sel : Fin 13 → Lin Q}
    {pa : Fin 4 → Lin Q} {m : ℕ} {env : Env Q} (hI : I.DependsBelow m) (hp : p.DependsBelow m)
    (he : e.DependsBelow m) (hsel : ∀ j, (sel j).DependsBelow m)
    (hpa : ∀ j, (pa j).DependsBelow m)
    (h1 : e.eval env = 0 ∨ chainVal T.pend T.pnone
      (List.ofFn fun j => List.ofFn fun c => (I.xs j c).eval env) = fun j => (pa j).eval env)
    (h2 : e.eval env * (sideFlag sel).eval env = 0 ∨
      Duplex.digestOf (Duplex.hash Duplex.v1 T.acc
        ((Z.encAcc ((I.olds ⟨0, hold⟩).read env)).map ofZ) 4) =
        fun j => (sideHacc sel j).eval env)
    {τ : Fin 4 → ZMod Q} (hτ : kindTag Z.tag (p.eval env) = τ)
    (hacc : (Z.withTag τ).AcceptsOn (Duplex.poseidonZ Q) ((I.onTag τ).statement env)
      ((I.onTag τ).newInst env) ((I.onTag τ).proof env)) :
    (refreshMidFC T A η₀ hold I p e sel pa).Pre m env :=
  refreshCoreFC_pre T hI.xs (hI.olds ⟨0, hold⟩) hI.new
    (fun _ hk => accVerifierFC_assume A η₀ H.bits (hI.mono hk)
      fun j => kindCap_depends Z.tag (hp.mono hk) j) hp he hsel hpa h1
    (by rw [accInst_map_eval H.coords]; exact h2)
    fun _ E hk hE => accVerifierFC_pre_onTag A H (hI.mono hk)
      (fun j => kindCap_depends Z.tag (hp.mono hk) j) τ
      ((zval_kindCap Z.tag p E).trans (by rw [hp E env hE]; exact hτ))
      ((hI.onTag τ).accepts hE hacc)

/-! ## A certificate's values on its columns -/

omit [Fact (NonSquare Q r)] [Fact (TowerNonSquare Q r)] in
/-- The four coordinates of an element of `K`. -/
def kVals (k : Fq4 Q r) : Fin 4 → Fin Q :=
  ![k.lo.re, k.lo.im, k.hi.re, k.hi.im]

omit [Fact (NonSquare Q r)] [Fact (TowerNonSquare Q r)] in
theorem kOfVec_eval {f : Fin 4 → Lin Q} {k : Fq4 Q r} {env : Env Q}
    (h : (fun i => (f i).eval env) = kVals k) : ((kOfVec f).eval env : Fq4 Q r) = k := by
  have h0 : (f 0).eval env = k.lo.re := congrFun h 0
  have h1 : (f 1).eval env = k.lo.im := congrFun h 1
  have h2 : (f 2).eval env = k.hi.re := congrFun h 2
  have h3 : (f 3).eval env = k.hi.im := congrFun h 3
  simp only [kOfVec, KLin.eval, ELin.eval, h0, h1, h2, h3]

omit [Fact (NonSquare Q r)] [Fact (TowerNonSquare Q r)] in
/-- A claim's values on its columns. -/
def claimVals {m κ ν : ℕ} (c : Claim (Fq4 Q r) m κ ν) :
    (Fin ν → Fin 4 → Fin Q) × (Fin 4 → Fin Q) × (Fin m → Fin 4 → Fin Q) ×
      (Fin κ → Fin 4 → Fin Q) × (Fin 4 → Fin Q) :=
  (fun i => kVals (c.α i), kVals c.μ, fun i => kVals (c.τ i), fun i => kVals (c.x i), kVals c.η)

omit [Fact (NonSquare Q r)] [Fact (TowerNonSquare Q r)] in
/-- An accumulator instance's values on its columns. -/
def instVals {d m κ ν : ℕ} (a : AccInstance (Fin d → ZMod Q) (Fq4 Q r) m κ ν) :
    (Fin d → Fin Q) × (Fin ν → Fin 4 → Fin Q) × (Fin 4 → Fin Q) × (Fin m → Fin 4 → Fin Q) ×
      (Fin κ → Fin 4 → Fin Q) × (Fin 4 → Fin Q) :=
  (fun i => ofZ (a.root i), claimVals a.claim)

omit [Fact (NonSquare Q r)] [Fact (TowerNonSquare Q r)] in
theorem claimOf_read {m κ ν : ℕ}
    (c : (Fin ν → Fin 4 → Lin Q) × (Fin 4 → Lin Q) × (Fin m → Fin 4 → Lin Q) ×
      (Fin κ → Fin 4 → Lin Q) × (Fin 4 → Lin Q)) (v : Claim (Fq4 Q r) m κ ν) (env : Env Q)
    (h : (claimRaw m κ ν).eval c env = claimVals v) : (claimOf c).read env = v := by
  obtain ⟨α, μ, τ, x, η⟩ := v
  have h1 : (fun i j => (c.1 i j).eval env) = fun i => kVals (α i) := congrArg (·.1) h
  have h2 : (fun j => (c.2.1 j).eval env) = kVals μ := congrArg (·.2.1) h
  have h3 : (fun i j => (c.2.2.1 i j).eval env) = fun i => kVals (τ i) := congrArg (·.2.2.1) h
  have h4 : (fun i j => (c.2.2.2.1 i j).eval env) = fun i => kVals (x i) :=
    congrArg (·.2.2.2.1) h
  have h5 : (fun j => (c.2.2.2.2 j).eval env) = kVals η := congrArg (·.2.2.2.2) h
  have e1 : (fun i => ((kOfVec (c.1 i)).eval env : Fq4 Q r)) = α :=
    funext fun i => kOfVec_eval (congrFun h1 i)
  have e3 : (fun i => ((kOfVec (c.2.2.1 i)).eval env : Fq4 Q r)) = τ :=
    funext fun i => kOfVec_eval (congrFun h3 i)
  have e4 : (fun i => ((kOfVec (c.2.2.2.1 i)).eval env : Fq4 Q r)) = x :=
    funext fun i => kOfVec_eval (congrFun h4 i)
  show (⟨fun i => (kOfVec (c.1 i)).eval env, (kOfVec c.2.1).eval env,
    fun i => (kOfVec (c.2.2.1 i)).eval env, fun i => (kOfVec (c.2.2.2.1 i)).eval env,
    (kOfVec c.2.2.2.2).eval env⟩ : Claim (Fq4 Q r) m κ ν) = _
  rw [e1, e3, e4, kOfVec_eval h2, kOfVec_eval h5]

omit [Fact (NonSquare Q r)] [Fact (TowerNonSquare Q r)] in
theorem instOf_read {d m κ ν : ℕ}
    (a : (Fin d → Lin Q) × (Fin ν → Fin 4 → Lin Q) × (Fin 4 → Lin Q) × (Fin m → Fin 4 → Lin Q) ×
      (Fin κ → Fin 4 → Lin Q) × (Fin 4 → Lin Q))
    (v : AccInstance (Fin d → ZMod Q) (Fq4 Q r) m κ ν) (env : Env Q)
    (h : (instRaw d m κ ν).eval a env = instVals v) : (instOf a).read env = v := by
  obtain ⟨root, claim⟩ := v
  have h1 : (fun i => (a.1 i).eval env) = fun i => ofZ (root i) := congrArg (·.1) h
  have h2 : (claimRaw m κ ν).eval a.2 env = claimVals claim := congrArg (·.2) h
  have e1 : (fun i => (a.1 i).zval env) = root :=
    funext fun i => (congrArg toZ (congrFun h1 i)).trans (toZ_ofZ _)
  show (⟨fun i => (a.1 i).zval env, (claimOf a.2).read env⟩ :
    AccInstance (Fin d → ZMod Q) (Fq4 Q r) m κ ν) = _
  rw [e1, claimOf_read a.2 claim env h2]

omit [Fact (NonSquare Q r)] [Fact (TowerNonSquare Q r)] in
theorem map_ofFn_zval {a d h : ℕ} (L : List (Fin a → Fin d → ZMod Q)) (hL : L.length = h)
    (kids : Fin h → Fin a → Fin d → Lin Q) (env : Env Q)
    (hk : ∀ l i c, (kids l i c).eval env = ofZ ((L.getD l fun _ _ => 0) i c)) :
    (List.ofFn kids).map (fun k' i c => (k' i c).zval env) = L := by
  subst hL
  refine List.ext_getElem (by simp) fun n h₁ h₂ => ?_
  simp only [List.getElem_map, List.getElem_ofFn]
  funext i c
  rw [Lin.zval, hk, toZ_ofZ, List.getD_eq_getElem _ _ h₂]

/-- **A certificate's values on its columns**, in the order of `certRaw`: the statement, the
new accumulator's instance and the proof, with the children at each level of the proof's
paths. -/
def certVals (x : Z.Statement) (new : AccInstance Z.acc.Digest (Fq4 Q r) m' κ' ν)
    (π : Z.Proof) :=
  ((fun (j : Fin Z.fresh.width) (c : Fin κ') => ofZ (x.xs j c)),
    (fun (i : Fin Z.fresh.digest) => ofZ (x.freshRoot i)),
    (fun (i : Fin l₂) => instVals (x.olds i)), instVals new,
    (fun (j : Fin Z.fresh.width) => kVals (π.μs j)),
    (fun (j : Fin lam) (d : Fin (Z.step.roundDegree + 1)) => kVals (π.first j d)),
    kVals π.ν₀, (fun (j : Fin ν) (d : Fin 3) => kVals (π.second j d)),
    (fun (j : Fin tq) (i : Fin Z.fresh.width) => ofZ ((π.freshOpen j).1 i)),
    (fun (j : Fin tq) (l : Fin Z.freshHeight) (a : Fin Z.fresh.arity)
      (d : Fin Z.fresh.digest) =>
        ofZ ((((π.freshOpen j).2.map Prod.snd).getD l fun _ _ => 0) a d)),
    (fun (j : Fin tq) (i : Fin l₂) (c : Fin Z.acc.width) => ofZ ((π.oldOpen j i).1 c)),
    (fun (j : Fin tq) (i : Fin l₂) (l : Fin Z.accHeight) (a : Fin Z.acc.arity)
      (d : Fin Z.acc.digest) =>
        ofZ ((((π.oldOpen j i).2.map Prod.snd).getD l fun _ _ => 0) a d)))

set_option maxHeartbeats 800000 in
/-- **Columns that hold a certificate's values name it**: the statement, the new accumulator's
instance and the parts of a shaped proof. -/
theorem certOf_names {c : ℕ} {env : Env Q} {x : Z.Statement}
    {new : AccInstance Z.acc.Digest (Fq4 Q r) m' κ' ν} {π : Z.Proof}
    (hπ : CompiledStep.Proof.Shaped Z π)
    (h : ∀ j < (certRaw Z).width, env (c + j) = (certRaw Z).coord (certVals x new π) j) :
    (certOf Z c).Names env x new π := by
  have hv := (certRaw Z).eval_forms (certVals x new π) c env h
  have h1 : (fun j c' => ((certOf Z c).xs j c').eval env) = fun j c' => ofZ (x.xs j c') :=
    congrArg (·.1) hv
  have h2 : (fun i => ((certOf Z c).freshRoot i).eval env) = fun i => ofZ (x.freshRoot i) :=
    congrArg (·.2.1) hv
  have h3 : (fun i => (instRaw Z.acc.digest m' κ' ν).eval (((certRaw Z).forms c).2.2.1 i) env) =
      fun i => instVals (x.olds i) := congrArg (·.2.2.1) hv
  have h4 : (instRaw Z.acc.digest m' κ' ν).eval ((certRaw Z).forms c).2.2.2.1 env =
      instVals new := congrArg (·.2.2.2.1) hv
  have h5 : (fun j i => (((certRaw Z).forms c).2.2.2.2.1 j i).eval env) =
      fun j => kVals (π.μs j) := congrArg (·.2.2.2.2.1) hv
  have h6 : (fun j d i => (((certRaw Z).forms c).2.2.2.2.2.1 j d i).eval env) =
      fun j d => kVals (π.first j d) := congrArg (·.2.2.2.2.2.1) hv
  have h7 : (fun i => (((certRaw Z).forms c).2.2.2.2.2.2.1 i).eval env) = kVals π.ν₀ :=
    congrArg (·.2.2.2.2.2.2.1) hv
  have h8 : (fun j d i => (((certRaw Z).forms c).2.2.2.2.2.2.2.1 j d i).eval env) =
      fun j d => kVals (π.second j d) := congrArg (·.2.2.2.2.2.2.2.1) hv
  have h9 : (fun j i => ((certOf Z c).freshLeaf j i).eval env) =
      fun j i => ofZ ((π.freshOpen j).1 i) := congrArg (·.2.2.2.2.2.2.2.2.1) hv
  have h10 : (fun j l a d => ((certOf Z c).freshKids j l a d).eval env) =
      fun j (l : Fin Z.freshHeight) a d =>
        ofZ ((((π.freshOpen j).2.map Prod.snd).getD l fun _ _ => 0) a d) :=
    congrArg (·.2.2.2.2.2.2.2.2.2.1) hv
  have h11 : (fun j i c' => ((certOf Z c).oldLeaf j i c').eval env) =
      fun j i c' => ofZ ((π.oldOpen j i).1 c') := congrArg (·.2.2.2.2.2.2.2.2.2.2.1) hv
  have h12 : (fun j i l a d => ((certOf Z c).oldKids j i l a d).eval env) =
      fun j i (l : Fin Z.accHeight) a d =>
        ofZ ((((π.oldOpen j i).2.map Prod.snd).getD l fun _ _ => 0) a d) :=
    congrArg (·.2.2.2.2.2.2.2.2.2.2.2) hv
  exact
    { statement := by
        have hA : (fun j c' => ((certOf Z c).xs j c').zval env) = x.xs :=
          funext fun j => funext fun c' =>
            (congrArg toZ (congrFun (congrFun h1 j) c')).trans (toZ_ofZ _)
        have hB : (fun i => ((certOf Z c).freshRoot i).zval env) = x.freshRoot :=
          funext fun i => (congrArg toZ (congrFun h2 i)).trans (toZ_ofZ _)
        have hC : (fun i => (((certOf Z c).olds i).read env :
            AccInstance (Fin Z.acc.digest → ZMod Q) (Fq4 Q r) m' κ' ν)) = x.olds :=
          funext fun i => instOf_read _ _ env (congrFun h3 i)
        unfold AccVerifierIn.statement
        rw [hA, hB, hC]
      newInst := instOf_read _ _ env h4
      μs := fun j => kOfVec_eval (congrFun h5 j)
      first := fun j d => kOfVec_eval (congrFun (congrFun h6 j) d)
      ν₀ := kOfVec_eval h7
      second := fun j d => kOfVec_eval (congrFun (congrFun h8 j) d)
      freshLeaf := fun j i => (congrArg toZ (congrFun (congrFun h9 j) i)).trans (toZ_ofZ _)
      freshKids := fun j => map_ofFn_zval _ (by rw [List.length_map]; exact hπ.1 j) _ env
        fun l a d => congrFun (congrFun (congrFun (congrFun h10 j) l) a) d
      oldLeaf := fun j i c' =>
        (congrArg toZ (congrFun (congrFun (congrFun h11 j) i) c')).trans (toZ_ofZ _)
      oldKids := fun j i => map_ofFn_zval _ (by rw [List.length_map]; exact hπ.2 j i) _ env
        fun l a d => congrFun (congrFun (congrFun (congrFun (congrFun h12 j) i) l) a) d }

/-! ## The refresh update fills its columns -/

/-- **The statement of a certificate, on values**: the chain digest of its public inputs and the
digests of its first old and its new accumulator. -/
def certStmt (T : RConsts) (hold : 0 < l₂) (x : Z.Statement)
    (new : AccInstance Z.acc.Digest (Fq4 Q r) m' κ' ν) : RStmt Q :=
  ⟨chainVal T.pend T.pnone (List.ofFn fun j => List.ofFn fun c => ofZ (x.xs j c)),
    Duplex.digestOf (Duplex.hash Duplex.v1 T.acc ((Z.encAcc (x.olds ⟨0, hold⟩)).map ofZ) 4),
    Duplex.digestOf (Duplex.hash Duplex.v1 T.acc ((Z.encAcc new).map ofZ) 4)⟩

/-- The side state that the refresh update leaves, for the bit `pv`, the selected side state
`selv` and the statement `St`: the empty pending digest, the accumulator digest `St.new` and the
export digest with `St` appended. -/
def refreshMv (T : RConsts) (pv : Fin Q) (selv : Fin 13 → Fin Q) (St : RStmt Q) :
    Fin 13 → Fin Q :=
  sideOf T.pnone 1 St.new (Duplex.digestOf (Duplex.hash Duplex.v1 T.exp
    (1 :: pv :: (List.ofFn (sideExp selv) ++
      (List.ofFn St.pend ++ (List.ofFn St.old ++ List.ofFn St.new)))) 4))

/-- **The refresh update fills its columns from an accepted certificate**: with the
certificate's values on its columns, a certificate that the specification's compiled verifier
accepts on Poseidon2 at the tag `τ` of the bit `pv` (`kindTag`), and a statement that passes the
update's two checks when `ev ≠ 0`, the update has its precondition and leaves `refreshMv` of the
certificate's statement. -/
theorem refreshSide_fills (T : RConsts) (A : AccArities Z) {η₀ : Fq4 Q r} (H : AccFits Z η₀)
    (hold : 0 < l₂) {c m : ℕ} {env : Env Q} (hc : c + (certRaw Z).width ≤ m)
    {pv ev : Fin Q} {τ : Fin 4 → ZMod Q} (hτ : kindTag Z.tag pv = τ)
    {x : (Z.withTag τ).Statement} {new : AccInstance Z.acc.Digest (Fq4 Q r) m' κ' ν}
    {π : (Z.withTag τ).Proof}
    (hacc : (Z.withTag τ).AcceptsOn (Duplex.poseidonZ Q) x new π)
    (hcol : ∀ j < (certRaw Z).width,
      env (c + j) = (certRaw (Z.withTag τ)).coord (certVals x new π) j)
    {selv : Fin 13 → Fin Q} {pav : Fin 4 → Fin Q}
    (h1 : ev = 0 ∨ (certStmt T hold x new).pend = pav)
    (h2 : ev * sideFlag selv = 0 ∨ (certStmt T hold x new).old = sideHacc selv) :
    (refreshSide T A η₀ hold H.bits).Fills (certOf Z c) m env pv ev selv pav
      (refreshMv T pv selv (certStmt T hold x new)) := by
  intro p e sel pa n E hE hp he hsel hpa
  subst hp he hsel hpa
  have hN : ((certOf Z c).onTag τ).Names E x new π :=
    certOf_names (Z := Z.withTag τ) hacc.1 fun j (hj : j < (certRaw Z).width) =>
      (hE _ (by omega)).trans (hcol j hj)
  have hacc' : (Z.withTag τ).AcceptsOn (Duplex.poseidonZ Q) (((certOf Z c).onTag τ).statement E)
      (((certOf Z c).onTag τ).newInst E) (((certOf Z c).onTag τ).proof E) := by
    rw [hN.statement, hN.newInst, hN.proof_eq hacc]
    exact hacc
  have hxs : (fun j => List.ofFn fun c' => ((certOf Z c).xs j c').eval E) =
      fun j => List.ofFn fun c' => ofZ (x.xs j c') :=
    funext fun j => congrArg List.ofFn (funext fun c' => by
      rw [← hN.statement]
      exact (ofZ_toZ _).symm)
  have hrd : (((certOf Z c).olds ⟨0, hold⟩).read E :
      AccInstance (Fin Z.acc.digest → ZMod Q) (Fq4 Q r) m' κ' ν) = x.olds ⟨0, hold⟩ :=
    congrArg (fun s : (Z.withTag τ).Statement => s.olds ⟨0, hold⟩) hN.statement
  have hnw : ((certOf Z c).new.read E :
      AccInstance (Fin Z.acc.digest → ZMod Q) (Fq4 Q r) m' κ' ν) = new := hN.newInst
  refine ⟨fun hn hpD heD hselD hpaD => ?_, fun _ hspec => ?_⟩
  · exact refreshMidFC_pre T A H hold ((certOf_depends Z c).mono (le_trans hc hn)) hpD heD hselD
      hpaD (by rw [hxs]; exact h1) (by rw [hrd]; exact h2) hτ hacc'
  · obtain ⟨hpend, hold', hnew, ⟨ex, hout, hex⟩, -, -, -⟩ :=
      refreshMidFC_sound T A H hold (certOf Z c) p e sel pa hspec
    rw [hxs] at hpend
    rw [hrd] at hold'
    rw [hnw] at hnew
    rw [hpend, hold', hnew] at hex
    show (fun j => (((refreshMidFC T A η₀ hold (certOf Z c) p e sel pa).main.output n).1 j).eval
      E) = _
    rw [hout]
    funext j
    unfold refreshMv sideOf
    split_ifs
    · exact Lin.eval_ofConst _ _
    · exact Lin.eval_ofConst _ _
    · exact congrFun hnew _
    · exact congrFun hex _

end Refresh

end ProtogaLattice.Exec.Circuit.TwoSlotStep
