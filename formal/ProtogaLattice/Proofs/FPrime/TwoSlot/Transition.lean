import ProtogaLattice.Implementation.FPrime.TwoSlot.Transition
import ProtogaLattice.Proofs.FPrime.Transition
import ProtogaLattice.Proofs.IVC.Scheme.TwoSlot
import ProtogaLattice.Proofs.Transcript.Encoding.SpongeOutput

/-!
# Soundness and completeness of the two-slot step circuit over a fold verifier

* `stepFC_sound`: its rows give the two-slot `Transition` on the inputs' values with any witness
  `ω` that is valid at `z_i` and whose step is the input `z_{i+1}`, with `h_i` and `x` as its
  public states and `i + 1 < q`: what `LaneTwoSlotIVC.StepSound` asks of a layout's reading.
* `stepFC_assumptions`, `stepFC_pre`: inputs that depend on earlier columns, hold a bit for the
  kind that ran last and, at `i ≠ 0`, a depth and a proof that the fold verifier accepts, with the
  public states `h_i` and `x`, fill to an assignment on which every row holds: what
  `LaneTwoSlotIVC.StepComplete` asks of a layout's writing.
-/

namespace ProtogaLattice.Exec.Circuit.TwoSlotStep

open ProtogaLattice.Relations ProtogaLattice.Protocols.TwoSlot ProtogaLattice.Exec.IVC

local notation "Q" => Params.v1Modulus

/-! ## Kinds, slots and field elements -/

theorem kindElem_light : LaneTwoSlotIVC.kindElem (q := Q) .light = 0 :=
  rfl

theorem kindElem_refresh : LaneTwoSlotIVC.kindElem (q := Q) .refresh = 1 :=
  Fin.ext (by rw [LaneTwoSlotIVC.kindElem, Fin.val_ofNat, val_one_Q]; rfl)

theorem kindOf_zero : kindOf 0 = .light :=
  ite_eq_left rfl

theorem kindOf_one : kindOf 1 = .refresh :=
  ite_eq_right one_ne_zero_Q

theorem kindElem_kindOf {a : Fin Q} (h : a = 0 ∨ a = 1) :
    LaneTwoSlotIVC.kindElem (kindOf a) = a := by
  rcases h with rfl | rfl
  · rw [kindOf_zero, kindElem_light]
  · rw [kindOf_one, kindElem_refresh]

theorem kindOf_kindElem (k : CircuitKind) : kindOf (LaneTwoSlotIVC.kindElem k) = k := by
  cases k
  · rw [kindElem_light, kindOf_zero]
  · rw [kindElem_refresh, kindOf_one]

theorem kindElem_bit (k : CircuitKind) :
    LaneTwoSlotIVC.kindElem (q := Q) k = 0 ∨ LaneTwoSlotIVC.kindElem (q := Q) k = 1 := by
  cases k
  · exact Or.inl kindElem_light
  · exact Or.inr kindElem_refresh

theorem arrange_get {α : Type} (k : CircuitKind) (a b : α) : (arrange k a b).get k = a := by
  cases k <;> rfl

theorem arrange_replace {α : Type} (k : CircuitKind) (a b c : α) :
    (arrange k a b).replace k c = arrange k c b := by
  cases k <;> rfl

/-- A fold of `kind` at the selected depth `d` advances the schedule to `kind` with the selected
slot's depth after it, and replaces the selected slot. -/
theorem running_next {α : Type} (k kind : CircuitKind) (d d' cap : ℕ) (A A' B : α)
    (hk : (if d < cap then CircuitKind.light else CircuitKind.refresh) = kind) :
    (⟨⟨k, arrange k d d'⟩, arrange k A A'⟩ : Running α).next cap B =
      ⟨⟨kind, arrange k (nextDepth kind d) d'⟩, arrange k B A'⟩ := by
  subst hk
  cases k <;> by_cases h : d < cap <;>
    simp [Running.next, Schedule.advance, Schedule.kind, Schedule.activeDepth, arrange, Slots.get,
      Slots.replace, nextDepth, h]

theorem ofNat_val (a : Fin Q) : Fin.ofNat Q a.val = a :=
  Fin.ext (by rw [Fin.val_ofNat, Nat.mod_eq_of_lt a.isLt])

theorem succ_lt_of_ne {a : Fin Q} (h : a + 1 ≠ 0) : a.val + 1 < Q := by
  by_contra hlt
  have ha := a.isLt
  refine h ?_
  rw [← ofNat_val_succ a, show a.val + 1 = Q by omega]
  exact Fin.ext (by rw [Fin.val_ofNat, Nat.mod_self]; rfl)

theorem succ_ne_of_lt {a : Fin Q} (h : a.val + 1 < Q) : a + 1 ≠ 0 := by
  intro h0
  have hv := congrArg Fin.val h0
  rw [← ofNat_val_succ a, Fin.val_ofNat, Nat.mod_eq_of_lt h] at hv
  exact absurd hv (Nat.succ_ne_zero _)

/-- The forms that read a list of four elements one at a time hold the list. -/
theorem map_ofFn_getD (L : List (Lin Q)) (env : Env Q) {D : List (Fin Q)}
    (hD : L.map (·.eval env) = D) (hlen : D.length = 4) :
    (List.ofFn fun j : Fin 4 => L.getD j 0).map (·.eval env) = D := by
  refine List.ext_getElem (by rw [List.length_map, List.length_ofFn, hlen]) fun i h₁ h₂ => ?_
  rw [List.getElem_map, List.getElem_ofFn, ← getD_map_eval, hD, List.getD_eq_getElem _ _ h₂]

theorem ofFn_getD (D : List (Fin Q)) (hlen : D.length = 4) :
    (List.ofFn fun j : Fin 4 => D.getD j 0) = D := by
  refine List.ext_getElem (by rw [List.length_ofFn, hlen]) fun i h₁ h₂ => ?_
  rw [List.getElem_ofFn, List.getD_eq_getElem _ _ h₂]

variable {r : ℕ} [Fact (NonSquare Q r)] {N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t : ℕ} [NeZero N]

omit [Fact (NonSquare Q r)] [NeZero N] in
theorem length_laneAccDigest (params : List ℕ)
    (a : LaneAccC (RqC Q N) (Fq2 Q r) κ ℓ₀ ℓ₁ s ℓ₂ t N) :
    (laneAccDigest r params a).length = 4 :=
  length_hash _ _ _ _

variable (X : LaneTwoSlotIVC Q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t)

omit [Fact (NonSquare Q r)] [NeZero N] in
/-- On DR-008's sponge, the elements of the scheme's accumulator digest are `laneAccDigest`. -/
theorem digest_elems (hX : X.sponge = Duplex.v1) (a : X.shape.Acc) :
    Duplex.elemsOfBytes (X.digest a) = laneAccDigest r X.params a := by
  show Duplex.elemsOfBytes (Duplex.bytesOfElems (Duplex.hash X.sponge _
    (Duplex.elemsOfBytes (laneAccBytes a)) 4)) = _
  rw [hX, laneAccBytes_eq, elemsOfBytes_bytesOfElems modulus_le_pow64,
    elemsOfBytes_bytesOfElems modulus_le_pow64]
  rfl

/-! ## Selections -/

theorem pickFC_sound {n : ℕ} (p : Lin Q) (x y : Fin n → Lin Q) {m : ℕ} {env : Env Q}
    (h : (pickFC p x y).Spec m env) (j : Fin n) :
    ((pickFC p x y).main.output m j).eval env =
      (x j).eval env + p.eval env * ((y j).eval env - (x j).eval env) :=
  forFC_sound 0 _ (·.eval env)
    (fun j => (x j).eval env + p.eval env * ((y j).eval env - (x j).eval env))
    (fun _ _ hs => hs) h j

theorem select_assumptions {b x y : Lin Q} {m : ℕ} (hb : b.DependsBelow m)
    (hx : x.DependsBelow m) (hy : y.DependsBelow m) :
    (selectCircuit b x y).Assumptions m ∧
      ((selectCircuit b x y).main.output m).DependsBelow ((selectCircuit b x y).main.next m) :=
  ⟨⟨hb, hx, hy⟩, Lin.dependsBelow_var (Nat.lt_succ_self m)⟩

theorem pickFC_assumptions {n : ℕ} {p : Lin Q} {x y : Fin n → Lin Q} {m : ℕ}
    (hp : p.DependsBelow m) (hx : ∀ j, (x j).DependsBelow m) (hy : ∀ j, (y j).DependsBelow m) :
    (pickFC p x y).Assumptions m ∧
      ∀ j, ((pickFC p x y).main.output m j).DependsBelow ((pickFC p x y).main.next m) :=
  forFC_assumptions 0 _ (fun a m => Lin.DependsBelow a m) (fun _ _ _ h hm => h.mono hm)
    Lin.dependsBelow_zero fun j _ hm =>
      select_assumptions (hp.mono hm) ((hy j).mono hm) ((hx j).mono hm)

theorem pickFC_noPre {n : ℕ} (p : Lin Q) (x y : Fin n → Lin Q) : (pickFC p x y).NoPre :=
  forFC_noPre 0 _ fun _ _ _ => trivial

/-! ## The state hash -/

theorem stateForms_depends {zw : ℕ} {keys : Slots (Fin 4 → Lin Q)} {i : Lin Q}
    {z0 z : Fin zw → Lin Q} {digs : Slots (Fin 4 → Lin Q)} {prev : Lin Q} {depths : Slots (Lin Q)}
    {n : ℕ} (hkeys : ∀ k j, (keys.get k j).DependsBelow n) (hi : i.DependsBelow n)
    (hz0 : ∀ j, (z0 j).DependsBelow n) (hz : ∀ j, (z j).DependsBelow n)
    (hdigs : ∀ k j, (digs.get k j).DependsBelow n) (hprev : prev.DependsBelow n)
    (hdepths : ∀ k, (depths.get k).DependsBelow n) :
    ∀ f ∈ stateForms keys i z0 z digs prev depths, f.DependsBelow n := by
  intro f hf
  simp only [stateForms, List.mem_append, List.mem_ofFn, List.mem_cons, List.not_mem_nil,
    or_false] at hf
  rcases hf with ((((((⟨j, rfl⟩ | ⟨j, rfl⟩) | rfl) | ⟨j, rfl⟩) | ⟨j, rfl⟩) | ⟨j, rfl⟩) |
    ⟨j, rfl⟩) | rfl | rfl | rfl
  · exact hkeys .light j
  · exact hkeys .refresh j
  · exact hi
  · exact hz0 j
  · exact hz j
  · exact hdigs .light j
  · exact hdigs .refresh j
  · exact hprev
  · exact hdepths .light
  · exact hdepths .refresh

omit [Fact (NonSquare Q r)] [NeZero N] in
/-- The state hash's rows: with `p` the bit of the slot `kp`, `prev` the element of the kind `k'`,
the iteration and the depths as numbers' elements, and the digests' forms holding the digests of
`A` and `A'`, its result is `X.stateHash` of the running instance with `A` and the depth `n` in
the slot `kp`. -/
theorem stateHashFC_sound (hX : X.sponge = Duplex.v1) (keys : Slots (Fin 4 → Lin Q)) (i : Lin Q)
    (z0 z : Fin X.zw → Lin Q) (p d d' : Lin Q) (dig dig' : Fin 4 → Lin Q) (prev : Lin Q) {m : ℕ}
    {env : Env Q} (h : (stateHashFC X keys i z0 z p d d' dig dig' prev).Spec m env)
    (kp k' : CircuitKind) (it n n' : ℕ) (A A' : X.shape.Acc)
    (hp : p.eval env = LaneTwoSlotIVC.kindElem kp)
    (hprev : prev.eval env = LaneTwoSlotIVC.kindElem k') (hi : i.eval env = Fin.ofNat Q it)
    (hd : d.eval env = Fin.ofNat Q n) (hd' : d'.eval env = Fin.ofNat Q n')
    (hg : (List.ofFn dig).map (·.eval env) = laneAccDigest r X.params A)
    (hg' : (List.ofFn dig').map (·.eval env) = laneAccDigest r X.params A') :
    (fun j : Fin X.w =>
        (((stateHashFC X keys i z0 z p d d' dig dig' prev).main.output m).getD j 0).eval env) =
      X.stateHash ⟨⟨fun j => (keys.light j).eval env, fun j => (keys.refresh j).eval env⟩, it,
        fun j => (z0 j).eval env, fun j => (z j).eval env,
        ⟨⟨k', arrange kp n n'⟩, arrange kp A A'⟩⟩ := by
  unfold stateHashFC at h ⊢
  obtain ⟨h1, h2, h3, h4, h5⟩ := h
  have hgl := pickFC_sound p dig dig' h1
  simp only [FormalCircuit.andThen_output]
  clear h1
  generalize (pickFC p dig dig').main.output m = gl at *
  generalize (pickFC p dig dig').main.next m = m₁ at *
  have hgr := pickFC_sound p dig' dig h2
  clear h2
  generalize (pickFC p dig' dig).main.output m₁ = gr at *
  generalize (pickFC p dig' dig).main.next m₁ = m₂ at *
  have hdl : ((selectCircuit p d' d).main.output m₂).eval env =
      d.eval env + p.eval env * (d'.eval env - d.eval env) := h3
  clear h3
  generalize (selectCircuit p d' d).main.output m₂ = dl at *
  generalize (selectCircuit p d' d).main.next m₂ = m₃ at *
  have hdr : ((selectCircuit p d d').main.output m₃).eval env =
      d'.eval env + p.eval env * (d.eval env - d'.eval env) := h4
  clear h4
  generalize (selectCircuit p d d').main.output m₃ = dr at *
  generalize (selectCircuit p d d').main.next m₃ = m₄ at *
  have hh := hashFC_sound _ _ _ _ env h5
  rw [List.map_ofFn] at hg hg'
  have hGL : (List.ofFn fun j => (gl j).eval env) =
      Duplex.elemsOfBytes (X.digest (arrange kp A A').light) := by
    rw [digest_elems X hX]
    cases kp
    · show _ = laneAccDigest r X.params A
      rw [← hg]
      refine congrArg List.ofFn (funext fun j => ?_)
      rw [hgl, hp, kindElem_light, zero_mul, add_zero]
      rfl
    · show _ = laneAccDigest r X.params A'
      rw [← hg']
      refine congrArg List.ofFn (funext fun j => ?_)
      rw [hgl, hp, kindElem_refresh, one_mul, add_sub_cancel]
      rfl
  have hGR : (List.ofFn fun j => (gr j).eval env) =
      Duplex.elemsOfBytes (X.digest (arrange kp A A').refresh) := by
    rw [digest_elems X hX]
    cases kp
    · show _ = laneAccDigest r X.params A'
      rw [← hg']
      refine congrArg List.ofFn (funext fun j => ?_)
      rw [hgr, hp, kindElem_light, zero_mul, add_zero]
      rfl
    · show _ = laneAccDigest r X.params A
      rw [← hg]
      refine congrArg List.ofFn (funext fun j => ?_)
      rw [hgr, hp, kindElem_refresh, one_mul, add_sub_cancel]
      rfl
  have hDL : dl.eval env = Fin.ofNat Q (arrange kp n n').light := by
    rw [hdl, hp]
    cases kp
    · rw [kindElem_light, zero_mul, add_zero, hd]
      rfl
    · rw [kindElem_refresh, one_mul, add_sub_cancel, hd']
      rfl
  have hDR : dr.eval env = Fin.ofNat Q (arrange kp n n').refresh := by
    rw [hdr, hp]
    cases kp
    · rw [kindElem_light, zero_mul, add_zero, hd']
      rfl
    · rw [kindElem_refresh, one_mul, add_sub_cancel, hd]
      rfl
  funext j
  rw [← getD_map_eval, hh]
  show _ = (Duplex.hash X.sponge X.stateTag (X.stateElems _) X.w).getD j.val 0
  rw [hX]
  congr 2
  simp only [stateForms, LaneTwoSlotIVC.stateElems, List.map_append, List.map_ofFn, List.map_cons,
    List.map_nil, Function.comp_def, hi, hprev, hDL, hDR, hGL, hGR]

omit [Fact (NonSquare Q r)] [NeZero N] in
theorem stateHashFC_assumptions {keys : Slots (Fin 4 → Lin Q)} {i : Lin Q}
    {z0 z : Fin X.zw → Lin Q} {p d d' : Lin Q} {dig dig' : Fin 4 → Lin Q} {prev : Lin Q} {m : ℕ}
    (hkeys : ∀ k j, (keys.get k j).DependsBelow m) (hi : i.DependsBelow m)
    (hz0 : ∀ j, (z0 j).DependsBelow m) (hz : ∀ j, (z j).DependsBelow m) (hp : p.DependsBelow m)
    (hd : d.DependsBelow m) (hd' : d'.DependsBelow m) (hdig : ∀ j, (dig j).DependsBelow m)
    (hdig' : ∀ j, (dig' j).DependsBelow m) (hprev : prev.DependsBelow m) :
    (stateHashFC X keys i z0 z p d d' dig dig' prev).Assumptions m ∧
      ∀ f ∈ (stateHashFC X keys i z0 z p d d' dig dig' prev).main.output m,
        f.DependsBelow ((stateHashFC X keys i z0 z p d d' dig dig' prev).main.next m) := by
  unfold stateHashFC
  refine FormalCircuit.andThen_assume (D₁ := fun (g : Fin 4 → Lin Q) k => ∀ j, (g j).DependsBelow k)
    (D₂ := fun (o : List (Lin Q)) k => ∀ f ∈ o, f.DependsBelow k)
    (pickFC_assumptions hp hdig hdig') fun gl m₁ hm₁ hgl => ?_
  refine FormalCircuit.andThen_assume
    (D₁ := fun (g : Fin 4 → Lin Q) k => (∀ j, (g j).DependsBelow k) ∧ m₁ ≤ k)
    (D₂ := fun (o : List (Lin Q)) k => ∀ f ∈ o, f.DependsBelow k)
    ⟨(pickFC_assumptions (hp.mono hm₁) (fun j => (hdig' j).mono hm₁)
      fun j => (hdig j).mono hm₁).1, (pickFC_assumptions (hp.mono hm₁)
      (fun j => (hdig' j).mono hm₁) fun j => (hdig j).mono hm₁).2,
      FormalCircuit.le_next _ _⟩ fun gr m₂ _ hgr => ?_
  obtain ⟨hgr, hm₂⟩ := hgr
  have h₂ : m ≤ m₂ := le_trans hm₁ hm₂
  refine FormalCircuit.andThen_assume (D₁ := fun (f : Lin Q) k => f.DependsBelow k ∧ m₂ ≤ k)
    (D₂ := fun (o : List (Lin Q)) k => ∀ f ∈ o, f.DependsBelow k)
    ⟨(select_assumptions (hp.mono h₂) (hd'.mono h₂) (hd.mono h₂)).1,
      (select_assumptions (hp.mono h₂) (hd'.mono h₂) (hd.mono h₂)).2,
      FormalCircuit.le_next _ _⟩ fun dl m₃ _ hdl => ?_
  obtain ⟨hdl, hm₃⟩ := hdl
  have h₃ : m ≤ m₃ := le_trans h₂ hm₃
  refine FormalCircuit.andThen_assume (D₁ := fun (f : Lin Q) k => f.DependsBelow k ∧ m₃ ≤ k)
    (D₂ := fun (o : List (Lin Q)) k => ∀ f ∈ o, f.DependsBelow k)
    ⟨(select_assumptions (hp.mono h₃) (hd.mono h₃) (hd'.mono h₃)).1,
      (select_assumptions (hp.mono h₃) (hd.mono h₃) (hd'.mono h₃)).2,
      FormalCircuit.le_next _ _⟩ fun dr m₄ _ hdr => ?_
  obtain ⟨hdr, hm₄⟩ := hdr
  have h₄ : m ≤ m₄ := le_trans h₃ hm₄
  have hsf := stateForms_depends (digs := ⟨gl, gr⟩) (depths := ⟨dl, dr⟩)
    (fun k j => (hkeys k j).mono h₄) (hi.mono h₄) (fun j => (hz0 j).mono h₄)
    (fun j => (hz j).mono h₄)
    (fun k j => by
      cases k
      · exact (hgl j).mono (le_trans hm₂ (le_trans hm₃ hm₄))
      · exact (hgr j).mono (le_trans hm₃ hm₄))
    (hprev.mono h₄)
    (fun k => by
      cases k
      · exact hdl.mono hm₄
      · exact hdr)
  exact ⟨hashFC_assumptions _ _ _ m₄ hsf, hashFC_depends _ _ _ m₄ hsf⟩

omit [Fact (NonSquare Q r)] [NeZero N] in
theorem stateHashFC_noPre (keys : Slots (Fin 4 → Lin Q)) (i : Lin Q) (z0 z : Fin X.zw → Lin Q)
    (p d d' : Lin Q) (dig dig' : Fin 4 → Lin Q) (prev : Lin Q) :
    (stateHashFC X keys i z0 z p d d' dig dig' prev).NoPre := by
  unfold stateHashFC
  refine FormalCircuit.andThen_noPre (pickFC_noPre _ _ _) fun _ => ?_
  refine FormalCircuit.andThen_noPre (pickFC_noPre _ _ _) fun _ => ?_
  refine FormalCircuit.andThen_noPre (fun _ _ => trivial) fun _ => ?_
  refine FormalCircuit.andThen_noPre (fun _ _ => trivial) fun _ => ?_
  exact fun n env => hashFC_pre _ _ _ n env

/-! ## The guards -/

variable {X} {kind : CircuitKind} {G : FoldGadget X kind}

theorem StepIn.DependsBelow.mono {inp : In G} {m m' : ℕ} (h : inp.DependsBelow m)
    (hm : m ≤ m') : inp.DependsBelow m' :=
  ⟨fun k j => (h.1 k j).mono hm, h.2.1.mono hm, fun j => (h.2.2.1 j).mono hm,
    fun j => (h.2.2.2.1 j).mono hm, fun j => (h.2.2.2.2.1 j).mono hm, h.2.2.2.2.2.1.mono hm,
    h.2.2.2.2.2.2.1.mono hm, h.2.2.2.2.2.2.2.1.mono hm, h.2.2.2.2.2.2.2.2.1.mono hm,
    h.2.2.2.2.2.2.2.2.2.1.mono hm, fun i => (h.2.2.2.2.2.2.2.2.2.2.1 i).mono hm,
    fun j => (h.2.2.2.2.2.2.2.2.2.2.2.1 j).mono hm,
    G.slot.mono _ _ _ h.2.2.2.2.2.2.2.2.2.2.2.2.1 hm,
    fun j => (h.2.2.2.2.2.2.2.2.2.2.2.2.2.1 j).mono hm,
    fun j => (h.2.2.2.2.2.2.2.2.2.2.2.2.2.2 j).mono hm⟩

/-- The statement the fold verifier checks, at the inputs' values. -/
def StepIn.statement (inp : In G) (env : Env Q) : LaneStatement Q r N κ ℓ₀ ℓ₁ s ℓ₂ t X.w :=
  X.statement (inp.keyVals env) (kindOf (inp.prev.eval env)) (inp.depth.eval env).val
    (laneAccEval r inp.acc env) (fun i => (inp.cm i).eval env, fun j => (inp.xu j).eval env)

/-- The scheme's fold of the circuit's kind, at the inputs' values. -/
def StepIn.folded (inp : In G) (env : Env Q) : Option X.shape.Acc :=
  X.folds.apply (inp.keyVals env) (kindOf (inp.prev.eval env)) (inp.depth.eval env).val
    (laneAccEval r inp.acc env) (fun i => (inp.cm i).eval env, fun j => (inp.xu j).eval env)
    (G.bytes (G.slot.eval inp.π env))

/-- The fold verifier on values accepts exactly when the scheme's fold does. -/
theorem StepIn.run_folded (inp : In G) (env : Env Q) (out : X.shape.Acc) :
    G.run (kindOf (inp.prev.eval env)) (inp.statement env) (G.slot.eval inp.π env) = some out ↔
      inp.folded env = some out :=
  G.run_folds _ _ _ _ _ _ _

/-- The inputs' values depend only on the columns below the inputs' end. -/
theorem StepIn.agree {inp : In G} {m : ℕ} (h : inp.DependsBelow m) {E env : Env Q}
    (hag : ∀ i < m, E i = env i) :
    inp.keyVals E = inp.keyVals env ∧ inp.running E = inp.running env ∧
      inp.prior E = inp.prior env ∧ inp.statement E = inp.statement env ∧
      inp.folded E = inp.folded env ∧ (∀ a, inp.runningNext E a = inp.runningNext env a) := by
  obtain ⟨hk, hit, hz0, hzi, -, hp, hd, hi, ha, hr, hcm, hxu, hπ, -, -⟩ := h
  have e₁ : inp.keyVals E = inp.keyVals env := by
    simp only [StepIn.keyVals,
      show ∀ j, (inp.keys.light j).eval E = (inp.keys.light j).eval env from
        fun j => hk .light j _ _ hag,
      show ∀ j, (inp.keys.refresh j).eval E = (inp.keys.refresh j).eval env from
        fun j => hk .refresh j _ _ hag]
  have e₂ : inp.running E = inp.running env := by
    simp only [StepIn.running, hp _ _ hag, hd _ _ hag, hi _ _ hag, laneAccEval_agree r ha hag,
      laneAccEval_agree r hr hag]
  refine ⟨e₁, e₂, ?_, ?_, ?_, fun a => ?_⟩
  · simp only [StepIn.prior, e₁, e₂, hit _ _ hag, fun j => hz0 j _ _ hag, fun j => hzi j _ _ hag]
  · simp only [StepIn.statement, e₁, hd _ _ hag, laneAccEval_agree r ha hag,
      fun i => rLin_eval_agree (hcm i) hag, fun j => hxu j _ _ hag]
    rw [hp _ _ hag]
  · simp only [StepIn.folded, e₁, hp _ _ hag, hd _ _ hag, laneAccEval_agree r ha hag,
      fun i => rLin_eval_agree (hcm i) hag, fun j => hxu j _ _ hag, G.eval_agree hπ hag]
  · simp only [StepIn.runningNext, e₂, hit _ _ hag]

/-- The key the fold verifier takes is the key of the kind that ran last. -/
theorem StepIn.keyVals_get (inp : In G) (env : Env Q)
    (hbit : inp.prev.eval env = 0 ∨ inp.prev.eval env = 1) (j : Fin 4) :
    (inp.keys.light j).eval env + inp.prev.eval env *
        ((inp.keys.refresh j).eval env - (inp.keys.light j).eval env) =
      (inp.keyVals env).get (kindOf (inp.prev.eval env)) j := by
  rcases hbit with h | h
  · rw [h, zero_mul, add_zero, kindOf_zero]
    rfl
  · rw [h, one_mul, add_sub_cancel, kindOf_one]
    rfl

/-- The statement's forms with the selected key hold the statement at the inputs' values. -/
theorem StepIn.stmt_eval (inp : In G) (key : Fin 4 → Lin Q) (env : Env Q)
    (hkey : ∀ j, (key j).eval env = (inp.keyVals env).get (kindOf (inp.prev.eval env)) j) :
    (inp.stmt key).eval r env = inp.statement env := by
  have hk : (fun j => (key j).eval env) = (inp.keyVals env).get (kindOf (inp.prev.eval env)) :=
    funext hkey
  show (⟨Duplex.bytesOfElems (List.ofFn fun j => (key j).eval env), _, _, _, _⟩ :
    LaneStatement Q r N κ ℓ₀ ℓ₁ s ℓ₂ t X.w) = _
  rw [hk]
  rfl

variable (G)

variable (X)

/-- The guards' rows: the result is the zero test of `i`, `i + 1 < q`, `prev` is a bit, and for
`i ≠ 0` the schedule selects the circuit's kind at the selected depth. -/
theorem guardsFC_sound (inp : In G) {m : ℕ} {env : Env Q} (h : (guardsFC X G inp).Spec m env) :
    ((guardsFC X G inp).main.output m).eval env = (if inp.iter.eval env = 0 then 1 else 0) ∧
      (inp.iter.eval env).val + 1 < Q ∧ (inp.prev.eval env = 0 ∨ inp.prev.eval env = 1) ∧
      (inp.iter.eval env ≠ 0 → G.Depth (inp.depth.eval env).val) := by
  unfold guardsFC at h ⊢
  obtain ⟨h1, h2, h3, h4⟩ := h
  have hz : ((isZeroCircuit inp.iter).main.output m).eval env =
      if inp.iter.eval env = 0 then 1 else 0 := h1
  simp only [FormalCircuit.andThen_output, FormalCircuit.mapOut_output]
  clear h1
  generalize (isZeroCircuit inp.iter).main.output m = zf at *
  have hne : (inp.iter + Lin.ofConst 1).eval env ≠ 0 := h2
  rw [Lin.eval_add, Lin.eval_ofConst] at hne
  refine ⟨hz, succ_lt_of_ne hne, h3, fun hi0 => G.guard_sound _ _ _ _ h4 ?_⟩
  rw [Lin.eval_sub, Lin.eval_ofConst, hz, ite_eq_right hi0, sub_zero]

theorem guardsFC_assumptions {inp : In G} {m : ℕ} (h : inp.DependsBelow m) :
    (guardsFC X G inp).Assumptions m ∧
      ((guardsFC X G inp).main.output m).DependsBelow ((guardsFC X G inp).main.next m) := by
  have hit := h.2.1
  have hz1 : ((isZeroCircuit inp.iter).main.output m).DependsBelow
      ((isZeroCircuit inp.iter).main.next m) :=
    Lin.dependsBelow_var (show m + 1 < m + 2 by omega)
  unfold guardsFC
  refine ⟨⟨hit, (hit.add (Lin.dependsBelow_ofConst 1 _)).mono (by le_nexts),
    Row.bit_dependsBelow (h.2.2.2.2.2.1.mono (by le_nexts)),
    G.guard_assumptions (((Lin.dependsBelow_ofConst 1 _).sub hz1).mono (by le_nexts))
      (h.2.2.2.2.2.2.1.mono (by le_nexts))⟩, ?_⟩
  simp only [FormalCircuit.andThen_output, FormalCircuit.andThen_next, FormalCircuit.mapOut_output,
    FormalCircuit.mapOut_next]
  exact hz1.mono (by le_nexts)

/-- The guards' precondition holds when `i + 1 < q`, `prev` is a bit, and for `i ≠ 0` the schedule
selects the circuit's kind at the selected depth. -/
theorem guardsFC_pre {inp : In G} {m : ℕ} (h : inp.DependsBelow m) (env : Env Q)
    (hsucc : (inp.iter.eval env).val + 1 < Q)
    (hbit : inp.prev.eval env = 0 ∨ inp.prev.eval env = 1)
    (hdepth : inp.iter.eval env ≠ 0 → G.Depth (inp.depth.eval env).val) :
    (guardsFC X G inp).Pre m env := by
  have hA := (guardsFC_assumptions X G h).1
  have hit := h.2.1
  have hpD := h.2.2.2.2.2.1
  have hdD := h.2.2.2.2.2.2.1
  unfold guardsFC at hA ⊢
  refine FormalCircuit.andThen_pre_of hA.1 trivial fun E₁ hs₁ hag₁ => ?_
  have hz₁ : ((isZeroCircuit inp.iter).main.output m).eval E₁ =
      if inp.iter.eval env = 0 then 1 else 0 := by
    rw [← hit _ _ hag₁]
    exact hs₁
  have hzD : ((isZeroCircuit inp.iter).main.output m).DependsBelow
      ((isZeroCircuit inp.iter).main.next m) :=
    Lin.dependsBelow_var (show m + 1 < m + 2 by omega)
  have hA₁ := hA.2
  have hm₁ := (isZeroCircuit inp.iter).le_next m
  clear hA hs₁
  generalize (isZeroCircuit inp.iter).main.output m = zf at *
  generalize (isZeroCircuit inp.iter).main.next m = m₁ at *
  refine FormalCircuit.andThen_pre_of hA₁.1 ?_ fun E₂ _ hag₂ => ?_
  · show (inp.iter + Lin.ofConst 1).eval E₁ ≠ 0
    rw [Lin.eval_add, Lin.eval_ofConst, hit _ _ hag₁]
    exact succ_ne_of_lt hsucc
  have hE₂ : ∀ j < m, E₂ j = env j := agree_trans (agree_le hag₂ hm₁) hag₁
  have hA₂ := hA₁.2
  have hm₂ := (nonZeroCircuit (inp.iter + Lin.ofConst 1)).le_next m₁
  clear hA₁
  generalize (nonZeroCircuit (inp.iter + Lin.ofConst 1)).main.next m₁ = m₂ at *
  refine FormalCircuit.andThen_pre_of hA₂.1 ?_ fun E₃ _ hag₃ => ?_
  · show inp.prev.eval E₂ = 0 ∨ inp.prev.eval E₂ = 1
    rw [hpD _ _ hE₂]
    exact hbit
  have hm₃ := (bitCircuit inp.prev).le_next m₂
  have hE₃ : ∀ j < m, E₃ j = env j :=
    agree_trans (agree_le hag₃ (le_trans hm₁ hm₂)) hE₂
  have hz₃ : zf.eval E₃ = if inp.iter.eval env = 0 then 1 else 0 :=
    ((hzD _ _ (agree_le hag₃ hm₂)).trans (hzD _ _ hag₂)).trans hz₁
  refine G.guard_pre ((Lin.dependsBelow_ofConst 1 _).sub (hzD.mono (le_trans hm₂ hm₃)))
    (hdD.mono (le_trans hm₁ (le_trans hm₂ hm₃))) E₃ ?_
  rw [Lin.eval_sub, Lin.eval_ofConst, hz₃, hdD _ _ hE₃]
  by_cases hi0 : inp.iter.eval env = 0
  · exact Or.inl (by rw [ite_eq_left hi0, sub_self])
  · exact Or.inr ⟨by rw [ite_eq_right hi0, sub_zero], hdepth hi0⟩

/-! ## The fold -/

theorem StepIn.stmt_depends {inp : In G} {key : Fin 4 → Lin Q} {m : ℕ} (h : inp.DependsBelow m)
    (hkey : ∀ j, (key j).DependsBelow m) : (inp.stmt key).DependsBelow m :=
  ⟨hkey, h.2.2.2.2.2.2.1, h.2.2.2.2.2.2.2.2.1, h.2.2.2.2.2.2.2.2.2.2.1,
    h.2.2.2.2.2.2.2.2.2.2.2.1⟩

/-- The fold's rows, for a bit `prev`: the digests' forms hold both slots' digests; when `zf = 1`,
`U' = laneInitAcc`; when `zf = 0` and the schedule selects the circuit's kind at the selected
depth, the scheme's fold accepts with output `U'`. -/
theorem foldFC_sound (inp : In G) (zf : Lin Q) {m : ℕ} {env : Env Q}
    (h : (foldFC X G inp zf).Spec m env)
    (hbit : inp.prev.eval env = 0 ∨ inp.prev.eval env = 1) :
    ((foldFC X G inp zf).main.output m).1.map (·.eval env) =
        laneAccDigest r X.params (laneAccEval r inp.acc env) ∧
      ((foldFC X G inp zf).main.output m).2.1.map (·.eval env) =
        laneAccDigest r X.params (laneAccEval r inp.rest env) ∧
      (zf.eval env = 1 →
        laneAccEval r ((foldFC X G inp zf).main.output m).2.2 env = laneInitAcc) ∧
      (zf.eval env = 0 → G.Depth (inp.depth.eval env).val →
        inp.folded env = some (laneAccEval r ((foldFC X G inp zf).main.output m).2.2 env)) := by
  unfold foldFC at h ⊢
  obtain ⟨h1, h2, h3, h4, h5⟩ := h
  have hkey := fun j => (pickFC_sound _ _ _ h1 j).trans (inp.keyVals_get env hbit j)
  simp only [FormalCircuit.andThen_output, FormalCircuit.mapOut_output]
  clear h1
  generalize (pickFC inp.prev inp.keys.light inp.keys.refresh).main.output m = key at *
  generalize (pickFC inp.prev inp.keys.light inp.keys.refresh).main.next m = m₁ at *
  have hdig := laneAccDigestFC_sound X.params r inp.acc m₁ env h2
  clear h2
  generalize (laneAccDigestFC X.params inp.acc).main.output m₁ = dig at *
  generalize (laneAccDigestFC X.params inp.acc).main.next m₁ = m₂ at *
  have hdig' := laneAccDigestFC_sound X.params r inp.rest m₂ env h3
  clear h3
  generalize (laneAccDigestFC X.params inp.rest).main.output m₂ = dig' at *
  generalize (laneAccDigestFC X.params inp.rest).main.next m₂ = m₃ at *
  have hU' := laneAccScaleFC_sound (r := r) _ _ h5
  refine ⟨hdig, hdig', fun h1 => ?_, fun h0 hD => ?_⟩
  · rw [hU', Lin.eval_sub, Lin.eval_ofConst, h1, sub_self, laneAccScale_zero]
  · have he1 : (Lin.ofConst 1 - zf).eval env = 1 := by
      rw [Lin.eval_sub, Lin.eval_ofConst, h0, sub_zero]
    have hv := G.sound (kindOf (inp.prev.eval env)) _ _ _ _ _ _ h4 hdig
      (by rw [he1]; exact one_ne_zero_Q) hD
    rw [inp.stmt_eval key env hkey] at hv
    rw [hU', he1, laneAccScale_one]
    exact (inp.run_folded env _).mp hv

theorem foldFC_assumptions {inp : In G} {zf : Lin Q} {m : ℕ} (h : inp.DependsBelow m)
    (hzf : zf.DependsBelow m) :
    (foldFC X G inp zf).Assumptions m ∧
      (∀ f ∈ ((foldFC X G inp zf).main.output m).1,
        f.DependsBelow ((foldFC X G inp zf).main.next m)) ∧
      (∀ f ∈ ((foldFC X G inp zf).main.output m).2.1,
        f.DependsBelow ((foldFC X G inp zf).main.next m)) ∧
      LaneAccDepends ((foldFC X G inp zf).main.output m).2.2
        ((foldFC X G inp zf).main.next m) := by
  have he : ∀ n, m ≤ n → (Lin.ofConst 1 - zf).DependsBelow n :=
    fun n hn => (Lin.dependsBelow_ofConst _ _).sub (hzf.mono hn)
  have hk := h.1
  have hp := h.2.2.2.2.2.1
  have ha := h.2.2.2.2.2.2.2.2.1
  have hr := h.2.2.2.2.2.2.2.2.2.1
  have hπ := h.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨hkA, hkD⟩ := (pickFC_assumptions hp (hk .light) (hk .refresh) :
    (pickFC inp.prev inp.keys.light inp.keys.refresh).Assumptions m ∧
      ∀ j, ((pickFC inp.prev inp.keys.light inp.keys.refresh).main.output m j).DependsBelow
        ((pickFC inp.prev inp.keys.light inp.keys.refresh).main.next m))
  have hm₁ := (pickFC inp.prev inp.keys.light inp.keys.refresh).le_next m
  obtain ⟨hdA, hdD⟩ := laneAccDigestFC_assumptions X.params (LaneAccDepends.mono ha hm₁)
  have hm₂ := le_trans hm₁ ((laneAccDigestFC X.params inp.acc).le_next _)
  obtain ⟨hdA', hdD'⟩ := laneAccDigestFC_assumptions X.params (LaneAccDepends.mono hr hm₂)
  have hm₃ := le_trans hm₂ ((laneAccDigestFC X.params inp.rest).le_next _)
  obtain ⟨hvA, hvD⟩ := G.assumptions
    (StepIn.stmt_depends X G (h.mono hm₃) fun j => (hkD j).mono (by le_nexts))
    (lists_depends_mono hdD (by le_nexts)) (G.slot.mono _ _ _ hπ hm₃) (he _ hm₃)
  obtain ⟨hsA, hsD⟩ := laneAccScaleFC_assumptions (he _ (le_trans hm₃ (FormalCircuit.le_next _ _)))
    hvD
  unfold foldFC
  refine ⟨⟨hkA, hdA, hdA', hvA, hsA⟩, ?_, ?_, ?_⟩
  · simp only [FormalCircuit.andThen_output, FormalCircuit.andThen_next,
      FormalCircuit.mapOut_output, FormalCircuit.mapOut_next]
    exact lists_depends_mono hdD (by le_nexts)
  · simp only [FormalCircuit.andThen_output, FormalCircuit.andThen_next,
      FormalCircuit.mapOut_output, FormalCircuit.mapOut_next]
    exact lists_depends_mono hdD' (by le_nexts)
  · simp only [FormalCircuit.andThen_output, FormalCircuit.andThen_next,
      FormalCircuit.mapOut_output, FormalCircuit.mapOut_next]
    exact hsD

/-- The fold's precondition holds, for a bit `prev`, when `zf = 1` or the scheme's fold
accepts. -/
theorem foldFC_pre {inp : In G} {zf : Lin Q} {m : ℕ} (hinp : inp.DependsBelow m)
    (hzfD : zf.DependsBelow m) (env : Env Q)
    (hbit : inp.prev.eval env = 0 ∨ inp.prev.eval env = 1)
    (hcase : zf.eval env = 1 ∨ ∃ o, inp.folded env = some o) :
    (foldFC X G inp zf).Pre m env := by
  have hA := (foldFC_assumptions X G hinp hzfD).1
  have hk := hinp.1
  have hp := hinp.2.2.2.2.2.1
  have ha := hinp.2.2.2.2.2.2.2.2.1
  have hπ := hinp.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨-, hkD⟩ := (pickFC_assumptions hp (hk .light) (hk .refresh) :
    (pickFC inp.prev inp.keys.light inp.keys.refresh).Assumptions m ∧
      ∀ j, ((pickFC inp.prev inp.keys.light inp.keys.refresh).main.output m j).DependsBelow
        ((pickFC inp.prev inp.keys.light inp.keys.refresh).main.next m))
  have hm₁ := (pickFC inp.prev inp.keys.light inp.keys.refresh).le_next m
  obtain ⟨-, hdD⟩ := laneAccDigestFC_assumptions X.params (LaneAccDepends.mono ha hm₁)
  unfold foldFC at hA ⊢
  refine FormalCircuit.andThen_pre_of hA.1 (pickFC_noPre _ _ _ m env) fun E₁ hs₁ hag₁ => ?_
  have hbit₁ : inp.prev.eval E₁ = 0 ∨ inp.prev.eval E₁ = 1 := by
    rw [hp _ _ hag₁]
    exact hbit
  have hkey₁ := fun j => (pickFC_sound _ _ _ hs₁ j).trans (inp.keyVals_get E₁ hbit₁ j)
  have hA₁ := hA.2
  clear hA hs₁
  generalize (pickFC inp.prev inp.keys.light inp.keys.refresh).main.output m = key at *
  generalize (pickFC inp.prev inp.keys.light inp.keys.refresh).main.next m = m₁ at *
  refine FormalCircuit.andThen_pre_of hA₁.1 (laneAccDigestFC_noPre X.params _ m₁ E₁)
    fun E₂ hs₂ hag₂ => ?_
  have hdig₂ := laneAccDigestFC_sound X.params r inp.acc m₁ E₂ hs₂
  have hA₂ := hA₁.2
  have hm₂ := (laneAccDigestFC X.params inp.acc).le_next m₁
  clear hA₁ hs₂
  generalize (laneAccDigestFC X.params inp.acc).main.output m₁ = dig at *
  generalize (laneAccDigestFC X.params inp.acc).main.next m₁ = m₂ at *
  refine FormalCircuit.andThen_pre_of hA₂.1 (laneAccDigestFC_noPre X.params _ m₂ E₂)
    fun E₃ _ hag₃ => ?_
  have hA₃ := hA₂.2
  have hm₃ := (laneAccDigestFC X.params inp.rest).le_next m₂
  clear hA₂
  generalize (laneAccDigestFC X.params inp.rest).main.output m₂ = dig' at *
  generalize (laneAccDigestFC X.params inp.rest).main.next m₂ = m₃ at *
  have hE₃₁ : ∀ i < m₁, E₃ i = E₁ i := agree_trans (agree_le hag₃ hm₂) hag₂
  have hE₃ : ∀ i < m, E₃ i = env i := agree_trans (agree_le hE₃₁ hm₁) hag₁
  have hinp₃ := hinp.mono (le_trans hm₁ (le_trans hm₂ hm₃))
  have hagr := StepIn.agree hinp hE₃
  have hagr₁ := StepIn.agree hinp hag₁
  have hkey₃ : ∀ j, (key j).eval E₃ = (inp.keyVals E₃).get (kindOf (inp.prev.eval E₃)) j := by
    intro j
    rw [hkD j _ _ hE₃₁, hkey₁ j, hagr.1, hagr₁.1, hp _ _ hE₃, hp _ _ hag₁]
  have hdig₃ : dig.map (·.eval E₃) = laneAccDigest r X.params (laneAccEval r inp.acc E₃) := by
    rw [laneAccEval_agree r (LaneAccDepends.mono ha (le_trans hm₁ hm₂)) hag₃, ← hdig₂]
    exact List.map_congr_left fun f hf => hdD f hf _ _ hag₃
  refine FormalCircuit.andThen_pre_of hA₃.1 (G.pre (kindOf (inp.prev.eval E₃))
    (StepIn.stmt_depends X G hinp₃ fun j => (hkD j).mono (le_trans hm₂ hm₃))
    (lists_depends_mono hdD hm₃) (G.slot.mono _ _ _ hπ (le_trans hm₁ (le_trans hm₂ hm₃)))
    ((Lin.dependsBelow_ofConst _ _).sub (hzfD.mono (le_trans hm₁ (le_trans hm₂ hm₃)))) E₃ hdig₃ ?_)
    fun E₄ _ _ => ?_
  · rw [Lin.eval_sub, Lin.eval_ofConst, hzfD _ _ hE₃, inp.stmt_eval key E₃ hkey₃]
    rcases hcase with h1 | ⟨o, ho⟩
    · exact Or.inl (by rw [h1, sub_self])
    · exact Or.inr ⟨o, (inp.run_folded E₃ o).mpr (by rw [hagr.2.2.2.2.1]; exact ho)⟩
  · exact laneAccScaleFC_noPre _ _ _ _

/-! ## The state hashes -/

variable {X} {G} in
/-- The state the step leaves, hashed to `x`: the keys, `i + 1`, `z_0`, `z_{i+1}` and the running
instance after the step. -/
def StepIn.next (inp : In G) (env : Env Q) (acc : X.shape.Acc) :
    Protocols.IVC.HashInput X.types :=
  ⟨inp.keyVals env, (inp.iter.eval env).val + 1, fun j => (inp.z0 j).eval env,
    fun j => (inp.zNext j).eval env, inp.runningNext env acc⟩

/-- The two state hashes' rows, for a bit `prev`, `zf` the zero test of `i`, the
digests' forms holding both slots' digests, `U' = laneInitAcc` at `i = 0` and, at `i ≠ 0`, the
schedule selecting the circuit's kind at the selected depth: the results are `h_i` and the hash
of the state the step leaves. -/
theorem hashCoreFC_sound (hX : X.sponge = Duplex.v1) (inp : In G) (zf : Lin Q)
    (dig dig' : List (Lin Q)) (U' : LaneAccC (RLin Q N) (ELin Q) κ ℓ₀ ℓ₁ s ℓ₂ t N) {m : ℕ}
    {env : Env Q} (h : (hashCoreFC X G inp zf dig dig' U').Spec m env)
    (hbit : inp.prev.eval env = 0 ∨ inp.prev.eval env = 1)
    (hzf : zf.eval env = if inp.iter.eval env = 0 then 1 else 0)
    (hdig : dig.map (·.eval env) = laneAccDigest r X.params (laneAccEval r inp.acc env))
    (hdig' : dig'.map (·.eval env) = laneAccDigest r X.params (laneAccEval r inp.rest env))
    (hinit : inp.iter.eval env = 0 → laneAccEval r U' env = laneInitAcc)
    (hdepth : inp.iter.eval env ≠ 0 → G.Depth (inp.depth.eval env).val) :
    (fun j : Fin X.w =>
        (((hashCoreFC X G inp zf dig dig' U').main.output m).1.getD j 0).eval env) =
        X.stateHash (inp.prior env) ∧
      (fun j : Fin X.w =>
        (((hashCoreFC X G inp zf dig dig' U').main.output m).2.getD j 0).eval env) =
        X.stateHash (inp.next env (laneAccEval r U' env)) := by
  unfold hashCoreFC at h ⊢
  obtain ⟨h1, h2, h3, h4, h5, h6⟩ := h
  have hp := (kindElem_kindOf hbit).symm
  have hHi := stateHashFC_sound X hX _ _ _ _ _ _ _ _ _ _ h1 (kindOf (inp.prev.eval env))
    (kindOf (inp.prev.eval env)) (inp.iter.eval env).val (inp.depth.eval env).val
    (inp.idle.eval env).val (laneAccEval r inp.acc env) (laneAccEval r inp.rest env) hp hp
    (ofNat_val _).symm (ofNat_val _).symm (ofNat_val _).symm
    (map_ofFn_getD dig env hdig (length_laneAccDigest _ _))
    (map_ofFn_getD dig' env hdig' (length_laneAccDigest _ _))
  have hn := laneAccDigestFC_sound X.params r U' _ env h2
  have hn' := fun j => pickFC_sound _ _ _ h3 j
  have hdn : _ = _ := h4
  have hdn' : _ = _ := h5
  have hit : (inp.iter + Lin.ofConst 1).eval env = Fin.ofNat Q ((inp.iter.eval env).val + 1) := by
    rw [Lin.eval_add, Lin.eval_ofConst, ofNat_val_succ]
  simp only [FormalCircuit.andThen_output, FormalCircuit.mapOut_output]
  refine ⟨hHi, ?_⟩
  by_cases hi0 : inp.iter.eval env = 0
  · have he : (Lin.ofConst 1 - zf).eval env = 0 := by
      rw [Lin.eval_sub, Lin.eval_ofConst, hzf, ite_eq_left hi0, sub_self]
    have hrn : inp.runningNext env (laneAccEval r U' env) =
        ⟨base, ⟨laneInitAcc, laneInitAcc⟩⟩ := by
      unfold StepIn.runningNext
      rw [ite_eq_left hi0]
    rw [stateHashFC_sound X hX _ _ _ _ _ _ _ _ _ _ h6 (kindOf (inp.prev.eval env)) .light
      ((inp.iter.eval env).val + 1) 0 0 laneInitAcc laneInitAcc hp
      (by rw [Lin.eval_smul, he, mul_zero]; rfl) hit
      (hdn.trans (by rw [he, zero_mul, add_zero, Lin.eval_zero]; rfl))
      (hdn'.trans (by rw [he, zero_mul, add_zero, Lin.eval_zero]; rfl))
      (map_ofFn_getD _ env (hn.trans (by rw [hinit hi0])) (length_laneAccDigest _ _))
      (by
        rw [List.map_ofFn, ← ofFn_getD (laneAccDigest r X.params laneInitAcc)
          (length_laneAccDigest _ _)]
        refine congrArg List.ofFn (funext fun j => ?_)
        show (_ : Lin Q).eval env = _
        rw [hn' j, he, zero_mul, add_zero]
        exact Lin.eval_ofConst _ _)]
    unfold StepIn.next
    rw [hrn]
    cases kindOf (inp.prev.eval env) <;> rfl
  · have he : (Lin.ofConst 1 - zf).eval env = 1 := by
      rw [Lin.eval_sub, Lin.eval_ofConst, hzf, ite_eq_right hi0, sub_zero]
    have hrn : inp.runningNext env (laneAccEval r U' env) =
        ⟨⟨kind, arrange (kindOf (inp.prev.eval env))
            (nextDepth kind (inp.depth.eval env).val) (inp.idle.eval env).val⟩,
          arrange (kindOf (inp.prev.eval env)) (laneAccEval r U' env)
            (laneAccEval r inp.rest env)⟩ := by
      unfold StepIn.runningNext
      rw [ite_eq_right hi0]
      exact running_next _ _ _ _ _ _ _ _ ((G.depth_iff _).mp (hdepth hi0)).2
    rw [stateHashFC_sound X hX _ _ _ _ _ _ _ _ _ _ h6 (kindOf (inp.prev.eval env)) kind
      ((inp.iter.eval env).val + 1) (nextDepth kind (inp.depth.eval env).val)
      (inp.idle.eval env).val (laneAccEval r U' env) (laneAccEval r inp.rest env) hp
      (by rw [Lin.eval_smul, he, mul_one]) hit
      (hdn.trans (by rw [he, one_mul, Lin.eval_zero, sub_zero, zero_add,
        G.next_eval _ env (hdepth hi0)]))
      (hdn'.trans (by rw [he, one_mul, Lin.eval_zero, sub_zero, zero_add, ofNat_val]))
      (map_ofFn_getD _ env hn (length_laneAccDigest _ _))
      (by
        rw [← map_ofFn_getD dig' env hdig' (length_laneAccDigest _ _), List.map_ofFn,
          List.map_ofFn]
        refine congrArg List.ofFn (funext fun j => ?_)
        show (_ : Lin Q).eval env = (dig'.getD j 0).eval env
        rw [hn' j, he, one_mul, add_sub_cancel])]
    unfold StepIn.next
    rw [hrn]
    rfl

set_option maxRecDepth 20000 in
theorem hashCoreFC_assumptions {inp : In G} {zf : Lin Q} {dig dig' : List (Lin Q)}
    {U' : LaneAccC (RLin Q N) (ELin Q) κ ℓ₀ ℓ₁ s ℓ₂ t N} {m : ℕ} (h : inp.DependsBelow m)
    (hzf : zf.DependsBelow m) (hdig : ∀ f ∈ dig, f.DependsBelow m)
    (hdig' : ∀ f ∈ dig', f.DependsBelow m) (hU' : LaneAccDepends U' m) :
    (hashCoreFC X G inp zf dig dig' U').Assumptions m ∧
      (∀ f ∈ ((hashCoreFC X G inp zf dig dig' U').main.output m).1,
        f.DependsBelow ((hashCoreFC X G inp zf dig dig' U').main.next m)) ∧
      ∀ f ∈ ((hashCoreFC X G inp zf dig dig' U').main.output m).2,
        f.DependsBelow ((hashCoreFC X G inp zf dig dig' U').main.next m) := by
  obtain ⟨hk, hit, hz0, hzi, hzn, hp, hd, hid, -, -, -, -, -, -, -⟩ := h
  have he : ∀ n, m ≤ n → (Lin.ofConst 1 - zf).DependsBelow n :=
    fun n hn => (Lin.dependsBelow_ofConst _ _).sub (hzf.mono hn)
  have hH : ∀ n (i : Lin Q) (z : Fin X.zw → Lin Q) (d d' : Lin Q) (g g' : Fin 4 → Lin Q)
      (pv : Lin Q), m ≤ n → i.DependsBelow n → (∀ j, (z j).DependsBelow n) → d.DependsBelow n →
      d'.DependsBelow n → (∀ j, (g j).DependsBelow n) → (∀ j, (g' j).DependsBelow n) →
      pv.DependsBelow n →
      (stateHashFC X inp.keys i inp.z0 z inp.prev d d' g g' pv).Assumptions n ∧
        ∀ f ∈ (stateHashFC X inp.keys i inp.z0 z inp.prev d d' g g' pv).main.output n,
          f.DependsBelow ((stateHashFC X inp.keys i inp.z0 z inp.prev d d' g g' pv).main.next n) :=
    fun n i z d d' g g' pv hn hi hz hd hd' hg hg' hpv =>
      stateHashFC_assumptions X (fun k j => (hk k j).mono hn) hi (fun j => (hz0 j).mono hn) hz
        (hp.mono hn) hd hd' hg hg' hpv
  have h1 := hH m inp.iter inp.zi inp.depth inp.idle (fun j => dig.getD j 0)
    (fun j => dig'.getD j 0) inp.prev le_rfl hit hzi hd hid (getD_depends_fin hdig)
    (getD_depends_fin hdig') hp
  have hm₁ := (stateHashFC X inp.keys inp.iter inp.z0 inp.zi inp.prev inp.depth inp.idle
    (fun j => dig.getD j 0) (fun j => dig'.getD j 0) inp.prev).le_next m
  obtain ⟨h2A, h2D⟩ := laneAccDigestFC_assumptions X.params (hU'.mono hm₁)
  have hm₂ := le_trans hm₁ ((laneAccDigestFC X.params U').le_next _)
  obtain ⟨h3A, h3D⟩ := pickFC_assumptions (p := Lin.ofConst 1 - zf) (x := initDigest X)
    (y := fun j => dig'.getD j 0) (he _ hm₂) (fun j => Lin.dependsBelow_ofConst _ _)
    (fun j => (getD_depends_fin hdig' j).mono hm₂)
  have hm₃ := le_trans hm₂
    ((pickFC (Lin.ofConst 1 - zf) (initDigest X) fun j => dig'.getD j 0).le_next _)
  obtain ⟨h4A, h4D⟩ := select_assumptions (he _ hm₃) ((G.next_depends hd).mono hm₃)
    (Lin.dependsBelow_zero _)
  have hm₄ := le_trans hm₃
    ((selectCircuit (Lin.ofConst 1 - zf) (G.next inp.depth) 0).le_next _)
  obtain ⟨h5A, h5D⟩ := select_assumptions (he _ hm₄) (hid.mono hm₄) (Lin.dependsBelow_zero _)
  have hm₅ := le_trans hm₄ ((selectCircuit (Lin.ofConst 1 - zf) inp.idle 0).le_next _)
  have h6 := hH _ (inp.iter + Lin.ofConst 1) inp.zNext _ _ _ _
    (Lin.smul (LaneTwoSlotIVC.kindElem kind) (Lin.ofConst 1 - zf)) hm₅
    ((hit.add (Lin.dependsBelow_ofConst _ _)).mono hm₅) (fun j => (hzn j).mono hm₅)
    (h4D.mono (by le_nexts)) h5D (getD_depends_fin (lists_depends_mono h2D (by le_nexts)))
    (fun j => (h3D j).mono (by le_nexts)) ((he _ hm₅).smul _)
  unfold hashCoreFC
  refine ⟨⟨h1.1, h2A, h3A, h4A, h5A, h6.1⟩, ?_, ?_⟩
  · simp only [FormalCircuit.andThen_output, FormalCircuit.andThen_next,
      FormalCircuit.mapOut_output, FormalCircuit.mapOut_next]
    exact lists_depends_mono h1.2 (by le_nexts)
  · simp only [FormalCircuit.andThen_output, FormalCircuit.andThen_next,
      FormalCircuit.mapOut_output, FormalCircuit.mapOut_next]
    exact h6.2

theorem hashCoreFC_noPre (inp : In G) (zf : Lin Q) (dig dig' : List (Lin Q))
    (U' : LaneAccC (RLin Q N) (ELin Q) κ ℓ₀ ℓ₁ s ℓ₂ t N) :
    (hashCoreFC X G inp zf dig dig' U').NoPre := by
  unfold hashCoreFC
  refine FormalCircuit.andThen_noPre (stateHashFC_noPre X _ _ _ _ _ _ _ _ _ _) fun _ => ?_
  refine FormalCircuit.andThen_noPre (laneAccDigestFC_noPre X.params _) fun _ => ?_
  refine FormalCircuit.andThen_noPre (pickFC_noPre _ _ _) fun _ => ?_
  refine FormalCircuit.andThen_noPre (fun _ _ => trivial) fun _ => ?_
  refine FormalCircuit.andThen_noPre (fun _ _ => trivial) fun _ => ?_
  exact fun n env => stateHashFC_noPre X _ _ _ _ _ _ _ _ _ _ n env

/-! ## The checks on the state hashes -/

/-- The checks' rows: `z_i = z_0` when `zf ≠ 0`, `u_i`'s output state is `hi` when `1 − zf ≠ 0`,
and the public states are `hi` and `xo`. -/
theorem checksFC_sound (inp : In G) (zf : Lin Q) (hi xo : List (Lin Q)) {m : ℕ} {env : Env Q}
    (h : (checksFC X G inp zf hi xo).Spec m env) :
    (zf.eval env ≠ 0 → ∀ j, (inp.zi j).eval env = (inp.z0 j).eval env) ∧
      ((Lin.ofConst 1 - zf).eval env ≠ 0 → ∀ j : Fin X.w,
        (inp.xu (Fin.natAdd X.w j)).eval env = (hi.getD j 0).eval env) ∧
      (∀ j : Fin X.w, (inp.sIn j).eval env = (hi.getD j 0).eval env) ∧
      ∀ j : Fin X.w, (inp.sOut j).eval env = (xo.getD j 0).eval env := by
  unfold checksFC at h
  obtain ⟨h4, h5, h6, h7⟩ := h
  have hb1 := forFC_spec () _ h4
  have hb2 := forFC_spec () _ h5
  have hs1 := forFC_spec () _ h6
  have hs2 := forFC_spec () _ h7
  refine ⟨fun hz j => ?_, fun hz j => ?_, fun j => ?_, fun j => ?_⟩
  · obtain ⟨_, hj⟩ := hb1 j
    exact Or.resolve_left hj hz
  · obtain ⟨_, hj⟩ := hb2 j
    exact Or.resolve_left hj hz
  · obtain ⟨_, hj⟩ := hs1 j
    exact hj
  · obtain ⟨_, hj⟩ := hs2 j
    exact hj

theorem checksFC_assumptions {inp : In G} {zf : Lin Q} {hi xo : List (Lin Q)} {m : ℕ}
    (h : inp.DependsBelow m) (hzf : zf.DependsBelow m) (hhi : ∀ f ∈ hi, f.DependsBelow m)
    (hxo : ∀ f ∈ xo, f.DependsBelow m) : (checksFC X G inp zf hi xo).Assumptions m := by
  obtain ⟨-, -, hz0, hzi, -, -, -, -, -, -, -, hxu, -, hsI, hsO⟩ := h
  unfold checksFC
  exact ⟨condEqs_assumptions hzf hzi hz0,
    condEqs_assumptions (((Lin.dependsBelow_ofConst _ _).sub hzf).mono (by le_nexts))
      (fun j => (hxu _).mono (by le_nexts)) (getD_depends_fin (lists_depends_mono hhi (by le_nexts))),
    eqs_assumptions (fun j => (hsI j).mono (by le_nexts))
      (getD_depends_fin (lists_depends_mono hhi (by le_nexts))),
    eqs_assumptions (fun j => (hsO j).mono (by le_nexts))
      (getD_depends_fin (lists_depends_mono hxo (by le_nexts)))⟩

/-- The checks' precondition holds when what they check holds. -/
theorem checksFC_pre {inp : In G} {zf : Lin Q} {hi xo : List (Lin Q)} {m : ℕ}
    (hinp : inp.DependsBelow m) (hzfD : zf.DependsBelow m) (hhiD : ∀ f ∈ hi, f.DependsBelow m)
    (hxoD : ∀ f ∈ xo, f.DependsBelow m) (env : Env Q)
    (hzz : zf.eval env ≠ 0 → ∀ j, (inp.zi j).eval env = (inp.z0 j).eval env)
    (hxu : (Lin.ofConst 1 - zf).eval env ≠ 0 → ∀ j : Fin X.w,
      (inp.xu (Fin.natAdd X.w j)).eval env = (hi.getD j 0).eval env)
    (hsIn : ∀ j : Fin X.w, (inp.sIn j).eval env = (hi.getD j 0).eval env)
    (hsOut : ∀ j : Fin X.w, (inp.sOut j).eval env = (xo.getD j 0).eval env) :
    (checksFC X G inp zf hi xo).Pre m env := by
  have hA := checksFC_assumptions X G hinp hzfD hhiD hxoD
  obtain ⟨-, -, hz0, hzi, -, -, -, -, -, -, -, hxuD, -, hsI, hsO⟩ := hinp
  have heD := (Lin.dependsBelow_ofConst (1 : Fin Q) m).sub hzfD
  unfold checksFC at hA ⊢
  refine FormalCircuit.andThen_pre_of hA.1 (forFC_pre_rows () _ (fun _ _ => rfl) fun j _ => ?_)
    fun E₁ _ hag₁ => ?_
  · show zf.eval env = 0 ∨ (inp.zi j).eval env = (inp.z0 j).eval env
    by_cases h0 : zf.eval env = 0
    · exact Or.inl h0
    · exact Or.inr (hzz h0 j)
  refine FormalCircuit.andThen_pre_of hA.2.1 (forFC_pre_rows () _ (fun _ _ => rfl) fun j _ => ?_)
    fun E₂ _ hag₂ => ?_
  · show (Lin.ofConst 1 - zf).eval E₁ = 0 ∨
      (inp.xu (Fin.natAdd X.w j)).eval E₁ = (hi.getD j 0).eval E₁
    rw [heD _ _ hag₁, hxuD _ _ _ hag₁, Lin.getD_depends hhiD j _ _ hag₁]
    by_cases h0 : (Lin.ofConst 1 - zf).eval env = 0
    · exact Or.inl h0
    · exact Or.inr (hxu h0 j)
  have hE₂ : ∀ i < m, E₂ i = env i :=
    agree_trans (agree_le hag₂ (FormalCircuit.le_next _ _)) hag₁
  refine FormalCircuit.andThen_pre_of hA.2.2.1
    (forFC_pre_rows () _ (fun _ _ => rfl) fun j _ => ?_) fun E₃ _ hag₃ => ?_
  · show (inp.sIn j).eval E₂ = (hi.getD j 0).eval E₂
    rw [hsI j _ _ hE₂, Lin.getD_depends hhiD j _ _ hE₂]
    exact hsIn j
  have hE₃ : ∀ i < m, E₃ i = env i := agree_trans (agree_le hag₃ (by le_nexts)) hE₂
  exact forFC_pre_rows () _ (fun _ _ => rfl) fun j _ => by
    show (inp.sOut j).eval E₃ = (xo.getD j 0).eval E₃
    rw [hsO j _ _ hE₃, Lin.getD_depends hxoD j _ _ hE₃]
    exact hsOut j

/-! ## The step circuit -/

theorem scheme_hash (a : Protocols.IVC.HashInput X.types) : X.scheme.hash a = X.stateHash a := by
  dsimp only [LaneTwoSlotIVC.scheme, LaneTwoSlotIVC.config, LaneTwoSlotIVC.configWithEquality,
    Config.scheme]

theorem scheme_out (u : Fresh X.shape.Inst) :
    X.scheme.out u = fun j => u.inst.2 (Fin.natAdd X.w j) := by
  dsimp only [LaneTwoSlotIVC.scheme, LaneTwoSlotIVC.config, LaneTwoSlotIVC.configWithEquality,
    Config.scheme]

theorem scheme_verify (key : X.shape.Key) (i : ℕ) (U : Running X.shape.Acc)
    (u : Fresh X.shape.Inst) (π : X.shape.LightProof ⊕ X.shape.RefreshProof) :
    X.scheme.verify key i U u π = verify X.cap X.folds key U u π := by
  dsimp only [LaneTwoSlotIVC.scheme, LaneTwoSlotIVC.config, LaneTwoSlotIVC.configWithEquality,
    Config.scheme]

theorem scheme_default : X.scheme.default = ⟨base, ⟨laneInitAcc, laneInitAcc⟩⟩ := by
  dsimp only [LaneTwoSlotIVC.scheme, LaneTwoSlotIVC.config, LaneTwoSlotIVC.configWithEquality,
    Config.scheme, Config.default]

variable {X} {G} in
/-- When the schedule selects the circuit's kind at the selected depth, the scheme's `NIFS.V` on
the inputs' values is its fold into the selected slot. -/
theorem StepIn.verify_eq (inp : In G) (env : Env Q) (hD : G.Depth (inp.depth.eval env).val) :
    verify X.cap X.folds (inp.keyVals env) (inp.running env)
        ⟨kindOf (inp.prev.eval env),
          (fun i => (inp.cm i).eval env, fun j => (inp.xu j).eval env)⟩
        (G.bytes (G.slot.eval inp.π env)) =
      (inp.folded env).map ((inp.running env).next X.cap) := by
  have hd := (G.depth_iff _).mp hD
  have hact : (inp.running env).schedule.activeDepth = (inp.depth.eval env).val :=
    arrange_get _ _ _
  have hkind : (inp.running env).schedule.kind X.cap = kind := by
    unfold Schedule.kind
    rw [hact]
    exact hd.2
  have hacc : (inp.running env).active = laneAccEval r inp.acc env := arrange_get _ _ _
  unfold verify
  refine (ite_eq_left (show _ ∧ _ ∧ _ from ⟨rfl, (G.kind_bytes _).trans hkind.symm,
    hact.symm ▸ hd.1⟩)).trans ?_
  rw [hact, hacc]
  rfl

/-- The step circuit's rows give the two-slot augmented transition on the inputs' values with
every witness `ω` that is valid at `z_i` and whose step is the input `z_{i+1}`, with the public
input state `h_i`, the public output state `x`, and an iteration `i` with `i + 1 < q`. -/
theorem stepFC_sound (hX : X.sponge = Duplex.v1) (inp : In G) (m : ℕ) (env : Env Q)
    (h : (stepFC X G inp).Spec m env) (ω : Fin X.ww → Fin Q)
    (hω : X.valid (inp.eval env ω).zi ω)
    (hF : X.F (inp.eval env ω).zi ω = fun j => (inp.zNext j).eval env) :
    X.scheme.Transition (inp.eval env ω) (((stepFC X G inp).main.output m).eval inp env) ∧
      (fun j => (inp.sIn j).eval env) = X.stateHash (inp.eval env ω).prior ∧
      (fun j => (inp.sOut j).eval env) = (((stepFC X G inp).main.output m).eval inp env).x ∧
      (inp.eval env ω).iteration + 1 < Q := by
  unfold stepFC hashesFC at h ⊢
  obtain ⟨hA, hB, hC, hD⟩ := h
  obtain ⟨hz, hsucc, hbit, hdepth⟩ := guardsFC_sound X G inp hA
  simp only [FormalCircuit.andThen_output, FormalCircuit.mapOut_output]
  generalize (guardsFC X G inp).main.output m = zf at *
  generalize (guardsFC X G inp).main.next m = m₁ at *
  obtain ⟨hdig, hdig', hbase, hstep⟩ := foldFC_sound X G inp zf hB hbit
  generalize (foldFC X G inp zf).main.output m₁ = f at *
  generalize (foldFC X G inp zf).main.next m₁ = m₂ at *
  obtain ⟨hhi, hxo⟩ := hashCoreFC_sound X G hX inp zf f.1 f.2.1 f.2.2 hC hbit hz hdig hdig'
    (fun h0 => hbase (by rw [hz, ite_eq_left h0])) hdepth
  generalize (hashCoreFC X G inp zf f.1 f.2.1 f.2.2).main.output m₂ = hx at *
  generalize (hashCoreFC X G inp zf f.1 f.2.1 f.2.2).main.next m₂ = m₃ at *
  obtain ⟨hzz, hxu, hsIn, hsOut⟩ := checksFC_sound X G inp zf hx.1 hx.2 hD
  have hnext : (inp.eval env ω).next
      (StepOut.eval ⟨inp.zNext, f.2.2, fun j => hx.2.getD j 0⟩ inp env) =
      inp.next env (laneAccEval r f.2.2 env) := rfl
  refine ⟨⟨hω, hF.symm, ?_, ?_⟩, (funext hsIn).trans hhi, funext hsOut, hsucc⟩
  · rw [scheme_hash, hnext]
    exact hxo
  by_cases hi0 : inp.iter.eval env = 0
  · rw [ite_eq_left hi0] at hz
    refine Or.inl ⟨by show (inp.iter.eval env).val = 0; rw [hi0]; rfl,
      funext (hzz (by rw [hz]; exact one_ne_zero_Q)), ?_⟩
    rw [scheme_default]
    show inp.runningNext env _ = _
    unfold StepIn.runningNext
    rw [ite_eq_left hi0]
  · rw [ite_eq_right hi0] at hz
    have he : (Lin.ofConst 1 - zf).eval env ≠ 0 := by
      rw [Lin.eval_sub, Lin.eval_ofConst, hz, sub_zero]
      exact one_ne_zero_Q
    refine Or.inr ⟨Nat.pos_of_ne_zero fun h => hi0 (Fin.ext h), ?_, ?_⟩
    · rw [scheme_out, scheme_hash]
      exact (funext (hxu he)).trans hhi
    · rw [scheme_verify]
      refine (inp.verify_eq env (hdepth hi0)).trans ?_
      rw [hstep hz (hdepth hi0)]
      show _ = some (inp.runningNext env _)
      unfold StepIn.runningNext
      rw [ite_eq_right hi0]
      rfl

set_option maxRecDepth 20000 in
/-- The step circuit's assumptions hold for inputs that depend only on the columns below its
start, and its outputs depend only on the columns below its end. -/
theorem stepFC_assumptions {inp : In G} {m : ℕ} (h : inp.DependsBelow m) :
    (stepFC X G inp).Assumptions m ∧
      ((stepFC X G inp).main.output m).DependsBelow ((stepFC X G inp).main.next m) := by
  obtain ⟨hgA, hgD⟩ := guardsFC_assumptions X G h
  have hm₁ := (guardsFC X G inp).le_next m
  obtain ⟨hfA, hfD, hfD', hfU⟩ := foldFC_assumptions X G (h.mono hm₁) hgD
  have hm₂ := le_trans hm₁ ((foldFC X G inp ((guardsFC X G inp).main.output m)).le_next _)
  obtain ⟨hcA, hcD, hcD'⟩ := hashCoreFC_assumptions X G (h.mono hm₂) (hgD.mono (by le_nexts))
    hfD hfD' hfU
  have hm₃ := le_trans hm₂ ((hashCoreFC X G inp ((guardsFC X G inp).main.output m)
    ((foldFC X G inp ((guardsFC X G inp).main.output m)).main.output ((guardsFC X G inp).main.next m)).1
    ((foldFC X G inp ((guardsFC X G inp).main.output m)).main.output ((guardsFC X G inp).main.next m)).2.1
    ((foldFC X G inp ((guardsFC X G inp).main.output m)).main.output ((guardsFC X G inp).main.next m)).2.2).le_next _)
  have hkA := checksFC_assumptions X G (h.mono hm₃) (hgD.mono (by le_nexts)) hcD hcD'
  unfold stepFC hashesFC
  refine ⟨⟨hgA, hfA, hcA, hkA⟩, ?_⟩
  simp only [FormalCircuit.andThen_output, FormalCircuit.andThen_next, FormalCircuit.mapOut_output,
    FormalCircuit.mapOut_next]
  exact ⟨fun j => (h.2.2.2.2.1 j).mono (by le_nexts), LaneAccDepends.mono hfU (by le_nexts),
    fun j => Lin.getD_depends (lists_depends_mono hcD' (by le_nexts)) j⟩

variable {X} {G} in
/-- The selected slot's accumulator after the step: the initial one at `i = 0`, and otherwise the
scheme's fold of `u_i` into the selected slot. -/
def StepIn.accNext (inp : In G) (env : Env Q) : X.shape.Acc :=
  if inp.iter.eval env = 0 then laneInitAcc else (inp.folded env).getD laneInitAcc

set_option maxHeartbeats 1600000 in
set_option maxRecDepth 20000 in
/-- The step circuit's precondition holds for `i + 1 < q` and a bit `prev` when `z_i = z_0` at
`i = 0`; at `i ≠ 0` the schedule selects the circuit's kind at the selected depth, the scheme's
fold accepts and `u_i`'s output state is `h_i`; and the public states are `h_i` and the hash of the
state the step leaves. -/
theorem stepFC_pre (hX : X.sponge = Duplex.v1) {inp : In G} {m : ℕ} (hinp : inp.DependsBelow m)
    (env : Env Q) (hsucc : (inp.iter.eval env).val + 1 < Q)
    (hbit : inp.prev.eval env = 0 ∨ inp.prev.eval env = 1)
    (hzz : inp.iter.eval env = 0 → ∀ j, (inp.zi j).eval env = (inp.z0 j).eval env)
    (hstep : inp.iter.eval env ≠ 0 → G.Depth (inp.depth.eval env).val ∧
      (∃ o, inp.folded env = some o) ∧
      ∀ j : Fin X.w, (inp.xu (Fin.natAdd X.w j)).eval env = X.stateHash (inp.prior env) j)
    (hsIn : ∀ j, (inp.sIn j).eval env = X.stateHash (inp.prior env) j)
    (hsOut : ∀ j, (inp.sOut j).eval env = X.stateHash (inp.next env (inp.accNext env)) j) :
    (stepFC X G inp).Pre m env := by
  have hA := (stepFC_assumptions X G hinp).1
  obtain ⟨-, hzD⟩ := guardsFC_assumptions X G hinp
  have hinp' := hinp
  obtain ⟨-, hit, hz0, hzi, hzn, hpD, hdD₀, -, haD, hrD, -, hxuD, -, hsI, hsO⟩ := hinp'
  unfold stepFC hashesFC at hA ⊢
  refine FormalCircuit.andThen_pre_of hA.1
    (guardsFC_pre X G hinp env hsucc hbit fun h => (hstep h).1) fun E₁ hs₁ hag₁ => ?_
  obtain ⟨hz₁, -, -, -⟩ := guardsFC_sound X G inp hs₁
  rw [hit _ _ hag₁] at hz₁
  have hA₁ := hA.2
  have hm₁ := (guardsFC X G inp).le_next m
  clear hA hs₁
  generalize (guardsFC X G inp).main.output m = zf at *
  generalize (guardsFC X G inp).main.next m = m₁ at *
  have hinp₁ := hinp.mono hm₁
  have hag := StepIn.agree hinp hag₁
  have hbit₁ : inp.prev.eval E₁ = 0 ∨ inp.prev.eval E₁ = 1 := by
    rw [hpD _ _ hag₁]
    exact hbit
  obtain ⟨-, hdD, hdD', hUD⟩ := foldFC_assumptions X G hinp₁ hzD
  refine FormalCircuit.andThen_pre_of hA₁.1 (foldFC_pre X G hinp₁ hzD E₁ hbit₁ ?_)
    fun E₂ hs₂ hag₂ => ?_
  · by_cases hi0 : inp.iter.eval env = 0
    · exact Or.inl (by rw [hz₁, ite_eq_left hi0])
    · obtain ⟨o, ho⟩ := (hstep hi0).2.1
      exact Or.inr ⟨o, by rw [hag.2.2.2.2.1]; exact ho⟩
  have hE₂ : ∀ i < m, E₂ i = env i := agree_trans (agree_le hag₂ hm₁) hag₁
  have hbit₂ : inp.prev.eval E₂ = 0 ∨ inp.prev.eval E₂ = 1 := by
    rw [hpD _ _ hE₂]
    exact hbit
  obtain ⟨hdig, hdig', hbase, hfold⟩ := foldFC_sound X G inp zf hs₂ hbit₂
  have hz₂ : zf.eval E₂ = if inp.iter.eval env = 0 then 1 else 0 := (hzD _ _ hag₂).trans hz₁
  have hA₂ := hA₁.2
  have hm₂ := (foldFC X G inp zf).le_next m₁
  clear hA₁ hs₂
  generalize (foldFC X G inp zf).main.output m₁ = f at *
  generalize (foldFC X G inp zf).main.next m₁ = m₂ at *
  have hinp₂ := hinp.mono (le_trans hm₁ hm₂)
  obtain ⟨-, hhiD, hxoD⟩ := hashCoreFC_assumptions X G hinp₂ (hzD.mono hm₂) hdD hdD' hUD
  refine FormalCircuit.andThen_pre_of hA₂.1 (hashCoreFC_noPre X G inp zf f.1 f.2.1 f.2.2 m₂ E₂)
    fun E₃ hs₃ hag₃ => ?_
  have hE₃ : ∀ i < m, E₃ i = env i := agree_trans (agree_le hag₃ (le_trans hm₁ hm₂)) hE₂
  have hag3 := StepIn.agree hinp hE₃
  have hag2 := StepIn.agree hinp hE₂
  have hz₃ : zf.eval E₃ = if inp.iter.eval env = 0 then 1 else 0 :=
    (hzD _ _ (agree_le hag₃ hm₂)).trans hz₂
  have hU₃ : laneAccEval r f.2.2 E₃ = laneAccEval r f.2.2 E₂ := laneAccEval_agree r hUD hag₃
  have hacc : laneAccEval r f.2.2 E₃ = inp.accNext env := by
    unfold StepIn.accNext
    by_cases hi0 : inp.iter.eval env = 0
    · rw [ite_eq_left hi0, hU₃, hbase (by rw [hz₂, ite_eq_left hi0])]
    · have hD : G.Depth (inp.depth.eval E₂).val := by
        rw [hdD₀ _ _ hE₂]
        exact (hstep hi0).1
      have hf := hfold (by rw [hz₂, ite_eq_right hi0]) hD
      rw [hag2.2.2.2.2.1] at hf
      rw [ite_eq_right hi0, hf, hU₃]
      rfl
  have hdig₃ : f.1.map (·.eval E₃) = laneAccDigest r X.params (laneAccEval r inp.acc E₃) := by
    rw [List.map_congr_left fun g hg => hdD g hg _ _ hag₃, hdig,
      laneAccEval_agree r (LaneAccDepends.mono haD (le_trans hm₁ hm₂)) hag₃]
  have hdig₃' : f.2.1.map (·.eval E₃) =
      laneAccDigest r X.params (laneAccEval r inp.rest E₃) := by
    rw [List.map_congr_left fun g hg => hdD' g hg _ _ hag₃, hdig',
      laneAccEval_agree r (LaneAccDepends.mono hrD (le_trans hm₁ hm₂)) hag₃]
  obtain ⟨hhi, hxo⟩ := hashCoreFC_sound X G hX inp zf f.1 f.2.1 f.2.2 hs₃
    (by rw [hpD _ _ hE₃]; exact hbit) (by rw [hit _ _ hE₃]; exact hz₃) hdig₃ hdig₃'
    (fun h0 => by
      rw [hit _ _ hE₃] at h0
      rw [hU₃]
      exact hbase (by rw [hz₂, ite_eq_left h0]))
    (fun h0 => by
      rw [hit _ _ hE₃] at h0
      rw [hdD₀ _ _ hE₃]
      exact (hstep h0).1)
  have hnx : ∀ a, inp.next E₃ a = inp.next env a := fun a => by
    simp only [StepIn.next, hag3.1, hit _ _ hE₃, hag3.2.2.2.2.2, fun j => hz0 j _ _ hE₃,
      fun j => hzn j _ _ hE₃]
  rw [hag3.2.2.1] at hhi
  rw [hnx, hacc] at hxo
  have hm₃ := (hashCoreFC X G inp zf f.1 f.2.1 f.2.2).le_next m₂
  clear hA₂ hs₃
  generalize (hashCoreFC X G inp zf f.1 f.2.1 f.2.2).main.output m₂ = hx at *
  generalize (hashCoreFC X G inp zf f.1 f.2.1 f.2.2).main.next m₂ = m₃ at *
  exact checksFC_pre X G (hinp.mono (le_trans hm₁ (le_trans hm₂ hm₃)))
    (hzD.mono (le_trans hm₂ hm₃)) hhiD hxoD E₃
    (fun hne j => by
      rw [hzi j _ _ hE₃, hz0 j _ _ hE₃]
      exact hzz (by_contra fun hi0 => hne (by rw [hz₃, ite_eq_right hi0])) j)
    (fun hne j => by
      have hi0 : inp.iter.eval env ≠ 0 := fun h0 =>
        hne (by rw [Lin.eval_sub, Lin.eval_ofConst, hz₃, ite_eq_left h0, sub_self])
      rw [hxuD _ _ _ hE₃]
      exact ((hstep hi0).2.2 j).trans (congrFun hhi j).symm)
    (fun j => by
      rw [hsI j _ _ hE₃]
      exact (hsIn j).trans (congrFun hhi j).symm)
    (fun j => by
      rw [hsO j _ _ hE₃]
      exact (hsOut j).trans (congrFun hxo j).symm)

end ProtogaLattice.Exec.Circuit.TwoSlotStep
