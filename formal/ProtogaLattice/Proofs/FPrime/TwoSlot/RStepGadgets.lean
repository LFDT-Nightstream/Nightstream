import ProtogaLattice.Implementation.FPrime.TwoSlot.RStep
import ProtogaLattice.Proofs.FPrime.TwoSlot.Transition
import ProtogaLattice.Proofs.FPrime.TwoSlot.AccVerifierTag

/-!
# The meaning of the parts of variant R's step circuit

Decision record: `paper/decisions/DR-041-refresh-certificate.md`, section 7 (variant R). Each
part of `Implementation.FPrime.TwoSlot.RStep` with what its rows give (`_sound`), where its
assumptions hold (`_assume`) and that it computes its results (`_noPre`).

* `sidePend_sideOf`, `sideFlag_sideOf`, `sideHacc_sideOf`, `sideExp_sideOf`, `map_sideElems`: a
  side state's parts.
* `digestFC_sound`, `chainVal`, `chainFC_sound`: a digest is DR-008's hash, and a chain's digest
  is the fold of the appending hash.
* `rHashVal`, `rStateHashFC_sound`, `rHashCoreFC_sound`: the two state hashes are DR-008's hash
  of the two-slot scheme's elements and the side state's.
* `SideWf`, `wfFC_sound`: a well-formed side state.
-/

namespace ProtogaLattice.Exec.Circuit.TwoSlotStep

open ProtogaLattice.Relations ProtogaLattice.Protocols.TwoSlot ProtogaLattice.Exec.IVC
open ProtogaLattice.Protocols.HashAccumulation

local notation "Q" => Params.v1Modulus

/-! ## A side state's parts -/

section Side

variable {α β : Type}

theorem sidePend_sideOf (pend : Fin 4 → α) (flag : α) (hacc exp : Fin 4 → α) :
    sidePend (sideOf pend flag hacc exp) = pend := by
  funext j
  simp only [sidePend, sideOf, dite_eq_left j.isLt]

theorem sideFlag_sideOf (pend : Fin 4 → α) (flag : α) (hacc exp : Fin 4 → α) :
    sideFlag (sideOf pend flag hacc exp) = flag :=
  rfl

theorem sideHacc_sideOf (pend : Fin 4 → α) (flag : α) (hacc exp : Fin 4 → α) :
    sideHacc (sideOf pend flag hacc exp) = hacc := by
  funext j
  have hj := j.isLt
  simp only [sideHacc, sideOf, dite_eq_right (show ¬ 5 + j.val < 4 by omega),
    ite_eq_right (show ¬ 5 + j.val = 4 by omega), dite_eq_left (show 5 + j.val < 9 by omega),
    Nat.add_sub_cancel_left]

theorem sideExp_sideOf (pend : Fin 4 → α) (flag : α) (hacc exp : Fin 4 → α) :
    sideExp (sideOf pend flag hacc exp) = exp := by
  funext j
  simp only [sideExp, sideOf, dite_eq_right (show ¬ 9 + j.val < 4 by omega),
    ite_eq_right (show ¬ 9 + j.val = 4 by omega), dite_eq_right (show ¬ 9 + j.val < 9 by omega),
    Nat.add_sub_cancel_left]

theorem map_sideElems (f : α → β) (L R : Fin 13 → α) :
    (sideElems L R).map f = sideElems (fun j => f (L j)) fun j => f (R j) := by
  simp only [sideElems, List.map_append, List.map_cons, List.map_ofFn]
  rfl

theorem length_sideElems (L R : Fin 13 → α) : (sideElems L R).length = 26 := by
  simp [sideElems]

theorem mem_sideElems {L R : Fin 13 → α} {a : α} (h : a ∈ sideElems L R) :
    (∃ j, a = L j) ∨ ∃ j, a = R j := by
  simp only [sideElems, List.mem_append, List.mem_ofFn, List.mem_cons] at h
  rcases h with ((((⟨j, rfl⟩ | ⟨j, rfl⟩) | rfl | ⟨j, rfl⟩) | rfl | ⟨j, rfl⟩) | ⟨j, rfl⟩) | ⟨j, rfl⟩
  exacts [Or.inl ⟨_, rfl⟩, Or.inr ⟨_, rfl⟩, Or.inl ⟨_, rfl⟩, Or.inl ⟨_, rfl⟩, Or.inr ⟨_, rfl⟩,
    Or.inr ⟨_, rfl⟩, Or.inl ⟨_, rfl⟩, Or.inr ⟨_, rfl⟩]

end Side

theorem sideElems_depends {L R : Fin 13 → Lin Q} {m : ℕ} (hL : ∀ j, (L j).DependsBelow m)
    (hR : ∀ j, (R j).DependsBelow m) : ∀ f ∈ sideElems L R, f.DependsBelow m := by
  intro f hf
  rcases mem_sideElems hf with ⟨j, rfl⟩ | ⟨j, rfl⟩
  · exact hL j
  · exact hR j

/-! ## Digests -/

theorem digestFC_sound (tag : Fin Q × Fin Q) (xs : List (Lin Q)) {n : ℕ} {env : Env Q}
    (h : (digestFC tag xs).Spec n env) :
    (fun j => ((digestFC tag xs).main.output n j).eval env) =
      Duplex.digestOf (Duplex.hash Duplex.v1 tag (xs.map (·.eval env)) 4) := by
  funext j
  show (((hashFC (rootForms tag) xs 4).main.output n).getD j 0).eval env = _
  rw [← getD_map_eval, hashFC_sound tag xs 4 n env h]
  rfl

theorem digestFC_assume {tag : Fin Q × Fin Q} {xs : List (Lin Q)} {n : ℕ}
    (hx : ∀ x ∈ xs, x.DependsBelow n) :
    (digestFC tag xs).Assumptions n ∧
      ∀ j, ((digestFC tag xs).main.output n j).DependsBelow ((digestFC tag xs).main.next n) :=
  ⟨hashFC_assumptions tag xs 4 n hx, fun j => Lin.getD_depends (hashFC_depends tag xs 4 n hx) j⟩

theorem digestFC_noPre (tag : Fin Q × Fin Q) (xs : List (Lin Q)) : (digestFC tag xs).NoPre :=
  hashFC_pre tag xs 4

/-- The digest of a list from the digest `d` of the list before: the fold of DR-008's hash of
the flag `1`, the digest so far and the member. -/
def chainVal (tag : Fin Q × Fin Q) (d : Fin 4 → Fin Q) (xs : List (List (Fin Q))) : Fin 4 → Fin Q :=
  xs.foldl (fun d x => Duplex.digestOf (Duplex.hash Duplex.v1 tag (1 :: (List.ofFn d ++ x)) 4)) d

theorem chainFC_sound (tag : Fin Q × Fin Q) : ∀ (xs : List (List (Lin Q))) (d : Fin 4 → Lin Q)
    {n : ℕ} {env : Env Q}, (chainFC tag d xs).Spec n env →
      (fun j => ((chainFC tag d xs).main.output n j).eval env) =
        chainVal tag (fun j => (d j).eval env) (xs.map (·.map (·.eval env)))
  | [], _, _, _, _ => by
    rw [chainFC]
    rfl
  | x :: xs, d, n, env, h => by
    rw [chainFC] at h ⊢
    obtain ⟨h₁, h₂⟩ := h
    have e := digestFC_sound _ _ h₁
    rw [FormalCircuit.andThen_output, chainFC_sound tag xs _ h₂, e]
    simp only [chainVal, List.map_cons, List.foldl_cons, List.map_append, List.map_ofFn,
      Lin.eval_ofConst]
    rfl

theorem chainFC_assume (tag : Fin Q × Fin Q) : ∀ (xs : List (List (Lin Q))) (d : Fin 4 → Lin Q)
    (n : ℕ), (∀ j, (d j).DependsBelow n) → (∀ x ∈ xs, ∀ f ∈ x, f.DependsBelow n) →
      (chainFC tag d xs).Assumptions n ∧
        ∀ j, ((chainFC tag d xs).main.output n j).DependsBelow ((chainFC tag d xs).main.next n)
  | [], _, _, hd, _ => by
    rw [chainFC]
    exact ⟨trivial, hd⟩
  | x :: xs, d, n, hd, hx => by
    rw [chainFC]
    have h₁ := digestFC_assume (tag := tag) (xs := Lin.ofConst 1 :: (List.ofFn d ++ x)) (n := n)
      fun f hf => by
        rcases List.mem_cons.mp hf with rfl | hf
        · exact Lin.dependsBelow_ofConst _ _
        · rcases List.mem_append.mp hf with hf | hf
          · obtain ⟨j, rfl⟩ := List.mem_ofFn.mp hf
            exact hd j
          · exact hx x List.mem_cons_self f hf
    exact FormalCircuit.andThen_assume
      (D₁ := fun (g : Fin 4 → Lin Q) k => ∀ j, (g j).DependsBelow k)
      (D₂ := fun (g : Fin 4 → Lin Q) k => ∀ j, (g j).DependsBelow k) h₁
      fun d' k hk hd' => chainFC_assume tag xs d' k hd' fun y hy f hf =>
        (hx y (List.mem_cons_of_mem _ hy) f hf).mono hk

theorem chainFC_noPre (tag : Fin Q × Fin Q) : ∀ (xs : List (List (Lin Q))) (d : Fin 4 → Lin Q),
    (chainFC tag d xs).NoPre
  | [], _ => by
    rw [chainFC]
    exact fun _ _ => trivial
  | x :: xs, d => by
    rw [chainFC]
    exact FormalCircuit.andThen_noPre (digestFC_noPre _ _) fun _ => chainFC_noPre tag xs _

/-! ## The state hash -/

variable {r : ℕ} [Fact (NonSquare Q r)] {N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t : ℕ} [NeZero N]

variable (X : LaneTwoSlotIVC Q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t)

/-- DR-008's hash under `tag` of the two-slot scheme's state elements of `h` and then `side`, to
`w` elements. -/
def rHashVal (tag : Fin Q × Fin Q) (h : Protocols.IVC.HashInput X.types) (side : List (Fin Q)) :
    Fin X.w → Fin Q :=
  fun j => (Duplex.hash Duplex.v1 tag (X.stateElems h ++ side) X.w).getD j.val 0

omit [Fact (NonSquare Q r)] [NeZero N] in
/-- The state hash's rows in variant R: `stateHashFC_sound` with the side state's elements. -/
theorem rStateHashFC_sound (hX : X.sponge = Duplex.v1) (tag : Fin Q × Fin Q)
    (keys : Slots (Fin 4 → Lin Q)) (i : Lin Q) (z0 z : Fin X.zw → Lin Q) (p d d' : Lin Q)
    (dig dig' : Fin 4 → Lin Q) (prev : Lin Q) (side : List (Lin Q)) {m : ℕ} {env : Env Q}
    (h : (rStateHashFC X tag keys i z0 z p d d' dig dig' prev side).Spec m env)
    (kp k' : CircuitKind) (it n n' : ℕ) (A A' : X.shape.Acc)
    (hp : p.eval env = LaneTwoSlotIVC.kindElem kp)
    (hprev : prev.eval env = LaneTwoSlotIVC.kindElem k') (hi : i.eval env = Fin.ofNat Q it)
    (hd : d.eval env = Fin.ofNat Q n) (hd' : d'.eval env = Fin.ofNat Q n')
    (hg : (List.ofFn dig).map (·.eval env) = laneAccDigest r X.params A)
    (hg' : (List.ofFn dig').map (·.eval env) = laneAccDigest r X.params A') :
    (fun j : Fin X.w =>
        (((rStateHashFC X tag keys i z0 z p d d' dig dig' prev side).main.output m).getD j
          0).eval env) =
      rHashVal X tag ⟨⟨fun j => (keys.light j).eval env, fun j => (keys.refresh j).eval env⟩, it,
        fun j => (z0 j).eval env, fun j => (z j).eval env,
        ⟨⟨k', arrange kp n n'⟩, arrange kp A A'⟩⟩ (side.map (·.eval env)) := by
  unfold rStateHashFC at h ⊢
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
  rw [← getD_map_eval, hh, List.map_append]
  show _ = (Duplex.hash Duplex.v1 tag (X.stateElems _ ++ _) X.w).getD j.val 0
  congr 3
  simp only [stateForms, LaneTwoSlotIVC.stateElems, List.map_append, List.map_ofFn, List.map_cons,
    List.map_nil, Function.comp_def, hi, hprev, hDL, hDR, hGL, hGR]

omit [Fact (NonSquare Q r)] [NeZero N] in
theorem rStateHashFC_assume {tag : Fin Q × Fin Q} {keys : Slots (Fin 4 → Lin Q)} {i : Lin Q}
    {z0 z : Fin X.zw → Lin Q} {p d d' : Lin Q} {dig dig' : Fin 4 → Lin Q} {prev : Lin Q}
    {side : List (Lin Q)} {m : ℕ}
    (hkeys : ∀ k j, (keys.get k j).DependsBelow m) (hi : i.DependsBelow m)
    (hz0 : ∀ j, (z0 j).DependsBelow m) (hz : ∀ j, (z j).DependsBelow m) (hp : p.DependsBelow m)
    (hd : d.DependsBelow m) (hd' : d'.DependsBelow m) (hdig : ∀ j, (dig j).DependsBelow m)
    (hdig' : ∀ j, (dig' j).DependsBelow m) (hprev : prev.DependsBelow m)
    (hside : ∀ f ∈ side, f.DependsBelow m) :
    (rStateHashFC X tag keys i z0 z p d d' dig dig' prev side).Assumptions m ∧
      ∀ f ∈ (rStateHashFC X tag keys i z0 z p d d' dig dig' prev side).main.output m,
        f.DependsBelow ((rStateHashFC X tag keys i z0 z p d d' dig dig' prev side).main.next m) := by
  unfold rStateHashFC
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
  have hsf : ∀ f ∈ stateForms keys i z0 z ⟨gl, gr⟩ prev ⟨dl, dr⟩ ++ side, f.DependsBelow m₄ :=
    fun f hf => by
      rcases List.mem_append.mp hf with hf | hf
      · exact stateForms_depends (digs := ⟨gl, gr⟩) (depths := ⟨dl, dr⟩)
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
            · exact hdr) f hf
      · exact (hside f hf).mono h₄
  exact ⟨hashFC_assumptions _ _ _ m₄ hsf, hashFC_depends _ _ _ m₄ hsf⟩

omit [Fact (NonSquare Q r)] [NeZero N] in
theorem rStateHashFC_noPre (tag : Fin Q × Fin Q) (keys : Slots (Fin 4 → Lin Q)) (i : Lin Q)
    (z0 z : Fin X.zw → Lin Q) (p d d' : Lin Q) (dig dig' : Fin 4 → Lin Q) (prev : Lin Q)
    (side : List (Lin Q)) : (rStateHashFC X tag keys i z0 z p d d' dig dig' prev side).NoPre := by
  unfold rStateHashFC
  refine FormalCircuit.andThen_noPre (pickFC_noPre _ _ _) fun _ => ?_
  refine FormalCircuit.andThen_noPre (pickFC_noPre _ _ _) fun _ => ?_
  refine FormalCircuit.andThen_noPre (fun _ _ => trivial) fun _ => ?_
  refine FormalCircuit.andThen_noPre (fun _ _ => trivial) fun _ => ?_
  exact fun n env => hashFC_pre _ _ _ n env

variable {X} {kind : CircuitKind} (G : FoldGadget X kind)

variable (X)

/-- The two state hashes' rows in variant R: `hashCoreFC_sound` with the side state's elements
`side` in `h_i` and `side'` in the hash of the state the step leaves. -/
theorem rHashCoreFC_sound (hX : X.sponge = Duplex.v1) (tag : Fin Q × Fin Q) (inp : In G)
    (zf : Lin Q) (dig dig' : List (Lin Q)) (U' : LaneAccC (RLin Q N) (ELin Q) κ ℓ₀ ℓ₁ s ℓ₂ t N)
    (side side' : List (Lin Q)) {m : ℕ} {env : Env Q}
    (h : (rHashCoreFC X G tag inp zf dig dig' U' side side').Spec m env)
    (hbit : inp.prev.eval env = 0 ∨ inp.prev.eval env = 1)
    (hzf : zf.eval env = if inp.iter.eval env = 0 then 1 else 0)
    (hdig : dig.map (·.eval env) = laneAccDigest r X.params (laneAccEval r inp.acc env))
    (hdig' : dig'.map (·.eval env) = laneAccDigest r X.params (laneAccEval r inp.rest env))
    (hinit : inp.iter.eval env = 0 → laneAccEval r U' env = laneInitAcc)
    (hdepth : inp.iter.eval env ≠ 0 → G.Depth (inp.depth.eval env).val) :
    (fun j : Fin X.w =>
        (((rHashCoreFC X G tag inp zf dig dig' U' side side').main.output m).1.getD j 0).eval
          env) = rHashVal X tag (inp.prior env) (side.map (·.eval env)) ∧
      (fun j : Fin X.w =>
        (((rHashCoreFC X G tag inp zf dig dig' U' side side').main.output m).2.getD j 0).eval
          env) =
        rHashVal X tag (inp.next env (laneAccEval r U' env)) (side'.map (·.eval env)) := by
  unfold rHashCoreFC at h ⊢
  obtain ⟨h1, h2, h3, h4, h5, h6⟩ := h
  have hp := (kindElem_kindOf hbit).symm
  have hHi := rStateHashFC_sound X hX tag _ _ _ _ _ _ _ _ _ _ _ h1 (kindOf (inp.prev.eval env))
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
    rw [rStateHashFC_sound X hX tag _ _ _ _ _ _ _ _ _ _ _ h6 (kindOf (inp.prev.eval env)) .light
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
    rw [rStateHashFC_sound X hX tag _ _ _ _ _ _ _ _ _ _ _ h6 (kindOf (inp.prev.eval env)) kind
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
theorem rHashCoreFC_assume {tag : Fin Q × Fin Q} {inp : In G} {zf : Lin Q}
    {dig dig' : List (Lin Q)} {U' : LaneAccC (RLin Q N) (ELin Q) κ ℓ₀ ℓ₁ s ℓ₂ t N}
    {side side' : List (Lin Q)} {m : ℕ} (h : inp.DependsBelow m)
    (hzf : zf.DependsBelow m) (hdig : ∀ f ∈ dig, f.DependsBelow m)
    (hdig' : ∀ f ∈ dig', f.DependsBelow m) (hU' : LaneAccDepends U' m)
    (hside : ∀ f ∈ side, f.DependsBelow m) (hside' : ∀ f ∈ side', f.DependsBelow m) :
    (rHashCoreFC X G tag inp zf dig dig' U' side side').Assumptions m ∧
      (∀ f ∈ ((rHashCoreFC X G tag inp zf dig dig' U' side side').main.output m).1,
        f.DependsBelow ((rHashCoreFC X G tag inp zf dig dig' U' side side').main.next m)) ∧
      ∀ f ∈ ((rHashCoreFC X G tag inp zf dig dig' U' side side').main.output m).2,
        f.DependsBelow ((rHashCoreFC X G tag inp zf dig dig' U' side side').main.next m) := by
  obtain ⟨hk, hit, hz0, hzi, hzn, hp, hd, hid, -, -, -, -, -, -, -⟩ := h
  have he : ∀ n, m ≤ n → (Lin.ofConst 1 - zf).DependsBelow n :=
    fun n hn => (Lin.dependsBelow_ofConst _ _).sub (hzf.mono hn)
  have hH : ∀ n (i : Lin Q) (z : Fin X.zw → Lin Q) (d d' : Lin Q) (g g' : Fin 4 → Lin Q)
      (pv : Lin Q) (sd : List (Lin Q)), m ≤ n → i.DependsBelow n → (∀ j, (z j).DependsBelow n) →
      d.DependsBelow n → d'.DependsBelow n → (∀ j, (g j).DependsBelow n) →
      (∀ j, (g' j).DependsBelow n) → pv.DependsBelow n → (∀ f ∈ sd, f.DependsBelow n) →
      (rStateHashFC X tag inp.keys i inp.z0 z inp.prev d d' g g' pv sd).Assumptions n ∧
        ∀ f ∈ (rStateHashFC X tag inp.keys i inp.z0 z inp.prev d d' g g' pv sd).main.output n,
          f.DependsBelow
            ((rStateHashFC X tag inp.keys i inp.z0 z inp.prev d d' g g' pv sd).main.next n) :=
    fun n i z d d' g g' pv sd hn hi hz hd hd' hg hg' hpv hsd =>
      rStateHashFC_assume X (fun k j => (hk k j).mono hn) hi (fun j => (hz0 j).mono hn) hz
        (hp.mono hn) hd hd' hg hg' hpv hsd
  have h1 := hH m inp.iter inp.zi inp.depth inp.idle (fun j => dig.getD j 0)
    (fun j => dig'.getD j 0) inp.prev side le_rfl hit hzi hd hid (getD_depends_fin hdig)
    (getD_depends_fin hdig') hp hside
  have hm₁ := (rStateHashFC X tag inp.keys inp.iter inp.z0 inp.zi inp.prev inp.depth inp.idle
    (fun j => dig.getD j 0) (fun j => dig'.getD j 0) inp.prev side).le_next m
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
    (Lin.smul (LaneTwoSlotIVC.kindElem kind) (Lin.ofConst 1 - zf)) side' hm₅
    ((hit.add (Lin.dependsBelow_ofConst _ _)).mono hm₅) (fun j => (hzn j).mono hm₅)
    (h4D.mono (by le_nexts)) h5D (getD_depends_fin (lists_depends_mono h2D (by le_nexts)))
    (fun j => (h3D j).mono (by le_nexts)) ((he _ hm₅).smul _) (lists_depends_mono hside' hm₅)
  unfold rHashCoreFC
  refine ⟨⟨h1.1, h2A, h3A, h4A, h5A, h6.1⟩, ?_, ?_⟩
  · simp only [FormalCircuit.andThen_output, FormalCircuit.andThen_next,
      FormalCircuit.mapOut_output, FormalCircuit.mapOut_next]
    exact lists_depends_mono h1.2 (by le_nexts)
  · simp only [FormalCircuit.andThen_output, FormalCircuit.andThen_next,
      FormalCircuit.mapOut_output, FormalCircuit.mapOut_next]
    exact h6.2

theorem rHashCoreFC_noPre (tag : Fin Q × Fin Q) (inp : In G) (zf : Lin Q)
    (dig dig' : List (Lin Q)) (U' : LaneAccC (RLin Q N) (ELin Q) κ ℓ₀ ℓ₁ s ℓ₂ t N)
    (side side' : List (Lin Q)) :
    (rHashCoreFC X G tag inp zf dig dig' U' side side').NoPre := by
  unfold rHashCoreFC
  refine FormalCircuit.andThen_noPre (rStateHashFC_noPre X _ _ _ _ _ _ _ _ _ _ _ _) fun _ => ?_
  refine FormalCircuit.andThen_noPre (laneAccDigestFC_noPre X.params _) fun _ => ?_
  refine FormalCircuit.andThen_noPre (pickFC_noPre _ _ _) fun _ => ?_
  refine FormalCircuit.andThen_noPre (fun _ _ => trivial) fun _ => ?_
  refine FormalCircuit.andThen_noPre (fun _ _ => trivial) fun _ => ?_
  exact fun n env => rStateHashFC_noPre X _ _ _ _ _ _ _ _ _ _ _ _ n env

/-! ## The side state -/

/-- A kind's side state is well formed: its flag is `0` or `1`, and its accumulator digest is
zero unless the flag is `1`. -/
def SideWf (v : Fin 13 → Fin Q) : Prop :=
  (sideFlag v = 0 ∨ sideFlag v = 1) ∧ ∀ j, sideFlag v = 1 ∨ sideHacc v j = 0

omit [Fact (NonSquare Q r)] in
theorem wfFC_sound {v : Fin 13 → Lin Q} {m : ℕ} {env : Env Q} (h : (wfFC v).Spec m env) :
    SideWf fun j => (v j).eval env := by
  obtain ⟨hb, hz⟩ := h
  refine ⟨hb, fun j => ?_⟩
  obtain ⟨_, hj⟩ := forFC_spec ()
    (fun j : Fin 4 => condEqCircuit (Lin.ofConst 1 - sideFlag v) (sideHacc v j) 0) hz j
  rcases hj with h0 | h0
  · rw [Lin.eval_sub, Lin.eval_ofConst, sub_eq_zero] at h0
    exact Or.inl h0.symm
  · rw [Lin.eval_zero] at h0
    exact Or.inr h0

omit [Fact (NonSquare Q r)] in
theorem wfFC_assume {v : Fin 13 → Lin Q} {m : ℕ} (hv : ∀ j, (v j).DependsBelow m) :
    (wfFC v).Assumptions m :=
  ⟨bitCircuit_assumptions (hv _),
    condEqs_assumptions (b := Lin.ofConst 1 - sideFlag v) (x := sideHacc v) (y := fun _ => 0)
      (((Lin.dependsBelow_ofConst _ _).sub (hv _)).mono (FormalCircuit.le_next _ _))
      (fun _ => (hv _).mono (FormalCircuit.le_next _ _)) fun _ => Lin.dependsBelow_zero _⟩

theorem StmtForms.DependsBelow.mono {S : StmtForms} {m m' : ℕ} (h : S.DependsBelow m)
    (hm : m ≤ m') : S.DependsBelow m' :=
  ⟨fun j => (h.1 j).mono hm, fun j => (h.2.1 j).mono hm, fun j => (h.2.2 j).mono hm⟩

/-- Both side states after the step and the statement depend only on the columns below `k`. -/
def SideOutDepends (o : (Fin 13 → Lin Q) × (Fin 13 → Lin Q) × StmtForms) (k : ℕ) : Prop :=
  (∀ j, (o.1 j).DependsBelow k) ∧ (∀ j, (o.2.1 j).DependsBelow k) ∧ o.2.2.DependsBelow k

omit [Fact (NonSquare Q r)] in
/-- **The side state's rows**: both side states are well formed, and for the selected side state
`sel`, the appended pending digest `pa` and the kind's update at some start, each kind's side
state after the step is the initial one when `e = 0` and otherwise the update's result in the
selected kind and the input's in the other. -/
theorem rSideFC_sound {n : ℕ} (T : RConsts) (M : SideGadget) (p e : Lin Q) (xu : Fin n → Lin Q)
    (sL sR : Fin 13 → Lin Q) (F : M.Form) {m : ℕ} {env : Env Q}
    (h : (rSideFC T M p e xu sL sR F).Spec m env) :
    SideWf (fun j => (sL j).eval env) ∧ SideWf (fun j => (sR j).eval env) ∧
      ∃ (sel : Fin 13 → Lin Q) (pa : Fin 4 → Lin Q) (m' : ℕ),
        (∀ j, (sel j).eval env =
          (sL j).eval env + p.eval env * ((sR j).eval env - (sL j).eval env)) ∧
        (fun j => (pa j).eval env) = Duplex.digestOf (Duplex.hash Duplex.v1 T.pend
          (1 :: (List.ofFn (fun j => (sidePend sel j).eval env) ++
            List.ofFn fun j => (xu j).eval env)) 4) ∧
        (M.fc F p e sel pa).Spec m' env ∧
        ((rSideFC T M p e xu sL sR F).main.output m).2.2 =
          ((M.fc F p e sel pa).main.output m').2 ∧
        (∀ j, (((rSideFC T M p e xu sL sR F).main.output m).1 j).eval env =
          sideInit T .light j + e.eval env *
            ((((M.fc F p e sel pa).main.output m').1 j).eval env + p.eval env *
              ((sL j).eval env - (((M.fc F p e sel pa).main.output m').1 j).eval env) -
              sideInit T .light j)) ∧
        ∀ j, (((rSideFC T M p e xu sL sR F).main.output m).2.1 j).eval env =
          sideInit T .refresh j + e.eval env *
            ((sR j).eval env + p.eval env *
              ((((M.fc F p e sel pa).main.output m').1 j).eval env - (sR j).eval env) -
              sideInit T .refresh j) := by
  unfold rSideFC at h ⊢
  obtain ⟨h1, h2, h3, h4, h5, h6, h7, h8, h9⟩ := h
  simp only [FormalCircuit.andThen_output, FormalCircuit.mapOut_output]
  have w1 := wfFC_sound h1
  have w2 := wfFC_sound h2
  clear h1 h2
  generalize (wfFC sL).main.next m = m₁ at *
  generalize (wfFC sR).main.next m₁ = m₂ at *
  have hsel := pickFC_sound _ _ _ h3
  clear h3
  generalize (pickFC p sL sR).main.output m₂ = sel at *
  generalize (pickFC p sL sR).main.next m₂ = m₃ at *
  have hpa := digestFC_sound _ _ h4
  clear h4
  generalize (digestFC T.pend
    (Lin.ofConst 1 :: (List.ofFn (sidePend sel) ++ List.ofFn xu))).main.output m₃ = pa at *
  generalize (digestFC T.pend
    (Lin.ofConst 1 :: (List.ofFn (sidePend sel) ++ List.ofFn xu))).main.next m₃ = m₄ at *
  have h6' := pickFC_sound _ _ _ h6
  have h7' := pickFC_sound _ _ _ h7
  have h8' := pickFC_sound _ _ _ h8
  have h9' := pickFC_sound e (constForms (sideInit T .refresh)) _ h9
  refine ⟨w1, w2, sel, pa, m₄, hsel, ?_, h5, rfl, fun j => ?_, fun j => ?_⟩
  · rw [hpa]
    simp only [List.map_cons, List.map_append, List.map_ofFn, Lin.eval_ofConst]
    rfl
  · rw [h8' j, h6' j]
    simp only [constForms, Lin.eval_ofConst]
  · rw [h9' j, h7' j]
    simp only [constForms, Lin.eval_ofConst]

omit [Fact (NonSquare Q r)] in
theorem rSideFC_assume {n : ℕ} {T : RConsts} {M : SideGadget} {p e : Lin Q} {xu : Fin n → Lin Q}
    {sL sR : Fin 13 → Lin Q} {F : M.Form} {m : ℕ} (hp : p.DependsBelow m)
    (he : e.DependsBelow m) (hxu : ∀ j, (xu j).DependsBelow m)
    (hL : ∀ j, (sL j).DependsBelow m) (hR : ∀ j, (sR j).DependsBelow m) (hF : M.Depends F m) :
    (rSideFC T M p e xu sL sR F).Assumptions m ∧
      SideOutDepends ((rSideFC T M p e xu sL sR F).main.output m)
        ((rSideFC T M p e xu sL sR F).main.next m) := by
  unfold rSideFC
  refine FormalCircuit.andThen_assume (D₁ := fun _ _ => True) (D₂ := SideOutDepends)
    ⟨wfFC_assume hL, trivial⟩ fun _ m₁ h₁ _ => ?_
  refine FormalCircuit.andThen_assume (D₁ := fun _ k => m₁ ≤ k) (D₂ := SideOutDepends)
    ⟨wfFC_assume fun j => (hR j).mono h₁, FormalCircuit.le_next _ _⟩ fun _ m₂ _ h₂' => ?_
  have h₂ := le_trans h₁ h₂'
  have a3 := pickFC_assumptions (hp.mono h₂) (fun j => (hL j).mono h₂) fun j => (hR j).mono h₂
  refine FormalCircuit.andThen_assume
    (D₁ := fun (g : Fin 13 → Lin Q) k => (∀ j, (g j).DependsBelow k) ∧ m₂ ≤ k)
    (D₂ := SideOutDepends) ⟨a3.1, a3.2, FormalCircuit.le_next _ _⟩ fun sel m₃ _ hs => ?_
  obtain ⟨hsel, h₃'⟩ := hs
  have h₃ := le_trans h₂ h₃'
  have a4 := digestFC_assume (tag := T.pend)
    (xs := Lin.ofConst 1 :: (List.ofFn (sidePend sel) ++ List.ofFn xu)) (n := m₃) fun f hf => by
      rcases List.mem_cons.mp hf with rfl | hf
      · exact Lin.dependsBelow_ofConst _ _
      · rcases List.mem_append.mp hf with hf | hf
        · obtain ⟨j, rfl⟩ := List.mem_ofFn.mp hf
          exact hsel _
        · obtain ⟨j, rfl⟩ := List.mem_ofFn.mp hf
          exact (hxu j).mono h₃
  refine FormalCircuit.andThen_assume
    (D₁ := fun (g : Fin 4 → Lin Q) k => (∀ j, (g j).DependsBelow k) ∧ m₃ ≤ k)
    (D₂ := SideOutDepends) ⟨a4.1, a4.2, FormalCircuit.le_next _ _⟩ fun pa m₄ _ hpa => ?_
  obtain ⟨hpa, h₄'⟩ := hpa
  have h₄ := le_trans h₃ h₄'
  have a5 := M.assumptions (M.mono _ _ _ hF h₄) (hp.mono h₄) (he.mono h₄)
    (fun j => (hsel j).mono h₄') hpa
  refine FormalCircuit.andThen_assume
    (D₁ := fun (mo : (Fin 13 → Lin Q) × StmtForms) k =>
      ((∀ j, (mo.1 j).DependsBelow k) ∧ mo.2.DependsBelow k) ∧ m₄ ≤ k)
    (D₂ := SideOutDepends) ⟨a5.1, ⟨a5.2.1, a5.2.2⟩, FormalCircuit.le_next _ _⟩
    fun mo m₅ _ hmo => ?_
  obtain ⟨⟨hmo1, hmo2⟩, h₅'⟩ := hmo
  have h₅ := le_trans h₄ h₅'
  have a6 := pickFC_assumptions (p := p) (x := mo.1) (y := sL) (hp.mono h₅) hmo1
    fun j => (hL j).mono h₅
  refine FormalCircuit.andThen_assume
    (D₁ := fun (g : Fin 13 → Lin Q) k => (∀ j, (g j).DependsBelow k) ∧ m₅ ≤ k)
    (D₂ := SideOutDepends) ⟨a6.1, a6.2, FormalCircuit.le_next _ _⟩ fun nL m₆ _ hnL => ?_
  obtain ⟨hnL, h₆'⟩ := hnL
  have h₆ := le_trans h₅ h₆'
  have a7 := pickFC_assumptions (p := p) (x := sR) (y := mo.1) (hp.mono h₆)
    (fun j => (hR j).mono h₆) fun j => (hmo1 j).mono h₆'
  refine FormalCircuit.andThen_assume
    (D₁ := fun (g : Fin 13 → Lin Q) k => (∀ j, (g j).DependsBelow k) ∧ m₆ ≤ k)
    (D₂ := SideOutDepends) ⟨a7.1, a7.2, FormalCircuit.le_next _ _⟩ fun nR m₇ _ hnR => ?_
  obtain ⟨hnR, h₇'⟩ := hnR
  have h₇ := le_trans h₆ h₇'
  have a8 := pickFC_assumptions (p := e) (x := constForms (sideInit T .light)) (y := nL)
    (he.mono h₇) (fun j => Lin.dependsBelow_ofConst _ _) fun j => (hnL j).mono h₇'
  refine FormalCircuit.andThen_assume
    (D₁ := fun (g : Fin 13 → Lin Q) k => (∀ j, (g j).DependsBelow k) ∧ m₇ ≤ k)
    (D₂ := SideOutDepends) ⟨a8.1, a8.2, FormalCircuit.le_next _ _⟩ fun oL m₈ _ hoL => ?_
  obtain ⟨hoL, h₈'⟩ := hoL
  have h₈ := le_trans h₇ h₈'
  have a9 := pickFC_assumptions (p := e) (x := constForms (sideInit T .refresh)) (y := nR)
    (he.mono h₈) (fun j => Lin.dependsBelow_ofConst _ _) fun j => (hnR j).mono h₈'
  exact ⟨a9.1, fun j => (hoL j).mono (FormalCircuit.le_next _ _), a9.2,
    hmo2.mono (le_trans h₆' (le_trans h₇' (le_trans h₈' (FormalCircuit.le_next _ _))))⟩

/-! ## The step circuit -/

/-- **What the rows of variant R's step circuit give** at `env`, with the circuit's outputs
`out`: the two-slot circuit's guards, fold and checks, well-formed side states, and for some
selected side state, appended pending digest and start of the kind's update, the update's rows,
its statement as the exported one, and the two public states as DR-008's hashes of the two-slot
scheme's elements with the side states before and after the step. -/
structure RStepFacts (T : RConsts) (M : SideGadget) (inp : In G) (sL sR : Fin 13 → Lin Q)
    (F : M.Form) (env : Env Q) (out : Out X × StmtForms) : Prop where
  succ : (inp.iter.eval env).val + 1 < Q
  bit : inp.prev.eval env = 0 ∨ inp.prev.eval env = 1
  depth : inp.iter.eval env ≠ 0 → G.Depth (inp.depth.eval env).val
  base : inp.iter.eval env = 0 → laneAccEval r out.1.U env = laneInitAcc
  fold : inp.iter.eval env ≠ 0 → inp.folded env = some (laneAccEval r out.1.U env)
  wfL : SideWf fun j => (sL j).eval env
  wfR : SideWf fun j => (sR j).eval env
  zNext : out.1.zNext = inp.zNext
  start : inp.iter.eval env = 0 → ∀ j, (inp.zi j).eval env = (inp.z0 j).eval env
  link : inp.iter.eval env ≠ 0 → ∀ j : Fin X.w,
    (inp.xu (Fin.natAdd X.w j)).eval env = (inp.sIn j).eval env
  x : (fun j => (inp.sOut j).eval env) = fun j => (out.1.x j).eval env
  side : ∃ (e : Lin Q) (sel : Fin 13 → Lin Q) (pa : Fin 4 → Lin Q) (m' : ℕ)
      (oL oR : Fin 13 → Lin Q),
    e.eval env = (if inp.iter.eval env = 0 then 0 else 1) ∧
    (∀ j, (sel j).eval env =
      (sL j).eval env + inp.prev.eval env * ((sR j).eval env - (sL j).eval env)) ∧
    (fun j => (pa j).eval env) = Duplex.digestOf (Duplex.hash Duplex.v1 T.pend
      (1 :: (List.ofFn (fun j => (sidePend sel j).eval env) ++
        List.ofFn fun j => (inp.xu j).eval env)) 4) ∧
    (M.fc F inp.prev e sel pa).Spec m' env ∧
    out.2 = ((M.fc F inp.prev e sel pa).main.output m').2 ∧
    (∀ j, (oL j).eval env = sideInit T .light j + e.eval env *
      ((((M.fc F inp.prev e sel pa).main.output m').1 j).eval env + inp.prev.eval env *
        ((sL j).eval env - (((M.fc F inp.prev e sel pa).main.output m').1 j).eval env) -
        sideInit T .light j)) ∧
    (∀ j, (oR j).eval env = sideInit T .refresh j + e.eval env *
      ((sR j).eval env + inp.prev.eval env *
        ((((M.fc F inp.prev e sel pa).main.output m').1 j).eval env - (sR j).eval env) -
        sideInit T .refresh j)) ∧
    (fun j => (inp.sIn j).eval env) = rHashVal X T.state (inp.prior env)
      (sideElems (fun j => (sL j).eval env) fun j => (sR j).eval env) ∧
    (fun j => (inp.sOut j).eval env) =
      rHashVal X T.state (inp.next env (laneAccEval r out.1.U env))
        (sideElems (fun j => (oL j).eval env) fun j => (oR j).eval env)

/-- **The rows of variant R's step circuit give `RStepFacts`.** -/
theorem rStepFC_sound (hX : X.sponge = Duplex.v1) (T : RConsts) (M : SideGadget) (inp : In G)
    (sL sR : Fin 13 → Lin Q) (F : M.Form) (m : ℕ) (env : Env Q)
    (h : (rStepFC X G T M inp sL sR F).Spec m env) :
    RStepFacts X G T M inp sL sR F env ((rStepFC X G T M inp sL sR F).main.output m) := by
  unfold rStepFC at h ⊢
  obtain ⟨hA, hB, hC, hD, hE⟩ := h
  obtain ⟨hz, hsucc, hbit, hdepth⟩ := guardsFC_sound X G inp hA
  simp only [FormalCircuit.andThen_output, FormalCircuit.mapOut_output]
  clear hA
  generalize (guardsFC X G inp).main.output m = zf at *
  generalize (guardsFC X G inp).main.next m = m₁ at *
  obtain ⟨hdig, hdig', hbase, hstep⟩ := foldFC_sound X G inp zf hB hbit
  clear hB
  generalize (foldFC X G inp zf).main.output m₁ = f at *
  generalize (foldFC X G inp zf).main.next m₁ = m₂ at *
  obtain ⟨wL, wR, sel, pa, m', hsel, hpa, hmid, hS, hoL, hoR⟩ :=
    rSideFC_sound T M inp.prev (Lin.ofConst 1 - zf) inp.xu sL sR F hC
  clear hC
  generalize (rSideFC T M inp.prev (Lin.ofConst 1 - zf) inp.xu sL sR F).main.output m₂ = sd at *
  generalize (rSideFC T M inp.prev (Lin.ofConst 1 - zf) inp.xu sL sR F).main.next m₂ = m₃ at *
  obtain ⟨hhi, hxo⟩ := rHashCoreFC_sound X G hX T.state inp zf f.1 f.2.1 f.2.2 _ _ hD hbit hz
    hdig hdig' (fun h0 => hbase (by rw [hz, ite_eq_left h0])) hdepth
  clear hD
  generalize (rHashCoreFC X G T.state inp zf f.1 f.2.1 f.2.2 (sideElems sL sR)
    (sideElems sd.1 sd.2.1)).main.output m₃ = hx at *
  generalize (rHashCoreFC X G T.state inp zf f.1 f.2.1 f.2.2 (sideElems sL sR)
    (sideElems sd.1 sd.2.1)).main.next m₃ = m₄ at *
  obtain ⟨hzz, hxu, hsIn, hsOut⟩ := checksFC_sound X G inp zf hx.1 hx.2 hE
  have he : (Lin.ofConst 1 - zf).eval env = if inp.iter.eval env = 0 then 0 else 1 := by
    rw [Lin.eval_sub, Lin.eval_ofConst, hz]
    by_cases h0 : inp.iter.eval env = 0
    · rw [ite_eq_left h0, ite_eq_left h0, sub_self]
    · rw [ite_eq_right h0, ite_eq_right h0, sub_zero]
  rw [map_sideElems] at hhi hxo
  exact ⟨hsucc, hbit, hdepth, fun h0 => hbase (by rw [hz, ite_eq_left h0]),
    fun h0 => hstep (by rw [hz, ite_eq_right h0]) (hdepth h0), wL, wR, rfl,
    fun h0 j => hzz (by rw [hz, ite_eq_left h0]; exact one_ne_zero_Q) j,
    fun h0 j => (hxu (by rw [he, ite_eq_right h0]; exact one_ne_zero_Q) j).trans (hsIn j).symm,
    funext hsOut, _, sel, pa, m', sd.1, sd.2.1, he, hsel, hpa, hmid, hS, hoL, hoR,
    (funext hsIn).trans hhi, (funext hsOut).trans hxo⟩

/-- The outputs of variant R's step circuit depend only on the columns below `k`. -/
def ROutDepends (out : Out X × StmtForms) (k : ℕ) : Prop :=
  out.1.DependsBelow k ∧ out.2.DependsBelow k

set_option maxRecDepth 20000 in
/-- The assumptions of variant R's step circuit hold for inputs that depend only on the columns
below its start, and its outputs depend only on the columns below its end. -/
theorem rStepFC_assume {T : RConsts} {M : SideGadget} {inp : In G} {sL sR : Fin 13 → Lin Q}
    {F : M.Form} {m : ℕ} (h : inp.DependsBelow m) (hL : ∀ j, (sL j).DependsBelow m)
    (hR : ∀ j, (sR j).DependsBelow m) (hF : M.Depends F m) :
    (rStepFC X G T M inp sL sR F).Assumptions m ∧
      ROutDepends X ((rStepFC X G T M inp sL sR F).main.output m)
        ((rStepFC X G T M inp sL sR F).main.next m) := by
  unfold rStepFC
  refine FormalCircuit.andThen_assume (D₁ := fun (zf : Lin Q) k => zf.DependsBelow k)
    (D₂ := ROutDepends X) (guardsFC_assumptions X G h) fun zf m₁ h₁ hzf => ?_
  obtain ⟨hfA, hfD, hfD', hfU⟩ := foldFC_assumptions X G (h.mono h₁) hzf
  refine FormalCircuit.andThen_assume
    (D₁ := fun (f : List (Lin Q) × List (Lin Q) × LaneAccC (RLin Q N) (ELin Q) κ ℓ₀ ℓ₁ s ℓ₂ t N)
      k => ((∀ g ∈ f.1, g.DependsBelow k) ∧ (∀ g ∈ f.2.1, g.DependsBelow k) ∧
        LaneAccDepends f.2.2 k) ∧ m₁ ≤ k)
    (D₂ := ROutDepends X) ⟨hfA, ⟨hfD, hfD', hfU⟩, FormalCircuit.le_next _ _⟩
    fun f m₂ _ hf => ?_
  obtain ⟨⟨hf1, hf2, hfU⟩, h₂'⟩ := hf
  have h₂ := le_trans h₁ h₂'
  have hinp₂ := h.mono h₂
  have he : ∀ k, m₁ ≤ k → (Lin.ofConst 1 - zf).DependsBelow k :=
    fun k hk => (Lin.dependsBelow_ofConst _ _).sub (hzf.mono hk)
  have a3 := rSideFC_assume (T := T) (M := M) (F := F) hinp₂.2.2.2.2.2.1 (he _ h₂')
    hinp₂.2.2.2.2.2.2.2.2.2.2.2.1 (fun j => (hL j).mono h₂) (fun j => (hR j).mono h₂)
    (M.mono _ _ _ hF h₂)
  refine FormalCircuit.andThen_assume
    (D₁ := fun (sd : (Fin 13 → Lin Q) × (Fin 13 → Lin Q) × StmtForms) k =>
      SideOutDepends sd k ∧ m₂ ≤ k)
    (D₂ := ROutDepends X) ⟨a3.1, a3.2, FormalCircuit.le_next _ _⟩ fun sd m₃ _ hsd => ?_
  obtain ⟨⟨hsd1, hsd2, hsd3⟩, h₃'⟩ := hsd
  have h₃ := le_trans h₂ h₃'
  have a4 := rHashCoreFC_assume X G (tag := T.state) (h.mono h₃)
    (hzf.mono (le_trans h₂' h₃')) (lists_depends_mono hf1 h₃') (lists_depends_mono hf2 h₃')
    (hfU.mono h₃') (sideElems_depends (fun j => (hL j).mono h₃) fun j => (hR j).mono h₃)
    (sideElems_depends hsd1 hsd2)
  refine FormalCircuit.andThen_assume
    (D₁ := fun (hx : List (Lin Q) × List (Lin Q)) k =>
      ((∀ g ∈ hx.1, g.DependsBelow k) ∧ ∀ g ∈ hx.2, g.DependsBelow k) ∧ m₃ ≤ k)
    (D₂ := ROutDepends X) ⟨a4.1, ⟨a4.2.1, a4.2.2⟩, FormalCircuit.le_next _ _⟩
    fun hx m₄ _ hhx => ?_
  obtain ⟨⟨hx1, hx2⟩, h₄'⟩ := hhx
  have h₄ := le_trans h₃ h₄'
  have a5 := checksFC_assumptions X G (h.mono h₄) (hzf.mono (le_trans h₂' (le_trans h₃' h₄')))
    hx1 hx2
  have hn := (checksFC X G inp zf hx.1 hx.2).le_next m₄
  exact ⟨a5, ⟨fun j => ((h.mono h₄).2.2.2.2.1 j).mono hn,
    LaneAccDepends.mono hfU (le_trans h₃' (le_trans h₄' hn)),
    fun j => (Lin.getD_depends hx2 j).mono hn⟩, hsd3.mono (le_trans h₄' hn)⟩

/-! ## The light kind's update -/

/-- A kind's update's results depend only on the columns below `k`. -/
def MidOutDepends (o : (Fin 13 → Lin Q) × StmtForms) (k : ℕ) : Prop :=
  (∀ j, (o.1 j).DependsBelow k) ∧ o.2.DependsBelow k

omit [Fact (NonSquare Q r)] in
theorem sideOf_depends {pend hacc exp : Fin 4 → Lin Q} {flag : Lin Q} {k : ℕ}
    (hp : ∀ j, (pend j).DependsBelow k) (hf : flag.DependsBelow k)
    (hh : ∀ j, (hacc j).DependsBelow k) (he : ∀ j, (exp j).DependsBelow k) :
    ∀ j, (sideOf pend flag hacc exp j).DependsBelow k := by
  intro j
  unfold sideOf
  split_ifs
  exacts [hp _, hf, hh _, he _]

/-- **The light kind's update of the side state**, with no input of its own. -/
def lightSide : SideGadget where
  Val := Unit
  Form := Unit
  width := 0
  coord _ _ := 0
  forms _ := ()
  Depends _ _ := True
  fc _ _ _ sel pa := lightMidFC sel pa
  depends _ := trivial
  mono _ _ _ _ _ := trivial
  assumptions _ _ _ hsel hpa :=
    ⟨trivial, sideOf_depends hpa (hsel _) (fun _ => hsel _) fun _ => hsel _,
      fun _ => Lin.dependsBelow_zero _, fun _ => Lin.dependsBelow_zero _,
      fun _ => Lin.dependsBelow_zero _⟩

/-! ## The refresh kind's update -/

section Refresh

attribute [local instance] fact_five_lt_v1

variable [Fact (TowerNonSquare Q r)] {m' κ' k' ν lam l₂ sp tq ρ : ℕ}
  {Z : CompiledStep (ZMod Q) (Fq4 Q r) 4 m' κ' k' ν lam l₂ sp tq ρ}

omit [Fact (NonSquare Q r)] [Fact (TowerNonSquare Q r)] in
theorem accInst_depends_mono {d m' κ' ν : ℕ} {a : AccInstForms d m' κ' ν} {n n' : ℕ}
    (h : a.DependsBelow n) (hn : n ≤ n') : a.DependsBelow n' :=
  ⟨fun j => (h.1 j).mono hn, h.2.mono hn⟩

omit [Fact (NonSquare Q r)] [Fact (TowerNonSquare Q r)] in
theorem accInst_depends {d m' κ' ν : ℕ} {a : AccInstForms d m' κ' ν} {k : ℕ}
    (h : a.DependsBelow k) : ∀ f ∈ List.ofFn a.root ++ a.claim.enc, f.DependsBelow k := by
  intro f hf
  rcases List.mem_append.mp hf with hf | hf
  · obtain ⟨j, rfl⟩ := List.mem_ofFn.mp hf
    exact h.1 j
  · exact h.2.mem_enc hf

omit [Fact (NonSquare Q r)] [Fact (TowerNonSquare Q r)] in
set_option maxRecDepth 20000 in
/-- The assumptions of the refresh update without a check hold for inputs that depend only on
the columns below its start, when those of `V` hold from every later start. -/
theorem refreshCoreFC_assume {w κ' d m' ν : ℕ} (T : RConsts) {xs : Fin w → Fin κ' → Lin Q}
    {old new : AccInstForms d m' κ' ν} {V : FormalCircuit Q Unit} {p e : Lin Q}
    {sel : Fin 13 → Lin Q} {pa : Fin 4 → Lin Q} {m : ℕ} (hxs : ∀ j c, (xs j c).DependsBelow m)
    (hold : old.DependsBelow m) (hnew : new.DependsBelow m)
    (hV : ∀ k, m ≤ k → V.Assumptions k) (hp : p.DependsBelow m)
    (he : e.DependsBelow m) (hsel : ∀ j, (sel j).DependsBelow m)
    (hpa : ∀ j, (pa j).DependsBelow m) :
    (refreshCoreFC T xs old new V p e sel pa).Assumptions m ∧
      MidOutDepends ((refreshCoreFC T xs old new V p e sel pa).main.output m)
        ((refreshCoreFC T xs old new V p e sel pa).main.next m) := by
  unfold refreshCoreFC
  have a1 := chainFC_assume T.pend ((List.ofFn xs).map List.ofFn) (constForms T.pnone) m
    (fun j => Lin.dependsBelow_ofConst _ _) fun x hx f hf => by
      obtain ⟨y, hy, rfl⟩ := List.mem_map.mp hx
      obtain ⟨j, rfl⟩ := List.mem_ofFn.mp hy
      obtain ⟨c, rfl⟩ := List.mem_ofFn.mp hf
      exact hxs j c
  refine FormalCircuit.andThen_assume
    (D₁ := fun (g : Fin 4 → Lin Q) k => ∀ j, (g j).DependsBelow k) (D₂ := MidOutDepends) a1
    fun cd m₁ h₁ hcd => ?_
  have a2 := digestFC_assume (tag := T.acc)
    (xs := List.ofFn old.root ++ old.claim.enc) (n := m₁) (accInst_depends (accInst_depends_mono hold h₁))
  refine FormalCircuit.andThen_assume
    (D₁ := fun (g : Fin 4 → Lin Q) k => (∀ j, (g j).DependsBelow k) ∧ m₁ ≤ k)
    (D₂ := MidOutDepends) ⟨a2.1, a2.2, FormalCircuit.le_next _ _⟩ fun ho m₂ _ hho => ?_
  obtain ⟨hho, h₂'⟩ := hho
  have h₂ := le_trans h₁ h₂'
  have a3 := digestFC_assume (tag := T.acc) (xs := List.ofFn new.root ++ new.claim.enc)
    (n := m₂) (accInst_depends (accInst_depends_mono hnew h₂))
  refine FormalCircuit.andThen_assume
    (D₁ := fun (g : Fin 4 → Lin Q) k => (∀ j, (g j).DependsBelow k) ∧ m₂ ≤ k)
    (D₂ := MidOutDepends) ⟨a3.1, a3.2, FormalCircuit.le_next _ _⟩ fun hn m₃ _ hhn => ?_
  obtain ⟨hhn, h₃'⟩ := hhn
  have h₃ := le_trans h₂ h₃'
  have a4 := digestFC_assume (tag := T.exp)
    (xs := Lin.ofConst 1 :: p :: (List.ofFn (sideExp sel) ++
      (List.ofFn cd ++ (List.ofFn ho ++ List.ofFn hn)))) (n := m₃) fun f hf => by
      simp only [List.mem_cons, List.mem_append, List.mem_ofFn] at hf
      rcases hf with rfl | rfl | ⟨j, rfl⟩ | ⟨j, rfl⟩ | ⟨j, rfl⟩ | ⟨j, rfl⟩
      · exact Lin.dependsBelow_ofConst _ _
      · exact hp.mono h₃
      · exact (hsel _).mono h₃
      · exact (hcd j).mono (le_trans h₂' h₃')
      · exact (hho j).mono h₃'
      · exact hhn j
  refine FormalCircuit.andThen_assume
    (D₁ := fun (g : Fin 4 → Lin Q) k => (∀ j, (g j).DependsBelow k) ∧ m₃ ≤ k)
    (D₂ := MidOutDepends) ⟨a4.1, a4.2, FormalCircuit.le_next _ _⟩ fun ex m₄ _ hex => ?_
  obtain ⟨hex, h₄'⟩ := hex
  have h₄ := le_trans h₃ h₄'
  have c₄ : m₁ ≤ m₄ := le_trans h₂' (le_trans h₃' h₄')
  have a5 := condEqs_assumptions (b := e) (x := cd) (y := pa) (he.mono h₄)
    (fun j => (hcd j).mono c₄) fun j => (hpa j).mono h₄
  refine FormalCircuit.andThen_assume (D₁ := fun _ k => m₄ ≤ k) (D₂ := MidOutDepends)
    ⟨a5, FormalCircuit.le_next _ _⟩ fun _ m₅ _ h₅' => ?_
  have h₅ := le_trans h₄ h₅'
  have a6 := select_assumptions (he.mono h₅) ((hsel ⟨4, by omega⟩).mono h₅)
    (Lin.dependsBelow_zero m₅)
  refine FormalCircuit.andThen_assume (D₁ := fun (f : Lin Q) k => f.DependsBelow k ∧ m₅ ≤ k)
    (D₂ := MidOutDepends) ⟨a6.1, a6.2, FormalCircuit.le_next _ _⟩ fun ef m₆ _ hef => ?_
  obtain ⟨hef, h₆'⟩ := hef
  have h₆ := le_trans h₅ h₆'
  have a7 := condEqs_assumptions (b := ef) (x := ho) (y := sideHacc sel) hef
    (fun j => (hho j).mono (le_trans h₃' (le_trans h₄' (le_trans h₅' h₆'))))
    fun j => (hsel _).mono h₆
  refine FormalCircuit.andThen_assume (D₁ := fun _ k => m₆ ≤ k) (D₂ := MidOutDepends)
    ⟨a7, FormalCircuit.le_next _ _⟩ fun _ m₇ _ h₇' => ?_
  have h₇ := le_trans h₆ h₇'
  have hn := V.le_next m₇
  have c₇ : m₄ ≤ V.main.next m₇ := le_trans h₅' (le_trans h₆' (le_trans h₇' hn))
  exact ⟨hV m₇ h₇,
    sideOf_depends (fun _ => Lin.dependsBelow_ofConst _ _) (Lin.dependsBelow_ofConst _ _)
      (fun j => (hhn j).mono (le_trans h₄' c₇)) fun j => (hex j).mono c₇,
    fun j => (hcd j).mono (le_trans c₄ c₇), fun j => (hho j).mono (le_trans h₃' (le_trans h₄' c₇)),
    fun j => (hhn j).mono (le_trans h₄' c₇)⟩

omit [Fact (NonSquare Q r)] [Fact (TowerNonSquare Q r)] in
/-- **The rows of the refresh update without a check**: the statement's digests are the chain
digest of the public inputs and the accumulator hashes of the old and the new accumulator's
elements; the side state after the fold has the empty pending digest, the flag `1` with the new
digest, and the export hash of the statement after the selected export digest; with `e = 1` the
statement's pending digest is `pa` and, with the selected flag `1`, its old digest is the
selected accumulator digest; and the rows of `V` hold from some start. -/
theorem refreshCoreFC_sound {w κ' d m' ν : ℕ} (T : RConsts) (xs : Fin w → Fin κ' → Lin Q)
    (old new : AccInstForms d m' κ' ν) (V : FormalCircuit Q Unit) (p e : Lin Q)
    (sel : Fin 13 → Lin Q) (pa : Fin 4 → Lin Q) {m : ℕ} {env : Env Q}
    (h : (refreshCoreFC T xs old new V p e sel pa).Spec m env) :
    (fun j => (((refreshCoreFC T xs old new V p e sel pa).main.output m).2.pend j).eval env) =
        chainVal T.pend T.pnone (List.ofFn fun j => List.ofFn fun c => (xs j c).eval env) ∧
      (fun j => (((refreshCoreFC T xs old new V p e sel pa).main.output m).2.old j).eval env) =
        Duplex.digestOf (Duplex.hash Duplex.v1 T.acc
          ((List.ofFn old.root ++ old.claim.enc).map (·.eval env)) 4) ∧
      (fun j => (((refreshCoreFC T xs old new V p e sel pa).main.output m).2.new j).eval env) =
        Duplex.digestOf (Duplex.hash Duplex.v1 T.acc
          ((List.ofFn new.root ++ new.claim.enc).map (·.eval env)) 4) ∧
      (∃ ex : Fin 4 → Lin Q,
        ((refreshCoreFC T xs old new V p e sel pa).main.output m).1 =
          sideOf (constForms T.pnone) (Lin.ofConst 1)
            ((refreshCoreFC T xs old new V p e sel pa).main.output m).2.new ex ∧
        (fun j => (ex j).eval env) = Duplex.digestOf (Duplex.hash Duplex.v1 T.exp
          (1 :: p.eval env :: (List.ofFn (fun j => (sideExp sel j).eval env) ++
            (List.ofFn (fun j =>
                (((refreshCoreFC T xs old new V p e sel pa).main.output m).2.pend j).eval env) ++
              (List.ofFn (fun j =>
                (((refreshCoreFC T xs old new V p e sel pa).main.output m).2.old j).eval env) ++
              List.ofFn fun j =>
                (((refreshCoreFC T xs old new V p e sel pa).main.output m).2.new j).eval
                  env)))) 4)) ∧
      (e.eval env = 1 → ∀ j,
        (((refreshCoreFC T xs old new V p e sel pa).main.output m).2.pend j).eval env =
          (pa j).eval env) ∧
      (e.eval env = 1 → (sideFlag sel).eval env = 1 → ∀ j,
        (((refreshCoreFC T xs old new V p e sel pa).main.output m).2.old j).eval env =
          (sideHacc sel j).eval env) ∧
      ∃ k, V.Spec k env := by
  unfold refreshCoreFC at h ⊢
  obtain ⟨h1, h2, h3, h4, h5, h6, h7, h8⟩ := h
  simp only [FormalCircuit.andThen_output, FormalCircuit.mapOut_output]
  have e1 := chainFC_sound _ _ _ h1
  clear h1
  generalize (chainFC T.pend (constForms T.pnone)
    ((List.ofFn xs).map List.ofFn)).main.output m = cd at *
  generalize (chainFC T.pend (constForms T.pnone)
    ((List.ofFn xs).map List.ofFn)).main.next m = m₁ at *
  have e2 := digestFC_sound _ _ h2
  clear h2
  generalize (digestFC T.acc (List.ofFn old.root ++ old.claim.enc)).main.output m₁ = ho at *
  generalize (digestFC T.acc (List.ofFn old.root ++ old.claim.enc)).main.next m₁ = m₂ at *
  have e3 := digestFC_sound _ _ h3
  clear h3
  generalize (digestFC T.acc (List.ofFn new.root ++ new.claim.enc)).main.output m₂ = hn at *
  generalize (digestFC T.acc (List.ofFn new.root ++ new.claim.enc)).main.next m₂ = m₃ at *
  have e4 := digestFC_sound _ _ h4
  clear h4
  generalize (digestFC T.exp (Lin.ofConst 1 :: p :: (List.ofFn (sideExp sel) ++
    (List.ofFn cd ++ (List.ofFn ho ++ List.ofFn hn))))).main.output m₃ = ex at *
  generalize (digestFC T.exp (Lin.ofConst 1 :: p :: (List.ofFn (sideExp sel) ++
    (List.ofFn cd ++ (List.ofFn ho ++ List.ofFn hn))))).main.next m₃ = m₄ at *
  have c5 := forFC_spec () (fun j : Fin 4 => condEqCircuit e (cd j) (pa j)) h5
  clear h5
  generalize (forFC () fun j : Fin 4 => condEqCircuit e (cd j) (pa j)).main.next m₄ = m₅ at *
  have e6 : ((selectCircuit e (sideFlag sel) 0).main.output m₅).eval env =
      (0 : Lin Q).eval env + e.eval env * ((sideFlag sel).eval env - (0 : Lin Q).eval env) := h6
  clear h6
  generalize (selectCircuit e (sideFlag sel) 0).main.output m₅ = ef at *
  generalize (selectCircuit e (sideFlag sel) 0).main.next m₅ = m₆ at *
  have c7 := forFC_spec () (fun j : Fin 4 => condEqCircuit ef (ho j) (sideHacc sel j)) h7
  clear h7
  generalize (forFC () fun j : Fin 4 =>
    condEqCircuit ef (ho j) (sideHacc sel j)).main.next m₆ = m₇ at *
  refine ⟨?_, e2, e3, ⟨ex, rfl, ?_⟩, fun he j => ?_, fun he hf j => ?_, m₇, h8⟩
  · rw [e1]
    simp only [constForms, Lin.eval_ofConst, List.map_ofFn, Function.comp_def]
  · rw [e4]
    simp only [List.map_cons, List.map_append, List.map_ofFn, Lin.eval_ofConst]
    rfl
  · obtain ⟨_, hj⟩ := c5 j
    rcases hj with h0 | h0
    · exact absurd (he.symm.trans h0) one_ne_zero_Q
    · exact h0
  · obtain ⟨_, hj⟩ := c7 j
    rcases hj with h0 | h0
    · rw [e6, he, hf, Lin.eval_zero, sub_zero, one_mul, zero_add] at h0
      exact absurd h0 one_ne_zero_Q
    · exact h0

omit [Fact (NonSquare Q r)] [Fact (TowerNonSquare Q r)] in
theorem kOfVec_depends {f : Fin 4 → Lin Q} {k : ℕ} (h : ∀ i, (f i).DependsBelow k) :
    (kOfVec f).DependsBelow k :=
  ⟨⟨h 0, h 1⟩, ⟨h 2, h 3⟩⟩

omit [Fact (NonSquare Q r)] [Fact (TowerNonSquare Q r)] in
theorem claimOf_depends {m κ ν : ℕ}
    {c : (Fin ν → Fin 4 → Lin Q) × (Fin 4 → Lin Q) × (Fin m → Fin 4 → Lin Q) ×
      (Fin κ → Fin 4 → Lin Q) × (Fin 4 → Lin Q)} {k : ℕ}
    (h : (claimRaw m κ ν).Depends c k) : (claimOf c).DependsBelow k :=
  ⟨fun i => kOfVec_depends (h.1 i), kOfVec_depends h.2.1, fun i => kOfVec_depends (h.2.2.1 i),
    fun i => kOfVec_depends (h.2.2.2.1 i), kOfVec_depends h.2.2.2.2⟩

omit [Fact (NonSquare Q r)] [Fact (TowerNonSquare Q r)] in
theorem instOf_depends {d m κ ν : ℕ}
    {a : (Fin d → Lin Q) × (Fin ν → Fin 4 → Lin Q) × (Fin 4 → Lin Q) × (Fin m → Fin 4 → Lin Q) ×
      (Fin κ → Fin 4 → Lin Q) × (Fin 4 → Lin Q)} {k : ℕ}
    (h : (instRaw d m κ ν).Depends a k) : (instOf a).DependsBelow k :=
  ⟨h.1, claimOf_depends h.2⟩

variable (Z) in
/-- The compiled verifier's input from a certificate's columns depends only on those columns. -/
theorem certOf_depends (c : ℕ) : (certOf Z c).DependsBelow (c + (certRaw Z).width) := by
  obtain ⟨h1, h2, h3, h4, h5, h6, h7, h8, h9, h10, h11, h12⟩ := (certRaw Z).depends c
  exact
    { xs := h1
      freshRoot := h2
      olds := fun i => instOf_depends (h3 i)
      new := instOf_depends h4
      μs := fun j => kOfVec_depends (h5 j)
      first := fun j d => kOfVec_depends (h6 j d)
      ν₀ := kOfVec_depends h7
      second := fun j d => kOfVec_depends (h8 j d)
      freshLeaf := h9
      freshKids := h10
      oldLeaf := h11
      oldKids := h12 }

omit [Fact (TowerNonSquare Q r)] in
/-- **Different kind elements give different transcript tags**: `kindTag τ` is injective. -/
theorem kindTag_injective (τ : Fin 4 → ZMod Q) : Function.Injective (kindTag τ) := fun a b h => by
  have h3 := congrFun h 3
  simp only [kindTag, ite_true] at h3
  exact toZ_injective (add_left_cancel h3)

omit [Fact (TowerNonSquare Q r)] in
/-- The kind's capacity on forms holds the kind's tag at the value of its bit's form. -/
theorem zval_kindCap (τ : Fin 4 → ZMod Q) (p : Lin Q) (env : Env Q) :
    (fun j => (kindCap τ p j).zval env) = kindTag τ (p.eval env) := by
  funext j
  unfold kindCap kindTag
  split_ifs
  · rw [Lin.zval, Lin.eval_add, Lin.eval_ofConst, toZ_add, toZ_ofZ]
  · rw [Lin.zval, Lin.eval_ofConst, toZ_ofZ]

omit [Fact (TowerNonSquare Q r)] in
theorem kindCap_depends (τ : Fin 4 → ZMod Q) {p : Lin Q} {n : ℕ} (hp : p.DependsBelow n)
    (j : Fin 4) : (kindCap τ p j).DependsBelow n := by
  unfold kindCap
  split_ifs
  · exact (Lin.dependsBelow_ofConst _ n).add hp
  · exact Lin.dependsBelow_ofConst _ n

set_option maxRecDepth 20000 in
theorem refreshMidFC_assume (T : RConsts) (A : AccArities Z) (η₀ : Fq4 Q r) (hold : 0 < l₂)
    (hν : ν ≤ 64) {I : AccVerifierIn Z} {p e : Lin Q} {sel : Fin 13 → Lin Q}
    {pa : Fin 4 → Lin Q} {m : ℕ} (hI : I.DependsBelow m) (hp : p.DependsBelow m)
    (he : e.DependsBelow m) (hsel : ∀ j, (sel j).DependsBelow m)
    (hpa : ∀ j, (pa j).DependsBelow m) :
    (refreshMidFC T A η₀ hold I p e sel pa).Assumptions m ∧
      MidOutDepends ((refreshMidFC T A η₀ hold I p e sel pa).main.output m)
        ((refreshMidFC T A η₀ hold I p e sel pa).main.next m) :=
  refreshCoreFC_assume T hI.xs (hI.olds ⟨0, hold⟩) hI.new
    (fun _ hk => accVerifierFC_assume A η₀ hν (hI.mono hk)
      fun j => kindCap_depends Z.tag (hp.mono hk) j) hp he hsel hpa

/-- **The refresh kind's update of the side state** on a certificate of the compiled step `Z`,
whose columns are its input. -/
def refreshSide (T : RConsts) (A : AccArities Z) (η₀ : Fq4 Q r) (hold : 0 < l₂) (hν : ν ≤ 64) :
    SideGadget where
  Val := _
  Form := AccVerifierIn Z
  width := (certRaw Z).width
  coord := (certRaw Z).coord
  forms := certOf Z
  Depends := AccVerifierIn.DependsBelow
  fc := refreshMidFC T A η₀ hold
  depends := certOf_depends Z
  mono _ _ _ h hm := h.mono hm
  assumptions hI hp he hsel hpa := refreshMidFC_assume T A η₀ hold hν hI hp he hsel hpa

/-- An accumulator instance's forms hold the elements that the accumulator hash absorbs. -/
theorem accInst_map_eval (hc : TowerCoords Z) (a : AccInstForms Z.acc.digest m' κ' ν)
    (env : Env Q) :
    (List.ofFn a.root ++ a.claim.enc).map (·.eval env) = (Z.encAcc (a.read env)).map ofZ := by
  have hz : ∀ l : List (Lin Q), l.map (·.eval env) = (l.map (·.zval env)).map ofZ := fun l => by
    rw [List.map_map]
    exact List.map_congr_left fun f _ => (ofZ_toZ _).symm
  rw [hz, List.map_append, hc.map_enc, List.map_ofFn]
  rfl

/-- **The refresh kind's update's rows**: the statement's digests are the chain digest of the
certificate's public inputs and the accumulator hashes of its first old and its new
accumulator; the side state after the fold has the empty pending digest, the flag `1` with the
new digest, and the export hash of the statement after the selected export digest; with `e = 1`
the statement's pending digest is `pa` and, with the selected flag `1`, its old digest is the
selected accumulator digest; and the compiled verifier at the tag of the bit `p` (`kindTag`)
accepts the certificate on Poseidon2. -/
theorem refreshMidFC_sound (T : RConsts) (A : AccArities Z) {η₀ : Fq4 Q r} (H : AccFits Z η₀)
    (hold : 0 < l₂) (I : AccVerifierIn Z) (p e : Lin Q) (sel : Fin 13 → Lin Q)
    (pa : Fin 4 → Lin Q) {m : ℕ} {env : Env Q}
    (h : (refreshMidFC T A η₀ hold I p e sel pa).Spec m env) :
    (fun j => (((refreshMidFC T A η₀ hold I p e sel pa).main.output m).2.pend j).eval env) =
        chainVal T.pend T.pnone (List.ofFn fun j => List.ofFn fun c => (I.xs j c).eval env) ∧
      (fun j => (((refreshMidFC T A η₀ hold I p e sel pa).main.output m).2.old j).eval env) =
        Duplex.digestOf (Duplex.hash Duplex.v1 T.acc
          ((Z.encAcc ((I.olds ⟨0, hold⟩).read env)).map ofZ) 4) ∧
      (fun j => (((refreshMidFC T A η₀ hold I p e sel pa).main.output m).2.new j).eval env) =
        Duplex.digestOf (Duplex.hash Duplex.v1 T.acc ((Z.encAcc (I.new.read env)).map ofZ) 4) ∧
      (∃ ex : Fin 4 → Lin Q,
        ((refreshMidFC T A η₀ hold I p e sel pa).main.output m).1 =
          sideOf (constForms T.pnone) (Lin.ofConst 1)
            ((refreshMidFC T A η₀ hold I p e sel pa).main.output m).2.new ex ∧
        (fun j => (ex j).eval env) = Duplex.digestOf (Duplex.hash Duplex.v1 T.exp
          (1 :: p.eval env :: (List.ofFn (fun j => (sideExp sel j).eval env) ++
            (List.ofFn (fun j =>
                (((refreshMidFC T A η₀ hold I p e sel pa).main.output m).2.pend j).eval env) ++
              (List.ofFn (fun j =>
                (((refreshMidFC T A η₀ hold I p e sel pa).main.output m).2.old j).eval env) ++
              List.ofFn fun j =>
                (((refreshMidFC T A η₀ hold I p e sel pa).main.output m).2.new j).eval env)))) 4)) ∧
      (e.eval env = 1 → ∀ j,
        (((refreshMidFC T A η₀ hold I p e sel pa).main.output m).2.pend j).eval env =
          (pa j).eval env) ∧
      (e.eval env = 1 → (sideFlag sel).eval env = 1 → ∀ j,
        (((refreshMidFC T A η₀ hold I p e sel pa).main.output m).2.old j).eval env =
          (sideHacc sel j).eval env) ∧
      ∀ τ, kindTag Z.tag (p.eval env) = τ →
        (Z.withTag τ).AcceptsOn (Duplex.poseidonZ Q) ((I.onTag τ).statement env)
          ((I.onTag τ).newInst env) ((I.onTag τ).proof env) := by
  obtain ⟨e1, e2, e3, hex, hc1, hc2, k, hV⟩ :=
    refreshCoreFC_sound T I.xs (I.olds ⟨0, hold⟩) I.new
      (accVerifierFC (kindCap Z.tag p) A η₀ I) p e sel pa h
  rw [accInst_map_eval H.coords] at e2 e3
  exact ⟨e1, e2, e3, hex, hc1, hc2, fun τ hτ =>
    accVerifierFC_sound_onTag A H I τ ((zval_kindCap Z.tag p env).trans hτ) hV⟩

end Refresh

end ProtogaLattice.Exec.Circuit.TwoSlotStep
