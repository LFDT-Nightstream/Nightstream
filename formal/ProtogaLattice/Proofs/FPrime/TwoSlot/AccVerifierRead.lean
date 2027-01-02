import ProtogaLattice.Implementation.FPrime.TwoSlot.AccVerifier
import ProtogaLattice.Proofs.Circuits.Gadgets.KExpr
import ProtogaLattice.Proofs.Accumulation.Hash.Compiled.Verifier

/-!
# What an assignment names for the compiled verifier's circuit

Roadmap of variant R, unit U5b. The statement, the new accumulator's instance and the proof that
the input forms of `Implementation.FPrime.TwoSlot.AccVerifier` name at an assignment, and the
encodings and challenges on forms against the specification's.

* `AccVerifierIn.statement`, `newInst`, `proof`: the reading functions. A form of `F_q` is read
  by `Lin.zval`, forms of `K` by `KLin.eval`, and a path is the input's children with, at each
  level, the digit of the shift query that Poseidon2 gives the input's own transcript
  (`AccVerifierIn.shift`).
* `TowerCoords Z`: the step absorbs an element of `K` as its coordinates on `1, u, v, u v`.
* `TowerCoords.map_ops`: the transcript's operations on forms are `CompiledStep.transcriptOps` of
  what the input names.
* `TowerCoords.eval_τs`, `eval_τ`, `eval_ω`, `eval_γ`, `eval_ξ`, `eval_α`, `shift_eq`: the forms
  that `AccSqueezes` reads from the squeezes name `CompiledStep.challengesOf` of the squeezes'
  values.
-/

namespace ProtogaLattice.Exec.Circuit

open FormalCircuit RoK RoK.Code RoK.HashTree Protocols Protocols.HashAccumulation

local notation "Q" => Params.v1Modulus

attribute [local instance] fact_five_lt_v1

/-! ## Lists -/

theorem getD_drop {α : Type*} (l : List α) (a c : ℕ) (d : α) :
    (l.drop a).getD c d = l.getD (a + c) d := by
  rw [List.getD_eq_getElem?_getD, List.getD_eq_getElem?_getD, List.getElem?_drop]

theorem getD_map' {α β : Type*} (f : α → β) (l : List α) (n : ℕ) (d : α) :
    (l.map f).getD n (f d) = f (l.getD n d) := by
  rw [List.getD_eq_getElem?_getD, List.getD_eq_getElem?_getD, List.getElem?_map]
  cases l[n]? <;> rfl

theorem flatMap_ofFn {α β : Type*} {n : ℕ} (f : Fin n → α) (g : α → List β) :
    (List.ofFn f).flatMap g = (List.finRange n).flatMap fun i => g (f i) := by
  rw [List.ofFn_eq_map, List.flatMap_map]

variable {r m κ k ν lam l₂ s t ρ : ℕ} [Fact (NonSquare Q r)] [Fact (TowerNonSquare Q r)]
  {Z : CompiledStep (ZMod Q) (Fq4 Q r) 4 m κ k ν lam l₂ s t ρ}

/-! ## The assignment's statement, accumulator and proof -/

/-- The claim that the forms name at `env`. -/
def AccClaimForms.read (c : AccClaimForms m κ ν) (env : Env Q) : Claim (Fq4 Q r) m κ ν :=
  ⟨fun i => (c.α i).eval env, c.μ.eval env, fun i => (c.τ i).eval env,
    fun i => (c.x i).eval env, c.η.eval env⟩

/-- The accumulator's instance that the forms name at `env`. -/
def AccInstForms.read {d : ℕ} (a : AccInstForms d m κ ν) (env : Env Q) :
    AccInstance (Fin d → ZMod Q) (Fq4 Q r) m κ ν :=
  ⟨fun i => (a.root i).zval env, a.claim.read env⟩

/-- **The statement that the input names at `env`.** -/
def AccVerifierIn.statement (I : AccVerifierIn Z) (env : Env Q) : Z.Statement :=
  ⟨fun j c => (I.xs j c).zval env, fun i => (I.freshRoot i).zval env, fun i => (I.olds i).read env⟩

/-- **The new accumulator's instance that the input names at `env`.** -/
def AccVerifierIn.newInst (I : AccVerifierIn Z) (env : Env Q) :
    AccInstance Z.acc.Digest (Fq4 Q r) m κ ν :=
  I.new.read env

/-- The proof that the input names at `env` with its paths to the positions `shift`: at each
level the child that the position's digit names, with the input's children. -/
def AccVerifierIn.proofAt (I : AccVerifierIn Z) (env : Env Q) (shift : Fin t → Fin ν → Bool) :
    Z.Proof where
  μs j := (I.μs j).eval env
  first j d := (I.first j d).eval env
  ν₀ := I.ν₀.eval env
  second j d := (I.second j d).eval env
  freshOpen j := (fun i => (I.freshLeaf j i).zval env,
    zOpen env (digits Z.fresh.arity Z.freshHeight (binEquiv ν (shift j)))
      (List.ofFn (I.freshKids j)))
  oldOpen j i := (fun c => (I.oldLeaf j i c).zval env,
    zOpen env (digits Z.acc.arity Z.accHeight (binEquiv ν (shift j)))
      (List.ofFn (I.oldKids j i)))

/-- The shift queries that Poseidon2 gives the transcript of the input at `env`. They do not
depend on the opened rows. -/
def AccVerifierIn.shift (I : AccVerifierIn Z) (env : Env Q) : Fin t → Fin ν → Bool :=
  (Z.challengesOn (Duplex.poseidonZ Q) (I.statement env) (I.newInst env)
    (I.proofAt env fun _ _ => false)).2.shift

/-- **The proof that the input names at `env`**: the messages, the opened rows, and the paths to
the shift queries of its own transcript. -/
def AccVerifierIn.proof (I : AccVerifierIn Z) (env : Env Q) : Z.Proof :=
  I.proofAt env (I.shift env)

theorem AccVerifierIn.challengesOn_proofAt (I : AccVerifierIn Z) (env : Env Q)
    (sh sh' : Fin t → Fin ν → Bool) :
    Z.challengesOn (Duplex.poseidonZ Q) (I.statement env) (I.newInst env) (I.proofAt env sh) =
      Z.challengesOn (Duplex.poseidonZ Q) (I.statement env) (I.newInst env) (I.proofAt env sh') :=
  rfl

/-! ## Coordinates -/

variable (Z) in
/-- **The step's coordinates are the tower's**: an element of `K` is absorbed as its coordinates
on the basis `1, u, v, u v`. It holds of `Fq4.coordEquiv`. -/
def TowerCoords : Prop :=
  ∀ y : Fq4 Q r, Z.encK y = [toZ y.lo.re, toZ y.lo.im, toZ y.hi.re, toZ y.hi.im]

theorem TowerCoords.width (hc : TowerCoords Z) : Z.acc.width = 4 := by
  have h := congrArg List.length (hc 0)
  rwa [CompiledStep.encK, List.length_ofFn] at h

theorem TowerCoords.coords_apply (hc : TowerCoords Z) (y : Fq4 Q r) (i : Fin Z.acc.width) :
    Z.coords y i = [toZ y.lo.re, toZ y.lo.im, toZ y.hi.re, toZ y.hi.im].getD i 0 := by
  rw [← hc y, CompiledStep.encK, List.getD_eq_getElem _ _ (by simp), List.getElem_ofFn]

/-- A list's first four elements as an element of `K`. -/
theorem TowerCoords.decK (hc : TowerCoords Z) (l : List (ZMod Q)) :
    Z.decK l = ⟨⟨ofZ (l.getD 0 0), ofZ (l.getD 1 0)⟩, ⟨ofZ (l.getD 2 0), ofZ (l.getD 3 0)⟩⟩ := by
  rw [CompiledStep.decK, LinearEquiv.symm_apply_eq]
  funext i
  rw [hc.coords_apply]
  simp only [toZ_ofZ]
  obtain ⟨i, hi⟩ := i
  have h4 : i < 4 := hc.width ▸ hi
  interval_cases i <;> rfl

theorem zval_zero (env : Env Q) : (0 : Lin Q).zval env = 0 := by
  rw [Lin.zval, Lin.eval_zero, toZ_zero]

/-- The forms of the `i`-th element of `K` in a list name the specification's `kAt`. -/
theorem TowerCoords.eval_kAtForms (hc : TowerCoords Z) (l : List (Lin Q)) (i : ℕ) (env : Env Q) :
    ((kAtForms l i).eval env : Fq4 Q r) = Z.kAt (l.map (·.zval env)) i := by
  have h : ∀ n, ofZ ((l.map (·.zval env)).getD n 0) = (l.getD n 0).eval env := fun n => by
    rw [← zval_zero env, getD_map' (fun f : Lin Q => f.zval env), Lin.zval, ofZ_toZ]
  rw [CompiledStep.kAt, hc.decK, hc.width]
  simp only [getD_drop, h, Nat.add_zero]
  rfl

theorem TowerCoords.eval_kOfFn (hc : TowerCoords Z) (f : Fin Z.acc.width → Lin Q) (env : Env Q) :
    ((kOfFn f).eval env : Fq4 Q r) = Z.coords.symm fun c => (f c).zval env := by
  have h4 := hc.width
  rw [eq_comm, LinearEquiv.symm_apply_eq]
  funext i
  rw [hc.coords_apply]
  obtain ⟨i, hi⟩ := i
  have hi4 : i < 4 := h4 ▸ hi
  simp only [kOfFn, KLin.eval, ELin.eval, Lin.zval]
  interval_cases i <;> simp [h4]

/-! ## Encodings -/

theorem TowerCoords.map_coords (hc : TowerCoords Z) (x : KLin Q) (env : Env Q) :
    x.coords.map (·.zval env) = Z.encK (x.eval env) := by
  rw [hc]
  rfl

theorem TowerCoords.map_kVecForms (hc : TowerCoords Z) {n : ℕ} (v : Fin n → KLin Q)
    (env : Env Q) :
    (kVecForms v).map (·.zval env) = Z.encVec fun i => ((v i).eval env : Fq4 Q r) := by
  rw [kVecForms, CompiledStep.encVec, flatMap_ofFn, flatMap_ofFn, List.map_flatMap]
  simp only [hc.map_coords]

theorem TowerCoords.map_enc (hc : TowerCoords Z) (c : AccClaimForms m κ ν) (env : Env Q) :
    c.enc.map (·.zval env) = Z.encClaim (c.read env) := by
  simp only [AccClaimForms.enc, CompiledStep.encClaim, List.map_append, hc.map_coords,
    hc.map_kVecForms, AccClaimForms.read]

theorem TowerCoords.map_encStatement (hc : TowerCoords Z) (I : AccVerifierIn Z) (env : Env Q) :
    I.encStatement.map (·.zval env) = Z.encStatement (I.statement env) := by
  simp only [AccVerifierIn.encStatement, CompiledStep.encStatement, List.map_append,
    flatMap_ofFn, List.map_flatMap, List.map_ofFn, hc.map_enc, AccVerifierIn.statement,
    AccInstForms.read]
  rfl

theorem map_roundOpsOf (env : Env Q) (msgs : List (List (Lin Q))) :
    (roundOpsOf Z.acc.width msgs).map (opZ env) = Z.roundOps (msgs.map (·.map (·.zval env))) := by
  induction msgs with
  | nil => rfl
  | cons msg msgs ih =>
    simp only [roundOpsOf, CompiledStep.roundOps, List.flatMap_cons, List.map_append,
      List.map_cons] at ih ⊢
    rw [ih]
    rfl

/-- **The transcript on forms is the specification's transcript** of the statement, the new
instance and the proof that the input names. -/
theorem TowerCoords.map_ops (hc : TowerCoords Z) (I : AccVerifierIn Z) (env : Env Q)
    (sh : Fin t → Fin ν → Bool) :
    I.ops.map (opZ env) =
      Z.transcriptOps (I.statement env) (I.newInst env) (I.proofAt env sh) := by
  simp only [AccVerifierIn.ops, CompiledStep.transcriptOps, CompiledStep.secondOps,
    CompiledStep.midOps, CompiledStep.firstOps, CompiledStep.headOps, List.map_append,
    List.map_cons, List.map_nil, map_roundOpsOf, opZ, hc.map_encStatement, hc.map_kVecForms,
    hc.map_coords, List.map_ofFn, Function.comp_def]
  rfl

/-! ## Challenges -/

theorem getD_map_zval (outs : List (List (Lin Q))) (env : Env Q) (i : ℕ) :
    (outs.map (·.map (·.zval env))).getD i [] = (outs.getD i []).map (·.zval env) :=
  getD_map' (fun l : List (Lin Q) => l.map (·.zval env)) outs i []

section Squeezes

variable (hc : TowerCoords Z) (S : AccSqueezes Z) (env : Env Q)

include hc

theorem TowerCoords.eval_τs (j : Fin Z.fresh.width) (c : Fin m) :
    ((S.τs j c).eval env : Fq4 Q r) =
      (Z.challengesOf (S.outs.map (·.map (·.zval env)))).1 j c := by
  rw [AccSqueezes.τs, hc.eval_kAtForms, AccSqueezes.head, ← getD_map_zval]
  rfl

theorem TowerCoords.eval_τ (i : Fin lam) :
    ((S.τ i).eval env : Fq4 Q r) =
      (Z.challengesOf (S.outs.map (·.map (·.zval env)))).2.τ i := by
  rw [AccSqueezes.τ, hc.eval_kAtForms, AccSqueezes.head, ← getD_map_zval]
  rfl

theorem TowerCoords.eval_ω :
    (S.ω.eval env : Fq4 Q r) = (Z.challengesOf (S.outs.map (·.map (·.zval env)))).2.ω := by
  rw [AccSqueezes.ω, hc.eval_kAtForms, AccSqueezes.head, ← getD_map_zval]
  rfl

theorem TowerCoords.eval_γ (i : Fin lam) :
    ((S.γ i).eval env : Fq4 Q r) =
      (Z.challengesOf (S.outs.map (·.map (·.zval env)))).2.γ i := by
  rw [AccSqueezes.γ, hc.eval_kAtForms, ← getD_map_zval, CompiledStep.kAt, Nat.zero_mul,
    List.drop_zero]
  rfl

theorem TowerCoords.eval_α (c : Fin ν) :
    ((S.α c).eval env : Fq4 Q r) =
      (Z.challengesOf (S.outs.map (·.map (·.zval env)))).2.α c := by
  rw [AccSqueezes.α, hc.eval_kAtForms, ← getD_map_zval, CompiledStep.kAt, Nat.zero_mul,
    List.drop_zero]
  rfl

theorem TowerCoords.eval_ξ (i : Fin ρ) :
    ((S.ξ i).eval env : Fq4 Q r) =
      (Z.challengesOf (S.outs.map (·.map (·.zval env)))).2.ξ i := by
  rw [AccSqueezes.ξ, hc.eval_kAtForms, List.map_drop, AccSqueezes.mid, ← getD_map_zval,
    CompiledStep.kAt, List.drop_drop]
  rfl

omit hc in
/-- The shift query that the specification reads from the mid squeeze is the position that the
form `AccSqueezes.shift` names. -/
theorem AccSqueezes.shift_eq (j : Fin t) :
    (Z.challengesOf (S.outs.map (·.map (·.zval env)))).2.shift j =
      (binEquiv ν).symm (IndexDraw.position Z.val (2 ^ ν) ((S.shift j).zval env)) := by
  rw [AccSqueezes.shift, AccSqueezes.mid, ← getD_map' (fun f : Lin Q => f.zval env), zval_zero,
    ← getD_map_zval]
  rfl

end Squeezes

end ProtogaLattice.Exec.Circuit
