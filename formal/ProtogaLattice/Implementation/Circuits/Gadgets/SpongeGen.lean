import ProtogaLattice.Proofs.Circuits.Gadgets.GadgetSize
import ProtogaLattice.Proofs.Accumulation.Hash.Compiled.QueryBound

/-!
# The duplex sponge's gadgets against the specification's sponge on Poseidon2

Decision record: `paper/decisions/DR-041-refresh-certificate.md`. The compiled accumulation
verifier (`Spec.Accumulation.Hash.Compiled`) is a computation over `ZMod q` whose queries are the
calls of a permutation of `Block (ZMod q) r c`. A step circuit computes the fixed Poseidon2
permutation on residues of `Fin q` (`Implementation.Circuits.Gadgets.Sponge`). This module joins
the two: the circuit's rows give the specification's sponge run with Poseidon2 answering.

* `RoK.Duplex.mapBlock`, `mapState`, `Transports`: a map of field elements that keeps `0` and `+`
  and commutes with two permutations carries every run of the sponge on the first to the run on
  the second (`run_absorb_map`, `run_squeeze_map`, `run_hash_map`, `run_hashVec_map`).
* `Duplex.poseidonZ q`: DR-008's Poseidon2 as a function on `Block (ZMod q) 12 4`, a
  permutation at v1's `q`, the oracle `O` at which a circuit's soundness is stated.
  `Duplex.transports_poseidonZ`.
* `Lin.zval`, `zState`, `opZ`: a form, a sponge state of forms and a sponge operation on forms at
  an assignment, in `ZMod q`.
* `absorbFC_run`, `squeezeFC_run`, `hashFC_run`: the rows of the existing absorb, squeeze and
  hash circuits give `Duplex.absorb`, `Duplex.squeeze` and `Duplex.hash` run on `poseidonZ`, for
  any state, any input length and any output length, and any capacity of forms.
* `hashVecFC d root v`: `Duplex.hashVec`, the hash of a vector as a digest of `d` forms
  (`hashVecFC_run`, `hashVecFC_sized`).
* `transcriptFC root ops`: one duplex session of interleaved absorbs and squeezes from the
  capacity `root`, every squeeze kept (`opsFC`). `opsFC_run`, `transcriptFC_run`: its rows give `CompiledStep.squeezesM` run on
  `poseidonZ`, the list from which `CompiledStep.challengesOf` reads the verifier's challenges
  (`challengesOf_squeezesM`). `transcriptFC_sized`, `transcriptFC_sized_spec`: `150` columns and
  rows for each of the `Duplex.calls 12` permutation calls of the specification's operations.
* `transcript_rows_sound`, `transcript_complete`: the same from the rows, and the prover's
  assignment `fill` that makes them hold.
-/

namespace ProtogaLattice.RoK.Duplex

section Transport

variable {F F' : Type} {r c : ℕ}

/-- A block with `e` applied to each element. -/
def mapBlock (e : F → F') (b : Block F r c) : Block F' r c :=
  (fun i => e (b.1 i), fun j => e (b.2 j))

/-- A sponge state with `e` applied to each element of its block. -/
def mapState (e : F → F') (st : DState F r c) : DState F' r c :=
  ⟨mapBlock e st.block, st.absorbPos, st.squeezePos⟩

variable [Add F] [Zero F] [Add F'] [Zero F']

/-- `e` keeps `0` and `+` and carries the permutation `O` to `O'`. -/
structure Transports (e : F → F') (O : Block F r c → Block F r c)
    (O' : Block F' r c → Block F' r c) : Prop where
  zero : e 0 = 0
  add : ∀ a b, e (a + b) = e a + e b
  perm : ∀ b, O' (mapBlock e b) = mapBlock e (O b)

variable {e : F → F'} {O : Block F r c → Block F r c} {O' : Block F' r c → Block F' r c}

omit [Zero F] [Zero F'] in
theorem mapState_addAt (hadd : ∀ a b, e (a + b) = e a + e b) (st : DState F r c) (x : F) :
    mapState e (addAt st x) = addAt (mapState e st) (e x) := by
  unfold addAt
  by_cases hp : st.absorbPos.val < r
  · rw [dite_eq_left hp, dite_eq_left (show (mapState e st).absorbPos.val < r from hp)]
    simp only [mapState, mapBlock, DState.mk.injEq, Prod.mk.injEq, and_true]
    funext j
    simp only [Function.update_apply]
    split
    · exact hadd _ _
    · rfl
  · rw [dite_eq_right hp, dite_eq_right (show ¬ (mapState e st).absorbPos.val < r from hp)]

omit [Add F] [Add F'] in
theorem readAt_mapState (h0 : e 0 = 0) (st : DState F r c) :
    readAt (mapState e st) = (e (readAt st).1, mapState e (readAt st).2) := by
  unfold readAt
  by_cases hp : st.squeezePos.val < r
  · rw [dite_eq_left hp, dite_eq_left (show (mapState e st).squeezePos.val < r from hp)]
    rfl
  · rw [dite_eq_right hp, dite_eq_right (show ¬ (mapState e st).squeezePos.val < r from hp), h0]

omit [Add F] [Add F'] in
theorem mapState_init (h0 : e 0 = 0) (root : Fin c → F) :
    mapState e (init root : DState F r c) = init fun j => e (root j) := by
  simp only [mapState, init, mapBlock, DState.mk.injEq, Prod.mk.injEq, and_true]
  funext i
  exact h0

theorem run_absorbOne_map (h : Transports e O O') (st : DState F r c) (x : F) :
    (absorbOne (mapState e st) (e x)).run O' = mapState e ((absorbOne st x).run O) := by
  unfold absorbOne
  by_cases hp : st.absorbPos = Fin.last r
  · rw [ite_eq_left hp, ite_eq_left (show (mapState e st).absorbPos = Fin.last r from hp),
      OracleComp.run_map, OracleComp.run_map, OracleComp.run_ask, OracleComp.run_ask,
      mapState_addAt h.add]
    show addAt ⟨O' (mapBlock e st.block), 0, st.squeezePos⟩ (e x) = _
    rw [h.perm]
    rfl
  · rw [ite_eq_right hp, ite_eq_right (show ¬ (mapState e st).absorbPos = Fin.last r from hp)]
    exact (mapState_addAt h.add st x).symm

theorem foldl_absorbOne_map (h : Transports e O O') (xs : List F) :
    ∀ st : DState F r c, (xs.map e).foldl (fun s x => (absorbOne s x).run O') (mapState e st) =
      mapState e (xs.foldl (fun s x => (absorbOne s x).run O) st) := by
  induction xs with
  | nil => exact fun _ => rfl
  | cons x xs ih =>
    intro st
    rw [List.map_cons, List.foldl_cons, List.foldl_cons, run_absorbOne_map h, ih]

/-- Absorbing the images under `e` on `O'` is the image of absorbing on `O`. -/
theorem run_absorb_map (h : Transports e O O') (st : DState F r c) (xs : List F) :
    (absorb (mapState e st) (xs.map e)).run O' = mapState e ((absorb st xs).run O) := by
  rw [absorb, absorb, OracleComp.run_map, OracleComp.run_map, OracleComp.run_foldlM,
    OracleComp.run_foldlM, foldl_absorbOne_map h]
  rfl

theorem run_squeezeOne_map (h : Transports e O O') (st : DState F r c) :
    (squeezeOne (mapState e st)).run O' =
      (e ((squeezeOne st).run O).1, mapState e ((squeezeOne st).run O).2) := by
  unfold squeezeOne
  by_cases hp : st.squeezePos = Fin.last r
  · rw [ite_eq_left hp, ite_eq_left (show (mapState e st).squeezePos = Fin.last r from hp),
      OracleComp.run_map, OracleComp.run_map, OracleComp.run_ask, OracleComp.run_ask,
      ← readAt_mapState h.zero]
    show readAt ⟨O' (mapBlock e st.block), 0, 0⟩ = _
    rw [h.perm]
    rfl
  · rw [ite_eq_right hp, ite_eq_right (show ¬ (mapState e st).squeezePos = Fin.last r from hp)]
    exact readAt_mapState h.zero st

/-- Squeezing from the image state on `O'` gives the images of the elements squeezed on `O`. -/
theorem run_squeeze_map (h : Transports e O O') : ∀ (n : ℕ) (st : DState F r c),
    (squeeze (mapState e st) n).run O' =
      (((squeeze st n).run O).1.map e, mapState e ((squeeze st n).run O).2)
  | 0, _ => rfl
  | n + 1, st => by
    simp only [squeeze, OracleComp.bind_eq, OracleComp.run_bind, OracleComp.run_map]
    rw [run_squeezeOne_map h, run_squeeze_map h n]
    rfl

/-- The sponge's hash of the images on `O'` is the image of its hash on `O`. -/
theorem run_hash_map (h : Transports e O O') (root : Fin c → F) (xs : List F) (n : ℕ) :
    (hash (fun j => e (root j)) (xs.map e) n).run O' = ((hash root xs n).run O).map e := by
  simp only [hash, OracleComp.bind_eq, OracleComp.run_bind, OracleComp.run_map]
  rw [← mapState_init h.zero, run_absorb_map h, run_squeeze_map h]

/-- The digest of a vector's images on `O'` is the image of its digest on `O`. -/
theorem run_hashVec_map (h : Transports e O O') (d : ℕ) (root : Fin c → F) {n : ℕ}
    (v : Fin n → F) :
    (hashVec d (fun j => e (root j)) fun i => e (v i)).run O' =
      fun i => e ((hashVec d root v).run O i) := by
  simp only [hashVec, OracleComp.run_map]
  rw [show (List.ofFn fun i => e (v i)) = (List.ofFn v).map e by
    simp only [List.map_ofFn, Function.comp_def], run_hash_map h]
  funext i
  exact Exec.Poseidon2.getD_map_zero h.zero _ _

end Transport

end ProtogaLattice.RoK.Duplex

namespace ProtogaLattice.Exec

namespace Duplex

variable {q : ℕ} [NeZero q]

/-- **DR-008's Poseidon2 as a function on blocks of `ZMod q`**: the block's residues through
`Duplex.v1`, the oracle at which a circuit's rows give the specification's sponge. It is
defined for any `q`, and is a permutation at v1's `q`. -/
def poseidonZ (q : ℕ) [NeZero q] : RoK.Block (ZMod q) 12 4 → RoK.Block (ZMod q) 12 4 :=
  fun b => RoK.Duplex.mapBlock toZ (v1.permute (RoK.Duplex.mapBlock ofZ b))

/-- `toZ` carries the sponge on `Duplex.v1` to the sponge on `poseidonZ`. -/
theorem transports_poseidonZ :
    RoK.Duplex.Transports (toZ : Fin q → ZMod q) v1.permute (poseidonZ q) where
  zero := toZ_zero
  add := toZ_add
  perm b := by
    have hb : RoK.Duplex.mapBlock ofZ (RoK.Duplex.mapBlock (toZ : Fin q → ZMod q) b) = b := by
      simp only [RoK.Duplex.mapBlock, ofZ_toZ]
    rw [poseidonZ, hb]

end Duplex

namespace Circuit

open Fin.CommRing

open RoK.Duplex (absorbCalls squeezeCalls callsFrom stepCalls)

open Protocols.HashAccumulation (CompiledStep)

variable {q : ℕ} [NeZero q]

/-- A form's value at `env`, in `ZMod q`. -/
def Lin.zval (f : Lin q) (env : Env q) : ZMod q :=
  toZ (f.eval env)

/-- A sponge state of forms at `env`, in `ZMod q`. -/
def zState (env : Env q) (st : LState q) : RoK.DState (ZMod q) 12 4 :=
  RoK.Duplex.mapState toZ (evalState env st)

/-- A sponge operation on forms at `env`, in `ZMod q`. -/
def opZ (env : Env q) : RoK.SpongeOp (Lin q) → RoK.SpongeOp (ZMod q)
  | .absorb xs => .absorb (xs.map (·.zval env))
  | .squeeze k => .squeeze k

theorem erase_opZ (env : Env q) (o : RoK.SpongeOp (Lin q)) : (opZ env o).erase = o.erase := by
  cases o with
  | absorb xs =>
    show RoK.SpongeOp.absorb ((xs.map (·.zval env)).map fun _ => ()) = _
    rw [List.map_map]
    rfl
  | squeeze k => rfl

/-- The specification's operations at `env` cost the calls of the circuit's operations. -/
theorem calls_opZ (env : Env q) (ops : List (RoK.SpongeOp (Lin q))) :
    RoK.Duplex.calls 12 (ops.map (opZ env)) = RoK.Duplex.calls 12 ops := by
  rw [← RoK.Duplex.calls_erase, ← RoK.Duplex.calls_erase 12 ops, List.map_map]
  exact congrArg _ (List.map_congr_left fun o _ => erase_opZ env o)

theorem zState_init (env : Env q) (root : Fin 4 → Lin q) :
    zState env (RoK.Duplex.init root) = RoK.Duplex.init fun j => (root j).zval env := by
  have hinit : evalState env (RoK.Duplex.init root) =
      RoK.Duplex.init fun j => (root j).eval env := by
    simp only [evalState, RoK.Duplex.init, evalBlock]
    congr
  rw [zState, hinit, RoK.Duplex.mapState_init toZ_zero]
  rfl

/-! ## Absorb, squeeze and hash on `poseidonZ` -/

/-- The absorb circuit's rows give `Duplex.absorb` run on `poseidonZ`. -/
theorem absorbFC_run (xs : List (Lin q)) (st : LState q) (n : ℕ) (env : Env q)
    (h : (absorbFC st xs).Spec n env) :
    zState env ((absorbFC st xs).main.output n) =
      (RoK.Duplex.absorb (zState env st) (xs.map (·.zval env))).run (Duplex.poseidonZ q) := by
  rw [zState, absorbFC_sound xs st n env h, ← run_absorb,
    ← RoK.Duplex.run_absorb_map Duplex.transports_poseidonZ, List.map_map]
  rfl

/-- The squeeze circuit's rows give `Duplex.squeeze` run on `poseidonZ`. -/
theorem squeezeFC_run (k : ℕ) (st : LState q) (n : ℕ) (env : Env q)
    (h : (squeezeFC st k).Spec n env) :
    (((squeezeFC st k).main.output n).1.map (·.zval env),
        zState env ((squeezeFC st k).main.output n).2) =
      (RoK.Duplex.squeeze (zState env st) k).run (Duplex.poseidonZ q) := by
  have hs := squeezeFC_sound k st n env h
  rw [← run_squeeze] at hs
  unfold zState
  rw [RoK.Duplex.run_squeeze_map Duplex.transports_poseidonZ, ← hs, List.map_map]
  rfl

/-- **The hash circuit's rows give the specification's hash on Poseidon2**, for any capacity of
forms, any number of absorbed forms and any number of squeezed ones. -/
theorem hashFC_run (root : Fin 4 → Lin q) (xs : List (Lin q)) (k n : ℕ) (env : Env q)
    (h : (hashFC root xs k).Spec n env) :
    ((hashFC root xs k).main.output n).map (·.zval env) =
      (RoK.Duplex.hash (fun j => (root j).zval env) (xs.map (·.zval env)) k).run
        (Duplex.poseidonZ q) := by
  obtain ⟨habs, hsq⟩ := (FormalCircuit.andThen_spec _ _ n env).mp h
  have ha := absorbFC_run xs (RoK.Duplex.init root) n env habs
  have hs := squeezeFC_run k _ _ env hsq
  simp only [RoK.Duplex.hash, RoK.OracleComp.bind_eq, RoK.OracleComp.run_bind,
    RoK.OracleComp.run_map]
  rw [← zState_init, ← ha, ← hs, hashFC, FormalCircuit.andThen_output,
    FormalCircuit.mapOut_output]

theorem init_stateDepends {root : Fin 4 → Lin q} {n : ℕ} (hr : ∀ j, (root j).DependsBelow n) :
    StateDepends (RoK.Duplex.init root : LState q) n :=
  ⟨fun _ => Lin.dependsBelow_zero n, hr⟩

/-- The hash's assumptions hold for a capacity and absorbed forms that depend only on the columns
below its start, and its result depends only on the columns below its end. -/
theorem hashFC_assume {root : Fin 4 → Lin q} {xs : List (Lin q)} (k : ℕ) {n : ℕ}
    (hr : ∀ j, (root j).DependsBelow n) (hx : ∀ x ∈ xs, x.DependsBelow n) :
    (hashFC root xs k).Assumptions n ∧
      ∀ f ∈ (hashFC root xs k).main.output n, f.DependsBelow ((hashFC root xs k).main.next n) := by
  obtain ⟨ha, hd⟩ := absorbFC_assumptions xs _ n (init_stateDepends hr) hx
  exact ⟨(FormalCircuit.andThen_assumptions _ _ n).mpr ⟨ha, squeezeFC_assumptions k _ _ hd⟩,
    (squeezeFC_depends k _ _ hd).1⟩

theorem hashFC_noPre (root : Fin 4 → Lin q) (xs : List (Lin q)) (k : ℕ) :
    (hashFC root xs k).NoPre := fun n env =>
  (FormalCircuit.andThen_pre _ _ n env).mpr ⟨absorbFC_pre _ _ _ _, squeezeFC_pre _ _ _ _⟩

/-! ## The hash of a vector as a digest -/

/-- `Duplex.hashVec` on forms: the hash of the vector `v` from the capacity `root`, as a digest
of `d` forms. -/
def hashVecFC (d : ℕ) (root : Fin 4 → Lin q) {w : ℕ} (v : Fin w → Lin q) :
    FormalCircuit q (Fin d → Lin q) :=
  (hashFC root (List.ofFn v) d).mapOut fun out i => out.getD i 0

/-- **The digest circuit's rows give the specification's `hashVec` on Poseidon2.** -/
theorem hashVecFC_run (d : ℕ) (root : Fin 4 → Lin q) {w : ℕ} (v : Fin w → Lin q) (n : ℕ)
    (env : Env q) (h : (hashVecFC d root v).Spec n env) :
    (fun i => ((hashVecFC d root v).main.output n i).zval env) =
      (RoK.Duplex.hashVec d (fun j => (root j).zval env) fun i => (v i).zval env).run
        (Duplex.poseidonZ q) := by
  have hh := hashFC_run root (List.ofFn v) d n env h
  simp only [RoK.Duplex.hashVec, RoK.OracleComp.run_map]
  rw [show (List.ofFn fun i => (v i).zval env) = (List.ofFn v).map (·.zval env) by
    simp only [List.map_ofFn, Function.comp_def], ← hh]
  funext i
  rw [hashVecFC, FormalCircuit.mapOut_output]
  exact (Poseidon2.getD_map_zero (e := fun f : Lin q => f.zval env)
    (by simp only [Lin.zval, Lin.eval_zero, toZ_zero]) _ _).symm

theorem hashVecFC_assume (d : ℕ) {root : Fin 4 → Lin q} {w : ℕ} {v : Fin w → Lin q} {n : ℕ}
    (hr : ∀ j, (root j).DependsBelow n) (hv : ∀ i, (v i).DependsBelow n) :
    (hashVecFC d root v).Assumptions n ∧ ∀ i, ((hashVecFC d root v).main.output n i).DependsBelow
      ((hashVecFC d root v).main.next n) := by
  obtain ⟨ha, hd⟩ := hashFC_assume d hr fun x hx => by
    obtain ⟨i, rfl⟩ := List.mem_ofFn.mp hx
    exact hv i
  exact ⟨ha, fun i => Lin.getD_depends hd i⟩

theorem hashVecFC_noPre (d : ℕ) (root : Fin 4 → Lin q) {w : ℕ} (v : Fin w → Lin q) :
    (hashVecFC d root v).NoPre :=
  hashFC_noPre root _ d

/-- A digest of `d` forms of a vector of `w`: `150` columns and rows for each of the
`hashCalls 12 w d` permutation calls. -/
theorem hashVecFC_sized (d : ℕ) (root : Fin 4 → Lin q) {w : ℕ} (v : Fin w → Lin q) :
    (hashVecFC d root v).Sized (150 * RoK.Duplex.hashCalls 12 w d)
      (150 * RoK.Duplex.hashCalls 12 w d) := by
  have h := (hashFC_sized root (List.ofFn v) d).mapOut fun out (i : Fin d) => out.getD i 0
  rwa [List.length_ofFn] at h

/-! ## One duplex session -/

/-- **The transcript on forms**: the session of `ops` from the capacity `root` (`opsFC`), as the
forms of its squeezes in order. -/
def transcriptFC (root : Fin 4 → Lin q) (ops : List (RoK.SpongeOp (Lin q))) :
    FormalCircuit q (List (List (Lin q))) :=
  (opsFC (RoK.Duplex.init root) ops).mapOut Prod.fst

/-- **The transcript's size**: `150` columns and rows for each of the `Duplex.calls 12 ops`
permutation calls of the specification's run. -/
theorem transcriptFC_sized (root : Fin 4 → Lin q) (ops : List (RoK.SpongeOp (Lin q))) :
    (transcriptFC root ops).Sized (150 * RoK.Duplex.calls 12 ops)
      (150 * RoK.Duplex.calls 12 ops) :=
  (opsFC_sized ops (RoK.Duplex.init root)).mapOut _

/-- The transcript's size in the specification's own count: for forms that are the operations
`zops` at some assignment, `150` columns and rows for each of `Duplex.calls 12 zops`. -/
theorem transcriptFC_sized_spec (root : Fin 4 → Lin q) {ops : List (RoK.SpongeOp (Lin q))}
    {env : Env q} {zops : List (RoK.SpongeOp (ZMod q))} (h : ops.map (opZ env) = zops) :
    (transcriptFC root ops).Sized (150 * RoK.Duplex.calls 12 zops)
      (150 * RoK.Duplex.calls 12 zops) := by
  rw [← h, calls_opZ]
  exact transcriptFC_sized root ops

theorem transcriptFC_assume {root : Fin 4 → Lin q} {ops : List (RoK.SpongeOp (Lin q))} {n : ℕ}
    (hr : ∀ j, (root j).DependsBelow n) (hops : OpsDepend ops n) :
    (transcriptFC root ops).Assumptions n ∧
      ∀ l ∈ (transcriptFC root ops).main.output n, ∀ f ∈ l,
        f.DependsBelow ((transcriptFC root ops).main.next n) :=
  have h := opsFC_assumptions ops _ n (init_stateDepends hr) hops
  ⟨h.1, h.2.1⟩

theorem transcriptFC_noPre (root : Fin 4 → Lin q) (ops : List (RoK.SpongeOp (Lin q))) :
    (transcriptFC root ops).NoPre :=
  opsFC_noPre ops _

section Field

variable [Fact q.Prime]

/-- A session's rows give the squeezes and the state of the specification's sponge on
`poseidonZ`. -/
theorem opsFC_run : ∀ (ops : List (RoK.SpongeOp (Lin q))) (st : LState q) (n : ℕ)
    (env : Env q), (opsFC st ops).Spec n env →
      ((opsFC st ops).main.output n).1.map (·.map (·.zval env)) =
          CompiledStep.squeezesFrom (Duplex.poseidonZ q) (zState env st) (ops.map (opZ env)) ∧
        zState env ((opsFC st ops).main.output n).2 =
          CompiledStep.stateOn (Duplex.poseidonZ q) (zState env st) (ops.map (opZ env))
  | [], _, _, _, _ => ⟨rfl, rfl⟩
  | .absorb xs :: ops, st, n, env, h => by
    obtain ⟨ha, hrest⟩ := (FormalCircuit.andThen_spec _ _ n env).mp h
    obtain ⟨h₁, h₂⟩ := opsFC_run ops _ _ env hrest
    rw [absorbFC_run xs st n env ha] at h₁ h₂
    rw [List.map_cons, opZ, CompiledStep.squeezesFrom, CompiledStep.stateOn_absorb]
    exact ⟨h₁, h₂⟩
  | .squeeze k :: ops, st, n, env, h => by
    obtain ⟨hs, hrest⟩ := (FormalCircuit.andThen_spec _ _ n env).mp h
    obtain ⟨h₁, h₂⟩ := opsFC_run ops _ _ env hrest
    have hsq := squeezeFC_run k st n env hs
    have e₁ : zState env ((squeezeFC st k).main.output n).2 =
        ((RoK.Duplex.squeeze (zState env st) k).run (Duplex.poseidonZ q)).2 := congrArg Prod.snd hsq
    rw [e₁] at h₁ h₂
    rw [List.map_cons, opZ, CompiledStep.squeezesFrom, CompiledStep.stateOn_squeeze,
      ← congrArg Prod.fst hsq]
    exact ⟨congrArg (List.cons _) h₁, h₂⟩

/-- **The transcript's rows give the verifier's squeezes on Poseidon2**: the forms of each
squeeze, at `env`, are the elements `CompiledStep.squeezesM` returns from the capacity and the
operations at `env`, with `poseidonZ` answering the permutation's calls. -/
theorem transcriptFC_run (root : Fin 4 → Lin q) (ops : List (RoK.SpongeOp (Lin q))) (n : ℕ)
    (env : Env q) (h : (transcriptFC root ops).Spec n env) :
    ((transcriptFC root ops).main.output n).map (·.map (·.zval env)) =
      (CompiledStep.squeezesM (r := 12) (fun j => (root j).zval env) (ops.map (opZ env))).run
        (Duplex.poseidonZ q) := by
  rw [CompiledStep.squeezesM_run, ← zState_init]
  exact (opsFC_run ops _ n env h).1

/-- **Soundness from the rows.** For a capacity and absorbed forms that depend only on the
columns below the start, the transcript's rows give the verifier's squeezes on Poseidon2. -/
theorem transcript_rows_sound {root : Fin 4 → Lin q} {ops : List (RoK.SpongeOp (Lin q))} {n : ℕ}
    (env : Env q) (hr : ∀ j, (root j).DependsBelow n) (hops : OpsDepend ops n)
    (h : RowsHold env (rows ((transcriptFC root ops).main.ops n))) :
    ((transcriptFC root ops).main.output n).map (·.map (·.zval env)) =
      (CompiledStep.squeezesM (r := 12) (fun j => (root j).zval env) (ops.map (opZ env))).run
        (Duplex.poseidonZ q) :=
  transcriptFC_run root ops n env
    ((transcriptFC root ops).sound n env (transcriptFC_assume hr hops).1 h)

end Field

/-- **Completeness.** The transcript's prover `fill` makes every row hold and changes only the
transcript's own columns, from any assignment. -/
theorem transcript_complete {root : Fin 4 → Lin q} {ops : List (RoK.SpongeOp (Lin q))} {n : ℕ}
    (env : Env q) (hr : ∀ j, (root j).DependsBelow n) (hops : OpsDepend ops n) :
    AgreesOutside env (fill ((transcriptFC root ops).main.ops n) env) n
        (width ((transcriptFC root ops).main.ops n)) ∧
      RowsHold (fill ((transcriptFC root ops).main.ops n) env)
        (rows ((transcriptFC root ops).main.ops n)) :=
  (transcriptFC root ops).complete n env (transcriptFC_assume hr hops).1
    (transcriptFC_noPre root ops n env)

/-- **Soundness of the hash from the rows**, for any input and output lengths. -/
theorem hash_rows_run {root : Fin 4 → Lin q} {xs : List (Lin q)} (k : ℕ) {n : ℕ} (env : Env q)
    (hr : ∀ j, (root j).DependsBelow n) (hx : ∀ x ∈ xs, x.DependsBelow n)
    (h : RowsHold env (rows ((hashFC root xs k).main.ops n))) :
    ((hashFC root xs k).main.output n).map (·.zval env) =
      (RoK.Duplex.hash (fun j => (root j).zval env) (xs.map (·.zval env)) k).run
        (Duplex.poseidonZ q) :=
  hashFC_run root xs k n env ((hashFC root xs k).sound n env (hashFC_assume k hr hx).1 h)

/-- **Completeness of the hash**: its prover `fill` makes every row hold and changes only the
hash's own columns, from any assignment. -/
theorem hash_rows_complete {root : Fin 4 → Lin q} {xs : List (Lin q)} (k : ℕ) {n : ℕ}
    (env : Env q) (hr : ∀ j, (root j).DependsBelow n) (hx : ∀ x ∈ xs, x.DependsBelow n) :
    AgreesOutside env (fill ((hashFC root xs k).main.ops n) env) n
        (width ((hashFC root xs k).main.ops n)) ∧
      RowsHold (fill ((hashFC root xs k).main.ops n) env) (rows ((hashFC root xs k).main.ops n)) :=
  (hashFC root xs k).complete n env (hashFC_assume k hr hx).1 (hashFC_noPre root xs k n env)

end Circuit

end ProtogaLattice.Exec
