import ProtogaLattice.Implementation.Circuits.Gadgets.Poseidon2
import ProtogaLattice.Implementation.Transcript.FiatShamir.Duplex

/-!
# DR-008's duplex sponge as a formal circuit

Decision record: `paper/decisions/DR-018-recursive-verifier.md`, Phase 3c. The in-circuit verifier
hashes its transcript, the accumulator digest and the state hash with DR-008's duplex sponge
(`Implementation.Transcript.FiatShamir.Duplex`, `Spec.Transcript.Duplex.Model`): Poseidon2 on 16 elements, rate 12, capacity 4. The sponge's
positions do not depend on the data, so the circuit runs `RoK.Duplex.addAt` and `RoK.Duplex.readAt` on
linear forms and replaces each call of the permutation by Poseidon2's formal circuit.

* `blockList`, `blockOf`: a state's 16 entries as a list, rate first, and back, as `Duplex.ofBlock` and
  `Duplex.toBlock` read them.
* `permBlockFC b`: the permutation on a block of forms, `permCircuit` with its result as a block.
* `absorbFC st xs`, `squeezeFC st k`: absorb `xs` and squeeze `k` elements from the sponge state of
  forms `st`, each permutation call where `RoK.Duplex.absorbOne` and `squeezeOne` call it.
  `hashFC root xs k`: from the initial state at `root`, absorb then squeeze, as `RoK.Duplex.hash`.
* `hashFC_sound`: its rows give `Duplex.hash Duplex.v1 tag` of the absorbed values.
-/

namespace ProtogaLattice.Exec.Circuit

open Fin.CommRing

variable {q : ℕ} [NeZero q]

/-- A sponge state of forms. -/
abbrev LState (q : ℕ) := RoK.DState (Lin q) 12 4

/-- A block of forms. -/
abbrev LBlock (q : ℕ) := RoK.Block (Lin q) 12 4

/-- A block's 16 entries, the rate first. -/
def blockList {α : Type} (b : RoK.Block α 12 4) : List α :=
  List.ofFn fun i : Fin 16 => if h : i.val < 12 then b.1 ⟨i, h⟩ else b.2 ⟨i - 12, by omega⟩

/-- A list's first 16 entries as a block, zero past its end. -/
def blockOf {α : Type} [Zero α] (l : List α) : RoK.Block α 12 4 :=
  (fun i => l.getD i 0, fun j => l.getD (12 + j) 0)

/-- A block of forms at `env`. -/
def evalBlock (env : Env q) (b : LBlock q) : Duplex.Block q :=
  (fun i => (b.1 i).eval env, fun j => (b.2 j).eval env)

/-- A sponge state of forms at `env`: its block's values, and its positions. -/
def evalState (env : Env q) (st : LState q) : Duplex.State q :=
  ⟨evalBlock env st.block, st.absorbPos, st.squeezePos⟩

theorem length_blockList {α : Type} (b : RoK.Block α 12 4) : (blockList b).length = 16 :=
  List.length_ofFn

theorem blockList_eval (env : Env q) (b : LBlock q) :
    (blockList b).map (·.eval env) = Duplex.ofBlock (evalBlock env b) := by
  simp only [blockList, Duplex.ofBlock, List.map_ofFn, evalBlock]
  congr 1
  funext i
  simp only [Function.comp_apply]
  split <;> rfl

theorem blockOf_eval (env : Env q) (l : List (Lin q)) :
    evalBlock env (blockOf l) = Duplex.toBlock (l.map (·.eval env)) := by
  simp only [evalBlock, blockOf, Duplex.toBlock]
  congr 1 <;> funext i <;>
    exact (Poseidon2.getD_map_zero (e := fun f : Lin q => f.eval env) (Lin.eval_zero env) _ _).symm

/-! ## The permutation on a block -/

/-- Poseidon2 on a block of forms: `permCircuit` on its 16 entries, its result as a block. -/
def permBlockFC (b : LBlock q) : FormalCircuit q (LBlock q) :=
  (permCircuit Poseidon2.v1 rfl (blockList b) (by rw [length_blockList]; norm_num)).mapOut blockOf

/-- Its rows give the sponge's permutation of the block's values. -/
theorem permBlockFC_spec {b : LBlock q} {n : ℕ} {env : Env q} (h : (permBlockFC b).Spec n env) :
    evalBlock env ((permBlockFC b).main.output n) = Duplex.v1.permute (evalBlock env b) := by
  rw [permBlockFC, FormalCircuit.mapOut_output, blockOf_eval]
  have : ((perm Poseidon2.v1 (blockList b)).output n).map (·.eval env) =
      Poseidon2.permute Poseidon2.v1 ((blockList b).map (·.eval env)) := h
  rw [show (permCircuit Poseidon2.v1 rfl (blockList b) _).main = perm Poseidon2.v1 (blockList b)
    from rfl, this, blockList_eval]
  rfl

theorem permBlockFC_assumptions {b : LBlock q} {n : ℕ} :
    (permBlockFC b).Assumptions n ↔ ∀ f ∈ blockList b, f.DependsBelow n := Iff.rfl

theorem permBlockFC_pre (b : LBlock q) (n : ℕ) (env : Env q) : (permBlockFC b).Pre n env := trivial

/-- The permutation's output forms depend only on the columns below its end. -/
theorem permBlockFC_output_depends {b : LBlock q} {n : ℕ} (hb : ∀ f ∈ blockList b, f.DependsBelow n) :
    (∀ i, (((permBlockFC b).main.output n).1 i).DependsBelow ((permBlockFC b).main.next n)) ∧
      ∀ j, (((permBlockFC b).main.output n).2 j).DependsBelow ((permBlockFC b).main.next n) := by
  have hloc : ∀ env env' : Env q, (∀ i < (permRun Poseidon2.v1 (blockList b) n).next, env i = env' i) →
      (permRun Poseidon2.v1 (blockList b) n).forms.map (·.eval env) =
        (permRun Poseidon2.v1 (blockList b) n).forms.map (·.eval env') :=
    fun env env' h => (permAt_local (P := Poseidon2.v1) hb
      (Poseidon2.v1.fullRounds + Poseidon2.v1.partialRounds) env env' h).1
  have key : ∀ k, (((permRun Poseidon2.v1 (blockList b) n).forms.getD k 0 : Lin q)).DependsBelow
      (permRun Poseidon2.v1 (blockList b) n).next := fun k env env' h => by
    rw [← Poseidon2.getD_map_zero (e := fun f : Lin q => f.eval env) (Lin.eval_zero env),
      ← Poseidon2.getD_map_zero (e := fun f : Lin q => f.eval env') (Lin.eval_zero env'),
      hloc env env' h]
  rw [show (permBlockFC b).main.output n = blockOf (permRun Poseidon2.v1 (blockList b) n).forms from rfl,
    show (permBlockFC b).main.next n = (permRun Poseidon2.v1 (blockList b) n).next from rfl]
  exact ⟨fun i => key i, fun j => key (12 + j)⟩

attribute [irreducible] permBlockFC

/-! ## Absorb, squeeze, hash -/

/-- Absorb the forms `xs` into the state `st`: each element through `RoK.Duplex.addAt`, after a
permutation when the rate is full, and then the squeeze position full. -/
def absorbFC : LState q → List (Lin q) → FormalCircuit q (LState q)
  | st, [] => FormalCircuit.pureFC { st with squeezePos := Fin.last 12 }
  | st, x :: xs =>
    if st.absorbPos = Fin.last 12 then
      (permBlockFC st.block).andThen fun b => absorbFC (RoK.Duplex.addAt ⟨b, 0, st.squeezePos⟩ x) xs
    else absorbFC (RoK.Duplex.addAt st x) xs

/-- Squeeze `k` forms from the state `st`: each through `RoK.Duplex.readAt`, after a permutation when
the rate is used up. -/
def squeezeFC : LState q → ℕ → FormalCircuit q (List (Lin q) × LState q)
  | st, 0 => FormalCircuit.pureFC ([], st)
  | st, k + 1 =>
    if st.squeezePos = Fin.last 12 then
      (permBlockFC st.block).andThen fun b =>
        (squeezeFC (RoK.Duplex.readAt (⟨b, 0, 0⟩ : LState q)).2 k).mapOut fun p =>
          ((RoK.Duplex.readAt (⟨b, 0, 0⟩ : LState q)).1 :: p.1, p.2)
    else
      (squeezeFC (RoK.Duplex.readAt st).2 k).mapOut fun p => ((RoK.Duplex.readAt st).1 :: p.1, p.2)

/-- The sponge as a hash from the capacity `root`: absorb `xs`, then squeeze `k` forms. -/
def hashFC (root : Fin 4 → Lin q) (xs : List (Lin q)) (k : ℕ) : FormalCircuit q (List (Lin q)) :=
  (absorbFC (RoK.Duplex.init root) xs).andThen fun st => (squeezeFC st k).mapOut Prod.fst

/-! ## The sponge on values -/

/-- One absorbed element on values, `RoK.Duplex.absorbOne` run with the sponge's permutation. -/
def absorbV (st : Duplex.State q) (x : Fin q) : Duplex.State q :=
  if st.absorbPos = Fin.last 12 then RoK.Duplex.addAt ⟨Duplex.v1.permute st.block, 0, st.squeezePos⟩ x
  else RoK.Duplex.addAt st x

/-- One squeezed element on values. -/
def squeezeV (st : Duplex.State q) : Fin q × Duplex.State q :=
  if st.squeezePos = Fin.last 12 then RoK.Duplex.readAt ⟨Duplex.v1.permute st.block, 0, 0⟩
  else RoK.Duplex.readAt st

/-- `k` squeezed elements on values. -/
def squeezeVs : Duplex.State q → ℕ → List (Fin q) × Duplex.State q
  | st, 0 => ([], st)
  | st, k + 1 => ((squeezeV st).1 :: (squeezeVs (squeezeV st).2 k).1, (squeezeVs (squeezeV st).2 k).2)

theorem run_absorbOne (st : Duplex.State q) (x : Fin q) :
    (RoK.Duplex.absorbOne st x).run Duplex.v1.permute = absorbV st x := by
  unfold RoK.Duplex.absorbOne absorbV
  by_cases h : st.absorbPos = Fin.last 12
  · rw [ite_eq_left h, ite_eq_left h, RoK.OracleComp.run_map, RoK.OracleComp.run_ask]
  · rw [ite_eq_right h, ite_eq_right h]
    rfl

theorem run_absorb (st : Duplex.State q) (xs : List (Fin q)) :
    (RoK.Duplex.absorb st xs).run Duplex.v1.permute =
      { xs.foldl absorbV st with squeezePos := Fin.last 12 } := by
  rw [RoK.Duplex.absorb, RoK.OracleComp.run_map, RoK.OracleComp.run_foldlM]
  have : (fun s x => (RoK.Duplex.absorbOne s x).run Duplex.v1.permute) = (absorbV (q := q)) :=
    funext fun s => funext fun x => run_absorbOne s x
  rw [this]

theorem run_squeezeOne (st : Duplex.State q) :
    (RoK.Duplex.squeezeOne st).run Duplex.v1.permute = squeezeV st := by
  unfold RoK.Duplex.squeezeOne squeezeV
  by_cases h : st.squeezePos = Fin.last 12
  · rw [ite_eq_left h, ite_eq_left h, RoK.OracleComp.run_map, RoK.OracleComp.run_ask]
  · rw [ite_eq_right h, ite_eq_right h]
    rfl

theorem run_squeeze : ∀ (st : Duplex.State q) (k : ℕ),
    (RoK.Duplex.squeeze st k).run Duplex.v1.permute = squeezeVs st k
  | st, 0 => rfl
  | st, k + 1 => by
    rw [RoK.Duplex.squeeze, RoK.OracleComp.bind_eq, RoK.OracleComp.run_bind, run_squeezeOne,
      RoK.OracleComp.run_map, run_squeeze, squeezeVs]

/-- DR-008's hash on values: absorb, then squeeze, with the sponge's permutation. -/
theorem hash_eq (tag : Fin q × Fin q) (xs : List (Fin q)) (k : ℕ) :
    Duplex.hash Duplex.v1 tag xs k =
      (squeezeVs { xs.foldl absorbV (RoK.Duplex.init (Duplex.rootOf tag)) with
        squeezePos := Fin.last 12 } k).1 := by
  rw [Duplex.hash, RoK.Duplex.hash, RoK.OracleComp.bind_eq, RoK.OracleComp.run_bind, run_absorb,
    RoK.OracleComp.run_map, run_squeeze]

/-! ## The circuit follows the sponge on values -/

theorem evalState_addAt (env : Env q) (st : LState q) (x : Lin q) :
    evalState env (RoK.Duplex.addAt st x) = RoK.Duplex.addAt (evalState env st) (x.eval env) := by
  unfold RoK.Duplex.addAt evalState
  by_cases h : st.absorbPos.val < 12
  · rw [dite_eq_left h, dite_eq_left h]
    simp only [evalBlock, RoK.DState.mk.injEq, Prod.mk.injEq, and_true]
    funext j
    simp only [Function.update_apply]
    split <;> simp [Lin.eval_add, *]
  · rw [dite_eq_right h, dite_eq_right h]

theorem evalState_readAt (env : Env q) (st : LState q) :
    ((RoK.Duplex.readAt st).1.eval env, evalState env (RoK.Duplex.readAt st).2) =
      RoK.Duplex.readAt (evalState env st) := by
  unfold RoK.Duplex.readAt evalState
  by_cases h : st.squeezePos.val < 12
  · rw [dite_eq_left h, dite_eq_left h]
    rfl
  · rw [dite_eq_right h, dite_eq_right h, Lin.eval_zero]

theorem absorbFC_sound : ∀ (xs : List (Lin q)) (st : LState q) (n : ℕ) (env : Env q),
    (absorbFC st xs).Spec n env →
      evalState env ((absorbFC st xs).main.output n) =
        { (xs.map (·.eval env)).foldl absorbV (evalState env st) with squeezePos := Fin.last 12 }
  | [], st, n, env, _ => rfl
  | x :: xs, st, n, env, h => by
    by_cases hp : st.absorbPos = Fin.last 12
    · rw [absorbFC, ite_eq_left hp] at h ⊢
      obtain ⟨hperm, hrest⟩ := (FormalCircuit.andThen_spec _ _ n env).mp h
      rw [FormalCircuit.andThen_output, absorbFC_sound xs _ _ env hrest, evalState_addAt,
        List.map_cons, List.foldl_cons]
      have key : RoK.Duplex.addAt (evalState env
          (⟨(permBlockFC st.block).main.output n, 0, st.squeezePos⟩ : LState q)) (x.eval env) =
          absorbV (evalState env st) (x.eval env) := by
        rw [absorbV, ite_eq_left (show (evalState env st).absorbPos = Fin.last 12 from hp)]
        show RoK.Duplex.addAt ⟨evalBlock env ((permBlockFC st.block).main.output n), 0,
          st.squeezePos⟩ (x.eval env) = _
        rw [permBlockFC_spec hperm]
        rfl
      rw [key]
    · rw [absorbFC, ite_eq_right hp] at h ⊢
      rw [absorbFC_sound xs _ n env h, evalState_addAt, List.map_cons, List.foldl_cons, absorbV,
        ite_eq_right (show ¬ (evalState env st).absorbPos = Fin.last 12 from hp)]

theorem squeezeFC_sound : ∀ (k : ℕ) (st : LState q) (n : ℕ) (env : Env q),
    (squeezeFC st k).Spec n env →
      (((squeezeFC st k).main.output n).1.map (·.eval env),
        evalState env ((squeezeFC st k).main.output n).2) = squeezeVs (evalState env st) k
  | 0, st, n, env, _ => rfl
  | k + 1, st, n, env, h => by
    by_cases hp : st.squeezePos = Fin.last 12
    · rw [squeezeFC, ite_eq_left hp] at h ⊢
      obtain ⟨hperm, hrest⟩ := (FormalCircuit.andThen_spec _ _ n env).mp h
      have ih := squeezeFC_sound k (RoK.Duplex.readAt
        (⟨(permBlockFC st.block).main.output n, 0, 0⟩ : LState q)).2 _ env hrest
      have hr := evalState_readAt env (⟨(permBlockFC st.block).main.output n, 0, 0⟩ : LState q)
      have hsq : squeezeV (evalState env st) =
          RoK.Duplex.readAt (evalState env (⟨(permBlockFC st.block).main.output n, 0, 0⟩ : LState q)) := by
        rw [squeezeV, ite_eq_left (show (evalState env st).squeezePos = Fin.last 12 from hp)]
        show _ = RoK.Duplex.readAt ⟨evalBlock env ((permBlockFC st.block).main.output n), 0, 0⟩
        rw [permBlockFC_spec hperm]
        rfl
      rw [squeezeVs, hsq, ← hr, ← ih, FormalCircuit.andThen_output]
      rfl
    · rw [squeezeFC, ite_eq_right hp] at h ⊢
      have ih := squeezeFC_sound k (RoK.Duplex.readAt st).2 n env h
      have hr := evalState_readAt env st
      have hsq : squeezeV (evalState env st) = RoK.Duplex.readAt (evalState env st) := by
        rw [squeezeV, ite_eq_right (show ¬ (evalState env st).squeezePos = Fin.last 12 from hp)]
      rw [squeezeVs, hsq, ← hr, ← ih]
      rfl

/-- The constant forms of a capacity. -/
def rootForms (tag : Fin q × Fin q) : Fin 4 → Lin q :=
  fun j => Lin.ofConst (Duplex.rootOf tag j)

/-- The hash's meaning: its result is DR-008's hash of the absorbed values under `tag`. -/
theorem hashFC_sound (tag : Fin q × Fin q) (xs : List (Lin q)) (k n : ℕ) (env : Env q)
    (h : (hashFC (rootForms tag) xs k).Spec n env) :
    ((hashFC (rootForms tag) xs k).main.output n).map (·.eval env) =
      Duplex.hash Duplex.v1 tag (xs.map (·.eval env)) k := by
  obtain ⟨habs, hsq⟩ := (FormalCircuit.andThen_spec _ _ n env).mp h
  have ha := absorbFC_sound xs (RoK.Duplex.init (rootForms tag)) n env habs
  have hs := squeezeFC_sound k _ _ env hsq
  have hinit : evalState env (RoK.Duplex.init (rootForms tag)) =
      RoK.Duplex.init (Duplex.rootOf tag) := by
    simp only [evalState, RoK.Duplex.init, evalBlock, rootForms, Lin.eval_ofConst]
    congr
  rw [hash_eq, ← hinit, ← ha, ← hs, hashFC, FormalCircuit.andThen_output,
    FormalCircuit.mapOut_output]

/-! ## Completeness -/

/-- Every form of the state depends only on the columns below `n`. -/
def StateDepends (st : LState q) (n : ℕ) : Prop :=
  (∀ i, (st.block.1 i).DependsBelow n) ∧ ∀ j, (st.block.2 j).DependsBelow n

theorem StateDepends.mono {st : LState q} {n m : ℕ} (h : StateDepends st n) (hm : n ≤ m) :
    StateDepends st m :=
  ⟨fun i => (h.1 i).mono hm, fun j => (h.2 j).mono hm⟩

theorem StateDepends.blockList {st : LState q} {n : ℕ} (h : StateDepends st n) :
    ∀ f ∈ blockList st.block, f.DependsBelow n := by
  intro f hf
  obtain ⟨i, rfl⟩ := List.mem_ofFn.mp hf
  split
  · exact h.1 _
  · exact h.2 _

theorem StateDepends.addAt {st : LState q} {x : Lin q} {n : ℕ} (h : StateDepends st n)
    (hx : x.DependsBelow n) : StateDepends (RoK.Duplex.addAt st x) n := by
  unfold RoK.Duplex.addAt
  split
  · refine ⟨fun i => ?_, h.2⟩
    simp only [Function.update_apply]
    split
    · exact (h.1 _).add hx
    · exact h.1 i
  · exact h

theorem StateDepends.readAt {st : LState q} {n : ℕ} (h : StateDepends st n) :
    StateDepends (RoK.Duplex.readAt st).2 n := by
  unfold RoK.Duplex.readAt
  split
  · exact h
  · exact h

theorem StateDepends.readAt_fst {st : LState q} {n : ℕ} (h : StateDepends st n) :
    ((RoK.Duplex.readAt st).1).DependsBelow n := by
  unfold RoK.Duplex.readAt
  split
  · exact h.1 _
  · exact Lin.dependsBelow_zero n

theorem permBlockFC_state {st : LState q} {n : ℕ} (h : StateDepends st n) (a s : Fin 13) :
    StateDepends (⟨(permBlockFC st.block).main.output n, a, s⟩ : LState q)
      ((permBlockFC st.block).main.next n) :=
  permBlockFC_output_depends h.blockList

theorem absorbFC_assumptions : ∀ (xs : List (Lin q)) (st : LState q) (n : ℕ),
    StateDepends st n → (∀ x ∈ xs, x.DependsBelow n) →
      (absorbFC st xs).Assumptions n ∧
        StateDepends ((absorbFC st xs).main.output n) ((absorbFC st xs).main.next n)
  | [], st, n, h, _ => ⟨trivial, h⟩
  | x :: xs, st, n, h, hx => by
    by_cases hp : st.absorbPos = Fin.last 12
    · rw [absorbFC, ite_eq_left hp]
      have hnext := (permBlockFC st.block).le_next n
      have hst := (permBlockFC_state h 0 st.squeezePos).addAt
        ((hx x (List.mem_cons_self ..)).mono hnext)
      obtain ⟨ha, hd⟩ := absorbFC_assumptions xs _ _ hst
        fun y hy => (hx y (List.mem_cons_of_mem _ hy)).mono hnext
      exact ⟨(FormalCircuit.andThen_assumptions _ _ n).mpr
        ⟨permBlockFC_assumptions.mpr h.blockList, ha⟩, hd⟩
    · rw [absorbFC, ite_eq_right hp]
      exact absorbFC_assumptions xs _ n (h.addAt (hx x (List.mem_cons_self ..)))
        fun y hy => hx y (List.mem_cons_of_mem _ hy)

theorem squeezeFC_assumptions : ∀ (k : ℕ) (st : LState q) (n : ℕ),
    StateDepends st n → (squeezeFC st k).Assumptions n
  | 0, _, _, _ => trivial
  | k + 1, st, n, h => by
    by_cases hp : st.squeezePos = Fin.last 12
    · rw [squeezeFC, ite_eq_left hp]
      exact (FormalCircuit.andThen_assumptions _ _ n).mpr ⟨permBlockFC_assumptions.mpr h.blockList,
        squeezeFC_assumptions k _ _ (permBlockFC_state h 0 0).readAt⟩
    · rw [squeezeFC, ite_eq_right hp]
      exact squeezeFC_assumptions k _ n h.readAt

/-- The squeezed forms and the state after depend only on the columns below the squeeze's end. -/
theorem squeezeFC_depends : ∀ (k : ℕ) (st : LState q) (n : ℕ), StateDepends st n →
    (∀ f ∈ ((squeezeFC st k).main.output n).1, f.DependsBelow ((squeezeFC st k).main.next n)) ∧
      StateDepends ((squeezeFC st k).main.output n).2 ((squeezeFC st k).main.next n)
  | 0, _, _, h => ⟨fun _ hf => absurd hf List.not_mem_nil, h⟩
  | k + 1, st, n, h => by
    by_cases hp : st.squeezePos = Fin.last 12
    · rw [squeezeFC, ite_eq_left hp]
      have hst := (permBlockFC_state h 0 0)
      obtain ⟨ho, hs⟩ := squeezeFC_depends k _ _ hst.readAt
      have hle := (squeezeFC (RoK.Duplex.readAt (⟨(permBlockFC st.block).main.output n, 0, 0⟩ :
        LState q)).2 k).le_next ((permBlockFC st.block).main.next n)
      refine ⟨fun f hf => ?_, hs⟩
      rcases List.mem_cons.mp hf with rfl | hf
      · exact hst.readAt_fst.mono hle
      · exact ho f hf
    · rw [squeezeFC, ite_eq_right hp]
      obtain ⟨ho, hs⟩ := squeezeFC_depends k _ n h.readAt
      have hle := (squeezeFC (RoK.Duplex.readAt st).2 k).le_next n
      refine ⟨fun f hf => ?_, hs⟩
      rcases List.mem_cons.mp hf with rfl | hf
      · exact h.readAt_fst.mono hle
      · exact ho f hf

theorem absorbFC_pre : ∀ (xs : List (Lin q)) (st : LState q) (n : ℕ) (env : Env q),
    (absorbFC st xs).Pre n env
  | [], _, _, _ => trivial
  | x :: xs, st, n, env => by
    by_cases hp : st.absorbPos = Fin.last 12
    · rw [absorbFC, ite_eq_left hp]
      exact (FormalCircuit.andThen_pre _ _ n env).mpr ⟨permBlockFC_pre _ _ _, absorbFC_pre xs _ _ _⟩
    · rw [absorbFC, ite_eq_right hp]
      exact absorbFC_pre xs _ n env

theorem squeezeFC_pre : ∀ (k : ℕ) (st : LState q) (n : ℕ) (env : Env q), (squeezeFC st k).Pre n env
  | 0, _, _, _ => trivial
  | k + 1, st, n, env => by
    by_cases hp : st.squeezePos = Fin.last 12
    · rw [squeezeFC, ite_eq_left hp]
      exact (FormalCircuit.andThen_pre _ _ n env).mpr ⟨permBlockFC_pre _ _ _, squeezeFC_pre k _ _ _⟩
    · rw [squeezeFC, ite_eq_right hp]
      exact squeezeFC_pre k _ n env

theorem init_depends (tag : Fin q × Fin q) (n : ℕ) :
    StateDepends (RoK.Duplex.init (rootForms tag) : LState q) n :=
  ⟨fun _ => Lin.dependsBelow_zero n, fun j env env' _ => by
    show (rootForms tag j).eval env = (rootForms tag j).eval env'
    simp only [rootForms, Lin.eval_ofConst]⟩

/-- The hash's assumptions hold, and its precondition, for absorbed forms that depend only on the
columns below its start. -/
theorem hashFC_assumptions (tag : Fin q × Fin q) (xs : List (Lin q)) (k n : ℕ)
    (hx : ∀ x ∈ xs, x.DependsBelow n) : (hashFC (rootForms tag) xs k).Assumptions n := by
  obtain ⟨ha, hd⟩ := absorbFC_assumptions xs _ n (init_depends tag n) hx
  exact (FormalCircuit.andThen_assumptions _ _ n).mpr ⟨ha, squeezeFC_assumptions k _ _ hd⟩

/-- The hash's result depends only on the columns below its end. -/
theorem hashFC_depends (tag : Fin q × Fin q) (xs : List (Lin q)) (k n : ℕ)
    (hx : ∀ x ∈ xs, x.DependsBelow n) :
    ∀ f ∈ (hashFC (rootForms tag) xs k).main.output n,
      f.DependsBelow ((hashFC (rootForms tag) xs k).main.next n) := by
  obtain ⟨_, hd⟩ := absorbFC_assumptions xs _ n (init_depends tag n) hx
  exact (squeezeFC_depends k _ _ hd).1

theorem hashFC_pre (tag : Fin q × Fin q) (xs : List (Lin q)) (k n : ℕ) (env : Env q) :
    (hashFC (rootForms tag) xs k).Pre n env :=
  (FormalCircuit.andThen_pre _ _ n env).mpr ⟨absorbFC_pre _ _ _ _, squeezeFC_pre _ _ _ _⟩

/-- The hash's rows give DR-008's hash of the absorbed values. -/
theorem hash_rows_sound (tag : Fin q × Fin q) (xs : List (Lin q)) (k n : ℕ) (env : Env q)
    (hx : ∀ x ∈ xs, x.DependsBelow n)
    (h : RowsHold env (rows ((hashFC (rootForms tag) xs k).main.ops n))) :
    ((hashFC (rootForms tag) xs k).main.output n).map (·.eval env) =
      Duplex.hash Duplex.v1 tag (xs.map (·.eval env)) k :=
  hashFC_sound tag xs k n env ((hashFC _ xs k).sound n env (hashFC_assumptions tag xs k n hx) h)

/-- The hash's prover makes every row hold and changes only its own columns. -/
theorem hash_complete (tag : Fin q × Fin q) (xs : List (Lin q)) (k n : ℕ) (env : Env q)
    (hx : ∀ x ∈ xs, x.DependsBelow n) :
    AgreesOutside env (fill ((hashFC (rootForms tag) xs k).main.ops n) env) n
        (width ((hashFC (rootForms tag) xs k).main.ops n)) ∧
      RowsHold (fill ((hashFC (rootForms tag) xs k).main.ops n) env)
        (rows ((hashFC (rootForms tag) xs k).main.ops n)) :=
  (hashFC _ xs k).complete n env (hashFC_assumptions tag xs k n hx) (hashFC_pre tag xs k n env)

end ProtogaLattice.Exec.Circuit
