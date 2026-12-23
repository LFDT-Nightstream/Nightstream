import ProtogaLattice.Spec.Accumulation.Hash.Compiled
import ProtogaLattice.Proofs.Transcript.Duplex.Trace

/-!
# The compiled step's transcript: its calls and its squeezes

`Spec.Accumulation.Hash.Compiled` runs the transcript once and keeps every squeeze
(`squeezesM`), and states the challenges squeeze by squeeze, each read from the prefix of the
operations that ends with it (`challengesOn`). This module shows that the two agree, and that the
transcript's calls are those of `Duplex.run` on `transcriptOps`, so that the lemmas on the
sponge's trace and its backtracking (`Proofs.Transcript.Duplex.Trace`) apply to it.

* `stateOn`, `squeezesFrom`: the state after operations and the elements of their squeezes, as
  functions of the answers.
* `squeezesM_run`, `trace_squeezesM`: the run of `squeezesM` is `squeezesFrom`, and its trace is
  the trace of `Duplex.run`.
* `squeezesFrom_append`, `length_squeezesFrom`, `run_append_squeeze`,
  `squeezesM_getD_prefix`: squeeze number `squeezeCount pre − 1` of operations that start with
  `pre`, a list that ends in a squeeze, is the last squeeze of `Duplex.run` on `pre`. A prefix's
  squeezes do not depend on what follows it.
* `squeezeCount_firstOps`, `squeezeCount_secondOps`, `firstOps_append_drop`,
  `secondOps_append_drop`: the index of each squeeze of `transcriptOps`.
* `challengesOf_squeezesM`: the challenges read by index from the run of `squeezesM` are
  `challengesOn`.
-/

namespace ProtogaLattice.Protocols.HashAccumulation.CompiledStep

open ProtogaLattice.RoK ProtogaLattice.RoK.Code ProtogaLattice.RoK.HashTree ProtogaLattice.Exec

section Sponge

variable {F : Type} [Field F] {r c : ℕ} (O : Block F r c → Block F r c)

/-- The sponge's state after the operations `ops` from the state `st`, with `O` answering. -/
def stateOn (st : DState F r c) (ops : List (SpongeOp F)) : DState F r c :=
  (ops.foldl (fun b o => (Duplex.step b o).run O) (st, [])).1

/-- The elements of each squeeze of the operations `ops` from the state `st`, in order, with `O`
answering. -/
def squeezesFrom : DState F r c → List (SpongeOp F) → List (List F)
  | _, [] => []
  | st, .absorb xs :: ops => squeezesFrom ((Duplex.absorb st xs).run O) ops
  | st, .squeeze n :: ops =>
    ((Duplex.squeeze st n).run O).1 :: squeezesFrom ((Duplex.squeeze st n).run O).2 ops

theorem step_run_irrel (st : DState F r c) (l l' : List F) (o : SpongeOp F) :
    (Duplex.step (st, l) o).run O = (Duplex.step (st, l') o).run O := by
  cases o <;> rfl

theorem foldl_step_fst (ops : List (SpongeOp F)) (st : DState F r c) (l l' : List F) :
    (ops.foldl (fun b o => (Duplex.step b o).run O) (st, l)).1 =
      (ops.foldl (fun b o => (Duplex.step b o).run O) (st, l')).1 := by
  cases ops with
  | nil => rfl
  | cons o ops => rw [List.foldl_cons, List.foldl_cons, step_run_irrel O st l l']

@[simp] theorem stateOn_nil (st : DState F r c) : stateOn O st [] = st :=
  rfl

@[simp] theorem stateOn_absorb (st : DState F r c) (xs : List F) (ops : List (SpongeOp F)) :
    stateOn O st (.absorb xs :: ops) = stateOn O ((Duplex.absorb st xs).run O) ops := by
  simp [stateOn, Duplex.step]

@[simp] theorem stateOn_squeeze (st : DState F r c) (n : ℕ) (ops : List (SpongeOp F)) :
    stateOn O st (.squeeze n :: ops) = stateOn O ((Duplex.squeeze st n).run O).2 ops := by
  simp only [stateOn, List.foldl_cons, Duplex.step, OracleComp.run_map]
  exact foldl_step_fst O ops _ _ _

theorem stateOn_append (ops₁ ops₂ : List (SpongeOp F)) :
    ∀ st : DState F r c, stateOn O st (ops₁ ++ ops₂) = stateOn O (stateOn O st ops₁) ops₂ := by
  induction ops₁ with
  | nil => exact fun _ => rfl
  | cons o ops ih =>
    intro st
    cases o <;> simp [ih]

theorem squeezesFrom_append (ops₁ ops₂ : List (SpongeOp F)) :
    ∀ st : DState F r c, squeezesFrom O st (ops₁ ++ ops₂) =
      squeezesFrom O st ops₁ ++ squeezesFrom O (stateOn O st ops₁) ops₂ := by
  induction ops₁ with
  | nil => exact fun _ => rfl
  | cons o ops ih =>
    intro st
    cases o <;> simp [squeezesFrom, ih]

omit [Field F] in
theorem squeezeCount_append (ops₁ ops₂ : List (SpongeOp F)) :
    squeezeCount (ops₁ ++ ops₂) = squeezeCount ops₁ + squeezeCount ops₂ := by
  induction ops₁ with
  | nil => simp [squeezeCount]
  | cons o ops ih => cases o <;> simp [squeezeCount, ih]; omega

theorem length_squeezesFrom (ops : List (SpongeOp F)) :
    ∀ st : DState F r c, (squeezesFrom O st ops).length = squeezeCount ops := by
  induction ops with
  | nil => exact fun _ => rfl
  | cons o ops ih =>
    intro st
    cases o <;> simp [squeezesFrom, squeezeCount, ih]

theorem run_foldlM_collectStep (ops : List (SpongeOp F)) :
    ∀ (st : DState F r c) (L : List (List F)),
      (ops.foldlM collectStep (st, L)).run O = (stateOn O st ops, L ++ squeezesFrom O st ops) := by
  induction ops with
  | nil => exact fun st L => by simp [squeezesFrom]; rfl
  | cons o ops ih =>
    intro st L
    rw [List.foldlM_cons, OracleComp.bind_eq, OracleComp.run_bind]
    cases o with
    | absorb xs => simp [collectStep, ih, squeezesFrom]
    | squeeze n => simp [collectStep, ih, squeezesFrom]

/-- The run of `squeezesM` lists the squeezes of the operations from the initial state. -/
theorem squeezesM_run (root : Fin c → F) (ops : List (SpongeOp F)) :
    (squeezesM root ops).run O = squeezesFrom O (Duplex.init root) ops := by
  simp [squeezesM, run_foldlM_collectStep]

theorem trace_foldlM_collectStep (ops : List (SpongeOp F)) :
    ∀ (st : DState F r c) (L : List (List F)) (l : List F),
      (ops.foldlM collectStep (st, L)).trace O = (ops.foldlM Duplex.step (st, l)).trace O := by
  induction ops with
  | nil => exact fun _ _ _ => rfl
  | cons o ops ih =>
    intro st L l
    rw [List.foldlM_cons, List.foldlM_cons, OracleComp.bind_eq, OracleComp.bind_eq,
      OracleComp.trace_bind, OracleComp.trace_bind]
    cases o with
    | absorb xs =>
      simp only [collectStep, Duplex.step, OracleComp.trace_map, OracleComp.run_map]
      rw [ih]
    | squeeze n =>
      simp only [collectStep, Duplex.step, OracleComp.trace_map, OracleComp.run_map]
      rw [ih]

/-- **The transcript's calls are the sponge's.** `squeezesM` makes the calls of `Duplex.run` on
the same operations. -/
theorem trace_squeezesM (root : Fin c → F) (ops : List (SpongeOp F)) :
    (squeezesM root ops).trace O = (Duplex.run root ops).trace O := by
  simp only [squeezesM, OracleComp.trace_map, Duplex.run]
  exact trace_foldlM_collectStep O ops _ _ _

/-- The last squeeze of `Duplex.run` on operations that end in a squeeze. -/
theorem run_append_squeeze (root : Fin c → F) (pre : List (SpongeOp F)) (n : ℕ) :
    ((Duplex.run root (pre ++ [.squeeze n])).run O).2 =
      ((Duplex.squeeze (stateOn O (Duplex.init root) pre) n).run O).1 := by
  simp [Duplex.run, OracleComp.run_foldlM, List.foldl_append, Duplex.step, stateOn]

/-- **A squeeze is read from its prefix.** For operations that start with `pre`, a list that
ends in a squeeze, squeeze number `squeezeCount pre − 1` of `squeezesM` is the last squeeze of
`Duplex.run` on `pre`. -/
theorem squeezesM_getD_prefix (root : Fin c → F) {pre : List (SpongeOp F)}
    (post : List (SpongeOp F)) (hpre : ∃ pre' n, pre = pre' ++ [.squeeze n]) :
    ((squeezesM root (pre ++ post)).run O).getD (squeezeCount pre - 1) [] =
      ((Duplex.run root pre).run O).2 := by
  obtain ⟨pre', n, rfl⟩ := hpre
  rw [squeezesM_run, run_append_squeeze, squeezesFrom_append, squeezesFrom_append]
  have hc : squeezeCount (pre' ++ [SpongeOp.squeeze n]) - 1 =
      (squeezesFrom O (Duplex.init root) pre').length := by
    rw [length_squeezesFrom, squeezeCount_append]
    rfl
  rw [hc]
  simp [squeezesFrom]

end Sponge

section Indices

variable {F K : Type} [Field F] [Field K] [Algebra F K] {r c m κ k ν lam l₂ s t ρ : ℕ}
  (Z : CompiledStep F K c m κ k ν lam l₂ s t ρ)

/-- The operations end in a squeeze. -/
def EndsSqueeze (ops : List (SpongeOp F)) : Prop :=
  ∃ pre n, ops = pre ++ [SpongeOp.squeeze n]

omit [Field F] in
theorem EndsSqueeze.append_left {ops : List (SpongeOp F)} (h : EndsSqueeze ops)
    (pre : List (SpongeOp F)) : EndsSqueeze (pre ++ ops) := by
  obtain ⟨p, n, rfl⟩ := h
  exact ⟨pre ++ p, n, (List.append_assoc ..).symm⟩

theorem roundOps_append (a b : List (List F)) :
    Z.roundOps (a ++ b) = Z.roundOps a ++ Z.roundOps b :=
  List.flatMap_append

theorem squeezeCount_roundOps (msgs : List (List F)) :
    squeezeCount (Z.roundOps msgs) = msgs.length := by
  induction msgs with
  | nil => rfl
  | cons msg msgs ih =>
    rw [show msg :: msgs = [msg] ++ msgs from rfl, roundOps_append, squeezeCount_append, ih]
    simp [roundOps, squeezeCount]
    omega

theorem EndsSqueeze.append_roundOps {ops : List (SpongeOp F)} (h : EndsSqueeze ops)
    (msgs : List (List F)) : EndsSqueeze (ops ++ Z.roundOps msgs) := by
  rcases List.eq_nil_or_concat msgs with rfl | ⟨init, last, rfl⟩
  · simpa [roundOps] using h
  · refine ⟨ops ++ Z.roundOps init ++ [SpongeOp.absorb last], Z.acc.width, ?_⟩
    rw [List.concat_eq_append, roundOps_append]
    simp [roundOps]

theorem endsSqueeze_firstOps (x : Z.Statement) (μs : Fin Z.fresh.width → K)
    (msgs : List (Fin (Z.step.roundDegree + 1) → K)) : EndsSqueeze (Z.firstOps x μs msgs) :=
  EndsSqueeze.append_roundOps Z ⟨[SpongeOp.absorb _], _, rfl⟩ _

theorem endsSqueeze_secondOps (x : Z.Statement) (μs : Fin Z.fresh.width → K)
    (first : Fin lam → Fin (Z.step.roundDegree + 1) → K) (rt : Z.acc.Digest) (ν₀ η : K)
    (msgs : List (Fin 3 → K)) : EndsSqueeze (Z.secondOps x μs first rt ν₀ η msgs) :=
  EndsSqueeze.append_roundOps Z ⟨Z.firstOps x μs (List.ofFn first) ++ [SpongeOp.absorb _], _,
    (List.append_assoc ..).symm⟩ _

theorem squeezeCount_firstOps (x : Z.Statement) (μs : Fin Z.fresh.width → K)
    (msgs : List (Fin (Z.step.roundDegree + 1) → K)) :
    squeezeCount (Z.firstOps x μs msgs) = 1 + msgs.length := by
  rw [firstOps, squeezeCount_append, squeezeCount_roundOps, List.length_map]
  rfl

theorem squeezeCount_secondOps (x : Z.Statement) (μs : Fin Z.fresh.width → K)
    (first : Fin lam → Fin (Z.step.roundDegree + 1) → K) (rt : Z.acc.Digest) (ν₀ η : K)
    (msgs : List (Fin 3 → K)) :
    squeezeCount (Z.secondOps x μs first rt ν₀ η msgs) = 2 + lam + msgs.length := by
  rw [secondOps, squeezeCount_append, squeezeCount_roundOps, List.length_map, midOps,
    squeezeCount_append, squeezeCount_firstOps, List.length_ofFn]
  simp [squeezeCount]
  omega

/-- The operations up to round `i` of the first sum-check start the operations up to any later
round. -/
theorem firstOps_append_drop (x : Z.Statement) (μs : Fin Z.fresh.width → K)
    (msgs : List (Fin (Z.step.roundDegree + 1) → K)) (i : ℕ) :
    Z.firstOps x μs (msgs.take i) ++ Z.roundOps ((msgs.drop i).map Z.encVec) =
      Z.firstOps x μs msgs := by
  rw [firstOps, firstOps, List.append_assoc, ← roundOps_append, ← List.map_append,
    List.take_append_drop]

/-- The operations up to round `i` of the second sum-check start the operations up to any later
round. -/
theorem secondOps_append_drop (x : Z.Statement) (μs : Fin Z.fresh.width → K)
    (first : Fin lam → Fin (Z.step.roundDegree + 1) → K) (rt : Z.acc.Digest) (ν₀ η : K)
    (msgs : List (Fin 3 → K)) (i : ℕ) :
    Z.secondOps x μs first rt ν₀ η (msgs.take i) ++ Z.roundOps ((msgs.drop i).map Z.encVec) =
      Z.secondOps x μs first rt ν₀ η msgs := by
  rw [secondOps, secondOps, List.append_assoc, ← roundOps_append, ← List.map_append,
    List.take_append_drop]

variable (O : Block F r c → Block F r c) (x : Z.Statement)
  (new : AccInstance Z.acc.Digest K m κ ν) (π : Z.Proof)

/-- Squeeze `i ≤ λ` of the transcript is the squeeze that ends the operations up to round `i` of
the first sum-check: the head at `0`, and `γ_j` at `1 + j`. -/
theorem squeezes_getD_first {i : ℕ} (hi : i ≤ lam) :
    ((squeezesM Z.tag (Z.transcriptOps x new π)).run O).getD i [] =
      Z.squeezeOn O (Z.firstOps x π.μs ((List.ofFn π.first).take i)) := by
  have h := squeezesM_getD_prefix O Z.tag
    (Z.roundOps (((List.ofFn π.first).drop i).map Z.encVec) ++
      ([SpongeOp.absorb (List.ofFn new.root ++ Z.encK π.ν₀ ++ Z.encK new.claim.η),
        SpongeOp.squeeze Z.midSize] ++ Z.roundOps ((List.ofFn π.second).map Z.encVec)))
    (endsSqueeze_firstOps Z x π.μs ((List.ofFn π.first).take i))
  have hops : Z.firstOps x π.μs ((List.ofFn π.first).take i) ++
      (Z.roundOps (((List.ofFn π.first).drop i).map Z.encVec) ++
        ([SpongeOp.absorb (List.ofFn new.root ++ Z.encK π.ν₀ ++ Z.encK new.claim.η),
          SpongeOp.squeeze Z.midSize] ++ Z.roundOps ((List.ofFn π.second).map Z.encVec))) =
      Z.transcriptOps x new π := by
    rw [← List.append_assoc, firstOps_append_drop]
    simp [transcriptOps, secondOps, midOps]
  rw [hops, squeezeCount_firstOps, List.length_take, List.length_ofFn, Nat.min_eq_left hi,
    Nat.add_sub_cancel_left] at h
  exact h

/-- Squeeze `1 + λ + i`, `i ≤ ν`, of the transcript is the squeeze that ends the operations up to
round `i` of the second sum-check: the mid at `1 + λ`, and `α_j` at `2 + λ + j`. -/
theorem squeezes_getD_second {i : ℕ} (hi : i ≤ ν) :
    ((squeezesM Z.tag (Z.transcriptOps x new π)).run O).getD (1 + lam + i) [] =
      Z.squeezeOn O (Z.secondOps x π.μs π.first new.root π.ν₀ new.claim.η
        ((List.ofFn π.second).take i)) := by
  have h := squeezesM_getD_prefix O Z.tag
    (Z.roundOps (((List.ofFn π.second).drop i).map Z.encVec))
    (endsSqueeze_secondOps Z x π.μs π.first new.root π.ν₀ new.claim.η
      ((List.ofFn π.second).take i))
  rw [secondOps_append_drop, squeezeCount_secondOps, List.length_take, List.length_ofFn,
    Nat.min_eq_left hi, show 2 + lam + i - 1 = 1 + lam + i by omega] at h
  exact h

/-- **The verifier's challenges are the transcript's.** The challenges read by index from the
squeezes of one run of the transcript are `challengesOn`. -/
theorem challengesOf_squeezesM :
    Z.challengesOf ((squeezesM Z.tag (Z.transcriptOps x new π)).run O) =
      Z.challengesOn O x new π := by
  unfold challengesOf challengesOn
  have h0 := squeezes_getD_first Z O x new π (Nat.zero_le lam)
  have hm := squeezes_getD_second Z O x new π (Nat.zero_le ν)
  rw [List.take_zero] at h0 hm
  rw [Nat.add_zero] at hm
  rw [h0, hm]
  congr 1
  · funext j
    rw [show 1 + (j : ℕ) = j + 1 by omega, squeezes_getD_first Z O x new π (by omega)]
  · funext j
    rw [show 2 + lam + (j : ℕ) = 1 + lam + (j + 1) by omega,
      squeezes_getD_second Z O x new π (by omega)]

/-- The transcript's calls are those of `Duplex.run` on `transcriptOps` from `tag`. -/
theorem trace_transcript :
    (squeezesM Z.tag (Z.transcriptOps x new π)).trace O =
      (Duplex.run Z.tag (Z.transcriptOps x new π)).trace O :=
  trace_squeezesM O _ _

end Indices

end ProtogaLattice.Protocols.HashAccumulation.CompiledStep
