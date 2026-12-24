import ProtogaLattice.Proofs.Accumulation.Hash.Compiled.Transcript
import ProtogaLattice.Proofs.Transcript.HashTree.Complete

/-!
# The compiled verifier's run and its calls

`Spec.Accumulation.Hash.Compiled` defines the compiled verifier `verify` as a computation that
calls the permutation, and the predicate `AcceptsOn O` on an oracle `O`.

* `opensM_run`, `trace_opensM`: the check of a list of openings accepts exactly when each
  verifies, and its calls are those of each path in turn.
* `verify_run`: the verifier accepts on `O` exactly when `AcceptsOn O` holds.
* `trace_verify`: on a proof whose paths have the trees' heights (`Proof.Shaped`) its calls are
  those of `Duplex.run` on `transcriptOps`, then those of each opened path of the fresh tree,
  then those of each opened path of the old accumulators' trees.
  `trace_verify_of_not_shaped`: on any other proof they are the transcript's alone.
* `mem_trace_verify_transcript`: the verifier's trace holds the transcript's calls on every
  proof. `mem_trace_verify_fresh`, `mem_trace_verify_old`: on a shaped proof it holds every call
  of every opened path.
-/

namespace ProtogaLattice.Protocols.HashAccumulation.CompiledStep

open ProtogaLattice.RoK ProtogaLattice.RoK.Code ProtogaLattice.RoK.HashTree ProtogaLattice.Exec

section Openings

variable {F : Type} [Field F] [DecidableEq F] {r c : ℕ} (T : SpongeTree F c)
  (O : Block F r c → Block F r c)

/-- The check of a list of openings accepts exactly when each opening verifies. -/
theorem opensM_run :
    ∀ os : List (T.Digest × T.Leaf × List (Step T.Digest T.arity)),
      (opensM (r := r) T os).run O = true ↔ ∀ o ∈ os, T.VerifiesOn O o.1 o.2.1 o.2.2
  | [] => by simp [opensM]
  | o :: os => by
    simp only [opensM, OracleComp.run_bind, OracleComp.run_map, Bool.and_eq_true,
      decide_eq_true_eq, List.mem_cons, forall_eq_or_imp, opensM_run os, T.run_pathDigestM]
    rfl

/-- The calls of the check of a list of openings: those of each path, in order. -/
theorem trace_opensM :
    ∀ os : List (T.Digest × T.Leaf × List (Step T.Digest T.arity)),
      (opensM (r := r) T os).trace O = os.flatMap fun o => (T.pathDigestM o.2.1 o.2.2).trace O
  | [] => rfl
  | o :: os => by
    simp only [opensM, OracleComp.trace_bind, OracleComp.trace_map, trace_opensM os,
      List.flatMap_cons]

end Openings

variable {F K : Type} [Field F] [Field K] [Algebra F K] [DecidableEq F]
  {r c m κ k ν lam l₂ s t ρ : ℕ} (Z : CompiledStep F K c m κ k ν lam l₂ s t ρ)
  (O : Block F r c → Block F r c) (x : Z.Statement) (new : AccInstance Z.acc.Digest K m κ ν)
  (π : Z.Proof)

/-- **The compiled verifier accepts on `O` exactly when `AcceptsOn O` holds.** -/
theorem verify_run : (Z.verify x new π).run O = true ↔ Z.AcceptsOn O x new π := by
  by_cases hπ : Proof.Shaped Z π
  · simp only [verify, hπ, ↓reduceIte, OracleComp.run_bind, OracleComp.run_pure',
      Bool.and_eq_true, decide_eq_true_eq, opensM_run, challengesOf_squeezesM, AcceptsOn,
      and_assoc, true_and]
    refine and_congr ?_ (and_congr ?_ Iff.rfl)
    · simp [freshOpenings, List.mem_ofFn]
    · simp only [oldOpenings, List.mem_flatMap, List.mem_finRange, true_and, List.mem_ofFn]
      exact ⟨fun h j i => h _ ⟨j, i, rfl⟩, fun h o ⟨j, i, ho⟩ => ho ▸ h j i⟩
  · simp only [verify, hπ, ↓reduceIte, OracleComp.run_bind, OracleComp.run_pure', AcceptsOn,
      false_and, Bool.false_eq_true]

/-- **The compiled verifier's calls on a proof whose paths have the trees' heights**: the
transcript's, then each opened path of the fresh tree, then each opened path of the old
accumulators' trees. -/
theorem trace_verify (hπ : Proof.Shaped Z π) :
    (Z.verify x new π).trace O =
      (Duplex.run Z.tag (Z.transcriptOps x new π)).trace O ++
        ((Z.freshOpenings x π).flatMap fun o => (Z.fresh.pathDigestM o.2.1 o.2.2).trace O) ++
        (Z.oldOpenings x π).flatMap fun o => (Z.acc.pathDigestM o.2.1 o.2.2).trace O := by
  simp only [verify, hπ, ↓reduceIte, OracleComp.trace_bind, trace_transcript, trace_opensM,
    List.append_assoc]
  simp [OracleComp.trace]

/-- **The compiled verifier's calls on a proof with a path of another length**: the
transcript's, and none for a tree. -/
theorem trace_verify_of_not_shaped (hπ : ¬ Proof.Shaped Z π) :
    (Z.verify x new π).trace O = (Duplex.run Z.tag (Z.transcriptOps x new π)).trace O := by
  simp only [verify, hπ, ↓reduceIte, OracleComp.trace_bind, trace_transcript]
  simp [OracleComp.trace]

/-- The verifier's trace holds the transcript's calls, on every proof. -/
theorem mem_trace_verify_transcript {p : Block F r c × Block F r c}
    (hp : p ∈ (Duplex.run Z.tag (Z.transcriptOps x new π)).trace O) :
    p ∈ (Z.verify x new π).trace O := by
  by_cases hπ : Proof.Shaped Z π
  · rw [trace_verify Z O x new π hπ]
    exact List.mem_append_left _ (List.mem_append_left _ hp)
  · rwa [trace_verify_of_not_shaped Z O x new π hπ]

/-- The verifier's trace holds every call of each opened path of the fresh tree, on a proof whose
paths have the trees' heights. -/
theorem mem_trace_verify_fresh (hπ : Proof.Shaped Z π) (j : Fin t)
    {p : Block F r c × Block F r c}
    (hp : p ∈ (Z.fresh.pathDigestM (π.freshOpen j).1 (π.freshOpen j).2).trace O) :
    p ∈ (Z.verify x new π).trace O := by
  rw [trace_verify Z O x new π hπ]
  refine List.mem_append_left _ (List.mem_append_right _ (List.mem_flatMap.mpr ?_))
  exact ⟨(x.freshRoot, π.freshOpen j), by simp [freshOpenings, List.mem_ofFn], hp⟩

/-- The verifier's trace holds every call of each opened path of an old accumulator's tree, on a
proof whose paths have the trees' heights. -/
theorem mem_trace_verify_old (hπ : Proof.Shaped Z π) (j : Fin t) (i : Fin l₂)
    {p : Block F r c × Block F r c}
    (hp : p ∈ (Z.acc.pathDigestM (π.oldOpen j i).1 (π.oldOpen j i).2).trace O) :
    p ∈ (Z.verify x new π).trace O := by
  rw [trace_verify Z O x new π hπ]
  refine List.mem_append_right _ (List.mem_flatMap.mpr ?_)
  refine ⟨((x.olds i).root, π.oldOpen j i), ?_, hp⟩
  simp only [oldOpenings, List.mem_flatMap, List.mem_finRange, true_and, List.mem_ofFn]
  exact ⟨j, i, rfl⟩

end ProtogaLattice.Protocols.HashAccumulation.CompiledStep
