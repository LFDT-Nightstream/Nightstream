import ProtogaLattice.Spec.Accumulation.Hash.CertificateLog
import ProtogaLattice.Proofs.Accumulation.Hash.Compiled.Relaxed
import ProtogaLattice.Proofs.Transcript.HashTree.Stable

/-!
# Repeating known queries changes neither the escapes nor the words read

Decision record: `paper/decisions/DR-041-refresh-certificate.md`, section 3. `RelaxedAcc` and the
outcome of the compiled step are relative to a trace. A chain of certificates is judged on one
trace `tr`, and the failure of one certificate (`CompiledStep.Fails`) on `tr` followed by that
certificate's verification again, whose calls `tr` already holds.

* `not_traceEscapes_of_revealed`: a trace whose every entry reveals a pair already known has no
  escape, for any escape sets.
* `SpongeTree.readTree_append_of_mem`, `SpongeTree.readWord_append_of_mem`: on a trace `tr` of a
  permutation with no escape of `treeEsc`, the reader is the same on `tr` and on `tr` followed by
  entries of `tr`.
* `CompiledStep.challengesOn_congr`: the challenges of a transcript depend on the permutation
  through the answers of the transcript's calls.
* `CompiledStep.readAcc_append_of_mem`, `CompiledStep.readFresh_append_of_mem`,
  `CompiledStep.outcome_append_of_mem`, `CompiledStep.relaxedAcc_append_of_mem`: so are the word
  under an accumulator's root, the fresh words, the outcome that a proof names and the relaxed
  decider.
-/

namespace ProtogaLattice.RoK

open Finset Equiv PermQuery

/-- A trace whose every entry reveals a pair that is already known has no escape. -/
theorem not_traceEscapes_of_revealed {S : Type*}
    (esc : List (S × S) → PermQuery S → Finset S) :
    ∀ {h : List (S × S)} {tr : List (PermQuery S × S)},
      (∀ e ∈ tr, reveal e.1 e.2 ∈ h) → ¬ TraceEscapes esc h tr
  | _, [], _ => id
  | h, (t, u) :: tr, hin => by
    have hknown : Known h t := by
      have hmem := hin (t, u) (List.mem_cons_self ..)
      cases t with
      | inl x => exact List.mem_map.mpr ⟨_, hmem, rfl⟩
      | inr y => exact List.mem_map.mpr ⟨_, hmem, rfl⟩
    rintro (⟨hfresh, -⟩ | hrest)
    · exact hfresh hknown
    · exact not_traceEscapes_of_revealed esc
        (fun e he => List.mem_cons_of_mem _ (hin e (List.mem_cons_of_mem _ he))) hrest

namespace HashTree.SpongeTree

variable {F : Type*} [AddCommGroup F] [DecidableEq F] [Fintype F] {r c : ℕ} (T : SpongeTree F c)
  {roots : Finset (Fin c → F)} {σ : Perm (Block F r c)}
  {tr more : List (PermQuery (Block F r c) × Block F r c)}

/-- A trace with no escape of `treeEsc`, followed by entries it holds, has no escape. -/
theorem not_traceEscapes_append_of_mem {d : ℕ} (hsub : ∀ e ∈ more, e ∈ tr)
    (hE : ¬ TraceEscapes (treeEsc roots (digestOf (r := r) d)) [] tr) :
    ¬ TraceEscapes (treeEsc roots (digestOf (r := r) d)) [] (tr ++ more) := by
  rw [traceEscapes_append]
  rintro (h | h)
  · exact hE h
  · exact not_traceEscapes_of_revealed _
      (fun e he => mem_known.mpr (Or.inr ⟨e, hsub e he, rfl⟩)) h

/-- **The reader ignores repeated calls.** On a trace of `σ` with no escape of `treeEsc`, the
reader under a root is the same on the trace and on the trace followed by entries it holds. -/
theorem readTree_append_of_mem (hleaf : T.leafRoot ∈ roots) (hnode : T.nodeRoot ∈ roots)
    (htr : ∀ e ∈ tr, e.2 = answer σ e.1) (hsub : ∀ e ∈ more, e ∈ tr)
    (hE : ¬ TraceEscapes (treeEsc roots (digestOf T.digest)) [] tr) (rt : T.Digest)
    (pos : List (Fin T.arity)) : T.readTree (tr ++ more) rt pos = T.readTree tr rt pos := by
  have htr' : ∀ e ∈ tr ++ more, e.2 = answer σ e.1 := fun e he =>
    (List.mem_append.mp he).elim (htr e) fun h => htr e (hsub e h)
  have hE' := not_traceEscapes_append_of_mem (r := r) hsub hE
  have hback : ∀ p ∈ known [] (tr ++ more), p ∈ known [] tr := by
    intro p hp
    obtain h | ⟨e, he, rfl⟩ := mem_known.mp hp
    · simp at h
    · exact mem_known.mpr (Or.inr ⟨e, (List.mem_append.mp he).elim id (hsub e), rfl⟩)
  have hu : ChainsUnique roots (known [] tr) :=
    chainsUnique_known htr (by simp [Agrees]) chainsUnique_nil fun h =>
      hE (traceEscapes_mono (fun _ _ => subset_union_left) h)
  have hdu : DigestsUnique (digestOf T.digest) roots (known [] tr) :=
    digestsUnique_known (fun _ _ => subset_union_left) (fun _ _ => subset_union_right) htr
      (by simp [Agrees]) digestsUnique_nil hE
  cases h₁ : T.readTree tr rt pos with
  | some leaf => exact T.readTree_append_of_eq_some hleaf hnode htr' hE' h₁
  | none =>
    cases h₂ : T.readTree (tr ++ more) rt pos with
    | none => rfl
    | some leaf =>
      rw [readTree, T.read_mono hleaf hnode hback hu hdu pos rt h₂] at h₁
      exact absurd h₁ (by simp)

/-- The word with erasures under a root is the same on a trace and on the trace followed by
entries it holds. -/
theorem readWord_append_of_mem (hleaf : T.leafRoot ∈ roots) (hnode : T.nodeRoot ∈ roots)
    (htr : ∀ e ∈ tr, e.2 = answer σ e.1) (hsub : ∀ e ∈ more, e ∈ tr)
    (hE : ¬ TraceEscapes (treeEsc roots (digestOf T.digest)) [] tr) (n h : ℕ) (rt : T.Digest) :
    T.readWord n h (tr ++ more) rt = T.readWord n h tr rt :=
  funext fun _ => T.readTree_append_of_mem hleaf hnode htr hsub hE rt _

end HashTree.SpongeTree

end ProtogaLattice.RoK

namespace ProtogaLattice.Protocols.HashAccumulation.CompiledStep

open Finset Equiv ProtogaLattice.RoK ProtogaLattice.RoK.Code ProtogaLattice.RoK.HashTree
  ProtogaLattice.Exec

open ProtogaLattice.RoK.PermQuery

variable {F K : Type} [Field F] [Field K] [Algebra F K] [DecidableEq F] [Fintype F]
  {r c m κ k ν lam l₂ s t ρ : ℕ} (Z : CompiledStep F K c m κ k ν lam l₂ s t ρ)
  {σ : Perm (Block F r c)} {tr more : List (PermQuery (Block F r c) × Block F r c)}
  {roots : Finset (Fin c → F)}

omit [DecidableEq F] [Fintype F] in
/-- **The challenges depend on the permutation through the transcript's calls.** A function that
gives every call of the transcript on `O` the answer `O` gives yields the same challenges. -/
theorem challengesOn_congr {O O' : Block F r c → Block F r c} (x : Z.Statement)
    (new : AccInstance Z.acc.Digest K m κ ν) (π : Z.Proof)
    (h : ∀ p ∈ (Duplex.run Z.tag (Z.transcriptOps x new π)).trace O, O' p.1 = p.2) :
    Z.challengesOn O' x new π = Z.challengesOn O x new π := by
  rw [← challengesOf_squeezesM, ← challengesOf_squeezesM,
    OracleComp.run_eq_of_trace (by rw [trace_transcript]; exact h)]

/-- The word under an accumulator's root is the same on a trace of `σ` with no escape of
`treeEsc` and on that trace followed by entries it holds. -/
theorem readAcc_append_of_mem (hal : Z.acc.leafRoot ∈ roots) (han : Z.acc.nodeRoot ∈ roots)
    (htr : ∀ e ∈ tr, e.2 = answer σ e.1) (hsub : ∀ e ∈ more, e ∈ tr)
    (hE : ¬ TraceEscapes (treeEsc roots (digestOf Z.acc.digest)) [] tr) (rt : Z.acc.Digest) :
    Z.readAcc (tr ++ more) rt = Z.readAcc tr rt := by
  funext p
  rw [readAcc, readAcc, Z.acc.readWord_append_of_mem hal han htr hsub hE]

/-- The fresh words under a root are the same on a trace of `σ` with no escape of `treeEsc` and
on that trace followed by entries it holds. -/
theorem readFresh_append_of_mem (hfl : Z.fresh.leafRoot ∈ roots)
    (hfn : Z.fresh.nodeRoot ∈ roots) (htr : ∀ e ∈ tr, e.2 = answer σ e.1)
    (hsub : ∀ e ∈ more, e ∈ tr)
    (hE : ¬ TraceEscapes (treeEsc roots (digestOf Z.fresh.digest)) [] tr)
    (rt : Z.fresh.Digest) : Z.readFresh (tr ++ more) rt = Z.readFresh tr rt := by
  funext i p
  rw [readFresh, readFresh, Z.fresh.readWord_append_of_mem hfl hfn htr hsub hE]

/-- **The outcome a proof names ignores repeated calls**: it is the same on a trace of `σ` with
no escape of `treeEsc` for either tree and on that trace followed by entries it holds. -/
theorem outcome_append_of_mem (hfl : Z.fresh.leafRoot ∈ roots) (hfn : Z.fresh.nodeRoot ∈ roots)
    (hal : Z.acc.leafRoot ∈ roots) (han : Z.acc.nodeRoot ∈ roots)
    (htr : ∀ e ∈ tr, e.2 = answer σ e.1) (hsub : ∀ e ∈ more, e ∈ tr)
    (hEf : ¬ TraceEscapes (treeEsc roots (digestOf Z.fresh.digest)) [] tr)
    (hEa : ¬ TraceEscapes (treeEsc roots (digestOf Z.acc.digest)) [] tr)
    (O : Block F r c → Block F r c) (x : Z.Statement) (new : AccInstance Z.acc.Digest K m κ ν)
    (π : Z.Proof) : Z.outcome O (tr ++ more) x new π = Z.outcome O tr x new π := by
  simp only [outcome, readInput, Z.readFresh_append_of_mem hfl hfn htr hsub hEf,
    Z.readAcc_append_of_mem hal han htr hsub hEa]

/-- **The relaxed decider ignores repeated calls**: it holds on a trace of `σ` with no escape of
`treeEsc` exactly when it holds on that trace followed by entries it holds. -/
theorem relaxedAcc_append_of_mem [DecidableEq K] (hal : Z.acc.leafRoot ∈ roots)
    (han : Z.acc.nodeRoot ∈ roots) (htr : ∀ e ∈ tr, e.2 = answer σ e.1)
    (hsub : ∀ e ∈ more, e ∈ tr)
    (hE : ¬ TraceEscapes (treeEsc roots (digestOf Z.acc.digest)) [] tr)
    (a : AccInstance Z.acc.Digest K m κ ν) :
    Z.RelaxedAcc (tr ++ more) a ↔ Z.RelaxedAcc tr a := by
  unfold RelaxedAcc
  rw [Z.readAcc_append_of_mem hal han htr hsub hE]

end ProtogaLattice.Protocols.HashAccumulation.CompiledStep
