import ProtogaLattice.Proofs.Accumulation.Hash.Compiled.Link
import ProtogaLattice.Proofs.Accumulation.Hash.Instance

/-!
# The relaxed decider of the compiled step

Paper: ePrint 2025/753, Definition 10.2, which asks for a relaxed decider that the decider
implies and does not define one. `RelaxedAcc tr a` (`Spec.Accumulation.Hash.Compiled`) is the
one here: the claim of `a` holds of a codeword within the radius of the word that the trace `tr`
gives the root of `a`.

* `readAcc_eq_of_treeAccRelation`: on a trace with no escape of `treeEsc` that holds the calls of
  the honest openings of an accumulator's word, the word read under its root is that word.
* `relaxedAcc_of_treeAccRelation`: so the decider's relation implies the relaxed decider.
* `relaxedAcc_olds_of_extracts`: the relaxed decider chains across a step. If the outcome that an
  accepted proof names has `Extracts` and the new accumulator has `RelaxedAcc`, there are fresh
  witnesses over `F` that satisfy the system with the public inputs, each with its base codeword
  within the radius of the fresh word read from the trace, and each old accumulator has
  `RelaxedAcc` on the same trace.
-/

namespace ProtogaLattice.Protocols.HashAccumulation.CompiledStep

open Finset Equiv ProtogaLattice.RoK ProtogaLattice.RoK.Code ProtogaLattice.RoK.HashTree
  ProtogaLattice.Exec

open ProtogaLattice.RoK.PermQuery

variable {F K : Type} [Field F] [Field K] [Algebra F K] [DecidableEq F] [Fintype F]
  {r c m κ k ν lam l₂ s t ρ : ℕ} (Z : CompiledStep F K c m κ k ν lam l₂ s t ρ)
  {σ : Perm (Block F r c)} {tr : List (PermQuery (Block F r c) × Block F r c)}
  {roots : Finset (Fin c → F)}

/-- **The word read under an honest root.** On a trace of `σ` with no escape of `treeEsc` that
holds the calls of the honest opening of every symbol, the word read under the root of an
accumulator in the accumulation relation is the accumulator's word. -/
theorem readAcc_eq_of_treeAccRelation (hal : Z.acc.leafRoot ∈ roots)
    (han : Z.acc.nodeRoot ∈ roots) (had : 0 < Z.acc.digest) (har : Z.acc.digest ≤ r)
    (htr : ∀ e ∈ tr, e.2 = answer σ e.1)
    (hEa : ¬ TraceEscapes (treeEsc roots (digestOf Z.acc.digest)) [] tr)
    {C : Code.LinearCode K k (2 ^ ν)} {S : EquationSystem F m κ k}
    {a : AccInstance Z.acc.Digest K m κ ν} {W : AccWitness K k ν}
    (hR : treeAccRelation Z.acc σ Z.accHeight Z.coords C S a W)
    (hn : 2 ^ ν ≤ Z.acc.arity ^ Z.accHeight)
    (hin : ∀ j : Fin (2 ^ ν), ∀ p ∈ (Z.acc.pathDigestM (Z.coords ((cubeWord ν).symm W.word j))
      (Z.acc.openAt σ Z.accHeight (fun j => Z.coords ((cubeWord ν).symm W.word j)) j)).trace σ,
      p ∈ known [] tr) :
    Z.readAcc tr a.root = W.word := by
  funext p
  have hread := Z.acc.readWord_eq_of_opensOn (n := 2 ^ ν) (h := Z.accHeight) (rt := a.root)
    hal han had har htr hEa (j := binEquiv ν p)
    ⟨_, Z.acc.map_fst_openAt σ hn _ _, hin _,
      verifiesOn_openAt_of_treeAccRelation Z.acc σ Z.accHeight Z.coords S a W hR hn _⟩
  simp [readAcc, hread, cubeWord]

variable [DecidableEq K]

/-- **The decider's relation implies the relaxed decider**, on a trace of `σ` with no escape of
`treeEsc` that holds the calls of the honest opening of every symbol of the accumulator's word,
when the step's code is the code `C` read on the cube. -/
theorem relaxedAcc_of_treeAccRelation (hal : Z.acc.leafRoot ∈ roots)
    (han : Z.acc.nodeRoot ∈ roots) (had : 0 < Z.acc.digest) (har : Z.acc.digest ≤ r)
    (htr : ∀ e ∈ tr, e.2 = answer σ e.1)
    (hEa : ¬ TraceEscapes (treeEsc roots (digestOf Z.acc.digest)) [] tr)
    {C : Code.LinearCode K k (2 ^ ν)} (hcode : Z.step.code = C.onCube)
    {a : AccInstance Z.acc.Digest K m κ ν} {W : AccWitness K k ν}
    (hR : treeAccRelation Z.acc σ Z.accHeight Z.coords C Z.step.system a W)
    (hn : 2 ^ ν ≤ Z.acc.arity ^ Z.accHeight)
    (hin : ∀ j : Fin (2 ^ ν), ∀ p ∈ (Z.acc.pathDigestM (Z.coords ((cubeWord ν).symm W.word j))
      (Z.acc.openAt σ Z.accHeight (fun j => Z.coords ((cubeWord ν).symm W.word j)) j)).trace σ,
      p ∈ known [] tr) :
    Z.RelaxedAcc tr a := by
  have hword := Z.readAcc_eq_of_treeAccRelation hal han had har htr hEa hR hn hin
  obtain ⟨-, henc, hholds⟩ := hR
  refine ⟨W.msg, ?_, ?_⟩
  · rw [hcode, henc]
    exact hholds
  · rw [hcode, henc, hword, hammingDist_self]
    exact Nat.zero_le _

omit [Fintype F] in
/-- **The relaxed decider chains across a step.** Let the outcome that `(x, new, π)` names on
`σ` and `tr` have `Extracts` and the new accumulator's claim as its new claim
(`compiled_reaches`). If the new accumulator has `RelaxedAcc` on `tr`, there are fresh witnesses
over `F` that satisfy the system with the public inputs, each with its base codeword within the
radius of the fresh word read from `tr`, and every old accumulator has `RelaxedAcc` on `tr`. -/
theorem relaxedAcc_olds_of_extracts {x : Z.Statement} {new : AccInstance Z.acc.Digest K m κ ν}
    {π : Z.Proof} (C₀ : Code.LinearCode F k (2 ^ ν))
    (ec : ((Fin ν → Bool) → Option K) → Option ((Fin ν → Bool) → K))
    (hext : Extracts Z.step C₀ Z.coords ec (Z.outcome σ tr x new π))
    (hclaim : (Z.outcome σ tr x new π).newClaim Z.step = new.claim)
    (hnew : Z.RelaxedAcc tr new) :
    ∃ ws : Fin Z.fresh.width → Fin k → F, Z.step.system.FamilySat x.xs ws ∧
      (∀ j, hammingDist (cubeWord ν (C₀.enc (ws j))) (Z.readFresh tr x.freshRoot j) ≤
        Z.step.radius) ∧
      ∀ j, Z.RelaxedAcc tr (x.olds j) := by
  obtain ⟨w, hholds, hdist⟩ := hnew
  obtain ⟨ws, oldWs, -, hsat, hfresh, hold⟩ := hext _ (hclaim ▸ hholds) hdist
  refine ⟨ws, hsat, hfresh, fun j => ?_⟩
  obtain ⟨hh, henc, hd⟩ := hold j
  exact ⟨(oldWs j).msg, henc ▸ hh, henc ▸ hd⟩

end ProtogaLattice.Protocols.HashAccumulation.CompiledStep
