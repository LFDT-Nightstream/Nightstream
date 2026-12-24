import ProtogaLattice.Proofs.Accumulation.Hash.Compiled.Verifier
import ProtogaLattice.Proofs.Accumulation.Hash.Sound.Bound

/-!
# An accepted proof of the compiled step is a play of the step's game

The deterministic link between the compiled verifier (`Spec.Accumulation.Hash.Compiled`) and
`stepGame`. Let the compiled verifier accept on a permutation `σ`, and let `tr` be a trace of
forward and backward queries to `σ` that holds the verifier's calls. The input of the game is
read from `tr`: the fresh words and the old accumulators' words are the words the reader gives
their roots, with `0` where the reader returns none (`readInput`). The challenges are those `σ`
gives the transcript (`challengesOn`).

* `words_readInput_eq_opened`: on a trace with no escape of `treeEsc` for either tree, the
  symbols of the read words at the shift queries are the symbols the proof opens.
* `compiled_reaches`: so `StepAccepts` holds on the read words, and some play of `stepGame` ends
  in `outcome σ tr x new π` (`stepGame_reaches`), whose new claim is the new accumulator's.

The only escape hypotheses are the two `treeEsc` events on the whole trace `tr`: no fresh answer
has a known capacity or a known output's digest, at the digest length of each tree. No event of
the sponge and no stability of a read word is needed here, because the words are read from the
whole trace and the challenges from `σ`. Both are needed to bound the bad sets, which name the
words at the time of each squeeze.
-/

namespace ProtogaLattice.Protocols.HashAccumulation.CompiledStep

open Finset Equiv ProtogaLattice.RoK ProtogaLattice.RoK.Code ProtogaLattice.RoK.HashTree
  ProtogaLattice.Exec ProtogaLattice.Compression

open ProtogaLattice.RoK.PermQuery

variable {F K : Type} [Field F] [Field K] [Algebra F K] [DecidableEq F] [Fintype F]
  {r c m κ k ν lam l₂ s t ρ : ℕ} (Z : CompiledStep F K c m κ k ν lam l₂ s t ρ)
  {σ : Perm (Block F r c)} {tr : List (PermQuery (Block F r c) × Block F r c)}
  {roots : Finset (Fin c → F)} {x : Z.Statement} {new : AccInstance Z.acc.Digest K m κ ν}
  {π : Z.Proof}

/-- **The read words have the opened symbols.** On a trace of `σ` with no escape of `treeEsc` for
either tree that holds the verifier's calls, if the compiled verifier accepts on `σ`, the symbol
at shift query `j` of each of the `2^λ` words read from the trace is the symbol the proof
opens. -/
theorem words_readInput_eq_opened (hfl : Z.fresh.leafRoot ∈ roots)
    (hfn : Z.fresh.nodeRoot ∈ roots) (hal : Z.acc.leafRoot ∈ roots)
    (han : Z.acc.nodeRoot ∈ roots) (hfd : 0 < Z.fresh.digest) (hfr : Z.fresh.digest ≤ r)
    (had : 0 < Z.acc.digest) (har : Z.acc.digest ≤ r) (htr : ∀ e ∈ tr, e.2 = answer σ e.1)
    (hEf : ¬ TraceEscapes (treeEsc roots (digestOf Z.fresh.digest)) [] tr)
    (hEa : ¬ TraceEscapes (treeEsc roots (digestOf Z.acc.digest)) [] tr)
    (hin : ∀ p ∈ (Z.verify x new π).trace σ, p ∈ known [] tr)
    (hacc : Z.AcceptsOn σ x new π) (j : Fin t) (i : Fin lam → Bool) :
    (Z.readInput tr x).words i ((Z.challengesOn σ x new π).2.shift j) = Z.opened π j i := by
  obtain ⟨hs, hf, ho, hpf, hpo, -, -⟩ := hacc
  unfold StepInput.words opened padCube
  split_ifs with hlt
  · generalize (⟨(binEquiv lam i).val, hlt⟩ : Fin (Z.fresh.width + l₂)) = q
    refine Fin.addCases (fun a => ?_) (fun b => ?_) q
    · rw [Fin.append_left, Fin.append_left]
      have hread := Z.fresh.readWord_eq_of_opensOn (n := 2 ^ ν) hfl hfn hfd hfr htr hEf
        (j := binEquiv ν ((Z.challengesOn σ x new π).2.shift j))
        ⟨(π.freshOpen j).2, hpf j,
          fun p hp => hin p (Z.mem_trace_verify_fresh σ x new π hs j hp), hf j⟩
      simp only [readInput, readFresh, liftWord, hread, Option.getD_some]
    · rw [Fin.append_right, Fin.append_right]
      have hread := Z.acc.readWord_eq_of_opensOn (n := 2 ^ ν) hal han had har htr hEa
        (j := binEquiv ν ((Z.challengesOn σ x new π).2.shift j))
        ⟨(π.oldOpen j b).2, hpo j b,
          fun p hp => hin p (Z.mem_trace_verify_old σ x new π hs j b hp), ho j b⟩
      simp only [readInput, readAcc, hread, Option.getD_some]
  · rfl

variable [Fintype K] [DecidableEq K]

/-- **An accepted proof is a play of the step's game.** Let `tr` be a trace of forward and
backward queries to `σ` with no escape of `treeEsc` for either tree, for roots that hold the
trees' leaf and node capacities, and let `tr` hold the calls of the compiled verifier on
`(x, new, π)`. If the verifier accepts on `σ`, some play of `stepGame` ends in
`outcome σ tr x new π`: its input is the statement with the words read from `tr`, its challenges
are those `σ` gives the transcript, and its new word is the word read under the new root. The
outcome's new claim is the new accumulator's claim. -/
theorem compiled_reaches (hfl : Z.fresh.leafRoot ∈ roots) (hfn : Z.fresh.nodeRoot ∈ roots)
    (hal : Z.acc.leafRoot ∈ roots) (han : Z.acc.nodeRoot ∈ roots) (hfd : 0 < Z.fresh.digest)
    (hfr : Z.fresh.digest ≤ r) (had : 0 < Z.acc.digest) (har : Z.acc.digest ≤ r)
    (htr : ∀ e ∈ tr, e.2 = answer σ e.1)
    (hEf : ¬ TraceEscapes (treeEsc roots (digestOf Z.fresh.digest)) [] tr)
    (hEa : ¬ TraceEscapes (treeEsc roots (digestOf Z.acc.digest)) [] tr)
    (hin : ∀ p ∈ (Z.verify x new π).trace σ, p ∈ known [] tr)
    (hacc : (Z.verify x new π).run σ = true) :
    Reaches (stepGame Z.step) (some (Z.outcome σ tr x new π)) ∧
      (Z.outcome σ tr x new π).newClaim Z.step = new.claim := by
  have hA := (Z.verify_run σ x new π).mp hacc
  have hopened : (fun j i => (Z.readInput tr x).words i ((Z.challengesOn σ x new π).2.shift j)) =
      Z.opened π :=
    funext fun j => funext fun i =>
      Z.words_readInput_eq_opened hfl hfn hal han hfd hfr had har htr hEf hEa hin hA j i
  obtain ⟨-, -, -, -, -, hclaim, hstep⟩ := hA
  refine ⟨?_, hclaim.symm⟩
  refine stepGame_reaches Z.step (Z.readInput tr x) π.μs (Z.challengesOn σ x new π).1
    ⟨π.first, Z.readAcc tr new.root, π.ν₀, new.claim.η, π.second, new.claim.μ⟩
    (Z.challengesOn σ x new π).2 ?_
  rw [hopened]
  exact hstep

end ProtogaLattice.Protocols.HashAccumulation.CompiledStep
