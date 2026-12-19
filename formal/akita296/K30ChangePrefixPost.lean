import K30ChangePrefixRounds

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 400000
set_option synthInstance.maxSize 512

namespace ProtogaLattice.Akita.K30.Change.Wire.Prefix

open Exec Exec.IVC Exec.IVC.Lane
open CompressedArgument
open ProtogaLattice.Compression
open NightstreamFPrime.Spec.Compression.Akita.Extract
open Fresh24 K30Challenges
attribute [local instance] Circuit.fact_nonSquare_v1

noncomputable section

open Compression.Verifier Compression.Algebra Compression.Lib
attribute [local instance low] Classical.propDecidable
variable {P : Verifier.Params Base E} (arg : Wire.Argument) (d : AggregateDraws arg P)
  (vf : VerifierData P) (two : vf.columnVars = 2) (st : Statement P) (main last : E)

structure PostReads (a : Input) : Prop where
  weights : a.draw (Challenges P) 109 = d.challenges
  witness : ∀ i : Fin arg.rounds.1.val, a.recv (Chunk 4) (110+i.val) 0 = arg.rounds.2 i
  rho : ∀ i : Fin arg.rounds.1.val, a.draw E (110+i.val) = d.rho i
  values : a.recv (Values E) 139 0 = arg.values
  column : a.draw (Fin 2 → E) 139 = d.column
  key : ∀ i : Fin arg.keyRounds.1.val, a.recv (Chunk 3) (140+i.val) 0 = arg.keyRounds.2 i
  zeta : ∀ i : Fin arg.keyRounds.1.val, a.draw E (140+i.val) = d.zeta i
  final : a.recv E 165 0 = arg.keyValue

local notation "ρ" => List.ofFn d.rho
local notation "ζ" => List.ofFn d.zeta

theorem scalar (four : P.lookups = 4)
    (ok : ScalarChecks vf arg four st d.tau d.challenges ρ ζ main last) :
    Split.Public vf st d.tau d.challenges ρ main arg.values ζ last arg.keyValue := by
  have sums (f : Fin P.lookups → E) :
      (∑ i : Fin P.lookups, f i * arg.values.2.1 i) =
      ∑ i : Fin 4, f (Fin.cast four.symm i) * arg.inverseValues i := by
    rw [← Equiv.sum_comp (finCongr four.symm)]
    apply Finset.sum_congr rfl
    intro i _
    simp [CompressedArgument.Argument.values, finCongr, i.isLt]
  unfold Split.Public
  simp only [sums]
  exact ok

def claims : Requests E :=
  Split.request vf d.challenges ρ arg.values (fun i => d.column (Fin.cast two i)) ζ arg.keyValue

theorem requests_eq (key : Bytes) (i : Fin 3) :
    let r := arg.openings key (rowPoint P.rowVars d.challenges.omega) ρ ζ d.column P.spanVars vf.zeros i
    claims arg d vf two i = (r.point, r.value) := by
  have column : List.ofFn (fun i => d.column (Fin.cast two i)) = List.ofFn d.column :=
    (List.ofFn_congr two.symm d.column).symm
  fin_cases i
  · rfl
  · rfl
  · simp only [claims, Split.request, CompressedArgument.Argument.openings, column,
      CompressedArgument.inverseValue_mle]
    rfl

theorem post {a : Input} (four : P.lookups = 4)
    (ok : CheckedAggregate arg d vf four st main last)
    (w : arg.rounds.1.val = 29) (t : arg.keyRounds.1.val = 25)
    (reads : PostReads arg d a) (W V : Table) :
    Drives a 109 0 (Split.post vf st W V d.tau) 165 1 (some (claims arg d vf two)) := by
  unfold Split.post
  refine .takes reads.weights ?_
  have first := rounds _ _ (combRound P.witnessVars (mainTables P st W V d.tau d.challenges) mainComb)
    [] _ _ ok.witnessRounds reads.witness reads.rho
  rw [show 110+arg.rounds.1.val = 139 by omega, List.nil_append] at first
  conv at first => arg 4; arg 3; rw [ok.witnessCount]
  refine Drives.bind first ?_
  rw [Split.mainEnd]
  refine .gets reads.values ?_
  have col : a.draw (Fin vf.columnVars → E) 139 = fun i => d.column (Fin.cast two i) := by
    generalize vf.columnVars = n at two ⊢
    subst n
    exact reads.column
  refine .takes col ?_
  have second := rounds _ _ (combRound (P.laneVars + P.keyBlockVars)
    (keyTables d.challenges ρ) productComb) [] _ _ ok.keyRounds reads.key reads.zeta
  rw [show 140+arg.keyRounds.1.val = 165 by omega, List.nil_append] at second
  conv at second => arg 4; arg 3; rw [ok.keyCount]
  refine Drives.bind second ?_
  rw [Split.keyEnd]
  refine .gets reads.final ?_
  rw [ite_eq_left (scalar arg d vf st main last four ok.terminal)]
  exact .done

end
end ProtogaLattice.Akita.K30.Change.Wire.Prefix

#audit_axioms ProtogaLattice.Akita.K30.Change.Wire.Prefix.scalar
#audit_axioms ProtogaLattice.Akita.K30.Change.Wire.Prefix.requests_eq
#audit_axioms ProtogaLattice.Akita.K30.Change.Wire.Prefix.post
