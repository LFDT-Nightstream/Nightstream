import ProtogaLattice.Spec.Accumulation.Hash.SpotDecider
import ProtogaLattice.Proofs.Accumulation.Hash.CertificateLog.Chain

/-!
# The spot-check decider: its run, its calls and its completeness

Decision record: `paper/decisions/DR-041-refresh-certificate.md`, section 7 (variant R), whose
final decider this one relaxes. The oracle `O` that answers the
permutation's calls is any function: nothing here uses that it is a permutation.

* `run_spotDecideM`: the decider accepts on `O` exactly when `SpotAcceptsOn O` holds.
* `trace_spotDecideM`, `trace_spotDecideM_of_not_shaped`, `mem_trace_spotDecideM_sponge`,
  `mem_trace_spotDecideM_path`: its calls are the sponge's and then those of each opened path,
  or the sponge's alone when a path has another length than the tree's height.
* `spotLen`, `length_spotInput`, `spotCalls`, `queryBound_spotDecideM`: **on every opening the
  decider makes at most `spotCalls r` calls**: a hash of the root, the claim and the message to
  `queries` elements, and `queries` paths of the accumulators' tree.
* `spotAcceptsOn_spotOpen`, `spotDecideM_complete`: **completeness.** Where the decider of
  `Spec.Accumulation.Hash.CertificateLog` accepts an accumulator on a witness, the spot-check
  decider accepts it on the honest opening of that witness, on the same `O`.
-/

namespace ProtogaLattice.Protocols.HashAccumulation.CompiledStep

open Finset ProtogaLattice.RoK ProtogaLattice.RoK.Code ProtogaLattice.RoK.HashTree
  ProtogaLattice.Exec

variable {F K : Type} [Field F] [Field K] [Algebra F K] [DecidableEq F]
  {r c m κ k ν lam l₂ s t ρ : ℕ} (Z : CompiledStep F K c m κ k ν lam l₂ s t ρ)
  (D : SpotDecider F c) (O : Block F r c → Block F r c)
  (a : AccInstance Z.acc.Digest K m κ ν) (W : Z.SpotOpening D)

/-- **The spot-check decider accepts on `O` exactly when `SpotAcceptsOn O` holds.** -/
theorem run_spotDecideM : (Z.spotDecideM D a W).run O = true ↔ Z.SpotAcceptsOn D O a W := by
  by_cases hW : ∀ j, (W.paths j).length = Z.accHeight
  · simp only [spotDecideM, hW, implies_true, ↓reduceIte, OracleComp.run_bind,
      OracleComp.run_pure', Bool.and_eq_true, decide_eq_true_eq, opensM_run, SpotAcceptsOn,
      true_and, spotSqueezeOn]
    refine and_congr ?_ Iff.rfl
    simp [SpotOpening.openings, List.mem_ofFn]
  · simp [spotDecideM, hW, SpotAcceptsOn]

/-- **The decider's calls on an opening whose paths have the tree's height**: the sponge's,
then each opened path's. -/
theorem trace_spotDecideM (hW : ∀ j, (W.paths j).length = Z.accHeight) :
    (Z.spotDecideM D a W).trace O =
      (Duplex.run D.tag (Z.spotOps D a W.msg)).trace O ++
        (W.openings a (Z.spotSqueezeOn D O a W.msg)).flatMap fun o =>
          (Z.acc.pathDigestM o.2.1 o.2.2).trace O := by
  simp only [spotDecideM, hW, implies_true, ↓reduceIte, OracleComp.trace_bind, trace_opensM,
    spotSqueezeOn]
  simp [OracleComp.trace]

/-- **The decider's calls on an opening with a path of another length**: the sponge's. -/
theorem trace_spotDecideM_of_not_shaped (hW : ¬ ∀ j, (W.paths j).length = Z.accHeight) :
    (Z.spotDecideM D a W).trace O = (Duplex.run D.tag (Z.spotOps D a W.msg)).trace O := by
  simp only [spotDecideM, hW, ↓reduceIte, OracleComp.trace_bind]
  simp [OracleComp.trace]

/-- The decider's trace holds the sponge's calls, on every opening. -/
theorem mem_trace_spotDecideM_sponge {p : Block F r c × Block F r c}
    (hp : p ∈ (Duplex.run D.tag (Z.spotOps D a W.msg)).trace O) :
    p ∈ (Z.spotDecideM D a W).trace O := by
  by_cases hW : ∀ j, (W.paths j).length = Z.accHeight
  · rw [trace_spotDecideM Z D O a W hW]
    exact List.mem_append_left _ hp
  · rwa [trace_spotDecideM_of_not_shaped Z D O a W hW]

/-- The decider's trace holds every call of each opened path, on an opening whose paths have
the tree's height. -/
theorem mem_trace_spotDecideM_path (hW : ∀ j, (W.paths j).length = Z.accHeight)
    (j : Fin D.queries) {p : Block F r c × Block F r c}
    (hp : p ∈ (Z.acc.pathDigestM (Z.coords (Z.step.code.encode W.msg
      (Z.spotPositions D (Z.spotSqueezeOn D O a W.msg) j))) (W.paths j)).trace O) :
    p ∈ (Z.spotDecideM D a W).trace O := by
  rw [trace_spotDecideM Z D O a W hW]
  refine List.mem_append_right _ (List.mem_flatMap.mpr
    ⟨(a.root, Z.coords (Z.step.code.encode W.msg
      (Z.spotPositions D (Z.spotSqueezeOn D O a W.msg) j)), W.paths j), ?_, hp⟩)
  simp only [SpotOpening.openings, List.mem_ofFn]
  exact ⟨j, rfl⟩

/-- The number of elements that the decider's sponge absorbs: the root, the claim and the
message. -/
def spotLen : ℕ :=
  Z.acc.digest + (ν + 1 + m + κ + 1) * Z.acc.width + k * Z.acc.width

omit [DecidableEq F] in
theorem length_spotInput (w : Fin k → K) : (Z.spotInput a w).length = Z.spotLen := by
  simp only [spotInput, List.length_append, List.length_ofFn, length_encClaim, length_encVec,
    spotLen]

/-- **The spot-check decider's calls at rate `r`**: a hash of the root, the claim and the
message to `queries` elements, and `queries` paths of the accumulators' tree. -/
def spotCalls (r : ℕ) : ℕ :=
  Duplex.hashCalls r Z.spotLen D.queries + D.queries * Z.acc.pathCalls r Z.accHeight

omit [DecidableEq F] in
theorem calls_spotOps (w : Fin k → K) :
    Duplex.calls r (Z.spotOps D a w) = Duplex.hashCalls r Z.spotLen D.queries := by
  simp [Duplex.calls, Duplex.callsFrom, Duplex.stepCalls, Duplex.hashCalls, spotOps, length_spotInput]

/-- **The spot-check decider calls the permutation at most `spotCalls r` times**, on every
opening. An opening with a path of another length than the tree's height costs the sponge's
calls alone. -/
theorem queryBound_spotDecideM :
    (Z.spotDecideM (r := r) D a W).QueryBound (Z.spotCalls D r) := by
  have hrun := Duplex.queryBound_run (r := r) D.tag (Z.spotOps D a W.msg)
  rw [Z.calls_spotOps D a W.msg] at hrun
  by_cases hW : ∀ j, (W.paths j).length = Z.accHeight
  · simp only [spotDecideM, hW, implies_true, ↓reduceIte]
    refine hrun.bind (OracleComp.Ensures.of_forall (fun _ => trivial) _) fun out (_ : True) => ?_
    have hopen := queryBound_opensM (r := r) Z.acc Z.accHeight (W.openings a out.2) fun o ho => by
      obtain ⟨j, rfl⟩ := (List.mem_ofFn' _ _).mp ho
      exact hW j
    have hlen : (W.openings a out.2).length = D.queries := by simp [SpotOpening.openings]
    rw [hlen] at hopen
    exact (hopen.bind (OracleComp.Ensures.of_forall (fun _ => trivial) _) fun ob (_ : True) =>
      OracleComp.QueryBound.pure _ 0).mono (Nat.le_refl _)
  · simp only [spotDecideM, hW, ↓reduceIte]
    exact (hrun.bind (OracleComp.Ensures.of_forall (fun _ => trivial) _) fun out (_ : True) =>
      OracleComp.QueryBound.pure _ 0).mono (Nat.le_add_right _ _)

variable {Z D O a}

omit [DecidableEq F] in
/-- **Completeness of the spot-check decider.** Let the tree have a leaf for each of the word's
`2^ν` symbols and let the accumulator and a witness be in the accumulation relation with the
tree's commitment on `O`. Then the spot-check decider accepts the accumulator on the honest
opening of the witness. -/
theorem spotAcceptsOn_spotOpen {W : AccWitness K k ν} (hn : 2 ^ ν ≤ Z.acc.arity ^ Z.accHeight)
    (hR : AccRelation (treeCommit Z.acc O Z.accHeight Z.coords) Z.step.code Z.step.system a W) :
    Z.SpotAcceptsOn D O a (Z.spotOpen D O a W) := by
  obtain ⟨hroot, henc, hholds⟩ := hR
  have hsym : ∀ p : Fin ν → Bool, Z.coords (Z.step.code.encode W.msg p) =
      (fun i => Z.coords ((cubeWord ν).symm W.word i)) (binEquiv ν p) := fun p => by
    simp [henc, cubeWord]
  refine ⟨fun j => ?_, fun j => ?_, fun j => ?_, ?_⟩
  · have h := congrArg List.length (Z.acc.map_fst_openAt O hn
      (fun i => Z.coords ((cubeWord ν).symm W.word i))
      (binEquiv ν (Z.spotPositions D (Z.spotSqueezeOn D O a W.msg) j)))
    rw [List.length_map, length_digits _ _ (lt_of_lt_of_le (Fin.isLt _) hn)] at h
    exact h
  · show Z.acc.VerifiesOn O a.root (Z.coords (Z.step.code.encode W.msg _)) _
    rw [hsym, hroot]
    exact Z.acc.verifiesOn_openAt O hn _ _
  · exact Z.acc.map_fst_openAt O hn _ _
  · show a.claim.Holds Z.step.code Z.step.system (Z.step.code.encode W.msg)
    rw [henc]
    exact hholds

/-- **Where the full decider accepts, the spot-check decider accepts the honest opening**, on
the same `O`. -/
theorem spotDecideM_complete {W : AccWitness K k ν} (h : (Z.decideM a W).run O = true) :
    (Z.spotDecideM D a (Z.spotOpen D O a W)).run O = true := by
  obtain ⟨hn, hR⟩ := (run_decideM O a W).mp h
  exact (run_spotDecideM Z D O a _).mpr (spotAcceptsOn_spotOpen hn hR)

end ProtogaLattice.Protocols.HashAccumulation.CompiledStep
