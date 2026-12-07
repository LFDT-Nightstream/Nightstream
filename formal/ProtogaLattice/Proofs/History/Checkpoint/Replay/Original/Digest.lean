import ProtogaLattice.Proofs.History.Checkpoint.Replay.Digest.Prefix

/-! # Stability of the original submitted fold's digests across a replay -/

namespace ProtogaLattice.Exec.IVC.CheckpointOriginalDigest
open LaneCost AdaptiveFoldGame Protocols.IVC Kind14History CheckpointPermutation CheckpointPresetReturn
  CheckpointChainOrigin CheckpointTargetCheck CheckpointDigestTiming CheckpointOriginalFoldTrace
  CheckpointSetupProjection RoK PermQuery Finset
open scoped Classical
local notation "q" => Params.v1Modulus
attribute [local irreducible] Params.v1Modulus
set_option maxRecDepth 8192

theorem digest_log (source : DigestSource) (k : KeyInput) (f : FoldClaim k.lane.types) (p : Equiv.Perm Block)
    (e : Block × Block) (seen : e ∈ (CheckpointDigestPrefix.computation source k f).trace p) :
    e ∈ (OracleComp.runLog (answers p) (CheckpointSetupFold.compute k f)).map (fun a => (a.1,a.2)) := by
  simp only [CheckpointSetupFold.compute,OracleComp.runLog_bind,CheckpointPermutation.lift_value,
    OracleComp.runLog_map,List.map_append,CheckpointPermutation.lift_trace]
  cases source with
  | setup =>
    apply List.mem_append_left
    rw [Kind14RetryProgram.keyWords,OracleComp.trace_map]
    exact seen
  | running => exact List.mem_append_right _ (List.mem_append_left _ seen)

noncomputable def roots : Finset Capacity := (univ : Finset (Fin q × Fin q)).image Exec.Duplex.rootOf

theorem root_mem (source : DigestSource) (k : KeyInput) : CheckpointDigestPrefix.root source k ∈ roots := by
  cases source <;> exact mem_image.mpr ⟨_,mem_univ _,rfl⟩

def Changed (source : DigestSource) (h : History) (z : Seed) (A : Producer) (allowance : ℕ) (p : Equiv.Perm Block) : Prop :=
  let bs := A.run (answer p)
  (inspect z bs allowance).run p = true ∧
    ∃ (s : Submission) (c : Claim (s.key z).lane.types (s.key z).lane.types.RunningWitness)
      (proof : FinalProof (s.key z).lane.types (s.key z).lane.types.RunningWitness),
      Kind14Arguments.decode bs = some s ∧ s.read z = some c ∧ c.proof = some proof ∧
      let k := s.key z
      let f := input k c.steps proof
      ∃ (pre rest : Trace) (first : Block) (other : Equiv.Perm Block), A.trace (answer p) = pre ++ rest ∧
        (foldTrace k f (CheckpointComputeTrace.finalSuffix k f) p).head? = some (first,p first) ∧
        first ∈ dom (known h pre) ∧ Agrees other (known h pre) ∧
        (CheckpointDigestPrefix.computation source k f).run other ≠ (CheckpointDigestPrefix.computation source k f).run p

theorem changes (source : DigestSource) (h : History) (z : Seed) (A : Producer) (allowance : ℕ)
    (p : Equiv.Perm Block) (agree : Agrees p h) (changed : Changed source h z A allowance p) :
    PermEscapes (capEsc roots) (program z A allowance) h p ∨ LateTerminal source h (program z A allowance) p := by
  obtain ⟨pass,s,c,proof,decoded,read,has,pre,rest,first,other,split,head,old,fixed,diff⟩ := changed
  let k := s.key z
  let f := input k c.steps proof
  let tail := ((inspect z (A.run (answer p)) allowance).mapQuery (Sum.inl : Block → PermQuery Block)).trace (answer p)
  have all : (program z A allowance).trace (answer p) = pre ++ (rest ++ tail) := by
    rw [program,OracleComp.trace_bind,split,List.append_assoc]
  by_cases bad : PermEscapes (capEsc roots) (program z A allowance) h p
  · exact .inl bad
  right
  have recorded := accepted_log h z A allowance p s c proof decoded read has pass
  obtain logged | late := CheckpointDigestPrefix.before_or_late source h p agree roots _ pre _ all bad k f
    (CheckpointComputeTrace.finalSuffix k f) first head old (root_mem source k)
    (fun e he => recorded e (digest_log source k f p e he))
  · exact False.elim (diff (CheckpointFinalBlock.replay_trace _ p other (fun e he => fixed e (logged e he))).1)
  · exact late

attribute [local irreducible] Changed LateTerminal PermEscapes program

theorem event_rate {α : Type} (source : DigestSource) (h : History) (ref : Equiv.Perm Block) (agree : Agrees ref h)
    (B : RoK.OracleComp (PermQuery Block) Block α) (n : ℕ) (calls : B.QueryBound n)
    (event : Equiv.Perm Block → Prop) (covers : ∀ p, Agrees p h → event p →
      PermEscapes (capEsc roots) B h p ∨ LateTerminal source h B p) :
    (#{p : Equiv.Perm Block | Agrees p h ∧ event p} : ℚ) / #{p : Equiv.Perm Block | Agrees p h} ≤
      permEscapeSum (fun i => (2*i+1+roots.card)*q^12) (Fintype.card Block) (dom h).card n +
        permEscapeSum (fun i => (i+1)*q^12) (Fintype.card Block) (dom h).card n := by
  let cap := univ.filter fun p : Equiv.Perm Block => Agrees p h ∧ PermEscapes (capEsc roots) B h p
  let late := univ.filter fun p : Equiv.Perm Block => Agrees p h ∧ LateTerminal source h B p
  have pos : 0 < #{p : Equiv.Perm Block | Agrees p h} := card_pos.mpr ⟨ref,mem_filter.mpr ⟨mem_univ _,agree⟩⟩
  have cover : (univ.filter fun p : Equiv.Perm Block => Agrees p h ∧ event p) ⊆ cap ∪ late := by
    intro p hp
    obtain ⟨ok,changed⟩ := (mem_filter.mp hp).2
    rcases covers p ok changed with bad | delayed
    · exact mem_union_left _ (mem_filter.mpr ⟨mem_univ _,ok,bad⟩)
    · exact mem_union_right _ (mem_filter.mpr ⟨mem_univ _,ok,delayed⟩)
  apply (div_le_iff₀ (by exact_mod_cast pos)).mpr
  rw [add_mul]
  apply le_trans _ (add_le_add (card_permEscapes_le_of_agrees (capEsc roots) _ _ calls h)
    ((div_le_iff₀ (by exact_mod_cast pos)).mp (terminal_rate source h ref agree B n calls)))
  · exact_mod_cast (card_le_card cover).trans (card_union_le cap late)
  · intro m t _
    simpa using card_capEsc_le roots m t

theorem rate (source : DigestSource) (h : History) (ref : Equiv.Perm Block) (agree : Agrees ref h)
    (z : Seed) (A : Producer) (queries allowance : ℕ) (budget : A.QueryBound queries) :
    let n := queries + allowance
    let P := (dom h).card
    let M := Fintype.card Block
    (#{p : Equiv.Perm Block | Agrees p h ∧ Changed source h z A allowance p} : ℚ) /
      #{p : Equiv.Perm Block | Agrees p h} ≤
      permEscapeSum (fun i => (2*i+1+roots.card)*q^12) M P n + permEscapeSum (fun i => (i+1)*q^12) M P n :=
  event_rate source h ref agree _ _ (CheckpointOriginalFoldTrace.calls z A queries allowance budget) _
    (changes source h z A allowance)

end ProtogaLattice.Exec.IVC.CheckpointOriginalDigest
