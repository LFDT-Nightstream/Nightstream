import ProtogaLattice.Spec.Security.Oracle.Keys.KeyOracleGame
import ProtogaLattice.Proofs.Security.ModuleSIS.Seeded.Family

/-! # Programming DR-011 entries after a pre-seed oracle run

[TOPCOAT, Game 5](https://doi.org/10.1007/s10791-024-09449-2) programs ExpandA at the newly sampled public seed. Here one seed selects
a family of entry addresses. This coupling concerns the ideal word oracle.
-/

namespace ProtogaLattice.Exec.IdealDR011.KeyOracleProgramming

open KeyOracleGame OracleComp

abbrev Table := OracleInput → Stream

open Classical in
noncomputable def program (table : Table) (s : SetupSeed) (streams : Entry → Stream) (x : OracleInput) :=
  if h : ∃ e, oracleInput s e = x then streams h.choose else table x

theorem at_entry (table : Table) (s : SetupSeed) (streams : Entry → Stream) (e : Entry) :
    program table s streams (oracleInput s e) = streams e := by
  have h : ∃ j, oracleInput s j = oracleInput s e := ⟨e,rfl⟩
  rw [program,dite_eq_left h,(oracleInput_injective s) h.choose_spec]

noncomputable def seedOf (x : OracleInput) : SetupSeed :=
  (Function.invFun (fun p : SetupSeed × Entry => oracleInput p.1 p.2) x).1

theorem seedOf_entry (s : SetupSeed) (e : Entry) : seedOf (oracleInput s e) = s :=
  congrArg Prod.fst (Function.leftInverse_invFun oracleInput_joint_injective (s,e))

noncomputable def seedsRead {α : Type} (table : Table) (before : OracleComp Words α) :=
  (runLog ⟨table⟩ before).map (fun q => seedOf q.1)

attribute [local irreducible] oracleInput seedOf program setupId

set_option maxRecDepth 8192

theorem unchanged {α : Type} (table : Table) (before : OracleComp Words α) (s : SetupSeed)
    (streams : Entry → Stream) (fresh : s ∉ seedsRead table before) :
    evalWithAnswerFn ⟨table⟩ before = evalWithAnswerFn ⟨program table s streams⟩ before ∧
      runLog ⟨table⟩ before = runLog ⟨program table s streams⟩ before := by
  let ans : QueryImpl Words Id := ⟨table⟩
  let alt : QueryImpl Words Id := ⟨program table s streams⟩
  have agree : ∀ q ∈ runLog ans before, ans q.1 = alt q.1 := by
    intro q seen
    change table q.1 = program table s streams q.1
    have miss : ¬ ∃ e, oracleInput s e = q.1 := by
      rintro ⟨e,eqn⟩
      apply fresh
      exact List.mem_map.mpr ⟨q,seen,eqn ▸ seedOf_entry s e⟩
    rw [program,dite_eq_right miss]
  exact ⟨evalWithAnswerFn_eq_of_forall_mem_runLog (oa := before) (ans := ans) (ans' := alt) agree,
    runLog_eq_of_forall_mem_runLog (oa := before) (ans := ans) (ans' := alt) agree⟩

theorem prequery_loss {α : Type} (table : Table) (before : OracleComp Words α) :
    eventMass (fun s : SetupSeed => s ∈ seedsRead table before) ≤
      ((runLog ⟨table⟩ before).length : ℚ) / 2^256 := by
  classical
  let seen := seedsRead table before
  have event : (fun s => s ∈ seedsRead table before) = (fun s => s ∈ seen.toFinset) := by
    funext s
    simp [seen]
  rw [event,eventMass_mem,uniformMass,Exec.IVC.AdaptiveFoldGame.SeededKernelCoverage.seedCount,Nat.cast_pow,Nat.cast_ofNat]
  apply div_le_div_of_nonneg_right _ (by positivity)
  exact_mod_cast (show seen.toFinset.card ≤ (runLog ⟨table⟩ before).length by
    simpa only [seen,seedsRead,List.length_map] using List.toFinset_card_le seen)

attribute [local irreducible] seedsRead

theorem mass_mono {T : Type} [Fintype T] {P Q : T → Prop} (le : ∀ t, P t → Q t) :
    eventMass P ≤ eventMass Q := by
  classical
  unfold eventMass uniformMass
  apply div_le_div_of_nonneg_right _ (Nat.cast_nonneg _)
  apply Nat.cast_le.mpr
  apply Finset.card_le_card
  intro t mem
  exact Finset.mem_filter.mpr ⟨Finset.mem_univ _,le t (Finset.mem_filter.mp mem).2⟩

theorem transcript_loss {α : Type} (table : Table) (before : OracleComp Words α)
    (fill : SetupSeed → Entry → Stream) :
    eventMass (fun s => evalWithAnswerFn ⟨table⟩ before ≠ evalWithAnswerFn ⟨program table s (fill s)⟩ before ∨
      runLog ⟨table⟩ before ≠ runLog ⟨program table s (fill s)⟩ before) ≤
      ((runLog ⟨table⟩ before).length : ℚ) / 2^256 := by
  classical
  apply le_trans _ (prequery_loss table before)
  apply mass_mono
  intro s changed
  by_contra fresh
  obtain ⟨out,log⟩ := unchanged table before s (fill s) fresh
  exact changed.elim (fun ne => ne out) (fun ne => ne log)

noncomputable def embed (table : Table) (s : SetupSeed) (key : KeyCoefficients) : Table :=
  program table s (fun e => swapStream (table (oracleInput s e)) (key e))

attribute [local irreducible] matrixShort

theorem sampled_swap (m : Matrix) (key : KeyCoefficients) (good : m ∉ matrixShort) :
    sample (fun e => swapStream (m e) (key e)) = key := by
  funext e
  apply read_swap
  have enough : ¬ (kept (words (m e))).length < 64 :=
    fun h => good ((mem_matrixShort m).mpr ⟨e,h⟩)
  simpa only [kept_eq_map, List.length_map] using Nat.le_of_not_gt enough

theorem embedded_key (table : Table) (s : SetupSeed) (key : KeyCoefficients)
    (good : table ∘ oracleInput s ∉ matrixShort) :
    sample (embed table s key ∘ oracleInput s) = key :=
  (congrArg sample (funext (at_entry table s (fun e => swapStream (table (oracleInput s e)) (key e))))).trans
    (sampled_swap (table ∘ oracleInput s) key good)

theorem embedded_run {α : Type} (table : Table) (s : SetupSeed) (key : KeyCoefficients)
    (solver : OracleComp Entries α) (good : table ∘ oracleInput s ∉ matrixShort) :
    evalWithAnswerFn ⟨embed table s key⟩ (simulateQ (expand s) solver) = run key solver := by
  rw [shared,embedded_key table s key good]

noncomputable def swap (s : SetupSeed) (p : Table × KeyCoefficients) : Table × KeyCoefficients :=
  (embed p.1 s p.2,fun e => (swapEntry (p.1 (oracleInput s e),p.2 e)).2)

theorem embed_at (table : Table) (s : SetupSeed) (key : KeyCoefficients) (e : Entry) :
    embed table s key (oracleInput s e) = (swapEntry (table (oracleInput s e),key e)).1 :=
  at_entry table s _ e

theorem swap_involutive (s : SetupSeed) : Function.Involutive (swap s) := by
  rintro ⟨table,key⟩
  apply Prod.ext
  · funext x
    by_cases hit : ∃ e, oracleInput s e = x
    · obtain ⟨e,rfl⟩ := hit
      change embed _ s _ (oracleInput s e) = _
      rw [embed_at]
      change (swapEntry (embed table s key (oracleInput s e),(swapEntry _).2)).1 = _
      rw [embed_at]
      exact congrArg Prod.fst (swapEntry_involutive (table (oracleInput s e),key e))
    · change program _ s _ x = _
      rw [program,dite_eq_right hit]
      change program table s _ x = _
      rw [program,dite_eq_right hit]
  · funext e
    change (swapEntry (embed table s key (oracleInput s e),(swapEntry _).2)).2 = _
    rw [embed_at]
    exact congrArg Prod.snd (swapEntry_involutive (table (oracleInput s e),key e))

attribute [local irreducible] embed eventMass sample

theorem table_law (s : SetupSeed) (event : Table → Prop) :
    eventMass (fun p : Table × KeyCoefficients => event (embed p.1 s p.2)) = eventMass event := by
  let bij := (swap_involutive s).toPerm
  exact (eventMass_congr bij (fun p => event p.1)).trans (eventMass_fst event)

theorem joint_law (s : SetupSeed) (event : Table → KeyCoefficients → Prop) :
    |eventMass (fun p : Table × KeyCoefficients => event (embed p.1 s p.2) p.2) -
      eventMass (fun table : Table => event table (sample (table ∘ oracleInput s)))| < 1 / (2^1132 : ℚ) := by
  classical
  let actual := fun p : Table × KeyCoefficients => event (embed p.1 s p.2) p.2
  let other := fun p : Table × KeyCoefficients => event (embed p.1 s p.2) (sample (embed p.1 s p.2 ∘ oracleInput s))
  let bad := fun p : Table × KeyCoefficients => p.1 ∘ oracleInput s ∈ matrixShort
  have eqn := table_law s (fun t => event t (sample (t ∘ oracleInput s)))
  have badRate : eventMass bad = uniformMass matrixShort :=
    (eventMass_fst (B := KeyCoefficients) _).trans
      ((restriction_mass (oracleInput s) (oracleInput_injective s) (fun m => m ∈ matrixShort)).trans (eventMass_mem _))
  have agrees (p : Table × KeyCoefficients) (good : ¬bad p) : actual p ↔ other p := by
    dsimp only [actual,other]
    rw [embedded_key p.1 s p.2 good]
  have up := eventMass_le_add actual other bad fun p h => by
    by_cases b : bad p
    · exact Or.inr b
    · exact Or.inl ((agrees p b).mp h)
  have down := eventMass_le_add other actual bad fun p h => by
    by_cases b : bad p
    · exact Or.inr b
    · exact Or.inl ((agrees p b).mpr h)
  change eventMass other = _ at eqn
  rw [←eqn]
  change |eventMass actual - eventMass other| < _
  apply lt_of_le_of_lt _ matrixShort_lt_two_neg1132
  rw [abs_le]
  rw [badRate] at up down
  constructor <;> linarith only [up,down]

end ProtogaLattice.Exec.IdealDR011.KeyOracleProgramming
