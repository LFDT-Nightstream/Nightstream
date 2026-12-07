import ProtogaLattice.Proofs.History.Recovery.Keyed
import ProtogaLattice.Proofs.Security.StateHash.KeyedAccumulatorBreak

/-!
# Split A2 compact history recovery separating keyed state from unkeyed accumulator collisions

The accumulator term counts collision reports reached from the accepted statement on the
same attacker and extractor tapes. Its probability is a hypothesis at the supplied budgets.
-/

namespace ProtogaLattice.Exec.IVC.AdaptiveFoldGame.SplitStateHash

open Protocols.IVC TerminalReduction FramedStateHash FoldProjectionMachine
open CompactKeyedHistory KeyedAccumulatorBreak

attribute [local instance] Circuit.fact_nonSquare_v1

theorem evidenceChance_union {b : Nat → Nat} (R : Run b)
    (P Q : List UInt8 → List Bool → Prop) :
    evidenceChance 32 R (fun s out => P s out ∨ Q s out) ≤
      evidenceChance 32 R P + evidenceChance 32 R Q := by
  classical
  unfold evidenceChance
  rw [← add_div, ← Finset.sum_add_distrib]
  apply div_le_div_of_nonneg_right _ (by positivity)
  apply Finset.sum_le_sum
  intro z _
  rw [← add_div]
  apply div_le_div_of_nonneg_right _ (by positivity)
  dsimp only
  have hsub :
      (Finset.univ.filter fun r => P (List.ofFn z) (R (seedBits (List.ofFn z)) r) ∨
        Q (List.ofFn z) (R (seedBits (List.ofFn z)) r)) ⊆
      (Finset.univ.filter fun r => P (List.ofFn z) (R (seedBits (List.ofFn z)) r)) ∪
      (Finset.univ.filter fun r => Q (List.ofFn z) (R (seedBits (List.ofFn z)) r)) := by
    intro r hr
    simp only [Finset.mem_filter, Finset.mem_union, Finset.mem_univ, true_and] at hr ⊢
    exact hr
  have hle :
      ((Finset.univ.filter fun r => P (List.ofFn z) (R (seedBits (List.ofFn z)) r) ∨
        Q (List.ofFn z) (R (seedBits (List.ofFn z)) r)).card : ℚ) ≤
      ((Finset.univ.filter fun r => P (List.ofFn z) (R (seedBits (List.ofFn z)) r)).card : ℚ) +
      ((Finset.univ.filter fun r => Q (List.ofFn z) (R (seedBits (List.ofFn z)) r)).card : ℚ) := by
    exact_mod_cast (Finset.card_le_card hsub).trans (Finset.card_union_le _ _)
  convert hle using 2
  · exact congrArg Nat.cast (congrArg Finset.card (Finset.filter_congr_decidable ..))

theorem evidenceChance_zero_of_not {b : Nat → Nat} (R : Run b)
    (P : List UInt8 → List Bool → Prop)
    (h : ∀ (z : Seed) (r : Coins (b (seedBits (List.ofFn z)).length)),
      ¬ P (List.ofFn z) (R (seedBits (List.ofFn z)) r)) :
    evidenceChance 32 R P = 0 := by
  classical
  unfold evidenceChance
  apply div_eq_zero_iff.mpr
  left
  apply Finset.sum_eq_zero
  intro z _
  dsimp only
  apply div_eq_zero_iff.mpr
  left
  apply Nat.cast_eq_zero.mpr
  apply Finset.card_eq_zero.mpr
  apply Finset.eq_empty_iff_forall_notMem.mpr
  intro r hr
  exact h z r (Finset.mem_filter.mp hr).2

theorem pair_not_state_branch (a : Application) (seed : List UInt8)
    (acc₁ acc₂ : Running)
    (hdig : Circuit.laneAccDigest 2 Params.v1.words acc₁ =
      Circuit.laneAccDigest 2 Params.v1.words acc₂) :
    ¬ keyedStateBranchCollision seed
        (seedBits (payload.encode (recordOf (a.scheme seed).key acc₁, recordOf (a.scheme seed).key acc₂))) := by
  rintro ⟨d, hread, _, hne, _, _⟩
  rw [readOctets_seedBits, Option.bind_some, (payload.canonical _ _).mpr rfl] at hread
  cases hread
  exact hne (by simp only [words, recordOf, hdig])

/-- The polytime colliding-accumulator bypass from `KeyedAccumulatorBreak` achieves probability 1
on `keyedStructuredCollision` across all `2^256` seeds, while achieving probability 0 on the
seed-keyed `.state` branch `keyedStateBranchCollision`. -/
theorem keyed_break_zero_on_state_branch (a : Application) :
    ∃ (cost : PhysicalBitProgram.Cost) (f : List Bool → List Bool),
      PhysicalBitProgram.At cost PhysicalBitProgram.raw PhysicalBitProgram.raw f ∧
      evidenceChance (bits := fun _ => 0) 32 (fun x _ => f x) keyedStructuredCollision = 1 ∧
      evidenceChance (bits := fun _ => 0) 32 (fun x _ => f x) keyedStateBranchCollision = 0 := by
  obtain ⟨acc₁, acc₂, hne, hdig⟩ := exists_colliding_accumulators
  obtain ⟨cPad, hPad⟩ := pad256_at
  obtain ⟨cDig, _, hDig⟩ := SeededRecursiveUpdate.physical_digest a
  obtain ⟨cEmit, hEmit⟩ := emit_pair_at (seedBits (tailBytes acc₁)) (seedBits (tailBytes acc₂))
  refine ⟨_, _, PhysicalBitProgram.At.compose (PhysicalBitProgram.At.compose hPad hDig) hEmit, ?_, ?_⟩
  · apply chance_one_of_all
    intro z
    simp only [Function.comp_apply, seedOfBits_seed]
    rw [← payload_recordOf_bits a z acc₁ acc₂]
    exact pair_wins_structured a (List.ofFn z) acc₁ acc₂ hne hdig
  · apply evidenceChance_zero_of_not
    intro z _
    simp only [Function.comp_apply, seedOfBits_seed]
    rw [← payload_recordOf_bits a z acc₁ acc₂]
    exact pair_not_state_branch a (List.ofFn z) acc₁ acc₂ hdig

theorem split_keyed_chance {b : Nat → Nat} (base : Wire) (header : Encoding Header) (R : Run b) :
    evidenceChance 32 R (KeyedStateHash.wins (wire base header)) ≤
      evidenceChance 32 (fun s r => project (R s r)) keyedStateBranchCollision +
      evidenceChance 32 R (fun s out => unkeyedAccumulatorBranch s (project out)) := by
  have h1 : evidenceChance 32 R (KeyedStateHash.wins (wire base header)) ≤
      evidenceChance 32 (fun s r => project (R s r)) keyedStructuredCollision :=
    projectedChance 32 R (fun _ => project) _ _ (projected_keyed_pair base header)
  have h2 : evidenceChance 32 (fun s r => project (R s r)) keyedStructuredCollision ≤
      evidenceChance 32 (fun s r => project (R s r))
        (fun s out => keyedStateBranchCollision s out ∨ unkeyedAccumulatorBranch s out) :=
    projectedChance 32 (fun s r => project (R s r)) (fun _ x => x) _ _ fun s out h =>
      (keyedStructuredCollision_iff_branches s out).mp h
  exact (h1.trans h2).trans (evidenceChance_union (fun s r => project (R s r))
    keyedStateBranchCollision unkeyedAccumulatorBranch)

theorem state_branch_bound (p : MachineProfile) (δstate : ℚ)
    (stateHash : BoundedSuccess keyedStateBranchCollision (profileWithTape p p.tape) δstate)
    {b : Nat → Nat} (R : Run b) (admitted : p.Admits b R) :
    evidenceChance 32 (fun s r => project (R s r)) keyedStateBranchCollision ≤ δstate :=
  stateHash b _ (admits_with_tape admitted admitted.1)

/-- A valid terminal collision on the accepted claim that the extractor actually reported. -/
def reachedAccumulatorCollision (wire : Wire) (depth : Nat) : Event := fun seed raw out =>
  ∃ (a : Application) (c : ClaimAt a seed) (x y : HashInput (a.lane seed).types),
    (wire.statement seed).decode raw = some ⟨a,c⟩ ∧ c.steps ≤ depth ∧ clearAccepts a seed c ∧
    Reached a seed c (.done (.collision x y)) ∧
    (Extraction.collision x y).Valid (a.scheme seed) (a.relation seed) c ∧
    out = terminalBytes wire seed a (.collision x y) ∧ unkeyedAccumulatorBranch seed (project out)

theorem reached_report_loss {a e : Nat → Nat} (depth : Nat) (base : Wire) (app : Encoding Application)
    (header : Encoding Header) (A : Run a) (E : Run e) :
    let wire := evidenceWire base app header
    advantage 32 (missingHistory wire depth) A E ≤ advantage 32 (missingReport wire depth) A E +
      advantage 32 (fun s _ out => keyedStateBranchCollision s (project out)) A E +
      advantage 32 (reachedAccumulatorCollision wire depth) A E +
      advantage 32 (fun s _ out => solutionWins wire s out) A E := by
  intro wire
  let S : Event := fun s _ out => keyedStateBranchCollision s (project out)
  let C := reachedAccumulatorCollision wire depth
  let M : Event := fun s _ out => solutionWins wire s out
  let R := missingReport wire depth
  have cover : ∀ s raw out, missingHistory wire depth s raw out → ((R s raw out ∨ S s raw out) ∨
      C s raw out) ∨ M s raw out := by
    intro s raw out miss
    by_cases hit : Reports depth wire s raw out
    · obtain ⟨a,c,result,decoded,cap,accepted,reached,valid,rfl⟩ := hit
      cases result with
      | history ws =>
        obtain ⟨_,_,other,_,_,missing⟩ := miss
        rw [decoded] at other
        cases Option.some.inj other
        exact False.elim (missing ⟨ws, ((wire.history s a).canonical _ _).mpr rfl, valid⟩)
      | broken b => exact Or.inr ⟨a,b,((wire.solution s).canonical _ _).mpr rfl,valid⟩
      | collision x y =>
        have counter := (ClearVerifierDepth.accepted_steps a s c accepted).trans_lt
          (show 64 < Params.v1Modulus by decide)
        have safe := reachedCounterSafe a s c counter reached
        have key := KeyedStateHash.keyed_reached a s c _ reached
        have win : KeyedStateHash.wins wire s (terminalBytes wire s a (.collision x y)) :=
          ⟨a,x,y,((wire.collision s).canonical _ _).mpr rfl,key,safe.1,safe.2,valid⟩
        have projected := projected_keyed_pair (FramedMSIS.wire base app) header _ _ win
        rcases (keyedStructuredCollision_iff_branches _ _).mp projected with hs | hc
        · exact Or.inl (Or.inl (Or.inr hs))
        · exact Or.inl (Or.inr ⟨a,c,x,y,decoded,cap,accepted,reached,valid,rfl,hc⟩)
    · obtain ⟨a,c,hdec,cap,hacc,_⟩ := miss
      exact Or.inl (Or.inl (Or.inl ⟨⟨a,c,hdec,cap,hacc⟩, hit⟩))
  exact (advantage_mono 32 A E cover).trans ((advantage_union 32 A E _ M).trans
    (add_le_add_left ((advantage_union 32 A E _ C).trans
      (add_le_add_left (advantage_union 32 A E R S) _)) _))

/-- Clear-history recovery assumes bounds on missing reports and reached accumulator collisions
for one admitted extractor per attacker. The keyed state and seeded Module-SIS games use
the projected reporter budget. -/
theorem compact_split_recovery (depth : Nat) (base : Wire) (app : Encoding Application)
    (header : Encoding Header) (attack ext : MachineProfile) (ε δstate δacc δsis : ℚ) :
    let wire := evidenceWire base app header
    let reporter := CompactReporter.Repack.profile ext 257 (attack.tape.eval 256)
    let primitive := profileWithTape reporter reporter.tape
    (∀ (a : Nat → Nat) (A : Run a), attack.Admits a A → ∃ (e : Nat → Nat) (E : Run e),
      ext.Admits e E ∧ advantage 32 (missingReport wire depth) A E ≤ ε ∧
        advantage 32 (reachedAccumulatorCollision wire depth) A E ≤ δacc) →
    BoundedSuccess keyedStateBranchCollision primitive δstate →
    BoundedSuccess (keySolutionWins 17 (2^19) Params.v1.chainMSIS) primitive δsis →
    ∀ (a : Nat → Nat) (A : Run a), attack.Admits a A → ∃ (e : Nat → Nat) (E : Run e),
      ext.Admits e E ∧ advantage 32 (missingHistory wire depth) A E ≤ ε + δstate + δacc + δsis := by
  intro wire reporter primitive machines stateHash sis a A allowed
  obtain ⟨e, E, ok, residual, hAcc⟩ := machines a A allowed
  have report := CompactReporter.Repack.admitted ok CompactReporter.setupFrame
    (a 256) (attack.tape.eval 256) (allowed.1 256)
  rw [congrArg (fun n => CompactReporter.Repack.profile ext n (attack.tape.eval 256))
    CompactReporter.width] at report
  have hState := state_branch_bound reporter δstate stateHash _ report
  have hStateChance : evidenceChance 32 (CompactReporter.Repack.run CompactReporter.setupFrame (a 256) E)
      (fun s out => keyedStateBranchCollision s (project out)) ≤ δstate := hState
  rw [CompactReporter.Repack.same_chance A E _, joint_output_chance] at hStateChance
  have hMsis := FramedMSIS.bounded base app reporter δsis sis _ _ report
  rw [CompactReporter.Repack.same_chance A E _, joint_output_chance] at hMsis
  have loss := reached_report_loss depth base app header A E
  change advantage 32 (fun s _ out => keyedStateBranchCollision s (project out)) A E ≤ δstate at hStateChance
  change advantage 32 (fun s _ out => solutionWins wire s out) A E ≤ δsis at hMsis
  dsimp only at loss
  refine ⟨e, E, ok, ?_⟩
  exact loss.trans (add_le_add (add_le_add (add_le_add residual hStateChance) hAcc) hMsis)

end ProtogaLattice.Exec.IVC.AdaptiveFoldGame.SplitStateHash
