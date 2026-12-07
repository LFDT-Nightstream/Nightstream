import ProtogaLattice.Proofs.History.Extraction.FiniteDepthKnowledge
import ProtogaLattice.Proofs.History.Extraction.Stage.Indexed.Tape
import ProtogaLattice.Proofs.History.Extraction.Stage.Reach.Budget

/-!
# Recursive stage admission up to a specified depth

HyperNova Lemma 18 and DR-018 A4. The initial tape cardinality, permitted initial
records, depth, wire and extractor profile fix the stage and fold machine budget.
-/

namespace ProtogaLattice.Exec.IVC.AdaptiveFoldGame.BoundedStageClosure

open Protocols.IVC StageReachBudget

structure Scope (α : Type) where
  initial : Finset α
  rootBits : ℕ
  depth : ℕ

variable {a : Application} {seed : List UInt8} (scope : Scope (Record a seed)) (base : StageWire (a.lane seed).types) (extract : MachineProfile)

def inputBits := scope.rootBits + scope.depth * extract.tape.eval 0

noncomputable def budget : MachineProfile :=
  FiniteStageAdvance.boundedProfile (inputBits scope extract) (width a seed base scope.initial scope.depth)

/-- With k levels left, the stage's records and its tape cardinality obey the bounds for
the levels already used. -/
def Admitted (k : ℕ) (st : State a seed) : Prop :=
  k ≤ scope.depth ∧ Fintype.card st.Tape ≤ 2^(scope.rootBits+(scope.depth-k)*extract.tape.eval 0) ∧
    ∀ t, record a seed st t ∈ records a seed scope.initial (scope.depth-k)

theorem start (st : State a seed) (card : Fintype.card st.Tape ≤ 2^scope.rootBits)
    (supports : ∀ t, record a seed st t ∈ scope.initial) : Admitted scope extract scope.depth st := by
  simpa [Admitted,records] using And.intro card supports

theorem sizes {k : ℕ} {st : State a seed} (h : Admitted scope extract k st) (t : st.Tape) :
    (((StageIndexedTape.wire base).tape st.Tape).encode t).length ≤ inputBits scope extract ∧
    (base.stage.encode (record a seed st t)).length ≤ width a seed base scope.initial scope.depth ∧
    (base.fold.encode (st.nifs.claim t)).length ≤ width a seed base scope.initial scope.depth := by
  obtain ⟨_,card,support⟩ := h
  refine ⟨?_,?_⟩
  · change ((StageIndexedTape.codec st.Tape).encode t).length ≤ _
    rw [StageIndexedTape.length_eq]
    exact (Nat.clog_le_of_le_pow card).trans
      (Nat.add_le_add_left (Nat.mul_le_mul_right _ (Nat.sub_le _ _)) _)
  · obtain ⟨r,mem,cs,len,eq⟩ := (mem_records ..).mp (support t)
    have inScope := (mem_records a seed scope.initial scope.depth _).mpr
      ⟨r,mem,cs,len.trans (Nat.sub_le _ _),eq⟩
    have maxBound := Finset.le_sup (f := fun p : Record a seed =>
      max (base.stage.encode p).length (base.fold.encode (StageProjection.split p).2).length) inScope
    rw [← fold_record a seed st t]
    exact ⟨(Nat.le_max_left ..).trans maxBound,(Nat.le_max_right ..).trans maxBound⟩

theorem stage {k : ℕ} {st : State a seed} (h : Admitted scope extract k st) :
    stageAdmitted (budget scope base extract) (StageIndexedTape.wire base) st :=
  FiniteStageAdvance.realizes_with_bounds _ _ _ _ _
    (fun t => (sizes scope base extract h t).1) (fun t => (sizes scope base extract h t).2.1)

theorem nifs {k : ℕ} {st : State a seed} (h : Admitted scope extract k st) :
    foldAdmitted (budget scope base extract) (StageIndexedTape.wire base) st.nifs :=
  FiniteStageAdvance.realizes_with_bounds _ _ _ _ _
    (fun t => (sizes scope base extract h t).1) (fun t => (sizes scope base extract h t).2.2)

theorem next {k : ℕ} (st : State a seed) (E : NifsExtractor st.nifs)
    (h : Admitted scope extract (k+1) st)
    (eff : extractorEfficient extract (StageIndexedTape.wire base) st.nifs E) :
    Admitted scope extract k (st.next (a.scheme seed) (a.relation seed) E) := by
  obtain ⟨room,parent,supported⟩ := h
  have step : scope.depth-k = (scope.depth-(k+1))+1 := by omega
  refine ⟨by omega,?_,?_⟩
  · change Fintype.card (st.Tape × E.Coins) ≤ _
    rw [Fintype.card_prod,step,Nat.add_mul,Nat.one_mul,← Nat.add_assoc,pow_add]
    exact Nat.mul_le_mul parent (StageIndexedTape.coins_le extract (StageIndexedTape.wire base) E eff)
  · intro t
    obtain ⟨r,mem,cs,len,eq⟩ := (mem_records ..).mp (supported t.1)
    refine (mem_records ..).mpr ⟨r,mem,cs ++ [E.run t.1 t.2],?_,?_⟩
    · rw [List.length_append,List.length_singleton,step]
      omega
    · simp only [List.foldl_append,List.foldl_cons,List.foldl_nil,eq]
      exact (next_record a seed st E t).symm

theorem history (ε : ℝ)
    (fold : Assumption1 (a.scheme seed) (a.relation seed)
      (foldAdmitted (budget scope base extract) (StageIndexedTape.wire base))
      (extractorEfficient extract (StageIndexedTape.wire base)) ε)
    (A : Adversary (a.lane seed).types (a.lane seed).types.RunningWitness)
    (root : Fintype.card A.Tape ≤ 2^scope.rootBits)
    (supports : ∀ t, record a seed (A.stage (a.scheme seed) fun _ _ w => w) t ∈ scope.initial)
    (depth : ∀ t, (A.claim t).steps ≤ scope.depth) :
    ∃ ch : Chain (a.scheme seed) (a.relation seed) (A.stage (a.scheme seed) fun _ _ w => w) scope.depth,
      ch.Efficient (extractorEfficient extract (StageIndexedTape.wire base)) ∧
      ((ch.last.missingWitness (a.scheme seed) (a.relation seed) (clearAccepts a seed)).card : ℝ) ≤
        scope.depth * ε * Fintype.card ch.last.Tape + (ch.last.validBreaks (a.scheme seed) (a.relation seed)).card :=
  FiniteDepthKnowledge.clearWitnessBound a seed fold (fun _ _ h => nifs scope base extract h)
    (fun _ st E => next scope base extract st E) A scope.depth (start scope extract _ root supports) depth

end ProtogaLattice.Exec.IVC.AdaptiveFoldGame.BoundedStageClosure
