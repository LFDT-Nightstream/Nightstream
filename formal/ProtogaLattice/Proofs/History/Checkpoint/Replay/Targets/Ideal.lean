import ProtogaLattice.Proofs.History.Checkpoint.Replay.Targets.Birthday

/-! # Ideal permutation bounds for the framed accumulator report checker -/

namespace ProtogaLattice.Exec.IVC.CheckpointTargetIdeal

open CheckpointPermutation CheckpointBlockExposure CheckpointTargetBirthday CheckpointTargetTrace
  CheckpointTargetCheck Math AdaptiveFoldGame Circuit RoK
open scoped Classical
local notation "q" => Params.v1Modulus
local notation "root" => Exec.Duplex.rootOf HashDomain.accumulator.tag
attribute [local instance] fact_nonSquare_v1

private theorem squeeze_final (p : Equiv.Perm Block) (st : DState (Fin q) 12 4)
    (full : st.squeezePos = Fin.last 12) :
    ((RoK.Duplex.squeeze st 4).run p).2.block = p st.block ∧
    (st.block,p st.block) ∈ (RoK.Duplex.squeeze st 4).trace p := by
  cases st with
  | mk b a n =>
    change n = _ at full
    subst n
    exact ⟨rfl,List.mem_cons_self⟩

theorem trace_hash (capacity : Fin 4 → Fin q) (p : Equiv.Perm Block) (xs : List (Fin q)) :
    (RoK.Duplex.run (r := 12) capacity [.absorb xs,.squeeze 4]).trace p =
    (RoK.Duplex.hash (r := 12) capacity xs 4).trace p := by
  simp only [RoK.Duplex.run,RoK.Duplex.hash,List.foldlM_cons,List.foldlM_nil,RoK.Duplex.step,
    RoK.OracleComp.bind_eq,RoK.OracleComp.trace_bind,RoK.OracleComp.run_map,RoK.OracleComp.trace_map]
  apply congrArg₂ List.append rfl
  exact List.append_nil _

theorem terminal_read (capacity : Fin 4 → Fin q) (p : Equiv.Perm Block) (xs : List (Fin q)) :
    let terminal := ((RoK.Duplex.run (r := 12) capacity [.absorb xs,.squeeze 4]).run p).1.block
    ∃ x, terminal = p x ∧ (x,p x) ∈ (RoK.Duplex.hash (r := 12) capacity xs 4).trace p := by
  let st := (RoK.Duplex.absorb (RoK.Duplex.init (r := 12) capacity) xs).run p
  have full : st.squeezePos = Fin.last 12 := by simp only [st,RoK.Duplex.absorb,RoK.OracleComp.run_map]
  have final := squeeze_final p st full
  refine ⟨st.block,?_,?_⟩
  · simpa only [RoK.Duplex.run,RoK.OracleComp.run_foldlM,List.foldl_cons,List.foldl_nil,RoK.Duplex.step,
      RoK.OracleComp.run_map,st] using final.1
  · rw [RoK.Duplex.hash,RoK.OracleComp.bind_eq,RoK.OracleComp.trace_bind,RoK.OracleComp.trace_map]
    exact List.mem_append_right _ final.2

private theorem accumulator_read (p : Equiv.Perm Block) (u : FramedStateHash.Running) :
    ∃ x, ((RoK.Duplex.run (r := 12) root (operations u)).run p).1.block = p x ∧ (x,p x) ∈ (digest u).trace p := by
  unfold operations digest
  simpa only [Exec.Duplex.capacity, Exec.Duplex.rate] using terminal_read root p (laneAccElems 2 u)

def DigestEvidence (p : Equiv.Perm Block) (action : Program Bool) : Prop :=
  ∃ u v : FramedStateHash.Running, u ≠ v ∧ (digest u).run p = (digest v).run p ∧
    ∀ e ∈ (digest u).trace p ++ (digest v).trace p, e ∈ action.trace p

theorem compared_pair (p : Equiv.Perm Block) (key : LaneCost.KeyInput) (r : Protocols.IVC.FoldClaim key.lane.types)
    (out : Option FramedStateHash.Running) (accepted : (compareOutput key r out).run p = true) :
    DigestEvidence p (compareOutput key r out) := by
  unfold DigestEvidence compareOutput at *
  cases out with
  | none => contradiction
  | some V =>
    simp only [RoK.OracleComp.run_bind,RoK.OracleComp.run_map,Bool.and_eq_true,decide_eq_true_eq] at accepted
    refine ⟨r.folded,V,fun e => accepted.1.2 (congrArg (laneAccElems 2) e),accepted.2,?_⟩
    rw [RoK.OracleComp.trace_bind,RoK.OracleComp.trace_map]
    exact fun _ => id

private theorem checked_pair (p : Equiv.Perm Block) (z : Kind14History.Seed) (bytes : List Bool)
    (accepted : (checkBits z bytes).run p = true) : DigestEvidence p (checkBits z bytes) := by
  unfold checkBits at *
  split at accepted
  next => contradiction
  next key r _ => exact compared_pair p key r _ accepted

open OracleSpec _root_.OracleComp
variable (p : Equiv.Perm Block) (z : Kind14History.Seed)
variable (source : _root_.OracleComp PermSpec (List Bool))
noncomputable def checkedSource := source >>= fun bytes => lift (checkBits z bytes)
variable (checker : List Bool → Program Bool)
local notation "game" => (source >>= fun bytes => lift (checker bytes))
private def CapacityEvent {α : Type} (p : Equiv.Perm Block) (A : _root_.OracleComp PermSpec α) :=
  TraceEscapes (capEsc {root}) [] ((forward A).trace (PermQuery.answer p))

attribute [local irreducible] Params.v1Modulus checkBits Matched known fourWords

theorem checked_event (evidence : ∀ bs, (checker bs).run p = true → DigestEvidence p (checker bs))
    (accepted : evalWithAnswerFn (answers p) game = true) :
    CapacityEvent p game ∨ Matched p game := by
  classical
  by_cases bad : CapacityEvent p game
  · exact .inl bad
  right
  let bytes := evalWithAnswerFn (answers p) source
  rw [evalWithAnswerFn_bind,lift_value] at accepted
  obtain ⟨u,v,ne,eq,tr⟩ := evidence bytes accepted
  let history := known [] ((forward game).trace (PermQuery.answer p))
  have unique : ChainsUnique {root} history :=
    chainsUnique_known (σ := p) (fun _ h => RoK.OracleComp.eq_of_mem_trace (A := forward game) h) (by simp [Agrees]) chainsUnique_nil bad
  have logged {e : Block × Block} (he : e ∈ (digest u).trace p ++ (digest v).trace p) :
      ⟨e.1,e.2⟩ ∈ runLog (answers p) game := by
    rw [runLog_bind]
    apply List.mem_append_right
    have mem := tr e he
    rw [← lift_trace] at mem
    obtain ⟨⟨x,y⟩,seen,eq⟩ := List.mem_map.mp mem
    cases eq
    exact seen
  have recorded {e : Block × Block} (h : e ∈ (digest u).trace p ++ (digest v).trace p) : e ∈ history := by
    apply mem_known.mpr
    right
    refine ⟨(.inl e.1,e.2),?_,rfl⟩
    rw [forward_trace]
    exact List.mem_map.mpr ⟨_,logged h,rfl⟩
  have cover (w : FramedStateHash.Running) :
      (RoK.Duplex.run (r := 12) root (operations w)).trace p = (digest w).trace p :=
    by simpa only [Exec.Duplex.capacity, Exec.Duplex.rate,operations,digest] using trace_hash root p (laneAccElems 2 w)
  have projected := projected_collision p u v ne eq history unique
    (fun e he => recorded (List.mem_append_left _ (cover u ▸ he)))
    (fun e he => recorded (List.mem_append_right _ (cover v ▸ he)))
  obtain ⟨x,hx,mx⟩ := accumulator_read p u
  obtain ⟨y,hy,my⟩ := accumulator_read p v
  dsimp only at projected
  rw [hx,hy] at projected
  exact matched_of_reads p game x y (logged (e := (x,p x)) (List.mem_append_left _ mx))
    (logged (e := (y,p y)) (List.mem_append_right _ my)) projected.1 projected.2

theorem evidence_bound (evidence : ∀ (p : Equiv.Perm Block) bs, (checker bs).run p = true → DigestEvidence p (checker bs))
    (N : ℕ) (budget : (forward game).QueryBound N) (room : N ≤ q^12) :
    ((Finset.univ.filter fun p : Equiv.Perm Block => evalWithAnswerFn (answers p) game = true).card : ℚ) /
        (Fintype.card Block).factorial ≤ ((N^2 + N : ℕ) : ℚ) / (q^4 - 1 : ℕ) +
      permEscapeSum (fun k => k*q^12) (Fintype.card Block) 0 N := by
  classical
  let cap := Finset.univ.filter fun p : Equiv.Perm Block => CapacityEvent p game
  let out := Finset.univ.filter fun p : Equiv.Perm Block => Matched p game
  have cover : (Finset.univ.filter fun p : Equiv.Perm Block => evalWithAnswerFn (answers p) game = true) ⊆ cap ∪ out := by
    intro p hp
    rcases checked_event p source checker (evidence p) (Finset.mem_filter.mp hp).2 with h | h
    · exact Finset.mem_union_left _ (Finset.mem_filter.mpr ⟨Finset.mem_univ _,h⟩)
    · exact Finset.mem_union_right _ (Finset.mem_filter.mpr ⟨Finset.mem_univ _,h⟩)
  have count := (Finset.card_le_card cover).trans (Finset.card_union_le cap out)
  have capacity := CheckpointBlockCoverage.capacity_loss HashDomain.accumulator.tag (forward game) N budget room
  have matchRate := log_match_bound game N budget
  apply le_trans _ (add_le_add capacity matchRate)
  rw [← add_div]
  apply div_le_div_of_nonneg_right _ (by positivity)
  exact_mod_cast count

theorem accepted_oracle_event (accepted : evalWithAnswerFn (answers p) (checkedSource z source) = true) :
    CapacityEvent p (checkedSource z source) ∨ Matched p (checkedSource z source) :=
  checked_event p source (checkBits z) (checked_pair p z) accepted

theorem accepted_bound (N : ℕ) (budget : (forward (checkedSource z source)).QueryBound N) (room : N ≤ q^12) :
    ((Finset.univ.filter fun p : Equiv.Perm Block => evalWithAnswerFn (answers p) (checkedSource z source) = true).card : ℚ) /
        (Fintype.card Block).factorial ≤ ((N^2 + N : ℕ) : ℚ) / (q^4 - 1 : ℕ) +
      permEscapeSum (fun k => k*q^12) (Fintype.card Block) 0 N :=
  evidence_bound source (checkBits z) (fun p => checked_pair p z) N budget room

open Kind14History CheckpointHistoryReplay CheckpointChosenApplication in
theorem reporter_bound (schedule : ℕ → Limits) (caps tries : ℕ → ℕ)
    (history : CheckpointCheckedSeeded.Coins schedule tries) (attack : Raw) (S : ℕ) (bounded : attack.QueryBound S)
    (room : S + (S + ∑ j ∈ Finset.range 64, tries j * caps j) + 330 ≤ q^12) :
    let N := S + (S + ∑ j ∈ Finset.range 64, tries j * caps j) + 330
    ((Finset.univ.filter fun p : Equiv.Perm Block => evalWithAnswerFn (answers p)
      (experiment z schedule caps tries history attack) = true).card : ℚ) / (Fintype.card Block).factorial ≤
      ((N^2 + N : ℕ) : ℚ) / (q^4 - 1 : ℕ) + permEscapeSum (fun k => k*q^12) (Fintype.card Block) 0 N :=
by
  let producer := CheckpointTargetCollision.program schedule caps tries history z attack
  have same : experiment z schedule caps tries history attack = checkedSource z producer := rfl
  have meter := experiment_calls z schedule caps tries history attack S bounded
  rw [same] at meter ⊢
  exact accepted_bound z producer _ meter room

end ProtogaLattice.Exec.IVC.CheckpointTargetIdeal
