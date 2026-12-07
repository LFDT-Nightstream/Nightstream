import ProtogaLattice.Proofs.History.Checkpoint.Replay.Round.PrefixMatch

/-! # Sumcheck progress at the selected query -/

namespace ProtogaLattice.Exec.IVC.CheckpointSelectedSumcheck
open LaneCost Protocols.IVC CheckpointPermutation CheckpointFirstSumcheck CheckpointOriginalInitial
  CheckpointRoundPrefixMatch AdaptiveFoldGame.HistoryFoldCollision
open scoped BigOperators Classical
attribute [local irreducible] Params.v1Modulus
attribute [local instance] Circuit.fact_nonSquare_v1

open AdaptiveFoldGame CheckpointOriginalFoldTrace RoK.PermQuery in
theorem checked_trace (k : KeyInput) (f : FoldClaim k.lane.types) (h : List (Block × Block))
    (A : Producer) (allowance total : ℕ) (p : Equiv.Perm Block) (prior : List (Block × Block)) (x : Block)
    (prefixTrace : (prior ++ [(x,p x)]).Sublist (CheckpointSetupProjection.foldTrace k f (CheckpointComputeTrace.finalSuffix k f) p))
    (read : readFold k.seed (A.run (answer p)) = some ⟨k,f⟩)
    (pass : (CheckpointOriginalVerifier.inspect k.seed (A.run (answer p)) allowance total).run p = true) :
    f.folds < 64 ∧
    (∀ e ∈ prior,
      e ∈ RoK.known h ((CheckpointOriginalFoldTrace.program k.seed A allowance).trace (answer p))) ∧
    (¬ Unordered h k.seed A allowance p → ∀ cp,
      (RoK.SelectedCheckpoint.inspect x A h).run (answer p) = .found cp →
      ∀ e ∈ prior, e ∈ cp.before) := by
  obtain ⟨z,app⟩ := k
  simp only [readFold,Option.bind_eq_bind,Option.bind_eq_some_iff] at read
  obtain ⟨s,dec,c,found,g,has,eq⟩ := read
  split at eq
  · contradiction
  next nz =>
    have accepted := ((CheckpointOriginalVerifier.positive_replay z _ s allowance total c g p dec found has
      (Nat.pos_of_ne_zero nz)).mp pass).2.2
    obtain ⟨u,_,strict,_⟩ := CheckpointOriginalChallenge.verified z _ s c g dec found has p allowance accepted
    have depth := strict.1
    change c.steps ≤ 64 at depth
    cases Option.some.inj eq
    refine ⟨(show c.steps-1 < 64 by omega),?_,fun ordered =>
      before_located h z A allowance p s c g prior x dec found has accepted ordered prefixTrace⟩
    intro e he
    apply accepted_log h z A allowance p s c g dec found has accepted
    apply CheckpointComputeTrace.compute_final_trace
    exact prefixTrace.subset (List.mem_append_left _ he)

open AdaptiveFoldGame CheckpointOriginalFoldTrace RoK.PermQuery in
theorem checked_records (k : KeyInput) (f : FoldClaim k.lane.types) (h : List (Block × Block))
    (A : Producer) (allowance total : ℕ) (p : Equiv.Perm Block) (j : Fin 25)
    (read : readFold k.seed (A.run (answer p)) = some ⟨k,f⟩)
    (pass : (CheckpointOriginalVerifier.inspect k.seed (A.run (answer p)) allowance total).run p = true) :
    f.folds < 64 ∧
    (∀ e ∈ (CheckpointRoundPrefixMatch.calls k f p j).trace p,
      e ∈ RoK.known h ((CheckpointOriginalFoldTrace.program k.seed A allowance).trace (answer p))) ∧
    (¬ Unordered h k.seed A allowance p → ∀ cp,
      (RoK.SelectedCheckpoint.inspect (address k f p j) A h).run (answer p) = .found cp →
      ∀ e ∈ (CheckpointRoundPrefixMatch.calls k f p j).trace p, e ∈ cp.before) := by
  apply checked_trace k f h A allowance total p _ _ _ read pass
  exact (through_query k f p j).sublist.trans ((List.prefix_append ..).sublist.trans (CheckpointOriginalStack.stacking_trace k f p).sublist)

open CheckpointFullOutput in
def MatchingRound (k : KeyInput) (f g : FoldClaim k.lane.types) (bytes : List Bool) (q : Equiv.Perm Block)
    (j : Fin 25) (x : Block) (allowance total : ℕ) : Prop :=
  readFold k.seed bytes = some ⟨k,g⟩ ∧ (CheckpointOriginalVerifier.inspect k.seed bytes allowance total).run q = true ∧
    address k g q j = x ∧ fileStatement k.app (List.ofFn k.seed) f = fileStatement k.app (List.ofFn k.seed) g ∧ f.witness = g.witness

open CheckpointFullOutput CheckpointOriginalFoldTrace RoK.PermQuery in
theorem selected_input_loss (k : KeyInput) (f : FoldClaim k.lane.types) (h : Hist Block)
    (A : Producer) (queries allowance total : ℕ) (budget : A.QueryBound queries)
    (p : Completion h) (j : Fin 25)
    (read : readFold k.seed (A.run (answer p.val)) = some ⟨k,f⟩)
    (pass : (CheckpointOriginalVerifier.inspect k.seed (A.run (answer p.val)) allowance total).run p.val = true)
    (ordered : ¬ Unordered h k.seed A allowance p.val) (cp : RoK.SelectedCheckpoint.Site Block (List Bool))
    (found : (RoK.SelectedCheckpoint.inspect (address k f p.val j) A h).run (answer p.val) = .found cp)
    (unique : RoK.ChainsUnique {Duplex.rootOf (tag k.app (List.ofFn k.seed))} cp.before) :
    let x := address k f p.val j
    (𝔼 q : Completion cp.before, if ∃ g,
      MatchingRound k f g ((cp.next (q.val x)).run (answer q.val)) q.val j x allowance total ∧
      ¬ RoundPrefix k f g p.val q.val j then (1:ℝ) else 0) ≤
      (RoK.permEscapeSum (fun i => (2*i+1+1)*Params.v1Modulus^12) (Fintype.card Block)
        (RoK.dom cp.before).card (queries+allowance) : ℚ) := by
  intro x
  have orig := checked_records k f h A allowance total p.val j read pass
  have inspected := found
  unfold RoK.SelectedCheckpoint.inspect at found
  split at found
  · contradiction
  next fresh =>
    have site := RoK.SelectedCheckpoint.located x A h p.val p.property fresh cp found
    let B := CheckpointOriginalFoldTrace.program k.seed A allowance
    apply le_trans (b := 𝔼 q : Completion cp.before, if Changed k cp.before B q.val then (1:ℝ) else 0)
    · apply Finset.expect_le_expect
      intro q _
      split_ifs with hit bad bad
      · rfl
      · obtain ⟨g,⟨rd,ok,whereAt,st,saved⟩,drift⟩ := hit
        rw [←(site.2.2 q.val q.property).1] at rd ok
        have alt := checked_records k g cp.before A allowance total q.val j rd ok
        exact (bad ⟨f,g,p.val,j,orig.1,alt.1,st,saved,whereAt.symm,orig.2.2 ordered cp inspected,alt.2.1,drift⟩).elim
      · norm_num
      · rfl
    · rw [CheckpointPresetRetry.mass_indicator]
      have bound := (Rat.cast_le (K := ℝ)).mpr (changed_rate k cp.before p.val site.1 unique B _
        (CheckpointOriginalFoldTrace.calls k.seed A queries allowance budget))
      push_cast at bound
      exact bound

open CheckpointFullOutput in
theorem fixed_root (k : KeyInput) (f : FoldClaim k.lane.types) (p : Equiv.Perm Block) (j : Fin 25)
    (h : Hist Block) (ref : Completion h) (x : Block) (fresh : x ∉ h.map Prod.fst)
    (room : h.length < Params.v1Modulus^16) :
    let d := difference k f p j
    (𝔼 q : Completion h, if d ≠ 0 ∧ d.eval (CheckpointRoundUniform.scalar (q.val x)) = 0 then (1:ℝ) else 0) ≤
      CheckpointRoundUniform.rootLoss h.length := by
  intro d
  let anchor : Unused h := ⟨ref.val x,current_unused fresh ref⟩
  let _ : Nonempty (Reference x anchor.val h) := ⟨(split fresh anchor ref).1⟩
  let _ : Nonempty (Unused h) := ⟨anchor⟩
  rw [independent fresh anchor]
  simp only [show ∀ r : Reference x anchor.val h, ∀ y : Unused h, ((split fresh anchor).symm (r,y)).val x = y.val
      from fun _ _ => replace_at .., Fintype.expect_const]
  change (𝔼 y : Unused h, if d ≠ 0 ∧ d.eval (CheckpointRoundUniform.scalar y.val) = 0 then (1:ℝ) else 0) ≤ _
  by_cases live : d ≠ 0
  · rw [show (fun y : Unused h => if d ≠ 0 ∧ d.eval (CheckpointRoundUniform.scalar y.val) = 0 then (1:ℝ) else 0) =
        (fun y => if d.eval (CheckpointRoundUniform.scalar y.val) = 0 then 1 else 0) from
          funext fun _ => if_congr (and_iff_right live) rfl rfl]
    exact CheckpointRoundUniform.unused_root d live (degree k f p j) h _ le_rfl room
  · rw [show (fun y : Unused h => if d ≠ 0 ∧ d.eval (CheckpointRoundUniform.scalar y.val) = 0 then (1:ℝ) else 0) =
        (fun _ => 0) from funext fun _ => ite_eq_right (fun both => live both.1),Fintype.expect_const]
    unfold CheckpointRoundUniform.rootLoss
    positivity

open CheckpointFullOutput CheckpointOriginalFoldTrace RoK.PermQuery in
theorem selected_root_loss (k : KeyInput) (f : FoldClaim k.lane.types) (h : Hist Block)
    (A : Producer) (queries allowance total : ℕ) (budget : A.QueryBound queries)
    (p : Completion h) (j : Fin 25)
    (read : readFold k.seed (A.run (answer p.val)) = some ⟨k,f⟩)
    (pass : (CheckpointOriginalVerifier.inspect k.seed (A.run (answer p.val)) allowance total).run p.val = true)
    (ordered : ¬ Unordered h k.seed A allowance p.val) (cp : RoK.SelectedCheckpoint.Site Block (List Bool))
    (found : (RoK.SelectedCheckpoint.inspect (address k f p.val j) A h).run (answer p.val) = .found cp)
    (unique : RoK.ChainsUnique {Duplex.rootOf (tag k.app (List.ofFn k.seed))} cp.before)
    (room : cp.before.length < Params.v1Modulus^16) :
    let x := address k f p.val j
    (𝔼 q : Completion cp.before, if ∃ g,
      ReturnedRoot k ((cp.next (q.val x)).run (answer q.val)) q.val g j x allowance total ∧
      fileStatement k.app (List.ofFn k.seed) f = fileStatement k.app (List.ofFn k.seed) g ∧ f.witness = g.witness then (1:ℝ) else 0) ≤
      CheckpointRoundUniform.rootLoss cp.before.length +
      (RoK.permEscapeSum (fun i => (2*i+1+1)*Params.v1Modulus^12) (Fintype.card Block)
        (RoK.dom cp.before).card (queries+allowance) : ℚ) := by
  intro x
  have drift := selected_input_loss k f h A queries allowance total budget p j read pass ordered cp found unique
  unfold RoK.SelectedCheckpoint.inspect at found
  split at found
  · contradiction
  next fresh =>
    have site := RoK.SelectedCheckpoint.located x A h p.val p.property fresh cp found
    have roots := fixed_root k f p.val j cp.before ⟨p.val,site.1⟩ x site.2.1 room
    apply le_trans _ (add_le_add roots drift)
    rw [←Finset.expect_add_distrib]
    apply Finset.expect_le_expect
    intro q _
    split
    next yes =>
      obtain ⟨g,hit,st,saved⟩ := yes
      by_cases pre : RoundPrefix k f g p.val q.val j
      · have eq := same_difference k f g p.val q.val j pre
        have hz := hit.2.2.1.2.2
        rw [←eq,physical_reply,hit.2.2.2] at hz
        rw [ite_eq_left (And.intro (fun z => hit.2.2.1.2.1 (eq.symm.trans z)) hz)]
        split <;> norm_num
      · rw [ite_eq_left (Exists.intro g ⟨⟨hit.1,hit.2.1,hit.2.2.2,st,saved⟩,pre⟩)]
        split <;> norm_num
    next => split <;> split <;> norm_num

open CheckpointFullOutput CheckpointOriginalFoldTrace RoK.PermQuery in
theorem progress_loss (k : KeyInput) (f : FoldClaim k.lane.types) (h : Hist Block)
    (A : Producer) (queries allowance total : ℕ) (budget : A.QueryBound queries)
    (p : Completion h) (j : Fin 25) (root : FirstRoot k f p.val j) (wrong : ¬ CorrectStart k f p.val)
    (read : readFold k.seed (A.run (answer p.val)) = some ⟨k,f⟩)
    (pass : (CheckpointOriginalVerifier.inspect k.seed (A.run (answer p.val)) allowance total).run p.val = true)
    (ordered : ¬ Unordered h k.seed A allowance p.val) (cp : RoK.SelectedCheckpoint.Site Block (List Bool))
    (found : (RoK.SelectedCheckpoint.inspect (address k f p.val j) A h).run (answer p.val) = .found cp)
    (unique : RoK.ChainsUnique {Duplex.rootOf (tag k.app (List.ofFn k.seed))} cp.before)
    (room : cp.before.length < Params.v1Modulus^16) :
    let x := address k f p.val j
    (𝔼 q : Completion cp.before, if ∃ g, MatchingRound k f g ((cp.next (q.val x)).run (answer q.val))
        q.val j x allowance total ∧ ¬ ((¬ CorrectStart k g q.val ∧ ∃ i > j, FirstRoot k g q.val i) ∨ ReadingMismatch k g q.val) then (1:ℝ) else 0) ≤
      CheckpointRoundUniform.rootLoss cp.before.length +
      (RoK.permEscapeSum (fun i => (2*i+1+1)*Params.v1Modulus^12) (Fintype.card Block)
        (RoK.dom cp.before).card (queries+allowance) : ℚ) := by
  intro x
  have drift := selected_input_loss k f h A queries allowance total budget p j read pass ordered cp found unique
  unfold RoK.SelectedCheckpoint.inspect at found
  split at found
  · cases found
  next fresh =>
    have site := RoK.SelectedCheckpoint.located x A h p.val p.property fresh cp found
    have roots := fixed_root k f p.val j cp.before ⟨p.val,site.1⟩ x site.2.1 room
    apply le_trans _ (add_le_add roots drift)
    rw [←Finset.expect_add_distrib]
    apply Finset.expect_le_expect
    intro q _
    split
    next yes =>
      obtain ⟨g,m,stalled⟩ := yes
      by_cases pre : RoundPrefix k f g p.val q.val j
      · have hit := not_not.mp (fun escaped => stalled (replay_progress k f g p.val q.val j pre root wrong
          (checked_fold k g _ q.val allowance total m.1 m.2.1) escaped))
        rw [physical_reply,m.2.2.1] at hit
        rw [ite_eq_left (And.intro root.2.1 hit)]
        split <;> norm_num
      · rw [ite_eq_left (Exists.intro g ⟨m,pre⟩)]
        split <;> norm_num
    next => split <;> split <;> norm_num

end ProtogaLattice.Exec.IVC.CheckpointSelectedSumcheck
