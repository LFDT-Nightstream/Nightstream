import ProtogaLattice.Proofs.History.Checkpoint.Replay.Original.Challenge

/-! # A final challenge address unexposed at original submission -/

namespace ProtogaLattice.Exec.IVC.CheckpointOriginalUnread
open Math Protocols.IVC AdaptiveFoldGame LaneCost Kind14History CheckpointPermutation CheckpointFullOutput
  CheckpointFinalBlock CheckpointSavedPrediction CheckpointOriginalFoldTrace CheckpointOriginalChallenge
  Finset Fintype
open RoK.PermQuery (answer)
open scoped BigOperators Classical
attribute [local instance] Circuit.fact_nonSquare_v1
attribute [local irreducible] Params.v1Modulus
local notation "Q" => Params.v1Modulus

noncomputable def atomCost (limit : ℕ) : ℝ :=
  ((1+1/2^171)/5^64)*((Q:ℝ)^16/(Q^16-limit : ℕ))

open HistoryAdaptiveFork.ChosenFile in
def Seen {α : Type} (k : KeyInput) (r : HistoryAdaptiveFork.ChosenFile.Submission k.app (List.ofFn k.seed))
    (A : RoK.OracleComp Block Block α) (h : Hist Block) (p : Equiv.Perm Block) : Prop :=
  ∃ a, a ∉ h.map Prod.fst ∧ (a,p a) ∈ A.trace p ∧ CheckpointSavedPrediction.predicts k r (finalWords (p a))

set_option maxRecDepth 8192 in
theorem seen_bound {α : Type} (k : KeyInput) (r : HistoryAdaptiveFork.ChosenFile.Submission k.app (List.ofFn k.seed))
    (A : RoK.OracleComp Block Block α) (n limit : ℕ) (budget : A.QueryBound n) (room : limit < Q^16)
    (h : Hist Block) (ref : Completion h) (fits : h.length+n ≤ limit) :
    (𝔼 p : Completion h, if Seen k r A h p.val then (1:ℝ) else 0) ≤ n * atomCost limit := by
  have pos : 0 ≤ atomCost limit := by unfold atomCost; positivity
  induction budget generalizing h with
  | pure v n =>
    simpa [Seen] using mul_nonneg (Nat.cast_nonneg n) pos
  | @query x next n bounds ih =>
    let : Nonempty (Completion h) := ⟨ref⟩
    let head := fun p : Completion h => if x ∉ h.map Prod.fst ∧ CheckpointSavedPrediction.predicts k r (finalWords (p.val x)) then (1:ℝ) else 0
    let tail := fun p : Completion h => if Seen k r (next (p.val x)) ((x,p.val x)::h) p.val then (1:ℝ) else 0
    have first : (𝔼 p : Completion h, head p) ≤ atomCost limit := by
      by_cases fresh : x ∉ h.map Prod.fst
      · simp only [head,and_iff_right fresh]
        apply (fresh_prediction k r h ref x fresh (by omega)).trans
        apply mul_le_mul_of_nonneg_left _ (by positivity)
        apply div_le_div_of_nonneg_left (by positivity) (by exact_mod_cast Nat.sub_pos_of_lt room)
        exact_mod_cast Nat.sub_le_sub_left (by omega : h.length ≤ limit) (Q^16)
      · have no (p : Completion h) : ¬ (x ∉ h.map Prod.fst ∧ CheckpointSavedPrediction.predicts k r (finalWords (p.val x))) := fun yes => fresh yes.1
        simpa only [head,ite_eq_right (no _),Fintype.expect_const] using pos
    have rest : (𝔼 p : Completion h, tail p) ≤ n * atomCost limit := by
      apply CheckpointBlockVisit.expect_partition (fun p : Completion h => p.val x) _ _
      intro b live
      let e := CheckpointBlockVisits.afterEquiv (.inl x) h b
      have law := Fintype.expect_equiv e (fun p => tail p.val)
        (fun q => if Seen k r (next b) ((x,b)::h) q.val then (1:ℝ) else 0)
        (fun ⟨p,hp⟩ => by cases hp; rfl)
      apply law.le.trans
      exact ih b _ (e (Classical.choice live)) (by simp; omega)
    calc
      _ ≤ 𝔼 p : Completion h, (head p + tail p) := by
        apply expect_le_expect; intro p _
        by_cases seen : Seen k r (.query x next) h p.val
        · rw [ite_eq_left seen]
          obtain ⟨a,unused,observed,win⟩ := seen
          by_cases eq : a = x
          · subst a; simp only [head,ite_eq_left (And.intro unused win),tail]; split_ifs <;> norm_num
          · have missedHead : a ∉ ((x,p.val x)::h).map Prod.fst := by simpa [eq] using unused
            have present := (List.mem_cons.mp observed).resolve_left (fun pair => eq (congrArg Prod.fst pair))
            have later : Seen k r _ _ p.val := ⟨a,missedHead,present,win⟩
            simp only [tail,ite_eq_left later]
            dsimp only [head]; split_ifs <;> norm_num
        · rw [ite_eq_right seen]; dsimp only [head,tail]; split <;> split <;> norm_num
      _ = (𝔼 p : Completion h, head p) + (𝔼 p : Completion h, tail p) := expect_add_distrib ..
      _ ≤ _ := (add_le_add first rest).trans_eq (by push_cast; ring)

private noncomputable def suffix (z : Seed) (bs : List Bool) (n : ℕ) : RoK.OracleComp Block Block Unit :=
  (select z bs n).bind fun
    | none => .pure ()
    | some x => .query x fun _ => .pure ()

private theorem suffix_calls (z : Seed) (bs : List Bool) (n : ℕ) : (suffix z bs n).QueryBound (n+1) := by
  apply (select_calls z bs n).bind (RoK.OracleComp.Ensures.of_forall (fun _ => trivial) _)
  intro out _
  cases out with
  | none => exact .pure _ _
  | some x => exact .query (fun _ => .pure _ _)

private theorem suffix_has (z : Seed) (bs : List Bool) (n : ℕ) (p : Equiv.Perm Block) (x : Block)
    (selected : (select z bs n).run p = some x) : (x,p x) ∈ (suffix z bs n).trace p := by
  rw [suffix,RoK.OracleComp.trace_bind,selected]
  exact List.mem_append_right _ (.head _)

def Unread (z : Seed) (bs : List Bool) (n : ℕ) (h : Hist Block) (p : Equiv.Perm Block) : Prop :=
  (inspect z bs n).run p = true ∧
    ∃ (s : Submission) (c : Claim (s.key z).lane.types (s.key z).lane.types.RunningWitness)
      (proof : FinalProof (s.key z).lane.types (s.key z).lane.types.RunningWitness),
      Kind14Arguments.decode bs = some s ∧ s.read z = some c ∧ c.proof = some proof ∧ proof.fresh.1 ≠ 0 ∧
      site (s.key z) (CheckpointOriginalFoldTrace.input (s.key z) c.steps proof) p ∉ h.map Prod.fst

private theorem fixed_rate (z : Seed) (bs : List Bool) (n limit : ℕ) (h : Hist Block) (ref : Completion h)
    (fits : h.length+(n+1) ≤ limit) (room : limit < Q^16) :
    (𝔼 p : Completion h, if Unread z bs n h p.val then (1:ℝ) else 0) ≤ (n+1 : ℕ) * atomCost limit := by
  let : Nonempty (Completion h) := ⟨ref⟩
  by_cases hit : ∃ p : Completion h, Unread z bs n h p.val
  · obtain ⟨_,_,s,c,proof,dec,rd,has,_,_⟩ := hit
    let k := s.key z
    let f := CheckpointOriginalFoldTrace.input k c.steps proof
    let row := (f,proof.decider)
    apply le_trans _ (seen_bound k row _ _ _ (suffix_calls z bs n) room h ref fits)
    apply expect_le_expect; intro p _
    by_cases yes : Unread z bs n h p.val
    · obtain ⟨ok,t,d,v,dec',rd',has',nonzero,fresh⟩ := yes
      cases Option.some.inj (dec.symm.trans dec')
      cases Option.some.inj (rd.symm.trans rd')
      cases Option.some.inj (has.symm.trans has')
      have located := select_accept z bs s c proof dec rd has p.val n ok
      have pred := CheckpointOriginalChallenge.predicts z bs s c proof dec rd has p.val n ok nonzero
      have observed : Seen k row (suffix z bs n) h p.val := ⟨_,fresh,suffix_has z bs n p.val _ located,pred⟩
      rw [ite_eq_left observed]; split <;> norm_num
    · rw [ite_eq_right yes]; split <;> norm_num
  · simp only [not_exists] at hit
    simp only [ite_eq_right (hit _),Fintype.expect_const]
    unfold atomCost
    positivity

theorem producer_unread (z : Seed) (A : Producer) (queries allowance : ℕ) (budget : A.QueryBound queries)
    (h : Hist Block) (ref : Completion h) (room : h.length+queries+(allowance+1) < Q^16) :
    (𝔼 p : Completion h, if Unread z (A.run (answer p.val)) allowance (RoK.known h (A.trace (answer p.val))) p.val
      then (1:ℝ) else 0) ≤ (allowance+1 : ℕ) * atomCost (h.length+queries+(allowance+1)) := by
  let test := fun bs m p => if Unread z bs allowance m p then (1:ℝ) else 0
  have rate := CheckpointSavedPrediction.terminal_bound test (h.length+queries) _
    (fun bs m w fits => fixed_rate z bs allowance _ m w (by omega) room) A _ budget h ref le_rfl
  simpa only [CheckpointSavedPrediction.score_value,test] using rate

end ProtogaLattice.Exec.IVC.CheckpointOriginalUnread
