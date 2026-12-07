import ProtogaLattice.Proofs.History.Checkpoint.Replay.Statement.Visit
import ProtogaLattice.Proofs.History.Checkpoint.Replay.FinalRowMatch

/-! # Cost and loss of the checkpoint retry schedule -/

namespace ProtogaLattice.Exec.IVC.CheckpointSelectionLaw
open AdaptiveFoldGame.HistoryAdaptiveFork.ChosenFile Finset Fintype
open scoped BigOperators Classical

theorem first_score {T : Type} [Fintype T] [Nonempty T] (hit : T → Bool) (score : T → ℝ) (n : ℕ) :
    (𝔼 t : Retry.Tape T n, ((Retry.search hit n t).1.map score).getD 0) =
      (𝔼 v, if hit v then score v else 0) * Retry.calls (Retry.rejects hit) n := by
  induction n with
  | zero => simp [Retry.search,Retry.calls]
  | succ n ih =>
    rw [Retry.mean_step]
    have each (v : T) : (𝔼 t : Retry.Tape T n, ((Retry.search hit (n+1) (v,t)).1.map score).getD 0) =
        (if hit v then score v else 0) + (if hit v then (0:ℝ) else 1) * (𝔼 t : Retry.Tape T n, ((Retry.search hit n t).1.map score).getD 0) := by
      cases h : hit v <;> simp [Retry.search,h]
    simp_rw [each]
    rw [expect_add_distrib,←expect_mul,ih]
    change _ + Retry.rejects hit * _ = _ * (1 + _)
    ring

theorem original_weight {T : Type} [Fintype T] [Nonempty T] (hit : T → Bool) (score : T → ℝ) (pos : ∀ v, 0 ≤ score v) (n : ℕ) :
    (𝔼 v, if hit v then (𝔼 t : Retry.Tape T n, ((Retry.search hit n t).1.map score).getD 0) else 0) ≤
      𝔼 v, if hit v then score v else 0 := by
  let a := 𝔼 v, if hit v then score v else 0
  let r := Retry.rejects hit
  have r0 : 0 ≤ r := expect_nonneg (fun v _ => by split <;> norm_num)
  have a0 : 0 ≤ a := expect_nonneg (fun v _ => by split <;> simp [pos])
  rw [first_score]
  have each (v : T) : (if hit v then a * Retry.calls r n else 0) = (1-(if hit v then (0:ℝ) else 1)) * (a * Retry.calls r n) := by cases hit v <;> simp
  change (𝔼 v, if hit v then a * Retry.calls r n else 0) ≤ a
  simp_rw [each]
  rw [←expect_mul,expect_sub_distrib,Fintype.expect_const]
  change (1-r)*(a*Retry.calls r n) ≤ a
  rw [show (1-r)*(a*Retry.calls r n) = a*(Retry.calls r n*(1-r)) by ring,Retry.calls_times_success]
  nlinarith [mul_nonneg a0 (pow_nonneg r0 n)]
open CheckpointBlockVisits CheckpointPermutation CheckpointFullOutput CheckpointOriginalFoldTrace RoK RoK.PermQuery
attribute [local irreducible] Params.v1Modulus

private theorem proposal_weight {S : Type} [DecidableEq S] [Fintype S] {M : ℕ} (codec : Fin M ≃ S)
    {h : Hist S} {x : S} (fresh : x ∉ h.map Prod.fst) (free : Nonempty (Unused h))
    (hit : Completion h → Bool) (score : Completion h → ℝ) (pos : ∀ p, 0 ≤ score p) (n : ℕ) :
    (𝔼 p : Completion h, if hit p then
      let alt := proposal codec h fresh free p
      𝔼 t : Retry.Tape (Unused h) n, ((Retry.search (hit ∘ alt) n t).1.map (score ∘ alt)).getD 0
      else 0) ≤ 𝔼 p, if hit p then score p else 0 := by
  let _ := free
  let a := anchor codec h free
  let e := split fresh a
  rw [independent fresh a, independent fresh a (fun p => if hit p then score p else 0)]
  apply expect_le_expect
  intro ref _
  let world := fun y : Unused h => e.symm (ref,y)
  simp_rw [show ∀ old, proposal codec h fresh free ((split fresh a).symm (ref,old)) = world from
    proposal_at_reference codec h fresh free ref]
  exact original_weight (hit ∘ world) (score ∘ world) (fun y => pos _) n

private theorem finite_proposal_weight {S : Type} [DecidableEq S] [Fintype S] {M : ℕ} (codec : Fin M ≃ S)
    {h : Hist S} {x : S} (fresh : x ∉ h.map Prod.fst) (ref : Completion h)
    (hit : Completion h → Bool) (score : Completion h → ℝ) (lo : ∀ p, 0 ≤ score p) (hi : ∀ p, score p ≤ 1) (n slack : ℕ) :
    let free : Nonempty (Unused h) := ⟨⟨ref.val x,current_unused fresh ref⟩⟩
    (𝔼 p : Completion h, if hit p then
      let alt := proposal codec h fresh free p
      𝔼 bits, ((Retry.search (hit ∘ alt) n (CheckpointBlockSampling.mapTape (draw codec h free slack) n bits)).1.map (score ∘ alt)).getD 0
      else 0) ≤ 𝔼 p, if hit p then score p + n*(1/(2:ℝ)^slack) else 0 := by
  intro free
  let _ := free
  let bias := (n:ℝ)*(1/2^slack)
  have splitScore (p) : (if hit p then score p + bias else 0) =
      (if hit p then score p else 0) + (if hit p then bias else 0) := by cases hit p <;> simp
  simp_rw [show ∀ p, (if hit p then score p + (n:ℝ)*(1/2^slack) else 0) = _ from splitScore]
  rw [expect_add_distrib]
  apply le_trans _ (add_le_add_left (proposal_weight codec fresh free hit score lo n) _)
  rw [←expect_add_distrib]
  apply expect_le_expect
  intro p _
  split
  next =>
    let alt := proposal codec h fresh free p
    let stat := fun t : Retry.Tape (Unused h) n => ((Retry.search (hit ∘ alt) n t).1.map (score ∘ alt)).getD 0
    have range (t) : 0 ≤ stat t ∧ stat t ≤ 1 := by
      dsimp only [stat]
      cases (Retry.search (hit ∘ alt) n t).1 <;> simp [lo,hi]
    exact (sub_le_iff_le_add'.mp ((abs_le.mp (CheckpointBlockSampling.sample_retries (draw codec h free slack)
      _ (draw_bias codec h free slack) n stat (fun t => (range t).1) (fun t => (range t).2))).2))
  next => simp

private theorem charges_mono (m r : Measure (List Bool)) (localBound : ∀ x k h f sz, Nonempty (Completion h) →
      (𝔼 p, m x k h f sz p) ≤ 𝔼 p, r x k h f sz p)
    (A : Producer) (h : Hist Block) (ref : Completion h) :
    (𝔼 p, charges m A h p) ≤ 𝔼 p, charges r A h p := by
  induction A generalizing h with
  | pure => rfl
  | query t k ih =>
    have : Nonempty (Completion h) := ⟨ref⟩
    have here : (𝔼 p, atQuery m t k h p) ≤ 𝔼 p, atQuery r t k h p := by
      cases t with
      | inr => rfl
      | inl x =>
        by_cases free : x ∉ h.map Prod.fst
        · by_cases fits : h.length < Params.v1Modulus^5
          · simpa only [atQuery,dite_eq_left free,dite_eq_left fits] using localBound x k h free fits ⟨ref⟩
          · simp [atQuery,free,fits]
        · simp only [atQuery,dite_eq_right free,le_refl]
    have rest : (𝔼 p : Completion h, charges m (k (answer p.val t)) _ (descend h t p)) ≤
        𝔼 p : Completion h, charges r (k (answer p.val t)) _ (descend h t p) := by
      rw [←sub_nonpos,←expect_sub_distrib]
      apply CheckpointBlockVisit.expect_partition (fun p : Completion h => answer p.val t)
      intro b live
      rw [expect_sub_distrib,sub_nonpos]
      rw [Fintype.expect_equiv (afterEquiv t h b) _ _ (extend_value m k t h b),
        Fintype.expect_equiv (afterEquiv t h b) _ _ (extend_value r k t h b)]
      exact ih b _ (afterEquiv t h b (Classical.choice live))
    simpa only [charges,expect_add_distrib] using add_le_add here rest

variable (choose : List Bool → Equiv.Perm Block → Option Block) (score : Equiv.Perm Block → ℝ)

noncomputable def present : Measure (List Bool) := fun x next h _ _ p =>
  if CheckpointStatementVisit.accepts choose x next h p.val then score p.val else 0

private theorem single (A : Producer) (h : Hist Block) (p : Completion h) (pos : ∀ q, 0 ≤ score q) :
    charges (present choose score) A h p ≤
      if ∃ x, choose (A.run (answer p.val)) p.val = some x ∧ x ∉ h.map Prod.fst then score p.val else 0 := by
  induction A generalizing h with
  | pure => dsimp only [charges]; split <;> simp [pos]
  | query t k ih =>
    let b := answer p.val t
    let cp := descend h t p
    let addr := choose ((k b).run (answer p.val)) p.val
    have rest := ih b _ cp
    change charges _ _ _ _ ≤ if ∃ x, addr = some x ∧ x ∉ (reveal t b :: h).map Prod.fst then score p.val else 0 at rest
    change atQuery _ t k h p + charges _ (k b) _ cp ≤ if ∃ x, addr = some x ∧ x ∉ h.map Prod.fst then score p.val else 0
    by_cases later : ∃ x, addr = some x ∧ x ∉ (reveal t b :: h).map Prod.fst
    · obtain ⟨x,eq,free⟩ := later
      have next := free
      simp only [List.map_cons,List.mem_cons,not_or] at next
      rw [ite_eq_left ⟨x,eq,next.2⟩]
      rw [ite_eq_left ⟨x,eq,free⟩] at rest
      cases t with
      | inr => exact (zero_add _).trans_le rest
      | inl y =>
        have different : x ≠ y := next.1
        have no : CheckpointStatementVisit.accepts choose y k h p.val = false := by
          change decide (addr = some y) = false
          simp [eq,different]
        simpa [atQuery,present,no] using rest
    · rw [ite_eq_right later] at rest
      apply le_trans (add_le_add_right rest _)
      rw [add_zero]
      cases t with
      | inr => dsimp only [atQuery]; split <;> simp [pos]
      | inl y =>
        dsimp only [atQuery,present]
        split
        next free =>
          split
          next =>
            split
            next yes =>
              have same : addr = some y := of_decide_eq_true yes
              rw [ite_eq_left ⟨y,same,free⟩]
            next => split <;> simp [pos]
          next => split <;> simp [pos]
        next => split <;> simp [pos]

theorem finite_selected_padded_weight (A : Producer) (h : Hist Block) (ref : Completion h) (n slack : ℕ) (pad : Hist Block → ℕ) (extra : ∀ h, slack ≤ pad h)
    (lo : ∀ q, 0 ≤ score q) (hi : ∀ q, score q ≤ 1) :
    let picked : Measure (List Bool) := fun x next hs fresh _ p =>
      let free : Nonempty (Unused hs) := ⟨⟨p.val x,current_unused fresh p⟩⟩
      let test := fun q : Completion hs => CheckpointStatementVisit.accepts choose x next hs q.val
      let alt := proposal blockCodec hs fresh free p
      if test p then 𝔼 bits, ((Retry.search (test ∘ alt) n
        (CheckpointBlockSampling.mapTape (draw blockCodec hs free (pad hs)) n bits)).1.map (fun y => score (alt y).val)).getD 0 else 0
    (𝔼 p, charges picked A h p) ≤ 𝔼 p : Completion h,
      if ∃ x, choose (A.run (answer p.val)) p.val = some x ∧ x ∉ h.map Prod.fst then score p.val + n*(1/(2:ℝ)^slack) else 0 := by
  intro picked
  let charge := fun q => score q + n*(1/(2:ℝ)^slack)
  apply (charges_mono picked (present choose charge) _ A h ref).trans
  · apply expect_le_expect
    intro p _
    exact single choose charge A h p (fun q => add_nonneg (lo q) (by positivity))
  · intro x next hs fresh _ live
    apply (finite_proposal_weight blockCodec fresh (Classical.choice live)
      (fun q => CheckpointStatementVisit.accepts choose x next hs q.val) (fun q => score q.val)
      (fun q => lo q.val) (fun q => hi q.val) n (pad hs)).trans
    apply expect_le_expect
    intro p _
    dsimp only [present,charge]
    split
    · apply add_le_add_right
      apply mul_le_mul_of_nonneg_left _ (Nat.cast_nonneg _)
      exact one_div_le_one_div_of_le (by positivity) (pow_le_pow_right₀ (by norm_num) (extra hs))
    · rfl

theorem finite_selected_weight (A : Producer) (h : Hist Block) (ref : Completion h) (n slack : ℕ)
    (lo : ∀ q, 0 ≤ score q) (hi : ∀ q, score q ≤ 1) :
    let picked : Measure (List Bool) := fun x next hs fresh _ p =>
      let free : Nonempty (Unused hs) := ⟨⟨p.val x,current_unused fresh p⟩⟩
      let test := fun q : Completion hs => CheckpointStatementVisit.accepts choose x next hs q.val
      let alt := proposal blockCodec hs fresh free p
      if test p then 𝔼 bits, ((Retry.search (test ∘ alt) n
        (CheckpointBlockSampling.mapTape (draw blockCodec hs free slack) n bits)).1.map (fun y => score (alt y).val)).getD 0 else 0
    (𝔼 p, charges picked A h p) ≤ 𝔼 p : Completion h,
      if ∃ x, choose (A.run (answer p.val)) p.val = some x ∧ x ∉ h.map Prod.fst then score p.val + n*(1/(2:ℝ)^slack) else 0 :=
  finite_selected_padded_weight choose score A h ref n slack (fun _ => slack) (fun _ => le_rfl) lo hi

noncomputable def picked (tries : ℕ) : Measure (List Bool) := fun x next h _ _ p =>
  let test := fun q : Completion h => CheckpointStatementVisit.accepts choose x next h q.val
  if test p then 𝔼 bits : Retry.Tape (Completion h) tries, ((Retry.search test tries bits).1.map (fun q => score q.val)).getD 0 else 0

noncomputable def successful (A : Producer) (h : Hist Block) (tries : ℕ) (p : Completion h) : ℝ :=
  match choose (A.run (answer p.val)) p.val with
  | none => 0
  | some x => match (SelectedCheckpoint.inspect x A h).run (answer p.val) with
    | .found cp => 𝔼 bits : Retry.Tape (Completion cp.before) tries,
        ((CheckpointStatementVisit.sample choose x cp tries bits).1.map (fun q => score q.val)).getD 0
    | _ => 0

theorem original_distribution (A : Producer) (h : Hist Block) (ref : Completion h) (tries N : ℕ) (bound : A.QueryBound N)
    (room : h.length+N < Params.v1Modulus^5) (pos : ∀ q, 0 ≤ score q) :
    (𝔼 p, successful choose score A h tries p) ≤ 𝔼 p : Completion h, score p.val := by
  let m := picked choose score tries
  have nonneg : ∀ x k h fr sz p, 0 ≤ m x k h fr sz p := by
    intro x k h fr sz p
    dsimp only [m,picked]
    split
    · apply expect_nonneg
      intro bits _
      cases (Retry.search (fun q : Completion h => CheckpointStatementVisit.accepts choose x k h q.val) tries bits).1 <;> simp [pos]
    · rfl
  have below (p : Completion h) : successful choose score A h tries p ≤ charges m A h p := by
    have nn := CheckpointBlockChosen.charges_nonneg m nonneg A h p
    unfold successful
    cases orig : choose (A.run (answer p.val)) p.val with
    | none => exact nn
    | some x =>
      cases found : (SelectedCheckpoint.inspect x A h).run (answer p.val) with
      | previous | inverse | absent => simpa only [found] using nn
      | found cp =>
        have free : x ∉ h.map Prod.fst := by intro old; simp [SelectedCheckpoint.inspect,old] at found
        have loc : (SelectedCheckpoint.locate x A h).run (answer p.val) = .found cp := by simpa [SelectedCheckpoint.inspect,free] using found
        obtain ⟨old,fresh,same⟩ := SelectedCheckpoint.located x A h p.val p.property free cp loc
        obtain ⟨size,cost⟩ := CheckpointPresetRetry.located_cost m nonneg x A h p cp old N bound loc
        have yes : CheckpointStatementVisit.accepts choose x cp.next cp.before p.val = true := decide_eq_true (((same p.val old).1) ▸ orig)
        simpa only [found,CheckpointStatementVisit.sample,m,atQuery,dite_eq_left fresh,dite_eq_left (size.trans_lt room),picked,yes,ite_true] using cost
  apply (expect_le_expect (fun p _ => below p)).trans
  apply (charges_mono m (present choose score) _ A h ref).trans
  · apply expect_le_expect
    intro p _
    apply (single choose score A h p pos).trans
    split <;> simp [pos]
  · intro x k h fr sz live
    exact original_weight (fun q : Completion h => CheckpointStatementVisit.accepts choose x k h q.val) (fun q => score q.val) (fun q => pos q.val) tries

open CheckpointStatementVisit AdaptiveFoldGame.Kind14History

noncomputable def finalMiss (choose : List Bool → Equiv.Perm Block → Option Block) (A : Producer)
    (h : Hist Block) (tries : ℕ) (q : Equiv.Perm Block) : ℝ :=
  if ok : Agrees q h then selected choose A h tries false ⟨q,ok⟩ else 0

private theorem final_nonneg (A : Producer) (h : Hist Block) (tries : ℕ) (q : Equiv.Perm Block) :
    0 ≤ finalMiss choose A h tries q := by
  unfold finalMiss
  split
  next ok =>
    unfold CheckpointStatementVisit.selected
    cases choose (A.run (answer q)) q with
    | none => rfl
    | some x =>
      cases eq : (SelectedCheckpoint.inspect x A h).run (answer q) with
      | found cp =>
        simp only [eq,Bool.false_eq_true,ite_false]
        apply expect_nonneg
        intro bits _
        cases (sample choose x cp tries bits).1 <;> simp [Retry.miss]
      | previous | absent | inverse => simp [eq]
  next => rfl

theorem includes_sigma (x y : Block) (A : Producer) (h : Hist Block) (p : Equiv.Perm Block)
    (early late : SelectedCheckpoint.Site Block (List Bool))
    (one : (SelectedCheckpoint.inspect x A h).run (answer p) = .found early)
    (two : (SelectedCheckpoint.inspect y A h).run (answer p) = .found late)
    (recorded : x ∈ late.before.map Prod.fst) : ∀ e ∈ early.before, e ∈ late.before := by
  obtain ⟨a,ra,sa,ha,fresh⟩ := CheckpointOriginalSite.cut h p x A early one
  obtain ⟨b,rb,sb,hb,_⟩ := CheckpointOriginalSite.cut h p y A late two
  have first : a <+: A.trace (answer p) := ⟨_,sa.symm⟩
  have last : b <+: A.trace (answer p) := ⟨_,sb.symm⟩
  rcases List.prefix_or_prefix_of_prefix first last with ⟨tail,eq⟩ | ⟨tail,eq⟩
  · rw [ha,hb,←eq]
    exact fun _ he => mem_known_append he
  · obtain ⟨e,he,ex⟩ := List.mem_map.mp recorded
    rw [hb] at he
    rw [ha,←eq] at fresh
    exact (fresh (List.mem_map.mpr ⟨e,mem_known_append he,ex⟩)).elim

noncomputable def reversed (sigma last : List Bool → Equiv.Perm Block → Option Block) (A : Producer)
    (h : Hist Block) (q : Equiv.Perm Block) : Bool :=
  let bytes := A.run (answer q)
  match sigma bytes q, last bytes q with
  | some x, some y =>
    match (SelectedCheckpoint.inspect y A h).run (answer q) with
    | .found cp => decide (x ∉ cp.before.map Prod.fst)
    | _ => false
  | _,_ => false

section Order
open LaneCost Protocols.IVC CheckpointDeciderLine CheckpointOriginalInitial CheckpointPermutation
  CheckpointFullOutput CheckpointOriginalFoldTrace CheckpointStatementVisit AdaptiveFoldGame.Kind14History RoK RoK.PermQuery
attribute [local irreducible] CheckpointStatementVisit.address CheckpointOriginalChallenge.site sigmaSite readFold CheckpointOriginalOwner.beforeCalls
attribute [local instance] Circuit.fact_nonSquare_v1

theorem reversed_unordered (acceptsApp : AdaptiveFoldGame.Application → Bool) (z : Seed) (A : Producer)
    (h : Hist Block) (p : Equiv.Perm Block) (allowance total : ℕ) :
    reversed (address .sigma acceptsApp z allowance total) (address .final acceptsApp z allowance total) A h p = true →
      Unordered h z A allowance p := by
  intro rev
  by_contra ordered
  unfold reversed at rev
  dsimp only at rev
  split at rev
  next x y sigma final =>
    split at rev
    next cp found =>
      obtain ⟨k,f,rd,ok,pass,eq⟩ := (address_iff ..).mp sigma
      have seed := readFold_seed rd
      subst z
      have late := (address_iff .final acceptsApp k.seed allowance total _ p (CheckpointOriginalChallenge.site k f p)).mpr
        ⟨k,f,rd,ok,pass,rfl⟩
      rw [late] at final
      have fy := Option.some.inj final
      rw [←fy] at found
      rw [←eq] at rev
      have log := (CheckpointSelectedSumcheck.checked_trace k f h A allowance total p ((CheckpointOriginalOwner.beforeCalls k f p).trace p) (CheckpointOriginalChallenge.site k f p)
        (by rw [(CheckpointOriginalOwner.final_trace_parts k f p).1]) rd pass).2.2 ordered cp found
      exact (of_decide_eq_true rev) (List.mem_map.mpr ⟨_,log _ (CheckpointFinalRowMatch.sigma_before_final k f p),rfl⟩)
    next => contradiction
  next => contradiction
end Order

noncomputable def guardedFinal (sigma last : List Bool → Equiv.Perm Block → Option Block) (A : Producer)
    (h : Hist Block) (tries : ℕ) (q : Equiv.Perm Block) : ℝ :=
  if reversed sigma last A h q then 1 else finalMiss last A h tries q

theorem two_sites (acceptsApp : AdaptiveFoldGame.Application → Bool) (z : Seed) (A : Producer) (h : Hist Block)
    (ref : Completion h) (queries allowance total sigmaTrials finalTrials : ℕ)
    (budget : A.QueryBound queries) (room : h.length+queries < Params.v1Modulus^5) :
    let sigma := address .sigma acceptsApp z allowance total
    let last := address .final acceptsApp z allowance total
    (𝔼 p : Completion h, (CheckpointStatementVisit.selected sigma A h sigmaTrials false p + successful sigma (guardedFinal sigma last A h finalTrials) A h sigmaTrials p)) ≤
      (𝔼 p, unavailable sigma A h p) + queries / ((sigmaTrials:ℝ)+1) +
      ((𝔼 p, unavailable last A h p) + queries / ((finalTrials:ℝ)+1)) +
      (𝔼 p : Completion h, if Unordered h z A allowance p.val then (1:ℝ) else 0) := by
  intro sigma last
  have first := (physical .sigma acceptsApp z A h ref queries allowance total sigmaTrials budget room).1
  have second := (physical .final acceptsApp z A h ref queries allowance total finalTrials budget room).1
  have sampled := original_distribution sigma (guardedFinal sigma last A h finalTrials) A h ref sigmaTrials queries budget room
    (fun q => by unfold guardedFinal; split
                 · norm_num
                 · exact final_nonneg last A h finalTrials q)
  have next : (𝔼 p : Completion h, guardedFinal sigma last A h finalTrials p.val) ≤
      (𝔼 p : Completion h, CheckpointStatementVisit.selected last A h finalTrials false p) +
      (𝔼 p : Completion h, if reversed sigma last A h p.val then (1:ℝ) else 0) := by
    rw [←expect_add_distrib]
    apply expect_le_expect
    intro p _
    have nn := final_nonneg last A h finalTrials p.val
    simp only [finalMiss,dite_eq_left p.property,Subtype.coe_eta] at nn
    unfold guardedFinal
    split <;> simp_all [finalMiss,p.property]
  have ordering : (𝔼 p : Completion h, if reversed sigma last A h p.val then (1:ℝ) else 0) ≤
      𝔼 p : Completion h, if Unordered h z A allowance p.val then (1:ℝ) else 0 := by
    apply expect_le_expect
    intro p _
    split
    next rev => rw [ite_eq_left (reversed_unordered acceptsApp z A h p.val allowance total rev)]
    next => split <;> norm_num
  rw [expect_add_distrib,add_assoc]
  exact add_le_add first ((sampled.trans next).trans (add_le_add second ordering))

noncomputable def finalAttempts (sigma last : List Bool → Equiv.Perm Block → Option Block) (A : Producer)
    (h : Hist Block) (tries : ℕ) (q : Equiv.Perm Block) : ℝ :=
  if reversed sigma last A h q then 0 else
    if ok : RoK.Agrees q h then CheckpointStatementVisit.selected last A h tries true ⟨q,ok⟩ else 0

theorem visited_nonneg (choose : List Bool → Equiv.Perm Block → Option Block) (A : Producer) (h : Hist Block)
    (tries : ℕ) (work : Bool) (p : Completion h) : 0 ≤ CheckpointStatementVisit.selected choose A h tries work p := by
  unfold CheckpointStatementVisit.selected
  split
  · exact le_rfl
  · split
    next cp _ =>
      split
      · exact expect_nonneg (fun _ _ => Nat.cast_nonneg _)
      · apply expect_nonneg
        intro bits _
        cases (sample _ _ cp _ bits).1 <;> simp [Retry.miss]
    next => cases work <;> norm_num

theorem two_cost (acceptsApp : AdaptiveFoldGame.Application → Bool) (z : Seed) (A : Producer) (h : Hist Block)
    (ref : Completion h) (queries allowance total sigmaTrials finalTrials : ℕ)
    (budget : A.QueryBound queries) (room : h.length+queries < Params.v1Modulus^5) :
    let sigma := address .sigma acceptsApp z allowance total
    let last := address .final acceptsApp z allowance total
    (𝔼 p : Completion h, (CheckpointStatementVisit.selected sigma A h sigmaTrials true p +
      successful sigma (finalAttempts sigma last A h finalTrials) A h sigmaTrials p)) ≤ 2*queries := by
  intro sigma last
  have pos (q : Equiv.Perm Block) : 0 ≤ finalAttempts sigma last A h finalTrials q := by
    unfold finalAttempts
    split
    · rfl
    · split
      next ok => exact visited_nonneg last A h _ true ⟨q,ok⟩
      next => rfl
  have finalBound : (𝔼 p : Completion h, finalAttempts sigma last A h finalTrials p.val) ≤
      𝔼 p : Completion h, CheckpointStatementVisit.selected last A h finalTrials true p := by
    apply Finset.expect_le_expect
    intro p _
    simp only [finalAttempts,dite_eq_left p.property,Subtype.coe_eta]
    split
    · exact visited_nonneg last A h _ true _
    · rfl
  rw [Finset.expect_add_distrib,two_mul]
  exact add_le_add (physical .sigma acceptsApp z A h ref queries allowance total sigmaTrials budget room).2
    ((original_distribution sigma _ A h ref sigmaTrials queries budget room pos).trans
      (finalBound.trans (physical .final acceptsApp z A h ref queries allowance total finalTrials budget room).2))

section
theorem successful_nonneg (choose : List Bool → Equiv.Perm Block → Option Block) (score : Equiv.Perm Block → ℝ)
    (pos : ∀ q, 0 ≤ score q) (A : Producer) (h : Hist Block) (tries : ℕ) (p : Completion h) :
    0 ≤ successful choose score A h tries p := by
  unfold successful
  split
  · exact le_rfl
  · split
    next cp _ =>
      apply expect_nonneg
      intro bits _
      cases (sample _ _ cp tries bits).1 <;> simp [pos]
    next => exact le_rfl

noncomputable def schedule {J : Type} (choose : J → List Bool → Equiv.Perm Block → Option Block) (A : Producer) (h : Hist Block)
    (tries : J → ℕ) (now : J → Completion h → ℝ) (last : Equiv.Perm Block → ℝ) : List J → Equiv.Perm Block → ℝ
  | [], q => last q
  | j::rest, q => if ok : Agrees q h then
      now j ⟨q,ok⟩ + successful (choose j) (schedule choose A h tries now last rest) A h (tries j) ⟨q,ok⟩ else 0

variable {J : Type} (choose : J → List Bool → Equiv.Perm Block → Option Block) (A : Producer) (h : Hist Block)
    (tries : J → ℕ) (now : J → Completion h → ℝ) (last : Equiv.Perm Block → ℝ)
    (nowPos : ∀ j p, 0 ≤ now j p) (lastPos : ∀ q, 0 ≤ last q)

include nowPos lastPos in
theorem schedule_nonneg (stages : List J) (q : Equiv.Perm Block) :
    0 ≤ schedule choose A h tries now last stages q := by
  induction stages generalizing q with
  | nil => exact lastPos q
  | cons j rest ih =>
    unfold schedule
    split
    · exact add_nonneg (nowPos _ _) (successful_nonneg _ _ ih A h _ _)
    · exact le_rfl

include nowPos lastPos in
theorem schedule_bound (stages : List J) (ref : Completion h) (N : ℕ) (bound : A.QueryBound N)
    (room : h.length+N < Params.v1Modulus^5) (price : J → ℝ)
    (stageRate : ∀ i, (𝔼 p : Completion h, now i p) ≤ price i) :
    (𝔼 p : Completion h, schedule choose A h tries now last stages p.val) ≤
      (stages.map price).sum + 𝔼 p : Completion h, last p.val := by
  induction stages with
  | nil => simp only [schedule,List.map_nil,List.sum_nil,zero_add,le_refl]
  | cons j rest ih =>
    have step (p : Completion h) : schedule choose A h tries now last (j::rest) p.val =
        now j p + successful (choose j) (schedule choose A h tries now last rest) A h (tries j) p := by
      rw [schedule,dite_eq_left p.property]
    simp_rw [step]
    rw [expect_add_distrib,List.map_cons,List.sum_cons,add_assoc]
    have transfer := (original_distribution (choose j) _ A h ref (tries j) N bound room
      (schedule_nonneg choose A h tries now last nowPos lastPos rest)).trans ih
    exact add_le_add (stageRate j) transfer

attribute [local irreducible] CheckpointStatementVisit.selected unavailable address successful schedule
private theorem physical_schedule (stages : List Stage) (acceptsApp : AdaptiveFoldGame.Application → Bool) (z : Seed)
    (A : Producer) (h : Hist Block) (ref : Completion h) (N allowance total : ℕ) (tries : Stage → ℕ)
    (bound : A.QueryBound N) (room : h.length+N < Params.v1Modulus^5) (work : Bool) :
    let select := fun j => address j acceptsApp z allowance total
    let charge := fun j => CheckpointStatementVisit.selected (select j) A h (tries j) work
    (𝔼 p : Completion h, schedule select A h tries charge (fun _ => 0) stages p.val) ≤
      (stages.map (fun j => (𝔼 p, if work then (0:ℝ) else unavailable (select j) A h p) +
        N*(if work then 1 else 1/((tries j:ℝ)+1)))).sum := by
  intro select charge
  have law := schedule_bound select A h tries charge (fun _ => 0) (fun j p => visited_nonneg _ _ _ _ _ p)
    (fun _ => le_rfl) stages ref N bound room _ (fun j => selected_bound (select j) A h ref N (tries j) work bound room)
  simpa only [Finset.expect_const_zero,add_zero] using law

def foldStages : List Stage := (List.finRange 25).map Stage.round ++ [.stacking,.sigma,.final]

theorem fold_retries (acceptsApp : AdaptiveFoldGame.Application → Bool) (z : Seed)
    (A : Producer) (h : Hist Block) (ref : Completion h) (N allowance total : ℕ) (tries : Stage → ℕ)
    (bound : A.QueryBound N) (room : h.length+N < Params.v1Modulus^5) :
    let select := fun j => address j acceptsApp z allowance total
    let run := fun work => schedule select A h tries
      (fun j => CheckpointStatementVisit.selected (select j) A h (tries j) work) (fun _ => 0) foldStages
    (𝔼 p : Completion h, run false p.val) ≤ (foldStages.map (fun j =>
      (𝔼 p, unavailable (select j) A h p) + N/((tries j:ℝ)+1))).sum ∧
    (𝔼 p : Completion h, run true p.val) ≤ 28*N := by
  intro select run
  have cost := physical_schedule foldStages acceptsApp z A h ref N allowance total tries bound room
  constructor
  · simpa only [Bool.false_eq_true,ite_false,div_eq_mul_inv,one_mul] using cost false
  · simpa only [ite_true,Finset.expect_const_zero,mul_one,zero_add,List.map_const',List.sum_replicate,
      show foldStages.length = 28 from rfl,nsmul_eq_mul,Nat.cast_ofNat] using cost true
end

end ProtogaLattice.Exec.IVC.CheckpointSelectionLaw
