import ProtogaLattice.Proofs.History.Checkpoint.Tree.FixedRow
import ProtogaLattice.Proofs.History.Checkpoint.Replay.Checked.Stage
import ProtogaLattice.Proofs.History.Checkpoint.Replay.Lambda.Uniform

/-! # Predicting the final commitment equation from a permutation query prefix -/

namespace ProtogaLattice.Exec.IVC.CheckpointFixedAcceptance
open AdaptiveFoldGame HistoryAdaptiveFork.ChosenFile CheckpointBlockChosen CheckpointBlockExposure
  CheckpointPermutation CheckpointFinalBlock CheckpointBlockLeaf CheckpointBlockFamily
  RoK.PermQuery Finset Fintype
open scoped Classical BigOperators

private def splitWords : Block ≃ {b : Block // finalWords b = 0} × Words where
  toFun b := (⟨withFinal b 0,withFinal_words b 0⟩,finalWords b)
  invFun t := withFinal t.1.val t.2
  left_inv b := (overwrite ..).trans (reset b)
  right_inv t := by
    apply Prod.ext
    · apply Subtype.ext
      change withFinal (withFinal t.1.val t.2) 0 = t.1.val
      exact (overwrite ..).trans ((congrArg (withFinal t.1.val) t.1.property.symm).trans (reset _))
    · exact withFinal_words ..

noncomputable def bucket (w : Words) : Finset Block :=
  univ.filter fun b => CheckpointFinalEntry.decode (finalWords b) = CheckpointFinalEntry.decode w

private theorem mem_bucket (b : Block) (w : Words) : b ∈ bucket w ↔
    CheckpointFinalEntry.decode (finalWords b) = CheckpointFinalEntry.decode w := by simp [bucket]

abbrev Mask := {b : Block // finalWords b = 0}

noncomputable def sliceBucket (f : Mask → Words) : Finset Block :=
  univ.filter fun b => CheckpointFinalEntry.decode (finalWords b) = CheckpointFinalEntry.decode (f (splitWords b).1)

private theorem mem_slice (f : Mask → Words) (b : Block) : b ∈ sliceBucket f ↔
    CheckpointFinalEntry.decode (finalWords b) = CheckpointFinalEntry.decode (f (splitWords b).1) := by
  simp [sliceBucket]

theorem slice_density (f : Mask → Words) :
    ((sliceBucket f).card : ℝ) / Fintype.card Block ≤ (1+1/2^171)/5^64 := by
  let stat := fun b : Block => if CheckpointFinalEntry.decode (finalWords b) =
    CheckpointFinalEntry.decode (f (splitWords b).1) then (1:ℝ) else 0
  have eqn := Fintype.expect_equiv splitWords stat
    (fun t => if CheckpointFinalEntry.decode t.2 = CheckpointFinalEntry.decode (f t.1) then (1:ℝ) else 0) (fun _ => rfl)
  conv_rhs at eqn => rw [←univ_product_univ,expect_product]
  rw [Fintype.expect_eq_sum_div_card] at eqn
  simp only [stat,sum_boole] at eqn
  let : Nonempty Mask := ⟨(splitWords 0).1⟩
  apply eqn.le.trans
  calc
    _ ≤ 𝔼 _ : Mask, ((1+1/2^171)/5^64:ℝ) := expect_le_expect fun m _ => CheckpointFinalEntry.atom (f m)
    _ = _ := Fintype.expect_const _

private theorem bucket_size (w : Words) :
    ((bucket w).card : ℝ) / Fintype.card Block ≤ (1+1/2^171)/5^64 :=
  slice_density (fun _ => w)

variable (a : Application) (seed : List UInt8) (A : Producer a seed)
local notation "program" => forward (checkedProgram a seed A)
local notation "returns" => fun (p : World) (r : Row a seed) => RoK.OracleComp.run program (answer p) = some r

private theorem at_exposure (x b : Block) (G : List (Block × Block) → RoK.PermQuery Block → Finset Block) (h : List (Block × Block)) (rest : List (RoK.PermQuery Block × Block))
    (fresh : x ∉ h.map Prod.fst) (member : b ∈ G h (.inl x)) :
    RoK.TraceEscapes G [] (h.reverse.map forwardEntry ++ (.inl x,b) :: rest) := by
  rw [RoK.traceEscapes_append,CheckpointBlockChronology.known_forward,List.append_nil]
  right
  rw [RoK.TraceEscapes]
  exact Or.inl ⟨fresh,member⟩

noncomputable def queryLoss (N : ℕ) : ℝ :=
  (N:ℝ) * ((1+1/2^171)/5^64) * Fintype.card Block / (Fintype.card Block-N+1 : ℕ)

private theorem exposure {S α : Type} [Fintype S] [DecidableEq S] [Nonempty S] (esc : List (S × S) → RoK.PermQuery S → Finset S)
    (g : ℕ) (bound : ∀ h t, ¬Known h t → (esc h t).card ≤ g)
    (B : RoK.OracleComp (RoK.PermQuery S) S α) (N : ℕ) (budget : B.QueryBound N) (room : N ≤ Fintype.card S)
    (u : ℝ) (density : (g : ℝ) / Fintype.card S ≤ u) :
    (𝔼 p : Equiv.Perm S, if RoK.PermEscapes esc B [] p then (1:ℝ) else 0) ≤
      (N:ℝ)*u*Fintype.card S/(Fintype.card S-N+1 : ℕ) := by
  let M := Fintype.card S
  let K := M-N+1
  have den : 0 < K := Nat.zero_lt_succ _
  have size := RoK.card_permEscapes_le esc (fun _ => g) bound budget
  have sumBound : RoK.permEscapeSum (fun _ => g) M 0 N ≤ (N:ℚ)*g/K := by
    unfold RoK.permEscapeSum
    simp only [Nat.sub_zero]
    calc
      _ ≤ ∑ _ ∈ range N, (g:ℚ)/K := by
        apply sum_le_sum; intro j mem
        have lt := mem_range.mp mem
        have small : K ≤ M-j := by dsimp [K,M]; omega
        exact div_le_div_of_nonneg_left (Nat.cast_nonneg _) (by exact_mod_cast den) (by exact_mod_cast small)
      _ = _ := by simp only [sum_const,Finset.card_range,nsmul_eq_mul]; ring
  let count := (univ.filter (fun p : Equiv.Perm S => RoK.PermEscapes esc B [] p)).card
  have fraction : (count:ℚ) / M.factorial ≤ (N:ℚ)*g/K :=
    ((div_le_iff₀ (by exact_mod_cast Nat.factorial_pos M)).2 size).trans sumBound
  rw [Fintype.expect_eq_sum_div_card,sum_boole,Fintype.card_perm]
  have fraction' : (count:ℝ) / M.factorial ≤ (N:ℝ)*g/K := by
    simpa only [Rat.cast_div,Rat.cast_natCast,Rat.cast_mul] using (Rat.cast_le (K := ℝ)).mpr fraction
  apply fraction'.trans
  have card := (div_le_iff₀ (by exact_mod_cast Fintype.card_pos (α := S))).mp density
  apply div_le_div_of_nonneg_right _ (Nat.cast_nonneg K)
  rw [mul_assoc]; exact mul_le_mul_of_nonneg_left card (Nat.cast_nonneg _)

def matchesCommitments (reference : Row a seed) (p : World) : Prop :=
  ∃ r, returns p r ∧ CheckpointFixedRow.commitmentPair a seed r = CheckpointFixedRow.commitmentPair a seed reference

noncomputable def targetWords (reference : Row a seed) : Words :=
  if hit : ∃ p, matchesCommitments a seed A reference p then
    finalWords (fileOutput a seed hit.choose (Classical.choose hit.choose_spec).1)
  else 0

private theorem target_eq (reference r : Row a seed) (p : World) (hit : returns p r)
    (same : CheckpointFixedRow.commitmentPair a seed r = CheckpointFixedRow.commitmentPair a seed reference)
    (nonzero : r.1.fresh.1 ≠ 0) :
    CheckpointFinalEntry.decode (finalWords (fileOutput a seed p r.1)) =
      CheckpointFinalEntry.decode (targetWords a seed A reference) := by
  have existsHit : ∃ q, matchesCommitments a seed A reference q := ⟨p,r,hit,same⟩
  rw [targetWords,dite_eq_left existsHit]
  obtain ⟨ok,eq⟩ := Classical.choose_spec existsHit.choose_spec
  by_contra distinct
  exact nonzero (CheckpointFixedRow.same_commitments a seed p _ A r _
    (CheckpointFixedRow.verified_output a seed p A r hit) (CheckpointFixedRow.verified_output a seed _ A _ ok)
    (same.trans eq.symm) distinct)

def predictedAtQuery (predict : List (Block × Block) → Block → Row a seed) (p : World) : Prop :=
  ∃ r, returns p r ∧ r.1.fresh.1 ≠ 0 ∧
    let x := finalInput a seed r.1 p
    ∃ site, (RoK.SelectedCheckpoint.inspect x program []).run (answer p) = .found site ∧
      CheckpointFixedRow.commitmentPair a seed r = CheckpointFixedRow.commitmentPair a seed (predict site.before x)

private theorem maximum_value {S : Type} [Fintype S] [Nonempty S] (f : S → ℕ) : ∃ w, ∀ u, f u ≤ f w := by
  obtain ⟨w,_,maximal⟩ := Finset.exists_max_image univ f univ_nonempty
  exact ⟨w,fun u => maximal u (Finset.mem_univ u)⟩

def compatibleRun (h : List (Block × Block)) (x : Block) (mask : Block) (q : World) : Prop :=
  RoK.Agrees q h ∧ withFinal (q x) 0 = mask ∧ ¬escape a seed A q ∧
    ∃ t, returns q t ∧ finalInput a seed t.1 q = x

def noSecondChallenge (p : World) : Prop :=
  ¬escape a seed A p ∧ ∃ r, returns p r ∧
    let x := finalInput a seed r.1 p
    ∃ s, (RoK.SelectedCheckpoint.inspect x program []).run (answer p) = .found s ∧
      ¬∃ q, compatibleRun a seed A s.before x (withFinal (p x) 0) q ∧
        CheckpointFinalEntry.decode (finalWords (q x)) ≠ CheckpointFinalEntry.decode (finalWords (p x))

attribute [local irreducible] sliceBucket finalInput CheckpointFinalEntry.decode forward in
theorem isolated_run (N : ℕ) (budget : (program).QueryBound N) (room : N ≤ Fintype.card Block) :
    (𝔼 p : World, if noSecondChallenge a seed A p then (1:ℝ) else 0) ≤ queryLoss N := by
  let pick := fun h x (m : Mask) =>
    if hit : ∃ q, compatibleRun a seed A h x m.val q then finalWords (hit.choose x) else 0
  let esc := fun h (t : RoK.PermQuery Block) => sliceBucket (pick h (Sum.elim id id t))
  obtain ⟨f,maximal⟩ := maximum_value (fun f => (sliceBucket f).card)
  have limit (h : List (Block × Block)) (t : RoK.PermQuery Block) : (esc h t).card ≤ (sliceBucket f).card :=
    maximal (pick h (Sum.elim id id t))
  apply le_trans _ (exposure esc (sliceBucket f).card (fun h t _ => limit h t) _ N budget room _ (slice_density f))
  apply expect_le_expect; intro p _
  split
  · rename_i isolated
    obtain ⟨clean,r,hit,s,site,alone⟩ := isolated
    have ok := (verified_row a seed p A r).1 (CheckpointFixedRow.verified_output a seed p A r hit)
    obtain ⟨v,loc,agree,fresh,_,follow⟩ := accepted_site a seed p A r ok.1 ok.2
    cases loc.symm.trans site
    let x := finalInput a seed r.1 p
    let mask := (splitWords (p x)).1
    have existsRun : ∃ q, compatibleRun a seed A s.before x mask.val q := ⟨p,agree,rfl,clean,r,hit,rfl⟩
    have same : CheckpointFinalEntry.decode (finalWords (existsRun.choose x)) =
        CheckpointFinalEntry.decode (finalWords (p x)) :=
      by_contra fun distinct => alone ⟨_,existsRun.choose_spec,distinct⟩
    have member : p x ∈ esc s.before (.inl x) := by
      change p x ∈ sliceBucket (pick s.before x)
      rw [mem_slice]
      change _ = CheckpointFinalEntry.decode (pick s.before x mask)
      simpa only [pick,dite_eq_left existsRun] using same.symm
    apply Eq.le
    symm
    apply ite_eq_left
    rw [RoK.permEscapes_iff_traceEscapes]
    unfold checkedProgram
    rw [(follow p agree).2]
    exact at_exposure _ _ esc _ _ fresh member
  · split <;> norm_num

def secondBranch (p : World) (r : Row a seed) : Prop :=
  let x := finalInput a seed r.1 p
  ∃ s, (RoK.SelectedCheckpoint.inspect x program []).run (answer p) = .found s ∧
    ∃ q t, returns q t ∧ RoK.Agrees q s.before ∧
      finalInput a seed t.1 q = x ∧ withFinal (q x) 0 = withFinal (p x) 0 ∧
      HistoryAdaptiveFork.checkpoint a seed t.1 = HistoryAdaptiveFork.checkpoint a seed r.1 ∧
      CheckpointFinalEntry.decode (finalWords (q x)) ≠ CheckpointFinalEntry.decode (finalWords (p x))

theorem missing_branch (N : ℕ) (budget : (program).QueryBound N) (room : N < Params.v1Modulus^5) :
    (𝔼 p : World, if ∃ r, returns p r ∧ ¬secondBranch a seed A p r then (1:ℝ) else 0) ≤
      capacityLoss N + queryLoss N := by
  have point (p : World) :
      (if ∃ r, returns p r ∧ ¬secondBranch a seed A p r then (1:ℝ) else 0) ≤
        (if escape a seed A p then 1 else 0) + (if noSecondChallenge a seed A p then 1 else 0) := by
    split
    · rename_i bad
      obtain ⟨r,hit,missing⟩ := bad
      by_cases dirty : escape a seed A p
      · rw [ite_eq_left dirty]; split <;> norm_num
      · have one := CheckpointFixedRow.verified_output a seed p A r hit
        have ok := (verified_row a seed p A r).1 one
        obtain ⟨s,site,_⟩ := accepted_site a seed p A r ok.1 ok.2
        have alone : noSecondChallenge a seed A p := by
          refine ⟨dirty,r,hit,s,site,?_⟩
          rintro ⟨q,⟨agree,mask,clean,t,two,addr⟩,diff⟩
          have other := CheckpointFixedRow.verified_output a seed q A t two
          have blocks := CheckpointBlockMatch.compatible_blocks a seed A p q r t s one other dirty clean site agree addr.symm
          have key := CheckpointBlockMatch.matching_checkpoints a seed r.1 t.1
            (CheckpointFileSchedule.accepted_index a seed r.1 ok.2)
            (CheckpointFileSchedule.accepted_index a seed t.1 ((verified_row a seed q A t).1 other).2) blocks
          exact missing ⟨s,site,q,t,two,agree,addr,mask,key.symm,diff⟩
        rw [ite_eq_right dirty,ite_eq_left alone]; norm_num
    · split <;> split <;> norm_num
  have cap := cap_mean a seed A N budget room
  rw [Fintype.expect_equiv emptyCompletion (fun p => if escape a seed A p.val then (1:ℝ) else 0)
    (fun p => if escape a seed A p then (1:ℝ) else 0) (fun _ => rfl)] at cap
  have fits : N ≤ Fintype.card Block := by
    rw [CheckpointLambdaUniform.block_card]
    exact room.le.trans (Nat.pow_le_pow_right (by decide) (by decide : 5 ≤ 16))
  exact (expect_le_expect (s := univ) (fun p _ => point p)).trans
    ((expect_add_distrib ..).le.trans (add_le_add cap (isolated_run a seed A N budget fits)))

private theorem scaled_mono (M n k : ℕ) (a : ℝ) (pos : 0 ≤ a) (le : n ≤ k) :
    n*a*M/(M-n+1 : ℕ) ≤ k*a*M/(M-k+1 : ℕ) := by
  have divisor := Nat.succ_le_succ (Nat.sub_le_sub_left le M)
  calc
    _ ≤ k*a*M/(M-n+1 : ℕ) := by gcongr
    _ ≤ _ := div_le_div_of_nonneg_left (by positivity) (by positivity) (by exact_mod_cast divisor)

theorem half_missing_branch (a : Application) (seed : List UInt8) (A : Producer a seed)
    (N : ℕ) (budget : (forward (checkedProgram a seed A)).QueryBound N)
    (success : (1/2:ℝ) ≤ 𝔼 p : World, if ∃ r, (forward (checkedProgram a seed A)).run
      (RoK.PermQuery.answer p) = some r ∧ ¬secondBranch a seed A p r then (1:ℝ) else 0) :
    2^127 ≤ N := by
  by_contra! small
  have le := small.le
  have room : N < Params.v1Modulus^5 := small.trans (by decide)
  have h := success.trans (missing_branch a seed A N budget room)
  have cap : capacityLoss N ≤ capacityLoss (2^127) := by
    unfold capacityLoss
    gcongr
  have query : queryLoss N ≤ queryLoss (2^127) := by
    exact scaled_mono (Fintype.card Block) N (2^127) _ (by positivity) le
  have bound := h.trans (add_le_add cap query)
  unfold capacityLoss queryLoss at bound
  rw [CheckpointLambdaUniform.block_card] at bound
  norm_num [Params.v1Modulus] at bound

attribute [local irreducible] bucket finalInput CheckpointFinalEntry.decode forward in
theorem online_prediction (predict : List (Block × Block) → Block → Row a seed)
    (N : ℕ) (budget : (program).QueryBound N) (room : N ≤ Fintype.card Block) :
    (𝔼 p : World, if predictedAtQuery a seed A predict p then (1:ℝ) else 0) ≤ queryLoss N := by
  let esc := fun (h : List (Block × Block)) (t : RoK.PermQuery Block) =>
    bucket (targetWords a seed A (predict h (Sum.elim id id t)))
  obtain ⟨w,maximal⟩ := maximum_value (fun w => (bucket w).card)
  have limit (h : List (Block × Block)) (t : RoK.PermQuery Block) : (esc h t).card ≤ (bucket w).card :=
    maximal (targetWords a seed A (predict h (Sum.elim id id t)))
  apply le_trans _ (exposure esc (bucket w).card (fun h t _ => limit h t) _ N budget room _ (bucket_size w))
  apply expect_le_expect; intro p _
  split
  · rename_i yes
    obtain ⟨r,hit,nonzero,s,site,same⟩ := yes
    apply Eq.le
    symm
    apply ite_eq_left
    have ok := (verified_row a seed p A r).1 (CheckpointFixedRow.verified_output a seed p A r hit)
    obtain ⟨v,loc,agree,fresh,_,follow⟩ := accepted_site a seed p A r ok.1 ok.2
    have sites := loc.symm.trans site
    cases sites
    rw [RoK.permEscapes_iff_traceEscapes]
    unfold checkedProgram
    rw [(follow p agree).2]
    exact at_exposure _ _ esc _ _ fresh ((mem_bucket _ _).2 (target_eq a seed A _ r p hit same nonzero))
  · split <;> norm_num

theorem commitment_class (reference : Row a seed) (nonzero : reference.1.fresh.1 ≠ 0)
    (N : ℕ) (budget : (program).QueryBound N) (room : N ≤ Fintype.card Block) :
    (𝔼 p : World, if matchesCommitments a seed A reference p then (1:ℝ) else 0) ≤ queryLoss N := by
  apply le_trans _ (online_prediction a seed A (fun _ _ => reference) N budget room)
  apply expect_le_expect; intro p _
  split
  · rename_i yes
    obtain ⟨r,hit,same⟩ := yes
    have ok := (verified_row a seed p A r).1 (CheckpointFixedRow.verified_output a seed p A r hit)
    obtain ⟨site,loc,_⟩ := accepted_site a seed p A r ok.1 ok.2
    have fresh := congrArg Prod.fst same
    rw [ite_eq_left (show predictedAtQuery a seed A _ p from ⟨r,hit,fun eq => nonzero (fresh.symm.trans eq),site,loc,same⟩)]
  · split <;> norm_num

theorem fixed_row (r : Row a seed) (nonzero : r.1.fresh.1 ≠ 0) (N : ℕ) (budget : (program).QueryBound N)
    (room : N ≤ Fintype.card Block) :
    (𝔼 p : World, if returns p r then (1:ℝ) else 0) ≤ queryLoss N := by
  apply le_trans _ (commitment_class a seed A r nonzero N budget room)
  apply expect_le_expect; intro p _
  split
  · rename_i hit
    rw [ite_eq_left (show matchesCommitments a seed A r p from ⟨r,hit,rfl⟩)]
  · split <;> norm_num

private theorem verifier_only_price : queryLoss 69615 < 1/2^132 := by
  unfold queryLoss
  rw [CheckpointLambdaUniform.block_card]
  norm_num [Params.v1Modulus]

theorem constant_acceptance (r : Row a seed) (nonzero : r.1.fresh.1 ≠ 0) :
    let P : Producer a seed := pure (some r)
    (𝔼 p : World, if (forward (checkedProgram a seed P)).run (answer p) = some r then (1:ℝ) else 0) < 1/2^132 := by
  intro P
  have limit : CheckpointBlockWork.MixedBound P 0 := OracleComp.isQueryBound_pure ..
  have calls := CheckpointBlockWork.mixed_bound a seed _ _ (CheckpointVerifierBudget.guarded_verified_budget a seed P 0 limit)
  have width : (a.lane seed).dk.cs.w = 4 := rfl
  have cost : 0 + 35 * CheckpointVerifierBudget.rowCost a seed = 69615 := by simp only [CheckpointVerifierBudget.rowCost,width]
  rw [cost] at calls
  have room : 69615 ≤ Fintype.card Block := by rw [CheckpointLambdaUniform.block_card]; decide
  change (forward (checkedProgram a seed P)).QueryBound 69615 at calls
  with_reducible exact lt_of_le_of_lt (fixed_row a seed P r nonzero 69615 calls room) verifier_only_price

def acceptedIn (pool : Finset (Row a seed)) (p : World) : Prop :=
  ∃ r ∈ pool, returns p r

theorem catalogue (pool : Finset (Row a seed)) (nonzero : ∀ r ∈ pool, r.1.fresh.1 ≠ 0)
    (N : ℕ) (budget : (program).QueryBound N) (room : N ≤ Fintype.card Block) :
    (𝔼 p : World, if acceptedIn a seed A pool p then (1:ℝ) else 0) ≤ pool.card * queryLoss N := by
  calc
    _ ≤ 𝔼 p : World, ∑ r ∈ pool, if returns p r then (1:ℝ) else 0 := by
      apply expect_le_expect; intro p _
      split
      · rename_i hit
        obtain ⟨r,mem,yes⟩ := hit
        have bound := Finset.single_le_sum (f := fun r => if returns p r then (1:ℝ) else 0)
          (fun r _ => by split <;> norm_num) mem
        simpa only [ite_eq_left yes] using bound
      · exact sum_nonneg fun r _ => by split <;> norm_num
    _ = ∑ r ∈ pool, (𝔼 p : World, if returns p r then (1:ℝ) else 0) := expect_sum_comm ..
    _ ≤ ∑ _ ∈ pool, queryLoss N := sum_le_sum fun r h => fixed_row a seed A r (nonzero r h) N budget room
    _ = _ := by rw [sum_const,nsmul_eq_mul]

theorem required_queries (pool : Finset (Row a seed)) (nonzero : ∀ r ∈ pool, r.1.fresh.1 ≠ 0)
    (N : ℕ) (budget : (program).QueryBound N) (room : N ≤ Fintype.card Block) (ε : ℝ) (positive : 0 < ε)
    (success : ε ≤ 𝔼 p : World, if acceptedIn a seed A pool p then (1:ℝ) else 0) :
    let M : ℝ := Fintype.card Block
    ε * (M+1) / (ε + pool.card * ((1+1/2^171)/5^64) * M) ≤ N := by
  let M : ℝ := Fintype.card Block
  let atom : ℝ := (1+1/2^171)/5^64
  have h := success.trans (catalogue a seed A pool nonzero N budget room)
  unfold queryLoss at h
  rw [←mul_div_assoc,le_div_iff₀ (by exact_mod_cast Nat.zero_lt_succ (Fintype.card Block-N))] at h
  push_cast [Nat.cast_sub room] at h
  change ε * (M+1) / (ε + pool.card * atom * M) ≤ N
  apply (div_le_iff₀ (by dsimp [atom,M]; positivity)).mpr
  change ε * (M - N + 1) ≤ _ at h
  dsimp only [M,atom] at *
  linarith only [h]

theorem half_success (r : Row a seed) (nonzero : r.1.fresh.1 ≠ 0) (N : ℕ)
    (budget : (program).QueryBound N) (room : N ≤ Fintype.card Block)
    (success : (1/2:ℝ) ≤ 𝔼 p : World, if returns p r then (1:ℝ) else 0) : 2^147 ≤ N := by
  let pool : Finset (Row a seed) := {r}
  have bound := required_queries a seed A pool (by simpa [pool] using nonzero) N budget room (1/2) (by norm_num)
    (by simpa only [acceptedIn,pool,mem_singleton,exists_eq_left] using success)
  have target : (2^147:ℝ) ≤ (N:ℝ) := by
    apply le_trans _ bound
    rw [CheckpointLambdaUniform.block_card]
    norm_num [pool,Params.v1Modulus]
  exact_mod_cast target

theorem producer_queries (r : Row a seed) (nonzero : r.1.fresh.1 ≠ 0) (S : ℕ) (budget : CheckpointBlockWork.MixedBound A S)
    (success : (1/2:ℝ) ≤ 𝔼 p : World, if returns p r then (1:ℝ) else 0) :
    2^147 ≤ S + 35 * CheckpointVerifierBudget.rowCost a seed := by
  let N := S + 35 * CheckpointVerifierBudget.rowCost a seed
  by_cases room : N ≤ Fintype.card Block
  · exact half_success a seed A r nonzero N (CheckpointBlockWork.mixed_bound a seed _ N
      (CheckpointVerifierBudget.guarded_verified_budget a seed A S budget)) room success
  · have size : 2^147 ≤ Fintype.card Block := by rw [CheckpointLambdaUniform.block_card]; decide
    exact size.trans (le_of_lt (lt_of_not_ge room))

open LaneCost CheckpointHistoryReplay CheckpointReachedPair OracleSpec
attribute [local instance] Circuit.fact_nonSquare_v1

theorem fixed_probe (k : KeyInput) (s : State k) (f : File k.app (List.ofFn k.seed))
    (pending : (StageProjection.split s).2 = some f)
    (accepted : f.Accepted k.lane.scheme (k.app.relation (List.ofFn k.seed))) (nonzero : f.fresh.1 ≠ 0)
    (c : Limits) (cap : ℕ) : CheckpointCheckedStage.rate k (pure s) c cap f = 1 := by
  let world := CheckpointDeployedWorld.world
  have row : CheckpointCheckedStage.fileOf k (stateAt k (pure s) world).2 = some f := by
    simpa only [CheckpointCheckedStage.fileOf,stateAt,simulateQ_pure,evalWithAnswerFn_pure] using pending
  rw [CheckpointCheckedStage.rate_eq k _ c cap f row accepted,←CheckpointDeployedMass.stage_exact]
  apply Eq.trans _ (Fintype.expect_const (ι := c.Tape) (1:ℝ))
  exact expect_congr rfl fun b _ => ite_eq_left (CheckpointFixedRow.deployed_missed k c cap s f pending accepted nonzero b)

end ProtogaLattice.Exec.IVC.CheckpointFixedAcceptance
