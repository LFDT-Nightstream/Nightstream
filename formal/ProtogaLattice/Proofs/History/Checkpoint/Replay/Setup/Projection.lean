import ProtogaLattice.Proofs.History.Checkpoint.Replay.ChainOrigin

/-! # Public-parameter digest targets after adaptive two-sided permutation queries -/

namespace ProtogaLattice.Exec.IVC.CheckpointSetupProjection
open CheckpointChainOrigin LaneCost CheckpointPermutation CheckpointPresetReturn CheckpointTargetTrace RoK PermQuery Finset
open scoped Classical
local notation "q" => Params.v1Modulus
attribute [local irreducible] Params.v1Modulus

private def hitsWords (targets : Finset Block) (_ : History) (t : PermQuery Block) : Finset Block :=
  match t with
  | .inl _ => univ.filter fun b => ∃ a ∈ targets, fourWords b = fourWords a
  | .inr _ => ∅

private theorem escaped (targets : Finset Block) (p : Equiv.Perm Block) {α : Type}
    (A : RoK.OracleComp (PermQuery Block) Block α) (h : History)
    (hit : ∃ e ∈ newForward h (A.trace (answer p)), ∃ a ∈ targets, fourWords e.2 = fourWords a) :
    PermEscapes (hitsWords targets) A h p := by
  induction A generalizing h with
  | pure => simp [RoK.OracleComp.trace,newForward] at hit
  | query t k ih =>
    change _ ∨ _
    cases t with
    | inr y => exact .inr (ih _ _ hit)
    | inl x =>
      simp only [RoK.OracleComp.trace,newForward] at hit
      by_cases hk : Known h (.inl x)
      · rw [ite_eq_left hk] at hit
        exact .inr (ih _ _ hit)
      · rw [ite_eq_right hk] at hit
        obtain ⟨e,mem,a,ha,eq⟩ := hit
        rcases List.mem_cons.mp mem with rfl | tail
        · exact .inl ⟨hk,mem_filter.mpr ⟨mem_univ _,a,ha,eq⟩⟩
        · exact .inr (ih _ _ ⟨e,tail,a,ha,eq⟩)

theorem ordered_calls (p : Equiv.Perm Block) (roots : Finset Capacity) (preset : History)
    (agree : Agrees p preset) {α : Type} (A : RoK.OracleComp (PermQuery Block) Block α)
    (safe : ¬ PermEscapes (capEsc roots) A preset p) (root : Capacity) (hr : root ∈ roots)
    (ops : List (SpongeOp (Fin q))) (first : Block × Block) (outside : first ∉ preset)
    (head : ((RoK.Duplex.run (r := 12) root ops).trace p).head? = some first)
    (logged : ∀ e ∈ (RoK.Duplex.run (r := 12) root ops).trace p, e ∈ known preset (A.trace (answer p))) :
    ((RoK.Duplex.run (r := 12) root ops).trace p).Sublist (newForward preset (A.trace (answer p))) := by
  let calls := (RoK.Duplex.run (r := 12) root ops).trace p
  have ch := RoK.Duplex.btChain_follows (ch₀ := []) (RoK.Duplex.follows_run (r := 12) p root ops) logged hr
  obtain ⟨front,back,eq,hf,hb⟩ := chain_order p roots preset agree A safe _ _ ch
  change calls.reverse ++ [] = front ++ back at eq
  have chrono : calls = back.reverse ++ front.reverse := by simpa using congrArg List.reverse eq
  change calls.head? = some first at head
  rw [chrono] at head
  by_cases empty : back = []
  · change calls.Sublist _
    simpa [chrono,empty] using hf.reverse
  · rw [List.head?_append_of_ne_nil _ (by simpa using empty)] at head
    exact False.elim (outside (hb _ (by simpa using List.mem_of_mem_head? head)))

def Hits {α : Type} (roots : Finset Capacity) (preset : History) (targets : Finset Block)
    (A : RoK.OracleComp (PermQuery Block) Block α) (p : Equiv.Perm Block) : Prop :=
  ∃ k : KeyInput, Exec.Duplex.rootOf (KeyDigestInput.tag k) ∈ roots ∧
    CheckpointSetupAddress.address k ∉ dom preset ∧
    (∀ e ∈ (Kind14RetryProgram.keyWords k).trace p, e ∈ known preset (A.trace (answer p))) ∧
    ∃ a ∈ targets, List.ofFn ((Kind14RetryProgram.keyWords k).run p) = fourWords a

attribute [local irreducible] Exec.Duplex.rootOf KeyDigestInput.tag KeyDigestInput.words CheckpointSetupAddress.address in
private theorem events {α : Type} (roots : Finset Capacity) (preset : History) (targets : Finset Block)
    (A : RoK.OracleComp (PermQuery Block) Block α) (p : Equiv.Perm Block)
    (agree : Agrees p preset) (hit : Hits roots preset targets A p) :
    PermEscapes (capEsc roots) A preset p ∨ PermEscapes (hitsWords targets) A preset p := by
  classical
  by_cases bad : PermEscapes (capEsc roots) A preset p
  · exact .inl bad
  obtain ⟨k,hr,hout,recorded,a,ha,eq⟩ := hit
  let root := Exec.Duplex.rootOf (KeyDigestInput.tag k)
  let xs := (KeyDigestInput.words k).map (Fin.ofNat q)
  let ops : List (SpongeOp (Fin q)) := [.absorb xs,.squeeze 4]
  have trace : (RoK.Duplex.run (r := 12) root ops).trace p = (Kind14RetryProgram.keyWords k).trace p := by
    rw [Kind14RetryProgram.keyWords,RoK.OracleComp.trace_map]
    exact CheckpointTargetIdeal.trace_hash root p xs
  let addr := CheckpointSetupAddress.address k
  have orig := ordered_calls p roots preset agree A bad root hr ops (addr,p addr)
    (fun h => hout (List.mem_toFinset.mpr (List.mem_map.mpr ⟨_,h,rfl⟩)))
    (trace ▸ CheckpointSetupAddress.first_query k p) (trace ▸ recorded)
  obtain ⟨x,terminal,hx⟩ := CheckpointTargetIdeal.terminal_read root p xs
  have proj := CheckpointTargetTrace.hash_words root p xs
  rw [terminal] at proj
  rw [Kind14RetryProgram.keyWords,RoK.OracleComp.run_map] at eq
  change List.ofFn (fun j : Fin 4 => ((RoK.Duplex.hash (r := 12) root xs 4).run p).getD j.val 0) = _ at eq
  rw [proj] at eq
  change fourWords (p x) = fourWords a at eq
  refine .inr (escaped targets p A preset ⟨(x,p x),orig.subset ?_,a,ha,eq⟩)
  rwa [CheckpointTargetIdeal.trace_hash]

private theorem bound_or_escape {α : Type} (roots : Finset Capacity) (preset : History) (ref : Equiv.Perm Block)
    (consistent : Agrees ref preset) (targets : Finset Block)
    (A : RoK.OracleComp (PermQuery Block) Block α) (N : ℕ) (budget : A.QueryBound N) :
    let M := Fintype.card Block
    let P := (dom preset).card
    ((univ.filter fun p : Equiv.Perm Block => Agrees p preset ∧ (Hits roots preset targets A p ∨ PermEscapes (capEsc roots) A preset p)).card : ℚ) /
      (univ.filter fun p : Equiv.Perm Block => Agrees p preset).card ≤
      permEscapeSum (fun k => (2*k+1+roots.card)*q^12) M P N +
      permEscapeSum (fun _ => targets.card*q^12) M P N := by
  classical
  intro M P
  have positive : 0 < (univ.filter fun p : Equiv.Perm Block => Agrees p preset).card :=
    card_pos.mpr ⟨ref,mem_filter.mpr ⟨mem_univ _,consistent⟩⟩
  let cap := univ.filter fun p : Equiv.Perm Block => Agrees p preset ∧ PermEscapes (capEsc roots) A preset p
  let words := univ.filter fun p : Equiv.Perm Block => Agrees p preset ∧ PermEscapes (hitsWords targets) A preset p
  have cover : (univ.filter fun p : Equiv.Perm Block => Agrees p preset ∧ (Hits roots preset targets A p ∨ PermEscapes (capEsc roots) A preset p)) ⊆ cap ∪ words := by
    intro p hp
    obtain ⟨agree,hit⟩ := (mem_filter.mp hp).2
    rcases hit.elim (events roots preset targets A p agree) Or.inl with h | h
    · exact mem_union_left _ (mem_filter.mpr ⟨mem_univ _,agree,h⟩)
    · exact mem_union_right _ (mem_filter.mpr ⟨mem_univ _,agree,h⟩)
  apply (div_le_iff₀ (by exact_mod_cast positive)).mpr
  rw [add_mul]
  apply le_trans _ (add_le_add (card_permEscapes_le_of_agrees (capEsc roots) _ _ budget preset)
    (card_permEscapes_le_of_agrees (hitsWords targets) _ _ budget preset))
  · exact_mod_cast (card_le_card cover).trans (card_union_le cap words)
  · intro h t _
    simpa using card_capEsc_le roots h t
  · intro h t _
    cases t with
    | inl x => exact CheckpointTargetBirthday.target_words_card targets
    | inr y => simp [hitsWords]

theorem bound {α : Type} (roots : Finset Capacity) (preset : History) (ref : Equiv.Perm Block)
    (consistent : Agrees ref preset) (targets : Finset Block)
    (A : RoK.OracleComp (PermQuery Block) Block α) (N : ℕ) (budget : A.QueryBound N) :
    let M := Fintype.card Block
    let P := (dom preset).card
    ((univ.filter fun p : Equiv.Perm Block => Agrees p preset ∧ Hits roots preset targets A p).card : ℚ) /
      (univ.filter fun p : Equiv.Perm Block => Agrees p preset).card ≤
      permEscapeSum (fun k => (2*k+1+roots.card)*q^12) M P N +
      permEscapeSum (fun _ => targets.card*q^12) M P N := by
  apply le_trans _ (bound_or_escape roots preset ref consistent targets A N budget)
  apply div_le_div_of_nonneg_right _ (Nat.cast_nonneg _)
  apply Nat.cast_le.mpr
  apply card_le_card
  intro p hp
  exact mem_filter.mpr ⟨mem_univ _,(mem_filter.mp hp).2.1,Or.inl (mem_filter.mp hp).2.2⟩

open AdaptiveFoldGame Kind14History
open scoped BigOperators

def SeedHit {α : Type} (preset : History) (targets : Finset Block) (z : Seed)
    (A : RoK.OracleComp (PermQuery Block) Block α) (p : Equiv.Perm Block) : Prop :=
  ∃ a : Application, let k : KeyInput := ⟨z,a⟩
    (∀ e ∈ (Kind14RetryProgram.keyWords k).trace p, e ∈ known preset (A.trace (answer p))) ∧
    ∃ b ∈ targets, List.ofFn ((Kind14RetryProgram.keyWords k).run p) = fourWords b

private def tagRoots : Finset Capacity := (univ : Finset (Fin q × Fin q)).image Exec.Duplex.rootOf

private theorem root_count : tagRoots.card ≤ q^2 := by
  exact card_image_le.trans (by simp [pow_two])

private theorem seeded_or_escape {α : Type} (preset : History) (ref : Equiv.Perm Block) (consistent : Agrees ref preset)
    (targets : Finset Block) (A : Seed → RoK.OracleComp (PermQuery Block) Block α)
    (N : ℕ) (budget : ∀ z, (A z).QueryBound N) :
    let M := Fintype.card Block
    let P := (dom preset).card
    (𝔼 z : Seed, ((univ.filter fun p : Equiv.Perm Block => Agrees p preset ∧ (SeedHit preset targets z (A z) p ∨ PermEscapes (capEsc tagRoots) (A z) preset p)).card : ℚ) /
      (univ.filter fun p : Equiv.Perm Block => Agrees p preset).card) ≤ (P : ℚ)/2^256 +
      (permEscapeSum (fun k => (2*k+1+q^2)*q^12) M P N + permEscapeSum (fun _ => targets.card*q^12) M P N) := by
  classical
  intro M P
  let bad := fun z : Seed => ∃ a : Application, CheckpointSetupAddress.address ⟨z,a⟩ ∈ dom preset
  let loss := permEscapeSum (fun k => (2*k+1+q^2)*q^12) M P N + permEscapeSum (fun _ => targets.card*q^12) M P N
  have seedMass : (𝔼 z : Seed, if bad z then (1:ℚ) else 0) ≤ (P : ℚ)/2^256 := by
    simpa only [Fintype.expect_eq_sum_div_card,Finset.sum_boole,bad,P] using CheckpointSetupAddress.preset_hits (dom preset)
  apply le_trans _ (add_le_add seedMass (le_refl loss))
  rw [← Fintype.expect_const (ι := Seed) loss,← expect_add_distrib]
  apply expect_le_expect
  intro z _
  have nonneg : (0 : ℚ) ≤ ((univ.filter fun p : Equiv.Perm Block => Agrees p preset).card : ℕ) := Nat.cast_nonneg _
  by_cases early : bad z
  · rw [ite_eq_left early]
    apply le_trans _ (le_add_of_nonneg_right (add_nonneg (permEscapeSum_nonneg ..) (permEscapeSum_nonneg ..)))
    apply div_le_one_of_le₀ _ nonneg
    exact_mod_cast card_le_card (show (univ.filter fun p : Equiv.Perm Block => Agrees p preset ∧ (SeedHit preset targets z (A z) p ∨ PermEscapes (capEsc tagRoots) (A z) preset p)) ⊆
      (univ.filter fun p => Agrees p preset) from fun p hp => mem_filter.mpr ⟨mem_univ _,(mem_filter.mp hp).2.1⟩)
  · simp only [ite_eq_right early,zero_add]
    have event := bound_or_escape tagRoots preset ref consistent targets (A z) N (budget z)
    apply le_trans _ (le_trans event _)
    · apply div_le_div_of_nonneg_right _ nonneg
      apply Nat.cast_le.mpr
      apply card_le_card
      intro p hp
      obtain ⟨agree,hit⟩ := (mem_filter.mp hp).2
      refine mem_filter.mpr ⟨mem_univ _,agree,hit.imp_left ?_⟩
      rintro ⟨a,logged,b,hb,matchWords⟩
      exact ⟨⟨z,a⟩,mem_image.mpr ⟨_,mem_univ _,rfl⟩,(fun inside => early ⟨a,inside⟩),logged,b,hb,matchWords⟩
    · apply add_le_add_left
      unfold permEscapeSum
      apply sum_le_sum
      intro i _
      apply div_le_div_of_nonneg_right _ (by positivity)
      exact_mod_cast Nat.mul_le_mul_right _ (Nat.add_le_add_left root_count _)

theorem seeded {α : Type} (preset : History) (ref : Equiv.Perm Block) (consistent : Agrees ref preset)
    (targets : Finset Block) (A : Seed → RoK.OracleComp (PermQuery Block) Block α)
    (N : ℕ) (budget : ∀ z, (A z).QueryBound N) :
    let M := Fintype.card Block
    let P := (dom preset).card
    (𝔼 z : Seed, ((univ.filter fun p : Equiv.Perm Block => Agrees p preset ∧ SeedHit preset targets z (A z) p).card : ℚ) /
      (univ.filter fun p : Equiv.Perm Block => Agrees p preset).card) ≤ (P : ℚ)/2^256 +
      (permEscapeSum (fun k => (2*k+1+q^2)*q^12) M P N + permEscapeSum (fun _ => targets.card*q^12) M P N) := by
  apply le_trans _ (seeded_or_escape preset ref consistent targets A N budget)
  apply expect_le_expect
  intro z _
  apply div_le_div_of_nonneg_right _ (Nat.cast_nonneg _)
  apply Nat.cast_le.mpr
  apply card_le_card
  intro p hp
  exact mem_filter.mpr ⟨mem_univ _,(mem_filter.mp hp).2.1,Or.inl (mem_filter.mp hp).2.2⟩

open Protocols.IVC CheckpointTargetCheck HistoryFoldCollision

def StartsInPreset {α : Type} (preset : History) (z : Seed)
    (A : RoK.OracleComp (PermQuery Block) Block α) (p : Equiv.Perm Block) : Prop :=
  ∃ a : Application, let k : KeyInput := ⟨z,a⟩
    (∀ e ∈ (Kind14RetryProgram.keyWords k).trace p, e ∈ known preset (A.trace (answer p))) ∧
    ∃ (f : FoldClaim k.lane.types) (rest : Transcript),
      let raw := fileStatement a (List.ofFn z) f
      let pp := (Kind14RetryProgram.keyWords k).run p
      let st := {raw with pp := Exec.Duplex.bytesOfElems (List.ofFn pp)}
      let tr := laneStatementTranscript (fun _ => Exec.Duplex.bytesOfElems ((digest f.running).run p)) st ++ rest
      let root := Exec.Duplex.rootOf (CheckpointPermutation.tag a (List.ofFn z))
      (((RoK.Duplex.run (r := 12) root (tr.map Exec.Duplex.opOf)).trace p).head?).any (fun e => decide (e.1 ∈ dom preset)) = true

private theorem start_hit {α : Type} (preset : History) (z : Seed) (A : RoK.OracleComp (PermQuery Block) Block α)
    (p : Equiv.Perm Block) (hit : StartsInPreset preset z A p) : SeedHit preset (dom preset) z A p := by
  obtain ⟨a,logged,f,rest,h⟩ := hit
  let k : KeyInput := ⟨z,a⟩
  let pp := (Kind14RetryProgram.keyWords k).run p
  let root := Exec.Duplex.rootOf (CheckpointPermutation.tag a (List.ofFn z))
  have width : ((digest f.running).run p).length = 4 := by rw [terminal_words]; rfl
  obtain ⟨site,first,words⟩ := CheckpointSetupAddress.physical_first (fileStatement a (List.ofFn z) f)
    pp ((digest f.running).run p) width root p rest
  dsimp only at h
  rw [first] at h
  exact ⟨a,logged,site,of_decide_eq_true h,words.symm⟩

theorem fold_start {α : Type} (preset : History) (ref : Equiv.Perm Block) (consistent : Agrees ref preset)
    (A : Seed → RoK.OracleComp (PermQuery Block) Block α) (N : ℕ) (budget : ∀ z, (A z).QueryBound N) :
    let M := Fintype.card Block
    let P := (dom preset).card
    (𝔼 z : Seed, ((univ.filter fun p : Equiv.Perm Block => Agrees p preset ∧ StartsInPreset preset z (A z) p).card : ℚ) /
      (univ.filter fun p : Equiv.Perm Block => Agrees p preset).card) ≤ (P : ℚ)/2^256 +
      (permEscapeSum (fun k => (2*k+1+q^2)*q^12) M P N + permEscapeSum (fun _ => P*q^12) M P N) := by
  apply le_trans _ (seeded preset ref consistent (dom preset) A N budget)
  apply expect_le_expect
  intro z _
  have nonneg : (0 : ℚ) ≤ ((univ.filter fun p : Equiv.Perm Block => Agrees p preset).card : ℕ) := Nat.cast_nonneg _
  apply div_le_div_of_nonneg_right _ nonneg
  apply Nat.cast_le.mpr
  apply card_le_card
  intro p hp
  obtain ⟨agree,hit⟩ := (mem_filter.mp hp).2
  exact mem_filter.mpr ⟨mem_univ _,agree,start_hit preset z (A z) p hit⟩

noncomputable def foldTrace (k : KeyInput) (f : FoldClaim k.lane.types) (rest : Transcript) (p : Equiv.Perm Block) :=
  let seed := List.ofFn k.seed
  let raw := fileStatement k.app seed f
  let st := {raw with pp := Exec.Duplex.bytesOfElems (List.ofFn ((Kind14RetryProgram.keyWords k).run p))}
  let tr := laneStatementTranscript (fun _ => Exec.Duplex.bytesOfElems ((digest f.running).run p)) st ++ rest
  (RoK.Duplex.run (r := 12) (Exec.Duplex.rootOf (tag k.app seed)) (tr.map Exec.Duplex.opOf)).trace p

def OrderFailure {α : Type} (preset : History) (z : Seed)
    (A : RoK.OracleComp (PermQuery Block) Block α) (p : Equiv.Perm Block) : Prop :=
  ∃ a : Application, let k : KeyInput := ⟨z,a⟩
    (∀ e ∈ (Kind14RetryProgram.keyWords k).trace p, e ∈ known preset (A.trace (answer p))) ∧
    ∃ (f : FoldClaim k.lane.types) (rest : Transcript), let tr := foldTrace k f rest p
      (∀ e ∈ tr, e ∈ known preset (A.trace (answer p))) ∧ ¬tr.Sublist (newForward preset (A.trace (answer p)))

private theorem order_event {α : Type} (preset : History) (z : Seed) (A : RoK.OracleComp (PermQuery Block) Block α)
    (p : Equiv.Perm Block) (agree : Agrees p preset) (fail : OrderFailure preset z A p) :
    SeedHit preset (dom preset) z A p ∨ PermEscapes (capEsc tagRoots) A preset p := by
  by_cases escape : PermEscapes (capEsc tagRoots) A preset p
  · exact .inr escape
  obtain ⟨a,setup,f,rest,logged,unordered⟩ := fail
  let k : KeyInput := ⟨z,a⟩
  let pp := (Kind14RetryProgram.keyWords k).run p
  let root := Exec.Duplex.rootOf (tag a (List.ofFn z))
  obtain ⟨site,first,words⟩ := CheckpointSetupAddress.physical_first (fileStatement a (List.ofFn z) f)
    pp ((digest f.running).run p) (by rw [terminal_words]; rfl) root p rest
  by_cases prior : site ∈ dom preset
  · exact .inl ⟨a,setup,site,prior,words.symm⟩
  · apply False.elim <| unordered ?_
    exact ordered_calls p tagRoots preset agree A escape root (mem_image.mpr ⟨_,mem_univ _,rfl⟩) _ _
      (fun h => prior (List.mem_toFinset.mpr (List.mem_map.mpr ⟨_,h,rfl⟩))) first logged

theorem fold_order {α : Type} (preset : History) (ref : Equiv.Perm Block) (consistent : Agrees ref preset)
    (A : Seed → RoK.OracleComp (PermQuery Block) Block α) (N : ℕ) (budget : ∀ z, (A z).QueryBound N) :
    let M := Fintype.card Block
    let P := (dom preset).card
    (𝔼 z : Seed, ((univ.filter fun p : Equiv.Perm Block => Agrees p preset ∧ OrderFailure preset z (A z) p).card : ℚ) /
      (univ.filter fun p : Equiv.Perm Block => Agrees p preset).card) ≤ (P : ℚ)/2^256 +
      (permEscapeSum (fun k => (2*k+1+q^2)*q^12) M P N + permEscapeSum (fun _ => P*q^12) M P N) := by
  apply le_trans _ (seeded_or_escape preset ref consistent (dom preset) A N budget)
  apply expect_le_expect
  intro z _
  apply div_le_div_of_nonneg_right _ (Nat.cast_nonneg _)
  apply Nat.cast_le.mpr
  apply card_le_card
  intro p hp
  obtain ⟨agree,fail⟩ := (mem_filter.mp hp).2
  exact mem_filter.mpr ⟨mem_univ _,agree,order_event preset z (A z) p agree fail⟩

end ProtogaLattice.Exec.IVC.CheckpointSetupProjection
