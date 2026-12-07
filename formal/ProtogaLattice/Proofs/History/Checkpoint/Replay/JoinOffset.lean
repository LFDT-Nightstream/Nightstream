import ProtogaLattice.Proofs.History.Checkpoint.Replay.Joined.Row
import ProtogaLattice.Proofs.History.Checkpoint.Replay.Saved.Commitment

/-! # Commitment difference determined by two preset digest prefixes -/

namespace ProtogaLattice.Exec.IVC.CheckpointJoinOffset
open LaneCost AdaptiveFoldGame CheckpointPermutation CheckpointPresetReturn CheckpointDigestPreset
  KeyDigestRate KeyDigestChunks CheckpointTargetCheck CheckpointRoundOrder
local notation "F" => Fin Params.v1Modulus
local notation "Q" => Params.v1Modulus
local notation "B" => CheckpointPermutation.Block
attribute [local irreducible] Params.v1Modulus

private def prefixRate (xs : History) : ℕ → Rate
  | 0 => (xs.getD 0 default).1.1
  | i+1 => (xs.getD (i+1) default).1.1 - (xs.getD i default).2.1

def prefixOffset (left right : History) (i : ℕ) : Rate :=
  prefixRate left i - prefixRate right i

private theorem inside_window (p : Equiv.Perm B) (u : FramedStateHash.Running) (xs tail : History)
    (tr : (digest u).trace p = xs ++ tail) (i : ℕ) (inside : i < xs.length) (early : xs.length ≤ 91) :
    window u i = prefixRate xs i := by
  have item (a : ℕ) (ha : a < xs.length) : ((digest u).trace p)[a]? = some xs[a] := by
    rw [tr,List.getElem?_append_left ha,List.getElem?_eq_getElem ha]
  cases i with
  | zero => simpa only [prefixRate,List.getD_eq_getElem _ _ inside] using window_zero p u _ (item 0 inside)
  | succ n =>
    have prev : n < xs.length := by omega
    simpa only [prefixRate,List.getD_eq_getElem _ _ inside,List.getD_eq_getElem _ _ prev] using
      window_step p u n (by omega) _ _ (item n prev) (item _ inside)

theorem joined_offset (p : Equiv.Perm B) (u v : FramedStateHash.Running) (l r c : History)
    (x y : B × B) (left : (digest u).trace p = l ++ x::c) (right : (digest v).trace p = r ++ y::c)
    (size : l.length = r.length) (early : l.length ≤ 90) (i : ℕ) :
    window u i - window v i = prefixOffset (l ++ [x]) (r ++ [y]) i := by
  let j := l.length
  have rj : r.length = j := size.symm
  have L : (digest u).trace p = (l ++ [x]) ++ c := by simpa only [List.append_assoc,List.singleton_append] using left
  have R : (digest v).trace p = (r ++ [y]) ++ c := by simpa only [List.append_assoc,List.singleton_append] using right
  have lenL : (l ++ [x]).length = j+1 := by simp [j]
  have lenR : (r ++ [y]).length = j+1 := by simp [rj]
  by_cases old : i < j+1
  · exact congrArg₂ (· - ·) (inside_window p u _ _ L i (lenL ▸ old) (by rw [lenL]; omega))
      (inside_window p v _ _ R i (lenR ▸ old) (by rw [lenR]; omega))
  have atJ (xs : History) (a : B × B) (n : xs.length = j) :
      (xs ++ [a])[j]? = some a := by rw [←n]; simp
  have tailSize := digest_size p u
  rw [left,List.length_append,List.length_cons] at tailSize
  obtain ⟨next,rest,hc⟩ := List.exists_cons_of_ne_nil (l := c) (by intro empty; simp [empty] at tailSize; omega)
  subst c
  by_cases atNext : i = j+1
  · subst i
    have block (w : FramedStateHash.Running) (xs : History) (a : B × B) (n : xs.length = j)
        (tr : (digest w).trace p = xs ++ a :: next :: rest) :
        window w (j+1) = next.1.1 - a.2.1 := by
      apply window_step p w j early
      · rw [tr,←n]; simp
      · rw [tr,←n]; simp
    rw [block u l x rfl left,block v r y rj right]
    simp only [prefixOffset,prefixRate,List.getD_eq_getElem?_getD,atJ l x rfl,atJ r y rj,
      List.getElem?_eq_none (by omega : (l++[x]).length ≤ j+1),
      List.getElem?_eq_none (by omega : (r++[y]).length ≤ j+1),Option.getD_none,Option.getD_some]
    abel
  · have same : ((digest u).trace p).drop (j+1) = ((digest v).trace p).drop (j+1) := by
      rw [L,R,←lenL,List.drop_append_length,lenL,←lenR,List.drop_append_length]
    have suffix := words_after_join p u v j early same
    have dropped := congrArg (List.drop (12*i - 12*(j+2))) suffix
    rw [List.drop_drop,List.drop_drop,show 12*(j+2)+(12*i-12*(j+2))=12*i by omega] at dropped
    have win : window u i = window v i := congrArg (fun xs : List F => padded (xs.take 12)) dropped
    cases i with
    | zero => omega
    | succ n =>
      rw [win,sub_self]
      simp only [prefixOffset,prefixRate,List.getD_eq_getElem?_getD,
        List.getElem?_eq_none (by omega : (l++[x]).length ≤ n+1),List.getElem?_eq_none (by omega : (r++[y]).length ≤ n+1),
        List.getElem?_eq_none (by omega : (l++[x]).length ≤ n),List.getElem?_eq_none (by omega : (r++[y]).length ≤ n),
        Option.getD_none,sub_self]

private theorem get_commitment_word {n : ℕ} (cm : Fin n → RqC Q 64) (a : Fin n) (b : Fin 64) :
    (Circuit.vecElems cm)[64*a.val+b.val]? = some ((cm a).coeff b) := by
  induction n with
  | zero => exact a.elim0
  | succ n ih =>
    cases a using Fin.cases with
    | zero =>
      simp only [Circuit.vecElems,List.ofFn_succ,List.flatMap_cons,Fin.val_zero,mul_zero,zero_add]
      rw [List.getElem?_append_left (by simpa only [Circuit.rElems,List.length_ofFn] using b.isLt)]
      simp only [Circuit.rElems,List.getElem?_ofFn,dite_eq_left b.isLt]
    | succ a =>
      simp only [Circuit.vecElems,List.ofFn_succ,List.flatMap_cons,Fin.val_succ]
      rw [List.getElem?_append_right (by simp only [Circuit.rElems,List.length_ofFn]; omega)]
      simp only [Circuit.rElems,List.length_ofFn,show 64*(a.val+1)+b.val-64=64*a.val+b.val by omega]
      exact ih _ a

private theorem window_coeff (u : FramedStateHash.Running) (a : Fin 17) (b : Fin 64) :
    let t := 64*a.val+b.val
    window u (t/12) ⟨t%12,Nat.mod_lt _ (by decide)⟩ = (u.cm a).coeff b := by
  intro t
  simp only [window,padded,List.getD_eq_getElem?_getD,List.getElem?_take,List.getElem?_drop]
  rw [ite_eq_left (Nat.mod_lt t (by decide : 0 < 12)),Nat.div_add_mod]
  simp only [Circuit.laneAccElems,List.append_assoc]
  rw [List.getElem?_append_left (by rw [commitment_words_length]; dsimp only [t]; have := a.isLt; have := b.isLt; omega),
    get_commitment_word]
  rfl

def commitmentOffset (l r : History) (a : Fin 17) (b : Fin 64) : F :=
  let t := 64*a.val+b.val
  prefixOffset l r (t/12) ⟨t%12,Nat.mod_lt _ (by decide)⟩

theorem joined_coefficients (p : Equiv.Perm B) (u v : FramedStateHash.Running) (l r c : History)
    (x y : B × B) (left : (digest u).trace p = l ++ x::c) (right : (digest v).trace p = r ++ y::c)
    (size : l.length = r.length) (early : l.length ≤ 90) (a : Fin 17) (b : Fin 64) :
    (u.cm a).coeff b - (v.cm a).coeff b = commitmentOffset (l++[x]) (r++[y]) a b := by
  let t := 64*a.val+b.val
  have eq := congrFun (joined_offset p u v l r c x y left right size early (t/12)) ⟨t%12,Nat.mod_lt _ (by decide)⟩
  change window u (t/12) _ - window v (t/12) _ = _ at eq
  rw [←window_coeff u a b,←window_coeff v a b]
  exact eq

def shift (left right : History) (a : Fin 17) : RqC Q 64 :=
  RqC.ofFn (commitmentOffset left right a)

theorem claimed_commitment (p : Equiv.Perm B) (u v : FramedStateHash.Running) (l r c : History)
    (x y : B × B) (left : (digest u).trace p = l ++ x::c) (right : (digest v).trace p = r ++ y::c)
    (size : l.length = r.length) (early : l.length ≤ 90) :
    u.cm = v.cm + shift (l++[x]) (r++[y]) := by
  funext a
  apply RqC.ext_coeff
  intro b
  have off := joined_coefficients p u v l r c x y left right size early a b
  change (u.cm a).coeff b = (RqC.ofFn (fun i => (v.cm a).coeff i + (shift (l++[x]) (r++[y]) a).coeff i)).coeff b
  simp only [shift,RqC.coeff_ofFn]
  exact (sub_eq_iff_eq_add.mp off).trans (add_comm ..)

open Protocols.IVC HistoryFoldCollision CheckpointAdaptiveRow
attribute [local instance] Circuit.fact_nonSquare_v1

structure PrefixPair where
  left : History
  right : History
  x : B × B
  y : B × B
  aligned : left.length = right.length
  early : left.length ≤ 90

def PrefixPair.follows (pair : PrefixPair) (p : Equiv.Perm B) (u v : FramedStateHash.Running) : Prop :=
  ∃ common, (digest u).trace p = pair.left ++ pair.x :: common ∧ (digest v).trace p = pair.right ++ pair.y :: common

def PrefixPair.incoming (pair : PrefixPair) (a : Fin 17) : RqC Q 64 :=
  RqC.ofFn fun b =>
    let t := 64*a.val+b.val
    prefixRate (pair.right ++ [pair.y]) (t/12) ⟨t%12,Nat.mod_lt _ (by decide)⟩

theorem PrefixPair.incoming_coeff (pair : PrefixPair) (p : Equiv.Perm B) (u v : FramedStateHash.Running)
    (paths : pair.follows p u v) (a : Fin 17) (b : Fin 64)
    (inside : (64*a.val+b.val)/12 ≤ pair.right.length) :
    (v.cm a).coeff b = (pair.incoming a).coeff b := by
  obtain ⟨tail,_,hr⟩ := paths
  have tr : (digest v).trace p = (pair.right ++ [pair.y]) ++ tail := by simpa using hr
  have early := pair.early
  rw [pair.aligned] at early
  rw [←window_coeff v a b]
  simp only [PrefixPair.incoming,RqC.coeff_ofFn]
  exact congrFun (inside_window p v _ _ tr _ (by simpa using Nat.lt_succ_of_le inside)
    (by simp; omega)) _

theorem PrefixPair.last_commitment (pair : PrefixPair) (p : Equiv.Perm B) (u v : FramedStateHash.Running)
    (paths : pair.follows p u v) (last : pair.right.length = 90) : v.cm = pair.incoming := by
  funext a
  apply RqC.ext_coeff
  intro b
  apply pair.incoming_coeff p u v paths
  rw [last]
  have := a.isLt
  have := b.isLt
  omega

def PrefixPair.offset (pair : PrefixPair) := shift (pair.left ++ [pair.x]) (pair.right ++ [pair.y])

theorem checked_shift (pair : PrefixPair) (k : KeyInput) (bs : List Bool) (f : FoldClaim k.lane.types)
    (p : Equiv.Perm B) (allowance : ℕ) (v : FramedStateHash.Running)
    (parse : CheckpointTargetCheck.read k.seed bs = some ⟨k,f⟩)
    (hit : (CheckpointSetupFold.bytesCheck k.seed allowance bs).run p = true)
    (paths : pair.follows p f.folded v) : opens k (v.cm + pair.offset) 16384 f.witness := by
  obtain ⟨c,l,r⟩ := paths
  have shifted := claimed_commitment p f.folded v pair.left pair.right c pair.x pair.y l r pair.aligned pair.early
  have ok := CheckpointJoinedRow.checked_opening k.seed bs k f p allowance parse hit
  have rel := (laneDecide_iff k.lane.lay k.lane.idx k.lane.bits k.lane.dk.cs k.lane.key
    (v1LaneGamma (f.folds+1)) f.folded f.witness).mp ok
  have bound : v1LaneGamma (f.folds+1) ≤ 16384 := by
    unfold v1LaneGamma
    rw [Params.v1_bounds.2.2.2.1]; omega
  change laneDecide k.lane.lay k.lane.idx k.lane.bits k.lane.dk.cs k.lane.key _ f.folded f.witness = true at ok
  simp only [laneDecide,withTab,Bool.and_eq_true,decide_eq_true_eq] at ok
  exact ⟨ok.1.1.trans shifted,rel.2.1.trans bound⟩

theorem computed_opening_iff (pair : PrefixPair) (k : KeyInput) (bs : List Bool)
    (f : FoldClaim k.lane.types) (p : Equiv.Perm B) (allowance : ℕ)
    (v : FramedStateHash.Running)
    (parse : CheckpointTargetCheck.read k.seed bs = some ⟨k,f⟩)
    (hit : (CheckpointSetupFold.bytesCheck k.seed allowance bs).run p = true)
    (path : pair.follows p f.folded v) :
    (k.app.relation (List.ofFn k.seed)).running (f.folds+1) v f.witness ↔
      pair.offset = 0 ∧ CheckpointInnerPrefix.rowSum k v f.witness = v.e := by
  have shifted := (checked_shift pair k bs f p allowance v parse hit path).1
  have opened := CheckpointJoinedRow.checked_opening k.seed bs k f p allowance parse hit
  change laneDecide _ _ _ _ _ _ f.folded f.witness = true at opened
  change laneDecide _ _ _ _ _ _ v f.witness = true ↔ _
  simp only [laneDecide,withTab,Bool.and_eq_true,decide_eq_true_eq] at opened ⊢
  constructor
  · rintro ⟨⟨cm,row⟩,_⟩
    exact ⟨add_left_cancel (a := v.cm) (shifted.symm.trans (cm.trans (add_zero _).symm)),row⟩
  · rintro ⟨zero,row⟩
    rw [zero,add_zero] at shifted
    exact ⟨⟨shifted,row⟩,opened.2⟩

def PrefixPair.inPreset (pair : PrefixPair) (h : History) : Prop :=
  (∀ e ∈ pair.left ++ [pair.x], e ∈ h) ∧ (∀ e ∈ pair.right ++ [pair.y], e ∈ h) ∧
  pair.x ≠ pair.y ∧ pair.x.2.2 = pair.y.2.2

private theorem PrefixPair.disjoint_prefix (pair : PrefixPair) (p : Equiv.Perm B) (u v : FramedStateHash.Running)
    (paths : pair.follows p u v) (distinct : pair.x ≠ pair.y) (n : ℕ) (inside : pair.left.length < n) :
    ((digest u).trace p).take n ≠ ((digest v).trace p).take n := by
  obtain ⟨tail,L,R⟩ := paths
  intro eq
  have pos := congrArg (fun xs : History => xs[pair.left.length]?) eq
  simp only [List.getElem?_take,ite_eq_left inside] at pos
  rw [L,List.getElem?_append_right (le_refl _),Nat.sub_self,pair.aligned,R,
    List.getElem?_append_right (le_refl _),Nat.sub_self] at pos
  exact distinct (Option.some.inj pos)

theorem equal_cm_join_challenges (h : History) (ref p : Equiv.Perm B) (ok : RoK.Agrees ref h)
    (k : KeyInput) (f : FoldClaim k.lane.types) (pair : PrefixPair) (v : FramedStateHash.Running)
    (cm : f.folded.cm = v.cm)
    (out : evalWithAnswerFn (answers p) (CheckpointSetupFold.compute k f) = some v)
    (preset : pair.inPreset h) (paths : pair.follows p f.folded v) :
    pair.right.length = 90 ∧ v.cm = pair.incoming ∧
    (List.ofFn f.folded.r).take 2 ≠ (List.ofFn v.r).take 2 ∧
    (List.ofFn v.r).take 2 ∈ earlyCatalogue h ref := by
  have different := pair.disjoint_prefix p f.folded v paths preset.2.2.1
  have last : pair.left.length = 90 := by
    have short := pair.early
    by_contra ne
    exact different 90 (by omega) (same_cm_prefix p _ _ cm)
  have right := pair.aligned.symm.trans last
  refine ⟨right,pair.last_commitment p _ _ paths right,fun pts =>
    different 91 (by omega) (same_cm_challenges_prefix p _ _ cm pts),?_⟩
  obtain ⟨tail,_,R⟩ := paths
  have idx : 89 < pair.right.length := by omega
  have early : EarlyPair h v p := by
    refine ⟨pair.right[89],preset.2.1 _ (List.mem_append_left _ (List.getElem_mem ..)),pair.y,
      preset.2.1 _ (by simp),?_,?_⟩
    · rw [R,List.getElem?_append_left idx,List.getElem?_eq_getElem idx]
    · rw [R,←right,List.getElem?_append_right (le_refl _),Nat.sub_self]; rfl
  rw [computed_r k f p v out]
  exact early_catalogue_hit h ref p ok k f v out early

theorem eligible_join_challenges (h : History) (ref p : Equiv.Perm B) (ok : RoK.Agrees ref h)
    (k : KeyInput) (saved : CheckpointSavedOpening.Saved k) (pair : PrefixPair) (v : FramedStateHash.Running)
    (source : saved.1.Extracted (k.app.relation (List.ofFn k.seed)) (.inl saved.2))
    (eligible : CheckpointParentGate.openingEligible k (CheckpointSavedSite.submission k saved))
    (out : evalWithAnswerFn (answers p) (CheckpointSetupFold.compute k (CheckpointTargetCollision.ofSaved k saved)) = some v)
    (preset : pair.inPreset h) (paths : pair.follows p (CheckpointTargetCollision.ofSaved k saved).folded v) :
    pair.right.length = 90 ∧ v.cm = pair.incoming ∧
    (List.ofFn (CheckpointTargetCollision.ofSaved k saved).folded.r).take 2 ≠ (List.ofFn v.r).take 2 ∧
    (List.ofFn v.r).take 2 ∈ earlyCatalogue h ref :=
  equal_cm_join_challenges h ref p ok k _ pair v
    (CheckpointSavedCommitment.eligible_commitment k saved p v source eligible out) out preset paths

theorem checked_preset_opening (h : History) (k : KeyInput) (bs : List Bool) (f : FoldClaim k.lane.types)
    (p : Equiv.Perm B) (allowance : ℕ) (v : FramedStateHash.Running)
    (parse : CheckpointTargetCheck.read k.seed bs = some ⟨k,f⟩)
    (hit : (CheckpointSetupFold.bytesCheck k.seed allowance bs).run p = true)
    (join : CheckpointDigestProjection.JoinedDigests h p f.folded v) :
    ∃ pair : PrefixPair, pair.inPreset h ∧ pair.follows p f.folded v ∧ opens k (v.cm + pair.offset) 16384 f.witness := by
  obtain ⟨l,r,x,y,c,L,R,size,ne,cap,lm,rm,early⟩ := join
  let pair : PrefixPair := ⟨l,r,x,y,size,early⟩
  have paths : pair.follows p f.folded v := ⟨c,L,R⟩
  exact ⟨pair,⟨lm,rm,ne,cap⟩,paths,checked_shift pair k bs f p allowance v parse hit paths⟩

open Kind14History
theorem replay_opening (k : KeyInput) (pair : PrefixPair) (p q : Equiv.Perm B) (left right : List Bool)
    (f g : FoldClaim k.lane.types) (v w : FramedStateHash.Running) (allowance : ℕ)
    (readL : CheckpointTargetCheck.read k.seed left = some ⟨k,f⟩)
    (readR : CheckpointTargetCheck.read k.seed right = some ⟨k,g⟩)
    (hitL : (CheckpointSetupFold.bytesCheck k.seed allowance left).run p = true)
    (hitR : (CheckpointSetupFold.bytesCheck k.seed allowance right).run q = true)
    (pathL : pair.follows p f.folded v) (pathR : pair.follows q g.folded w) (cm : v.cm = w.cm) :
    f.witness = g.witness ∨ keySolutionWins 17 (2^19) Params.v1.chainMSIS (List.ofFn k.seed)
      (differenceBytes k (some f.witness) (some g.witness)) := by
  have first := checked_shift pair k left f p allowance v readL hitL pathL
  have second := checked_shift pair k right g q allowance w readR hitR pathR
  rw [←cm] at second
  by_cases eq : f.witness = g.witness
  · exact .inl eq
  · exact .inr (different k _ 16384 (by decide) _ _ first second eq)

theorem zero_replay (k : KeyInput) (pair : PrefixPair) (p q : Equiv.Perm B) (left right : List Bool)
    (f g : FoldClaim k.lane.types) (v w : FramedStateHash.Running) (allowance : ℕ)
    (readL : CheckpointTargetCheck.read k.seed left = some ⟨k,f⟩)
    (readR : CheckpointTargetCheck.read k.seed right = some ⟨k,g⟩)
    (hitL : (CheckpointSetupFold.bytesCheck k.seed allowance left).run p = true)
    (hitR : (CheckpointSetupFold.bytesCheck k.seed allowance right).run q = true)
    (pathL : pair.follows p f.folded v) (pathR : pair.follows q g.folded w) (outL : evalWithAnswerFn (answers p) (CheckpointSetupFold.compute k f) = some v)
    (outR : evalWithAnswerFn (answers q) (CheckpointSetupFold.compute k g) = some w)
    (zeroL : f.fresh.1 = 0) (zeroR : g.fresh.1 = 0) (source : f.running.cm = g.running.cm) :
    f.witness = g.witness ∨ keySolutionWins 17 (2^19) Params.v1.chainMSIS (List.ofFn k.seed)
      (differenceBytes k (some f.witness) (some g.witness)) := by
  have cm := (CheckpointSavedCommitment.zero_fresh k f p v zeroL outL).trans
    (source.trans (CheckpointSavedCommitment.zero_fresh k g q w zeroR outR).symm)
  exact replay_opening k pair p q left right f g v w allowance readL readR hitL hitR pathL pathR cm

end ProtogaLattice.Exec.IVC.CheckpointJoinOffset
