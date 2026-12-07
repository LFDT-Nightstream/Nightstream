import ProtogaLattice.Proofs.History.Checkpoint.Replay.Round.Accumulator
import ProtogaLattice.Implementation.IVC.Verifier.Key.Digest.Chunks
import ProtogaLattice.Implementation.Compression.Transcript.Ops

/-! # Consecutive physical queries of the verifier-computed accumulator digest -/

namespace ProtogaLattice.Exec.IVC.CheckpointDigestPreset
open CheckpointPermutation LaneCost KeyDigestChunks KeyDigestRate
open RoK.OracleComp
local notation "F" => Fin Params.v1Modulus
attribute [local irreducible] Params.v1Modulus
private def absorbFrom (s : St) (xs : List F) := xs.foldlM RoK.Duplex.absorbOne s
private theorem prefixState (p : CheckpointPermutation.Block → CheckpointPermutation.Block)
    (b : CheckpointPermutation.Block) (r : Rate) (n : ℕ) (hn : n ≤ 12) :
    let prog := absorbFrom (fresh b) (takeRate r n hn)
    prog.trace p = [] ∧ prog.run p = atPos b r ⟨n,by omega⟩ := by
  induction n with
  | zero => simp [absorbFrom,takeRate,fresh,atPos]; exact ⟨rfl,rfl⟩
  | succ n ih =>
    have split : takeRate r (n+1) hn = takeRate r n (by omega) ++ [r ⟨n,by omega⟩] := by
      unfold takeRate; rw [List.ofFn_succ',List.concat_eq_append]; rfl
    let i : Fin 12 := ⟨n,by omega⟩
    have ne : i.castSucc ≠ Fin.last 12 := by intro eq; have := congrArg Fin.val eq; simp at this; omega
    have val := add_one b r i
    unfold Circuit.absorbV at val
    split at val
    · contradiction
    · have prev := ih (by omega)
      dsimp only [absorbFrom] at prev ⊢
      rw [split,CheckpointBlockCoverage.fold_trace,prev.1,prev.2]
      simp only [run_foldlM,List.foldl_append] at *
      rw [prev.2]
      change (RoK.Duplex.absorbOne (atPos b r i.castSucc) (r i) >>= fun a => Pure.pure a).trace p = [] ∧
        (RoK.Duplex.absorbOne (atPos b r i.castSucc) (r i)).run p = _
      have small : (atPos b r i.castSucc).absorbPos ≠ Fin.last 12 := ne
      rw [RoK.Duplex.absorbOne,ite_eq_right small]
      exact ⟨rfl,val⟩

private def finishAt (st : St) (xs : List F) :=
  (RoK.Duplex.absorb st xs).bind fun s => Prod.fst <$> RoK.Duplex.squeeze s 4

private theorem appendTrace (p : Equiv.Perm CheckpointPermutation.Block) (st : St) (xs ys : List F) :
    (finishAt st (xs ++ ys)).trace p = (absorbFrom st xs).trace p ++
      (finishAt ((absorbFrom st xs).run p) ys).trace p := by
  simp only [finishAt,absorbFrom,RoK.Duplex.absorb,trace_bind,trace_map,run_map,
    CheckpointBlockCoverage.fold_trace,run_foldlM,List.foldl_append,List.append_assoc]

private theorem restartTrace (p : Equiv.Perm CheckpointPermutation.Block) (b : CheckpointPermutation.Block)
    (y : F) (ys : List F) :
    (finishAt ⟨b,12,12⟩ (y::ys)).trace p = (b,p b) :: (finishAt (fresh (p b)) (y::ys)).trace p := by
  simp only [finishAt,RoK.Duplex.absorb,List.foldlM_cons,trace_map,trace_bind,run_map,run_bind,bind_eq,
    RoK.Duplex.absorbOne,fresh]
  rfl

private theorem chunkTrace (p : Equiv.Perm CheckpointPermutation.Block) (b : CheckpointPermutation.Block)
    (xs : List F) (long : 12 < xs.length) :
    let block := sumBlock (padded (xs.take 12),b)
    (finishAt (fresh b) xs).trace p = (block,p block) :: (finishAt (fresh (p block)) (xs.drop 12)).trace p := by
  let pre := xs.take 12
  let tail := xs.drop 12
  have len : pre.length = 12 := by simp [pre]; omega
  have part := prefixState p b (padded pre) pre.length len.le
  rw [take_padded pre len.le] at part
  have full : atPos b (padded pre) ⟨pre.length,by omega⟩ = ⟨sumBlock (padded pre,b),12,12⟩ := by
    simp [atPos,sumBlock,len]
  rw [full] at part
  have decomp := appendTrace p (fresh b) pre tail
  rw [List.take_append_drop,part.1,part.2,List.nil_append] at decomp
  have nonempty : tail ≠ [] := by intro eq; have := congrArg List.length eq; simp [tail] at this; omega
  obtain ⟨y,ys,eq⟩ := List.exists_cons_of_ne_nil nonempty
  apply decomp.trans
  change (finishAt _ tail).trace p = _ :: (finishAt _ tail).trace p
  rw [eq,restartTrace]


private theorem trace_size (p : Equiv.Perm CheckpointPermutation.Block) (b : CheckpointPermutation.Block)
    (n : ℕ) (xs : List F) (len : xs.length = 12*n + 10) :
    ((finishAt (fresh b) xs).trace p).length = n+1 := by
  induction n generalizing b xs with
  | zero =>
    have small : xs.length ≤ 12 := by omega
    have part := prefixState p b (padded xs) xs.length small
    rw [take_padded xs small] at part
    dsimp only [absorbFrom] at part
    simp only [finishAt,RoK.Duplex.absorb,trace_bind,trace_map,run_map]
    rw [part.1,part.2]
    rfl
  | succ n ih =>
    rw [chunkTrace p b xs (by omega),List.length_cons,ih _ _ (by simp; omega)]

open CheckpointTargetCheck AdaptiveFoldGame in
theorem digest_size (p : Equiv.Perm CheckpointPermutation.Block) (u : FramedStateHash.Running) :
    ((digest u).trace p).length = 165 :=
  trace_size p (0,Duplex.rootOf HashDomain.accumulator.tag) 164 _ (acc_words u)

local notation "B" => CheckpointPermutation.Block

open AdaptiveFoldGame CheckpointTargetCheck
def commitmentInput (u : FramedStateHash.Running) : B :=
  (padded ((Circuit.vecElems u.cm).take 12),Duplex.rootOf HashDomain.accumulator.tag)

theorem digest_head (p : Equiv.Perm B) (u : FramedStateHash.Running) :
    ((digest u).trace p).head? = some (commitmentInput u,p (commitmentInput u)) := by
  let xs := Circuit.laneAccElems 2 u
  let root := Duplex.rootOf HashDomain.accumulator.tag
  change ((finishAt (fresh (0,root)) xs).trace p).head? = _
  rw [chunkTrace p (0,root) xs (by dsimp only [xs]; rw [acc_words]; decide)]
  have pre : xs.take 12 = (Circuit.vecElems u.cm).take 12 := by
    simp only [xs,Circuit.laneAccElems,List.append_assoc]
    rw [List.take_append_of_le_length (by rw [CheckpointRoundOrder.commitment_words_length]; decide)]
  simp [pre,commitmentInput,sumBlock,root]

private theorem shortTrace (p : Equiv.Perm B) (b : B) (xs : List F) (small : xs.length ≤ 12) :
    let block := sumBlock (padded xs,b)
    (finishAt (fresh b) xs).trace p = [(block,p block)] := by
  have part := prefixState p b (padded xs) xs.length small
  rw [take_padded xs small] at part
  dsimp only [absorbFrom] at part
  simp only [finishAt,RoK.Duplex.absorb,trace_bind,trace_map,run_map]
  rw [part.1,part.2]
  have full : (atPos b (padded xs) ⟨xs.length,by omega⟩).block = sumBlock (padded xs,b) := by
    refine Prod.ext ?_ rfl
    funext i
    by_cases h : i.val < xs.length
    · simp [atPos,sumBlock,h]
    · simp [atPos,sumBlock,padded,List.getD_eq_getElem?_getD,h]
  rw [full]
  rfl

private theorem recover (b : B) (xs ys : List F) (len : xs.length = ys.length) (small : xs.length ≤ 12)
    (same : sumBlock (padded xs,b) = sumBlock (padded ys,b)) : xs = ys := by
  apply List.ext_getElem len
  intro i hi hy
  have eq := congrArg (fun (a : B) => a.1 ⟨i,by change i < 12; omega⟩) same
  change b.1 _ + xs.getD i 0 = b.1 _ + ys.getD i 0 at eq
  simpa only [List.getD_eq_getElem _ _ hy,List.getD_eq_getElem _ _ hi] using add_left_cancel eq

private theorem trace_inj (p : Equiv.Perm B) (n : ℕ) (b : B) (xs ys : List F)
    (len : xs.length = 12*n+10) (same : xs.length = ys.length)
    (eq : (finishAt (fresh b) xs).trace p = (finishAt (fresh b) ys).trace p) : xs = ys := by
  induction n generalizing b xs ys with
  | zero =>
    rw [shortTrace p b xs (by omega),shortTrace p b ys (by omega)] at eq
    exact recover b xs ys same (by omega) (Prod.mk.inj (List.cons.inj eq).1).1
  | succ n ih =>
    rw [chunkTrace p b xs (by omega),chunkTrace p b ys (by omega)] at eq
    obtain ⟨hd,tl⟩ := List.cons.inj eq
    have blocks := (Prod.mk.inj hd).1
    rw [blocks] at tl
    have rest := ih _ _ _ (by simp; omega) (by simp [same]) tl
    have pre := recover b (xs.take 12) (ys.take 12) (by simp [same]) (by simp) blocks
    simpa only [List.take_append_drop] using congrArg₂ (fun a b => a ++ b) pre rest

private theorem after_index (p : Equiv.Perm B) (j n : ℕ) (b c : B) (xs ys : List F)
    (len : xs.length = 12*(j+1+n)+10) (same : xs.length = ys.length)
    (eq : ((finishAt (fresh b) xs).trace p).drop j = ((finishAt (fresh c) ys).trace p).drop j) :
    xs.drop (12*(j+1)) = ys.drop (12*(j+1)) := by
  induction j generalizing b c xs ys with
  | zero =>
    rw [chunkTrace p b xs (by omega),chunkTrace p c ys (by omega)] at eq
    obtain ⟨hd,tl⟩ := List.cons.inj eq
    rw [(Prod.mk.inj hd).2] at tl
    exact trace_inj p n _ _ _ (by simp; omega) (by simp [same]) tl
  | succ j ih =>
    rw [chunkTrace p b xs (by omega),chunkTrace p c ys (by omega)] at eq
    have rest := ih _ _ (xs.drop 12) (ys.drop 12) (by simp; omega) (by simp [same]) eq
    simpa only [List.drop_drop,show 12 + 12*(j+1) = 12*(j+1+1) by omega] using rest

open AdaptiveFoldGame CheckpointTargetCheck in
theorem words_after_join (p : Equiv.Perm B) (u v : FramedStateHash.Running) (j : ℕ) (early : j ≤ 90)
    (eq : ((digest u).trace p).drop (j+1) = ((digest v).trace p).drop (j+1)) :
    (Circuit.laneAccElems 2 u).drop (12*(j+2)) = (Circuit.laneAccElems 2 v).drop (12*(j+2)) :=
  after_index p (j+1) (162-j) (0,Duplex.rootOf HashDomain.accumulator.tag) (0,Duplex.rootOf HashDomain.accumulator.tag)
    _ _ (by rw [acc_words]; omega) ((acc_words u).trans (acc_words v).symm) eq

open AdaptiveFoldGame CheckpointTargetCheck in
theorem suffix_words (p : Equiv.Perm B) (u v : FramedStateHash.Running)
    (eq : ((digest u).trace p).drop 91 = ((digest v).trace p).drop 91) :
    (Circuit.laneAccElems 2 u).drop 1104 = (Circuit.laneAccElems 2 v).drop 1104 :=
  after_index p 91 72 (0,Duplex.rootOf HashDomain.accumulator.tag) (0,Duplex.rootOf HashDomain.accumulator.tag)
    _ _ (acc_words u) ((acc_words u).trans (acc_words v).symm) eq

private theorem same_prefix (p : Equiv.Perm B) (b : B) (j : ℕ) (xs ys : List F)
    (long : 12*j < xs.length) (len : xs.length = ys.length)
    (same : xs.take (12*j) = ys.take (12*j)) :
    ((finishAt (fresh b) xs).trace p).take j = ((finishAt (fresh b) ys).trace p).take j := by
  induction j generalizing b xs ys with
  | zero => simp
  | succ j ih =>
    rw [chunkTrace p b xs (by omega),chunkTrace p b ys (by omega)]
    have first := congrArg (List.take 12) same
    simp only [List.take_take,Nat.min_eq_left (by omega : 12 ≤ 12*(j+1))] at first
    simp only [List.take_succ_cons,first,List.cons.injEq,true_and]
    apply ih
    · simp; omega
    · simp [len]
    · have tail := congrArg (List.drop 12) same
      simpa only [List.drop_take,show 12*(j+1)-12 = 12*j by omega] using tail

open AdaptiveFoldGame CheckpointTargetCheck in
theorem same_cm_prefix (p : Equiv.Perm B) (u v : FramedStateHash.Running) (cm : u.cm = v.cm) :
    ((digest u).trace p).take 90 = ((digest v).trace p).take 90 := by
  apply same_prefix p (0,Duplex.rootOf HashDomain.accumulator.tag) 90 (Circuit.laneAccElems 2 u) (Circuit.laneAccElems 2 v)
  · rw [acc_words]; decide
  · rw [acc_words,acc_words]
  · simp only [Circuit.laneAccElems,List.append_assoc]
    rw [List.take_append_of_le_length (by rw [CheckpointRoundOrder.commitment_words_length]; decide : 12*90 ≤ (Circuit.vecElems u.cm).length),
      List.take_append_of_le_length (by rw [CheckpointRoundOrder.commitment_words_length]; decide : 12*90 ≤ (Circuit.vecElems v.cm).length),cm]

open AdaptiveFoldGame CheckpointTargetCheck in
theorem equal_of_trace (p : Equiv.Perm B) (u v : FramedStateHash.Running)
    (eq : (digest u).trace p = (digest v).trace p) : u = v := by
  apply Circuit.laneAccElems_injective
  exact trace_inj p 164 (0,Duplex.rootOf HashDomain.accumulator.tag) _ _ (acc_words u)
    ((acc_words u).trans (acc_words v).symm) eq

private def delta (previous next : B) : List F := List.ofFn (next.1 - previous.1)

private theorem adjacent (p : Equiv.Perm B) (j : ℕ) (b : B) (xs : List F) (x y : B × B)
    (long : 12*(j+2) < xs.length)
    (first : ((finishAt (fresh b) xs).trace p)[j]? = some x)
    (second : ((finishAt (fresh b) xs).trace p)[j+1]? = some y) :
    delta x.2 y.1 = (xs.drop (12*(j+1))).take 12 := by
  induction j generalizing b xs with
  | zero =>
    let tail := xs.drop 12
    have tailLong : 12 < tail.length := by simp [tail]; omega
    let a := sumBlock (padded (xs.take 12),b)
    rw [chunkTrace p b xs (by omega)] at first second
    have xeq : (a,p a) = x := Option.some.inj first
    change ((finishAt (fresh (p a)) tail).trace p)[0]? = some y at second
    rw [chunkTrace p _ tail tailLong] at second
    have yeq : (sumBlock (padded (tail.take 12),p a),_) = y := Option.some.inj second
    rw [← xeq,← yeq]
    change List.ofFn (fun i => ((p a).1 i + padded (tail.take 12) i) - (p a).1 i) = tail.take 12
    simp only [add_sub_cancel_left]
    have len : (tail.take 12).length = 12 := by simp; omega
    apply List.ext_getElem
    · simpa only [List.length_ofFn] using len.symm
    · intro i _ hi; simp only [List.getElem_ofFn,padded,List.getD_eq_getElem _ _ hi]
  | succ j ih =>
    rw [chunkTrace p b xs (by omega)] at first second
    simp only [List.getElem?_cons_succ] at first second
    have rest := ih _ (xs.drop 12) (by simp; omega) first second
    simpa only [List.drop_drop,show 12 + 12*(j+1) = 12*(j+1+1) by omega] using rest

open CheckpointRoundOrder CheckpointTargetCheck AdaptiveFoldGame Protocols.IVC
open CheckpointPresetReturn Kind14History RoK Finset
open scoped BigOperators Classical
local notation "Q" => Params.v1Modulus

def window (w : FramedStateHash.Running) (i : ℕ) : Rate :=
  padded (((Circuit.laneAccElems 2 w).drop (12*i)).take 12)

attribute [local irreducible] digest in
theorem window_zero (p : Equiv.Perm B) (u : FramedStateHash.Running) (x : B × B)
    (first : ((digest u).trace p)[0]? = some x) : window u 0 = x.1.1 := by
  have head := digest_head p u
  rw [List.head?_eq_getElem?] at head
  cases head.symm.trans first
  simp only [window,Nat.mul_zero,List.drop_zero,commitmentInput,Circuit.laneAccElems,List.append_assoc]
  rw [List.take_append_of_le_length (by rw [commitment_words_length]; decide)]

theorem window_step (p : Equiv.Perm B) (u : FramedStateHash.Running) (j : ℕ) (early : j ≤ 90) (x y : B × B)
    (first : ((digest u).trace p)[j]? = some x) (second : ((digest u).trace p)[j+1]? = some y) :
    window u (j+1) = y.1.1 - x.2.1 := by
  have vals := adjacent p j (0,Duplex.rootOf HashDomain.accumulator.tag) (Circuit.laneAccElems 2 u) x y
    (by rw [acc_words]; omega) first second
  unfold window
  rw [←vals]
  funext i
  simp only [delta,padded,List.getD_eq_getElem?_getD,List.getElem?_ofFn,dite_eq_left i.isLt,Option.getD_some]

def PresetPair (h : History) (u : FramedStateHash.Running) (p : Equiv.Perm B) : Prop :=
  ∃ x ∈ h, ∃ y ∈ h, ((digest u).trace p)[90]? = some x ∧ ((digest u).trace p)[91]? = some y

def EarlyPair (h : History) (v : FramedStateHash.Running) (p : Equiv.Perm B) : Prop :=
  ∃ x ∈ h, ∃ y ∈ h, ((digest v).trace p)[89]? = some x ∧ ((digest v).trace p)[90]? = some y

private theorem first_two_words (v : FramedStateHash.Running) :
    ((Circuit.laneAccElems 2 v).drop 1088).take 4 = ((List.ofFn v.r).take 2).flatMap Circuit.eElems := by
  have cm : (Circuit.vecElems v.cm).length = 1088 := commitment_words_length _
  unfold Circuit.laneAccElems
  simp only [List.append_assoc]
  rw [← cm,List.drop_append_length]
  rfl

theorem same_cm_challenges_prefix (p : Equiv.Perm B) (u v : FramedStateHash.Running)
    (cm : u.cm = v.cm) (points : (List.ofFn u.r).take 2 = (List.ofFn v.r).take 2) :
    ((digest u).trace p).take 91 = ((digest v).trace p).take 91 := by
  apply same_prefix p (0,Duplex.rootOf HashDomain.accumulator.tag) 91 (Circuit.laneAccElems 2 u) (Circuit.laneAccElems 2 v)
  · rw [acc_words]; decide
  · rw [acc_words,acc_words]
  · have head (w : FramedStateHash.Running) : (Circuit.laneAccElems 2 w).take 1088 = Circuit.vecElems w.cm := by
      simp only [Circuit.laneAccElems,List.append_assoc]
      have len : (Circuit.vecElems w.cm).length = 1088 := commitment_words_length _
      rw [←len,List.take_left]
    have split (w : FramedStateHash.Running) : (Circuit.laneAccElems 2 w).take (12*91) =
        Circuit.vecElems w.cm ++ ((List.ofFn w.r).take 2).flatMap Circuit.eElems := by
      rw [←head,←first_two_words]
      simpa only [List.take_take,List.drop_take,Nat.min_eq_left (by decide : 1088 ≤ 12*91),show 12*91-1088 = 4 by decide] using (List.take_append_drop 1088 ((Circuit.laneAccElems 2 w).take (12*91))).symm
    rw [split,split,cm,points]

noncomputable def earlyCatalogue (h : History) (ref : Equiv.Perm B) :=
  (((dom h) ×ˢ (dom h)).image fun xy =>
    (Lane.CompressedTranscript.extensionValues ((delta (ref xy.1) xy.2).drop 8)).getD []).filter fun xs => xs.length = 2

theorem early_catalogue_hit (h : History) (ref p : Equiv.Perm B) (ok : Agrees ref h)
    (k : KeyInput) (f : FoldClaim k.lane.types) (v : FramedStateHash.Running)
    (returned : evalWithAnswerFn (answers p) (CheckpointSetupFold.compute k f) = some v) (hit : EarlyPair h v p) :
    ((List.ofFn (verifierRho k f p)).take 2) ∈ earlyCatalogue h ref := by
  obtain ⟨x,hx,y,hy,first,second⟩ := hit
  let init : B := (0,Duplex.rootOf HashDomain.accumulator.tag)
  have w := adjacent p 89 init (Circuit.laneAccElems 2 v) x y (by rw [acc_words]; decide) first second
  have words := congrArg (List.drop 8) w
  rw [List.drop_take,List.drop_drop] at words
  change _ = ((Circuit.laneAccElems 2 v).drop 1088).take 4 at words
  rw [first_two_words,computed_r k f p v returned] at words
  have decoded := (Lane.CompressedTranscript.extensionValues_iff _ _).mpr words
  exact mem_filter.mpr ⟨mem_image.mpr ⟨(x.1,y.1),mem_product.mpr
    ⟨List.mem_toFinset.mpr (List.mem_map.mpr ⟨x,hx,rfl⟩),List.mem_toFinset.mpr (List.mem_map.mpr ⟨y,hy,rfl⟩)⟩,
    by simp only [ok x hx,decoded,Option.getD_some]⟩,by simp⟩

private noncomputable def catalogue (h : History) (ref : Equiv.Perm B) :=
  (((dom h) ×ˢ (dom h)).image fun xy =>
    (Lane.CompressedTranscript.extensionValues (delta (ref xy.1) xy.2)).getD []).filter fun xs => xs.length = 6

private theorem in_catalogue (h : History) (ref p : Equiv.Perm B) (ok : Agrees ref h)
    (k : KeyInput) (f : FoldClaim k.lane.types) (u : FramedStateHash.Running)
    (returned : evalWithAnswerFn (answers p) (CheckpointSetupFold.compute k f) = some u)
    (hit : PresetPair h u p) : six k f p ∈ catalogue h ref := by
  obtain ⟨x,hx,y,hy,first,second⟩ := hit
  let init : B := (0,Duplex.rootOf HashDomain.accumulator.tag)
  have words := adjacent p 90 init (Circuit.laneAccElems 2 u) x y (by rw [acc_words]; decide) first second
  change delta x.2 y.1 = ((Circuit.laneAccElems 2 u).drop 1092).take 12 at words
  rw [computed_slice k f p u returned] at words
  have decoded := (Lane.CompressedTranscript.extensionValues_iff _ _).mpr words
  exact mem_filter.mpr ⟨mem_image.mpr ⟨(x.1,y.1),mem_product.mpr
    ⟨List.mem_toFinset.mpr (List.mem_map.mpr ⟨x,hx,rfl⟩),List.mem_toFinset.mpr (List.mem_map.mpr ⟨y,hy,rfl⟩)⟩,
    by simp only [ok x hx,decoded,Option.getD_some]⟩,six_length ..⟩

open CheckpointSetupProjection CheckpointChainOrigin PermQuery
def RecordedPair {α : Type} (h : History) (z : Seed) (A : RoK.OracleComp (PermQuery B) B α)
    (p : Equiv.Perm B) : Prop :=
  ∃ a : Application, let k : KeyInput := ⟨z,a⟩
    (∀ e ∈ (Kind14RetryProgram.keyWords k).trace p, e ∈ known h (A.trace (answer p))) ∧
    ∃ f : FoldClaim k.lane.types,
      (∀ e ∈ foldTrace k f (roundSuffix k f) p, e ∈ known h (A.trace (answer p))) ∧
      ∃ u, evalWithAnswerFn (answers p) (CheckpointSetupFold.compute k f) = some u ∧ PresetPair h u p

theorem rate {α : Type} (h : History) (ref : Equiv.Perm B) (consistent : Agrees ref h)
    (A : Seed → RoK.OracleComp (PermQuery B) B α) (n : ℕ) (budget : ∀ z, (A z).QueryBound n)
    (room : (dom h).card + n < Q^16) :
    let P := (dom h).card
    let M := Fintype.card B
    (𝔼 z : Seed, (#{p : Equiv.Perm B | Agrees p h ∧ RecordedPair h z (A z) p} : ℚ) /
      #{p : Equiv.Perm B | Agrees p h}) ≤ (P : ℚ)/2^256 +
      (permEscapeSum (fun k => (2*k+1+Q^2)*Q^12) M P n + permEscapeSum (fun _ => P*Q^12) M P n) +
      (P^2 : ℕ) * ((n.choose 6 : ℚ) * ((Q^14 : ℕ) / ((Q^16-P-n : ℕ) : ℚ))^6) := by
  have bound := target_rate h ref consistent A n budget (catalogue h ref) (fun _ hx => (mem_filter.mp hx).2) room
  have card : #(catalogue h ref) ≤ #(dom h)^2 := by
    unfold catalogue
    exact (card_filter_le ..).trans (card_image_le.trans (by rw [card_product,pow_two]))
  dsimp only
  refine (le_trans ?_ bound).trans (add_le_add_right (mul_le_mul_of_nonneg_right (by exact_mod_cast card) (by positivity)) _)
  apply expect_le_expect
  intro z _
  apply div_le_div_of_nonneg_right _ (Nat.cast_nonneg _)
  apply Nat.cast_le.mpr
  apply card_le_card
  intro p hp
  obtain ⟨agree,a,setup,f,logged,u,returned,pair⟩ := (mem_filter.mp hp).2
  exact mem_filter.mpr ⟨mem_univ _,agree,a,setup,f,logged,in_catalogue h ref p consistent _ f u returned pair⟩

end ProtogaLattice.Exec.IVC.CheckpointDigestPreset
