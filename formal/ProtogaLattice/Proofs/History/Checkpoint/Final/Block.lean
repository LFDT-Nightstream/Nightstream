import ProtogaLattice.Proofs.History.Checkpoint.Address.Permutation

/-! # The two final fold challenges share one permutation output -/

namespace ProtogaLattice.Exec.IVC.CheckpointFinalBlock
open AdaptiveFoldGame HistoryFoldCollision CheckpointPermutation
local notation "Q" => Params.v1Modulus
abbrev F := Fin Q
abbrev Words := Fin 5 → F

def alphaWords (output : Block) : Words :=
  fun i => output.1 ⟨i.val, by change _ < 12; omega⟩
def finalWords (output : Block) : Words :=
  fun i => output.1 ⟨5 + i.val, by change _ < 12; omega⟩

def pair (st : Duplex.State Q) : RoK.BlockComp F 12 4 (List F × List F) := do
  let (alpha,next) ← RoK.Duplex.squeeze {st with squeezePos := Fin.last 12} 5
  let (last,_) ← RoK.Duplex.squeeze next 5
  return (alpha,last)

def atPos (b : Block) (i : Fin 13) : Duplex.State Q := ⟨b,0,i⟩

theorem unit_read (b : Block) (i : Fin 13) (h : i.val < 12) :
    RoK.Duplex.squeezeOne (atPos b i) =
      pure (b.1 ⟨i.val,h⟩,atPos b ⟨i.val+1,by omega⟩) := by
  have hn : i ≠ Fin.last 12 := by intro eq; subst i; contradiction
  simp [atPos,RoK.Duplex.squeezeOne,hn,RoK.Duplex.readAt,h]

theorem bindPure {α β : Type} (v : α) (f : α → RoK.BlockComp F 12 4 β) :
    ((pure v : RoK.BlockComp F 12 4 _) >>= f) = f v := rfl

theorem mapPure {α β : Type} (v : α) (f : α → β) :
    (f <$> (pure v : RoK.BlockComp F 12 4 α)) = pure (f v) := rfl

theorem slice (b : Block) (i : Fin 13) (n : ℕ) (h : i.val+n ≤ 12) :
    RoK.Duplex.squeeze (atPos b i) n =
      pure (List.ofFn (fun j : Fin n => b.1 ⟨i.val+j.val,by change _ < 12; omega⟩),atPos b ⟨i.val+n,by omega⟩) := by
  induction n generalizing i with
  | zero => simp [RoK.Duplex.squeeze]
  | succ n ih =>
    rw [RoK.Duplex.squeeze,unit_read b i (by omega),bindPure]
    dsimp only
    rw [ih _ (by change i.val+1+n ≤ 12; omega),mapPure,List.ofFn_succ]
    simp [Nat.add_left_comm,Nat.add_comm]

theorem one_call (st : Duplex.State Q) :
    pair st = (fun b => (List.ofFn (alphaWords b),List.ofFn (finalWords b))) <$> RoK.OracleComp.ask st.block := by
  let start := {st with squeezePos := Fin.last 12}
  have first : RoK.Duplex.squeezeOne start =
      (fun b : Block => (b.1 0,atPos b 1)) <$> RoK.OracleComp.ask st.block := rfl
  have firstFive : RoK.Duplex.squeeze start 5 = RoK.OracleComp.query st.block
      (fun b : Block => pure (List.ofFn (alphaWords b),atPos b 5)) := by
    rw [RoK.Duplex.squeeze,first]
    apply congrArg (RoK.OracleComp.query st.block)
    funext b
    change ((fun p => (b.1 0 :: p.1,p.2)) <$> RoK.Duplex.squeeze (atPos b 1) 4) = _
    rw [slice b 1 4 (by decide),mapPure]
    rfl
  change (RoK.Duplex.squeeze start 5 >>= _) = _
  rw [firstFive]
  apply congrArg (RoK.OracleComp.query st.block)
  funext b
  change (RoK.Duplex.squeeze (atPos b 5) 5 >>= fun p => pure (List.ofFn (alphaWords b),p.1)) = _
  rw [slice b 5 5 (by decide),bindPure]
  rfl

open HistoryAddressPrefixes
variable (P : Block → Block) (tag : F × F) (pre : Transcript) (payload : List UInt8)
def absorbed := Duplex.run ⟨P⟩ tag (pre ++ [absorb "fold/F" payload])
def input := (absorbed P tag pre payload).1.block

theorem requests :
    let alpha := pre ++ [absorb "fold/F" payload,squeeze "fold/alpha" kindC 1]
    let final := alpha ++ [LaneFinalFork.request]
    let out := P (input P tag pre payload)
    (∀ n, Duplex.oracle ⟨P⟩ tag alpha n = (Duplex.bytesOfElems (List.ofFn (alphaWords out))).take n) ∧
    (∀ n, Duplex.oracle ⟨P⟩ tag final n = (Duplex.bytesOfElems (List.ofFn (finalWords out))).take n) := by
  intro alpha final out
  let st := (absorbed P tag pre payload).1
  have full : st.squeezePos = Fin.last 12 := by
    simp [st,absorbed,Duplex.run,List.foldl_append,Duplex.step,Duplex.opOf,absorb,RoK.Duplex.step,RoK.Duplex.absorb]
    rfl
  have state : {st with squeezePos := Fin.last 12} = st := by
    rw [← full]
  have take := congrArg (fun comp => RoK.OracleComp.run comp P) (one_call st)
  simp only [pair,state,RoK.OracleComp.bind_eq,RoK.OracleComp.run_bind,RoK.OracleComp.run_map,RoK.OracleComp.run_ask] at take
  have endOp (prev : Transcript) (o : Op) :
      Duplex.run ⟨P⟩ tag (prev ++ [o]) = Duplex.step ⟨P⟩ (Duplex.run ⟨P⟩ tag prev) o := by
    simp [Duplex.run,List.foldl_append]
  have before : alpha = (pre ++ [absorb "fold/F" payload]) ++ [squeeze "fold/alpha" kindC 1] := by simp [alpha,List.append_assoc]
  have words := (by decide +kernel : Duplex.requested (kindC :: wordBytes 4 1) = 5)
  have runAlpha : Duplex.run ⟨P⟩ tag alpha =
      let v := (RoK.Duplex.squeeze st 5).run P
      (v.2,v.1) := by
    rw [before,endOp]
    simp [Duplex.step,Duplex.opOf,squeeze,RoK.Duplex.step,words,st,absorbed]
  have runFinal : (Duplex.run ⟨P⟩ tag final).2 =
      ((RoK.Duplex.squeeze ((RoK.Duplex.squeeze st 5).run P).2 5).run P).1 := by
    change (Duplex.run _ _ (alpha ++ [LaneFinalFork.request])).2 = _
    rw [endOp,runAlpha]
    simp [Duplex.step,Duplex.opOf,LaneFinalFork.request,RoK.Duplex.step,words]
  constructor
  · intro n; rw [Duplex.oracle,runAlpha]
    exact congrArg (fun xs => (Duplex.bytesOfElems xs).take n) (congrArg Prod.fst take)
  · intro n; rw [Duplex.oracle,runFinal]
    exact congrArg (fun xs => (Duplex.bytesOfElems xs).take n) (congrArg Prod.snd take)

open HistoryAdaptiveFork.ChosenFile (File)
variable (a : Application) (seed : List UInt8) (f : File a seed)
noncomputable def alphaAddress := LaneFinalFork.before (a.lane seed).xof (fileStatement a seed f) f.proof
noncomputable def beforeF := (alphaAddress a seed f).dropLast.dropLast

theorem address :
    alphaAddress a seed f = beforeF a seed f ++ [absorb "fold/F" (RqC.encodeVec f.proof.F),squeeze "fold/alpha" kindC 1] := by
  simp [alphaAddress,beforeF,LaneFinalFork.before,Transcript.absorb,Transcript.squeeze,absorb,squeeze,List.append_assoc]

theorem file_replies :
    let alpha := alphaAddress a seed f
    let last := HistoryAdaptiveFork.checkpoint a seed f
    let pp := CheckpointPermutation.tag a seed
    let out := P (input P pp (beforeF a seed f) (RqC.encodeVec f.proof.F))
    (∀ n, Duplex.oracle ⟨P⟩ pp alpha n = (Duplex.bytesOfElems (List.ofFn (alphaWords out))).take n) ∧
    (∀ n, Duplex.oracle ⟨P⟩ pp last n = (Duplex.bytesOfElems (List.ofFn (finalWords out))).take n) := by
  intro alpha last pp out
  change (∀ n, Duplex.oracle ⟨P⟩ pp alpha n = _) ∧ (∀ n, Duplex.oracle ⟨P⟩ pp (alpha ++ [LaneFinalFork.request]) n = _)
  simpa only [alpha,address a seed f] using requests P pp (beforeF a seed f) (RqC.encodeVec f.proof.F)



theorem file_challenges :
    let pp := CheckpointPermutation.tag a seed
    let H := Duplex.oracle ⟨P⟩ pp
    let ch := laneChallenges (LaneReplyFork.withOracle (a.lane seed).xof H) (fileStatement a seed f) f.proof
    let out := P (input P pp (beforeF a seed f) (RqC.encodeVec f.proof.F))
    ch.αF = CheckpointFinalEntry.decode (alphaWords out) ∧
      ch.c = CheckpointFinalEntry.decode (finalWords out) := by
  intro pp H ch out
  let X := (a.lane seed).xof
  let Y := LaneReplyFork.withOracle X H
  let st := fileStatement a seed f
  have addr : LaneFinalFork.before Y st f.proof = alphaAddress a seed f := by
    apply List.append_cancel_right (bs := [LaneFinalFork.request])
    change LaneFinalFork.before Y st f.proof ++ _ = LaneFinalFork.before X st f.proof ++ _
    rw [CheckpointObserved.final_ops,CheckpointObserved.final_ops]
    rfl
  have decode (w : Words) :
      sampleChallenge Q 64 ((Duplex.bytesOfElems (List.ofFn w)).take 40) = CheckpointFinalEntry.decode w := by
    rw [List.take_of_length_le (by simp [Circuit.length_bytesOfElems])]
    exact sampleChallenge_elems (by decide) _
  obtain ⟨alpha, last⟩ := file_replies P a seed f
  constructor
  · change sampleChallenge Q 64 (Y.toFS.oracle (LaneFinalFork.before Y st f.proof) 40) = _
    rw [addr, show Y.toFS.oracle = H from LaneReplyFork.withOracle_reads _ _]
    exact (congrArg (sampleChallenge Q 64) (alpha 40)).trans (decode _)
  · rw [show ch.c = _ from CheckpointFinalEntry.value a seed H f]
    exact (congrArg (sampleChallenge Q 64) (last 40)).trans (decode _)

theorem replay_trace {T V α : Type*} (C : RoK.OracleComp T V α) (old new : T → V)
    (agrees : ∀ e ∈ C.trace old, new e.1 = e.2) :
    C.run new = C.run old ∧ C.trace new = C.trace old := by
  induction C with
  | pure _ => exact ⟨rfl, rfl⟩
  | query t next ih =>
    have head := agrees (t, old t) List.mem_cons_self
    have tail := ih (old t) (fun e he => agrees e (List.mem_cons_of_mem _ he))
    simp only [RoK.OracleComp.run, RoK.OracleComp.trace]
    rw [show new t = old t from head, tail.1, tail.2]
    exact ⟨rfl, rfl⟩

def absorbProgram (tag : F × F) (pre : Transcript) (payload : List UInt8) :=
  RoK.Duplex.run (r := Duplex.rate) (Duplex.rootOf tag)
    ((pre ++ [absorb "fold/F" payload]).map Duplex.opOf)

theorem replay_absorb (new : Block → Block)
    (agrees : ∀ e ∈ (absorbProgram tag pre payload).trace P, new e.1 = e.2) :
    absorbed new tag pre payload = absorbed P tag pre payload ∧
      (absorbProgram tag pre payload).trace new = (absorbProgram tag pre payload).trace P := by
  simpa only [absorbed, Duplex.run_eq, absorbProgram] using replay_trace (absorbProgram tag pre payload) P new agrees

theorem replay_input (new : Block → Block)
    (agrees : ∀ e ∈ (absorbProgram tag pre payload).trace P, new e.1 = e.2) :
    input new tag pre payload = input P tag pre payload :=
  congrArg (fun result => result.1.block) (replay_absorb P tag pre payload new agrees).1

def withFinal (b : Block) (y : Words) : Block :=
  (fun i => if h : 5 ≤ i.val ∧ i.val < 10 then y ⟨i.val - 5, by omega⟩ else b.1 i, b.2)

theorem withFinal_alpha (b : Block) (y : Words) : alphaWords (withFinal b y) = alphaWords b := by
  funext i
  simp [alphaWords,withFinal,show ¬5 ≤ i.val by omega]

theorem withFinal_words (b : Block) (y : Words) : finalWords (withFinal b y) = y := by
  funext i
  simp [finalWords,withFinal,show 5 + i.val < 10 by omega]

theorem withFinal_outside (b : Block) (y : Words) :
    (withFinal b y).2 = b.2 ∧ ∀ i : Fin 12, (i.val < 5 ∨ 10 ≤ i.val) → (withFinal b y).1 i = b.1 i := by
  refine ⟨rfl,fun i h => ?_⟩
  simp [withFinal,show ¬(5 ≤ i.val ∧ i.val < 10) by omega]

noncomputable def retryPerm (p : Equiv.Perm Block) (x : Block) (y : Words) : Equiv.Perm Block :=
  p.trans (Equiv.swap (p x) (withFinal (p x) y))

theorem retry_output (p : Equiv.Perm Block) (x : Block) (y : Words) :
    retryPerm p x y x = withFinal (p x) y := by simp [retryPerm]

theorem retry_agrees (p : Equiv.Perm Block) (x : Block) (y : Words) (h : List (Block × Block))
    (agrees : RoK.Agrees p h) (fresh : x ∉ h.map Prod.fst)
    (free : withFinal (p x) y ∉ h.map Prod.snd) : RoK.Agrees (retryPerm p x y) h := by
  intro e he
  have dx : p e.1 ≠ p x := fun eq => fresh (List.mem_map.mpr ⟨e,he,p.injective eq⟩)
  have dy : p e.1 ≠ withFinal (p x) y := fun eq => free (List.mem_map.mpr ⟨e,he,(agrees e he).symm.trans eq⟩)
  simpa only [retryPerm,Equiv.trans_apply,Equiv.swap_apply_of_ne_of_ne dx dy] using agrees e he

theorem blocked_count {T B : Type} [Fintype T] [DecidableEq B] (f : T → B)
    (inj : Function.Injective f) (ys : List B) :
    (Finset.univ.filter (fun y : T => f y ∈ ys)).card ≤ ys.length := by
  refine le_trans (b := ys.toFinset.card) ?_ ys.toFinset_card_le
  exact Finset.card_le_card_of_injOn f (fun _ hy => List.mem_toFinset.mpr (Finset.mem_filter.mp hy).2)
    inj.injOn

theorem blocked_words (b : Block) (h : List (Block × Block)) :
    (Finset.univ.filter (fun y : Words => withFinal b y ∈ h.map Prod.snd)).card ≤ h.length := by
  have inj : Function.Injective (withFinal b) := fun y z eq => by
    simpa only [withFinal_words] using congrArg finalWords eq
  simpa only [List.length_map] using blocked_count (withFinal b) inj (h.map Prod.snd)

open Finset Fintype
open scoped BigOperators

theorem retry_excluded (b : Block) (h : List (Block × Block)) :
    (𝔼 y : Words, if withFinal b y ∈ h.map Prod.snd ∨
      CheckpointFinalEntry.decode y = CheckpointFinalEntry.decode (finalWords b) then (1:ℝ) else 0) ≤
      h.length / (Q : ℝ)^5 + (1+1/2^171)/5^64 := by
  let used := fun y : Words => withFinal b y ∈ h.map Prod.snd
  let same := fun y : Words => CheckpointFinalEntry.decode y = CheckpointFinalEntry.decode (finalWords b)
  have bad : (𝔼 y : Words, if used y then (1:ℝ) else 0) ≤ h.length / (Q : ℝ)^5 := by
    rw [Fintype.expect_eq_sum_div_card,Finset.sum_boole]
    simp only [Fintype.card_fun,Fintype.card_fin,Nat.cast_pow]
    exact div_le_div_of_nonneg_right (by exact_mod_cast blocked_words b h) (by positivity)
  calc
    _ ≤ (𝔼 y : Words, ((if used y then (1:ℝ) else 0) + (if same y then 1 else 0))) := by
      apply expect_le_expect
      intro y _
      change (if used y ∨ same y then (1:ℝ) else 0) ≤ _
      by_cases u : used y <;> by_cases k : same y <;> simp [u,k]
    _ ≤ _ := by
      rw [expect_add_distrib]
      exact add_le_add bad (CheckpointFinalEntry.atom (finalWords b))

theorem retry_completions (p : Equiv.Perm Block) (x : Block) (h : List (Block × Block))
    (agrees : RoK.Agrees p h) (fresh : x ∉ h.map Prod.fst) (y : Words) :
    let b := withFinal (p x) y
    (Finset.univ.filter (fun s : Equiv.Perm Block => RoK.Agrees s ((x,b)::h))).card =
      if b ∈ h.map Prod.snd then 0 else (Fintype.card Block - ((RoK.dom h).card + 1)).factorial := by
  intro b
  split
  next busy =>
    rw [Finset.card_eq_zero,Finset.filter_eq_empty_iff]
    intro s _ both
    obtain ⟨e,he,hy⟩ := List.mem_map.mp busy
    obtain ⟨hx,rest⟩ := RoK.agrees_cons.mp both
    exact fresh (List.mem_map.mpr ⟨e,he,s.injective ((rest e he).trans (hy.trans hx.symm))⟩)
  next free =>
    have ok : RoK.Agrees (retryPerm p x y) ((x,b)::h) :=
      RoK.agrees_cons.mpr ⟨retry_output p x y,retry_agrees p x y h agrees fresh free⟩
    rw [RoK.card_agrees ok]
    exact congrArg (fun k => (Fintype.card Block - k).factorial)
      (RoK.card_dom_reveal_of_fresh (t := Sum.inl x) (u := b) fresh ok)

variable {α : Type} (p : Equiv.Perm Block) (A : RoK.OracleComp Block Block α)

noncomputable def finalInput := input p (CheckpointPermutation.tag a seed) (beforeF a seed f) (RqC.encodeVec f.proof.F)

noncomputable def prefixLog :=
  A.trace p ++ (absorbProgram (CheckpointPermutation.tag a seed) (beforeF a seed f) (RqC.encodeVec f.proof.F)).trace p

theorem replay_file (y : Words)
    (fresh : finalInput a seed f p ∉ (prefixLog a seed f p A).map Prod.fst)
    (free : withFinal (p (finalInput a seed f p)) y ∉ (prefixLog a seed f p A).map Prod.snd) :
    let pp := CheckpointPermutation.tag a seed
    let q := retryPerm p (finalInput a seed f p) y
    A.run q = A.run p ∧ A.trace q = A.trace p ∧
    (∀ n, Duplex.oracle ⟨q⟩ pp (alphaAddress a seed f) n = Duplex.oracle ⟨p⟩ pp (alphaAddress a seed f) n) ∧
    (∀ n, Duplex.oracle ⟨q⟩ pp (HistoryAdaptiveFork.checkpoint a seed f) n =
      (Duplex.bytesOfElems (List.ofFn y)).take n) := by
  intro pp q
  have old : RoK.Agrees p (prefixLog a seed f p A) := by
    intro e he
    rcases List.mem_append.mp he with h | h <;> exact (RoK.OracleComp.eq_of_mem_trace h).symm
  have ok := retry_agrees p _ y _ old fresh free
  have prv := replay_trace A p q (fun e he => ok e (List.mem_append_left _ he))
  have same := replay_input p pp (beforeF a seed f) (RqC.encodeVec f.proof.F) q
    (fun e he => ok e (List.mem_append_right _ he))
  have post := file_replies q a seed f
  have orig := file_replies p a seed f
  have block : q (input q pp (beforeF a seed f) (RqC.encodeVec f.proof.F)) =
      withFinal (p (finalInput a seed f p)) y := by
    rw [same]
    exact retry_output p _ y
  refine ⟨prv.1,prv.2,fun n => ?_,fun n => ?_⟩
  · rw [post.1 n,orig.1 n,block,withFinal_alpha]
    rfl
  · rw [post.2 n,block,withFinal_words]

end ProtogaLattice.Exec.IVC.CheckpointFinalBlock
