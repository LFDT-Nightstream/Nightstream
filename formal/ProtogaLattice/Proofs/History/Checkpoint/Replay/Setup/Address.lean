import ProtogaLattice.Proofs.History.Checkpoint.Replay.Targets.Fold
import ProtogaLattice.Proofs.History.Checkpoint.Output.SeedBinding

/-! # The seed-bearing first permutation query in the public-parameter hash -/

namespace ProtogaLattice.Exec.IVC.CheckpointSetupAddress
open Math LaneCost AdaptiveFoldGame Kind14History CheckpointPermutation
local notation "q" => Params.v1Modulus
local notation "F" => Fin q

private def loaded (root : Fin 4 → F) (xs : List F) : RoK.DState F 12 4 :=
  ⟨(fun i => xs[i.val]?.getD 0,root),⟨min xs.length 12,by omega⟩,Fin.last 12⟩

private theorem start (root : Fin 4 → F) : RoK.Duplex.init (r := 12) root = loaded root [] := by
  rfl

private theorem append_word (root : Fin 4 → F) (xs : List F) (x : F) (room : xs.length < 12) :
    RoK.Duplex.absorbOne (loaded root xs) x = pure (loaded root (xs ++ [x])) := by
  have hpos : (loaded root xs).absorbPos ≠ Fin.last 12 := by
    intro eq
    have := congrArg Fin.val eq
    simp [loaded,min_eq_left room.le] at this
    omega
  simp only [RoK.Duplex.absorbOne,ite_eq_right hpos]
  congr 1
  unfold RoK.Duplex.addAt loaded
  simp only [min_eq_left room.le,dite_eq_left room,List.length_append,List.length_singleton]
  congr 2
  · funext i
    by_cases hi : i.val = xs.length
    · have eq : i = ⟨xs.length,room⟩ := Fin.ext hi
      subst i
      simp [Function.update_self]
    · have ne : i ≠ ⟨xs.length,room⟩ := fun eq => hi (congrArg Fin.val eq)
      rw [Function.update_of_ne ne]
      by_cases small : i.val < xs.length
      · simp [List.getElem?_append,small]
      · have lt : xs.length < i.val := by omega
        have missing : [x][i.val-xs.length]? = none := List.getElem?_eq_none (by simp; omega)
        simp [List.getElem?_append,small,missing]
  · omega

private theorem consume (root : Fin 4 → F) (used xs tail : List F) (fits : used.length + xs.length ≤ 12) :
    (xs ++ tail).foldlM RoK.Duplex.absorbOne (loaded root used) =
      tail.foldlM RoK.Duplex.absorbOne (loaded root (used ++ xs)) := by
  induction xs generalizing used with
  | nil => simp
  | cons x xs ih =>
    simp only [List.length_cons] at fits
    rw [List.cons_append,List.foldlM_cons,append_word root used x (by omega)]
    change ((xs ++ tail).foldlM _ _) = _
    simpa [List.append_assoc] using ih (used ++ [x]) (by simp; omega)

private theorem small (root : Fin 4 → F) (used xs : List F) (room : used.length + xs.length ≤ 12) :
    RoK.Duplex.absorb (loaded root used) xs = pure (loaded root (used ++ xs)) := by
  have h := consume root used xs [] room
  simp only [List.append_nil,List.foldlM_nil] at h
  simp only [RoK.Duplex.absorb,h]
  rfl

private theorem statement_block (root : Fin 4 → F) (pp index acc cmHead : List F)
    (w : F) (rest : List F) (more : List (RoK.SpongeOp F)) (p : Block → Block)
    (npp : pp.length = 4) (ni : index.length = 1) (na : acc.length = 4) (np : cmHead.length = 3) :
    let start := (loaded root (((pp ++ index) ++ acc) ++ cmHead)).block
    ((RoK.Duplex.run (r := 12) root (.absorb pp :: .absorb index :: .absorb acc ::
       .absorb (cmHead ++ w :: rest) :: more)).trace p).head? = some (start,p start) := by
  intro b
  have pm {α β : Type} (f : α → β) (a : α) : f <$> (pure a : RoK.OracleComp Block Block α) = pure (f a) := rfl
  have pb {α β : Type} (a : α) (f : α → RoK.OracleComp Block Block β) : (pure a >>= f) = f a := rfl
  unfold RoK.Duplex.run
  simp only [List.foldlM_cons,RoK.Duplex.step,start]
  rw [small root [] pp (by simp [npp])]
  simp only [List.nil_append,pm,pb]
  rw [small root pp index (by simp [npp,ni])]
  simp only [pm,pb]
  rw [small root (pp++index) acc (by simp [npp,ni,na])]
  simp only [pm,pb]
  unfold RoK.Duplex.absorb
  rw [consume root ((pp++index)++acc) cmHead _ (by simp [npp,ni,na,np])]
  have full : (loaded root (((pp ++ index) ++ acc) ++ cmHead)).absorbPos = Fin.last 12 :=
    Fin.ext (by simp [loaded,npp,ni,na,np])
  rw [List.foldlM_cons,RoK.Duplex.absorbOne,ite_eq_left full]
  rfl

open Circuit CheckpointTargetTrace

attribute [local instance] fact_nonSquare_v1

def runningWords (site : Block) : List F := List.ofFn fun i : Fin 4 => site.1 ⟨5+i.val,by change 5+i.val < 12; omega⟩

theorem physical_first_fields {w : ℕ} (st : LaneStatement q 2 64 17 6 19 4 3 1 w)
    (pp : Fin 4 → F) (hash : List F) (hashLength : hash.length = 4) (root : Fin 4 → F) (p : Block → Block) (rest : Transcript) :
    let statement := {st with pp := Duplex.bytesOfElems (List.ofFn pp)}
    let tr := laneStatementTranscript (fun _ => Duplex.bytesOfElems hash) statement ++ rest
    ∃ site : Block, ((RoK.Duplex.run (r := 12) root (tr.map Duplex.opOf)).trace p).head? = some (site,p site) ∧
      fourWords site = List.ofFn pp ∧ runningWords site = hash := by
  intro statement tr
  let idx : List F := Duplex.elemsOfBytes (wordBytes 8 st.index)
  let cm : List F := Duplex.elemsOfBytes (RqC.encodeVec st.fresh)
  have ni : idx.length = 1 := by simp [idx,Duplex.elemsOfBytes,length_wordBytes]
  have nc : cm.length = 1088 := by simp [cm,Duplex.elemsOfBytes,RqC.length_encodeVec]
  have frame : ∃ more : List (RoK.SpongeOp F), tr.map Duplex.opOf =
      .absorb (List.ofFn pp) :: .absorb idx :: .absorb hash :: .absorb cm :: more := by
    by_cases width : w = 0 <;>
      simp [tr,statement,laneStatementTranscript,laneStatementAbsorbs,width,Transcript.absorb,
        Duplex.opOf,elemsOfBytes_bytesOfElems (by decide : q ≤ 2^64),idx,cm]
  obtain ⟨more,frame⟩ := frame
  have h₃ : 3 < cm.length := by omega
  have split : cm = cm.take 3 ++ cm[3] :: cm.drop 4 := by
    rw [List.getElem_cons_drop h₃,List.take_append_drop]
  let words := ((List.ofFn pp ++ idx) ++ hash) ++ cm.take 3
  refine ⟨(loaded root words).block,?_,?_⟩
  · rw [frame]
    nth_rw 1 [split]
    exact statement_block _ _ _ _ _ _ _ _ _ (List.length_ofFn ..) ni hashLength (by simp [nc])
  · refine ⟨rfl,?_⟩
    apply List.ext_getElem
    · simp [runningWords,hashLength]
    · intro i hi hj
      have small : i < 4 := by simpa [hashLength] using hj
      simp only [runningWords,List.getElem_ofFn,loaded,words,List.getElem?_append,List.length_append,List.length_ofFn,ni,hashLength]
      simp [show 5+i < 4+1+4 by omega,show ¬5+i < 4+1 by omega,hj]

theorem physical_first {w : ℕ} (st : LaneStatement q 2 64 17 6 19 4 3 1 w)
    (pp : Fin 4 → F) (hash : List F) (hashLength : hash.length = 4) (root : Fin 4 → F) (p : Block → Block) (rest : Transcript) :
    let statement := {st with pp := Duplex.bytesOfElems (List.ofFn pp)}
    let tr := laneStatementTranscript (fun _ => Duplex.bytesOfElems hash) statement ++ rest
    ∃ site : Block, ((RoK.Duplex.run (r := 12) root (tr.map Duplex.opOf)).trace p).head? = some (site,p site) ∧
      fourWords site = List.ofFn pp := by
  obtain ⟨site,first,words,_⟩ := physical_first_fields st pp hash hashLength root p rest
  exact ⟨site,first,words⟩

private theorem first (root : Fin 4 → F) (xs : List F) (full : xs.length = 12) (next : F) (rest : List F)
    (p : Block → Block) :
    let b := (loaded root xs).block
    ((RoK.Duplex.hash (r := 12) root (xs ++ next :: rest) 4).trace p).head? = some (b,p b) := by
  intro b
  unfold RoK.Duplex.hash RoK.Duplex.absorb
  rw [start,consume root [] xs _ (by simp [full]),List.nil_append]
  have atEnd : (loaded root xs).absorbPos = Fin.last 12 := Fin.ext (by simp [loaded,full])
  rw [List.foldlM_cons,RoK.Duplex.absorbOne,ite_eq_left atEnd]
  rfl

private def header (k : KeyInput) :=
  (KeyDigestInput.setup k ++ [2^25,2^k.app.logCols]).map (Fin.ofNat q)

private theorem width (k : KeyInput) : (header k).length = 12 := by
  simp [header,KeyDigestInput.setup,seedWords]

def address (k : KeyInput) : Block :=
  (loaded (Duplex.rootOf (KeyDigestInput.tag k)) (header k)).block

theorem first_query (k : KeyInput) (p : Block → Block) :
    ((Kind14RetryProgram.keyWords k).trace p).head? = some (address k,p (address k)) := by
  let suffix := (ccsWords k.lane.dk.cs).drop 3 ++ k.lane.layWords
  have frame : (KeyDigestInput.words k).map (Fin.ofNat q) = header k ++ (Fin.ofNat q 4 :: suffix.map (Fin.ofNat q)) := by
    simp only [KeyDigestInput.words,header,suffix,ccsWords,List.map_append,List.append_assoc,
      List.cons_append,List.nil_append,List.drop_succ_cons,List.drop_zero,List.map_cons,List.map_nil]
  rw [Kind14RetryProgram.keyWords,RoK.OracleComp.trace_map,frame]
  exact first _ _ (width k) _ _ p

private theorem header_eq {k l : KeyInput} (eq : address k = address l) : header k = header l := by
  apply List.ext_getElem
  · rw [width,width]
  · intro i hi hj
    have pos : i < 12 := width k ▸ hi
    have words := congrArg (fun b : Block => b.1 ⟨i,pos⟩) eq
    change (header k)[i]?.getD 0 = (header l)[i]?.getD 0 at words
    simpa only [List.getElem?_eq_getElem hi,List.getElem?_eq_getElem hj,Option.getD_some] using words

theorem seed_eq {k l : KeyInput} (eq : address k = address l) : k.seed = l.seed := by
  have h := header_eq eq
  simp only [header,KeyDigestInput.setup,List.map_append,List.append_assoc] at h
  have same := (List.append_inj h (by simp [seedWords])).1
  have raw := map_ofNat_injective (fun x hx => (seedWords_lt _ x hx).trans_le (by decide : 2^32 ≤ q))
    (fun x hx => (seedWords_lt _ x hx).trans_le (by decide : 2^32 ≤ q)) same
  exact List.ofFn_injective (seedWords_injective (List.length_ofFn ..) (List.length_ofFn ..) raw)

attribute [local irreducible] address Params.v1Modulus

open scoped Classical in
private theorem choices_card {A B C : Type} [Fintype A] [Nonempty C] (f : A → B → C)
    (unique : ∀ a b c d, f a b = f c d → a = c) (preset : Finset C) :
    (Finset.univ.filter fun a => ∃ b, f a b ∈ preset).card ≤ preset.card := by
  classical
  let hit (a : A) := ∃ b, f a b ∈ preset
  let pick (a : A) := if h : hit a then f a h.choose else Classical.ofNonempty
  apply Finset.card_le_card_of_injOn pick
  · intro a ha
    have yes : hit a := (Finset.mem_filter.mp ha).2
    change pick a ∈ preset
    simpa only [pick,dite_eq_left yes] using yes.choose_spec
  · intro a ha b hb eq
    have yes : hit a := (Finset.mem_filter.mp ha).2
    have yes' : hit b := (Finset.mem_filter.mp hb).2
    simp only [pick,dite_eq_left yes,dite_eq_left yes'] at eq
    exact unique _ _ _ _ eq

open scoped Classical in
theorem preset_hits (preset : Finset Block) :
    ((Finset.univ.filter fun z : Seed => ∃ a : Application, address ⟨z,a⟩ ∈ preset).card : ℚ) /
      Fintype.card Seed ≤ (preset.card : ℚ) / 2^256 := by
  classical
  have count := choices_card (fun (z : Seed) (a : Application) => address ⟨z,a⟩)
    (fun z a w b eq => seed_eq (k := ⟨z,a⟩) (l := ⟨w,b⟩) eq) preset
  rw [show Fintype.card Seed = 2^256 from SeededKernelCoverage.seedCount,Nat.cast_pow,Nat.cast_ofNat]
  exact div_le_div_of_nonneg_right (by exact_mod_cast count) (by positivity)

open scoped Classical in
def hits (preset : Finset Block) (world : KeyInput → Block → Block) (z : Seed) : Prop :=
  ∃ a : Application, let k : KeyInput := ⟨z,a⟩
    (((Kind14RetryProgram.keyWords k).trace (world k)).head?).any (fun e => decide (e.1 ∈ preset)) = true

open scoped Classical in
theorem first_hit_bound (preset : Finset Block) (world : KeyInput → Block → Block) :
    ((Finset.univ.filter (hits preset world)).card : ℚ) / Fintype.card Seed ≤ (preset.card : ℚ) / 2^256 := by
  have law (k : KeyInput) : (((Kind14RetryProgram.keyWords k).trace (world k)).head?).any
      (fun e => decide (e.1 ∈ preset)) = true ↔ address k ∈ preset := by
    rw [first_query]
    change decide (address k ∈ preset) = true ↔ address k ∈ preset
    simp
  have same : hits preset world = fun z => ∃ a : Application, address ⟨z,a⟩ ∈ preset := by
    funext z
    exact propext (exists_congr fun a => law ⟨z,a⟩)
  rw [same]
  exact preset_hits preset

end ProtogaLattice.Exec.IVC.CheckpointSetupAddress
