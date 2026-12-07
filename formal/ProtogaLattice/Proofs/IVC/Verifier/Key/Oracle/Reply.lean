import ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.RawMachine
import ProtogaLattice.Implementation.Machines.Security.Oracle.Keys.KeyOracleSimulator

/-! # Constructing programmed DR-011 replies from serialized words and coefficients -/

namespace ProtogaLattice.Exec.IVC.LaneCost.KeyOracleReply

open IdealDR011

abbrev Block := List UInt8

def fill (blocks replacements : List Block) : List Block :=
  match blocks, replacements with
  | [], _ => []
  | bs, [] => bs
  | b :: bs, v :: vs =>
    if wordValue b < Params.v1Modulus then v :: fill bs vs else b :: fill bs (v :: vs)

def response (blocks replacements : List Block) : List UInt8 :=
  if replacements.length ≤ (blocks.filter (fun b => wordValue b < Params.v1Modulus)).length then
    (fill blocks replacements).flatten
  else blocks.flatten

private theorem fill_map {α : Type} (raw emit : α → Block) (xs : List α) (vs : List Block)
    (slots : List α) (eqn : xs.filter (fun i => wordValue (raw i) < Params.v1Modulus) = slots)
    (enough : vs.length ≤ slots.length)
    (agreement : ∀ j (h : j < vs.length), emit slots[j] = vs[j])
    (retains : ∀ i ∈ xs, (∀ j (h : j < vs.length), slots[j] ≠ i) → emit i = raw i)
    (unique : xs.Nodup) : fill (xs.map raw) vs = xs.map emit := by
  induction xs generalizing slots vs with
  | nil => rfl
  | cons x xs ih =>
    cases vs with
    | nil =>
      change (x :: xs).map raw = (x :: xs).map emit
      exact List.map_congr_left (fun i hi => (retains i hi (by simp)).symm)
    | cons v vs =>
      let rest := xs.filter (fun i => decide (wordValue (raw i) < Params.v1Modulus))
      have tail := (List.nodup_cons.mp unique).2
      have fresh := (List.nodup_cons.mp unique).1
      by_cases good : wordValue (raw x) < Params.v1Modulus
      · have shape : x :: rest = slots := by simpa [rest,good] using eqn
        clear eqn
        subst slots
        have first := agreement 0 (by simp)
        simp only [List.getElem_cons_zero] at first
        simp only [List.map_cons,fill,ite_eq_left good,first]
        congr 1
        apply ih vs rest rfl (by simpa using enough) _ _ tail
        · intro j hj
          exact agreement (j+1) (by simpa using hj)
        · intro i hi miss
          apply retains i (List.mem_cons_of_mem _ hi)
          intro j hj
          cases j with
          | zero => exact fun eq => fresh ((show x = i from eq).symm ▸ hi)
          | succ j => exact miss j (by simpa using hj)
      · have shape : rest = slots := by simpa [rest,good] using eqn
        clear eqn
        subst slots
        have keep : emit x = raw x := by
          apply retains x List.mem_cons_self
          intro j hj same
          have mem : x ∈ rest := same ▸ List.getElem_mem ..
          exact fresh (List.mem_filter.mp mem).1
        simp only [List.map_cons,fill,ite_eq_right good,keep]
        congr 1
        exact ih _ rest rfl enough agreement (fun i hi => retains i (List.mem_cons_of_mem _ hi)) tail

def encodeWord (w : Word) := wordBytes 8 w.val

private theorem value (w : Word) : wordValue (encodeWord w) = w.val := by
  rw [encodeWord,wordValue_wordBytes,Nat.mod_eq_of_lt (show w.val < 256^8 from w.isLt)]

def blocks (s : Stream) := (List.finRange 84).map (fun i => encodeWord (s i))
def coefficients (v : Coefficients) := List.ofFn fun i => encodeWord (IdealDR011.liftCoeff (v i))

theorem programmed (s : Stream) (v : Coefficients) :
    response (blocks s) (coefficients v) = KeyOracleRawMachine.serialize (KeyOracleSimulator.replaceWords s v) := by
  rw [KeyOracleSimulator.replace_eq]
  let raw := fun i => encodeWord (s i)
  let emit := fun i => encodeWord (swapStream s v i)
  let slots := accepted (rejected s)
  have mask : (List.finRange 84).filter (fun i => wordValue (raw i) < Params.v1Modulus) = slots := by
    apply List.filter_congr
    intro i _
    simp [raw,value,rejected]
  have length : ((blocks s).filter (fun b => wordValue b < Params.v1Modulus)).length = slots.length := by
    simp only [blocks,List.filter_map,List.length_map]
    exact congrArg List.length mask
  have target : KeyOracleRawMachine.serialize (swapStream s v) = ((List.finRange 84).map emit).flatten := by
    rw [KeyOracleRawMachine.serialize,words,List.ofFn_eq_map,List.flatMap_map,List.flatMap_def]
    rfl
  rw [target,response,length]
  have n : (coefficients v).length = 64 := List.length_ofFn
  by_cases h : 64 ≤ slots.length
  · rw [ite_eq_left (n ▸ h)]
    apply congrArg List.flatten
    apply fill_map raw emit _ _ slots mask (n ▸ h) _ _ (List.nodup_finRange _)
    · intro j hj
      let t : Fin 64 := ⟨j,n ▸ hj⟩
      change encodeWord (swapStream s v (selected _ h t)) = _
      rw [swap_selected]
      change _ = (List.ofFn fun a : Fin 64 => encodeWord (IdealDR011.liftCoeff (v a)))[j]
      erw [List.getElem_ofFn]
    · intro i _ miss
      apply congrArg encodeWord
      apply swap_unselected s v h
      rintro ⟨t,same⟩
      exact miss t.val (by rw [n]; exact t.isLt) same
  · rw [ite_eq_right (by simpa only [n] using h)]
    apply congrArg List.flatten
    apply List.map_congr_left
    intro i _
    change encodeWord (s i) = encodeWord (swapStream s v i)
    change ¬ 64 ≤ (accepted (rejected s)).length at h
    simp only [swapStream,dite_eq_right h]

def readBlocks : ℕ → List UInt8 → List Block × List UInt8
  | 0, tape => ([],tape)
  | n+1, tape =>
    let (bs,tail) := readBlocks n (tape.drop 8)
    (tape.take 8 :: bs,tail)

private theorem read_encoded (bs : List Block) (tail : List UInt8) (width : ∀ b ∈ bs, b.length = 8) :
    readBlocks bs.length (bs.flatten ++ tail) = (bs,tail) := by
  induction bs with
  | nil => rfl
  | cons b bs ih =>
    have len := width b List.mem_cons_self
    simp only [List.length_cons,List.flatten_cons,List.append_assoc,readBlocks,List.take_left' len,List.drop_left' len,
      ih (fun w hw => width w (List.mem_cons_of_mem _ hw))]

def byteReply (tape : List UInt8) : List UInt8 :=
  let (ws,rest) := readBlocks 84 tape
  response ws (readBlocks 64 rest).1

theorem byte_reply (s : Stream) (v : Coefficients) :
    byteReply (KeyOracleRawMachine.serialize s ++ (coefficients v).flatten) =
      KeyOracleRawMachine.serialize (KeyOracleSimulator.replaceWords s v) := by
  have raw : KeyOracleRawMachine.serialize s = (blocks s).flatten := by
    rw [KeyOracleRawMachine.serialize,words,List.ofFn_eq_map,List.flatMap_map,List.flatMap_def]
    rfl
  have count : (blocks s).length = 84 := by simp only [blocks,List.length_map,List.length_finRange]
  have first := read_encoded (blocks s) (coefficients v).flatten (by
    intro b hb
    obtain ⟨i,_,rfl⟩ := List.mem_map.mp hb
    exact length_wordBytes ..)
  have second := read_encoded (coefficients v) [] (by
    intro b hb
    obtain ⟨i,rfl⟩ := List.mem_ofFn.mp hb
    exact length_wordBytes ..)
  rw [count] at first
  rw [List.append_nil,show (coefficients v).length = 64 from List.length_ofFn] at second
  simp only [byteReply,raw,first,second,programmed]

end ProtogaLattice.Exec.IVC.LaneCost.KeyOracleReply
