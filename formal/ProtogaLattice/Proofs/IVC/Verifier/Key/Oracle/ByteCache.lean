import ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.RawMachine
import ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.DistinctTape

/-! # Serialized raw-answer cache for the finite-tape Module-SIS experiment -/

namespace ProtogaLattice.Exec.IVC.AdaptiveFoldGame.KeyOracleByteCache

open IdealDR011 IdealDR011.KeyOracleGame OracleComp
open LaneCost.KeyOracleRawMachine (serialize)

abbrev Records := List (OracleInput × Stream)
abbrev State := List UInt8 × List UInt8

def record (x : OracleInput) (r : Stream) := List.ofFn x ++ serialize r

def encode (rs : Records) (fresh : List Stream) : State :=
  (rs.flatMap (fun p => record p.1 p.2),fresh.flatMap serialize)

def cache : Records → Words.QueryCache
  | [] => ∅
  | (x,r) :: rs => (cache rs).cacheQuery x r

private theorem raw_size (r : Stream) : (serialize r).length = 672 := by
  rw [serialize,LaneCost.SeededKeyMatrix.uniform_length _ _ 8 (length_wordBytes 8),words,List.length_ofFn]

theorem decode_raw (r : Stream) : blockWords (serialize r) = r := by
  have wire : serialize r = (List.ofFn r).flatMap (fun w => wordBytes 8 w.val) := by
    simp only [serialize,words,List.ofFn_eq_map,List.flatMap_map]
  funext i
  apply Fin.ext
  change wordValue (((serialize r).drop (8*i.val)).take 8) = _
  rw [wire,take_drop_flatMap_wordBytes _ _ (by simp),List.getElem_ofFn,wordValue_wordBytes,
    Nat.mod_eq_of_lt (show (r i).val < 256^8 from (r i).isLt)]

def search (addr : List UInt8) : List UInt8 → Option (List UInt8)
  | [] => none
  | b :: tail =>
    if b :: tail.take 84 = addr then some ((tail.drop 84).take 672)
    else search addr (tail.drop 756)
termination_by bs => bs.length
decreasing_by simp

private theorem search_cons (x y : OracleInput) (r : Stream) (tail : List UInt8) :
    search (List.ofFn x) (record y r ++ tail) =
      if y = x then some (serialize r) else search (List.ofFn x) tail := by
  let bs := List.ofFn y
  have len : bs.length = 85 := LaneCost.KeyOracleRawMachine.length y
  change search _ ((bs ++ serialize r) ++ tail) = _
  rw [List.append_assoc]
  generalize h : bs = prefixBytes
  cases prefixBytes with
  | nil => simp [h] at len
  | cons b rest =>
    rw [h,List.length_cons] at len
    have l : rest.length = 84 := by omega
    rw [List.cons_append,search.eq_2,List.take_left' l,List.drop_left' l,List.take_left' (raw_size r)]
    rw [show 756=84+672 by decide,← List.drop_drop,List.drop_left' l,List.drop_left' (raw_size r)]
    rw [← h]
    change (if List.ofFn y = List.ofFn x then _ else _) = _
    by_cases hxy : y=x
    · subst y; rw [ite_eq_left rfl,ite_eq_left rfl]
    · rw [ite_eq_right (fun h => hxy (List.ofFn_injective h)),ite_eq_right hxy]

theorem search_encoded (x : OracleInput) (rs : Records) :
    search (List.ofFn x) (encode rs []).1 = ((cache rs) x).map serialize := by
  induction rs with
  | nil => exact search.eq_1 _
  | cons p rs ih =>
    rcases p with ⟨y,r⟩
    change search _ (record y r ++ (encode rs []).1) = _
    rw [search_cons]
    by_cases same : y = x
    · subst y; simp [cache]
    · rw [ite_eq_right same,ih,cache,OracleSpec.QueryCache.cacheQuery_of_ne _ _ (Ne.symm same)]

def read (addr : List UInt8) (s : State) : List UInt8 × State :=
  match search addr s.1 with
  | some raw => (raw,s)
  | none =>
    if s.2.isEmpty then (serialize default,s)
    else
      let raw := s.2.take 672
      (raw,((addr ++ raw) ++ s.1,s.2.drop 672))

def byteImpl : QueryImpl Words (StateM State) :=
  ⟨fun x s => let (raw,next) := read (List.ofFn x) s; (blockWords raw,next)⟩

theorem read_hit (x : OracleInput) (rs : Records) (fresh : List Stream) (r : Stream)
    (hit : cache rs x = some r) :
    read (List.ofFn x) (encode rs fresh) = (serialize r,encode rs fresh) := by
  have lookup := search_encoded x rs
  change search _ (encode rs fresh).1 = _ at lookup
  rw [read,lookup,hit]; rfl

theorem read_insert (x : OracleInput) (rs : Records) (r : Stream) (rest : List Stream)
    (miss : cache rs x = none) :
    read (List.ofFn x) (encode rs (r::rest)) = (serialize r,encode ((x,r)::rs) rest) := by
  have lookup := search_encoded x rs
  change search _ (encode rs (r::rest)).1 = _ at lookup
  rw [read,lookup,miss]
  change (if (serialize r ++ rest.flatMap serialize).isEmpty then _ else _) = _
  have ne : serialize r ≠ [] := by intro eqn; have := raw_size r; simp [eqn] at this
  simp [ne,List.take_left' (raw_size r),List.drop_left' (raw_size r),encode,record]

theorem read_exhausted (x : OracleInput) (rs : Records) (miss : cache rs x = none) :
    read (List.ofFn x) (encode rs []) = (serialize default,encode rs []) := by
  rw [read,search_encoded,miss]; rfl

private theorem one (x : OracleInput) (rs : Records) (fresh : List Stream) :
    ∃ r rs' fresh', read (List.ofFn x) (encode rs fresh) = (serialize r,encode rs' fresh') ∧
      KeyOracleTape.finiteReply x (cache rs,fresh) = (r,cache rs',fresh') ∧
      fresh'.length + rs'.length = fresh.length + rs.length := by
  cases h : cache rs x with
  | some r => exact ⟨r,rs,fresh,read_hit _ _ _ _ h,by simp [KeyOracleTape.finiteReply,h],rfl⟩
  | none =>
    cases fresh with
    | nil => exact ⟨default,rs,[],read_exhausted _ _ h,by simp [KeyOracleTape.finiteReply,h],rfl⟩
    | cons r rest => exact ⟨r,_,rest,read_insert x rs r rest h,by simp [KeyOracleTape.finiteReply,h,cache],by simp [Nat.add_assoc,Nat.add_comm,Nat.add_left_comm]⟩

theorem simulation {α : Type} (B : OracleComp Words α) (rs : Records) (fresh : List Stream) :
    ∃ v rs' fresh', ((simulateQ byteImpl B).run (encode rs fresh) = (v,encode rs' fresh')) ∧
      ((simulateQ KeyOracleTape.finiteReply B).run (cache rs,fresh) = (v,cache rs',fresh')) ∧
      fresh'.length + rs'.length = fresh.length + rs.length := by
  induction B using OracleComp.inductionOn generalizing rs fresh with
  | pure v => exact ⟨v,rs,fresh,rfl,rfl,rfl⟩
  | query_bind x k ih =>
    obtain ⟨r,next,remaining,physical,model,balance⟩ := one x rs fresh
    have byte : byteImpl x (encode rs fresh) = (r,encode next remaining) := by
      change (blockWords (read _ _).1,(read _ _).2) = _
      rw [physical,decode_raw]
    obtain ⟨v,final,unused,hr,hm,count⟩ := ih r next remaining
    refine ⟨v,final,unused,?_,?_,count.trans balance⟩
    · change (simulateQ byteImpl (k (byteImpl x (encode rs fresh)).1)).run (byteImpl x (encode rs fresh)).2 = _
      rw [byte]; exact hr
    · change (simulateQ KeyOracleTape.finiteReply (k (KeyOracleTape.finiteReply x (cache rs,fresh)).1)).run
        (KeyOracleTape.finiteReply x (cache rs,fresh)).2 = _
      rw [model]; exact hm

theorem programmed_run {α : Type} (seed : SetupSeed) (key : KeyCoefficients) (B : OracleComp Words α)
    {q : ℕ} (v : Fin q → Stream) :
    ((simulateQ byteImpl (simulateQ (KeyOracleAuxiliary.cachedReply seed key) B)).run (encode [] (List.ofFn v))).1 =
      KeyOracleTape.tapeRun seed key B v := by
  obtain ⟨a,rs,unused,physical,model,_⟩ := simulation (simulateQ (KeyOracleAuxiliary.cachedReply seed key) B) [] (List.ofFn v)
  rw [physical,KeyOracleTape.tapeRun]
  change a = ((simulateQ KeyOracleTape.finiteReply _).run (cache [],List.ofFn v)).1
  rw [model]

end ProtogaLattice.Exec.IVC.AdaptiveFoldGame.KeyOracleByteCache
