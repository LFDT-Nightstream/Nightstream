import ProtogaLattice.Implementation.IVC.Verifier.Key.Rows.Parser

/-!
# Affine parsing of counted application row records
-/

namespace ProtogaLattice.Exec.IVC.LaneCost.UpdateCount

open Circuit CompilerModel CompilerCCS KeyRowParser
open Protocols.IVC BytePipeline ByteSubroutine Turing
open CellReader (Byte digits)
open MatrixReader (word)
open BlockMap (Runs runs_step runs_join)

theorem digits_affine (framed : Bool) (l : Fin 4) (p : Place) (ds tail out : List Byte) (n other : ℕ)
    (safe : 44 ∉ ds) :
    let v := ds.foldl RecordCount.advance n
    Within framed l (3*(v-n)+4*ds.length+1) (countCfg framed l (.count p) p (ds++44::tail) out n other 0)
      (countCfg framed l (afterCount p) p tail (kept (saveCount l p) (ds++[44]) out) v other 0) := by
  induction ds generalizing n out with
  | nil =>
    simp only [List.foldl_nil,Nat.sub_self,Nat.mul_zero,List.length_nil,Nat.zero_add,List.nil_append]
    apply Within.exact
    apply runs_step
    cases p with
    | rows => simp only [countCfg,counted,kept]; parser_step
    | form f => by_cases h : f=l <;> simp only [countCfg,counted,kept] <;> parser_step
  | cons b bs ih =>
    let middle := bs.foldl RecordCount.advance (RecordCount.advance n b)
    have start := counted_digit framed l p b (fun h => safe (by simp [h])) (bs++44::tail) out n other
    have rest := ih (kept (saveCount l p) [b] out) (RecordCount.advance n b) (fun h => safe (.tail b h))
    dsimp only at rest ⊢
    rw [kept_append] at rest
    have all := start.add rest
    refine all.enlarge ?_
    have last : RecordCount.advance n b ≤ middle := RecordCount.value_le bs _
    have radix : 2*n ≤ RecordCount.advance n b := Nat.le_add_right ..
    simp only [List.foldl_cons,List.length_cons]
    change 3*n+4 + (3*(middle-RecordCount.advance n b)+4*bs.length+1) ≤ 3*(middle-n)+4*(bs.length+1)+1
    omega

theorem word_affine (framed : Bool) (l : Fin 4) (p : Place) (n : ℕ) (tail out : List Byte) (other : ℕ) :
    Within framed l (3*n+4*(digits n).length+1) (countCfg framed l (.count p) p (word n++tail) out 0 other 0)
      (countCfg framed l (afterCount p) p tail (kept (saveCount l p) (word n) out) n other 0) := by
  have h := digits_affine framed l p (digits n) tail out 0 other (CellReader.comma_not_mem n)
  dsimp only at h
  rw [show (digits n).foldl RecordCount.advance 0 = n from binaryValue_digits n] at h
  simpa only [Nat.sub_zero,word,List.append_assoc,List.singleton_append] using h

theorem form_affine (framed : Bool) (l f : Fin 4) (a : Lin Params.v1Modulus) (tail out : List Byte) (rows : ℕ) :
    Within framed l (5*(bits (linWords a)).length+2) (cfg framed l (.const f) (bits (linWords a)++tail) out rows 0 0)
      (cfg framed l (afterForm f) tail (kept (f == l) (bits (linWords a)) out) rows 0 0) := by
  let x := word a.const.val
  let y := word a.terms.length
  let ts := a.terms.flatMap termBytes
  rw [form_encoding]
  have const := read_word framed l (.const f) (.count (.form f)) (f == l) rfl a.const.val (y++(ts++tail)) out rows 0
  have count := word_affine framed l (.form f) a.terms.length (ts++tail) (kept (f == l) x out) rows
  change Within framed l _ (cfg framed l (.count (.form f)) (y++(ts++tail)) (kept (f == l) x out) rows 0 0)
    (cfg framed l (.term f) (ts++tail) (kept (f == l) y (kept (f == l) x out)) rows a.terms.length 0) at count
  have terms := parse_terms framed l f a.terms tail (kept (f == l) y (kept (f == l) x out)) rows
  have h := ((Within.exact const).add count).add (Within.exact terms)
  rw [kept_append,kept_append] at h
  simp only [List.append_assoc] at h ⊢
  refine h.enlarge ?_
  have k := terms_card_le a.terms
  simp only [List.length_append,word,List.length_singleton] at k ⊢
  omega

theorem row_affine (framed : Bool) (l : Fin 4) (r : Row Params.v1Modulus) (tail out : List Byte) (rows : ℕ) :
    Within framed l (5*(rowBytes r).length+9) (cfg framed l .row (rowBytes r++tail) out (rows+1) 0 0)
      (cfg framed l .row tail ((frame framed ++ formBytes (KeyCCSAssembly.select l r)).reverse++out) rows 0 0) := by
  let a := formBytes r.a
  let b := formBytes r.b
  let c := formBytes r.c
  let d := formBytes r.s
  let out0 := (frame framed).reverse ++ out
  have first : (parser framed l).tm.step (cfg framed l .row (a++(b++(c++(d++tail)))) out (rows+1) 0 0) =
        some (cfg framed l (.const 0) (a++(b++(c++(d++tail)))) out0 rows 0 0) := by
    cases framed <;> simp only [out0] <;> parser_step
  let q0 := kept ((0 : Fin 4) == l) a out0
  let q1 := kept ((1 : Fin 4) == l) b q0
  let q2 := kept ((2 : Fin 4) == l) c q1
  have readA := form_affine framed l 0 r.a (b++(c++(d++tail))) out0 rows
  have readB := form_affine framed l 1 r.b (c++(d++tail)) q0 rows
  have readC := form_affine framed l 2 r.c (d++tail) q1 rows
  have readD := form_affine framed l 3 r.s tail q2 rows
  have h := ((((Within.exact (runs_step first)).add readA).add readB).add readC).add readD
  have chosen : kept ((3 : Fin 4) == l) d q2 =
      (frame framed ++ formBytes (KeyCCSAssembly.select l r)).reverse++out := by
    rw [List.reverse_append,List.append_assoc]
    fin_cases l <;> rfl
  change Within framed l _ _ (cfg framed l .row tail (kept ((3 : Fin 4) == l) d q2) rows 0 0) at h
  rw [chosen] at h
  unfold rowBytes
  simp only [← List.append_assoc] at h ⊢
  apply h.enlarge
  simp only [List.length_append,formBytes]
  omega

theorem rows_affine (framed : Bool) (l : Fin 4) (rs : List (Row Params.v1Modulus)) (tail out : List Byte) :
    Within framed l (5*(rs.flatMap rowBytes).length+9*rs.length+1)
      (cfg framed l .row (rs.flatMap rowBytes++tail) out rs.length 0 0)
      (cfg framed l .discard tail ((selected framed l rs).reverse++out) 0 0 0) := by
  induction rs generalizing out with
  | nil =>
    simp only [List.flatMap_nil,List.nil_append,List.length_nil,selected,List.reverse_nil,Nat.mul_zero,Nat.zero_add]
    apply Within.exact
    apply runs_step
    parser_step
  | cons r rs ih =>
    have first := row_affine framed l r (rs.flatMap rowBytes++tail) out rs.length
    have rest := ih ((frame framed ++ formBytes (KeyCCSAssembly.select l r)).reverse++out)
    have h := first.add rest
    change Within framed l _ _ (cfg framed l .discard tail ((selected framed l rs).reverse++((frame framed ++ formBytes (KeyCCSAssembly.select l r)).reverse++out)) 0 0 0) at h
    simp only [selected,List.flatMap_cons,List.reverse_append,List.append_assoc,List.length_cons] at h ⊢
    apply h.enlarge
    simp only [List.length_append]
    omega

end ProtogaLattice.Exec.IVC.LaneCost.UpdateCount
