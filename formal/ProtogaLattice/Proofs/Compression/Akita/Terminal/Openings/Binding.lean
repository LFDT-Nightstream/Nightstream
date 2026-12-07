import ProtogaLattice.Implementation.Compression.Akita.Terminal.Fork.Replay

/-!
# Binding the terminal Akita response under fixed fold challenges
-/

namespace ProtogaLattice.Exec.IVC.Lane.AkitaTerminalBinding

open AkitaTerminalCheck CompressedArgument

def tBytes (pre : Predecessor) (A : Matrix) (r : Response) (z : Z) : Bytes :=
  (List.ofFn (tLast pre A r z)).flatMap bytes

theorem row_bytes_injective : Function.Injective (fun rows : Rows => (List.ofFn rows).flatMap bytes) := by
  intro a b same
  have encoded (v : Rows) : (List.ofFn v).flatMap bytes = RqC.encodeVec v := by
    rw [RqC.encodeVec_eq_flatten,List.flatMap_def,List.map_ofFn]
    rfl
  dsimp only at same
  rw [encoded,encoded] at same
  have eqs := congrArg (RqC.decodeVec (q := Params.v1Modulus) (N := 64) 8) same
  rwa [RqC.decodeVec_encodeVec (by decide),RqC.decodeVec_encodeVec (by decide),Option.some.injEq] at eqs

theorem squared_difference (a b : ℤ) :
    (a-b).natAbs^2 ≤ 2 * a.natAbs^2 + 2 * b.natAbs^2 := by
  have h := Int.natAbs_sub_le a b
  have pos := Nat.pow_le_pow_left h 2
  have cast : ((a.natAbs + b.natAbs : ℕ) : ℤ)^2 ≤ 2*((a.natAbs : ℤ)^2 + (b.natAbs : ℤ)^2) := by
    push_cast
    exact add_sq_le
  rw [← Nat.mul_add]
  exact pos.trans (by exact_mod_cast cast)

theorem normSq_sub (xs ys : List ℤ) :
    normSq (List.zipWith (·-·) xs ys) ≤ 2*normSq xs + 2*normSq ys := by
  induction xs generalizing ys with
  | nil => simp [normSq]
  | cons a xs ih =>
    cases ys with
    | nil => simp [normSq]
    | cons b ys =>
      simp only [List.zipWith_cons_cons,normSq,List.map_cons,List.sum_cons] at *
      have h := ih ys
      have d := squared_difference a b
      omega

theorem readZWords_length {n : Nat} {bits : List Bool} {zs : List ℤ} {pad : List Bool}
    (parsed : readZWords n bits = some (zs,pad)) : zs.length = n := by
  induction n generalizing bits zs pad with
  | zero =>
    cases Option.some.inj parsed
    rfl
  | succ n ih =>
    rw [readZWords] at parsed
    obtain ⟨⟨a,rest⟩,_,next⟩ := Option.bind_eq_some_iff.mp parsed
    obtain ⟨⟨tail,rem⟩,ok,eqn⟩ := Option.bind_eq_some_iff.mp next
    cases Option.some.inj eqn
    exact congrArg Nat.succ (ih ok)

theorem zip_value (xs ys : List ℤ) (same : xs.length = ys.length) (i : ℕ) :
    ((List.zipWith (·-·) xs ys).toArray.getD i 0) = xs.toArray.getD i 0 - ys.toArray.getD i 0 := by
  simp only [Array.getD_eq_getD_getElem?,List.getElem?_toArray,List.getElem?_zipWith]
  by_cases hi : i < xs.length
  · simp [List.getElem?_eq_getElem hi,List.getElem?_eq_getElem (same ▸ hi : i < ys.length)]
  · simp [List.getElem?_eq_none (Nat.le_of_not_lt hi),
      List.getElem?_eq_none (same ▸ Nat.le_of_not_lt hi : ys.length ≤ i)]

theorem ringZ_sub (xs ys : List ℤ) (same : xs.length = ys.length) :
    ringZ (List.zipWith (·-·) xs ys) = ringZ xs - ringZ ys := by
  funext j
  apply RqC.zcoeff_injective
  funext i
  simp only [Pi.sub_apply,RqC.zcoeff_sub,ringZ,RqC.zcoeff_ofFn,toZ_ofInt,zip_value xs ys same,Int.cast_sub]

theorem image_sub (A : Matrix) (u v : Z) (i : Fin 8) :
    matVec A (u-v) i = matVec A u i - matVec A v i := by
  simp only [matVec,Pi.sub_apply,mul_sub,Finset.sum_sub_distrib]

theorem coefficient_bound (xs : List ℤ) {x : ℤ} (member : x ∈ xs) : x.natAbs ≤ normSq xs :=
  (Nat.le_self_pow (by decide : 2 ≠ 0) _).trans
    (List.le_sum_of_mem (List.mem_map.mpr ⟨x,member,rfl⟩))

theorem bounded_cast_injective {q B : ℕ} (small : 2*B < q) (a b : ℤ)
    (ha : a.natAbs ≤ B) (hb : b.natAbs ≤ B) (eqn : (a : ZMod q) = b) : a = b := by
  by_contra ne
  have hd := (ZMod.intCast_eq_intCast_iff_dvd_sub ..).mp eqn
  have nz := Int.natAbs_pos.mpr (sub_ne_zero.mpr (Ne.symm ne))
  have lower := Nat.le_of_dvd nz (Int.natAbs_dvd_natAbs.mpr hd)
  have upper := Int.natAbs_sub_le b a
  simp only [Int.natAbs_natCast] at lower
  omega

theorem ringZ_coords (xs : List ℤ) {i : Nat} (hi : i < xs.length) (fit : i < zCoordinateCount) :
    (ringZ xs ⟨i/64,by change i < 16384 at fit; omega⟩).zcoeff ⟨i%64, Nat.mod_lt _ (by decide)⟩ =
      (xs[i] : ZMod Params.v1Modulus) := by
  simp only [ringZ,RqC.zcoeff_ofFn,toZ_ofInt,Array.getD_eq_getD_getElem?,List.getElem?_toArray]
  rw [show i/64*64+i%64=i by omega,List.getElem?_eq_getElem hi]
  rfl

theorem ringZ_payload_injective {b c : Bytes} {xs ys : List ℤ} (left : payload b = some xs)
    (right : payload c = some ys) (eqn : ringZ xs = ringZ ys) : xs = ys := by
  obtain ⟨_,_,xp,_,_,xn⟩ := (payload_iff ..).mp left
  obtain ⟨_,_,yp,_,_,yn⟩ := (payload_iff ..).mp right
  have xl := readZWords_length xp
  have yl := readZWords_length yp
  apply List.ext_getElem (xl.trans yl.symm)
  intro i hx hy
  have fit : i < zCoordinateCount := xl ▸ hx
  apply bounded_cast_injective (by decide : 2*normLimit < Params.v1Modulus) _ _
    ((coefficient_bound xs (List.getElem_mem hx)).trans xn) ((coefficient_bound ys (List.getElem_mem hy)).trans yn)
  rw [← ringZ_coords xs hx fit,← ringZ_coords ys hy fit,eqn]

theorem fixed_response_binding (pre pre' : Predecessor) (p p' : Prepared) (A : Matrix)
    (r r' : Response) (xs ys : List ℤ)
    (left : equations pre p A r xs) (right : equations pre' p' A r' ys)
    (samePrefix : pre.tPrefix = pre'.tPrefix) (tag : pre.tDigest = pre'.tDigest)
    (fixed : r.challenges = r'.challenges) (different : xs ≠ ys)
    (xread : payload r.zPayload = some xs) (yread : payload r'.zPayload = some ys) :
    (tBytes pre A r (ringZ xs) ≠ tBytes pre' A r' (ringZ ys) ∧
      digest (tBytes pre A r (ringZ xs)) = digest (tBytes pre' A r' (ringZ ys))) ∨
    let d := List.zipWith (·-·) xs ys
    d.length = zCoordinateCount ∧ normSq d ≤ 4 * normLimit ∧ ringZ d ≠ 0 ∧
      ∀ i, matVec A (ringZ d) i = 0 := by
  obtain ⟨_,_,leq,_,ld,_⟩ := left
  obtain ⟨_,_,req,_,rd,_⟩ := right
  by_cases same : tBytes pre A r (ringZ xs) = tBytes pre' A r' (ringZ ys)
  · right
    obtain ⟨_,_,xp,_,_,xn⟩ := (payload_iff ..).mp xread
    obtain ⟨_,_,yp,_,_,yn⟩ := (payload_iff ..).mp yread
    have xl := readZWords_length xp
    have yl := readZWords_length yp
    have sub := ringZ_sub xs ys (xl.trans yl.symm)
    have width := normSq_sub xs ys
    refine ⟨by rw [List.length_zipWith,xl,yl,min_self],by omega,?_,?_⟩
    · rw [sub]
      exact sub_ne_zero.mpr (fun eqn => different (ringZ_payload_injective xread yread eqn))
    · intro i
      have rows := row_bytes_injective same
      have vi := congrFun rows i
      have eqn := leq i
      rw [fixed,samePrefix,vi] at eqn
      rw [sub,image_sub,← eqn,req i,sub_self]
  · exact Or.inl ⟨same,ld.trans (tag.trans rd.symm)⟩

attribute [local irreducible] equations ringZ tBytes matVec payload loadMatrix AkitaTerminalReplay.verify

open AkitaTerminalReplay in
theorem verified_binding (e e' : Entrance) (plan plan' : List Run) (offset offset' budget : Nat)
    (r r' : Response) (left : verify e plan offset budget = some r)
    (right : verify e' plan' offset' budget = some r') (samePrefix : e.predecessor.tPrefix = e'.predecessor.tPrefix)
    (tag : e.predecessor.tDigest = e'.predecessor.tDigest)
    (fixed : r.challenges = r'.challenges) :
    ∃ A xs ys, loadMatrix budget = some A ∧ payload r.zPayload = some xs ∧ payload r'.zPayload = some ys ∧
      (xs = ys ∨
      (tBytes e.predecessor A r (ringZ xs) ≠ tBytes e'.predecessor A r' (ringZ ys) ∧
        digest (tBytes e.predecessor A r (ringZ xs)) = digest (tBytes e'.predecessor A r' (ringZ ys))) ∨
      let d := List.zipWith (·-·) xs ys
      d.length = zCoordinateCount ∧ normSq d ≤ 4 * normLimit ∧ ringZ d ≠ 0 ∧
        ∀ i, matVec A (ringZ d) i = 0) := by
  obtain ⟨_,p,_,_,_,_,_,_,_,A,xs,key,xread,l⟩ := (verify_iff ..).mp left
  obtain ⟨_,p',_,_,_,_,_,_,_,A',ys,key',yread,h⟩ := (verify_iff ..).mp right
  cases Option.some.inj (key'.symm.trans key)
  refine ⟨A,xs,ys,key,xread,yread,?_⟩
  by_cases same : xs = ys
  · exact Or.inl same
  · exact Or.inr (fixed_response_binding e.predecessor e'.predecessor p p' A r r' xs ys l h samePrefix tag fixed same xread yread)

end ProtogaLattice.Exec.IVC.Lane.AkitaTerminalBinding
