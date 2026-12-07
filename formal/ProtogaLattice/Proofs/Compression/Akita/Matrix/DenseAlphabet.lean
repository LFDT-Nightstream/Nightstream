import ProtogaLattice.Implementation.Compression.Akita.Pool.Candidate
import ProtogaLattice.Proofs.Compression.Akita.Terminal.Transcript.ChallengeBounds
import Mathlib.Data.List.Sort

/-!
# The terminal signed-support encoding is injective in the v1 ring

Akita d50f700 `sampler/stream.rs::CandidateDecoder` orders unit positions and double
positions separately. Ring coefficients in [-2, 2] determine both lists and their signs.
-/

namespace ProtogaLattice.Exec.IVC.Lane.AkitaDenseAlphabet

open AkitaRecursiveGroups AkitaTerminalCheck AkitaPooledCandidate AkitaTerminalChallengeBounds

def part (mag : Nat) (xs : Support) := (xs.filter (fun e => e.2.natAbs = mag)).map Prod.fst

def signs (m : Nat) (code k : ℕ) (xs : List ℕ) : Support :=
  (xs.zipIdx k).map fun (x,i) => (x,if code.testBit i then -(m:ℤ) else m)

theorem signed_append (u v : List ℕ) (code : ℕ) :
    signed u.length code (u++v) = signs 1 code 0 u ++ signs 2 code u.length v := by
  simp only [signed,signs,List.zipIdx_append,List.map_append,Nat.zero_add]
  congr 1
  · apply List.map_congr_left
    intro e mem
    have small : e.2 < u.length := by simpa using List.snd_lt_of_mem_zipIdx mem
    simp [small]
  · apply List.map_congr_left
    intro e mem
    have big := List.le_snd_of_mem_zipIdx mem
    simp [Nat.not_lt_of_ge big]

theorem part_signs (m t code k : ℕ) (xs : List ℕ) :
    part t (signs m code k xs) = if m=t then xs else [] := by
  have ab (p : ℕ × ℕ) : (if code.testBit p.2 then -(m:ℤ) else m).natAbs=m := by split <;> simp
  simp [part,signs,List.filter_map,List.map_map,Function.comp_def,ab]
  split <;> simp_all

theorem halves (u v : List ℕ) (code : ℕ) :
    part 1 (signed u.length code (u++v)) = u ∧ part 2 (signed u.length code (u++v)) = v := by
  rw [signed_append]
  have app (t : ℕ) (x y : Support) : part t (x++y)=part t x++part t y := by simp [part]
  simp [app,part_signs]

theorem ordered (s : Shell) (c : ℕ) (xs : Support) (ok : candidate s c = some xs) :
    (part 1 xs).Pairwise (· < ·) ∧ (part 2 xs).Pairwise (· < ·) := by
  obtain ⟨fit,wire⟩ := decoded s c xs ok
  let r := c >>> (s.countOne+s.countTwo)
  let d := s.dimension
  let a := s.countOne
  let b := s.countTwo
  let u := units d a r
  let sparePos := spare d u
  let ss := slots d a b r
  let v := ss.map (fun j => sparePos[j]!)
  change r < d.choose a * (d-a).choose b at fit
  have pos : 0 < d.choose a := by by_contra! h; simp_all
  obtain ⟨lu,ui,uo,_⟩ := AkitaSparseGroup.unrank_spec d a _ (Nat.mod_lt r pos)
  obtain ⟨_,si,so,_⟩ := AkitaSparseGroup.unrank_spec (d-a) b _ ((Nat.div_lt_iff_lt_mul pos).mpr (by simpa [Nat.mul_comm] using fit))
  have len : u.length = a := by simpa [u,units] using lu
  have uOrd : u.Pairwise (· < ·) := by simpa [u,units,List.pairwise_reverse] using uo
  have sOrd : ss.Pairwise (· < ·) := by simpa [ss,slots,List.pairwise_reverse] using so
  have slen : sparePos.length = d-a := (AkitaCandidateBounds.complement_length d _ uOrd.nodup
    (by simpa [u,units] using ui)).trans (by rw [len])
  have spareOrd : sparePos.Pairwise (· < ·) := List.pairwise_lt_range.filter _
  have vOrd : v.Pairwise (· < ·) := by
    apply List.pairwise_map.mpr
    apply sOrd.imp_of_mem
    intro i j hi hj lt
    have ii : i < sparePos.length := slen ▸ si i (List.mem_reverse.mp hi)
    have jj : j < sparePos.length := slen ▸ si j (List.mem_reverse.mp hj)
    rw [getElem!_pos _ i ii,getElem!_pos _ j jj]
    exact (List.pairwise_iff_getElem.mp spareOrd) i j ii jj lt
  have use : xs = signed u.length c (u++v) := len ▸ wire
  rw [use,(halves u v c).1,(halves u v c).2]
  exact ⟨uOrd,vOrd⟩

theorem from_parts (s : Shell) (c : ℕ) (xs : Support) (ok : candidate s c = some xs) :
    xs = signed s.countOne c (part 1 xs ++ part 2 xs) := by
  obtain ⟨fit,wire⟩ := decoded s c xs ok
  let r := c >>> (s.countOne+s.countTwo)
  have pos : 0 < s.dimension.choose s.countOne := by by_contra! h; simp_all
  let u := units s.dimension s.countOne r
  let v := (slots s.dimension s.countOne s.countTwo r).map fun j => (spare s.dimension u)[j]!
  have len : u.length=s.countOne := by
    simpa [u,units] using (AkitaSparseGroup.unrank_spec _ _ _ (Nat.mod_lt r pos)).1
  change xs = signed s.countOne c (u++v) at wire
  have both := halves u v c
  rw [len,← wire] at both
  rwa [both.1,both.2]

theorem coefficient_absent (xs : Support) (i : ℕ) (absent : i ∉ xs.map Prod.fst) :
    coefficient xs i = 0 := by
  have nil : xs.filterMap (fun (j,c) => if i=j then some c else none) = [] := by
    apply List.filterMap_eq_nil_iff.mpr
    intro e mem
    have diff : i≠e.1 := fun eqn => absent (eqn ▸ List.mem_map_of_mem (f := Prod.fst) mem)
    simp [diff]
  simp [coefficient,nil]

theorem coefficient_present (xs : Support) (unique : (xs.map Prod.fst).Nodup)
    (e : ℕ × ℤ) (mem : e ∈ xs) : coefficient xs e.1=e.2 := by
  induction xs with
  | nil => contradiction
  | cons h xs ih =>
    obtain ⟨absent,nd⟩ := List.nodup_cons.mp unique
    rcases List.mem_cons.mp mem with rfl|tail
    · simpa [coefficient] using congrArg (e.2+·) (coefficient_absent xs e.1 absent)
    · have diff : e.1 ≠ h.1 := fun eqn => absent (eqn ▸ List.mem_map_of_mem (f := Prod.fst) tail)
      simpa [coefficient,diff] using ih nd tail

theorem coefficients_equal {a b : ℕ} {xs ys : Support} (hx : candidate .selective64 a = some xs)
    (hy : candidate .selective64 b = some ys) (same : denseChallenge xs = denseChallenge ys)
    (i : Fin 64) : coefficient xs i.val = coefficient ys i.val := by
  have eqn := congrArg (fun c : Ring => c.zcoeff i) same
  simp only [denseChallenge,RqC.zcoeff_ofFn,toZ_ofInt] at eqn
  change ((coefficient xs i.val : ℤ) : ZMod Params.v1Modulus) =
    ((coefficient ys i.val : ℤ) : ZMod Params.v1Modulus) at eqn
  have bx := AkitaCandidateBounds.candidate_bounds _ _ _ hx
  have bys := AkitaCandidateBounds.candidate_bounds _ _ _ hy
  have x := coefficient_bound xs bx.1 bx.2 i.val
  have y := coefficient_bound ys bys.1 bys.2 i.val
  have congruence := (ZMod.intCast_eq_intCast_iff' ..).mp eqn
  change coefficient xs i.val % 18446744073709551557 = coefficient ys i.val % 18446744073709551557 at congruence
  omega

theorem same_parts {a b : ℕ} {xs ys : Support} (hx : candidate .selective64 a = some xs)
    (hy : candidate .selective64 b = some ys) (same : denseChallenge xs=denseChallenge ys) (t : ℕ) (positive : 0<t) :
    ∀ x ∈ part t xs, x ∈ part t ys := by
  intro x mem
  obtain ⟨e,here,rfl⟩ := List.mem_map.mp mem
  obtain ⟨here,mag⟩ := List.mem_filter.mp here
  have size : e.2.natAbs=t := of_decide_eq_true mag
  have pos : e.1<64 := AkitaCandidateBounds.candidate_inside _ _ _ hx e here
  have left := coefficient_present xs (AkitaCandidateBounds.candidate_bounds _ _ _ hx).1 e here
  have right := coefficients_equal hx hy same ⟨e.1,pos⟩
  have inside : e.1 ∈ ys.map Prod.fst := by
    by_contra miss
    have zero := coefficient_absent ys e.1 miss
    change coefficient xs e.1 = coefficient ys e.1 at right
    rw [left,zero] at right
    simp_all
  obtain ⟨f,there,where_⟩ := List.mem_map.mp inside
  have h := coefficient_present ys (AkitaCandidateBounds.candidate_bounds _ _ _ hy).1 f there
  have atF : f.2=e.2 := h.symm.trans (where_ ▸ right.symm.trans left)
  exact List.mem_map.mpr ⟨f,List.mem_filter.mpr ⟨there,by simpa [atF] using size⟩,where_⟩

theorem dense_injective {a b : ℕ} {xs ys : Support} (hx : candidate .selective64 a = some xs)
    (hy : candidate .selective64 b = some ys) (same : denseChallenge xs = denseChallenge ys) : xs=ys := by
  have one := (ordered _ _ _ hx).1.eq_of_mem_iff (ordered _ _ _ hy).1 (fun i =>
    ⟨same_parts hx hy same 1 (by decide) i,same_parts hy hx same.symm 1 (by decide) i⟩)
  have two := (ordered _ _ _ hx).2.eq_of_mem_iff (ordered _ _ _ hy).2 (fun i =>
    ⟨same_parts hx hy same 2 (by decide) i,same_parts hy hx same.symm 2 (by decide) i⟩)
  have positions (c : ℕ) (zs : Support) (drawn : candidate .selective64 c = some zs) :
      zs.map Prod.fst = part 1 zs ++ part 2 zs := by
    simpa only [signed,List.map_map,Function.comp_def,List.zipIdx_map_fst] using congrArg (List.map Prod.fst) (from_parts _ _ _ drawn)
  have eqn : xs.map Prod.fst = ys.map Prod.fst := by rw [positions a xs hx,positions b ys hy,one,two]
  apply List.ext_getElem
  · simpa using congrArg List.length eqn
  · intro i hi hj
    have key : xs[i].1=ys[i].1 := by simpa [List.getElem?_eq_getElem hi,List.getElem?_eq_getElem hj] using congrArg (fun l => l[i]?) eqn
    apply Prod.ext key
    have inside : xs[i].1 < 64 := AkitaCandidateBounds.candidate_inside _ _ _ hx _ (List.getElem_mem hi)
    have values := coefficients_equal hx hy same ⟨xs[i].1,inside⟩
    change coefficient xs xs[i].1 = coefficient ys xs[i].1 at values
    exact (coefficient_present _ (AkitaCandidateBounds.candidate_bounds _ _ _ hx).1 _ (List.getElem_mem hi)).symm.trans
      (values.trans (key ▸ coefficient_present _ (AkitaCandidateBounds.candidate_bounds _ _ _ hy).1 _ (List.getElem_mem hj)))

end ProtogaLattice.Exec.IVC.Lane.AkitaDenseAlphabet
