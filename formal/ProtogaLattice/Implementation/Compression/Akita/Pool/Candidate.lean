import ProtogaLattice.Proofs.Compression.Akita.Openings.CandidateBounds

/-!
# Recovering the code of a signed sparse challenge

Akita d50f700 `sampler/stream.rs::CandidateDecoder`. The unit positions and the ranks of the double positions in their complement recover the support rank. The signed coefficients recover the low bits.
-/

namespace ProtogaLattice.Exec.IVC.Lane.AkitaPooledCandidate

open AkitaRecursiveGroups
open AkitaSparseGroup (colex unrank unrank_spec)

def units (d a r : ℕ) := (unrank d a (r % d.choose a)).reverse
def spare (d : ℕ) (xs : List ℕ) := (List.range d).filter fun i => i ∉ xs
def slots (d a b r : ℕ) := (unrank (d-a) b (r / d.choose a)).reverse

def places (d a b r : ℕ) : List ℕ :=
  units d a r ++ (slots d a b r).map (fun j => (spare d (units d a r))[j]!)

def rank (d a : ℕ) (ps : List ℕ) : ℕ :=
  let one := ps.take a
  let rest := spare d one
  colex one.reverse + d.choose a * colex (((ps.drop a).map rest.idxOf).reverse)

theorem recover_rank (d a b r : ℕ) (fit : r < d.choose a * (d-a).choose b) :
    rank d a (places d a b r) = r ∧ (places d a b r).length = a+b := by
  have pos : 0 < d.choose a := by by_contra! h; simp_all
  obtain ⟨ulen,ui,uo,ur⟩ := unrank_spec d a (r%d.choose a) (Nat.mod_lt _ pos)
  obtain ⟨slen,si,_,sr⟩ := unrank_spec (d-a) b (r/d.choose a) ((Nat.div_lt_iff_lt_mul pos).mpr (by simpa [Nat.mul_comm] using fit))
  have head : (units d a r).length = a := by simp [units,ulen]
  let rest := spare d (units d a r)
  have restlen : rest.length=d-a := AkitaCandidateBounds.complement_length d _ (by
    exact List.nodup_reverse.mpr (uo.imp fun h => Nat.ne_of_gt h)) (by simpa [units] using ui) |>.trans (by rw [head])
  have unique : rest.Nodup := List.nodup_range.filter _
  have recover : (((slots d a b r).map fun j => rest[j]!).map rest.idxOf) = slots d a b r := by
    rw [List.map_map]
    rw [← List.map_id (slots d a b r)]
    conv_lhs => simp only [List.map_id]
    apply List.map_congr_left
    intro j mem
    have inb : j < rest.length := restlen ▸ si j (List.mem_reverse.mp mem)
    change rest.idxOf rest[j]! = j
    rw [getElem!_pos (c := rest) j inb,unique.idxOf_getElem]
  constructor
  · simp only [rank,places,List.take_left' head,List.drop_left' head]
    change colex (units d a r).reverse + d.choose a * colex ((((slots d a b r).map fun j => rest[j]!).map rest.idxOf).reverse) = r
    rw [recover]
    simp only [units,slots,List.reverse_reverse,ur,sr,Nat.mod_add_div]
  · simp [places,head,slots,slen]

def signed (a code : ℕ) (ps : List ℕ) : Support :=
  ps.zipIdx.map fun (p,i) =>
    let mag : Int := if i<a then 1 else 2
    (p,if code.testBit i then -mag else mag)

theorem decoded (s : Shell) (code : ℕ) (xs : Support) (ok : candidate s code = some xs) :
    let r := code >>> (s.countOne+s.countTwo)
    r < s.dimension.choose s.countOne * (s.dimension-s.countOne).choose s.countTwo ∧
      xs = signed s.countOne code (places s.dimension s.countOne s.countTwo r) := by
  unfold candidate at ok
  simp only [guard] at ok
  split at ok
  · cases ok; exact ⟨by assumption,rfl⟩
  · contradiction

theorem same_code (s : Shell) {a b : ℕ} {xs : Support}
    (ha : candidate s a = some xs) (hb : candidate s b = some xs) : a=b := by
  obtain ⟨fa,ea⟩ := decoded s a xs ha
  obtain ⟨fb,eb⟩ := decoded s b xs hb
  let n := s.countOne+s.countTwo
  let ps := places s.dimension s.countOne s.countTwo (a >>> n)
  let qs := places s.dimension s.countOne s.countTwo (b >>> n)
  have eqs : signed s.countOne a ps = signed s.countOne b qs := ea.symm.trans eb
  have coords : ps=qs := by
    simpa [signed,List.map_map,Function.comp_def] using congrArg (List.map Prod.fst) eqs
  obtain ⟨ra,len⟩ := recover_rank _ _ _ _ fa
  obtain ⟨rb,_⟩ := recover_rank _ _ _ _ fb
  have hi : a >>> n = b >>> n := ra.symm.trans ((congrArg (rank _ _) coords).trans rb)
  have signs : BitVec.ofNat n a = BitVec.ofNat n b := by
    apply BitVec.eq_of_getLsbD_eq
    intro i inside
    change ps.length = n at len
    have ia : i < (signed s.countOne a ps).length := by simpa [signed,len] using inside
    have ib : i < (signed s.countOne b qs).length := eqs ▸ ia
    have eq : ((signed s.countOne a ps)[i]'ia).2 = ((signed s.countOne b qs)[i]'ib).2 := by simp [eqs]
    simp only [signed,List.getElem_map,List.getElem_zipIdx,Nat.zero_add] at eq
    simp only [BitVec.getLsbD_ofNat,decide_eq_true inside,Bool.true_and]
    cases ha : a.testBit i <;> cases hb : b.testBit i <;> by_cases m : i < s.countOne <;> simp_all
  have lo := congrArg BitVec.toNat signs
  change a % 2^n = b % 2^n at lo
  rw [Nat.shiftRight_eq_div_pow,Nat.shiftRight_eq_div_pow] at hi
  exact (Nat.mod_add_div a (2^n)).symm.trans (by rw [lo,hi,Nat.mod_add_div])

end ProtogaLattice.Exec.IVC.Lane.AkitaPooledCandidate
