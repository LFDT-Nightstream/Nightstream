import ProtogaLattice.Implementation.Compression.Akita.Fold.Response
import Mathlib.Data.Nat.Choose.Basic

/-!
# The 129-bit signed sparse challenges of the pinned Akita root groups

Akita d50f700, `akita-challenges/src/sampler/stream.rs`. The key30 root groups
use 31 coefficients of magnitude one in dimension 128. Their packing method
selects the unfiltered shell. A candidate's low 31 bits give the signs in
ascending position order. Its high 98 bits rank the support in colex order.
-/

namespace ProtogaLattice.Exec.IVC.Lane.AkitaSparseGroup

def unrank : (n k rank : ℕ) → List ℕ
  | 0, _, _ => []
  | _ + 1, 0, _ => []
  | n + 1, k + 1, rank =>
    if rank < n.choose (k + 1) then unrank n (k + 1) rank
    else n :: unrank n k (rank - n.choose (k + 1))

def colex : List ℕ → ℕ
  | [] => 0
  | n :: ns => n.choose (ns.length + 1) + colex ns

theorem unrank_spec (n k rank : ℕ) (below : rank < n.choose k) :
    let support := unrank n k rank
    support.length = k ∧ (∀ j ∈ support, j < n) ∧ support.Pairwise (· > ·) ∧ colex support = rank := by
  induction n generalizing k rank with
  | zero =>
    cases k <;> simp_all [unrank, colex]
  | succ n ih =>
    cases k with
    | zero => simp_all [unrank, colex]
    | succ k =>
      rw [Nat.choose_succ_succ] at below
      change rank < n.choose k + n.choose (k + 1) at below
      simp only [unrank]
      split
      next small =>
        obtain ⟨size, bound, order, value⟩ := ih _ _ small
        exact ⟨size, fun j mem => Nat.lt_succ_of_lt (bound j mem), order, value⟩
      next large =>
        obtain ⟨size, bound, order, value⟩ :=
          ih k (rank - n.choose (k + 1)) (by omega)
        refine ⟨by simp [size], ?_, List.pairwise_cons.mpr ⟨bound,order⟩, ?_⟩
        · intro j mem
          rcases List.mem_cons.mp mem with rfl | tail
          · exact Nat.lt_succ_self _
          · exact Nat.lt_succ_of_lt (bound j tail)
        · simp only [colex,size,value]
          omega

structure Challenge where
  positions : List ℕ
  signs : BitVec 31
  count : positions.length = 31
  inside : ∀ j ∈ positions, j < 128
  ordered : positions.Pairwise (· < ·)

def Challenge.signed (c : Challenge) : List (ℕ × Int) :=
  c.positions.zipIdx.map fun (p,i) => (p, if c.signs.getLsbD i then -1 else 1)

def Challenge.ambient (c : Challenge) (dimension : ℕ) : List (ℕ × Int) :=
  c.signed.map fun (p, a) => (p * (dimension / 128), a)

theorem Challenge.signed_count (c : Challenge) : c.signed.length = 31 := by
  simp [signed, c.count]

theorem Challenge.signed_positions (c : Challenge) : c.signed.map Prod.fst = c.positions := by
  simp [signed, List.map_map, Function.comp_def]

theorem Challenge.unit_coefficients (c : Challenge) (e : ℕ × Int) (mem : e ∈ c.signed) :
    e.2 = 1 ∨ e.2 = -1 := by
  obtain ⟨⟨p,i⟩,_,rfl⟩ := List.mem_map.mp mem
  by_cases h : c.signs.getLsbD i <;> simp [h]

theorem Challenge.signed_injective : Function.Injective Challenge.signed := by
  intro c d same
  have positions : c.positions = d.positions := by simpa only [signed_positions] using congrArg (List.map Prod.fst) same
  have signs : c.signs = d.signs := by
    apply BitVec.eq_of_getLsbD_eq
    intro i hi
    have hc : i < c.signed.length := by rw [c.signed_count]; exact hi
    have hd : i < d.signed.length := by rw [d.signed_count]; exact hi
    have eq : (c.signed[i]'hc).2 = (d.signed[i]'hd).2 := by simp [same]
    simp only [signed, List.getElem_map, List.getElem_zipIdx, Nat.zero_add] at eq
    cases h₁ : c.signs.getLsbD i <;> cases h₂ : d.signs.getLsbD i <;> simp_all
  cases c
  cases d
  congr

theorem rank_room : 2^98 ≤ Nat.choose 128 31 := by
  rw [Nat.choose_eq_fast_choose]
  decide

theorem rank_below (code : Fin (2^129)) : code.val / 2^31 < Nat.choose 128 31 :=
  lt_of_lt_of_le ((Nat.div_lt_iff_lt_mul (show 0 < 2^31 by decide)).mpr
    (show code.val < 2^98 * 2^31 from code.isLt)) rank_room

def candidate (code : Fin (2^129)) : Challenge :=
  let rank := code.val / 2^31
  let spec := unrank_spec 128 31 rank (rank_below code)
  ⟨(unrank 128 31 rank).reverse, BitVec.ofNat 31 code.val, by simpa using spec.1,
    by simpa using spec.2.1, by simpa only [List.pairwise_reverse] using spec.2.2.1⟩

theorem candidate_rank (code : Fin (2^129)) :
    colex (candidate code).positions.reverse = code.val / 2^31 := by
  simp only [candidate, List.reverse_reverse]
  exact (unrank_spec 128 31 _ (rank_below code)).2.2.2

theorem candidate_injective : Function.Injective candidate := by
  intro a b same
  have hi := congrArg (fun c => colex c.positions.reverse) same
  change colex (candidate a).positions.reverse = colex (candidate b).positions.reverse at hi
  rw [candidate_rank,candidate_rank] at hi
  have lo : a.val % 2^31 = b.val % 2^31 := congrArg (fun c => c.signs.toNat) same
  apply Fin.ext
  calc a.val = a.val % 2^31 + 2^31 * (a.val / 2^31) := (Nat.mod_add_div ..).symm
       _ = b.val % 2^31 + 2^31 * (b.val / 2^31) := by rw [lo,hi]
       _ = b.val := Nat.mod_add_div ..

def signedCandidate (code : Fin (2^129)) := (candidate code).signed

theorem signed_candidate_injective : Function.Injective signedCandidate := by
  intro a b same
  exact candidate_injective (Challenge.signed_injective (a₁ := candidate a) (a₂ := candidate b) same)

def messageBytes (count : ℕ) := 8 * ((129 * count + 63) / 64)

def readCode (bytes : Array UInt8) (i : ℕ) : Fin (2^129) :=
  let firstBit := i * 129
  let offset := firstBit / 8
  let chunk := (bytes.extract offset (offset + 17)).foldr (fun byte acc => byte.toNat + acc * 256) 0
  ⟨(chunk >>> (firstBit % 8)) % 2^129, Nat.mod_lt _ (by decide)⟩

def decode (count : ℕ) (bytes : List UInt8) : Option (Fin count → Challenge) :=
  if bytes.length = messageBytes count then
    let source := bytes.toArray
    some (fun i => candidate (readCode source i))
  else none

theorem decode_iff (count : ℕ) (bytes : List UInt8) (draws : Fin count → Challenge) :
    decode count bytes = some draws ↔
      bytes.length = messageBytes count ∧ ∀ i, draws i = candidate (readCode bytes.toArray i) := by
  by_cases size : bytes.length = messageBytes count
  · rw [decode, ite_eq_left size, Option.some.injEq, and_iff_right size]
    constructor
    · rintro rfl i
      rfl
    · intro h
      exact (funext h).symm
  · simp [decode,size]

open CompressedProfile

def rootChallenges (w v : Profile) (response : AkitaFoldResponse.Response) (i : Fin 3) :
    Fin ((![key30,w,v] i).geometry.blocks) → Challenge :=
  let source := ((AkitaFoldResponse.groups w v response).messages i).toArray
  fun j => candidate (readCode source j)

theorem root_decoded (w v : Profile) (response : AkitaFoldResponse.Response) (i : Fin 3) :
    decode ((![key30,w,v] i).geometry.blocks) ((AkitaFoldResponse.groups w v response).messages i) =
      some (rootChallenges w v response i) :=
  (decode_iff ..).mpr ⟨AkitaFoldResponse.group_lengths w v response i, fun _ => rfl⟩

end ProtogaLattice.Exec.IVC.Lane.AkitaSparseGroup
