import W24PageModel
import NightstreamFPrime.Spec.Compression.Akita.Replay.SamplerFairField
import tests.Meta.AxiomAudit

set_option autoImplicit false
namespace ProtogaLattice.Akita.Fresh24.Pages
open NightstreamFPrime.Spec
open NightstreamFPrime.Spec.Compression.Akita
open AjtaiSetupV1 AjtaiSetupV1.Rejection
open Replay (Fq)

def candidate (seed : ByteArray) (j n i : ℕ) : UInt64 :=
  Replay.Setup.word (Replay.Setup.shake256 (Replay.Setup.pageHeader seed j) (8 * (n + 64))) (8 * i)

def block (seed : ByteArray) (j n : ℕ) (i : Fin (n + 64)) : Word :=
  ⟨(candidate seed j n i).toNat, UInt64.toNat_lt _⟩

def blocks (seed : ByteArray) : Blocks := fun j => block seed j 4096

private def accepted (seed : ByteArray) (j n : ℕ) :=
  (((List.range (n + 64)).filterMap fun i => Fq.ofWord? (candidate seed j n i)).take n).toArray

private theorem page_loop (seed : ByteArray) (j n : ℕ) :
    Replay.Setup.page seed j n =
      if (accepted seed j n).size = n then some (accepted seed j n) else none := by
  unfold Replay.Setup.page
  dsimp only
  rw [Std.Legacy.Range.forIn_eq_forIn_range',
    Replay.forIn_first (fun i => Fq.ofWord? (candidate seed j n i)) n _
      (fun i s size => by simp [size])
      (fun i s a size found => by unfold candidate at found; simp [size, found])
      (fun i s size found => by unfold candidate at found; simp [size, found]) _ _ (Nat.zero_le _)]
  simp [accepted, candidate, Std.Legacy.Range.size, List.range_eq_range']

private theorem filter_values (f : ℕ → UInt64) (l : List ℕ) :
    (l.filterMap (fun i => Fq.ofWord? (f i))).map (fun a => a.word.toNat) =
      keptWords (l.map fun i => (f i).toNat) := by
  induction l with
  | nil => rfl
  | cons i rest ih =>
    by_cases h : (f i).toNat < fieldModulus
    · rw [List.filterMap_cons_some (b := ⟨f i⟩) (by simp [Fq.ofWord?, h]), List.map_cons, ih]
      simp [keptWords, h]
    · rw [List.filterMap_cons_none (by simp [Fq.ofWord?, h]), ih]
      simp [keptWords, h]

private theorem values (seed : ByteArray) (j n : ℕ) :
    (accepted seed j n).toList.map (fun a => a.word.toNat) =
      (keptWords (words (block seed j n))).take n := by
  have eq : words (block seed j n) =
      (List.range (n + 64)).map fun i => (candidate seed j n i).toNat := by
    unfold words
    apply List.ext_getElem
    · simp
    · intros
      rw [List.getElem_ofFn, List.getElem_map, List.getElem_range]
      rfl
  rw [accepted, List.toList_toArray, List.map_take, filter_values, eq]

theorem page_iff (seed : ByteArray) (j n : ℕ) :
    (∃ a, Replay.Setup.page seed j n = some a) ↔ ¬StreamFallback n (block seed j n) := by
  have length := congrArg List.length (values seed j n)
  rw [List.length_map, Array.length_toList, List.length_take] at length
  rw [page_loop, StreamFallback]
  split
  · exact iff_of_true ⟨_, rfl⟩ (by omega)
  · exact iff_of_false (by rintro ⟨_, h⟩; cases h) (by omega)

structure PageResult (seed : ByteArray) (j n : ℕ) (a : Array Fq) : Prop where
  size : a.size = n
  value : ∀ i : Fin n, (a[i.val]'(by rw [size]; exact i.isLt)).word.toNat =
    (streamElement (block seed j n) i).val

theorem page_result {seed : ByteArray} {j n : ℕ} {a : Array Fq}
    (read : Replay.Setup.page seed j n = some a) : PageResult seed j n a := by
  have long : n ≤ (keptWords (words (block seed j n))).length :=
    not_lt.mp ((page_iff seed j n).mp ⟨a, read⟩)
  rw [page_loop] at read
  split at read
  · rename_i size
    cases read
    refine ⟨size, fun i => ?_⟩
    have idx := i.isLt.trans_le long
    have h := congrArg (fun l => l[i.val]?) (values seed j n)
    simp only [List.getElem?_map, Array.getElem?_toList, Array.getElem?_eq_getElem
      (by rw [size]; exact i.isLt), Option.map_some, List.getElem?_take, ite_eq_left i.isLt,
      List.getElem?_eq_getElem idx, Option.some.injEq] at h
    exact h.trans (keptCoefficientNat_of_kept _ _ idx).symm
  · cases read

theorem PageResult.lift {seed : ByteArray} {j n : ℕ} {a : Array Fq}
    (h : PageResult seed j n a) (i : Fin n) :
    (a[i.val]'(by rw [h.size]; exact i.isLt)).toZq = Setup.expand (block seed j n) i := by
  rw [Fq.toZq, h.value i, Setup.expand]
  exact ZMod.natCast_zmod_val (ZMod.finEquiv fieldModulus (streamElement (block seed j n) i))

theorem blocks_eq (seed : ByteArray) (j : Fin 256) (i : Fin 4160) :
    (blocks seed j i).val =
      (Replay.Setup.word (Replay.Setup.shake256 (Replay.Setup.pageHeader seed j) 33280)
        (8 * i.val)).toNat := rfl

theorem full_page (seed : ByteArray) (j : Fin 256) :
    (∃ a, Replay.Setup.page seed j 4096 = some a ∧ a.size = 4096 ∧
      ∀ i : Fin 4096, ∃ h : i.val < a.size,
        (a[i.val]'h).word.toNat = (streamElement (blocks seed j) i).val ∧
        (a[i.val]'h).toZq = Setup.expand (blocks seed j) i) ↔
      ¬StreamFallback 4096 (blocks seed j) := by
  refine Iff.trans ?_ (page_iff seed j 4096)
  constructor
  · rintro ⟨a, found, _⟩
    exact ⟨a, found⟩
  · rintro ⟨a, found⟩
    have h := page_result found
    exact ⟨a, found, h.size, fun i => ⟨by rw [h.size]; exact i.isLt, h.value i, h.lift i⟩⟩

#audit_axioms ProtogaLattice.Akita.Fresh24.Pages.blocks_eq
#audit_axioms ProtogaLattice.Akita.Fresh24.Pages.full_page
#audit_axioms ProtogaLattice.Akita.Fresh24.Pages.page_iff
#audit_axioms ProtogaLattice.Akita.Fresh24.Pages.page_result
#audit_axioms ProtogaLattice.Akita.Fresh24.Pages.PageResult.lift

end ProtogaLattice.Akita.Fresh24.Pages
