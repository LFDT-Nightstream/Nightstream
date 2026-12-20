import Fresh24Registry
import W24PageExpand
import W24TerminalData

/-! Akita (35). The six folds and the terminal read nested prefixes of the
same paged expansion, even though none of the seven reads needs the full setup. -/

set_option autoImplicit false
set_option maxRecDepth 8192

namespace ProtogaLattice.Akita.Fresh24.Pages
open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Replay
open W24Link (Supply)

abbrev PrefixMatches (s : Supply) (a : Array Fq) (n : ℕ) :=
  ∀ i : Fin (2 ^ 20), i.val < n → s i = (Poly.get a i).toZq

private theorem matches_prefix {whole a : Array Fq} {n : ℕ}
    (pre : a.toList = whole.toList.take n) : PrefixMatches (project whole) a n := by
  intro i lt
  have same : a[i.val]? = whole[i.val]? := by
    rw [← Array.getElem?_toList, pre, List.getElem?_take_of_lt lt, Array.getElem?_toList]
  simp only [project, Poly.get, Array.getD_eq_getD_getElem?, same]

theorem prefix_matches (pub : Public) {s : Supply} (output : replay pub.seed = some s)
    (k : ℕ) (pos : 0 < k) (fits : k ≤ 256) :
    ∃ a, pub.sealed.setupFor (k * Replay.Setup.pageSize) = some a ∧
      a.size = k * Replay.Setup.pageSize ∧ PrefixMatches s a (k * Replay.Setup.pageSize) := by
  obtain ⟨whole, h, rfl⟩ := Option.map_eq_some_iff.mp output
  have eq : (k + (256 - k)) * Replay.Setup.pageSize = 2 ^ 20 := by
    rw [Nat.add_sub_of_le fits]; rfl
  obtain ⟨a, got, size, pre⟩ := firstPages pub.seed k (256 - k) (whole := whole) (by rw [eq]; exact h)
  refine ⟨a, ?_, size, matches_prefix pre⟩
  have nz : 0 < k * Replay.Setup.pageSize := Nat.mul_pos pos (by decide)
  simpa only [Public.setupFor, Public.sealed, Array.size_empty, not_le.mpr nz, ite_false] using got

def counts : Fin 6 → ℕ := ![8, 128, 192, 64, 32, 64]

theorem counts_eq (j : Fin 6) :
    (fold24 j).setupCount = counts j * Replay.Setup.pageSize ∧ 0 < counts j ∧ counts j ≤ 256 := by
  fin_cases j <;> decide +kernel

variable (pub : Public) {s : Supply} (output : replay pub.seed = some s)
include output

theorem fold_match (j : Fin 6) :
    ∀ i : Fin (2 ^ 20), i.val < (fold24 j).setupCount →
      s i = (Poly.get (foldSetup pub.sealed j) i.val).toZq := by
  obtain ⟨eq, pos, fits⟩ := counts_eq j
  obtain ⟨a, got, _, same⟩ := prefix_matches pub output _ pos fits
  unfold foldSetup
  rw [eq, got, Option.getD_some]
  exact same

theorem terminal_match {zMax rice : ℕ} (shape : pub.layout = layout24 zMax rice)
    {full : Array Fq} (found : pub.sealed.setupFor pub.sealed.layout.terminal.setupCount = some full) :
    W24Terminal.Matches s full := by
  have size : pub.sealed.layout.terminal.setupCount = 32 * Replay.Setup.pageSize := by
    rw [Public.sealed_layout, shape]
    change (layout24 0 0).terminal.setupCount = 32 * Replay.Setup.pageSize
    decide +kernel
  rw [size] at found
  obtain ⟨a, got, _, same⟩ := prefix_matches pub output 32 (by decide) (by decide)
  exact Option.some.inj (got.symm.trans found) ▸ same

#audit_axioms ProtogaLattice.Akita.Fresh24.Pages.prefix_matches
#audit_axioms ProtogaLattice.Akita.Fresh24.Pages.fold_match
#audit_axioms ProtogaLattice.Akita.Fresh24.Pages.terminal_match
end ProtogaLattice.Akita.Fresh24.Pages
