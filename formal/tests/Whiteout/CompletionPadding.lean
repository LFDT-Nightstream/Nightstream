import tests.Whiteout.CompletionProof

/-! # Opening identities at the padded completion points -/

namespace Whiteout.Completion

open ProtogaLattice.Exec.IVC.Lane CompressedArgument ProtogaLattice.Exec.Circuit
open ProtogaLattice.Compression.Lib
attribute [local instance] fact_nonSquare_v1

private def boundary (k : Nat) (tau : List E) (s : E × E) (j : Nat) :=
  eqAt tau j * (if j < k then 0 else if j = k then s.2 else s.1)

private def step (bit : Bool) (t r : E) (s : E × E) : E × E :=
  let zero := (1 - t) * (1 - r)
  let one := t * r
  (s.1 * (zero + one), if bit then one * s.2 else one * s.1 + zero * s.2)

private theorem low (k : Nat) (tau : List E) (t r : E) (s : E × E) :
    bindLow r (boundary k (t :: tau) s) =
      boundary (k / 2) tau (step (k.testBit 0) t r s) := by
  funext i
  simp only [bindLow, boundary, eqAt, step, Nat.testBit_zero, decide_eq_true_eq]
  have even : (2 * i) % 2 = 0 := by omega
  have odd : (2 * i + 1) % 2 = 1 := by omega
  have half : (2 * i) / 2 = i := by omega
  have half' : (2 * i + 1) / 2 = i := by omega
  rw [even, odd, half, half', ite_eq_left rfl, ite_eq_right (by omega)]
  split_ifs <;> first | omega | ring

private def sweep {n : Nat} (k : Nat) (tau r : Chunk n) (s : E × E) :=
  (List.finRange n).foldl (fun u i => step (k.testBit i.val) (tau i) (r i) u) s

private theorem sweep_mle {n : Nat} (k : Nat) (tau r : Chunk n) (s : E × E) (h : k < 2^n) :
    mle (List.ofFn r) (boundary k (List.ofFn tau) s) = (sweep k tau r s).2 := by
  induction n generalizing k s with
  | zero =>
    have eq : k = 0 := by simpa using h
    subst k
    simp [boundary, sweep, mle, fold, eqAt]
  | succ n ih =>
    have half : k / 2 < 2^n := by rw [pow_succ] at h; omega
    rw [List.ofFn_succ, List.ofFn_succ (f := tau), mle_cons, low, ih _ _ _ _ half]
    simp only [sweep, List.finRange_succ, List.foldl_cons, List.foldl_map, Fin.val_zero,
      Fin.val_succ, Nat.testBit_div_two]

def suffixTable (k : Nat) (tau : Chunk 21) (j : Nat) :=
  if j < k then 0 else eqAt (List.ofFn tau) j

theorem suffix_mle (k : Nat) (tau r : Chunk 21) :
    mle (List.ofFn r) (suffixTable k tau) = suffix k tau r := by
  unfold suffix
  split
  · rename_i h
    apply mle_zero_on
    intro i hi
    exact ite_eq_left (lt_of_lt_of_le hi h)
  · rename_i h
    have same : suffixTable k tau = boundary k (List.ofFn tau) (1, 1) := by
      funext i
      simp only [suffixTable, boundary, ite_self, mul_ite, mul_zero, mul_one]
    rw [same, sweep_mle _ _ _ _ (by omega)]
    rfl

structure Columns where
  product : Fin 2 → Nat → E
  z : Nat → E
  aux : Nat → E
  projection : Nat → E
  linearZ : Nat → E
  linearAux : Nat → E

def Columns.tables (w : Columns) (c : Challenges) : Tables where
  product := w.product
  fused := ![w.z, w.aux, w.projection,
    fun i => w.linearZ i + (1 - c.tauGroup) * suffixTable 1410304 c.tauPad i,
    fun i => w.linearAux i + c.tauGroup * suffixTable 1666944 c.tauPad i,
    eqAt (List.ofFn c.tauAux)]

structure Opened (p : Opening.Payload) (c : Challenges) (w : Columns) : Prop where
  product : ∀ i, mle (List.ofFn c.product) (w.product i) = p.completion.product.terminal i
  z : mle (List.ofFn c.fused) w.z = p.completion.fused.terminal 0
  aux : mle (List.ofFn c.fused) w.aux = p.completion.fused.terminal 1
  projection : mle (List.ofFn c.fused) w.projection = c.projectionAt
  linearZ : mle (List.ofFn c.fused) w.linearZ = c.linearZ
  linearAux : mle (List.ofFn c.fused) w.linearAux = c.linearAux

variable {p : Opening.Payload} {c : Challenges} {w : Columns}

theorem Opened.aligned (h : Opened p c w) : Aligned p c (w.tables c) := by
  refine ⟨h.product, ?_⟩
  intro i
  fin_cases i
  · exact h.z
  · exact h.aux
  · exact h.projection
  · change mle _ (fun j => w.linearZ j + (1 - c.tauGroup) * suffixTable 1410304 c.tauPad j) =
      c.linearZ + zPad c
    rw [mle_add, mle_mul_left, h.linearZ, suffix_mle]
    rfl
  · change mle _ (fun j => w.linearAux j + c.tauGroup * suffixTable 1666944 c.tauPad j) =
      c.linearAux + auxPad c
    rw [mle_add, mle_mul_left, h.linearAux, suffix_mle]
    rfl
  · exact mle_eqAt (List.ofFn c.tauAux) (List.ofFn c.fused) (by simp)

theorem transfer_opened (checked : check p c = true) (opened : Opened p c w)
    (good : Good p c (w.tables c)) : Claims p c (w.tables c) :=
  transfer checked opened.aligned good

theorem honest_opened (correct : Claims p c (w.tables c)) (opened : Opened p c w) :
    ∃ a b, check (withRounds p a b) c = true :=
  honest correct opened.aligned

end Whiteout.Completion
