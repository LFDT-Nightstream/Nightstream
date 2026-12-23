import ProtogaLattice.Proofs.Compression.Verifier.RefinementAdapters
import ProtogaLattice.Proofs.Compression.Verifier.ScheduledOptimization

/-!
# Simultaneous multi-slice main sum-check and non-lookup deferred zero-chunk substitution

Generalizes main compression sum-check substitution from one lookup slice to arbitrary pairwise-disjoint lookup and non-lookup zero-chunk slices (`ZeroReady`, `AllReady`, `sampleAll_eq`, `multiSlice_optimized_file`).
-/

namespace ProtogaLattice.Compression.Verifier

open ProtogaLattice.Exec ProtogaLattice.Compression.Lib
open ProtogaLattice.Exec.IVC.Lane.CompressedArgument
open Finset

variable {K F : Type} [Field K] [Field F] [DecidableEq F] [Algebra F K]
  {P : Params F K} {c : Fin P.claims} {W V : ℕ → F} {τ : Fin P.lookups → F}

namespace LookupTail

variable {w : Window}

/-- A non-lookup window needs zero witnesses and inverses, with no code or weight check. -/
structure ZeroReady (P : Params F K) (c : Fin P.claims) (w : Window) (W V : ℕ → F) : Prop where
  layout : WellFormed P
  fresh : (P.shape c).lookup = false
  disjoint : Isolated P c
  width : w.bits ≤ (P.shape c).witness.vars
  fits : (w.first + w.count) * 2 ^ w.bits ≤ 2 ^ (P.shape c).witness.vars
  checked : ∀ u < w.count, ∀ j < 2 ^ w.bits, W (w.cell (P.shape c).witness u j) = 0
  support : ∀ k : Fin P.lookups, ∀ y < 2 ^ (P.shape c).witness.vars,
    (P.shape c).witness.offset + y < 2 ^ P.spanVars → inverseOf P V c k y = 0

namespace ZeroReady

variable (r : ZeroReady P c w W V) (st : Statement P) (τ : Fin P.lookups → F) (ch : Challenges P)
include r

omit [Field K] [Algebra F K] [DecidableEq F] in
private theorem aligned (u j : ℕ) :
    (w.start (P.shape c).witness + u) * 2 ^ w.bits + j = w.cell (P.shape c).witness u j := by
  have dvd := dvd_trans (Nat.pow_dvd_pow 2 r.width) (r.layout.witness_fits c).1
  rw [Window.start, Window.cell, add_assoc, add_mul, Nat.div_mul_cancel dvd, add_assoc]

omit [Algebra F K] [DecidableEq F] in
private theorem place_zero (f : Fin P.claims → ℕ → K) {y : ℕ}
    (hy : y < 2 ^ (P.shape c).witness.vars) :
    ∑ d, lookupWeight P d * (P.shape d).witness.place (f d) ((P.shape c).witness.offset + y) = 0 := by
  refine sum_eq_zero fun d _ => ?_
  by_cases tab : (P.shape d).lookup = true
  · have ne : d ≠ c := by rintro rfl; simp [r.fresh] at tab
    have := r.disjoint d ne tab
    rw [Slice.place, ite_eq_right (by omega), mul_zero]
  · simp [lookupWeight, tab]

omit [DecidableEq F] in
theorem chunk {u : ℕ} (hu : u < w.count) (beta : List K) (size : beta.length = w.bits) :
    Chunk (mainTables P st W V τ ch) (w.start (P.shape c).witness + u) beta 0 0 0 0 := by
  have inside (j : ℕ) (hj : j < 2 ^ w.bits) :
      (w.first + u) * 2 ^ w.bits + j < 2 ^ (P.shape c).witness.vars := by
    have step := Nat.mul_le_mul_right (2 ^ w.bits) (show w.first + u + 1 ≤ w.first + w.count by omega)
    rw [add_mul, one_mul] at step
    exact lt_of_lt_of_le (by omega) r.fits
  have inv (j : ℕ) (hj : j < 2 ^ w.bits) (k : Fin P.lookups) :
      inverseTable P V k (w.cell (P.shape c).witness u j) = 0 := by
    unfold inverseTable Window.cell
    split
    · rename_i small
      rw [← add_assoc, show V _ = 0 from r.support k _ (inside j hj) small, map_zero]
    · rfl
  constructor <;> intro j hj <;> rw [size] at hj <;> rw [size, r.aligned]
  · change algebraMap F K (W _) = 0
    rw [r.checked u hu j hj, map_zero]
  · rw [zero_mul]
    exact r.place_zero (fun d y => ch.xi d * eqAt (ch.beta.take (P.shape d).witness.vars) y)
      (inside j hj)
  · change aTable P V ch _ = 0
    exact sum_eq_zero fun k _ => by rw [inv j hj k, mul_zero]
  · change bTable P V τ ch _ = 0
    exact sum_eq_zero fun k _ => by rw [inv j hj k, mul_zero]
  · exact r.place_zero (fun d _ => ch.lam d) (inside j hj)

omit r in
private theorem zero_round (T : Fin 6 → ℕ → K) (n start : ℕ) (point : List K)
    (width : w.bits ≤ n) (fits : (start + w.count) * 2 ^ w.bits ≤ 2 ^ n)
    (chunks : ∀ u < w.count, ∀ beta : List K, beta.length = w.bits →
      Chunk T (start + u) beta 0 0 0 0)
    (inner : point.length < w.bits) :
    deferred T n start w.count point point 0 (w.bits - point.length - 1) 0 0 0 0 =
      combRound n T mainComb point := by
  let rest := List.replicate (w.bits - point.length - 1) (0 : K)
  have size : rest.length = w.bits - point.length - 1 := List.length_replicate
  have bound : (start + w.count) * 2 ^ rest.length ≤ 2 ^ (n - point.length - 1) := by
    apply Nat.le_of_mul_le_mul_right _ (show 0 < 2 ^ (point.length + 1) by positivity)
    rw [mul_assoc, ← pow_add, ← pow_add, show rest.length + (point.length + 1) = w.bits by omega,
      show n - point.length - 1 + (point.length + 1) = n by omega]
    exact fits
  simpa only [size, sum_const_zero] using
    (deferred_eq n start w.count point rest point 0 (fun _ => 0) rfl bound
      (fun u hu => chunks u hu _ (by rw [List.length_append, List.length_cons]; omega)))

omit [DecidableEq F] in
private theorem local_eval (point : List K) (inner : point.length < w.bits) (x : K) :
    let s := (P.shape c).witness
    let t := Scaled.sliceTables (mainTables P st W V τ ch) s
    deferredEval t s.vars w.first w.count point point 0 (w.bits - point.length - 1) 0 0 0 0 x =
      (combRound s.vars t mainComb point).eval x := by
  dsimp only
  rw [← deferred_eval]
  refine congrArg (Polynomial.eval x) (zero_round _ _ _ _ r.width r.fits ?_ inner)
  intro u hu beta size
  have chunk := r.chunk st τ ch hu beta size
  have shift (j : ℕ) : (w.start (P.shape c).witness + u) * 2 ^ beta.length + j =
      (P.shape c).witness.offset + ((w.first + u) * 2 ^ beta.length + j) := by
    rw [size, r.aligned]
    rfl
  constructor <;> intro j hj <;> unfold Scaled.sliceTables <;> rw [← shift]
  · exact chunk.witness j hj
  · exact chunk.equality j hj
  · exact chunk.inverse j hj
  · exact chunk.weighted j hj
  · exact chunk.constant j hj

end ZeroReady
end LookupTail

namespace Scaled

def firstPair (s : Slice) (l : ℕ) : ℕ := s.offset / 2 ^ s.vars * 2 ^ (s.vars - l - 1)

def pairRange (s : Slice) (l : ℕ) : Finset ℕ :=
  Ico (firstPair s l) (firstPair s l + 2 ^ (s.vars - l - 1))

private theorem endpoints {s : Slice} {l n : ℕ} (fits : s.Fits n) (inside : l < s.vars) :
    firstPair s l * 2 ^ (l + 1) = s.offset ∧
    (firstPair s l + 2 ^ (s.vars - l - 1)) * 2 ^ (l + 1) = s.offset + 2 ^ s.vars ∧
    firstPair s l + 2 ^ (s.vars - l - 1) ≤ 2 ^ (n - l - 1) := by
  have h := fits.2.2
  have width : 2 ^ (s.vars - l - 1) * 2 ^ (l + 1) = 2 ^ s.vars := by
    rw [← pow_add, show s.vars - l - 1 + (l + 1) = s.vars by omega]
  have start : firstPair s l * 2 ^ (l + 1) = s.offset := by
    rw [firstPair, mul_assoc, width, Nat.div_mul_cancel fits.1]
  refine ⟨start, by rw [add_mul, start, width], ?_⟩
  apply Nat.le_of_mul_le_mul_right _ (show 0 < 2 ^ (l + 1) by positivity)
  rw [add_mul, start, width, ← pow_add, show n - l - 1 + (l + 1) = n by omega]
  exact fits.2.1

private theorem pairRange_sum (T : Fin 6 → ℕ → K) {n : ℕ} (s : Slice) (point : List K)
    (fits : s.Fits n) (inside : point.length < s.vars) :
    ∑ i ∈ pairRange s point.length, LookupTail.pair (fun j => fold point (T j)) i =
      combRound s.vars (sliceTables T s) mainComb point := by
  apply add_left_cancel (a := outside T n s point)
  rw [← slice_round T n s point fits inside, combRound, cubeSum_eq_sum_range]
  let term := LookupTail.pair (fun j => fold point (T j))
  let a := firstPair s point.length
  let b := a + 2 ^ (s.vars - point.length - 1)
  let m := 2 ^ (n - point.length - 1)
  change (∑ i ∈ range a, term i) + (∑ i ∈ Ico b m, term i) + (∑ i ∈ Ico a b, term i) =
    ∑ i ∈ range m, term i
  rw [add_right_comm, sum_range_add_sum_Ico _ (Nat.le_add_right ..),
    sum_range_add_sum_Ico _ (endpoints fits inside).2.2]

variable {α : Type}

noncomputable def outsideAll (T : Fin 6 → ℕ → K) (n : ℕ) (s : α → Slice)
    (cs : Finset α) (point : List K) : Polynomial K :=
  ∑ i ∈ range (2 ^ (n - point.length - 1)) \ cs.biUnion (fun c => pairRange (s c) point.length),
    LookupTail.pair (fun j => fold point (T j)) i

theorem slice_round_all (T : Fin 6 → ℕ → K) (n : ℕ) (s : α → Slice) (cs : Finset α)
    (point : List K) (fits : ∀ c ∈ cs, (s c).Fits n) (inside : ∀ c ∈ cs, point.length < (s c).vars)
    (apart : ∀ c ∈ cs, ∀ d ∈ cs, c ≠ d → MainLane.Apart (s c) (s d)) :
    combRound n T mainComb point = outsideAll T n s cs point +
      ∑ c ∈ cs, combRound (s c).vars (sliceTables T (s c)) mainComb point := by
  let pairs := fun c => pairRange (s c) point.length
  have ends := fun c hc => endpoints (fits c hc) (inside c hc)
  have sub : cs.biUnion pairs ⊆ range (2 ^ (n - point.length - 1)) := by
    intro i hi
    obtain ⟨c, hc, h⟩ := mem_biUnion.mp hi
    exact mem_range.mpr (lt_of_lt_of_le (mem_Ico.mp h).2 (ends c hc).2.2)
  have disjoint : Set.PairwiseDisjoint (↑cs) pairs := by
    intro c hc d hd ne
    have before (a b : α) (ha : a ∈ cs) (hb : b ∈ cs)
        (le : (s a).offset + 2 ^ (s a).vars ≤ (s b).offset) :
        Disjoint (pairs a) (pairs b) := by
      rw [← (ends a ha).2.1, ← (ends b hb).1] at le
      have stop := Nat.le_of_mul_le_mul_right le (show 0 < 2 ^ (point.length + 1) by positivity)
      exact Finset.disjoint_left.mpr fun _ i j =>
        (not_lt_of_ge (stop.trans (mem_Ico.mp j).1)) (mem_Ico.mp i).2
    exact (apart c hc d hd ne).elim (before c d hc hd) (fun h => (before d c hd hc h).symm)
  have partition := sum_sdiff (f := LookupTail.pair (fun j => fold point (T j))) sub
  rw [sum_biUnion disjoint, sum_congr (s₁ := cs) rfl
    (fun c hc => pairRange_sum T (s c) point (fits c hc) (inside c hc))] at partition
  rw [combRound, cubeSum_eq_sum_range]
  exact partition.symm

end Scaled

namespace MainRounds

open LookupTail

variable {cs : List (Fin P.claims)} {w : Fin P.claims → Window}

structure AllReady (P : Params F K) (cs : List (Fin P.claims)) (w : Fin P.claims → Window)
    (W V : ℕ → F) (τ : Fin P.lookups → F) : Prop where
  nodup : cs.Nodup
  apart : ∀ c ∈ cs, ∀ d ∈ cs, c ≠ d → MainLane.Apart (P.shape c).witness (P.shape d).witness
  ready : ∀ c ∈ cs, (∃ codes, Ready P c (w c) W V τ codes) ∨ ZeroReady P c (w c) W V

def sampleSlice (T : Fin 6 → ℕ → K) (ch : Challenges P) (c : Fin P.claims)
    (tail : Window) (split : ℕ) (inv : K) (point : List K) (x : K) : K :=
  let s := (P.shape c).witness
  let t := Scaled.sliceTables T s
  if (P.shape c).lookup then
    let beta := ch.beta.take s.vars
    match beta.drop point.length with
    | [] => dense t s.vars point x
    | b :: rest =>
      let pre := beta.take point.length
      residual t s.vars tail pre point b (ch.lam c) inv x +
        Scaled.splitSample (min split s.vars) pre point rest (ch.xi c) b x (t 4)
  else if point.length < tail.bits then
    deferredEval t s.vars tail.first tail.count point point 0 (tail.bits - point.length - 1) 0 0 0 0 x
  else dense t s.vars point x

private theorem sampleSlice_eq (r : AllReady P cs w W V τ) (st : Statement P) (ch : Challenges P)
    (split : ℕ) (point : List K) (x : K) (hc : c ∈ cs) (inside : point.length < (P.shape c).witness.vars) :
    let s := (P.shape c).witness
    let T := mainTables P st W V τ ch
    sampleSlice T ch c (w c) split (zeroInverse P τ ch.psi) point x =
      (combRound s.vars (Scaled.sliceTables T s) mainComb point).eval x := by
  dsimp only [sampleSlice]
  rcases r.ready c hc with ⟨codes, look⟩ | zero
  · rw [ite_eq_left look.lookup]
    have same := sample_eq look st ch split point x
    dsimp only [sample, assemble] at same
    rw [Scaled.slice_round _ _ _ _ (look.layout.witness_fits c) inside, Polynomial.eval_add] at same
    split
    · exact dense_eq ..
    · rename_i b rest dropped
      rw [dropped] at same
      simp only [outside_eq] at same
      exact add_left_cancel same
  · rw [zero.fresh, ite_eq_right (by decide)]
    split
    · exact zero.local_eval st τ ch point ‹_› x
    · exact dense_eq ..

def outsideAll (T : Fin 6 → ℕ → K) (n : ℕ) {α : Type} (s : α → Slice) (cs : List α)
    (point : List K) (x : K) : K :=
  let other := (List.range (2 ^ (n - point.length - 1))).filter fun i =>
    cs.all fun c =>
      let start := Scaled.firstPair (s c) point.length
      decide (i < start ∨ start + 2 ^ ((s c).vars - point.length - 1) ≤ i)
  (other.map (pairEval T point x)).sum

private theorem outsideAll_eq (T : Fin 6 → ℕ → K) (n : ℕ) {α : Type} [DecidableEq α]
    (s : α → Slice) (cs : List α) (point : List K) (x : K) :
    outsideAll T n s cs point x = (Scaled.outsideAll T n s cs.toFinset point).eval x := by
  unfold outsideAll Scaled.outsideAll
  dsimp only
  rw [← List.sum_toFinset _ (List.nodup_range.filter _), Polynomial.eval_finsetSum]
  refine sum_congr ?_ fun i _ => (pair_eval T point x i).symm
  ext i
  simp [List.all_eq_true, Scaled.pairRange, imp_iff_not_or]

/-- A slice rejoins the dense pairs once the prefix binds its last coordinate. -/
def sampleAll (P : Params F K) (st : Statement P) (W V : ℕ → F) (τ : Fin P.lookups → F)
    (ch : Challenges P) (cs : List (Fin P.claims)) (w : Fin P.claims → Window)
    (split : ℕ) (point : List K) (x : K) : K :=
  let s := fun c => (P.shape c).witness
  let active := cs.filter fun c => point.length < (s c).vars
  let T := mainTables P st W V τ ch
  let inv := zeroInverse P τ ch.psi
  outsideAll T P.witnessVars s active point x +
    (active.map fun c => sampleSlice T ch c (w c) split inv point x).sum

theorem sampleAll_eq (r : AllReady P cs w W V τ) (st : Statement P) (ch : Challenges P)
    (split : ℕ) (point : List K) (x : K) :
    sampleAll P st W V τ ch cs w split point x =
      (combRound P.witnessVars (mainTables P st W V τ ch) mainComb point).eval x := by
  let s := fun c => (P.shape c).witness
  let active := cs.filter fun c => point.length < (s c).vars
  have mem (c) (hc : c ∈ active.toFinset) : c ∈ cs ∧ point.length < (s c).vars := by
    simpa [active] using hc
  have fits (c) (hc : c ∈ active.toFinset) : (s c).Fits P.witnessVars := by
    rcases r.ready c (mem c hc).1 with ⟨_, h⟩ | h <;> exact h.layout.witness_fits c
  rw [Scaled.slice_round_all _ _ s active.toFinset point fits (fun c h => (mem c h).2)
    (fun c h d hd => r.apart c (mem c h).1 d (mem d hd).1), Polynomial.eval_add,
    Polynomial.eval_finsetSum]
  unfold sampleAll
  dsimp only
  rw [outsideAll_eq, ← List.sum_toFinset _ (r.nodup.filter _)]
  exact congrArg (_ + ·) (sum_congr rfl fun c hc =>
    sampleSlice_eq r st ch split point x (mem c hc).1 (mem c hc).2)

def onlineAll (P : Params F K) (st : Statement P) (W V : ℕ → F) (τ : Fin P.lookups → F)
    (ch : Challenges P) (cs : List (Fin P.claims)) (w : Fin P.claims → Window) (split : ℕ) :
    SumcheckProverC K P.witnessVars :=
  fun _ past => ⟨List.ofFn (cubic (sampleAll P st W V τ ch cs w split (List.ofFn past)))⟩

theorem onlineAll_toSpec (r : AllReady P cs w W V τ) (st : Statement P) (ch : Challenges P)
    (split : ℕ) (i : Fin P.witnessVars) (past : Fin i → K) (six : (6 : K) ≠ 0) :
    (onlineAll P st W V τ ch cs w split).toSpec i past =
      combRound P.witnessVars (mainTables P st W V τ ch) mainComb (List.ofFn past) := by
  have truth := combRound_truth P.witnessVars 3 (mainTables P st W V τ ch) mainComb mainComb_degree
  rw [SumcheckProverC.toSpec, onlineAll, toPoly_ofFn, funext (sampleAll_eq r st ch split (List.ofFn past))]
  exact cubic_eq _ (truth.degree _ (by rw [List.length_ofFn]; exact i.isLt)) six

end MainRounds

namespace MainLane

open LookupTail ProtogaLattice.Math ProtogaLattice.Compression.Algebra
attribute [local instance] Circuit.fact_nonSquare_v1
local notation "q" => ProtogaLattice.Params.v1Modulus

private theorem fresh_support {P : Params Base E} (W : ℕ → Base) (τ : Fin P.lookups → Base)
    (c : Fin P.claims) (fresh : (P.shape c).lookup = false) (isolated : Isolated P c)
    (k : Fin P.lookups) (y : ℕ) (hy : y < 2 ^ (P.shape c).witness.vars)
    (small : (P.shape c).witness.offset + y < 2 ^ P.spanVars) :
    inverseOf P (inverses P W τ) c k y = 0 := by
  let i := (P.shape c).witness.offset + y
  unfold inverseOf inverses
  dsimp only
  rw [add_assoc, Nat.add_comm _ i, Nat.add_mul_div_right _ _ (by positivity), Nat.div_eq_of_lt small,
    zero_add, dite_eq_left k.isLt, Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt small]
  refine ite_eq_right ?_
  rintro ⟨d, tab, lo, hi⟩
  have ne : d ≠ c := by rintro rfl; simp [fresh] at tab
  have := isolated d ne tab
  omega

namespace Batch

variable {κ ℓ₀ ℓ₁ ℓz s n : ℕ} (B : Batch κ ℓ₀ ℓ₁ ℓz s n)
  (τ : Fin B.params.lookups → Base)
  (cs : List (Fin n)) (bits : ℕ)

variable (packed : Packed B.layout (ℓ₀ + ℓ₁) B.bound B.table)
  (norm : ∀ d, B.table d = true → (negaNorm q (2 ^ ℓ₀)).vecNorm (B.witness d) ≤ B.bound d)
  (small : ∀ d, B.table d = true → 2 * B.bound d < q)

/-- On a fresh slice the constant code makes the suffix test depend only on the witness. -/
noncomputable def windows (c : Fin n) : Window :=
  let w := window (B.layout.witness c).vars bits
  let code := if B.table c then codes (B.bound c) B.W else fun _ => B.bound c
  w.select (B.params.shape c) B.W code

include packed norm small in
theorem allReady (nodup : cs.Nodup) :
    MainRounds.AllReady B.params cs (B.windows bits) B.W (inverses B.params B.W τ) τ := by
  refine ⟨nodup, fun c _ d _ ne => packed.separate c d ne.symm, ?_⟩
  intro c _
  change Fin n at c
  by_cases tab : B.table c = true
  · left
    rw [windows, ite_eq_left tab]
    exact ⟨_, (B.eligible τ c bits packed norm small tab).select B.W⟩
  right
  rw [windows, ite_eq_right tab]
  let w := window (B.layout.witness c).vars bits
  let code := fun _ : ℕ => B.bound c
  have isolated : Isolated B.params c := fun d ne _ => packed.separate c d ne
  have fresh : (B.params.shape c).lookup = false := Bool.eq_false_iff.mpr tab
  refine ⟨B.wellFormed packed, fresh, isolated, min_le_right .., ?_, ?_,
    fresh_support B.W τ c fresh isolated⟩
  · have count := (activeCount_spec (w.zeroChunk (B.params.shape c) B.W code) w.count).1
    change ((w.select (B.params.shape c) B.W code).first + (w.select (B.params.shape c) B.W code).count)
      * 2 ^ w.bits ≤ 2 ^ (B.layout.witness c).vars
    simp only [Window.select, add_assoc, Nat.add_sub_of_le count]
    simp only [w, window, zero_add, ← pow_add, Nat.sub_add_cancel (min_le_right ..), le_refl]
  · have checked := w.select_checked (B.params.shape c) B.W code
    simp only [Window.checked, Window.zeroChunk, List.all_eq_true, List.mem_range, decide_eq_true_eq] at checked
    exact fun u hu j hj => (checked u hu j hj).1

end Batch
end MainLane
end ProtogaLattice.Compression.Verifier

namespace ProtogaLattice.Exec.IVC.Lane.CompressedArgument.Registered.Inputs

open Circuit Compression.Verifier Compression.Lib Compression.Algebra
open CompressedTranscript Online CompressedVerifiedFile
open ScheduledFile (pinnedSeed)
attribute [local instance] fact_nonSquare_v1
attribute [local irreducible] Duplex.hash LaneIVC.pp deriveKey
local notation "q" => ProtogaLattice.Params.v1Modulus

variable {e k : ℕ} (x : Inputs e k) (wr wf : Fin k → Fin (2^19) → RqC q 64)

local notation "P" => x.setup.argParams x.steps
local notation "B" => batch x.size pinnedSeed x.blocks x.spans x.setup x.runs wr wf

noncomputable def splitMainAll (ok : x.Honest wr wf)
    (cs : List (Fin (claimCount x.steps))) (nodup : cs.Nodup) (bits split : ℕ)
    (f : Fin k → FreshDraws) (w : Weights (claimCount x.steps) (tableSpan (List.ofFn x.steps))) :
    SumcheckProverC.Replacement ((x.prover wr wf).main f w) :=
  let z := B f
  let τ := lookupPoint P rfl w
  let ch := mainPoint P rfl w
  let V := MainLane.inverses P z.W τ
  let r := MainRounds.onlineAll P z.statement z.W V τ ch cs (z.windows bits) split
  MainRounds.ofToSpec (p := r) (by
    have packed := CompressedSchedule.packed x.size pinnedSeed x.blocks x.spans x.steps x.row x.selected
    have norm := (witnesses x.size pinnedSeed x.blocks x.spans x.setup x.runs wr wf f ok.running ok.fresh).2
    have ready := z.allReady τ cs bits packed norm (fun i _ => x.bound_small i) nodup
    exact fun i past => MainRounds.onlineAll_toSpec ready z.statement ch split i past (by decide))

theorem multiSlice_optimized_file (ok : x.Honest wr wf) (regular : x.Regular wr wf)
    (cs : List (Fin (claimCount x.steps))) (nodup : cs.Nodup) (bits split : ℕ) :
    let p := x.prover wr wf
    let data := x.bytes (p.replace { p.unchanged with
      main := x.splitMainAll wr wf ok cs nodup bits split })
    data = x.bytes p ∧ CompressedVerifiedFile.read x.st x.key x.pp data = some (x.file wr wf) ∧
      x.Passes (x.file wr wf) :=
  ⟨x.bytes_eq wr wf _, x.read_passing wr wf _ ok regular⟩

end ProtogaLattice.Exec.IVC.Lane.CompressedArgument.Registered.Inputs
