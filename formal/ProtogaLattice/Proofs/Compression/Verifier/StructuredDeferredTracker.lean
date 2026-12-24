import ProtogaLattice.Proofs.Compression.Verifier.StructuredTracker

/-! # Deferred zero-chunk tracker and histogram-binned dispatch

Models Rust's `ScaledTracker.deferred_chunks` initialization, split-round constant rebuild,
zero-extended dictionary lookup (`dictAt`), and runtime `dictLen ≤ 2048 ∧ 64 ≤ 2 ^ split`
histogram-binned dispatch (`trackerBindDeferredDispatch`) in
`crates/protogalattice/src/compress/sumcheck/structured.rs`, proving exact equality with
`trackerInit` and `trackerBind`.
-/

namespace ProtogaLattice.Compression.Verifier

open ProtogaLattice.Exec ProtogaLattice.Compression.Lib
open Finset hiding fold fold_const

variable {K : Type} [Field K]


/-- Zero-extended dictionary lookup: codes `≥ dictLen` (such as Rust's `lookup::OUTSIDE`)
contribute `0`, matching Rust's `scaled.get(code).copied()`. -/
def dictAt (dictLen : ℕ) (scaled : ℕ → K) (code : ℕ) : K :=
  if code < dictLen then scaled code else 0

/-- `trackerInit` depends only on `table` entries strictly below `2 ^ beta.length`. -/
theorem trackerInit_congr (split : ℕ) (beta : List K) (xi : K) {t₁ t₂ : ℕ → K}
    (hSplit : split ≤ beta.length) (h : ∀ j < 2 ^ beta.length, t₁ j = t₂ j) :
    trackerInit split beta xi t₁ = trackerInit split beta xi t₂ := by
  unfold trackerInit
  split_ifs with h0
  · congr 1
    exact cache_congr h
  · congr 1
    refine cache_congr fun u hu => ?_
    rw [dot_eq, dot_eq]
    refine mle_congr (beta.drop split) fun hi hhi => ?_
    rw [List.length_drop] at hhi
    have hBound : u + 2 ^ split * hi < 2 ^ beta.length := by
      have hPow : 2 ^ split * 2 ^ (beta.length - split) = 2 ^ beta.length := by
        rw [← pow_add, Nat.add_sub_of_le hSplit]
      rw [← hPow]
      calc u + 2 ^ split * hi
          < 2 ^ split + 2 ^ split * hi := Nat.add_lt_add_right hu _
        _ = 2 ^ split * (hi + 1) := by ring
        _ ≤ 2 ^ split * 2 ^ (beta.length - split) := Nat.mul_le_mul_left _ hhi
    exact h _ hBound

/-- `trackerBind` depends only on `table` entries strictly below `2 ^ beta.length`. -/
theorem trackerBind_congr (split : ℕ) (beta : List K) {t₁ t₂ : ℕ → K}
    (hSplit : split ≤ beta.length) (h : ∀ j < 2 ^ beta.length, t₁ j = t₂ j)
    (point : List K) (st : TrackerState K) (b x : K) :
    trackerBind split beta t₁ point st b x = trackerBind split beta t₂ point st b x := by
  unfold trackerBind
  dsimp only
  by_cases hNext : point.length + 1 = split
  · simp only [ite_eq_left hNext]
    congr 1
    refine cache_congr fun hi hhi => ?_
    rw [dot_eq, dot_eq]
    refine mle_congr (point ++ [x]) fun u hu => ?_
    have hLen : (point ++ [x]).length = split := by simp [hNext]
    rw [hLen] at hu
    have hBound : u + 2 ^ split * hi < 2 ^ beta.length := by
      have hPow : 2 ^ split * 2 ^ (beta.length - split) = 2 ^ beta.length := by
        rw [← pow_add, Nat.add_sub_of_le hSplit]
      rw [← hPow]
      calc u + 2 ^ split * hi
          < 2 ^ split + 2 ^ split * hi := Nat.add_lt_add_right hu _
        _ = 2 ^ split * (hi + 1) := by ring
        _ ≤ 2 ^ split * 2 ^ (beta.length - split) := Nat.mul_le_mul_left _ hhi
    exact h _ hBound
  · simp only [ite_eq_right hNext]

/-- Chunk-constancy precondition for `ScaledTracker.deferred_chunks`: every cell in a deferred
`2^blockVars`-cell chunk holds the declared constant `z`. -/
def DeferredChunkConst (blockVars vars : ℕ) (table : ℕ → K) (deferred : ℕ → Option K) : Prop :=
  ∀ c < 2 ^ (vars - blockVars), ∀ z, deferred c = some z →
    ∀ j < 2 ^ blockVars, table (c * 2 ^ blockVars + j) = z

/-- `ScaledTracker::new` with `deferred_chunks`: deferred chunks are factored out into a single
`deferredConst` added to every low-table entry rather than scanning their cells. -/
def trackerInitDeferred (split blockVars : ℕ) (beta : List K) (xi : K) (table : ℕ → K)
    (deferred : ℕ → Option K) : TrackerState K :=
  if split = 0 then trackerInit split beta xi table
  else
    let eqHi := cache (beta.length - split) (eqAt (beta.drop split))
    let numChunks := 2 ^ (beta.length - blockVars)
    let rowsPerChunk := 2 ^ (blockVars - split)
    let deferredConst := ∑ c ∈ range numChunks,
      match deferred c with
      | some z => z * ∑ r ∈ range rowsPerChunk, readCell eqHi (c * rowsPerChunk + r)
      | none => 0
    ⟨xi, cache split fun u =>
      (∑ c ∈ range numChunks,
        match deferred c with
        | some _ => 0
        | none => ∑ r ∈ range rowsPerChunk,
            readCell eqHi (c * rowsPerChunk + r) * table (u + 2 ^ split * (c * rowsPerChunk + r))) +
      deferredConst⟩

/-- `trackerInitDeferred` produces the exact same `TrackerState` as `trackerInit`. -/
theorem trackerInitDeferred_eq (split blockVars : ℕ) (beta : List K) (xi : K) (table : ℕ → K)
    (deferred : ℕ → Option K) (hSplit : split < blockVars) (hBlock : blockVars ≤ beta.length)
    (hConst : DeferredChunkConst blockVars beta.length table deferred) :
    trackerInitDeferred split blockVars beta xi table deferred =
      trackerInit split beta xi table := by
  by_cases hs0 : split = 0
  · simp [trackerInitDeferred, hs0]
  · simp only [trackerInitDeferred, trackerInit, ite_eq_right hs0]
    congr 1
    refine cache_congr fun u hu => ?_
    rw [dot_eq, mle_eq_cubeSum, cubeSum_eq_sum_range, List.length_drop]
    have hPow : 2 ^ (beta.length - split) =
        2 ^ (blockVars - split) * 2 ^ (beta.length - blockVars) := by
      rw [← pow_add, show (blockVars - split) + (beta.length - blockVars) =
        beta.length - split by omega]
    rw [hPow, Algebra.sum_range_mul, ← sum_add_distrib]
    refine sum_congr rfl fun c hc => ?_
    have hcLt : c < 2 ^ (beta.length - blockVars) := mem_range.mp hc
    have hRead : ∀ r ∈ range (2 ^ (blockVars - split)),
        readCell (cache (beta.length - split) (eqAt (beta.drop split)))
          (c * 2 ^ (blockVars - split) + r) =
        eqAt (beta.drop split) (2 ^ (blockVars - split) * c + r) := by
      intro r hr
      have hrLt : r < 2 ^ (blockVars - split) := mem_range.mp hr
      have hIdx : c * 2 ^ (blockVars - split) + r < 2 ^ (beta.length - split) := by
        rw [hPow]
        calc c * 2 ^ (blockVars - split) + r
            < c * 2 ^ (blockVars - split) + 2 ^ (blockVars - split) := Nat.add_lt_add_left hrLt _
          _ = 2 ^ (blockVars - split) * (c + 1) := by ring
          _ ≤ 2 ^ (blockVars - split) * 2 ^ (beta.length - blockVars) :=
              Nat.mul_le_mul_left _ hcLt
      rw [read_cache _ hIdx, Nat.mul_comm c _]
    cases hd : deferred c with
    | none =>
      rw [add_zero]
      refine sum_congr rfl fun r hr => ?_
      rw [hRead r hr, Nat.mul_comm c _]
    | some z =>
      dsimp only
      rw [zero_add, mul_sum]
      refine sum_congr rfl fun r hr => ?_
      have hrLt : r < 2 ^ (blockVars - split) := mem_range.mp hr
      have hSplitPow : 2 ^ split * 2 ^ (blockVars - split) = 2 ^ blockVars := by
        rw [← pow_add, Nat.add_sub_of_le hSplit.le]
      have hCell : u + 2 ^ split * (2 ^ (blockVars - split) * c + r) =
          c * 2 ^ blockVars + (u + 2 ^ split * r) := by
        calc u + 2 ^ split * (2 ^ (blockVars - split) * c + r)
            = c * (2 ^ split * 2 ^ (blockVars - split)) + (u + 2 ^ split * r) := by ring
          _ = c * 2 ^ blockVars + (u + 2 ^ split * r) := by rw [hSplitPow]
      have hOff : u + 2 ^ split * r < 2 ^ blockVars := by
        rw [← hSplitPow]
        calc u + 2 ^ split * r
            < 2 ^ split + 2 ^ split * r := Nat.add_lt_add_right hu _
          _ = 2 ^ split * (r + 1) := by ring
          _ ≤ 2 ^ split * 2 ^ (blockVars - split) := Nat.mul_le_mul_left _ hrLt
      rw [hRead r hr, hCell, hConst c hcLt z hd _ hOff, mul_comm]

/-- Histogram-binned dot product (`ScaledTracker::bind` when `scaled.len() ≤ 2048`): accumulates
equality weights into per-code bins and multiplies each bin once by `scaled[code]`. Codes
`≥ dictLen` (such as `lookup::OUTSIDE`) are skipped, matching `dictAt`. -/
def binnedDot (dictLen bits : ℕ) (codes : ℕ → ℕ) (scaled weights : ℕ → K) : K :=
  ∑ k ∈ range dictLen,
    (∑ u ∈ (range (2 ^ bits)).filter (fun u => codes u = k), weights u) * scaled k

/-- `binnedDot` equals the direct zero-extended sum `∑ u, weights u * dictAt dictLen scaled (codes u)`
for arbitrary (possibly out-of-range) code arrays. -/
theorem binnedDot_eq (dictLen bits : ℕ) (codes : ℕ → ℕ) (scaled weights : ℕ → K) :
    binnedDot dictLen bits codes scaled weights =
      ∑ u ∈ range (2 ^ bits), weights u * dictAt dictLen scaled (codes u) := by
  rw [← sum_filter_add_sum_filter_not (range (2 ^ bits)) (fun u => codes u < dictLen)]
  have hZero : ∑ u ∈ (range (2 ^ bits)).filter (fun u => ¬ codes u < dictLen),
      weights u * dictAt dictLen scaled (codes u) = 0 :=
    sum_eq_zero fun u hu => by
      have hge : ¬ codes u < dictLen := (mem_filter.mp hu).2
      simp [dictAt, hge]
  rw [hZero, add_zero]
  have hMaps : ∀ u ∈ (range (2 ^ bits)).filter (fun u => codes u < dictLen),
      codes u ∈ range dictLen := fun u hu => mem_range.mpr (mem_filter.mp hu).2
  rw [← sum_fiberwise_of_maps_to hMaps]
  unfold binnedDot
  refine sum_congr rfl fun k hk => ?_
  have hlt : k < dictLen := mem_range.mp hk
  have hFilt : ((range (2 ^ bits)).filter (fun u => codes u < dictLen)).filter
      (fun u => codes u = k) =
      (range (2 ^ bits)).filter (fun u => codes u = k) := by
    ext u
    simp only [mem_filter]
    exact ⟨fun ⟨⟨h1, _⟩, h3⟩ => ⟨h1, h3⟩, fun ⟨h1, h3⟩ => ⟨⟨h1, h3 ▸ hlt⟩, h3⟩⟩
  rw [hFilt, sum_mul]
  refine sum_congr rfl fun u hu => ?_
  have hEq : codes u = k := (mem_filter.mp hu).2
  rw [hEq, dictAt, ite_eq_left hlt]

/-- `ScaledTracker::bind` with `deferred_chunks`: at `next = split`, any high-table row `h` whose
chunk `h / 2^(blockVars - split)` is deferred returns its constant `z` directly. -/
def trackerBindDeferred (split blockVars : ℕ) (beta : List K) (table : ℕ → K)
    (deferred : ℕ → Option K) (point : List K) (t : TrackerState K) (b x : K) : TrackerState K :=
  let next := point.length + 1
  if next = split then
    let low := dot (point ++ [x])
    let rowsPerChunk := 2 ^ (blockVars - split)
    ⟨t.factor * ((1 - x) * (1 - b) + x * b),
      cache (beta.length - split) fun h =>
        match deferred (h / rowsPerChunk) with
        | some z => z
        | none => low fun u => table (u + 2 ^ split * h)⟩
  else
    trackerBind split beta table point t b x

/-- `trackerBindDeferred` produces the exact same `TrackerState` as `trackerBind`. -/
theorem trackerBindDeferred_eq (split blockVars : ℕ) (beta : List K) (table : ℕ → K)
    (deferred : ℕ → Option K) (point : List K) (t : TrackerState K) (b x : K)
    (hSplit : split < blockVars) (hBlock : blockVars ≤ beta.length)
    (hConst : DeferredChunkConst blockVars beta.length table deferred) :
    trackerBindDeferred split blockVars beta table deferred point t b x =
      trackerBind split beta table point t b x := by
  by_cases hNext : point.length + 1 = split
  · simp only [trackerBindDeferred, trackerBind, ite_eq_left hNext]
    congr 1
    refine cache_congr fun h hh => ?_
    cases hd : deferred (h / 2 ^ (blockVars - split)) with
    | none => rfl
    | some z =>
      have hLen : (point ++ [x]).length = split := by simp [hNext]
      have hSplitPow : 2 ^ split * 2 ^ (blockVars - split) = 2 ^ blockVars := by
        rw [← pow_add, Nat.add_sub_of_le hSplit.le]
      have hPow : 2 ^ (beta.length - split) =
          2 ^ (beta.length - blockVars) * 2 ^ (blockVars - split) := by
        rw [← pow_add, show (beta.length - blockVars) + (blockVars - split) =
          beta.length - split by omega]
      have hcLt : h / 2 ^ (blockVars - split) < 2 ^ (beta.length - blockVars) := by
        rw [Nat.div_lt_iff_lt_mul (pow_pos two_pos _), ← hPow]
        exact hh
      have hrLt : h % 2 ^ (blockVars - split) < 2 ^ (blockVars - split) :=
        Nat.mod_lt h (pow_pos two_pos _)
      have hEqConst : ∀ u < 2 ^ (point ++ [x]).length, table (u + 2 ^ split * h) = z := by
        intro u hu
        rw [hLen] at hu
        have hDecomp : h = (h / 2 ^ (blockVars - split)) * 2 ^ (blockVars - split) +
            h % 2 ^ (blockVars - split) := by
          have := Nat.div_add_mod h (2 ^ (blockVars - split))
          linarith
        have hCell : u + 2 ^ split * h =
            (h / 2 ^ (blockVars - split)) * 2 ^ blockVars +
              (u + 2 ^ split * (h % 2 ^ (blockVars - split))) := by
          calc u + 2 ^ split * h
              = u + 2 ^ split * ((h / 2 ^ (blockVars - split)) * 2 ^ (blockVars - split) +
                  h % 2 ^ (blockVars - split)) := by rw [← hDecomp]
            _ = (h / 2 ^ (blockVars - split)) * (2 ^ split * 2 ^ (blockVars - split)) +
                  (u + 2 ^ split * (h % 2 ^ (blockVars - split))) := by ring
            _ = (h / 2 ^ (blockVars - split)) * 2 ^ blockVars +
                  (u + 2 ^ split * (h % 2 ^ (blockVars - split))) := by rw [hSplitPow]
        have hOff : u + 2 ^ split * (h % 2 ^ (blockVars - split)) < 2 ^ blockVars := by
          rw [← hSplitPow]
          calc u + 2 ^ split * (h % 2 ^ (blockVars - split))
              < 2 ^ split + 2 ^ split * (h % 2 ^ (blockVars - split)) := Nat.add_lt_add_right hu _
            _ = 2 ^ split * (h % 2 ^ (blockVars - split) + 1) := by ring
            _ ≤ 2 ^ split * 2 ^ (blockVars - split) := Nat.mul_le_mul_left _ hrLt
        rw [hCell]
        exact hConst _ hcLt z hd _ hOff
      rw [dot_eq]
      exact ((mle_congr (point ++ [x]) hEqConst).trans (mle_const (point ++ [x]) z)).symm
  · simp [trackerBindDeferred, hNext]

/-- `ScaledTracker::bind` with both `deferred_chunks` skipping and `binnedDot` histogram
accumulation on active rows (matching `structured.rs:151–177`). Out-of-range codes (`≥ dictLen`)
are skipped, matching `dictAt`. -/
def trackerBindDeferredBinned (split blockVars dictLen : ℕ) (beta : List K) (codes : ℕ → ℕ)
    (scaled : ℕ → K) (deferred : ℕ → Option K) (point : List K) (t : TrackerState K)
    (b x : K) : TrackerState K :=
  let next := point.length + 1
  let table := fun j => dictAt dictLen scaled (codes j)
  if next = split then
    let eqLo := cache split (eqAt (point ++ [x]))
    let rowsPerChunk := 2 ^ (blockVars - split)
    ⟨t.factor * ((1 - x) * (1 - b) + x * b),
      cache (beta.length - split) fun h =>
        match deferred (h / rowsPerChunk) with
        | some z => z
        | none => binnedDot dictLen split (fun u => codes (u + 2 ^ split * h)) scaled (readCell eqLo)⟩
  else
    trackerBind split beta table point t b x

/-- `trackerBindDeferredBinned` produces the exact same `TrackerState` as `trackerBind` on the
zero-extended dictionary table, with no range bound on `codes`. -/
theorem trackerBindDeferredBinned_eq (split blockVars dictLen : ℕ) (beta : List K)
    (codes : ℕ → ℕ) (scaled : ℕ → K) (deferred : ℕ → Option K) (point : List K)
    (t : TrackerState K) (b x : K)
    (hSplit : split < blockVars) (hBlock : blockVars ≤ beta.length)
    (hConst : DeferredChunkConst blockVars beta.length
      (fun j => dictAt dictLen scaled (codes j)) deferred) :
    trackerBindDeferredBinned split blockVars dictLen beta codes scaled deferred point t b x =
      trackerBind split beta (fun j => dictAt dictLen scaled (codes j)) point t b x := by
  rw [← trackerBindDeferred_eq split blockVars beta (fun j => dictAt dictLen scaled (codes j))
    deferred point t b x hSplit hBlock hConst]
  by_cases hNext : point.length + 1 = split
  · simp only [trackerBindDeferredBinned, trackerBindDeferred, ite_eq_left hNext]
    congr 1
    refine cache_congr fun h _ => ?_
    cases deferred (h / 2 ^ (blockVars - split)) with
    | some _ => rfl
    | none =>
      have hLen : (point ++ [x]).length = split := by simp [hNext]
      rw [binnedDot_eq dictLen split _ scaled _, dot_eq, mle_eq_cubeSum,
        cubeSum_eq_sum_range, hLen]
      refine sum_congr rfl fun u hu => ?_
      rw [read_cache _ (mem_range.mp hu)]
  · simp [trackerBindDeferredBinned, trackerBindDeferred, hNext]

/-- Dictionary-backed deferred `ScaledTracker::bind` with Rust's exact runtime dispatch condition
(`dictLen ≤ 2048 ∧ 64 ≤ 2 ^ split`, matching `scaled.len() <= 2048 && lo_len >= 64` in
`crates/protogalattice/src/compress/sumcheck/structured.rs`). -/
def trackerBindDeferredDispatch (split blockVars dictLen : ℕ) (beta : List K)
    (codes : ℕ → ℕ) (scaled : ℕ → K) (deferred : ℕ → Option K)
    (point : List K) (t : TrackerState K) (b x : K) : TrackerState K :=
  if dictLen ≤ 2048 ∧ 64 ≤ 2 ^ split then
    trackerBindDeferredBinned split blockVars dictLen beta codes scaled deferred point t b x
  else
    trackerBindDeferred split blockVars beta (fun j => dictAt dictLen scaled (codes j)) deferred
      point t b x

theorem trackerBindDeferredDispatch_eq (split blockVars dictLen : ℕ) (beta : List K)
    (codes : ℕ → ℕ) (scaled : ℕ → K) (deferred : ℕ → Option K)
    (point : List K) (t : TrackerState K) (b x : K)
    (hSplit : split < blockVars) (hBlock : blockVars ≤ beta.length)
    (hConst : DeferredChunkConst blockVars beta.length
      (fun j => dictAt dictLen scaled (codes j)) deferred) :
    trackerBindDeferredDispatch split blockVars dictLen beta codes scaled deferred point t b x =
      trackerBind split beta (fun j => dictAt dictLen scaled (codes j)) point t b x := by
  unfold trackerBindDeferredDispatch
  split_ifs
  · exact trackerBindDeferredBinned_eq split blockVars dictLen beta codes scaled deferred
      point t b x hSplit hBlock hConst
  · exact trackerBindDeferred_eq split blockVars beta (fun j => dictAt dictLen scaled (codes j))
      deferred point t b x hSplit hBlock hConst


end ProtogaLattice.Compression.Verifier
