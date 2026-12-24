import ProtogaLattice.Proofs.Compression.Verifier.StructuredDeferredTracker
import ProtogaLattice.Proofs.Compression.Verifier.CachedAggregate

/-! # Deferred zero-chunk structured main rounds

Models deferred per-block round skipping, zero-masked deferred weights during local rounds,
join-round restoration via an explicit `restore` callback (`restore_eq`), and registered kind-15
instantiation via `LookupTail.Window.select` and `MainLane.codes` in
`crates/protogalattice/src/compress/sumcheck/structured.rs`.
-/

namespace ProtogaLattice.Compression.Verifier

open ProtogaLattice.Exec ProtogaLattice.Compression.Lib
open Finset hiding fold fold_const

variable {K : Type} [Field K] {n : ℕ}

/-! ## Deferred structured main prover (`prove_structured(..., deferred = true)`) -/

/-- Extension of `StructuredLayout` with:
* outside inverse-table vanishing (`outsideInv`), matching Rust's zero-initialized outside
  lookup entries at the join round,
* dictionary-backed scaled-inverse lookup (`dictLen`, `codes`, `scaled`, `dict_eq`) using
  zero-extended `dictAt`,
* per-slice and outside deferred zero-chunk masks (`deferred`, `outsideDeferred`), and
* an explicit join-round weight restoration callback (`restore`, `restore_eq`) supplying the
  folded weights on deferred half-chunks after those chunks stay zero-masked across all local
  rounds. -/
structure DeferredLayout (C : Type) (n : ℕ) (T : Fin 6 → ℕ → K)
    extends StructuredLayout C n T where
  blockPos : 0 < blockVars
  outsideInv : ∀ j, (∀ c, j < (slice c).offset ∨ (slice c).offset + 2 ^ (slice c).vars ≤ j) →
    T 3 j = 0
  dictLen : C → ℕ
  codes : C → ℕ → ℕ
  scaled : C → ℕ → K
  dict_eq : ∀ c, ∀ j < 2 ^ (slice c).vars,
    T 4 ((slice c).offset + j) = dictAt (dictLen c) (scaled c) (codes c j)
  deferred : C → ℕ → Option (K × K)
  outsideDeferred : ℕ → Bool
  deferred_slice : ∀ c, ∀ k < 2 ^ ((slice c).vars - blockVars), ∀ zi zs,
    deferred c k = some (zi, zs) →
    ∀ j < 2 ^ blockVars,
      let idx := (slice c).offset + (k * 2 ^ blockVars + j)
      T 0 idx = 0 ∧ T 3 idx = zi ∧ T 4 idx = zs
  deferred_outside : ∀ task < 2 ^ (n - blockVars),
    outsideDeferred task = true →
    ∀ j < 2 ^ blockVars, T 0 (task * 2 ^ blockVars + j) = 0
  restore : List K → ℕ → K
  restore_eq : ∀ (p : List K) (j : ℕ), p.length + 1 = blockVars →
    j < 2 ^ (n - p.length) →
    ((∃ c, j ∈ StructuredLayout.cells (slice c) p.length ∧
        (deferred c ((j - StructuredLayout.base (slice c) p.length) / 2)).isSome) ∨
     ((∀ c, j ∉ StructuredLayout.cells (slice c) p.length) ∧
        outsideDeferred (j / 2) = true)) →
    restore p j = fold p (T 1) j

namespace DeferredLayout

variable {C : Type} {T : Fin 6 → ℕ → K} (D : DeferredLayout C n T)

def deferredScaled (c : C) (k : ℕ) : Option K := (D.deferred c k).map Prod.snd

private theorem cut_lt_blockVars (c : C) : D.cut c < D.blockVars := by
  have hPos := D.blockPos
  unfold StructuredLayout.cut
  omega

private theorem deferredScaled_const (c : C) :
    DeferredChunkConst D.blockVars (D.beta c).length
      (Scaled.sliceTables T (D.slice c) 4) (D.deferredScaled c) := by
  intro k hk z hdef j hj
  rw [D.size c] at hk
  unfold deferredScaled at hdef
  cases h : D.deferred c k with
  | none => simp [h] at hdef
  | some p =>
    simp only [h, Option.map_some, Option.some.injEq] at hdef
    subst hdef
    exact (D.deferred_slice c k hk p.1 p.2 h j hj).2.2

private theorem deferredDict_const (c : C) :
    DeferredChunkConst D.blockVars (D.beta c).length
      (fun j => dictAt (D.dictLen c) (D.scaled c) (D.codes c j)) (D.deferredScaled c) := by
  intro k hk z hdef j hj
  have hBound : k * 2 ^ D.blockVars + j < 2 ^ (D.slice c).vars := by
    rw [D.size c] at hk
    have h1 : (k + 1) * 2 ^ D.blockVars ≤
        2 ^ ((D.slice c).vars - D.blockVars) * 2 ^ D.blockVars :=
      Nat.mul_le_mul_right _ hk
    rw [← pow_add, Nat.sub_add_cancel (D.width c), Nat.add_mul, one_mul] at h1
    omega
  dsimp only
  rw [← D.dict_eq c _ hBound]
  exact D.deferredScaled_const c k hk z hdef j hj

private theorem fold_deferred_chunk {point : List K} (h : point.length ≤ D.blockVars) (c : C)
    {k : ℕ} (hk : k < 2 ^ ((D.slice c).vars - D.blockVars)) {zi zs : K}
    (hdef : D.deferred c k = some (zi, zs)) {r : ℕ} (hr : r < 2 ^ (D.blockVars - point.length)) :
    fold point (Scaled.sliceTables T (D.slice c) 0) (k * 2 ^ (D.blockVars - point.length) + r) = 0 ∧
    fold point (Scaled.sliceTables T (D.slice c) 3) (k * 2 ^ (D.blockVars - point.length) + r) = zi ∧
    fold point (Scaled.sliceTables T (D.slice c) 4) (k * 2 ^ (D.blockVars - point.length) + r) = zs := by
  have hPow : 2 ^ point.length * 2 ^ (D.blockVars - point.length) = 2 ^ D.blockVars := by
    rw [← pow_add, Nat.add_sub_of_le h]
  have hCell (u : ℕ) (hu : u < 2 ^ point.length) :
      u + 2 ^ point.length * (k * 2 ^ (D.blockVars - point.length) + r) =
        k * 2 ^ D.blockVars + (u + 2 ^ point.length * r) ∧
      u + 2 ^ point.length * r < 2 ^ D.blockVars := by
    refine ⟨?_, ?_⟩
    · calc u + 2 ^ point.length * (k * 2 ^ (D.blockVars - point.length) + r)
          = k * (2 ^ point.length * 2 ^ (D.blockVars - point.length)) +
              (u + 2 ^ point.length * r) := by ring
        _ = k * 2 ^ D.blockVars + (u + 2 ^ point.length * r) := by rw [hPow]
    · rw [← hPow]
      calc u + 2 ^ point.length * r
          < 2 ^ point.length + 2 ^ point.length * r := Nat.add_lt_add_right hu _
        _ = 2 ^ point.length * (r + 1) := by ring
        _ ≤ 2 ^ point.length * 2 ^ (D.blockVars - point.length) := Nat.mul_le_mul_left _ hr
  refine ⟨?_, ?_, ?_⟩
  · rw [fold_shift]
    refine (mle_congr point (u := fun _ => 0) fun u hu => ?_).trans (mle_const ..)
    obtain ⟨hEq, hLt⟩ := hCell u hu
    rw [Scaled.sliceTables, hEq]
    exact (D.deferred_slice c k hk zi zs hdef _ hLt).1
  · rw [fold_shift]
    refine (mle_congr point (u := fun _ => zi) fun u hu => ?_).trans (mle_const ..)
    obtain ⟨hEq, hLt⟩ := hCell u hu
    rw [Scaled.sliceTables, hEq]
    exact (D.deferred_slice c k hk zi zs hdef _ hLt).2.1
  · rw [fold_shift]
    refine (mle_congr point (u := fun _ => zs) fun u hu => ?_).trans (mle_const ..)
    obtain ⟨hEq, hLt⟩ := hCell u hu
    rw [Scaled.sliceTables, hEq]
    exact (D.deferred_slice c k hk zi zs hdef _ hLt).2.2

private theorem fold_outside_deferred {point : List K} (h : point.length ≤ D.blockVars)
    {task : ℕ} (htask : task < 2 ^ (n - D.blockVars)) (hdef : D.outsideDeferred task = true)
    {r : ℕ} (hr : r < 2 ^ (D.blockVars - point.length)) :
    fold point (T 0) (task * 2 ^ (D.blockVars - point.length) + r) = 0 := by
  have hPow : 2 ^ point.length * 2 ^ (D.blockVars - point.length) = 2 ^ D.blockVars := by
    rw [← pow_add, Nat.add_sub_of_le h]
  rw [fold_shift]
  refine (mle_congr point (u := fun _ => 0) fun u hu => ?_).trans (mle_const ..)
  have hEq : u + 2 ^ point.length * (task * 2 ^ (D.blockVars - point.length) + r) =
      task * 2 ^ D.blockVars + (u + 2 ^ point.length * r) := by
    calc u + 2 ^ point.length * (task * 2 ^ (D.blockVars - point.length) + r)
        = task * (2 ^ point.length * 2 ^ (D.blockVars - point.length)) +
            (u + 2 ^ point.length * r) := by ring
      _ = task * 2 ^ D.blockVars + (u + 2 ^ point.length * r) := by rw [hPow]
  have hLt : u + 2 ^ point.length * r < 2 ^ D.blockVars := by
    rw [← hPow]
    calc u + 2 ^ point.length * r
        < 2 ^ point.length + 2 ^ point.length * r := Nat.add_lt_add_right hu _
      _ = 2 ^ point.length * (r + 1) := by ring
      _ ≤ 2 ^ point.length * 2 ^ (D.blockVars - point.length) := Nat.mul_le_mul_left _ hr
  rw [hEq]
  exact D.deferred_outside task htask hdef _ hLt

private theorem outside_inv_fold {point : List K} {j : ℕ} (h : point.length ≤ D.blockVars)
    (out : ∀ c, j ∉ StructuredLayout.cells (D.slice c) point.length) :
    fold point (T 3) j = 0 := by
  rw [fold_shift]
  refine (mle_congr point (u := fun _ => 0) fun u hu => ?_).trans (mle_const ..)
  apply D.outsideInv
  intro c
  have hc := out c
  simp only [StructuredLayout.cells, mem_Ico, not_and, not_lt] at hc
  rw [← D.aligned c h, Nat.mul_comm _ j]
  by_cases before : j < StructuredLayout.base (D.slice c) point.length
  · have step := Nat.mul_le_mul_right (2 ^ point.length) before
    rw [Nat.succ_mul] at step
    omega
  · have step := Nat.mul_le_mul_right (2 ^ point.length) (hc (by omega))
    rw [add_mul, ← pow_add, Nat.sub_add_cancel (h.trans (D.width c))] at step
    omega

/-- Deferred-chunk-skipping round combination for one lookup slice (matching `structured.rs`
`step_block` + `combine_structured_round`): deferred chunks skip all pair work, contributing
`wg = 0`, `wci = 0`, and `inv = 2^localBits * zi`. -/
def deferredCombineRound (c : C) (rest : List K) (localBits : ℕ) (w g a : ℕ → K)
    (factor b lam scaled x : K) : K :=
  let blocks := 2 ^ (rest.length - localBits)
  let wg := ∑ k ∈ range blocks,
    match D.deferred c k with
    | some _ => 0
    | none => ∑ j ∈ range (2 ^ localBits),
        bindLow x w (2 ^ localBits * k + j) * bindLow x g (2 ^ localBits * k + j)
  let inv0 := ∑ k ∈ range blocks,
    match D.deferred c k with
    | some (zi, _) => ((2 ^ localBits : ℕ) : K) * zi
    | none => ∑ j ∈ range (2 ^ localBits), a (2 * (2 ^ localBits * k + j))
  let inv1 := ∑ k ∈ range blocks,
    match D.deferred c k with
    | some (zi, _) => ((2 ^ localBits : ℕ) : K) * zi
    | none => ∑ j ∈ range (2 ^ localBits), a (2 * (2 ^ localBits * k + j) + 1)
  let wci := ∑ k ∈ range blocks,
    match D.deferred c k with
    | some _ => 0
    | none => eqAt (rest.drop localBits) k *
        eqTilesForRound (rest.take localBits) (min 8 (rest.take localBits).length)
          (fun j => w (2 * (2 ^ localBits * k) + j))
          (fun j => a (2 * (2 ^ localBits * k) + j)) x
  wg + (scaled + lam * ((1 - x) * inv0 + x * inv1) - factor * ((1 - x) * (1 - b) + x * b) * wci)

/-- Leading cubic coefficient for one lookup slice with deferred chunks skipped (since `W = 0` on
deferred chunks, their cubic contribution is `0`). -/
def deferredTileCubic (c : C) (rest : List K) (localBits : ℕ) (w a : ℕ → K)
    (factor b : K) : K :=
  -(factor * (b + b - 1)) *
    ∑ k ∈ range (2 ^ (rest.length - localBits)),
      match D.deferred c k with
      | some _ => 0
      | none => eqAt (rest.drop localBits) k *
          ∑ j ∈ range (2 ^ (rest.take localBits).length),
            eqAt (rest.take localBits) j *
              ((w (2 * (2 ^ localBits * k + j) + 1) - w (2 * (2 ^ localBits * k + j))) *
               (a (2 * (2 ^ localBits * k + j) + 1) - a (2 * (2 ^ localBits * k + j))))

/-- `deferredCombineRound` agrees with `combineStructuredRound` even when `g` is modified
arbitrarily on deferred chunks (in particular, when deferred weights are zero-masked). -/
theorem deferredCombineRound_eq {point : List K} (h : point.length < D.blockVars) (c : C)
    {b : K} {rest : List K} (eq : D.beta c = (D.beta c).take point.length ++ b :: rest)
    {g : ℕ → K}
    (hg : ∀ k < 2 ^ ((D.slice c).vars - D.blockVars), D.deferred c k = none →
      ∀ r < 2 ^ (D.blockVars - point.length),
        g (k * 2 ^ (D.blockVars - point.length) + r) =
          fold point (Scaled.sliceTables T (D.slice c) 1) (k * 2 ^ (D.blockVars - point.length) + r))
    (factor lam scaled x : K) :
    D.deferredCombineRound c rest (D.blockVars - (point.length + 1))
        (fold point (Scaled.sliceTables T (D.slice c) 0)) g
        (fold point (Scaled.sliceTables T (D.slice c) 3)) factor b lam scaled x =
      combineStructuredRound rest (D.blockVars - (point.length + 1))
        (fold point (Scaled.sliceTables T (D.slice c) 0))
        (fold point (Scaled.sliceTables T (D.slice c) 1))
        (fold point (Scaled.sliceTables T (D.slice c) 3)) factor b lam scaled x := by
  let localBits := D.blockVars - (point.length + 1)
  have hRestLen : rest.length = (D.slice c).vars - (point.length + 1) := by
    have h1 := congrArg List.length eq
    rw [D.size c, List.length_append, List.length_take, D.size c, List.length_cons,
      min_eq_left (h.le.trans (D.width c))] at h1
    omega
  have hLocalLe : localBits ≤ rest.length := by
    have := D.width c; unfold localBits; omega
  have hBlocksEq : rest.length - localBits = (D.slice c).vars - D.blockVars := by
    have := D.width c; unfold localBits; omega
  have hTwoPow : 2 * 2 ^ localBits = 2 ^ (D.blockVars - point.length) := by
    rw [mul_comm, ← pow_succ]; congr 1; unfold localBits; omega
  let w := fold point (Scaled.sliceTables T (D.slice c) 0)
  let gRef := fold point (Scaled.sliceTables T (D.slice c) 1)
  let a := fold point (Scaled.sliceTables T (D.slice c) 3)
  have hChunkFacts (k : ℕ) (hk : k < 2 ^ (rest.length - localBits)) {zi zs : K}
      (hd : D.deferred c k = some (zi, zs)) (j : ℕ) (hj : j < 2 ^ localBits) :
      w (2 * (2 ^ localBits * k + j)) = 0 ∧
      w (2 * (2 ^ localBits * k + j) + 1) = 0 ∧
      a (2 * (2 ^ localBits * k + j)) = zi ∧
      a (2 * (2 ^ localBits * k + j) + 1) = zi := by
    have hk' : k < 2 ^ ((D.slice c).vars - D.blockVars) := by rwa [← hBlocksEq]
    have hEven : 2 * (2 ^ localBits * k + j) = k * 2 ^ (D.blockVars - point.length) + 2 * j := by
      rw [← hTwoPow]; ring
    have hOdd : 2 * (2 ^ localBits * k + j) + 1 =
        k * 2 ^ (D.blockVars - point.length) + (2 * j + 1) := by
      rw [← hTwoPow]; ring
    have h2j : 2 * j < 2 ^ (D.blockVars - point.length) := by rw [← hTwoPow]; omega
    have h2j1 : 2 * j + 1 < 2 ^ (D.blockVars - point.length) := by rw [← hTwoPow]; omega
    have f0 := D.fold_deferred_chunk h.le c hk' hd h2j
    have f1 := D.fold_deferred_chunk h.le c hk' hd h2j1
    exact ⟨by rw [hEven]; exact f0.1, by rw [hOdd]; exact f1.1,
      by rw [hEven]; exact f0.2.1, by rw [hOdd]; exact f1.2.1⟩
  have hWg :
      (∑ k ∈ range (2 ^ (rest.length - localBits)),
        match D.deferred c k with
        | some _ => 0
        | none => ∑ j ∈ range (2 ^ localBits),
            bindLow x w (2 ^ localBits * k + j) * bindLow x g (2 ^ localBits * k + j)) =
      ∑ k ∈ range (2 ^ (rest.length - localBits)), ∑ j ∈ range (2 ^ localBits),
        bindLow x w (2 ^ localBits * k + j) * bindLow x gRef (2 ^ localBits * k + j) := by
    refine sum_congr rfl fun k hk => ?_
    have hk' : k < 2 ^ ((D.slice c).vars - D.blockVars) := by
      rw [← hBlocksEq]; exact mem_range.mp hk
    cases hd : D.deferred c k with
    | none =>
      refine sum_congr rfl fun j hj => ?_
      have hj' := mem_range.mp hj
      have hEven : 2 * (2 ^ localBits * k + j) = k * 2 ^ (D.blockVars - point.length) + 2 * j := by
        rw [← hTwoPow]; ring
      have hOdd : 2 * (2 ^ localBits * k + j) + 1 =
          k * 2 ^ (D.blockVars - point.length) + (2 * j + 1) := by
        rw [← hTwoPow]; ring
      have h2j : 2 * j < 2 ^ (D.blockVars - point.length) := by rw [← hTwoPow]; omega
      have h2j1 : 2 * j + 1 < 2 ^ (D.blockVars - point.length) := by rw [← hTwoPow]; omega
      unfold bindLow
      rw [hOdd, hEven, hg k hk' hd _ h2j, hg k hk' hd _ h2j1]
    | some p =>
      symm
      refine sum_eq_zero fun j hj => ?_
      have hf := hChunkFacts k (mem_range.mp hk) hd j (mem_range.mp hj)
      simp [bindLow, hf.1, hf.2.1]
  have hInv0 :
      (∑ k ∈ range (2 ^ (rest.length - localBits)),
        match D.deferred c k with
        | some (zi, _) => ((2 ^ localBits : ℕ) : K) * zi
        | none => ∑ j ∈ range (2 ^ localBits), a (2 * (2 ^ localBits * k + j))) =
      ∑ k ∈ range (2 ^ (rest.length - localBits)), ∑ j ∈ range (2 ^ localBits),
        a (2 * (2 ^ localBits * k + j)) := by
    refine sum_congr rfl fun k hk => ?_
    cases hd : D.deferred c k with
    | none => rfl
    | some p =>
      symm
      calc ∑ j ∈ range (2 ^ localBits), a (2 * (2 ^ localBits * k + j))
          = ∑ _j ∈ range (2 ^ localBits), p.1 :=
            sum_congr rfl fun j hj => (hChunkFacts k (mem_range.mp hk) hd j (mem_range.mp hj)).2.2.1
        _ = ((2 ^ localBits : ℕ) : K) * p.1 := by simp [nsmul_eq_mul]
  have hInv1 :
      (∑ k ∈ range (2 ^ (rest.length - localBits)),
        match D.deferred c k with
        | some (zi, _) => ((2 ^ localBits : ℕ) : K) * zi
        | none => ∑ j ∈ range (2 ^ localBits), a (2 * (2 ^ localBits * k + j) + 1)) =
      ∑ k ∈ range (2 ^ (rest.length - localBits)), ∑ j ∈ range (2 ^ localBits),
        a (2 * (2 ^ localBits * k + j) + 1) := by
    refine sum_congr rfl fun k hk => ?_
    cases hd : D.deferred c k with
    | none => rfl
    | some p =>
      symm
      calc ∑ j ∈ range (2 ^ localBits), a (2 * (2 ^ localBits * k + j) + 1)
          = ∑ _j ∈ range (2 ^ localBits), p.1 :=
            sum_congr rfl fun j hj => (hChunkFacts k (mem_range.mp hk) hd j (mem_range.mp hj)).2.2.2
        _ = ((2 ^ localBits : ℕ) : K) * p.1 := by simp [nsmul_eq_mul]
  have hWci :
      (∑ k ∈ range (2 ^ (rest.length - localBits)),
        match D.deferred c k with
        | some _ => 0
        | none => eqAt (rest.drop localBits) k *
            eqTilesForRound (rest.take localBits) (min 8 (rest.take localBits).length)
              (fun j => w (2 * (2 ^ localBits * k) + j))
              (fun j => a (2 * (2 ^ localBits * k) + j)) x) =
      eqTilesForRound rest localBits w a x := by
    have hLoLen : (rest.take localBits).length = localBits := by
      rw [List.length_take, min_eq_left hLocalLe]
    rw [wci_eq rest localBits hLocalLe w a x]
    have hPow : 2 ^ rest.length = 2 ^ localBits * 2 ^ (rest.length - localBits) := by
      rw [← pow_add, Nat.add_sub_of_le hLocalLe]
    rw [hPow, Algebra.sum_range_mul]
    refine sum_congr rfl fun k hk => ?_
    have hInner (j : ℕ) (hj : j < 2 ^ localBits) :
        eqAt rest (2 ^ localBits * k + j) = eqAt (rest.drop localBits) k * eqAt (rest.take localBits) j := by
      rw [← eqAt_split localBits rest, Nat.add_comm _ j,
        Nat.add_mul_mod_self_left, Nat.mod_eq_of_lt hj,
        Nat.add_mul_div_left _ _ (pow_pos two_pos _), Nat.div_eq_of_lt hj, zero_add]
      ring
    cases hd : D.deferred c k with
    | none =>
      rw [wci_eq (rest.take localBits) (min 8 (rest.take localBits).length) (min_le_right ..),
        hLoLen, mul_sum]
      refine sum_congr rfl fun j hj => ?_
      rw [hInner j (mem_range.mp hj)]
      have hB0 : bindLow x (fun i => w (2 * (2 ^ localBits * k) + i)) j =
          bindLow x w (2 ^ localBits * k + j) := by
        simp only [bindLow]
        have h0 : 2 * (2 ^ localBits * k) + 2 * j = 2 * (2 ^ localBits * k + j) := by ring
        have h1 : 2 * (2 ^ localBits * k) + (2 * j + 1) = 2 * (2 ^ localBits * k + j) + 1 := by ring
        rw [h0, h1]
      have hB1 : bindLow x (fun i => a (2 * (2 ^ localBits * k) + i)) j =
          bindLow x a (2 ^ localBits * k + j) := by
        simp only [bindLow]
        have h0 : 2 * (2 ^ localBits * k) + 2 * j = 2 * (2 ^ localBits * k + j) := by ring
        have h1 : 2 * (2 ^ localBits * k) + (2 * j + 1) = 2 * (2 ^ localBits * k + j) + 1 := by ring
        rw [h0, h1]
      rw [hB0, hB1]; ring
    | some p =>
      symm
      refine sum_eq_zero fun j hj => ?_
      have hf := hChunkFacts k (mem_range.mp hk) hd j (mem_range.mp hj)
      simp [bindLow, hf.1, hf.2.1]
  unfold deferredCombineRound combineStructuredRound
  dsimp only
  rw [hWg, hInv0, hInv1, hWci]
  rfl

variable [Fintype C]

/-- Computable test: cell `j` at round depth `pLen < blockVars` lies inside a deferred lookup
slice chunk. -/
def isSliceDeferred (pLen j : ℕ) : Bool :=
  decide (∃ c : C, j ∈ StructuredLayout.cells (D.slice c) pLen ∧
    (D.deferred c ((j - StructuredLayout.base (D.slice c) pLen) / 2 ^ (D.blockVars - pLen))).isSome)

/-- Computable test: cell `j` at round depth `pLen < blockVars` lies outside all lookup slices
and inside a deferred outside chunk. -/
def isOutsideDeferred (pLen j : ℕ) : Bool :=
  decide ((∀ c : C, j ∉ StructuredLayout.cells (D.slice c) pLen) ∧
    D.outsideDeferred (j / 2 ^ (D.blockVars - pLen)) = true)

/-- Computable test: cell `j` at round depth `pLen < blockVars` belongs to any deferred chunk. -/
def isDeferredCell (pLen j : ℕ) : Bool :=
  D.isSliceDeferred pLen j || D.isOutsideDeferred pLen j

/-- Local-round columns: column 1 (`G`) is explicitly zero-masked on every deferred chunk so
that local rounds never retain or read weights on deferred chunks. -/
def deferredEntries (pLen : ℕ) (U : Fin 6 → ℕ → K) : Fin 6 → ℕ → K :=
  ![U 0, fun j => if D.isDeferredCell pLen j then 0 else U 1 j,
    fun _ => 0, U 3, fun _ => 0, fun _ => 0]

omit [Field K] [Fintype C] in
private theorem div_two_mul_step (u m b : ℕ) (hb : b < 2) :
    (2 * u + b) / (2 * m) = u / m := by
  rw [← Nat.div_div_eq_div_mul, Nat.mul_add_div two_pos, Nat.div_eq_of_lt hb, add_zero]

omit [Fintype C] in
private theorem cells_step_iff (c : C) {pLen j b : ℕ} (hp : pLen + 1 ≤ D.blockVars) (hb : b < 2) :
    2 * j + b ∈ StructuredLayout.cells (D.slice c) pLen ↔
      j ∈ StructuredLayout.cells (D.slice c) (pLen + 1) := by
  have hw := D.width c
  have hBase : StructuredLayout.base (D.slice c) pLen =
      2 * StructuredLayout.base (D.slice c) (pLen + 1) := by
    unfold StructuredLayout.base
    have hPow : 2 ^ ((D.slice c).vars - pLen) = 2 * 2 ^ ((D.slice c).vars - (pLen + 1)) := by
      rw [← pow_succ']; congr 1; omega
    rw [hPow]; ring
  have hLen : 2 ^ ((D.slice c).vars - pLen) = 2 * 2 ^ ((D.slice c).vars - (pLen + 1)) := by
    rw [← pow_succ']; congr 1; omega
  simp only [StructuredLayout.cells, mem_Ico, hBase, hLen]
  omega

private theorem isDeferredCell_step {pLen j b : ℕ} (hp : pLen + 1 < D.blockVars) (hb : b < 2) :
    D.isDeferredCell pLen (2 * j + b) = D.isDeferredCell (pLen + 1) j := by
  have hShift : 2 ^ (D.blockVars - pLen) = 2 * 2 ^ (D.blockVars - (pLen + 1)) := by
    rw [← pow_succ']; congr 1; omega
  have hSlice : D.isSliceDeferred pLen (2 * j + b) = D.isSliceDeferred (pLen + 1) j := by
    unfold isSliceDeferred
    congr 1
    apply propext
    constructor <;> rintro ⟨c, hc, hdef⟩
    · have hc' := (D.cells_step_iff c hp.le hb).mp hc
      refine ⟨c, hc', ?_⟩
      have hBase : StructuredLayout.base (D.slice c) pLen =
          2 * StructuredLayout.base (D.slice c) (pLen + 1) := by
        unfold StructuredLayout.base
        have hPow : 2 ^ ((D.slice c).vars - pLen) = 2 * 2 ^ ((D.slice c).vars - (pLen + 1)) := by
          have := D.width c; rw [← pow_succ']; congr 1; omega
        rw [hPow]; ring
      have hSub : 2 * j + b - StructuredLayout.base (D.slice c) pLen =
          2 * (j - StructuredLayout.base (D.slice c) (pLen + 1)) + b := by
        have hGe := (mem_Ico.mp hc').1
        rw [hBase]; omega
      rw [hSub, hShift, div_two_mul_step _ _ _ hb] at hdef
      exact hdef
    · have hc' := (D.cells_step_iff c hp.le hb).mpr hc
      refine ⟨c, hc', ?_⟩
      have hBase : StructuredLayout.base (D.slice c) pLen =
          2 * StructuredLayout.base (D.slice c) (pLen + 1) := by
        unfold StructuredLayout.base
        have hPow : 2 ^ ((D.slice c).vars - pLen) = 2 * 2 ^ ((D.slice c).vars - (pLen + 1)) := by
          have := D.width c; rw [← pow_succ']; congr 1; omega
        rw [hPow]; ring
      have hSub : 2 * j + b - StructuredLayout.base (D.slice c) pLen =
          2 * (j - StructuredLayout.base (D.slice c) (pLen + 1)) + b := by
        have hGe := (mem_Ico.mp hc).1
        rw [hBase]; omega
      rw [hSub, hShift, div_two_mul_step _ _ _ hb]
      exact hdef
  have hOut : D.isOutsideDeferred pLen (2 * j + b) = D.isOutsideDeferred (pLen + 1) j := by
    unfold isOutsideDeferred
    congr 1
    apply propext
    have hDiv : (2 * j + b) / 2 ^ (D.blockVars - pLen) = j / 2 ^ (D.blockVars - (pLen + 1)) := by
      rw [hShift, div_two_mul_step _ _ _ hb]
    rw [hDiv]
    constructor <;> rintro ⟨hout, hdef⟩ <;> refine ⟨fun c => ?_, hdef⟩
    · exact fun hc => hout c ((D.cells_step_iff c hp.le hb).mpr hc)
    · exact fun hc => hout c ((D.cells_step_iff c hp.le hb).mp hc)
  simp only [isDeferredCell, hSlice, hOut]

private theorem bindLow_deferredEntries (x : K) {pLen : ℕ} (hp : pLen + 1 < D.blockVars)
    (U : Fin 6 → ℕ → K) :
    (fun k => bindLow x (D.deferredEntries pLen U k)) =
      D.deferredEntries (pLen + 1) (fun k => bindLow x (U k)) := by
  funext k j
  fin_cases k
  · rfl
  · change (1 - x) * (if D.isDeferredCell pLen (2 * j) = true then 0 else U 1 (2 * j)) +
        x * (if D.isDeferredCell pLen (2 * j + 1) = true then 0 else U 1 (2 * j + 1)) =
      if D.isDeferredCell (pLen + 1) j = true then 0
      else (1 - x) * U 1 (2 * j) + x * U 1 (2 * j + 1)
    have h0 := D.isDeferredCell_step hp (j := j) (b := 0) (by decide)
    have h1 := D.isDeferredCell_step hp (j := j) (b := 1) (by decide)
    simp only [add_zero] at h0
    rw [h0, h1]
    cases D.isDeferredCell (pLen + 1) j <;> simp
  · simp [deferredEntries, bindLow]
  · rfl
  · simp [deferredEntries, bindLow]
  · simp [deferredEntries, bindLow]

private theorem isDeferredCell_false_slice (c : C) {pLen k j : ℕ} (hp : pLen < D.blockVars)
    (hk : k < 2 ^ ((D.slice c).vars - D.blockVars)) (hnone : D.deferred c k = none)
    (hj : j < 2 ^ (D.blockVars - pLen)) :
    D.isDeferredCell pLen
      (StructuredLayout.base (D.slice c) pLen + (k * 2 ^ (D.blockVars - pLen) + j)) = false := by
  let idx := StructuredLayout.base (D.slice c) pLen + (k * 2 ^ (D.blockVars - pLen) + j)
  have hIn : idx ∈ StructuredLayout.cells (D.slice c) pLen := by
    simp only [StructuredLayout.cells, mem_Ico, idx]
    have hBound : k * 2 ^ (D.blockVars - pLen) + j < 2 ^ ((D.slice c).vars - pLen) := by
      have h1 : (k + 1) * 2 ^ (D.blockVars - pLen) ≤
          2 ^ ((D.slice c).vars - D.blockVars) * 2 ^ (D.blockVars - pLen) :=
        Nat.mul_le_mul_right _ hk
      rw [← pow_add] at h1
      have hExp : (D.slice c).vars - D.blockVars + (D.blockVars - pLen) = (D.slice c).vars - pLen := by
        have := D.width c; omega
      rw [hExp, Nat.add_mul, one_mul] at h1
      omega
    omega
  have hUnique (d : C) (hd : idx ∈ StructuredLayout.cells (D.slice d) pLen) : d = c := by
    by_contra ne
    have b1 := D.bounds hp.le d hd
    have b2 := D.bounds hp.le c hIn
    have sep := D.apart d c ne
    unfold MainLane.Apart at sep
    omega
  have hDiv : (idx - StructuredLayout.base (D.slice c) pLen) / 2 ^ (D.blockVars - pLen) = k := by
    simp only [idx, Nat.add_sub_cancel_left]
    rw [Nat.mul_comm, Nat.mul_add_div (pow_pos two_pos _), Nat.div_eq_of_lt hj, add_zero]
  have hSlice : D.isSliceDeferred pLen idx = false := by
    unfold isSliceDeferred
    rw [decide_eq_false_iff_not]
    rintro ⟨d, hd, hsome⟩
    have rfl' := hUnique d hd
    subst rfl'
    rw [hDiv, hnone] at hsome
    simp at hsome
  have hOut : D.isOutsideDeferred pLen idx = false := by
    unfold isOutsideDeferred
    rw [decide_eq_false_iff_not]
    rintro ⟨hout, _⟩
    exact hout c hIn
  change (D.isSliceDeferred pLen idx || D.isOutsideDeferred pLen idx) = false
  rw [hSlice, hOut]
  rfl

private theorem isDeferredCell_false_outside {pLen j : ℕ}
    (hout : ∀ c, j ∉ StructuredLayout.cells (D.slice c) pLen)
    (hact : D.outsideDeferred (j / 2 ^ (D.blockVars - pLen)) = false) :
    D.isDeferredCell pLen j = false := by
  have hSlice : D.isSliceDeferred pLen j = false := by
    unfold isSliceDeferred
    rw [decide_eq_false_iff_not]
    rintro ⟨c, hc, _⟩
    exact hout c hc
  have hOut : D.isOutsideDeferred pLen j = false := by
    unfold isOutsideDeferred
    rw [decide_eq_false_iff_not]
    rintro ⟨_, htrue⟩
    rw [hact] at htrue
    exact Bool.false_ne_true htrue
  change (D.isSliceDeferred pLen j || D.isOutsideDeferred pLen j) = false
  rw [hSlice, hOut]
  rfl

/-- Deferred structured main prover phase state: driven by `trackerInitDeferred`,
`trackerBindDeferredDispatch`, zero-masked deferred weights during local rounds, skipped deferred
chunks in `deferredSample`, and join-round restoration via `D.restore`. -/
inductive DeferredPhase (K C : Type) where
  | blocks (point : List K) (cols : Fin 6 → ℕ → K) (ts : C → TrackerState K)
  | joined (cols : Fin 6 → ℕ → K)

private def deferredValid (p : List K) : DeferredPhase K C → Prop
  | .blocks q U ts => p.length < D.blockVars ∧ q = p ∧
      U = D.deferredEntries p.length (fun k => fold p (T k)) ∧ D.Tracks p ts
  | .joined U => ∀ k j, j < 2 ^ (n - p.length) → U k j = fold p (T k) j

private def deferredStart : DeferredPhase K C :=
  .blocks [] (D.deferredEntries 0 T) fun c =>
    trackerInitDeferred (D.cut c) D.blockVars (D.beta c) (D.xi c)
      (fun j => dictAt (D.dictLen c) (D.scaled c) (D.codes c j)) (D.deferredScaled c)

private def deferredSample (p : List K) (U : Fin 6 → ℕ → K) (ts : C → TrackerState K) (x : K) : K :=
  let outside := range (2 ^ (n - p.length - 1)) \
    univ.biUnion (fun c => Scaled.pairRange (D.slice c) p.length)
  let localBits := D.blockVars - (p.length + 1)
  (∑ j ∈ outside,
    if D.outsideDeferred (j / 2 ^ localBits) = true then 0
    else bindLow x (U 0) j * bindLow x (U 1) j) +
    ∑ c, match (D.beta c).drop p.length with
      | [] => 0
      | b :: rest =>
        let col := fun k j => U k (StructuredLayout.base (D.slice c) p.length + j)
        let t := ts c
        D.deferredCombineRound c rest localBits (col 0) (col 1) (col 3)
          t.factor b (D.lam c) (trackerEval (D.cut c) p.length t b rest x) x

/-- Join-round restoration (`p.length + 1 = D.blockVars`):
* column 0 sets deferred cells to `0` (`W = 0` on deferred chunks),
* column 1 restores deferred half-chunk weights through `D.restore p j`,
* column 3 restores deferred slice inverses to `zi` and zero-initializes outside lookup entries,
* columns 2, 4, 5 reconstruct `check`, `scaled`, and `lambda` from the tracker state. -/
private def deferredJoin (p : List K) (U : Fin 6 → ℕ → K) (ts : C → TrackerState K) :
    Fin 6 → ℕ → K :=
  let i := p.length
  let lookup := fun (f : C → ℕ → K) j =>
    ∑ c, if j ∈ StructuredLayout.cells (D.slice c) i then
      f c (j - StructuredLayout.base (D.slice c) i)
    else 0
  let wCol := fun j =>
    if D.isDeferredCell i j then 0 else U 0 j
  let gCol := fun j =>
    if D.isDeferredCell i j then D.restore p j else U 1 j
  let aCol := fun j =>
    ∑ c, if j ∈ StructuredLayout.cells (D.slice c) i then
      match D.deferred c ((j - StructuredLayout.base (D.slice c) i) / 2) with
      | some (zi, _) => zi
      | none => U 3 j
    else 0
  ![wCol, gCol, lookup (fun c k => (ts c).factor * eqAt ((D.beta c).drop i) k), aCol,
    lookup (fun c => readCell (ts c).active), lookup (fun c _ => D.lam c)]

private def deferredBindEntries (x : K) (U : Fin 6 → ℕ → K) := fun k => bindLow x (U k)

private def deferredStep (x : K) : DeferredPhase K C → DeferredPhase K C
  | .joined U => .joined (deferredBindEntries x U)
  | .blocks p U ts =>
    if p.length + 1 = D.blockVars then
      .joined (deferredBindEntries x (D.deferredJoin p U ts))
    else
      .blocks (p ++ [x]) (deferredBindEntries x U) fun c =>
        match (D.beta c).drop p.length with
        | [] => ts c
        | b :: _ =>
          trackerBindDeferredDispatch (D.cut c) D.blockVars (D.dictLen c) (D.beta c)
            (D.codes c) (D.scaled c) (D.deferredScaled c) p (ts c) b x

private def deferredEvaluate (i : ℕ) : DeferredPhase K C → K → K
  | .blocks p U ts => D.deferredSample p U ts
  | .joined U => MainRounds.dense U (n - i) []

private def deferredLeading (i : ℕ) : DeferredPhase K C → K
  | .blocks p U ts =>
    ∑ c, match (D.beta c).drop p.length with
      | [] => 0
      | b :: rest =>
        let col := fun k j => U k (StructuredLayout.base (D.slice c) p.length + j)
        D.deferredTileCubic c rest (D.blockVars - (p.length + 1)) (col 0) (col 3) (ts c).factor b
  | .joined U =>
    ∑ j ∈ range (2 ^ (n - i - 1)),
      -((U 0 (2 * j + 1) - U 0 (2 * j)) * (U 2 (2 * j + 1) - U 2 (2 * j)) *
        (U 3 (2 * j + 1) - U 3 (2 * j)))

private def deferredMessage (i : ℕ) (s : DeferredPhase K C) (claim : K) : UPoly K :=
  cubicFromClaim (D.deferredEvaluate i s 0) claim (D.deferredEvaluate i s 2) (D.deferredLeading i s)

private theorem deferredStart_ok : D.deferredValid [] D.deferredStart := by
  refine ⟨D.blockPos, rfl, ?_, fun c => ?_⟩
  · funext k j
    fin_cases k <;> simp [deferredEntries, fold]
  · have hCut : D.cut c < D.blockVars := D.cut_lt_blockVars c
    have hBlock : D.blockVars ≤ (D.beta c).length := by rw [D.size c]; exact D.width c
    have hEq1 := trackerInitDeferred_eq (D.cut c) D.blockVars (D.beta c) (D.xi c)
      (fun j => dictAt (D.dictLen c) (D.scaled c) (D.codes c j)) (D.deferredScaled c)
      hCut hBlock (D.deferredDict_const c)
    have hEq2 := trackerInit_congr
      (t₁ := fun j => dictAt (D.dictLen c) (D.scaled c) (D.codes c j))
      (t₂ := Scaled.sliceTables T (D.slice c) 4)
      (D.cut c) (D.beta c) (D.xi c) (hCut.le.trans hBlock)
      (fun j hj => by
        rw [D.size c] at hj
        exact (D.dict_eq c j hj).symm)
    change TrackerInv (D.cut c) (D.beta c) (D.xi c) (Scaled.sliceTables T (D.slice c) 4) []
      (trackerInitDeferred (D.cut c) D.blockVars (D.beta c) (D.xi c)
        (fun j => dictAt (D.dictLen c) (D.scaled c) (D.codes c j)) (D.deferredScaled c))
    rw [hEq1, hEq2]
    exact trackerInit_inv (D.cut c) (D.beta c) (D.xi c)
      (Scaled.sliceTables T (D.slice c) 4)

private theorem deferredJoin_eq {point : List K} {ts : C → TrackerState K}
    (ok : D.Tracks point ts) (last : point.length + 1 = D.blockVars)
    (hBlockN : D.blockVars ≤ n) (j : ℕ) (hj : j < 2 ^ (n - point.length)) (k : Fin 6) :
    D.deferredJoin point (D.deferredEntries point.length (fun a => fold point (T a))) ts k j =
      fold point (T k) j := by
  have h : point.length ≤ D.blockVars := by omega
  have hShift : D.blockVars - point.length = 1 := by omega
  have hHalf : 2 ^ (D.blockVars - point.length) = 2 := by rw [hShift]; rfl
  by_cases own : ∃ c, j ∈ StructuredLayout.cells (D.slice c) point.length
  · obtain ⟨c, hc⟩ := own
    have unique (d : C) (ne : d ≠ c) : j ∉ StructuredLayout.cells (D.slice d) point.length := by
      intro hd
      have := D.bounds h c hc
      have := D.bounds h d hd
      have sep := D.apart d c ne
      unfold MainLane.Apart at sep
      omega
    have lookupEq (f : C → K) :
        (∑ d, if j ∈ StructuredLayout.cells (D.slice d) point.length then f d else 0) = f c := by
      rw [sum_eq_single_of_mem c (mem_univ _) (fun d _ ne => ite_eq_right (unique d ne)),
        ite_eq_left hc]
    let u := j - StructuredLayout.base (D.slice c) point.length
    let r := (D.slice c).vars - point.length
    have small : u < 2 ^ r := by
      have := mem_Ico.mp hc
      unfold u r
      omega
    have localEq (a : Fin 6) :
        fold point (T a) j = fold point (Scaled.sliceTables T (D.slice c) a) u := by
      simp only [← D.shifted c h, u, Nat.add_sub_of_le (mem_Ico.mp hc).1]
    have cap := h.trans (D.width c)
    have size : point.length + r = (D.slice c).vars := Nat.add_sub_of_le cap
    have check := fold_congr point r (t := Scaled.sliceTables T (D.slice c) 2)
      (u := fun i => D.xi c * eqAt (D.beta c) i) (by rw [size]; exact D.check c) u small
    have sums := fold_congr point r (t := Scaled.sliceTables T (D.slice c) 5)
      (u := fun _ => D.lam c) (by rw [size]; exact D.constant c) u small
    have eq := IVC.DirectFresh.DirectBatch.fold_eqAt_prefix ((D.beta c).take point.length)
      ((D.beta c).drop point.length) point (by rw [List.length_take, D.size c, min_eq_left cap])
    rw [List.take_append_drop] at eq
    rw [fold_mul_left, eq, ← localEq] at check
    rw [fold_const, ← localEq] at sums
    have high : ¬ point.length < D.cut c := by unfold StructuredLayout.cut; omega
    have active : readCell (ts c).active u = fold point (T 4) j := by
      rw [(ok c).2, ite_eq_right high, D.size c, read_cache _ small, localEq]
    have hkLt : u / 2 < 2 ^ ((D.slice c).vars - D.blockVars) := by
      have hPow : 2 ^ r = 2 * 2 ^ ((D.slice c).vars - D.blockVars) := by
        rw [mul_comm, ← pow_succ]
        congr 1
        have := D.width c; unfold r; omega
      omega
    have hUDecomp : u / 2 * 2 ^ (D.blockVars - point.length) + u % 2 = u := by
      rw [hHalf]; omega
    have hDefMatch : D.isDeferredCell point.length j = true ↔ (D.deferred c (u / 2)).isSome := by
      simp only [isDeferredCell, Bool.or_eq_true, isSliceDeferred, isOutsideDeferred,
        decide_eq_true_eq, hHalf]
      constructor
      · rintro (⟨d, hd, hsome⟩ | ⟨hout, _⟩)
        · have : d = c := by by_contra ne; exact unique d ne hd
          subst this
          exact hsome
        · exact (hout c hc).elim
      · intro hsome
        exact Or.inl ⟨c, hc, hsome⟩
    fin_cases k
    · change (if D.isDeferredCell point.length j = true then 0 else fold point (T 0) j) =
        fold point (T 0) j
      split_ifs with hdef
      · have hsome := hDefMatch.mp hdef
        cases hd : D.deferred c (u / 2) with
        | none => simp [hd] at hsome
        | some pr =>
          have hFold := D.fold_deferred_chunk h c hkLt hd (show u % 2 < 2 ^ (D.blockVars - point.length) by
            rw [hHalf]; exact Nat.mod_lt u two_pos)
          rw [hUDecomp] at hFold
          rw [localEq 0, hFold.1]
      · rfl
    · change (if D.isDeferredCell point.length j = true then D.restore point j
        else if D.isDeferredCell point.length j = true then 0 else fold point (T 1) j) =
        fold point (T 1) j
      split_ifs with hdef
      · apply D.restore_eq point j last hj
        simp only [isDeferredCell, Bool.or_eq_true, isSliceDeferred, isOutsideDeferred,
          decide_eq_true_eq, hHalf] at hdef
        exact hdef
      · rfl
    · simp [deferredJoin, lookupEq, (ok c).1, check, u, mul_assoc]
    · change (∑ d, if j ∈ StructuredLayout.cells (D.slice d) point.length then
        match D.deferred d ((j - StructuredLayout.base (D.slice d) point.length) / 2) with
        | some (zi, _) => zi
        | none => fold point (T 3) j
        else 0) = fold point (T 3) j
      rw [lookupEq]
      cases hd : D.deferred c (u / 2) with
      | none => rfl
      | some pr =>
        have hFold := D.fold_deferred_chunk h c hkLt hd (show u % 2 < 2 ^ (D.blockVars - point.length) by
          rw [hHalf]; exact Nat.mod_lt u two_pos)
        rw [hUDecomp] at hFold
        rw [localEq 3, hFold.2.1]
    · simp [deferredJoin, lookupEq, ← active, u]
    · simp [deferredJoin, lookupEq, sums]
  · push Not at own
    obtain ⟨e, b, s⟩ := D.outside_fold h own
    have hInv0 := D.outside_inv_fold h own
    have hTaskLt : j / 2 < 2 ^ (n - D.blockVars) := by
      have hPow : 2 ^ (n - point.length) = 2 * 2 ^ (n - D.blockVars) := by
        rw [mul_comm, ← pow_succ]; congr 1; omega
      omega
    have hOutMatch : D.isDeferredCell point.length j = true ↔ D.outsideDeferred (j / 2) = true := by
      simp only [isDeferredCell, Bool.or_eq_true, isSliceDeferred, isOutsideDeferred,
        decide_eq_true_eq, hHalf]
      constructor
      · rintro (⟨c, hc, _⟩ | ⟨_, htrue⟩)
        · exact (own c hc).elim
        · exact htrue
      · intro htrue
        exact Or.inr ⟨own, htrue⟩
    fin_cases k
    · change (if D.isDeferredCell point.length j = true then 0 else fold point (T 0) j) =
        fold point (T 0) j
      split_ifs with hdef
      · have htrue := hOutMatch.mp hdef
        have hFold := D.fold_outside_deferred h hTaskLt htrue
          (show j % 2 < 2 ^ (D.blockVars - point.length) by rw [hHalf]; exact Nat.mod_lt j two_pos)
        have hJDecomp : j / 2 * 2 ^ (D.blockVars - point.length) + j % 2 = j := by
          rw [hHalf]; omega
        rw [hJDecomp] at hFold
        exact hFold.symm
      · rfl
    · change (if D.isDeferredCell point.length j = true then D.restore point j
        else if D.isDeferredCell point.length j = true then 0 else fold point (T 1) j) =
        fold point (T 1) j
      split_ifs with hdef
      · apply D.restore_eq point j last hj
        simp only [isDeferredCell, Bool.or_eq_true, isSliceDeferred, isOutsideDeferred,
          decide_eq_true_eq, hHalf] at hdef
        exact hdef
      · rfl
    · simp [deferredJoin, own, e]
    · simp [deferredJoin, own, hInv0]
    · simp [deferredJoin, own, b]
    · simp [deferredJoin, own, s]

private theorem deferredSample_eq {point : List K} {ts : C → TrackerState K}
    (ok : D.Tracks point ts) (h : point.length < D.blockVars) (hBlockN : D.blockVars ≤ n) (x : K) :
    D.deferredSample point (D.deferredEntries point.length (fun k => fold point (T k))) ts x =
      (combRound n T mainComb point).eval x := by
  rw [Scaled.slice_round_all T n D.slice univ point (fun c _ => D.fits c)
    (fun c _ => h.trans_le (D.width c)) (fun c _ d _ => D.apart c d),
    Polynomial.eval_add, Polynomial.eval_finsetSum, Scaled.outsideAll, Polynomial.eval_finsetSum]
  unfold deferredSample
  refine congrArg₂ (· + ·) (sum_congr rfl fun j hj => ?_) (sum_congr rfl fun c _ => ?_)
  · have jLt : j < 2 ^ (n - point.length - 1) := mem_range.mp (mem_sdiff.mp hj).1
    have out (c : C) : j ∉ StructuredLayout.cells (D.slice c) (point ++ [x]).length := by
      have neg : j ∉ Scaled.pairRange (D.slice c) point.length :=
        fun mem => (mem_sdiff.mp hj).2 (mem_biUnion.mpr ⟨c, mem_univ _, mem⟩)
      simpa only [StructuredLayout.cells, StructuredLayout.base, List.length_append,
        List.length_singleton, Scaled.pairRange, Scaled.firstPair, Nat.sub_sub] using neg
    have zero := D.outside_fold (point := point ++ [x]) (by simpa using h) out
    simp only [fold_append_single] at zero
    rw [LookupTail.pair_eval]
    simp only [LookupTail.pairEval, zero.1, zero.2.2, zero_mul, sub_zero, add_zero]
    cases hdef : D.outsideDeferred (j / 2 ^ (D.blockVars - (point.length + 1))) with
    | false =>
      have outCell (b : ℕ) (hb : b < 2) (c : C) :
          2 * j + b ∉ StructuredLayout.cells (D.slice c) point.length := by
        intro hc
        exact out c (by simpa only [List.length_append, List.length_singleton] using
          (D.cells_step_iff c h hb).mp hc)
      have hShift : 2 ^ (D.blockVars - point.length) = 2 * 2 ^ (D.blockVars - (point.length + 1)) := by
        rw [← pow_succ']; congr 1; omega
      have hAct (b : ℕ) (hb : b < 2) :
          D.outsideDeferred ((2 * j + b) / 2 ^ (D.blockVars - point.length)) = false := by
        rw [hShift, div_two_mul_step _ _ _ hb]; exact hdef
      have hDef0 := D.isDeferredCell_false_outside (outCell 0 (by decide)) (hAct 0 (by decide))
      have hDef1 := D.isDeferredCell_false_outside (outCell 1 (by decide)) (hAct 1 (by decide))
      simp only [add_zero] at hDef0
      simp [deferredEntries, bindLow, hDef0, hDef1]
    | true =>
      have hCellPow : 2 * 2 ^ (D.blockVars - (point.length + 1)) = 2 ^ (D.blockVars - point.length) := by
        rw [mul_comm, ← pow_succ]; congr 1; omega
      have hTaskPow : 2 ^ (n - point.length - 1) =
          2 ^ (n - D.blockVars) * 2 ^ (D.blockVars - (point.length + 1)) := by
        rw [← pow_add]; congr 1; omega
      have hTaskLt : j / 2 ^ (D.blockVars - (point.length + 1)) < 2 ^ (n - D.blockVars) := by
        rw [Nat.div_lt_iff_lt_mul (pow_pos two_pos _), ← hTaskPow]
        exact jLt
      have hRemLt : j % 2 ^ (D.blockVars - (point.length + 1)) <
          2 ^ (D.blockVars - (point.length + 1)) :=
        Nat.mod_lt j (pow_pos two_pos _)
      have hJDecomp : j = (j / 2 ^ (D.blockVars - (point.length + 1))) *
          2 ^ (D.blockVars - (point.length + 1)) + j % 2 ^ (D.blockVars - (point.length + 1)) := by
        have := Nat.div_add_mod j (2 ^ (D.blockVars - (point.length + 1)))
        linarith
      have hEvenEq : 2 * j = (j / 2 ^ (D.blockVars - (point.length + 1))) *
          2 ^ (D.blockVars - point.length) + 2 * (j % 2 ^ (D.blockVars - (point.length + 1))) := by
        rw [← hCellPow]; linarith
      have hOddEq : 2 * j + 1 = (j / 2 ^ (D.blockVars - (point.length + 1))) *
          2 ^ (D.blockVars - point.length) + (2 * (j % 2 ^ (D.blockVars - (point.length + 1))) + 1) := by
        rw [← hCellPow]; linarith
      have f0 := D.fold_outside_deferred h.le hTaskLt hdef
        (show 2 * (j % 2 ^ (D.blockVars - (point.length + 1))) <
          2 ^ (D.blockVars - point.length) by rw [← hCellPow]; omega)
      have f1 := D.fold_outside_deferred h.le hTaskLt hdef
        (show 2 * (j % 2 ^ (D.blockVars - (point.length + 1))) + 1 <
          2 ^ (D.blockVars - point.length) by rw [← hCellPow]; omega)
      rw [← hEvenEq] at f0; rw [← hOddEq] at f1
      simp [bindLow, f0, f1]
  · obtain ⟨b, rest, eq, drop, len, fits⟩ := D.roundBeta c h
    have splitFit : D.cut c ≤ (D.beta c).length := by
      rw [D.size c]; unfold StructuredLayout.cut; omega
    have step := eqTiles_wci_eq (T := Scaled.sliceTables T (D.slice c)) (ok c) splitFit len eq
      (by rw [D.size c]; exact D.check c) (lam := D.lam c) (by rw [D.size c]; exact D.constant c)
      _ fits x
    rw [D.size c] at step
    simp only [drop]
    have hShift0 : (fun j => D.deferredEntries point.length (fun k => fold point (T k)) 0
        (StructuredLayout.base (D.slice c) point.length + j)) =
        fold point (Scaled.sliceTables T (D.slice c) 0) := by
      simpa [deferredEntries] using D.shifted c h.le 0
    have hShift3 : (fun j => D.deferredEntries point.length (fun k => fold point (T k)) 3
        (StructuredLayout.base (D.slice c) point.length + j)) =
        fold point (Scaled.sliceTables T (D.slice c) 3) := by
      simpa [deferredEntries] using D.shifted c h.le 3
    have hG : ∀ k < 2 ^ ((D.slice c).vars - D.blockVars), D.deferred c k = none →
        ∀ r < 2 ^ (D.blockVars - point.length),
          D.deferredEntries point.length (fun a => fold point (T a)) 1
            (StructuredLayout.base (D.slice c) point.length + (k * 2 ^ (D.blockVars - point.length) + r)) =
            fold point (Scaled.sliceTables T (D.slice c) 1)
              (k * 2 ^ (D.blockVars - point.length) + r) := by
      intro k hk hnone r hr
      have hFalse := D.isDeferredCell_false_slice c h hk hnone hr
      simp only [deferredEntries, Matrix.cons_val_one, Matrix.cons_val_zero,
        hFalse, Bool.false_eq_true, ↓reduceIte]
      exact congrFun (D.shifted c h.le 1) (k * 2 ^ (D.blockVars - point.length) + r)
    rw [hShift0, hShift3, D.deferredCombineRound_eq h c eq hG]
    exact step

private theorem deferredLeading_eq (i : ℕ) (s : DeferredPhase K C) :
    let third : (K → K) → K := fun f => f 3 - 3 * f 2 + 3 * f 1 - f 0
    third (D.deferredEvaluate i s) = 6 * D.deferredLeading i s := by
  intro third
  have hAdd (f g : K → K) : third (fun x => f x + g x) = third f + third g := by
    unfold third; ring
  have hSum {ι : Type} (s : Finset ι) (f : ι → K → K) :
      third (fun x => ∑ j ∈ s, f j x) = ∑ j ∈ s, third (f j) := by
    simp only [third, mul_sum, sum_sub_distrib, sum_add_distrib]
  have hProd (w g : ℕ → K) (j : ℕ) :
      third (fun x => bindLow x w j * bindLow x g j) = 0 := by
    unfold third bindLow; ring
  have hCubicPair (fac bb w0 w1 a0 a1 e : K) :
      third (fun x => -(fac * ((1 - x) * (1 - bb) + x * bb) *
        (e * (((1 - x) * w0 + x * w1) * ((1 - x) * a0 + x * a1))))) =
      6 * (-(fac * (bb + bb - 1)) * (e * ((w1 - w0) * (a1 - a0)))) := by
    unfold third; ring
  cases s with
  | blocks p U ts =>
    change third (fun x => D.deferredSample p U ts x) = _
    simp only [deferredSample, deferredLeading, hAdd, hSum, mul_sum]
    have hOut : (∑ j ∈ range (2 ^ (n - p.length - 1)) \
        univ.biUnion (fun c => Scaled.pairRange (D.slice c) p.length),
        third (fun x => if D.outsideDeferred (j / 2 ^ (D.blockVars - (p.length + 1))) = true
          then 0 else bindLow x (U 0) j * bindLow x (U 1) j)) = 0 := by
      refine sum_eq_zero fun j _ => ?_
      split_ifs
      · simp [third]
      · exact hProd ..
    rw [hOut, zero_add]
    refine sum_congr rfl fun c _ => ?_
    cases hdrop : (D.beta c).drop p.length with
    | nil => simp [third]
    | cons b rest =>
      let l := D.blockVars - (p.length + 1)
      let col0 : ℕ → K := fun j => U 0 (StructuredLayout.base (D.slice c) p.length + j)
      let col1 : ℕ → K := fun j => U 1 (StructuredLayout.base (D.slice c) p.length + j)
      let col3 : ℕ → K := fun j => U 3 (StructuredLayout.base (D.slice c) p.length + j)
      change third (fun x => D.deferredCombineRound c rest l col0 col1 col3 (ts c).factor b
        (D.lam c) (trackerEval (D.cut c) p.length (ts c) b rest x) x) =
        6 * D.deferredTileCubic c rest l col0 col3 (ts c).factor b
      unfold deferredCombineRound deferredTileCubic
      dsimp only
      have hWg : third (fun x => ∑ k ∈ range (2 ^ (rest.length - l)),
          match D.deferred c k with
          | some _ => 0
          | none => ∑ j ∈ range (2 ^ l),
              bindLow x col0 (2 ^ l * k + j) * bindLow x col1 (2 ^ l * k + j)) = 0 := by
        rw [hSum (range (2 ^ (rest.length - l))) (fun k x =>
          match D.deferred c k with
          | some _ => 0
          | none => ∑ j ∈ range (2 ^ l),
              bindLow x col0 (2 ^ l * k + j) * bindLow x col1 (2 ^ l * k + j))]
        refine sum_eq_zero fun k _ => ?_
        cases D.deferred c k with
        | some _ => simp [third]
        | none =>
          rw [hSum (range (2 ^ l)) (fun j x =>
            bindLow x col0 (2 ^ l * k + j) * bindLow x col1 (2 ^ l * k + j))]
          exact sum_eq_zero fun j _ => hProd ..
      have hSc : third (fun x => trackerEval (D.cut c) p.length (ts c) b rest x +
          D.lam c * ((1 - x) * (∑ k ∈ range (2 ^ (rest.length - l)),
            match D.deferred c k with
            | some (zi, _) => ((2 ^ l : ℕ) : K) * zi
            | none => ∑ j ∈ range (2 ^ l), col3 (2 * (2 ^ l * k + j))) +
            x * (∑ k ∈ range (2 ^ (rest.length - l)),
              match D.deferred c k with
              | some (zi, _) => ((2 ^ l : ℕ) : K) * zi
              | none => ∑ j ∈ range (2 ^ l), col3 (2 * (2 ^ l * k + j) + 1)))) = 0 := by
        unfold third trackerEval; ring
      have hTiles :
          third (fun x => -((ts c).factor * ((1 - x) * (1 - b) + x * b) *
            ∑ k ∈ range (2 ^ (rest.length - l)),
              match D.deferred c k with
              | some _ => 0
              | none => eqAt (rest.drop l) k *
                  eqTilesForRound (rest.take l) (min 8 (rest.take l).length)
                    (fun j => col0 (2 * (2 ^ l * k) + j))
                    (fun j => col3 (2 * (2 ^ l * k) + j)) x)) =
          6 * (-((ts c).factor * (b + b - 1)) *
            ∑ k ∈ range (2 ^ (rest.length - l)),
              match D.deferred c k with
              | some _ => 0
              | none => eqAt (rest.drop l) k *
                  ∑ j ∈ range (2 ^ (rest.take l).length),
                    eqAt (rest.take l) j *
                      ((col0 (2 * (2 ^ l * k + j) + 1) - col0 (2 * (2 ^ l * k + j))) *
                       (col3 (2 * (2 ^ l * k + j) + 1) - col3 (2 * (2 ^ l * k + j))))) := by
        simp only [mul_sum, ← sum_neg_distrib, hSum]
        refine sum_congr rfl fun k _ => ?_
        cases D.deferred c k with
        | some _ => simp [third]
        | none =>
          have hT (x : K) : eqTilesForRound (rest.take l) (min 8 (rest.take l).length)
              (fun j => col0 (2 * (2 ^ l * k) + j))
              (fun j => col3 (2 * (2 ^ l * k) + j)) x =
              ∑ j ∈ range (2 ^ (rest.take l).length),
                eqAt (rest.take l) j *
                  (bindLow x (fun j => col0 (2 * (2 ^ l * k) + j)) j *
                   bindLow x (fun j => col3 (2 * (2 ^ l * k) + j)) j) :=
            wci_eq (rest.take l) (min 8 (rest.take l).length) (min_le_right ..) _ _ x
          simp only [hT, mul_sum, ← sum_neg_distrib, hSum]
          refine sum_congr rfl fun j _ => ?_
          have hIdx0 : 2 * (2 ^ l * k) + 2 * j = 2 * (2 ^ l * k + j) := by ring
          have hIdx1 : 2 * (2 ^ l * k) + (2 * j + 1) = 2 * (2 ^ l * k + j) + 1 := by ring
          simp only [bindLow, hIdx0, hIdx1]
          have hc := hCubicPair (ts c).factor b
            (col0 (2 * (2 ^ l * k + j))) (col0 (2 * (2 ^ l * k + j) + 1))
            (col3 (2 * (2 ^ l * k + j))) (col3 (2 * (2 ^ l * k + j) + 1))
            (eqAt (rest.drop l) k * eqAt (rest.take l) j)
          unfold third at hc ⊢
          linear_combination hc
      unfold third at hWg hSc hTiles ⊢
      linear_combination hWg + hSc + hTiles
  | joined U =>
    change third (fun x => MainRounds.dense U (n - i) [] x) = _
    simp only [MainRounds.dense, List.length_nil, Nat.sub_zero, deferredLeading,
      ← List.sum_toFinset _ List.nodup_range, List.toFinset_range, hSum, mul_sum]
    refine sum_congr rfl fun j _ => ?_
    simp only [third, LookupTail.pairEval, fold, bindLow]
    ring

private theorem deferredStep_ok (hBlockN : D.blockVars ≤ n) {point : List K}
    {s : DeferredPhase K C} (ok : D.deferredValid point s) (short : point.length < n) (x : K) :
    D.deferredValid (point ++ [x]) (D.deferredStep x s) := by
  have hPairLt : ∀ j < 2 ^ (n - (point ++ [x]).length),
      2 * j < 2 ^ (n - point.length) ∧ 2 * j + 1 < 2 ^ (n - point.length) := by
    intro j hj
    simp only [List.length_append, List.length_singleton] at hj
    have hPow : 2 ^ (n - point.length) = 2 * 2 ^ (n - (point.length + 1)) := by
      rw [mul_comm, ← pow_succ, show n - (point.length + 1) + 1 = n - point.length by omega]
    omega
  cases s with
  | joined U =>
    intro k j hj
    obtain ⟨h0, h1⟩ := hPairLt j hj
    simp only [deferredBindEntries, fold_append_single, bindLow]
    rw [ok k (2 * j) h0, ok k (2 * j + 1) h1]
  | blocks p U ts =>
    obtain ⟨h, rfl, rfl, tracks⟩ := ok
    rw [deferredStep]
    split
    · rename_i last
      intro k j hj
      obtain ⟨h0, h1⟩ := hPairLt j hj
      simp only [deferredBindEntries, fold_append_single, bindLow]
      rw [D.deferredJoin_eq tracks last hBlockN (2 * j) h0 k,
        D.deferredJoin_eq tracks last hBlockN (2 * j + 1) h1 k]
    · rename_i notLast
      have hNext : p.length + 1 < D.blockVars := by omega
      refine ⟨by simp only [List.length_append, List.length_singleton]; exact hNext, rfl, ?_, ?_⟩
      · simp only [List.length_append, List.length_singleton]
        change (fun k => bindLow x (D.deferredEntries p.length (fun a => fold p (T a)) k)) = _
        rw [D.bindLow_deferredEntries x hNext]
        funext k j
        simp [deferredEntries, fold_append_single]
      · intro c
        obtain ⟨b, rest, eq, drop, len, _⟩ := D.roundBeta c h
        simp only [drop]
        have hCut : D.cut c < D.blockVars := D.cut_lt_blockVars c
        have hBlock : D.blockVars ≤ (D.beta c).length := by rw [D.size c]; exact D.width c
        have hDisp := trackerBindDeferredDispatch_eq (D.cut c) D.blockVars (D.dictLen c)
          (D.beta c) (D.codes c) (D.scaled c) (D.deferredScaled c) p (ts c) b x
          hCut hBlock (D.deferredDict_const c)
        have hCongr := trackerBind_congr
          (t₁ := fun j => dictAt (D.dictLen c) (D.scaled c) (D.codes c j))
          (t₂ := Scaled.sliceTables T (D.slice c) 4)
          (D.cut c) (D.beta c) (hCut.le.trans hBlock)
          (fun j hj => by rw [D.size c] at hj; exact (D.dict_eq c j hj).symm)
          p (ts c) b x
        rw [hDisp, hCongr]
        exact trackerBind_inv (tracks c) len eq x

private theorem deferredEvaluate_eq (hBlockN : D.blockVars ≤ n) {point : List K}
    {s : DeferredPhase K C} (ok : D.deferredValid point s) (short : point.length < n) (x : K) :
    D.deferredEvaluate point.length s x = (combRound n T mainComb point).eval x := by
  cases s with
  | blocks p U ts =>
    obtain ⟨h, rfl, rfl, tracks⟩ := ok
    exact D.deferredSample_eq tracks h hBlockN x
  | joined U =>
    have hEqDense : MainRounds.dense U (n - point.length) [] x =
        MainRounds.dense (fun k => fold point (T k)) (n - point.length) [] x := by
      simp only [MainRounds.dense, List.length_nil, Nat.sub_zero]
      congr 1
      refine List.map_congr_left fun j hj => ?_
      have hjLt : j < 2 ^ (n - point.length - 1) := List.mem_range.mp hj
      have hPow : 2 ^ (n - point.length) = 2 * 2 ^ (n - point.length - 1) := by
        rw [mul_comm, ← pow_succ, show n - point.length - 1 + 1 = n - point.length by omega]
      have h0 : 2 * j < 2 ^ (n - point.length) := by omega
      have h1 : 2 * j + 1 < 2 ^ (n - point.length) := by omega
      simp only [LookupTail.pairEval, fold, bindLow]
      rw [ok 0 (2 * j) h0, ok 0 (2 * j + 1) h1,
        ok 1 (2 * j) h0, ok 1 (2 * j + 1) h1,
        ok 2 (2 * j) h0, ok 2 (2 * j + 1) h1,
        ok 3 (2 * j) h0, ok 3 (2 * j + 1) h1,
        ok 4 (2 * j) h0, ok 4 (2 * j + 1) h1,
        ok 5 (2 * j) h0, ok 5 (2 * j + 1) h1]
    rw [deferredEvaluate, hEqDense, MainRounds.dense_eq]
    simp [combRound, fold]

private theorem deferredMessage_eq (hBlockN : D.blockVars ≤ n) (six : (6 : K) ≠ 0)
    {point : List K} {s : DeferredPhase K C} (ok : D.deferredValid point s)
    (short : point.length < n) {claim : K} (sum : combTruth n T mainComb point = claim) :
    (D.deferredMessage point.length s claim).toPoly = combRound n T mainComb point := by
  have truth := combRound_truth n 3 T mainComb mainComb_degree
  have degree := truth.degree point short
  have hEvalPoly : ∀ x : K, (combRound n T mainComb point).eval x =
      (combRound n T mainComb point).coeff 0 +
      (combRound n T mainComb point).coeff 1 * x +
      (combRound n T mainComb point).coeff 2 * x ^ 2 +
      (combRound n T mainComb point).coeff 3 * x ^ 3 := by
    intro x
    have h := coeffPoly_eval (fun i : Fin 4 => (combRound n T mainComb point).coeff i) x
    rw [coeffPoly_coeff _ degree] at h
    rw [h]
    simp [Fin.sum_univ_succ, add_assoc]
  have top : D.deferredLeading point.length s = (combRound n T mainComb point).coeff 3 := by
    apply mul_left_cancel₀ six
    rw [← D.deferredLeading_eq]
    dsimp only
    rw [D.deferredEvaluate_eq hBlockN ok short 3, D.deferredEvaluate_eq hBlockN ok short 2,
      D.deferredEvaluate_eq hBlockN ok short 1, D.deferredEvaluate_eq hBlockN ok short 0,
      hEvalPoly 3, hEvalPoly 2, hEvalPoly 1, hEvalPoly 0]
    generalize (combRound n T mainComb point).coeff 0 = c0
    generalize (combRound n T mainComb point).coeff 1 = c1
    generalize (combRound n T mainComb point).coeff 2 = c2
    generalize (combRound n T mainComb point).coeff 3 = c3
    ring
  have two : (2 : K) ≠ 0 := fun h => six (by rw [show (6 : K) = 2 * 3 by ring, h, zero_mul])
  rw [deferredMessage, D.deferredEvaluate_eq hBlockN ok short 0,
    D.deferredEvaluate_eq hBlockN ok short 2, top]
  exact cubicFromClaim_eq _ degree ((truth.halves point short).trans sum) two

end DeferredLayout

open ProtogaLattice.Exec.IVC.Lane.CompressedArgument

/-- Computable `Refinement` running the deferred structured main prover (`trackerInitDeferred`,
`trackerBindDeferredDispatch` with runtime `dictLen ≤ 2048 ∧ 64 ≤ 2 ^ split` binned dispatch,
zero-masked deferred weights during local rounds, deferred-chunk-skipping round sums/tiles, and
join-round restoration via `D.restore`). -/
def deferredMainRefinement {C : Type} [Fintype C] {T : Fin 6 → ℕ → K}
    (D : DeferredLayout C n T) (hBlockN : D.blockVars ≤ n) (six : (6 : K) ≠ 0)
    (claim₀ : K) (hclaim : claim₀ = combTruth n T mainComb []) :
    Refinement (mainRoundSpec n T) where
  State _ := DeferredLayout.DeferredPhase K C × K
  init := (D.deferredStart, claim₀)
  emit i s := D.deferredMessage i.val s.1 s.2
  bind i s x := (D.deferredStep x s.1, (D.deferredMessage i.val s.1 s.2).eval x)
  Inv i s pre := D.deferredValid (List.ofFn pre) s.1 ∧
    combTruth n T mainComb (List.ofFn pre) = s.2
  initial := by
    rw [List.ofFn_zero]
    exact ⟨D.deferredStart_ok, hclaim.symm⟩
  correct i s pre ok := by
    have eq := D.deferredMessage_eq hBlockN six ok.1 (by simp) ok.2
    rw [List.length_ofFn] at eq
    exact eq
  preserve i s pre ok x := by
    rw [ofFn_snoc]
    have short : (List.ofFn pre).length < n := by simp
    refine ⟨D.deferredStep_ok hBlockN ok.1 short x, ?_⟩
    have eq := D.deferredMessage_eq hBlockN six ok.1 short ok.2
    rw [List.length_ofFn] at eq
    rw [← UPoly.eval_toPoly, eq]
    exact ((combRound_truth n 3 T mainComb mainComb_degree).binds _ x short).symm

def structuredDeferred_replacement {C : Type} [Fintype C] {T : Fin 6 → ℕ → K}
    (D : DeferredLayout C n T) (hBlockN : D.blockVars ≤ n) (six : (6 : K) ≠ 0)
    (claim₀ : K) (hclaim : claim₀ = combTruth n T mainComb []) :
    SumcheckProverC.Replacement (TExpr.prover (TableRounds.columns n T) MainRounds.expression) :=
  MainRounds.ofToSpec (p := (deferredMainRefinement D hBlockN six claim₀ hclaim).prover)
    (deferredMainRefinement D hBlockN six claim₀ hclaim).prefix_correct

namespace MainLane.Batch

open ProtogaLattice.Math ProtogaLattice.Compression.Algebra
attribute [local instance] Circuit.fact_nonSquare_v1

/-- Constant inverse entry `aTable` on any cell of a lookup slice where `W = 0`. -/
noncomputable def zeroInv (P : Params Base E) (τ : Fin P.lookups → Base) (ch : Challenges P) : E :=
  ∑ k : Fin P.lookups, ch.psi k * algebraMap Base E ((1 : Base) / τ k)

/-- Constant scaled-inverse entry `bTable` on any cell of a lookup slice where `W = 0`. -/
noncomputable def zeroScaled (P : Params Base E) (τ : Fin P.lookups → Base) (ch : Challenges P) : E :=
  ∑ k : Fin P.lookups, ch.psi k * algebraMap Base E (τ k * ((1 : Base) / τ k))

/-- Any lookup-slice cell with `W = 0` has constant `aTable = zeroInv` and `bTable = zeroScaled`. -/
theorem zero_cell_inverses {P : Params Base E} (wf : WellFormed P) (W : ℕ → Base)
    (τ : Fin P.lookups → Base) (ch : Challenges P)
    (c : Fin P.claims) (tab : (P.shape c).lookup = true) {y : ℕ}
    (hy : y < 2 ^ (P.shape c).witness.vars) (hW : W ((P.shape c).witness.offset + y) = 0) :
    aTable P (MainLane.inverses P W τ) ch ((P.shape c).witness.offset + y) = zeroInv P τ ch ∧
    bTable P (MainLane.inverses P W τ) τ ch ((P.shape c).witness.offset + y) = zeroScaled P τ ch := by
  have hInv (k : Fin P.lookups) :
      inverseTable P (MainLane.inverses P W τ) k ((P.shape c).witness.offset + y) =
        algebraMap Base E ((1 : Base) / τ k) := by
    have hSmall : (P.shape c).witness.offset + y < 2 ^ P.spanVars := by
      have := (wf.span_fit c tab).1; omega
    rw [inverseTable, ite_eq_left hSmall]
    have hHon := MainLane.inverses_honest wf W τ c tab k y hy
    unfold inverseOf at hHon
    rw [← Nat.add_assoc, hHon, hW, sub_zero]
  constructor
  · unfold aTable zeroInv
    exact sum_congr rfl fun k _ => by rw [hInv k]
  · unfold bTable zeroScaled
    refine sum_congr rfl fun k _ => ?_
    rw [hInv k, map_mul]
    ring

/-- Registered batch instantiation of `DeferredLayout`, extending `structuredLayout`, wiring
`LookupTail.Window.select` + `MainLane.codes` for lookup slice zero-tail deferral, zero-witness
chunk deferral outside lookup slices, and the mathematical folded-weight restoration contract. -/
noncomputable def deferredLayout {κ a b z s : ℕ} (B : Batch κ a b z s n)
    (packed : Packed B.layout (a + b) B.bound B.table)
    (norm : ∀ d, B.table d = true →
      (negaNorm ProtogaLattice.Params.v1Modulus (2 ^ a)).vecNorm (B.witness d) ≤ B.bound d)
    (small : ∀ d, B.table d = true → 2 * B.bound d < ProtogaLattice.Params.v1Modulus)
    (hPos : 0 < a + b)
    (τ : Fin B.params.lookups → Base) (ch : Challenges B.params) :
    DeferredLayout {c : Fin B.params.claims // (B.params.shape c).lookup = true}
      B.params.witnessVars
      (mainTables B.params B.statement B.W (inverses B.params B.W τ) τ ch) :=
  let blk := min 16 (a + b)
  let selWindow (c : {c : Fin B.params.claims // (B.params.shape c).lookup = true}) :
      LookupTail.Window :=
    (MainLane.window (B.params.shape c).witness.vars blk).select
      (B.params.shape c) B.W (MainLane.codes (B.params.shape c).bound B.W)
  { toStructuredLayout := B.structuredLayout packed τ ch
    blockPos := Nat.lt_min.mpr ⟨by decide, hPos⟩
    outsideInv := fun j out => by
      have miss (c : Fin B.params.claims) (tab : (B.params.shape c).lookup = true) :
          ¬ ((B.params.shape c).witness.offset ≤ j ∧
            j < (B.params.shape c).witness.offset + 2 ^ (B.params.shape c).witness.vars) := by
        have := out ⟨c, tab⟩
        exact fun h => this.elim (not_lt_of_ge h.1) (not_le_of_gt h.2)
      change aTable B.params (inverses B.params B.W τ) ch j = 0
      refine sum_eq_zero fun k _ => ?_
      rw [inverseTable]
      split
      · rename_i smallJ
        simp only [inverses, Nat.add_comm _ j, Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt smallJ,
          Nat.add_mul_div_right _ _ (show 0 < 2 ^ B.params.spanVars by positivity),
          Nat.div_eq_of_lt smallJ, zero_add, dite_eq_left k.isLt]
        rw [ite_eq_right (by rintro ⟨c, tab, inside⟩; exact miss c tab inside), map_zero, mul_zero]
      · rw [mul_zero]
    dictLen := fun c => 2 * (B.params.shape c).bound + 1
    codes := fun c j => MainLane.codes (B.params.shape c).bound B.W ((B.params.shape c).witness.offset + j)
    scaled := fun c code =>
      ∑ k : Fin B.params.lookups,
        ch.psi k * algebraMap Base E (τ k * LookupTail.fromCode (τ k) (B.params.shape c).bound code)
    dict_eq := fun c j hj => by
      change j < 2 ^ (B.params.shape c).witness.vars at hj
      have wf := B.wellFormed packed
      have rel := B.relation packed norm
      obtain ⟨v, hv, hEq⟩ := (rel c.val).2.2 c.property j hj
      have hSmallBound : 2 * (B.params.shape c).bound < ProtogaLattice.Params.v1Modulus :=
        small c.val c.property
      have hCodeVal : MainLane.codes (B.params.shape c).bound B.W ((B.params.shape c).witness.offset + j) = v := by
        rw [MainLane.codes, hEq, tableValue, sub_add_cancel,
          ZMod.val_natCast_of_lt (by omega)]
      have hCodeLt : MainLane.codes (B.params.shape c).bound B.W ((B.params.shape c).witness.offset + j) <
          2 * (B.params.shape c).bound + 1 := by
        rw [hCodeVal]; omega
      rw [dictAt, ite_eq_left hCodeLt]
      change bTable B.params (inverses B.params B.W τ) τ ch ((B.params.shape c).witness.offset + j) = _
      unfold bTable
      refine sum_congr rfl fun k _ => ?_
      have hSmallJ : (B.params.shape c).witness.offset + j < 2 ^ B.params.spanVars := by
        have := (wf.span_fit c.val c.property).1; omega
      have hHon := MainLane.inverses_honest wf B.W τ c.val c.property k j hj
      unfold inverseOf at hHon
      rw [inverseTable, ite_eq_left hSmallJ, ← Nat.add_assoc, hHon, hCodeVal,
        LookupTail.fromCode, ite_eq_left (by omega), ← hEq, map_mul]
      ring
    deferred := fun c k =>
      let w := selWindow c
      if w.first ≤ k ∧ k < w.first + w.count then
        some (zeroInv B.params τ ch, zeroScaled B.params τ ch)
      else none
    outsideDeferred := fun task =>
      decide (∀ j < 2 ^ blk, B.W (task * 2 ^ blk + j) = 0)
    deferred_slice := fun c k hk zi zs hdef j hj => by
      change k < 2 ^ ((B.params.shape c).witness.vars - blk) at hk
      change j < 2 ^ blk at hj
      let w := selWindow c
      have hCond : w.first ≤ k ∧ k < w.first + w.count ∧
          zi = zeroInv B.params τ ch ∧ zs = zeroScaled B.params τ ch := by
        dsimp only at hdef
        split_ifs at hdef with hcond
        obtain ⟨rfl, rfl⟩ := Prod.mk.inj (Option.some.inj hdef)
        exact ⟨hcond.1, hcond.2, rfl, rfl⟩
      obtain ⟨hGe, hLt, rfl, rfl⟩ := hCond
      have hBits : w.bits = blk := by
        change min blk (B.params.shape c).witness.vars = blk
        exact min_eq_left ((min_le_right ..).trans (packed.size c.val).ge)
      have hChecked := LookupTail.Window.select_checked
        (MainLane.window (B.params.shape c).witness.vars blk)
        (B.params.shape c) B.W (MainLane.codes (B.params.shape c).bound B.W)
      simp only [LookupTail.Window.checked, LookupTail.Window.zeroChunk, List.all_eq_true,
        List.mem_range, decide_eq_true_eq] at hChecked
      have hCell := hChecked (k - w.first) (show k - w.first < w.count by omega) j (by rw [hBits]; exact hj)
      have hW0 : B.W ((B.params.shape c).witness.offset + (k * 2 ^ blk + j)) = 0 := by
        have hIdx : w.cell (B.params.shape c).witness (k - w.first) j =
            (B.params.shape c).witness.offset + (k * 2 ^ blk + j) := by
          simp only [LookupTail.Window.cell, hBits, Nat.add_sub_of_le hGe]
        rw [← hIdx]
        exact hCell.1
      have hy : k * 2 ^ blk + j < 2 ^ (B.params.shape c).witness.vars := by
        have hblkLe : blk ≤ (B.params.shape c).witness.vars :=
          (min_le_right ..).trans (packed.size c.val).ge
        have h1 : (k + 1) * 2 ^ blk ≤
            2 ^ ((B.params.shape c).witness.vars - blk) * 2 ^ blk :=
          Nat.mul_le_mul_right _ hk
        rw [← pow_add, Nat.sub_add_cancel hblkLe, Nat.add_mul, one_mul] at h1
        omega
      have hInv := zero_cell_inverses (B.wellFormed packed) B.W τ ch c.val c.property hy hW0
      refine ⟨?_, hInv.1, hInv.2⟩
      change algebraMap Base E (B.W ((B.params.shape c).witness.offset + (k * 2 ^ blk + j))) = 0
      rw [hW0, map_zero]
    deferred_outside := fun task _ hdef j hj => by
      change j < 2 ^ blk at hj
      have hW0 : B.W (task * 2 ^ blk + j) = 0 :=
        (of_decide_eq_true hdef) j hj
      change algebraMap Base E (B.W (task * 2 ^ blk + j)) = 0
      rw [hW0, map_zero]
    restore := fun p j =>
      fold p (mainTables B.params B.statement B.W (inverses B.params B.W τ) τ ch 1) j
    restore_eq := fun _ _ _ _ _ => rfl }

end MainLane.Batch
end ProtogaLattice.Compression.Verifier

namespace ProtogaLattice.Exec.IVC.Lane.CompressedArgument.Registered.Inputs

open Circuit Compression.Verifier CompressedTranscript Online CompressedVerifiedFile
open ScheduledFile (pinnedSeed)
attribute [local instance] fact_nonSquare_v1

/-- Registered kind-15 main sum-check replacement using `deferredMainRefinement` with
`LookupTail.Window.select`, `MainLane.codes`, runtime binned dispatch, zero-masked deferred
weights during local rounds, and join-round restoration. -/
noncomputable def structuredDeferred {e k : ℕ} (x : Inputs e k)
    (wr wf : Fin k → Fin (2 ^ 19) → RqC ProtogaLattice.Params.v1Modulus 64)
    (ok : x.Honest wr wf)
    (f : Fin k → FreshDraws) (w : Weights (claimCount x.steps) (tableSpan (List.ofFn x.steps))) :
    SumcheckProverC.Replacement ((x.prover wr wf).main f w) :=
  open Classical in
  let B := batch x.size pinnedSeed x.blocks x.spans x.setup x.runs wr wf f
  let P := B.params
  let τ := lookupPoint P rfl w
  let ch := mainPoint P rfl w
  if regular : ∀ c, (P.shape c).lookup = true → ∀ j, ∀ v < 2 * (P.shape c).bound + 1,
      τ j ≠ tableValue (P.shape c).bound v then
    let packed := CompressedSchedule.packed x.size pinnedSeed x.blocks x.spans x.steps x.row x.selected
    have norm := (witnesses x.size pinnedSeed x.blocks x.spans x.setup x.runs wr wf f
      ok.running ok.fresh).2
    have hBlockN : (B.deferredLayout packed norm (fun i _ => x.bound_small i) (by decide) τ ch).blockVars ≤
        P.witnessVars := by
      have hMem : x.row ∈ CompressedSchedule.rows :=
        (CompressedSchedule.selected_dimensions _ _ x.selected).1
      have hGe : ∀ r ∈ CompressedSchedule.rows, 16 ≤ r.1 := by decide
      exact hGe x.row hMem
    structuredDeferred_replacement
      (B.deferredLayout packed norm (fun i _ => x.bound_small i) (by decide) τ ch)
      hBlockN (by decide) (claimedSum P B.statement ch) (by
        have well := B.wellFormed packed
        let V := MainLane.inverses P B.W τ
        have sum := honest_sum B.statement B.W V τ ch well (B.relation packed norm)
          (B.counts_honest packed) (MainLane.inverses_honest well B.W τ)
          (MainLane.tables_distinct (fun i _ => x.bound_small i)) regular
        exact ((main_truth_nil B.statement B.W V τ ch).trans sum).symm)
  else (x.prover wr wf).unchanged.main f w

/-- Replacing the registered kind-15 main sum-check prover with `structuredDeferred` preserves
exact file bytes, canonical readback, and the registered passing checks (`x.Passes`). -/
theorem structuredDeferred_file {e k : ℕ} (x : Inputs e k)
    (wr wf : Fin k → Fin (2 ^ 19) → RqC ProtogaLattice.Params.v1Modulus 64)
    (ok : x.Honest wr wf) (regular : x.Regular wr wf) :
    let data := x.bytes ((x.prover wr wf).replace { (x.prover wr wf).unchanged with
      main := x.structuredDeferred wr wf ok })
    data = x.bytes (x.prover wr wf) ∧
      CompressedVerifiedFile.read x.st x.key x.pp data = some (x.file wr wf) ∧
      x.Passes (x.file wr wf) :=
  ⟨x.bytes_eq wr wf _, x.read_passing wr wf _ ok regular⟩

/-- Given opening verification on the canonical file, replacing the registered kind-15 main
sum-check prover with `structuredDeferred` preserves full `CompressedVerifiedFile.checked`
acceptance. -/
theorem structuredDeferred_checked {e k : ℕ} (x : Inputs e k)
    (wr wf : Fin k → Fin (2 ^ 19) → RqC ProtogaLattice.Params.v1Modulus 64)
    (ok : x.Honest wr wf) (regular : x.Regular wr wf)
    (verify : VerifyOpening)
    (openingOK : let f := x.file wr wf
      verify x.key x.row f.draws.sessionBytes
        (f.requests x.st x.size pinnedSeed x.blocks x.spans x.setup rfl rfl x.key)
        f.arg.opening.2.val = true) :
    CompressedVerifiedFile.checked x.st x.size pinnedSeed x.blocks x.spans x.setup rfl rfl x.key verify
      (x.bytes ((x.prover wr wf).replace { (x.prover wr wf).unchanged with
        main := x.structuredDeferred wr wf ok })) = some (x.file wr wf) :=
  x.checked wr wf { (x.prover wr wf).unchanged with main := x.structuredDeferred wr wf ok }
    ok regular verify openingOK

end ProtogaLattice.Exec.IVC.Lane.CompressedArgument.Registered.Inputs
