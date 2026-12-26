import ProtogaLattice.Proofs.Accumulation.Hash.SpotDecider.Verifier
import ProtogaLattice.Proofs.Accumulation.Hash.Compiled.Parse

/-!
# The spot-check decider: one named input, its bad lists and its escape sets, counted

Decision record: `paper/decisions/DR-041-refresh-certificate.md`, section 7 (variant R), whose
final decider this one relaxes.

* `spotInput_injective`, `SpotNamed.unique`: the absorbed list fixes the accumulator and the
  message, so BackTrack names at most one of them at a state.
* `card_agree_add_hammingDist`: the positions where two words on the cube agree and their
  Hamming distance add up to `2^ν`.
* `spotBound`, `card_spotBad_le`: **the bad lists of the decider's squeeze number at most
  `spotBound`**, the share `((2^ν − e − 1)/2^ν)^queries (1 + 2^ν/|F|)^queries` of the lists of
  `queries` elements, for values that are distinct and below `|F|`. The second factor is the
  bias of positions read from field elements (`IndexDraw.density_position_le`).
* `card_spotTargets_le`, `spotEscBound`, `card_spotEsc_le`, `card_spotEscapes_le`: the escape
  sets are small, and the share of the permutations on which a computation draws an escape.
-/

namespace ProtogaLattice.Protocols.HashAccumulation.CompiledStep

open Finset ProtogaLattice.RoK ProtogaLattice.RoK.Code ProtogaLattice.RoK.HashTree
  ProtogaLattice.Exec

variable {F K : Type} [Field F] [Field K] [Algebra F K] [DecidableEq F]
  {r c m κ k ν lam l₂ s t ρ : ℕ} (Z : CompiledStep F K c m κ k ν lam l₂ s t ρ)
  (D : SpotDecider F c)

omit [DecidableEq F] in
/-- The absorbed list fixes the accumulator and the message. -/
theorem spotInput_injective {a a' : AccInstance Z.acc.Digest K m κ ν} {w w' : Fin k → K}
    (h : Z.spotInput a w = Z.spotInput a' w') : a = a' ∧ w = w' := by
  simp only [spotInput] at h
  obtain ⟨h, hw⟩ := List.append_inj h (by simp [length_encClaim])
  obtain ⟨hr, hc⟩ := List.append_inj h (by simp)
  refine ⟨?_, Z.encVec_injective hw⟩
  cases a
  cases a'
  simp only [AccInstance.mk.injEq]
  exact ⟨List.ofFn_injective hr, Z.encClaim_injective hc⟩

variable {Z D}

omit [DecidableEq F] in
/-- **At most one accumulator and message are named at a state.** -/
theorem SpotNamed.unique (hr : 0 < r) {roots : Finset (Fin c → F)}
    {h : List (Block F r c × Block F r c)} {x : Block F r c}
    {a a' : AccInstance Z.acc.Digest K m κ ν} {w w' : Fin k → K}
    (hn : Z.SpotNamed D roots h x a w) (hn' : Z.SpotNamed D roots h x a' w') :
    a = a' ∧ w = w' := by
  have e := hn.symm.trans hn'
  simp only [Search.found.injEq, Prod.mk.injEq, true_and, List.reverse_inj] at e
  have hops := Duplex.blocks_injective_of_erase hr D.tag
    (ops := [SpongeOp.absorb (Z.spotInput a w)]) (ops' := [SpongeOp.absorb (Z.spotInput a' w')])
    (by simp [SpongeOp.erase, length_spotInput]) e
  simp only [List.cons.injEq, SpongeOp.absorb.injEq, and_true] at hops
  exact Z.spotInput_injective hops

/-! ## The bad lists -/

omit [Field F] [Algebra F K] [DecidableEq F] [Field K] in
/-- The positions where two words on the cube agree and their Hamming distance add up to
`2^ν`. -/
theorem card_agree_add_hammingDist [DecidableEq K] (u v : (Fin ν → Bool) → K) :
    #{j : Fin (2 ^ ν) | u ((binEquiv ν).symm j) = v ((binEquiv ν).symm j)} + hammingDist u v =
      2 ^ ν := by
  have hmap : #{j : Fin (2 ^ ν) | u ((binEquiv ν).symm j) = v ((binEquiv ν).symm j)} =
      #{p : Fin ν → Bool | u p = v p} := by
    refine card_bij (fun j _ => (binEquiv ν).symm j) (fun j hj => ?_) (fun _ _ _ _ h =>
      (binEquiv ν).symm.injective h) fun p hp => ⟨binEquiv ν p, ?_, by simp⟩
    · simpa using hj
    · simpa using hp
  have hsplit := card_filter_add_card_filter_not (s := (univ : Finset (Fin ν → Bool)))
    fun p => u p = v p
  rw [hmap, hammingDist, hsplit, card_univ, Fintype.card_fun, Fintype.card_fin,
    Fintype.card_bool]

variable (Z D) in
/-- **The number `β` of the decider's squeeze**: the share
`((2^ν − e − 1)/2^ν)^queries (1 + 2^ν/|F|)^queries` of the lists of `queries` elements, for the
radius `e`. -/
noncomputable def spotBound [Fintype F] : ℕ :=
  ⌊(((2 ^ ν - Z.step.radius - 1 : ℕ) : ℝ) / (2 ^ ν : ℕ)) ^ D.queries *
      (1 + (2 ^ ν : ℝ) / Fintype.card F) ^ D.queries *
    (Fintype.card F : ℝ) ^ D.queries⌋₊

variable [Fintype F] [DecidableEq K]

omit [DecidableEq F] in
/-- The lists of `queries` elements whose every position is one where two words at distance
above the radius agree number at most `spotBound`. -/
theorem card_agreeLists_le (hval : Function.Injective Z.val)
    (hlt : ∀ x, Z.val x < Fintype.card F) {u v : (Fin ν → Bool) → K}
    (hfar : Z.step.radius < hammingDist u v) :
    #(listSet D.queries fun l => ∀ j, u (Z.spotPositions D l j) = v (Z.spotPositions D l j)) ≤
      Z.spotBound D := by
  classical
  set A : Finset (Fin (2 ^ ν)) :=
    univ.filter fun j => u ((binEquiv ν).symm j) = v ((binEquiv ν).symm j) with hA
  set B : Finset (Fin D.queries → Fin (2 ^ ν)) := Fintype.piFinset fun _ => A with hB
  have hcount : #(listSet D.queries fun l =>
      ∀ j, u (Z.spotPositions D l j) = v (Z.spotPositions D l j)) ≤
      #{xs : Fin D.queries → F | (fun i => IndexDraw.position Z.val (2 ^ ν) (xs i)) ∈ B} := by
    rw [listSet, card_map]
    refine card_le_card fun xs hxs => ?_
    simp only [mem_filter, mem_univ, true_and] at hxs ⊢
    simpa [hB, hA, Fintype.mem_piFinset, spotPositions] using hxs
  have hq : 0 < Fintype.card F := Fintype.card_pos
  have hdens := IndexDraw.density_position_le (n := 2 ^ ν) hval hlt rfl hq B
  have hcardB : #B = #A ^ D.queries := by
    rw [hB, Fintype.card_piFinset, prod_const, card_univ, Fintype.card_fin]
  have hAle : #A ≤ 2 ^ ν - Z.step.radius - 1 := by
    have : #A + hammingDist u v = 2 ^ ν := card_agree_add_hammingDist u v
    omega
  have hq' : (0 : ℝ) < Fintype.card F := by exact_mod_cast hq
  have hcard : (Fintype.card (Fin D.queries → F) : ℝ) = (Fintype.card F : ℝ) ^ D.queries := by
    rw [Fintype.card_fun, Fintype.card_fin]
    push_cast
    rfl
  have hAle' : (#A : ℝ) ≤ ((2 ^ ν - Z.step.radius - 1 : ℕ) : ℝ) := by exact_mod_cast hAle
  have hratio : (#A : ℝ) ^ D.queries / (((2 ^ ν : ℕ) : ℝ)) ^ D.queries ≤
      (((2 ^ ν - Z.step.radius - 1 : ℕ) : ℝ) / ((2 ^ ν : ℕ) : ℝ)) ^ D.queries := by
    rw [← div_pow]
    gcongr
  refine (Nat.cast_le.mpr hcount).trans (Nat.le_floor ?_)
  rw [hcard, div_le_iff₀ (pow_pos hq' _), hcardB] at hdens
  push_cast at hdens hratio ⊢
  exact hdens.trans (by gcongr)

/-- **The bad lists of the decider's squeeze number at most `spotBound`**, at every query, for
values that are distinct and below `|F|`. -/
theorem card_spotBad_le (hr : 0 < r) (hval : Function.Injective Z.val)
    (hlt : ∀ x, Z.val x < Fintype.card F) (roots : Finset (Fin c → F))
    (h : List (Block F r c × Block F r c)) (x : Block F r c) :
    #(Z.spotBad D roots h x) ≤ Z.spotBound D := by
  classical
  by_cases hex : ∃ a w, Z.SpotNamed D roots h x a w ∧ Z.SpotFar (pairsTrace h) a w
  · obtain ⟨a, w, hn, hfar⟩ := hex
    refine (card_le_card fun l hl => ?_).trans (card_agreeLists_le hval hlt hfar)
    rw [spotBad, mem_listSet] at hl
    obtain ⟨hlen, a', w', hn', -, hall⟩ := hl
    obtain ⟨rfl, rfl⟩ := hn.unique hr hn'
    exact mem_listSet.mpr ⟨hlen, hall⟩
  · have hempty : Z.spotBad D roots h x = ∅ := by
      refine eq_empty_of_forall_notMem fun l hl => hex ?_
      rw [spotBad, mem_listSet] at hl
      obtain ⟨-, a, w, hn, hfar, -⟩ := hl
      exact ⟨a, w, hn, hfar⟩
    rw [hempty]
    exact Nat.zero_le _

/-! ## The escape sets -/

omit [DecidableEq K] in
/-- The roots of the named inputs: one for the queried state and one for each known input. -/
theorem card_spotTargets_le (hr : 0 < r) (roots : Finset (Fin c → F))
    (h : List (Block F r c × Block F r c)) (q : PermQuery (Block F r c)) :
    #(Z.spotTargets D roots h q) ≤ #(dom h) + 1 := by
  classical
  have hsub : Z.spotTargets D roots h q ⊆ (insert q.point (dom h)).biUnion fun y =>
      univ.filter fun g => ∃ a w, Z.SpotNamed D roots h y a w ∧ g = a.root := by
    intro g hg
    simp only [spotTargets, mem_filter, mem_univ, true_and] at hg
    obtain ⟨y, hy, a, w, hn, hg⟩ := hg
    exact mem_biUnion.mpr ⟨y, hy, by
      simp only [mem_filter, mem_univ, true_and]
      exact ⟨a, w, hn, hg⟩⟩
  refine (card_le_card hsub).trans ((card_biUnion_le_card_mul _ _ 1 fun y _ => ?_).trans ?_)
  · refine card_le_one.mpr fun g hg g' hg' => ?_
    simp only [mem_filter, mem_univ, true_and] at hg hg'
    obtain ⟨a, w, hn, rfl⟩ := hg
    obtain ⟨a', w', hn', rfl⟩ := hg'
    rw [(hn.unique hr hn').1]
  · rw [mul_one]
    exact card_insert_le _ _

variable (Z) in
/-- **The number of escapes of the spot-check decider** at `k` known inputs and `n` roots: the
known capacities at every rate, and for the accumulators' tree the known outputs' digests, the
children of the known inputs and the roots of the named inputs, each at `|F|^(r − d) |F|^c`
states. -/
def spotEscBound (r n k : ℕ) : ℕ :=
  (2 * k + 1 + n) * Fintype.card (Fin r → F) +
    (k + (k + 1) * Z.acc.arity + (k + 1)) *
      (Fintype.card F ^ (r - Z.acc.digest) * Fintype.card F ^ c)

omit [DecidableEq K] in
/-- **The escape sets of the spot-check decider are small**, for a digest within the rate. -/
theorem card_spotEsc_le (hr : 0 < r) (hda : Z.acc.digest ≤ r) (roots : Finset (Fin c → F))
    (h : List (Block F r c × Block F r c)) (q : PermQuery (Block F r c)) :
    #(Z.spotEsc D roots h q) ≤ Z.spotEscBound r #roots #(dom h) := by
  have hφ := fun g : Fin Z.acc.digest → F => card_digestOf_eq_le (r := r) (c := c) hda g
  have h₁ := card_treeEsc_le roots (digestOf Z.acc.digest) hφ h q
  have h₂ := card_chunkEsc_le Z.acc.arity hφ h q
  have h₃ := (card_filter_dig_mem_le (digestOf Z.acc.digest) hφ
    (Z.spotTargets D roots h q)).trans
    (Nat.mul_le_mul_right _ (card_spotTargets_le hr roots h q))
  refine ((card_union_le _ _).trans (Nat.add_le_add ((card_union_le _ _).trans
    (Nat.add_le_add h₁ h₂)) h₃)).trans (le_of_eq ?_)
  unfold spotEscBound
  ring

omit [DecidableEq K] in
/-- **Escapes of the spot-check decider over a uniform permutation.** A computation of at most
`Q` forward and backward queries draws an escape of `spotEsc` on at most a
`∑_{k < Q} spotEscBound r #roots k / (|R||C| − k)` share of the permutations. -/
theorem card_spotEscapes_le (hr : 0 < r) (hda : Z.acc.digest ≤ r)
    (roots : Finset (Fin c → F)) {α : Type*}
    {A : OracleComp (PermQuery (Block F r c)) (Block F r c) α} {Q : ℕ} (hA : A.QueryBound Q) :
    (#{σ : Equiv.Perm (Block F r c) | PermEscapes (Z.spotEsc D roots) A [] σ} : ℚ) ≤
      permEscapeSum (Z.spotEscBound r #roots) (Fintype.card (Block F r c)) 0 Q *
        (Fintype.card (Block F r c)).factorial :=
  card_permEscapes_le _ _ (fun h q _ => card_spotEsc_le hr hda roots h q) hA

end ProtogaLattice.Protocols.HashAccumulation.CompiledStep
