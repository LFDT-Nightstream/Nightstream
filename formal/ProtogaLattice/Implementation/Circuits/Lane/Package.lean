import ProtogaLattice.Implementation.Circuits.Assembly.Assembly
import ProtogaLattice.Proofs.FPrime.V1

/-!
# `F'`'s package on the lane cube: its CCS and `pp` from the rows' own terms

Decision records: `paper/decisions/DR-030-hybrid-encoding.md`, unit H4, and
`paper/decisions/DR-018-recursive-verifier.md`, Phases 6b and 9b, as DR-027's
`Circuit.StackPackage`. The package carries `F'`'s CCS alone and `pp`, and Lean computes them
through `compileCells`, since `compile`'s dense forms are out of reach at `2^25` rows. Rust
assembles `F'` alone with a block's cells (`assembleCells`), and that is the assembled CCS.

* `laneFprimeShape_eq`, `laneFprimeCCS_eq`, `pp_laneFprimeIVC`: the shape, the assembled CCS and
  `pp` through `compileCells`, with the key's `2^{ℓ₁}` ring elements and the layout's words in
  `pp`.
* `laneFprimeAlone`, `v1LaneAlone`: `F'` alone, the link rows and its rows, and at v1 the same for
  every seed, block and spans (`v1LaneAlone_eq`).
* `assembleCells_laneFprimeCCS`: Rust's assembly of `F'` alone and a block's cells that meet the
  assembler's invariants and fit is the assembled CCS of the IVC with the block they define.
* `laneVerifierFC_padCols`, `laneFprimeRowsOf_v1_padCols`: `F'` reads its CCS's cells by their
  columns' numbers, so on a CCS widened to more columns (`FqCCS.padCols`) it is the same circuit,
  and at v1 its rows are the same at every `ℓz` with `17 ≤ 2^{ℓz}`.
* `v1LaneAlone_eq_padCols`: at v1, `F'` alone on `2^{ℓz} ≥ 2^17` columns is `F'` alone on `2^17`
  columns, the CCS `ccs.bin` holds, with its columns widened: the same rows, the same cells and the
  same terms. `F'`'s rows read only its own columns (`laneFprimeRowsOf_dependsBelow`), which end at
  97,635, below `2^17`.
* `v1_laneAssembleCells`, `v1_lanePp`: at v1, Rust's assembly of the package widened to `2^{ℓz}`
  and a block's cells, with `z_i` from CCS column 26, the block's rows from `v1LaneFirstRow`, its
  own columns from `v1LaneFirstColumn`, and spans, one an own column, whose layout takes at most
  `2^19` elements, is the assembled CCS of v1's IVC with that block, and its `pp` is `ppDigest` of
  that assembly.
-/

namespace ProtogaLattice.Exec.Circuit

variable (gates : SamplerGates)

open ProtogaLattice.Exec.IVC

local notation "Q" => Params.v1Modulus

/-! ## `F'` reads its CCS's columns by number -/

section Widen

variable {q : ℕ} [NeZero q] [Fact (Odd q)] (r : ℕ)

theorem pubValFC_padCols {ℓn ℓz ℓz' s : ℕ} (C : FqCCS q (2 ^ ℓn) (2 ^ ℓz) s)
    (h : 2 ^ ℓz ≤ 2 ^ ℓz') (x : Fin (C.w + C.w) → Lin q) (u : Fin ℓn → ELin q) (l : Fin s) :
    pubValFC r (C.padCols h) x u l = pubValFC r C x u l := by
  unfold pubValFC
  rw [← pubCellsFC_castLE r u x h]
  show pubCellsFC r u x (((C.mats l).map _).filter _) = _
  rw [List.filter_map]
  rfl

theorem lanePubFC_padCols {ℓ₀ ℓ₁ z z' s : ℕ} (C : FqCCS q (2^(ℓ₀+ℓ₁)) (2^z) s)
    (h : 2^z ≤ 2^z') (T : List (ELin q)) (x : Fin (C.w + C.w) → Lin q)
    (ρ : Fin (ℓ₀ + ℓ₁) → ELin q) (l : Fin s) :
    lanePubFC r T x ρ (((C.padCols h).mats l).filter fun c => (C.padCols h).isPub c.col) =
      lanePubFC r T x ρ ((C.mats l).filter fun c => C.isPub c.col) := by
  rw [← lanePubFC_castLE r h]
  change lanePubFC r T x ρ (((C.mats l).map _).filter _) = _
  rw [List.filter_map]
  rfl

theorem laneFinalVFC_padCols {ℓ₀ ℓ₁ ℓz ℓz' s : ℕ} (b : ℕ) (cs : FqCCS q (2 ^ (ℓ₀ + ℓ₁)) (2 ^ ℓz) s)
    (h : 2 ^ ℓz ≤ 2 ^ ℓz') (Tρ : List (ELin q)) (x : Fin (cs.w + cs.w) → Lin q) (α ρ : Fin (ℓ₀ + ℓ₁) → ELin q)
    (γ γ2 : ELin q) (v1 : Fin (s + 1) → ELin q) (v0 : ELin q) :
    laneFinalVFC r b (cs.padCols h) Tρ x α ρ γ γ2 v1 v0 = laneFinalVFC r b cs Tρ x α ρ γ γ2 v1 v0 := by
  unfold laneFinalVFC
  have pubs := funext (lanePubFC_padCols r cs h Tρ x ρ)
  rw (config := {transparency := .all}) [pubs]
  rfl

variable [Fact q.Prime] [Fact (NonSquare q r)] {N κ ℓ₀ ℓ₁ ℓz ℓz' s ℓ₂ t M : ℕ} [NeZero N]
  (hq : 2 * N < q) (idx : (Fin ℓ₀ → Bool) ≃ Fin M) (bits : Fin (s + 2) ↪ (Fin ℓ₂ → Bool)) (b : ℕ)
  (cs : FqCCS q (2 ^ (ℓ₀ + ℓ₁)) (2 ^ ℓz) s) (h : 2 ^ ℓz ≤ 2 ^ ℓz')

theorem laneValuesFC_padCols (x : Fin (cs.w + cs.w) → Lin q)
    (a : LaneAccC (RLin q N) (ELin q) κ ℓ₀ ℓ₁ s ℓ₂ t N) (α : Fin (ℓ₀ + ℓ₁) → ELin q)
    (βlo : Fin ℓ₀ → ELin q) (γ : ELin q) (ρ : Fin (ℓ₀ + ℓ₁) → ELin q) (lam : Fin ℓ₂ → ELin q)
    (ms : Fin (ℓ₀ + ℓ₁) → List (ELin q)) (v1 v0 : Fin (s + 2) → ELin q) :
    laneValuesFC r hq idx bits b (cs.padCols h) x a α βlo γ ρ lam ms v1 v0 =
      laneValuesFC r hq idx bits b cs x a α βlo γ ρ lam ms v1 v0 := by
  unfold laneValuesFC
  simp only [laneFinalVFC_padCols]

theorem laneCheckFC_padCols (e : Lin q) (x : Fin (cs.w + cs.w) → Lin q)
    (a : LaneAccC (RLin q N) (ELin q) κ ℓ₀ ℓ₁ s ℓ₂ t N) (α : Fin (ℓ₀ + ℓ₁) → ELin q)
    (βlo : Fin ℓ₀ → ELin q) (γ : ELin q) (ρ : Fin (ℓ₀ + ℓ₁) → ELin q) (lam : Fin ℓ₂ → ELin q)
    (ms : Fin (ℓ₀ + ℓ₁) → List (ELin q)) (v1 v0 : Fin (s + 2) → ELin q) (Y1 Y0 : Fin 2 → RLin q N) :
    laneCheckFC r hq idx bits b (cs.padCols h) e x a α βlo γ ρ lam ms v1 v0 Y1 Y0 =
      laneCheckFC r hq idx bits b cs e x a α βlo γ ρ lam ms v1 v0 Y1 Y0 := by
  unfold laneCheckFC
  rw [laneValuesFC_padCols]

end Widen

/-- The verifier on the lane cube is the same on a CCS and on that CCS with more columns: it reads
the CCS through its terms, its width and its public cells' columns by number. -/
theorem laneVerifierFC_padCols (r : ℕ) [Fact (NonSquare Q r)] {N ℓ₀ ℓ₁ ℓz ℓz' M s ℓ₂ κ t : ℕ}
    [NeZero N] (idx : (Fin ℓ₀ → Bool) ≃ Fin M) (bits : Fin (s + 2) ↪ (Fin ℓ₂ → Bool))
    (params : List ℕ) (b : ℕ) (cs : FqCCS Q (2 ^ (ℓ₀ + ℓ₁)) (2 ^ ℓz) s) (h : 2 ^ ℓz ≤ 2 ^ ℓz')
    (hN : N ≤ 64) (e : Lin Q) (x : LLaneStatement Q N κ ℓ₀ ℓ₁ s ℓ₂ t (cs.padCols h).w)
    (dig : List (Lin Q)) (π : LStackProof Q N ℓ₀ ℓ₁ (mergedKh b (cs.padCols h).degree)
      (mergedKh b (cs.padCols h).degree) (s + 2) t) :
    laneVerifierFC gates r idx bits params b (cs.padCols h) hN e x dig π =
      laneVerifierFC gates r idx bits params b cs hN e x dig π := by
  revert x π
  show ∀ (x : LLaneStatement Q N κ ℓ₀ ℓ₁ s ℓ₂ t cs.w)
    (π : LStackProof Q N ℓ₀ ℓ₁ (mergedKh b cs.degree) (mergedKh b cs.degree) (s + 2) t),
    laneVerifierFC gates r idx bits params b (cs.padCols h) hN e x dig π =
      laneVerifierFC gates r idx bits params b cs hN e x dig π
  intro x π
  unfold laneVerifierFC
  simp only [laneCheckFC_padCols]
  rfl

variable {r M κ ℓ₀ ℓ₁ ℓz ℓ₂ t : ℕ} [Fact (NonSquare Q r)] (X : LaneIVC Q r 64 M κ ℓ₀ ℓ₁ ℓz 4 ℓ₂ t)
  (h8 : 4 + 4 < 2 ^ ℓz) (k : ℕ) (hk : 2 ^ k + 1 < Q)

omit [Fact (NonSquare Q r)] in
/-- The shape `F'` is built against is `X` with `compileCells`'s CCS of the link rows as its CCS,
under the empty seed. -/
theorem laneFprimeShape_eq :
    laneFprimeShape X h8 = X.withCCS [] (compileCells (2 ^ (ℓ₀ + ℓ₁)) (2 ^ ℓz) 4 (linkRows 4)) h8 := by
  simp only [laneFprimeShape, linkedCCS, List.map_nil, List.append_nil, compile_eq]

/-- The assembled CCS is `compileCells` of the link rows, then `F'`'s rows and `X`'s block placed
after them, moved past the public columns. -/
theorem laneFprimeCCS_eq : laneFprimeCCS X h8 k hk = compileCells (2 ^ (ℓ₀ + ℓ₁)) (2 ^ ℓz) 4
    (linkRows 4 ++ (assemble (laneFprimeRowsOf X h8 k hk) (laneZiColumn X)
      (laneFprimeEnd X h8 k hk) X.app).map (Row.shift (1 + 4 + 4))) :=
  compile_eq _ _ _ _

/-- `pp` of the assembled decider key is `ppDigest` of `compileCells`'s CCS, under the key's seed,
with the layout's words. -/
theorem pp_laneFprimeIVC : (laneFprimeIVC X h8 k hk).pp = ppDigest Q X.sponge X.params X.dk.seed
    κ (2 ^ ℓ₁) (compileCells (2 ^ (ℓ₀ + ℓ₁)) (2 ^ ℓz) 4
      (linkRows 4 ++ (assemble (laneFprimeRowsOf X h8 k hk) (laneZiColumn X)
        (laneFprimeEnd X h8 k hk) X.app).map (Row.shift (1 + 4 + 4)))) X.layWords := by
  show ppDigest Q X.sponge X.params X.dk.seed κ (2 ^ ℓ₁) (laneFprimeCCS X h8 k hk) X.layWords = _
  rw [laneFprimeCCS_eq]

/-! ## Rust's assembly -/

/-- `F'` alone: the link rows and `F'`'s rows, the assembled CCS with no block. -/
def laneFprimeAlone : FqCCS Q (2 ^ (ℓ₀ + ℓ₁)) (2 ^ ℓz) 4 :=
  linkedCCS (2 ^ (ℓ₀ + ℓ₁)) 4 (laneFprimeRowsOf X h8 k hk) (2 ^ ℓz)

/-- `z_i` and `z_{i+1}` end before `F'`'s own columns. -/
theorem laneZiColumn_le_end : laneZiColumn X + X.zw + X.zw ≤ laneFprimeEnd X h8 k hk := by
  refine le_trans ?_ (laneInSlot_le_end X h8 k hk)
  show laneZiColumn X + X.zw + X.zw ≤
    4 * 1 + (4 * 1 + (4 * 1 + (1 + (X.zw * 1 + (X.zw * 1 + (X.zw * 1 + _))))))
  unfold laneZiColumn
  omega

/-- Rust's assembly of `F'` alone and a block's cells is `X`'s assembled CCS, when `X`'s block is
the one the cells define, the cells meet the assembler's invariants, and the block's rows and own
columns fit with `F'`'s. -/
theorem assembleCells_laneFprimeCCS (C : CellBlock Q) (hX : X.app = Block.ofCells C)
    (hC : C.WellFormed X.zw) (hR : 4 + 4 + (laneFprimeRowsOf X h8 k hk).length + C.used ≤ 2 ^ (ℓ₀ + ℓ₁))
    (hK : 1 + 4 + 4 + laneFprimeEnd X h8 k hk + C.k ≤ 2 ^ ℓz) :
    assembleCells X.zw (1 + 4 + 4 + laneZiColumn X) (4 + 4 + (laneFprimeRowsOf X h8 k hk).length)
      (1 + 4 + 4 + laneFprimeEnd X h8 k hk) (laneFprimeAlone X h8 k hk) C =
        laneFprimeCCS X h8 k hk := by
  rw [laneFprimeCCS, hX]
  exact assembleCells_linkedCCS _ _ _ _ C hC (laneZiColumn_le_end X h8 k hk) hR hK

/-! ## At v1 -/

attribute [local instance high] neZero_64

attribute [local instance] fact_nonSquare_v1

variable {ℓz : ℕ} (h8 : 4 + 4 < 2 ^ ℓz)

/-- `F'` alone at v1. It is not compiled: as a closed constant, an executable would
compute it, with `compile`'s dense forms, when it starts. -/
noncomputable def v1LaneAlone : FqCCS Q (2 ^ (6 + 19)) (2 ^ ℓz) 4 :=
  laneFprimeAlone (v1LaneBase h8 [] ⟨0, []⟩ []) h8 6 v1_hk

/-- `F'` alone at v1 is the same for every seed, block and spans. -/
theorem v1LaneAlone_eq (seed : List UInt8) (B : Block Q 4) (spans : List Span) :
    laneFprimeAlone (v1LaneBase h8 seed B spans) h8 6 v1_hk = v1LaneAlone h8 := by
  unfold v1LaneAlone laneFprimeAlone laneFprimeRowsOf
  rw [laneFprimeOn_v1_seed]
  rfl

/-- `F'` at v1 reads its CCS through `laneVerifierFC` alone, so it is the same circuit on a CCS of
`2^{ℓz}` columns and on that CCS widened to `2^{ℓz'}`. -/
theorem laneFPrimeFC_v1_padCols {ℓz' : ℕ} (h8' : 4 + 4 < 2 ^ ℓz') (seed : List UInt8)
    (B : Block Q 4) (spans : List Span) (c : FqCCS Q (2 ^ (6 + 19)) (2 ^ ℓz) 4)
    (h : 2 ^ ℓz ≤ 2 ^ ℓz') (hc : c.w + c.w < 2 ^ ℓz)
    (hc' : (c.padCols h).w + (c.padCols h).w < 2 ^ ℓz') :
    laneFPrimeFC ((v1LaneBase h8' seed B spans).withCCS [] (c.padCols h) hc') fprime_hN 6 v1_hk
        (laneInputForms ((v1LaneBase h8' seed B spans).withCCS [] (c.padCols h) hc')) =
      laneFPrimeFC ((v1LaneBase h8 seed B spans).withCCS [] c hc) fprime_hN 6 v1_hk
        (laneInputForms ((v1LaneBase h8 seed B spans).withCCS [] c hc)) := by
  unfold laneFPrimeFC laneFoldStepFC
  simp only [LaneIVC.withCCS, laneVerifierFC_padCols]
  rfl

/-- At v1, `F'`'s rows are the same on `2^{ℓz'} ≥ 2^{ℓz}` columns as on `2^{ℓz}`, when the link
rows' 17 columns fit, for every seed, block and spans: the shape's CCS on more columns is the
shape's widened, and `F'` reads it by its columns' numbers. -/
theorem laneFprimeRowsOf_v1_padCols {ℓz' : ℕ} (h8' : 4 + 4 < 2 ^ ℓz') (h : 2 ^ ℓz ≤ 2 ^ ℓz')
    (h17 : 17 ≤ 2 ^ ℓz) (seed : List UInt8) (B : Block Q 4) (spans : List Span) :
    laneFprimeRowsOf (v1LaneBase h8' seed B spans) h8' 6 v1_hk =
      laneFprimeRowsOf (v1LaneBase h8 seed B spans) h8 6 v1_hk := by
  have hlink : linkedCCS (2 ^ (6 + 19)) 4 [] (2 ^ ℓz') =
      (linkedCCS (q := Q) (2 ^ (6 + 19)) 4 [] (2 ^ ℓz)).padCols h := by
    simp only [linkedCCS, List.map_nil, List.append_nil, compile_eq]
    exact compileCells_padCols h (by omega) 4 _ fun r hr => (linkRows_dependsBelow 4 r hr).mono h17
  have key : ∀ (c : FqCCS Q (2 ^ (6 + 19)) (2 ^ ℓz') 4) (hc : c.w + c.w < 2 ^ ℓz'),
      c = (linkedCCS (q := Q) (2 ^ (6 + 19)) 4 [] (2 ^ ℓz)).padCols h →
      rows ((laneFPrimeFC ((v1LaneBase h8' seed B spans).withCCS [] c hc) fprime_hN 6 v1_hk
          (laneInputForms ((v1LaneBase h8' seed B spans).withCCS [] c hc))).main.ops
          (laneInSlot ((v1LaneBase h8' seed B spans).withCCS [] c hc)).width) =
        laneFprimeRowsOf (v1LaneBase h8 seed B spans) h8 6 v1_hk := by
    rintro c hc rfl
    rw [laneFPrimeFC_v1_padCols h8 h8' seed B spans _ h h8 hc]
    rfl
  exact key _ h8' hlink

/-- `F'` alone at v1 on `2^{ℓz} ≥ 2^17` columns is `F'` alone on `2^17` columns, the CCS `ccs.bin`
holds, with its columns widened: the same rows, the same cells `(row, column, value)` in each
matrix, in order, and the same terms and state width. -/
theorem v1LaneAlone_eq_padCols (h : 2 ^ 17 ≤ 2 ^ ℓz) :
    v1LaneAlone h8 = (v1LaneAlone (ℓz := 17) (by norm_num)).padCols h := by
  have h17 : 4 + 4 < 2 ^ 17 := by norm_num
  have hend : laneFprimeEnd (v1LaneBase h17 [] ⟨0, []⟩ []) h17 6 v1_hk + (1 + 4 + 4) =
      v1LaneFirstColumn := by
    rw [← v1_laneFirstColumn h17 [] ⟨0, []⟩ []]
    omega
  unfold v1LaneAlone laneFprimeAlone linkedCCS
  rw [laneFprimeRowsOf_v1_padCols h17 h8 h (by norm_num) [] ⟨0, []⟩ [], compile_eq, compile_eq]
  refine compileCells_padCols h (by norm_num) 4 _ fun r hr => ?_
  rcases List.mem_append.mp hr with hr | hr
  · exact (linkRows_dependsBelow 4 r hr).mono (by norm_num)
  · obtain ⟨r', hr', rfl⟩ := List.mem_map.mp hr
    have hd := (laneFprimeRowsOf_dependsBelow (v1LaneBase h17 [] ⟨0, []⟩ []) h17 6 v1_hk r'
      hr').shift (1 + 4 + 4)
    rw [hend] at hd
    exact hd.mono (by norm_num [v1LaneFirstColumn])

/-- Own columns from `v1LaneFirstColumn` within `2^{ℓz}` take `2^{ℓz} ≥ 2^17`, since 97,635 is
above `2^16`. -/
theorem v1_lane17_le {k : ℕ} (hK : v1LaneFirstColumn + k ≤ 2 ^ ℓz) : 2 ^ 17 ≤ 2 ^ ℓz := by
  have h : 2 ^ 16 < 2 ^ ℓz := by
    rw [v1LaneFirstColumn] at hK
    norm_num
    omega
  exact Nat.pow_le_pow_right two_pos ((Nat.pow_lt_pow_iff_right (by norm_num)).mp h)

/-- Rust's assembly at v1: for a block's cells that meet the assembler's invariants on a state of 4
and whose rows from `v1LaneFirstRow` end within `2^25` and own columns from `v1LaneFirstColumn`
within `2^{ℓz}`, so `2^{ℓz} ≥ 2^17` (`v1_lane17_le`), and for spans, one an own column, whose layout from `v1LaneFirstColumn`
takes at most `2^19` elements, the block they define fits, and the assembly of the package, `F'`
alone on `2^17` columns, widened to `2^{ℓz}`, and the cells, with `z_i` and `z_{i+1}` from CCS
column 26, is the assembled CCS of v1's IVC with that block and those spans. -/
theorem v1_laneAssembleCells (seed : List UInt8) (C : CellBlock Q) (spans : List Span)
    (hC : C.WellFormed 4) (hR : v1LaneFirstRow + C.used ≤ 2 ^ (6 + 19))
    (hK : v1LaneFirstColumn + C.k ≤ 2 ^ ℓz) (hS : spans.length = C.k)
    (hE : spanElements 64 41 v1LaneFirstColumn spans ≤ 2 ^ 19) :
    V1LaneFits h8 (Block.ofCells C) spans ∧
      assembleCells 4 26 v1LaneFirstRow v1LaneFirstColumn
          ((v1LaneAlone (ℓz := 17) (by norm_num)).padCols (v1_lane17_le hK)) C =
        laneFprimeCCS (v1LaneBase h8 seed (Block.ofCells C) spans) h8 6 v1_hk := by
  rw [← v1LaneAlone_eq_padCols h8 (v1_lane17_le hK)]
  have hrows : (Block.ofCells C : Block Q 4).rows.length = C.used := by
    simp [Block.ofCells]
  refine ⟨(v1LaneFits_iff_first h8 _ spans).mpr ⟨by rw [hrows]; exact hR, hK, hS, hE⟩, ?_⟩
  have h' := assembleCells_laneFprimeCCS (v1LaneBase h8 seed (Block.ofCells C) spans) h8 6 v1_hk C
    rfl hC (by rw [v1_laneFirstRow h8]; exact hR) (by rw [v1_laneFirstColumn h8]; exact hK)
  rw [v1_laneFirstRow h8, v1_laneFirstColumn h8, v1LaneAlone_eq] at h'
  exact h'

/-- `pp` at v1 is `ppDigest` of Rust's assembly: of the seed, `κ = 17`, the key's `2^19` ring
elements, the package widened to `2^{ℓz}` columns with the block's cells, and the span layout's
words, for every block of cells and spans that `v1_laneAssembleCells` takes. -/
theorem v1_lanePp (seed : List UInt8) (C : CellBlock Q) (spans : List Span)
    (hC : C.WellFormed 4) (hR : v1LaneFirstRow + C.used ≤ 2 ^ (6 + 19))
    (hK : v1LaneFirstColumn + C.k ≤ 2 ^ ℓz) (hS : spans.length = C.k)
    (hE : spanElements 64 41 v1LaneFirstColumn spans ≤ 2 ^ 19) :
    (laneFprimeIVC (v1LaneBase h8 seed (Block.ofCells C) spans) h8 6 v1_hk).pp =
      ppDigest Q Duplex.v1 Params.v1.words seed 17 (2 ^ 19)
        (assembleCells 4 26 v1LaneFirstRow v1LaneFirstColumn
          ((v1LaneAlone (ℓz := 17) (by norm_num)).padCols (v1_lane17_le hK)) C)
        (spanWords v1LaneFirstColumn spans) := by
  rw [(v1_laneAssembleCells h8 seed C spans hC hR hK hS hE).2]
  rfl

end ProtogaLattice.Exec.Circuit
