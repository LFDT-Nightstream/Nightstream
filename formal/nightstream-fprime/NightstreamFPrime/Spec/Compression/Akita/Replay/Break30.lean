import NightstreamFPrime.Spec.Compression.Akita.Replay.Knowledge30
import NightstreamFPrime.Spec.Compression.Akita.Replay.Prefix
import NightstreamFPrime.Spec.Compression.Akita.Key30Instances

/-! A witness of `R_bind` from the extractor of the byte verifier for a row of `key30.aks` is a
solution of Module-SIS for a view of one flat setup vector (Akita revision `d50f700`,
`akita-types/src/proof/setup.rs`, `derive_public_matrix_prefix`; ePrint 2026/1983, revision of
2026-11-23, Section 4.3 with (35), Lemma 10.20, Lemma 9.1 and Theorem 10.46;
`SECURITY_MODEL.md`, `[MSIS]`; `Key30Instances.lean` has `Key30.Shared` and
`Key30.reduced_shared`).

- `Setup.cell S p` is the entry `p` of the flat vector `S`, and 0 after its entries.
  `Setup.view_congr` and `Setup.shared_congr`: a view reads only the cells below its size.
  `PathKey.shared_of_agree`, `Key.shared_of_agree`, `OpeningKey.shared_of_agree` and
  `Batch.OpenKey.shared_of_agree`: the keys `ofSetup` of a vector that agrees with `S` on the
  cells of their instances are the views of `S`.
- `wide30 pub` is the setup prefix of `2^23` elements of the replay, `reach30 ℓ` is the count of
  the cells that the matrices of the fold `ℓ` read, and `Coherent30 r pub` states that the setup
  prefix of each fold and of the terminal agrees with `wide30 pub` on these cells.
- `tower30_keys`: with `Coherent30`, each matrix of `tower30` is the view of the one vector
  `prefix30 r pub` (`Key30.Shared`).
- `tower30_solved`: each witness of `R_bind` that the extractor of `Key30.Tower.body` returns for
  `tower30`, for each prover, gives a solution of Module-SIS for the view of `prefix30 r pub` of
  one of the 54 instances of `Key30.views r`.
- `break30_solved`: each witness of `R_bind` that the extractor of `verifyProof_knowledge30`
  returns gives a solution of Module-SIS for the view of `prefix30 r pubV.sealed` of one of the
  54 instances of `Key30.views r`.
- `pagesFrom`, `expand_pages`, `expand_prefix`: the setup expansion of the code for a count of
  whole pages is a prefix of its expansion for a larger count of whole pages.
- `coherent30_of_expand`: when `Setup.expand` gives the `2^23` elements for the seed, the public
  input without the setup prefix of the caller satisfies `Coherent30` and the two setup
  hypotheses of `verifyProof_sound30`. `setupFor_get`, `coherent30_of_setup`: a public input with
  a setup array of `2^23` elements or more satisfies `Coherent30`. -/

set_option autoImplicit false

namespace NightstreamFPrime.Spec.Compression.Akita

namespace Setup

variable {N N' : ℕ}

/-- The entry `p` of the flat setup vector `S`, and 0 after its entries. -/
def cell (S : Fin N → Zq) (p : ℕ) : Zq := if inside : p < N then S ⟨p, inside⟩ else 0

/-- The view of an instance reads only the cells below the size of the instance. -/
theorem view_congr {S : Fin N → Zq} {S' : Fin N' → Zq} (I : Instance)
    (same : ∀ p < I.size, cell S p = cell S' p) : view I S = view I S' := by
  ext i j
  refine ext_coeff fun l small => ?_
  simp only [view, Matrix.of_apply, coeff_ofCoeffs _ small]
  exact same _ (I.index_lt i j small)

/-- `shared S d n width code` reads only the cells below `n·width·d`. -/
theorem shared_congr {S : Fin N → Zq} {S' : Fin N' → Zq} {d n width : ℕ} [NeZero d]
    {cols : Type} (code : cols → Fin width) (same : ∀ p < n * width * d, cell S p = cell S' p) :
    shared S d n width code = shared S' d n width code := by
  unfold shared
  rw [view_congr ⟨d, n, width, false, 0⟩ same]

end Setup

section Agree

variable {N N' : ℕ} {S : Fin N → Zq} {S' : Fin N' → Zq} {bound : ℕ}

/-- The compression maps of `S'` are the views of `S`, when the two vectors agree on the cells of
the instances of the path. -/
theorem PathKey.shared_of_agree (same : ∀ p < bound, Setup.cell S' p = Setup.cell S p) :
    (chain : Option ChainShape) → (∀ I ∈ pathInstances chain, I.size ≤ bound) →
      PathShared S chain (PathKey.ofSetup S' chain)
  | none, _ => trivial
  | some _, fits =>
      ⟨Setup.view_congr _ fun p small => same p (lt_of_lt_of_le small (fits _ List.mem_cons_self)),
        Setup.view_congr _ fun p small => same p (lt_of_lt_of_le small
          (fits _ (List.mem_cons_of_mem _ List.mem_cons_self)))⟩

/-- The commitment key of `S'` has the views of `S`, when the two vectors agree on the cells of
the instances of the shape. -/
theorem Key.shared_of_agree (same : ∀ p < bound, Setup.cell S' p = Setup.cell S p) (T : Shape)
    (fits : ∀ I ∈ T.instances false 0, I.size ≤ bound) : (Key.ofSetup S' T).Shared S :=
  ⟨Setup.shared_congr _ fun p small => same p (lt_of_lt_of_le small
      (fits (T.innerInstance false 0) List.mem_cons_self)),
    Setup.shared_congr _ fun p small => same p (lt_of_lt_of_le small
      (fits T.outerInstance (List.mem_cons_of_mem _ List.mem_cons_self))),
    PathKey.shared_of_agree same T.chain fun I member =>
      fits I (List.mem_cons_of_mem _ (List.mem_cons_of_mem _ member))⟩

/-- The opening key of `S'` has the views of `S`, when the two vectors agree on the cells of the
instances of the opening shape. -/
theorem OpeningKey.shared_of_agree (same : ∀ p < bound, Setup.cell S' p = Setup.cell S p)
    {T : Shape} (O : OpeningShape T) (fits : ∀ I ∈ O.instances, I.size ≤ bound) :
    (OpeningKey.ofSetup S' O).Shared S :=
  ⟨Setup.shared_congr _ fun p small => same p (lt_of_lt_of_le small
      (fits O.openInstance List.mem_cons_self)),
    PathKey.shared_of_agree same O.chain fun I member => fits I (List.mem_cons_of_mem _ member)⟩

/-- The shared opening key of `S'` has the views of `S`, when the two vectors agree on the cells
of the instances of the shared opening path. -/
theorem Batch.OpenKey.shared_of_agree (same : ∀ p < bound, Setup.cell S' p = Setup.cell S p)
    {n : ℕ} (B : Batch (Fin n)) (fits : ∀ I ∈ B.openInstances, I.size ≤ bound) :
    (Batch.OpenKey.ofSetup S' B).Shared S :=
  ⟨Setup.shared_congr _ fun p small => same p (lt_of_lt_of_le small
      (fits B.openInstance List.mem_cons_self)),
    PathKey.shared_of_agree same B.chain fun I member => fits I (List.mem_cons_of_mem _ member)⟩

end Agree

namespace Replay

open scoped BigOperators
open NightstreamFPrime.Spec.Compression.Lib
open NightstreamFPrime.Spec.Compression.Akita.Extract (Prefix Address)
open NightstreamFPrime.Spec.Checkpoint
open NightstreamFPrime.Spec.RandomOracle (OracleComp)
open Replayer

attribute [local instance low] Classical.propDecidable

section Cells

/-- A cell of the flat vector of an array is the element of the array. -/
theorem cell_flatOf (setup : Array Fq) (p : ℕ) :
    Akita.Setup.cell (flatOf setup) p = (Poly.get setup p).toZq := by
  unfold Akita.Setup.cell
  split
  · rfl
  · rename_i outside
    simp only [Poly.get, Array.getD, dite_eq_right outside, Fq.toZq_zero]

/-- `A_term` of a setup array is the view of its flat vector, in the order `innerSetupCode`. -/
theorem matrixOf_shared (T : Shape) (setup : Array Fq) :
    matrixOf T setup =
      Akita.Setup.shared (flatOf setup) T.innerDegree T.innerRank _ T.innerSetupCode := by
  ext row xu
  have index : ((T.innerSetupCode xu : Fin (T.blockLength * T.sourceDigits)) : ℕ) =
      xu.1 * T.sourceDigits + xu.2 := by
    show (xu.2 : ℕ) + T.sourceDigits * xu.1 = _
    rw [Nat.add_comm, Nat.mul_comm]
  rw [shared_flatOf, viewEntry, index]
  rfl

/-- The setup prefix of `2^23` elements of the replay: the elements that `flat30` reads. -/
def wide30 (pub : Public) : Array Fq := (pub.setupFor (2 ^ Key30.setupVars)).getD #[]

/-- The count of the cells of the flat setup vector that the matrices of the fold `ℓ` of a row of
`key30.aks` read from the setup prefix of this fold. The matrices `A`, `B` and `D` of the root are
views of `prefix30`, so the root has the cells of its compression maps only. -/
def reach30 : Fin 7 → ℕ := ![65536, 2097152, 1572864, 327680, 262144, 262144, 131072]

/-- The setup prefixes of the replay of `pub` are prefixes of one vector: the setup prefix of each
fold and of the terminal agrees with the setup prefix of `2^23` elements on the cells that the
matrices of the level read. -/
structure Coherent30 (r : Key30.Row) (pub : Public) : Prop where
  folds : ∀ (ℓ : Fin 7) (p : ℕ), p < reach30 ℓ →
    (Poly.get (setup30 r pub ℓ) p).toZq = (Poly.get (wide30 pub) p).toZq
  terminal : ∀ p < 131072, (Poly.get (full30 pub) p).toZq = (Poly.get (wide30 pub) p).toZq

/-- The instances of the matrices of each level of each row of `key30.aks` have at most
`reach30` cells, `A_term` has at most 131072 cells, and the table of the group of the setup
prefix has `2^23` cells. -/
theorem reach30_fits : ∀ r ∈ Key30.rows,
    ((∀ g : Fin 3, ∀ I ∈ pathInstances ((Key30.root r).shape g).chain, I.size ≤ 65536) ∧
      ∀ I ∈ pathInstances (Key30.root r).chain, I.size ≤ 65536) ∧
    ((∀ g : Fin 2, ∀ I ∈ ((Key30.level₁ r).shape g).instances false 0, I.size ≤ 2097152) ∧
      ∀ I ∈ (Key30.level₁ r).openInstances, I.size ≤ 2097152) ∧
    (∀ I ∈ Common.levelViews (Key30.level₂ r) false 0, I.size ≤ 1572864) ∧
    (∀ I ∈ Common.levelViews (Key30.level₃ r) false 0, I.size ≤ 327680) ∧
    (∀ I ∈ Common.levelViews Key30.level₄ false 0, I.size ≤ 262144) ∧
    (∀ I ∈ Common.levelViews Key30.level₅ false 0, I.size ≤ 262144) ∧
    (∀ I ∈ Common.levelViews Key30.level₆ false 0, I.size ≤ 131072) ∧
    (Key30.terminal.innerInstance false 0).size ≤ 131072 ∧
    ((Key30.level₁ r).shape 0).blocks * (((Key30.level₁ r).shape 0).blockLength *
      ((Key30.level₁ r).shape 0).innerDegree) = 2 ^ Key30.setupVars := by
  decide

variable {r : Key30.Row}

/-- A cell of `prefix30` is the element of the setup prefix of `2^23` elements. -/
theorem cell_prefix30 (member : r ∈ Key30.rows) (pub : Public) {p : ℕ}
    (small : p < 2 ^ Key30.setupVars) :
    Akita.Setup.cell (prefix30 r pub) p = (Poly.get (wide30 pub) p).toZq := by
  have cells := (reach30_fits r member).2.2.2.2.2.2.2.2
  have block : p / (((Key30.level₁ r).shape 0).blockLength *
      ((Key30.level₁ r).shape 0).innerDegree) < ((Key30.level₁ r).shape 0).blocks := by
    refine (Nat.div_lt_iff_lt_mul (Nat.pos_of_ne_zero fun zero => ?_)).mpr (cells ▸ small)
    rw [zero, Nat.mul_zero] at cells
    exact absurd cells (by decide)
  unfold Akita.Setup.cell
  rw [dite_eq_left small]
  show Shape.pad (Batch.shape (Key30.level₁ r) 0) (flat30 pub) p = _
  unfold Shape.pad
  rw [ite_eq_left block]
  rfl

/-- Each count `reach30 ℓ` is at most the `2^23` cells of `prefix30`. -/
theorem reach30_le : ∀ ℓ : Fin 7, reach30 ℓ ≤ 2 ^ Key30.setupVars := by decide

/-- The setup prefix of the fold `ℓ` agrees with `prefix30` on the cells below `bound`, when
`bound` is at most `reach30 ℓ`. -/
theorem agree30 (member : r ∈ Key30.rows) (pub : Public) (coherent : Coherent30 r pub)
    (ℓ : Fin 7) {bound : ℕ} (inside : bound ≤ reach30 ℓ) (p : ℕ) (small : p < bound) :
    Akita.Setup.cell (flatOf (setup30 r pub ℓ)) p = Akita.Setup.cell (prefix30 r pub) p := by
  rw [cell_flatOf,
    cell_prefix30 member pub (lt_of_lt_of_le small (inside.trans (reach30_le ℓ)))]
  exact coherent.folds ℓ p (lt_of_lt_of_le small inside)

end Cells

section Keys

variable {E : Type} [Field E] [Fintype E] [DecidableEq E] [Algebra Zq E] [Degree2 E]
  {r : Key30.Row} (member : r ∈ Key30.rows) (pub : Public) {Coord : Type}
  {block : (Key30.root r).Block → Coord} {block₁ : (Key30.level₁ r).Block → Coord}
  {block₂ : Fin (Key30.level₂ r).shape.blocks → Coord}
  {block₃ : Fin (Key30.level₃ r).shape.blocks → Coord}
  {block₄ : Fin Key30.level₄.shape.blocks → Coord} {block₅ : Fin Key30.level₅.shape.blocks → Coord}
  {block₆ : Fin Key30.level₆.shape.blocks → Coord} {blockL : Fin Key30.terminal.blocks → Coord}
  {total stage : ℕ}

local notation "o" =>
  tower30 (E := E) member pub block block₁ block₂ block₃ block₄ block₅ block₆ blockL total stage

/-- Each matrix of `tower30` is the view of the one flat setup vector `prefix30 r pub` of `2^23`
cells, with the degree, the rank and the width of its instance in `Key30.views r` (Akita
Section 4.3 with (35)), when the setup prefixes of the replay agree (`Coherent30`). -/
theorem tower30_keys (coherent : Coherent30 r pub) :
    Key30.Shared (prefix30 r pub) (o).key (o).openKey (o).key₁ (o).openKey₁ (o).key₂ (o).openKey₂
      (o).key₃ (o).openKey₃ (o).key₄ (o).openKey₄ (o).key₅ (o).openKey₅ (o).key₆ (o).openKey₆
      (o).terminal.matrix := by
  obtain ⟨⟨chains, chain⟩, ⟨groups₁, open₁⟩, views₂, views₃, views₄, views₅, views₆, last, -⟩ :=
    reach30_fits r member
  refine ⟨⟨fun g => ⟨rfl, rfl, ?_⟩, rfl, ?_⟩, ⟨fun g => ?_, ?_⟩, ⟨?_, ?_⟩, ⟨?_, ?_⟩, ⟨?_, ?_⟩,
    ⟨?_, ?_⟩, ⟨?_, ?_⟩, ?_⟩
  · exact PathKey.shared_of_agree (agree30 member pub coherent 0 (le_refl _)) _ (chains g)
  · exact PathKey.shared_of_agree (agree30 member pub coherent 0 (le_refl _)) _ chain
  · exact Key.shared_of_agree (agree30 member pub coherent 1 (le_refl _)) _ (groups₁ g)
  · exact Batch.OpenKey.shared_of_agree (agree30 member pub coherent 1 (le_refl _)) _ open₁
  · exact Key.shared_of_agree (agree30 member pub coherent 2 (le_refl _)) _
      fun I inside => views₂ I (List.mem_append_left _ inside)
  · exact OpeningKey.shared_of_agree (agree30 member pub coherent 2 (le_refl _)) _
      fun I inside => views₂ I (List.mem_append_right _ inside)
  · exact Key.shared_of_agree (agree30 member pub coherent 3 (le_refl _)) _
      fun I inside => views₃ I (List.mem_append_left _ inside)
  · exact OpeningKey.shared_of_agree (agree30 member pub coherent 3 (le_refl _)) _
      fun I inside => views₃ I (List.mem_append_right _ inside)
  · exact Key.shared_of_agree (agree30 member pub coherent 4 (le_refl _)) _
      fun I inside => views₄ I (List.mem_append_left _ inside)
  · exact OpeningKey.shared_of_agree (agree30 member pub coherent 4 (le_refl _)) _
      fun I inside => views₄ I (List.mem_append_right _ inside)
  · exact Key.shared_of_agree (agree30 member pub coherent 5 (le_refl _)) _
      fun I inside => views₅ I (List.mem_append_left _ inside)
  · exact OpeningKey.shared_of_agree (agree30 member pub coherent 5 (le_refl _)) _
      fun I inside => views₅ I (List.mem_append_right _ inside)
  · exact Key.shared_of_agree (agree30 member pub coherent 6 (le_refl _)) _
      fun I inside => views₆ I (List.mem_append_left _ inside)
  · exact OpeningKey.shared_of_agree (agree30 member pub coherent 6 (le_refl _)) _
      fun I inside => views₆ I (List.mem_append_right _ inside)
  · show matrixOf Key30.terminal (full30 pub) = _
    rw [matrixOf_shared]
    refine Akita.Setup.shared_congr _ fun p small => ?_
    have inside : p < 131072 := lt_of_lt_of_le small last
    rw [cell_flatOf, cell_prefix30 member pub (inside.trans (by decide))]
    exact coherent.terminal p inside

end Keys

section Solved

variable {E : Type} [Field E] [Fintype E] [DecidableEq E] [Algebra Zq E] [Degree2 E]
  {Coord : Type} [Fintype Coord] [DecidableEq Coord] {L B C S D total : ℕ} {r : Key30.Row}
  (member : r ∈ Key30.rows) (blocks : Blocks30 r Coord) (pubV : Public)
  (adversary : Digest.Run (Sponge.Base L B C) (Sponge.Y S C) (Sponge.Str D) (Bytes 32) ByteArray)

local notation "Reply" => (Option Coord → CodeSlot E)

local notation "Addr" => Address (Key30.Wire r E) total

/-- A witness of `R_bind` from the extractor of `Key30.Tower.body` for the tower `tower30` of a
public input `pub`, for each prover, each table, each tape and each budget, gives a solution of
Module-SIS for the view of the vector `prefix30 r pub` of one of the 54 instances of
`Key30.views r` (`Key30.reduced_shared`). `coherent`: the setup prefixes of the replay agree. -/
theorem tower30_solved (pub : Public) (apart : blocks.Apart) (inside : 586 < total)
    (kept : Common.Kept) (coherent : Coherent30 r pub)
    (prover : OracleComp Addr Reply (ℕ → Key30.Wire r E)) (budget : ℕ) (table : Addr → Reply)
    (tape : Tape Addr (Option Coord) (CodeSlot E) budget total) {broken : _}
    (result : Checkpoint.extract (blocks.body (E := E) member pub total) prover budget table
      tape = some (Sum.inr broken)) :
    Akita.Setup.Solved (Key30.views r) (prefix30 r pub) := by
  have inhabited : Nonempty Coord := blocks.inhabited
  exact Key30.reduced_shared (tower30_keys member pub coherent) broken
    (Key30.Tower.extract_sound
      (tower30_drawn member pub apart.root apart.level₁ apart.level₂ apart.level₃ apart.level₄
        apart.level₅ apart.level₆ apart.terminal inside kept) apart.slots prover budget table
      tape _ result).2

/-- A witness of `R_bind` from the extractor of the byte verifier for a row of `key30.aks` is a
solution of Module-SIS for a view of one flat setup vector (Akita Lemma 10.20 with (35), Table 3
and Lemma 9.1). For each table, each `aux`, each digest function, each tape and each budget: when
the extractor of `Key30.Tower.body` returns the witness `broken` of `R_bind` from the recording
prover `Model.closedProver` of `model30`, an instance `I` of the 54 views `Key30.views r` has a
solution of Module-SIS for the view `M_I(S)` of the vector `S = prefix30 r pubV.sealed` of `2^23`
cells, at the bound of the witness of its level (`Setup.Solved`). `coherent`: the setup prefixes
of the replay agree. The theorem has no hypothesis on the adversary or on the layout. -/
theorem break30_solved (apart : blocks.Apart) (inside : 586 < total) (kept : Common.Kept)
    (coherent : Coherent30 r pubV.sealed)
    (aux : Sponge.Base L B C → Sponge.Y S C) (hash : Sponge.Str D → Bytes 32) (budget : ℕ)
    (table : Addr → Reply) (tape : Tape Addr (Option Coord) (CodeSlot E) budget total)
    {broken : _}
    (result : Checkpoint.extract (blocks.body (E := E) member pubV.sealed total)
      ((model30 (E := E) member).closedProver blocks (pubV.withSponge Duplex.empty).sealed aux
        hash (game pubV adversary))
      budget table tape = some (Sum.inr broken)) :
    Akita.Setup.Solved (Key30.views r) (prefix30 r pubV.sealed) :=
  tower30_solved member blocks pubV.sealed apart inside kept coherent _ budget table tape result

end Solved

section Pages

/-- The loop of `Setup.expand`: the pages `g j` for `j` of the list, after the array `init`;
`none` when a page is `none`. -/
def pagesFrom (g : ℕ → Option (Array Fq)) (l : List ℕ) (init : Array Fq) : Option (Array Fq) :=
  l.foldlM (fun out j => do
    let elements ← g j
    return out ++ elements) init

theorem pagesFrom_cons (g : ℕ → Option (Array Fq)) (j : ℕ) (l : List ℕ) (init : Array Fq) :
    pagesFrom g (j :: l) init = (g j).bind fun e => pagesFrom g l (init ++ e) := by
  simp only [pagesFrom, List.foldlM_cons]
  cases g j <;> rfl

theorem pagesFrom_append (g : ℕ → Option (Array Fq)) (l l' : List ℕ) (init : Array Fq) :
    pagesFrom g (l ++ l') init = (pagesFrom g l init).bind (pagesFrom g l') := by
  induction l generalizing init with
  | nil => rfl
  | cons j l ih =>
      rw [List.cons_append, pagesFrom_cons, pagesFrom_cons]
      cases g j with
      | none => rfl
      | some e => exact ih _

theorem pagesFrom_congr {g g' : ℕ → Option (Array Fq)} {l : List ℕ}
    (same : ∀ j ∈ l, g j = g' j) (init : Array Fq) : pagesFrom g l init = pagesFrom g' l init := by
  induction l generalizing init with
  | nil => rfl
  | cons j l ih =>
      rw [pagesFrom_cons, pagesFrom_cons, same j List.mem_cons_self]
      congr 1
      funext e
      exact ih (fun k inside => same k (List.mem_cons_of_mem _ inside)) _

/-- The result of the loop has the elements of `init` and then `c` elements for each page. -/
theorem pagesFrom_grow {g : ℕ → Option (Array Fq)} {c : ℕ} {l : List ℕ}
    (sized : ∀ j ∈ l, ∀ e, g j = some e → e.size = c) {init out : Array Fq}
    (found : pagesFrom g l init = some out) :
    out.size = init.size + l.length * c ∧ ∀ p < init.size, Poly.get out p = Poly.get init p := by
  induction l generalizing init with
  | nil =>
      obtain rfl : init = out := Option.some.inj found
      exact ⟨by rw [List.length_nil, Nat.zero_mul, Nat.add_zero], fun _ _ => rfl⟩
  | cons j l ih =>
      rw [pagesFrom_cons] at found
      cases page : g j with
      | none =>
          rw [page] at found
          cases found
      | some e =>
          rw [page] at found
          obtain ⟨size, same⟩ := ih (fun k inside => sized k (List.mem_cons_of_mem _ inside))
            (init := init ++ e) found
          have width := sized j List.mem_cons_self e page
          refine ⟨?_, fun p small => ?_⟩
          · rw [size, Array.size_append, width, List.length_cons, Nat.succ_mul]
            omega
          · rw [same p (by rw [Array.size_append]; omega)]
            simp only [Poly.get, Array.getD_eq_getD_getElem?, Array.getElem?_append_left small]

/-- The setup expansion of the code for `k` whole pages: the loop on the pages `0` to `k − 1`
with 4096 elements each. -/
theorem expand_pages (seed : ByteArray) (k : ℕ) :
    Setup.expand seed (k * Setup.pageSize) =
      pagesFrom (fun j => Setup.page seed j Setup.pageSize) (List.range k) #[] := by
  have count : (k * Setup.pageSize + Setup.pageSize - 1) / Setup.pageSize = k := by
    unfold Setup.pageSize
    omega
  show pagesFrom (fun j => Setup.page seed j
      (min Setup.pageSize (k * Setup.pageSize - j * Setup.pageSize)))
    (List.range ((k * Setup.pageSize + Setup.pageSize - 1) / Setup.pageSize)) #[] = _
  rw [count]
  refine pagesFrom_congr (fun j inside => ?_) _
  have small := List.mem_range.mp inside
  have whole : min Setup.pageSize (k * Setup.pageSize - j * Setup.pageSize) = Setup.pageSize := by
    unfold Setup.pageSize
    omega
  show Setup.page seed j (min Setup.pageSize (k * Setup.pageSize - j * Setup.pageSize)) = _
  rw [whole]

/-- The setup expansion of the code for `a` whole pages is a prefix of its expansion for `b ≥ a`
whole pages (`derive_public_matrix_prefix`: each page has its own stream). -/
theorem expand_prefix (seed : ByteArray) {a b : ℕ} (le : a ≤ b) {wide : Array Fq}
    (found : Setup.expand seed (b * Setup.pageSize) = some wide) :
    ∃ short, Setup.expand seed (a * Setup.pageSize) = some short ∧
      short.size = a * Setup.pageSize ∧
      ∀ p < a * Setup.pageSize, Poly.get short p = Poly.get wide p := by
  obtain ⟨n, rfl⟩ := Nat.exists_eq_add_of_le le
  rw [expand_pages, List.range_add, pagesFrom_append] at found
  rw [expand_pages]
  have sized : ∀ l : List ℕ, ∀ j ∈ l, ∀ e, Setup.page seed j Setup.pageSize = some e →
      e.size = Setup.pageSize := fun _ j _ e page => (page_toList seed j _ page).2
  have zero : (#[] : Array Fq).size = 0 := rfl
  cases first : pagesFrom (fun j => Setup.page seed j Setup.pageSize) (List.range a) #[] with
  | none =>
      rw [first] at found
      cases found
  | some short =>
      rw [first] at found
      have size := (pagesFrom_grow (sized _) first).1
      rw [zero, List.length_range, Nat.zero_add] at size
      exact ⟨short, rfl, size, fun p small =>
        ((pagesFrom_grow (sized _) found).2 p (size ▸ small)).symm⟩

end Pages

section Seed

variable {r : Key30.Row}

/-- Without the setup prefix of the caller, the replay expands each setup prefix from the
seed. -/
theorem setupFor_sealed (pub : Public) {count : ℕ} (positive : 0 < count) :
    pub.sealed.setupFor count = Setup.expand pub.seed count := by
  unfold Public.setupFor
  exact ite_eq_right (Nat.not_le.mpr positive)

/-- The setup count of each fold of each row of `key30.aks` is `reach30`. -/
theorem fold30_reach : ∀ r ∈ Key30.rows, ∀ ℓ : Fin 7, (fold30 r ℓ).setupCount = reach30 ℓ := by
  decide

/-- The count of the pages of 4096 elements of `reach30 ℓ`. -/
def pageCount30 : Fin 7 → ℕ := ![16, 512, 384, 80, 64, 64, 32]

/-- Each count `reach30 ℓ` is a count of whole pages, at most the 2048 pages of `2^23`
elements. -/
theorem reach30_pages : ∀ ℓ : Fin 7,
    pageCount30 ℓ ≤ 2048 ∧ 0 < pageCount30 ℓ ∧ reach30 ℓ = pageCount30 ℓ * Setup.pageSize := by
  decide

/-- The setup count of the terminal of `layout30` is 131072, 32 pages. -/
theorem terminal30_reach (r : Key30.Row) (zMax rice : ℕ) :
    (layout30 r zMax rice).terminal.setupCount = 131072 := by
  unfold Terminal.setupCount Terminal.zCoords
  rw [(layout30_terminal r zMax rice).1]
  decide

/-- The seed gives the setup hypotheses of `verifyProof_sound30` and `Coherent30`, when
`Setup.expand` gives the `2^23` elements of the setup prefix for the seed: the setup prefix of
each fold and of the terminal is a prefix of these elements. -/
theorem coherent30_of_expand (member : r ∈ Key30.rows) (pub : Public) {zMax rice : ℕ}
    (layout : pub.layout = layout30 r zMax rice) {wide : Array Fq}
    (found : Setup.expand pub.seed (2 ^ Key30.setupVars) = some wide) :
    Coherent30 r pub.sealed ∧
      (∀ ℓ : Fin 7, (pub.sealed.setupFor (fold30 r ℓ).setupCount).isSome) ∧
      (pub.sealed.setupFor pub.layout.terminal.setupCount).isSome := by
  have pages : 2 ^ Key30.setupVars = 2048 * Setup.pageSize := by decide
  have whole : wide30 pub.sealed = wide := by
    unfold wide30
    rw [setupFor_sealed pub (by decide), found]
    rfl
  have each : ∀ k ≤ 2048, 0 < k → ∃ short,
      pub.sealed.setupFor (k * Setup.pageSize) = some short ∧
        ∀ p < k * Setup.pageSize, Poly.get short p = Poly.get wide p := by
    intro k le positive
    rw [pages] at found
    obtain ⟨short, expanded, -, same⟩ := expand_prefix pub.seed le found
    exact ⟨short, (setupFor_sealed pub (Nat.mul_pos positive (by decide))).trans expanded, same⟩
  have last : pub.layout.terminal.setupCount = 32 * Setup.pageSize := by
    rw [layout, terminal30_reach]
    decide
  refine ⟨⟨fun ℓ p small => ?_, fun p small => ?_⟩, fun ℓ => ?_, ?_⟩
  · obtain ⟨le, positive, count⟩ := reach30_pages ℓ
    obtain ⟨short, expanded, same⟩ := each _ le positive
    rw [whole, setup30, fold30_reach r member ℓ, count, expanded]
    exact congrArg Fq.toZq (same p (count ▸ small))
  · obtain ⟨short, expanded, same⟩ := each 32 (by decide) (by decide)
    rw [whole, full30]
    show (Poly.get ((pub.sealed.setupFor pub.layout.terminal.setupCount).getD #[]) p).toZq = _
    rw [last, expanded]
    exact congrArg Fq.toZq (same p small)
  · obtain ⟨le, positive, count⟩ := reach30_pages ℓ
    obtain ⟨short, expanded, -⟩ := each _ le positive
    rw [fold30_reach r member ℓ, count, expanded]
    rfl
  · obtain ⟨short, expanded, -⟩ := each 32 (by decide) (by decide)
    rw [last, expanded]
    rfl

/-- An element of a setup prefix that the replay reads from the setup array of the public input
is the element of the array. -/
theorem setupFor_get (pub : Public) {count p : ℕ} (le : count ≤ pub.setup.size)
    (small : p < count) : Poly.get ((pub.setupFor count).getD #[]) p = Poly.get pub.setup p := by
  unfold Public.setupFor
  rw [ite_eq_left le]
  simp only [Option.getD_some, Poly.get, Array.getD_eq_getD_getElem?, Array.getElem?_extract,
    Nat.sub_zero, Nat.zero_add]
  rw [ite_eq_left (by omega)]

/-- A public input with a setup array of `2^23` elements or more satisfies `Coherent30`: the
replay reads each setup prefix from this array. -/
theorem coherent30_of_setup (member : r ∈ Key30.rows) (pub : Public) {zMax rice : ℕ}
    (layout : pub.layout = layout30 r zMax rice) (large : 2 ^ Key30.setupVars ≤ pub.setup.size) :
    Coherent30 r pub := by
  have read : ∀ {count p : ℕ}, count ≤ 2 ^ Key30.setupVars → p < count →
      Poly.get ((pub.setupFor count).getD #[]) p = Poly.get pub.setup p :=
    fun le small => setupFor_get pub (le.trans large) small
  have last : pub.layout.terminal.setupCount = 131072 := by
    rw [layout, terminal30_reach]
  refine ⟨fun ℓ p small => ?_, fun p small => ?_⟩
  · have reach := reach30_le ℓ
    unfold wide30 setup30
    rw [fold30_reach r member ℓ, read reach small,
      read (le_refl _) (lt_of_lt_of_le small reach)]
  · unfold wide30 full30
    rw [last, read (by decide) small, read (le_refl _) (small.trans (by decide))]

end Seed

section Expanded

variable {E : Type} [Field E] [Fintype E] [DecidableEq E] [Algebra Zq E] [Degree2 E]
  {Coord : Type} [Fintype Coord] [DecidableEq Coord] {L B C S D total : ℕ} {r : Key30.Row}
  (member : r ∈ Key30.rows) (blocks : Blocks30 r Coord) (pubV : Public)
  (adversary : Digest.Run (Sponge.Base L B C) (Sponge.Y S C) (Sponge.Str D) (Bytes 32) ByteArray)

local notation "Reply" => (Option Coord → CodeSlot E)

local notation "Addr" => Address (Key30.Wire r E) total

/-- `break30_solved` from one fact of the seed: the seed of the public input expands to `2^23`
elements (`coherent30_of_expand`). -/
theorem break30_expanded {zMax rice : ℕ} (layout : pubV.layout = layout30 r zMax rice)
    {wide : Array Fq} (found : Setup.expand pubV.seed (2 ^ Key30.setupVars) = some wide)
    (apart : blocks.Apart) (inside : 586 < total) (kept : Common.Kept)
    (aux : Sponge.Base L B C → Sponge.Y S C) (hash : Sponge.Str D → Bytes 32) (budget : ℕ)
    (table : Addr → Reply) (tape : Tape Addr (Option Coord) (CodeSlot E) budget total)
    {broken : _}
    (result : Checkpoint.extract (blocks.body (E := E) member pubV.sealed total)
      ((model30 (E := E) member).closedProver blocks (pubV.withSponge Duplex.empty).sealed aux
        hash (game pubV adversary))
      budget table tape = some (Sum.inr broken)) :
    Akita.Setup.Solved (Key30.views r) (prefix30 r pubV.sealed) :=
  break30_solved member blocks pubV adversary apart inside kept
    (coherent30_of_expand member pubV layout found).1 aux hash budget table tape result

end Expanded

end Replay

end NightstreamFPrime.Spec.Compression.Akita
