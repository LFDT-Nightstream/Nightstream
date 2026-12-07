import ProtogaLattice.Implementation.Transcript.Encoding.Bytes
import ProtogaLattice.Implementation.Transcript.Hash.Keccak
import ProtogaLattice.Spec.Parameters.Modulus

/-!
# Akita's paged public matrix

Akita d50f700, `akita-types/src/proof/setup.rs`, `sample_akita_setup_seed`,
`SetupSeedPageXof::new` and `derive_public_matrix_prefix`. Jolt 25d87ba,
`jolt-algebra/src/solinas/mod.rs::sample_uniform_below`, retries a little-endian word when it is outside the field.
-/

namespace ProtogaLattice.Exec.IVC.Lane.AkitaSetupPage

abbrev Coefficient := Fin Params.v1Modulus
abbrev Seed := Vector UInt8 32

def pageSize : Nat := 4096

def fixedSeed : Seed :=
  ⟨((wordBytes 8 0xdeadbeefcafebabe) ++ List.replicate 24 0).toArray, by decide⟩

def frame (label : String) (data : List UInt8) : List UInt8 :=
  let tag := label.toUTF8.toList
  wordBytes 8 tag.length ++ tag ++ wordBytes 8 data.length ++ data

def input (seed : Seed) (index : UInt64) : List UInt8 :=
  frame "domain" "akita/commitment/public-field-stream".toUTF8.toList ++
  frame "derivation" "shake256-paged-v1".toUTF8.toList ++
  frame "page_field_elements" (wordBytes 8 pageSize) ++
  frame "seed" seed.toList ++
  frame "field" (wordBytes 32 Params.v1Modulus).reverse ++
  frame "page" (wordBytes 8 index.toNat)

def wordWindow (seed : Seed) (index : UInt64) (budget : Nat) : List Nat :=
  let bytes := (shake256 (input seed index) (8 * budget)).toArray
  (List.range (bytes.size / 8)).map fun i => (Keccak.loadLane bytes (8 * i)).toNat

theorem squeeze_length (n : ℕ) (state : Array UInt64) :
    (Keccak.squeeze 136 n state).length = 136 * n := by
  induction n generalizing state with
  | zero => rfl
  | succ n ih => simp [Keccak.squeeze, Keccak.rateBytes, ih, Nat.mul_succ, Nat.add_comm]

theorem wordWindow_length (seed : Seed) (index : UInt64) (budget : Nat) :
    (wordWindow seed index budget).length = budget := by
  simp [wordWindow, shake256, Keccak.shake, Keccak.shake256Rate, squeeze_length]
  omega

def kept (words : List Nat) : List Coefficient :=
  words.filterMap fun x => if h : x < Params.v1Modulus then some ⟨x,h⟩ else none

theorem kept_values (words : List Nat) :
    (kept words).map Fin.val = words.filter (· < Params.v1Modulus) := by
  induction words with
  | nil => rfl
  | cons x xs ih =>
    by_cases hx : x < Params.v1Modulus <;> simp [kept, hx] at ih ⊢ <;> exact ih

/-- Returns the requested prefix in stream order, or fails when too few words survive rejection. -/
def select (words : List Nat) (count : Nat) : Option (Vector Coefficient count) :=
  let a := ((kept words).take count).toArray
  if h : a.size = count then some ⟨a,h⟩ else none

theorem select_iff {words : List Nat} {count : Nat} {out : Vector Coefficient count} :
    select words count = some out ↔
      count ≤ (kept words).length ∧ out.toList = (kept words).take count := by
  unfold select
  dsimp only
  split <;> rename_i h
  · have hn : count ≤ (kept words).length := by simpa using h
    constructor
    · rintro ⟨⟩
      exact ⟨hn, by simp⟩
    · rintro ⟨_, ho⟩
      congr 1
      apply Vector.toList_inj.mp
      simpa using ho.symm
  · have hn : ¬count ≤ (kept words).length := by simpa using h
    simp [hn]

def page (seed : Seed) (index : UInt64) (budget : Nat) (count : Fin (pageSize + 1)) :
    Option (Vector Coefficient count.val) :=
  select (wordWindow seed index budget) count.val

theorem page_iff {seed : Seed} {index : UInt64} {budget : Nat} {count : Fin (pageSize + 1)}
    {out : Vector Coefficient count.val} :
    page seed index budget count = some out ↔
      count.val ≤ (kept (wordWindow seed index budget)).length ∧
      out.toList = (kept (wordWindow seed index budget)).take count.val := select_iff

theorem page_none_iff {seed : Seed} {index : UInt64} {budget : Nat} {count : Fin (pageSize + 1)} :
    page seed index budget count = none ↔ (kept (wordWindow seed index budget)).length < count.val := by
  simp [page, select]

theorem page_values {seed : Seed} {index : UInt64} {budget : Nat} {count : Fin (pageSize + 1)}
    {out : Vector Coefficient count.val} (h : page seed index budget count = some out) :
    out.toList.map Fin.val =
      ((wordWindow seed index budget).filter (· < Params.v1Modulus)).take count.val := by
  rw [(page_iff.mp h).2, List.map_take, kept_values]

def collect {α : Type} {n : Nat} (v : Vector (Option α) n) : Option (Vector α n) :=
  if h : ∀ i : Fin n, v[i].isSome then some (Vector.ofFn fun i => v[i].get (h i)) else none

theorem collect_iff {α : Type} {n : Nat} {v : Vector (Option α) n} {xs : Vector α n} :
    collect v = some xs ↔ ∀ i : Fin n, v[i] = some xs[i] := by
  unfold collect
  split <;> rename_i h
  · constructor
    · rintro ⟨⟩ i
      simp
    · intro e
      apply congrArg some
      apply Vector.ext
      intro i hi
      apply Option.some.inj
      simpa using e ⟨i,hi⟩
  · simp only [reduceCtorEq, false_iff]
    intro e
    exact h fun i => Option.isSome_of_eq_some (e i)

def pages (seed : Seed) (budget : Nat) : Option (Vector (Vector Coefficient pageSize) 16) :=
  collect (Vector.ofFn fun i : Fin 16 => page seed i.val.toUInt64 budget ⟨pageSize, by omega⟩)

theorem pages_iff {seed : Seed} {budget : Nat} {ps : Vector (Vector Coefficient pageSize) 16} :
    pages seed budget = some ps ↔
      ∀ i : Fin 16, page seed i.val.toUInt64 budget ⟨pageSize, by omega⟩ = some ps[i] := by
  simp only [pages, collect_iff, Fin.getElem_fin, Vector.getElem_ofFn]

def flatten (p : Vector (Vector Coefficient pageSize) 16) : Array Coefficient :=
  Array.ofFn fun i : Fin (16 * pageSize) =>
    p[i.val / pageSize]'(by have := i.isLt; simp only [pageSize] at *; omega)
      |>.get ⟨i.val % pageSize, Nat.mod_lt _ (by decide)⟩

theorem flatten_get (ps : Vector (Vector Coefficient pageSize) 16) (i : Fin 16) (j : Fin pageSize) :
    (flatten ps)[i.val * pageSize + j.val]? = some ps[i][j] := by
  have hi := i.isLt
  have hj := j.isLt
  have h : i.val * pageSize + j.val < 16 * pageSize := by simp only [pageSize] at *; omega
  have hd : (i.val * pageSize + j.val) / pageSize = i.val := by simp only [pageSize] at *; omega
  simp [flatten, h, hd, Nat.mod_eq_of_lt j.isLt, Vector.get]

/-- The fixed setup's first 65,536 canonical field elements. Each page has its own word budget. -/
def deployed (budget : Nat) : Option (Array Coefficient) :=
  (pages fixedSeed budget).map flatten

theorem deployed_iff {budget : Nat} {out : Array Coefficient} :
    deployed budget = some out ↔ ∃ ps : Vector (Vector Coefficient pageSize) 16,
      (∀ i : Fin 16, page fixedSeed i.val.toUInt64 budget ⟨pageSize, by omega⟩ = some ps[i]) ∧
      flatten ps = out := by
  simp only [deployed, Option.map_eq_some_iff, pages_iff]

theorem deployed_size {budget : Nat} {out : Array Coefficient} (h : deployed budget = some out) :
    out.size = 65536 := by
  obtain ⟨p, _, rfl⟩ := Option.map_eq_some_iff.mp h
  simp [flatten, pageSize]

end ProtogaLattice.Exec.IVC.Lane.AkitaSetupPage
