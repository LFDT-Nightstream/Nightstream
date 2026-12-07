import ProtogaLattice.Foundations.Ring.Rq.Setup
import ProtogaLattice.Foundations.Ring.Rq.Ajtai

/-!
# Seed-derived commitment key reads from shared storage
-/
namespace ProtogaLattice.Exec

/-- The row-major canonical words of the seed-derived key. -/
def sharedKeyWords (q N κ blocks : ℕ) [NeZero q] (seed : List UInt8) : List ℕ :=
  (List.ofFn fun i : Fin κ =>
    (List.ofFn fun j : Fin blocks =>
      List.ofFn fun t : Fin N => (keyElement q N seed i.val j.val).coeff t |>.val).flatten).flatten

/-- The two-block chunks of `key_coefficients` at an even block count. -/
def pairedKeyWord (q N half : ℕ) [NeZero q] (seed : List UInt8)
    (pair : ℕ) (k : Fin 2) (t : Fin N) : ℕ :=
  ((keyElement q N seed ((2 * pair) / (2 * half)) ((2 * pair) % (2 * half) + k.val)).coeff t).val

theorem pairedKeyWord_eq (q N half : ℕ) [NeZero q] (seed : List UInt8)
    (i : ℕ) (p : Fin half) (k : Fin 2) (t : Fin N) :
    pairedKeyWord q N half seed (i * half + p.val) k t =
      ((keyElement q N seed i (2 * p.val + k.val)).coeff t).val := by
  have positive : 0 < 2 * half := by have := p.isLt; omega
  have below : 2 * p.val < 2 * half := by have := p.isLt; omega
  have offset : 2 * (i * half + p.val) = (2 * half) * i + 2 * p.val := by ring
  unfold pairedKeyWord
  rw [offset, Nat.mul_add_div positive, Nat.div_eq_of_lt below, Nat.add_zero,
    Nat.mul_add_mod, Nat.mod_eq_of_lt below]

theorem pairedWriteOffset (N half i j t : ℕ) :
    (2 * (i * half + j / 2) + j % 2) * N + t = (i * (2 * half) + j) * N + t := by
  have h : 2 * (j / 2) + j % 2 = j := by omega
  congr 2
  calc
    2 * (i * half + j / 2) + j % 2 = i * (2 * half) + (2 * (j / 2) + j % 2) := by ring
    _ = i * (2 * half) + j := by rw [h]

/-- Read a ring element at its row-major offset. -/
def sharedKeyElement (q N blocks : ℕ) [NeZero q] (words : List ℕ) (i j : ℕ) : RqC q N :=
  RqC.ofFn fun t => Fin.ofNat q (words.getD ((i * blocks + j) * N + t.val) 0)

theorem sharedKeyWords_length (q N κ blocks : ℕ) [NeZero q] (seed : List UInt8) :
    (sharedKeyWords q N κ blocks seed).length = κ * blocks * N := by
  unfold sharedKeyWords
  rw [length_flatten_ofFn _ (fun _ => length_flatten_ofFn _ (fun _ => List.length_ofFn))]
  simp [Nat.mul_assoc]

theorem sharedKeyWords_get (q N κ blocks : ℕ) [NeZero q] (seed : List UInt8)
    (i : Fin κ) (j : Fin blocks) (t : Fin N) :
    (sharedKeyWords q N κ blocks seed)[(i.val * blocks + j.val) * N + t.val]? =
      some ((keyElement q N seed i.val j.val).coeff t).val := by
  have index : (i.val * blocks + j.val) * N + t.val =
      i.val * (blocks * N) + (j.val * N + t.val) := by simp [Nat.add_mul, Nat.mul_assoc, Nat.add_assoc]
  rw [index, sharedKeyWords]
  rw [getElem?_flatten_ofFn _ (fun _ => length_flatten_ofFn _ (fun _ => List.length_ofFn)) i
    (by have := j.isLt; have := t.isLt; nlinarith)]
  rw [getElem?_flatten_ofFn _ (fun _ => List.length_ofFn) j t.isLt, List.getElem?_ofFn]
  simp [t.isLt]

theorem sharedKeyWords_pair (q N κ half : ℕ) [NeZero q] (seed : List UInt8)
    (i : Fin κ) (j : Fin (2 * half)) (t : Fin N) :
    (sharedKeyWords q N κ (2 * half) seed)[(i.val * (2 * half) + j.val) * N + t.val]? =
      some (pairedKeyWord q N half seed (i.val * half + j.val / 2)
        ⟨j.val % 2, by omega⟩ t) := by
  let p : Fin half := ⟨j.val / 2, by have := j.isLt; omega⟩
  have h := sharedKeyWords_get q N κ (2 * half) seed i j t
  rw [pairedKeyWord_eq q N half seed i.val p ⟨j.val % 2, by omega⟩ t]
  simpa [p, show 2 * (j.val / 2) + j.val % 2 = j.val by omega] using h

theorem sharedKeyElement_eq (q N κ blocks : ℕ) [NeZero q] (seed : List UInt8)
    (i : Fin κ) (j : Fin blocks) :
    sharedKeyElement q N blocks (sharedKeyWords q N κ blocks seed) i.val j.val =
      keyElement q N seed i.val j.val := by
  cases h : keyElement q N seed i.val j.val with
  | mk v =>
    change RqC.mk _ = RqC.mk v
    congr 1
    apply Vector.ext
    intro t ht
    simp only [Vector.getElem_ofFn]
    rw [List.getD_eq_getElem?_getD, sharedKeyWords_get q N κ blocks seed i j ⟨t, ht⟩]
    simp [h, RqC.coeff]

/-- `CommitKey::elements`: use shared words only when the seed, row and whole batch match. -/
def sharedKeyBatch (q N κ blocks : ℕ) [NeZero q] (seed sharedSeed : List UInt8)
    (sharedRows : ℕ) (row : ℕ) (columns : List ℕ) : List (RqC q N) :=
  if seed = sharedSeed ∧ κ = sharedRows ∧ row < κ ∧ ∀ j ∈ columns, j < blocks then
    columns.map (sharedKeyElement q N blocks (sharedKeyWords q N sharedRows blocks sharedSeed) row)
  else
    columns.map (keyElement q N seed row)

theorem sharedKeyBatch_eq (q N κ blocks : ℕ) [NeZero q] (seed sharedSeed : List UInt8)
    (sharedRows row : ℕ) (columns : List ℕ) :
    sharedKeyBatch q N κ blocks seed sharedSeed sharedRows row columns =
      columns.map (keyElement q N seed row) := by
  unfold sharedKeyBatch
  split
  next h =>
    rcases h with ⟨he, hk, hr, hc⟩
    apply List.map_congr_left
    intro j hj
    have hrow : row < sharedRows := by omega
    have eq := sharedKeyElement_eq q N sharedRows blocks sharedSeed ⟨row, hrow⟩ ⟨j, hc j hj⟩
    simpa [he] using eq
  next _ => rfl

end ProtogaLattice.Exec
