import Mathlib.Data.Fin.Basic

/-!
# Sharing a vector's values in compiled code

Lean's compiler does not share a value under a lambda, and it eta-expands definitions and lambdas
whose type is a function. So a vector `Fin n → α` held as a closure recomputes an entry, and
everything the entry depends on, at every read; a definition that tabulates its argument and
returns a closure recomputes the table at every read; and a lambda `fun i => (row i as a
function)` recomputes row `i` at every read of one of its entries. Tables are therefore built as
data (`Array`, `Vector`) and read through a partial application (`arrayFn`, `vecFn₂`), never through
a lambda that returns a function.

`withTab f k` is `k f`. Compiled code runs `withTabImpl f k` instead, which is not a function of
its result's arguments: it computes the values of `f` once, into an array, and hands `k` a closure
that reads the array. `withTab₂` does the same for a vector of vectors, and `withTabBy` for rows
expanded from data computed once per row. `withTab_eq`,
`withTab₂_eq` and `withTabBy_eq` (`@[csimp]`) prove the replacements equal to the originals, so
the substitution is checked by the kernel, and proofs see `withTab f k` as `k f` by definition.
-/

namespace ProtogaLattice.Exec

universe u v

/-- The entry `i` of an array of size `n`. -/
def arrayFn {α : Type u} {n : ℕ} (a : Array α) (h : a.size = n) (i : Fin n) : α :=
  a[i.val]'(h ▸ i.isLt)

theorem arrayFn_ofFn {α : Type u} {n : ℕ} (f : Fin n → α) :
    arrayFn (Array.ofFn f) (Array.size_ofFn) = f := by
  funext i
  simp [arrayFn]

/-- `k f`. Compiled code computes the values of `f` once (`withTabImpl`). -/
def withTab {α : Type u} {β : Sort v} {n : ℕ} (f : Fin n → α) (k : (Fin n → α) → β) : β :=
  k f

/-- `k` applied to `f` tabulated. -/
def withTabImpl {α : Type u} {β : Sort v} {n : ℕ} (f : Fin n → α) (k : (Fin n → α) → β) : β :=
  k (arrayFn (Array.ofFn f) Array.size_ofFn)

@[csimp] theorem withTab_eq : @withTab = @withTabImpl := by
  funext α β n f k
  rw [withTab, withTabImpl, arrayFn_ofFn]

/-- The entry `(i, j)` of a vector of vectors. -/
def vecFn₂ {α : Type u} {n n' : ℕ} (v : Vector (Vector α n') n) (i : Fin n) (j : Fin n') : α :=
  (v.get i).get j

theorem vecFn₂_ofFn {α : Type u} {n n' : ℕ} (f : Fin n → Fin n' → α) :
    vecFn₂ (Vector.ofFn fun i => Vector.ofFn (f i)) = f := by
  funext i j
  simp [vecFn₂, Vector.get]
  rfl

/-- `k f`, for a vector of vectors. Compiled code computes every value of `f` once
(`withTab₂Impl`). -/
def withTab₂ {α : Type u} {β : Sort v} {n n' : ℕ} (f : Fin n → Fin n' → α)
    (k : (Fin n → Fin n' → α) → β) : β :=
  k f

/-- `k` applied to `f` tabulated, row by row. -/
def withTab₂Impl {α : Type u} {β : Sort v} {n n' : ℕ} (f : Fin n → Fin n' → α)
    (k : (Fin n → Fin n' → α) → β) : β :=
  k (vecFn₂ (Vector.ofFn fun i => Vector.ofFn (f i)))

@[csimp] theorem withTab₂_eq : @withTab₂ = @withTab₂Impl := by
  funext α β n n' f k
  simp only [withTab₂, withTab₂Impl, vecFn₂_ofFn]

/-- `k (fun i => e (g i))`, for rows computed from data: `g i` is row `i`'s data and `e` expands
it. Compiled code computes each `g i` once and every entry once (`withTabByImpl`). With
`withTab₂` on `fun i => e (g i)`, the compiler may move `g i` under the entry's lambda, and
compute it again for every entry. -/
def withTabBy {α β : Type u} {γ : Sort v} {n n' : ℕ} (g : Fin n → β) (e : β → Fin n' → α)
    (k : (Fin n → Fin n' → α) → γ) : γ :=
  k fun i => e (g i)

/-- `k` applied to the rows of `e ∘ g` tabulated, each `g i` computed once, as `e`'s argument. -/
def withTabByImpl {α β : Type u} {γ : Sort v} {n n' : ℕ} (g : Fin n → β) (e : β → Fin n' → α)
    (k : (Fin n → Fin n' → α) → γ) : γ :=
  k (vecFn₂ (Vector.ofFn fun i => Vector.ofFn (e (g i))))

@[csimp] theorem withTabBy_eq : @withTabBy = @withTabByImpl := by
  funext α β γ n n' g e k
  simp only [withTabBy, withTabByImpl, vecFn₂_ofFn]

end ProtogaLattice.Exec
