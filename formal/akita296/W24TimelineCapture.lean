import W24Offsets
import W24TimelineSponge

set_option autoImplicit false
set_option maxRecDepth 8192

namespace ProtogaLattice.Akita.Fresh24.W24Link.Timeline

open NightstreamFPrime.Spec.Compression.Akita.Replay
open SparseCoupling (draws drawBytes)

noncomputable section

attribute [local irreducible] Bytes.array

private def padded {n : ℕ} (x : ByteArray) : Bytes n := fun i =>
  ⟨(x[i.val]?.getD 0).toNat, UInt8.toNat_lt _⟩

private theorem array_padded {n : ℕ} (x : ByteArray) (h : x.size = n) :
    Bytes.array (padded (n := n) x) = x := by
  apply ByteArray.ext_getElem ((Bytes.size_array _).trans h.symm)
  intro i hi hx
  apply UInt8.toNat_inj.mp
  have byte := Bytes.getD_array (padded (n := n) x) i
  rw [getElem?_pos _ i hi, Bytes.byteAt, dite_eq_left (show i < n by omega)] at byte
  simp only [padded, getElem?_pos x i hx, Option.getD_some] at byte
  exact byte

private def sparse (t : ℕ → ByteArray) : (j : Fin 7) → (draws j).Input
  | 0 => fun g => padded (t (g.val + 1))
  | 1 => fun g => padded (t (g.val + 1))
  | 2 => padded (t 1)
  | 3 => padded (t 1)
  | 4 => padded (t 1)
  | 5 => padded (t 1)
  | 6 => padded (t 1)

private theorem sparse_draw (t : ℕ → ByteArray) (j : Fin 7) (g : Fin (SparseCoupling.count j)) :
    drawBytes j (sparse t j) g = padded (t (g.val + 1)) := by
  fin_cases j <;> fin_cases g <;> rfl

private def pack (t : ℕ → ByteArray) : (c : Coupling.Kind) → c.Bytes
  | .field .. => (padded (t 0), padded (t 1))
  | .sparse j => (padded (t 0), sparse t j)

private theorem empty_of_size (x : ByteArray) (h : x.size = ByteArray.empty.size) :
    ByteArray.empty = x := by
  apply ByteArray.ext_getElem h.symm
  intro i hi
  exact absurd hi (Nat.not_lt_zero i)

private theorem payload_pack (t : ℕ → ByteArray) (c : Coupling.Kind) (u : c.Bytes) (d : ℕ)
    (h : (t d).size = (payload c u d).size) : payload c (pack t c) d = t d := by
  cases c with
  | field =>
    match d with
    | 0 | 1 =>
      rw [payload, Bytes.size_array] at h
      exact array_padded _ h
    | _ + 2 => exact empty_of_size _ h
  | sparse j =>
    cases d with
    | zero =>
      rw [payload, Bytes.size_array] at h
      exact array_padded _ h
    | succ g =>
      rw [payload] at h ⊢
      split
      next valid =>
        rw [dite_eq_left valid, Bytes.size_array] at h
        rw [pack, sparse_draw]
        exact array_padded _ h
      next invalid =>
        rw [dite_eq_right invalid] at h
        exact empty_of_size _ h

/-- Pack each stage's recorded work and draw bytes, truncating or zero-padding to its widths. -/
def capture (t : ℕ → ByteArray) : Coupling.Y :=
  fun i => pack (fun d => t (offset i + d)) (Coupling.route i)

private theorem pack_eq_at (t u : ℕ → ByteArray) (i : Work.Law.Stage) (c : Coupling.Kind)
    (pos : c.position = Work.Law.stage i) (same : ∀ d, Valid i d → t d = u d) :
    pack t c = pack u c := by
  have work := same 0 (Or.inl (by decide))
  have draw := same 1 (Or.inl le_rfl)
  cases c with
  | field => rw [pack, pack, work, draw]
  | sparse j =>
    rw [pack, pack, work]
    apply congrArg (Prod.mk _)
    fin_cases j
    · funext g
      fin_cases g
      exact congrArg padded draw
    · funext g
      fin_cases g
      · exact congrArg padded draw
      · exact congrArg padded (same 2 (Or.inr ⟨pos.symm, rfl⟩))
    all_goals exact congrArg padded draw

theorem capture_eq_at (t u : ℕ → ByteArray) (i : Work.Law.Stage)
    (same : ∀ d, Valid i d → t (offset i + d) = u (offset i + d)) :
    capture t i = capture u i :=
  pack_eq_at (fun d => t (offset i + d)) (fun d => u (offset i + d)) i _ (Coupling.position i) same

theorem capture_at_of_size (t : ℕ → ByteArray) (y : Coupling.Y) (n : ℕ) (hn : n < 987)
    (h : (t n).size = (atIndex y n).size) : atIndex (capture t) n = t n := by
  obtain ⟨⟨i, d⟩, ⟨valid, eq⟩, _⟩ := offset_coverage ⟨n, hn⟩
  change offset i + d = n at eq
  subst n
  rw [at_offset _ i d valid] at h ⊢
  exact payload_pack (fun a => t (offset i + a)) _ (y i) d h

theorem capture_at (t : ℕ → ByteArray) (n : ℕ) (hn : n < 987)
    (h : (t n).size = (atIndex (Classical.arbitrary Coupling.Y) n).size) :
    atIndex (capture t) n = t n :=
  capture_at_of_size t _ n hn h

theorem capture_answer (t : ℕ → ByteArray) (y : Coupling.Y) (events : List Duplex.Event) (n : ℕ)
    (hn : count events < 987)
    (h : (t (count events)).size = (atIndex y (count events)).size)
    (len : (t (count events)).size = n) :
    answer (capture t) events n = t (count events) := by
  simp only [answer, capture_at_of_size t y _ hn h, len, ite_true]

end
end ProtogaLattice.Akita.Fresh24.W24Link.Timeline

#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.Timeline.capture_eq_at
#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.Timeline.capture_at_of_size
#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.Timeline.capture_at
#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.Timeline.capture_answer
