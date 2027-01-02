import ProtogaLattice.Proofs.IVC.Scheme.DirectCloseRegister.FreeCells

/-!
# The accumulators read from a table are read below a bound

Decision record: `paper/decisions/DR-051-final-proof-size-reduction.md`, section 22.

`cellEntries` reads the accumulators of the kinds that a first message declares present from
the cells of a table. `cellEntries_marked` says which cells when each present kind is hosted.
Here is the statement with no condition on the kinds: every cell that is read, for either
kind, is below the end of the two runs, so two tables that agree below a bound past both runs
give the same accumulators.

* `cellEntries_below`: **two tables that agree below `N` give the same accumulators**, when
  the four vector blocks, the head blocks and the points end by `N`.
-/

namespace ProtogaLattice.Exec.Circuit.TwoSlotStep

open ProtogaLattice.Protocols.TwoSlot ProtogaLattice.Protocols.HashAccumulation
  ProtogaLattice.Exec ProtogaLattice.Exec.IVC.DirectFresh

local notation "Q" => Params.v1Modulus

variable {r D m ν ℓz a fbase qbase : ℕ}

/-- **The accumulators read from a table are read from its cells below `N`**, whatever kinds
are present: two tables that agree below `N` give the same accumulators, when a root has at
most 64 cells, the four blocks of `4 · 2^ℓz` cells from `fbase` with the head blocks after the
first `2 a` of them end by `N`, and the points of both kinds from `qbase` end by `N`. -/
theorem cellEntries_below (options : CircuitKind → Option (Fq4 Q r)) {T T' : ℕ → ZMod Q}
    {N : ℕ} (wide : D ≤ 64) (vecs : fbase + 4 * (4 * 2 ^ ℓz) ≤ N)
    (heads : fbase + 2 * a * (4 * 2 ^ ℓz) + 256 ≤ N) (points : qbase + 2 * pointWidth m ν ≤ N)
    (same : ∀ x < N, T x = T' x) :
    cellEntries (D := D) (m := m) (ν := ν) ℓz a fbase qbase options T =
      cellEntries ℓz a fbase qbase options T' := by
  funext kind
  unfold cellEntries
  cases options kind with
  | none => rfl
  | some η =>
    have index : kindIndex kind ≤ 1 := by cases kind <;> decide
    have vec : ∀ which < 2, ∀ i : Fin (2 ^ ℓz),
        cellK (r := r) T (vecCell ℓz fbase which kind i.val) =
          cellK T' (vecCell ℓz fbase which kind i.val) :=
      fun which small i => cellK_same fun b => same _ (by
        have cell := i.isLt
        have part := b.isLt
        unfold vecCell
        have block : (2 * kindIndex kind + which) * (4 * 2 ^ ℓz) ≤ 3 * (4 * 2 ^ ℓz) :=
          Nat.mul_le_mul_right _ (by omega)
        omega)
    have head : ∀ i < 9, cellK (r := r) T (headCell ℓz a fbase kind i) =
        cellK T' (headCell ℓz a fbase kind i) :=
      fun i small => cellK_same fun b => same _ (by
        have part := b.isLt
        unfold headCell
        omega)
    have point : ∀ i < ν + m, cellK (r := r) T (pointCell qbase m ν kind i) =
        cellK T' (pointCell qbase m ν kind i) :=
      fun i small => cellK_same fun b => same _ (by
        have part := b.isLt
        unfold pointCell
        have block : kindIndex kind * pointWidth m ν ≤ 1 * pointWidth m ν :=
          Nat.mul_le_mul_right _ index
        unfold pointWidth at block points ⊢
        omega)
    have root : ∀ o : Fin D, T (rootCell ℓz a fbase kind o.val) =
        T' (rootCell ℓz a fbase kind o.val) :=
      fun o => same _ (by
        have cell := o.isLt
        unfold rootCell
        omega)
    rw [Option.map_some, Option.map_some]
    unfold cellEntry
    rw [funext root, head 0 (by norm_num), funext (vec 0 (by norm_num)),
      funext (vec 1 (by norm_num)),
      funext fun i : Fin ν => point i.val (Nat.lt_of_lt_of_le i.isLt (Nat.le_add_right _ _)),
      funext fun i : Fin m => point (ν + i.val) (Nat.add_lt_add_left i.isLt _),
      funext fun j : Fin (4 + 4) => head (j.val + 1) (by have := j.isLt; omega)]

end ProtogaLattice.Exec.Circuit.TwoSlotStep
