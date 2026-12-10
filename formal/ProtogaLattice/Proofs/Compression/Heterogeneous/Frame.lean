import ProtogaLattice.Proofs.Compression.Heterogeneous.Fresh

/-!
# A frame of any number of lane circuits and their joint one-step evidence

Decision record: `paper/decisions/DR-037-whole-run-memory.md`, plan item 2, unit R2. DR-037's
whole-run create has a step run and a close run for each memory run, six in all, and its linked
create eight. A frame here holds any number of v1 lane circuits on one key seed, each a block that
fits its spans.

* `LaneFrame`, `LaneFrame.lane`, `LaneFrame.read`, `LaneFrame.circuitSound`: `k` blocks on their
  spans, each lane's IVC at v1 with the frame's seed, its layout and `F'`'s soundness.
* `Joined`, `join`: one-step evidence for every lane is the lanes' witnesses with a joint property,
  or one lane's state hash collision. Valid evidence on every lane gives it whenever every set of
  valid witnesses has the property.
-/

namespace ProtogaLattice.Exec.IVC.HeterogeneousFresh

open ProtogaLattice.Protocols.IVC ProtogaLattice.Exec.Circuit

attribute [local instance] Circuit.fact_nonSquare_v1

local notation "Q" => Params.v1Modulus

/-- `k` lane circuits of v1's IVC on one key seed: lane `c`'s block on `2^(cols c)` columns, on its
spans, where it fits. -/
structure LaneFrame (k : ℕ) where
  seed : List UInt8
  cols : Fin k → ℕ
  colFits : ∀ c, 4 + 4 < 2 ^ cols c
  block : Fin k → Block Q 4
  spans : Fin k → List Span
  laneFits : ∀ c, V1LaneFits (colFits c) (block c) (spans c)

namespace LaneFrame

variable {k : ℕ} (L : LaneFrame k)

/-- Lane `c`'s IVC at v1. -/
def lane (c : Fin k) : LaneIVC Q 2 64 64 17 6 19 (L.cols c) 4 3 1 :=
  v1LaneIVC (L.colFits c) L.seed (L.block c) (L.spans c)

/-- `F'`'s layout on lane `c`. -/
def read (c : Fin k) : (L.lane c).Layout :=
  v1LaneLayout (L.colFits c) L.seed (L.block c) (L.spans c)

theorem circuitSound (c : Fin k) : (L.lane c).FPrimeSound (L.read c) :=
  laneFprime_v1_sound _ _ _ _ (L.laneFits c)

end LaneFrame

section Joined

variable {k : ℕ} {T : Fin k → Types}

/-- One-step evidence on every lane is every lane's witness, the witnesses with the property `good`,
or one lane's two state hash inputs with one hash. -/
def Joined (S : (c : Fin k) → Scheme (T c)) (good : ((c : Fin k) → (T c).Witness) → Prop)
    (e : (c : Fin k) → OneStepEvidence (T c)) : Prop :=
  (∃ ws : (c : Fin k) → (T c).Witness, (∀ c, e c = .inl (ws c)) ∧ good ws) ∨
    ∃ c x y, e c = .inr (x, y) ∧ x ≠ y ∧ (S c).hash x = (S c).hash y

/-- Evidence valid on every lane from `z0 c` to `zn c` is joined whenever witnesses valid on every
lane have the property `good`. -/
theorem join (S : (c : Fin k) → Scheme (T c)) {z0 zn : (c : Fin k) → (T c).State}
    {good : ((c : Fin k) → (T c).Witness) → Prop}
    (pieces : ∀ ws : (c : Fin k) → (T c).Witness,
      (∀ c, evidenceValid (S c) (z0 c) (zn c) (.inl (ws c))) → good ws)
    (e : (c : Fin k) → OneStepEvidence (T c)) (valid : ∀ c, evidenceValid (S c) (z0 c) (zn c) (e c)) :
    Joined S good e := by
  classical
  by_cases bad : ∃ c x y, e c = .inr (x, y)
  · obtain ⟨c, x, y, h⟩ := bad
    have eq := valid c
    rw [h] at eq
    exact Or.inr ⟨c, x, y, h, eq⟩
  · have one (c : Fin k) : ∃ w, e c = .inl w := by
      cases h : e c with
      | inl w => exact ⟨w, rfl⟩
      | inr xy => exact (bad ⟨c, xy.1, xy.2, h⟩).elim
    choose ws h using one
    exact Or.inl ⟨ws, h, pieces ws fun c => h c ▸ valid c⟩

end Joined

end ProtogaLattice.Exec.IVC.HeterogeneousFresh
