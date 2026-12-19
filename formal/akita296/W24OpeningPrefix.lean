import W24ReportLocal

set_option autoImplicit false
set_option maxRecDepth 4096

namespace ProtogaLattice.Akita.Fresh24.W24.Opening

open NightstreamFPrime.Spec.Checkpoint

noncomputable section

variable {Addr Point Coord Slot Proof Cert Break Cand Key Witness : Type}
  (c : Structure Addr Point Coord Slot Proof Cert Break Cand Key Witness)
  (start : ℕ)

/-- Akita Proposition 10.44. Before the opening, carry the prover's original
prefix through plain stages without placing a checkpoint on the application. -/
def afterPrefix : Structure Addr Point Coord Slot Proof Cert Break Cand Key Witness :=
  { c with
    kind := fun l => if start ≤ l then c.kind l else .plain
    error := fun l => if start ≤ l then c.error l else 0
    holds := fun l => c.holds (max start l)
    relation := fun input w => ∃ y, c.holds start y ∧
      c.protocol.cut 0 (c.point y) = some input ∧ c.witness y = w }

private theorem indexed {l : ℕ} {u : List Coord} (h : (afterPrefix c start).kind l = .indexed u) :
    start ≤ l ∧ c.kind l = .indexed u := by
  simp only [afterPrefix] at h
  split at h
  · exact ⟨by assumption, h⟩
  · cases h

private theorem checkpoint {l span : ℕ} (h : (afterPrefix c start).kind l = .checkpoint span) :
    start ≤ l ∧ c.kind l = .checkpoint span := by
  simp only [afterPrefix] at h
  split at h
  · exact ⟨by assumption, h⟩
  · cases h

theorem prefix_local (h : Meter.Local c) : Meter.Local (afterPrefix c start) :=
  fun l u k => h l u (indexed c start k).2

variable [Fintype Coord] [DecidableEq Coord] [Fintype Slot]

theorem lawful (inside : start ≤ c.protocol.stages)
    (a : c.LawfulFrom c.protocol start) : (afterPrefix c start).Lawful where
  segment l n k := by
    obtain ⟨le, kind⟩ := checkpoint c start k
    obtain ⟨ok, later⟩ := a.segment l n le kind
    refine ⟨ok, fun j lt top => ?_⟩
    simp only [afterPrefix, ite_eq_left (le.trans lt.le), later j lt top]
  key_some l u i p d k := a.key_some l u i p d (indexed c start k).1 (indexed c start k).2
  key_mass l u i v k := a.key_mass l u i v (indexed c start k).1 (indexed c start k).2
  weight_nonnegative := a.weight_nonnegative
  work_accept l u p d k := a.work_accept l u p d (indexed c start k).1 (indexed c start k).2
  work_keep l u i r t k := a.work_keep l u i r t (indexed c start k).1 (indexed c start k).2
  work_mass l u k := a.work_mass l u (indexed c start k).1 (indexed c start k).2
  leaf_point := a.leaf_point
  leaf_holds p hp := by
    simpa only [afterPrefix, max_eq_right inside] using a.leaf_holds p hp
  plain_holds l y k := by
    by_cases le : start ≤ l
    · simp only [afterPrefix, ite_eq_left le, max_eq_right le, max_eq_right (le.trans (Nat.le_succ l))] at k ⊢
      exact a.plain_holds l y le k
    · simp only [afterPrefix, max_eq_left (show l + 1 ≤ start by omega),
        max_eq_left (show l ≤ start by omega), imp_self]
  combine_holds l u r family p d k := by
    obtain ⟨le, kind⟩ := indexed c start k
    simpa only [afterPrefix, max_eq_right le, max_eq_right (le.trans (Nat.le_succ l))] using
      a.combine_holds l u r family p d le kind
  good_holds l n y k := by
    obtain ⟨le, kind⟩ := checkpoint c start k
    simpa only [afterPrefix, max_eq_right le, max_eq_right (le.trans (Nat.le_succ l))] using
      a.good_holds l n y le kind
  collide_breaks l n y z p k := by
    obtain ⟨le, kind⟩ := checkpoint c start k
    simpa only [afterPrefix, max_eq_right (le.trans (Nat.le_succ l))] using
      a.collide_breaks l n y z p le kind
  refuted_start l n y p k := by
    obtain ⟨le, kind⟩ := checkpoint c start k
    simpa only [afterPrefix, max_eq_right (le.trans (Nat.le_succ l))] using
      a.refuted_start l n y p le kind
  refuted_step l n p z r w k :=
    a.refuted_step l n p z r w (checkpoint c start k).1 (checkpoint c start k).2
  refuted_end l n y p k := by
    obtain ⟨le, kind⟩ := checkpoint c start k
    simpa only [afterPrefix, max_eq_right (le.trans (Nat.le_succ l))] using
      a.refuted_end l n y p le kind
  bad_mass l n p y k lower upper := by
    obtain ⟨le, kind⟩ := checkpoint c start k
    change l ≤ c.protocol.stage p at lower
    simpa only [afterPrefix, ite_eq_left (le.trans lower)] using a.bad_mass l n p y le kind lower upper
  error_nonnegative l := by
    simp only [afterPrefix]
    split
    · exact a.error_nonnegative l
    · exact le_rfl
  witness_holds y _ h cut := ⟨y, by simpa only [afterPrefix, max_eq_left (Nat.zero_le start)] using h, cut, rfl⟩

end
end ProtogaLattice.Akita.Fresh24.W24.Opening

#audit_axioms ProtogaLattice.Akita.Fresh24.W24.Opening.prefix_local
#audit_axioms ProtogaLattice.Akita.Fresh24.W24.Opening.lawful
