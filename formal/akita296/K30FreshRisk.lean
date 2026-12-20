import K30FreshHonest

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 1000000
set_option synthInstance.maxSize 512

namespace ProtogaLattice.Akita.K30.Fresh

open Exec Exec.IVC Exec.IVC.AdaptiveFoldGame Math Relations Protocols Protocols.IVC
open scoped Matrix
attribute [local instance] Circuit.fact_nonSquare_v1

noncomputable section

open Classical
open NightstreamFPrime.Spec.RandomOracle
open scoped BigOperators
attribute [local instance] pointSpace

abbrev Request (Root Proof : Type) := Image × Receipt Root Proof
abbrev Evidence (Root Proof : Type) := Header Root × Finset (Point Root Proof)
abbrev Program (Root Proof Out : Type) := OracleComp (Point Root Proof) (Fin (2 ^ 20)) Out

variable {Root Proof Out : Type} (C : Test Root Proof) (A : Key)

def submitted : Option (Request Root Proof) → List (Point Root Proof)
  | none => []
  | some (V, r) => keys V r

theorem submitted_le (o : Option (Request Root Proof)) : (submitted o).length ≤ 16 := by
  cases o with
  | none => simp [submitted]
  | some req => exact (keys_length req.1 req.2).le

def record (log : List (Point Root Proof)) (V : Image) (r : Receipt Root Proof) :
    Evidence Root Proof :=
  ((V, r.root), collect C A (log ++ keys V r) (V, r.root))

def opener (log : List (Point Root Proof)) (V : Image) (r : Receipt Root Proof) :
    Unmix.Vector :=
  extract (record C A log V r).2

def solves (V : Image) (v : Unmix.Vector) : Prop :=
  (negaNorm Params.v1Modulus 64).vecNorm v ≤ 1 ∧ A *ᵥ v = V

variable (p : Program Root Proof Out) (select : Out → Option (Request Root Proof))

def report (h : Oracle Root Proof) : Option (Evidence Root Proof) :=
  (select (p.run h)).map fun o => record C A (p.queries h) o.1 o.2

def reported (bad : Header Root → Finset (Point Root Proof) → Prop)
    (h : Oracle Root Proof) : Prop :=
  ∃ e, report C A p select h = some e ∧ bad e.1 e.2

def missing (h : Oracle Root Proof) : Prop :=
  ∃ V r, select (p.run h) = some (V, r) ∧ admissible C A V r ∧ paid h V r ∧
    ¬ solves A V (opener C A (p.queries h) V r)

def rare (h : Oracle Root Proof) : Prop :=
  Ticket.Rare (eligible C A) Prod.fst (p.thenQueries (submitted ∘ select)) h

theorem rare_of_small (h : Oracle Root Proof) (V : Image) (r : Receipt Root Proof)
    (chosen : select (p.run h) = some (V, r)) (adm : admissible C A V r) (ok : paid h V r)
    (small : (record C A (p.queries h) V r).2.card < 3 * Width) :
    rare C A p select h := by
  let log := p.queries h ++ keys V r
  let g : Header Root := (V, r.root)
  have eq : Ticket.queried (eligible C A) Prod.fst
      (p.thenQueries (submitted ∘ select)) h g = collect C A log g := by
    rw [Ticket.queried, OracleComp.queries_thenQueries, Function.comp_apply, chosen]
    ext p
    simp only [Finset.mem_filter, List.mem_toFinset, mem_collect, log, submitted]
  refine ⟨g, ?_, ?_⟩
  · rw [eq]
    exact small
  · rw [eq]
    exact paid_count C A log h V r adm ok fun i => List.mem_append_right _ (point_mem V r i)

theorem classify (h : Oracle Root Proof) (bad : missing C A p select h) :
    rare C A p select h ∨ reported C A p select (ambiguous C A) h ∨
      reported C A p select (inconsistent C A) h := by
  obtain ⟨V, r, chosen, adm, ok, miss⟩ := bad
  let log := p.queries h ++ keys V r
  let g : Header Root := (V, r.root)
  have rep : report C A p select h = some (record C A (p.queries h) V r) := by
    rw [report, chosen]
    rfl
  by_cases large : 3 * Width ≤ (collect C A log g).card
  · right
    rcases extract_or_report C A g log large with amb | inc | success
    · exact Or.inl ⟨_, rep, amb⟩
    · exact Or.inr ⟨_, rep, inc⟩
    · exact (miss success).elim
  · exact Or.inl (rare_of_small C A p select h V r chosen adm ok (Nat.lt_of_not_ge large))

variable [Finite Root] [Finite Proof]

def chance (event : Oracle Root Proof → Prop) : ℝ :=
  𝔼 h, if event h then (1 : ℝ) else 0

theorem chance_mono {x y : Oracle Root Proof → Prop} (sub : ∀ h, x h → y h) :
    chance x ≤ chance y := by
  apply Finset.expect_le_expect
  intro h _
  split
  · rename_i yes
    rw [ite_eq_left (sub h yes)]
  · split <;> norm_num

theorem chance_union (x y : Oracle Root Proof → Prop) :
    chance (fun h => x h ∨ y h) ≤ chance x + chance y := by
  unfold chance
  rw [← Finset.expect_add_distrib]
  refine Finset.expect_le_expect fun h _ => ?_
  by_cases hx : x h <;> by_cases hy : y h <;> simp [hx, hy]

theorem rare_le {q : ℕ} (bounded : p.QueryBound q) (budget : q + 16 ≤ 2 ^ 40) :
    chance (rare C A p select) ≤ 1 / 2 ^ 26 :=
  Ticket.rare_le _ _ (OracleComp.QueryBound.thenQueries
    (points := submitted ∘ select) (fun o => submitted_le (select o)) bounded) budget

theorem missing_le {q : ℕ} (bounded : p.QueryBound q) (budget : q + 16 ≤ 2 ^ 40) :
    chance (missing C A p select) ≤ 1 / 2 ^ 26 +
      (chance (reported C A p select (ambiguous C A)) +
        chance (reported C A p select (inconsistent C A))) := by
  refine (chance_mono (classify C A p select)).trans ((chance_union _ _).trans ?_)
  exact add_le_add (rare_le C A p select bounded budget) (chance_union _ _)

end
end ProtogaLattice.Akita.K30.Fresh

#audit_axioms ProtogaLattice.Akita.K30.Fresh.submitted
#audit_axioms ProtogaLattice.Akita.K30.Fresh.submitted_le
#audit_axioms ProtogaLattice.Akita.K30.Fresh.record
#audit_axioms ProtogaLattice.Akita.K30.Fresh.opener
#audit_axioms ProtogaLattice.Akita.K30.Fresh.solves
#audit_axioms ProtogaLattice.Akita.K30.Fresh.report
#audit_axioms ProtogaLattice.Akita.K30.Fresh.reported
#audit_axioms ProtogaLattice.Akita.K30.Fresh.missing
#audit_axioms ProtogaLattice.Akita.K30.Fresh.rare
#audit_axioms ProtogaLattice.Akita.K30.Fresh.rare_of_small
#audit_axioms ProtogaLattice.Akita.K30.Fresh.classify
#audit_axioms ProtogaLattice.Akita.K30.Fresh.chance
#audit_axioms ProtogaLattice.Akita.K30.Fresh.chance_mono
#audit_axioms ProtogaLattice.Akita.K30.Fresh.chance_union
#audit_axioms ProtogaLattice.Akita.K30.Fresh.rare_le
#audit_axioms ProtogaLattice.Akita.K30.Fresh.missing_le
