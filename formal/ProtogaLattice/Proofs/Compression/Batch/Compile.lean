import ProtogaLattice.Proofs.Compression.Batch.Sequence

/-! # Equal-size local simulations for arbitrary adaptive circuits -/

namespace ProtogaLattice.RoK.Batch.Gates

open Finset
open scoped BigOperators Classical

variable {K ρ α : Type} [Fintype K] {p : ρ → World K → Prop} {a : ℕ}

theorem Simulates.tab {ι : Type} [Fintype ι] {F : World K → ι → α}
    (each : ∀ i, Simulates p (fun ω => F ω i) a) :
    Simulates p F (Fintype.card ι * a) := by
  let blank := F (0,fun _ => 0)
  have select (s : Finset ι) :
      Simulates p (fun ω i => if i ∈ s then F ω i else blank i) (s.card*a) := by
    induction s using Finset.induction_on with
    | empty =>
      simp only [Finset.notMem_empty,↓reduceIte,card_empty,zero_mul]
      exact fixed _
    | @insert i s ne ih =>
      have h := set i ((each i).pair ih)
      rw [Finset.card_insert_of_notMem ne,Nat.succ_mul,Nat.add_comm]
      convert h using 1
      funext ω j
      by_cases eq : j = i <;> simp [eq]
  simpa using select Finset.univ

def Stored {β : Type} (p : ρ → World K → Prop) (v : World K → β) : Prop :=
  ∃ u : ρ → β, Wire u ∧ ∀ r ω, p r ω → u r = v ω

omit [Fintype K] in
theorem Stored.prior {β : Type} {v : World K → β} (h : Stored p v) (f : World K → α) :
    Stored (fun r : ρ × α => fun ω => p r.1 ω ∧ r.2 = f ω) v := by
  obtain ⟨u,read,ok⟩ := h
  exact ⟨_,read.prior,fun r ω hr => ok r.1 ω hr.1⟩

theorem Build.simulate {Γ : Wires K} {f : World K → α} (h : Build id Γ f a)
    (matrix : Stored p Prod.fst)
    (wires : ∀ {β} (v : World K → β), (⟨β,v⟩ ∈ Γ) → Stored p v) :
    Simulates p f a := by
  induction h generalizing ρ with
  | wire hw =>
    obtain ⟨_,read,eq⟩ := wires _ hw
    exact .wire read eq
  | fixed v => exact .fixed v
  | matrix =>
    obtain ⟨_,read,eq⟩ := matrix
    exact .wire read eq
  | apply op _ ih => exact (ih matrix wires).apply op
  | pair _ _ ih ig => exact (ih matrix wires).pair (ig matrix wires)
  | tab _ ih => exact .tab fun i => ih i matrix wires
  | query _ ih => exact (ih matrix wires).cell
  | share _ _ ih ig =>
    refine (ih matrix wires).share (ig (matrix.prior _) ?_)
    intro β v hv
    rcases Set.mem_insert_iff.mp hv with e | old
    · cases e
      exact ⟨_,.recent,fun _ _ h => h.2⟩
    · exact (wires v old).prior _
  | pad _ le ih => exact (ih matrix wires).pad le

theorem Build.local_law {f : World K → Column} (h : Build id ∅ f a) :
    ∃ (T : Type) (_ : Fintype T) (_ : Nonempty T) (c : T → Local K Key Column a),
      ∀ M (pay : Column → ℝ),
        (𝔼 t, pay ((c t).output M)) = 𝔼 J, pay (f (M,J)) := by
  obtain ⟨T,fin,ne,c,d⟩ := h.simulate (p := fun M ω => M = ω.1)
    ⟨_,.input,fun _ _ eq => eq⟩ (fun _ hu => False.elim hu)
  refine ⟨T,fin,ne,c,fun M pay => ?_⟩
  have law := (d M M Bank.empty (fun _ => rfl)).2 (fun _ => pay)
  simpa only [Fintype.expect_const,Bank.fill_empty,Local.output] using law

end ProtogaLattice.RoK.Batch.Gates
