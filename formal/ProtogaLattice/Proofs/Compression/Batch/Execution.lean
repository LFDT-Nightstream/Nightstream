import ProtogaLattice.Proofs.Compression.Batch.Circuit
import ProtogaLattice.Spec.Security.Oracle.Oracle

/-! # Deriving adaptive oracle access from the circuit alone -/

namespace ProtogaLattice.RoK.Batch.Gates

open scoped Classical

variable {K Z α β ι : Type} {p : World K → Prop} {a b : ℕ}
  {f : World K → α} {g : World K → β}

def Executes (p : World K → Prop) (f : World K → α) (cost : ℕ) : Prop :=
  ∃ C : OracleComp K Coins α, C.QueryBound (cost/fee) ∧ ∀ ω, p ω → C.run ω.2 = f ω

namespace Executes

theorem pad (h : Executes p f a) (le : a ≤ b) : Executes p f b := by
  obtain ⟨C,Q,e⟩ := h
  exact ⟨C,Q.mono (Nat.div_le_div_right le),e⟩

theorem fixed (v : α) : Executes p (fun _ => v) a :=
  ⟨.pure v,.pure _ _,fun _ _ => rfl⟩

theorem of_constant (same : ∀ x y, p x → p y → f x = f y) : Executes p f a := by
  by_cases h : ∃ ω, p ω
  · obtain ⟨x,hx⟩ := h
    exact ⟨.pure (f x),.pure _ _,fun ω hω => same x ω hx hω⟩
  · exact ⟨.pure (f (0,fun _ => 0)),.pure _ _,fun ω hω => False.elim (h ⟨ω,hω⟩)⟩

theorem map (h : Executes p f a) (u : α → β) : Executes p (fun ω => u (f ω)) a := by
  obtain ⟨C,Q,e⟩ := h
  exact ⟨u <$> C,Q.map,fun ω hω => by rw [OracleComp.run_map,e _ hω]⟩

theorem bind (h : Executes p f a)
    (next : ∀ x, Executes (fun ω => p ω ∧ f ω = x) g b) : Executes p g (a+b) := by
  obtain ⟨C,Q,e⟩ := h
  choose D M d using next
  refine ⟨C.bind D, (Q.bind (OracleComp.Ensures.of_forall (fun _ => trivial) C)
    (fun x _ => M x)).mono ?_, ?_⟩
  · rw [Nat.le_div_iff_mul_le (by decide : 0 < fee),Nat.add_mul]
    exact Nat.add_le_add (Nat.div_mul_le_self _ _) (Nat.div_mul_le_self _ _)
  · intro ω hω
    rw [OracleComp.run_bind,e _ hω]
    exact d _ _ ⟨hω,rfl⟩

theorem pair (h : Executes p f a) (k : Executes p g b) :
    Executes p (fun ω => (f ω,g ω)) (a+b) := by
  apply h.bind
  intro x
  obtain ⟨D,M,d⟩ := k
  refine ⟨(Prod.mk x) <$> D,M.map, ?_⟩
  rintro ω ⟨hω,eq⟩
  rw [OracleComp.run_map,d _ hω,← eq]

theorem tab [Fintype ι] {F : World K → ι → α}
    (each : ∀ i, Executes p (fun ω => F ω i) a) :
    Executes p F (Fintype.card ι * a) := by
  let blank := F (0,fun _ => 0)
  have select (s : Finset ι) :
      Executes p (fun ω i => if i ∈ s then F ω i else blank i) (s.card*a) := by
    induction s using Finset.induction_on with
    | empty =>
      simp only [Finset.notMem_empty,↓reduceIte]
      exact fixed _
    | @insert i s ne ih =>
      have h := ((each i).pair ih).map fun v => Function.update v.2 i v.1
      rw [Finset.card_insert_of_notMem ne, Nat.succ_mul, Nat.add_comm]
      convert h using 1
      funext ω j
      by_cases eq : j = i <;> simp [eq]
  simpa using select Finset.univ

theorem ask {encode : K → Z} (inj : Function.Injective encode) {key : World K → K}
    (h : Executes p (fun ω => encode (key ω)) a) :
    Executes p (fun ω => ω.2 (key ω)) (a+fee) := by
  let _ : Nonempty K := ⟨key (0,fun _ => 0)⟩
  apply h.bind
  intro z
  refine ⟨OracleComp.ask (Function.invFun encode z),
    (OracleComp.QueryBound.ask _).mono (by decide), ?_⟩
  rintro ω ⟨_,rfl⟩
  rw [OracleComp.run_ask,Function.leftInverse_invFun inj]

end Executes

theorem Build.executes {encode : K → Z} {Γ : Wires K} (h : Build encode Γ f a)
    (inj : Function.Injective encode)
    (setup : ∀ x y, p x → p y → x.1 = y.1)
    (stable : ∀ {γ} (u : World K → γ), (⟨γ,u⟩ ∈ Γ) → ∀ x y, p x → p y → u x = u y) :
    Executes p f a := by
  induction h generalizing p with
  | wire hw => exact .of_constant (stable _ hw)
  | fixed v => exact .fixed v
  | matrix => exact .of_constant setup
  | apply _ _ ih => exact ((ih setup stable).map _).pad (Nat.le_add_right _ _)
  | pair _ _ ih ig => exact (ih setup stable).pair (ig setup stable)
  | tab _ ih => exact Executes.tab fun i => ih i setup stable
  | query _ ih => exact .ask inj (ih setup stable)
  | share _ _ ih ig =>
    apply (ih setup stable).bind
    intro v
    refine ig (fun x y hx hy => setup x y hx.1 hy.1) ?_
    intro γ u hu x y hx hy
    rcases Set.mem_insert_iff.mp hu with e | old
    · cases e
      exact hx.2.trans hy.2.symm
    · exact stable u old x y hx.1 hy.1
  | pad _ le ih => exact (ih setup stable).pad le

theorem Build.realize {encode : K → Z} (h : Build encode ∅ f a)
    (inj : Function.Injective encode) (A : Key) :
    ∃ C : OracleComp K Coins α, C.QueryBound (a/fee) ∧ ∀ J, C.run J = f (A,J) := by
  obtain ⟨C,Q,e⟩ := h.executes (p := fun ω => ω.1 = A) inj
    (fun _ _ hx hy => hx.trans hy.symm) (fun _ h => False.elim h)
  exact ⟨C,Q,fun J => e (A,J) rfl⟩

end ProtogaLattice.RoK.Batch.Gates
