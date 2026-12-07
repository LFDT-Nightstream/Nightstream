import ProtogaLattice.Implementation.Machines.Bytecode.BytePipeline

/-!
# Resource bounds for composing finite byte-stack programs
-/

namespace ProtogaLattice.Protocols.IVC.BytePipeline

open Turing ByteSubroutine

variable {K L V K' L' V' : Type} [DecidableEq K] [DecidableEq K']
variable [Fintype K] [Fintype L] [Fintype V] [Fintype K'] [Fintype L'] [Fintype V']

theorem program_control (a : Program K L V) :
    controlSize a.tm = Fintype.card V + Fintype.card L + 257 * Fintype.card K +
      ∑ l, statementSize a.tm (a.code l) := by
  change Nat.card V + Nat.card L + Nat.card K + (∑ _ : K, Nat.card UInt8) + _ = _
  have card : Fintype.card UInt8 = 256 := by
    simpa using (Fintype.card_congr (Equiv.ofBijective UInt8.toFin ⟨fun _ _ => UInt8.toFin_inj.mp, fun v => ⟨UInt8.ofFin v,rfl⟩⟩))
  simp only [Nat.card_eq_fintype_card,card,Finset.sum_const,Finset.card_univ,nsmul_eq_mul,Nat.cast_id]
  change _ + _ + _ + _ + (∑ l, statementSize a.tm (a.code l)) = _
  omega

theorem call_size (a : Program K L V) (b : Program K' L' V')
    (c : Call K L V K' L' V') (s : Code K L V) :
    statementSize b.tm (c.code s) = statementSize a.tm s := by
  induction s with
  | pop _ _ _ ih | peek _ _ _ ih | push _ _ _ ih | load _ _ ih => exact congrArg (1+·) ih
  | branch _ _ _ h j => exact congrArg₂ (fun x y => 1+x+y) h j
  | halt | goto => rfl

theorem thenRun_control (a : Program K L V) (b : Program K' L' V') :
    controlSize (thenRun a b).tm ≤ controlSize a.tm + controlSize b.tm + 6 := by
  rw [program_control,program_control,program_control]
  let c := thenRun a b
  have l (i : L) : statementSize c.tm (c.code (.inl i)) = statementSize a.tm (a.code i) :=
    call_size a c (leftCall a b) (a.code i)
  have r (j : L') : statementSize c.tm (c.code (.inr (.inl j))) = statementSize b.tm (b.code j) :=
    call_size b c (rightCall a b) (b.code j)
  have bridge (x : Bool) : statementSize c.tm (c.code (.inr (.inr x))) = 2 := by cases x <;> rfl
  change Fintype.card (V ⊕ V') + Fintype.card (Labels L L') + 257*Fintype.card (Stacks K b.io) +
    (∑ i : Labels L L', statementSize c.tm (c.code i)) ≤ _
  simp only [Labels,Stacks,Fintype.card_sum,Fintype.card_bool,Fintype.sum_sum_type,l,r,bridge,
    Finset.sum_const,Finset.card_univ,nsmul_eq_mul,Nat.cast_id]
  have sub : Fintype.card {k : K' // k ≠ b.io} ≤ Fintype.card K' :=
    Fintype.card_le_of_injective Subtype.val Subtype.val_injective
  omega

structure Routine where
  {K L V : Type}
  [kDec : DecidableEq K]
  [kFin : Fintype K]
  [lFin : Fintype L]
  [vFin : Fintype V]
  program : Program K L V

def Routine.machine (r : Routine) : FinTM2 := @Program.tm _ _ _ r.kDec r.kFin r.lFin r.vFin r.program

def Feasible {α : Type} (cost time : ℕ) (input output : α → List UInt8) : Prop :=
  ∃ r : Routine, controlSize r.machine ≤ cost ∧
    ∀ x, Nonempty (TM2OutputsInTime r.machine (input x) (some (output x)) time)

theorem Feasible.thenRun {α : Type} {c d t u : ℕ} {left mid right : α → List UInt8}
    (first : Feasible c t left mid) (second : Feasible d u mid right) :
    Feasible (c+d+6) (t+u+2) left right := by
  obtain ⟨a,hc,ha⟩ := first
  obtain ⟨b,hd,hb⟩ := second
  let := a.kDec
  let := a.kFin
  let := a.lFin
  let := a.vFin
  let := b.kDec
  let := b.kFin
  let := b.lFin
  let := b.vFin
  refine ⟨⟨BytePipeline.thenRun a.program b.program⟩,
    (thenRun_control a.program b.program).trans (Nat.add_le_add_right (Nat.add_le_add hc hd) 6),?_⟩
  intro x
  exact thenRun_time a.program b.program _ _ _ _ _ (ha x) (hb x)

theorem Feasible.reindex {α β : Type} {c t : ℕ} {input output : α → List UInt8}
    (h : Feasible c t input output) (f : β → α) : Feasible c t (input ∘ f) (output ∘ f) := by
  obtain ⟨r,hc,hr⟩ := h
  exact ⟨r,hc,fun x => hr (f x)⟩

end ProtogaLattice.Protocols.IVC.BytePipeline
