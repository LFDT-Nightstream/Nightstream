import W24OracleDraws

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 800000

namespace ProtogaLattice.Akita.Fresh24.Factored.Small.Ideal.Paired

open ProtogaLattice.Exec
open NightstreamFPrime.Spec.Compression.Akita
open W24Link
open Work.Law (Stage stage)
open Starstream (Oracle)
open scoped BigOperators
attribute [local instance] Circuit.fact_nonSquare_v1
attribute [local instance low] Classical.propDecidable

noncomputable section

local notation "K" => PrefixLaw.K
local instance : Algebra Zq K := inferInstanceAs (Algebra (ZMod Memory.fieldModulus) K)
local instance : Degree2 K := challengeDegreeTwo

abbrev Block := Ideal.Reply × Coupling.Y
abbrev Tape (Id : Type) := Key Id → Block

def pack (d : Draw) (p : Ideal.Reply × Block) : Block :=
  match d with
  | .early _ => (p.1, p.2.2)
  | .opening i => (p.2.1, Function.update p.2.2 i (Coupling.emit K i (p.1, p.2.2 i)))
  | .endOfProof => p.2

def openingEquiv (i : Stage) (y : Block) :
    {x // pack (.opening i) x = y} ≃ {x // Coupling.emit K i x = y.2 i} where
  toFun x := ⟨(x.1.1, x.1.2.2 i), by
    simpa only [pack, Function.update_self] using congrArg (fun p : Block => p.2 i) x.2⟩
  invFun x := ⟨(x.1.1, y.1, Function.update y.2 i x.1.2), by
    simp only [pack, Function.update_self, Prod.mk.eta, x.2, Function.update_idem,
      Function.update_eq_self]⟩
  left_inv := by
    rintro ⟨⟨r, u, v⟩, rfl⟩
    apply Subtype.ext
    simp only [pack, Function.update_idem, Function.update_eq_self]
  right_inv := by
    intro x
    apply Subtype.ext
    simp only [Function.update_self, Prod.mk.eta]

def earlyEquiv (k : Fin 75) (y : Block) : {x // pack (.early k) x = y} ≃ Ideal.Reply where
  toFun x := x.1.2.1
  invFun r := ⟨(y.1, r, y.2), rfl⟩
  left_inv := by
    rintro ⟨⟨r, u, v⟩, rfl⟩
    rfl
  right_inv _ := rfl

theorem fibres (d : Draw) (y : Block) :
    Nat.card {x // pack d x = y} = Fintype.card Ideal.Reply := by
  cases d with
  | early k => exact (Nat.card_congr (earlyEquiv k y)).trans Nat.card_eq_fintype_card
  | opening i => exact (Nat.card_congr (openingEquiv i y)).trans (Coupling.fibres K i (y.2 i))
  | endOfProof => exact Replay.Simulate.card_snd_fibre Ideal.Reply y

variable {Id Output : Type}

def emit (a : Key Id) := pack (draw a)

def feed (aux : Tape Id) (table : Oracle Id) : Tape Id := fun a => emit a (table a, aux a)

theorem early_read (sub : Submission Id) (aux : Tape Id) (table : Oracle Id) (k : Fin 75) :
    (feed aux table (request sub k.val)).1 = table (request sub k.val) := by
  rw [feed, emit, early]
  rfl

theorem opening_read (sub : Submission Id) (aux : Tape Id) (table : Oracle Id) (i : Stage) :
    Coupling.Reads i (table (request sub (stage i))) ((feed aux table (request sub (stage i))).2 i) := by
  simp only [feed, emit, suffix_tag, pack, Function.update_self]
  exact Coupling.reads K i _ _

abbrev Program (Id Output : Type) := Adaptive.Run (Key Id) (fun _ => Block) Output

theorem compile_run (aux : Tape Id) (table : Oracle Id) (p : Program Id Output) :
    (p.compile emit aux).run table = p.run (feed aux table) :=
  Adaptive.Run.compile_run emit aux table p

theorem compile_queries (aux : Tape Id) (table : Oracle Id) (p : Program Id Output) :
    (p.compile emit aux).queries table = p.queries (feed aux table) :=
  Adaptive.Run.compile_queries emit aux table p

theorem compile_bound (aux : Tape Id) {p : Program Id Output} {n : ℕ} (h : p.Bound n) :
    (p.compile emit aux).QueryBound n :=
  Adaptive.Run.compile_bound emit aux h

theorem law [Finite Id] (f : Tape Id → ℝ) :
    (𝔼 aux : Tape Id, 𝔼 table : Oracle Id, f (feed aux table)) = 𝔼 fs, f fs :=
  Adaptive.Run.law (Bytes := fun _ : Key Id => Block) emit (fun a => fibres (draw a)) f

theorem adaptive [Finite Id] (p : Program Id Output) (f : Tape Id → Output → ℝ) :
    (𝔼 aux : Tape Id, 𝔼 table : Oracle Id, f (feed aux table) ((p.compile emit aux).run table)) =
      𝔼 fs, f fs (p.run fs) :=
  Adaptive.Run.adaptive (Bytes := fun _ : Key Id => Block) emit (fun a => fibres (draw a)) p f

end
end ProtogaLattice.Akita.Fresh24.Factored.Small.Ideal.Paired

#audit_axioms ProtogaLattice.Akita.Fresh24.Factored.Small.Ideal.Paired.openingEquiv
#audit_axioms ProtogaLattice.Akita.Fresh24.Factored.Small.Ideal.Paired.earlyEquiv
#audit_axioms ProtogaLattice.Akita.Fresh24.Factored.Small.Ideal.Paired.fibres
#audit_axioms ProtogaLattice.Akita.Fresh24.Factored.Small.Ideal.Paired.early_read
#audit_axioms ProtogaLattice.Akita.Fresh24.Factored.Small.Ideal.Paired.opening_read
#audit_axioms ProtogaLattice.Akita.Fresh24.Factored.Small.Ideal.Paired.compile_run
#audit_axioms ProtogaLattice.Akita.Fresh24.Factored.Small.Ideal.Paired.compile_queries
#audit_axioms ProtogaLattice.Akita.Fresh24.Factored.Small.Ideal.Paired.compile_bound
#audit_axioms ProtogaLattice.Akita.Fresh24.Factored.Small.Ideal.Paired.law
#audit_axioms ProtogaLattice.Akita.Fresh24.Factored.Small.Ideal.Paired.adaptive
