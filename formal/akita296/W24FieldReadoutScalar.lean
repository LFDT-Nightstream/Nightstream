import W24FieldReadout

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 1000000

namespace ProtogaLattice.Akita.Fresh24.W24Link.FieldReadout

open NightstreamFPrime.Spec.Compression (Game)
open NightstreamFPrime.Spec.Compression.Game (Move)
open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Extract

noncomputable section

def scalars (K : Type) : ℕ → List Type
  | 0 => []
  | n + 1 => K :: scalars K n

theorem scalars_add (K : Type) (n m : ℕ) :
    scalars K (n + m) = scalars K n ++ scalars K m := by
  induction n with
  | zero => rw [zero_add]; rfl
  | succ n ih => rw [Nat.succ_add, scalars, ih, scalars, List.cons_append]

abbrev Scalar (K : Type) {α : Type} (g : Game (Option α)) (n : ℕ) :=
  Success g (scalars K n)

variable {K : Type} {α β : Type} {n m : ℕ}

theorem allScalar {g : Game α} {f : α → Game (Option β)}
    (first : Exact (fun _ => True) g (scalars K n)) (second : ∀ x, Scalar K (f x) m) :
    Scalar K (g.bind f) (n + m) := by
  unfold Scalar
  rw [scalars_add]
  exact allBind first second

theorem scalarBind {g : Game (Option α)} {f : Option α → Game (Option β)}
    (first : Scalar K g n) (failed : f none = .pure none)
    (second : ∀ x, Scalar K (f (some x)) m) :
    Scalar K (g.bind f) (n + m) := by
  unfold Scalar
  rw [scalars_add]
  exact successBind first failed second

variable {K : Type} [Field K] [Fintype K] [DecidableEq K]

theorem plain (d : ℕ) (round : List K → Polynomial K) :
    ∀ (n : ℕ) (point : List K) (v : K), Scalar K (Game.sumcheck d round n point v) n
  | 0, _, _ => pure _
  | n + 1, _, _ => fun _ => branch ⟨_, rfl, fun _ => plain d round n _ _⟩ reject

theorem extra (d : ℕ) (round : List K → Polynomial K) (bad : List K → Finset K) :
    ∀ (n : ℕ) (point : List K) (v : K), Scalar K (sumcheckWith d round bad n point v) n
  | 0, _, _ => pure _
  | n + 1, _, _ => fun _ => branch ⟨_, rfl, fun _ => extra d round bad n _ _⟩ reject

theorem equality (d : ℕ) (round : List K → Polynomial K) (bad : List K → Finset K) (τ : List K) :
    ∀ (n : ℕ) (point : List K) (v : K),
      Exact (fun _ => True) (eqSumcheck d round bad τ n point v) (scalars K n)
  | 0, _, _ => fun _ => rfl
  | n + 1, _, _ => fun _ => ⟨_, rfl, fun _ => equality d round bad τ n _ _⟩


variable {E : Type} [Field E] [Fintype E] [DecidableEq E] [Algebra Zq E]

theorem tree {γ : Type} (leaf μ : ℕ) (w : Table)
    (last : ℕ → (ℕ → E) → List E → E → Game (Option γ)) {count : ℕ}
    (ends : ∀ n weights point v, Scalar E (last n weights point v) count) :
    ∀ (arities : List ℕ) (nodes : ℕ) (weights : ℕ → E) (point : List E) (v : E),
      Scalar E (rangeTree leaf μ w last arities nodes weights point v) (treeDraws μ count arities)
  | [], _, _, _, _ => ends _ _ _ _
  | a :: rest, _, _, point, v => by
    rw [rangeTree, treeDraws, Nat.add_comm]
    refine allScalar (equality _ _ _ point μ [] v) (fun _ _ => ?_)
    exact branch ⟨_, rfl, fun _ => tree leaf μ w last ends rest _ _ _ _⟩ reject

theorem leaf (degree μ : ℕ) (support : ℕ → Prop) [DecidablePred support] (w : Table)
    (nodes : ℕ) (weights : ℕ → E) (point : List E) (v : E) :
    Scalar E (leafStage degree μ support w nodes weights point v) μ := by
  unfold leafStage
  exact allScalar (m := 0) (equality _ _ _ point μ [] v) fun _ _ => branch (pure _) reject

theorem range (b μ : ℕ) (support : ℕ → Prop) [DecidablePred support] (w : Table)
    (point : List E) : Scalar E (rangeCheck b μ support w point) (rangeDraws μ b) :=
  tree _ μ w _ (leaf _ μ support w) _ _ _ _ _

theorem normLeaf (degree μ limit : ℕ) (kernel : ℕ → ℕ → Zq) (support : ℕ → Prop)
    [DecidablePred support] (w : Table) (nodes : ℕ) (weights : ℕ → E) (point : List E) (v : E) :
    Scalar E (normLeafStage degree μ limit kernel support w nodes weights point v) (μ + 1) := by
  unfold normLeafStage
  refine fun _ => branch ⟨_, rfl, fun _ => ?_⟩ reject
  exact scalarBind (m := 0) (extra _ _ _ μ [] _) rfl fun _ _ => branch (pure _) reject

theorem fused (μ : ℕ) (support : ℕ → Prop) [DecidablePred support] (w : Table)
    (weight : ℕ → E) (target : E) (r : List E) (v ζ γ : E) :
    Scalar E (fusedCheck μ support w weight target r v ζ γ) μ := by
  unfold fusedCheck
  exact scalarBind (m := 0) (plain _ _ μ [] _) rfl fun _ _ => branch (pure _) reject

omit [DecidableEq E] [Algebra Zq E] in
theorem binary {γ : Type} (bin : Bool) (bad : Finset E) {next : E → Game (Option γ)} {n : ℕ}
    (ends : ∀ ζ, Scalar E (next ζ) n) : Scalar E (drawBin bin bad next) (n + binDraws bin) := by
  cases bin
  · exact ends 0
  · exact ⟨_, rfl, fun ζ => ends ζ⟩

theorem setup (ν : ℕ) (flat : Table) (weight : ℕ → E) (σ : E) :
    Scalar E (setupCheck ν flat weight σ) ν := by
  unfold setupCheck
  exact scalarBind (m := 0) (plain _ _ ν [] _) rfl fun _ _ => branch (pure _) reject

theorem tensor [Degree2 E] (ν : ℕ) (w : Table) :
    ∀ (point : List E) (v : E), Scalar E (tensorCheck ν w point v) (ν + 1)
  | [], _ => reject
  | _ :: _, _ => branch (fun _ => branch ⟨_, rfl, fun _ =>
      scalarBind (m := 0) (plain _ _ ν [] _) rfl fun _ _ => branch (pure _) reject⟩ reject) reject

#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.FieldReadout.scalars_add
#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.FieldReadout.allScalar
#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.FieldReadout.scalarBind
#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.FieldReadout.plain
#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.FieldReadout.extra
#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.FieldReadout.equality
#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.FieldReadout.tree
#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.FieldReadout.leaf
#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.FieldReadout.range
#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.FieldReadout.normLeaf
#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.FieldReadout.fused
#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.FieldReadout.binary
#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.FieldReadout.setup
#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.FieldReadout.tensor

end
end ProtogaLattice.Akita.Fresh24.W24Link.FieldReadout
