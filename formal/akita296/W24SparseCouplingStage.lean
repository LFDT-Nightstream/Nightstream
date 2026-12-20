import W24SparseCoupling

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 2000000

namespace ProtogaLattice.Akita.Fresh24.W24Link.SparseCoupling

open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Extract
open NightstreamFPrime.Spec.Compression.Akita.Replay
noncomputable section
open scoped BigOperators

structure DrawSpec where
  Input : Type
  finite : Fintype Input
  inhabited : Nonempty Input
  Output : Type
  sampled : Input → Output → Prop
  decoded : {E : Type} → Reply (CodeSlot E) → Output → Prop

def single (G : FoldGroup) [NeZero G.degree] (block : Fin G.coordinates → Coord)
    (decode : {E : Type} → CodeSlot E → Option (Rq G.degree)) : DrawSpec where
  Input := Bytes G.messageBytes
  finite := inferInstance
  inhabited := inferInstance
  Output := List Sparse
  sampled u cs := sample G (Bytes.array u) = some cs
  decoded reply cs := ∀ b : Fin G.coordinates,
    decode (reply (some (block b))) = (cs[b.val]?).map (Sparse.ring G.degree)

def batch {n : ℕ} (G : Fin n → FoldGroup) [∀ i, NeZero (G i).degree]
    (block : ∀ i, Fin (G i).coordinates → Coord)
    (decode : {E : Type} → ∀ i, CodeSlot E → Option (Rq (G i).degree)) : DrawSpec where
  Input := ∀ i, Bytes (G i).messageBytes
  finite := inferInstance
  inhabited := inferInstance
  Output := Fin n → List Sparse
  sampled u cs := ∀ i, sample (G i) (Bytes.array (u i)) = some (cs i)
  decoded reply cs := ∀ i (b : Fin (G i).coordinates),
    decode i (reply (some (block i b))) = ((cs i)[b.val]?).map (Sparse.ring (G i).degree)

def draws : Fin 7 → DrawSpec :=
  ![batch group₀ (fun g b => index₀ ⟨g, b⟩)
      (fun _ => CodeSlot.open Key20.open128 Key20.open128_fits),
    batch group₁ (fun g b => index₁ ⟨g, b⟩)
      (fun _ => CodeSlot.open Key20.open128 Key20.open128_fits),
    single group₂ index₂ (CodeSlot.open Key20.open64 Key20.open64_fits),
    single group₃ index₃ CodeSlot.kept128,
    single group₄ index₄ (CodeSlot.open Key20.open128 Key20.open128_fits),
    single group₅ index₅ CodeSlot.kept64,
    single groupL indexL CodeSlot.kept64]

abbrev BytesFor (j : Fin 7) := Bytes 8 × (draws j).Input

instance (j : Fin 7) : Fintype (draws j).Input := (draws j).finite
instance (j : Fin 7) : Nonempty (draws j).Input := (draws j).inhabited

def Reads {E : Type} [Fintype E] (j : Fin 7) (reply : Reply (CodeSlot E)) (u : BytesFor j) :=
  ∀ cs, worked (Bytes.array u.1) (Work.bits (Work.start j)) = true →
    (draws j).sampled u.2 cs →
    reply none ∈ workZeros (CodeSlot E) (Work.bits (Work.start j)) ∧ (draws j).decoded reply cs

variable (E : Type) [Fintype E] [Nonempty E]

theorem stage (j : Fin 7) :
    ∃ φ : Reply (CodeSlot E) × BytesFor j → BytesFor j,
      (∀ y, Nat.card {x // φ x = y} = Fintype.card (Reply (CodeSlot E))) ∧
      ∀ reply u, Reads j reply (φ (reply, u)) := by
  fin_cases j
  · exact stage₀ E
  · exact stage₁ E
  · exact stage₂ E
  · exact stage₃ E
  · exact stage₄ E
  · exact stage₅ E
  · exact stageL E

def emit (j : Fin 7) := (stage E j).choose

theorem fibres (j : Fin 7) (y : BytesFor j) :
    Nat.card {x // emit E j x = y} = Fintype.card (Reply (CodeSlot E)) :=
  (stage E j).choose_spec.1 y

theorem reads (j : Fin 7) (reply : Reply (CodeSlot E)) (u : BytesFor j) :
    Reads j reply (emit E j (reply, u)) :=
  (stage E j).choose_spec.2 reply u

theorem uniform (j : Fin 7) (F : BytesFor j → ℝ) :
    (𝔼 x, F (emit E j x)) = 𝔼 y, F y := expect_fibres _ (fibres E j) F

theorem uniformAll (F : ((j : Fin 7) → BytesFor j) → ℝ) :
    (𝔼 x : (j : Fin 7) → Reply (CodeSlot E) × BytesFor j, F (fun j => emit E j (x j))) = 𝔼 y, F y :=
  expect_coupled (emit E) (fibres E) F

#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.SparseCoupling.stage
#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.SparseCoupling.fibres
#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.SparseCoupling.reads
#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.SparseCoupling.uniform
#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.SparseCoupling.uniformAll

end
end ProtogaLattice.Akita.Fresh24.W24Link.SparseCoupling
