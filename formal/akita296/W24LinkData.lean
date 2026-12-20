import Extraction
import Fresh24Setup
import NightstreamFPrime.Spec.Compression.Akita.Replay.JoinNote

/-! Typed public messages for Akita Figures 4 and 7, with the clear terminal of §8.2.
The basis, setup scan and group order are from SuperNeo #296, 68b0b0d (Apache-2.0). -/

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 1400000

namespace ProtogaLattice.Akita.Fresh24.W24Link

open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Extract
open NightstreamFPrime.Spec.Checkpoint

noncomputable section

abbrev Coord := Fin 128
abbrev Supply := Fin (2 ^ 20) → Zq
abbrev Path (E Wire : Type) := Prefix Wire (Option Coord → Replay.CodeSlot E) 568

def flat (s : Supply) : Table := fun i => if h : i < 2 ^ 20 then s ⟨i, h⟩ else 0

def keys (s : Supply) (g : Fin 1) : Key (root.shape g) := Key.ofSetup s (root.shape g)
def keys₁ (s : Supply) (g : Fin 2) : Key (offload.shape g) := Key.ofSetup s (offload.shape g)

def reg (s : Supply) := commit (keys₁ s 0) (flat s)

theorem pinned (s : Supply) :
    Batch.Registered (keys₁ s 0) (reg s).1 (flat s) (reg s).2 := by
  have padded : prefixShape.pad (flat s) = flat s := by
    funext i
    change (if i / (64 * 512) < 32 then flat s i else 0) = flat s i
    split
    · rfl
    · exact (dite_eq_right (by omega : ¬i < 2 ^ 20) : flat s i = 0).symm
  exact padded ▸ Batch.registered_commit prefixHonest (keys₁ s 0) (flat s)

def batchIndex {n : ℕ} (B : Batch (Fin n)) (fits : ∑ g, (B.shape g).blocks ≤ 128) :
    B.Block ↪ Coord :=
  ((place fun g => (B.shape g).blocks).symm.toEmbedding).trans (Fin.castLEEmb fits)

def index₀ := batchIndex root (by rw [Fin.sum_univ_one]; decide)
def index₁ := batchIndex offload (by rw [Fin.sum_univ_two]; decide)
def index₂ : Fin packing.shape.blocks ↪ Coord := Fin.castLEEmb (by decide)
def index₃ : Fin trace₃.shape.blocks ↪ Coord := Fin.castLEEmb (by decide)
def index₄ : Fin trace₄.shape.blocks ↪ Coord := Fin.castLEEmb (by decide)
def index₅ : Fin trace₅.shape.blocks ↪ Coord := Fin.castLEEmb (by decide)
def indexL : Fin terminal.blocks ↪ Coord := Fin.castLEEmb (by decide)

structure Row (E : Type) (a b c d : ℕ) where
  pack : Fin a → E
  tail : Fin b → E
  position : Fin c → E
  block : Fin d → E
  value : E

instance {E : Type} [Finite E] {a b c d : ℕ} : Finite (Row E a b c d) :=
  Finite.of_injective (fun x => (x.pack, x.tail, x.position, x.block, x.value))
    fun x y h => by cases x; cases y; simp_all

structure Data (E : Type) where
  opening₀ : root.Payload
  row₀ : Row E 3 7 7 7
  commit₁ : (offload.shape 1).Payload
  opening₁ : offload.Payload
  prefixRow : Row E 2 7 6 5
  witnessRow : Row E 2 7 9 6
  weight : Fin 2 → E
  commit₂ : packing.shape.Payload
  opening₂ : packing.opening.Payload
  row₂ : Row E 1 6 10 5
  commit₃ : trace₃.shape.Payload
  opening₃ : trace₃.opening.Payload
  row₃ : Row E 6 0 9 4
  scale₃ : E
  commit₄ : trace₄.shape.Payload
  opening₄ : trace₄.opening.Payload
  row₄ : Row E 6 0 8 4
  scale₄ : E
  commit₅ : trace₅.shape.Payload
  opening₅ : trace₅.opening.Payload
  row₅ : Row E 5 0 9 3
  scale₅ : E
  state : Fin terminal.blocks → Fin terminal.innerRank → Rq terminal.innerDegree
  rowL : Row E 5 0 8 3
  scaleL : E
  partials : Fin terminal.blocks → Rq terminal.innerDegree
  response : terminal.Source

instance {E : Type} [Finite E] : Finite (Data E) :=
  Finite.of_injective (fun x => (x.opening₀, x.row₀, x.commit₁, x.opening₁, x.prefixRow,
    x.witnessRow, x.weight, x.commit₂, x.opening₂, x.row₂, x.commit₃, x.opening₃, x.row₃,
    x.scale₃, x.commit₄, x.opening₄, x.row₄, x.scale₄, x.commit₅, x.opening₅, x.row₅,
    x.scale₅, x.state, x.rowL, x.scaleL, x.partials, x.response))
    fun x y h => by cases x; cases y; simp_all

#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.pinned
end
end ProtogaLattice.Akita.Fresh24.W24Link
