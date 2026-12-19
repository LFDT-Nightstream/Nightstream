import W22Shapes
import W24LinkLevels

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 1400000

namespace ProtogaLattice.Akita.W22

open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Extract
open NightstreamFPrime.Spec.Checkpoint

noncomputable section

open Fresh24.W24Link (Row batchIndex)

def index₀ := batchIndex root (by rw [Fin.sum_univ_one]; decide)
def index₁ := ((Fin.castLEEmb (by decide)) : Fin level₁.shape.blocks ↪ Coord)
def index₂ : Fin level₂.shape.blocks ↪ Coord := Fin.castLEEmb (by decide)
def index₃ : Fin trace₃.shape.blocks ↪ Coord := Fin.castLEEmb (by decide)
def index₄ : Fin trace₄.shape.blocks ↪ Coord := Fin.castLEEmb (by decide)
def index₅ : Fin trace₅.shape.blocks ↪ Coord := Fin.castLEEmb (by decide)
def indexL : Fin terminal.blocks ↪ Coord := Fin.castLEEmb (by decide)

structure Data (E : Type) where
  opening₀ : root.Payload
  row₀ : Row E 4 6 5 7
  commit₁ : level₁.shape.Payload
  opening₁ : level₁.opening.Payload
  row₁ : Row E 1 7 9 6
  commit₂ : level₂.shape.Payload
  opening₂ : level₂.opening.Payload
  row₂ : Row E 1 6 9 5
  commit₃ : trace₃.shape.Payload
  opening₃ : trace₃.opening.Payload
  row₃ : Row E 5 0 10 4
  scale₃ : E
  commit₄ : trace₄.shape.Payload
  opening₄ : trace₄.opening.Payload
  row₄ : Row E 5 0 9 3
  scale₄ : E
  commit₅ : trace₅.shape.Payload
  opening₅ : trace₅.opening.Payload
  row₅ : Row E 5 0 8 3
  scale₅ : E
  state : Fin terminal.blocks → Fin terminal.innerRank → Rq terminal.innerDegree
  rowL : Row E 5 0 8 3
  scaleL : E
  partials : Fin terminal.blocks → Rq terminal.innerDegree
  response : terminal.Source

instance {E : Type} [Finite E] : Finite (Data E) :=
  Finite.of_injective (fun x => (x.opening₀, x.row₀, x.commit₁, x.opening₁, x.row₁,
    x.commit₂, x.opening₂, x.row₂, x.commit₃, x.opening₃, x.row₃,
    x.scale₃, x.commit₄, x.opening₄, x.row₄, x.scale₄, x.commit₅, x.opening₅, x.row₅,
    x.scale₅, x.state, x.rowL, x.scaleL, x.partials, x.response))
    fun x y h => by cases x; cases y; simp_all

section Statements

variable {E Wire : Type} [Field E] [Algebra Zq E] [Degree2 E]

variable (s : Supply) (d : Wire → Data E)
  (payload : Wire → (g : Fin 1) → (root.shape g).Payload)

def claim₀ (w : Wire) : root.Claim E :=
  ⟨payload w, (d w).opening₀, fun g => (d w).row₀.segment (root.opening g),
    fun _ => 1, (d w).row₀.value⟩

def claim₁ (w : Wire) : Claim level₁.opening E :=
  ⟨(d w).commit₁, (d w).opening₁, (d w).row₁.segment level₁.opening, (d w).row₁.value⟩

def claim₂ (w : Wire) : Claim level₂.opening E :=
  ⟨(d w).commit₂, (d w).opening₂, (d w).row₂.segment level₂.opening, (d w).row₂.value⟩

def claim₃ (w : Wire) : TraceClaim trace₃.opening E :=
  (d w).row₃.trace (m := 16) rfl (d w).commit₃ (d w).opening₃ (d w).scale₃

def claim₄ (w : Wire) : TraceClaim trace₄.opening E :=
  (d w).row₄.trace (m := 16) rfl (d w).commit₄ (d w).opening₄ (d w).scale₄

def claim₅ (w : Wire) : TraceClaim trace₅.opening E :=
  (d w).row₅.trace (m := 16) rfl (d w).commit₅ (d w).opening₅ (d w).scale₅

def finalStatement (w : Wire) : TerminalStatement terminal E :=
  let r := (d w).rowL
  TerminalStatement.ofPoint (m := 16) rfl (Key.ofSetup s terminal).inner (d w).state
    (List.ofFn r.block) (List.ofFn r.position) (List.ofFn r.pack) (d w).scaleL r.value

end Statements

section Levels
variable {E Wire : Type} [Field E] [Fintype E] [DecidableEq E] [Algebra Zq E] [Degree2 E]
  (s : Supply) (read : Reader Wire) (d : Wire → Data E)
  (payload : Wire → (g : Fin 1) → (root.shape g).Payload)
  (value : Wire → Fin 1 → E) (point : Wire → Fin 1 → List E)


def tier₀ :=
  liftBatch (B := root) (fun _ => Replay.basis20 E) (keys s) (Batch.OpenKey.ofSetup s root)
    (claim₀ d payload) 23 (by decide) 8 22 (by decide) 4 (by decide) index₀
    (fun _ => Replay.CodeSlot.open (E := E) Key20.open64 Key20.open64_fits) read (fun _ => 51) 71

def tier₁ :=
  liftFold (fold := level₁.fold) (Replay.basis20 E) (Key.ofSetup s level₁.shape)
    (OpeningKey.ofSetup s level₁.opening) (claim₁ d) 21 (by decide) 22 (by decide) 4 (by decide)
    index₁ (Replay.CodeSlot.open (E := E) Key20.open128 Key20.open128_fits) read 31 123

def tier₂ :=
  Tier.tensored (liftFold (fold := level₂.fold) (Replay.basis20 E) (Key.ofSetup s level₂.shape)
    (OpeningKey.ofSetup s level₂.opening) (claim₂ d) 20 (by decide) 22 (by decide) 4 (by decide)
    index₂ (Replay.CodeSlot.open (E := E) Key20.open64 Key20.open64_fits) read 51 171) 19

def tier₃ :=
  Tier.tensored (committedTraceSq (fold := trace₃.fold) (Key.ofSetup s trace₃.shape)
    (OpeningKey.ofSetup s trace₃.opening) (claim₃ d) 18 (by decide) 5 (by decide) index₃
    (Replay.CodeSlot.kept64 (E := E)) read 53 norm₃.operator norm₃.limit 237) 17

def tier₄ :=
  Tier.tensored (committedTraceSq (fold := trace₄.fold) (Key.ofSetup s trace₄.shape)
    (OpeningKey.ofSetup s trace₄.opening) (claim₄ d) 17 (by decide) 4 (by decide) index₄
    (Replay.CodeSlot.kept64 (E := E)) read 53 norm₄.operator norm₄.limit 318) 16

def tier₅ :=
  Tier.tensored (committedTraceSq (fold := trace₅.fold) (Key.ofSetup s trace₅.shape)
    (OpeningKey.ofSetup s trace₅.opening) (claim₅ d) 17 (by decide) 4 (by decide) index₅
    (Replay.CodeSlot.kept64 (E := E)) read 53 norm₅.operator norm₅.limit 412) 16

def last : Terminal terminal E Wire Coord (Replay.CodeSlot E) 507
    (.euclidean normTerminal.operator normTerminal.limit) where
  matrix := (Key.ofSetup s terminal).inner
  read p := finalStatement s d (p.wire 506)
  partials p := (d (p.wire 506)).partials
  response w := (d w).response
  nonce := read.nonce
  block := indexL
  decode := Replay.CodeSlot.kept64
  weight := 53
  bound := 0
  start := 506

theorem stages :
    (tier₀ s read d payload).finish = 123 ∧ (tier₁ s read d).finish = 171 ∧
    (tier₂ s read d).finish = 237 ∧ (tier₃ s read d).finish = 318 ∧
    (tier₄ s read d).finish = 412 ∧ (tier₅ s read d).finish = 506 ∧
    (last s read d).start + 1 = 507 :=
  ⟨rfl, rfl, rfl, rfl, rfl, rfl, rfl⟩

#audit_axioms ProtogaLattice.Akita.W22.stages
end Levels
end
end ProtogaLattice.Akita.W22
