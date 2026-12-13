import W24LinkData

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 1400000

namespace ProtogaLattice.Akita.Fresh24.W24Link

open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Extract
open NightstreamFPrime.Spec.Checkpoint

noncomputable section

variable {E Wire : Type} {a b c f : ℕ}

def Row.coords (x : Row E a b c f) : List E :=
  List.ofFn x.pack ++ (List.ofFn x.tail ++ (List.ofFn x.position ++ List.ofFn x.block))

def Row.result (x : Row E a b c f) := (x.coords, x.value)
def Row.tensor (x : Row E a 0 c f) (scale : E) :=
  (List.ofFn x.pack ++ (List.ofFn x.position ++ List.ofFn x.block), scale, x.value)

section Statements

variable [Field E] [Algebra Zq E] [Degree2 E]

def Row.segment {S : Shape} (x : Row E a b c f) (O : OpeningShape S) : Point O E :=
  Point.ofSegments O (List.ofFn x.block) (List.ofFn x.position) (List.ofFn x.pack) (List.ofFn x.tail)

def Row.trace {S : Shape} {O : OpeningShape S} {m : ℕ}
    (x : Row E a 0 c f) (q : 4 * m = S.innerDegree) (p : S.Payload) (op : O.Payload)
    (scale : E) : TraceClaim O E :=
  TraceClaim.ofPoint q p op (List.ofFn x.block) (List.ofFn x.position) (List.ofFn x.pack) scale x.value

variable (s : Supply) (d : Wire → Data E)
  (payload : Wire → (g : Fin 1) → (root.shape g).Payload)

def claim₀ (w : Wire) : root.Claim E :=
  ⟨payload w, (d w).opening₀, fun g => (d w).row₀.segment (root.opening g),
    fun _ => 1, (d w).row₀.value⟩

def commits (w : Wire) (g : Fin 2) : (offload.shape g).Payload :=
  Fin.cases (motive := fun i : Fin 2 => (offload.shape i).Payload) (reg s).1
    (Fin.cases (motive := fun i : Fin 1 => (offload.shape i.succ).Payload)
      (d w).commit₁ (fun i => i.elim0)) g

def values (w : Wire) := ![(d w).prefixRow.value, (d w).witnessRow.value]
def places (w : Wire) := ![(d w).prefixRow.coords, (d w).witnessRow.coords]

def claim₁ (w : Wire) : offload.Claim E :=
  ⟨commits s d w, (d w).opening₁, fun g =>
    if g = 0 then (d w).prefixRow.segment (offload.opening g)
    else (d w).witnessRow.segment (offload.opening g),
    (d w).weight, ∑ i, (d w).weight i * values d w i⟩

def claim₂ (w : Wire) : Claim packing.opening E :=
  ⟨(d w).commit₂, (d w).opening₂, (d w).row₂.segment packing.opening, (d w).row₂.value⟩

def claim₃ (w : Wire) : TraceClaim trace₃.opening E :=
  (d w).row₃.trace (m := 32) rfl (d w).commit₃ (d w).opening₃ (d w).scale₃

def claim₄ (w : Wire) : TraceClaim trace₄.opening E :=
  (d w).row₄.trace (m := 32) rfl (d w).commit₄ (d w).opening₄ (d w).scale₄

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


private theorem cells : root.cells ≤ 2 ^ 24 := by decide
private theorem room : root.quotientRoom 22 ≤ 2 ^ 24 := by decide
private theorem rows : root.rowCount + 1 ≤ 2 ^ 4 := by decide

def scanFor (st : root.Statement E) (h : st.over s = st) (challenge : root.Challenge) :
    SetupScan (Batch.liftedReduction (B := root) (fun _ => Replay.basis20 E) st
      challenge 24 cells 8 22 room 4 rows) 20 (flat s) := by
  have eq : (fun p : Fin (2 ^ 20) => flat s p) = s :=
    funext fun p => dite_eq_left p.isLt
  have matchesSetup : st.over (fun p : Fin (2 ^ 20) => flat s p) = st := by rw [eq, h]
  rw [← matchesSetup]
  exact Batch.codeScan (B := root) (fun _ => Replay.basis20 E) st challenge
    24 cells 8 22 room 4 rows 20 (flat s) 7 (by decide) (by decide)

def scan (w : Wire) :=
  scanFor s ((claim₀ d payload w).statement (keys s) (Batch.OpenKey.ofSetup s root)) rfl

def tier₀ :=
  offBatch (B := root) (fun _ => Replay.basis20 E) (keys s) (Batch.OpenKey.ofSetup s root) (claim₀ d payload)
    24 cells 8 22 room 4 rows index₀
    (fun _ => Replay.CodeSlot.open (E := E) Key20.open128 Key20.open128_fits)
    read (fun _ => 31) 75 20 (flat s) (scan s d payload)

def tier₁ :=
  Tier.pinned (liftBatch (fun _ => Replay.basis20 E) (keys₁ s) (Batch.OpenKey.ofSetup s offload)
    (claim₁ s d) 22 (by decide) 16 16 (by decide) 5 (by decide) index₁
    (fun _ => Replay.CodeSlot.open (E := E) Key20.open128 Key20.open128_fits)
    read (fun _ => 31) 150) (Batch.Pinned 0 (reg s).1 (flat s))
      (fun ω _ => Batch.pinBreak (keys₁ s) (Batch.OpenKey.ofSetup s offload) _ 0 (reg s).2 ω)

def tier₂ :=
  Tier.tensored (liftFold (fold := packing.fold) (Replay.basis20 E) (Key.ofSetup s packing.shape)
    (OpeningKey.ofSetup s packing.opening) (claim₂ d) 20 (by decide) 16 (by decide) 4 (by decide)
    index₂ (Replay.CodeSlot.open (E := E) Key20.open64 Key20.open64_fits) read 51 223) 19

def tier₃ :=
  Tier.tensored (committedTraceSq (fold := trace₃.fold) (Key.ofSetup s trace₃.shape)
    (OpeningKey.ofSetup s trace₃.opening) (claim₃ d) 19 (by decide) 4 (by decide) index₃
    (Replay.CodeSlot.kept128 (E := E)) read 31 norm₃.operator norm₃.limit 310) 18

def tier₄ :=
  Tier.tensored (committedTrace (fold := trace₄.fold) (Key.ofSetup s trace₄.shape)
    (OpeningKey.ofSetup s trace₄.opening) (claim₄ d) 18 (by decide) 3 (by decide) index₄
    (Replay.CodeSlot.open (E := E) Key20.open128 Key20.open128_fits) read 31 395) 17

def tier₅ :=
  Tier.tensored (committedTraceSq (fold := trace₅.fold) (Key.ofSetup s trace₅.shape)
    (OpeningKey.ofSetup s trace₅.opening) (claim₅ d) 17 (by decide) 4 (by decide) index₅
    (Replay.CodeSlot.kept64 (E := E)) read 53 norm₅.operator norm₅.limit 473) 16

def last : Terminal terminal E Wire Coord (Replay.CodeSlot E) 568
    (.euclidean normTerminal.operator normTerminal.limit) where
  matrix := (Key.ofSetup s terminal).inner
  read p := finalStatement s d (p.wire 567)
  partials p := (d (p.wire 567)).partials
  response w := (d w).response
  nonce := read.nonce
  block := indexL
  decode := Replay.CodeSlot.kept64
  weight := 53
  bound := 0
  start := 567

theorem stages :
    (tier₀ s read d payload).finish = 149 ∧ (tier₁ s read d).finish = 223 ∧
    (tier₂ s read d).finish = 310 ∧ (tier₃ s read d).finish = 395 ∧
    (tier₄ s read d).finish = 473 ∧ (tier₅ s read d).finish = 567 ∧
    (last s read d).start + 1 = 568 :=
  ⟨rfl, rfl, rfl, rfl, rfl, rfl, rfl⟩

#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.stages
#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.scan
end Levels
end
end ProtogaLattice.Akita.Fresh24.W24Link
