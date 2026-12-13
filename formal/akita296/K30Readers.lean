import K30OpeningAll
import W24LinkLevels

set_option autoImplicit false
set_option maxRecDepth 16384
set_option maxHeartbeats 3000000

namespace ProtogaLattice.Akita.K30.Readers

open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Extract
open K30Schedule (Registered)
open Fresh24.W24Link (Row)
open scoped BigOperators

noncomputable section

abbrev Packed (E : Type) {S : Shape} (O : OpeningShape S) :=
  Row E (Nat.log 2 O.stride) (Nat.log 2 O.carrierDegree)
    (Nat.log 2 S.blockLength) (Nat.clog 2 S.blocks)

abbrev Tensor (E : Type) (S : Shape) :=
  Row E (Nat.log 2 (S.innerDegree / 2)) 0 (Nat.log 2 S.blockLength) (Nat.clog 2 S.blocks)

def level (r : Registered) (i : Fin 5) : Key20.Level :=
  ((view r).levels.get ⟨i, by
    have length : (view r).levels.length = 5 := by cases r <;> rfl
    exact length.symm ▸ i.isLt⟩).data

def traceFrom : Registered → ℕ
  | .v27 | .v28 => 4
  | .v29w28 | .v29w29 | .v30w29 => 3
  | .v30w30 => 2

structure Fold (E : Type) (l : Key20.Level) (trace : Bool) where
  payload : l.shape.Payload
  opening : l.opening.Payload
  row : cond trace (Tensor E l.shape × E) (Packed E l.opening)

structure Message (r : Registered) (E : Type) where
  commit : (g : Fin 3) → (r.root.shape g).Payload
  opening : r.root.Payload
  row : (g : Fin 3) → Packed E (r.root.opening g)
  weight : Fin 3 → E
  commit₁ : (r.level₁.shape 1).Payload
  opening₁ : r.level₁.Payload
  row₁ : (g : Fin 2) → Packed E (r.level₁.opening g)
  weight₁ : Fin 2 → E
  fold : (i : Fin 5) → Fold E (level r i) (decide (traceFrom r ≤ i.val + 2))
  state : Fin Key30.terminal.blocks → Fin Key30.terminal.innerRank → Rq Key30.terminal.innerDegree
  last : Tensor E Key30.terminal
  scale : E
  partials : Fin Key30.terminal.blocks → Rq Key30.terminal.innerDegree
  response : Key30.terminal.Source

instance Fold.finite {E : Type} [Finite E] {l : Key20.Level} {trace : Bool} :
    Finite (Fold E l trace) := by
  have : Finite (cond trace (Tensor E l.shape × E) (Packed E l.opening)) := by
    cases trace <;> simp only [Bool.cond_true, Bool.cond_false] <;> infer_instance
  exact Finite.of_injective (fun f => (f.payload, f.opening, f.row))
    fun a b h => by cases a; cases b; simp_all

instance Message.finite {E : Type} [Finite E] {r : Registered} : Finite (Message r E) :=
  Finite.of_injective (fun m => (m.commit, m.opening, m.row, m.weight, m.commit₁, m.opening₁,
    m.row₁, m.weight₁, m.fold, m.state, m.last, m.scale, m.partials, m.response))
    fun a b h => by cases a; cases b; simp_all

private def emptyPayload (d n : ℕ) : (chain : Option ChainShape) → Payload d n chain
  | none => (0 : Fin n → Rq d)
  | some c => (0 : Fin c.secondRank → Rq c.secondDegree)

private def blank {E : Type} [Zero E] {a b c d : ℕ} : Row E a b c d :=
  ⟨0, 0, 0, 0, 0⟩

def Fold.zero {E : Type} [Zero E] (l : Key20.Level) (trace : Bool) : Fold E l trace :=
  ⟨emptyPayload _ _ _, emptyPayload _ _ _, by
    cases trace
    · exact blank
    · exact (blank, 0)⟩

def Message.zero {E : Type} [Zero E] (r : Registered) : Message r E where
  commit _ := emptyPayload _ _ _
  opening := emptyPayload _ _ _
  row _ := blank
  weight := 0
  commit₁ := emptyPayload _ _ _
  opening₁ := emptyPayload _ _ _
  row₁ _ := blank
  weight₁ := 0
  fold _ := Fold.zero _ _
  state := 0
  last := blank
  scale := 0
  partials := 0
  response := 0

variable {E Wire : Type} [Field E] [Algebra Zq E] [Degree2 E] {r : Registered}

def Fold.claim {l : Key20.Level} {trace : Bool}
    (quarter : 4 * (l.shape.innerDegree / 4) = l.shape.innerDegree)
    (f : Fold E l trace) : cond trace (TraceClaim l.opening E) (Claim l.opening E) := by
  cases trace with
  | false =>
    let p : Packed E l.opening := f.row
    exact (⟨f.payload, f.opening, p.segment l.opening, p.value⟩ : Claim l.opening E)
  | true =>
    let p : Tensor E l.shape × E := f.row
    exact p.1.trace quarter f.payload f.opening p.2

theorem quarters (row : Registered) (i : Fin 5) :
    4 * ((level row i).shape.innerDegree / 4) = (level row i).shape.innerDegree := by
  cases row <;> fin_cases i <;> decide

def Message.rootClaim (m : Message r E) : r.root.Claim E :=
  ⟨m.commit, m.opening, fun g => (m.row g).segment (r.root.opening g),
    m.weight, ∑ g, m.weight g * (m.row g).value⟩

def Message.commits (reg : (r.level₁.shape 0).Payload) (m : Message r E) :
    (g : Fin 2) → (r.level₁.shape g).Payload :=
  Fin.cases reg (Fin.cases m.commit₁ fun i => i.elim0)

def Message.offloadClaim (reg : (r.level₁.shape 0).Payload) (m : Message r E) : r.level₁.Claim E :=
  ⟨m.commits reg, m.opening₁, fun g => (m.row₁ g).segment (r.level₁.opening g),
    m.weight₁, ∑ g, m.weight₁ g * (m.row₁ g).value⟩

def Message.terminalStatement {n : ℕ} (s : Fin n → Zq) (m : Message r E) :
    TerminalStatement Key30.terminal E :=
  TerminalStatement.ofPoint (m := 16) rfl (Key.ofSetup s Key30.terminal).inner m.state
    (List.ofFn m.last.block) (List.ofFn m.last.position) (List.ofFn m.last.pack) m.scale m.last.value

variable [Fintype E] [DecidableEq E] {total : ℕ}

/-- Akita Figures 4 and 7. The reader supplies the wire data. The row and
public setup determine all matrix views, quadratic bases, positions and
the reference commitment at the setup fold. -/
def tower (row : Registered) (s : Supply) (start : ℕ) (read : Reader Wire)
    (data : Wire → Message row E) : Tower row E Wire total := by
  let u := supply row s
  let flat : Table := fun i => if h : i < 2 ^ row.setupVars then u ⟨i, h⟩ else 0
  let reg := commit (Key.ofSetup u (row.level₁.shape 0)) flat
  let last := start + (stages row - 1)
  let term : Terminal Key30.terminal E Wire Coord (Replay.CodeSlot E) total
      (.euclidean Key30.normTerminal.operator Key30.normTerminal.limit) :=
    { matrix := (Key.ofSetup u Key30.terminal).inner
      read := fun p => (data (p.wire last)).terminalStatement u
      partials := fun p => (data (p.wire last)).partials
      response := fun w => (data w).response
      nonce := read.nonce
      block := Fin.castLEEmb (by decide)
      decode := Replay.CodeSlot.kept64
      weight := 53
      bound := 0
      start := last }
  let keyAt := fun i => Key.ofSetup u (level row i).shape
  let openAt := fun i => OpeningKey.ofSetup u (level row i).opening
  let claimAt := fun i w => ((data w).fold i).claim (quarters row i)
  let commitAt := fun i w => ((data w).fold i).payload
  let indexAt := fun i : Fin 5 => (Fin.castLEEmb
    (show (level row i).shape.blocks ≤ 2048 by cases row <;> fin_cases i <;> decide))
  cases row
  all_goals
    unfold Tower
    refine' {
      β := fun _ => Replay.basis20 E
      key := fun _ => Key.ofSetup u _
      openKey := Batch.OpenKey.ofSetup u _
      claim := fun w => (data w).rootClaim
      block := coordinates _ (by rw [Fin.sum_univ_succ, Fin.sum_univ_two]; decide)
      flat := flat
      β₁ := fun _ => Replay.basis20 E
      key₁ := fun _ => Key.ofSetup u _
      openKey₁ := Batch.OpenKey.ofSetup u _
      claim₁ := fun w => (data w).offloadClaim reg.1
      block₁ := coordinates _ (by rw [Fin.sum_univ_two]; decide)
      registry := reg.1
      reference := reg.2
      key₂ := keyAt 0
      openKey₂ := openAt 0
      claim₂ := claimAt 0
      block₂ := indexAt 0
      key₃ := keyAt 1
      openKey₃ := openAt 1
      claim₃ := claimAt 1
      block₃ := indexAt 1
      key₄ := keyAt 2
      openKey₄ := openAt 2
      claim₄ := claimAt 2
      block₄ := indexAt 2
      key₅ := keyAt 3
      openKey₅ := openAt 3
      claim₅ := claimAt 3
      block₅ := indexAt 3
      key₆ := keyAt 4
      openKey₆ := openAt 4
      claim₆ := claimAt 4
      block₆ := indexAt 4
      terminal := term
      commit := fun w => (data w).commit
      value := fun w g => ((data w).row g).value
      place := fun w g => ((data w).row g).coords
      commits := fun w => (data w).commits reg.1
      values := fun w g => ((data w).row₁ g).value
      places := fun w g => ((data w).row₁ g).coords
      commit₁ := fun w => (data w).commit₁
      commit₂ := commitAt 0
      commit₃ := commitAt 1
      commit₄ := commitAt 2
      commit₅ := commitAt 3
      commit₆ := commitAt 4
      stateOf := fun w => (data w).state
      .. }
  all_goals exact Replay.basis20 E

def registered (row : Registered) (s : Supply) (start : ℕ) :
    Tower row E Wire total → Tower row E Wire total := by
  cases row
  · exact fun t => V27.pin (supply .v27 s) (V27.indexed t start)
  · exact fun t => V28.pin (supply .v28 s) (V28.indexed t start)
  · exact fun t => V29W28.pin (supply .v29w28 s) (V29W28.indexed t start)
  · exact fun t => V29W29.pin (supply .v29w29 s) (V29W29.indexed t start)
  · exact fun t => V30W29.pin (supply .v30w29 s) (V30W29.indexed t start)
  · exact fun t => V30W30.pin (supply .v30w30 s) (V30W30.indexed t start)

theorem pinned (row : Registered) (s : Supply) (start : ℕ) (read : Reader Wire)
    (data : Wire → Message row E) :
    registered row s start (tower (total := total) row s start read data) =
      tower row s start read data := by
  cases row <;> rfl

theorem nonempty (row : Registered) : Nonempty (Tower row E Wire total) :=
  ⟨tower row 0 0 ⟨fun _ h _ _ => Classical.choice h, fun _ => 0⟩ (fun _ => Message.zero row)⟩

theorem submitted (row : Registered) (s : Supply) (start : ℕ) (read : Reader Wire)
    (data : Wire → Message row E) (room : start + stages row ≤ total) (w : Wire) :
    let fixed := opening row s start (tower row s start read data) read room
    fixed.commit w = (data w).commit ∧
      fixed.value w = (fun g => ((data w).row g).value) ∧
      fixed.place w = fun g => ((data w).row g).coords := by
  cases row <;> exact ⟨rfl, rfl, rfl⟩

def packedWidth {S : Shape} (O : OpeningShape S) : ℕ :=
  Nat.log 2 O.stride + (Nat.log 2 O.carrierDegree +
    (Nat.log 2 S.blockLength + Nat.clog 2 S.blocks))

def traceWidth (S : Shape) : ℕ :=
  Nat.log 2 (S.innerDegree / 2) + (Nat.log 2 S.blockLength + Nat.clog 2 S.blocks)

theorem packed_length {F : Type} {S : Shape} (O : OpeningShape S) (row : Packed F O) :
    row.coords.length = packedWidth O := by
  simp only [Fresh24.W24Link.Row.coords, List.length_append, List.length_ofFn, packedWidth]

def compact {F : Type} {a b c d n : ℕ} (width : n = a + (b + (c + d)))
    (point : Fin n → F) (value : F) : Row F a b c d :=
  let p := fun i : Fin (a + (b + (c + d))) => point (i.cast width.symm)
  let t := fun i : Fin (b + (c + d)) => p (i.natAdd a)
  let z := fun i : Fin (c + d) => t (i.natAdd b)
  ⟨fun i => p (i.castLE (Nat.le_add_right _ _)),
    fun i => t (i.castLE (Nat.le_add_right _ _)),
    fun i => z (i.castLE (Nat.le_add_right _ _)), fun i => z (i.natAdd c), value⟩

theorem compact_coords {F : Type} {a b c d n : ℕ} (width : n = a + (b + (c + d)))
    (point : Fin n → F) (value : F) :
    (compact width point value).coords = List.ofFn point := by
  subst n
  rw [List.ofFn_add (f := point), List.ofFn_add (n := b) (m := c + d),
    List.ofFn_add (n := c) (m := d)]
  rfl

theorem root_width (row : Registered) (g : Fin 3) :
    ![30, row.wVars, row.vVars] g = packedWidth (row.root.opening g) := by
  cases row <;> fin_cases g <;> decide

def Message.withRoot {F : Type} (m : Message r F)
    (payload : (g : Fin 3) → (r.root.shape g).Payload)
    (point : (g : Fin 3) → Fin (![30, r.wVars, r.vVars] g) → F) (value : Fin 3 → F) : Message r F :=
  { m with
    commit := payload
    row := fun g => compact (root_width r g) (point g) (value g) }

theorem projected (row : Registered) (s : Supply) (start : ℕ) (read : Reader Wire)
    (data : Wire → Message row E)
    (payload : Wire → (g : Fin 3) → (row.root.shape g).Payload)
    (point : Wire → (g : Fin 3) → Fin (![30, row.wVars, row.vVars] g) → E)
    (value : Wire → Fin 3 → E) (room : start + stages row ≤ total) :
    let d := fun w => (data w).withRoot (payload w) (point w) (value w)
    let fixed := opening row s start (tower row s start read d) read room
    fixed.commit = payload ∧ fixed.value = value ∧
      fixed.place = fun w g => List.ofFn (point w g) := by
  intro d fixed
  have eq := submitted row s start read d room
  refine ⟨funext fun w => (eq w).1, funext fun w => (eq w).2.1, funext fun w => ?_⟩
  exact (eq w).2.2.trans (funext fun g => compact_coords (root_width row g) (point w g) (value w g))

theorem root_length {F : Type} (m : Message r F) (g : Fin 3) :
    (m.row g).coords.length = ![30, r.wVars, r.vVars] g := by
  rw [packed_length]
  exact (root_width r g).symm

def rootVars : Registered → ℕ
  | .v30w30 => 29
  | _ => 28

def offloadVars : Registered → ℕ
  | .v29w28 | .v29w29 => 25
  | _ => 24

theorem offload_length {F : Type} (m : Message r F) (g : Fin 2) :
    (m.row₁ g).coords.length = ![r.setupVars, rootVars r] g := by
  rw [packed_length]
  cases r <;> fin_cases g <;> decide

theorem dimensions (row : Registered) (i : Fin 5) :
    let l := level row i
    let prior := Fin.cases (offloadVars row) (fun j : Fin 4 => (level row j.castSucc).vars) i
    (if traceFrom row ≤ i.val + 2 then traceWidth l.shape + 1
      else packedWidth l.opening) = prior ∧
    traceWidth Key30.terminal + 1 = (level row 4).vars := by
  cases row <;> fin_cases i <;> decide


end
end ProtogaLattice.Akita.K30.Readers

#audit_axioms ProtogaLattice.Akita.K30.Readers.Fold.finite
#audit_axioms ProtogaLattice.Akita.K30.Readers.Message.finite
#audit_axioms ProtogaLattice.Akita.K30.Readers.Message.zero
#audit_axioms ProtogaLattice.Akita.K30.Readers.quarters
#audit_axioms ProtogaLattice.Akita.K30.Readers.tower
#audit_axioms ProtogaLattice.Akita.K30.Readers.pinned
#audit_axioms ProtogaLattice.Akita.K30.Readers.nonempty
#audit_axioms ProtogaLattice.Akita.K30.Readers.submitted
#audit_axioms ProtogaLattice.Akita.K30.Readers.packed_length
#audit_axioms ProtogaLattice.Akita.K30.Readers.root_length
#audit_axioms ProtogaLattice.Akita.K30.Readers.offload_length
#audit_axioms ProtogaLattice.Akita.K30.Readers.dimensions
#audit_axioms ProtogaLattice.Akita.K30.Readers.root_width
#audit_axioms ProtogaLattice.Akita.K30.Readers.projected
#audit_axioms ProtogaLattice.Akita.K30.Readers.compact_coords
