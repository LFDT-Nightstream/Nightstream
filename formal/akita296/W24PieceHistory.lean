import W24PieceHistoryBase
import ProtogaLattice.Proofs.Compression.Fresh.Direct.CompactRegistered

set_option autoImplicit false

namespace ProtogaLattice.Akita.Fresh24.Pieces

open ProtogaLattice.Exec ProtogaLattice.Exec.IVC.HeterogeneousCreate
open ProtogaLattice.Exec.IVC.HeterogeneousFresh ProtogaLattice.Exec.Memory
open ProtogaLattice.Protocols.Memory (twoPieces_validRun)
open Fin.CommRing
open scoped Matrix

attribute [local instance] Circuit.fact_nonSquare_v1

noncomputable section

variable (C : Create) (m : C.Checked)

def starts : Fin 5 → Digest :=
  ![m.coord.start, m.midpoint0, m.utxo.start, m.midpoint1, m.interleaving.start]

def ends : Fin 5 → Digest :=
  ![m.midpoint0, m.coord.final, m.midpoint1, m.utxo.final, m.interleaving.final]

abbrev Witnesses := (c : Fin 5) → (Fin (4 + (C.runFor c).block.k) → F)

abbrev coord := C.coord.memoryData C.seed m.coord
abbrev utxo := C.utxo.memoryData C.seed m.utxo
abbrev interleaving := C.interleaving.memoryData C.seed m.interleaving

def Valid (ws : Witnesses C) : Prop :=
  ∀ c, (C.runFor c).block.valid (starts C m c) (ws c) ∧
    (C.runFor c).block.step (starts C m c) (ws c) = ends C m c

def Runs (ws : Witnesses C) : Prop :=
  Valid C m ws ∧
  (C.coord.read (ws 0)).output = (C.coord.read (ws 1)).input ∧
  (C.utxo.read (ws 2)).output = (C.utxo.read (ws 3)).input ∧
  Execution (coord C m) [ws 0, ws 1] ∧ Execution (utxo C m) [ws 2, ws 3] ∧
  Execution (interleaving C m) [ws 4]

abbrev RunReport {cols : ℕ} (R : Run cols) :=
  Report Digest (Fin R.app.width → F) (Fin 42 → F)

structure Packet (I : Fin 5 → Type) where
  lane : (c : Fin 5) → Option (I c × I c)
  coordinator : RunReport C.coord
  utxo : RunReport C.utxo
  interleaving : RunReport C.interleaving

variable {I : Fin 5 → Type}

abbrev Evidence (I : Fin 5 → Type) :=
  (c : Fin 5) → (Fin (4 + (C.runFor c).block.k) → F) ⊕ (I c × I c)

def reports (e : Evidence C I) : Packet C I where
  lane c := (e c).getRight?
  coordinator := match e 0, e 1 with
    | .inl a, .inl b => report (coord C m) [a, b]
    | _, _ => ⟨[], [], []⟩
  utxo := match e 2, e 3 with
    | .inl a, .inl b => report (utxo C m) [a, b]
    | _, _ => ⟨[], [], []⟩
  interleaving := match e 4 with
    | .inl a => report (interleaving C m) [a]
    | _ => ⟨[], [], []⟩

def Recovered (e : Evidence C I) : Prop :=
  ∃ ws : Witnesses C, (∀ c, e c = .inl (ws c)) ∧ Runs C m ws

def LaneHit (hash : (c : Fin 5) → I c → Digest) (pkt : Packet C I) : Prop :=
  ∃ c x y, pkt.lane c = some (x, y) ∧ x ≠ y ∧ hash c x = hash c y

def MemoryHits (pkt : Packet C I) : Prop :=
  MemoryHit (coord C m) pkt.coordinator ∨ MemoryHit (utxo C m) pkt.utxo ∨
    MemoryHit (interleaving C m) pkt.interleaving

def StateWin (pkt : Packet C I) : Prop :=
  StateHit (coord C m) pkt.coordinator ∨ StateHit (utxo C m) pkt.utxo ∨
    StateHit (interleaving C m) pkt.interleaving

def ChainWin (pkt : Packet C I) : Prop :=
  ChainHit (coord C m) pkt.coordinator ∨ ChainHit (utxo C m) pkt.utxo ∨
    ChainHit (interleaving C m) pkt.interleaving

def RoundWin (pkt : Packet C I) : Prop :=
  RoundHit (coord C m) pkt.coordinator ∨ RoundHit (utxo C m) pkt.utxo ∨
    RoundHit (interleaving C m) pkt.interleaving

theorem memoryHits_iff (pkt : Packet C I) :
    MemoryHits C m pkt ↔ StateWin C m pkt ∨ ChainWin C m pkt ∨ RoundWin C m pkt := by
  unfold MemoryHits MemoryHit StateWin ChainWin RoundWin
  apply Iff.of_eq
  ac_rfl

theorem runs_or_hit (ws : Witnesses C) (valid : Valid C m ws) :
    Runs C m ws ∨ MemoryHits C m (reports C m (I := I) (fun c => .inl (ws c))) := by
  obtain ⟨a, a'⟩ := twoPieces_validRun (coord C m).scheme m.coord.start m.midpoint0 m.coord.final
    (ws 0) (ws 1) (valid 0).1 (valid 0).2 (valid 1).1 (valid 1).2
  obtain ⟨b, b'⟩ := twoPieces_validRun (utxo C m).scheme m.utxo.start m.midpoint1 m.utxo.final
    (ws 2) (ws 3) (valid 2).1 (valid 2).2 (valid 3).1 (valid 3).2
  rcases execution_or_hit (coord C m) [ws 0, ws 1] m.coord.checks a a' with left | hit
  · rcases execution_or_hit (utxo C m) [ws 2, ws 3] m.utxo.checks b b' with right | hit
    · rcases execution_or_hit (interleaving C m) [ws 4] m.interleaving.checks
        ⟨(valid 4).1, trivial⟩ (valid 4).2 with last | hit
      · exact .inl ⟨valid, left.2.2.1.2.1.symm, right.2.2.1.2.1.symm, left, right, last⟩
      · exact .inr (.inr (.inr hit))
    · exact .inr (.inr (.inl hit))
  · exact .inr (.inl hit)

theorem recover_or_hit (hash : (c : Fin 5) → I c → Digest) (e : Evidence C I)
    (valid : ∀ c, match e c with
      | .inl a => (C.runFor c).block.valid (starts C m c) a ∧
          (C.runFor c).block.step (starts C m c) a = ends C m c
      | .inr (x, y) => x ≠ y ∧ hash c x = hash c y) :
    Recovered C m e ∨ LaneHit C hash (reports C m e) ∨ MemoryHits C m (reports C m e) := by
  by_cases h : ∃ c x y, e c = .inr (x, y)
  · obtain ⟨c, x, y, eq⟩ := h
    have win := valid c
    rw [eq] at win
    exact .inr (.inl ⟨c, x, y, congrArg Sum.getRight? eq, win⟩)
  · have left (c : Fin 5) : ∃ a, e c = .inl a := by
      rcases eq : e c with a | ⟨x,y⟩
      · exact ⟨a, rfl⟩
      · exact (h ⟨c, x, y, eq⟩).elim
    choose ws eq using left
    have ok : Valid C m ws := by
      intro c
      have win := valid c
      rw [eq] at win
      exact win
    rcases runs_or_hit C m (I := I) ws ok with runs | hit
    · exact .inl ⟨ws, eq, runs⟩
    · rw [funext eq]
      exact .inr (.inr hit)

abbrev Inputs (c : Fin 5) := Protocols.IVC.HashInput (C.lanes c).types
abbrev History (e : Evidence C (Inputs C)) := Recovered C m e

def Hit (e : Evidence C (Inputs C)) : Prop :=
  LaneHit C (fun c => (C.lanes c).scheme.hash) (reports C m e) ∨ MemoryHits C m (reports C m e)

theorem history_or_hit (e : (c : Fin 5) → OneStepEvidence (C.lanes c).types)
    (valid : ∀ c, evidenceValid (C.lanes c).scheme (starts C m c) (ends C m c) (e c)) :
    History C m e ∨ Hit C m e := by
  refine recover_or_hit C m (I := Inputs C) (fun c => (C.lanes c).scheme.hash) e ?_
  intro c
  have win := valid c
  rcases eq : e c with a | ⟨x, y⟩ <;> rw [eq] at win <;> exact win

namespace V2

open ProtogaLattice.Exec.IVC.CompactLane

def lanes (c : Fin 5) :=
  let R := C.runFor c
  Circuit.CompactLane.assembled (Circuit.CompactLane.base R.colFits C.seed R.block R.spans) R.colFits

abbrev Inputs (c : Fin 5) := Protocols.IVC.HashInput (compactTypes (lanes C c))
abbrev History (e : Evidence C (Inputs C)) := Recovered C m e

def Hit (e : Evidence C (Inputs C)) : Prop :=
  LaneHit C (fun c => (compactScheme (lanes C c)).hash) (reports C m e) ∨
  MemoryHits C m (reports C m e)

theorem history_or_hit (e : (c : Fin 5) → OneStepEvidence (compactTypes (lanes C c)))
    (valid : ∀ c, evidenceValid (compactScheme (lanes C c)) (starts C m c) (ends C m c) (e c)) :
    History C m e ∨ Hit C m e := by
  refine recover_or_hit C m (I := Inputs C) (fun c => (compactScheme (lanes C c)).hash) e ?_
  intro c
  have win := valid c
  rcases eq : e c with a | ⟨x, y⟩ <;> rw [eq] at win <;> exact win

theorem validRuns (ws : Witnesses C) (h : Runs C m ws) :
    let a := compactScheme (lanes C 0)
    let b := compactScheme (lanes C 2)
    let z := compactScheme (lanes C 4)
    (a.ValidRun m.coord.start [ws 0, ws 1] ∧ [ws 0, ws 1].foldl a.step m.coord.start = m.coord.final) ∧
    (b.ValidRun m.utxo.start [ws 2, ws 3] ∧ [ws 2, ws 3].foldl b.step m.utxo.start = m.utxo.final) ∧
    (z.ValidRun m.interleaving.start [ws 4] ∧ z.step m.interleaving.start (ws 4) = m.interleaving.final) :=
  ⟨twoPieces_validRun (compactScheme (lanes C 0)) m.coord.start m.midpoint0 m.coord.final
     (ws 0) (ws 1) (h.1 0).1 (h.1 0).2 (h.1 1).1 (h.1 1).2,
   twoPieces_validRun (compactScheme (lanes C 2)) m.utxo.start m.midpoint1 m.utxo.final
     (ws 2) (ws 3) (h.1 2).1 (h.1 2).2 (h.1 3).1 (h.1 3).2,
   ⟨(h.1 4).1, trivial⟩, (h.1 4).2⟩

end V2

#audit_axioms ProtogaLattice.Akita.Fresh24.Pieces.memoryHits_iff
#audit_axioms ProtogaLattice.Akita.Fresh24.Pieces.V2.validRuns
#audit_axioms ProtogaLattice.Akita.Fresh24.Pieces.runs_or_hit
#audit_axioms ProtogaLattice.Akita.Fresh24.Pieces.recover_or_hit
#audit_axioms ProtogaLattice.Akita.Fresh24.Pieces.history_or_hit
#audit_axioms ProtogaLattice.Akita.Fresh24.Pieces.V2.history_or_hit

end
end ProtogaLattice.Akita.Fresh24.Pieces
