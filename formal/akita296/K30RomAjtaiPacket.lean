import K30RomAjtaiLayer
import K30RomAjtaiRelation

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 900000
set_option synthInstance.maxSize 512

namespace ProtogaLattice.Akita.K30.Change.Rom.Ajtai

open Exec Exec.IVC Exec.Compress Math Relations Compression Compression.Verifier
open NightstreamFPrime.Spec.Compression.Akita
open scoped Matrix BigOperators
attribute [local instance] Circuit.fact_nonSquare_v1 fieldAlgebra K30.quadratic
attribute [local instance low] Classical.propDecidable
open NightstreamFPrime.Spec.Compression.Akita.Extract (Reader Address)
open NightstreamFPrime.Spec.RandomOracle (OracleComp)
open K30Schedule (Registered)
attribute [local irreducible] layout

noncomputable section

abbrev row : Registered := .v29w29
abbrev Data := Readers.Message row E
abbrev Word (M : Type) := Joint.Envelope Main Data M
abbrev Proof (M : Type) := Joint.TerminalProof Main (Data × M)
abbrev Key (M : Type) := Address (Word M) maxStages
abbrev Reply := Packet.Word E
abbrev Oracle (M : Type) := Key M → Reply
abbrev Random (M : Type) := Packet.Coins (Word M) E maxStages retries
abbrev Prover (M : Type) := Packet.Prover (Word M) E maxStages

variable {M : Type}

instance [Finite M] : Finite (Word M) := by
  let _ : Fintype Fresh.R := Fintype.ofEquiv (Fin 64 → Fresh.F) (Nega.cf Fresh.F 64).toEquiv.symm
  exact Finite.of_injective (fun x => (x.state, x.opening, x.body))
    fun x y h => by cases x; cases y; simp_all

instance [Nonempty M] : Nonempty (Word M) :=
  ⟨⟨(0,0), Readers.Message.zero row, Classical.choice inferInstance⟩⟩

def stream (x : Proof M) (k : ℕ) : Word M :=
  let i : Fin 2049 := if h : k < 2049 then ⟨k,h⟩ else 0
  ⟨x.state, (x.data i).1, (x.data i).2⟩

variable (A : Fresh.Key) (parse : Reader M)

def track : Track row.root (Word M) Coord (Replay.CodeSlot E) E Middle maxStages where
  layer := layer A Joint.Envelope.state
  read := {
    message := fun T _ w n => parse.message T w.body n
    nonce := fun w => parse.nonce w.body
  }
  bound p g := (p.wire (if g = 2 then 1 else 0)).opening.commit g

theorem start : (track A parse).root = 57 := by rw [Track.root_eq]; rfl

theorem sized : (track A parse).Sized where
  sound := sound A _
  early p g ne := by simp only [track, ne, ite_false, Extract.Prefix.wire_take le_rfl]
  fits := (start A parse).le.trans (by decide)

variable (s : Supply)

def packet : Packet row E (Word M) Middle maxStages where
  track := track A parse
  tower := Readers.tower row s 57 (track A parse).read Joint.Envelope.opening
  sized := sized A parse
  padded := padded A
  length := (start A parse).le.trans (by decide)
  room := (Nat.add_le_add (start A parse).le (stages_le row)).trans (by decide)

theorem pinned : Readers.registered row s (track A parse).root (packet A parse s).tower =
    (packet A parse s).tower := by
  rw [start]
  exact Readers.pinned _ _ _ _ _

theorem submitted (w : Word M) :
    let root := (packet A parse s).root s
    root.commit w = w.opening.commit ∧
      root.value w = (fun g => (w.opening.row g).value) ∧
      root.place w = fun g => (w.opening.row g).coords := by
  let p := packet A parse s
  exact Readers.submitted row s p.track.root p.track.read Joint.Envelope.opening p.room w

theorem stage_times (p : Path E (Word M) maxStages) :
    let t := (track A parse).bound p
    t 0 = (p.wire 0).opening.commit 0 ∧ t 1 = (p.wire 0).opening.commit 1 ∧
      t 2 = (p.wire 1).opening.commit 2 := ⟨rfl, rfl, rfl⟩

end
end ProtogaLattice.Akita.K30.Change.Rom.Ajtai

#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.row
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Data
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Word
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Proof
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Key
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Reply
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Oracle
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Random
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Prover
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.stream
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.track
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.start
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.sized
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.packet
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.pinned
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.submitted
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.stage_times
