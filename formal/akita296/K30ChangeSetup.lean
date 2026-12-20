import K30ChangePrefixRun

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 500000
set_option synthInstance.maxSize 512

namespace ProtogaLattice.Akita.K30.Change.Wire.SetupRows

open Exec Exec.IVC Exec.IVC.Lane CompressedArgument
open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Extract (Reader)
attribute [local instance] Circuit.fact_nonSquare_v1 fieldAlgebra quadratic
attribute [local irreducible] Duplex.hash LaneIVC.pp deriveKey

noncomputable section

variable (d : Deployment) (s : Supply)

abbrev Message := Readers.Message .v29w29 E

def key : Shape.key30.Payload :=
  (view d.row).registeredKey (supply d.row s) (Split.registered (F := Base) (d.plan.setup.argParams d.steps))

def pin (m : Message) : Message :=
  {m with commit := Fin.cases (key d s) (fun g => m.commit g.succ)}

theorem pin_first (m : Message) : (pin d s m).commit 0 = key d s := rfl

theorem pin_tail (m : Message) (g : Fin 3) (later : g ≠ 0) :
    (pin d s m).commit g = m.commit g := by
  revert later
  refine Fin.cases (fun bad => False.elim (bad rfl)) (fun j _ => ?_) g
  rfl

theorem pin_eq (m : Message) (h : m.commit 0 = key d s) : pin d s m = m := by
  have eq : (pin d s m).commit = m.commit := by
    funext g
    by_cases zero : g = 0
    · subst g
      exact h.symm
    exact pin_tail d s m g zero
  unfold pin at eq ⊢
  simp only at eq
  rw [eq]

theorem bound {Msg : Type} (parse : Reader Msg) (point : Path E (Word d Msg) maxStages)
    (h : (point.wire 0).opening.commit 0 = key d s) :
    let pkt := packet d parse s
    pkt.track.bound (point.take 0) 0 =
      (view d.row).registeredKey (supply d.row s) pkt.track.layer.key := by
  change ((point.take 0).wire 0).opening.commit 0 = key d s
  exact h

abbrev matrix : V29W29.Supply := supply .v29w29 s

def offload : K30V29W29.shapeS.Payload := (V29W29.registry (matrix s)).1

theorem prefixWord (i : Fin (2^23)) :
    V29W29.flat (matrix s) i.val = s (i.castLE (setup_le .v29w29)) :=
  dite_eq_left i.isLt

theorem allViews (i : Setup.Instance) (mem : i ∈ V29W29.schedule.views) :
    Setup.view i (matrix s) = Setup.view i s := same_view .v29w29 s i mem

variable {W : Type} (read : Reader W) (data : W → Message)

abbrev tower : K30V29W29.Tower E W Coord maxStages := Readers.tower .v29w29 s 165 read data

theorem registered : V29W29.pin (matrix s) (tower s read data) = tower s read data :=
  Readers.pinned .v29w29 s 165 read data

theorem rootKeys (g : Fin 3) :
    (tower s read data).key g = Key.ofSetup (matrix s) (K30V29W29.root.shape g) := rfl

theorem offloadKeys (g : Fin 2) :
    (tower s read data).key₁ g = Key.ofSetup (matrix s) (K30V29W29.level₁.shape g) := rfl

theorem registeredOffload : (tower s read data).registry = offload s := rfl

theorem terminal :
    (tower s read data).terminal.matrix = (Key.ofSetup (matrix s) K30V29W29.terminal).inner := rfl

end
end ProtogaLattice.Akita.K30.Change.Wire.SetupRows

#audit_axioms ProtogaLattice.Akita.K30.Change.Wire.SetupRows.pin_first
#audit_axioms ProtogaLattice.Akita.K30.Change.Wire.SetupRows.pin_tail
#audit_axioms ProtogaLattice.Akita.K30.Change.Wire.SetupRows.pin_eq
#audit_axioms ProtogaLattice.Akita.K30.Change.Wire.SetupRows.bound
#audit_axioms ProtogaLattice.Akita.K30.Change.Wire.SetupRows.prefixWord
#audit_axioms ProtogaLattice.Akita.K30.Change.Wire.SetupRows.allViews
#audit_axioms ProtogaLattice.Akita.K30.Change.Wire.SetupRows.registered
#audit_axioms ProtogaLattice.Akita.K30.Change.Wire.SetupRows.rootKeys
#audit_axioms ProtogaLattice.Akita.K30.Change.Wire.SetupRows.offloadKeys
#audit_axioms ProtogaLattice.Akita.K30.Change.Wire.SetupRows.registeredOffload
#audit_axioms ProtogaLattice.Akita.K30.Change.Wire.SetupRows.terminal
