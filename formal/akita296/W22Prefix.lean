import Batteries.Tactic.OpenPrivate
import PrefixTranscript
import W22Descriptor

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 450000

namespace ProtogaLattice.Akita.W22.Early

open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Extract
open NightstreamFPrime.Spec.Compression.Game (Move runs_bind runs_bind_end)
open Exec Exec.IVC.DirectFresh
open Exec.IVC.HeterogeneousFresh (collect)
open ProtogaLattice.Compression.Lib Polynomial
open Fresh24.Early Fresh24.Early.Transcript
open private Align.position Align.of_true from PrefixReplay
open private collect_run batch_run rounds_run from PrefixTranscript

attribute [local instance] Circuit.fact_nonSquare_v1
local notation "E" => Fq2 Memory.fieldModulus 2
local notation "PG" => ProtogaLattice.Compression.Game

noncomputable abbrev prefixGame (r : Descriptor) (W : Table) :=
  jointGame r.batches r.split.group r.weights
    (fun i => algebraMap (ZMod Memory.fieldModulus) E (W i)) r.wVars

open Classical in
noncomputable def publicGame (r : Descriptor) (place : List E) (value : E) : PG Bool :=
  let B := r.batches
  let A := r.weights
  (collect r.groups (freshPart B A 0 r.wVars)).bind fun
    | none => .pure false
    | some results => .recv _ fun named =>
      if ∀ g, (results g).2.2.2.2 = IVC.DirectFresh.terminal (B g) (results g) named then
        (scalarClaim r.wVars (scalarWeights B r.split.group A results) named place value).bind fun final =>
          .pure final.isSome
      else .pure false

theorem public_align (r : Descriptor) (W : Table) (place : List E) (value : E)
    (opened : mle place (fun i => algebraMap (ZMod Memory.fieldModulus) E (W i)) = value) :
    Align (fun a b : Bool => a = true → b = true)
      (game (publicGame r place value)) (game (prefixGame r W)) := by
  unfold publicGame prefixGame jointGame
  apply Align.bind (collect_align _ _ (fun g => batch_align ..))
  rintro (_ | results) _ rfl
  · exact .done id
  apply Align.read
  intro named
  dsimp only
  split
  · apply Align.bind (scalar_align _ _ _ _ _ _ opened)
    rintro (_ | result) tail incl
    · exact .done fun h => nomatch h
    · exact .done fun _ => by rw [incl result rfl]; rfl
  · exact .done id

structure Data (r : Descriptor) where
  fresh : (g : Fin r.groups) → BatchTrace (r.batches g).n (r.batches g).d
  named : Fin r.k → Fin 5 → E
  ω : E
  μ : E
  main : List (Round E 2)
  mainLength : main.length = r.wVars

namespace Data

variable {r : Descriptor} (t : Data r)

noncomputable def path : List Move :=
  (List.ofFn (fun g => (t.fresh g).path)).flatten ++
    .recv t.named :: .draw t.ω :: .draw t.μ :: roundPath t.main

noncomputable def result (last : Fin r.groups → E) : BatchResults r.batches :=
  fun g => (t.fresh g).out (last g)

def point := t.main.map Prod.snd

noncomputable def weight (last : Fin r.groups → E) :=
  mle t.point (combinedG (scalarWeights r.batches r.split.group r.weights (t.result last))
    t.ω t.μ)

def Checked (value : E) : Prop :=
  ∃ last : Fin r.groups → E,
    (∀ g, checkWire (t.fresh g).wireRows 0 = some (last g)) ∧
    (∀ g, last g = IVC.DirectFresh.terminal (r.batches g) (t.result last g) t.named) ∧
    check t.main (combinedClaim t.named t.ω t.μ) = some (value * t.weight last)

theorem runs {value : E} (ok : t.Checked value) :
    (game (publicGame r t.point value)).Runs t.path true := by
  obtain ⟨last, batchOk, terminals, mainOk⟩ := ok
  unfold path publicGame
  rw [game_bind]
  apply runs_bind (collect_run _ _ (t.result last) (fun g => batch_run _ _ _ _ _
    ((checkWire_eq _ _).trans (batchOk g))))
  refine ⟨rfl, ?_⟩
  dsimp only
  simp only [cast_eq]
  rw [ite_eq_left (show ∀ g, (t.result last g).2.2.2.2 =
    IVC.DirectFresh.terminal (r.batches g) (t.result last g) t.named from terminals), game_bind]
  apply runs_bind_end (a := some (t.ω, t.μ, t.point, value * t.weight last))
  · refine ⟨rfl, rfl, ?_⟩
    dsimp only
    simp only [cast_eq]
    rw [game_bind]
    apply runs_bind_end (a := some (t.point, value * t.weight last))
    · simpa only [point, t.mainLength, List.nil_append] using
        (rounds_run (fun _ => 0) t.main [] _ _ mainOk)
    · change (if t.point = t.point ∧ value * t.weight last = _ then _ else _) = _
      rw [ite_eq_left ⟨rfl, rfl⟩]
  · rfl

end Data

open NightstreamFPrime.Spec.Checkpoint

local instance : Algebra Zq E := inferInstanceAs (Algebra (ZMod Memory.fieldModulus) E)

variable {Wire Coord : Type} [Fintype Coord] [DecidableEq Coord] {total : ℕ}
local notation "Slot" => Replay.CodeSlot E

def PresentedPrefix (read : Reader Wire) (registered : Wire → Descriptor)
    (value : Wire → Fin 1 → E) (place : Wire → Fin 1 → List E)
    (p : Prefix Wire (Option Coord → Slot) total) : Prop :=
  ∃ t : Data (registered (p.wire 0)), t.Checked (value (p.wire 71) 0) ∧
    place (p.wire 71) 0 = t.point ∧ Presents read (p.wire 0) (SixLane.prefixMoves 71 p) t.path
      (game (publicGame (registered (p.wire 0)) t.point (value (p.wire 71) 0)))

theorem position_of_presented {B : Batch (Fin 1)}
    {read : Reader Wire} {registered : Wire → Descriptor}
    {key : (g : Fin 1) → Key (B.shape g)} {commit : Wire → (g : Fin 1) → (B.shape g).Payload}
    {value : Wire → Fin 1 → E} {place : Wire → Fin 1 → List E}
    {p : Prefix Wire (Option Coord → Slot) total} {o : Option B.Weak}
    (ran : PresentedPrefix read registered value place p)
    (opened : OpensAt 71 commit value place key (fun _ => 51) p o) :
    position read (game (prefixGame (registered (p.wire 0)) (Batch.tablesOf o 0))) (p.wire 0)
        (SixLane.prefixMoves 71 p) = .pure true := by
  obtain ⟨t, checked, placed, decoded⟩ := ran
  have eval := congrFun opened.2 0
  simp only [Prefix.wire_take le_rfl, placed] at eval
  have h : mle t.point (fun i => algebraMap (ZMod Memory.fieldModulus) E (Batch.tablesOf o 0 i)) =
      value (p.wire 71) 0 := by
    unfold mle
    rw [Fresh24.fold_agrees]
    exact eval
  have aligned := Align.position (public_align (registered (p.wire 0)) _ _ _ h) read (p.wire 0)
    (SixLane.prefixMoves 71 p)
  rw [position_of_runs (t.runs checked) decoded] at aligned
  exact Align.of_true aligned

end ProtogaLattice.Akita.W22.Early

#audit_axioms ProtogaLattice.Akita.W22.Early.prefixGame
#audit_axioms ProtogaLattice.Akita.W22.Early.publicGame
#audit_axioms ProtogaLattice.Akita.W22.Early.public_align
#audit_axioms ProtogaLattice.Akita.W22.Early.Data.path
#audit_axioms ProtogaLattice.Akita.W22.Early.Data.result
#audit_axioms ProtogaLattice.Akita.W22.Early.Data.point
#audit_axioms ProtogaLattice.Akita.W22.Early.Data.weight
#audit_axioms ProtogaLattice.Akita.W22.Early.Data.Checked
#audit_axioms ProtogaLattice.Akita.W22.Early.Data.runs
#audit_axioms ProtogaLattice.Akita.W22.Early.PresentedPrefix
#audit_axioms ProtogaLattice.Akita.W22.Early.position_of_presented
