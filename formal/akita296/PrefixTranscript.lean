import PrefixCheckpoint
import NightstreamFPrime.Spec.Compression.Akita.Extract.Present

/-! The coefficient and challenge rows consumed by `compress::sumcheck::check` and the two
terminal checks of `compress::verifier::verify_fresh_only`. The transcript representation uses
#296's `Extract.Presents` to specify the message reader and the oracle replies. -/

set_option autoImplicit false
namespace ProtogaLattice.Akita.Fresh24.Early

open NightstreamFPrime.Spec.Compression.Akita.Extract
open NightstreamFPrime.Spec.Compression.Game (Move runs_bind runs_bind_end)
open ProtogaLattice.Exec ProtogaLattice.Exec.IVC.DirectFresh
open ProtogaLattice.Exec.IVC.DirectFresh.ThreeRunCreate
open ProtogaLattice.Exec.IVC.HeterogeneousFresh (collect)
open ProtogaLattice.Compression.Lib Polynomial

attribute [local instance] Circuit.fact_nonSquare_v1
local notation "E" => Fq2 Memory.fieldModulus 2
local notation "PG" => ProtogaLattice.Compression.Game

namespace Transcript

variable {K : Type} [Field K] [Fintype K] [DecidableEq K]

abbrev Round (K : Type) (d : ℕ) := (Fin (d + 1) → K) × K

def horner (xs : List K) (x : K) := xs.foldr (fun a v => v * x + a) 0

omit [Fintype K] [DecidableEq K] in
theorem horner_eval {m : ℕ} (f : Fin m → K) (x : K) :
    horner (List.ofFn f) x = (coeffPoly f).eval x := by
  rw [coeffPoly_eval]
  induction m with
  | zero => simp [horner]
  | succ m ih =>
    rw [List.ofFn_succ, Fin.sum_univ_succ]
    change horner (List.ofFn (fun i => f i.succ)) x * x + f 0 = _
    rw [ih, Finset.sum_mul]
    simp only [Fin.val_zero, pow_zero, mul_one, Fin.val_succ, pow_succ, mul_assoc, add_comm]

def check {d : ℕ} : List (Round K d) → K → Option K
  | [], claim => some claim
  | (coeff, x) :: rest, claim =>
    if coeff 0 + (List.ofFn coeff).sum = claim then check rest (horner (List.ofFn coeff) x)
    else none

structure WireRound (K : Type) (d : ℕ) where
  degree : ℕ
  fits : degree ≤ d
  coeff : Fin (degree + 1) → K
  challenge : K

def WireRound.raw {d : ℕ} (row : WireRound K d) := List.ofFn row.coeff

def WireRound.padded {d : ℕ} (row : WireRound K d) : Fin (d + 1) → K :=
  let xs := row.raw.rightpad (d + 1) 0
  fun i => xs.get ⟨i, by simpa [xs, List.length_rightpad, raw, row.fits] using i.isLt⟩

def checkWire {d : ℕ} : List (WireRound K d) → K → Option K
  | [], claim => some claim
  | row :: rest, claim =>
    if row.coeff 0 + row.raw.sum = claim then checkWire rest (horner row.raw row.challenge) else none

omit [Fintype K] [DecidableEq K] in
private theorem horner_pad (xs : List K) (x : K) (n : ℕ) : horner (xs.rightpad n 0) x = horner xs x := by
  have zero (k : ℕ) : horner (List.replicate k (0 : K)) x = 0 := by
    induction k with
    | zero => rfl
    | succ k ih => simpa [List.replicate_succ, horner] using congrArg (fun a : K => a * x + 0) ih
  unfold List.rightpad horner
  rw [List.foldr_append, show (List.replicate (n - xs.length) (0 : K)).foldr (fun a v => v * x + a) 0 =
      0 from zero _]

omit [Fintype K] in
theorem checkWire_eq {d : ℕ} (rows : List (WireRound K d)) (claim : K) :
    check (rows.map (fun r => (r.padded, r.challenge))) claim = checkWire rows claim := by
  induction rows generalizing claim with
  | nil => rfl
  | cons row rest ih =>
    have width : (row.raw.rightpad (d + 1) 0).length = d + 1 := by
      simp [WireRound.raw, row.fits]
    have padded : List.ofFn row.padded = row.raw.rightpad (d + 1) 0 := by
      apply List.ext_getElem
      · simpa only [List.length_ofFn] using width.symm
      · intros
        rw [List.getElem_ofFn]
        rfl
    have first : row.padded 0 = row.coeff 0 := by
      simp [WireRound.padded, List.rightpad, WireRound.raw]
    have mass : (row.raw.rightpad (d + 1) 0).sum = row.raw.sum := by simp [List.rightpad]
    simp only [List.map_cons, check, checkWire, first, padded, horner_pad, mass, ih]

def roundPath {d : ℕ} (rows : List (Round K d)) : List Move :=
  (rows.map fun (coeff, x) => [Move.recv coeff, .draw x]).flatten

private theorem rounds_run {d : ℕ} (round : List K → K[X]) (rows : List (Round K d)) (pt : List K)
    (claim out : K) (ok : check rows claim = some out) :
    (game (ProtogaLattice.Compression.Game.sumcheck d round rows.length pt claim)).Runs
      (roundPath rows) (some (pt ++ rows.map Prod.snd, out)) := by
  induction rows generalizing pt claim with
  | nil =>
    simp only [check, Option.some.injEq] at ok
    subst claim
    simp [roundPath, game, ProtogaLattice.Compression.Game.sumcheck, NightstreamFPrime.Spec.Compression.Game.Runs]
  | cons row rest ih =>
    obtain ⟨coeff, x⟩ := row
    simp only [check] at ok
    split at ok
    next yes =>
      have bound : (coeffPoly coeff).eval 0 + (coeffPoly coeff).eval 1 = claim := by
        simpa only [coeffPoly_check, List.sum_ofFn] using yes
      refine ⟨rfl, ?_⟩
      dsimp only
      simp only [cast_eq, ite_eq_left bound]
      refine ⟨rfl, ?_⟩
      rw [horner_eval] at ok
      change (game (ProtogaLattice.Compression.Game.sumcheck d round rest.length (pt ++ [x]) _)).Runs
        (roundPath rest) (some (pt ++ x :: rest.map Prod.snd, out))
      simpa only [cast_eq, List.nil_append, roundPath, List.append_assoc, List.singleton_append, List.map_cons] using ih (pt ++ [x]) _ ok
    next => cases ok

structure BatchTrace (n d : ℕ) where
  α : Fin n → E
  γ : E
  β : E
  wireRows : List (WireRound E d)
  count : wireRows.length = n

def BatchTrace.rows {n d : ℕ} (b : BatchTrace n d) :=
  b.wireRows.map fun row => (row.padded, row.challenge)

theorem BatchTrace.length {n d : ℕ} (b : BatchTrace n d) : b.rows.length = n := by
  simpa only [rows, List.length_map] using b.count

def BatchTrace.path {n d : ℕ} (b : BatchTrace n d) : List Move :=
  .draw b.α :: .draw b.γ :: .draw b.β :: roundPath b.rows

def BatchTrace.out {n d : ℕ} (b : BatchTrace n d) (last : E) : BatchedFreshOut E n :=
  (b.α, b.γ, b.β, b.rows.map Prod.snd, last)

private theorem batch_run {n d m : ℕ} (trace : BatchTrace n d) (H F : Fin m → ℕ → E)
    (round : (Fin n → E) → E → E → List E → E[X]) (out : E) (ok : check trace.rows 0 = some out) :
    (game (batchedFreshGame n d m H F round)).Runs trace.path (some (trace.out out)) := by
  refine ⟨rfl, rfl, rfl, ?_⟩
  dsimp only
  rw [game_bind]
  apply runs_bind_end (a := some (trace.rows.map Prod.snd, out))
  · simpa only [trace.length, List.nil_append, cast_eq] using
      rounds_run (round trace.α trace.γ trace.β) trace.rows [] 0 out ok
  · rfl

private theorem collect_run {k : ℕ} {α : Fin k → Type} (f : (c : Fin k) → PG (Option (α c)))
    (paths : Fin k → List Move) (out : (c : Fin k) → α c) (each : ∀ c, (game (f c)).Runs (paths c) (some (out c))) :
    (game (collect k f)).Runs (List.ofFn paths).flatten (some out) := by
  induction k with
  | zero =>
    have eq : out = fun c => c.elim0 := funext fun c => c.elim0
    subst out
    rfl
  | succ k ih =>
    rw [List.ofFn_succ, List.flatten_cons, collect, game_bind]
    apply runs_bind (each 0)
    dsimp only
    rw [game_bind]
    apply runs_bind_end (ih (fun c => f c.succ) (fun c => paths c.succ) (fun c => out c.succ) (fun c => each c.succ))
    change some (Fin.cons (out 0) (fun c => out c.succ)) = some out
    exact congrArg some (Fin.cons_self_tail out)

structure Data (r : ApplicationRows) where
  fresh : (g : Fin 2) → BatchTrace (r.batches g).n (r.batches g).d
  named : Fin 3 → Fin 5 → E
  ω : E
  μ : E
  main : List (Round E 2)
  mainLength : main.length = r.profile.wVars

namespace Data

variable {r : ApplicationRows} (t : Data r)

noncomputable def path : List Move :=
  (List.ofFn (fun g => (t.fresh g).path)).flatten ++
    .recv t.named :: .draw t.ω :: .draw t.μ :: roundPath t.main

noncomputable def result (last : Fin 2 → E) : BatchResults r.batches := fun g => (t.fresh g).out (last g)

def point := t.main.map Prod.snd

noncomputable def weight (last : Fin 2 → E) :=
  mle t.point (combinedG (scalarWeights r.batches small512.group (weights r.frame r.profile small512)
    (t.result last)) t.ω t.μ)

/-- The shape-checked arithmetic of `verify_fresh_only`, after reading the public challenges.
The named values use the five-column layout of the registered direct game. -/
def Checked (value : E) : Prop :=
  ∃ last : Fin 2 → E,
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

open NightstreamFPrime.Spec.Checkpoint NightstreamFPrime.Spec.Compression.Akita

/-- Byte decoding and the oracle must supply the indicated native messages and challenges at
their recorded positions. The arithmetic checks then imply the public prefix required by the
W24 extractor. -/
theorem publicRun_of_checked {Wire Coord : Type} [Fintype Coord] [DecidableEq Coord] {total : ℕ}
    {read : Reader Wire} {registered : Wire → ApplicationRows}
    {value : Wire → Fin 1 → E} {place : Wire → Fin 1 → List E}
    {p : Prefix Wire (Option Coord → Replay.CodeSlot E) total} (t : Data (registered (p.wire 0)))
    (ok : t.Checked (value (p.wire 75) 0)) (placed : place (p.wire 75) 0 = t.point)
    (decoded : Presents read (p.wire 0) (prefixMoves p) t.path
      (game (publicGame (registered (p.wire 0)) t.point (value (p.wire 75) 0)))) :
    PublicRun read (fun w => application (registered w)) value place p := by
  unfold PublicRun
  rw [placed]
  exact position_of_runs (t.runs ok) decoded

def PresentedPrefix {Wire Coord : Type} [Fintype Coord] [DecidableEq Coord] {total : ℕ}
    (read : Reader Wire) (registered : Wire → ApplicationRows)
    (value : Wire → Fin 1 → E) (place : Wire → Fin 1 → List E)
    (p : Prefix Wire (Option Coord → Replay.CodeSlot E) total) : Prop :=
  ∃ t : Data (registered (p.wire 0)), t.Checked (value (p.wire 75) 0) ∧
    place (p.wire 75) 0 = t.point ∧ Presents read (p.wire 0) (prefixMoves p) t.path
      (game (publicGame (registered (p.wire 0)) t.point (value (p.wire 75) 0)))

theorem PresentedPrefix.publicRun {Wire Coord : Type} [Fintype Coord] [DecidableEq Coord] {total : ℕ}
    {read : Reader Wire} {registered : Wire → ApplicationRows}
    {value : Wire → Fin 1 → E} {place : Wire → Fin 1 → List E}
    {p : Prefix Wire (Option Coord → Replay.CodeSlot E) total}
    (presented : PresentedPrefix read registered value place p) : PublicRun read (fun w => application (registered w)) value place p :=
  let ⟨t, ok, placed, decoded⟩ := presented
  publicRun_of_checked t ok placed decoded

#audit_axioms ProtogaLattice.Akita.Fresh24.Early.Transcript.publicRun_of_checked

end Transcript
end ProtogaLattice.Akita.Fresh24.Early

namespace ProtogaLattice.Akita.Fresh24.Early.SixLane

open NightstreamFPrime.Spec.Compression.Akita.Extract
open NightstreamFPrime.Spec.Compression.Game (Move runs_bind runs_bind_end)
open ProtogaLattice.Exec ProtogaLattice.Exec.IVC.DirectFresh
open ProtogaLattice.Exec.IVC.DirectFresh.WholeRun
open ProtogaLattice.Exec.IVC.HeterogeneousFresh (collect)
open ProtogaLattice.Compression.Lib Polynomial

attribute [local instance] Circuit.fact_nonSquare_v1
local notation "E" => Fq2 Memory.fieldModulus 2
local notation "PG" => ProtogaLattice.Compression.Game

namespace Transcript
open ProtogaLattice.Akita.Fresh24.Early.Transcript

structure Data (r : Registered) where
  fresh : (g : Fin r.groups) → BatchTrace (r.batches g).n (r.batches g).d
  named : Fin 6 → Fin 5 → E
  ω : E
  μ : E
  main : List (Round E 2)
  mainLength : main.length = r.profile.wVars

namespace Data

variable {r : Registered} (t : Data r)

noncomputable def path : List Move :=
  (List.ofFn (fun g => (t.fresh g).path)).flatten ++
    .recv t.named :: .draw t.ω :: .draw t.μ :: roundPath t.main

noncomputable def result (last : Fin r.groups → E) : BatchResults r.batches :=
  fun g => (t.fresh g).out (last g)

def point := t.main.map Prod.snd

noncomputable def weight (last : Fin r.groups → E) :=
  mle t.point (combinedG (scalarWeights r.batches r.small.split.group r.weights (t.result last))
    t.ω t.μ)

/-- The shape-checked arithmetic of `verify_fresh_only`, after reading the public challenges.
The named values use the five-column layout of the registered direct game. -/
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

open NightstreamFPrime.Spec.Checkpoint NightstreamFPrime.Spec.Compression.Akita

/-- Byte decoding and the oracle must supply the indicated native messages and challenges at
their recorded positions. The arithmetic checks then imply the public prefix required by the
W24 extractor. -/
theorem publicRun_of_checked {Wire Coord : Type} [Fintype Coord] [DecidableEq Coord]
    {total draws : ℕ} {read : Reader Wire} {registered : Wire → Registered}
    {value : Wire → Fin 1 → E} {place : Wire → Fin 1 → List E}
    {p : Prefix Wire (Option Coord → Replay.CodeSlot E) total} (t : Data (registered (p.wire 0)))
    (ok : t.Checked (value (p.wire draws) 0)) (placed : place (p.wire draws) 0 = t.point)
    (decoded : Presents read (p.wire 0) (prefixMoves draws p) t.path
      (game (publicGame (registered (p.wire 0)) t.point (value (p.wire draws) 0)))) :
    PublicRun draws read registered value place p := by
  unfold PublicRun
  rw [placed]
  exact position_of_runs (t.runs ok) decoded

def PresentedPrefix {Wire Coord : Type} [Fintype Coord] [DecidableEq Coord] {total : ℕ}
    (draws : ℕ) (read : Reader Wire) (registered : Wire → Registered)
    (value : Wire → Fin 1 → E) (place : Wire → Fin 1 → List E)
    (p : Prefix Wire (Option Coord → Replay.CodeSlot E) total) : Prop :=
  ∃ t : Data (registered (p.wire 0)), t.Checked (value (p.wire draws) 0) ∧
    place (p.wire draws) 0 = t.point ∧ Presents read (p.wire 0) (prefixMoves draws p) t.path
      (game (publicGame (registered (p.wire 0)) t.point (value (p.wire draws) 0)))

theorem PresentedPrefix.publicRun {Wire Coord : Type} [Fintype Coord] [DecidableEq Coord]
    {total draws : ℕ} {read : Reader Wire} {registered : Wire → Registered}
    {value : Wire → Fin 1 → E} {place : Wire → Fin 1 → List E}
    {p : Prefix Wire (Option Coord → Replay.CodeSlot E) total}
    (presented : PresentedPrefix draws read registered value place p) :
    PublicRun draws read registered value place p :=
  let ⟨t, ok, placed, decoded⟩ := presented
  publicRun_of_checked t ok placed decoded

#audit_axioms ProtogaLattice.Akita.Fresh24.Early.SixLane.Transcript.publicRun_of_checked

end Transcript

end ProtogaLattice.Akita.Fresh24.Early.SixLane
