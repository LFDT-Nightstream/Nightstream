import W24LinkedGamePath

/-! Paired variant of the sumcheck and collection proofs in `PrefixTranscript.lean`. -/

set_option autoImplicit false
set_option maxRecDepth 16384
set_option maxHeartbeats 800000
namespace ProtogaLattice.Akita.Fresh24.Pieces.V2.Linked

open NightstreamFPrime.Spec.Compression.Game (Move)
open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Extract
open ProtogaLattice.Exec ProtogaLattice.Exec.IVC.DirectFresh
open ProtogaLattice.Exec.IVC.DirectFresh.ThreeRunCreate (linked512 weights)
open ProtogaLattice.Compression.Lib
open Early.Transcript

attribute [local instance] Circuit.fact_nonSquare_v1
attribute [local irreducible] Factored.scan
local notation "E" => Fq2 Memory.fieldModulus 2

noncomputable section
open NightstreamFPrime.Spec.Compression.Game (runs_bind runs_bind_end)
open ProtogaLattice.Exec.IVC.HeterogeneousFresh (collect)
open Early (game game_bind)
open Polynomial
local notation "PG" => ProtogaLattice.Compression.Game

variable {K : Type} [Field K] [Fintype K] [DecidableEq K]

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

private theorem batch_run {n d m : ℕ} (trace : BatchTrace n d) (H F : Fin m → ℕ → E)
    (round : (Fin n → E) → E → E → List E → E[X]) (out : E) (ok : check trace.rows 0 = some out)
    (together : Bool) :
    (game (if together then paired n d m H F round else batchedFreshGame n d m H F round)).Runs
      (batchPath together trace) (some (trace.out out)) := by
  have sc := rounds_run (round trace.α trace.γ trace.β) trace.rows [] 0 out ok
  rw [trace.length, List.nil_append] at sc
  cases together with
  | true =>
    refine ⟨rfl, rfl, ?_⟩
    dsimp only
    rw [game_bind]
    exact runs_bind_end sc rfl
  | false =>
    refine ⟨rfl, rfl, rfl, ?_⟩
    dsimp only
    rw [game_bind]
    exact runs_bind_end sc rfl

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

private theorem part_run (B : Fin 2 → DirectBatch E 5 5) (A : Fin 5 → Fin 5 → ℕ → ℕ → E)
    (w : ℕ) (g : Fin 2) (b : BatchTrace (B g).n (B g).d) (last : E)
    (ok : checkWire b.wireRows 0 = some last) :
    (game (Batches.part B A 0 w g)).Runs (batchPath (g == 0) b) (some (b.out last)) := by
  let T := (B g).columns w 0 A
  have h := batch_run b (fun j => (B g).residual ((B g).lane j) T)
    (fun j => (B g).residual ((B g).ccs j) T) ((B g).rounds T) last
    ((checkWire_eq _ _).trans ok) (g == 0)
  simpa only [Batches.part, freshPart, beq_iff_eq, T] using h

namespace Data

variable {r : Registered} (t : Data r)

theorem runs (last : Fin 2 → E) (value : E)
    (batchOk : ∀ g, checkWire (t.fresh g).wireRows 0 = some (last g))
    (terminals : ∀ g, last g = IVC.DirectFresh.terminal (r.batches g) (t.result last g) t.named)
    (mainOk : check t.main (combinedClaim t.named t.ω t.μ) = some (value * t.weight last)) :
    (game (Batches.publicGame r.batches linked512.group (weights r.geom r.profile linked512)
      r.profile.wVars t.point value)).Runs t.path true := by
  unfold path Batches.publicGame
  rw [game_bind]
  apply runs_bind (collect_run _ _ (t.result last) (fun g => part_run r.batches
    (weights r.geom r.profile linked512) r.profile.wVars g (t.fresh g) (last g) (batchOk g)))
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
    · simpa only [point, t.mainLength, ← r.width, List.nil_append] using
        (rounds_run (fun _ => 0) t.main [] _ _ mainOk)
    · change (if t.point = t.point ∧ value * t.weight last = _ then _ else _) = _
      rw [ite_eq_left ⟨rfl, rfl⟩]
  · rfl

end Data

namespace Argument

variable {raw : ByteArray} {ws : Fin 5 → ℕ} {D : Type}
    (a : Argument raw ws) (r : Registered) (draws : Draws)

theorem plays (ok : a.Checked r draws) :
    (a.game r draws).Runs (a.transcript r draws).path true := by
  have h := (a.transcript r draws).runs (a.last draws) a.value (a.fresh_check r draws)
    (by rw [a.result_eq]; exact ok.1)
    (by rw [a.weight_eq, ← ok.2]; exact a.scalar_check r draws)
  rw [a.point_eq] at h
  exact h

open W24Link (drive)
open Factored (drive_path count_le Message)

local notation "Slot" => Replay.CodeSlot E
local instance : Algebra Zq E := inferInstanceAs (Algebra (ZMod Memory.fieldModulus) E)
local instance : Degree2 E := challengeDegreeTwo

theorem drive_of_presented {p : W24Link.Path E (Message D)}
    (ok : a.Checked r draws) (present : a.Presented r draws p) :
    drive Page.read (p.rest.take 75) (settle Page.read (p.wire 0) (a.game r draws) 0) = some true := by
  rw [drive_path, show pathOf Page.read (a.game r draws) (p.wire 0) 0
    (Factored.inputs (p.rest.take 75)) = (a.transcript r draws).path from present]
  refine ⟨a.plays r draws ok, ?_⟩
  have size := count_le Page.read (a.game r draws) (p.wire 0) 0 (Early.prefixMoves p)
  rw [show pathOf _ _ _ _ _ = _ from present, Early.prefixMoves, List.length_map] at size
  refine le_antisymm size ?_
  rw [(layout Slot (a.transcript r draws)).length]
  exact List.length_take_le _ _

theorem presentation (ok : a.Checked r draws) (data : D) :
    ∃ p : W24Link.Path E (Message D), p.rest.length = 75 ∧ (p.wire 0).data = data ∧
      (p.wire 75).data = data ∧ Page.read.nonce (p.wire 75) < responseTries ∧
      a.Presented r draws p := by
  obtain ⟨first, moves, firstEq, _, length, held, present⟩ :=
    (layout Slot (a.transcript r draws)).present data (a.plays r draws ok)
  let p : W24Link.Path E (Message D) := ⟨first, moves, by rw [length]; decide⟩
  have h : 74 < moves.length := by omega
  have last : p.wire 75 = moves[74].2 := by
    change (moves[74]?.map Prod.snd).getD first = _
    rw [List.getElem?_eq_getElem h]
    rfl
  have final := held _ (List.getElem_mem h)
  refine ⟨p, length, firstEq, last.symm ▸ final.1, last.symm ▸ final.2, ?_⟩
  have taken : p.rest.take 75 = moves := by
    change moves.take 75 = moves
    rw [← length, List.take_length]
  unfold Presented Early.prefixMoves
  rw [taken]
  exact present

end Argument

#audit_axioms ProtogaLattice.Akita.Fresh24.Pieces.V2.Linked.Data.runs
#audit_axioms ProtogaLattice.Akita.Fresh24.Pieces.V2.Linked.Argument.plays
#audit_axioms ProtogaLattice.Akita.Fresh24.Pieces.V2.Linked.Argument.drive_of_presented
#audit_axioms ProtogaLattice.Akita.Fresh24.Pieces.V2.Linked.Argument.presentation

end
end ProtogaLattice.Akita.Fresh24.Pieces.V2.Linked
