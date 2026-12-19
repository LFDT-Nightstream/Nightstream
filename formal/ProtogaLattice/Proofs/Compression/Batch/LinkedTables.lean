import ProtogaLattice.Proofs.Compression.Batch.IdealOpenings

/-! # Placing the recovered terminal openings in the registered verifier's tables -/

namespace ProtogaLattice.RoK.Batch.Profile

open Protocols.IVC Exec Exec.IVC Exec.IVC.Lane Exec.Circuit
open Compression Compression.Lib Compression.Verifier Compression.Game
open Compression.Algebra Compress Compress.Lane CompressSetup RegisteredLayout
open scoped Classical
attribute [local instance] fact_nonSquare_v1
attribute [local irreducible] v1LaneIVC LaneIVC.stateHash LaneIVC.pp Duplex.hash laneChallenges
set_option maxRecDepth 4096

noncomputable section

local notation "E" => Fq2 Params.v1Modulus 2
abbrev FreshPoints (k : ℕ) := Fin k → (Fin 25 → E) × E × (Fin 25 → E)

variable {e k : ℕ} (P : Profile e k) (H : P.Paths) (W : Tables k)

local notation "S" => (RegisteredLayout.setup P.h8 P.app P.spans)
local notation "R" => (P.terminal H)
local notation "wr" => (P.terminalRunning H W)
local notation "wf" => (P.terminalFresh H W)

def freshAt (u : FreshPoints k) (c : Fin k) : FreshOut E 25 :=
  let point := List.ofFn (u c).2.2
  ((u c).1,(u c).2.1,point,combTruth 25
    (freshTablesOf R c (fun j => RqC.toRq (wf c j)) (u c).1)
    (freshComb (P.lane c).dk.cs.toSpec (P.lane c).b (u c).2.1) point)

def RegisteredTables : Prop :=
  let steps := stepsOf R
  let params := (S).argParams steps
  ∃ (table : ℕ → Base) (inv : (Fin params.lookups → Base) → ℕ → Base),
    (∀ i, ∀ y < 2^(((S).layout steps).witness i).vars,
      table ((((S).layout steps).witness i).offset + y) =
        witnessCell (claimWit (ℓ₀ := 6) (ℓ₁ := 19) wr wf (claimAt steps i)) y) ∧
    HonestCounts params table ∧
    (∃ τ, SafeLookup params τ) ∧ (∃ ch, RegularKey params ch) ∧
    (∀ τ, SafeLookup params τ → HonestInverses params table (inv τ) τ) ∧
    ∀ u : FreshPoints k,
      let f := P.freshAt H W u
      let st := honestClaims R wr wf f
      (S).Clear ⟨R,f,st,table⟩ ∧ Checks R f st ∧ Relation params st table ∧
        ∀ τ, SafeLookup params τ →
          (∀ ch : Challenges params,
            combTruth params.witnessVars (mainTables params st table (inv τ) τ ch)
              mainComb [] = claimedSum params st ch) ∧
          IdealOpenings ((S).vf steps) st table (inv τ) τ

theorem openable (ok : P.TerminalOpen H W) : Openable P.h8 P.app P.spans R :=
  fun c => ⟨(ok c).1,wr c,wf c,(ok c).2⟩

theorem registered_tables (ok : P.TerminalOpen H W) : P.RegisteredTables H W := by
  let steps := stepsOf R
  let cells := fun i => witnessCell (claimWit (ℓ₀ := 6) (ℓ₁ := 19) wr wf (claimAt steps i))
  obtain ⟨table,holds,counts⟩ := exists_honest_table steps P.h8 P.app P.spans cells
  have shape := well_formed P.h8 P.app P.spans steps
  have room : ∀ i, 2^6 * 2^19 ≤ 2^(((S).layout steps).witness i).vars := fun _ => le_rfl
  have legal := legal_steps P.h8 P.app P.spans R (fun c => (ok c).1)
  choose inv values using fun τ => honestInverses_exist table τ shape
  have safe := choice_of_density (good := SafeLookup ((S).argParams steps))
    (lookup_loss P.h8 P.app P.spans steps legal)
  have good := choice_of_density (good := RegularKey ((S).argParams steps))
    (key_loss P.h8 P.app P.spans steps)
  refine ⟨table,inv,holds,counts,safe,good,fun τ _ => values τ,?_⟩
  intro u
  let f := P.freshAt H W u
  let st := honestClaims R wr wf f
  have final (c : Fin k) : (f c).2.2.1.length = 25 ∧ (f c).2.2.2 = combTruth 25
      (freshTablesOf R c (fun j => RqC.toRq (wf c j)) (f c).1)
      (freshComb (P.lane c).dk.cs.toSpec (P.lane c).b (f c).2.1) (f c).2.2.1 :=
    ⟨List.length_ofFn,rfl⟩
  have hb := positive_base P.h8 P.app P.spans
  obtain ⟨_,relation,checks⟩ := (S).complete R wr wf table f hb (fun c => (ok c).2.1)
    (fun c => (ok c).2.2) room holds final
  refine ⟨?_,checks,relation,?_⟩
  · refine (S).clear_of_layout shape (fun c => (ok c).1) relation checks ?_ (fun c => (final c).1)
    intro c _
    rw [(S).honest_fresh_slice R wr wf table room holds c]
    obtain ⟨_,norm,sat⟩ := freshOK_spec (ok c).2.2
    exact fresh_zero _ _ _ _ (hb c) _ norm sat
  · intro τ admitted
    have cfg := (premises P.h8 P.app P.spans (P.lanes.2.trans (by decide))).2 steps
      (fun c => ⟨(ok c).1.1,(ok c).1.2.1⟩)
    have shaped := shaped_honest P.h8 P.app P.spans R wr wf f
    refine ⟨fun ch => ?_,ideal_openings _ _ _ _ _ shape shaped
      (matrixSpec_laneVerifier _ _ _ _ _ _ _ _ _ _) admitted cfg.rows cfg.key_fits⟩
    refine (main_truth_nil (P := (S).argParams steps) st table (inv τ) τ ch).trans ?_
    exact honest_sum (P := (S).argParams steps) st table (inv τ) τ ch shape relation counts (values τ)
      (distinct_entries P.h8 P.app P.spans steps legal) admitted

end
end ProtogaLattice.RoK.Batch.Profile
