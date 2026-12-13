import W24LinkedBytes
import W24FactoredRunGame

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

def batchPath {n d : ℕ} (paired : Bool) (b : BatchTrace n d) : List Move :=
  if paired then .draw b.α :: .draw ![b.γ, b.β] :: roundPath b.rows else b.path

structure Data (r : Registered) where
  fresh : (g : Fin 2) → BatchTrace (roundCounts g) 8
  named : Fin 5 → Fin 5 → E
  ω : E
  μ : E
  main : List (Round E 2)
  mainLength : main.length = 24

namespace Data

variable {r : Registered} (t : Data r)

def path : List Move :=
  (List.ofFn fun g => batchPath (g == 0) (t.fresh g)).flatten ++
    .recv t.named :: .draw t.ω :: .draw t.μ :: roundPath t.main

def result (last : Fin 2 → E) : BatchResults r.batches := fun g => (t.fresh g).out (last g)

def point := t.main.map Prod.snd

def weight (last : Fin 2 → E) :=
  mle t.point (combinedG (scalarWeights r.batches linked512.group
    (weights r.geom r.profile linked512) (t.result last)) t.ω t.μ)

end Data

namespace Argument

variable {raw : ByteArray} {ws : Fin 5 → ℕ}
    (a : Argument raw ws) (r : Registered) (draws : Draws)

def batch (g : Fin 2) :=
  Factored.scan (fun i => Factored.freshRow (draws.alpha g i) (draws.fresh g i) (a.fresh g i)) 0

def scalarBatch :=
  Factored.scan (fun i => Factored.scalarRow (draws.main i) (a.main i))
    (combinedClaim a.named draws.omega draws.mu)

def transcript : Data r where
  fresh g :=
    { α := draws.alpha g
      γ := draws.gamma g
      β := draws.beta g
      wireRows := List.ofFn fun i : Fin (roundCounts g) =>
        { degree := 8
          fits := le_rfl
          coeff := (a.batch draws g).1 i
          challenge := draws.fresh g i }
      count := List.length_ofFn }
  named := a.named
  ω := draws.omega
  μ := draws.mu
  main := List.ofFn fun i => ((a.scalarBatch draws).1 i, draws.main i)
  mainLength := List.length_ofFn

def last (g : Fin 2) := (a.batch draws g).2

def result : BatchResults r.batches :=
  fun g => (draws.alpha g, draws.gamma g, draws.beta g, List.ofFn (draws.fresh g), a.last draws g)

def weight :=
  mle (List.ofFn draws.main)
    (combinedG (scalarWeights r.batches linked512.group (weights r.geom r.profile linked512)
      (a.result r draws)) draws.omega draws.mu)

def Checked : Prop :=
  (∀ g, a.last draws g = IVC.DirectFresh.terminal (r.batches g) (a.result r draws g) a.named) ∧
    (a.scalarBatch draws).2 = a.value * a.weight r draws

def game := Early.game (Batches.publicGame r.batches linked512.group
  (weights r.geom r.profile linked512) r.profile.wVars (List.ofFn draws.main) a.value)

def Presented {D : Type} (p : W24Link.Path E (Factored.Message D)) :=
  Presents Page.read (p.wire 0) (Early.prefixMoves p) (a.transcript r draws).path (a.game r draws)

theorem fresh_check (g : Fin 2) :
    checkWire ((a.transcript r draws).fresh g).wireRows 0 = some (a.last draws g) :=
  Factored.scan_wire (fun i => Factored.freshRow (draws.alpha g i) (draws.fresh g i) (a.fresh g i)) 0
    (show 8 ≤ 8 from le_rfl)

theorem scalar_check :
    check (a.transcript r draws).main (combinedClaim a.named draws.omega draws.mu) =
      some (a.scalarBatch draws).2 :=
  Factored.scan_check (fun i => Factored.scalarRow (draws.main i) (a.main i)) _

theorem result_eq : (a.transcript r draws).result (a.last draws) = a.result r draws := by
  funext g
  simp [transcript, Data.result, BatchTrace.out, BatchTrace.rows, result, Function.comp_def]
  rfl

theorem point_eq : (a.transcript r draws).point = List.ofFn draws.main := by
  simp only [transcript, Data.point, List.map_ofFn, Function.comp_def]

theorem weight_eq : (a.transcript r draws).weight (a.last draws) = a.weight r draws := by
  unfold Data.weight
  rw [result_eq, point_eq]
  rfl

end Argument

theorem named_fits (v : Fin 5 → Fin 5 → E) : Factored.CanPack (Fin 5 → Fin 5 → E) v := by
  let ix : Fin 5 × Fin 5 ↪ Fin 33 :=
    finProdFinEquiv.toEmbedding.trans (Fin.castLEEmb (by decide))
  refine Cell.sendable_of_onto ⟨fun z i j => z (ix (i, j)), fun f => ?_⟩ _
  exact ⟨Function.extend ix (fun p => f p.1 p.2) 0,
    funext fun i => funext fun j => ix.injective.extend_apply _ _ _⟩

variable (Slot : Type) [Fintype Slot] [Nonempty Slot] [FieldSlot Slot E]

theorem layout {r : Registered} (t : Data r) : Factored.Layout Slot t.path 75 0 0 := by
  have first : Factored.Layout Slot (batchPath true (t.fresh 0)) 25 0 0 := by
    refine .draw (t.fresh 0).α (exists_fair_fields (by rw [Fintype.card_fin]; exact (by decide : 23 ≤ 128)))
      (.draw ![(t.fresh 0).γ, (t.fresh 0).β] (exists_fair_fields (by rw [Fintype.card_fin]; decide)) ?_)
    simpa only [BatchTrace.length, show roundCounts 0 = 23 from rfl] using Factored.rounds_layout Slot (t.fresh 0).rows (by decide : 9 ≤ 33)
  have second : Factored.Layout Slot (batchPath false (t.fresh 1)) 24 0 0 :=
    Factored.batch_layout Slot (t.fresh 1) (by decide : 9 ≤ 33) (by decide : 21 ≤ 128)
  have scalar : Factored.Layout Slot (roundPath t.main) 24 0 0 := by
    simpa only [t.mainLength] using Factored.rounds_layout Slot t.main (by decide)
  have tail : Factored.Layout Slot (.recv t.named :: .draw t.ω :: .draw t.μ :: roundPath t.main) 26 0 0 :=
    .recv t.named (by decide) (named_fits _) (.draw t.ω exists_fair_field
      (.draw t.μ exists_fair_field scalar))
  have h := (first.append second).append tail
  simp only [Data.path, List.ofFn_succ, List.ofFn_zero, List.flatten_cons, List.flatten_nil,
    List.append_nil]
  exact h

#audit_axioms ProtogaLattice.Akita.Fresh24.Pieces.V2.Linked.Argument.fresh_check
#audit_axioms ProtogaLattice.Akita.Fresh24.Pieces.V2.Linked.Argument.scalar_check
#audit_axioms ProtogaLattice.Akita.Fresh24.Pieces.V2.Linked.Argument.result_eq
#audit_axioms ProtogaLattice.Akita.Fresh24.Pieces.V2.Linked.Argument.point_eq
#audit_axioms ProtogaLattice.Akita.Fresh24.Pieces.V2.Linked.Argument.weight_eq
#audit_axioms ProtogaLattice.Akita.Fresh24.Pieces.V2.Linked.named_fits
#audit_axioms ProtogaLattice.Akita.Fresh24.Pieces.V2.Linked.layout

end
end ProtogaLattice.Akita.Fresh24.Pieces.V2.Linked
