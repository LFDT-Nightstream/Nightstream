import tests.Whiteout.StepAccess
import tests.Whiteout.StepBytes
import tests.Whiteout.StepWords

/-! # The concrete accepted address and the two Whiteout run interfaces -/

namespace Whiteout.StepBinding
open ProtogaLattice.RoK Whiteout.Native Whiteout.FiatShamir
noncomputable section

run_cmd do
  for m in [`StepWords,`StepChart,`StepGram,`StepPlan,`StepResponse,`StepMessage,`StepAccess,
      `StepCap,`StepBytes,`PrivateInput,`LawNonce,`CoinKernel,`CoinAddress,`CoinForget,
      `CoinTape,`CoinCreate] do
    let ns := Lean.mkPrivateNameCore (`tests.Whiteout ++ m) (`Whiteout ++ m)
    Lean.Elab.Command.modifyScope fun s => { s with openDecls := .simple ns [] :: s.openDecls }

run_cmd do
  let ns := Lean.mkPrivateNameCore `tests.Whiteout.StepBytes `Whiteout.StepBytes
  Lean.Elab.Command.modifyScope fun s =>
    { s with openDecls := .explicit `prefixAt (ns ++ `addr) :: .explicit `Front (ns ++ `Header) :: s.openDecls }

private structure Channel (V X : Type) (q b : ℕ) where
  front : V → Front
  statement : V → Statement
  prior : OracleComp Key Reply V
  limit : prior.QueryBound q
  read : V → Result Space → ExtRing → OracleComp Key Reply X
  reads : ∀ v o e, (read v o e).QueryBound b

variable {V X : Type} {q b : ℕ} (p : Channel V X q b) (w : V → Witness)

private def context : Public V Space X q b :=
  Public.mk cap (fun _ => 64) goal (fun _ => le_rfl) (fun t => (normalized t).1)
    (fun t => (normalized t).2) p.prior p.limit
    (fun v _ t y e => some (prefixAt (p.front v) (rebuilt (p.statement v) t y e) t.1))
    p.read p.reads

private def visible (v : V) := reveal (p.statement v) (w v)
private def issue (v : V) (x : Space) (_k : ℕ) (i : Nonce) :=
  prefixAt (p.front v) (sent (p.statement v) (w v) x) i

private def HonestAt := ∀ v, Honest (p.statement v) (w v)
private def machine (v : V) := sample (w v)
private def referenceAt (v : V) := response (plan (w v)) (data (w v))

private theorem sealed_prefix (ok : HonestAt p w) (v : V) (c : Tape) (k : ℕ) (t : Ticket)
    (y : Space) (hit : clip cap (machine w) v c t = some y) :
    image (context p) (visible p w) v (k+1) t y = some (issue p w v c.1 k t.1) := by
  obtain ⟨success,mem⟩ := clipped _ _ _ _ _ hit
  exact congrArg (fun d => some (prefixAt (p.front v) d t.1))
    (accepted_eq _ _ (ok v) c t y success mem)

private theorem reference_prefix (ok : HonestAt p w) (v : V) (c : Tape) (k : ℕ) (t : Ticket)
    (y : Space) (hit : clip cap (referenceAt w) v c t = some y) :
    image (context p) (visible p w) v (k+1) t y =
      some (issue p w v (canonicalStart c.1) k t.1) := by
  obtain ⟨success,mem⟩ := clipped _ _ _ _ _ hit
  exact congrArg (fun d => some (prefixAt (p.front v) d t.1))
    (rebuild_eq _ _ (ok v) (canonicalStart c.1) y t (reference_path _ c t y success mem))

private def referenceInstance (ok : HonestAt p w) :
    Instance LineKey (context p) (visible p w) :=
  Instance.mk (fun v => plan (w v)) (fun v => data (w v))
    (fun v x => issue p w v (canonicalStart x)) (fun _ _ _ _ => rfl)
    (reference_prefix p w ok)

private def fusedRun (ok : HonestAt p w) :
    Run Tape LineKey (context p) (visible p w) :=
  Run.mk (fun v => plan (w v)) (fun v => data (w v))
    (fun v c => issue p w v c.1) (drawTape 64) (machine w)
    (fun v t f => (tape_eq 64 _).trans (sampler (w v) t f)) (fun _ _ _ _ => rfl) (sealed_prefix p w ok)

end
end Whiteout.StepBinding
