import ProtogaLattice.Proofs.IVC.Scheme.Update.Registered.Time

/-!
# Total transitions for successive registered recursive updates

HyperNova Definition 11(iv). Each invocation starts with its complete serialized request.
The next request carries the preceding output as its prior proof.
-/

namespace ProtogaLattice.Exec.IVC.LaneCost.RegisteredUpdateSequence
open RegisteredUpdateTime
open Protocols.IVC CompilerModel Turing BytePipeline
open Circuit
attribute [local instance] fact_nonSquare_v1

def advance {c : Configuration} (u : UpdateArgs c.lane) (nextAdvice : Fin c.lane.ww → Fin Params.v1Modulus) :
    UpdateArgs c.lane :=
  { u with
    i := u.i+1
    zi := c.lane.F u.zi u.advice
    advice := nextAdvice
    prior := c.lane.extendPrefix (v1LaneLayout c.h8 c.seed c.block c.spans) u.i u.z0 u.zi u.prior u.advice }

theorem prior_link {c : Configuration} (u : UpdateArgs c.lane) (ω : Fin c.lane.ww → Fin Params.v1Modulus) :
    (Update.nextBytes ⟨c,u⟩) <:+ (Update.inputBytes ⟨c,advance u ω⟩) :=
  ⟨_,rfl⟩

theorem advance_accepted {c : Configuration} (r : Request c) (ω : Fin c.lane.ww → Fin Params.v1Modulus)
    (cap : r.val.i+1 < 64) (valid : c.lane.valid (c.lane.F r.val.zi r.val.advice) ω) :
    Update.Accepted ⟨c,advance r.val ω⟩ := by
  obtain ⟨seed,_,ok,step⟩ := r.property
  exact ⟨seed,cap,v1Prefix_accepts c.h8 c.seed c.block c.spans c.fits c.span _ r.property.2.1 _ _ _ ok _ step,valid⟩

def requests {c : Configuration} (u : UpdateArgs c.lane) : List (Fin c.lane.ww → Fin Params.v1Modulus) → List (UpdateArgs c.lane)
  | [] => [u]
  | ω :: ws => u :: requests (advance u ω) ws

def ValidAdvice {c : Configuration} (u : UpdateArgs c.lane) : List (Fin c.lane.ww → Fin Params.v1Modulus) → Prop
  | [] => True
  | ω :: ws => c.lane.valid (c.lane.F u.zi u.advice) ω ∧ ValidAdvice (advance u ω) ws

theorem requests_accepted {c : Configuration} (r : Request c) (ws : List (Fin c.lane.ww → Fin Params.v1Modulus))
    (cap : r.val.i + ws.length < 64) (valid : ValidAdvice r.val ws) :
    ∀ u ∈ requests r.val ws, Update.Accepted ⟨c,u⟩ := by
  induction ws generalizing r with
  | nil =>
    intro u hu
    obtain rfl := List.mem_singleton.mp hu
    exact r.property
  | cons ω ws ih =>
    simp only [requests,List.mem_cons,forall_eq_or_imp]
    refine ⟨r.property,?_⟩
    have tail := ih ⟨advance r.val ω,advance_accepted r ω (by simp at cap; omega) valid.1⟩
    exact tail (by change r.val.i+1+ws.length < 64; simp at cap; omega) valid.2

def TimedCalls (m : Routine) (c : Configuration) (rs : List (UpdateArgs c.lane)) : Prop :=
  ∃ runs : (i : Fin rs.length) → TM2Outputs m.machine (Update.inputBytes ⟨c,rs[i]⟩)
      (some (Update.nextBytes ⟨c,rs[i]⟩)),
    ∑ i, (runs i).steps ≤ 27 * (∑ i : Fin rs.length, (Update.inputBytes ⟨c,rs[i]⟩).length) + 19 * rs.length

theorem sequence_time (c : Configuration) :
    ∃ m : Routine, controlSize m.machine ≤ control c ∧ ∀ (r : Request c) ws,
      r.val.i + ws.length < 64 → ValidAdvice r.val ws → TimedCalls m c (requests r.val ws) := by
  obtain ⟨m,size,run⟩ := affine c
  refine ⟨m,size,?_⟩
  intro r ws cap valid
  let rs := requests r.val ws
  have acceptedAt (i : Fin rs.length) : Update.Accepted ⟨c,rs[i]⟩ :=
    requests_accepted r ws cap valid _ (List.getElem_mem ..)
  let times (i : Fin rs.length) := (run ⟨rs[i],acceptedAt i⟩).some
  refine ⟨fun i => (times i).toTM2Outputs,?_⟩
  calc
    _ ≤ ∑ i : Fin rs.length, (27*(Update.inputBytes ⟨c,rs[i]⟩).length + 19) :=
      Finset.sum_le_sum fun i _ => (times i).steps_le_m
    _ = _ := by simp only [Finset.sum_add_distrib,←Finset.mul_sum,Finset.sum_const,Finset.card_univ,
      Fintype.card_fin,nsmul_eq_mul,Nat.cast_id,rs]; omega
end ProtogaLattice.Exec.IVC.LaneCost.RegisteredUpdateSequence
