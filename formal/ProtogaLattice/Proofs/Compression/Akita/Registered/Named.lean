import ProtogaLattice.Implementation.Compression.Akita.Registered.Named
import ProtogaLattice.Proofs.Compression.Akita.Registered.Layout

/-! # The executable kind-15 named checks on the registered verifier's own statement -/

namespace ProtogaLattice.Exec.IVC.Lane.RegisteredLayout

open Circuit CompressedArgument CompressedVerifiedFile RegisteredReplay Compress Compression.Verifier
attribute [local instance] fact_nonSquare_v1
attribute [local irreducible] Duplex.hash LaneIVC.pp deriveKey ScheduledFile.pinnedSeed
set_option maxRecDepth 4096

variable {e k : ℕ} (h8 : 4+4 < 2^e) (B : Fin k → Block Params.v1Modulus 4)
  (spans : Fin k → List Span) (st : Fin k → CompressedPrefix.Statement)

local notation "seed" => ScheduledFile.pinnedSeed
local notation "cfg" => (setup h8 B spans)
local notation "ns" => (CompressedPrefix.Statement.steps ∘ st)
local notation "runsOf" => File.runs st h8 seed B spans
local notation "pathOf" => File.path st h8 seed B spans cfg rfl rfl

noncomputable def inputs (c : Fin k) : LaneData e :=
  let X := v1Runs h8 seed B spans c
  ⟨X.dk.cs,rfl,spans c,X.ppElems⟩

theorem point_roundtrip {n : ℕ} (r : Fin n → E) :
    pointFn n (List.ofFn r) = r :=
  List.ofFn_injective (ofFn_pointFn List.length_ofFn)

variable (f : File st)
local notation "values" => Replay.statement h8 seed B spans cfg (runsOf f) f.arg (pathOf f)
local notation "out" => Replay.freshOutput h8 seed B spans cfg (runsOf f) f.arg (pathOf f)

theorem fresh_values (c : Fin k) :
    publicValues (inputs h8 B spans c) (st c) (f.parts c) =
      ((runsOf f) c).fresh.2 := by
  funext j
  rfl

theorem claim_iff (i : Fin (claimCount ns)) (c : Fin k) (b : Bool)
    (atClaim : claimAt ns i = (c,b)) :
    checkClaim (inputs h8 B spans c) (st c) (f.parts c) (f.arg.named i) (f.draws.fresh c)
      (lastRound (f.arg.fresh c) (f.draws.fresh c).rho) b = true ↔
      CompressSetup.ClaimOK (runsOf f) out (c,b) (values i) := by
  have point : (values i).point = List.ofFn (CompressSetup.claimPoint (runsOf f) out (c,b)) :=
    congrArg (fun j => List.ofFn (CompressSetup.claimPoint (runsOf f) out j)) atClaim
  have commit (j : ℕ) (hj : j < 17) (h : ℕ) :
      (values i).commitment j h = cells (lv:=6) (CompressSetup.claimCm (runsOf f) (c,b) ⟨j,hj⟩) h := by
    change (if a : j < 17 then
      cells (lv:=6) (CompressSetup.claimCm (runsOf f) (claimAt ns i) ⟨j,a⟩) h else 0) = _
    rw [dite_eq_left hj, atClaim]
  have key (h : Fin 64) : (values i).evalK h = f.arg.named i 0 h := by
    change (if a : h.val < 64 then f.arg.named i 0 ⟨h.val,a⟩ else 0) = _
    rw [dite_eq_left h.isLt]
  have matrix (m : Fin 4) (h : Fin 64) : (values i).evalA m h = f.arg.named i m.succ h := by
    change (if a : m.val < 4 ∧ h.val < 64 then f.arg.named i ⟨m.val+1,by omega⟩ ⟨h.val,a.2⟩ else 0) = _
    rw [dite_eq_left (And.intro m.isLt h.isLt)]
    rfl
  cases b with
  | false =>
    let d := f.draws.fresh c
    let D := inputs h8 B spans c
    change (values i).point = List.ofFn (pointFn 25 (List.ofFn d.rho)) at point
    rw [point_roundtrip] at point
    let last := lastRound (f.arg.fresh c) d.rho
    have check := fresh_iff D.cs (publicValues D (st c) (f.parts c)) d (f.arg.named i)
      last (values i) (f.parts c).commitment
      (fun j hj h _ => commit j hj h) point (key 0) (fun m => matrix m 0)
    rw [← point_roundtrip d.rho] at check
    have pub : publicValues D (st c) (f.parts c) = ((runsOf f) c).fresh.2 :=
      fresh_values h8 B spans st f c
    rw [pub] at check
    simp only [checkClaim,Bool.false_eq_true,ite_false,withTab]
    rw [pub]
    exact check
  | true =>
    let D := inputs h8 B spans c
    simp only [checkClaim,ite_true,withTab]
    refine running_iff (Protocols.binBits (by decide)) (f.parts c).running (f.arg.named i)
      (constantColumn D.cs (f.parts c).running.r) (D.cs.toSpec.priv D.cs.pubSet)
      (values i) ?_ point key matrix (constantColumn_eq _ _)
    intro j hj h hh
    rw [commit j hj, cells, dite_eq_left (show h < 2^6 from hh)]
    exact congrFun (RqC.cf_toRq ((f.parts c).running.cm ⟨j,hj⟩)) ⟨h,hh⟩

theorem named_iff :
    namedChecks (inputs h8 B spans) f = true ↔ CompressSetup.Checks (runsOf f) out values := by
  rw [namedChecks,decide_eq_true_eq]
  refine forall_congr' fun i => ?_
  exact claim_iff h8 B spans st f i (claimAt ns i).1 (claimAt ns i).2 rfl

end ProtogaLattice.Exec.IVC.Lane.RegisteredLayout
