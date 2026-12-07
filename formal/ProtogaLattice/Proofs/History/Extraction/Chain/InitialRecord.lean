import Mathlib.Data.Nat.Digits.Lemmas
import ProtogaLattice.Proofs.History.Extraction.Fold.InitialFoldCheck

/-! # Constructing the initial history record from the setup and clear claim
-/

namespace ProtogaLattice.Exec.IVC.AdaptiveFoldGame.InitialHistoryRecord

open Protocols.IVC LaneCost PhysicalBitProgram PhysicalPolynomial InitialFoldCheck
open FoldProjectionMachine (frame)
open CanonicalStageWire (nat)
open PhysicalCanonicalUpdate (activeRecord doneRecord)
open PhysicalOpeningParts (take drop)

attribute [local instance] Circuit.fact_nonSquare_v1

abbrev Input := (s : KeyInput) × Claim s.lane.types s.lane.types.RunningWitness

def claimBits (x : Input) := (CanonicalStageWire.claim x.1.app (List.ofFn x.1.seed)).encode x.2
def source (x : Input) := frame (seedBits x.1.bytes) (claimBits x)
noncomputable def record (x : Input) : AdaptiveChildStage.Record :=
  ⟨x.1,x.2,Pending.start x.1.lane.scheme (fun _ _ w => w) x.2⟩

def claimExpr := Expr.input.snd
def proofExpr := claimExpr.fst.fst.fst
def counterExpr := claimExpr.snd

theorem original (x : Input) : claimExpr.eval (source x) = claimBits x := Split.snd_frame ..

theorem layout (x : Input) : claimBits x = frame (frame (frame
    (seedBits (CompilerModel.optionalBytes x.1.lane.clearProofBytes x.2.proof))
    ((CanonicalStageWire.state x.1.app (List.ofFn x.1.seed)).encode x.2.zn))
    ((CanonicalStageWire.state x.1.app (List.ofFn x.1.seed)).encode x.2.z0)) (nat.encode x.2.steps) := rfl

def query (x : Input) := packet ((nat.encode x.2.steps).take 7) (seedBits x.1.lane.pp)
  (seedBits (CompilerModel.optionalBytes codec.encode (x.2.proof.map (header x.1))))

def queryLimit := 2*7+1+(2*256+1+headerBits)

theorem query_size (x : Input) : (query x).length ≤ queryLimit := by
  have body := congrArg List.length (header_prefix x.1 x.2.proof)
  have maxBody := List.length_take_le (i := headerBits) (l := seedBits (CompilerModel.optionalBytes x.1.lane.clearProofBytes x.2.proof))
  simp only [query,packet,FramedMSIS.frame_length,seedBits_length,SeededRecursiveUpdate.digest_width,
    List.length_take,queryLimit]
  rw [body,seedBits_length] at maxBody
  omega

theorem expression (e : Expr) : Computes source (fun x => e.eval (source x)) :=
  PhysicalPolynomial.affine e.compileAtCost source

attribute [local irreducible] seedBits Computes in
theorem digest : Computes source (fun x => seedBits x.1.lane.pp) := by
  have input (x : Input) : Expr.input.fst.eval (source x) = seedBits x.1.bytes := Split.fst_frame ..
  have h : Computes (fun s : KeyInput => seedBits s.bytes) (fun s => seedBits s.lane.pp) :=
    PhysicalPolynomial.from_bytes (FoldProverSetupDigest.digest.follow SeededRecursiveUpdate.expand_digest)
  exact ((funext input) ▸ expression Expr.input.fst).follow (h.on (fun x : Input => x.1))

theorem query_machine : Computes source query := by
  have counter (x : Input) : (take 7 counterExpr).eval (source x) = (nat.encode x.2.steps).take 7 := by
    simp only [take,Expr.eval.eq_12,counterExpr,Expr.eval.eq_3,original,layout,Split.snd_frame]
  have body (x : Input) : (take headerBits proofExpr).eval (source x) =
      seedBits (CompilerModel.optionalBytes codec.encode (x.2.proof.map (header x.1))) := by
    simp only [take,Expr.eval.eq_12,proofExpr,Expr.eval.eq_2,original,layout,Split.fst_frame]
    exact header_prefix x.1 x.2.proof
  exact ((funext counter) ▸ expression (take 7 counterExpr)).frame
    (digest.frame ((funext body) ▸ expression (take headerBits proofExpr)))

def checkedBits (x : Input) := evaluate (query x)

theorem check_machine : Computes source checkedBits := by
  let table (p : FiniteStageAdvance.Prefix queryLimit) := evaluate p.val
  let bound := Finset.univ.sup (fun p => (table p).length)
  have h := PhysicalUpdateFields.rawLookupMachine (m := bound) table
    (fun p => Finset.le_sup (f := fun p => (table p).length) (Finset.mem_univ p))
  have step := PhysicalPolynomial.affine (c := ⟨_,1,1⟩) h query
  have ok (x : Input) : table (FiniteStageAdvance.take queryLimit (query x)) = checkedBits x := by
    simp only [table,FiniteStageAdvance.take,List.take_of_length_le (query_size x),checkedBits]
  exact query_machine.follow (show Computes query checkedBits from (funext ok) ▸ step)

def outcome (x : Input) := x.2.proof.bind (fun p => checked x.1.lane.pp x.2.steps (header x.1 p))

theorem oversized (x : Input) (large : 64 < x.2.steps) : outcome x = none := by
  cases hp : x.2.proof with
  | none => simp [outcome,hp]
  | some p =>
    simp only [outcome,hp,Option.bind_some,verified]
    cases h : x.1.lane.scheme.verify x.1.lane.scheme.key (x.2.steps-1) p.running p.fresh p.proof with
    | none => rfl
    | some u =>
      have bound := ((x.1.lane.scheme_verify_eq_some_iff_holds (by decide) _ _ _ _ _ _).mp h).1
      change x.2.steps-1 < 64 at bound
      omega

def paired (x : Input) := frame (source x) (checkedBits x)

noncomputable def guarded := Expr.choice
  (.equal (Expr.seq Expr.input.fst counterExpr) (take 7 (Expr.seq Expr.input.fst counterExpr)))
  Expr.input.snd (.const [false])

theorem guarded_eval (x : Input) : guarded.eval (paired x) = verdict x.2.steps (outcome x) := by
  simp only [guarded,Expr.eval,paired,take,Split.fst_frame,Split.snd_frame,counterExpr,
    claimExpr,source,layout,List.headD_cons,decide_eq_true_eq]
  by_cases fits : nat.encode x.2.steps = (nat.encode x.2.steps).take 7
  · rw [ite_eq_left fits]
    unfold checkedBits query
    rw [← fits,evaluate_packet]
    cases h : x.2.proof <;> simp [outcome,h]
  · rw [ite_eq_right fits]
    have large : 64 < x.2.steps := by
      by_contra! small
      apply fits
      apply (List.take_of_length_le _).symm
      change ((Nat.digits 2 x.2.steps).map (· == 1)).length ≤ 7
      rw [List.length_map,Nat.digits_length_le_iff (by decide)]
      omega
    rw [oversized x large]
    rfl

noncomputable def assemble (request reply : Expr) : Expr :=
  let orig := request.snd
  let clear := drop 8 orig.fst.fst.fst
  let predecessor := Expr.frame (.frame reply.tail.fst clear) reply.tail.snd
  let doneValue := doneRecord orig (.const [false,false])
  let active := activeRecord orig orig.snd orig.fst.snd orig.fst.fst.snd (.const [false]) predecessor
  .frame request.fst (.choice reply active doneValue)

def assembled (x : Input) := frame (source x) (verdict x.2.steps (outcome x))

theorem done_bits (x : Input) :
    (assemble Expr.input.fst Expr.input.snd).eval (frame (source x) [false]) =
      frame (seedBits x.1.bytes) ((CanonicalStageWire.stage x.1.app (List.ofFn x.1.seed)).encode
        (x.2,.done (.history []))) := by
  rw [PhysicalStageLayout.stage_history,PhysicalStageLayout.history_nil]
  simp only [assemble,doneRecord,Expr.eval,source,Split.fst_frame,Split.snd_frame,List.headD_cons,
    Bool.false_eq_true,ite_false,claimBits]

theorem active_bits (x : Input) (p : Proof x.1) (present : x.2.proof = some p)
    (u : x.1.lane.types.Running) :
    (assemble Expr.input.fst Expr.input.snd).eval (frame (source x) (verdict x.2.steps (some u))) =
      frame (seedBits x.1.bytes) ((CanonicalStageWire.stage x.1.app (List.ofFn x.1.seed)).encode
        (x.2,.fold x.2.steps x.2.z0 x.2.zn [] ⟨x.2.steps-1,p.running,p.fresh,p.proof,u,p.decider⟩)) := by
  rw [PhysicalStageLayout.stage_fold,PhysicalStageLayout.fold_some,PhysicalStageLayout.foldClaim_encode]
  simp only [assemble,activeRecord,Expr.eval,source,verdict,Split.fst_frame,Split.snd_frame,
    List.headD_cons,ite_true,List.drop_succ_cons,List.drop_zero,PhysicalStageLayout.activeFields,
    drop]
  have tagged : (seedBits (CompilerModel.optionalBytes x.1.lane.clearProofBytes x.2.proof)).drop 8 =
      seedBits (x.1.lane.clearProofBytes p) := by
    rw [present]
    change (seedBits [1] ++ seedBits (x.1.lane.clearProofBytes p)).drop 8 = _
    exact List.drop_left (l₁ := seedBits [1]) (l₂ := seedBits (x.1.lane.clearProofBytes p))
  simp only [layout,Split.fst_frame,Split.snd_frame,tagged]
  rw [PhysicalStageLayout.history_nil,PhysicalStageLayout.claim_encode]
  have acc : (CanonicalStageWire.running x.1.app (List.ofFn x.1.seed)).encode u = seedBits (laneAccBytes u) := by
    apply congrArg seedBits
    rfl
  rw [acc]
  have clear : PhysicalStageLayout.clearFields x.1.app (List.ofFn x.1.seed)
      ⟨x.2.steps-1,p.running,p.fresh,p.proof,u,p.decider⟩ = p := rfl
  rw [clear]

theorem assembled_eval (x : Input) : (assemble Expr.input.fst Expr.input.snd).eval (assembled x) =
    AdaptiveChildStage.bits (record x) := by
  change _ = frame (seedBits x.1.bytes) ((CanonicalStageWire.stage x.1.app (List.ofFn x.1.seed)).encode
    (x.2,Pending.start x.1.lane.scheme (fun _ _ w => w) x.2))
  unfold assembled Pending.start
  cases hp : x.2.proof with
  | none =>
    rw [show outcome x = none by simp [outcome,hp]]
    exact done_bits x
  | some p =>
    have out : outcome x = x.1.lane.scheme.verify x.1.lane.scheme.key (x.2.steps-1) p.running p.fresh p.proof := by
      simp only [outcome,hp,Option.bind_some,verified]
    rw [out]
    cases hv : x.1.lane.scheme.verify x.1.lane.scheme.key (x.2.steps-1) p.running p.fresh p.proof with
    | none => simp only [hv]; exact done_bits x
    | some u => simp only [hv]; exact active_bits x p hp u

attribute [local irreducible] Computes seedBits in
theorem computes : Computes source (AdaptiveChildStage.bits ∘ record) := by
  have keep := expression Expr.input
  have both : Computes source paired := keep.frame check_machine
  have expr (e : Expr) (f : Input → List Bool) : Computes f (fun x => e.eval (f x)) :=
    PhysicalPolynomial.affine e.compileAtCost f
  have reply := (funext guarded_eval) ▸ expr guarded paired
  have root : Computes source assembled := keep.frame (both.follow reply)
  have finish := (funext assembled_eval) ▸ expr (assemble Expr.input.fst Expr.input.snd) assembled
  exact root.follow finish

end ProtogaLattice.Exec.IVC.AdaptiveFoldGame.InitialHistoryRecord
