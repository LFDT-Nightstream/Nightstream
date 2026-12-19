import W22AuthorizedSetup
import W24FactoredScan

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 1000000
set_option synthInstance.maxSize 512

namespace ProtogaLattice.Akita.Automatic.Authorized.DirectReplay

open Exec Exec.IVC Exec.IVC.Lane Exec.IVC.DirectFresh
open Fresh24.Early.Transcript Fresh24.Factored
open NightstreamFPrime.Spec.Compression.Game (Move)

attribute [local instance] Circuit.fact_nonSquare_v1
attribute [local irreducible] scan
local notation "E" => Fq2 Memory.fieldModulus 2

abbrev File := DirectFile.File 3 DirectFile.live DirectFile.valid22
abbrev width := Compiled.grouping.n

structure Draws where
  alpha : (g : Fin 2) → Fin (width g) → E
  gamma : Fin 2 → E
  beta : Fin 2 → E
  fresh : (g : Fin 2) → Fin (width g) → E
  omega : E
  mu : E
  main : Fin 22 → E

def freshStage (g : Fin 2) (i : Fin (width g)) : Fin 71 :=
  ⟨(if g = 0 then 3 else 27) + i.val, by
    have hi : i.val < 21 := i.isLt.trans_le (by fin_cases g <;> decide)
    split <;> omega⟩

def mainStage (i : Fin 22) : Fin 71 := ⟨49 + i.val, by omega⟩

def ofAnswers (y : Fin 71 → ℕ → E) : Draws where
  alpha g i := y (if g = 0 then 0 else 24) i.val
  gamma g := y (if g = 0 then 1 else 25) 0
  beta g := y (if g = 0 then 2 else 26) 0
  fresh g i := y (freshStage g i) 0
  omega := y 47 0
  mu := y 48 0
  main i := y (mainStage i) 0

variable (d : Setup) (a : Seed) (o : Outputs) (f : File) (x : Draws) (h : f.main.1.val = 22)

def output : W22.Public.Output ((registry d).direct a) :=
  fun c => asRun c (job d c) (o c)

def input : W22.Public.Input ((registry d).direct a) := f.input

noncomputable def descriptor :=
  W22.Early.describe (W22.Public.register ((registry d).direct a) (output d a o) (input d a f))

def tail (g : Fin 2) (i : Fin (width g)) : Fin 7 → E :=
  f.fresh ⟨(if g = 0 then 0 else 21) + i.val, by
    change _ < 41
    fin_cases g
    · have hi : i.val < 21 := i.isLt
      change 0 + i.val < 41; omega
    · have hi : i.val < 20 := i.isLt
      change 21 + i.val < 41; omega⟩

def batch (g : Fin 2) :=
  scan (fun i => freshRow (x.alpha g i) (x.fresh g i) (tail f g i)) 0

def claimedSum (named : Fin 3 → Fin 5 → E) (omega mu : E) :=
  ∑ c : Fin 3, (∑ e : Fin 5, named c e * omega ^ e.val) * mu ^ c.val

def scalarBatch (h : f.main.1.val = 22) :=
  scan (fun i => scalarRow (x.main i) (f.main.2 (Fin.cast h.symm i)))
    (claimedSum f.named x.omega x.mu)

def freshTrace (g : Fin 2) : BatchTrace (width g) 8 where
  α := x.alpha g
  γ := x.gamma g
  β := x.beta g
  wireRows := List.ofFn fun i => ⟨8, le_rfl, (batch f x g).1 i, x.fresh g i⟩
  count := List.length_ofFn

noncomputable def transcript (h : f.main.1.val = 22) : W22.Early.Data (descriptor d a o f) where
  fresh := freshTrace f x
  named := f.named
  ω := x.omega
  μ := x.mu
  main := List.ofFn fun i => ((scalarBatch f x h).1 i, x.main i)
  mainLength := List.length_ofFn

def last (g : Fin 2) := (batch f x g).2

def result : BatchResults (descriptor d a o f).batches :=
  fun g => (x.alpha g, x.gamma g, x.beta g, List.ofFn (x.fresh g), last f x g)

noncomputable def weight :=
  let r := descriptor d a o f
  Compression.Lib.mle (List.ofFn x.main)
    (combinedG (scalarWeights r.batches r.split.group r.weights (result d a o f x)) x.omega x.mu)

noncomputable def verify (h : f.main.1.val = 22) : Bool :=
  decide ((∀ g : Fin 2, last f x g = DirectFresh.terminal (descriptor d a o f |>.batches g)
    (result d a o f x g) f.named) ∧ (scalarBatch f x h).2 = f.witnessValue * weight d a o f x)

theorem fresh_check (g : Fin 2) :
    checkWire (freshTrace f x g).wireRows 0 = some (last f x g) :=
  scan_wire (fun i => freshRow (x.alpha g i) (x.fresh g i) (tail f g i)) 0 le_rfl

theorem scalar_check :
    check (transcript d a o f x h).main (combinedClaim f.named x.omega x.mu) =
      some (scalarBatch f x h).2 :=
  scan_check (fun i => scalarRow (x.main i) (f.main.2 (Fin.cast h.symm i)))
    (claimedSum f.named x.omega x.mu)

theorem point : (transcript d a o f x h).point = List.ofFn x.main := by
  simp [W22.Early.Data.point, transcript]

theorem fresh_out (g : Fin 2) :
    (freshTrace f x g).out (last f x g) =
      (x.alpha g, x.gamma g, x.beta g, List.ofFn (x.fresh g), last f x g) := by
  simp [freshTrace, BatchTrace.out, BatchTrace.rows, Function.comp_def]

theorem result_eq :
    (transcript d a o f x h).result (last f x) = result d a o f x := by
  funext g
  exact fresh_out f x g

theorem weight_eq :
    (transcript d a o f x h).weight (last f x) = weight d a o f x := by
  unfold W22.Early.Data.weight
  rw [result_eq, point]
  rfl

theorem verify_iff :
    verify d a o f x h = true ↔ (transcript d a o f x h).Checked f.witnessValue := by
  rw [verify, decide_eq_true_eq]
  constructor
  · rintro ⟨terminals, main⟩
    refine ⟨last f x, fresh_check f x, ?_, ?_⟩
    · rw [result_eq]
      exact terminals
    · rw [weight_eq, ← main]
      exact scalar_check d a o f x h
  · rintro ⟨out, valid, terminals, main⟩
    have eq : out = last f x := funext fun g =>
      Option.some.inj ((valid g).symm.trans (fresh_check f x g))
    subst out
    rw [result_eq] at terminals
    rw [weight_eq] at main
    exact ⟨terminals, Option.some.inj ((scalar_check d a o f x h).symm.trans main)⟩

theorem checked (ok : verify d a o f x h = true) :
    (transcript d a o f x h).Checked f.witnessValue :=
  (verify_iff d a o f x h).mp ok

def freshPath (g : Fin 2) : List Move :=
  .draw (x.alpha g) :: .draw (x.gamma g) :: .draw (x.beta g) ::
    roundPath (List.ofFn fun i => ((batch f x g).1 i, x.fresh g i))

private theorem full_width (v : Fin 9 → E) (r : E) :
    (⟨8, le_rfl, v, r⟩ : WireRound E 8).padded = v := by
  funext i
  fin_cases i <;> simp [WireRound.padded, WireRound.raw, List.rightpad]

theorem fresh_path (g : Fin 2) : (freshTrace f x g).path = freshPath f x g := by
  simp [freshTrace, BatchTrace.path, BatchTrace.rows, freshPath, Function.comp_def, full_width]

theorem path : (transcript d a o f x h).path =
    freshPath f x 0 ++ freshPath f x 1 ++
      .recv f.named :: .draw x.omega :: .draw x.mu ::
      roundPath (List.ofFn fun i => ((scalarBatch f x h).1 i, x.main i)) := by
  have groups : (List.ofFn fun g => (freshTrace f x g).path).flatten =
      freshPath f x 0 ++ freshPath f x 1 := by
    rw [List.ofFn_succ, List.ofFn_succ, List.ofFn_zero, List.flatten_cons, List.flatten_cons,
      List.flatten_nil, List.append_nil, fresh_path, fresh_path]
    rfl
  exact congrArg (· ++ _) groups

private theorem scan_causal {n k : ℕ} (r s : Fin n → Row E k) (v : E) (i : Fin n)
    (prev : ∀ j, j < i → r j = s j) (now : (r i).coeff = (s i).coeff) :
    (scan r v).1 i = (scan s v).1 i := by
  induction n generalizing v with
  | zero => exact i.elim0
  | succ n ih =>
    cases i using Fin.cases with
    | zero => simp only [scan, Fin.cons_zero, now]
    | succ i =>
      simp only [scan, Fin.cons_succ, prev 0 (Fin.succ_pos i)]
      exact ih (fun j => r j.succ) (fun j => s j.succ) _ i
        (fun j hj => prev j.succ (Fin.succ_lt_succ_iff.mpr hj)) now

variable {y z : Fin 71 → ℕ → E}

theorem fresh_causal (g : Fin 2) (i : Fin (width g))
    (before : ∀ j, j < freshStage g i → y j = z j) :
    (batch f (ofAnswers y) g).1 i = (batch f (ofAnswers z) g).1 i := by
  have alpha : (ofAnswers y).alpha g = (ofAnswers z).alpha g := by
    funext l
    apply congrFun (before _ _) l.val
    change (if g = 0 then (0 : Fin 71) else 24).val < (if g = 0 then 3 else 27) + i.val
    split <;> simp; omega
  unfold batch
  rw [alpha]
  apply scan_causal
  · intro j hj
    have earlier : freshStage g j < freshStage g i := Nat.add_lt_add_left hj _
    simp only [ofAnswers, before _ earlier]
  · rfl

theorem scalar_causal (i : Fin 22)
    (before : ∀ j, j < mainStage i → y j = z j) :
    (scalarBatch f (ofAnswers y) h).1 i = (scalarBatch f (ofAnswers z) h).1 i := by
  have omegaEq : (ofAnswers y).omega = (ofAnswers z).omega :=
    congrFun (before 47 (by change 47 < 49 + i.val; omega)) 0
  have muEq : (ofAnswers y).mu = (ofAnswers z).mu :=
    congrFun (before 48 (by change 48 < 49 + i.val; omega)) 0
  unfold scalarBatch
  rw [omegaEq, muEq]
  apply scan_causal
  · intro j hj
    have earlier : mainStage j < mainStage i := Nat.add_lt_add_left hj _
    simp only [ofAnswers, before _ earlier]
  · rfl

def freshStages (g : Fin 2) : Fin (3 + width g) → List Move :=
  Fin.append ![[.draw (x.alpha g)], [.draw (x.gamma g)], [.draw (x.beta g)]]
    fun i => [.recv ((batch f x g).1 i), .draw (x.fresh g i)]

def stage (h : f.main.1.val = 22) : Fin 71 → List Move :=
  Fin.append (Fin.append (Fin.append (freshStages f x 0) (freshStages f x 1))
    ![[.recv f.named, .draw x.omega], [.draw x.mu]])
    fun i => [.recv ((scalarBatch f x h).1 i), .draw (x.main i)]

theorem stage_fresh (g : Fin 2) (i : Fin (width g)) :
    stage f x h (freshStage g i) = [.recv ((batch f x g).1 i), .draw (x.fresh g i)] := by
  fin_cases g
  · change Fin 21 at i
    fin_cases i <;> rfl
  · change Fin 20 at i
    fin_cases i <;> rfl

theorem stage_named : stage f x h 47 = [.recv f.named, .draw x.omega] := rfl

theorem stage_main (i : Fin 22) :
    stage f x h (mainStage i) = [.recv ((scalarBatch f x h).1 i), .draw (x.main i)] :=
  Fin.append_right _ _ i

theorem fresh_stages (g : Fin 2) :
    (List.ofFn (freshStages f x g)).flatten = freshPath f x g := by
  rw [freshStages, List.ofFn_fin_append, List.flatten_append]
  simp only [freshPath, roundPath, List.map_ofFn, Function.comp_def]
  rfl

theorem path_stages :
    (transcript d a o f x h).path = (List.ofFn (stage f x h)).flatten := by
  rw [path, stage]
  simp only [List.append_assoc, roundPath, List.map_ofFn, Function.comp_def]
  rfl

end ProtogaLattice.Akita.Automatic.Authorized.DirectReplay

#audit_axioms ProtogaLattice.Akita.Automatic.Authorized.DirectReplay.fresh_check
#audit_axioms ProtogaLattice.Akita.Automatic.Authorized.DirectReplay.scalar_check
#audit_axioms ProtogaLattice.Akita.Automatic.Authorized.DirectReplay.point
#audit_axioms ProtogaLattice.Akita.Automatic.Authorized.DirectReplay.result_eq
#audit_axioms ProtogaLattice.Akita.Automatic.Authorized.DirectReplay.weight_eq
#audit_axioms ProtogaLattice.Akita.Automatic.Authorized.DirectReplay.verify_iff
#audit_axioms ProtogaLattice.Akita.Automatic.Authorized.DirectReplay.checked
#audit_axioms ProtogaLattice.Akita.Automatic.Authorized.DirectReplay.fresh_path
#audit_axioms ProtogaLattice.Akita.Automatic.Authorized.DirectReplay.path
#audit_axioms ProtogaLattice.Akita.Automatic.Authorized.DirectReplay.fresh_causal
#audit_axioms ProtogaLattice.Akita.Automatic.Authorized.DirectReplay.scalar_causal
#audit_axioms ProtogaLattice.Akita.Automatic.Authorized.DirectReplay.stage_fresh
#audit_axioms ProtogaLattice.Akita.Automatic.Authorized.DirectReplay.stage_named
#audit_axioms ProtogaLattice.Akita.Automatic.Authorized.DirectReplay.stage_main
#audit_axioms ProtogaLattice.Akita.Automatic.Authorized.DirectReplay.fresh_stages
#audit_axioms ProtogaLattice.Akita.Automatic.Authorized.DirectReplay.path_stages
