import Mathlib.Tactic.DSimpPercent
import ProtogaLattice.Proofs.FPrime.V1
import ProtogaLattice.Proofs.FPrime.ChallengeBind
import ProtogaLattice.Implementation.Folding.Lane.Computation.RadixLayout
import ProtogaLattice.Spec.Parameters.V2Key28

/-! # Executable augmented circuit with four bounded nonces -/

namespace ProtogaLattice.Exec.Circuit

open ProtogaLattice.Exec.IVC ProtogaLattice.Relations

local notation "Q" => Params.v1Modulus
attribute [local instance high] neZero_64
attribute [local instance] fact_nonSquare_v1

abbrev Key28Shape (ℓz : ℕ) := LaneIVC Q 2 64 64 16 6 18 ℓz 4 3 1

namespace Key28

variable {ℓz : ℕ} (X : Key28Shape ℓz)

def slot := (laneInSlot X).pair ((linSlot.vec 1).vec 4)

def aux : Fin 4 → Fin 1 → Lin Q := ((slot X).forms 0).2

def gadget (ys : List (Lin Q)) (a : Fin 1 → Lin Q) :=
  boundedNonceFC 27 8 (by decide) (boundedNonceSeed ys) (a 0) (by decide) (by decide)

def transcript (inp : LaneFInput X) (dig : List (Lin Q)) :
    FormalCircuit Q (LStackChallenges Q 64 6 (6 + 18) 3) :=
  let kh := mergedKh X.b X.dk.cs.degree
  let π := inp.π
  (opsFC (RoK.Duplex.init (rootForms (Duplex.tag domainLabel X.params
      (boundedStackStepPattern 1 64 16 6 18 kh kh 6 3 1 X.dk.cs.w))))
    (boundedStackOps (aux X) (laneStmtForms inp.stmt dig) (stackMsgForms π) (stackValueForms π)
      (stackClaimForms π) (vecForms π.F) 6 24 3)).andThen fun o =>
  (gadget (o.1.getD 28 []) (aux X 0)).andThen fun σ =>
  (gadget (o.1.getD 29 []) (aux X 1)).andThen fun δ =>
  (gadget (o.1.getD 30 []) (aux X 2)).andThen fun αF =>
  (gadget (o.1.getD 31 []) (aux X 3)).mapOut fun c =>
    ⟨fun i => pairL (o.1.getD 0 []) i, fun i => pairL (o.1.getD 1 []) i, pairL (o.1.getD 2 []) 0,
      fun i => pairL (o.1.getD (3 + i) []) 0, fun i => pairL (o.1.getD 27 []) i, σ, δ, αF, c⟩

def verifier (inp : LaneFInput X) (dig : List (Lin Q)) (e : Lin Q) :=
  let x := inp.stmt
  let π := inp.π
  (transcript X inp dig).andThen fun ch =>
  (laneCheckFC 2 (v1_twoN_lt le_rfl) X.idx X.bits X.b X.dk.cs e x.state x.acc ch.α ch.βlo ch.γ
    ch.ρ ch.lam π.msgs π.v1 π.v0 π.Y1 π.Y0).andThen fun μK =>
  laneFoldFC (v1_twoN_lt le_rfl) x.acc.cm x.fresh x.acc.u π.Y0 π.Y1 ch.σ ch.δ ch.αF ch.c π.F
    ch.ρ ch.lam μK.1 μK.2

def foldStep (inp : LaneFInput X) (zf : Lin Q) :=
  (laneAccDigestFC X.params inp.U).andThen fun dig =>
  (verifier X inp dig (Lin.ofConst 1 - zf)).andThen fun V =>
  (laneAccScaleFC (Lin.ofConst 1 - zf) V).mapOut fun U' => (dig, U')

def circuit (inp : LaneFInput X) : FormalCircuit Q (LaneFOutput X) :=
  (iterGuardFC 6 v1_hk inp.iter).andThen fun zf =>
  (foldStep X inp zf).andThen fun f =>
  laneHashesFC X inp zf f.1 f.2

variable {α β : Type}

def seqProgram (p : Program Q α) (f : α → Program Q β) : Program Q β := fun n =>
  let a := p n
  let b := f a.1 a.2.1
  (b.1, b.2.1, a.2.2 ++ b.2.2)

def mapProgram (p : Program Q α) (f : α → β) : Program Q β := fun n =>
  let a := p n
  (f a.1, a.2.1, a.2.2)

theorem andThen_main (p : FormalCircuit Q α) (f : α → FormalCircuit Q β) :
    (p.andThen f).main = seqProgram p.main (fun x => (f x).main) := rfl

theorem mapOut_main (p : FormalCircuit Q α) (f : α → β) :
    (p.mapOut f).main = mapProgram p.main f := rfl

theorem draw_main (xs : Fin 5 → Lin Q) :
    (CompactSampler.drawFC xs).main =
      seqProgram (canonical (xs 0)) (fun s =>
      seqProgram (canonical (xs 1)) (fun _ =>
      seqProgram (canonical (xs 2)) (fun _ =>
      seqProgram (canonical (xs 3)) (fun _ =>
      seqProgram (canonical (xs 4)) (fun _ => CompactSampler.wide xs s))))) := rfl

def nonceProgram (ys : List (Lin Q)) (a : Fin 1 → Lin Q) : Program Q (RLin Q 64) := fun n =>
  dsimp% only [boundedNonceProgram, challengeBindFC, andThen_main, draw_main]
    (boundedNonceProgram 27 8 (by decide) (boundedNonceSeed ys) (a 0) n)

theorem gadget_main (ys : List (Lin Q)) (a : Fin 1 → Lin Q) :
    (gadget ys a).main = nonceProgram ys a := rfl

def program (i : LaneFInput X) : Program Q (LaneFOutput X) :=
  dsimp% only [circuit, foldStep, verifier, transcript, andThen_main, mapOut_main, gadget_main] (circuit X i).main

def ops := (program X (laneInputForms X)).ops (slot X).width

end Key28
end ProtogaLattice.Exec.Circuit
