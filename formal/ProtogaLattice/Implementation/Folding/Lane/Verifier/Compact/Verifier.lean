import ProtogaLattice.Implementation.IVC.Verifier.Key.CCS.Assembly
import ProtogaLattice.Proofs.Security.StateHash.Lane

/-!
# The online fold verifier on a fixed CCS and the original parameter digest
-/

namespace ProtogaLattice.Exec.IVC.LaneCost.VerifierCompact

open Protocols.IVC Circuit CompilerModel Math

attribute [local instance] fact_nonSquare_v1


section Widen

variable {q r N M κ ℓ₀ ℓ₁ ℓz ℓz' s ℓ₂ t : ℕ}
  [Fact q.Prime] [Fact (NonSquare q r)] [NeZero N]

theorem pub_pad {k : ℕ} (C : FqCCS q (2^k) (2^ℓz) s) (h : 2^ℓz ≤ 2^ℓz')
    (x : Fin (C.w+C.w) → Fin q) (u : Fin k → Fq2 q r) (l : Fin s) :
    pubValC (C.padCols h) x u l = pubValC C x u l := by
  unfold pubValC
  change (((C.mats l).map _).filter _).foldr _ _ = _
  rw [List.filter_map]
  change ((C.mats l).filter (fun c => C.isPub c.col) |>.map _).foldr _ _ = _
  rw [List.foldr_map]
  rfl

set_option maxHeartbeats 1000000 in
theorem verify_pad (xof : LaneHash q r N κ ℓ₀ ℓ₁ s ℓ₂ t)
    (C : FqCCS q (2^(ℓ₀+ℓ₁)) (2^ℓz) s) (h : 2^ℓz ≤ 2^ℓz') (b L : ℕ)
    (idx : (Fin ℓ₀ → Bool) ≃ Fin M) (bits : Fin (s+2) ↪ (Fin ℓ₂ → Bool))
    (st : LaneStatement q r N κ ℓ₀ ℓ₁ s ℓ₂ t C.w) (bs : List UInt8) :
    laneFsVerify xof (C.padCols h) b L idx bits st bs = laneFsVerify xof C b L idx bits st bs := by
  have holds : laneHolds (κ:=κ) (N:=N) (t:=t) (r:=r) idx bits b (C.padCols h) =
      laneHolds idx bits b C := by
    funext x acc α β γ ρ lam ms v1 v0 y1 y0
    have values : pubValC (C.padCols h) x ρ = pubValC C x ρ :=
      funext (pub_pad C h x ρ)
    have combine : combineC (r:=r) (C.padCols h) = combineC C := rfl
    unfold laneHolds laneFinalVC
    simp only [values, combine]
  have degree : (C.padCols h).degree = C.degree := rfl
  simp only [laneFsVerify, laneFsCheck, degree, holds]
  dsimp only [FqCCS.degree, FqCCS.padCols]
  cases decodeStackProof (q:=q) (r:=r) N ℓ₀ ℓ₁
    (mergedKh b ((C.terms.map fun a => a.2.length).foldr max 0))
    (mergedKh b ((C.terms.map fun a => a.2.length).foldr max 0)) (s+2) t bs <;> rfl

end Widen

abbrev Fresh := Fin 17 → RqC Q 64
abbrev State := Fin 8 → Fin Q

def cs : FqCCS Q (2^(6+19)) (2^17) 4 := linkedCCS (2^(6+19)) 4 [] (2^17)
def idx := binEquiv 6
def selectors : Fin (4+2) ↪ (Fin 3 → Bool) := Protocols.binBits (by decide)

def verify (pp : List UInt8) (index : Fin 65) (acc : Acc) (fresh : Fresh) (x : State)
    (message : List UInt8) : List UInt8 :=
  match laneFsVerify hash cs 2 64 idx selectors ⟨pp,index,acc,fresh,x⟩ message with
  | none => [0]
  | some (out, i) => 1 :: laneAccBytes out ++ bits [i]

theorem shape (s : KeyInput) :
    linkedCCS (q:=Q) (2^(6+19)) 4 [] (2^s.app.logCols) = cs.padCols (KeyCCSAssembly.fits s) := by
  unfold cs
  simp only [linkedCCS, List.map_nil, List.append_nil, compile_eq]
  exact compileCells_padCols (KeyCCSAssembly.fits s) (by decide) 4 _
    fun r h => (linkRows_dependsBelow 4 r h).mono (by decide)

set_option maxRecDepth 10000 in
set_option maxHeartbeats 1000000 in
theorem check_fold (s : KeyInput) (st : LaneStatement Q 2 64 17 6 19 4 3 1 4) (message : List UInt8) :
    laneFsVerify s.lane.xof s.lane.dk.cs s.lane.b s.lane.L s.lane.idx s.lane.bits st message =
      laneFsVerify hash cs 2 64 idx selectors st message := by
  let X := v1LaneBase s.app.room (List.ofFn s.seed) s.app.block s.app.spans
  let rows := assemble (laneFprimeRowsOf X s.app.room 6 v1_hk) (laneZiColumn X) (laneFprimeEnd X s.app.room 6 v1_hk) X.app
  change laneFsVerify hash (linkedCCS (2^(6+19)) 4 rows (2^s.app.logCols)) 2 64 idx selectors st message = _
  rw [laneFsVerify_linkedCCS]
  let go (C : FqCCS Q (2^(6+19)) (2^s.app.logCols) 4) (w : C.w=4) :=
    laneFsVerify hash C 2 64 idx selectors (cast (congrArg (LaneStatement Q 2 64 17 6 19 4 3 1) w.symm) st) message
  have switch : go (linkedCCS _ 4 [] _) rfl = go (cs.padCols (KeyCCSAssembly.fits s)) rfl := by
    have same (C D : FqCCS Q (2^(6+19)) (2^s.app.logCols) 4)
        (cw : C.w=4) (dw : D.w=4) (eq : C=D) : go C cw = go D dw := by
      subst D
      rfl
    exact same _ _ rfl rfl (shape s)
  change go (linkedCCS _ 4 [] _) rfl = _
  rw [switch]
  unfold go
  exact verify_pad (ℓz:=17) (ℓz':=s.app.logCols) hash cs (KeyCCSAssembly.fits s) 2 64 idx selectors st message

theorem check_output (c : Check) :
    c.output = verify c.1.lane.pp c.2.index c.2.running c.2.fresh.1 c.2.fresh.2 c.2.message := by
  let st : LaneStatement Q 2 64 17 6 19 4 3 1 4 :=
    ⟨c.1.lane.pp,c.2.index,c.2.running,c.2.fresh.1,c.2.fresh.2⟩
  let output : Option (Acc × ℕ) → List UInt8 := fun o => match o with
    | none => [0]
    | some (acc,i) => 1 :: laneAccBytes acc ++ bits [i]
  exact congrArg output (check_fold c.1 st c.2.message)

end ProtogaLattice.Exec.IVC.LaneCost.VerifierCompact
