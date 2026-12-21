import ProtogaLattice.Implementation.Compression.Transcript.Prefix
import ProtogaLattice.Proofs.Compression.Transcript.ReadBack
import ProtogaLattice.Proofs.Compression.Argument.TableRounds
import ProtogaLattice.Proofs.Compression.Fresh.Direct.Transcript

/-! # Driving kind-15 sum-check provers from the verifier's duplex state -/

attribute [local csimp] ProtogaLattice.Exec.cons_eq_consAt

namespace ProtogaLattice.Exec.IVC.Lane.CompressedTranscript.Online

open CompressedArgument Circuit
open DirectFile (Sponge draw)
open DirectFile.Fresh (coordinates)
attribute [local instance] fact_nonSquare_v1

def fields (s : Sponge) (n : ℕ) : (Fin n → Word) × Sponge :=
  let ws := squeezeVs s n
  (fun i => ws.1[i.val]'(by simpa only [ws,length_squeezeVs] using i.isLt),ws.2)

theorem fields_spec (s : Sponge) (n : ℕ) :
    (squeezeVs s n).1 = List.ofFn (fields s n).1 := by
  apply List.ext_getElem
  · rw [List.length_ofFn,length_squeezeVs]
  · intro i hi hj
    rw [List.getElem_ofFn]
    rfl

theorem coords (s : Sponge) (n : ℕ) :
    (squeezeVs s (2*n)).1 = chunkWords (coordinates s n).1 ∧
    (squeezeVs s (2*n)).2 = (coordinates s n).2 := by
  have h := DirectFile.Fresh.coordinates_spec s n
  rw [DirectFile.squeeze_eq,extensionValues_iff] at h
  exact h

theorem append (s : Sponge) (a b : List Operation) :
    runFrom s (a ++ b) =
      ((runFrom s a).1 ++ (runFrom (runFrom s a).2 b).1, (runFrom (runFrom s a).2 b).2) := by
  rw [runFrom,List.map_append,opsV_append]
  rfl

variable {n w : ℕ}

def wire (w : ℕ) (p : SumcheckProverC E n) (r : Fin n → E) (i : Fin n) : Chunk w :=
  fun j => (p.msgs r i).coeff j.val

theorem wire_table {k : ℕ} (d : ℕ) (T : Fin k → ℕ → E) (e : TExpr E k) (r : Fin n → E) :
    wire (d+1) (TExpr.prover (TableRounds.columns n T) e) r = TableRounds.messages n d T e r := by
  rw [TableRounds.messages,TableRounds.batch_eq]
  rfl

def rest (p : SumcheckProverC E (n+1)) (x : E) : SumcheckProverC E n :=
  fun i past => p i.succ (Fin.cons x past)

def drive (w : ℕ) : {n : ℕ} → SumcheckProverC E n → Sponge → (Fin n → E) × Sponge
  | 0, _, s => (Fin.elim0,s)
  | _+1, p, s =>
    let first : Chunk w := fun j => (p 0 Fin.elim0).coeff j.val
    let (x,t) := draw (absorbS s (chunkWords first))
    let (xs,u) := drive w (rest p x) t
    (Fin.cons x xs,u)

theorem drive_spec (msg challenge : String) (w : ℕ) (p : SumcheckProverC E n) (s : Sponge) :
    runFrom s (roundOps msg challenge (wire w p (drive w p s).1)) =
      (singles (drive w p s).1,(drive w p s).2) := by
  induction n generalizing s with
  | zero => simp [roundOps,singles,runFrom,opsV,drive]
  | succ n ih =>
    let first : Chunk w := fun j => (p 0 Fin.elim0).coeff j.val
    let xt := draw (absorbS s (chunkWords first))
    let tail := drive w (rest p xt.1) xt.2
    have eq : wire w p (drive w p s).1 =
        Fin.cons first (wire w (rest p xt.1) tail.1) := by
      funext i
      cases i using Fin.cases with
      | zero =>
        rw [Fin.cons_zero]
        unfold wire SumcheckProverC.msgs
        simp only [Fin.val_zero]
        rw [Subsingleton.elim (Fin.take 0 (Nat.zero_le _) (drive w p s).1) Fin.elim0]
      | succ i =>
        rw [Fin.cons_succ]
        have e : Fin.take i.succ.val i.succ.isLt.le (drive w p s).1 =
            Fin.cons xt.1 (Fin.take i.val i.isLt.le tail.1) := by
          funext j
          cases j using Fin.cases with
          | zero => rfl
          | succ j =>
            rw [Fin.cons_succ]
            change (Fin.cons xt.1 tail.1 : Fin (n+1) → E) (Fin.succ (Fin.castLE i.isLt.le j)) = _
            rw [Fin.cons_succ]
            rfl
        unfold wire SumcheckProverC.msgs rest
        rw [e]
    rw [eq,roundOps,List.ofFn_succ,Fin.cons_zero]
    simp only [Fin.cons_succ,List.flatMap_cons]
    change (eElems xt.1 :: (runFrom xt.2 (roundOps msg challenge (wire w (rest p xt.1) tail.1))).1,
      (runFrom xt.2 (roundOps msg challenge (wire w (rest p xt.1) tail.1))).2) =
      (singles (Fin.cons xt.1 tail.1),tail.2)
    dsimp only [tail]
    rw [ih]
    simp only [singles,List.ofFn_succ,Fin.cons_zero,Fin.cons_succ,List.flatMap_cons,List.cons_append,List.nil_append]

abbrev Fresh := (Fin 25 → E) → E → SumcheckProverC E 25

def freshWire (p : Fresh) (d : FreshDraws) := wire 9 (p d.alpha d.gamma) d.rho

def one (p : Fresh) (s : Sponge) : FreshDraws × Sponge :=
  let (α,t) := coordinates s 25
  let (γ,u) := draw t
  let (ρ,v) := drive 9 (p α γ) u
  (⟨α,γ,ρ⟩,v)

theorem squeeze_pair (s : Sponge) (n : ℕ) (a b : String) :
    runFrom s [.squeezeE a n,.squeezeE b 1] =
      ([chunkWords (coordinates s n).1,eElems (draw (coordinates s n).2).1],
       (draw (coordinates s n).2).2) := by
  simp only [runFrom,List.map_cons,List.map_nil,Operation.sponge,opsV,(coords s n).1,(coords s n).2]
  rfl

theorem one_spec (p : Fresh) (s : Sponge) :
    runFrom s (freshOps (freshWire p (one p s).1)) =
      (freshChunks (one p s).1,(one p s).2) := by
  rw [freshOps,append,squeeze_pair]
  dsimp only [one,freshWire,freshChunks]
  rw [drive_spec]
  rfl

def fresh : {k : ℕ} → (Fin k → Fresh) → Sponge → (Fin k → FreshDraws) × Sponge
  | 0, _, s => (Fin.elim0,s)
  | _+1, p, s =>
    let (a,t) := one (p 0) s
    let (b,u) := fresh (fun i => p i.succ) t
    (Fin.cons a b,u)

theorem fresh_spec {k : ℕ} (p : Fin k → Fresh) (s : Sponge) :
    runFrom s ((List.ofFn fun i => freshWire (p i) ((fresh p s).1 i)).flatMap freshOps) =
      ((List.ofFn (fresh p s).1).flatMap freshChunks,(fresh p s).2) := by
  induction k generalizing s with
  | zero => simp [runFrom,opsV,fresh]
  | succ k ih =>
    simp only [fresh,List.ofFn_succ,Fin.cons_zero,Fin.cons_succ,List.flatMap_cons,append,one_spec]
    rw [ih]

end ProtogaLattice.Exec.IVC.Lane.CompressedTranscript.Online
