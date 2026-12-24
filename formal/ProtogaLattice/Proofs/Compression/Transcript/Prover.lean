import ProtogaLattice.Proofs.Compression.Transcript.Online

/-! # Producing a kind-15 argument in the order of the transcript schedule -/

namespace ProtogaLattice.Exec.IVC.Lane.CompressedTranscript.Online

open CompressedArgument Circuit
open DirectFile (Sponge draw)
open DirectFile.Fresh (coordinates)
attribute [local instance] fact_nonSquare_v1

structure Weights (c s : ℕ) where
  tau : Fin 4 → Word
  omega : E
  delta : E
  mu : E
  psi : Fin 4 → E
  xi : Fin c → E
  lam : Fin c → E
  beta : Fin s → E

structure Values where
  witness : E
  inverses : Chunk 4
  keyPart : E

structure Prover (k c s m l : ℕ) where
  perRun : Fin k → Fresh
  named : (Fin k → FreshDraws) → Fin c → Fin 5 → Chunk 64
  main : (Fin k → FreshDraws) → Weights c s → SumcheckProverC E m
  values : (Fin k → FreshDraws) → Weights c s → (Fin m → E) → Values
  key : (Fin k → FreshDraws) → Weights c s → (Fin m → E) → SumcheckProverC E l
  keyValue : Weights c s → (Fin l → E) → E

/-- The caller commits to the inverse columns after learning tau.
Only the size of the commitment is used before that draw. -/
structure Blobs (valid : Bytes → Bool) where
  witness : CommitmentBlob valid
  inverse : (Fin 4 → Word) → CommitmentBlob valid
  size : ∀ x, (inverse x).val.2.val.length = (inverse 0).val.2.val.length
  opening : (Fin 4 → Word) → Blob

variable {k c s m l : ℕ} {valid : Bytes → Bool}

def weigh (c s : ℕ) (b : Blobs valid) (st : Sponge) : Weights c s × Sponge :=
  let (τ,t) := fields st 4
  let (ω,t) := draw (absorbS t (byteWords (b.inverse τ).val.2.val))
  let (δ,t) := draw t
  let (μ,t) := draw t
  let (ψ,t) := coordinates t 4
  let (ξ,t) := coordinates t c
  let (lam,t) := coordinates t c
  let (β,t) := coordinates t s
  (⟨τ,ω,δ,μ,ψ,ξ,lam,β⟩,t)

def Weights.chunks (x : Weights c s) :=
  [List.ofFn x.tau,eElems x.omega,eElems x.delta,eElems x.mu,chunkWords x.psi,
   chunkWords x.xi,chunkWords x.lam,chunkWords x.beta]

def weighOps (c s : ℕ) (inverse : Bytes) : List Operation :=
  [.squeezeF "compress/tau" 4, .absorb "compress/V" (byteWords inverse)] ++ weightDraws c s

private theorem nextDraw (st : Sponge) (label : String) (ops : List Operation) :
    runFrom st (.squeezeE label 1 :: ops) =
      (eElems (draw st).1 :: (runFrom (draw st).2 ops).1,(runFrom (draw st).2 ops).2) := rfl

private theorem nextMany (st : Sponge) (n : ℕ) (label : String) (ops : List Operation) :
    runFrom st (.squeezeE label n :: ops) =
      (chunkWords (coordinates st n).1 :: (runFrom (coordinates st n).2 ops).1,
       (runFrom (coordinates st n).2 ops).2) := by
  simp only [runFrom,List.map_cons,Operation.sponge,opsV,(coords st n).1,(coords st n).2]

private theorem nextFields (st : Sponge) (n : ℕ) (label : String) (ops : List Operation) :
    runFrom st (.squeezeF label n :: ops) =
      (List.ofFn (fields st n).1 :: (runFrom (fields st n).2 ops).1,(runFrom (fields st n).2 ops).2) := by
  simp only [runFrom,List.map_cons,Operation.sponge,opsV,fields_spec]
  rfl

private theorem nextAbsorb (st : Sponge) (xs : List Word) (label : String) (ops : List Operation) :
    runFrom st (.absorb label xs :: ops) = runFrom (absorbS st xs) ops := rfl

private theorem done (st : Sponge) : runFrom st [] = ([],st) := rfl

theorem weigh_spec (c s : ℕ) (b : Blobs valid) (st : Sponge) :
    runFrom st (weighOps c s (b.inverse (weigh c s b st).1.tau).val.2.val) =
      ((weigh c s b st).1.chunks,(weigh c s b st).2) := by
  simp only [weighOps,List.cons_append,List.nil_append,weightDraws,nextFields,nextAbsorb,
    weigh,nextDraw,Weights.chunks]
  simp only [nextMany,done]

def valueOps (v : Values) : List Operation :=
  [.absorb "compress/value" (eElems v.witness), .absorb "compress/inverses" (chunkWords v.inverses),
   .absorb "compress/key_part" (eElems v.keyPart), .squeezeE "compress/column" 2]

def column (st : Sponge) (v : Values) :=
  coordinates (absorbS (absorbS (absorbS st (eElems v.witness))
    (chunkWords v.inverses)) (eElems v.keyPart)) 2

theorem column_spec (st : Sponge) (v : Values) :
    runFrom st (valueOps v) = ([chunkWords (column st v).1],(column st v).2) := by
  simp only [valueOps,nextAbsorb,nextMany,done,column]

def sessionOps (v : E) : List Operation :=
  [.absorb "compress/key_value" (eElems v), .squeezeF "compress/session" 4]

def session (st : Sponge) (v : E) := fields (absorbS st (eElems v)) 4

theorem session_spec (st : Sponge) (v : E) :
    runFrom st (sessionOps v) = ([List.ofFn (session st v).1],(session st v).2) := by
  simp only [sessionOps,nextAbsorb,nextFields,done,session]

def statements (key : Bytes) (runs : Fin k → List Word) (cm : Bytes) : List Operation :=
  [.absorb "compress/key" (byteWords key)] ++
  (List.ofFn fun i => Operation.absorb "compress/run" (runs i)) ++
  [.absorb "compress/W" (byteWords cm)]

def names (v : Fin c → Fin 5 → Chunk 64) :=
  List.ofFn fun i => Operation.absorb "compress/claim" (namedWords (v i))

private theorem absorbs (v : Fin c → List Word) (label : String) (st : Sponge) :
    (runFrom st (List.ofFn fun i => Operation.absorb label (v i))).1 = [] := by
  induction c generalizing st with
  | zero => simp [done]
  | succ c ih => rw [List.ofFn_succ,nextAbsorb]; exact ih (fun i => v i.succ) _

theorem statements_spec (key : Bytes) (runs : Fin k → List Word) (cm : Bytes) (st : Sponge) :
    (runFrom st (statements key runs cm)).1 = [] := by
  simp only [statements,append,nextAbsorb,done,absorbs,List.append_nil]

theorem names_spec (v : Fin c → Fin 5 → Chunk 64) (st : Sponge) :
    (runFrom st (names v)).1 = [] :=
  absorbs (fun i => namedWords (v i)) _ _

namespace Prover

def draws (p : Prover k c s m l) (b : Blobs valid) (st : Sponge) : Draws k c s m l :=
  let (f,t) := fresh p.perRun st
  let (w,t) := weigh c s b (runFrom t (names (p.named f))).2
  let (ρ,t) := drive 4 (p.main f w) t
  let (col,t) := column t (p.values f w ρ)
  let (ζ,t) := drive 3 (p.key f w ρ) t
  let (last,_) := session t (p.keyValue w ζ)
  ⟨f,w.tau,w.omega,w.delta,w.mu,w.psi,w.xi,w.lam,w.beta,ρ,col,ζ,last⟩

def weights (d : Draws k c s m l) : Weights c s :=
  ⟨d.tau,d.omega,d.delta,d.mu,d.psi,d.xi,d.lambda,d.beta⟩

variable {steps : Fin k → ℕ} (p : Prover k (claimCount steps) s m l) (b : Blobs valid)
  (hm : m < Params.v1Modulus) (hl : l < Params.v1Modulus)

def argument (d : Draws k (claimCount steps) s m l) : Argument steps valid :=
  let w := weights d
  let v := p.values d.fresh w d.rho
  ⟨fun i => freshWire (p.perRun i) (d.fresh i),p.named d.fresh,b.witness,
   b.inverse d.tau,⟨⟨m,hm⟩,wire 4 (p.main d.fresh w) d.rho⟩,
   v.witness,v.inverses,v.keyPart,⟨⟨l,hl⟩,wire 3 (p.key d.fresh w d.rho) d.zeta⟩,
   p.keyValue w d.zeta,b.opening d.session⟩

def body (d : Draws k (claimCount steps) s m l) : List Operation :=
  let f := d.fresh
  let w := weights d
  (List.ofFn fun i => freshWire (p.perRun i) (f i)).flatMap freshOps ++
    names (p.named f) ++ weighOps (claimCount steps) s (b.inverse d.tau).val.2.val ++
    roundOps "compress/round" "compress/rho" (wire 4 (p.main f w) d.rho) ++
    valueOps (p.values f w d.rho) ++
    roundOps "compress/key_round" "compress/zeta" (wire 3 (p.key f w d.rho) d.zeta) ++
    sessionOps (p.keyValue w d.zeta)

theorem operations_argument (key : Bytes) (runs : Fin k → List Word)
    (d : Draws k (claimCount steps) s m l) :
    operations key runs s (p.argument b hm hl d) =
      statements key runs b.witness.val.2.val ++ p.body b d := by
  simp only [operations,statements,argument,body,List.append_assoc,names,weighOps,valueOps,sessionOps]

theorem body_spec (st : Sponge) :
    (runFrom st (p.body b (p.draws b st))).1 = (p.draws b st).chunks := by
  dsimp only [body,draws,weights,Draws.chunks]
  simp only [append,fresh_spec,names_spec,List.append_nil,weigh_spec,drive_spec,column_spec,session_spec,
    Weights.chunks]

def template (steps : Fin k → ℕ) (b : Blobs valid) (hm : m < Params.v1Modulus)
    (hl : l < Params.v1Modulus) : Argument steps valid :=
  ⟨0,0,b.witness,b.inverse 0,⟨⟨m,hm⟩,0⟩,0,0,0,⟨⟨l,hl⟩,0⟩,0,⟨0,⟨[],rfl⟩⟩⟩

def start (steps : Fin k → ℕ) (b : Blobs valid) (hm : m < Params.v1Modulus)
    (hl : l < Params.v1Modulus) (s : ℕ) (key : Bytes) (runs : Fin k → List Word) :=
  let root := tag (counts steps s m) (operations key runs s (template steps b hm hl))
  (runFrom (Duplex.init root) (statements key runs b.witness.val.2.val)).2

def transcript (key : Bytes) (runs : Fin k → List Word) :=
  p.draws b (start steps b hm hl s key runs)

def send (key : Bytes) (runs : Fin k → List Word) :=
  p.argument b hm hl (p.transcript b hm hl key runs)

theorem recover (key : Bytes) (runs : Fin k → List Word) :
    readDraws k (claimCount steps) s m l
        (run (counts steps s m) (operations key runs s (p.send b hm hl key runs))) =
      some (p.transcript b hm hl key runs) := by
  have root := tag_eq_of_sizes key key runs runs s m (p.send b hm hl key runs)
    (template steps b hm hl) rfl (fun _ => rfl) rfl (b.size _) rfl rfl
  rw [run,root,send,operations_argument,append,statements_spec,List.nil_append]
  change readDraws _ _ _ _ _ (runFrom (start steps b hm hl s key runs)
      (p.body b (p.transcript b hm hl key runs))).1 = _
  rw [transcript,body_spec,readDraws_chunks]

end Prover
end ProtogaLattice.Exec.IVC.Lane.CompressedTranscript.Online
