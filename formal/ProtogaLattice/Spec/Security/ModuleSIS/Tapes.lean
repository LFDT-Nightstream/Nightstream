import ProtogaLattice.Spec.Security.ModuleSIS.Reply
import Mathlib.Basic.Sign.Defs

/-! # The finite tape contents of a Paper 2 outer-machine step -/

namespace ProtogaLattice.Params.ModuleSISWire

abbrev TapePair := List (Option Bool) × List (Option Bool)
abbrev TapeRule (n : ℕ) (Q : Type) :=
  Q → (Fin n → Option Bool) → (Q ⊕ Bool) × (Fin n → Option Bool × SignType)

def tapeHead (p : TapePair) := p.2.headD none

def moveTape (p : TapePair) (action : Option Bool × SignType) : TapePair :=
  match action.2 with
  | .pos => (action.1 :: p.1, p.2.tail)
  | .zero => (p.1, action.1 :: p.2.tail)
  | .neg => (p.1.tail, p.1.headD none :: action.1 :: p.2.tail)

def outerStep {n : ℕ} {Q : Type} (rule : TapeRule n Q) (q : Q) (p : Fin n → TapePair) :=
  let update := rule q (fun i => tapeHead (p i))
  (update.1, fun i => moveTape (p i) (update.2 i))

def ordinaryPrefix {n : ℕ} {Q : Type} (rule : TapeRule n Q) :
    ℕ → (Q ⊕ Bool) × (Fin n → TapePair) → Option ((Q ⊕ Bool) × (Fin n → TapePair))
  | 0, cfg => some cfg
  | k+1, (.inl q, p) => ordinaryPrefix rule k (outerStep rule q p)
  | _+1, (.inr _, _) => none

def playStacks {n bits : ℕ} {Q : Type} (rule : TapeRule n Q) (io query : Fin n) (resume : Q)
    (reply : List Bool → (Fin bits → Bool) → List Bool) :
    ℕ → (Q ⊕ Bool) × (Fin n → TapePair) → List Bool → List (List Bool × List Bool) →
      Option (List Bool) × List (List Bool × List Bool)
  | _, (.inr true,p), _, log => (some (queryStackPrefix (p io).2),log)
  | 0, _, _, log => (none,log)
  | fuel+1, (.inl q,p), pool, log => playStacks rule io query resume reply fuel (outerStep rule q p) pool log
  | fuel+1, (.inr false,p), pool, log =>
    let s := queryStackPrefix (p query).2
    let a := reply s (solverCoinBlock bits pool)
    playStacks rule io query resume reply fuel (.inl resume, Function.update p query ([],a.map some))
      (pool.drop bits) ((s,a)::log)

def initialPairs (k : ℕ) (input outer : List Bool) (i : Fin (k+3)) : TapePair :=
  let tapes : Fin (k+3) → List Bool := Fin.cons input (Fin.cons outer (fun _ => []))
  ([], (tapes i).map some)

def playLoaded {k bits : ℕ} {Q : Type} (rule : TapeRule (k+3) Q) (start resume : Q)
    (reply : List Bool → (Fin bits → Bool) → List Bool) (fuel : ℕ) (input raw : List Bool) :=
  let tapes := splitMachineCoins fuel bits raw
  playStacks rule 0 2 resume reply fuel (.inl start,initialPairs k input tapes.1) tapes.2 []

theorem log_mem_playStacks {n bits : ℕ} {Q : Type} (rule : TapeRule n Q) (io query : Fin n) (resume : Q)
    (reply : List Bool → (Fin bits → Bool) → List Bool) (fuel : ℕ) (cfg) (pool log) {event} (mem : event ∈ log) :
    event ∈ (playStacks rule io query resume reply fuel cfg pool log).2 := by
  induction fuel generalizing cfg pool log with
  | zero => obtain ⟨q|(_|_),p⟩ := cfg <;> exact mem
  | succ n ih =>
    obtain ⟨q|(_|_),p⟩ := cfg
    · exact ih _ _ _ mem
    · exact ih _ _ _ (List.mem_cons_of_mem _ mem)
    · exact mem

def playCost {n bits : ℕ} {Q : Type} (rule : TapeRule n Q) (query : Fin n) (resume : Q)
    (reply : List Bool → (Fin bits → Bool) → List Bool) (cost : List Bool → (Fin bits → Bool) → ℕ) :
    ℕ → (Q ⊕ Bool) × (Fin n → TapePair) → List Bool → ℕ
  | 0, _, _ | _+1, (.inr true,_), _ => 0
  | fuel+1, (.inl q,p), pool => 2*n+2 + playCost rule query resume reply cost fuel (outerStep rule q p) pool
  | fuel+1, (.inr false,p), pool =>
    let r := solverCoinBlock bits pool
    let s := queryStackPrefix (p query).2
    let a := reply s r
    cost s r + replyTransferSteps (p query).1 ((p query).2.dropWhile Option.isSome).tail a + 2 +
      playCost rule query resume reply cost fuel (.inl resume, Function.update p query ([],a.map some)) (pool.drop bits)

end ProtogaLattice.Params.ModuleSISWire
