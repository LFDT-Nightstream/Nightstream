import ProtogaLattice.Proofs.History.Checkpoint.Replay.RowBound

/-! # Ideal oracle addresses for successive v1 message prefixes

Akita (ePrint 2026/1983), Appendix E.2, Claim 1. -/

namespace ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal
open Math Relations Protocols Protocols.IVC AdaptiveFoldGame HistoryAdaptiveFork.ChosenFile.Retry
  Finset Fintype RoK ChallengeWords AddressCharge FinalResponse
open scoped Classical BigOperators
attribute [local instance] Circuit.fact_nonSquare_v1
attribute [local irreducible] paths fieldChallenges Params.nega64ChallengeSet
local notation "Q" => Params.v1Modulus
local notation "E" => Fq2 Q 2
local notation "R" => NegaQ Q 64

inductive Past : ℕ → Type
  | start : Past 25
  | step {n : ℕ} (prev : Past (n+1)) (g : Polynomial E) : Past n

structure Reads where
  rounds : Fin 25 → Polynomial E
  fresh : Fin 6 → E
  running : Fin 6 → E

structure Claims where
  reads : Reads
  fresh : Fin 2 → R
  running : Fin 2 → R

inductive Key where
  | fresh
  | running
  | batch
  | round {n : ℕ} (prev : Past (n+1)) (g : Polynomial E)
  | mix (v : Reads)
  | sigma (z : Claims)
  | delta (z : Claims)
  | alpha (z : Claims) (F : Fin 1 → R)
  | last (z : Claims) (F : Fin 1 → R) (G : MvPolynomial (Fin 1) R)

def remaining : Key → ℕ
  | .fresh => 32
  | .running => 31
  | .batch => 30
  | .round (n := n) .. => n + 5
  | .mix .. => 4
  | .sigma .. => 3
  | .delta .. => 2
  | .alpha .. => 1
  | .last .. => 0

def claims (t : Transcript) : Claims :=
  ⟨⟨t.rounds,t.freshValues,t.runningValues⟩,t.freshClaims,t.runningClaims⟩

def lastKey (t : Transcript) : Key := .last (claims t) t.foldCoefficients t.foldPolynomial

theorem same_messages (t u : Transcript) (eq : lastKey t = lastKey u) :
    {t with opening := u.opening} = u := by
  cases t
  cases u
  simp only [lastKey,claims,Key.last.injEq,Claims.mk.injEq,Reads.mk.injEq] at eq
  obtain ⟨⟨⟨rfl,rfl,rfl⟩,rfl,rfl⟩,rfl,rfl⟩ := eq
  rfl

def rounds : {n : ℕ} → Past n → (Fin n → Polynomial E) → Fin n → Key
  | 0,_,_ => Fin.elim0
  | _+1,p,g => Fin.cons (.round p (g 0)) (rounds (.step p (g 0)) (Fin.tail g))

def before (t : Transcript) : List Key :=
  let z := claims t
  [.fresh,.running,.batch] ++ List.ofFn (rounds .start t.rounds) ++
    [.mix z.reads,.sigma z,.delta z,.alpha z t.foldCoefficients]

def schedule (t : Transcript) : List Key := before t ++ [lastKey t]

abbrev Answers := Key → Word

variable (J : Answers)

def prior : {n : ℕ} → Past n → Prior n
  | _,.start => .start (high (J .fresh)) (low (J .running)) (scalar (J .batch))
  | _,.step p g => .step (prior p) g (scalar (J (.round p g)))

def point (g : Fin 25 → Polynomial E) (i : Fin 25) : E := scalar (J (rounds .start g i))

def stack (z : Claims) : Stacked :=
  ⟨low (J .running),point J z.reads.rounds,mix (J (.mix z.reads)),z.fresh,z.running⟩

def stage : Key → Input
  | .fresh => .fresh
  | .running => .running
  | .batch => .batch (high (J .fresh)) (low (J .running))
  | .round p g => .sumcheck (prior J p) g
  | .mix v => .reads (low (J .running)) (point J v.rounds) v.fresh v.running
  | .sigma z => .sigma (stack J z)
  | .alpha z F => .alpha (stack J z) (ringValue (J (.sigma z))) (ringValue (J (.delta z))) F
  | .delta .. | .last .. => .other

def prefixOf (t : Transcript) : Prefix :=
  let z := claims t
  let front := ((high (J .fresh),low (J .running),scalar (J .batch),point J t.rounds),
    mix (J (.mix z.reads)))
  ((front,ringValue (J (.sigma z))),ringValue (J (.delta z)),ringValue (J (.alpha z t.foldCoefficients)))

theorem round_bound {n : ℕ} (p : Past n) (g : Fin n → Polynomial E) (i : Fin n) :
    5 ≤ remaining (rounds p g i) := by
  induction n with
  | zero => exact Fin.elim0 i
  | succ n ih =>
    cases i using Fin.cases with
    | zero => simp [rounds,remaining]
    | succ j => simpa only [rounds,Fin.cons_succ] using ih (.step p (g 0)) (Fin.tail g) j

variable (U : Answers)

theorem prior_congr {n : ℕ} (p : Past n) (eq : ∀ k, n+5 ≤ remaining k → J k = U k) :
    prior J p = prior U p := by
  induction p with
  | start =>
    rw [prior,prior,eq .fresh (by decide),eq .running (by decide),eq .batch (by decide)]
  | @step n p g ih =>
    rw [prior,prior,ih (fun k h => eq k (by omega)),eq (.round p g) le_rfl]

theorem stack_congr (z : Claims) (eq : ∀ k, 4 ≤ remaining k → J k = U k) :
    stack J z = stack U z := by
  have h : point J z.reads.rounds = point U z.reads.rounds := by
    funext i
    unfold point
    rw [eq _ ((by decide : 4 ≤ 5).trans (round_bound _ _ i))]
  unfold stack
  rw [h,eq .running (by decide),eq (.mix z.reads) le_rfl]

theorem stage_congr (k : Key) (eq : ∀ j, remaining k < remaining j → J j = U j) :
    stage J k = stage U k := by
  cases k with
  | fresh | running | delta | last => rfl
  | batch => rw [stage,stage,eq .fresh (by decide),eq .running (by decide)]
  | @round n p g =>
    rw [stage,stage,prior_congr J U p (fun j h => eq j (by change n+5 < remaining j; omega))]
  | mix v =>
    have h : point J v.rounds = point U v.rounds := by
      funext i
      unfold point
      rw [eq _ (round_bound _ _ i)]
    rw [stage,stage,h,eq .running (by change 4 < 31; decide)]
  | sigma z => rw [stage,stage,stack_congr J U z eq]
  | alpha z F =>
    rw [stage,stage,stack_congr J U z (fun j h => eq j (by change 1 < remaining j; omega)),
      eq (.sigma z) (by simp only [remaining]; decide),eq (.delta z) (by simp only [remaining]; decide)]

end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal
