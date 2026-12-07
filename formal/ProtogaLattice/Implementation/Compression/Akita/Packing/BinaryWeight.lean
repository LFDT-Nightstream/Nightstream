import ProtogaLattice.Implementation.Compression.Akita.StageTwo.Validator

/-! # The root Stage 2 negative-binary selector

Akita d50f700, `akita-types/src/proof/compression_relation_weights.rs::NegativeBinarySupport`
and `akita-verifier/src/stages/stage2.rs::evaluate_compression_oracle`. The interval
endpoints are pinned outputs of `WitnessLayout::negative_binary_support_intervals` for
the six registered root schedules. Each interval is half-open and uses physical field indices.
-/

namespace ProtogaLattice.Exec.IVC.Lane.AkitaBinaryWeight

open CompressedArgument Compression.Lib Finset
open scoped BigOperators
attribute [local instance] Circuit.fact_nonSquare_v1

section Equality

variable {K : Type} [CommRing K]

def joint (x y : List K) (i : ℕ) := eqAt x i * eqAt y i

/-- Sum over the first `n` Boolean indices in low-bit-first coordinate order. -/
def prefixSum : List K → List K → ℕ → K
  | x::xs, y::ys, n =>
    let lo := (1-x)*(1-y)
    let hi := x*y
    (lo+hi)*prefixSum xs ys (n/2) + (if n%2 = 1 then lo*joint xs ys (n/2) else 0)
  | _, _, n => n

theorem even_sum (x y : K) (xs ys : List K) (n : ℕ) :
    (∑ i ∈ range (2*n), joint (x::xs) (y::ys) i) =
      ((1-x)*(1-y)+x*y) * ∑ i ∈ range n, joint xs ys i := by
  induction n with
  | zero => simp
  | succ n ih =>
    have even : joint (x::xs) (y::ys) (2*n) = (1-x)*(1-y)*joint xs ys n := by
      simp [joint,eqAt,Nat.mul_comm 2 n]
      ring
    have odd : joint (x::xs) (y::ys) (2*n+1) = x*y*joint xs ys n := by
      simp only [joint,eqAt,show (2*n+1)%2 = 1 by omega,ite_true,show (2*n+1)/2 = n by omega]
      ring
    rw [show 2*(n+1) = 2*n+1+1 by omega, sum_range_succ, sum_range_succ, ih,even,odd,sum_range_succ]
    ring

theorem prefix_sum (x y : List K) (n : ℕ) (lengths : x.length = y.length) :
    prefixSum x y n = ∑ i ∈ range n, joint x y i := by
  induction x generalizing y n with
  | nil => cases y <;> simp_all [prefixSum,joint,eqAt]
  | cons x xs ih =>
    cases y with
    | nil => simp at lengths
    | cons y ys =>
      rw [prefixSum,ih ys (n/2) (by simpa using lengths),←even_sum]
      split_ifs with odd
      · have last : joint (x::xs) (y::ys) (2*(n/2)) = (1-x)*(1-y)*joint xs ys (n/2) := by
          simp [joint,eqAt,Nat.mul_comm 2 (n/2)]
          ring
        conv_rhs => rw [show n = 2*(n/2)+1 by omega]
        rw [sum_range_succ,last]
      · rw [add_zero,show 2*(n/2) = n by omega]

structure Support where
  firstStart : ℕ
  firstEnd : ℕ
  secondStart : ℕ
  secondEnd : ℕ
  deriving DecidableEq

def Support.eval (s : Support) (x y : List K) :=
  (prefixSum x y s.firstEnd - prefixSum x y s.firstStart) +
    (prefixSum x y s.secondEnd - prefixSum x y s.secondStart)

theorem Support.eval_eq (s : Support) (x y : List K) (lengths : x.length = y.length)
    (first : s.firstStart ≤ s.firstEnd) (second : s.secondStart ≤ s.secondEnd) :
    s.eval x y = (∑ i ∈ Ico s.firstStart s.firstEnd, joint x y i) +
      (∑ i ∈ Ico s.secondStart s.secondEnd, joint x y i) := by
  simp only [Support.eval,prefix_sum x y _ lengths,sum_Ico_eq_sub _ first,sum_Ico_eq_sub _ second]

end Equality

def catalog : List ((ℕ × ℕ) × Support) :=
  [((26,27),⟨152371712,152551936,152557568,152573952⟩),
   ((27,28),⟨174670848,174883840,174889472,174905856⟩),
   ((28,29),⟨234963968,235144192,235149824,235166208⟩),
   ((29,29),⟨253838336,254018560,254024192,254040576⟩),
   ((29,30),⟨247677952,247890944,247896576,247912960⟩),
   ((30,30),⟨285426688,285639680,285645312,285661696⟩)]

theorem registered_rows : catalog.map Prod.fst = CompressedSchedule.rows := by decide

theorem registered_support (row : ℕ × ℕ) (s : Support) (g : AkitaRingSwitch.Shape)
    (registered : catalog.lookup row = some s) (geometry : AkitaRingSwitch.shape row = some g) :
    s.firstStart < s.firstEnd ∧ s.firstEnd ≤ s.secondStart ∧ s.secondStart < s.secondEnd ∧
    s.secondEnd ≤ g.liveCoefficients := by
  have all : catalog.all (fun e => (AkitaRingSwitch.shape e.1).any fun geom =>
      decide (e.2.firstStart < e.2.firstEnd ∧ e.2.firstEnd ≤ e.2.secondStart ∧
        e.2.secondStart < e.2.secondEnd ∧ e.2.secondEnd ≤ geom.liveCoefficients)) = true := by decide
  obtain ⟨pre,post,eq,_⟩ := List.lookup_eq_some_iff.mp registered
  have mem : (row,s) ∈ catalog := by rw [eq]; simp
  simpa only [geometry, Option.any_some, decide_eq_true_eq] using List.all_eq_true.mp all (row,s) mem

def weight (row : ℕ × ℕ) (gamma : E) (x y : List E) : Option E := do
  let s ← catalog.lookup row
  let g ← AkitaRingSwitch.shape row
  guard (x.length = g.tau0Vars ∧ y.length = g.tau0Vars)
  return gamma * s.eval x y

theorem weight_iff (row : ℕ × ℕ) (gamma : E) (x y : List E) (b : E) :
    weight row gamma x y = some b ↔ ∃ s g, catalog.lookup row = some s ∧ AkitaRingSwitch.shape row = some g ∧
      x.length = g.tau0Vars ∧ y.length = g.tau0Vars ∧ b = gamma * ((∑ i ∈ Ico s.firstStart s.firstEnd, joint x y i) +
        (∑ i ∈ Ico s.secondStart s.secondEnd, joint x y i)) := by
  constructor
  · intro ok
    obtain ⟨s,reg,ok⟩ := Option.bind_eq_some_iff.mp ok
    obtain ⟨g,geom,ok⟩ := Option.bind_eq_some_iff.mp ok
    by_cases lengths : x.length = g.tau0Vars ∧ y.length = g.tau0Vars
    · obtain ⟨first,_,second,_⟩ := registered_support row s g reg geom
      refine ⟨s,g,reg,geom,lengths.1,lengths.2,?_⟩
      simpa [guard,lengths, s.eval_eq x y (lengths.1.trans lengths.2.symm) first.le second.le] using
        (show some b = _ from ok.symm)
    · simp [guard,lengths] at ok
  · rintro ⟨s,g,reg,geom,lx,ly,rfl⟩
    obtain ⟨first,_,second,_⟩ := registered_support row s g reg geom
    simp [weight,reg,geom,lx,ly,guard,s.eval_eq x y (lx.trans ly.symm) first.le second.le]

open CompressedTranscript AkitaRootVerifier AkitaRootSponge AkitaFoldChallengeVerifier

/-- Resolves the combined linear weight and performs the continuation's remaining checks. -/
abbrev ResolveLinear := Key → (ℕ × ℕ) → Bytes → (r : Root) → Draw → Decoded r →
  AkitaSuccessor.Checkpoint → AkitaRingSwitch.Checkpoint → E → AkitaStageOne.Checkpoint →
  AkitaStageTwoInput.Checkpoint → AkitaStageTwoReplay.Checkpoint → Option E

def resolve (linear : ResolveLinear) : AkitaStageTwoValidator.Resolve :=
  fun key row session r d c s t scalar one mix two => do
    let binary ← weight row mix.binary.challenge one.point two.point
    let value ← linear key row session r d c s t scalar one mix two
    return (value,binary)

theorem resolve_iff (linear : ResolveLinear) (key : Key) (row : ℕ × ℕ) (session : Bytes) (r : Root) (d : Draw)
    (c : Decoded r) (s : AkitaSuccessor.Checkpoint) (t : AkitaRingSwitch.Checkpoint) (scalar : E)
    (one : AkitaStageOne.Checkpoint) (mix : AkitaStageTwoInput.Checkpoint) (two : AkitaStageTwoReplay.Checkpoint)
    (weights : E × E) :
    resolve linear key row session r d c s t scalar one mix two = some weights ↔
      weight row mix.binary.challenge one.point two.point = some weights.2 ∧
      linear key row session r d c s t scalar one mix two = some weights.1 := by
  cases hw : weight row mix.binary.challenge one.point two.point <;>
    cases hl : linear key row session r d c s t scalar one mix two <;>
    cases weights <;> simp [resolve,hw,hl,and_comm]

def verify (linear : ResolveLinear) : CompressedVerifiedFile.VerifyOpening :=
  AkitaStageTwoValidator.verify (resolve linear)

theorem checked_endpoint (linear : ResolveLinear) (key : Key) (row : ℕ × ℕ) (session : Bytes)
    (r : Root) (d : Draw) (c : Decoded r) (s : AkitaSuccessor.Checkpoint) (t : AkitaRingSwitch.Checkpoint)
    (scalar : E) (one : AkitaStageOne.Checkpoint) (mix : AkitaStageTwoInput.Checkpoint) (two : AkitaStageTwoReplay.Checkpoint) :
    AkitaStageTwoValidator.check (resolve linear) key row session r d c s t scalar one mix two = true ↔
      ∃ l b, linear key row session r d c s t scalar one mix two = some l ∧
        weight row mix.binary.challenge one.point two.point = some b ∧ AkitaStageTwoSoundness.Validated one mix two l b := by
  cases h : resolve linear key row session r d c s t scalar one mix two with
  | none =>
    simp only [AkitaStageTwoValidator.check,h,Option.any_none,Bool.false_eq_true,false_iff]
    rintro ⟨l,b,hl,hb,_⟩
    have someWeights := (resolve_iff linear key row session r d c s t scalar one mix two (l,b)).mpr ⟨hb,hl⟩
    rw [h] at someWeights
    contradiction
  | some weights =>
    obtain ⟨hb,hl⟩ := (resolve_iff ..).mp h
    simp only [AkitaStageTwoValidator.check,h,Option.any_some,AkitaStageTwoValidator.acceptsWeights_iff]
    constructor
    · intro ok; exact ⟨_,_,hl,hb,ok⟩
    · rintro ⟨l,b,lEq,bEq,ok⟩
      rw [hl] at lEq
      rw [hb] at bEq
      simpa only [←Option.some.inj lEq,←Option.some.inj bEq] using ok

end ProtogaLattice.Exec.IVC.Lane.AkitaBinaryWeight
