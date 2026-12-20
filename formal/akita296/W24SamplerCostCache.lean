import W24SamplerCostWords

set_option autoImplicit false
set_option maxRecDepth 8192
namespace ProtogaLattice.Akita.Fresh24.W24.Sampler
open NightstreamFPrime.Spec.Compression.Akita.Replay
open NightstreamFPrime.Spec.RandomOracle (OracleComp)
open ProtogaLattice.Exec
attribute [local instance] Circuit.fact_nonSquare_v1
local notation "E" => Fq2 Memory.fieldModulus 2
local notation "Slot" => CodeSlot E

noncomputable section

variable {K X : Type} [DecidableEq K]

private def read (key : K) : List (K × Slot) → Option Slot × ℕ
  | [] => (none, 0)
  | (k,v) :: cache =>
    if key = k then (some v, 1)
    else
      let r := read key cache
      (r.1, r.2 + 1)

private theorem comparisons (key : K) (cache : List (K × Slot)) :
    (read key cache).2 ≤ cache.length := by
  induction cache with
  | nil => exact le_rfl
  | cons h t ih =>
    rw [read, List.length_cons]
    split
    · exact Nat.succ_le_succ (Nat.zero_le _)
    exact Nat.succ_le_succ ih

private def saved (cache : List (K × Slot)) (key : K) := (read key cache).1

private theorem save (cache : List (K × Slot)) (k : K) (v : Slot) :
    saved ((k,v) :: cache) = Function.update (saved cache) k (some v) := by
  funext key
  by_cases h : key = k <;> simp [saved, read, Function.update, h]

structure Trace (X : Type) where
  result : Option X
  requests : ℕ
  words : ℕ
  entries : ℕ
  comparisons : ℕ
  limbs : ℕ
  checks64 : ℕ
  checks128 : ℕ

private def finish (out : Option X) (size : ℕ) : Trace X := ⟨out, 0, 0, size, 0, 0, 0, 0⟩

private def request (cost : ℕ) (t : Trace X) : Trace X :=
  { t with requests := t.requests + 1, comparisons := t.comparisons + cost }

private def draw (s : Sample) (t : Trace X) : Trace X :=
  { t with
    words := t.words + 1
    limbs := t.limbs + s.limbs
    checks64 := t.checks64 + s.checks64
    checks128 := t.checks128 + s.checks128 }

def walk : OracleComp K Slot X → List (K × Slot) → (n : ℕ) → (Fin n → Raw.Word) → Trace X
  | .done out, cache, _, _ => finish (some out) cache.length
  | .query key next, cache, n, tape =>
    let r := read key cache
    request r.2 <| match r.1 with
    | some v => walk (next v) cache n tape
    | none =>
      match n, tape with
      | 0, _ => finish none cache.length
      | k + 1, w =>
        let s := sample (w 0)
        draw s <| match s.value with
        | none => finish none cache.length
        | some v => walk (next v) ((key,v) :: cache) k (Fin.tail w)

structure Bounds (t : Trace X) (initial fuel n : ℕ) : Prop where
  requests : t.requests ≤ fuel
  draws : t.words ≤ t.requests
  tape : t.words ≤ n
  cache : t.entries ≤ initial + t.words
  search : t.comparisons ≤ fuel * (initial + fuel)
  limbs : t.limbs ≤ 8 * t.words
  checks64 : t.checks64 ≤ 4096 * t.words
  checks128 : t.checks128 ≤ 4096 * t.words

private theorem finish_bounds (out : Option X) (m fuel n : ℕ) :
    Bounds (finish out m) m fuel n := by
  constructor <;> simp [finish]

private theorem hit {t : Trace X} {m cost k n : ℕ} (h : cost ≤ m) (b : Bounds t m k n) :
    Bounds (request cost t) m (k + 1) n := by
  have mul := Nat.mul_le_mul_left k (show m + k ≤ m + (k+1) by omega)
  cases b
  constructor <;> simp only [request, Nat.succ_mul k] <;> omega

private theorem miss {t : Trace X} {m cost k n : ℕ} (h : cost ≤ m) (w : Raw.Word)
    (b : Bounds t (m + 1) k n) :
    Bounds (request cost (draw (sample w) t)) m (k + 1) (n + 1) := by
  have mul : k * (m + 1 + k) = k * (m + (k+1)) := by congr 1; omega
  obtain ⟨a,b₁,c⟩ := attempts w
  cases b
  constructor <;> simp only [request, draw, Nat.succ_mul k, Nat.mul_succ] <;> omega

theorem walk_bounds {q : OracleComp K Slot X} {fuel n : ℕ} (bounded : q.QueryBound fuel)
    (cache : List (K × Slot)) (tape : Fin n → Raw.Word) :
    Bounds (walk q cache n tape) cache.length fuel n := by
  induction bounded generalizing cache n with
  | done => exact finish_bounds _ _ _ _
  | query key next k _ ih =>
    rw [walk.eq_def]
    have c := comparisons key cache
    dsimp only
    split
    · exact hit c (ih _ _ _)
    cases n with
    | zero => exact hit c (finish_bounds _ _ _ _)
    | succ n =>
      dsimp only
      split
      · apply miss c
        constructor <;> simp [finish]
      · exact miss c _ (ih _ ((key,_) :: cache) _)

private theorem reserve_result {Y : Type} (fee : ℕ) (next : Unit → Steps Y) :
    (Steps.reserve next fee).result = (next ()).result :=
  (Steps.reserve_within fee (f := next) (p := (next ()).cost) ⟨rfl, le_rfl⟩).1

private theorem walk_prefix {q : OracleComp K Slot X} {fuel n m : ℕ} (bounded : q.QueryBound fuel)
    (fee : ℕ) (cache : List (K × Slot)) (a : Fin n → Raw.Word) (b : Fin m → Raw.Word)
    (lengths : min fuel n = min fuel m)
    (same : ∀ (i : ℕ) (hn : i < n) (hm : i < m), i < fuel → a ⟨i,hn⟩ = b ⟨i,hm⟩) :
    (walk q cache n a).result = (Raw.lookup Raw.slot fee q (saved cache) m b).result := by
  induction bounded generalizing cache n m with
  | done => rfl
  | query key next k _ ih =>
    cases n with
    | zero =>
      cases m with
      | succ => omega
      | zero =>
        rw [walk.eq_def, Raw.lookup, reserve_result]
        dsimp only [saved, request]
        cases h : (read key cache).1 with
        | some v => exact ih v cache a b rfl (fun i hn => by omega)
        | none => rfl
    | succ n =>
      cases m with
      | zero => omega
      | succ m =>
        rw [walk.eq_def, Raw.lookup, reserve_result]
        dsimp only [saved, request]
        cases h : (read key cache).1 with
        | some v =>
          exact ih v cache a b (by omega) (fun i hn hm lt => same i hn hm (by omega))
        | none =>
          dsimp only [draw]
          have first : a 0 = b 0 := same 0 (by omega) (by omega) (by omega)
          rw [sample_value, first]
          cases hs : Raw.slot (b 0) with
          | none => rfl
          | some v =>
            have recEq := ih v ((key,v) :: cache) (Fin.tail a) (Fin.tail b)
              (by omega) (fun i hn hm lt => same (i+1) (by omega) (by omega) (by omega))
            rw [save] at recEq
            exact recEq

theorem walk_exact {q : OracleComp K Slot X} {fuel n : ℕ} (bounded : q.QueryBound fuel)
    (fee : ℕ) (a : Fin n → Raw.Word) :
    (walk q [] n a).result = (Raw.lookup Raw.slot fee q (fun _ => none) n a).result :=
  walk_prefix bounded fee [] a a rfl (fun _ _ _ _ => rfl)

theorem walk_result {q : OracleComp K Slot X} {fuel m : ℕ} (bounded : q.QueryBound fuel)
    (fee : ℕ) (b : Fin m → Raw.Word) (fits : fuel ≤ m) :
    (walk q [] fuel (fun i => b (i.castLE fits))).result =
      (Raw.lookup Raw.slot fee q (fun _ => none) m b).result :=
  walk_prefix bounded fee [] _ b (by omega) (fun _ _ _ _ => rfl)

end
end ProtogaLattice.Akita.Fresh24.W24.Sampler

#audit_axioms ProtogaLattice.Akita.Fresh24.W24.Sampler.walk_bounds
#audit_axioms ProtogaLattice.Akita.Fresh24.W24.Sampler.walk_exact
#audit_axioms ProtogaLattice.Akita.Fresh24.W24.Sampler.walk_result
