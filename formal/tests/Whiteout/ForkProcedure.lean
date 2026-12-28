import tests.Whiteout.ForkSuccess

/-! # Returning three packets with a bounded oracle computation -/

namespace Whiteout.Forking
open ProtogaLattice.RoK OracleComp Function
noncomputable section

variable {K A O : Type} [DecidableEq K]

theorem run_cache (t : OracleComp K A O) (ω ν : K → A) (cache : List (K × A))
    (inside : ∀ p ∈ cache, ν p.1 = p.2)
    (outside : ∀ k, k ∉ cache.map Prod.fst → ω k = ν k) :
    (dedup cache t).run ω = t.run ν := by
  induction t generalizing cache with
  | pure => rfl
  | query k next ih =>
    rw [dedup,OracleComp.run]
    cases hx : cache.find? (fun p => p.1 = k) with
    | some p =>
      have key : p.1 = k := by simpa using List.find?_some hx
      have reply := inside p (List.mem_of_find?_eq_some hx)
      rw [key] at reply
      rw [reply]
      exact ih _ cache inside outside
    | none =>
      have h : ω k = ν k := outside k (by
        intro mem
        obtain ⟨p,hp,e⟩ := List.mem_map.mp mem
        have := List.find?_eq_none.mp hx p hp
        simp [e] at this)
      rw [OracleComp.run,h]
      apply ih
      · intro p hp
        rcases List.mem_cons.mp hp with rfl | inTail
        · rfl
        · exact inside p inTail
      · exact fun j miss => outside j (fun mem => miss (List.mem_cons_of_mem _ mem))

theorem run_override (t : OracleComp K A O) (ω : K → A) (k : K) (a : A) :
    (dedup [(k,a)] t).run ω = t.run (update ω k a) := by
  apply run_cache
  · intro p hp
    rw [List.mem_singleton] at hp
    simp [hp]
  · intro j miss
    simp only [List.map_cons,List.map_nil,List.mem_singleton] at miss
    exact (update_of_ne miss _ _).symm

def replayTwo (t : OracleComp K A O) (key : O → K) (y z : A) :
    OracleComp K A (O × A × O × O) :=
  (finish t key).bind fun x =>
    (dedup [(key x.1,y)] t).bind fun b =>
      (fun c => (x.1,x.2,b,c)) <$> dedup [(key x.1,z)] t

theorem run_replayTwo (t : OracleComp K A O) (key : O → K) (y z : A) (ω : K → A) :
    (replayTwo t key y z).run ω =
      (t.run ω,ω (key (t.run ω)),t.run (update ω (key (t.run ω)) y),
        t.run (update ω (key (t.run ω)) z)) := by
  simp only [replayTwo,run_bind,run_finish,run_map,run_override]

theorem cost_replayTwo (t : OracleComp K A O) (key : O → K) (y z : A) {q : ℕ}
    (limit : t.QueryBound q) : (replayTwo t key y z).QueryBound (3*q+1) := by
  rw [show 3*q+1 = q+1+(q+q) by omega]
  apply (bounded_finish t key limit).bind (Ensures.of_forall (fun _ => trivial) _)
  intro x _
  apply (dedup_queryBound limit _).bind (Ensures.of_forall (fun _ => trivial) _)
  intro b _
  exact (dedup_queryBound limit _).map

end
end Whiteout.Forking

namespace Whiteout.FiatShamir
open ProtogaLattice.Exec ProtogaLattice.Exec.IVC.Lane CompressedArgument
open ProtogaLattice.Exec.IVC.DirectFresh ProtogaLattice.RoK
open ProtogaLattice.Compression.Game Forking OracleLabel Function
open scoped Classical
attribute [local instance] Circuit.fact_nonSquare_v1
noncomputable section

abbrev Backend := Reply → Execution.Native
abbrev Output := Bytes × Reply × Bytes × Bytes

def once (b : Backend) (ω : Oracle) : Execution.Native :=
  fun reg c => b (ω (some (address c))) reg c

def withWork (b : Backend) (a : Reply) : Execution.Native :=
  fun reg c => if (raw a).1 = false then b a reg c else none

variable {d : ℕ} (r : Joint.Registered d) (shape : CreateProfile r.batches r.profile.wVars)
  (b : Backend)

def inspect (k : Key) (bs : Bytes) (a : Reply) : Option Label :=
  if Execution.verify r shape (withWork b a) bs = true ∧ key r shape bs = k
  then some (raw a).2.2 else none

theorem inspect_run (t : Prover) (ω : Oracle) (k : Key) :
    inspect r shape b k (t.run ω) (ω k) = run r shape (once b) t ω k := by
  unfold inspect run accepts
  by_cases h : key r shape (t.run ω) = k
  · subst k
    simp only [Execution.verify,Packet.verify,key]
    cases Packet.prepare (Execution.registration r shape) (Execution.coefficients r shape) (t.run ω)
    · rfl
    · rfl
  · simp [h]

def passes (y z : Reply) (x : Output) :=
  let k := key r shape x.1
  triple (inspect r shape b k x.1 x.2.1) (inspect r shape b k x.2.2.1 y)
    (inspect r shape b k x.2.2.2 z)

def procedure (t : Prover) (y z : Reply) : OracleComp Key Reply (Option Output) :=
  (fun x => if passes r shape b y z x then some x else none) <$>
    replayTwo t (key r shape) y z

theorem procedure_cost (t : Prover) (y z : Reply) {q : ℕ} (limit : t.QueryBound q) :
    (procedure r shape b t y z).QueryBound (3*q+1) :=
  (cost_replayTwo t (key r shape) y z limit).map

def results (t : Prover) (p : Two) : Output :=
  let k := selected r shape t p.1
  (t.run p.1,p.1 k,t.run (rerun p.1 k p.2.1),t.run (rerun p.1 k p.2.2))

theorem procedure_iff (t : Prover) (p : Two) (x : Output) :
    (procedure r shape b t p.2.1 p.2.2).run p.1 = some x ↔
    pairSuccess (run r shape (once b) t) (selected r shape t) p ∧ results r shape t p = x := by
  let k := selected r shape t p.1
  have rerun_eq (a : Reply) :
      inspect r shape b k (t.run (update p.1 k a)) a =
        sectionAt (run r shape (once b) t) p.1 k a := by
    simpa only [update_self,sectionAt] using inspect_run r shape b t (update p.1 k a) k
  have eq : passes r shape b p.2.1 p.2.2 (results r shape t p) ↔
      pairSuccess (run r shape (once b) t) (selected r shape t) p := by
    change triple (inspect r shape b k (t.run p.1) (p.1 k))
      (inspect r shape b k (t.run (update p.1 k p.2.1)) p.2.1)
      (inspect r shape b k (t.run (update p.1 k p.2.2)) p.2.2) ↔ _
    rw [inspect_run,rerun_eq,rerun_eq]
    rfl
  rw [procedure,OracleComp.run_map,run_replayTwo]
  change (if passes r shape b p.2.1 p.2.2 (results r shape t p) then some (results r shape t p)
    else none) = some x ↔ _
  rw [← eq]
  split
  · rename_i h
    simp [h]
  · rename_i h
    simp [h]

theorem procedure_sound (t : Prover) (p : Two) (x : Output)
    (ok : (procedure r shape b t p.2.1 p.2.2).run p.1 = some x) :
    results r shape t p = x ∧ Found r shape (once b) t (two p) := by
  have pair := (procedure_iff r shape b t p x).mp ok
  exact ⟨pair.2,pair_found r shape (once b) t p pair.1⟩

def success (t : Prover) (p : Two) :=
  ((procedure r shape b t p.2.1 p.2.2).run p.1).isSome = true

theorem RingModel.procedure_recovered (t : Prover) {V T : Type} [AddCommGroup V]
    [Module ChallengeRing V] [AddCommGroup T] [Module ChallengeRing T]
    (m : RingModel r shape (once b) t V T) (p : Two) (ok : success r shape b t p) :
    m.Recovered (two p) := by
  obtain ⟨x,hx⟩ := Option.isSome_iff_exists.mp ok
  exact m.recover (procedure_sound r shape b t p x hx).2

theorem procedure_cubic {S : Type} [Fintype S] [Nonempty S] (prover : S → Prover)
    {q : ℕ} (limit : ∀ s, (prover s).QueryBound q)
    {e : ℝ} (he : 0 ≤ e)
    (win : e + (q+1 : ℕ) / (2^128 : ℝ) ≤
      chance (fun p : S × Oracle => accepts r shape (once b) (prover p.1) p.2)) :
    e^3 / ((q+1 : ℕ) : ℝ)^2 ≤ chance (fun p : S × Two => success r shape b (prover p.1) p.2) := by
  refine average_cubic (fun s => accepts r shape (once b) (prover s))
    (fun s => success r shape b (prover s)) (by positivity) (μ := 1 / 2^129) ?_ he ?_
  · intro s τ ht
    apply (pair_scaled r shape (once b) (prover s) (limit s) τ ht).trans
    apply add_le_add _ le_rfl
    apply chance_mono
    intro p pair
    rw [success,(procedure_iff r shape b _ p _).mpr ⟨pair,rfl⟩]
    rfl
  · convert win using 2
    ring

end
end Whiteout.FiatShamir
