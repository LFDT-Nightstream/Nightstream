import ProtogaLattice.Implementation.Compression.Transcript.Prefix
import ProtogaLattice.Implementation.Compression.Files.DirectReplay

/-!
# Producing the fresh messages read by the kind-17 transcript

The prover sends seven coefficients and absorbs the reconstructed nine. For every group
it draws alpha, gamma and beta from the sponge left by the preceding group. The caller
computes named evaluations at the resulting points and supplies the later main
rounds and opening separately.
-/

attribute [local csimp] ProtogaLattice.Exec.cons_eq_consAt

namespace ProtogaLattice.Exec.IVC.Lane.DirectFile

open Circuit CompressedArgument CompressedTranscript
attribute [local instance] Circuit.fact_nonSquare_v1

namespace Fresh

private abbrev Cursor := Sponge × List (Chunk 7) × E × Array E
private abbrev Reader := Sponge × Array Batch × List (Chunk 7)

private def readRound (x : E) (st : Cursor) : Option (ForInStep Cursor) := do
  let m :: tail := st.2.1 | none
  let (r,y,s) ← round st.1 st.2.2.1 (restore m x st.2.2.1)
  return .yield (s,tail,y,st.2.2.2.push r)

private def readBatch (n : ℕ) (st : Reader) : Option (ForInStep Reader) := do
  let (words,t) := squeeze st.1 (2*n)
  let alpha ← extensionValues words
  let (gamma,u) := draw t
  let (beta,v) := draw u
  let z ← forIn alpha (v,st.2.2,0,#[]) readRound
  return .yield (z.1,st.2.1.push ⟨alpha,gamma,beta,z.2.2.2.toList,z.2.2.1⟩,z.2.1)

variable {k : ℕ} {p : Profile} {valid : Bytes → Bool}

private def finish (f : File k p valid) (st : Reader) : Option Replay := do
  let (s,batches,messages) := st
  guard messages.isEmpty
  let claims := (List.ofFn f.named).map List.ofFn
  let mut s := s
  for c in claims do
    s := absorbS s (c.flatMap eElems)
  let (omega,t) := draw s
  let (mu,u) := draw t
  s := u
  let mut value := evaluate (claims.map (evaluate · omega)) mu
  let mut rho := #[]
  for m in List.ofFn f.main.2 do
    let (r,y,state) ← round s value [m 0, value - (m 0 + m 0) - m 1, m 1]
    rho := rho.push r
    value := y
    s := state
  let words := (squeeze (absorbS s (eElems f.witnessValue)) 4).1
  let session := "ProtogaLattice/v1/compress/akita".toUTF8.data.toList ++
    words.flatMap (fun x => wordBytes 8 x.val)
  return ⟨batches.toList,omega,mu,rho.toList,value,session⟩

private theorem replay_eq (key : Key) (runs : Fin k → List Word) (f : File k p valid) :
    replayWords key runs f =
      (forIn p.rounds (start p key (List.ofFn runs) f.witnessCommitment.val.2.val,
        #[],List.ofFn f.fresh) readBatch >>= finish f) := by
  rfl

def coordinates (s : Sponge) : (n : ℕ) → (Fin n → E) × Sponge
  | 0 => (Fin.elim0,s)
  | n+1 =>
    let (x,t) := draw s
    let (xs,u) := coordinates t n
    (Fin.cons x xs,u)

theorem coordinates_spec (s : Sponge) (n : ℕ) :
    extensionValues (squeeze s (2*n)).1 = some (List.ofFn (coordinates s n).1) ∧
    (squeeze s (2*n)).2 = (coordinates s n).2 := by
  induction n generalizing s with
  | zero => simp [coordinates,squeeze,extensionValues]
  | succ n ih =>
    simp only [Nat.mul_succ,squeeze, extensionValues, coordinates, draw, List.ofFn_succ,
      Fin.cons_zero, Fin.cons_succ, ih, Option.map_some, and_self]

abbrev Send (n : ℕ) := (Fin n → E) → E → E → List E → Chunk 7
abbrev Truth (n : ℕ) := (Fin n → E) → E → E → List E → E

structure Correct {n : ℕ} (send : Send n) (truth : Truth n) : Prop where
  start : ∀ α γ β, truth α γ β [] = 0
  step : ∀ α γ β point (h : point.length < n),
    let value := truth α γ β point
    let full := restore (send α γ β point) (α ⟨point.length,h⟩) value
    evaluate full 0 + evaluate full 1 = value ∧
      ∀ c, evaluate full c = truth α γ β (point ++ [c])

structure Result where
  wire : List (Chunk 7)
  state : Sponge
  rho : Array E
  value : E

def produce (send : List E → Chunk 7) (s : Sponge) (rho : Array E) (value : E) : List E → Result
  | [] => ⟨[],s,rho,value⟩
  | x::xs =>
    let m := send rho.toList
    let full := restore m x value
    let (r,t) := draw (absorbS s (full.flatMap eElems))
    let rest := produce send t (rho.push r) (evaluate full r) xs
    {rest with wire := m :: rest.wire}

private theorem consume {α β : Type} {f : α → β → Option (ForInStep β)}
    {x : α} {b b' : β} (xs : List α) (step : f x b = some (.yield b')) :
    forIn (x :: xs) b f = forIn xs b' f := by
  rw [List.forIn_cons,step]
  rfl

private theorem produce_ok {n : ℕ} {send : Send n} {truth : Truth n} (correct : Correct send truth)
    (α : Fin n → E) (γ β : E) (s : Sponge) (rho : Array E) (xs : List E)
    (size : rho.size + xs.length = n) (suffix : (List.ofFn α).drop rho.size = xs)
    (extra : List (Chunk 7)) :
    let current := truth α γ β rho.toList
    let z := produce (send α γ β) s rho current xs
    forIn xs (s,z.wire ++ extra,current,rho) readRound = some (z.state,extra,z.value,z.rho) ∧
    z.rho.size = n ∧ z.value = truth α γ β z.rho.toList := by
  induction xs generalizing s rho with
  | nil => simp [produce, show rho.size = n by simpa using size]
  | cons x xs ih =>
    have short : rho.size < n := by simp only [List.length_cons] at size; omega
    rw [List.drop_eq_getElem_cons (by simpa using short), List.getElem_ofFn] at suffix
    obtain ⟨rfl,rest⟩ := List.cons.inj suffix
    have step := correct.step α γ β rho.toList (by simpa)
    simp only [Array.length_toList] at step
    let v := truth α γ β rho.toList
    let m := send α γ β rho.toList
    let c := restore m (α ⟨rho.size,short⟩) v
    let r := draw (absorbS s (c.flatMap eElems))
    have read : round s v c = some (r.1,evaluate c r.1,r.2) := by
      have sum : evaluate c 0 + evaluate c 1 = v := step.1
      simp only [round, guard, sum, ite_true, pure_bind]
      rfl
    have next : evaluate c r.1 = truth α γ β (rho.push r.1).toList := by
      rw [Array.toList_push]; exact step.2 _
    have tail := ih r.2 (rho.push r.1) (by simp; simp at size; omega) (by simpa using rest)
    let z := produce (send α γ β) r.2 (rho.push r.1) (evaluate c r.1) xs
    have pass : readRound (α ⟨rho.size,short⟩) (s,m :: (z.wire ++ extra),v,rho) =
        some (.yield (r.2,z.wire ++ extra,evaluate c r.1,rho.push r.1)) := by
      unfold readRound
      dsimp only
      rw [read]
      rfl
    rw [← next] at tail
    exact ⟨(consume xs pass).trans tail.1, tail.2⟩

variable {ι : Type} {width : ι → ℕ}

structure Output where
  wire : List (Chunk 7)
  state : Sponge
  batches : List Batch

def batches (send : ∀ i, Send (width i)) (s : Sponge) : List ι → Output
  | [] => ⟨[],s,[]⟩
  | i::is =>
    let (α,t) := coordinates s (width i)
    let (γ,u) := draw t
    let (β,v) := draw u
    let z := produce (send i α γ β) v #[] 0 (List.ofFn α)
    let rest := batches send z.state is
    ⟨z.wire ++ rest.wire,rest.state,
      ⟨List.ofFn α,γ,β,z.rho.toList,z.value⟩ :: rest.batches⟩

def Matches (truth : ∀ i, Truth (width i)) (i : ι) (b : Batch) : Prop :=
  ∃ α : Fin (width i) → E, b.alpha = List.ofFn α ∧ b.rho.length = width i ∧
    b.value = truth i α b.gamma b.beta b.rho

private theorem batches_ok (send : ∀ i, Send (width i)) (truth : ∀ i, Truth (width i))
    (correct : ∀ i, Correct (send i) (truth i)) (s : Sponge) (acc : Array Batch) (groups : List ι) :
    let z := batches send s groups
    forIn (groups.map width) (s,acc,z.wire) readBatch =
      some (z.state,acc ++ z.batches.toArray,[]) ∧
    List.Forall₂ (Matches truth) groups z.batches := by
  induction groups generalizing s acc with
  | nil => simp [batches]
  | cons i is ih =>
    let α := (coordinates s (width i)).1
    let t := (coordinates s (width i)).2
    let γ := (draw t).1
    let u := (draw t).2
    let β := (draw u).1
    let v := (draw u).2
    let first := produce (send i α γ β) v #[] 0 (List.ofFn α)
    let rest := batches send first.state is
    let b : Batch := ⟨List.ofFn α,γ,β,first.rho.toList,first.value⟩
    have ready := produce_ok (correct i) α γ β v #[] (List.ofFn α) (by simp) (by simp) rest.wire
    simp only [(correct i).start] at ready
    have next := ih first.state (acc.push b)
    have coord := coordinates_spec s (width i)
    have pass : readBatch (width i) (s,acc,first.wire ++ rest.wire) =
        some (.yield (first.state,acc.push b,rest.wire)) := by
      simp only [readBatch,coord.1,coord.2]
      change (forIn (List.ofFn α) (v,first.wire ++ rest.wire,0,#[]) readRound >>=
        fun z => some (ForInStep.yield (z.1,acc.push ⟨List.ofFn α,γ,β,z.2.2.2.toList,z.2.2.1⟩,z.2.1))) = _
      rw [ready.1]
      rfl
    refine ⟨(consume (is.map width) pass).trans ?_,?_⟩
    · change _ = some (rest.state, acc ++ (b :: rest.batches).toArray, [])
      rw [List.toArray_cons, ← Array.append_assoc, ← Array.push_eq_append]
      exact next.1
    · have good : Matches truth i b :=
        ⟨α,rfl, (Array.length_toList.trans ready.2.1),ready.2.2⟩
      exact .cons good next.2

private theorem traverse {α β : Type} (f : α → β → Option (ForInStep β))
    (each : ∀ x b, ∃ t, f x b = some (.yield t)) (xs : List α) (b : β) :
    ∃ t, forIn xs b f = some t := by
  induction xs generalizing b with
  | nil => exact ⟨b,rfl⟩
  | cons x xs ih =>
    obtain ⟨u,hu⟩ := each x b
    exact (consume xs hu).symm ▸ ih u

abbrev MainState := Sponge × E × Array E

def quadratic (m : Chunk 2) (st : MainState) : Option (ForInStep MainState) := do
  let v := st.2.1
  let (r,y,t) ← round st.1 v [m 0, v - (m 0 + m 0) - m 1, m 1]
  return .yield (t,y,st.2.2.push r)

private theorem finish_ok (f : File k p valid) (s : Sponge) (bs : Array Batch) :
    ∃ d, finish f (s,bs,[]) = some d ∧ d.fresh = bs.toList := by
  obtain ⟨u,hu⟩ := traverse (fun (c : List E) s => pure (ForInStep.yield (absorbS s (c.flatMap eElems))))
    (fun _ _ => ⟨_,rfl⟩) ((List.ofFn f.named).map List.ofFn) s
  let omega := (draw u).1
  let mu := (draw (draw u).2).1
  let startMain := (draw (draw u).2).2
  let value := evaluate (((List.ofFn f.named).map List.ofFn).map (evaluate · omega)) mu
  have step : ∀ m st, ∃ t, quadratic m st = some (.yield t) := by
    intro m st
    let v := st.2.1
    have sum : evaluate [m 0,v - (m 0 + m 0) - m 1,m 1] 0 +
        evaluate [m 0,v - (m 0 + m 0) - m 1,m 1] 1 = v := by
      simp [evaluate]
      ring
    simp only [quadratic,round,guard,show evaluate [m 0,st.2.1 - (m 0 + m 0) - m 1,m 1] 0 +
      evaluate [m 0,st.2.1 - (m 0 + m 0) - m 1,m 1] 1 = st.2.1 from sum,ite_true,pure_bind]
    exact ⟨_,rfl⟩
  obtain ⟨z,hz⟩ := traverse quadratic step (List.ofFn f.main.2) (startMain,value,#[])
  simp only [finish, List.isEmpty_nil,guard,ite_true,pure_bind]
  rw [hu]
  simp only [← Option.pure_def, pure_bind]
  unfold quadratic at hz
  dsimp only at hz
  rw [hz]
  exact ⟨_,rfl,rfl⟩

theorem produce_length (send : List E → Chunk 7) (s : Sponge) (rho : Array E) (v : E) (xs : List E) :
    (produce send s rho v xs).wire.length = xs.length := by
  induction xs generalizing s rho v with
  | nil => rfl
  | cons x xs ih => simp only [produce,List.length_cons,ih]

theorem batches_length (send : ∀ i, Send (width i)) (s : Sponge) (groups : List ι) :
    (batches send s groups).wire.length = (groups.map width).sum := by
  induction groups generalizing s with
  | nil => rfl
  | cons i is ih =>
    simp only [batches,List.length_append,produce_length,List.length_ofFn,ih,List.map_cons,List.sum_cons]

/-- Fill the fresh block in registration order. Compute the named claims at the points
drawn during that same pass. The main rounds and opening still belong to the caller. -/
def fill (send : ∀ i, Send (width i)) (groups : List ι)
    (layout : p.rounds = groups.map width)
    (named : List Batch → Fin k → Chunk 5)
    (key : Key) (runs : Fin k → List Word) (f : File k p valid) : File k p valid :=
  let s := start p key (List.ofFn runs) f.witnessCommitment.val.2.val
  let z := batches send s groups
  have h : z.wire.length = p.rounds.sum := (batches_length send s groups).trans (congrArg List.sum layout.symm)
  {f with named := named z.batches, fresh := arrayFn z.wire.toArray (by simpa only [List.size_toArray] using h)}

theorem fill_fields (send : ∀ i, Send (width i)) (groups : List ι)
    (layout : p.rounds = groups.map width)
    (named : List Batch → Fin k → Chunk 5)
    (key : Key) (runs : Fin k → List Word) (f : File k p valid) :
    let s := start p key (List.ofFn runs) f.witnessCommitment.val.2.val
    let z := batches send s groups
    let sent := fill send groups layout named key runs f
    List.ofFn sent.fresh = z.wire ∧ sent.named = named z.batches := by
  intro s z sent
  have size : z.wire.length = p.rounds.sum :=
    (batches_length send s groups).trans (congrArg List.sum layout.symm)
  refine ⟨?_,rfl⟩
  apply List.ext_getElem
  · rw [List.length_ofFn,size]
  intro i hi hj
  rw [List.getElem_ofFn]
  rfl

theorem replay_fill (send : ∀ i, Send (width i)) (truth : ∀ i, Truth (width i))
    (correct : ∀ i, Correct (send i) (truth i)) (groups : List ι)
    (layout : p.rounds = groups.map width)
    (named : List Batch → Fin k → Chunk 5)
    (key : Key) (runs : Fin k → List Word) (f : File k p valid) :
    let s := start p key (List.ofFn runs) f.witnessCommitment.val.2.val
    let z := batches send s groups
    let sent := fill send groups layout named key runs f
    ∃ d, replayWords key runs sent = some d ∧
      d.fresh = z.batches ∧ List.Forall₂ (Matches truth) groups d.fresh := by
  intro s z sent
  obtain ⟨read,ok⟩ := batches_ok send truth correct s #[] groups
  have bytes : List.ofFn sent.fresh = z.wire := (fill_fields send groups layout named key runs f).1
  rw [replay_eq,bytes]
  have h : forIn p.rounds (s,#[],z.wire) readBatch = some (z.state,z.batches.toArray,[]) := by
    rw [layout,read,Array.empty_append]
  obtain ⟨d,done,bs⟩ := finish_ok sent z.state z.batches.toArray
  change d.fresh = z.batches at bs
  refine ⟨d,?_,bs,by rw [bs]; exact ok⟩
  change (forIn p.rounds (s,#[],z.wire) readBatch >>= finish sent) = _
  rw [h]
  exact done

def claimsState (s : Sponge) (claims : List (List E)) :=
  claims.foldl (fun t c => absorbS t (c.flatMap eElems)) s

private theorem claimsState_ok (s : Sponge) (claims : List (List E)) :
    forIn claims s (fun c t => (pure (.yield (absorbS t (c.flatMap eElems))) : Option (ForInStep Sponge))) =
      some (claimsState s claims) := by
  induction claims generalizing s with
  | nil => rfl
  | cons c cs ih =>
    rw [List.forIn_cons]
    exact ih _

/-- Continue at the sponge left by the last fresh group. The scalar prover
supplies the quadratic messages and uses the same named evaluations. -/
theorem replay_main (send : ∀ i, Send (width i)) (truth : ∀ i, Truth (width i))
    (correct : ∀ i, Correct (send i) (truth i)) (groups : List ι)
    (layout : p.rounds = groups.map width)
    (key : Key) (runs : Fin k → List Word) (f : File k p valid) (final : MainState) :
    let s := start p key (List.ofFn runs) f.witnessCommitment.val.2.val
    let z := batches send s groups
    let claims := (List.ofFn f.named).map List.ofFn
    let u := claimsState z.state claims
    let o := draw u
    let m := draw o.2
    List.ofFn f.fresh = z.wire →
    forIn (List.ofFn f.main.2) (m.2,evaluate (claims.map (evaluate · o.1)) m.1,#[]) quadratic = some final →
    ∃ d, replayWords key runs f = some d ∧ d.fresh = z.batches ∧
      List.Forall₂ (Matches truth) groups d.fresh ∧ d.omega = o.1 ∧ d.mu = m.1 ∧
      d.rho = final.2.2.toList ∧ d.mainValue = final.2.1 := by
  intro s z claims u o m wire pass
  obtain ⟨read,ok⟩ := batches_ok send truth correct s #[] groups
  have h : forIn p.rounds (s,#[],z.wire) readBatch = some (z.state,z.batches.toArray,[]) := by
    rw [layout,read,Array.empty_append]
  rw [replay_eq,wire]
  change ∃ d, (forIn p.rounds (s,#[],z.wire) readBatch >>= finish f) = some d ∧ _
  rw [h]
  simp only [← Option.pure_def,pure_bind,finish,List.isEmpty_nil,guard,ite_true,claimsState_ok]
  unfold quadratic at pass
  dsimp only [m,o,u,claims] at pass
  rw [pass]
  exact ⟨_,rfl,rfl,ok,rfl,rfl,rfl,rfl⟩

end Fresh
end ProtogaLattice.Exec.IVC.Lane.DirectFile
