import Fresh24Fork

/-! Terminal framing from Akita `d50f700`, `receive_bounded_bytes` and `receive_byte_group`.
The result concerns this difference between the native encoding and SuperNeo #296's replay. -/

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 1100000

namespace ProtogaLattice.Akita.Fresh24.Framing
open NightstreamFPrime.Spec.Compression.Akita.Replay
open Replayer

inductive Kind | ordinary | bounded | terminal deriving DecidableEq
def kind : Op → Kind
  | .bounded .. => .bounded
  | .terminal .. => .terminal
  | _ => .ordinary

private theorem erase_kind (op : Op) : kind (Op.erase op) = kind op := by cases op <;> rfl

private theorem layout_kinds :
    (skeleton (layout24 0 0)).map kind = List.replicate 1576 .ordinary ++ [.bounded, .terminal] := by
  decide +kernel

theorem kinds {zMax rice : ℕ} {plan : Array Run} {ops : Array Op}
    (generated : script (layout24 zMax rice) plan = .ok ops) :
    ops.toList.map kind = List.replicate 1576 .ordinary ++ [.bounded, .terminal] := by
  have erased : ops.toList.map Op.erase = skeleton (layout24 0 0) := by rw [script_erase generated]; rfl
  rw [← layout_kinds, ← erased, List.map_map]
  exact List.map_congr_left fun x _ => (erase_kind x).symm

def framedStep (pub : Public) (proof : ByteArray) (messages : Array Message) (i : ℕ) : Op → ReplayM Unit
  | .bounded key _ => do
      let m ← message i messages
      absorb (le64 (m.size - 4))
      let payload := proof.extract (m.offset + 4) (m.offset + m.size)
      if !payload.isEmpty then absorb (wordPadded payload)
      let .bytes value := m.data | throw (.mismatch i)
      modify fun s => { s with derived := { s.derived with bytes := s.derived.bytes.insert key value } }
  | op => step pub proof messages i op

def framedRun (pub : Public) (proof : ByteArray) (messages : Array Message) :
    List (Op × ℕ) → Replayer → Except Stop Unit × Replayer
  | [], s => (.ok (), s)
  | (op,i)::l, s =>
    match ((framedStep pub proof messages i op).run).run s with
    | (.ok _, s₁) => framedRun pub proof messages l s₁
    | (.error e, s₁) => (.error e, s₁)

attribute [local irreducible] step

private theorem before_bound (pub : Public) (proof : ByteArray) (ms : Array Message)
    (xs : List (Op × ℕ)) (s : Replayer) (h : ∀ x ∈ xs, kind x.1 ≠ .bounded) :
    framedRun pub proof ms xs s = runFrom pub proof ms xs s := by
  induction xs generalizing s with
  | nil => rfl
  | cons x xs ih =>
    obtain ⟨op,i⟩ := x
    have before : kind op ≠ .bounded := h _ List.mem_cons_self
    have eq : framedStep pub proof ms i op = step pub proof ms i op := by
      cases op <;> first | exact False.elim (before rfl) | rfl
    rw [framedRun, runFrom_cons, eq]
    dsimp only [Prod.fst, Prod.snd]
    cases hr : ((step pub proof ms i op).run).run s with
    | mk res next => cases res with
      | ok _ => exact ih next (fun y hy => h y (List.mem_cons_of_mem _ hy))
      | error _ => rfl

private theorem last_cut : stageCut 492 = 1574 := by decide +kernel

theorem before_payload {pub : Public} {zMax rice : ℕ}
    (generated : script (layout24 zMax rice) pub.plan = .ok pub.ops)
    (proof : ByteArray) (ms : Array Message) (cut : Nat) (hcut : cut ≤ 1576) (s : Replayer) :
    framedRun pub proof ms (pub.ops.zipIdx.toList.take cut) s =
      runFrom pub proof ms (pub.ops.zipIdx.toList.take cut) s := by
  apply before_bound
  intro pair member
  obtain ⟨i,hi,rfl⟩ := List.mem_iff_getElem.mp member
  have il : i < 1576 := by simp only [List.length_take] at hi; omega
  have io : i < pub.ops.size := by
    have len := hi
    simp only [List.length_take, Array.length_toList, Array.size_zipIdx,lt_min_iff] at len
    exact len.2
  have hk := congrArg (fun l => l[i]?) (kinds generated)
  simp only [List.getElem?_map,Array.getElem?_toList,Array.getElem?_eq_getElem io,
    Option.map_some,List.getElem?_append_left (by simpa using il : i < (List.replicate 1576 Kind.ordinary).length),
    List.getElem?_replicate,il,ite_true,Option.some.injEq] at hk
  simpa only [List.getElem_take,Array.getElem_toList,Array.getElem_zipIdx,hk] using
    (show Kind.ordinary ≠ .bounded by decide)

theorem fork_prefix {pub : Public} {zMax rice : ℕ}
    (generated : script (layout24 zMax rice) pub.plan = .ok pub.ops)
    (proof : ByteArray) (ms : Array Message) (k : Fin 493) (s : Replayer) :
    framedRun pub proof ms (pub.ops.zipIdx.toList.take (stageCut k + 1)) s =
      runFrom pub proof ms (pub.ops.zipIdx.toList.take (stageCut k + 1)) s := by
  have limit : stageCut k ≤ 1574 := by
    by_cases last : k.val = 492
    · rw [last, last_cut]
    · have := stageCut_lt (j := k.val) (k := 492) (by omega) (by decide)
      rw [last_cut] at this; omega
  exact before_payload generated proof ms _ (by omega) s

/-- Squeeze addresses in execution order. Each address contains the prior duplex history and request width. -/
def squeezeAddresses : List Duplex.Event → List (List Duplex.Event × Nat)
  | [] => []
  | .absorb _ :: es => squeezeAddresses es
  | .squeeze n :: es => squeezeAddresses es ++ [(es, n)]

private def SameExceptSponge (a b : Except Stop Unit × Replayer) : Prop :=
  ∃ sponge, a = (b.1, {b.2 with sponge := sponge}) ∧
    squeezeAddresses sponge.events = squeezeAddresses b.2.sponge.events

private theorem bounded_result (pub : Public) (proof : ByteArray) (ms : Array Message)
    (i n : Nat) (k : Key) (s : Replayer) :
    SameExceptSponge (((framedStep pub proof ms i (.bounded k n)).run).run s)
      (((step pub proof ms i (.bounded k n)).run).run s) := by
  simp only [framedStep, step, run_bind, run_message]
  cases found : ms[s.next]? with
  | none => exact ⟨s.sponge,rfl,rfl⟩
  | some m =>
    cases m with | mk offset size data =>
    cases empty : (proof.extract (offset+4) (offset+size)).isEmpty
    all_goals
      cases data <;> dsimp only <;>
        simp only [empty, run_bind, run_absorb, run_throw, run_modify, Bool.not_true,
          Bool.not_false, ite_true, ite_false, Bool.false_eq_true] <;> refine ⟨_, rfl, ?_⟩ <;> simp only [Duplex.absorb_events, squeezeAddresses]

private theorem terminal_result (pub : Public) (proof : ByteArray) (ms : Array Message)
    (i level : Nat) (s : Replayer) (sp : Duplex)
    (queries : squeezeAddresses sp.events = squeezeAddresses s.sponge.events) :
    SameExceptSponge (((step pub proof ms i (.terminal level)).run).run {s with sponge := sp})
      (((step pub proof ms i (.terminal level)).run).run s) := by
  rw [step_terminal, step_terminal]
  have eq : terminalValue pub {s with sponge := sp} level = terminalValue pub s level := rfl
  rw [eq]
  cases t : terminalValue pub s level with
  | none => exact ⟨sp,rfl,queries⟩
  | some value => cases value <;> exact ⟨sp,rfl,queries⟩


private theorem final_pair (pub : Public) (proof : ByteArray) (ms : Array Message)
    (k : Key) (n i level j : Nat) (s : Replayer) :
    SameExceptSponge (framedRun pub proof ms [(.bounded k n,i),(.terminal level,j)] s)
      (runFrom pub proof ms [(.bounded k n,i),(.terminal level,j)] s) := by
  obtain ⟨sp, split, queries⟩ := bounded_result pub proof ms i n k s
  rw [framedRun, runFrom_cons]
  dsimp only [Prod.fst, Prod.snd]
  cases hr : ((step pub proof ms i (.bounded k n)).run).run s with
  | mk result after =>
    rw [hr] at split queries
    rw [split]
    cases result with
    | error e => exact ⟨sp,rfl,queries⟩
    | ok u =>
      cases u
      change SameExceptSponge (framedRun _ _ _ [(.terminal level,j)] {after with sponge := sp}) (runFrom _ _ _ [(.terminal level,j)] after)
      rw [framedRun, runFrom_cons]
      dsimp only [Prod.fst,Prod.snd,framedStep]
      obtain ⟨sp', last, terminalQueries⟩ := terminal_result pub proof ms j level after sp queries
      cases ht : ((step pub proof ms j (.terminal level)).run).run after with
      | mk result₂ after₂ =>
        rw [ht] at last terminalQueries
        rw [last]
        cases result₂ with
        | error e => exact ⟨sp',rfl,terminalQueries⟩
        | ok u => cases u; exact ⟨sp',rfl,terminalQueries⟩



private theorem run_result (pub : Public) (proof : ByteArray) (ms : Array Message)
    (xs : List (Op × ℕ)) (n : Nat) (s : Replayer)
    (shape : xs.map (fun x => kind x.1) = List.replicate n .ordinary ++ [.bounded,.terminal]) :
    SameExceptSponge (framedRun pub proof ms xs s) (runFrom pub proof ms xs s) := by
  induction n generalizing xs s with
  | zero =>
    cases xs with
    | nil => simp at shape
    | cons a rest => cases rest with
      | nil => simp at shape
      | cons b rest =>
        have len := congrArg List.length shape
        simp only [List.length_map, List.length_cons, List.length_nil, List.replicate_zero, List.nil_append] at len
        have restEmpty : rest = [] := List.length_eq_zero_iff.mp (by omega)
        subst rest
        rcases a with ⟨a,i⟩; rcases b with ⟨b,j⟩
        simp only [List.map_cons,List.map_nil,List.replicate_zero,List.nil_append,List.cons.injEq,and_true] at shape
        rcases shape with ⟨ha,hb⟩
        cases a <;> try contradiction
        cases b <;> try contradiction
        exact final_pair pub proof ms _ _ _ _ _ s
  | succ n ih =>
    cases xs with
    | nil => simp [List.replicate_succ] at shape
    | cons x rest =>
      rcases x with ⟨op,i⟩
      simp only [List.map_cons, List.replicate_succ, List.cons_append, List.cons.injEq] at shape
      obtain ⟨hd,tl⟩ := shape
      have eq : framedStep pub proof ms i op = step pub proof ms i op := by
        cases op <;> first | contradiction | rfl
      rw [framedRun, runFrom_cons, eq]
      dsimp only [Prod.fst,Prod.snd]
      cases hr : ((step pub proof ms i op).run).run s with
      | mk result after => cases result with
        | error _ => exact ⟨_,rfl,rfl⟩
        | ok u => cases u; exact ih _ after tl

private theorem registered_result {pub : Public} {zMax rice : ℕ}
    (generated : script (layout24 zMax rice) pub.plan = .ok pub.ops)
    (proof : ByteArray) (ms : Array Message) (s : Replayer) :
    SameExceptSponge (framedRun pub proof ms pub.ops.zipIdx.toList s)
      (runFrom pub proof ms pub.ops.zipIdx.toList s) := by
  have maps : pub.ops.zipIdx.toList.map (fun x => kind x.1) = pub.ops.toList.map kind := by
    apply List.ext_getElem <;> simp
  exact run_result pub proof ms pub.ops.zipIdx.toList 1576 s (maps.trans (kinds generated))

theorem result {pub : Public} {zMax rice : ℕ}
    (generated : script (layout24 zMax rice) pub.plan = .ok pub.ops)
    (proof : ByteArray) (ms : Array Message) (s : Replayer) :
    let a := framedRun pub proof ms pub.ops.zipIdx.toList s
    let b := runFrom pub proof ms pub.ops.zipIdx.toList s
    a.1 = b.1 ∧ a.2.derived = b.2.derived := by
  obtain ⟨_,eq,_⟩ := registered_result generated proof ms s
  rw [eq]
  exact ⟨rfl, rfl⟩

theorem squeeze_addresses_eq {pub : Public} {zMax rice : ℕ}
    (generated : script (layout24 zMax rice) pub.plan = .ok pub.ops)
    (proof : ByteArray) (ms : Array Message) (s : Replayer) :
    squeezeAddresses (framedRun pub proof ms pub.ops.zipIdx.toList s).2.sponge.events =
      squeezeAddresses (runFrom pub proof ms pub.ops.zipIdx.toList s).2.sponge.events := by
  obtain ⟨_,eq,queries⟩ := registered_result generated proof ms s
  rw [eq]
  exact queries

theorem verdict_eq {pub : Public} {zMax rice : ℕ}
    (generated : script (layout24 zMax rice) pub.plan = .ok pub.ops)
    (proof : ByteArray) (ms : Array Message) (checks : Array Message → Verdict) :
    verdictOf (match (framedRun pub proof ms pub.ops.zipIdx.toList (channelStart pub)).1 with
        | .ok () => none | .error stop => some stop) checks ms =
      verdict pub pub.ops proof checks ms := by
  rw [(result generated proof ms (channelStart pub)).1, verdict, replay_stop]
  cases (runFrom pub proof ms pub.ops.zipIdx.toList (channelStart pub)).1 <;> rfl

#audit_axioms ProtogaLattice.Akita.Fresh24.Framing.kinds
#audit_axioms ProtogaLattice.Akita.Fresh24.Framing.before_payload
#audit_axioms ProtogaLattice.Akita.Fresh24.Framing.fork_prefix
#audit_axioms ProtogaLattice.Akita.Fresh24.Framing.squeeze_addresses_eq
#audit_axioms ProtogaLattice.Akita.Fresh24.Framing.result
#audit_axioms ProtogaLattice.Akita.Fresh24.Framing.verdict_eq
end ProtogaLattice.Akita.Fresh24.Framing
