import ProtogaLattice.Implementation.Compression.Akita.Terminal.Fork.Replay
import ProtogaLattice.Proofs.Compression.Akita.Terminal.Fork.InverseCoverage

/-!
# Running the terminal direct-opening equations on the group drawn from the queried permutation
-/

namespace ProtogaLattice.Exec.IVC.Lane.AkitaTerminalSuffixOracle

open CompressedArgument CompressedPrefix AkitaTerminalCheck AkitaTerminalReplay AkitaTerminalNonceSupport
  AkitaRecursiveGroups AkitaRecursiveFold AkitaTerminalPoolOrbit AkitaTerminalPoolGrinding AkitaTerminalPoolReplay
  AkitaTerminalPoolSimulation AkitaTerminalCheckpointSearch AkitaTerminalPoolOracle AkitaTerminalNonceInputs RoK

structure Header where
  e : Fin eFieldElems → ZMod Params.v1Modulus
  digest : Bytes
  start : AkitaOrdinaryChild.Cursor
  nonces : Nonces
  tail : Bytes

def head (row : ℕ × ℕ) (p : Prepared) : Option Header := do
  let codec := (IVC.ClearProofCodec.coefficient (q := Params.v1Modulus) (by decide)).vector eFieldElems
  let (e,raw) ← readFixed codec p.remaining
  let tag := raw.take 32
  guard (tag.length=32)
  let s := (List.ofFn e).foldl (fun a v => a.word v.val.toUInt64) p.state
  let start := (List.range 4).foldl (fun a j => a.word (wordValue ((tag.drop (8*j)).take 8)).toUInt64) s
  let levels ← schedule row
  guard (levels[6]? = some (single 3 .selective64 5 64))
  guard (start.state.size=25 ∧ start.lane ≤ 17)
  let (r,mid) ← AkitaFoldResponseNonce.read 4096 (raw.drop 32)
  let (w,tail) ← AkitaFoldResponseNonce.read 1024 mid
  return ⟨e,tag,start,(r,w),tail⟩

def build (h : Header) (c : Challenges) : Option Response := do
  let (z,tail) ← readBounded h.tail
  let ePrefix := fun i : Fin 4 => RqC.ofFn fun j : Fin 64 => h.e ⟨i.val*64+j.val,by change i.val*64+j.val < 256; omega⟩
  return ⟨ePrefix,h.digest,z,c,AkitaTerminalPower.challengeInverse (c 4),tail⟩

def nativeRead (row : ℕ × ℕ) (p : Prepared) : Option Response := do
  let h ← head row p
  let c ← sample h.start h.nonces
  build h c

theorem terminal_level (row : ℕ × ℕ) (levels : List Level) (ok : schedule row = some levels) :
    levels[6]? = some (single 3 .selective64 5 64) := by
  unfold schedule at ok
  split at ok <;> first | (cases ok; rfl) | contradiction

theorem bind_same {α β : Type*} (v : Option α) (f g : α → Option β)
    (same : ∀ x, f x = g x) : v.bind f = v.bind g := congrArg (Option.bind v) (funext same)

attribute [local irreducible] AkitaOrdinaryChild.Cursor.word afterWork AkitaRingSwitch.workPasses drawGroups
  AkitaFoldResponseNonce.read AkitaTerminalPower.challengeInverse readBounded

set_option maxRecDepth 8192 in
theorem native_replay (row : ℕ × ℕ) (p : Prepared) : nativeRead row p = readResponse row p := by
  unfold nativeRead head readResponse
  simp only [Option.bind_eq_bind,Option.bind_assoc]
  congr 1
  funext pair
  obtain ⟨e,raw⟩ := pair
  dsimp only
  congr 1
  funext _
  cases sch : schedule row with
  | none => simp only [readAt,sch,Option.bind_eq_bind,Option.bind_none]
  | some levels =>
    simp only [readAt,sch,terminal_level row levels sch,Option.bind_eq_bind,Option.bind_some,guard,ite_true,pure]
    simp only [AkitaRecursiveFold.read,sample,Option.bind_eq_bind,Option.bind_assoc,Option.bind_some,pure,single]
    apply bind_same
    intro _
    apply bind_same
    intro r
    apply bind_same
    intro w
    apply bind_same
    intro _
    apply bind_same
    rintro ⟨groups,stream⟩
    cases groups with
    | nil => rfl
    | cons g gs =>
      cases gs with
      | cons => rfl
      | nil =>
        by_cases fits : g.group.count=5 <;> simp [interpret,fits,build]
        rfl

def entrance (entry : Entrance) (runs : List Run) (offset : ℕ) : Option Prepared := do
  guard (finish entry runs offset)
  let pre := entry.predecessor
  guard (registered pre.row ∧ pre.witnessLength=witnessLength ∧ pre.setupPrefixPresent=false ∧ pre.openingPoint.length=openingArity)
  eor entry

def direct (pre : Predecessor) (p : Prepared) (budget : ℕ) (r : Response) : Option Response := do
  guard (r.remaining=[])
  let A ← loadMatrix budget
  let zs ← payload r.zPayload
  guard (equations pre p A r zs)
  return r

def preflight (entry : Entrance) (runs : List Run) (offset : ℕ) : Option (Prepared × Header) := do
  let p ← entrance entry runs offset
  let h ← head entry.predecessor.row p
  return (p,h)

def complete (pre : Predecessor) (p : Prepared) (h : Header) (budget : ℕ) (coins : Option Challenges) :=
  coins.bind fun c => (build h c).bind (direct pre p budget)

def fixedResponse (entry : Entrance) (runs : List Run) (offset budget : ℕ) : Option Response := do
  let (p,h) ← preflight entry runs offset
  complete entry.predecessor p h budget (sample h.start h.nonces)

theorem fixed_eq (entry : Entrance) (runs : List Run) (offset budget : ℕ) :
    fixedResponse entry runs offset budget = verify entry runs offset budget := by
  have same : verify entry runs offset budget =
      (entrance entry runs offset).bind fun p => (readResponse entry.predecessor.row p).bind (direct entry.predecessor p budget) := by
    simp only [verify,entrance,direct,Option.bind_eq_bind,Option.bind_assoc]
    rfl
  rw [same]
  simp only [fixedResponse,preflight,Option.bind_eq_bind,Option.bind_assoc]
  apply bind_same
  intro p
  rw [← native_replay]
  simp only [nativeRead,complete,Option.bind_eq_bind,Option.bind_assoc,pure,Option.bind_some]

def groupRead (x : AkitaTerminalPoolOrbit.State) : OracleRun (Option (Vector Ring 5)) :=
  collect (fun rows =>
    let bytes := rows.flatMap fun s => List.ofFn s.1
    .pure (checkBytes bytes.head? ((bytes.drop 8).take 5112))) [] x 38

theorem group_run (x : AkitaTerminalPoolOrbit.State) (p : World) :
    (groupRead x).run (PermQuery.answer p) = reader p (fun s => List.ofFn s.1) x := by
  rw [← output_count,groupRead,collect_count]
  rfl

abbrev Receipt := AkitaTerminalPoolOrbit.State × Response

def mark (x : AkitaTerminalPoolOrbit.State) (r : Option Response) : Option Receipt := r.map (x,·)

def oracleVerify (entry : Entrance) (runs : List Run) (offset budget : ℕ) : OracleRun (Option Receipt) :=
  match preflight entry runs offset with
  | none => .pure none
  | some (p,h) =>
    let x := input h.start h.nonces
    (groupRead x).bind fun coins => .pure (mark x (complete entry.predecessor p h budget (coins.map Vector.get)))

theorem receipt_law (entry : Entrance) (runs : List Run) (offset budget : ℕ) (p : Prepared) (h : Header) (world : World)
    (parsed : preflight entry runs offset = some (p,h)) :
    (oracleVerify entry runs offset budget).run (PermQuery.answer world) =
      let x := input h.start h.nonces
      mark x (complete entry.predecessor p h budget ((reader world (fun s => List.ofFn s.1) x).map Vector.get)) := by
  simp only [oracleVerify,parsed,OracleComp.run_bind,group_run,OracleComp.run]

theorem oracle_budget (entry : Entrance) (runs : List Run) (offset budget : ℕ) :
    (oracleVerify entry runs offset budget).QueryBound 38 := by
  unfold oracleVerify
  cases preflight entry runs offset with
  | none => exact .pure _ _
  | some pair =>
    obtain ⟨p,h⟩ := pair
    change ((groupRead _).bind _).QueryBound (38+0)
    apply OracleComp.QueryBound.bind (collect_budget _ 0 (fun s => .pure _ _) _ _ 38) (OracleComp.Ensures.of_forall (fun _ => trivial) _)
    intro v _
    exact .pure _ 0

def responseWith (draw : Header → Option (Vector Ring 5)) (entry : Entrance) (runs : List Run) (offset budget : ℕ) :=
  (preflight entry runs offset).bind fun (p,h) => complete entry.predecessor p h budget ((draw h).map Vector.get)

def fixedDraw (h : Header) :=
  reader Keccak.keccakF (Keccak.rateBytes 136) ((h.start.word h.nonces.1.val.toUInt64).word h.nonces.2.val.toUInt64).state

theorem fixed_reader (entry : Entrance) (runs : List Run) (offset budget : ℕ) :
    responseWith fixedDraw entry runs offset budget = verify entry runs offset budget := by
  rw [← fixed_eq]
  unfold responseWith fixedResponse
  cases preflight entry runs offset with
  | none => rfl
  | some pair =>
    obtain ⟨p,h⟩ := pair
    simp only [Option.bind_eq_bind,Option.bind_some,fixedDraw,AkitaTerminalPoolReplay.native]

theorem forget_mark (x : AkitaTerminalPoolOrbit.State) (r : Option Response) :
    (mark x r).map Prod.snd = r := by cases r <;> rfl

theorem oracle_reader (entry : Entrance) (runs : List Run) (offset budget : ℕ) (world : World) :
    ((oracleVerify entry runs offset budget).run (PermQuery.answer world)).map Prod.snd =
      responseWith (fun h => reader world (fun s => List.ofFn s.1) (input h.start h.nonces)) entry runs offset budget := by
  cases parsed : preflight entry runs offset with
  | none => simp only [oracleVerify,responseWith,parsed,OracleComp.run,Option.map_none,Option.bind_none]
  | some pair =>
    obtain ⟨p,h⟩ := pair
    rw [receipt_law entry runs offset budget p h world parsed,responseWith,parsed]
    exact forget_mark _ _

theorem guarded {P : Prop} [Decidable P] {u : Unit} (ok : (guard P : Option Unit) = some u) : P := by
  by_contra no
  simp [guard,no] at ok

theorem header_size (row : ℕ × ℕ) (p : Prepared) (h : Header) (parsed : head row p = some h) :
    h.start.state.size=25 ∧ h.start.lane ≤ 17 := by
  unfold head at parsed
  obtain ⟨⟨_,_⟩,_,parsed⟩ := Option.bind_eq_some_iff.mp parsed
  obtain ⟨_,_,parsed⟩ := Option.bind_eq_some_iff.mp parsed
  obtain ⟨_,_,parsed⟩ := Option.bind_eq_some_iff.mp parsed
  obtain ⟨_,_,parsed⟩ := Option.bind_eq_some_iff.mp parsed
  obtain ⟨_,size,parsed⟩ := Option.bind_eq_some_iff.mp parsed
  obtain ⟨⟨_,_⟩,_,parsed⟩ := Option.bind_eq_some_iff.mp parsed
  obtain ⟨⟨_,_⟩,_,parsed⟩ := Option.bind_eq_some_iff.mp parsed
  cases Option.some.inj parsed
  exact guarded size

theorem complete_coins (pre : Predecessor) (p : Prepared) (h : Header) (budget : ℕ) (coins : Option Challenges)
    (r : Response) (ok : complete pre p h budget coins = some r) : coins = some r.challenges := by
  unfold complete at ok
  obtain ⟨c,selected,rest⟩ := Option.bind_eq_some_iff.mp ok
  obtain ⟨s,built,checked⟩ := Option.bind_eq_some_iff.mp rest
  unfold direct at checked
  obtain ⟨_,_,checked⟩ := Option.bind_eq_some_iff.mp checked
  obtain ⟨_,_,checked⟩ := Option.bind_eq_some_iff.mp checked
  obtain ⟨_,_,checked⟩ := Option.bind_eq_some_iff.mp checked
  obtain ⟨_,_,same⟩ := Option.bind_eq_some_iff.mp checked
  cases Option.some.inj same
  obtain ⟨⟨_,_⟩,_,done⟩ := Option.bind_eq_some_iff.mp built
  cases Option.some.inj done
  exact selected

theorem issued (entry : Entrance) (runs : List Run) (offset budget : ℕ) (world : World) (x : AkitaTerminalPoolOrbit.State)
    (r : Response) (ok : (oracleVerify entry runs offset budget).run (PermQuery.answer world) = some (x,r)) :
    Tagged x ∧ reader world (fun s => List.ofFn s.1) x = some (Vector.ofFn r.challenges) := by
  cases parsed : preflight entry runs offset with
  | none => simp only [oracleVerify,parsed,OracleComp.run,reduceCtorEq] at ok
  | some pair =>
    obtain ⟨p,h⟩ := pair
    rw [receipt_law entry runs offset budget p h world parsed] at ok
    obtain ⟨s,done,eqn⟩ := Option.map_eq_some_iff.mp ok
    cases eqn
    obtain ⟨p',_,next⟩ := Option.bind_eq_some_iff.mp parsed
    obtain ⟨h',header,pair⟩ := Option.bind_eq_some_iff.mp next
    cases Option.some.inj pair
    obtain ⟨size,room⟩ := header_size _ _ _ header
    have coins := complete_coins _ _ _ _ _ _ done
    obtain ⟨v,read,symbols⟩ := Option.map_eq_some_iff.mp coins
    exact ⟨nonce_tag _ size room _,read.trans (congrArg some ((AkitaSharedPool.asVector.apply_symm_apply v).symm.trans (congrArg Vector.ofFn symbols)))⟩

end ProtogaLattice.Exec.IVC.Lane.AkitaTerminalSuffixOracle
