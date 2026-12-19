import ProtogaLattice.Implementation.Nebula.Circuit.Joint
import ProtogaLattice.Proofs.IVC.Scheme.Complete

/-!
# DR-039. Three Starstream spends under the v1 lane protocol

The ledger supplies the trusted starting output and the digest, output index, decoded
amounts and complete output bytes of each canonical transaction. The adapter checks the
transaction statements against the lane openings. No SHA-256 or CBOR theorem is assumed
from the lane proof.
-/

namespace ProtogaLattice.Exec.IVC.Lane.Change

open ProtogaLattice.Math ProtogaLattice.Relations ProtogaLattice.Protocols
  ProtogaLattice.Protocols.IVC ProtogaLattice.Exec ProtogaLattice.Exec.Circuit
  ProtogaLattice.Exec.IVC

local notation "Q" => Params.v1Modulus
attribute [local instance] fact_nonSquare_v1

abbrev Root := Fin 4 → Memory.F
abbrev Id := Fin 8 → Memory.F

structure Coin where
  tx : Id
  index : ℕ
  output : List UInt8
  amount : ℕ
  deriving DecidableEq

structure Spend where
  input : Coin
  change : Coin
  paid : ℕ

def Spend.Valid (s : Spend) (available : Coin) : Prop :=
  s.input = available ∧ 0 < s.paid ∧ 0 < s.change.amount ∧
    s.input.amount = s.paid + s.change.amount

instance (s : Spend) (available : Coin) : Decidable (s.Valid available) := by
  unfold Spend.Valid
  infer_instance

def spend? (available : Coin) (s : Spend) : Option Coin :=
  if s.Valid available then some s.change else none

def replay (start : Coin) (a b c : Spend) : Option Coin := do
  let first ← spend? start a
  let second ← spend? first b
  spend? second c

theorem replay_iff :
  ∀ (start : Coin) (a b c : Spend),
    replay start a b c = some c.change ↔ a.Valid start ∧ b.Valid a.change ∧ c.Valid b.change := by
  intro start a b c
  by_cases ha : a.Valid start
  · by_cases hb : b.Valid a.change
    · simp [replay, spend?, ha, hb]
    · simp [replay, spend?, ha, hb]
  · simp [replay, spend?, ha]

theorem geometry :
  ∀ n capacity : ℕ, (1 ≤ n * capacity ∧ n ∣ 1) ↔ n = 1 ∧ 0 < capacity := by
  intro n capacity
  constructor
  · rintro ⟨fits, divides⟩
    have one := Nat.dvd_one.mp divides
    exact ⟨one, by rw [one, one_mul] at fits; omega⟩
  · rintro ⟨rfl, positive⟩
    exact ⟨by rw [one_mul]; omega, dvd_refl _⟩

theorem coin_payments :
  ∀ (start : Coin) (a b c : Spend), replay start a b c = some c.change →
    [start.tx, a.change.tx, b.change.tx, c.change.tx].Nodup →
    start.amount = 100 → a.paid = 10 → b.paid = 10 → c.paid = 10 →
    a.change.amount = 90 ∧ b.change.amount = 80 ∧ c.change.amount = 70 ∧
    [(a.input.tx, a.input.index), (b.input.tx, b.input.index), (c.input.tx, c.input.index)].Nodup := by
  intro start a b c replayed ids issued first second third
  obtain ⟨va, vb, vc⟩ := (replay_iff start a b c).mp replayed
  have ha := va.2.2.2
  have hb := vb.2.2.2
  have hc := vc.2.2.2
  rw [va.1] at ha ⊢
  rw [vb.1] at hb ⊢
  rw [vc.1] at hc ⊢
  refine ⟨by omega, by omega, by omega, ?_⟩
  simp at ids
  simp [ids.1.1, ids.1.2.1, ids.2.1.1]

structure Frame where
  tx : Id
  initial : Root
  terminal : Root

def advance (prior : Root) (f : Frame) : Root :=
  let words := List.ofFn prior ++ List.ofFn f.tx ++ List.ofFn f.initial ++ List.ofFn f.terminal
  let out := Memory.Joint.digest 0x50474c52414d04 words
  fun i => out.getD i.val 0

def CollisionAt (xs ys : List Frame) (z : Root) : Prop :=
  ∃ (left right : List Frame) (x y : Frame) (suffix : List Frame),
    xs = left ++ x :: suffix ∧ ys = right ++ y :: suffix ∧ left.length = right.length ∧
    advance (left.foldl advance z) x = advance (right.foldl advance z) y ∧
    ¬ (left.foldl advance z = right.foldl advance z ∧ x = y)

theorem history_binding :
  ∀ (xs ys : List Frame) (z : Root), xs.length = ys.length →
    xs.foldl advance z = ys.foldl advance z → xs = ys ∨ CollisionAt xs ys z := by
  intro xs
  induction xs using List.reverseRecOn with
  | nil =>
    intro ys z size _
    exact .inl (List.eq_nil_of_length_eq_zero size.symm).symm
  | append_singleton xs x ih =>
    intro ys
    cases ys using List.reverseRecOn with
    | nil => simp
    | append_singleton ys y =>
      intro z size same
      simp only [List.length_append, List.length_singleton, Nat.add_right_cancel_iff] at size
      simp only [List.foldl_append, List.foldl_cons, List.foldl_nil] at same
      by_cases eq : xs.foldl advance z = ys.foldl advance z ∧ x = y
      · rcases ih ys z size eq.1 with equal | ⟨l,r,u,v,tail,hx,hy,len,hit,diff⟩
        · exact .inl (by rw [equal, eq.2])
        · refine .inr ⟨l,r,u,v,tail ++ [x],?_,?_,len,hit,diff⟩
          · simp [hx]
          · simp [hy, eq.2]
      · exact .inr ⟨xs,ys,x,y,[],rfl,rfl,size,same,eq⟩

def Frames (a b c : Spend) (openings : Fin 3 → Root × Root) : List Frame :=
  [⟨a.change.tx, (openings 0).1, (openings 0).2⟩,
   ⟨b.change.tx, (openings 1).1, (openings 1).2⟩,
   ⟨c.change.tx, (openings 2).1, (openings 2).2⟩]

theorem change_sound :
  ∀ (start : Coin) (a b c : Spend) (n : ℕ)
    (openings : Fin n → Fin 3 → Root × Root) (actual : Fin n → List Frame),
    replay start a b c = some c.change →
    start.tx ≠ a.change.tx → start.tx ≠ b.change.tx → a.change.tx ≠ b.change.tx →
    (∀ i, (actual i).length = 3) →
    (∀ i, (actual i).foldl advance 0 = (Frames a b c (openings i)).foldl advance 0) →
    b.input = a.change ∧ c.input = b.change ∧
      (a.input.tx, a.input.index) ≠ (b.input.tx, b.input.index) ∧
      (a.input.tx, a.input.index) ≠ (c.input.tx, c.input.index) ∧
      (b.input.tx, b.input.index) ≠ (c.input.tx, c.input.index) ∧
      start.amount = a.paid + b.paid + c.paid + c.change.amount ∧
      ∀ i, actual i = Frames a b c (openings i) ∨
        CollisionAt (actual i) (Frames a b c (openings i)) 0 := by
  intro start a b c n openings actual accepted sa sb ab lengths ends
  obtain ⟨va, vb, vc⟩ := (replay_iff start a b c).mp accepted
  refine ⟨vb.1, vc.1, ?_, ?_, ?_, ?_, ?_⟩
  · rw [va.1, vb.1]
    exact fun h => sa (congrArg Prod.fst h)
  · rw [va.1, vc.1]
    exact fun h => sb (congrArg Prod.fst h)
  · rw [vb.1, vc.1]
    exact fun h => ab (congrArg Prod.fst h)
  · have ha := va.2.2.2
    have hb := vb.2.2.2
    have hc := vc.2.2.2
    rw [va.1] at ha
    rw [vb.1] at hb
    rw [vc.1] at hc
    omega
  · intro i
    exact history_binding _ _ 0 (lengths i) (ends i)

theorem change_run :
  ∀ (ℓz : ℕ) (h8 : 4 + 4 < 2 ^ ℓz) (seed : List UInt8) (B : Block Q 4) (spans : List Span),
    let X := v1LaneIVC h8 seed B spans
    ∀ (read : X.types.Witness → Frame),
      (∀ z w, X.scheme.valid z w → X.scheme.step z w = advance z (read w)) →
      ∀ (ws : List X.types.Witness) (z : Root), X.scheme.ValidRun z ws →
        ws.foldl X.scheme.step z = (ws.map read).foldl advance z := by
  intro ℓz h8 seed B spans X read step ws
  induction ws with
  | nil => exact fun _ _ => rfl
  | cons w ws ih =>
    intro z valid
    have next := ih (X.scheme.step z w) valid.2
    change ws.foldl X.scheme.step (X.scheme.step z w) = (ws.map read).foldl advance (advance z (read w))
    erw [step z w valid.1] at next ⊢
    exact next

theorem change_complete :
  ∀ (ℓz : ℕ) (h8 : 4 + 4 < 2 ^ ℓz) (seed : List UInt8) (B : Block Q 4) (spans : List Span),
    V1LaneFits h8 B spans → B.FitsSpans spans →
    let X := v1LaneIVC h8 seed B spans
    ∀ (read : X.types.Witness → Frame) (ws : List X.types.Witness),
      (∀ z w, X.scheme.valid z w → X.scheme.step z w = advance z (read w)) →
      X.scheme.ValidRun 0 ws → ws.length = 3 →
      X.scheme.Accepts X.finalCheck ⟨3, 0, (ws.map read).foldl advance 0,
        X.prove (v1LaneLayout h8 seed B spans) 0 ws⟩ := by
  intro ℓz h8 seed B spans fit widths X read ws step valid count
  have run := (v1Lane_complete h8 seed B spans fit widths).1 0 ws valid
    (by change ws.length ≤ 64; omega)
  have same := change_run ℓz h8 seed B spans read step ws 0 valid
  erw [← same]
  rw [count] at run
  exact run

structure Layout where
  slots : ℕ
  aux : ℕ
  rom : List ℕ

structure Endpoint where
  ram : List UInt32
  app : List Memory.F
  ramFits : ram.length < Q
  appFits : app.length < Q

def endpointRoot (g : Layout) (s : Endpoint) : Root :=
  let out := Memory.Joint.root g.slots g.aux g.rom (s.ram.map UInt32.toNat) s.app
  fun i => out.getD i.val 0

structure Invocation where
  tx : Id
  initial : Endpoint
  terminal : Endpoint

def Invocation.frame (g : Layout) (s : Invocation) : Frame :=
  ⟨s.tx, endpointRoot g s.initial, endpointRoot g s.terminal⟩

abbrev Lanes := Fin 4 → Fin 3 → Invocation
abbrev Ends := Fin 4 → Fin 3 → Endpoint

def publicLanes (start : Coin) (a b c : Spend)
    (init : Fin 4 → Coin → Endpoint) (last : Ends) : Lanes :=
  fun i j => ⟨![a.change.tx, b.change.tx, c.change.tx] j,
    init i (![start, a.change, b.change] j), last i j⟩

def laneFrames (g : Layout) (xs : Fin 3 → Invocation) : List Frame :=
  List.ofFn fun j => (xs j).frame g

def laneEnd (g : Layout) (xs : Fin 3 → Invocation) : Root :=
  (laneFrames g xs).foldl advance 0

def EndpointCollision (g : Layout) (xs ys : Fin 3 → Invocation) : Prop :=
  ∃ j, (xs j).frame g = (ys j).frame g ∧ xs j ≠ ys j

def Mismatch (g : Fin 4 → Layout) (xs ys : Lanes) : Prop :=
  ∃ i, CollisionAt (laneFrames (g i) (xs i)) (laneFrames (g i) (ys i)) 0 ∨
    EndpointCollision (g i) (xs i) (ys i)

def PublicAccepts (g : Fin 4 → Layout) (init : Fin 4 → Coin → Endpoint)
    (check : Spend → (Fin 4 → Invocation) → Prop) (verify : (Fin 4 → Root) → Prop)
    (start : Coin) (a b c : Spend) (last : Ends) : Prop :=
  let claim := publicLanes start a b c init last
  replay start a b c = some c.change ∧
    [start.tx, a.change.tx, b.change.tx, c.change.tx].Nodup ∧
    (∀ j, check (![a, b, c] j) (fun i => claim i j)) ∧
    verify (fun i => laneEnd (g i) (claim i))

theorem public_sound :
  ∀ g init check verify start a b c last,
    PublicAccepts g init check verify start a b c last →
    ∀ (executes : Lanes → Prop),
    (∀ ends, verify ends → ∃ actual, executes actual ∧ ∀ i, laneEnd (g i) (actual i) = ends i) →
    a.input = start ∧ b.input = a.change ∧ c.input = b.change ∧
    start.amount = a.paid + b.paid + c.paid + c.change.amount ∧
    ∃ actual, executes actual ∧
    ((actual = publicLanes start a b c init last ∧
      ∀ j, check (![a, b, c] j) (fun i => actual i j)) ∨
      Mismatch g actual (publicLanes start a b c init last)) := by
  intro g init check verify start a b c last accepted executes extract
  obtain ⟨ledger, _, checked, verified⟩ := accepted
  obtain ⟨ha, hb, hc⟩ := (replay_iff start a b c).mp ledger
  obtain ⟨actual, run, ends⟩ := extract _ verified
  refine ⟨ha.1, hb.1, hc.1, ?_, actual, run, ?_⟩
  · have ea := ha.2.2.2
    have eb := hb.2.2.2
    have ec := hc.2.2.2
    rw [ha.1] at ea
    rw [hb.1] at eb
    rw [hc.1] at ec
    omega
  · let claim := publicLanes start a b c init last
    by_cases bad : Mismatch g actual claim
    · exact .inr bad
    have same : actual = claim := by
      funext i
      have sameEnd := ends i
      rcases history_binding (laneFrames (g i) (actual i)) (laneFrames (g i) (claim i))
        0 (by simp [laneFrames]) sameEnd with eq | hit
      · have frames := List.ofFn_injective eq
        funext j
        by_contra diff
        exact bad ⟨i, .inr ⟨j, congrFun frames j, diff⟩⟩
      · exact (bad ⟨i, .inl hit⟩).elim
    exact .inl ⟨same, same.symm ▸ checked⟩

theorem public_complete :
  ∀ (g : Fin 4 → Layout) (init : Fin 4 → Coin → Endpoint)
    (check : Spend → (Fin 4 → Invocation) → Prop) (verify : (Fin 4 → Root) → Prop)
    (start : Coin) (a b c : Spend) (actual : Lanes),
    a.Valid start → b.Valid a.change → c.Valid b.change →
    [start.tx, a.change.tx, b.change.tx, c.change.tx].Nodup →
    (∀ i j, (actual i j).tx = (![a,b,c] j).change.tx) →
    (∀ i j, (actual i j).initial = init i (![a,b,c] j).input) →
    (∀ j, check (![a,b,c] j) (fun i => actual i j)) →
    verify (fun i => laneEnd (g i) (actual i)) →
    PublicAccepts g init check verify start a b c (fun i j => (actual i j).terminal) := by
  intro g init check verify start a b c actual va vb vc distinct ids starts checks proof
  have eq : publicLanes start a b c init (fun i j => (actual i j).terminal) = actual := by
    funext i j
    have id := ids i j
    have first := starts i j
    fin_cases j <;> simp [publicLanes, va.1, vb.1, vc.1] at id first ⊢ <;> rw [← id, ← first]
  unfold PublicAccepts
  dsimp only
  rw [eq]
  exact ⟨(replay_iff start a b c).mpr ⟨va, vb, vc⟩, distinct, checks, proof⟩

end ProtogaLattice.Exec.IVC.Lane.Change
