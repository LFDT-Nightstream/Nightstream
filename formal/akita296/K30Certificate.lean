import K30Chain
import K30OpeningAll
import K30ReportKey

/-! Akita Theorems 10.45–10.46 and Corollary 10.25. The first address fixes W
and the registered key. The address after the lookup challenges fixes V. -/

set_option autoImplicit false
set_option maxRecDepth 16384
set_option maxHeartbeats 1600000

namespace ProtogaLattice.Akita.K30

open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Extract
open NightstreamFPrime.Spec.Checkpoint
open K30Schedule (Registered)
open Fresh24.W24 (Located)
open Fresh24.W24.Opening (afterPrefix opens_original)
open Fresh24.Starstream (finalWire)

noncomputable section
attribute [local instance low] Classical.propDecidable

structure Packet (r : Registered) (E Wire Mid : Type) [Field E] [Fintype E]
    [DecidableEq E] [Algebra Zq E] (total : ℕ) where
  track : Track r.root Wire Coord (Replay.CodeSlot E) E Mid total
  tower : Tower r E Wire total
  sized : track.Sized
  padded : ∀ i ≥ 2^30, track.layer.key i = 0
  length : track.root ≤ 922
  room : track.root + stages r ≤ total

namespace Packet

variable {r : Registered} {E Wire Mid : Type} [Field E] [Fintype E] [DecidableEq E]
  [Algebra Zq E] [Degree2 E] {total b : ℕ}
  (x : Packet r E Wire Mid total) (s : Supply)

abbrev Word (E : Type) := Option Coord → Replay.CodeSlot E
abbrev Prover (Wire E : Type) (total : ℕ) := Opening.Prover Wire Coord (Replay.CodeSlot E) total
abbrev Coins (Wire E : Type) (total b : ℕ) := Opening.Coins Wire Coord (Replay.CodeSlot E) total b

def root := opening r s x.track.root x.tower x.track.read x.room

def Accept (point : Path E Wire total) : Prop :=
  (x.root s).accept point ∧
    x.track.Ran (x.root s).commit (x.root s).value (x.root s).place point ∧
    x.track.bound (point.take 0) 0 = (view r).registeredKey (supply r s) x.track.layer.key

def engine := (x.root s).forVerifier (stronger := x.Accept s) fun _ ok => ok.1

def body :=
  x.track.chain (x.Accept s) (x.engine s).body ((view r).keys (supply r s))
    (Batch.OpenKey.ofSetup (supply r s) r.root) (fun _ => 31) Sum.inl

theorem suffix :
    Tier.Suffix (x.Accept s) 0 (x.track.Extracted ((view r).keys (supply r s)) (fun _ => 31))
      (x.body s) (x.track.price + (x.engine s).error) (2 + r.loops) (4 * r.tree) := by
  exact Track.suffix x.sized (fun _ ok => ok.2.1) Sum.inl
    (fun z hit => ((congrFun (x.engine s).binding (.inl z)).mpr hit))
    (x.engine s).suffix

def tape (budget : ℕ) : Tape (Address Wire total) (Option Coord) (Replay.CodeSlot E) budget total ≃
    Tape (Address Wire total) (Option Coord) (Replay.CodeSlot E) budget (x.body s).protocol.stages :=
  Equiv.cast (congrArg (Tape (Address Wire total) (Option Coord) (Replay.CodeSlot E) budget)
    (congrArg Protocol.stages (x.suffix s).protocol).symm)

variable (p : Prover Wire E total)

def output (coins : Coins Wire E total b) :=
  NightstreamFPrime.Spec.Checkpoint.extract (afterPrefix (x.body s) 0) p b coins.1 (x.tape s b coins.2)

def runs (coins : Coins Wire E total b) : ℕ :=
  extractRuns (afterPrefix (x.body s) 0) p b coins.1 (x.tape s b coins.2)

def recover (coins : Coins Wire E total b) : Table :=
  Batch.tablesOf ((x.output s p coins).bind fun z => z.getLeft?.bind (x.body s).witness) 1

def solve (coins : Coins Wire E total b) : Option (Located s (view r).views) :=
  (x.output s p coins).bind fun z => report r s (match z with
    | .inl cert => (view r).keyBreak (supply r s) x.track.layer.key ((x.body s).witness cert)
    | .inr broken => broken)

def Accepted (w : ℕ → Wire) (table : Address Wire total → Word E) : Prop :=
  x.Accept s ((transcript total (x.Accept s)).final (.done w) table)

def Good (coins : Coins Wire E total b) : Prop :=
  x.track.layer.good (p.run coins.1 0) (x.recover s p coins)

def openingOf (coins : Coins Wire E total b) : Option r.root.Weak :=
  (x.output s p coins).bind fun z => z.getLeft?.bind (x.body s).witness

def Original (coins : Coins Wire E total b) : Prop :=
  let initial := ((transcript total (x.Accept s)).final p coins.1).take 0
  Decommits ((view r).keys (supply r s)) (fun _ => 31) (· ≠ 2) (x.track.bound initial)
    (x.openingOf s p coins) ∧
    Batch.tablesOf (x.openingOf s p coins) 0 = x.track.layer.key

theorem certified (coins : Coins Wire E total b) (out)
    (got : x.output s p coins = some out) :
    x.Accepted s (p.run coins.1) coins.1 ∧
    (x.Good s p coins ∧ x.Original s p coins ∨ (x.solve s p coins).isSome) := by
  obtain ⟨passed, certified⟩ := opens_original (x.suffix s) (Nat.zero_le _) p b coins.1
    (x.tape s b coins.2) out got
  rw [(x.suffix s).protocol] at passed certified
  refine ⟨passed, ?_⟩
  rcases out with y | z
  · let protocol := transcript total (x.Accept s)
    have cut := protocol.cut_input p coins.1 (level := 0) (deep := total) (Nat.zero_le _) le_rfl
    have same : protocol.input p coins.1 0 = (protocol.final p coins.1).take 0 :=
      (transcript_cut cut).2
    simp only [Sum.elim_inl] at certified
    rw [same] at certified
    unfold Track.Extracted at certified
    rw [Prefix.take_take le_rfl, Prefix.wire_take le_rfl] at certified
    let op := (x.body s).witness y
    by_cases clash : (view r).Held (supply r s)
        ((view r).keyBreak (supply r s) x.track.layer.key op)
    · right
      simpa only [solve, got, Option.bind_some] using
        (report_iff r s _).mpr clash
    · left
      have key := (view r).key_eq (supply r s) x.track.layer.key (key_shape r) (key_fold r)
        x.padded passed.2.2 certified.1 clash
      have raw := certified.2 key
      have wire : (protocol.final p coins.1).wire 0 = p.run coins.1 0 :=
        finalWire (x.Accept s) (p.run coins.1) coins.1 0 (Nat.zero_le _)
      rw [wire] at raw
      constructor
      · simpa only [Good, recover, got, Option.bind_some, Sum.getLeft?] using raw
      · simp only [Original, openingOf, got, Option.bind_some, Sum.getLeft?]
        exact ⟨certified.1, key⟩
  · right
    have held := (congrFun (x.engine s).binding z).mp certified
    simpa only [solve, got, Option.bind_some] using (report_iff r s z).mpr held

theorem result (coins : Coins Wire E total b) (out)
    (got : x.output s p coins = some out) :
    x.Accepted s (p.run coins.1) coins.1 ∧
    (x.Good s p coins ∨ (x.solve s p coins).isSome) := by
  obtain ⟨accepted, result⟩ := x.certified s p coins out got
  exact ⟨accepted, result.imp_left And.left⟩

end Packet
end
end ProtogaLattice.Akita.K30

#audit_axioms ProtogaLattice.Akita.K30.Packet.suffix
#audit_axioms ProtogaLattice.Akita.K30.Packet.certified
#audit_axioms ProtogaLattice.Akita.K30.Packet.result
