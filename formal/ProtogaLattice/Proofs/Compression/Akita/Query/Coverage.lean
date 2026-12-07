import ProtogaLattice.Implementation.Compression.Akita.Root.Queries
import ProtogaLattice.Proofs.Compression.Akita.Root.HistoryLoss

/-!
# Coverage needed to charge a checked Akita root to adaptive uniform queries

DR-028 §7. A matching entry uses the whole absorb string including the selected nonce and
the first 72 squeeze bytes. The predicted discrepancy must equal the final table discrepancy
at that key. Both conditions refer to the checked file on the same tape.
-/

namespace ProtogaLattice.Exec.IVC.Lane.AkitaQueryCoverage

open Circuit CompressedArgument CompressedVerifiedFile CompressedOneStepLoss AkitaRootVerifier
open AkitaRootSponge AkitaRootQueries AkitaPoolCount Compression.Game
attribute [local instance] fact_nonSquare_v1
attribute [local irreducible] AkitaReplayedRoot.draw squeezeState Keccak.rateBytes AkitaRootVerifier.read

def keyBytes (session descriptor : Bytes) (r : Root) (d : Draw) : Bytes :=
  preamble session descriptor ++ r.absorbed ++ wordBytes 8 d.nonce.val

def Matches (log : History) (key : Bytes) (d : Draw) : Prop :=
  ∃ a : Reply, (key,a) ∈ log ∧ a.bytes = Keccak.rateBytes 72 d.state

def discrepancy (r : Root) (table : Fin 3 → ℕ → E) (i : Fin 3) : E :=
  (r.statement.requests i).value - Compression.Lib.mle (r.statement.requests i).point (table i)

variable {e k : ℕ} (K : Registry e k)
local notation "ns" => (CompressedPrefix.Statement.steps ∘ K.statements)
local notation "req" => File.requests K.statements K.h8 K.seed K.blocks K.spans K.setup K.four K.span K.key

def AtCheckpoint (f : File K.statements) (event : Bytes → Root → Draw → Prop) : Prop :=
  ∃ r d desc, read f.row (req f) f.arg.opening.2.val = some r ∧
    AkitaRootDescriptor.descriptor f.row = some desc ∧ AkitaReplayedRoot.draw f.row f.draws.sessionBytes r = some d ∧
    event (keyBytes f.draws.sessionBytes desc r d) r d

def Unmatched (f : File K.statements) (log : History) : Prop :=
  AtCheckpoint K f fun key _ d => ¬ Matches log key d

def Changed (f : File K.statements) (predict : Bytes → Weights) (W V : Table) : Prop :=
  AtCheckpoint K f fun key r _ => predict key ≠ discrepancy r (openingTable (P := K.setup.argParams ns) W V)

theorem reply_hit (session desc : Bytes) (r : Root) (d : Draw)
    (replayed : replay session desc r.absorbed r.tail = some d) (a : Reply)
    (same : a.bytes = Keccak.rateBytes 72 d.state) (diff : Weights)
    (wrong : ∃ i, diff i ≠ 0) (zero : AkitaCoefficientPacking.batch d.weights diff = 0) : Hit diff a := by
  obtain ⟨_,_,grind,weights⟩ := (replay_iff ..).mp replayed
  rw [← same] at grind weights
  have width : (wordBytes 8 a.1.val).length = 8 := length_wordBytes ..
  change wordValue ((wordBytes 8 a.1.val ++ _).take 8) % 4 = 0 at grind
  rw [List.take_left' width,wordValue_wordBytes,Nat.mod_eq_of_lt (show a.1.val < 256^8 from a.1.isLt)] at grind
  refine ⟨grind,d.weights,?_,wrong,zero⟩
  simpa only [Reply.bytes,List.drop_left' width] using weights

theorem covers (f : File K.statements) (W V : Table) (source : AkitaRootHistoryLoss.Source)
    (log : History) (predict : Bytes → Weights) (cancelled : AkitaRootHistoryLoss.Cancelled K f W V source) :
    Unmatched K f log ∨ Changed K f predict W V ∨ ¬ Clean predict log := by
  rcases cancelled with ⟨r,d,parsed,drawn,_,wrong,zero⟩
  have hd := drawn
  unfold AkitaReplayedRoot.draw at hd
  obtain ⟨desc,registered,replayed⟩ := Option.bind_eq_some_iff.mp hd
  let key := keyBytes f.draws.sessionBytes desc r d
  let diff := discrepancy r (openingTable (P := K.setup.argParams ns) W V)
  by_cases matched : Matches log key d
  · by_cases eq : predict key = diff
    · obtain ⟨a,member,same⟩ := matched
      right; right
      intro clean
      have hit := reply_hit f.draws.sessionBytes desc r d replayed a same diff wrong zero
      exact clean _ member (eq.symm ▸ hit)
    · exact Or.inr (Or.inl ⟨r,d,desc,parsed,registered,drawn,eq⟩)
  · exact Or.inl ⟨r,d,desc,parsed,registered,drawn,matched⟩

theorem cancellation_bound (predict : Bytes → Weights) (ask : History → Option Bytes)
    (q : ℕ) (s : Strategy History) {Ω : Type} [Fintype Ω] (raw : Ω → List Bool)
    (tables : Ω → File K.statements → Table × Table) (source : Ω → File K.statements → AkitaRootHistoryLoss.Source)
    (log : Ω → History)
    (law : ∀ event, chance (fun t => event (log t)) = prob s (queries predict ask q []) event) :
    chance (fun t => K.OnAccepted (raw t) fun f => AkitaRootHistoryLoss.Cancelled K f (tables t f).1 (tables t f).2 (source t f)) ≤
      chance (fun t => K.OnAccepted (raw t) fun f => ¬ K.OpeningsAgree f (tables t f).1 (tables t f).2 ∧ Unmatched K f (log t)) +
      chance (fun t => K.OnAccepted (raw t) fun f => ¬ K.OpeningsAgree f (tables t f).1 (tables t f).2 ∧ Changed K f predict (tables t f).1 (tables t f).2) +
      q * (1 / (4 * (Params.v1Modulus : ℝ)^2)) := by
  have bounded := any_query predict ask q s
  rw [← law] at bounded
  refine (chance_le_three _
    (fun t => K.OnAccepted (raw t) fun f => ¬ K.OpeningsAgree f (tables t f).1 (tables t f).2 ∧ Unmatched K f (log t))
    (fun t => K.OnAccepted (raw t) fun f => ¬ K.OpeningsAgree f (tables t f).1 (tables t f).2 ∧ Changed K f predict (tables t f).1 (tables t f).2)
    (fun t => ¬ Clean predict (log t)) ?_).trans (add_le_add_right bounded _)
  rintro t ⟨f,ok,bad⟩
  have wrong := AkitaRootHistoryLoss.cancelled_disagrees K f _ _ _ bad
  rcases covers K f _ _ _ _ _ bad with miss | changed | hit
  · exact Or.inl ⟨f,ok,wrong,miss⟩
  · exact Or.inr (Or.inl ⟨f,ok,wrong,changed⟩)
  · exact Or.inr (Or.inr hit)

end ProtogaLattice.Exec.IVC.Lane.AkitaQueryCoverage
