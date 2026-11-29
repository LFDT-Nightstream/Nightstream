use neo_ccs::crypto::poseidon2 as p2;
use neo_math::F;
use p3_field::PrimeField64;

const FOLD_DOMAIN: &[u8] = b"Nightstream/SuperNeo/fold/v2";

pub fn fold_domain_chunk_v1_2() -> [F; p2::RATE] {
    domain_chunk_v1_2(FOLD_DOMAIN)
}

pub const fn domain_chunk_v1_2(label: &[u8]) -> [F; p2::RATE] {
    assert!(label.len() <= 8 * p2::RATE, "domain label exceeds one rate chunk");
    let mut words = [F::new(0); p2::RATE];
    let mut offset = 0;
    while offset < label.len() {
        let mut bytes = [0; 8];
        let mut lane = 0;
        while lane < 8 && offset + lane < label.len() {
            bytes[lane] = label[offset + lane];
            lane += 1;
        }
        let value = u64::from_le_bytes(bytes);
        assert!(value < neo_math::field::Q, "domain label word is not below q");
        words[offset / 8] = F::new(value);
        offset += 8;
    }
    words
}

pub struct FoldCoin {
    pub value: [F; 2],
    pub absorbed_zero_chunk: bool,
}

#[derive(Clone, Copy)]
enum CoinSlot {
    First,
    Second,
    Third,
    Fourth,
    Fifth,
    Sixth,
}

const _: () = assert!(2 * (CoinSlot::Sixth as usize + 1) == p2::RATE);

impl CoinSlot {
    fn next(self) -> Self {
        match self {
            Self::First => Self::Second,
            Self::Second => Self::Third,
            Self::Third => Self::Fourth,
            Self::Fourth => Self::Fifth,
            Self::Fifth => Self::Sixth,
            Self::Sixth => Self::First,
        }
    }
}

#[derive(Clone)]
pub struct Poseidon2Transcript {
    st: [F; p2::WIDTH],
    absorbed: usize,
    coin_slot: CoinSlot,
}

impl Poseidon2Transcript {
    pub fn new_v1_2() -> Self {
        Self::from_state_and_absorbed([F::new(0); p2::WIDTH], 0)
    }

    pub fn reset_v1_2(&mut self) {
        *self = Self::new_v1_2();
    }

    pub fn absorb_v1_2(&mut self, fields: &[F]) {
        assert_eq!(self.absorbed, 0, "v1_2 transcript cannot inherit an absorb cursor");
        let mut remaining = fields;
        while !remaining.is_empty() {
            let (chunk, rest) = remaining.split_at(remaining.len().min(p2::RATE));
            self.absorb_block(chunk);
            remaining = rest;
        }
    }

    fn absorb_block(&mut self, chunk: &[F]) {
        let mut lane = 0;
        while lane < chunk.len() {
            self.st[lane] = self.st[lane].add_wide(chunk[lane]);
            lane += 1;
        }
        self.permute();
    }

    /// Lean `Transcript.squeezeAt`.
    pub fn read_coin_v1_2(&mut self) -> FoldCoin {
        assert_eq!(self.absorbed, 0, "v1_2 transcript cannot inherit an absorb cursor");
        let pair = self.coin_slot as usize;
        let value = [self.st[2 * pair], self.st[2 * pair + 1]];
        self.coin_slot = self.coin_slot.next();
        let absorbed_zero_chunk = matches!(self.coin_slot, CoinSlot::First);
        if absorbed_zero_chunk {
            self.permute();
        }
        FoldCoin {
            value,
            absorbed_zero_chunk,
        }
    }

    pub fn squeeze_digest_v1_2(&mut self) -> [F; p2::DIGEST_LEN] {
        assert_eq!(self.absorbed, 0, "v1_2 transcript cannot inherit an absorb cursor");
        let digest = std::array::from_fn(|lane| self.st[lane]);
        self.permute();
        digest
    }

    pub fn state_prefix_v1_2(&self) -> [u8; 32] {
        let mut output = [0u8; 32];
        for lane in 0..4 {
            output[lane * 8..(lane + 1) * 8].copy_from_slice(&self.st[lane].as_canonical_u64().to_le_bytes());
        }
        output
    }

    #[inline]
    fn permute(&mut self) {
        self.st = p2::permute_state(self.st);
        self.absorbed = 0;
        self.coin_slot = CoinSlot::First;
    }

    pub fn state(&self) -> [F; p2::WIDTH] {
        self.st
    }

    pub fn absorbed(&self) -> usize {
        self.absorbed
    }

    pub fn from_state_and_absorbed(state: [F; p2::WIDTH], absorbed: usize) -> Self {
        assert!(absorbed <= p2::RATE, "transcript absorbed cursor out of range");
        Self {
            st: state,
            absorbed,
            coin_slot: CoinSlot::First,
        }
    }
}
