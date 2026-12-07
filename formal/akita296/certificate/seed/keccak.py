import struct


ROUND_CONSTANTS = (
    0x1, 0x8082, 0x800000000000808A, 0x8000000080008000,
    0x808B, 0x80000001, 0x8000000080008081, 0x8000000000008009,
    0x8A, 0x88, 0x80008009, 0x8000000A, 0x8000808B, 0x800000000000008B,
    0x8000000000008089, 0x8000000000008003, 0x8000000000008002,
    0x8000000000000080, 0x800A, 0x800000008000000A, 0x8000000080008081,
    0x8000000000008080, 0x80000001, 0x8000000080008008,
)
ROTATIONS = (0, 1, 62, 28, 27, 36, 44, 6, 55, 20, 3, 10, 43, 25, 39, 41, 45, 15, 21, 8, 18, 2, 61, 56, 14)
PAGES = 256
BLOCKS = 245
RATE_BYTES = 136


def permute(state, pages, constants):
    width = 64 * pages
    mask = (1 << width) - 1

    def rotate(word, amount):
        shift = amount * pages
        return ((word << shift) | (word >> (width - shift))) & mask

    for constant in constants:
        parity = [state[x] ^ state[x + 5] ^ state[x + 10] ^ state[x + 15] ^ state[x + 20] for x in range(5)]
        lanes = [0] * 25
        for y in range(5):
            for x in range(5):
                index = x + 5 * y
                mixed = state[index] ^ parity[(x - 1) % 5] ^ rotate(parity[(x + 1) % 5], 1)
                lanes[y + 5 * ((2 * x + 3 * y) % 5)] = rotate(mixed, ROTATIONS[index])
        state = [
            lanes[x + 5 * y] ^ (~lanes[(x + 1) % 5 + 5 * y] & lanes[(x + 2) % 5 + 5 * y])
            for y in range(5) for x in range(5)
        ]
        state[0] ^= constant
    return state


def header(page):
    def le(value):
        return value.to_bytes(8, "little")

    fields = [
        (b"domain", b"akita/commitment/public-field-stream"),
        (b"derivation", b"shake256-paged-v1"),
        (b"page_field_elements", le(4096)),
        (b"seed", le(0xDEADBEEFCAFEBABE) + bytes(24)),
        (b"field", ((1 << 64) - 59).to_bytes(32, "big")),
        (b"page", le(page)),
    ]
    return b"".join(le(len(label)) + label + le(len(data)) + data for label, data in fields)


def initial_state(page):
    padded = bytearray(header(page))
    end = len(padded)
    padded.extend(bytes(RATE_BYTES - end % RATE_BYTES))
    padded[end] ^= 0x1F
    padded[-1] ^= 0x80
    state = [0] * 25
    for offset in range(0, len(padded), RATE_BYTES):
        for index, lane in enumerate(struct.unpack_from("<17Q", padded, offset)):
            state[index] ^= lane
        state = permute(state, 1, ROUND_CONSTANTS)
    return state


def packed_states(headers):
    def pack(words):
        planes = [sum(((word >> bit) & 1) << page for page, word in enumerate(words)) for bit in range(64)]
        return int.from_bytes(b"".join(plane.to_bytes(PAGES // 8, "little") for plane in planes), "little")

    lane_mask = (1 << PAGES) - 1
    constants = [
        sum(lane_mask << (PAGES * bit) for bit in range(64) if (word >> bit) & 1)
        for word in ROUND_CONSTANTS
    ]
    states = [[pack(words) for words in zip(*headers)]]
    for _ in range(1, BLOCKS):
        states.append(permute(states[-1], PAGES, constants))
    return states
