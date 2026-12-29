#pragma once

#include "go_unit.h"
#include <array>
#include <cassert>
#include <cstdint>
#include <cstring>

namespace minizero::env::go {

// GoBitboard always has enough bits for the largest board. The operations below are the hot spots when playing a move, so they only
// process the words that are used by the current board size (e.g., 2 instead of 6 words for 9x9).
template <int kNumWords>
class GoBitboardOperation {
public:
    typedef std::array<uint64_t, kNumWords> Words;

    static inline Words load(const GoBitboard& bitboard)
    {
        static_assert(sizeof(GoBitboard) >= sizeof(Words));
        Words words;
        std::memcpy(words.data(), &bitboard, sizeof(Words));
        return words;
    }

    static inline GoBitboard store(const Words& words)
    {
        GoBitboard bitboard;
        std::memcpy(static_cast<void*>(&bitboard), words.data(), sizeof(Words));
        return bitboard;
    }

    // expand to four directions, bits outside the mask are removed
    static inline Words dilate(const Words& words, const Words& left_boundary, const Words& right_boundary, const Words& mask, int board_size)
    {
        Words result;
        for (int i = 0; i < kNumWords; ++i) {
            uint64_t value = words[i] | (words[i] << board_size) | (words[i] >> board_size) | ((words[i] & ~left_boundary[i]) >> 1) | ((words[i] & ~right_boundary[i]) << 1);
            if (i > 0) { value |= (words[i - 1] >> (64 - board_size)) | ((words[i - 1] & ~right_boundary[i - 1]) >> 63); }
            if (i + 1 < kNumWords) { value |= (words[i + 1] << (64 - board_size)) | ((words[i + 1] & ~left_boundary[i + 1]) << 63); }
            result[i] = value & mask[i];
        }
        return result;
    }

    static inline Words floodFill(int start_position, const Words& left_boundary, const Words& right_boundary, const Words& mask, int board_size)
    {
        Words current{};
        current[start_position / 64] = 1ULL << (start_position % 64);
        while (true) {
            const Words next = dilate(current, left_boundary, right_boundary, mask, board_size);
            if (next == current) { return current; }
            current = next;
        }
    }
};

// call function with a GoBitboardOperation that is large enough for the board size
template <class Function>
inline GoBitboard dispatchGoBitboardOperation(int board_size, Function&& function)
{
    static_assert(kMaxGoBoardSize * kMaxGoBoardSize <= 6 * 64);
    switch ((board_size * board_size + 63) / 64) {
        case 1: return function(GoBitboardOperation<1>());
        case 2: return function(GoBitboardOperation<2>());
        case 3: return function(GoBitboardOperation<3>());
        case 4: return function(GoBitboardOperation<4>());
        case 5: return function(GoBitboardOperation<5>());
        default: return function(GoBitboardOperation<6>());
    }
}

} // namespace minizero::env::go
