#pragma once

#include "go_area.h"
#include "go_block.h"
#include "go_unit.h"
#include <vector>

namespace minizero::env::go {

class GoGrid {
public:
    GoGrid(int position, int board_size)
        : position_(position)
    {
        reset(board_size);
    }

    inline void reset(int board_size)
    {
        player_ = Player::kPlayerNone;
        block_ = nullptr;
        area_pair_ = GamePair<GoArea*>(nullptr, nullptr);
        neighbors_ = &getSharedNeighbors(board_size, position_);
    }

    // setter
    inline void setPlayer(Player p) { player_ = p; }
    inline void setArea(Player p, GoArea* a) { area_pair_.set(p, a); }
    inline void setBlock(GoBlock* b) { block_ = b; }

    // getter
    inline Player getPlayer() const { return player_; }
    inline int getPosition() const { return position_; }
    inline GoArea* getArea(Player p) { return area_pair_.get(p); }
    inline const GoArea* getArea(Player p) const { return area_pair_.get(p); }
    inline GamePair<GoArea*>& getAreaPair() { return area_pair_; }
    inline const GamePair<GoArea*>& getAreaPair() const { return area_pair_; }
    inline GoBlock* getBlock() { return block_; }
    inline const GoBlock* getBlock() const { return block_; }
    inline const std::vector<int>& getNeighbors() const { return *neighbors_; }

private:
    // neighbors only depend on the board size and the position, so all grids share one table (this keeps GoGrid trivially copyable)
    static const std::vector<int>& getSharedNeighbors(int board_size, int position)
    {
        static const std::vector<std::vector<std::vector<int>>> neighbor_table = createNeighborTable();
        return neighbor_table[board_size][position];
    }

    static std::vector<std::vector<std::vector<int>>> createNeighborTable()
    {
        const std::vector<int> directions = {0, 1, 0, -1};
        std::vector<std::vector<std::vector<int>>> table(kMaxGoBoardSize + 1);
        for (int board_size = 1; board_size <= kMaxGoBoardSize; ++board_size) {
            table[board_size].resize(board_size * board_size);
            for (int position = 0; position < board_size * board_size; ++position) {
                int x = position % board_size, y = position / board_size;
                for (size_t i = 0; i < directions.size(); ++i) {
                    int new_x = x + directions[i];
                    int new_y = y + directions[(i + 1) % directions.size()];
                    if (!isInBoard(new_x, new_y, board_size)) { continue; }
                    table[board_size][position].push_back(new_y * board_size + new_x);
                }
            }
        }
        return table;
    }

    static inline bool isInBoard(int x, int y, int board_size)
    {
        return (x >= 0 && x < board_size && y >= 0 && y < board_size);
    }

    int position_;
    Player player_;
    GoBlock* block_;
    GamePair<GoArea*> area_pair_;
    const std::vector<int>* neighbors_;
};

} // namespace minizero::env::go
