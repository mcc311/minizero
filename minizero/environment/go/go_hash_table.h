#pragma once

#include "go_unit.h"
#include <algorithm>
#include <mutex>
#include <unordered_set>
#include <vector>

namespace minizero::env::go {

// A flat open-addressing set of hash keys. The environment is copied in every MCTS simulation, and copying this table is a
// single memory copy, while copying std::unordered_set allocates one node for each key.
class GoHashTable {
public:
    GoHashTable() { clear(); }
    GoHashTable(const GoHashTable& table) { *this = table; }
    GoHashTable& operator=(const GoHashTable& table)
    {
        size_ = table.size_;
        has_zero_key_ = table.has_zero_key_;
        slots_ = table.slots_;
        unordered_set_.clear(); // built again when it is needed
        return *this;
    }

    inline void clear()
    {
        size_ = 0;
        has_zero_key_ = false;
        slots_.clear();
        unordered_set_.clear();
    }

    inline size_t count(GoHashKey key) const
    {
        if (key == kEmptySlot) { return has_zero_key_ ? 1 : 0; }
        if (slots_.empty()) { return 0; }
        return slots_[findSlot(key)] == key ? 1 : 0;
    }

    inline void insert(GoHashKey key)
    {
        if (key == kEmptySlot) {
            size_ += (has_zero_key_ ? 0 : 1);
            has_zero_key_ = true;
            return;
        }
        if (2 * (size_ + 1) > slots_.size()) { grow(); }
        GoHashKey& slot = slots_[findSlot(key)];
        if (slot == key) { return; }
        slot = key;
        ++size_;
    }

    inline size_t size() const { return size_; }

    // the same keys as std::unordered_set, only built when this function is called
    const std::unordered_set<GoHashKey>& toUnorderedSet() const
    {
        static std::mutex mutex;
        std::lock_guard<std::mutex> lock(mutex);
        if (unordered_set_.size() != size_) { // keys are only added after the last clear, so the size shows whether it is up to date
            if (has_zero_key_) { unordered_set_.insert(kEmptySlot); }
            for (GoHashKey key : slots_) {
                if (key != kEmptySlot) { unordered_set_.insert(key); }
            }
        }
        return unordered_set_;
    }

private:
    // keys are uniformly random (Zobrist hashing), so the low bits can be used directly
    inline size_t findSlot(GoHashKey key) const
    {
        const size_t mask = slots_.size() - 1;
        size_t index = key & mask;
        while (slots_[index] != kEmptySlot && slots_[index] != key) { index = (index + 1) & mask; }
        return index;
    }

    void grow()
    {
        std::vector<GoHashKey> old_slots(std::max<size_t>(kInitialSize, 2 * slots_.size()), kEmptySlot);
        old_slots.swap(slots_);
        for (GoHashKey key : old_slots) {
            if (key != kEmptySlot) { slots_[findSlot(key)] = key; }
        }
    }

    static constexpr GoHashKey kEmptySlot = 0;
    static constexpr size_t kInitialSize = 64;

    size_t size_;
    bool has_zero_key_;
    std::vector<GoHashKey> slots_; // the size is always zero or a power of two
    mutable std::unordered_set<GoHashKey> unordered_set_;
};

} // namespace minizero::env::go
