#pragma once

#include <algorithm>
#include <cassert>
#include <cstring>
#include <mutex>
#include <shared_mutex>
#include <torch/script.h>
#include <vector>

namespace minizero::network {

// One contiguous host buffer (pinned when the network runs on a GPU) that collects the inputs of a batch.
// Different threads can write different rows at the same time.
class BatchInputBuffer {
public:
    void reset(const std::vector<int64_t>& row_shape, bool pin_memory)
    {
        row_shape_ = row_shape;
        row_size_ = 1;
        for (int64_t dim : row_shape_) { row_size_ *= dim; }
        pin_memory_ = pin_memory;
        capacity_ = 0;
        buffer_ = torch::Tensor();
        data_ = nullptr;
    }

    void write(int index, const std::vector<float>& row)
    {
        assert(static_cast<int64_t>(row.size()) == row_size_);
        {
            std::shared_lock lock(mutex_);
            if (index < capacity_) {
                std::memcpy(data_ + index * row_size_, row.data(), row_size_ * sizeof(float));
                return;
            }
        }
        std::unique_lock lock(mutex_);
        if (index >= capacity_) { grow(index + 1); }
        std::memcpy(data_ + index * row_size_, row.data(), row_size_ * sizeof(float));
    }

    // the returned tensor may still be in transfer, so the buffer must not be written until the inference has finished
    torch::Tensor toDevice(int batch_size, const torch::Device& device) const
    {
        assert(batch_size <= capacity_);
        return buffer_.narrow(0, 0, batch_size).to(device, /*non_blocking=*/pin_memory_, /*copy=*/true);
    }

private:
    void grow(int64_t required)
    {
        const int64_t new_capacity = std::max<int64_t>({required, 2 * capacity_, kInitialCapacity});
        std::vector<int64_t> shape = row_shape_;
        shape.insert(shape.begin(), new_capacity);
        torch::Tensor new_buffer = torch::empty(shape, torch::TensorOptions().dtype(torch::kFloat32).pinned_memory(pin_memory_));
        float* new_data = new_buffer.data_ptr<float>();
        if (capacity_ > 0) { std::memcpy(new_data, data_, capacity_ * row_size_ * sizeof(float)); }
        buffer_ = new_buffer;
        data_ = new_data;
        capacity_ = new_capacity;
    }

    static constexpr int64_t kInitialCapacity = 64;

    std::vector<int64_t> row_shape_;
    int64_t row_size_ = 0;
    int64_t capacity_ = 0;
    bool pin_memory_ = false;
    float* data_ = nullptr;
    torch::Tensor buffer_;
    std::shared_mutex mutex_;
};

} // namespace minizero::network
