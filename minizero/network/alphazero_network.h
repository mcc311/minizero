#pragma once

#include "batch_input_buffer.h"
#include "network.h"
#include "utils.h"
#include <algorithm>
#include <atomic>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace minizero::network {

class AlphaZeroNetworkOutput : public NetworkOutput {
public:
    float value_;
    std::vector<float> policy_;
    std::vector<float> policy_logits_;

    AlphaZeroNetworkOutput() : value_(0.0f) {}
    AlphaZeroNetworkOutput(int policy_size)
    {
        value_ = 0.0f;
        policy_.resize(policy_size, 0.0f);
        policy_logits_.resize(policy_size, 0.0f);
    }
};

class AlphaZeroNetwork : public Network {
public:
    AlphaZeroNetwork()
    {
        clear();
    }

    void loadModel(const std::string& nn_file_name, const int gpu_id) override
    {
        assert(batch_size_ == 0); // should avoid loading model when batch size is not 0
        Network::loadModel(nn_file_name, gpu_id);
        input_buffer_.reset({getNumInputChannels(), getInputChannelHeight(), getInputChannelWidth()}, gpu_id != -1);
        clear();
    }

    std::string toString() const override
    {
        std::ostringstream oss;
        oss << Network::toString();
        return oss.str();
    }

    virtual int pushBack(std::vector<float> features)
    {
        assert(static_cast<int>(features.size()) == getNumInputChannels() * getInputChannelHeight() * getInputChannelWidth());

        const int index = batch_size_++;
        input_buffer_.write(index, features);
        return index;
    }

    virtual std::vector<std::shared_ptr<NetworkOutput>> forward()
    {
        assert(batch_size_ > 0);
        torch::NoGradGuard no_grad;
        const int batch_size = batch_size_;
        auto forward_result = network_.forward(std::vector<torch::jit::IValue>{input_buffer_.toDevice(batch_size, getDevice())}).toGenericDict();

        auto policy_output = copyToHost(forward_result.at("policy").toTensor());
        auto policy_logits_output = copyToHost(forward_result.at("policy_logit").toTensor());
        auto value_output = copyToHost(forward_result.at("value").toTensor());
        waitForHostCopies();
        assert(policy_output.numel() == batch_size * getActionSize());
        assert(policy_logits_output.numel() == batch_size * getActionSize());
        assert(value_output.numel() == batch_size * getDiscreteValueSize());

        const int policy_size = getActionSize();
        const float* policy_data = policy_output.data_ptr<float>();
        const float* policy_logits_data = policy_logits_output.data_ptr<float>();
        const float* value_data = value_output.data_ptr<float>();
        std::vector<std::shared_ptr<NetworkOutput>> network_outputs;
        network_outputs.reserve(batch_size);
        for (int i = 0; i < batch_size; ++i) {
            auto alphazero_network_output = std::make_shared<AlphaZeroNetworkOutput>();

            // policy & policy logits
            alphazero_network_output->policy_.assign(policy_data + i * policy_size, policy_data + (i + 1) * policy_size);
            alphazero_network_output->policy_logits_.assign(policy_logits_data + i * policy_size, policy_logits_data + (i + 1) * policy_size);

            // value
            if (getDiscreteValueSize() == 1) {
                alphazero_network_output->value_ = value_data[i];
            } else {
                int start_value = -getDiscreteValueSize() / 2;
                alphazero_network_output->value_ = std::accumulate(value_data + i * getDiscreteValueSize(),
                                                                   value_data + (i + 1) * getDiscreteValueSize(),
                                                                   0.0f,
                                                                   [&start_value](const float& sum, const float& value) { return sum + value * start_value++; });
                alphazero_network_output->value_ = utils::invertValue(alphazero_network_output->value_);
            }
            network_outputs.push_back(std::move(alphazero_network_output));
        }

        clear();
        return network_outputs;
    }

    inline int getBatchSize() const { return batch_size_; }

protected:
    virtual void clear() { batch_size_ = 0; }

    std::atomic<int> batch_size_;
    BatchInputBuffer input_buffer_;
};

} // namespace minizero::network
