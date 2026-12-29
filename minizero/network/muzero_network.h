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

class MuZeroNetworkOutput : public NetworkOutput {
public:
    float value_;
    float reward_;
    std::vector<float> policy_;
    std::vector<float> policy_logits_;

    MuZeroNetworkOutput(int policy_size)
    {
        value_ = 0.0f;
        reward_ = 0.0f;
        policy_.resize(policy_size, 0.0f);
        policy_logits_.resize(policy_size, 0.0f);
    }

    // The hidden states of a batch are large. Each output only refers to its part of the batch, so that the thread which
    // needs the hidden state copies it, instead of copying the hidden states of the whole batch after the inference.
    inline void setHiddenState(const torch::Tensor& batch_hidden_state, int64_t offset, int64_t size)
    {
        batch_hidden_state_ = batch_hidden_state;
        hidden_state_offset_ = offset;
        hidden_state_size_ = size;
    }
    inline std::vector<float> getHiddenState() const
    {
        const float* data = batch_hidden_state_.data_ptr<float>() + hidden_state_offset_;
        return std::vector<float>(data, data + hidden_state_size_);
    }

private:
    torch::Tensor batch_hidden_state_;
    int64_t hidden_state_offset_ = 0;
    int64_t hidden_state_size_ = 0;
};

class MuZeroNetwork : public Network {
public:
    MuZeroNetwork()
    {
        num_action_feature_channels_ = -1;
        initial_input_batch_size_ = recurrent_input_batch_size_ = 0;
    }

    void loadModel(const std::string& nn_file_name, const int gpu_id) override
    {
        Network::loadModel(nn_file_name, gpu_id);

        std::vector<torch::jit::IValue> dummy;
        num_action_feature_channels_ = network_.get_method("get_num_action_feature_channels")(dummy).toInt();
        initial_input_batch_size_ = 0;
        recurrent_input_batch_size_ = 0;
        const bool pin_memory = (gpu_id != -1);
        initial_input_buffer_.reset({getNumInputChannels(), getInputChannelHeight(), getInputChannelWidth()}, pin_memory);
        recurrent_feature_input_buffer_.reset({getNumHiddenChannels(), getHiddenChannelHeight(), getHiddenChannelWidth()}, pin_memory);
        recurrent_action_input_buffer_.reset({getNumActionFeatureChannels(), getHiddenChannelHeight(), getHiddenChannelWidth()}, pin_memory);
    }

    std::string toString() const override
    {
        std::ostringstream oss;
        oss << Network::toString();
        oss << "Number of action feature channels: " << num_action_feature_channels_ << std::endl;
        return oss.str();
    }

    virtual int pushBackInitialData(std::vector<float> features)
    {
        assert(static_cast<int>(features.size()) == getNumInputChannels() * getInputChannelHeight() * getInputChannelWidth());

        const int index = initial_input_batch_size_++;
        initial_input_buffer_.write(index, features);
        return index;
    }

    virtual int pushBackRecurrentData(std::vector<float> features, std::vector<float> actions)
    {
        assert(static_cast<int>(features.size()) == getNumHiddenChannels() * getHiddenChannelHeight() * getHiddenChannelWidth());
        assert(static_cast<int>(actions.size()) == getNumActionFeatureChannels() * getHiddenChannelHeight() * getHiddenChannelWidth());

        const int index = recurrent_input_batch_size_++;
        recurrent_feature_input_buffer_.write(index, features);
        recurrent_action_input_buffer_.write(index, actions);
        return index;
    }

    virtual std::vector<std::shared_ptr<NetworkOutput>> initialInference()
    {
        assert(initial_input_batch_size_ > 0);
        const int batch_size = initial_input_batch_size_;
        auto outputs = forward("initial_inference", {initial_input_buffer_.toDevice(batch_size, getDevice())}, batch_size);
        initial_input_batch_size_ = 0;
        return outputs;
    }

    virtual std::vector<std::shared_ptr<NetworkOutput>> recurrentInference()
    {
        assert(recurrent_input_batch_size_ > 0);
        const int batch_size = recurrent_input_batch_size_;
        auto outputs = forward("recurrent_inference",
                               {recurrent_feature_input_buffer_.toDevice(batch_size, getDevice()), recurrent_action_input_buffer_.toDevice(batch_size, getDevice())},
                               batch_size);
        recurrent_input_batch_size_ = 0;
        return outputs;
    }

    inline int getNumActionFeatureChannels() const { return num_action_feature_channels_; }
    inline int getInitialInputBatchSize() const { return initial_input_batch_size_; }
    inline int getRecurrentInputBatchSize() const { return recurrent_input_batch_size_; }

protected:
    virtual std::vector<std::shared_ptr<NetworkOutput>> forward(const std::string& method, const std::vector<torch::jit::IValue>& inputs, int batch_size)
    {
        assert(network_.find_method(method));

        torch::NoGradGuard no_grad;
        auto forward_result = network_.get_method(method)(inputs).toGenericDict();
        const bool has_reward = forward_result.contains("reward");
        auto policy_output = copyToHost(forward_result.at("policy").toTensor());
        auto policy_logits_output = copyToHost(forward_result.at("policy_logit").toTensor());
        auto value_output = copyToHost(forward_result.at("value").toTensor());
        auto reward_output = (has_reward ? copyToHost(forward_result.at("reward").toTensor()) : torch::zeros(0));
        auto hidden_state_output = copyToHost(forward_result.at("hidden_state").toTensor());
        waitForHostCopies();
        assert(policy_output.numel() == batch_size * getActionSize());
        assert(policy_logits_output.numel() == batch_size * getActionSize());
        assert((getNetworkTypeName() != "muzero_atari" && value_output.numel() == batch_size) || (getNetworkTypeName() == "muzero_atari" && value_output.numel() == batch_size * getDiscreteValueSize()));
        assert(!forward_result.contains("reward") || (forward_result.contains("reward") && reward_output.numel() == batch_size * getDiscreteValueSize()));
        assert(hidden_state_output.numel() == batch_size * getNumHiddenChannels() * getHiddenChannelHeight() * getHiddenChannelWidth());

        const int policy_size = getActionSize();
        const int hidden_state_size = getNumHiddenChannels() * getHiddenChannelHeight() * getHiddenChannelWidth();
        const bool is_atari = (getNetworkTypeName() == "muzero_atari");
        const float* policy_data = policy_output.data_ptr<float>();
        const float* policy_logits_data = policy_logits_output.data_ptr<float>();
        std::vector<std::shared_ptr<NetworkOutput>> network_outputs;
        network_outputs.reserve(batch_size);
        for (int i = 0; i < batch_size; ++i) {
            auto muzero_network_output = std::make_shared<MuZeroNetworkOutput>(policy_size);
            network_outputs.push_back(muzero_network_output);
            muzero_network_output->setHiddenState(hidden_state_output, i * hidden_state_size, hidden_state_size);

            muzero_network_output->policy_.assign(policy_data + i * policy_size, policy_data + (i + 1) * policy_size);
            muzero_network_output->policy_logits_.assign(policy_logits_data + i * policy_size, policy_logits_data + (i + 1) * policy_size);

            if (is_atari) {
                int start_value = -getDiscreteValueSize() / 2;
                muzero_network_output->value_ = std::accumulate(value_output.data_ptr<float>() + i * getDiscreteValueSize(),
                                                                value_output.data_ptr<float>() + (i + 1) * getDiscreteValueSize(),
                                                                0.0f,
                                                                [&start_value](const float& sum, const float& value) { return sum + value * start_value++; });
                muzero_network_output->value_ = utils::invertValue(muzero_network_output->value_);
                if (has_reward) {
                    start_value = -getDiscreteValueSize() / 2;
                    muzero_network_output->reward_ = std::accumulate(reward_output.data_ptr<float>() + i * getDiscreteValueSize(),
                                                                     reward_output.data_ptr<float>() + (i + 1) * getDiscreteValueSize(),
                                                                     0.0f,
                                                                     [&start_value](const float& sum, const float& value) { return sum + value * start_value++; });
                    muzero_network_output->reward_ = utils::invertValue(muzero_network_output->reward_);
                }
            } else {
                muzero_network_output->value_ = value_output.data_ptr<float>()[i];
            }
        }

        return network_outputs;
    }

    int num_action_feature_channels_;
    std::atomic<int> initial_input_batch_size_;
    std::atomic<int> recurrent_input_batch_size_;
    BatchInputBuffer initial_input_buffer_;
    BatchInputBuffer recurrent_feature_input_buffer_;
    BatchInputBuffer recurrent_action_input_buffer_;
};

} // namespace minizero::network
