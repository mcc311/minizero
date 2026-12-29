#pragma once

#include "batch_input_buffer.h"
#include "network.h"
#include "utils.h"
#include <algorithm>
#include <atomic>
#include <future>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace minizero::network {

class MuZeroNetworkOutput : public NetworkOutput {
public:
    float value_;
    float reward_;
    std::vector<float> policy_;
    std::vector<float> policy_logits_;
    std::vector<float> hidden_state_;

    MuZeroNetworkOutput(int policy_size, int hidden_state_size)
    {
        value_ = 0.0f;
        reward_ = 0.0f;
        policy_.resize(policy_size, 0.0f);
        policy_logits_.resize(policy_size, 0.0f);
        hidden_state_.resize(hidden_state_size, 0.0f);
    }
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
        std::vector<std::shared_ptr<NetworkOutput>> network_outputs = allocateOutputs(batch_size, policy_size);
        for (int i = 0; i < batch_size; ++i) {
            auto muzero_network_output = std::static_pointer_cast<MuZeroNetworkOutput>(network_outputs[i]); // hidden_state_ is set by copyHiddenStates()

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

        copyHiddenStates(hidden_state_output, hidden_state_size, network_outputs);
        return network_outputs;
    }

    // Allocating and freeing the hidden states of a large batch takes longer than copying them, so reuse the outputs that nobody
    // refers to anymore. The outputs of the previous batch are usually still in use, so keep the outputs of the last two batches.
    std::vector<std::shared_ptr<NetworkOutput>> allocateOutputs(int batch_size, int policy_size)
    {
        std::lock_guard<std::mutex> lock(recent_outputs_mutex_);
        std::vector<std::shared_ptr<NetworkOutput>> network_outputs = std::move(recent_outputs_[0]);
        network_outputs.resize(batch_size);
        for (auto& output : network_outputs) {
            if (!output || output.use_count() > 1) { output = std::make_shared<MuZeroNetworkOutput>(policy_size, 0); }
            auto muzero_network_output = std::static_pointer_cast<MuZeroNetworkOutput>(output);
            muzero_network_output->value_ = muzero_network_output->reward_ = 0.0f;
        }
        recent_outputs_[0] = std::move(recent_outputs_[1]);
        recent_outputs_[1] = network_outputs;
        return network_outputs;
    }

    // The hidden states of a batch are large, so several threads copy them. The actor threads are idle during the inference.
    void copyHiddenStates(const torch::Tensor& hidden_state_output, int64_t hidden_state_size, const std::vector<std::shared_ptr<NetworkOutput>>& network_outputs) const
    {
        const int64_t kMinCopySize = 1 << 18, kMaxNumThreads = 8;
        const int64_t batch_size = network_outputs.size();
        const int64_t num_threads = std::min<int64_t>({kMaxNumThreads, std::max<int64_t>(1, std::thread::hardware_concurrency()), 1 + batch_size * hidden_state_size / kMinCopySize});
        const float* data = hidden_state_output.data_ptr<float>();
        auto copy = [&](int64_t thread_id) {
            for (int64_t i = batch_size * thread_id / num_threads; i < batch_size * (thread_id + 1) / num_threads; ++i) {
                std::static_pointer_cast<MuZeroNetworkOutput>(network_outputs[i])->hidden_state_.assign(data + i * hidden_state_size, data + (i + 1) * hidden_state_size);
            }
        };
        std::vector<std::future<void>> futures;
        for (int64_t thread_id = 1; thread_id < num_threads; ++thread_id) { futures.push_back(std::async(copy, thread_id)); }
        copy(0);
        for (auto& future : futures) { future.get(); }
    }

    int num_action_feature_channels_;
    std::atomic<int> initial_input_batch_size_;
    std::atomic<int> recurrent_input_batch_size_;
    std::mutex recent_outputs_mutex_;
    std::vector<std::shared_ptr<NetworkOutput>> recent_outputs_[2];
    BatchInputBuffer initial_input_buffer_;
    BatchInputBuffer recurrent_feature_input_buffer_;
    BatchInputBuffer recurrent_action_input_buffer_;
};

} // namespace minizero::network
