#pragma once

#include "base_actor.h"
#include "network.h"
#include "paralleler.h"
#include <atomic>
#include <deque>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_set>
#include <utility>
#include <vector>

namespace minizero::actor {

class ThreadSharedData : public utils::BaseSharedData {
public:
    int getAvailableActorIndex();
    void outputGame(const std::shared_ptr<BaseActor>& actor);
    std::pair<int, int> calculateTrainingDataRange(const std::shared_ptr<BaseActor>& actor);
    inline int getNumGPUs() const { return static_cast<int>(networks_.size()) / (use_pipeline_ ? 2 : 1); }

    bool do_cpu_job_;

    // Pipeline mode: networks_ holds two networks per GPU, network i runs on GPU (i % number of GPUs) and belongs to half (i / number of GPUs).
    // In each step, the CPU threads work on the actors of cpu_half_, while one additional thread per GPU evaluates the inputs of the other half.
    bool use_pipeline_ = false;
    int num_cpu_threads_ = 0;
    int cpu_half_ = 0;

    std::atomic<int> actor_index_;
    std::mutex mutex_;
    std::vector<std::shared_ptr<BaseActor>> actors_;
    std::vector<std::shared_ptr<network::Network>> networks_;
    std::vector<std::vector<std::shared_ptr<network::NetworkOutput>>> network_outputs_;
};

class SlaveThread : public utils::BaseSlaveThread {
public:
    SlaveThread(int id, std::shared_ptr<utils::BaseSharedData> shared_data)
        : BaseSlaveThread(id, shared_data) {}

    void initialize() override;
    void runJob() override;
    bool isDone() override { return false; }

protected:
    virtual bool doCPUJob();
    virtual void doGPUJob();
    virtual void handleSearchDone(int actor_id);
    inline std::shared_ptr<ThreadSharedData> getSharedData() { return std::static_pointer_cast<ThreadSharedData>(shared_data_); }
};

class ActorGroup : public utils::BaseParalleler {
public:
    ActorGroup() {}

    void run();
    void initialize() override;
    void summarize() override {}

protected:
    virtual void createNeuralNetworks();
    virtual void createActors();
    virtual void handleIO();
    virtual void handleCommand();
    virtual void handleCommand(const std::string& command_prefix, const std::string& command);

    void runStep();
    void runSlaveThreads();
    void finishPendingEvaluation();

    void createSharedData() override { shared_data_ = std::make_shared<ThreadSharedData>(); }
    std::shared_ptr<utils::BaseSlaveThread> newSlaveThread(int id) override { return std::make_shared<SlaveThread>(id, shared_data_); }
    inline std::shared_ptr<ThreadSharedData> getSharedData() { return std::static_pointer_cast<ThreadSharedData>(shared_data_); }

    bool running_;
    std::deque<std::string> commands_;
    std::unordered_set<std::string> ignored_commands_;
};

} // namespace minizero::actor
