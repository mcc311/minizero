#include "inference_optimizer.h"
#include <memory>
#include <string>
#include <torch/csrc/jit/ir/ir.h>
#include <torch/csrc/jit/passes/freeze_module.h>
#include <torch/csrc/jit/passes/frozen_graph_optimizations.h>
#include <vector>

namespace minizero::network {

torch::jit::script::Module optimizeForInference(const torch::jit::script::Module& network)
{
    torch::NoGradGuard no_grad;

    // keep all methods, e.g., initial_inference and recurrent_inference in MuZero
    std::vector<std::string> methods;
    for (const auto& method : network.get_methods()) { methods.push_back(method.name()); }
    torch::jit::script::Module optimized_network = torch::jit::freeze_module(network, methods);
    for (const auto& method : methods) {
        std::shared_ptr<torch::jit::Graph> graph = optimized_network.get_method(method).graph();
        torch::jit::OptimizeFrozenGraph(graph);
        graph->lint();
    }
    return optimized_network;
}

} // namespace minizero::network
