#include "inference_optimizer.h"
#include <memory>
#include <string>
#include <torch/csrc/jit/ir/ir.h>
#include <torch/csrc/jit/passes/freeze_module.h>
#include <torch/csrc/jit/passes/frozen_graph_optimizations.h>
#include <vector>

namespace minizero::network {

namespace {

    using torch::jit::Block;
    using torch::jit::Graph;
    using torch::jit::Node;

    // collect the nodes first, so that the graph can be changed while handling them
    void collectNodes(Block* block, std::vector<Node*>& nodes)
    {
        for (Node* node : block->nodes()) {
            nodes.push_back(node);
            for (Block* sub_block : node->blocks()) { collectNodes(sub_block, nodes); }
        }
    }

    // view() fails if the memory format does not fit the new shape, reshape() copies the data in this case
    void replaceViewWithReshape(Graph& graph)
    {
        std::vector<Node*> nodes;
        collectNodes(graph.block(), nodes);
        for (Node* node : nodes) {
            if (node->kind() != c10::aten::view || node->inputs().size() != 2 || node->input(1)->type()->kind() != c10::TypeKind::ListType) { continue; }
            node->replaceWithNewSymbol(c10::aten::reshape);
            node->destroy();
        }
    }

} // namespace

torch::jit::script::Module optimizeForInference(const torch::jit::script::Module& network)
{
    torch::NoGradGuard no_grad;

    // a convolution runs in channels-last format if its weights have this format
    for (torch::Tensor parameter : network.parameters()) {
        if (parameter.dim() == 4) { parameter.set_data(parameter.contiguous(at::MemoryFormat::ChannelsLast)); }
    }

    // keep all methods, e.g., initial_inference and recurrent_inference in MuZero
    std::vector<std::string> methods;
    for (const auto& method : network.get_methods()) { methods.push_back(method.name()); }
    torch::jit::script::Module optimized_network = torch::jit::freeze_module(network, methods);
    for (const auto& method : methods) {
        std::shared_ptr<Graph> graph = optimized_network.get_method(method).graph();
        torch::jit::OptimizeFrozenGraph(graph);
        replaceViewWithReshape(*graph);
        graph->lint();
    }
    return optimized_network;
}

} // namespace minizero::network
