#include "inference_optimizer.h"
#include <algorithm>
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
    using torch::jit::Value;

    // collect the nodes first, so that the graph can be changed while handling them
    void collectNodes(Block* block, std::vector<Node*>& nodes)
    {
        for (Node* node : block->nodes()) {
            nodes.push_back(node);
            for (Block* sub_block : node->blocks()) { collectNodes(sub_block, nodes); }
        }
    }

    inline bool isTensor(const Value* value) { return value->type()->isSubtypeOf(*c10::TensorType::get()); }

    Value* insertCast(Graph& graph, Value* value, at::ScalarType dtype) { return graph.insert(c10::aten::to, {value, dtype}); }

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

    void convertToFP16(Graph& graph)
    {
        std::vector<Node*> nodes;
        collectNodes(graph.block(), nodes);
        for (Node* node : nodes) {
            if (node->kind() == c10::prim::Constant && node->hasAttribute(c10::attr::value) && node->kindOf(c10::attr::value) == torch::jit::AttributeKind::t) {
                // weights
                const at::Tensor weight = node->t(c10::attr::value);
                if (!weight.is_floating_point()) { continue; }
                node->t_(c10::attr::value, weight.to(at::kHalf));
                node->output()->inferTypeFrom(node->t(c10::attr::value));
            } else if (node->kind() == c10::aten::softmax && node->input(2)->type()->kind() == c10::TypeKind::NoneType) {
                // compute the output probabilities in 32-bit
                const auto& uses = node->output()->uses();
                if (!std::all_of(uses.begin(), uses.end(), [](const torch::jit::Use& use) { return use.user->kind() == c10::prim::DictConstruct; })) { continue; }
                torch::jit::WithInsertPoint guard(node);
                node->replaceInput(2, graph.insertConstant(at::kFloat));
            } else if (node->kind() == c10::prim::DictConstruct) {
                // outputs
                torch::jit::WithInsertPoint guard(node);
                for (size_t i = 0; i < node->inputs().size(); ++i) {
                    if (isTensor(node->input(i))) { node->replaceInput(i, insertCast(graph, node->input(i), at::kFloat)); }
                }
            }
        }

        // inputs
        torch::jit::WithInsertPoint guard(*graph.nodes().begin());
        for (Value* input : graph.inputs()) {
            if (!isTensor(input) || !input->hasUses()) { continue; }
            Value* fp16_input = insertCast(graph, input, at::kHalf);
            input->replaceAllUsesAfterNodeWith(fp16_input->node(), fp16_input);
        }
    }

} // namespace

torch::jit::script::Module optimizeForInference(const torch::jit::script::Module& network, bool use_fp16)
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
        if (use_fp16) { convertToFP16(*graph); }
        graph->lint();
    }
    return optimized_network;
}

} // namespace minizero::network
