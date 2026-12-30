#!/usr/bin/env python

import sys
import time
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from minizero.network.py.create_network import create_network
from tools.analysis import analysis
from tools.tensorboard_logger import TensorBoardLogger


def eprint(*args, **kwargs):
    print(*args, file=sys.stderr, **kwargs, flush=True)


class MinizeroDadaLoader:
    def __init__(self, conf_file_name):
        self.data_loader = py.DataLoader(conf_file_name)
        self.data_loader.initialize()
        self.data_list = []
        self.prefetch_thread = ThreadPoolExecutor(max_workers=1)

        # allocate memory (pinned memory is faster to copy to GPU)
        self.sampled_index = self.allocate(py.get_batch_size() * 2, torch.int32)
        self.features = self.allocate(py.get_batch_size() * py.get_nn_num_input_channels() * py.get_nn_input_channel_height() * py.get_nn_input_channel_width(), torch.float32)
        self.loss_scale = self.allocate(py.get_batch_size(), torch.float32)
        self.value_accumulator = np.ones(1) if py.get_nn_discrete_value_size() == 1 else np.arange(-int(py.get_nn_discrete_value_size() / 2), int(py.get_nn_discrete_value_size() / 2) + 1)
        if py.get_nn_type_name() == "alphazero":
            self.action_features = None
            self.policy = self.allocate(py.get_batch_size() * py.get_nn_action_size(), torch.float32)
            self.value = self.allocate(py.get_batch_size() * py.get_nn_discrete_value_size(), torch.float32)
            self.reward = None
        else:
            self.action_features = self.allocate(py.get_batch_size() * py.get_muzero_unrolling_step() * py.get_nn_num_action_feature_channels()
                                                 * py.get_nn_hidden_channel_height() * py.get_nn_hidden_channel_width(), torch.float32)
            self.policy = self.allocate(py.get_batch_size() * (py.get_muzero_unrolling_step() + 1) * py.get_nn_action_size(), torch.float32)
            self.value = self.allocate(py.get_batch_size() * (py.get_muzero_unrolling_step() + 1) * py.get_nn_discrete_value_size(), torch.float32)
            self.reward = self.allocate(py.get_batch_size() * py.get_muzero_unrolling_step() * py.get_nn_discrete_value_size(), torch.float32)

    def allocate(self, size, dtype):
        return torch.zeros(size, dtype=dtype, pin_memory=torch.cuda.is_available()).numpy()

    def load_data(self, training_dir, start_iter, end_iter):
        for i in range(start_iter, end_iter + 1):
            file_name = f"{training_dir}/sgf/{i}.sgf"
            if file_name in self.data_list:
                continue
            self.data_loader.load_data_from_file(file_name)
            self.data_list.append(file_name)
            if len(self.data_list) > py.get_zero_replay_buffer():
                self.data_list.pop(0)

    def sample_data(self, device='cpu'):
        self.data_loader.sample_data(self.features, self.action_features, self.policy, self.value, self.reward, self.loss_scale, self.sampled_index)
        features = torch.from_numpy(self.features).view(py.get_batch_size(), py.get_nn_num_input_channels(), py.get_nn_input_channel_height(), py.get_nn_input_channel_width()).to(device, copy=True)
        action_features = None if self.action_features is None else torch.from_numpy(self.action_features).view(py.get_batch_size(),
                                                                                                                -1,
                                                                                                                py.get_nn_num_action_feature_channels(),
                                                                                                                py.get_nn_hidden_channel_height(),
                                                                                                                py.get_nn_hidden_channel_width()).to(device, copy=True)
        policy = torch.from_numpy(self.policy).view(py.get_batch_size(), -1, py.get_nn_action_size()).to(device, copy=True)
        value = torch.from_numpy(self.value).view(py.get_batch_size(), -1, py.get_nn_discrete_value_size()).to(device, copy=True)
        reward = None if self.reward is None else torch.from_numpy(self.reward).view(py.get_batch_size(), -1, py.get_nn_discrete_value_size()).to(device, copy=True)
        loss_scale = torch.from_numpy(self.loss_scale / np.amax(self.loss_scale)).to(device, copy=True)
        sampled_index = self.sampled_index

        return features, action_features, policy, value, reward, loss_scale, sampled_index

    def batches(self, num_batches, device='cpu'):
        # prepare the next batch while the current one is used for training; the batches and their order are the same as without prefetching
        # with PER, a batch depends on the priorities that the previous training step has updated, so it cannot be sampled earlier
        prefetch = not py.use_per()
        next_batch = None
        for i in range(num_batches):
            batch = self.sample_data(device) if next_batch is None else next_batch.result()
            next_batch = self.prefetch_thread.submit(self.sample_data, device) if prefetch and i + 1 < num_batches else None
            yield batch

    def update_priority(self, sampled_index, batch_values):
        batch_values = (batch_values * self.value_accumulator).sum(axis=1)
        self.data_loader.update_priority(sampled_index, batch_values)


class DataParallel(nn.DataParallel):
    # with several GPUs, each replica runs in its own thread, and nn.DataParallel does not pass the autocast data type to these threads
    def __init__(self, network, amp_dtype):
        super().__init__(network)
        self.amp_dtype = amp_dtype

    def parallel_apply(self, replicas, inputs, kwargs):
        if self.amp_dtype is not None:
            replicas = [partial(self.run_replica, replica) for replica in replicas]
        return super().parallel_apply(replicas, inputs, kwargs)

    def run_replica(self, replica, *inputs, **kwargs):
        with torch.autocast("cuda", dtype=self.amp_dtype):
            return replica(*inputs, **kwargs)


class Model:
    def __init__(self):
        self.training_step = 0
        self.network = None
        self.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        self.optimizer = None
        self.scheduler = None
        self.channels_last = False
        self.amp_dtype = None
        self.grad_scaler = None

    def set_training_mode(self, mode):
        if mode not in ["default", "fast_fp32", "fast_fp16", "fast_bf16"]:
            raise ValueError(f"unknown learner_training_mode: {mode}")
        if mode != "default" and self.device.type != "cuda":
            eprint(f"learner_training_mode={mode} needs a GPU, use default")
            mode = "default"
        if mode == "fast_bf16" and not torch.cuda.is_bf16_supported(including_emulation=False):
            eprint("this GPU does not support bf16, use fast_fp16")
            mode = "fast_fp16"
        self.channels_last = (mode != "default")
        self.amp_dtype = {"fast_fp16": torch.float16, "fast_bf16": torch.bfloat16}.get(mode)
        # small fp16 gradients would become zero, so the loss is scaled up
        self.grad_scaler = torch.amp.GradScaler("cuda") if self.amp_dtype == torch.float16 else None

    def set_memory_format(self, memory_format):
        # the weights and the momentum have to use the same format, otherwise the optimizer is slower
        self.network.to(memory_format=memory_format)
        for state in self.optimizer.state.values():
            for key, value in state.items():
                if torch.is_tensor(value) and value.dim() == 4:
                    state[key] = value.contiguous(memory_format=memory_format)

    def forward(self, *inputs):
        if self.amp_dtype is None:
            return self.network(*inputs)
        with torch.autocast("cuda", dtype=self.amp_dtype):
            network_output = self.network(*inputs)
        # the losses are calculated in fp32
        return {key: (value if key == "hidden_state" else value.float()) for key, value in network_output.items()}

    def optimize(self, loss):
        if self.grad_scaler is None:
            loss.backward()
            self.optimizer.step()
        else:
            self.grad_scaler.scale(loss).backward()
            self.grad_scaler.step(self.optimizer)
            self.grad_scaler.update()

    def load_model(self, training_dir, model_file):
        self.training_step = 0
        self.set_training_mode(py.get_training_mode())
        self.network = create_network(py.get_game_name(),
                                      py.get_nn_num_input_channels(),
                                      py.get_nn_input_channel_height(),
                                      py.get_nn_input_channel_width(),
                                      py.get_nn_num_hidden_channels(),
                                      py.get_nn_hidden_channel_height(),
                                      py.get_nn_hidden_channel_width(),
                                      py.get_nn_num_action_feature_channels(),
                                      py.get_nn_num_blocks(),
                                      py.get_nn_action_size(),
                                      py.get_nn_num_value_hidden_channels(),
                                      py.get_nn_discrete_value_size(),
                                      py.get_nn_type_name())
        self.network.to(self.device)
        if py.get_optimizer().lower() == "adam":
            self.optimizer = optim.Adam(self.network.parameters(),
                                        lr=py.get_learning_rate(),
                                        weight_decay=py.get_weight_decay())
        elif py.get_optimizer().lower() == "adamw":
            self.optimizer = optim.AdamW(self.network.parameters(),
                                         lr=py.get_learning_rate(),
                                         weight_decay=py.get_weight_decay())
        else:
            self.optimizer = optim.SGD(self.network.parameters(),
                                       lr=py.get_learning_rate(),
                                       momentum=py.get_momentum(),
                                       weight_decay=py.get_weight_decay())
        self.scheduler = optim.lr_scheduler.StepLR(self.optimizer, step_size=1000000, gamma=0.1)

        if model_file:
            snapshot = torch.load(f"{training_dir}/model/{model_file}", map_location=torch.device('cpu'))
            self.training_step = snapshot['training_step']
            self.network.load_state_dict(snapshot['network'])
            self.optimizer.load_state_dict(snapshot['optimizer'])
            self.optimizer.param_groups[0]["lr"] = py.get_learning_rate()
            self.scheduler.load_state_dict(snapshot['scheduler'])
            if self.grad_scaler is not None and 'grad_scaler' in snapshot:
                self.grad_scaler.load_state_dict(snapshot['grad_scaler'])

        if self.channels_last:
            self.set_memory_format(torch.channels_last)

        # for multi-gpu
        self.network = DataParallel(self.network, self.amp_dtype)

    def save_model(self, training_dir):
        # the files always contain the default format, they do not depend on the training mode
        if self.channels_last:
            self.set_memory_format(torch.contiguous_format)
        snapshot = {'training_step': self.training_step,
                    'network': self.network.module.state_dict(),
                    'optimizer': self.optimizer.state_dict(),
                    'scheduler': self.scheduler.state_dict()}
        if self.grad_scaler is not None:
            snapshot['grad_scaler'] = self.grad_scaler.state_dict()
        torch.save(snapshot, f"{training_dir}/model/weight_iter_{self.training_step}.pkl")
        torch.jit.script(self.network.module).save(f"{training_dir}/model/weight_iter_{self.training_step}.pt")
        if self.channels_last:
            self.set_memory_format(torch.channels_last)


def calculate_loss(network_output, label_policy, label_value, label_reward, loss_scale):
    # policy
    if py.use_gumbel():
        loss_policy = (nn.functional.kl_div(nn.functional.log_softmax(network_output["policy_logit"], dim=1), label_policy, reduction='none').sum(dim=1) * loss_scale).mean()
    else:
        loss_policy = -((label_policy * nn.functional.log_softmax(network_output["policy_logit"], dim=1)).sum(dim=1) * loss_scale).mean()

    # value
    if py.get_nn_discrete_value_size() == 1:
        loss_value = (nn.functional.mse_loss(network_output["value"], label_value, reduction='none') * loss_scale).mean()
    else:
        loss_value = -((label_value * nn.functional.log_softmax(network_output["value_logit"], dim=1)).sum(dim=1) * loss_scale).mean()

    # reward
    loss_reward = 0
    if label_reward is not None and "reward_logit" in network_output:
        loss_reward = -((label_reward * nn.functional.log_softmax(network_output["reward_logit"], dim=1)).sum(dim=1) * loss_scale).mean()

    return loss_policy, loss_value, loss_reward


def add_training_info(training_info, key, value):
    if key not in training_info:
        training_info[key] = 0
    training_info[key] += value


def calculate_accuracy(output, label, batch_size):
    max_output = np.argmax(output.to('cpu').detach().numpy(), axis=1)
    max_label = np.argmax(label.to('cpu').detach().numpy(), axis=1)
    return (max_output == max_label).sum() / batch_size


def train(model, training_dir, data_loader, tb_writer, start_iter, end_iter):
    if start_iter == -1:
        model.save_model(training_dir)
        return

    # mark the current iteration in op.log, matching the "[Iteration] =====N=====" format in Training.log
    eprint("[{}] [Iteration] ====={}=====".format(time.strftime("%Y-%m-%d %H:%M:%S", time.localtime()), end_iter))

    # load data
    data_loader.load_data(training_dir, start_iter, end_iter)

    training_info = {}
    for features, action_features, label_policy, label_value, label_reward, loss_scale, sampled_index in data_loader.batches(py.get_training_step(), model.device):
        model.optimizer.zero_grad()

        if py.get_nn_type_name() == "alphazero":
            network_output = model.forward(features)
            loss_policy, loss_value, _ = calculate_loss(network_output, label_policy[:, 0], label_value[:, 0], None, loss_scale)
            loss = loss_policy + py.get_value_loss_scale() * loss_value

            # record training info
            add_training_info(training_info, 'loss_policy', loss_policy.item())
            add_training_info(training_info, 'accuracy_policy', calculate_accuracy(network_output["policy_logit"], label_policy[:, 0], py.get_batch_size()))
            add_training_info(training_info, 'loss_value', loss_value.item())
        elif py.get_nn_type_name() == "muzero":
            network_output = model.forward(features)
            batch_values = network_output['value'].to('cpu').detach().numpy()
            loss_step_policy, loss_step_value, loss_step_reward = calculate_loss(network_output, label_policy[:, 0], label_value[:, 0], None, loss_scale)
            add_training_info(training_info, 'loss_policy_0', loss_step_policy.item())
            add_training_info(training_info, 'accuracy_policy_0', calculate_accuracy(network_output["policy_logit"], label_policy[:, 0], py.get_batch_size()))
            add_training_info(training_info, 'loss_value_0', loss_step_value.item())
            loss_policy = loss_step_policy
            loss_value = loss_step_value
            loss_reward = loss_step_reward
            for i in range(py.get_muzero_unrolling_step()):
                network_output = model.forward(network_output["hidden_state"], action_features[:, i])
                batch_values = np.concatenate((batch_values, network_output['value'].to('cpu').detach().numpy()), axis=0)
                loss_step_policy, loss_step_value, loss_step_reward = calculate_loss(network_output, label_policy[:, i + 1], label_value[:, i + 1], label_reward[:, i], loss_scale)
                add_training_info(training_info, f'loss_policy_{i + 1}', loss_step_policy.item() / py.get_muzero_unrolling_step())
                add_training_info(training_info, f'accuracy_policy_{i + 1}', calculate_accuracy(network_output["policy_logit"], label_policy[:, i + 1], py.get_batch_size()))
                add_training_info(training_info, f'loss_value_{i + 1}', loss_step_value.item() / py.get_muzero_unrolling_step())
                if "reward_logit" in network_output:
                    add_training_info(training_info, f'loss_reward_{i + 1}', loss_step_reward.item() / py.get_muzero_unrolling_step())
                loss_policy += loss_step_policy / py.get_muzero_unrolling_step()
                loss_value += loss_step_value / py.get_muzero_unrolling_step()
                loss_reward += loss_step_reward / py.get_muzero_unrolling_step()
                network_output["hidden_state"].register_hook(lambda grad: grad / 2)
            if py.use_per():
                data_loader.update_priority(sampled_index, batch_values)
            loss = loss_policy + py.get_value_loss_scale() * loss_value + loss_reward

            add_training_info(training_info, 'loss_policy', loss_policy.item())
            add_training_info(training_info, 'loss_value', loss_value.item())
            if "reward_logit" in network_output:
                add_training_info(training_info, 'loss_reward', loss_reward.item())

        model.optimize(loss)
        model.scheduler.step()

        model.training_step += 1
        if model.training_step != 0 and model.training_step % py.get_training_display_step() == 0:
            eprint("[{}] nn step {}, lr: {}.".format(time.strftime("%Y-%m-%d %H:%M:%S", time.localtime()), model.training_step, round(model.optimizer.param_groups[0]["lr"], 6)))
            for loss in training_info:
                eprint("\t{}: {}".format(loss, round(training_info[loss] / py.get_training_display_step(), 5)))

            tb_writer.log_training_info(training_info, model.training_step, py.get_training_display_step())
            tb_writer.flush()
            training_info = {}

    model.save_model(training_dir)
    tb_writer.log_selfplay_metrics(end_iter)
    tb_writer.flush()
    print("Optimization_Done", model.training_step, flush=True)
    eprint("Optimization_Done", model.training_step)
    analysis(training_dir, "analysis")


if __name__ == '__main__':
    if len(sys.argv) == 4:
        game_type = sys.argv[1]
        training_dir = sys.argv[2]
        conf_file_name = sys.argv[3]

        # import pybind library
        _temps = __import__(f'build.{game_type}', globals(), locals(), ['minizero_py'], 0)
        py = _temps.minizero_py
    else:
        eprint("python train.py game_type training_dir conf_file")
        exit(0)

    py.load_config_file(conf_file_name)
    data_loader = MinizeroDadaLoader(conf_file_name)
    tb_writer = TensorBoardLogger(training_dir)
    model = Model()

    while True:
        try:
            command = input()
            command_prefix = command.split()[0]
            if command == "keep_alive":
                continue

            eprint("[{}] [command] {}".format(time.strftime("%Y-%m-%d %H:%M:%S", time.localtime()), command))
            if command_prefix == "update_config":
                conf_str = command.split(" ", 1)[-1]
                if not py.load_config_string(conf_str):
                    eprint("Failed to load configuration string.")
                    exit(0)
            elif command_prefix == "train":
                _, model_file, start_iter, end_iter = command.split()
                model_file = model_file.replace('"', '')

                # skip loading model if the model is loaded
                if model.network is None:
                    model.load_model(training_dir, model_file)

                train(model, training_dir, data_loader, tb_writer, int(start_iter), int(end_iter))
            elif command_prefix == "quit":
                tb_writer.close()
                exit(0)

        except (KeyboardInterrupt, EOFError) as e:
            break
