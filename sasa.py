import math
import random
import copy
from tqdm import tqdm
import time

# 设置随机数种子以确保结果可重现
# random.seed(20010218)


class NeuronGrouperSA:
    """
    【完整版 - 包含神经元分组和NoC映射】
    此版本完整实现了论文的所有功能，包括：
    1. 神经元分组优化（Algorithm 2）
    2. NoC映射优化（Algorithm 3）
    """

    def __init__(self, dnn_arch, P, delta=0.2, alpha=0.999, t_min=1e-3, pruning_percentage=0.0, connection_matrix=None, verbose=True):
        self.dnn_arch = dnn_arch
        self.P = P
        self.delta = delta
        self.alpha = alpha
        self.t_min = t_min
        self.pruning_percentage = pruning_percentage
        self.connection_matrix = connection_matrix
        self.verbose = verbose
        
        # 计算NoC网格大小
        self.mesh_size = int(math.sqrt(P))
        if self.mesh_size * self.mesh_size != P:
            raise ValueError(f"P={P} 不是完全平方数，无法构建正方形网格")
        
        print(f"\n--- 初始化网络: {dnn_arch} | 目标分组数 P = {P} | 网格大小: {self.mesh_size}x{self.mesh_size} | 剪枝率: {self.pruning_percentage * 100:.0f}% ---")
        self._build_network()
        self._calculate_neuron_costs()
        self._define_noc_topology()

    def _build_network(self):
        """构建DNN网络"""
        self.layers = []
        self.total_neurons = sum(self.dnn_arch)
        self.neuron_to_layer = {}
        neuron_id_counter = 0
        
        for layer_idx, num_neurons in enumerate(self.dnn_arch):
            layer_neurons = list(range(neuron_id_counter, neuron_id_counter + num_neurons))
            self.layers.append(layer_neurons)
            for nid in layer_neurons:
                self.neuron_to_layer[nid] = layer_idx
            neuron_id_counter += num_neurons
        self.num_layers = len(self.dnn_arch)

        # 生成连接
        self.adj_list = {i: [] for i in range(self.total_neurons)}
        if self.connection_matrix is not None:
            # 使用外部提供的连接矩阵
            if self.verbose:
                print("使用外部提供的连接矩阵构建网络")
            for i in range(self.total_neurons):
                for j in range(self.total_neurons):
                    if self.connection_matrix[i][j] == 1:
                        self.adj_list[i].append(j)
            self.total_connections = sum(len(v) for v in self.adj_list.values())
        else:
            # 使用全连接并按剪枝率随机保留
            all_possible_connections = []
            for i in range(self.num_layers - 1):
                for u in self.layers[i]:
                    for v in self.layers[i + 1]:
                        all_possible_connections.append((u, v))
            total_possible_connections = len(all_possible_connections)

            if self.pruning_percentage == 0.0:
                kept_connections = all_possible_connections
            else:
                num_to_keep = int(round(total_possible_connections * (1 - self.pruning_percentage)))
                random.shuffle(all_possible_connections)
                kept_connections = all_possible_connections[:num_to_keep]

            for u, v in kept_connections:
                self.adj_list[u].append(v)
            self.total_connections = len(kept_connections)

            if self.pruning_percentage > 0 and self.verbose:
                print(f"剪枝完成: 从 {total_possible_connections} 条可能连接中，精确保留了 {self.total_connections} 条。")

    def _calculate_neuron_costs(self):
        """计算神经元执行成本"""
        self.neuron_exec_cost = {i: 0 for i in range(self.total_neurons)}
        for _, connections in self.adj_list.items():
            for neighbor in connections:
                if neighbor in self.neuron_exec_cost:
                    self.neuron_exec_cost[neighbor] += 1
        
        total_exec_cost = sum(self.neuron_exec_cost.values())
        self.t_avg = total_exec_cost / self.P if self.P > 0 else 0
        self.bin_capacity = math.ceil((1 + self.delta) * self.t_avg) if self.t_avg > 0 else 0
        
        print(f"总神经元数: {self.total_neurons}, 总连接数: {self.total_connections}")
        print(f"平均每PE负载 t_avg: {self.t_avg:.2f}, 分组容量上限: {self.bin_capacity:.2f}")

    def _define_noc_topology(self):
        """定义NoC拓扑"""
        self.noc_topology = {}
        for i in range(self.mesh_size):
            for j in range(self.mesh_size):
                pe_id = i * self.mesh_size + j
                self.noc_topology[pe_id] = (i, j)
        
        if self.verbose:
            print(f"NoC拓扑: {self.mesh_size}x{self.mesh_size} 网格，PE坐标: {list(self.noc_topology.values())}")

    def _calculate_communication_weight(self, groups, neuron_to_group=None):
        """计算通信权重（第一步：神经元分组）"""
        if neuron_to_group is None:
            # 从groups构建neuron_to_group
            neuron_to_group = {}
            for group_idx, group in enumerate(groups):
                for neuron in group:
                    neuron_to_group[neuron] = group_idx
        
        inter_group_neuron_sends = set()
        for u, neighbors in self.adj_list.items():
            if u not in neuron_to_group: continue
            group_u_idx = neuron_to_group[u]
            for v in neighbors:
                if v not in neuron_to_group: continue
                group_v_idx = neuron_to_group[v]
                if group_u_idx != group_v_idx:
                    inter_group_neuron_sends.add((u, group_v_idx))
        return len(inter_group_neuron_sends)
    
    def optimize_grouping_from_initial(self, initial_groups, max_iterations=None):
        """从给定的初始分组开始，使用SA优化分组"""
        print("\n=== 使用SA优化给定初始分组 ===")
        
        if not initial_groups:
            return [], -1, 0.0, initial_groups, -1
        
        # 构建neuron_to_group映射
        neuron_to_group = {neuron: i for i, group in enumerate(initial_groups) for neuron in group}
        
        current_groups = [list(g) for g in initial_groups]
        current_ntg = neuron_to_group.copy()
        current_weight = self._calculate_communication_weight(current_groups, current_ntg)
        
        # 保存初始解
        initial_groups_copy = copy.deepcopy(current_groups)
        initial_weight = current_weight
        best_groups = copy.deepcopy(current_groups)
        best_weight = current_weight
        start_time = time.time()
        time_to_best = 0.0
        iter_to_best = 0
        T = float(current_weight) if current_weight > 0 else 1.0
        print(f"初始分组权重: {current_weight}, 初始温度: {T:.2f}")
        
        iterations_per_temp = 20 * self.total_neurons
        
        if max_iterations is not None:
            print(f"运行模式: 固定迭代次数 ({max_iterations}次)")
            with tqdm(total=max_iterations, desc="Neuron Grouping SA", leave=True) as pbar:
                for total_iter_counter in range(max_iterations):
                    neighbor_groups, neighbor_ntg = self._generate_neighbor_state_faithful(current_groups, current_ntg)
                    if neighbor_groups is current_groups: continue
                    
                    neighbor_weight = self._calculate_communication_weight(neighbor_groups, neighbor_ntg)
                    weight_diff = neighbor_weight - current_weight
                    
                    if weight_diff < 0 or (T > 0 and random.random() < math.exp(-weight_diff / T)):
                        current_groups, current_ntg, current_weight = neighbor_groups, neighbor_ntg, neighbor_weight
                        if current_weight < best_weight:
                            best_weight = current_weight
                            best_groups = copy.deepcopy(current_groups)
                            time_to_best = time.time() - start_time
                            iter_to_best = total_iter_counter
                    
                    if (total_iter_counter + 1) % iterations_per_temp == 0:
                        T *= self.alpha
                    
                    pbar.update(1)
                    pbar.set_postfix({"Temp": f"{T:.2e}", "Best_Weight": best_weight})
        else:
            print(f"运行模式: 基于温度的自动终止 (T_min={self.t_min})")
            num_temp_steps = int(math.log(self.t_min / T) / math.log(self.alpha)) if T > 0 and self.alpha < 1 else 0
            total_iter_counter = 0
            
            with tqdm(total=num_temp_steps, desc="Neuron Grouping SA", leave=True) as pbar:
                while T > self.t_min:
                    for _ in range(iterations_per_temp):
                        total_iter_counter += 1
                        neighbor_groups, neighbor_ntg = self._generate_neighbor_state_faithful(current_groups, current_ntg)
                        if neighbor_groups is current_groups: continue
                        neighbor_weight = self._calculate_communication_weight(neighbor_groups, neighbor_ntg)
                        weight_diff = neighbor_weight - current_weight
                        if weight_diff < 0 or (T > 0 and random.random() < math.exp(-weight_diff / T)):
                            current_groups, current_ntg, current_weight = neighbor_groups, neighbor_ntg, neighbor_weight
                            if current_weight < best_weight:
                                best_weight = current_weight
                                best_groups = copy.deepcopy(current_groups)
                                time_to_best = time.time() - start_time
                                iter_to_best = total_iter_counter
                    T *= self.alpha
                    pbar.update(1)
                    pbar.set_postfix({"Temp": f"{T:.2e}", "Best_Weight": best_weight})
        
        print(f"\n神经元分组完成。最终最优权重: {best_weight}")
        print(f"找到最优解耗时: {time_to_best:.4f} 秒, 在第 {iter_to_best} 次迭代时。")
        
        return [g for g in best_groups if g], best_weight, time_to_best, [g for g in initial_groups_copy if g], initial_weight

    def _calculate_communication_cost(self, group_mapping, comm_matrix):
        """计算通信成本（第二步：NoC映射）"""
        total_cost = 0
        for src_group, dst_group, weight in comm_matrix:
            src_pe = group_mapping[src_group]
            dst_pe = group_mapping[dst_group]
            
            # 计算Manhattan距离
            distance = abs(src_pe[0] - dst_pe[0]) + abs(src_pe[1] - dst_pe[1])
            
            # 成本 = 权重 × 距离
            cost = weight * distance
            total_cost += cost
        
        return total_cost

    def _generate_initial_state(self):
        """生成初始分组状态"""
        groups = []
        for layer_idx in range(self.num_layers):
            layer_neurons = self.layers[layer_idx]
            if not layer_neurons: continue
            sorted_neurons = sorted(layer_neurons, key=lambda n: self.neuron_exec_cost[n], reverse=True)
            layer_bins = []
            bin_loads = []
            for neuron in sorted_neurons:
                cost = self.neuron_exec_cost[neuron]
                placed = False
                for i in range(len(layer_bins)):
                    if bin_loads[i] + cost <= self.bin_capacity:
                        layer_bins[i].append(neuron)
                        bin_loads[i] += cost
                        placed = True
                        break
                if not placed:
                    layer_bins.append([neuron])
                    bin_loads.append(cost)
            groups.extend([b for b in layer_bins if b])

        # 调整分组数量
        while len(groups) < self.P and sum(len(g) for g in groups) > len(groups):
            splittable_groups = [g for g in groups if len(g) > 1]
            if not splittable_groups: break
            group_to_split = max(splittable_groups, key=len)
            split_point = len(group_to_split) // 2
            new_group = group_to_split[split_point:]
            groups.remove(group_to_split)
            groups.append(group_to_split[:split_point])
            groups.append(new_group)

        while len(groups) > self.P:
            if len(groups) <= 1: break
            groups.sort(key=len)
            group_to_merge = groups.pop(0)
            groups[0].extend(group_to_merge)

        final_groups = [g for g in groups if g]
        neuron_to_group = {neuron: i for i, group in enumerate(final_groups) for neuron in group}
        return final_groups, neuron_to_group

    def _generate_neighbor_state_faithful(self, current_groups, neuron_to_group):
        """生成邻域解（论文Algorithm 2）"""
        for _ in range(self.total_neurons):
            neighbor_groups = [list(g) for g in current_groups]
            neighbor_ntg = dict(neuron_to_group)
            if not neighbor_ntg or len(neighbor_groups) <= 1: return current_groups, neuron_to_group
            n_rand = random.choice(list(neighbor_ntg.keys()))
            l_rand_idx = self.neuron_to_layer[n_rand]
            if len(self.layers[l_rand_idx]) <= 1: continue
            g_rand_idx = neighbor_ntg[n_rand]
            l_rand_groups_indices = {neighbor_ntg[n] for n in self.layers[l_rand_idx] if n in neighbor_ntg}
            if len(l_rand_groups_indices) > 1:
                possible_target_indices = list(l_rand_groups_indices - {g_rand_idx})
                g_trg_idx = random.choice(possible_target_indices)
                is_swap = random.choice([True, False])
                if is_swap:
                    g_trg_layer_neurons = [n for n in neighbor_groups[g_trg_idx] if
                                           self.neuron_to_layer[n] == l_rand_idx]
                    if not g_trg_layer_neurons: continue
                    n_trg = random.choice(g_trg_layer_neurons)
                    if n_rand == n_trg: continue
                    load_g_rand = sum(self.neuron_exec_cost[n] for n in neighbor_groups[g_rand_idx])
                    load_g_trg = sum(self.neuron_exec_cost[n] for n in neighbor_groups[g_trg_idx])
                    cost_n_rand, cost_n_trg = self.neuron_exec_cost[n_rand], self.neuron_exec_cost[n_trg]
                    if (
                            load_g_rand - cost_n_rand + cost_n_trg <= self.bin_capacity and load_g_trg - cost_n_trg + cost_n_rand <= self.bin_capacity):
                        neighbor_groups[g_rand_idx].remove(n_rand);
                        neighbor_groups[g_rand_idx].append(n_trg)
                        neighbor_groups[g_trg_idx].remove(n_trg);
                        neighbor_groups[g_trg_idx].append(n_rand)
                        neighbor_ntg[n_rand], neighbor_ntg[n_trg] = g_trg_idx, g_rand_idx
                        return neighbor_groups, neighbor_ntg
                else:
                    if len(neighbor_groups[g_rand_idx]) > 1:
                        load_g_trg = sum(self.neuron_exec_cost[n] for n in neighbor_groups[g_trg_idx])
                        if load_g_trg + self.neuron_exec_cost[n_rand] <= self.bin_capacity:
                            neighbor_groups[g_rand_idx].remove(n_rand)
                            neighbor_groups[g_trg_idx].append(n_rand)
                            neighbor_ntg[n_rand] = g_trg_idx
                            return neighbor_groups, neighbor_ntg
                    else:
                        splittable_groups_indices = [i for i, g in enumerate(neighbor_groups) if
                                                     len(g) > 1 and i != g_trg_idx]
                        if not splittable_groups_indices: continue
                        g_split_idx = random.choice(splittable_groups_indices)
                        n_split = random.choice(neighbor_groups[g_split_idx])
                        cost_n_rand, cost_n_split = self.neuron_exec_cost[n_rand], self.neuron_exec_cost[n_split]
                        load_g_trg = sum(self.neuron_exec_cost[n] for n in neighbor_groups[g_trg_idx])
                        load_g_split = sum(self.neuron_exec_cost[n] for n in neighbor_groups[g_split_idx])
                        if (
                                cost_n_split <= self.bin_capacity and load_g_trg + cost_n_rand <= self.bin_capacity and load_g_split - cost_n_split <= self.bin_capacity):
                            neighbor_groups[g_rand_idx].remove(n_rand);
                            neighbor_groups[g_trg_idx].append(n_rand);
                            neighbor_ntg[n_rand] = g_trg_idx
                            neighbor_groups[g_split_idx].remove(n_split);
                            neighbor_groups[g_rand_idx].append(n_split);
                            neighbor_ntg[n_split] = g_rand_idx
                            return neighbor_groups, neighbor_ntg
            else:
                src_layer_candidate_indices = [i for i in range(self.num_layers) if i != l_rand_idx];
                random.shuffle(src_layer_candidate_indices)
                found_src = False
                for l_src_idx in src_layer_candidate_indices:
                    l_src_groups_indices = {neighbor_ntg[n] for n in self.layers[l_src_idx] if n in neighbor_ntg}
                    if len(l_src_groups_indices) >= 2:
                        single_neuron_groups = [g_idx for g_idx in l_src_groups_indices if
                                                len(neighbor_groups[g_idx]) == 1]
                        if not single_neuron_groups: continue
                        g_merge_from_idx = random.choice(single_neuron_groups)
                        other_groups_in_src = list(l_src_groups_indices - {g_merge_from_idx})
                        g_merge_to_idx = random.choice(other_groups_in_src)
                        load_merge_to = sum(self.neuron_exec_cost[n] for n in neighbor_groups[g_merge_to_idx])
                        n_to_merge = neighbor_groups[g_merge_from_idx][0]
                        cost_to_merge = self.neuron_exec_cost[n_to_merge]
                        if load_merge_to + cost_to_merge <= self.bin_capacity:
                            neighbor_groups[g_merge_to_idx].append(n_to_merge);
                            neighbor_ntg[n_to_merge] = g_merge_to_idx
                            neighbor_groups[g_merge_from_idx] = []
                            freed_group_idx = g_merge_from_idx
                            neighbor_groups[g_rand_idx].remove(n_rand);
                            neighbor_groups[freed_group_idx].append(n_rand);
                            neighbor_ntg[n_rand] = freed_group_idx
                            found_src = True
                            return neighbor_groups, neighbor_ntg
                if found_src: continue
        return current_groups, neuron_to_group

    def group_neurons(self, max_iterations=None):
        """第一步：神经元分组优化"""
        print("\n=== 第一步：神经元分组优化 ===")
        current_groups, current_ntg = self._generate_initial_state()
        if not current_groups:
            return [], -1, 0.0, [], -1

        current_weight = self._calculate_communication_weight(current_groups, current_ntg)
        # 保存初始解
        initial_groups = copy.deepcopy(current_groups)
        initial_weight = current_weight
        best_groups = copy.deepcopy(current_groups)
        best_weight = current_weight
        start_time = time.time()
        time_to_best = 0.0
        iter_to_best = 0
        T = float(current_weight) if current_weight > 0 else 1.0
        print(f"初始分组权重: {current_weight}, 初始温度: {T:.2f}")

        iterations_per_temp = 20 * self.total_neurons

        if max_iterations is not None:
            print(f"运行模式: 固定迭代次数 ({max_iterations}次)")
            with tqdm(total=max_iterations, desc="Neuron Grouping SA", leave=True) as pbar:
                for total_iter_counter in range(max_iterations):
                    neighbor_groups, neighbor_ntg = self._generate_neighbor_state_faithful(current_groups, current_ntg)
                    if neighbor_groups is current_groups: continue

                    neighbor_weight = self._calculate_communication_weight(neighbor_groups, neighbor_ntg)
                    weight_diff = neighbor_weight - current_weight

                    if weight_diff < 0 or (T > 0 and random.random() < math.exp(-weight_diff / T)):
                        current_groups, current_ntg, current_weight = neighbor_groups, neighbor_ntg, neighbor_weight
                        if current_weight < best_weight:
                            best_weight = current_weight
                            best_groups = copy.deepcopy(current_groups)
                            time_to_best = time.time() - start_time
                            iter_to_best = total_iter_counter

                    if (total_iter_counter + 1) % iterations_per_temp == 0:
                        T *= self.alpha

                    pbar.update(1)
                    pbar.set_postfix({"Temp": f"{T:.2e}", "Best_Weight": best_weight})

        else:
            print(f"运行模式: 基于温度的自动终止 (T_min={self.t_min})")
            num_temp_steps = int(math.log(self.t_min / T) / math.log(self.alpha)) if T > 0 and self.alpha < 1 else 0
            total_iter_counter = 0

            with tqdm(total=num_temp_steps, desc="Neuron Grouping SA", leave=True) as pbar:
                while T > self.t_min:
                    for _ in range(iterations_per_temp):
                        total_iter_counter += 1
                        neighbor_groups, neighbor_ntg = self._generate_neighbor_state_faithful(current_groups, current_ntg)
                        if neighbor_groups is current_groups: continue
                        neighbor_weight = self._calculate_communication_weight(neighbor_groups, neighbor_ntg)
                        weight_diff = neighbor_weight - current_weight
                        if weight_diff < 0 or (T > 0 and random.random() < math.exp(-weight_diff / T)):
                            current_groups, current_ntg, current_weight = neighbor_groups, neighbor_ntg, neighbor_weight
                            if current_weight < best_weight:
                                best_weight = current_weight
                                best_groups = copy.deepcopy(current_groups)
                                time_to_best = time.time() - start_time
                                iter_to_best = total_iter_counter
                    T *= self.alpha
                    pbar.update(1)
                    pbar.set_postfix({"Temp": f"{T:.2e}", "Best_Weight": best_weight})

        print(f"\n神经元分组完成。最终最优权重: {best_weight}")
        print(f"找到最优解耗时: {time_to_best:.4f} 秒, 在第 {iter_to_best} 次迭代时。")

        return [g for g in best_groups if g], best_weight, time_to_best, [g for g in initial_groups if g], initial_weight

    def generate_comm_matrix(self, best_groups):
        """生成通信矩阵"""
        if not best_groups:
            return []

        neuron_to_group = {neuron: i for i, group in enumerate(best_groups) for neuron in group}

        comm_links = {}
        for u, neighbors in self.adj_list.items():
            if u not in neuron_to_group: continue
            group_u_idx = neuron_to_group[u]
            for v in neighbors:
                if v not in neuron_to_group: continue
                group_v_idx = neuron_to_group[v]

                if group_u_idx != group_v_idx:
                    link_key = (group_u_idx, group_v_idx)
                    if link_key not in comm_links:
                        comm_links[link_key] = set()
                    comm_links[link_key].add(u)

        comm_matrix = []
        for (src, dst), neurons in comm_links.items():
            weight = len(neurons)
            comm_matrix.append((src, dst, weight))

        comm_matrix.sort()
        return comm_matrix

    def map_groups_to_noc(self, best_groups, comm_matrix, max_iterations=None):
        """第二步：NoC映射优化"""
        print("\n=== 第二步：NoC映射优化 ===")
        
        # 生成初始映射
        num_groups = len(best_groups)
        pe_ids = list(range(min(num_groups, self.P)))
        random.shuffle(pe_ids)
        
        current_mapping = {}
        for i, group in enumerate(best_groups):
            if i < len(pe_ids):
                current_mapping[i] = self.noc_topology[pe_ids[i]]
            else:
                # 如果组数超过PE数，随机分配
                pe_id = random.choice(list(self.noc_topology.keys()))
                current_mapping[i] = self.noc_topology[pe_id]

        current_cost = self._calculate_communication_cost(current_mapping, comm_matrix)
        # 保存初始映射解
        initial_mapping = copy.deepcopy(current_mapping)
        initial_cost = current_cost
        best_mapping = copy.deepcopy(current_mapping)
        best_cost = current_cost
        start_time = time.time()
        time_to_best = 0.0
        iter_to_best = 0
        T = float(current_cost) if current_cost > 0 else 1.0
        print(f"初始映射成本: {current_cost}, 初始温度: {T:.2f}")

        iterations_per_temp = 20 * num_groups

        if max_iterations is not None:
            print(f"运行模式: 固定迭代次数 ({max_iterations}次)")
            with tqdm(total=max_iterations, desc="NoC Mapping SA", leave=True) as pbar:
                for total_iter_counter in range(max_iterations):
                    # 生成邻域解：交换两个组的PE分配
                    neighbor_mapping = copy.deepcopy(current_mapping)
                    if len(neighbor_mapping) >= 2:
                        group1, group2 = random.sample(list(neighbor_mapping.keys()), 2)
                        neighbor_mapping[group1], neighbor_mapping[group2] = neighbor_mapping[group2], neighbor_mapping[group1]

                    neighbor_cost = self._calculate_communication_cost(neighbor_mapping, comm_matrix)
                    cost_diff = neighbor_cost - current_cost

                    if cost_diff < 0 or (T > 0 and random.random() < math.exp(-cost_diff / T)):
                        current_mapping = neighbor_mapping
                        current_cost = neighbor_cost
                        if current_cost < best_cost:
                            best_cost = current_cost
                            best_mapping = copy.deepcopy(current_mapping)
                            time_to_best = time.time() - start_time
                            iter_to_best = total_iter_counter

                    if (total_iter_counter + 1) % iterations_per_temp == 0:
                        T *= self.alpha

                    pbar.update(1)
                    pbar.set_postfix({"Temp": f"{T:.2e}", "Best_Cost": best_cost})

        else:
            print(f"运行模式: 基于温度的自动终止 (T_min={self.t_min})")
            num_temp_steps = int(math.log(self.t_min / T) / math.log(self.alpha)) if T > 0 and self.alpha < 1 else 0
            total_iter_counter = 0

            with tqdm(total=num_temp_steps, desc="NoC Mapping SA", leave=True) as pbar:
                while T > self.t_min:
                    for _ in range(iterations_per_temp):
                        total_iter_counter += 1
                        neighbor_mapping = copy.deepcopy(current_mapping)
                        if len(neighbor_mapping) >= 2:
                            group1, group2 = random.sample(list(neighbor_mapping.keys()), 2)
                            neighbor_mapping[group1], neighbor_mapping[group2] = neighbor_mapping[group2], neighbor_mapping[group1]

                        neighbor_cost = self._calculate_communication_cost(neighbor_mapping, comm_matrix)
                        cost_diff = neighbor_cost - current_cost
                        if cost_diff < 0 or (T > 0 and random.random() < math.exp(-cost_diff / T)):
                            current_mapping = neighbor_mapping
                            current_cost = neighbor_cost
                            if current_cost < best_cost:
                                best_cost = current_cost
                                best_mapping = copy.deepcopy(current_mapping)
                                time_to_best = time.time() - start_time
                                iter_to_best = total_iter_counter
                    T *= self.alpha
                    pbar.update(1)
                    pbar.set_postfix({"Temp": f"{T:.2e}", "Best_Cost": best_cost})

        print(f"\nNoC映射完成。最终最优成本: {best_cost}")
        print(f"找到最优解耗时: {time_to_best:.4f} 秒, 在第 {iter_to_best} 次迭代时。")

        return initial_mapping, initial_cost, best_mapping, best_cost, time_to_best
    
    def optimize_mapping_from_initial(self, initial_mapping, comm_matrix, max_iterations=None):
        """从给定的初始映射开始，使用SA优化映射"""
        print("\n=== 使用SA优化给定初始映射 ===")
        
        current_mapping = copy.deepcopy(initial_mapping)
        current_cost = self._calculate_communication_cost(current_mapping, comm_matrix)
        
        # 保存初始映射解
        initial_mapping_copy = copy.deepcopy(current_mapping)
        initial_cost = current_cost
        best_mapping = copy.deepcopy(current_mapping)
        best_cost = current_cost
        start_time = time.time()
        time_to_best = 0.0
        iter_to_best = 0
        T = float(current_cost) if current_cost > 0 else 1.0
        print(f"初始映射成本: {current_cost}, 初始温度: {T:.2f}")
        
        num_groups = len(current_mapping)
        iterations_per_temp = 20 * num_groups
        
        if max_iterations is not None:
            print(f"运行模式: 固定迭代次数 ({max_iterations}次)")
            with tqdm(total=max_iterations, desc="NoC Mapping SA", leave=True) as pbar:
                for total_iter_counter in range(max_iterations):
                    # 生成邻域解：交换两个组的PE分配
                    neighbor_mapping = copy.deepcopy(current_mapping)
                    if len(neighbor_mapping) >= 2:
                        group1, group2 = random.sample(list(neighbor_mapping.keys()), 2)
                        neighbor_mapping[group1], neighbor_mapping[group2] = neighbor_mapping[group2], neighbor_mapping[group1]
                    
                    neighbor_cost = self._calculate_communication_cost(neighbor_mapping, comm_matrix)
                    cost_diff = neighbor_cost - current_cost
                    
                    if cost_diff < 0 or (T > 0 and random.random() < math.exp(-cost_diff / T)):
                        current_mapping = neighbor_mapping
                        current_cost = neighbor_cost
                        if current_cost < best_cost:
                            best_cost = current_cost
                            best_mapping = copy.deepcopy(current_mapping)
                            time_to_best = time.time() - start_time
                            iter_to_best = total_iter_counter
                    
                    if (total_iter_counter + 1) % iterations_per_temp == 0:
                        T *= self.alpha
                    
                    pbar.update(1)
                    pbar.set_postfix({"Temp": f"{T:.2e}", "Best_Cost": best_cost})
        else:
            print(f"运行模式: 基于温度的自动终止 (T_min={self.t_min})")
            num_temp_steps = int(math.log(self.t_min / T) / math.log(self.alpha)) if T > 0 and self.alpha < 1 else 0
            total_iter_counter = 0
            
            with tqdm(total=num_temp_steps, desc="NoC Mapping SA", leave=True) as pbar:
                while T > self.t_min:
                    for _ in range(iterations_per_temp):
                        total_iter_counter += 1
                        neighbor_mapping = copy.deepcopy(current_mapping)
                        if len(neighbor_mapping) >= 2:
                            group1, group2 = random.sample(list(neighbor_mapping.keys()), 2)
                            neighbor_mapping[group1], neighbor_mapping[group2] = neighbor_mapping[group2], neighbor_mapping[group1]
                        
                        neighbor_cost = self._calculate_communication_cost(neighbor_mapping, comm_matrix)
                        cost_diff = neighbor_cost - current_cost
                        if cost_diff < 0 or (T > 0 and random.random() < math.exp(-cost_diff / T)):
                            current_mapping = neighbor_mapping
                            current_cost = neighbor_cost
                            if current_cost < best_cost:
                                best_cost = current_cost
                                best_mapping = copy.deepcopy(current_mapping)
                                time_to_best = time.time() - start_time
                                iter_to_best = total_iter_counter
                    T *= self.alpha
                    pbar.update(1)
                    pbar.set_postfix({"Temp": f"{T:.2e}", "Best_Cost": best_cost})
        
        print(f"\nNoC映射完成。最终最优成本: {best_cost}")
        print(f"找到最优解耗时: {time_to_best:.4f} 秒, 在第 {iter_to_best} 次迭代时。")
        
        return initial_mapping_copy, initial_cost, best_mapping, best_cost, time_to_best

    def solve_complete_problem(self, max_iterations=None):
        """解决完整问题：神经元分组 + NoC映射"""
        print("\n" + "="*80)
        print("开始解决完整的神经元分组和NoC映射问题")
        print("="*80)
        
        # 第一步：神经元分组
        best_groups, best_weight, grouping_time, initial_groups, initial_weight = self.group_neurons(max_iterations)
        
        if not best_groups:
            return [], {}, -1, -1, 0.0, 0.0, {}, -1, [], -1
        
        # 展示初始解与优化后解
        print("\n--- 分组阶段结果 ---")
        print(f"初始分组权重: {initial_weight}")
        print(f"优化后分组权重: {best_weight}")
        print(f"初始分组（每组神经元ID）: {initial_groups}")
        print(f"优化后分组（每组神经元ID）: {best_groups}")
        
        # 选择是否继续映射
        try:
            proceed = input("\n是否继续进行第二步 NoC 映射？(y/n): ").strip().lower()
        except Exception:
            proceed = "y"
        if not proceed.startswith("y"):
            print("已选择不继续映射，流程到此结束。")
            return best_groups, {}, best_weight, -1, grouping_time, 0.0, {}, -1, initial_groups, initial_weight
        
        # 生成通信矩阵
        comm_matrix = self.generate_comm_matrix(best_groups)
        print(f"\n通信矩阵生成完成，共 {len(comm_matrix)} 条组间连接")
        
        # 第二步：NoC映射
        initial_mapping, initial_cost, best_mapping, best_cost, mapping_time = self.map_groups_to_noc(best_groups, comm_matrix, max_iterations)
        
        # 输出详细结果
        print(f"\n" + "="*80)
        print("完整问题解决结果")
        print("="*80)
        print(f"神经元分组权重: {best_weight}")
        print(f"NoC映射成本(初始/优化): {initial_cost} / {best_cost}")
        print(f"分组耗时: {grouping_time:.4f} 秒")
        print(f"映射耗时: {mapping_time:.4f} 秒")
        print(f"总耗时: {grouping_time + mapping_time:.4f} 秒")
        
        print(f"\n组到PE的映射:")
        print("  初始映射:")
        for group_id, pe_coord in initial_mapping.items():
            print(f"    组 {group_id} -> PE {pe_coord}")
        print("  优化后映射:")
        for group_id, pe_coord in best_mapping.items():
            print(f"    组 {group_id} -> PE {pe_coord}")
        
        print(f"\n通信矩阵 (源组, 目标组, 权重):")
        for src, dst, weight in comm_matrix:
            src_pe_init = initial_mapping[src]
            dst_pe_init = initial_mapping[dst]
            dist_init = abs(src_pe_init[0] - dst_pe_init[0]) + abs(src_pe_init[1] - dst_pe_init[1])
            cost_init = weight * dist_init
            src_pe_opt = best_mapping[src]
            dst_pe_opt = best_mapping[dst]
            dist_opt = abs(src_pe_opt[0] - dst_pe_opt[0]) + abs(src_pe_opt[1] - dst_pe_opt[1])
            cost_opt = weight * dist_opt
            print(f"  {src} -> {dst}: 权重={weight}, 初始距离={dist_init}, 初始成本={cost_init}, 优化后距离={dist_opt}, 优化后成本={cost_opt}")
        
        return best_groups, best_mapping, best_weight, best_cost, grouping_time, mapping_time, initial_mapping, initial_cost, initial_groups, initial_weight


if __name__ == "__main__":
    b2_arch = [120,84,10]
    # b2_arch = [4704,1176,1600,400,120,84,10]
    b2_P = 36
    pruning_levels = [0.0]
    results_b2 = {}

    print("=" * 80)
    print("运行网络: B2 Benchmark [12,36,20,1] on 4x4 Mesh (SA)")
    print("【完整版 - 神经元分组 + NoC映射】")
    print("=" * 80)

    for pruning in pruning_levels:
        grouper = NeuronGrouperSA(
            dnn_arch=b2_arch,
            P=b2_P,
            delta=1,
            alpha=0.999,
            pruning_percentage=pruning,
            t_min=1e-3
        )

        # 解决完整问题 - 使用固定迭代次数10000次
        best_groups, best_mapping, best_weight, best_cost, grouping_time, mapping_time, initial_mapping, initial_cost, initial_groups, initial_weight = grouper.solve_complete_problem(max_iterations=5000)

        # 存储结果
        results_b2[f"{int(pruning * 100)}%"] = {
            "weight": best_weight,
            "cost": best_cost,
            "grouping_time": grouping_time,
            "mapping_time": mapping_time,
            "total_time": grouping_time + mapping_time,
            "groups": best_groups,
            "mapping": best_mapping,
            "initial_mapping": initial_mapping,
            "initial_cost": initial_cost
        }

    # 最终结果展示
    print("\n\n" + "=" * 80)
    print("结果汇总")
    print("=" * 80)
    print(f"{'剪枝率':<10} | {'权重 (Ω)':<15} | {'成本 (Ω)':<15} | {'总耗时 (s)':<15}")
    print("----------|----------------|----------------|----------------")

    for level, res in results_b2.items():
        weight = res['weight']
        cost = res['cost']
        total_time = res['total_time']
        print(f"{level:<10} | {weight:<15} | {cost:<15} | {total_time:<15.4f}")
