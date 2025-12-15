import heapq
import random
from typing import Dict, Set, Tuple, List, Callable
from enum import Enum, auto

# 实现要点
# - 路由遵循 TACOS 的思想：时间展开网络（TEN）按事件时间推进，逐跳匹配链路与分块。
# - Reduce-Scatter 阶段：每个源将其数据的 N 个切片按“切片索引=目的 NPU”发送到对应目的；目的端对收到的该切片执行规约操作（这里用求和）。
# - AllGather 阶段：每个目的 NPU作为源只发送它所拥有的规约好的单个切片到所有其他 NPU，实现全量分发。
# - 总时间为两阶段时间之和；测试输出各阶段时间和最终规约值。
###
# ------------------------------
# Event Queue
# - 作用：用最小堆管理离散事件时刻，驱动仿真的时间推进。
# - 关键方法：
#   - schedule(new_event_time) : 将未来的事件时刻加入队列，防重复。
#   - pop() : 弹出最早事件时刻并更新当前时间。
#   - empty() : 队列是否为空。
# - 时间单位：毫秒 ms 。与拓扑的链路延迟统一单位，便于“事件完成 → 链路变为可用”的判定。
# ------------------------------
class EventQueue:
    Time = float  # ms

    def __init__(self) -> None:
        self.current_time: EventQueue.Time = 0.0
        self._event_times: Set[EventQueue.Time] = set()
        self._pq: List[EventQueue.Time] = []
        # 时间量化：保留 6 位小数（1e-6 ms = 1 ns），避免浮点误差导致重复事件
        self._quantum_digits = 6

    def schedule(self, new_event_time: Time) -> None:
        assert new_event_time > self.current_time
        qt = round(new_event_time, self._quantum_digits)
        if qt in self._event_times:
            return
        self._event_times.add(qt)
        heapq.heappush(self._pq, qt)

    def get_current_time(self) -> Time:
        return self.current_time

    def pop(self) -> Time:
        assert not self.empty()
        time = heapq.heappop(self._pq)
        self._event_times.remove(time)
        self.current_time = time
        return time

    def empty(self) -> bool:
        return len(self._event_times) == 0


# ------------------------------
# Topology
# - Topology 作用：描述 NPU 数量、连接关系、延迟与带宽，并在设置分块大小后计算每条链路的传输延迟。
# - 模型：alpha-beta（线性延迟）模型， delay = latency + (chunk_size / bandwidth) ，其中 latency 原始单位为纳秒 (ns)，代码中会转换为毫秒 (ms)，bandwidth 为 GB/s，最终以 ms 存储。
# - 关键方法：
# - connect(src, dest, latency, bandwidth, bidirectional) : 建立单向或双向链路。
# - set_chunk_size(chunk_size) : 设置分块大小并计算每条链路的 link_delay ，同时收集不同延迟集合，用于事件调度。
# - get_distinct_link_delays() : 返回不同的链路延迟集合，合成器据此安排“下一个可能的事件时刻”。
# ------------------------------
class Topology:
    Time = float     # ms
    NpuID = int
    Latency = float  # ns (will be converted to ms)
    Bandwidth = float # GB/s
    ChunkSize = int  # B

    def __init__(self) -> None:
        self._npus_count: int = -1
        self._links_count: int = 0
        self._npus_count_set: bool = False
        self._distinct_link_delays: Set[Topology.Time] = set()

        self._connected: List[List[bool]] = [] #邻接矩阵，List[List[bool]]表示二维数组，每个元素是布尔值
        self._latencies: List[List[Topology.Latency]] = []
        self._bandwidths: List[List[Topology.Bandwidth]] = []
        self._link_delays: List[List[Topology.Time]] = []

        self._chunk_size: Topology.ChunkSize = -1
        self._chunk_size_set: bool = False

    def set_npus_count(self, new_npus_count: int) -> None:
        assert not self._npus_count_set and new_npus_count > 0
        self._npus_count = new_npus_count
        self._npus_count_set = True

        n = self._npus_count
        self._connected = [[False for _ in range(n)] for _ in range(n)] #初始值全部为false的二维矩阵
        self._latencies = [[-1.0 for _ in range(n)] for _ in range(n)] #初始值全部为-1
        self._bandwidths = [[-1.0 for _ in range(n)] for _ in range(n)] #初始值全部为-1
        self._link_delays = [[(1 << 62) for _ in range(n)] for _ in range(n)] #初始值全部为1 << 62，很大的数

    def connect(self, src: NpuID, dest: NpuID, latency: Latency, bandwidth: Bandwidth, bidirectional: bool=False) -> None:
        assert 0 <= src < self._npus_count
        assert 0 <= dest < self._npus_count
        assert src != dest
        assert latency >= 0.0
        assert bandwidth > 0.0
        assert not self._connected[src][dest]

        self._connected[src][dest] = True
        self._latencies[src][dest] = latency
        self._bandwidths[src][dest] = bandwidth
        self._links_count += 1

        #建立双向链路
        if bidirectional:
            self.connect(dest, src, latency, bandwidth, False)

    def is_connected(self, src: NpuID, dest: NpuID) -> bool:
        assert self._npus_count_set
        assert 0 <= src < self._npus_count and 0 <= dest < self._npus_count
        return self._connected[src][dest]

    def set_chunk_size(self, new_chunk_size: ChunkSize) -> None:
        assert not self._chunk_size_set and new_chunk_size > 0
        self._chunk_size = new_chunk_size
        self._chunk_size_set = True

        for src in range(self._npus_count):
            for dest in range(self._npus_count):
                if not self._connected[src][dest]:
                    continue
                link_delay = self._compute_link_delay(src, dest)
                self._link_delays[src][dest] = link_delay
                self._distinct_link_delays.add(link_delay)

    def get_distinct_link_delays(self) -> Set[Time]:
        assert self._chunk_size_set
        return set(self._distinct_link_delays)

    def _compute_link_delay(self, src: NpuID, dest: NpuID) -> Time:
        assert self._npus_count_set and self._chunk_size_set
        assert 0 <= src < self._npus_count and 0 <= dest < self._npus_count
        # latency: ns -> ms
        latency_ms = self._latencies[src][dest] / 1e6
        # bandwidth: GB/s -> bytes per ms
        bandwidth_bytes_per_ms = self._bandwidths[src][dest] * (1 << 30) / 1e3
        beta_ms_per_byte = 1.0 / bandwidth_bytes_per_ms  # ms/B
        chunk_time_ms = beta_ms_per_byte * self._chunk_size
        link_delay_ms = latency_ms + chunk_time_ms
        # 量化以减少浮点不同表示导致的“不同延迟集合”
        return round(link_delay_ms, 6)

    def get_npus_count(self) -> int:
        assert self._npus_count_set
        return self._npus_count

    def get_link_delay(self, src: NpuID, dest: NpuID) -> Time:
        assert self._npus_count_set and self._chunk_size_set
        assert 0 <= src < self._npus_count and 0 <= dest < self._npus_count
        return self._link_delays[src][dest]

    def get_links_count(self) -> int:
        return self._links_count

    def get_latency(self, src: NpuID, dest: NpuID) -> Latency:
        assert self._npus_count_set
        return self._latencies[src][dest]

    def get_bandwidth(self, src: NpuID, dest: NpuID) -> Bandwidth:
        assert self._npus_count_set
        return self._bandwidths[src][dest]

    def get_neighbors(self, node: int) -> List[int]:
        """
        返回与 node 直接相连的邻居 NPU 列表（单跳邻接）。
        """
        assert self._npus_count_set
        neighbors = []
        for dest in range(self._npus_count):
            if node == dest:
                continue
            if self.is_connected(node, dest):
                neighbors.append(dest)
        return neighbors


class Mesh2D(Topology):
    def __init__(self, width: int, height: int, latency: Topology.Latency, bandwidth: Topology.Bandwidth) -> None:
        super().__init__()
        assert width > 0 and height > 0 and latency >= 0 and bandwidth > 0
        self.width = width
        self.height = height

        self.set_npus_count(width * height)

        # width-wise
        for h in range(height):
            for w in range(width - 1):
                src = h * width + w
                dest = src + 1
                self.connect(src, dest, latency, bandwidth, True)
        # height-wise
        for w in range(width):
            for h in range(height - 1):
                src = h * width + w
                dest = src + width
                self.connect(src, dest, latency, bandwidth, True)


# ------------------------------
# Collective definitions
# - 作用：用前置/后置条件集合来描述“谁拥有某分块”“谁需要获取某分块”，合成器据此匹配链路与分块。
# - 状态：
# - precondition[src] : 源 NPU 持有的分块集合。
# - postcondition[dest] : 目的 NPU 需要的分块集合。
# - 关键方法：
# - add(chunk_id, src, dest) : 定义一个“分块从源到目的”的需求。更新 precondition 与 postcondition 。
# - get_precondition() / get_postcondition() : 返回可修改的副本（合成过程中会更新）。
# ------------------------------
class Collective:
    ChunkID = int
    ChunkSize = Topology.ChunkSize
    NpuID = Topology.NpuID
    CollectiveCondition = Dict[NpuID, Set[ChunkID]]

    def __init__(self, npus_count: int, chunk_size: ChunkSize) -> None:
        assert npus_count > 0 and chunk_size > 0
        self._npus_count = npus_count
        self._chunk_size = chunk_size

        self._chunks: Set[Collective.ChunkID] = set() #用set不重复
        # precondition[0] = {3, 4} 表示 chunk 3,4 由 NPU 0 发送
        self._precondition: Collective.CollectiveCondition = {npu: set() for npu in range(npus_count)}
        # postcondition[2] = {3} 表示 chunk 3 将被发送到 NPU 2
        self._postcondition: Collective.CollectiveCondition = {npu: set() for npu in range(npus_count)}
        self._chunks_count: int = 0

    def add(self, chunk_id: ChunkID, src: NpuID, dest: NpuID) -> None:
        assert chunk_id >= 0 and 0 <= src < self._npus_count and 0 <= dest < self._npus_count
        self._chunks.add(chunk_id)
        self._precondition[src].add(chunk_id)
        self._postcondition[dest].add(chunk_id)

    def update_chunks_count(self) -> None:
        self._chunks_count = len(self._chunks)

    def get_chunk_size(self) -> ChunkSize:
        return self._chunk_size

    def get_chunks_count(self) -> int:
        return self._chunks_count

    def get_precondition(self) -> CollectiveCondition:
        return {k: set(v) for k, v in self._precondition.items()}

    def get_postcondition(self) -> CollectiveCondition:
        return {k: set(v) for k, v in self._postcondition.items()}

#AllGather
# 初始化逻辑：每个源为所有其他目的创建一个分块需求；可通过 init_chunks_per_npu 控制每个源的分块数量。
class AllGather(Collective):
    def __init__(self, npus_count: int, chunk_size: Collective.ChunkSize=1, init_chunks_per_npu: int=1) -> None:
        super().__init__(npus_count, chunk_size)
        assert init_chunks_per_npu > 0
        chunk_id = 0
        for _ in range(init_chunks_per_npu):
            for src in range(npus_count):
                for dest in range(npus_count):
                    if src != dest:
                        self.add(chunk_id, src, dest)
                chunk_id += 1
        self.update_chunks_count()

class ReduceScatter(Collective):
    """
    切分规则：每个源持有 N 个切片（按 AllReduce 的常规做法），
    其中切片 s 的最终目标为 NPU s。最终每个目标 NPU仅保留自己索引的切片。
    """
    def __init__(self, npus_count: int, chunk_size: Collective.ChunkSize=1, segments_per_npu: int=None) -> None:
        super().__init__(npus_count, chunk_size)
        if segments_per_npu is None:
            segments_per_npu = npus_count
        assert segments_per_npu > 0

        # 记录每个分块的最终目的 NPU
        self._final_dest_for_chunk: Dict[int, int] = {}

        chunk_id = 0
        for seg in range(segments_per_npu):
            dest = seg % npus_count
            for src in range(npus_count):
                self.add(chunk_id, src, dest)
                self._final_dest_for_chunk[chunk_id] = dest
                chunk_id += 1
        self.update_chunks_count()

    def get_final_dest_for_chunk(self, chunk_id: int) -> int:
        return self._final_dest_for_chunk[chunk_id]


# ------------------------------
# Synthesis (TEN + event-driven)
# ------------------------------
# TimeExpandedNetwork（TEN，时间展开网络）
# - 作用：在当前事件时刻，判定各链路是否可用（是否能有一个“单跳传输”从某源到某目的），并在匹配成功后标记链路占用。
# - 状态：
#   - link_busy_until[src][dest] : 该链路上次传输完成时刻。
#   - link_available[src][dest] : 该链路在当前事件时刻是否可用。
# - 关键方法：
#   - update_current_time(new_time) : 推进当前时间，并刷新全部链路的可用性。
#   - backtrack_ten(dest) : 返回在当前时刻可向 dest 发送的所有源集合。
#   - mark_link_occupied(src, dest) : 标记在当前时刻完成一次传输（单跳匹配成功）。
# - 可用性判定：
#   - 在时间 t ，如果存在一个传输起始时刻 t - link_delay >= busy_until[src][dest] ，则该链路可用。
#   - 这隐含了“分块传输起始于过去某个时刻，在当前时刻完成”，符合事件驱动模型。
# 每次事件推进，刷新所有链路状态
# 可以查询某目标节点可接收哪些来源
# 使用链路后会立即标记占用
# TEN 会结合拓扑 delay 自动管理“链路何时空出来”
class TimeExpandedNetwork:
    Time = EventQueue.Time
    NpuID = Topology.NpuID

    def __init__(self, topology: Topology) -> None:
        self.topology = topology
        self.npus_count = topology.get_npus_count()
        self.current_time: TimeExpandedNetwork.Time = 0
        # 链路[src][dest]上一次用完被释放的时间
        self.link_busy_until: List[List[TimeExpandedNetwork.Time]] = [
            [0 for _ in range(self.npus_count)] for _ in range(self.npus_count)
        ]
        self.link_available: List[List[bool]] = [
            [False for _ in range(self.npus_count)] for _ in range(self.npus_count)
        ]

    def update_current_time(self, new_current_time: Time) -> None:
        assert new_current_time > self.current_time
        self.current_time = new_current_time
        self._update_link_availability()

    # 可向 dest 发送的源
    def backtrack_ten(self, dest: NpuID) -> Set[NpuID]:
        assert 0 <= dest < self.npus_count
        sources = set()
        for src in range(self.npus_count):
            if self.link_available[src][dest]:
                sources.add(src)
        return sources

    def mark_link_occupied(self, src: NpuID, dest: NpuID) -> None:
        assert 0 <= src < self.npus_count and 0 <= dest < self.npus_count and src != dest
        assert self.link_available[src][dest]
        # 写入完成时刻（用于下一次可用性判断）
        self.link_busy_until[src][dest] = self.current_time #链路 src→dst被占用
        self.link_available[src][dest] = False #要判断在哪一个时隙是可有或不可用的->支持多任务
        #记录剩余容量  

    def _update_link_availability(self) -> None:
        for src in range(self.npus_count):
            for dest in range(self.npus_count):
                if src == dest:
                    self.link_available[src][dest] = False
                    continue
                if not self.topology.is_connected(src, dest):
                    self.link_available[src][dest] = False #src-dest未连接
                    continue
                self.link_available[src][dest] = self._check_link_availability(src, dest) #判断可否传输

    def _check_link_availability(self, src: NpuID, dest: NpuID) -> bool:
        assert src != dest
        link_delay = self.topology.get_link_delay(src, dest)
        transmission_start_time = self.current_time - link_delay #起始时间 start = t - delay
        if transmission_start_time < 0:
            return False
        return transmission_start_time >= self.link_busy_until[src][dest] #链路可用的条件：start >= last_finish_time
        #只要在当前时刻 t，我们能够找到一个合法的起始时刻，使得链路在 busy_until 之后空闲，那么当前时刻就能完成这一跳。
        #在过去的某个时间点开始，在当前时刻完成

#NpuResult ：按 NPU 聚合记录出入站的链路与分块匹配信息，便于后续导出或分析。
class NpuResult:
    NpuID = Topology.NpuID
    ChunkID = Collective.ChunkID

    def __init__(self, npu: int, topology: Topology, collective: Collective) -> None:
        self.npu = npu
        self.npus_count = topology.get_npus_count()
        self.chunks_count = collective.get_chunks_count()
        self.ingress_links_info: Dict[NpuResult.NpuID, List[NpuResult.ChunkID]] = {}
        self.egress_links_info: Dict[NpuResult.NpuID, List[NpuResult.ChunkID]] = {}

        for dest in range(self.npus_count):
            if npu == dest:
                continue
            if topology.is_connected(npu, dest):
                self.egress_links_info[dest] = []
            if topology.is_connected(dest, npu):
                self.ingress_links_info[dest] = []

    def add_ingress_link_info(self, chunk: ChunkID, src: NpuID) -> None:
        self.ingress_links_info[src].append(chunk)

    def add_egress_link_info(self, chunk: ChunkID, dest: NpuID) -> None:
        self.egress_links_info[dest].append(chunk)

    def get_ingress_link_info(self, src: NpuID) -> List[ChunkID]:
        return list(self.ingress_links_info.get(src, []))

    def get_egress_link_info(self, dest: NpuID) -> List[ChunkID]:
        return list(self.egress_links_info.get(dest, []))

# SynthesisResult ：
# - collective_time : 合成完成时刻（最后一次匹配的事件时间）。
# - mark_link_chunk_match(chunk, src, dest) : 在匹配成功时记录传输。
# - get_egress_link_info / get_ingress_link_info : 查询每条链路上的分块序列。
class SynthesisResult:
    NpuID = Topology.NpuID
    ChunkID = Collective.ChunkID
    Time = EventQueue.Time

    def __init__(self, topology: Topology, collective: Collective) -> None:
        self.npus_count = topology.get_npus_count()
        self.chunks_count = collective.get_chunks_count()
        self.collective_time: SynthesisResult.Time = 0
        self.npu_results: List[NpuResult] = [
            NpuResult(npu, topology, collective) for npu in range(self.npus_count)
        ]

    def mark_link_chunk_match(self, chunk: ChunkID, src: NpuID, dest: NpuID) -> None:
        self.npu_results[src].add_egress_link_info(chunk, dest)
        self.npu_results[dest].add_ingress_link_info(chunk, src)

    def set_collective_time(self, new_collective_time: Time) -> None:
        self.collective_time = new_collective_time

    def get_collective_time(self) -> Time:
        return self.collective_time

    def get_egress_link_info(self, src: NpuID, dest: NpuID) -> List[ChunkID]:
        return self.npu_results[src].get_egress_link_info(dest)

    def get_ingress_link_info(self, src: NpuID, dest: NpuID) -> List[ChunkID]:
        return self.npu_results[dest].get_ingress_link_info(src)



class SchedulePolicy(Enum):
    DETERMINISTIC = auto()
    RANDOM = auto()
# - 作用：实现 TACOS 的“事件驱动逐跳传输”路由求解，不直接计算全局路径，而是在每个事件时刻尽可能多地匹配合法的“链路-分块”对，逐步满足 postcondition 。
# - 初始化：
# - 设置 chunk_size ，获取 distinct_link_delays ，并据此将“下一个可能完成的事件时刻”加入事件队列。
# - 拷贝 precondition/postcondition 为当前视图，允许在合成过程中更新。
# - 合成主循环：
# - 弹出最早事件时刻 → 更新 TEN 的当前时间与链路可用性。
# - 在该时刻进行尽可能多的匹配：
#   - 随机选择一个未满足的 (dest, chunk) （从 current_post 中选）。
#   - 通过 TEN 找到可用的源集合。
#   - 从中筛选出在 precondition[src] 中确实拥有该 chunk 的源。
#   - 选定一个源 → 标记链路占用 → 记录结果 → 更新条件（目的获得该块， postcondition 对应条目删去）。
# - 若 postcondition 为空则完成；否则继续调度下一批事件。
# - 终止： postcondition 全部满足，合成结束；返回 collective_time 。
class Synthesizer:
    Time = EventQueue.Time
    NpuID = Topology.NpuID
    ChunkID = Collective.ChunkID
    ChunkSize = Topology.ChunkSize
    CollectiveCondition = Dict[NpuID, Set[ChunkID]]

    def __init__(self, topology: Topology, collective: Collective, verbose: bool=False, schedule_policy=SchedulePolicy.DETERMINISTIC,random_seed=42) -> None:
        self.topology = topology
        self.collective = collective
        self.verbose = verbose
        self.schedule_policy = schedule_policy
        self.random = random.Random(random_seed)
        
        self.event_queue = EventQueue()
        self.current_time = self.event_queue.get_current_time()

        self.ten = TimeExpandedNetwork(topology)
        self.npus_count = topology.get_npus_count()
        self.chunks_count = collective.get_chunks_count()

        # topology chunk size
        chunk_size = collective.get_chunk_size()
        # set chunk size on topology only if not already set (allow multiple Synthesizer instances with same topology)
        if not getattr(topology, "_chunk_size_set", False):
            topology.set_chunk_size(chunk_size)
        else:
            # sanity check: if topology already has a chunk size, ensure it matches expected
            existing = getattr(topology, "_chunk_size", None)
            if existing is not None:
                assert existing == chunk_size, "Topology chunk size mismatch between synths"
        self.distinct_link_delays = topology.get_distinct_link_delays()

        # conditions
        self.precondition = collective.get_precondition()
        self.postcondition = collective.get_postcondition()

        self.synthesis_result = SynthesisResult(topology, collective)

        # 初始仅调度一个最小延迟事件，防止队列膨胀
        initial_delay = min(self.distinct_link_delays)
        self.event_queue.schedule(self.current_time + initial_delay)

        # RNG
        self._rng = random.Random()

    def synthesize(self) -> SynthesisResult:
        while not self.event_queue.empty():
            # advance time
            self.current_time = self.event_queue.pop()
            if self.verbose:
                print(f"[Synth] pop event: t={self.current_time} ms")
            self.ten.update_current_time(self.current_time)

            # 在当前事件时刻做尽可能多的匹配，返回是否发生过匹配
            matched_any = self._link_chunk_matching()

            if self._synthesis_completed():
                if self.verbose:
                    print(f"[Synth] completed at t={self.current_time} ms")
                break
            # 根据是否发生匹配，调度下一批事件或最小前进事件
            self._schedule_next_events(matched_any)
            if self.verbose:
                if matched_any:
                    print("[Synth] scheduled next batch (distinct link delays)")
                else:
                    print("[Synth] scheduled minimal next event (no match this time)")

        assert self._synthesis_completed()
        self.synthesis_result.set_collective_time(self.current_time)
        return self.synthesis_result

    def _schedule_next_events(self, matched_any: bool) -> None:
        base_time = self.event_queue.get_current_time()  # authoritative time
        if matched_any:
            for link_delay in self.distinct_link_delays:
                self.event_queue.schedule(base_time + link_delay)
        else:
            self.event_queue.schedule(base_time + min(self.distinct_link_delays))

    def _next_hop_toward(self, src: int, final_dest: int) -> int:
        """
        使用 BFS 计算 src 到 final_dest 的最短路径，返回下一跳邻居。
        若 src 已是 final_dest 或无路径则返回 None。
        """
        if src == final_dest:
            return None
        n = self.npus_count
        visited = [False] * n
        prev = [-1] * n
        queue: List[int] = [src]
        visited[src] = True

        while queue:
            u = queue.pop(0)
            for v in self.topology.get_neighbors(u):
                if not visited[v]:
                    visited[v] = True
                    prev[v] = u
                    if v == final_dest:
                        # 回溯下一跳
                        hop = v
                        while prev[hop] != src:
                            hop = prev[hop]
                            if hop == -1:  # 防御
                                return None
                        return hop
                    queue.append(v)
        return None

    def _mark_link_chunk_forward(self, src: int, next_hop: int, chunk: int, final_dest: int) -> None:
        """
        RS 逐跳转发（移动语义）：
        - 标记链路占用并记录结果
        - 从 src 的 precondition 移除该块，加入 next_hop 的 precondition
        - 如果 next_hop 已是最终目的，则从 postcondition[next_hop] 删除该块（若集合为空则删除键）
        """
        # 标记链路占用并记录
        if self.verbose:
            print(f"[EventTime {self.current_time} ms] RS forward: chunk {chunk}: {src} -> {next_hop} (toward {final_dest})")
        self.ten.mark_link_occupied(src, next_hop)
        self.synthesis_result.mark_link_chunk_match(chunk, src, next_hop)

        # 移动语义：src 不再持有该块，next_hop 持有该块
        # src_set = self.precondition.setdefault(src, set())
        # if chunk in src_set:
        #     src_set.remove(chunk)
        #     # 修剪空键，避免后续扫描空源
        #     if len(src_set) == 0 and src in self.precondition:
        #         del self.precondition[src]
        # self.precondition.setdefault(next_hop, set()).add(chunk)
        src_set = self.precondition.get(src)
        if src_set is not None and chunk in src_set:
            src_set.remove(chunk)
            if len(src_set) == 0:
                del self.precondition[src]
        # 只有在需要时才插入 next_hop 的集合
        self.precondition.setdefault(next_hop, set()).add(chunk)

        # 如果到达最终目的，则满足 postcondition
        if next_hop == final_dest:
            # post_set = self.postcondition.setdefault(next_hop, set())
            # if chunk in post_set:
            #     post_set.remove(chunk)
            # if len(post_set) == 0 and next_hop in self.postcondition:
            #     del self.postcondition[next_hop]
            post_set = self.postcondition.get(next_hop)
            if post_set is not None and chunk in post_set:
                post_set.remove(chunk)
                if len(post_set) == 0:
                    del self.postcondition[next_hop]

    def _link_chunk_matching(self) -> bool:
        """
        在同一事件时刻内尽可能多地做合法匹配。
        - 如果 Collective 是 ReduceScatter（提供 get_final_dest_for_chunk），则按“下一跳”逐跳转发（移动语义）；
        - 否则（如 AllGather），按 postcondition 驱动匹配。
        约束：同一事件时刻内，每条链路最多使用一次。
        返回是否至少产生过一次匹配。
        """
        used_links_this_event = set()
        matched_any = False
        is_rs = hasattr(self.collective, "get_final_dest_for_chunk")

        # 新增：每个事件时刻的匹配预算，避免当轮做太多操作导致长时间运行
        ops_budget = self.topology.get_links_count()
        ops_used = 0

        while True:
            round_matched = False

            if is_rs:
                # RS：确定性遍历，按 src 升序、chunks 升序
                # 过滤掉空集合，避免重复扫描
                pre_snapshot = [(src, sorted(list(chunks)))
                                for src, chunks in sorted(self.precondition.items())
                                if len(chunks) > 0]

                for src, chunks in pre_snapshot:
                    for chunk in chunks:
                        final_dest = self.collective.get_final_dest_for_chunk(chunk)
                        if src == final_dest:
                            post_set = self.postcondition.setdefault(final_dest, set())
                            if chunk in post_set:
                                if self.verbose:
                                    print(f"[EventTime {self.current_time} ms] RS in-place: chunk {chunk} at {src} (final)")
                                post_set.remove(chunk)
                                if len(post_set) == 0 and final_dest in self.postcondition:
                                    del self.postcondition[final_dest]
                                # 从 precondition[src] 移除并修剪空键
                                src_set = self.precondition.setdefault(src, set())
                                if chunk in src_set:
                                    src_set.remove(chunk)
                                    if len(src_set) == 0 and src in self.precondition:
                                        del self.precondition[src]
                                round_matched = True
                                matched_any = True
                                ops_used += 1
                                # 预算用尽则结束当轮
                                if ops_used >= ops_budget:
                                    break
                            continue
                        # 常规逐跳前进
                        next_hop = self._next_hop_toward(src, final_dest)
                        if next_hop is None:
                            if self.verbose:
                                print(f"[Synth] RS skip: no path from {src} to {final_dest} for chunk {chunk}")
                            continue

                        if (src, next_hop) in used_links_this_event:
                            continue
                        if not self.ten.link_available[src][next_hop]:
                            continue

                        # 移动语义转发，并修剪空键
                        self._mark_link_chunk_forward(src, next_hop, chunk, final_dest)
                        used_links_this_event.add((src, next_hop))
                        round_matched = True
                        matched_any = True
                        ops_used += 1
                        if ops_used >= ops_budget:
                            break
                    if ops_used >= ops_budget:
                        break

            else:
                # 非 RS：确定性遍历，按 dest 升序、chunks 升序
                snapshot = [(dest, sorted(list(chunks)))
                            for dest, chunks in sorted(self.postcondition.items())
                            if len(chunks) > 0]
                if not snapshot:
                    break
                for dest, chunks in snapshot:
                    for chunk in chunks:
                        source_npus = self.ten.backtrack_ten(dest)
                        candidate_sources = self._check_candidate_source_npus(chunk, self.precondition, source_npus)
                        if not candidate_sources:
                            continue
                        available_sources = {s for s in candidate_sources if (s, dest) not in used_links_this_event}
                        if not available_sources:
                            continue
                        # 确定性贪心：选最小 src
                        src = self._select_source_npu(available_sources)
                        if self.verbose:
                            print(f"[EventTime {self.current_time} ms] AG hop: chunk {chunk}: {src} -> {dest}")
                        self.ten.mark_link_occupied(src, dest)
                        self.synthesis_result.mark_link_chunk_match(chunk, src, dest)
                        # update conditions
                        self.precondition.setdefault(dest, set()).add(chunk)
                        self.postcondition.setdefault(dest, set()).discard(chunk)
                        if len(self.postcondition.get(dest, set())) == 0 and dest in self.postcondition:
                            del self.postcondition[dest]
                        used_links_this_event.add((src, dest))
                        round_matched = True
                        matched_any = True
                        ops_used += 1
                        if ops_used >= ops_budget:
                            break
                    if ops_used >= ops_budget:
                        break

            if not round_matched:
                break

        return matched_any

    def _select_postcondition(self, current_post: CollectiveCondition) -> Tuple[NpuID, ChunkID]:
        # assert len(current_post) > 0
        # # 确定性贪心：选最小 dest 和最小 chunk
        # dest = min(current_post.keys())
        # chunk = min(current_post[dest])
        # current_post[dest].remove(chunk)
        # if len(current_post[dest]) == 0:
        #     del current_post[dest]
        # return dest, chunk
        if self.schedule_policy == SchedulePolicy.RANDOM:
            return self._select_postcondition_random(postcondition)
        else:
            return self._select_postcondition_deterministic(postcondition)

    def _select_postcondition_random(self, postcondition):
        assert postcondition

        # 随机选 dest
        dest = self.random.choice(list(postcondition.keys()))
        chunks = postcondition[dest]
        # 随机选 chunk
        chunk = self.random.choice(list(chunks))

        # 状态更新
        chunks.remove(chunk)
        if not chunks:
            del postcondition[dest]

        return dest, chunk

    def _select_postcondition_deterministic(self, postcondition):
        assert postcondition

        dest = min(postcondition.keys())
        chunks = postcondition[dest]

        chunk = min(chunks)

        chunks.remove(chunk)
        if not chunks:
            del postcondition[dest]

        return dest, chunk

    def _select_source_npu(self, candidate_sources: Set[NpuID]) -> NpuID:
        # 确定性贪心：选最小 src
        # return min(candidate_sources)
        if self.schedule_policy == SchedulePolicy.RANDOM:
            return self._select_source_npu_random(candidate_sources)
        else:
            return self._select_source_npu_deterministic(candidate_sources)

    def _select_source_npu_random(self, candidate_sources):
        assert candidate_sources
        if len(candidate_sources) == 1:
            return next(iter(candidate_sources))
        return self.random.choice(list(candidate_sources))

    def _select_source_npu_deterministic(self, candidate_sources):
        assert candidate_sources
        return min(candidate_sources)


    def _check_candidate_source_npus(self, chunk, precondition, source_npus):
        """Return subset of source_npus that actually hold the chunk according to precondition."""
        return {s for s in source_npus if chunk in precondition.get(s, set())}


    def _mark_link_chunk_match(self, src: NpuID, dest: NpuID, chunk: ChunkID) -> None:
        if self.verbose:
            print(f"[EventTime {self.current_time} ms] Chunk {chunk}: {src} -> {dest}")
        self.ten.mark_link_occupied(src, dest)
        self.synthesis_result.mark_link_chunk_match(chunk, src, dest)
        # update conditions
        self.precondition.setdefault(dest, set()).add(chunk)
        self.postcondition.setdefault(dest, set()).discard(chunk)
        if len(self.postcondition.get(dest, set())) == 0 and dest in self.postcondition:
            del self.postcondition[dest]

    def _synthesis_completed(self) -> bool:
        # prune any empty sets left in postcondition (some code paths may have left empty entries)
        keys_to_delete = [k for k,v in list(self.postcondition.items()) if len(v) == 0]
        for k in keys_to_delete:
            del self.postcondition[k]
        return len(self.postcondition) == 0



class AllReduceOutput:
    def __init__(self, rs_time_ms: float, ag_time_ms: float, total_time_ms: float, reduced_segments: List[int], final_per_npu: List[List[int]]) -> None:
        self.rs_time_ms = rs_time_ms
        self.ag_time_ms = ag_time_ms
        self.total_time_ms = total_time_ms
        self.reduced_segments = reduced_segments
        self.final_per_npu = final_per_npu

# AllReduce orchestrator (RS + AG)
# - 作用：将 AllReduce 拆分为两个通信阶段并完成规约：
# - 阶段 1：Reduce-Scatter（RS）路由合成。每个切片 seg 的数据从所有源发到 dest = seg ，通信完成后在目的 NPU上执行规约操作（默认 sum ）。
# - 阶段 2：AllGather（AG）路由合成。每个 NPU 作为源只持有一个“已规约好的切片”，将其分发给其它所有 NPU。
# - 输出：
# - rs_time_ms / ag_time_ms / total_time_ms : 两阶段及总时间（ms）。
# - reduced_segments : 按目标索引排列的规约结果（长度为 N）。
# - final_per_npu : AllGather 完成后每个 NPU 持有全部规约片段的拷贝。
# - 规约函数：
# - 参数 reduce_op 可自定义（默认 sum ）。在 RS 阶段的目的 NPU上完成规约；示例中是标量求和。
class AllReduceOrchestrator:
    def __init__(self, topology: Topology, chunk_size: int, verbose: bool=False, schedule_policy: SchedulePolicy=SchedulePolicy.DETERMINISTIC,random_seed=42) -> None:
        self.topology = topology
        self.chunk_size = chunk_size
        self.verbose = verbose
        self.schedule_policy = schedule_policy
        self.random_seed = random_seed

    def run(self, payloads: List[List[int]], reduce_op: Callable[[List[int]], int]=sum) -> AllReduceOutput:
        npus_count = self.topology.get_npus_count()

        assert len(payloads) == npus_count
        for row in payloads:
            assert len(row) == npus_count

        if self.verbose:
            print("[Orchestrator] RS phase begin")

        rs_collective = ReduceScatter(npus_count, self.chunk_size, segments_per_npu=npus_count)
        rs_synth = Synthesizer(self.topology, rs_collective, verbose=self.verbose,schedule_policy=SchedulePolicy.DETERMINISTIC,random_seed=42)
        rs_result = rs_synth.synthesize()
        rs_time_ms = rs_result.get_collective_time()

        if self.verbose:
            print(f"[Orchestrator] RS phase end at t={rs_time_ms} ms")

        reduced_segments = [0 for _ in range(npus_count)]
        for seg in range(npus_count):
            values = [payloads[src][seg] for src in range(npus_count)]
            reduced_segments[seg] = reduce_op(values)

        if self.verbose:
            print("[Orchestrator] AG phase begin")

        ag_collective = AllGather(npus_count, self.chunk_size, init_chunks_per_npu=1)
        ag_synth = Synthesizer(self.topology, ag_collective, verbose=self.verbose,schedule_policy=SchedulePolicy.DETERMINISTIC,random_seed=42)
        ag_result = ag_synth.synthesize()
        ag_time_ms = ag_result.get_collective_time()

        if self.verbose:
            print(f"[Orchestrator] AG phase end at t={ag_time_ms} ms")

        # 汇总：AG 完成后，所有 NPU 都拥有全部规约切片
        final_per_npu = [list(reduced_segments) for _ in range(npus_count)]
        total_time_ms = rs_time_ms + ag_time_ms

        return AllReduceOutput(rs_time_ms, ag_time_ms, total_time_ms, reduced_segments, final_per_npu)


# ------------------------------
# Test case
# ------------------------------
def allreduce_on_2x2_mesh() -> None:
    print("[AllReduce Test on 2x2 Mesh]")
    width = 2
    height = 2
    latency_ns = 100.0
    bandwidth_gbps = 10.0
    chunk_size = 4096  # B

    topology = Mesh2D(width, height, latency_ns, bandwidth_gbps)
    npus_count = topology.get_npus_count()
    print(f"- NPUs: {npus_count}, Links: {topology.get_links_count()}")

    # 构造 payloads[src][segment]，segment 对应目标 NPU
    payloads = [
        [1, 2, 3, 4],      # src 0 的 4 个切片
        [10, 20, 30, 40],  # src 1 的 4 个切片
        [5, 6, 7, 8],      # src 2 的 4 个切片
        [9, 9, 9, 9],      # src 3 的 4 个切片
    ]
    print("- Payloads per src (segments):")
    for i, row in enumerate(payloads):
        print(f"  src {i}: {row}")

    orchestrator = AllReduceOrchestrator(topology, chunk_size, verbose=True)
    out = orchestrator.run(payloads, reduce_op=sum)

    print("\n[Results]")
    print(f"- RS time: {out.rs_time_ms} ms")
    print(f"- AG time: {out.ag_time_ms} ms")
    print(f"- Total time: {out.total_time_ms} ms")

    print(f"- Reduced segments (dest-indexed): {out.reduced_segments}")
    print("- Final per NPU after AllGather:")
    for npu_id, data in enumerate(out.final_per_npu):
        print(f"  NPU {npu_id}: {data}")

    # 验证：每个 segment 的规约值为所有源对应切片的和
    expected = [sum([payloads[src][seg] for src in range(npus_count)]) for seg in range(npus_count)]
    assert out.reduced_segments == expected, "Reduced segments mismatch!"
    for row in out.final_per_npu:
        assert row == expected, "AllGather distribution mismatch!"
    print("\nAll checks passed.")

def allreduce_on_8node_L_mesh():
    print("\n[Test] AllReduce on 8-node L-shaped Mesh")

    # 构建 3x3 mesh，然后去掉一个节点
    width = 3
    height = 3
    #latency_ns = 80.0
    latency_ns = 1000000
    bandwidth_gbps = 20.0
    chunk_size = 4096

    # 构造初始 full mesh（9 节点）
    full_topo = Mesh2D(width, height, latency_ns, bandwidth_gbps)

    # 想要保留的节点（删除右下角节点 8 ）
    keep_nodes = {0,1,2,3,4,5,6,7}

    # 构造新的拓扑对象，包含 8 节点
    topo = Topology()
    topo.set_npus_count(8)

    # 根据 full mesh 的邻接情况重新映射链路
    # 原满拓扑是 0~8，现在我们只选择 0~7 的节点及它们之间的边
    for src in keep_nodes:
        for dest in keep_nodes:
            if src != dest and full_topo.is_connected(src, dest):
                topo.connect(
                    src, dest,
                    full_topo.get_latency(src, dest),
                    full_topo.get_bandwidth(src, dest),
                    bidirectional=False  # full_topo 已经是双向，我们逐条补上即可
                )

    print(f"- Topology Nodes = {topo.get_npus_count()}, Links = {topo.get_links_count()}")

    # 构造 payload：每个源有8个 segment（对应8个目的）
    npus = topo.get_npus_count()
    payloads = []
    for src in range(npus):
        row = [(src+1) * (seg+1) for seg in range(npus)]
        payloads.append(row)
    print("- Payloads per NPU (segments):")
    for i, row in enumerate(payloads):
        print(f"  src {i}: {row}")

    for policy in [SchedulePolicy.DETERMINISTIC, SchedulePolicy.RANDOM]:
        orch = AllReduceOrchestrator(
            topo,
            chunk_size,
            schedule_policy=policy,
            verbose=True,
            random_seed=42
        )
        out = orch.run(payloads)
        print(f"\n{orch.schedule_policy}[Results]")
        print(f"- RS time: {out.rs_time_ms} ms")
        print(f"- AG time: {out.ag_time_ms} ms")
        print(f"- Total time: {out.total_time_ms} ms")
        print(f"- Reduced segments: {out.reduced_segments}")

        print("- Final per NPU after AllGather:")
        for nid, data in enumerate(out.final_per_npu):
            print(f"  NPU {nid}: {data}")

        # 正确性验证：reduced_segments[seg] = sum(payloads[src][seg])
        expected = [sum(payloads[src][seg] for src in range(npus)) for seg in range(npus)]
        assert out.reduced_segments == expected, "Reduced result mismatch!"
        for row in out.final_per_npu:
            assert row == expected, "AllGather mismatch!"

        print("\nAll checks passed for 8-node test.")
    # orchestrator = AllReduceOrchestrator(topo, chunk_size, verbose=True)
    # out = orchestrator.run(payloads)

    # print("\n[Results]")
    # print(f"- RS time: {out.rs_time_ms} ms")
    # print(f"- AG time: {out.ag_time_ms} ms")
    # print(f"- Total time: {out.total_time_ms} ms")
    # print(f"- Reduced segments: {out.reduced_segments}")

    # print("- Final per NPU after AllGather:")
    # for nid, data in enumerate(out.final_per_npu):
    #     print(f"  NPU {nid}: {data}")

    # # 正确性验证：reduced_segments[seg] = sum(payloads[src][seg])
    # expected = [sum(payloads[src][seg] for src in range(npus)) for seg in range(npus)]
    # assert out.reduced_segments == expected, "Reduced result mismatch!"
    # for row in out.final_per_npu:
    #     assert row == expected, "AllGather mismatch!"

    # print("\nAll checks passed for 8-node test.")

def allreduce_on_4x2_mesh() -> None:
    print("[AllReduce Test on 4x2 Mesh]")
    width = 4
    height = 2
    latency_ns = 100.0
    bandwidth_gbps = 10.0
    chunk_size = 4096  # B

    topology = Mesh2D(width, height, latency_ns, bandwidth_gbps)
    npus_count = topology.get_npus_count()
    print(f"- NPUs: {npus_count}, Links: {topology.get_links_count()}")

    # 为 8 个源各自构造 8 个切片（目标索引 0..7）
    payloads = []
    for src in range(npus_count):
        row = [(src + 1) * (seg + 1) for seg in range(npus_count)]
        payloads.append(row)

    print("- Payloads per src (segments):")
    for i, row in enumerate(payloads):
        print(f"  src {i}: {row}")

    orchestrator = AllReduceOrchestrator(topology, chunk_size, verbose=True)
    out = orchestrator.run(payloads, reduce_op=sum)

    print("\n[Results 4x2]")
    print(f"- RS time: {out.rs_time_ms} ms")
    print(f"- AG time: {out.ag_time_ms} ms")
    print(f"- Total time: {out.total_time_ms} ms")

    print(f"- Reduced segments (dest-indexed): {out.reduced_segments}")
    print("- Final per NPU after AllGather:")
    for npu_id, data in enumerate(out.final_per_npu):
        print(f"  NPU {npu_id}: {data}")

    # 结果校验
    expected = [sum([payloads[src][seg] for src in range(npus_count)]) for seg in range(npus_count)]
    assert out.reduced_segments == expected, "Reduced segments mismatch!"
    for row in out.final_per_npu:
        assert row == expected, "AllGather distribution mismatch!"
    print("\nAll checks passed for 4x2.")

def allreduce_on_4x4_mesh() -> None:
    print("[AllReduce Test on 4x4 Mesh]")
    width = 4
    height = 4
    latency_ns = 100.0
    bandwidth_gbps = 10.0
    chunk_size = 4096  # B

    topology = Mesh2D(width, height, latency_ns, bandwidth_gbps)
    npus_count = topology.get_npus_count()
    print(f"- NPUs: {npus_count}, Links: {topology.get_links_count()}")

    # 为 16 个源各自构造 16 个切片（目标索引 0..15）
    payloads = []
    for src in range(npus_count):
        row = [(src + 1) * (seg + 1) for seg in range(npus_count)]
        payloads.append(row)

    print("- Payloads per src (segments):")
    for i, row in enumerate(payloads):
        print(f"  src {i}: {row}")

    orchestrator = AllReduceOrchestrator(topology, chunk_size, verbose=True)
    out = orchestrator.run(payloads, reduce_op=sum)

    print("\n[Results 4x4]")
    print(f"- RS time: {out.rs_time_ms } ms")
    print(f"- AG time: {out.ag_time_ms } ms")
    print(f"- Total time: {out.total_time_ms } ms")

    print(f"- Reduced segments (dest-indexed): {out.reduced_segments}")
    print("- Final per NPU after AllGather:")
    for npu_id, data in enumerate(out.final_per_npu):
        print(f"  NPU {npu_id}: {data}")

    # 结果校验
    expected = [sum([payloads[src][seg] for src in range(npus_count)]) for seg in range(npus_count)]
    assert out.reduced_segments == expected, "Reduced segments mismatch!"
    for row in out.final_per_npu:
        assert row == expected, "AllGather distribution mismatch!"
    print("\nAll checks passed for 4x4.")

if __name__ == "__main__":
    #allreduce_on_2x2_mesh()
    allreduce_on_8node_L_mesh()
    #allreduce_on_4x2_mesh()
    #allreduce_on_4x4_mesh()