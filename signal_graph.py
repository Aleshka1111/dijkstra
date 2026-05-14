import heapq
import json
from NodeAndEdge import Node, Edge


class SignalSystem:
    def __init__(self):
        self.nodes = {}
        self.graph = {}
        self.system_info = {}
        self.states = {}

    def add_node(self, node_id, scatter_coeff, sensor, threshold):
        if node_id not in self.nodes:
            self.nodes[node_id] = Node(node_id, scatter_coeff, sensor, threshold)
            self.graph[node_id] = []

    def add_edge(self, from_node, to_node, length_m, material, attenuation, noise_coeff, directed):
        edge = Edge(from_node, to_node, length_m, material, attenuation, noise_coeff, directed)
        self.graph[from_node].append(edge)

        if not directed:
            self.graph[to_node].append(edge)

    def build_from_json(self, path: str):
        with open(path, "r", encoding="utf-8") as file:
            data = json.load(file)

        for item in data["vertices"]:
            self.add_node(
                item["id"],
                item["scatter_coeff"],
                item["sensor"],
                item["threshold"]
            )

        for item in data["edges"]:
            self.add_edge(
                item["u"],
                item["v"],
                item["length_m"],
                item["material"],
                item["attenuation"],
                item["noise_coeff"],
                item["directed"]
            )

        system_keys = ["start", "R_ms", "initial_energy", "alpha", "beta", "gamma", "materials"]
        self.system_info = {k: data[k] for k in system_keys}

    def calc_cost(self, time_ms: float, noise: float, energy: float) -> float:
        alpha = self.system_info["alpha"]
        beta = self.system_info["beta"]
        gamma = self.system_info["gamma"]
        return gamma * time_ms + alpha * noise + beta * (1 / energy)

    def dijkstra(self):
        start = self.system_info["start"]
        R_ms = self.system_info["R_ms"]
        initial_energy = self.system_info["initial_energy"]
        materials = self.system_info["materials"]

        self.states = {}
        for node_id in self.nodes:
            self.states[node_id] = {
                "time": float("inf"),
                "energy": 0.0,
                "noise": float("inf"),
                "cost": float("inf"),
                "parent": None
            }

        start_cost = self.calc_cost(0.0, 0.0, initial_energy)
        self.states[start] = {
            "time": 0.0,
            "energy": initial_energy,
            "noise": 0.0,
            "cost": start_cost,
            "parent": None
        }

        heap = [(start_cost, start)]

        while heap:
            cur_cost, cur_id = heapq.heappop(heap)

            if cur_cost > self.states[cur_id]["cost"]:
                continue

            cur_state = self.states[cur_id]

            for edge in self.graph[cur_id]:
                next_id = edge.other(cur_id)
                if next_id is None:
                    continue

                new_time = cur_state["time"] + edge.travel_time_ms(materials)
                if new_time > R_ms:
                    continue

                energy_after_edge = edge.propagate_energy(cur_state["energy"])
                new_energy = energy_after_edge * (1 - self.nodes[next_id].scatter_coeff)
                if new_energy <= 0:
                    continue

                new_noise = edge.propagate_noise(cur_state["noise"])
                new_cost = self.calc_cost(new_time, new_noise, new_energy)

                if new_cost < self.states[next_id]["cost"]:
                    self.states[next_id] = {
                        "time": new_time,
                        "energy": new_energy,
                        "noise": new_noise,
                        "cost": new_cost,
                        "parent": cur_id
                    }
                    heapq.heappush(heap, (new_cost, next_id))

        return self.states

    def restore_path(self, node_id: str):
        if not self.states or self.states[node_id]["cost"] == float("inf"):
            return []

        path = []
        current = node_id

        while current is not None:
            path.append(current)
            current = self.states[current]["parent"]

        return path[::-1]

    def reachable_sensors(self):
        sensors = {}
        R_ms = self.system_info["R_ms"]

        for node_id, node in self.nodes.items():
            state = self.states[node_id]

            if (
                node.sensor
                and state["time"] <= R_ms
                and state["energy"] >= node.threshold
            ):
                sensors[node_id] = {
                    "time": state["time"],
                    "energy": state["energy"],
                    "noise": state["noise"],
                    "cost": state["cost"],
                    "path": self.restore_path(node_id)
                }

        return sensors

    def save_results(self, path: str = "result.txt"):
        if not self.states:
            self.dijkstra()

        sensors = self.reachable_sensors()

        with open(path, "w", encoding="utf-8") as file:
            file.write(f"R = {self.system_info['R_ms']} ms\n")
            file.write("Достижимые датчики:\n\n")

            if not sensors:
                file.write("Нет достижимых датчиков\n")
                return

            for node_id in sorted(sensors):
                data = sensors[node_id]
                file.write(f"{node_id}:\n")
                file.write(f"  time = {data['time']:.2f} ms\n")
                file.write(f"  energy = {data['energy']:.2f}\n")
                file.write(f"  noise = {data['noise']:.2f}\n")
                file.write(f"  cost = {data['cost']:.2f}\n")
                file.write(f"  path = {' -> '.join(data['path'])}\n\n")



g = SignalSystem()
g.build_from_json("data.json")
g.dijkstra()
g.save_results("result.txt")

