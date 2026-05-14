from math import exp


class Node:
    def __init__(self, id, scatter_coeff: float, sensor: bool, threshold: float):
        self.id = id
        self.scatter_coeff = scatter_coeff
        self.sensor = sensor
        self.threshold = threshold


class Edge:
    def __init__(self, from_node, to_node, length_m, material, attenuation, noise_coeff, directed):
        self.from_node = from_node
        self.to_node = to_node
        self.length_m = length_m
        self.material = material
        self.attenuation = attenuation
        self.noise_coeff = noise_coeff
        self.directed = directed

    def travel_time_ms(self, material_speeds: dict[str, float]) -> float:
        return self.length_m / material_speeds[self.material] * 1000

    def other(self, node_id):
        if node_id == self.from_node:
            return self.to_node
        if not self.directed and node_id == self.to_node:
            return self.from_node
        return None

    def propagate_energy(self, E_in: float) -> float:
        return E_in * exp(-self.attenuation * self.length_m)

    def propagate_noise(self, noise_in: float) -> float:
        return noise_in + self.noise_coeff