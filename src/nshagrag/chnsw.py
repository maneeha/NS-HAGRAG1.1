from typing import List, Dict
import heapq

import numpy as np
import networkx as nx
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.neighbors import NearestNeighbors


class ArchRAGCHNSW:

    def __init__(self, embedding_dim: int = 384, M: int = 16, ef_construction: int = 200):
        self.embedding_dim = embedding_dim
        self.M = M
        self.ef_construction = ef_construction
        self.layers = []
        self.node_embeddings = {}
        self.inter_layer_links = {}
        self.node_data = {}
        self.nn_index = None

    def add_node(self, node_id: str, embedding: np.ndarray, layer: int, node_data: dict = None):
        while len(self.layers) <= layer:
            self.layers.append(nx.Graph())

        self.layers[layer].add_node(node_id)
        self.node_embeddings[node_id] = embedding
        if node_data:
            self.node_data[node_id] = node_data

    def distance(self, a: np.ndarray, b: np.ndarray) -> float:
        return 1 - cosine_similarity([a], [b])[0][0]

    def build_intra_layer_links(self):
        for layer_idx, layer_graph in enumerate(self.layers):
            nodes = list(layer_graph.nodes())
            if len(nodes) <= 1:
                continue

            embeddings = np.array([self.node_embeddings[n] for n in nodes])
            nn = NearestNeighbors(n_neighbors=min(self.M, len(nodes)), metric="cosine")
            nn.fit(embeddings)

            distances, indices = nn.kneighbors(embeddings)
            for i, node_id in enumerate(nodes):
                for j, dist in zip(indices[i], distances[i]):
                    if j != i:
                        neighbor_id = nodes[j]
                        layer_graph.add_edge(node_id, neighbor_id, weight=dist, similarity=1-dist)

    def build_inter_layer_links(self):
        for layer_idx in range(1, len(self.layers)):
            higher_layer_nodes = list(self.layers[layer_idx].nodes())
            lower_layer_nodes = list(self.layers[layer_idx-1].nodes())

            if not higher_layer_nodes or not lower_layer_nodes:
                continue

            lower_embeddings = np.array([self.node_embeddings[n] for n in lower_layer_nodes])
            nn = NearestNeighbors(n_neighbors=1, metric="cosine")
            nn.fit(lower_embeddings)

            for node_id in higher_layer_nodes:
                if node_id not in self.node_embeddings:
                    continue

                node_emb = self.node_embeddings[node_id]
                distances, indices = nn.kneighbors([node_emb])
                nearest = lower_layer_nodes[indices[0][0]]
                self.inter_layer_links[node_id] = nearest

    def search_layer(self, layer_idx: int, query_embedding: np.ndarray,
                    entry_point: str, k: int = 1) -> List[str]:
        if layer_idx >= len(self.layers) or not self.layers[layer_idx].nodes():
            return []

        if entry_point not in self.node_embeddings:
            return []

        layer = self.layers[layer_idx]
        visited = set([entry_point])
        candidates = [(self.distance(query_embedding, self.node_embeddings[entry_point]), entry_point)]
        results = [(self.distance(query_embedding, self.node_embeddings[entry_point]), entry_point)]

        while candidates:
            current_dist, current = heapq.heappop(candidates)

            if results and current_dist > max(results, key=lambda x: x[0])[0]:
                break

            for neighbor in layer.neighbors(current):
                if neighbor not in visited and neighbor in self.node_embeddings:
                    visited.add(neighbor)
                    dist = self.distance(query_embedding, self.node_embeddings[neighbor])
                    edge_data = layer.get_edge_data(current, neighbor)
                    weight = edge_data.get("weight", 1.0)

                    adjusted_dist = dist * weight
                    if len(results) < k or adjusted_dist < max(results, key=lambda x: x[0])[0]:
                        heapq.heappush(candidates, (adjusted_dist, neighbor))
                        heapq.heappush(results, (adjusted_dist, neighbor))

                        if len(results) > k:
                            results.remove(max(results, key=lambda x: x[0]))

        return [node_id for _, node_id in sorted(results, key=lambda x: x[0])[:k]]

    def hierarchical_search(self, query_embedding: np.ndarray, k: int = 3) -> Dict[int, List[str]]:
        if not self.layers or all(not layer.nodes() for layer in self.layers):
            return {}

        results = {}
        top_layer = len(self.layers) - 1
        while top_layer >= 0 and not self.layers[top_layer].nodes():
            top_layer -= 1

        if top_layer < 0:
            return {}

        entry_point = list(self.layers[top_layer].nodes())[0]

        for layer_idx in range(top_layer, -1, -1):
            if not self.layers[layer_idx].nodes():
                continue

            layer_results = self.search_layer(layer_idx, query_embedding, entry_point, k)
            results[layer_idx] = layer_results

            if layer_results and layer_idx > 0:
                best_node = layer_results[0]
                entry_point = self.inter_layer_links.get(best_node,
                    list(self.layers[layer_idx - 1].nodes())[0] if self.layers[layer_idx - 1].nodes() else entry_point)

        return results

