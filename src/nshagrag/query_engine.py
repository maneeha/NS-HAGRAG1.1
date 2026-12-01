import json
import logging
import re
from typing import Any, Dict, List

FILTER_SYSTEM = (
    "Analyze the relevance of the provided information for the query. "
    "Respond with ONLY a valid JSON object in this exact format:\n"
    '{"relevance_score": 7.5, "analysis": "brief analysis text", "relevant_content": "most relevant parts"}\n'
    "relevance_score must be a number from 0-10. Do not include any text before or after the JSON."
)
ORIGINAL_FILTER_ERROR = "Missing some input keys: {'\"relevance_score\"'}"

ANSWER_SYSTEM = (
    "Answer the query based on the provided context. "
    "Cite specific entities or relationships when relevant. "
    "If the context is insufficient, acknowledge the limitations and provide a general answer."
)


class QueryEngine:
    def __init__(self, graph_store, llm, relevance_threshold: float = 0.3,
                 filter_mode: str = "original"):
        self.graph_store = graph_store
        self.llm = llm
        self.embedding_model = graph_store.embedding_model
        self.relevance_threshold = relevance_threshold
        assert filter_mode in ("original", "llm")
        self.filter_mode = filter_mode

    def retrieve_hierarchical_info(self, query: str, k: int = 3) -> Dict[int, List[Dict]]:
        query_embedding = self.embedding_model.encode(query)
        search_results = self.graph_store.chnsw_index.hierarchical_search(query_embedding, k)
        hierarchical_info = {}
        for layer, node_ids in search_results.items():
            layer_info = []
            for node_id in node_ids:
                if node_id in self.graph_store.chnsw_index.node_data:
                    node_data = self.graph_store.chnsw_index.node_data[node_id]
                    if node_data.get("type") == "entity":
                        layer_info.append({"id": node_id, "type": "entity",
                                           "content": self._get_entity_details(node_id),
                                           "layer": layer})
                    else:
                        layer_info.append({"id": node_id, "type": "community",
                                           "content": node_data, "layer": layer})
            hierarchical_info[layer] = layer_info
        return hierarchical_info

    def _get_entity_details(self, entity_name: str) -> Dict:
        with self.graph_store.session() as session:
            record = session.run(
                """
                MATCH (e:Entity {name: $name})
                OPTIONAL MATCH (e)-[r:RELATION]-(connected)
                RETURN e.name, e.type, e.description, e.attributes,
                       collect({relation: r.type, connected_entity: connected.name,
                               relation_desc: r.description}) as relationships
                """,
                name=entity_name,
            ).single()
            if record:
                return {
                    "name": record["e.name"],
                    "type": record["e.type"] or "Unknown",
                    "description": record["e.description"] or "No description",
                    "attributes": json.loads(record["e.attributes"] or "{}"),
                    "relationships": record["relationships"],
                }
            return {}

    def adaptive_filter_information(self, query: str, hierarchical_info: Dict[int, List[Dict]]) -> List[Dict]:
        analysis_reports = []
        max_layer = max(hierarchical_info.keys(), default=0)
        for layer, layer_info in sorted(hierarchical_info.items(), reverse=True):
            if not layer_info:
                continue
            layer_text = self._format_layer_info(layer_info)
            layer_weight = 1.0 + (layer / max_layer) * 0.5 if max_layer > 0 else 1.0
            if self.filter_mode == "original":
                analysis_reports.append({
                    "relevance_score": 3.0 * layer_weight,
                    "analysis": f"Processing fallback due to error: {ORIGINAL_FILTER_ERROR[:100]}",
                    "relevant_content": layer_text[:500] + "..." if len(layer_text) > 500 else layer_text,
                    "layer": layer,
                    "original_info": layer_info,
                })
                continue
            analysis_reports.append(self._llm_filter(query, layer, layer_info, layer_text, layer_weight))
        analysis_reports = [r for r in analysis_reports
                            if r.get("relevance_score", 0) >= self.relevance_threshold * 10]
        analysis_reports.sort(key=lambda x: x.get("relevance_score", 0), reverse=True)
        return analysis_reports

    def _llm_filter(self, query, layer, layer_info, layer_text, layer_weight):
        try:
            response_text = self.llm.chat(FILTER_SYSTEM, f"Query: {query}\n\nRetrieved Information:\n{layer_text}").strip()
            report = None
            for match in re.findall(r'\{[^{}]*(?:\{[^{}]*\}[^{}]*)*\}', response_text, re.DOTALL):
                try:
                    cand = json.loads(match)
                    if isinstance(cand, dict) and "relevance_score" in cand:
                        report = cand
                        break
                except json.JSONDecodeError:
                    continue
            if not report:
                m = re.search(r'"relevance_score":\s*(\d+\.?\d*)', response_text)
                report = {"relevance_score": float(m.group(1)) if m else 5.0,
                          "analysis": "Auto-generated analysis due to parsing issues",
                          "relevant_content": layer_text[:500] + "..." if len(layer_text) > 500 else layer_text}
            report["relevance_score"] = min(float(report.get("relevance_score", 5.0)) * layer_weight, 10)
            report["analysis"] = str(report.get("analysis", "No analysis available"))
            report["relevant_content"] = str(report.get("relevant_content", layer_text))
            report["layer"] = layer
            report["original_info"] = layer_info
            return report
        except Exception as e:
            return {"relevance_score": 3.0 * layer_weight,
                    "analysis": f"Processing fallback due to error: {str(e)[:100]}",
                    "relevant_content": layer_text[:500] + "..." if len(layer_text) > 500 else layer_text,
                    "layer": layer, "original_info": layer_info}

    def _format_layer_info(self, layer_info: List[Dict]) -> str:
        parts = []
        for item in layer_info:
            content = item["content"]
            if item["type"] == "entity":
                parts.append(
                    f"Entity: {content.get('name', 'Unknown')}\n"
                    f"Type: {content.get('type', 'Unknown')}\n"
                    f"Description: {content.get('description', 'No description')}\n"
                    f"Attributes: {json.dumps(content.get('attributes', {}))}\n"
                    f"Relationships: {json.dumps(content.get('relationships', []))}\n")
            elif item["type"] == "community":
                parts.append(
                    f"Community {content.get('id', 'Unknown')} (Layer {content.get('layer', 'Unknown')}):\n"
                    f"Summary: {content.get('summary', 'No summary')}\n"
                    f"Size: {content.get('size', 0)} members\n"
                    f"Members: {', '.join(content.get('members', []))}\n")
        return "\n---\n".join(parts)

    def generate_response(self, query: str, filtered_info: List[Dict]) -> str:
        if not filtered_info:
            return "I couldn't find relevant information to answer your query."
        context = "\n\n".join(r.get("relevant_content", "") for r in filtered_info)
        try:
            return self.llm.chat(ANSWER_SYSTEM, f"Question: {query}\n\nContext:\n{context}").strip()
        except Exception as e:
            logging.error(f"Error generating response: {e}")
            return f"Error generating response: {e}"

    def query(self, query: str, k: int = 3) -> Dict[str, Any]:
        hierarchical_info = self.retrieve_hierarchical_info(query, k)
        filtered_info = self.adaptive_filter_information(query, hierarchical_info)
        response = self.generate_response(query, filtered_info)
        return {"query": query, "response": response, "hierarchical_info": hierarchical_info,
                "filtered_info": filtered_info, "layers_searched": list(hierarchical_info.keys())}
