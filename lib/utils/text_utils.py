import json


def build_local_adjacency_text(selected_parts, adjacency_dict):
    local_adj = {}
    selected_set = set(selected_parts)

    for part_name in selected_parts:
        neighbors = adjacency_dict.get(part_name, [])
        local_neighbors = [n for n in neighbors if n in selected_set]
        local_adj[part_name] = local_neighbors

    return json.dumps(local_adj, ensure_ascii=False)