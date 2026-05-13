import numpy as np


def refine_vertex_contact_across_adjacent_parts(
    vertex_contact,
    pred_data,
    part_wise_grid,
    hand_part_adjacency,
    vertex_neighbors,
    fill_neighbor_thr=3,
):
    refined = vertex_contact.copy()

    selected_parts = list(pred_data.keys())
    selected_part_set = set(selected_parts)

    vertex_to_part = {}
    for part_name in selected_parts:
        if part_name not in part_wise_grid:
            continue
        for row in part_wise_grid[part_name]:
            for v in row:
                vertex_to_part[int(v)] = part_name

    updated = refined.copy()

    for part_name in selected_parts:
        allowed_parts = {part_name}
        for nbr_part in hand_part_adjacency.get(part_name, []):
            if nbr_part in selected_part_set:
                allowed_parts.add(nbr_part)

        part_vertices = sorted({
            int(v)
            for row in part_wise_grid[part_name]
            for v in row
        })

        for v in part_vertices:
            if refined[v] >= 0.5:
                continue

            valid_neighbors = []
            for u in vertex_neighbors[v]:
                nbr_part = vertex_to_part.get(u, None)
                if nbr_part in allowed_parts:
                    valid_neighbors.append(u)

            if len(valid_neighbors) == 0:
                continue

            pos_count = sum(int(refined[u] >= 0.5) for u in valid_neighbors)

            if pos_count >= fill_neighbor_thr:
                updated[v] = 1.0

    return updated.astype(np.float32)


def get_finger_family_name(part_name):
    tokens = ["thumb", "index", "middle", "ring", "pinky"]
    for token in tokens:
        if token in part_name.lower():
            return token
    return None


def augment_contact_parts_with_adjacency_prior(
    contact_parts,
    adjacency_dict,
    min_selected_neighbors=2,
    max_added_parts=6,
    use_same_finger_bonus=True,
):
    selected = list(contact_parts)
    selected_set = set(selected)

    candidate_scores = {}

    for part_name, neighbors in adjacency_dict.items():
        if part_name in selected_set:
            continue

        selected_neighbors = [nbr for nbr in neighbors if nbr in selected_set]
        overlap = len(selected_neighbors)

        should_add = overlap >= min_selected_neighbors
        score = overlap

        if (
            not should_add
            and use_same_finger_bonus
            and overlap >= 1
        ):
            part_family = get_finger_family_name(part_name)
            if part_family is not None:
                for nbr in selected_neighbors:
                    nbr_family = get_finger_family_name(nbr)
                    if nbr_family == part_family:
                        should_add = True
                        score = overlap + 0.5
                        break

        if should_add:
            candidate_scores[part_name] = score

    added_parts = [
        part_name
        for part_name, _ in sorted(
            candidate_scores.items(),
            key=lambda x: (-x[1], x[0])
        )
    ]

    if max_added_parts is not None:
        added_parts = added_parts[:max_added_parts]

    return selected + added_parts


def validate_contact_parts(pred_data, grid_shape_info):
    if not isinstance(pred_data, dict):
        raise ValueError("Model output must be a JSON object.")

    contact_parts = pred_data.get("contact_parts", None)
    if not isinstance(contact_parts, list):
        raise ValueError("'contact_parts' must be a list.")

    valid_parts = []
    canonical_parts = set(grid_shape_info.keys())

    for part_name in contact_parts:
        if not isinstance(part_name, str):
            continue
        if part_name in canonical_parts and part_name not in valid_parts:
            valid_parts.append(part_name)

    return valid_parts


def is_all_zero_dense_pred(pred_data):
    if not isinstance(pred_data, dict) or len(pred_data) == 0:
        return False

    for _, grid in pred_data.items():
        for row in grid:
            for value in row:
                if int(value) != 0:
                    return False
    return True


def augment_contact_parts_with_threshold_orientation_prior(contact_parts, grid_shape_info):
    canonical_parts = set(grid_shape_info.keys())
    augmented = list(contact_parts)

    finger_tokens = ["thumb", "index", "middle", "ring", "pinky", "fingertip"]

    swap_groups = [
        ("palmar", "dorsal"),
        ("radial", "ulnar"),
    ]

    def generate_orientation_counterparts(part_name):
        candidates = {part_name}

        for a, b in swap_groups:
            next_candidates = set()
            for name in candidates:
                next_candidates.add(name)

                if a in name:
                    next_candidates.add(name.replace(a, b))
                if b in name:
                    next_candidates.add(name.replace(b, a))

            candidates = next_candidates

        candidates.discard(part_name)
        return candidates

    for part_name in contact_parts:
        part_name_lower = part_name.lower()

        is_finger_related = any(token in part_name_lower for token in finger_tokens)
        if not is_finger_related:
            continue

        counterpart_candidates = generate_orientation_counterparts(part_name)

        for candidate in counterpart_candidates:
            if candidate in canonical_parts and candidate not in augmented:
                augmented.append(candidate)

    return augmented


def build_full_contact_part_grids_dict(grid_shape_info, selected_parts=None):
    if selected_parts is None:
        selected_parts = list(grid_shape_info.keys())

    full_pred = {}
    for part_name in selected_parts:
        row_lengths = grid_shape_info[part_name]["row_lengths"]
        full_pred[part_name] = [[1 for _ in range(row_len)] for row_len in row_lengths]
    return full_pred


def build_vertex_contact_from_part_grids_dict_simple(pred_data, part_wise_grid, num_vertices=778):
    vertex_contact = np.zeros(num_vertices, dtype=np.float32)

    for part_name, pred_grid in pred_data.items():
        if part_name not in part_wise_grid:
            raise ValueError(f"Missing part in part_wise_grid.json: {part_name}")

        vertex_grid = part_wise_grid[part_name]

        if len(pred_grid) != len(vertex_grid):
            raise ValueError(
                f"Row count mismatch during vertex mapping for part '{part_name}': "
                f"{len(pred_grid)} vs {len(vertex_grid)}"
            )

        for r, (pred_row, vertex_row) in enumerate(zip(pred_grid, vertex_grid)):
            if len(pred_row) != len(vertex_row):
                raise ValueError(
                    f"Column count mismatch during vertex mapping for part '{part_name}', row {r}: "
                    f"{len(pred_row)} vs {len(vertex_row)}"
                )

            for value, vertex_idx in zip(pred_row, vertex_row):
                vertex_contact[int(vertex_idx)] = float(value)

    return vertex_contact


def salvage_dense_grids_for_selected_parts(pred_data, selected_parts, grid_shape_info):
    salvaged = {}

    if not isinstance(pred_data, dict):
        return salvaged

    for part_name in selected_parts:
        if part_name not in pred_data:
            continue

        pred_grid = pred_data[part_name]
        row_lengths = grid_shape_info[part_name]["row_lengths"]

        if not isinstance(pred_grid, list):
            continue

        if len(pred_grid) != len(row_lengths):
            continue

        cleaned_rows = []
        part_valid = True

        for pred_row, expected_row_len in zip(pred_grid, row_lengths):
            if not isinstance(pred_row, list):
                part_valid = False
                break

            if len(pred_row) != expected_row_len:
                part_valid = False
                break

            cleaned_row = []
            for value in pred_row:
                try:
                    value = int(value)
                except (TypeError, ValueError):
                    part_valid = False
                    break

                if value not in [0, 1]:
                    part_valid = False
                    break

                cleaned_row.append(value)

            if not part_valid:
                break

            cleaned_rows.append(cleaned_row)

        if part_valid:
            salvaged[part_name] = cleaned_rows

    return salvaged


def validate_dense_grids_for_selected_parts(pred_data, selected_parts, grid_shape_info):
    if not isinstance(pred_data, dict):
        raise ValueError("Model output must be a JSON object.")

    cleaned = {}

    for part_name in selected_parts:
        if part_name not in pred_data:
            raise ValueError(f"Missing dense grid for selected part: {part_name}")

        pred_grid = pred_data[part_name]
        row_lengths = grid_shape_info[part_name]["row_lengths"]

        if not isinstance(pred_grid, list):
            raise ValueError(f"Part '{part_name}' must map to a list of rows.")

        if len(pred_grid) != len(row_lengths):
            raise ValueError(
                f"Row count mismatch for part '{part_name}': "
                f"{len(pred_grid)} vs {len(row_lengths)}"
            )

        cleaned_rows = []
        for r, (pred_row, expected_row_len) in enumerate(zip(pred_grid, row_lengths)):
            if not isinstance(pred_row, list):
                raise ValueError(f"Part '{part_name}', row {r} must be a list.")

            if len(pred_row) != expected_row_len:
                raise ValueError(
                    f"Column count mismatch for part '{part_name}', row {r}: "
                    f"{len(pred_row)} vs {expected_row_len}"
                )

            cleaned_row = []
            for c, value in enumerate(pred_row):
                try:
                    value = int(value)
                except (TypeError, ValueError):
                    raise ValueError(
                        f"Invalid binary value at part '{part_name}', row {r}, col {c}: {value}"
                    )

                if value not in [0, 1]:
                    raise ValueError(
                        f"Part '{part_name}', row {r}, col {c} must be 0 or 1."
                    )

                cleaned_row.append(value)

            cleaned_rows.append(cleaned_row)

        cleaned[part_name] = cleaned_rows

    return cleaned


def refine_vertex_contact_within_parts(
    vertex_contact,
    pred_data,
    part_wise_grid,
    vertex_neighbors,
    num_iters=1,
    fill_neighbor_thr=3,
    remove_neighbor_thr=0,
):
    refined = vertex_contact.copy()

    for _ in range(num_iters):
        updated = refined.copy()

        for part_name in pred_data.keys():
            if part_name not in part_wise_grid:
                continue

            part_vertices = sorted({
                int(v)
                for row in part_wise_grid[part_name]
                for v in row
            })
            part_vertex_set = set(part_vertices)

            for v in part_vertices:
                same_part_neighbors = [
                    u for u in vertex_neighbors[v]
                    if u in part_vertex_set
                ]

                if len(same_part_neighbors) == 0:
                    continue

                pos_count = sum(int(refined[u] >= 0.5) for u in same_part_neighbors)
                cur_val = int(refined[v] >= 0.5)

                # fill small holes
                if cur_val == 0 and pos_count >= fill_neighbor_thr:
                    updated[v] = 1.0

                # remove isolated positive islands
                elif cur_val == 1 and pos_count <= remove_neighbor_thr:
                    updated[v] = 0.0

        refined = updated

    return refined.astype(np.float32)


def validate_shape_consistency_between_grid_files(grid_shape_info, part_wise_grid):
    for part_name, shape_info in grid_shape_info.items():
        if part_name not in part_wise_grid:
            raise ValueError(f"Missing part in part_wise_grid.json: {part_name}")

        vertex_grid = part_wise_grid[part_name]
        row_lengths_from_vertex_grid = [len(row) for row in vertex_grid]
        row_lengths_from_shape_info = shape_info["row_lengths"]

        if len(vertex_grid) != shape_info["num_rows"]:
            raise ValueError(
                f"num_rows mismatch for part '{part_name}': "
                f"part_wise_grid has {len(vertex_grid)}, "
                f"shape_index has {shape_info['num_rows']}"
            )

        if row_lengths_from_vertex_grid != row_lengths_from_shape_info:
            raise ValueError(
                f"row_lengths mismatch for part '{part_name}': "
                f"part_wise_grid has {row_lengths_from_vertex_grid}, "
                f"shape_index has {row_lengths_from_shape_info}"
            )