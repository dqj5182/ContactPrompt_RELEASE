def build_vertex_neighbors_from_faces(faces, num_vertices=778):
    vertex_neighbors = [[] for _ in range(num_vertices)]

    for tri in faces:
        a, b, c = map(int, tri)

        vertex_neighbors[a].extend([b, c])
        vertex_neighbors[b].extend([a, c])
        vertex_neighbors[c].extend([a, b])

    vertex_neighbors = [sorted(set(nbrs)) for nbrs in vertex_neighbors]
    return vertex_neighbors