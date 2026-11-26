/* astar_c.c - compiled pixel A* / Dijkstra on an 8-connected grid (D050).
 *
 * Same cost model as src/planning/astar_effort.astar_count and skimage MCP_Geometric:
 * a move of length l in {1, sqrt 2} between p and q costs l * (cost[p] + cost[q]) / 2;
 * cells with a non-finite or negative cost are impassable.
 * A*: h(n) = c_lo * octile(n, goal), c_lo = min cost over passable cells (consistent).
 * use_h = 0 gives Dijkstra with the same heap and loop.
 * Binary heap on f (ties: larger g first), lazy deletion. Returns the optimal cost,
 * or infinity if the goal is unreachable. *expansions = cells closed, goal included.
 */
#include <math.h>
#include <stdint.h>
#include <stdlib.h>

typedef struct { double f, g; int32_t idx; } node_t;

static int less(const node_t *a, const node_t *b) {
    return a->f < b->f || (a->f == b->f && a->g > b->g);
}

static int push(node_t **heap, int64_t *n, int64_t *cap, node_t v) {
    if (*n == *cap) {
        int64_t nc = *cap * 2;
        node_t *h = (node_t *)realloc(*heap, (size_t)nc * sizeof(node_t));
        if (!h) return 0;
        *heap = h; *cap = nc;
    }
    int64_t i = (*n)++;
    node_t *h = *heap;
    while (i > 0) {
        int64_t p = (i - 1) >> 1;
        if (!less(&v, &h[p])) break;
        h[i] = h[p]; i = p;
    }
    h[i] = v;
    return 1;
}

static node_t pop(node_t *h, int64_t *n) {
    node_t top = h[0], v = h[--(*n)];
    int64_t i = 0, m = *n;
    for (;;) {
        int64_t c = 2 * i + 1;
        if (c >= m) break;
        if (c + 1 < m && less(&h[c + 1], &h[c])) c++;
        if (!less(&h[c], &v)) break;
        h[i] = h[c]; i = c;
    }
    h[i] = v;
    return top;
}

/* returns cost; -1.0 on allocation failure */
__declspec(dllexport) double grid_search(const double *cost, int32_t H, int32_t W, int32_t sr, int32_t sc,
                                         int32_t gr, int32_t gc, int32_t use_h, int64_t *expansions) {
    const double SQ2 = sqrt(2.0);
    const int dr[8] = {-1, -1, -1, 0, 0, 1, 1, 1}, dc[8] = {-1, 0, 1, -1, 1, -1, 0, 1};
    const double ln[8] = {SQ2, 1.0, SQ2, 1.0, 1.0, SQ2, 1.0, SQ2};
    const int64_t N = (int64_t)H * W;
    *expansions = 0;
    double c_lo = INFINITY;
    double *g = (double *)malloc((size_t)N * sizeof(double));
    unsigned char *closed = (unsigned char *)malloc((size_t)N);
    int64_t cap = 4096, n = 0;
    node_t *heap = (node_t *)malloc((size_t)cap * sizeof(node_t));
    if (!g || !closed || !heap) { free(g); free(closed); free(heap); return -1.0; }
    for (int64_t i = 0; i < N; i++) {
        double c = cost[i];
        int ok = isfinite(c) && c >= 0.0;
        closed[i] = ok ? 0 : 1;               /* impassable = never opened */
        g[i] = INFINITY;
        if (ok && c < c_lo) c_lo = c;
    }
    const int32_t s = sr * W + sc, t = gr * W + gc;
    double total = INFINITY;
    if (!closed[s] && !closed[t]) {
        const double hw = use_h ? c_lo : 0.0;
#define OCT(r, c) (hw * ((abs((r) - gr) > abs((c) - gc)) ? abs((r) - gr) + (SQ2 - 1.0) * abs((c) - gc) \
                                                         : abs((c) - gc) + (SQ2 - 1.0) * abs((r) - gr)))
        g[s] = 0.0;
        node_t v0 = {OCT(sr, sc), 0.0, s};
        push(&heap, &n, &cap, v0);
        while (n > 0) {
            node_t u = pop(heap, &n);
            if (closed[u.idx]) continue;
            closed[u.idx] = 1;
            (*expansions)++;
            if (u.idx == t) { total = u.g; break; }
            int32_t r = u.idx / W, c = u.idx % W;
            double cu = cost[u.idx];
            for (int k = 0; k < 8; k++) {
                int32_t rr = r + dr[k], cc = c + dc[k];
                if (rr < 0 || rr >= H || cc < 0 || cc >= W) continue;
                int32_t j = rr * W + cc;
                if (closed[j]) continue;
                double ng = u.g + ln[k] * 0.5 * (cu + cost[j]);
                if (ng < g[j]) {
                    g[j] = ng;
                    node_t v = {ng + OCT(rr, cc), ng, j};
                    if (!push(&heap, &n, &cap, v)) { free(g); free(closed); free(heap); return -1.0; }
                }
            }
        }
    }
    free(g); free(closed); free(heap);
    return total;
}
