"""Tests for composing per-class graphs in ``Graph2D.build_graph``.

When ``build_graph`` gets more than one category, it builds one graph per
category and merges them. An edge that several categories use must count
every sample that crosses it. Its weight should be the sum of the per-category
weights and match the all-categories graph, whatever order the categories are
given in. This holds for any number of categories, not only two: no category
may be left out.

The tests build ``Graph2D`` from small synthetic activations and use an
identity "reduction" (the activations already are 2-D points). That fixes the
grid cell of every sample, so the expected weights are known exactly. No model
is downloaded.
"""

import warnings

import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pytest
from datasets import Dataset

from llm_mri.graph.graph_2d import Graph2D

GRIDSIZE = 10


class IdentityReduction:
    """Stand-in reduction method: the hidden states are already 2-D."""

    n_components = 2
    gridsize = GRIDSIZE

    def get_reduction(self, X):
        return np.asarray(X, dtype=float)


def make_graph2d(layers, labels, class_names):
    """Build a Graph2D from per-layer lists of (x, y) points, one per sample."""
    data = {f"hidden_state_{i}": points for i, points in enumerate(layers)}
    data["label"] = labels
    return Graph2D(
        n_components=2,
        hidden_states=Dataset.from_dict(data),
        num_layers=len(layers),
        gridsize=GRIDSIZE,
        class_names=class_names,
        reduction_method=IdentityReduction(),
    )


def edge_weights(G):
    return {(u, v): w for u, v, w in G.edges(data="weight")}


@pytest.fixture
def graph2d():
    """Two layers, classes "a" (0) and "b" (1).

    With gridsize 10 and coordinates in [0, 9], 0 falls in bin 0 and 9 in bin 9:

    - shared edge   0_0_0 -> 1_0_0: 1 sample of "a" + 2 samples of "b"
    - only "a"      0_9_9 -> 1_9_9: 1 sample
    - only "b"      0_9_0 -> 1_0_9: 1 sample
    """
    layer_0 = [[0, 0], [0, 0], [0, 0], [9, 9], [9, 0]]
    layer_1 = [[0, 0], [0, 0], [0, 0], [9, 9], [0, 9]]
    labels = [0, 1, 1, 0, 1]
    return make_graph2d([layer_0, layer_1], labels, ["a", "b"])


SHARED = ("0_0_0", "1_0_0")
ONLY_A = ("0_9_9", "1_9_9")
ONLY_B = ("0_9_0", "1_0_9")


def test_single_category_weights(graph2d):
    """Sanity check of the fixture: per-category graphs count their samples."""
    assert graph2d.build_graph("a").edges[SHARED]["weight"] == 1
    assert graph2d.build_graph("b").edges[SHARED]["weight"] == 2


@pytest.mark.parametrize("categories", [["a", "b"], ["b", "a"]])
def test_shared_edge_weight_is_sum_of_categories(graph2d, categories):
    G = graph2d.build_graph(categories)

    assert G.edges[SHARED]["weight"] == 3


@pytest.mark.parametrize("categories", [["a", "b"], ["b", "a"]])
def test_exclusive_edges_keep_their_weight(graph2d, categories):
    G = graph2d.build_graph(categories)

    assert G.edges[ONLY_A]["weight"] == 1
    assert G.edges[ONLY_B]["weight"] == 1


def test_composition_does_not_depend_on_category_order(graph2d):
    assert edge_weights(graph2d.build_graph(["a", "b"])) == edge_weights(
        graph2d.build_graph(["b", "a"])
    )


def test_composition_of_all_categories_matches_full_graph(graph2d):
    assert edge_weights(graph2d.build_graph(["a", "b"])) == edge_weights(
        graph2d.full_graph
    )


# --- Attributes of the composed edges -----------------------------------------


@pytest.mark.parametrize("categories", [["a", "b"], ["b", "a"]])
def test_shared_edge_attributes(graph2d, categories):
    """The shared edge keeps each category's weight and is labelled "b",
    the category with more samples on it."""
    data = graph2d.build_graph(categories).edges[SHARED]

    assert data["weight_a"] == 1
    assert data["weight_b"] == 2
    assert data["label"] == graph2d.class_names.index("b")
    assert data["overlap"] is True


@pytest.mark.parametrize("categories", [["a", "b"], ["b", "a"]])
def test_exclusive_edge_attributes(graph2d, categories):
    """An edge used by one category: 0 for the other one, no overlap flag."""
    G = graph2d.build_graph(categories)

    only_a, only_b = G.edges[ONLY_A], G.edges[ONLY_B]

    assert (only_a["weight_a"], only_a["weight_b"]) == (1, 0)
    assert (only_b["weight_a"], only_b["weight_b"]) == (0, 1)
    assert only_a["label"] == graph2d.class_names.index("a")
    assert only_b["label"] == graph2d.class_names.index("b")
    assert "overlap" not in only_a
    assert "overlap" not in only_b


@pytest.mark.parametrize(
    "categories, expected_label", [(["a", "b"], "a"), (["b", "a"], "b")]
)
def test_tied_edge_is_labelled_with_first_category(categories, expected_label):
    """With equal weights, the label goes to the first category given."""
    points = [[0, 0], [0, 0], [9, 9]]  # (9, 9) only sets the grid range
    graph2d = make_graph2d([points, points], [0, 1, 0], ["a", "b"])

    data = graph2d.build_graph(categories).edges[SHARED]

    assert (data["weight_a"], data["weight_b"]) == (1, 1)
    assert data["label"] == graph2d.class_names.index(expected_label)


# --- Repeated and empty category names ------------------------------------------


@pytest.mark.parametrize(
    "categories, expected, message",
    [
        (["a", "a"], ["a"], "Repeated"),
        (["b", "a", "b"], ["b", "a"], "Repeated"),
        (["", "a"], ["a"], "Empty"),
        (["a", "", "b"], ["a", "b"], "Empty"),
        (["", ""], [""], "Repeated"),
    ],
)
def test_repeated_and_empty_categories_are_ignored(
    graph2d, categories, expected, message
):
    """They raise a warning and the graph is the one of the remaining names."""
    with pytest.warns(UserWarning, match=message):
        G = graph2d.build_graph(categories)

    reference = graph2d.build_graph(expected)

    assert G.graph["label_names"] == expected
    assert dict(G.nodes(data=True)) == dict(reference.nodes(data=True))
    assert {(u, v): d for u, v, d in G.edges(data=True)} == {
        (u, v): d for u, v, d in reference.edges(data=True)
    }


@pytest.mark.parametrize("categories", [None, "", [""], "a", ["a", "b"]])
def test_valid_categories_do_not_warn(graph2d, categories):
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message=".*were ignored")
        graph2d.build_graph(categories)


# --- Node colours (Graph._generate_node_colors) ---------------------------------


def expected_colour(share_of_second_category, colormap="coolwarm"):
    """Colour of a node, given the share of the weight of its edges that
    belongs to the second category in G.graph["label_names"]."""
    return mcolors.to_hex(plt.get_cmap(colormap)(share_of_second_category))


@pytest.mark.parametrize(
    "categories, shared_node_share", [(["a", "b"], 2 / 3), (["b", "a"], 1 / 3)]
)
def test_node_colours_split_shared_edges_by_category(
    graph2d, categories, shared_node_share
):
    """0_0_0 is crossed by 1 sample of "a" and 2 of "b": its colour must reflect
    that split, not give the whole edge to one category."""
    G = graph2d.build_graph(categories)
    first, second = categories
    share_of_second = {first: 0.0, second: 1.0}  # for nodes used by one category

    colours = dict(zip(G.nodes(), graph2d._generate_node_colors(G)))

    assert colours["0_0_0"] == expected_colour(shared_node_share)
    assert colours["1_0_0"] == expected_colour(shared_node_share)
    assert colours["0_9_9"] == expected_colour(share_of_second["a"])  # only "a"
    assert colours["0_9_0"] == expected_colour(share_of_second["b"])  # only "b"


def test_node_colours_from_label_only_graph(graph2d):
    """Graphs without per-category weights (e.g. from GraphND) are coloured from
    each edge's label and weight."""
    G = nx.DiGraph()
    G.add_edge("0_0", "1_0", weight=2, label=0)  # "a"
    G.add_edge("0_1", "1_0", weight=1, label=1)  # "b"
    G.graph["label_names"] = ["a", "b"]

    colours = dict(zip(G.nodes(), graph2d._generate_node_colors(G)))

    assert colours == {
        "0_0": expected_colour(0.0),
        "1_0": expected_colour(1 / 3),
        "0_1": expected_colour(1.0),
    }


@pytest.fixture
def graph2d_three_classes():
    """Two layers, classes "a" (0), "b" (1) and "c" (2).

    - shared edge   0_0_0 -> 1_0_0: 1 sample of "a" + 2 of "b" + 3 of "c"
    - only "a"      0_9_9 -> 1_9_9: 1 sample
    - only "b"      0_9_0 -> 1_0_9: 1 sample
    - only "c"      0_0_9 -> 1_9_0: 1 sample
    """
    layer_0 = [[0, 0]] * 6 + [[9, 9], [9, 0], [0, 9]]
    layer_1 = [[0, 0]] * 6 + [[9, 9], [0, 9], [9, 0]]
    labels = [0, 1, 1, 2, 2, 2, 0, 1, 2]
    return make_graph2d([layer_0, layer_1], labels, ["a", "b", "c"])


ONLY_C = ("0_0_9", "1_9_0")
THREE_CLASS_ORDERS = [["a", "b", "c"], ["c", "b", "a"], ["b", "c", "a"]]


def test_three_classes_single_category_weights(graph2d_three_classes):
    """Sanity check of the fixture: per-category graphs count their samples."""
    for category, weight in [("a", 1), ("b", 2), ("c", 3)]:
        G = graph2d_three_classes.build_graph(category)
        assert G.edges[SHARED]["weight"] == weight


@pytest.mark.parametrize("categories", THREE_CLASS_ORDERS)
def test_three_classes_shared_edge_weight_is_sum(graph2d_three_classes, categories):
    G = graph2d_three_classes.build_graph(categories)

    assert G.edges[SHARED]["weight"] == 6


@pytest.mark.parametrize("categories", THREE_CLASS_ORDERS)
def test_three_classes_keep_every_category_edges(graph2d_three_classes, categories):
    """No category may be dropped: each exclusive edge must be in the graph."""
    G = graph2d_three_classes.build_graph(categories)

    for edge in (ONLY_A, ONLY_B, ONLY_C):
        assert G.has_edge(*edge), f"edge {edge} missing"
        assert G.edges[edge]["weight"] == 1


def test_three_classes_composition_matches_full_graph(graph2d_three_classes):
    G = graph2d_three_classes.build_graph(["a", "b", "c"])

    assert edge_weights(G) == edge_weights(graph2d_three_classes.full_graph)


@pytest.mark.parametrize("categories", THREE_CLASS_ORDERS)
def test_three_classes_shared_edge_attributes(graph2d_three_classes, categories):
    data = graph2d_three_classes.build_graph(categories).edges[SHARED]

    assert (data["weight_a"], data["weight_b"], data["weight_c"]) == (1, 2, 3)
    assert data["label"] == graph2d_three_classes.class_names.index("c")
    assert data["overlap"] is True


@pytest.fixture(params=[2, 3], ids=lambda n: f"{n}_classes")
def random_graph2d(request):
    """Many samples spread over a 3x3 subset of cells, so edges overlap often."""
    n_classes = request.param
    rng = np.random.default_rng(0)
    n_samples, n_layers = 60, 4
    labels = rng.integers(0, n_classes, size=n_samples).tolist()
    layers = []
    for _ in range(n_layers):
        points = rng.choice([0.0, 4.5, 9.0], size=(n_samples, 2))
        points[:2] = [[0.0, 0.0], [9.0, 9.0]]  # both ends of the range in every layer
        layers.append(points.tolist())
    class_names = ["a", "b", "c"][:n_classes]
    return make_graph2d(layers, labels, class_names), n_samples, n_layers


def test_total_weight_counts_every_sample_transition(random_graph2d):
    graph2d, n_samples, n_layers = random_graph2d

    G = graph2d.build_graph(graph2d.class_names)

    assert sum(edge_weights(G).values()) == n_samples * (n_layers - 1)


def test_random_composition_matches_full_graph(random_graph2d):
    graph2d, _, _ = random_graph2d

    assert edge_weights(graph2d.build_graph(graph2d.class_names)) == edge_weights(
        graph2d.full_graph
    )


def test_composed_edges_keep_their_level(random_graph2d):
    """"level" is the layer an edge leaves from (the first part of its source)."""
    graph2d, _, _ = random_graph2d

    G = graph2d.build_graph(graph2d.class_names)

    for u, _, level in G.edges(data="level"):
        assert level == int(u.split("_")[0])
