import networkx as nx
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from networkx.algorithms import community as nx_comm

file_path = 'soc-google-plus.txt'
charts_dir = Path("grafy")
charts_dir.mkdir(exist_ok=True)

print(f"Načítám graf ze souboru: {file_path}")

# Načtení orientovaného grafu ze seznamu hran
G = nx.read_edgelist(file_path, create_using=nx.DiGraph(), nodetype=int, comments='%')

# Základní informace o síti
num_nodes = G.number_of_nodes()
num_edges = G.number_of_edges()
density = nx.density(G)

print(f"Počet vrcholů (N): {num_nodes}")
print(f"Počet hran (M): {num_edges}")
print(f"Hustota sítě (d): {density:.6f}")

# Výpočet stupňů
in_degrees = dict(G.in_degree())
out_degrees = dict(G.out_degree())
both_degrees = dict(G.degree())

deg_values = list(both_degrees.values())
avg_degree = np.mean(deg_values)
max_degree = np.max(deg_values)

print(f"Průměrný stupeň: {avg_degree:.2f}")
print(f"Maximální stupeň: {max_degree}")

# Uložíme grafy
plt.figure(figsize=(10, 5))
plt.hist(deg_values, bins=50, log=True, color='skyblue', edgecolor='black')
plt.title("Distribuce stupňů (logaritmická škála na ose Y)")
plt.xlabel("Stupeň uzlu")
plt.ylabel("Počet uzlů (log)")
plt.grid(True, which="both", ls="--", alpha=0.5)
plt.tight_layout()
plt.savefig(charts_dir / "distribuce_stupnu.png", dpi=200)
plt.close()

# Centrality
print("Počítám Degree Centrality...")
deg_centrality = nx.degree_centrality(G)

print("Počítám In-Degree a Out-Degree Centrality...")
in_deg_centrality = nx.in_degree_centrality(G)
out_deg_centrality = nx.out_degree_centrality(G)

# Menší vzorek výrazně zkracuje výpočet; vyšší hodnota zvyšuje přesnost odhadu.
BETWEENNESS_SAMPLE_SIZE = 20
print(f"Aproximuji Betweenness Centrality (výběr {BETWEENNESS_SAMPLE_SIZE} uzlů)...")
bet_centrality = nx.betweenness_centrality(
    G, k=min(BETWEENNESS_SAMPLE_SIZE, num_nodes), seed=42
)

print("Aproximuji Closeness Centrality (výběr 100 zdrojových uzlů)...")
node_list = list(G)
node_index = {node: index for index, node in enumerate(node_list)}
sample_size = min(100, num_nodes)
sampled_indices = np.random.default_rng(seed=42).choice(
    num_nodes, size=sample_size, replace=False
)
sampled_sources = [node_list[index] for index in sampled_indices]
is_sampled_source = np.zeros(num_nodes, dtype=bool)
is_sampled_source[sampled_indices] = True
reachable_from_sample = np.zeros(num_nodes, dtype=np.int32)
distance_sums = np.zeros(num_nodes, dtype=np.float64)

for source in sampled_sources:
    for node, distance in nx.single_source_shortest_path_length(G, source).items():
        index = node_index[node]
        reachable_from_sample[index] += 1
        distance_sums[index] += distance

closeness_values = np.zeros(num_nodes, dtype=np.float64)
for index in range(num_nodes):
    reachable_count = reachable_from_sample[index] - int(is_sampled_source[index])
    effective_sample_size = sample_size - int(is_sampled_source[index])
    if reachable_count > 0 and effective_sample_size > 0:
        mean_distance = distance_sums[index] / reachable_count
        closeness_values[index] = (reachable_count / effective_sample_size) / mean_distance
closeness_approx = dict(zip(node_list, closeness_values))

def calculate_pagerank(graph, alpha=0.85, max_iter=200, tol=1e-8):
    nodes = list(graph)
    node_count = len(nodes)
    rank = dict.fromkeys(nodes, 1.0 / node_count)
    personalization = dict.fromkeys(nodes, 1.0 / node_count)
    dangling_nodes = [node for node in nodes if graph.out_degree(node) == 0]

    for _ in range(max_iter):
        dangling_sum = alpha * sum(rank[node] for node in dangling_nodes)
        next_rank = {
            node: (1.0 - alpha) * personalization[node] + dangling_sum * personalization[node]
            for node in nodes
        }
        for node in nodes:
            out_degree = graph.out_degree(node)
            if out_degree:
                share = alpha * rank[node] / out_degree
                for neighbor in graph.successors(node):
                    next_rank[neighbor] += share

        error = sum(abs(next_rank[node] - rank[node]) for node in nodes)
        rank = next_rank
        if error < tol:
            return rank

    raise nx.PowerIterationFailedConvergence(max_iter)

print("Počítám PageRank...")
pagerank = calculate_pagerank(G)

# Výpis TOP 10 uzlů pro každou metriku.
centralities = {
    "Degree Centrality": deg_centrality,
    "In-degree Centrality": in_deg_centrality,
    "Out-degree Centrality": out_deg_centrality,
    "Betweenness Centrality (aprox.)": bet_centrality,
    "Closeness Centrality (aprox.)": closeness_approx,
    "PageRank": pagerank,
}
centrality_rows = []
for metric, values in centralities.items():
    centrality_rows.extend(
        {"Centralita": metric, "Uzel": node, "Hodnota": value}
        for node, value in sorted(values.items(), key=lambda item: item[1], reverse=True)[:10]
    )
df_centrality = pd.DataFrame(centrality_rows)

print("\n--- TOP 10 UZLŮ PODLE CENTRALIT ---")
print(df_centrality.to_string(index=False))

# Shlukovací koeficient
# Převádíme graf na neorientovaný pro standardní výpočet shlukovacího koeficientu
G_undirected = G.to_undirected()

avg_cc = nx.average_clustering(G_undirected)
print(f"Průměrný shlukovací koeficient (CC) sítě: {avg_cc:.6f}")

# Shlukovací efekt
clustering_per_node = nx.clustering(G_undirected)
degree_per_node = dict(G_undirected.degree())
deg_to_cc = {}
for node, degree in degree_per_node.items():
    deg_to_cc.setdefault(degree, []).append(clustering_per_node[node])

deg_cc_avg = {degree: np.mean(ccs) for degree, ccs in deg_to_cc.items()}
degrees_with_clustering = sorted(deg_cc_avg)
positive_clustering = [
    (degree, deg_cc_avg[degree])
    for degree in degrees_with_clustering
    if degree > 0 and deg_cc_avg[degree] > 0
]
if positive_clustering:
    plt.figure(figsize=(10, 5))
    plt.scatter(
        [degree for degree, _ in positive_clustering],
        [clustering for _, clustering in positive_clustering],
        alpha=0.7,
        color='crimson',
        edgecolors='none',
    )
    plt.xscale('log')
    plt.yscale('log')
    plt.title("Shlukovací efekt (Průměrný CC vůči stupni uzlu)")
    plt.xlabel("Stupeň uzlu (log)")
    plt.ylabel("Průměrný shlukovací koeficient (log)")
    plt.grid(True, which="both", ls="--", alpha=0.5)
    plt.tight_layout()
    plt.savefig(charts_dir / "shlukovaci_efekt.png", dpi=200)
    plt.close()

# Souvislost - počet souvislých komponent a distribuce jejich velikostí

wcc = list(nx.weakly_connected_components(G))
scc = list(nx.strongly_connected_components(G))

print(f"Počet slabě souvislých komponent: {len(wcc)}")
print(f"Počet silně souvislých komponent: {len(scc)}")

wcc_sizes = [len(c) for c in wcc]
scc_sizes = [len(c) for c in scc]

print(f"Největší slabě souvislá komponenta obsahuje {max(wcc_sizes)} uzlů ({(max(wcc_sizes)/num_nodes)*100:.2f}% sítě).")
print(f"Největší silně souvislá komponenta obsahuje {max(scc_sizes)} uzlů.")

def plot_component_distribution(sizes, title, output_path, color):
    max_size = max(sizes)
    bins = np.unique(np.geomspace(1, max_size + 1, num=50).astype(int))
    bins = np.unique(np.append(bins, max_size + 1))

    plt.figure(figsize=(10, 5))
    plt.hist(sizes, bins=bins, log=True, color=color, edgecolor='black')
    plt.xscale('log')
    plt.title(title)
    plt.xlabel("Velikost komponenty (logaritmická osa)")
    plt.ylabel("Počet komponent (log)")
    plt.grid(True, which="both", ls="--", alpha=0.5)
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()


plot_component_distribution(
    wcc_sizes,
    "Distribuce velikostí slabě souvislých komponent",
    charts_dir / "velikosti_komponent.png",
    "purple",
)
plot_component_distribution(
    wcc_sizes[1:],
    "Slabě souvislé komponenty bez největší komponenty",
    charts_dir / "velikosti_ostatnich_slab_souvislych_komponent.png",
    "mediumpurple",
)
plot_component_distribution(
    scc_sizes,
    "Distribuce velikostí silně souvislých komponent",
    charts_dir / "velikosti_silne_souvislych_komponent.png",
    "teal",
)

# Pro komunitní detekci použijeme neorientovaný graf G_undirected
print("1. Spouštím Louvainův algoritmus pro detekci komunit...")
louvain_communities = nx_comm.louvain_communities(G_undirected, seed=42)
louvain_modularity = nx_comm.modularity(G_undirected, louvain_communities)

louvain_sizes = [len(c) for c in louvain_communities]
print(f"--- LOUVAINOVA METODA ---")
print(f"Počet komunit: {len(louvain_communities)}")
print(f"Velikost komunit - Průměrná: {np.mean(louvain_sizes):.2f}, Min: {min(louvain_sizes)}, Max: {max(louvain_sizes)}")
print(f"Modularita: {louvain_modularity:.4f}\n")

print("2. Spouštím Asyn_lpa_communities (Label Propagation Algorithm)...")
# Rychlý algoritmus pro detekci komunit
lpa_communities = list(nx_comm.asyn_lpa_communities(G_undirected, seed=42))
lpa_modularity = nx_comm.modularity(G_undirected, lpa_communities)

lpa_sizes = [len(c) for c in lpa_communities]
print(f"--- LABEL PROPAGATION (LPA) ---")
print(f"Počet komunit: {len(lpa_communities)}")
print(f"Velikost komunit - Průměrná: {np.mean(lpa_sizes):.2f}, Min: {min(lpa_sizes)}, Max: {max(lpa_sizes)}")
print(f"Modularita: {lpa_modularity:.4f}\n")

# Export pro Gephi
louvain_class = {
    node: community_id
    for community_id, community in enumerate(louvain_communities)
    for node in community
}
lpa_class = {
    node: community_id
    for community_id, community in enumerate(lpa_communities)
    for node in community
}
node_attributes = {
    "label": {node: str(node) for node in G},
    "in_degree": in_degrees,
    "out_degree": out_degrees,
    "degree": both_degrees,
    "degree_centrality": deg_centrality,
    "in_degree_centrality": in_deg_centrality,
    "out_degree_centrality": out_deg_centrality,
    "betweenness_approx": bet_centrality,
    "closeness_approx": closeness_approx,
    "pagerank": pagerank,
    "modularity_class": louvain_class,
    "lpa_class": lpa_class,
}
for attribute, values in node_attributes.items():
    nx.set_node_attributes(G, values, attribute)

gephi_path = charts_dir / "google_plus_gephi.gexf"
nx.write_gexf(G, gephi_path)
print(f"Soubor pro Gephi je uložen: {gephi_path}")

fig, axes = plt.subplots(1, 2, figsize=(15, 5))
axes[0].hist(louvain_sizes, bins=20, color='orange', edgecolor='black', log=True)
axes[0].set_title("Louvain - Velikosti komunit")
axes[0].set_xlabel("Velikost komunity")
axes[0].set_ylabel("Počet komunit (log)")
axes[0].grid(True, ls="--", alpha=0.5)

axes[1].hist(lpa_sizes, bins=20, color='teal', edgecolor='black', log=True)
axes[1].set_title("LPA - Velikosti komunit")
axes[1].set_xlabel("Velikost komunity")
axes[1].set_ylabel("Počet komunit (log)")
axes[1].grid(True, ls="--", alpha=0.5)
fig.tight_layout()
fig.savefig(charts_dir / "velikosti_komunit.png", dpi=200)
plt.close(fig)

print(f"Grafy pro ruční vložení do PDF jsou uloženy ve složce: {charts_dir}")