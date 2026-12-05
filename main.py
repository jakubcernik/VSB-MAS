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
# Ignorujeme řádky začínající znakem '%' pomocí parametru comments='%'
G = nx.read_edgelist(file_path, create_using=nx.DiGraph(), nodetype=int, comments='%')

# Základní informace o síti
num_nodes = G.number_of_nodes()
num_edges = G.number_of_edges()
density = nx.density(G)

print(f"Počet vrcholů (N): {num_nodes}")
print(f"Počet hran (M): {num_edges}")
print(f"Hustota sítě (d): {density:.6f}")

# Výpočet stupňů (vzhledem k tomu, že graf je orientovaný, spočteme celkový, vstupní a výstupní stupeň)
in_degrees = dict(G.in_degree())
out_degrees = dict(G.out_degree())
both_degrees = dict(G.degree())

deg_values = list(both_degrees.values())
avg_degree = np.mean(deg_values)
max_degree = np.max(deg_values)

print(f"Průměrný stupeň: {avg_degree:.2f}")
print(f"Maximální stupeň: {max_degree}")

# Uložíme grafy do samostatné složky pro ruční vložení do PDF.
plt.figure(figsize=(10, 5))
plt.hist(deg_values, bins=50, log=True, color='skyblue', edgecolor='black')
plt.title("Distribuce stupňů (logaritmická škála na ose Y)")
plt.xlabel("Stupeň uzlu")
plt.ylabel("Počet uzlů (log)")
plt.grid(True, which="both", ls="--", alpha=0.5)
plt.tight_layout()
plt.savefig(charts_dir / "distribuce_stupnu.png", dpi=200)
plt.close()

# iii. Centrality
# Vzhledem k velikosti sítě (23k+ uzlů) může být výpočet Betweenness a Closeness centrality na celém grafu pomalejší.
# Spočítáme Degree Centrality a pro ilustraci Betweenness/Closeness na největší komponentě nebo aproximací,
# případně na celém grafu, pokud to časově vyhovuje.

print("Počítám Degree Centrality...")
deg_centrality = nx.degree_centrality(G)

print("Počítám In-Degree a Out-Degree Centrality...")
in_deg_centrality = nx.in_degree_centrality(G)
out_deg_centrality = nx.out_degree_centrality(G)

# Pro Betweenness a Closeness použijeme k-samplování (např. 200 uzlů) pro rychly odhad, abychom nečekali příliš dlouho
print("Aproximuji Betweenness Centrality (výběr 200 uzlů)...")
bet_centrality = nx.betweenness_centrality(G, k=200, seed=42)

# Výpis TOP 10 center/hubů
top_degree = sorted(deg_centrality.items(), key=lambda x: x[1], reverse=True)[:10]
top_betweenness = sorted(bet_centrality.items(), key=lambda x: x[1], reverse=True)[:10]

df_centrality = pd.DataFrame({
    'Uzel (Degree)': [x[0] for x in top_degree],
    'Degree Centrality': [x[1] for x in top_degree],
    'Uzel (Betweenness)': [x[0] for x in top_betweenness],
    'Betweenness Centrality (aprox.)': [x[1] for x in top_betweenness]
})

print("\n--- TOP 10 UZLŮ PODLE CENTRALIT ---")
print(df_centrality.to_string(index=False))

# iv. Shlukovací koeficient (Clustering Coefficient - CC) a shlukovací efekt
# Převádíme graf na neorientovaný pro standardní výpočet shlukovacího koeficientu
G_undirected = G.to_undirected()

avg_cc = nx.average_clustering(G_undirected)
print(f"Průměrný shlukovací koeficient (CC) sítě: {avg_cc:.6f}")

# Shlukovací efekt: průměrný CC pro vrcholy daného stupně.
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

# v. Souvislost - počet souvislých komponent a distribuce jejich velikostí
# Jelikož je graf orientovaný, zkoumáme Slabě souvislé komponenty (Weakly Connected Components)
# a Silně souvislé komponenty (Strongly Connected Components)

wcc = list(nx.weakly_connected_components(G))
scc = list(nx.strongly_connected_components(G))

print(f"Počet slabě souvislých komponent: {len(wcc)}")
print(f"Počet silně souvislých komponent: {len(scc)}")

wcc_sizes = [len(c) for c in wcc]
scc_sizes = [len(c) for c in scc]

print(f"Největší slabě souvislá komponenta obsahuje {max(wcc_sizes)} uzlů ({(max(wcc_sizes)/num_nodes)*100:.2f}% sítě).")
print(f"Největší silně souvislá komponenta obsahuje {max(scc_sizes)} uzlů.")

plt.figure(figsize=(10, 5))
plt.hist(wcc_sizes, bins=50, log=True, color='purple', edgecolor='black')
plt.title("Distribuce velikostí slabě souvislých komponent")
plt.xlabel("Velikost komponenty")
plt.ylabel("Počet komponent (log)")
plt.grid(True, which="both", ls="--", alpha=0.5)
plt.tight_layout()
plt.savefig(charts_dir / "velikosti_komponent.png", dpi=200)
plt.close()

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