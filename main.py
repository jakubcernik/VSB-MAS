import networkx as nx
import pandas as pd
import numpy as np
import os
import reportlab
import matplotlib.pyplot as plt
from reportlab.lib.pagesizes import letter
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image, PageBreak
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib import colors
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from networkx.algorithms import community as nx_comm

file_path = 'soc-google-plus.txt'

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

# Vykreslení distribuce stupňů
plt.figure(figsize=(10, 5))
plt.hist(deg_values, bins=50, log=True, color='skyblue', edgecolor='black')
plt.title("Distribuce stupňů (logaritmická škála na ose Y)")
plt.xlabel("Stupeň uzlu")
plt.ylabel("Počet uzlů (log)")
plt.grid(True, which="both", ls="--", alpha=0.5)
plt.show()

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

# Shlukovací efekt: průměrný CC pro vrcholy daného stupně
clustering_per_node = nx.clustering(G_undirected)
degree_per_node = dict(G_undirected.degree())

# Seskupení CC podle stupně
deg_to_cc = {}
for node, deg in degree_per_node.items():
    if deg not in deg_to_cc:
        deg_to_cc[deg] = []
    deg_to_cc[deg].append(clustering_per_node[node])

# Průměrný CC pro každý stupeň
deg_cc_avg = {deg: np.mean(ccs) for deg, ccs in deg_to_cc.items()}

sorted_degrees = sorted(deg_cc_avg.keys())
avg_ccs_by_deg = [deg_cc_avg[d] for d in sorted_degrees]

# Graf pro shlukovací efekt
plt.figure(figsize=(10, 5))
plt.scatter(sorted_degrees, avg_ccs_by_deg, alpha=0.7, color='crimson', edgecolors='none')
plt.xscale('log')
plt.yscale('log')
plt.title("Shlukovací efekt (Průměrný CC vůči stupni uzlu)")
plt.xlabel("Stupeň uzlu (log)")
plt.ylabel("Průměrný shlukovací koeficient (log)")
plt.grid(True, which="both", ls="--", alpha=0.5)
plt.show()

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

# Distribuce velikostí komponent (Slabě souvislých)
plt.figure(figsize=(10, 5))
plt.hist(wcc_sizes, bins=50, log=True, color='purple', edgecolor='black')
plt.title("Distribuce velikostí slabě souvislých komponent (log-log/semi-log)")
plt.xlabel("Velikost komponenty")
plt.ylabel("Počet komponent (log)")
plt.grid(True, which="both", ls="--", alpha=0.5)
plt.show()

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

# Graf distribuce velikostí komunit pro oba algoritmy
fig, axes = plt.subplots(1, 2, figsize=(15, 5))

axes[0].hist(louvain_sizes, bins=20, color='orange', edgecolor='black', log=True)
axes[0].set_title("Louvain - Distribuce velikostí komunit")
axes[0].set_xlabel("Velikost komunity")
axes[0].set_ylabel("Počet komunit (log)")
axes[0].grid(True, ls="--", alpha=0.5)

axes[1].hist(lpa_sizes, bins=20, color='teal', edgecolor='black', log=True)
axes[1].set_title("LPA - Distribuce velikostí komunit")
axes[1].set_xlabel("Velikost komunity")
axes[1].set_ylabel("Počet komunit (log)")
axes[1].grid(True, ls="--", alpha=0.5)

plt.tight_layout()
plt.show()

# --- 1. Export visualizations as temporary image files ---
os.makedirs('/tmp/net_report', exist_ok=True)

# Fig A: Degree Distribution
plt.figure(figsize=(8, 4))
plt.hist(list(dict(G.degree()).values()), bins=50, log=True, color='skyblue', edgecolor='black')
plt.title("Distribuce stupňů (logaritmická škála na ose Y)")
plt.xlabel("Stupeň uzlu")
plt.ylabel("Počet uzlů (log)")
plt.grid(True, which="both", ls="--", alpha=0.5)
plt.tight_layout()
plt.savefig('/tmp/net_report/deg_dist.png', dpi=200)
plt.close()

# Fig B: Clustering Coefficient vs Degree
plt.figure(figsize=(8, 4))
plt.scatter(sorted_degrees, avg_ccs_by_deg, alpha=0.7, color='crimson', edgecolors='none')
plt.xscale('log')
plt.yscale('log')
plt.title("Shlukovací efekt (Průměrný CC vůči stupni uzlu)")
plt.xlabel("Stupeň uzlu (log)")
plt.ylabel("Průměrný shlukovací koeficient (log)")
plt.grid(True, which="both", ls="--", alpha=0.5)
plt.tight_layout()
plt.savefig('/tmp/net_report/clustering_effect.png', dpi=200)
plt.close()

# Fig C: Communities comparison
fig, axes = plt.subplots(1, 2, figsize=(10, 4))
axes[0].hist(louvain_sizes, bins=20, color='orange', edgecolor='black', log=True)
axes[0].set_title("Louvain - Velikost komunit")
axes[0].set_xlabel("Velikost komunity")
axes[0].set_ylabel("Počet komunit (log)")
axes[0].grid(True, ls="--", alpha=0.5)

axes[1].hist(lpa_sizes, bins=20, color='teal', edgecolor='black', log=True)
axes[1].set_title("LPA - Velikost komunit")
axes[1].set_xlabel("Velikost komunity")
axes[1].set_ylabel("Počet komunit (log)")
axes[1].grid(True, ls="--", alpha=0.5)
plt.tight_layout()
plt.savefig('/tmp/net_report/communities.png', dpi=200)
plt.close()

# --- 2. Build the PDF Document ---
pdf_path = "Analiza_Socialni_Site_Report.pdf"
doc = SimpleDocTemplate(pdf_path, pagesize=letter,
                        rightMargin=40, leftMargin=40, topMargin=40, bottomMargin=40)

windows_font_dir = os.path.join(os.environ.get("WINDIR", r"C:\Windows"), "Fonts")
bundled_font_dir = os.path.join(os.path.dirname(reportlab.__file__), "fonts")
font_candidates = [
    (os.path.join(windows_font_dir, "arial.ttf"), os.path.join(windows_font_dir, "arialbd.ttf")),
    ("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
     "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"),
    (os.path.join(bundled_font_dir, "Vera.ttf"), os.path.join(bundled_font_dir, "VeraBd.ttf")),
]
font_paths = next(
    ((regular, bold) for regular, bold in font_candidates
     if os.path.isfile(regular) and os.path.isfile(bold)),
    None,
)
if font_paths is None:
    raise FileNotFoundError("No suitable regular and bold TrueType fonts were found.")

pdfmetrics.registerFont(TTFont("ReportFont", font_paths[0]))
pdfmetrics.registerFont(TTFont("ReportFont-Bold", font_paths[1]))
pdfmetrics.registerFontFamily(
    "ReportFont", normal="ReportFont", bold="ReportFont-Bold",
    italic="ReportFont", boldItalic="ReportFont-Bold",
)

styles = getSampleStyleSheet()
title_style = ParagraphStyle(
    'ReportTitle',
    parent=styles['Heading1'],
    fontName="ReportFont-Bold",
    fontSize=22,
    leading=26,
    textColor=colors.HexColor('#1A365D'),
    spaceAfter=15
)
h1_style = ParagraphStyle(
    'Heading1_Custom',
    parent=styles['Heading2'],
    fontName="ReportFont-Bold",
    fontSize=14,
    leading=18,
    textColor=colors.HexColor('#2B6CB0'),
    spaceBefore=12,
    spaceAfter=8,
    keepWithNext=True
)
body_style = ParagraphStyle(
    'Body_Custom',
    parent=styles['Normal'],
    fontName="ReportFont",
    fontSize=10,
    leading=14,
    spaceAfter=6
)

story = []

# --- Title Page / Header ---
story.append(Paragraph("Analýza sociální sítě Google+", title_style))
story.append(Paragraph("<b>Autor:</b> Výzkumný Analytik<br/><b>Metodika:</b> NetworkX & Python PDF Generator", body_style))
story.append(Spacer(1, 15))

# --- Section 1 ---
story.append(Paragraph("1. Popis datového souboru", h1_style))
story.append(Paragraph(
    "Tento report se zabývá strukturální analýzou sociální sítě získané z platformy Google+ (soubor <code>soc-gplus.edges</code>). "
    "Jedná se o orientovaný graf, kde vrcholy (uzly) reprezentují uživatele a orientované hrany představují vztahy sledování (follow) mezi nimi. "
    "Datový soubor zachycuje reálnou topologii sociálních kruhů a vazeb.",
    body_style
))

# --- Section 2: Basic Stats ---
story.append(Paragraph("2. Základní síťové statistiky", h1_style))
stats_data = [
    ["Metrika", "Hodnota"],
    ["Počet vrcholů (N)", f"{num_nodes}"],
    ["Počet hran (M)", f"{num_edges}"],
    ["Hustota sítě", f"{density:.6f}"],
    ["Průměrný stupeň", f"{avg_degree:.2f}"],
    ["Maximální stupeň", f"{max_degree}"],
    ["Průměrný shlukovací koeficient (CC)", f"{avg_cc:.6f}"]
]
t_stats = Table(stats_data, colWidths=[250, 150])
t_stats.setStyle(TableStyle([
    ('BACKGROUND', (0,0), (-1,0), colors.HexColor('#2B6CB0')),
    ('TEXTCOLOR', (0,0), (-1,0), colors.whitesmoke),
    ('ALIGN', (0,0), (-1,-1), 'LEFT'),
    ('FONTNAME', (0,0), (-1,0), 'ReportFont-Bold'),
    ('FONTNAME', (0,1), (-1,-1), 'ReportFont'),
    ('BOTTOMPADDING', (0,0), (-1,0), 6),
    ('BACKGROUND', (0,1), (-1,-1), colors.HexColor('#F7FAFC')),
    ('GRID', (0,0), (-1,-1), 0.5, colors.HexColor('#E2E8F0')),
    ('ROWBACKGROUNDS', (0,1), (-1,-1), [colors.white, colors.HexColor('#F7FAFC')])
]))
story.append(t_stats)
story.append(Spacer(1, 15))

# --- Section 3: Centralities ---
story.append(Paragraph("3. Analýza Centralit (Top 5 Hubů)", h1_style))
cent_data = [["Pořadí", "Uzel (Degree)", "Degree Centrality"]]
for idx, (node_id, val) in enumerate(top_degree[:5]):
    cent_data.append([str(idx+1), str(node_id), f"{val:.5f}"])
t_cent = Table(cent_data, colWidths=[80, 160, 160])
t_cent.setStyle(TableStyle([
    ('BACKGROUND', (0,0), (-1,0), colors.HexColor('#4A5568')),
    ('TEXTCOLOR', (0,0), (-1,0), colors.whitesmoke),
    ('ALIGN', (0,0), (-1,-1), 'CENTER'),
    ('FONTNAME', (0,0), (-1,0), 'ReportFont-Bold'),
    ('FONTNAME', (0,1), (-1,-1), 'ReportFont'),
    ('GRID', (0,0), (-1,-1), 0.5, colors.HexColor('#CBD5E0')),
]))
story.append(t_cent)
story.append(Spacer(1, 15))

# Add Degree Distribution Image
story.append(Paragraph("<b>Distribuce stupňů:</b>", body_style))
story.append(Image('/tmp/net_report/deg_dist.png', width=450, height=225))
story.append(PageBreak())

# --- Page 2 ---
story.append(Paragraph("4. Shlukování a Komponenty souvislosti", h1_style))
story.append(Paragraph(
    f"Slabě souvislé komponenty: <b>{len(wcc)}</b>. Největší komponenta pokrývá <b>{max(wcc_sizes) / num_nodes * 100:.2f}%</b> sítě. "
    f"Silně souvislé komponenty: <b>{len(scc)}</b>, což poukazuje na silnou orientovanost sítě bez vzájemné reciprocity u většiny uzlů.",
    body_style
))
story.append(Image('/tmp/net_report/clustering_effect.png', width=420, height=210))
story.append(Spacer(1, 10))

# --- Section 5: Communities ---
story.append(Paragraph("5. Detekce Komunit", h1_style))
story.append(Paragraph(
    f"Provedli jsme detekci komunit pomocí dvou přístupů:<br/>"
    f"1) <b>Louvainova Metoda</b>: nalezla <b>{len(louvain_communities)}</b> komunit s modularitou <b>{louvain_modularity:.4f}</b>.<br/>"
    f"2) <b>Asynchronní LPA (Label Propagation)</b>: nalezla <b>{len(lpa_communities)}</b> komunit s modularitou <b>{lpa_modularity:.4f}</b>.<br/>"
    f"Vyšší modularita Louvainovy metody naznačuje její lepší schopnost identifikovat hustě propojené sociální bubliny.",
    body_style
))
story.append(Image('/tmp/net_report/communities.png', width=420, height=180))
story.append(Spacer(1, 10))

# Build a document
doc.build(story)
print("PDF Report byl úspěšně vygenerován a uložen do: Analiza_Socialni_Site_Report.pdf")