"""Toplu analiz için internet gerektirmeyen HTML inceleme raporu üretir."""

from html import escape
import json


def write_html(summary, output):
    def text(value):
        return escape(str(value),quote=True)

    def value(number):
        return '—' if number is None else f'{number:.4f}'

    methods = []
    for name, metrics in summary['methods'].items():
        methods.append('<tr>'+''.join(f'<td>{text(item)}</td>' for item in
            (name, f"{metrics['proposal_count']}/{metrics['completed_count']}",
             metrics['analysis_failure_count'], metrics['evaluation_failure_count'],
             value(metrics['precision']), value(metrics['recall']), value(metrics['iou'])))+'</tr>')
    cards = []
    for row in summary['results']:
        metrics = row.get('metrics') or {}
        image_path = output/row['id']/'selection.png'
        image = (f'<a href="{text(row["id"])}/selection.png"><img loading="lazy" '
                 f'src="{text(row["id"])}/selection.png" alt="{text(row["id"])}"></a>'
                 if row['status'] != 'analysis_failed' and image_path.is_file() else '')
        details = []
        for label,key in (('Ayak izi hedef dışı','footprint_non_target_fraction'),
                          ('Ayak izi bilinmeyen','footprint_unknown_fraction'),
                          ('Rota hedef dışı','route_non_target_fraction'),('Rota bilinmeyen','route_unknown_fraction')):
            details.append(f'<li>{label}: {value(metrics.get(key))}</li>')
        for label,key in (('Rota uzunluğu (m)','route_length_m'),('Ağırlıklı maliyet','route_cost_m_equivalent'),
                          ('En yüksek arazi şiddeti','route_max_terrain_risk'),('En az açıklık (m)','route_min_clearance_m')):
            details.append(f'<li>{label}: {value((row.get("route_metrics") or {}).get(key))}</li>')
        errors = ''.join(f'<p class="error">{text(row[key])}</p>' for key in ('error','evaluation_error') if row.get(key))
        diagnostic=(f'<details><summary>Konum ve ayak izi kontrolleri</summary><pre>{text(json.dumps(row["point_checks"],ensure_ascii=False,indent=2))}</pre></details>'
                    if row.get('point_checks') else '')
        cards.append(f'<article><h2>{text(row["id"])}</h2><p>{text(row["status"])}</p>{errors}{image}'
                     f'<ul>{"".join(details)}</ul>{diagnostic}</article>')
    page = '''<!doctype html><html lang="tr"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>RoverSafe karşılaştırması</title><style>
body{font:16px system-ui,sans-serif;margin:24px auto;padding:0 20px;max-width:1400px;background:#101820;color:#e8eef2}
h1,h2{color:#9ee8c3}a{color:#a6dbff}table{border-collapse:collapse;width:100%;margin:24px 0}
td,th{padding:10px;border-bottom:1px solid #42505e;text-align:left}.table{overflow:auto}
.cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,520px),1fr));gap:20px}
article{background:#1a2732;border:1px solid #42505e;border-radius:8px;padding:18px;min-width:0}
img{width:100%;height:auto}h2{font-size:18px;overflow-wrap:anywhere}.error{color:#ffb4ab;overflow-wrap:anywhere}
pre{white-space:pre-wrap;overflow-wrap:anywhere}summary{cursor:pointer}
p{line-height:1.6}li{margin:6px 0}</style>
<h1>RoverSafe görev karşılaştırması</h1>'''
    page += f'<p>{text(summary["protocol"].get("description",""))}</p>'
    page += '<p>Semantik etiket karşılaştırması fiziksel güvenlik doğrulaması değildir. Referans satırlarında '
    page += 'etiketin kendisiyle karşılaştırılması algılayıcı başarısı değildir. Önerisiz görevlerin ayak izi ve rota '
    page += 'ölçümleri boştur; iki yöntemin de öneriden kaçınması otomatik başarı sayılmaz.</p>'
    page += '<p>Öneri sütununun paydası tamamlanan analiz sayısıdır. Bilinmeyen etiketler sınıflandırma '
    page += 'metriklerinden dışlanır; önerilen ayak izi ve rota içindeki oranları ayrıca gösterilir.</p>'
    page += '<p><a href="summary.json">JSON</a> · <a href="summary.csv">CSV</a> · <a href="summary.md">Markdown</a></p>'
    page += '<div class="table"><table><thead><tr><th>Yöntem</th><th>Öneri</th><th>Analiz hatası</th>'
    page += '<th>Ölçüm hatası</th><th>Precision</th><th>Recall</th><th>IoU</th></tr></thead><tbody>'
    page += ''.join(methods)+'</tbody></table></div><div class="cards">'+''.join(cards)+'</div></html>'
    (output/'report.html').write_text(page,encoding='utf-8')
