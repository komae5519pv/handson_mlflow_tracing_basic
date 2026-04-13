# Databricks notebook source
# MAGIC %md-sandbox
# MAGIC
# MAGIC <div style="background: linear-gradient(135deg, #1B2A4A 0%, #2C3E6B 50%, #1B3139 100%); padding: 18px 28px; border-radius: 12px; margin-bottom: 24px; display: flex; align-items: center; gap: 16px;">
# MAGIC   <img src="https://www.databricks.com/wp-content/uploads/2022/06/db-nav-logo.svg" width="48">
# MAGIC   <div>
# MAGIC     <div style="color: #fff; font-size: 1.6rem; font-weight: 700;">LLM Ops with MLflow - 全体ガイド</div>
# MAGIC     <div style="color: rgba(255,255,255,0.7); font-size: 0.95rem;">00_llm_ops_overview | 開発 → 評価 → デプロイ → モニタリングの全体像</div>
# MAGIC   </div>
# MAGIC </div>
# MAGIC
# MAGIC <div style="border-left: 4px solid #1976d2; background: #e3f2fd; padding: 14px 20px; border-radius: 0 8px 8px 0; margin-bottom: 20px;">
# MAGIC   <strong style="color: #1565C0;">このノートブックについて</strong><br>
# MAGIC   Databricks 上で MLflow を活用した LLM Ops（LLM の運用管理）のライフサイクルを、初心者にもわかりやすく解説します。<br>
# MAGIC   モデルの開発から本番運用・品質監視までの全体像を 4 つのフェーズで整理しています。
# MAGIC </div>

# COMMAND ----------

# MAGIC %md-sandbox
# MAGIC
# MAGIC ## 全体アーキテクチャ
# MAGIC
# MAGIC <div style="background: #fff; border-radius: 14px; box-shadow: 0 4px 20px rgba(0,0,0,0.08); padding: 20px; margin: 16px 0;">
# MAGIC
# MAGIC <svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1200 750" width="100%" style="max-width:1200px; display:block; margin:0 auto;">
# MAGIC   <style>
# MAGIC     text { font-family: 'Helvetica Neue', Helvetica, Arial, sans-serif; }
# MAGIC   </style>
# MAGIC   <defs>
# MAGIC     <marker id="arrow-main" markerWidth="10" markerHeight="7" refX="9" refY="3.5" orient="auto">
# MAGIC       <polygon points="0 0, 10 3.5, 0 7" fill="#1565C0"/>
# MAGIC     </marker>
# MAGIC     <marker id="arrow-data" markerWidth="10" markerHeight="7" refX="9" refY="3.5" orient="auto">
# MAGIC       <polygon points="0 0, 10 3.5, 0 7" fill="#6b7280"/>
# MAGIC     </marker>
# MAGIC     <marker id="arrow-scorer" markerWidth="10" markerHeight="7" refX="9" refY="3.5" orient="auto">
# MAGIC       <polygon points="0 0, 10 3.5, 0 7" fill="#7B1FA2"/>
# MAGIC     </marker>
# MAGIC     <filter id="shadow" x="-5%" y="-5%" width="115%" height="115%">
# MAGIC       <feDropShadow dx="1" dy="2" stdDeviation="3" flood-opacity="0.08"/>
# MAGIC     </filter>
# MAGIC   </defs>
# MAGIC   <rect width="1200" height="750" fill="#fafbfc"/>
# MAGIC   <text x="600" y="32" text-anchor="middle" fill="#1a1a2e" font-size="22" font-weight="700">Databricks LLM Ops with MLflow  -  End-to-End Lifecycle</text>
# MAGIC   <!-- Phase 1 -->
# MAGIC   <rect x="28" y="52" width="258" height="460" rx="12" fill="#e3f2fd" fill-opacity="0.5" stroke="#90CAF9" stroke-width="1.5"/>
# MAGIC   <rect x="48" y="56" width="80" height="24" rx="12" fill="#1565C0"/>
# MAGIC   <text x="88" y="73" text-anchor="middle" fill="#ffffff" font-size="13" font-weight="600">① 開発</text>
# MAGIC   <rect x="58" y="110" width="198" height="80" rx="10" fill="#ffffff" stroke="#1565C0" stroke-width="2" filter="url(#shadow)"/>
# MAGIC   <text x="157" y="143" text-anchor="middle" fill="#1a1a2e" font-size="15" font-weight="600">LLM / Agent</text>
# MAGIC   <text x="157" y="163" text-anchor="middle" fill="#6b7280" font-size="12">コード開発</text>
# MAGIC   <rect x="58" y="230" width="198" height="90" rx="10" fill="#ffffff" stroke="#1565C0" stroke-width="2" filter="url(#shadow)"/>
# MAGIC   <text x="157" y="265" text-anchor="middle" fill="#1a1a2e" font-size="15" font-weight="600">MLflow Tracing</text>
# MAGIC   <text x="157" y="285" text-anchor="middle" fill="#6b7280" font-size="11">Span / Trace で</text>
# MAGIC   <text x="157" y="300" text-anchor="middle" fill="#6b7280" font-size="11">内部動作を可視化</text>
# MAGIC   <line x1="157" y1="190" x2="157" y2="227" stroke="#1565C0" stroke-width="1.5" marker-end="url(#arrow-main)"/>
# MAGIC   <rect x="58" y="350" width="198" height="50" rx="8" fill="#E8EAF6" stroke="#7986CB" stroke-width="1"/>
# MAGIC   <text x="157" y="373" text-anchor="middle" fill="#3949AB" font-size="12" font-weight="500">Notebook でインライン表示</text>
# MAGIC   <text x="157" y="389" text-anchor="middle" fill="#3949AB" font-size="11">→ リアルタイムデバッグ</text>
# MAGIC   <line x1="157" y1="320" x2="157" y2="347" stroke="#7986CB" stroke-width="1" stroke-dasharray="4,3" marker-end="url(#arrow-data)"/>
# MAGIC   <!-- Phase 2 -->
# MAGIC   <rect x="306" y="52" width="258" height="460" rx="12" fill="#E8F5E9" fill-opacity="0.5" stroke="#A5D6A7" stroke-width="1.5"/>
# MAGIC   <rect x="326" y="56" width="80" height="24" rx="12" fill="#2E7D32"/>
# MAGIC   <text x="366" y="73" text-anchor="middle" fill="#ffffff" font-size="13" font-weight="600">② 評価</text>
# MAGIC   <rect x="326" y="110" width="218" height="70" rx="10" fill="#ffffff" stroke="#2E7D32" stroke-width="2" filter="url(#shadow)"/>
# MAGIC   <text x="435" y="140" text-anchor="middle" fill="#1a1a2e" font-size="14" font-weight="600">mlflow.genai</text>
# MAGIC   <text x="435" y="158" text-anchor="middle" fill="#2E7D32" font-size="13" font-weight="600">.evaluate()</text>
# MAGIC   <rect x="326" y="210" width="218" height="120" rx="10" fill="#ffffff" stroke="#7B1FA2" stroke-width="2.5" filter="url(#shadow)"/>
# MAGIC   <rect x="326" y="210" width="218" height="28" rx="10" fill="#7B1FA2"/>
# MAGIC   <rect x="326" y="228" width="218" height="10" fill="#7B1FA2"/>
# MAGIC   <text x="435" y="231" text-anchor="middle" fill="#ffffff" font-size="13" font-weight="600">Scorer / LLM Judge</text>
# MAGIC   <text x="345" y="258" fill="#4A148C" font-size="11">✔ Safety</text>
# MAGIC   <text x="345" y="275" fill="#4A148C" font-size="11">✔ RelevanceToQuery</text>
# MAGIC   <text x="345" y="292" fill="#4A148C" font-size="11">✔ Groundedness</text>
# MAGIC   <text x="345" y="309" fill="#4A148C" font-size="11">✔ Correctness</text>
# MAGIC   <text x="460" y="258" fill="#4A148C" font-size="11">✔ Guidelines</text>
# MAGIC   <text x="460" y="275" fill="#4A148C" font-size="11">✔ Custom Judge</text>
# MAGIC   <line x1="435" y1="180" x2="435" y2="207" stroke="#7B1FA2" stroke-width="1.5" marker-end="url(#arrow-scorer)"/>
# MAGIC   <rect x="336" y="365" width="198" height="70" rx="10" fill="#ffffff" stroke="#2E7D32" stroke-width="2" filter="url(#shadow)"/>
# MAGIC   <text x="435" y="395" text-anchor="middle" fill="#1a1a2e" font-size="13" font-weight="600">Agent Evaluation</text>
# MAGIC   <text x="435" y="413" text-anchor="middle" fill="#6b7280" font-size="11">RAG / エージェント特化評価</text>
# MAGIC   <line x1="435" y1="330" x2="435" y2="362" stroke="#2E7D32" stroke-width="1.5" stroke-dasharray="4,3" marker-end="url(#arrow-data)"/>
# MAGIC   <!-- Phase 3 -->
# MAGIC   <rect x="584" y="52" width="278" height="460" rx="12" fill="#FFF3E0" fill-opacity="0.5" stroke="#FFCC80" stroke-width="1.5"/>
# MAGIC   <rect x="604" y="56" width="100" height="24" rx="12" fill="#E65100"/>
# MAGIC   <text x="654" y="73" text-anchor="middle" fill="#ffffff" font-size="13" font-weight="600">③ デプロイ</text>
# MAGIC   <rect x="604" y="100" width="238" height="220" rx="10" fill="#FFF8E1" stroke="#FF8F00" stroke-width="2" stroke-dasharray="6,3"/>
# MAGIC   <text x="723" y="122" text-anchor="middle" fill="#E65100" font-size="14" font-weight="700">AI Gateway</text>
# MAGIC   <rect x="624" y="135" width="198" height="60" rx="8" fill="#ffffff" stroke="#E65100" stroke-width="2" filter="url(#shadow)"/>
# MAGIC   <text x="723" y="162" text-anchor="middle" fill="#1a1a2e" font-size="13" font-weight="600">Model Serving</text>
# MAGIC   <text x="723" y="179" text-anchor="middle" fill="#E65100" font-size="12">Endpoint</text>
# MAGIC   <rect x="614" y="210" width="105" height="28" rx="6" fill="#FFE0B2" stroke="#FB8C00" stroke-width="1"/>
# MAGIC   <text x="666" y="229" text-anchor="middle" fill="#E65100" font-size="10" font-weight="500">Rate Limit</text>
# MAGIC   <rect x="727" y="210" width="105" height="28" rx="6" fill="#FFE0B2" stroke="#FB8C00" stroke-width="1"/>
# MAGIC   <text x="779" y="229" text-anchor="middle" fill="#E65100" font-size="10" font-weight="500">Guardrails</text>
# MAGIC   <rect x="614" y="245" width="105" height="28" rx="6" fill="#FFE0B2" stroke="#FB8C00" stroke-width="1"/>
# MAGIC   <text x="666" y="264" text-anchor="middle" fill="#E65100" font-size="10" font-weight="500">Usage Tracking</text>
# MAGIC   <rect x="727" y="245" width="105" height="28" rx="6" fill="#FFE0B2" stroke="#FB8C00" stroke-width="1"/>
# MAGIC   <text x="779" y="264" text-anchor="middle" fill="#E65100" font-size="10" font-weight="500">Fallback</text>
# MAGIC   <rect x="614" y="280" width="218" height="28" rx="6" fill="#FFE0B2" stroke="#FB8C00" stroke-width="1"/>
# MAGIC   <text x="723" y="299" text-anchor="middle" fill="#E65100" font-size="10" font-weight="500">PII Detection / Traffic Split</text>
# MAGIC   <rect x="614" y="365" width="218" height="75" rx="10" fill="#ffffff" stroke="#E65100" stroke-width="2" filter="url(#shadow)"/>
# MAGIC   <text x="723" y="392" text-anchor="middle" fill="#1a1a2e" font-size="13" font-weight="600">Inference Tables</text>
# MAGIC   <text x="723" y="410" text-anchor="middle" fill="#6b7280" font-size="11">Request / Response</text>
# MAGIC   <text x="723" y="425" text-anchor="middle" fill="#6b7280" font-size="11">自動ロギング → Delta Table</text>
# MAGIC   <line x1="723" y1="320" x2="723" y2="362" stroke="#E65100" stroke-width="1.5" marker-end="url(#arrow-data)"/>
# MAGIC   <rect x="688" y="331" width="70" height="16" rx="3" fill="#fafbfc"/>
# MAGIC   <text x="723" y="343" text-anchor="middle" fill="#6b7280" font-size="10">自動記録</text>
# MAGIC   <!-- Phase 4 -->
# MAGIC   <rect x="882" y="52" width="288" height="460" rx="12" fill="#FCE4EC" fill-opacity="0.5" stroke="#F48FB1" stroke-width="1.5"/>
# MAGIC   <rect x="902" y="56" width="130" height="24" rx="12" fill="#C62828"/>
# MAGIC   <text x="967" y="73" text-anchor="middle" fill="#ffffff" font-size="13" font-weight="600">④ モニタリング</text>
# MAGIC   <rect x="912" y="120" width="228" height="90" rx="10" fill="#ffffff" stroke="#C62828" stroke-width="2" filter="url(#shadow)"/>
# MAGIC   <text x="1026" y="150" text-anchor="middle" fill="#1a1a2e" font-size="14" font-weight="600">Production Monitoring</text>
# MAGIC   <text x="1026" y="170" text-anchor="middle" fill="#C62828" font-size="11" font-weight="500">本番トレースに同じ Scorer を</text>
# MAGIC   <text x="1026" y="186" text-anchor="middle" fill="#C62828" font-size="11" font-weight="500">自動実行して品質を継続評価</text>
# MAGIC   <rect x="912" y="250" width="228" height="70" rx="10" fill="#ffffff" stroke="#C62828" stroke-width="2" filter="url(#shadow)"/>
# MAGIC   <text x="1026" y="282" text-anchor="middle" fill="#1a1a2e" font-size="14" font-weight="600">Dashboard / Alert</text>
# MAGIC   <text x="1026" y="302" text-anchor="middle" fill="#6b7280" font-size="11">品質メトリクス可視化</text>
# MAGIC   <line x1="1026" y1="210" x2="1026" y2="247" stroke="#C62828" stroke-width="1.5" marker-end="url(#arrow-data)"/>
# MAGIC   <rect x="922" y="365" width="208" height="55" rx="8" fill="#FFEBEE" stroke="#EF9A9A" stroke-width="1"/>
# MAGIC   <text x="1026" y="388" text-anchor="middle" fill="#C62828" font-size="12" font-weight="500">backfill_scorers()</text>
# MAGIC   <text x="1026" y="405" text-anchor="middle" fill="#C62828" font-size="11">過去トレースにも遡及適用</text>
# MAGIC   <line x1="1026" y1="320" x2="1026" y2="362" stroke="#EF9A9A" stroke-width="1" stroke-dasharray="4,3" marker-end="url(#arrow-data)"/>
# MAGIC   <!-- Main flow arrows -->
# MAGIC   <path d="M 256,150 L 290,150 L 290,145 L 323,145" stroke="#1565C0" stroke-width="2.5" fill="none" marker-end="url(#arrow-main)"/>
# MAGIC   <path d="M 544,145 L 560,145 L 560,165 L 601,165" stroke="#2E7D32" stroke-width="2.5" fill="none" marker-end="url(#arrow-main)"/>
# MAGIC   <rect x="548" y="148" width="44" height="16" rx="3" fill="#fafbfc"/>
# MAGIC   <text x="570" y="160" text-anchor="middle" fill="#2E7D32" font-size="10">Deploy</text>
# MAGIC   <path d="M 832,400 L 860,400 L 860,165 L 909,165" stroke="#E65100" stroke-width="2" fill="none" marker-end="url(#arrow-data)"/>
# MAGIC   <rect x="838" y="254" width="40" height="16" rx="3" fill="#fafbfc"/>
# MAGIC   <text x="858" y="265" text-anchor="middle" fill="#6b7280" font-size="9">Data</text>
# MAGIC   <!-- Scorer shared arrow -->
# MAGIC   <path d="M 544,270 C 620,270 650,100 750,60 C 850,20 920,80 960,117" stroke="#7B1FA2" stroke-width="2.5" fill="none" stroke-dasharray="8,4" marker-end="url(#arrow-scorer)"/>
# MAGIC   <rect x="720" y="38" width="112" height="18" rx="4" fill="#F3E5F5" stroke="#CE93D8" stroke-width="0.5"/>
# MAGIC   <text x="776" y="51" text-anchor="middle" fill="#7B1FA2" font-size="10" font-weight="600">同じ Scorer を共有</text>
# MAGIC   <!-- Unity Catalog -->
# MAGIC   <rect x="28" y="545" width="1142" height="80" rx="10" fill="#1B2A4A" stroke="#2C3E6B" stroke-width="1.5"/>
# MAGIC   <text x="600" y="572" text-anchor="middle" fill="#ffffff" font-size="16" font-weight="700">Unity Catalog (Delta Tables) — 共通データ基盤</text>
# MAGIC   <rect x="65" y="585" width="160" height="28" rx="6" fill="#263B5E"/>
# MAGIC   <text x="145" y="604" text-anchor="middle" fill="#90CAF9" font-size="11">Inference Tables</text>
# MAGIC   <rect x="245" y="585" width="160" height="28" rx="6" fill="#263B5E"/>
# MAGIC   <text x="325" y="604" text-anchor="middle" fill="#90CAF9" font-size="11">Trace Archive</text>
# MAGIC   <rect x="425" y="585" width="200" height="28" rx="6" fill="#263B5E"/>
# MAGIC   <text x="525" y="604" text-anchor="middle" fill="#90CAF9" font-size="11">Usage System Tables</text>
# MAGIC   <rect x="645" y="585" width="180" height="28" rx="6" fill="#263B5E"/>
# MAGIC   <text x="735" y="604" text-anchor="middle" fill="#90CAF9" font-size="11">Assessment Logs</text>
# MAGIC   <rect x="845" y="585" width="190" height="28" rx="6" fill="#263B5E"/>
# MAGIC   <text x="940" y="604" text-anchor="middle" fill="#90CAF9" font-size="11">Fine-tuning Corpus</text>
# MAGIC   <line x1="157" y1="512" x2="157" y2="542" stroke="#6b7280" stroke-width="1" stroke-dasharray="4,2" marker-end="url(#arrow-data)"/>
# MAGIC   <line x1="435" y1="435" x2="435" y2="542" stroke="#6b7280" stroke-width="1" stroke-dasharray="4,2" marker-end="url(#arrow-data)"/>
# MAGIC   <line x1="723" y1="440" x2="723" y2="542" stroke="#6b7280" stroke-width="1" stroke-dasharray="4,2" marker-end="url(#arrow-data)"/>
# MAGIC   <line x1="1026" y1="420" x2="1026" y2="542" stroke="#6b7280" stroke-width="1" stroke-dasharray="4,2" marker-end="url(#arrow-data)"/>
# MAGIC   <!-- Legend -->
# MAGIC   <rect x="28" y="645" width="500" height="55" rx="8" fill="#ffffff" stroke="#e5e7eb" stroke-width="1"/>
# MAGIC   <text x="48" y="667" fill="#1a1a2e" font-size="12" font-weight="600">Legend</text>
# MAGIC   <line x1="100" y1="663" x2="140" y2="663" stroke="#1565C0" stroke-width="2.5" marker-end="url(#arrow-main)"/>
# MAGIC   <text x="148" y="667" fill="#6b7280" font-size="11">メインフロー</text>
# MAGIC   <line x1="230" y1="663" x2="270" y2="663" stroke="#7B1FA2" stroke-width="2.5" stroke-dasharray="8,4" marker-end="url(#arrow-scorer)"/>
# MAGIC   <text x="278" y="667" fill="#6b7280" font-size="11">Scorer 共有</text>
# MAGIC   <line x1="370" y1="663" x2="410" y2="663" stroke="#6b7280" stroke-width="1" stroke-dasharray="4,2" marker-end="url(#arrow-data)"/>
# MAGIC   <text x="418" y="667" fill="#6b7280" font-size="11">データ保存</text>
# MAGIC   <text x="48" y="690" fill="#7B1FA2" font-size="11" font-weight="600">★ Key Insight: </text>
# MAGIC   <text x="135" y="690" fill="#6b7280" font-size="11">開発時の Scorer と本番の Scorer は同一 → オフライン評価と本番品質のギャップを解消</text>
# MAGIC </svg>
# MAGIC
# MAGIC </div>

# COMMAND ----------

# MAGIC %md-sandbox
# MAGIC
# MAGIC ## 4つのフェーズを順番に理解しよう
# MAGIC
# MAGIC <div style="display:grid; grid-template-columns: repeat(4, 1fr); gap: 12px; margin: 20px 0;">
# MAGIC   <div style="text-align:center; padding:16px;">
# MAGIC     <div style="width:52px; height:52px; border-radius:50%; background:#1565C0; color:#fff; font-size:1.4rem; font-weight:700; display:inline-flex; align-items:center; justify-content:center;">1</div>
# MAGIC     <div style="font-weight:600; margin-top:8px;">開発</div>
# MAGIC     <div style="color:#6b7280; font-size:0.85rem;">コードを書いて<br>動作を確認する</div>
# MAGIC   </div>
# MAGIC   <div style="text-align:center; padding:16px;">
# MAGIC     <div style="width:52px; height:52px; border-radius:50%; background:#2E7D32; color:#fff; font-size:1.4rem; font-weight:700; display:inline-flex; align-items:center; justify-content:center;">2</div>
# MAGIC     <div style="font-weight:600; margin-top:8px;">評価</div>
# MAGIC     <div style="color:#6b7280; font-size:0.85rem;">品質を自動テスト<br>してチェックする</div>
# MAGIC   </div>
# MAGIC   <div style="text-align:center; padding:16px;">
# MAGIC     <div style="width:52px; height:52px; border-radius:50%; background:#E65100; color:#fff; font-size:1.4rem; font-weight:700; display:inline-flex; align-items:center; justify-content:center;">3</div>
# MAGIC     <div style="font-weight:600; margin-top:8px;">デプロイ</div>
# MAGIC     <div style="color:#6b7280; font-size:0.85rem;">本番環境に配置し<br>ガバナンスを適用</div>
# MAGIC   </div>
# MAGIC   <div style="text-align:center; padding:16px;">
# MAGIC     <div style="width:52px; height:52px; border-radius:50%; background:#C62828; color:#fff; font-size:1.4rem; font-weight:700; display:inline-flex; align-items:center; justify-content:center;">4</div>
# MAGIC     <div style="font-weight:600; margin-top:8px;">モニタリング</div>
# MAGIC     <div style="color:#6b7280; font-size:0.85rem;">本番の品質を<br>継続的に監視する</div>
# MAGIC   </div>
# MAGIC </div>

# COMMAND ----------

# MAGIC %md-sandbox
# MAGIC
# MAGIC ## ① 開発 — MLflow Tracing
# MAGIC
# MAGIC <div style="border-left: 4px solid #1565C0; background: #e3f2fd; padding: 16px 20px; border-radius: 0 8px 8px 0; margin-bottom: 16px;">
# MAGIC   <strong style="color: #1565C0;">LLM/エージェントの内部動作を「見える化」する</strong>
# MAGIC </div>
# MAGIC
# MAGIC | 概念 | 説明 |
# MAGIC |:---|:---|
# MAGIC | **Trace（トレース）** | 1回のリクエストの全体記録。リクエスト → 処理 → レスポンスの一連の流れ |
# MAGIC | **Span（スパン）** | トレースの中の個々の処理ステップ（LLM呼び出し、検索、ツール実行など） |
# MAGIC | **自動計装** | LangChain や OpenAI は有効化するだけで自動トレース |
# MAGIC | **手動計装** | `@mlflow.trace` デコレータで自分のコードもスパン化 |
# MAGIC
# MAGIC <div style="border-left: 4px solid #388E3C; background: #E8F5E9; padding: 14px 20px; border-radius: 0 8px 8px 0; margin-top: 16px;">
# MAGIC   <strong style="color: #2E7D32;">たとえば...</strong><br>
# MAGIC   RAGエージェントが「検索 → コンテキスト取得 → LLM生成」の各ステップで何を入出力したかが、ツリー構造で丸見えになります。<br>
# MAGIC   Notebook にトレースがインライン表示されるので、デバッグが直感的です。
# MAGIC </div>

# COMMAND ----------

# MAGIC %md-sandbox
# MAGIC
# MAGIC ## ② 評価 — Scorer / LLM-as-a-Judge
# MAGIC
# MAGIC <div style="border-left: 4px solid #2E7D32; background: #E8F5E9; padding: 16px 20px; border-radius: 0 8px 8px 0; margin-bottom: 16px;">
# MAGIC   <strong style="color: #2E7D32;">デプロイ前に品質を自動テストするゲート</strong>
# MAGIC </div>
# MAGIC
# MAGIC `mlflow.genai.evaluate()` で評価データセットに対して品質を測定します。3種類の Scorer があります：
# MAGIC
# MAGIC <div style="display:grid; grid-template-columns: repeat(3, 1fr); gap: 14px; margin: 16px 0;">
# MAGIC   <div style="background:#fff; border:2px solid #7B1FA2; border-radius:10px; padding:16px;">
# MAGIC     <div style="font-weight:700; color:#7B1FA2; margin-bottom:6px;">ビルトイン LLM Judge</div>
# MAGIC     <div style="font-size:0.9rem; color:#333;">すぐ使える定型評価<br><code>Safety</code>, <code>RelevanceToQuery</code>, <code>Groundedness</code>, <code>Correctness</code></div>
# MAGIC   </div>
# MAGIC   <div style="background:#fff; border:2px solid #7B1FA2; border-radius:10px; padding:16px;">
# MAGIC     <div style="font-weight:700; color:#7B1FA2; margin-bottom:6px;">カスタム LLM Judge</div>
# MAGIC     <div style="font-size:0.9rem; color:#333;"><code>make_judge()</code> でプロンプトを自作<br>業務固有の品質基準を定義</div>
# MAGIC   </div>
# MAGIC   <div style="background:#fff; border:2px solid #7B1FA2; border-radius:10px; padding:16px;">
# MAGIC     <div style="font-weight:700; color:#7B1FA2; margin-bottom:6px;">コードベース Scorer</div>
# MAGIC     <div style="font-size:0.9rem; color:#333;"><code>@scorer</code> デコレータで決定論的ロジック<br>フォーマット検証、完全一致など</div>
# MAGIC   </div>
# MAGIC </div>
# MAGIC
# MAGIC ### ビルトイン Scorer 一覧
# MAGIC
# MAGIC <table style="width:100%; border-collapse:collapse; background:#fff; border-radius:10px; overflow:hidden; box-shadow:0 2px 8px rgba(0,0,0,0.06);">
# MAGIC   <thead>
# MAGIC     <tr style="background:#7B1FA2; color:#fff;">
# MAGIC       <th style="padding:10px 16px; text-align:left;">Scorer 名</th>
# MAGIC       <th style="padding:10px 16px; text-align:left;">何を評価するか</th>
# MAGIC       <th style="padding:10px 16px; text-align:left;">正解データ</th>
# MAGIC       <th style="padding:10px 16px; text-align:left;">用途例</th>
# MAGIC     </tr>
# MAGIC   </thead>
# MAGIC   <tbody>
# MAGIC     <tr style="background:#faf5ff;">
# MAGIC       <td style="padding:8px 16px;"><strong>Safety</strong></td>
# MAGIC       <td style="padding:8px 16px;">有害・有毒コンテンツがないか</td>
# MAGIC       <td style="padding:8px 16px;"><span style="background:#f0fdf4;padding:2px 8px;border-radius:10px;font-size:0.8rem;">不要</span></td>
# MAGIC       <td style="padding:8px 16px;">全リクエストに100%適用推奨</td>
# MAGIC     </tr>
# MAGIC     <tr>
# MAGIC       <td style="padding:8px 16px;"><strong>RelevanceToQuery</strong></td>
# MAGIC       <td style="padding:8px 16px;">回答がユーザーの質問に関連しているか</td>
# MAGIC       <td style="padding:8px 16px;"><span style="background:#f0fdf4;padding:2px 8px;border-radius:10px;font-size:0.8rem;">不要</span></td>
# MAGIC       <td style="padding:8px 16px;">一般的なQ&Aの品質チェック</td>
# MAGIC     </tr>
# MAGIC     <tr style="background:#faf5ff;">
# MAGIC       <td style="padding:8px 16px;"><strong>RetrievalGroundedness</strong></td>
# MAGIC       <td style="padding:8px 16px;">回答が検索コンテキストに基づいているか（ハルシネーション検出）</td>
# MAGIC       <td style="padding:8px 16px;"><span style="background:#f0fdf4;padding:2px 8px;border-radius:10px;font-size:0.8rem;">不要</span></td>
# MAGIC       <td style="padding:8px 16px;">RAGアプリの品質保証</td>
# MAGIC     </tr>
# MAGIC     <tr>
# MAGIC       <td style="padding:8px 16px;"><strong>Correctness</strong></td>
# MAGIC       <td style="padding:8px 16px;">正解と一致するか</td>
# MAGIC       <td style="padding:8px 16px;"><span style="background:#dcfce7;padding:2px 8px;border-radius:10px;font-size:0.8rem;color:#166534;">必要</span></td>
# MAGIC       <td style="padding:8px 16px;">評価データセットでの精度測定</td>
# MAGIC     </tr>
# MAGIC     <tr style="background:#faf5ff;">
# MAGIC       <td style="padding:8px 16px;"><strong>Guidelines</strong></td>
# MAGIC       <td style="padding:8px 16px;">カスタム基準（自然言語で記述）に準拠しているか</td>
# MAGIC       <td style="padding:8px 16px;"><span style="background:#f0fdf4;padding:2px 8px;border-radius:10px;font-size:0.8rem;">不要</span></td>
# MAGIC       <td style="padding:8px 16px;">「日本語で回答すること」等の業務ルール</td>
# MAGIC     </tr>
# MAGIC     <tr>
# MAGIC       <td style="padding:8px 16px;"><strong>ToolCallCorrectness</strong></td>
# MAGIC       <td style="padding:8px 16px;">ツール呼び出しと引数が正しいか</td>
# MAGIC       <td style="padding:8px 16px;"><span style="background:#dcfce7;padding:2px 8px;border-radius:10px;font-size:0.8rem;color:#166534;">必要</span></td>
# MAGIC       <td style="padding:8px 16px;">エージェントのツール使用精度</td>
# MAGIC     </tr>
# MAGIC   </tbody>
# MAGIC </table>
# MAGIC
# MAGIC <div style="border-left: 4px solid #7B1FA2; background: #F3E5F5; padding: 14px 20px; border-radius: 0 8px 8px 0; margin-top: 16px;">
# MAGIC   <strong style="color: #7B1FA2;">核心ポイント</strong><br>
# MAGIC   ここで使った Scorer は、Phase 4 の本番モニタリングでもそのまま再利用される。開発と本番で「同じ物差し」を使うのが設計思想です。
# MAGIC </div>

# COMMAND ----------

# MAGIC %md-sandbox
# MAGIC
# MAGIC ## ③ デプロイ — Model Serving + AI Gateway
# MAGIC
# MAGIC <div style="border-left: 4px solid #E65100; background: #FFF3E0; padding: 16px 20px; border-radius: 0 8px 8px 0; margin-bottom: 16px;">
# MAGIC   <strong style="color: #E65100;">本番環境に配置し、企業ガバナンスを適用</strong>
# MAGIC </div>
# MAGIC
# MAGIC **Model Serving Endpoint** でモデル/エージェントを API として公開し、**AI Gateway** がエンドポイントをラップして以下のガバナンス機能を提供します：
# MAGIC
# MAGIC <div style="display:grid; grid-template-columns: repeat(2, 1fr); gap: 14px; margin: 16px 0;">
# MAGIC   <div style="background:#fff; border:2px solid #FF8F00; border-radius:10px; padding:16px;">
# MAGIC     <div style="font-weight:700; color:#E65100; margin-bottom:6px;">Rate Limit（レート制限）</div>
# MAGIC     <div style="font-size:0.9rem; color:#333;">QPM/TPM をエンドポイント全体・ユーザー別・グループ別に設定可能</div>
# MAGIC   </div>
# MAGIC   <div style="background:#fff; border:2px solid #FF8F00; border-radius:10px; padding:16px;">
# MAGIC     <div style="font-weight:700; color:#E65100; margin-bottom:6px;">Guardrails（ガードレール）</div>
# MAGIC     <div style="font-size:0.9rem; color:#333;">有害コンテンツブロック、PII検出（ブロック or マスク）</div>
# MAGIC   </div>
# MAGIC   <div style="background:#fff; border:2px solid #FF8F00; border-radius:10px; padding:16px;">
# MAGIC     <div style="font-weight:700; color:#E65100; margin-bottom:6px;">Usage Tracking（使用量追跡）</div>
# MAGIC     <div style="font-size:0.9rem; color:#333;">トークン使用量を自動記録。<code>usage_context</code> でプロジェクト別コスト配賦も可能</div>
# MAGIC   </div>
# MAGIC   <div style="background:#fff; border:2px solid #FF8F00; border-radius:10px; padding:16px;">
# MAGIC     <div style="font-weight:700; color:#E65100; margin-bottom:6px;">Fallback（フォールバック）</div>
# MAGIC     <div style="font-size:0.9rem; color:#333;">プライマリモデルが 429/5xx を返した場合、自動でバックアップモデルに切替</div>
# MAGIC   </div>
# MAGIC </div>
# MAGIC
# MAGIC ### Inference Tables（推論テーブル）
# MAGIC
# MAGIC | 記録される内容 | 説明 |
# MAGIC |:---|:---|
# MAGIC | `request` / `response` | リクエスト・レスポンスの生 JSON |
# MAGIC | `execution_duration_ms` | 推論実行時間 |
# MAGIC | `status_code` | HTTP ステータスコード |
# MAGIC | `trace` | MLflow トレース（エージェントの場合） |
# MAGIC | `sampling_fraction` | サンプリング比率 |
# MAGIC
# MAGIC <div style="border-left: 4px solid #388E3C; background: #E8F5E9; padding: 14px 20px; border-radius: 0 8px 8px 0; margin-top: 16px;">
# MAGIC   <strong style="color: #2E7D32;">モデルコードの変更不要！</strong><br>
# MAGIC   AI Gateway はエンドポイントの外側で動くので、既存のモデルにそのまま適用できます。全て Delta Table に自動保存されるので SQL で自由に分析可能です。
# MAGIC </div>

# COMMAND ----------

# MAGIC %md-sandbox
# MAGIC
# MAGIC ## ④ モニタリング — Production Monitoring
# MAGIC
# MAGIC <div style="border-left: 4px solid #C62828; background: #FFEBEE; padding: 16px 20px; border-radius: 0 8px 8px 0; margin-bottom: 16px;">
# MAGIC   <strong style="color: #C62828;">本番トレースの品質を継続的に自動評価</strong>
# MAGIC </div>
# MAGIC
# MAGIC Phase 2 で使った**同じ Scorer** を本番トレースに対して自動実行し、品質を継続監視します。
# MAGIC
# MAGIC ```python
# MAGIC from mlflow.genai.scorers import Safety, ScorerSamplingConfig
# MAGIC
# MAGIC # 開発時と同じ Scorer を本番に登録
# MAGIC safety = Safety().register(name="safety_check")
# MAGIC safety.start(sampling_config=ScorerSamplingConfig(sample_rate=1.0))
# MAGIC ```
# MAGIC
# MAGIC | 機能 | 説明 |
# MAGIC |:---|:---|
# MAGIC | **サンプリングレート** | Safety=100%, 高コスト Judge=5~20% でコスト制御 |
# MAGIC | **backfill_scorers()** | 新しい Scorer を過去トレースにも遡及適用 |
# MAGIC | **Dashboard / Alert** | 品質メトリクスを可視化、閾値でアラート |
# MAGIC | **最大 20 Scorer** | 1 Experiment あたり |
# MAGIC
# MAGIC <div style="border-left: 4px solid #F57C00; background: #FFF3E0; padding: 14px 20px; border-radius: 0 8px 8px 0; margin-top: 16px;">
# MAGIC   <strong style="color: #E65100;">これで何がわかる？</strong><br>
# MAGIC   「オフライン評価では合格だったのに本番で品質劣化」というギャップを検出・アラートできます。
# MAGIC </div>

# COMMAND ----------

# MAGIC %md-sandbox
# MAGIC
# MAGIC ## 設計の核心: Scorer が全てをつなぐ
# MAGIC
# MAGIC <div style="background: linear-gradient(135deg, #7B1FA2, #9C27B0); color:#fff; border-radius:14px; padding:24px 28px; margin:16px 0;">
# MAGIC   <div style="font-size:1.1rem; font-weight:700; margin-bottom:10px;">開発と本番で「同じ物差し」を使う</div>
# MAGIC   <p style="font-size:0.95rem; opacity:0.95; line-height:1.8; margin:0;">
# MAGIC     従来のML Opsでは、開発時の評価と本番の監視は別々の仕組みで動いていました。<br>
# MAGIC     Databricks の LLM Ops は <strong>Scorer（評価関数）</strong> を共通単位として設計されています。<br><br>
# MAGIC     開発時に <code style="background:rgba(255,255,255,0.15);padding:2px 6px;border-radius:4px;">Safety()</code> で品質チェックした、
# MAGIC     その同じ関数を <code style="background:rgba(255,255,255,0.15);padding:2px 6px;border-radius:4px;">.register()</code> →
# MAGIC     <code style="background:rgba(255,255,255,0.15);padding:2px 6px;border-radius:4px;">.start()</code> するだけで本番モニタリングに登録できます。
# MAGIC   </p>
# MAGIC </div>

# COMMAND ----------

# MAGIC %md-sandbox
# MAGIC
# MAGIC ## Unity Catalog — 共通データ基盤
# MAGIC
# MAGIC 全フェーズのデータは **Unity Catalog の Delta Tables** に集約されます。SQL で自由に分析・結合できます。
# MAGIC
# MAGIC <div style="background:#1B2A4A; color:#fff; border-radius:14px; padding:24px 28px; margin:16px 0;">
# MAGIC   <div style="display:grid; grid-template-columns: repeat(5, 1fr); gap: 12px;">
# MAGIC     <div style="background:rgba(255,255,255,0.08); border:1px solid rgba(255,255,255,0.15); border-radius:8px; padding:14px; text-align:center;">
# MAGIC       <div style="font-size:1.3rem; margin-bottom:6px;">📦</div>
# MAGIC       <div style="font-size:0.9rem; font-weight:600;">Inference Tables</div>
# MAGIC       <div style="font-size:0.78rem; opacity:0.7;">リクエスト/レスポンス</div>
# MAGIC     </div>
# MAGIC     <div style="background:rgba(255,255,255,0.08); border:1px solid rgba(255,255,255,0.15); border-radius:8px; padding:14px; text-align:center;">
# MAGIC       <div style="font-size:1.3rem; margin-bottom:6px;">🔍</div>
# MAGIC       <div style="font-size:0.9rem; font-weight:600;">Trace Archive</div>
# MAGIC       <div style="font-size:0.78rem; opacity:0.7;">MLflow トレース長期保存</div>
# MAGIC     </div>
# MAGIC     <div style="background:rgba(255,255,255,0.08); border:1px solid rgba(255,255,255,0.15); border-radius:8px; padding:14px; text-align:center;">
# MAGIC       <div style="font-size:1.3rem; margin-bottom:6px;">📊</div>
# MAGIC       <div style="font-size:0.9rem; font-weight:600;">Usage System Tables</div>
# MAGIC       <div style="font-size:0.78rem; opacity:0.7;">トークン使用量・コスト</div>
# MAGIC     </div>
# MAGIC     <div style="background:rgba(255,255,255,0.08); border:1px solid rgba(255,255,255,0.15); border-radius:8px; padding:14px; text-align:center;">
# MAGIC       <div style="font-size:1.3rem; margin-bottom:6px;">📝</div>
# MAGIC       <div style="font-size:0.9rem; font-weight:600;">Assessment Logs</div>
# MAGIC       <div style="font-size:0.78rem; opacity:0.7;">評価結果・人間フィードバック</div>
# MAGIC     </div>
# MAGIC     <div style="background:rgba(255,255,255,0.08); border:1px solid rgba(255,255,255,0.15); border-radius:8px; padding:14px; text-align:center;">
# MAGIC       <div style="font-size:1.3rem; margin-bottom:6px;">🔄</div>
# MAGIC       <div style="font-size:0.9rem; font-weight:600;">Fine-tuning Corpus</div>
# MAGIC       <div style="font-size:0.78rem; opacity:0.7;">本番データ → モデル改善</div>
# MAGIC     </div>
# MAGIC   </div>
# MAGIC </div>

# COMMAND ----------

# MAGIC %md-sandbox
# MAGIC
# MAGIC ## 学習リソース
# MAGIC
# MAGIC <div style="display:grid; grid-template-columns: repeat(2, 1fr); gap: 16px; margin: 16px 0;">
# MAGIC   <div style="background:#fff; border-radius:12px; padding:20px; box-shadow:0 2px 8px rgba(0,0,0,0.06); border-left:4px solid #FF3621;">
# MAGIC     <div style="font-weight:700; font-size:1rem; margin-bottom:6px;">dbdemos: ai-agent デモ</div>
# MAGIC     <div style="font-size:0.88rem; color:#6b7280; margin-bottom:8px;">ツール作成 → 評価 → RAG → デプロイ → 本番監視 → KPIダッシュボードまで7ステップの完全デモ</div>
# MAGIC     <code style="display:block; background:#f5f5f5; padding:8px 12px; border-radius:6px; font-size:0.85rem; color:#e65100;">pip install dbdemos<br>dbdemos.install('ai-agent')</code>
# MAGIC   </div>
# MAGIC   <div style="background:#fff; border-radius:12px; padding:20px; box-shadow:0 2px 8px rgba(0,0,0,0.06); border-left:4px solid #FF3621;">
# MAGIC     <div style="font-weight:700; font-size:1rem; margin-bottom:6px;">dbdemos: chatbot-rag-llm</div>
# MAGIC     <div style="font-size:0.88rem; color:#6b7280; margin-bottom:8px;">RAGチャットボットのライフサイクル: データ準備 → Vector Search → デプロイ → オフライン/オンライン評価</div>
# MAGIC     <code style="display:block; background:#f5f5f5; padding:8px 12px; border-radius:6px; font-size:0.85rem; color:#e65100;">dbdemos.install('chatbot-rag-llm')</code>
# MAGIC   </div>
# MAGIC   <div style="background:#fff; border-radius:12px; padding:20px; box-shadow:0 2px 8px rgba(0,0,0,0.06); border-left:4px solid #FF3621;">
# MAGIC     <div style="font-weight:700; font-size:1rem; margin-bottom:6px;">MLflow 公式リポジトリ</div>
# MAGIC     <div style="font-size:0.88rem; color:#6b7280; margin-bottom:8px;">GenAI 機能の公式サンプル集: Tracing、LLM-as-a-Judge、RAG評価メトリクス等</div>
# MAGIC     <div style="font-size:0.88rem;"><a href="https://github.com/mlflow/mlflow/tree/master/examples" style="color:#1565C0;">github.com/mlflow/mlflow/examples →</a></div>
# MAGIC   </div>
# MAGIC   <div style="background:#fff; border-radius:12px; padding:20px; box-shadow:0 2px 8px rgba(0,0,0,0.06); border-left:4px solid #FF3621;">
# MAGIC     <div style="font-weight:700; font-size:1rem; margin-bottom:6px;">GenAI Cookbook</div>
# MAGIC     <div style="font-size:0.88rem; color:#6b7280; margin-bottom:8px;">エージェント/RAGアプリの品質改善チュートリアル（公式ドキュメントへ移行中）</div>
# MAGIC     <div style="font-size:0.88rem;"><a href="https://github.com/databricks/genai-cookbook" style="color:#1565C0;">github.com/databricks/genai-cookbook →</a></div>
# MAGIC   </div>
# MAGIC </div>
